"""Per-block declarative compatibility, recipe rules, and stage-ordering validator.

Unifies two complementary zero-torch validation layers:

1. **Block & sequence contracts** (:class:`BlockContract`, :func:`validate_block`,
   :func:`validate_sequence`, :func:`validate_recipe_compatibility`,
   :func:`validate_export_compatibility`, :func:`validate_transform_chain`):
   evaluates compression, QAT, FP8, surgery, recovery, speculative-draft, export,
   and evaluation blocks and linear :class:`~actuator.recipes.sequence.PipelineRecipe`
   chains before loading weights.
2. **Recipe-level compatibility & stage ordering** (:func:`check_recipe_compatibility`,
   :func:`compat_context_for`, :func:`check_mcp_network_policy`,
   :func:`resolve_stage_order`, :func:`veto_requested`):
   checks RL/self-distillation/FSDP2/bitsandbytes/MCP block combinations, optimizer
   numerics, hardware availability, and canonical stage order with both CLI
   ``message``/``remedy`` text and plain-English Studio ``plain``/``remedies``.

Returns one of four explicit states:

- ``compatible``: snaps together cleanly with no order caveats.
- ``ordered``: valid in the declared stage sequence (order matters).
- ``degraded``: runnable with an explicit pre-run caveat.
- ``incompatible``: refused before loading weights with concrete remedies.

Zero ``torch`` imports and zero ``actuator.server`` imports (Apache-2.0 core).
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import platform
import re
import shutil
import subprocess
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter, ValidationError

from actuator.errors import CODES, ActuatorRefusal
from actuator.recipes._harness_compat import (
    CompatFinding as HarnessCompatFinding,
)
from actuator.recipes._harness_compat import (
    CompatLevel,
    _model_family,  # noqa: F401
    _normalize_hardware,
    _normalize_model_traits,
    _validate_uni_mopd_adapters_preload,
    check_adapter_composition,
    check_compatibility,
    check_harness_surface,
)
from actuator.recipes._harness_compat import (
    CompatReport as HarnessCompatReport,
)
from actuator.recipes.hardware import Machine, detect
from actuator.recipes.optimizers import (
    get_custom_optimizer,
    is_actgra_optimizer,
    lora_colocated_vllm_ineligible_reasons,
    lora_shared_vllm_ineligible_reasons,
    unsupported_shared_vllm_model_args,
)
from actuator.recipes.schema import (
    HARBOR,
    OPENENV,
    VERIFIERS,
    ApplianceRecipe,
    is_gguf_source,
    offload_layers_active,
    rollout_kv_cache_mode,
    training_defaults,
)

if TYPE_CHECKING:
    from actuator.recipes.sequence import PipelineRecipe, StageSpec

_BOOL_ADAPTER: TypeAdapter[bool] = TypeAdapter(bool)


def _schema_bool(value: Any) -> bool:
    """Coerce raw recipe/option values with Pydantic ``bool`` semantics."""
    if value is None:
        return False
    try:
        return bool(_BOOL_ADAPTER.validate_python(value))
    except ValidationError:
        return False


__all__ = [
    "BLOCKS",
    "BLOCK_SPECS",
    "CANONICAL_STAGE_ORDER",
    "EAGLE3_GGUF_ARCHITECTURES",
    "GGUF_DROPS_OUTPUT",
    "GGUF_KV_DTYPES",
    "MLX_AWQ_MODEL_TYPES",
    "MLX_FIXED_MODES",
    "MLX_KV_DTYPES",
    "MLX_QUANT_PREDICATES",
    "STAGE_DESCRIPTIONS",
    "STAGE_LABELS",
    "STAGE_ORDER",
    "STE_QAT_SCHEMES",
    "STOCK_ARRAY_FFN_ARCHS",
    "TORCHAO_SCHEMES",
    "TORCHAO_UNSUPPORTED",
    "VLLM_KV_DTYPES",
    "ArtifactKind",
    "BlockContract",
    "BlockSpec",
    "CompatContext",
    "CompatFinding",
    "CompatIssue",
    "CompatLevel",
    "CompatReport",
    "CompatState",
    "CompatibilityFinding",
    "CompatibilityReport",
    "CompatibilityState",
    "HarnessCompatFinding",
    "HarnessCompatReport",
    "ModelTraits",
    "check_adapter_composition",
    "check_compatibility",
    "check_harness_surface",
    "check_mcp_network_policy",
    "check_recipe_compatibility",
    "compat_context_for",
    "inspect_model_traits",
    "resolve_stage_order",
    "validate_block",
    "validate_export_compatibility",
    "validate_pipeline",
    "validate_recipe_compatibility",
    "validate_sequence",
    "validate_transform_chain",
    "veto_requested",
]

ArtifactKind = Literal[
    "hf-16bit",
    "peft-adapter",
    "gguf",
    "compressed-tensors",
    "mlx",
    "torchao",
    "draft-head",
    "cartridge-bundle",
    "tokenizer-kit",
]

CompatState = Literal["compatible", "ordered", "degraded", "incompatible"]

_STATE_RANK: dict[CompatState, int] = {
    "compatible": 0,
    "ordered": 1,
    "degraded": 2,
    "incompatible": 3,
}

_TRUE_ENV = frozenset({"1", "ON", "YES", "TRUE"})

GGUF_DROPS_OUTPUT: frozenset[str] = frozenset(
    {"GemmaForCausalLM", "Gemma2ForCausalLM", "GraniteSwitchForCausalLM"}
)
"""Architectures whose separate ``lm_head.weight`` is dropped by llama.cpp's GGUF converter."""

GGUF_KV_DTYPES: frozenset[str] = frozenset(
    {"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"}
)
_GGUF_UNQUANTIZED_KV: frozenset[str] = frozenset({"f32", "f16", "bf16"})
_GGUF_K_QUANT_RE = re.compile(r"^q[2-6]_k(?:_[sml])?$", re.IGNORECASE)

VLLM_KV_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "fp8"})
MLX_KV_DTYPES: frozenset[str] = frozenset({"4", "8"})

MLX_AWQ_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "llama",
        "mistral",
        "ministral3",
        "mistral3",
        "llava",
        "qwen2",
        "qwen3",
        "gemma3_text",
        "gemma3",
        "deepseek_v2",
    }
)
"""Ten model types whitelisted in mlx-lm's AWQ configuration table."""

MLX_FIXED_MODES: dict[str, tuple[int, int]] = {
    "mxfp4": (32, 4),
    "nvfp4": (16, 4),
    "mxfp8": (32, 8),
}
"""Fixed ``(q_group_size, q_bits)`` pairs enforced by mlx-lm for microscaling formats."""

MLX_QUANT_PREDICATES: frozenset[str] = frozenset(
    {"mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"}
)
_MLX_AFFINE_BITS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 8})
_MLX_AFFINE_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})
_MLX_METHODS: frozenset[str] = frozenset({"convert", "dynamic-quant", "gptq", "dwq", "awq"})

TORCHAO_SCHEMES: frozenset[str] = frozenset(
    {"int4", "int8", "fp8-fp8", "nvfp4", "mxfp4", "mxfp8", "cactus"}
)
TORCHAO_UNSUPPORTED: frozenset[str] = frozenset({"fp8-int4", "int8-int4", "phone-deployment"})
STE_QAT_SCHEMES: frozenset[str] = frozenset({"ste-1.58", "ste-2bit"})
"""Clean-room straight-through recovery QAT schemes (PyTorch/CUDA, incompatible with NF4 and MLX)."""

EAGLE3_GGUF_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "LlamaForCausalLMEagle3",
        "Eagle3LlamaForCausalLM",
        "Eagle3Speculator",
        "Eagle3DraftModel",
    }
)
"""Exact four EAGLE-3 draft architectures supported by bundled llama.cpp GGUF conversion."""

_VLLM_VERIFIED_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("none", "rtn"),
        ("none", "gptq"),
        ("none", "autoround"),
        ("spinquant", "rtn"),
        ("smoothquant", "rtn"),
        ("awq", "rtn"),
        ("awq", "gptq"),
        ("quip", "gptq"),
    }
)
_VLLM_FP4_AMBIGUOUS: frozenset[str] = frozenset({"FP4", "W4A4_FP4", "W4A4-FP4", "INT4_FP4"})
_VLLM_KNOWN_SCHEMES: frozenset[str] = frozenset(
    {
        "W4A16",
        "W4A16_ASYM",
        "W4A16_SYM",
        "W8A16",
        "W8A8",
        "W4A4",
        "FP8",
        "FP8_DYNAMIC",
        "FP8_BLOCK",
        "NVFP4",
        "MXFP4",
    }
)

_PROCESSOR_FILES: tuple[str, ...] = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)
_EXPERT_COUNT_KEYS: tuple[str, ...] = (
    "num_local_experts",
    "n_routed_experts",
    "num_experts",
    "moe_num_experts",
)
_FUSED_QKV_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "phi3",
        "phi3_v",
        "phi4mm",
        "baichuan",
        "chatglm",
        "glm",
        "gpt2",
        "gpt_bigcode",
        "falcon",
        "bloom",
        "mpt",
        "internlm2",
        "persimmon",
    }
)
_MLA_MODEL_TYPES: frozenset[str] = frozenset({"deepseek_v2", "deepseek_v3", "glm4_moe_lite"})
_HYBRID_MODEL_TYPE_TOKENS: tuple[str, ...] = (
    "qwen3_5",
    "qwen3_next",
    "mamba",
    "rwkv",
    "jamba",
    "zamba",
    "bamba",
    "nemotron_h",
    "hybrid",
    "falcon_h1",
    "lfm2",
    "granitemoehybrid",
)
_CONVERT_SUPPORTED_HIDDEN_ACTS: frozenset[str] = frozenset({"silu", "swiglu"})
_POST_CONVERT_ONLY_STAGES: frozenset[str] = frozenset(
    {"rotate", "prune", "export", "recover", "draft_head", "eval", "quant_search"}
)
_KEPT_MODEL_SUBDIRS: tuple[str, ...] = (
    "export-native",
    "export-adapter",
    "export-native.scoring",
    "adapter",
    "model",
)
_ALL_HOSTS: frozenset[str] = frozenset({"linux", "darwin", "windows"})
UNAVAILABLE_STAGE_KINDS: frozenset[str] = frozenset()
UNAVAILABLE_BLOCKS: frozenset[str] = frozenset()
_HERETIC_RESERVED_PARAMS: frozenset[str] = frozenset(
    {"model", "model_commit", "save_directory", "model_action", "export_strategy", "checkpoint_action"}
)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class BlockContract:
    """Declarative compatibility contract for a single modular Actuator block."""

    name: str
    accepts: frozenset[ArtifactKind]
    emits: ArtifactKind
    invalidates_basis: bool = False
    changes_expert_count: bool = False
    requires_unblocked_gate: bool = True
    allowed_hosts: frozenset[str] = _ALL_HOSTS
    min_sm: int | None = None
    allowed_kv_dtypes: frozenset[str] = frozenset()
    offline_safe: bool = True


BLOCKS: dict[str, BlockContract] = {
    "train": BlockContract(
        name="train",
        accepts=frozenset({"hf-16bit", "peft-adapter", "gguf"}),
        emits="peft-adapter",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "merge": BlockContract(
        name="merge",
        accepts=frozenset({"hf-16bit", "peft-adapter"}),
        emits="hf-16bit",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "surgery": BlockContract(
        name="surgery",
        accepts=frozenset({"hf-16bit", "peft-adapter"}),
        emits="hf-16bit",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "convert": BlockContract(
        name="convert",
        accepts=frozenset({"hf-16bit"}),
        emits="hf-16bit",
        invalidates_basis=True,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "rotate": BlockContract(
        name="rotate",
        accepts=frozenset({"hf-16bit"}),
        emits="hf-16bit",
        invalidates_basis=True,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "prune": BlockContract(
        name="prune",
        accepts=frozenset({"hf-16bit"}),
        emits="hf-16bit",
        invalidates_basis=False,
        changes_expert_count=True,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "prune_gguf": BlockContract(
        name="prune_gguf",
        accepts=frozenset({"gguf"}),
        emits="gguf",
        invalidates_basis=False,
        changes_expert_count=True,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "slice_mlp": BlockContract(
        name="slice_mlp",
        accepts=frozenset({"gguf"}),
        emits="gguf",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "trim_vocab": BlockContract(
        name="trim_vocab",
        accepts=frozenset({"gguf"}),
        emits="gguf",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "export-gguf": BlockContract(
        name="export-gguf",
        accepts=frozenset({"hf-16bit"}),
        emits="gguf",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=GGUF_KV_DTYPES,
        offline_safe=True,
    ),
    "export-lora-gguf": BlockContract(
        name="export-lora-gguf",
        accepts=frozenset({"peft-adapter"}),
        emits="gguf",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "export-vllm": BlockContract(
        name="export-vllm",
        accepts=frozenset({"hf-16bit"}),
        emits="compressed-tensors",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=VLLM_KV_DTYPES,
        offline_safe=True,
    ),
    "kernel_opt": BlockContract(
        name="kernel_opt",
        accepts=frozenset({"hf-16bit", "peft-adapter"}),
        emits="hf-16bit",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "export-kernel-kit": BlockContract(
        name="export-kernel-kit",
        accepts=frozenset({"hf-16bit", "peft-adapter"}),
        emits="compressed-tensors",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "export-tokenizer-kit": BlockContract(
        name="export-tokenizer-kit",
        accepts=frozenset({"hf-16bit", "peft-adapter"}),
        emits="tokenizer-kit",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "export-mlx": BlockContract(
        name="export-mlx",
        accepts=frozenset({"hf-16bit"}),
        emits="mlx",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=frozenset({"darwin-arm64"}),
        min_sm=None,
        allowed_kv_dtypes=MLX_KV_DTYPES,
        offline_safe=True,
    ),
    "export-torchao": BlockContract(
        name="export-torchao",
        accepts=frozenset({"hf-16bit"}),
        emits="torchao",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=frozenset({"linux-x86_64"}),
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "recover-eora": BlockContract(
        name="recover-eora",
        accepts=frozenset({"compressed-tensors"}),
        emits="peft-adapter",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "draft-head": BlockContract(
        name="draft-head",
        accepts=frozenset({"hf-16bit"}),
        emits="draft-head",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=frozenset({"linux-cuda"}),
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "compress-search": BlockContract(
        name="compress-search",
        accepts=frozenset({"hf-16bit"}),
        emits="gguf",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=True,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=GGUF_KV_DTYPES,
        offline_safe=True,
    ),
    "soft_prompt_compose": BlockContract(
        name="soft_prompt_compose",
        accepts=frozenset({"cartridge-bundle", "hf-16bit"}),
        emits="cartridge-bundle",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "vocab_adapt": BlockContract(
        name="vocab_adapt",
        accepts=frozenset({"hf-16bit"}),
        emits="hf-16bit",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=frozenset(),
        offline_safe=True,
    ),
    "eval-quantized": BlockContract(
        name="eval-quantized",
        accepts=frozenset(
            {"gguf", "compressed-tensors", "mlx", "torchao", "hf-16bit", "draft-head", "peft-adapter"}
        ),
        emits="hf-16bit",
        invalidates_basis=False,
        changes_expert_count=False,
        requires_unblocked_gate=False,
        allowed_hosts=_ALL_HOSTS,
        min_sm=None,
        allowed_kv_dtypes=GGUF_KV_DTYPES | VLLM_KV_DTYPES | MLX_KV_DTYPES,
        offline_safe=True,
    ),
}


@dataclass(frozen=True)
class CompatIssue:
    """One compatibility finding produced before loading weights."""

    state: CompatState
    code: str
    block: str
    message: str
    remedy: str
    facts: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "code": self.code,
            "block": self.block,
            "message": self.message,
            "remedy": self.remedy,
            "facts": dict(self.facts),
        }


@dataclass(frozen=True)
class CompatFinding:
    """One compatibility, safety-guard, or stage-ordering finding.

    ``message``/``remedy`` are the command line's words (recipe keys and flags named);
    ``plain`` is the app's sentence and ``remedies`` its one-click fixes. ``changes_run`` marks
    an automatic adjustment that changes how the run trains, which a person is told about."""

    rule_id: str
    block_a: str
    block_b: str
    state: CompatState
    message: str
    remedy: str | None = None
    stage_order: tuple[str, ...] | None = None
    blocks_run: bool = False
    auto_action: str | None = None
    plain: str = ""
    remedies: tuple[Mapping[str, Any], ...] = ()
    changes_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready primitives for the command line and the Job API."""
        return {
            "rule_id": self.rule_id,
            "block_a": self.block_a,
            "block_b": self.block_b,
            "state": self.state,
            "message": self.message,
            "remedy": self.remedy,
            "plain": self.plain,
            "remedies": [dict(remedy) for remedy in self.remedies],
            "stage_order": list(self.stage_order) if self.stage_order is not None else None,
            "blocks_run": self.blocks_run,
            "auto_action": self.auto_action,
            "changes_run": self.changes_run,
        }


@dataclass(frozen=True)
class CompatContext:
    """Host and data facts the checks read beside the recipe (:func:`compat_context_for`)."""

    docker_available: bool | None = None
    is_moe: bool | None = None
    dataset_columns: Sequence[str] | None = None
    allow_high_lr: bool = False
    fsdp_enabled: bool = False
    num_processes: int = 1
    hardware: Any = None
    model_traits: Any = None


@dataclass(frozen=True)
class CompatReport:
    """Aggregate compatibility verdict for one block, a pipeline, or a single recipe.

    Unifies the block/sequence report (``state`` + ``issues``) returned by
    :func:`validate_block` / :func:`validate_sequence` and the recipe-rule report
    (``findings``) returned by :func:`check_recipe_compatibility`.
    """

    state: CompatState | None = None
    issues: tuple[CompatIssue, ...] = ()
    findings: tuple[CompatFinding, ...] = ()

    def __post_init__(self) -> None:
        if self.state is None:
            if self.issues:
                inferred: CompatState = _worst_state(self.issues)
            elif self.findings:
                inferred = max(
                    (f.state for f in self.findings),
                    key=lambda s: _STATE_RANK[s],
                    default="compatible",
                )
            else:
                inferred = "compatible"
            object.__setattr__(self, "state", inferred)

    @property
    def incompatible(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.state == "incompatible")

    @property
    def degraded(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.state == "degraded")

    @property
    def ordered(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.state == "ordered")

    @property
    def compatible(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.state == "compatible")

    @property
    def blocking(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.blocks_run)

    @property
    def ok(self) -> bool:
        if self.issues or not self.findings:
            return self.state != "incompatible" and not self.blocking
        return not self.blocking

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "ok": self.ok,
            "issues": [issue.as_dict() for issue in self.issues],
        }

    def raise_if_incompatible(self) -> None:
        if self.ok:
            return
        blocking_issues = [issue for issue in self.issues if issue.state == "incompatible"]
        if blocking_issues:
            primary = blocking_issues[0]
            code = primary.code if primary.code in CODES else "refused"
            lines = [
                f"[{issue.block}] {issue.message} Remedy: {issue.remedy}"
                for issue in blocking_issues
            ]
            remedies = [
                {"command": issue.remedy}
                for issue in blocking_issues
                if issue.remedy
            ]
            facts: dict[str, Any] = {
                "compat_state": self.state,
                "primary_code": primary.code,
                "block": primary.block,
                **primary.facts,
                "issues": [issue.as_dict() for issue in blocking_issues],
            }
            raise ActuatorRefusal(
                "\n".join(lines) + "\nNothing was run.",
                code=code,
                facts=facts,
                remedies=remedies,
            )
        parts = self.refusal_parts()
        if parts is not None:
            message, facts, remedies = parts
            raise ActuatorRefusal(message, code="incompatible", facts=facts, remedies=remedies)

    def visible(self) -> tuple[CompatFinding, ...]:
        """What a person sees: findings that refuse the run, run it degraded, or change how it
        trains automatically, one plain line each. Ordering and no-op notes are left out."""
        return tuple(
            f
            for f in self.findings
            if f.blocks_run or f.state in ("incompatible", "degraded") or f.changes_run
        )

    def notes(self) -> list[str]:
        """The command line's lines for the visible findings that do not refuse the run."""
        lines: list[str] = []
        for finding in self.visible():
            if finding.blocks_run:
                continue
            line = finding.message
            if finding.remedy:
                line = f"{line} {finding.remedy}"
            lines.append(line)
        return lines

    def refusal_parts(self) -> tuple[str, dict[str, Any], list[dict[str, Any]]] | None:
        """``(message, facts, remedies)`` of the refusal the blocking findings make (``code``
        ``incompatible``), or ``None`` when nothing blocks. ``facts["plain"]`` is the app's
        sentence; the remedies are every blocking finding's, each once."""
        blocking = self.blocking
        if not blocking:
            return None
        lines: list[str] = []
        for finding in blocking:
            line = finding.message
            if finding.remedy:
                line = f"{line} {finding.remedy}"
            lines.append(line)
        remedies: list[dict[str, Any]] = []
        for finding in blocking:
            for remedy in finding.remedies:
                item = dict(remedy)
                if item not in remedies:
                    remedies.append(item)
        facts = {
            "plain": " ".join(f.plain for f in blocking if f.plain),
            "findings": [
                {"rule_id": f.rule_id, "plain": f.plain, "message": f.message} for f in blocking
            ],
        }
        return "\n".join(lines) + "\nNothing was run.", facts, remedies

    def to_dict(self) -> dict[str, Any]:
        """The full report as JSON-ready primitives; ``visible`` is what a person is shown."""
        return {
            "ok": self.ok,
            "blocking_count": len(self.blocking),
            "counts": {
                "incompatible": len(self.incompatible),
                "degraded": len(self.degraded),
                "ordered": len(self.ordered),
                "compatible": len(self.compatible),
            },
            "stage_order": list(STAGE_ORDER),
            "findings": [finding.to_dict() for finding in self.findings],
            "visible": [finding.to_dict() for finding in self.visible()],
        }

@dataclass(frozen=True)
class ModelTraits:
    """Lightweight pre-load metadata inspected from disk or Hub ``config.json`` (zero torch)."""

    source: str
    artifact_kind: ArtifactKind = "hf-16bit"
    architectures: tuple[str, ...] = ()
    model_type: str | None = None
    hidden_size: int | None = None
    head_dim: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    tie_word_embeddings: bool | None = None
    quantization_config: dict[str, Any] | None = None
    is_moe: bool = False
    num_nextn_predict_layers: int = 0
    has_processor: bool = False
    is_reward_model: bool = False
    is_fused_qkv: bool = False
    is_mla: bool = False
    gguf_drops_output: bool = False
    blocked_run_dir: str | None = None
    vocab_size: int | None = None
    base_model: str | None = None
    adapter_task_type: str | None = None
    offline_missing: bool = False
    offline_reason: str | None = None
    config_loaded: bool = False
    num_hidden_layers: int | None = None
    has_engram: bool = False
    has_ple: bool = False
    ple_ngram_size: int | None = None
    gguf_file: str | None = None
    hidden_act: str | None = None
    is_hybrid: bool = False
    layer_types: tuple[str, ...] | None = None
    full_attention_interval: int | None = None
    non_interval_hybrid: bool = False


def _is_offline() -> bool:
    for var in ("HF_HUB_OFFLINE", "ACTUATOR_OFFLINE"):
        if os.environ.get(var, "").strip().upper() in _TRUE_ENV:
            return True
    return False


def _split_hub_source(spec: str) -> tuple[str, str | None]:
    name, at, revision = spec.rpartition("@")
    if at and name and revision and "@" not in name:
        return name, revision
    return spec, None


def _looks_local_path(spec: str) -> bool:
    return (
        spec.startswith(("/", "./", "../", "~"))
        or spec.endswith(".gguf")
        or Path(spec).expanduser().exists()
    )


def _find_blocked_run_dir(path: Path) -> str | None:
    """Return the nearest run or conversion directory (self or parent) whose checks block export."""
    resolved = path.expanduser().absolute()
    for folder in (resolved, *resolved.parents):
        receipt = folder / "receipt.json"
        if receipt.is_file():
            try:
                doc = json.loads(receipt.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            exported = (doc.get("export") if isinstance(doc, dict) else None) or {}
            if isinstance(exported, dict) and exported.get("blocked"):
                return str(folder)
            return None
        if (folder / "convert_manifest.json").is_file() or (folder / "gates.json").is_file():
            from actuator.actuators.quantize import _conversion_blocked

            return str(folder) if _conversion_blocked(folder) else None
    return None


def _resolve_local_model_dir(path: Path) -> Path:
    """Resolve an Actuator run directory to its kept model directory when present."""
    if not path.is_dir():
        return path
    if (path / "config.json").is_file() or (path / "adapter_config.json").is_file():
        return path
    receipt = path / "receipt.json"
    candidates: list[str] = []
    if receipt.is_file():
        try:
            doc = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        exported = (doc.get("export") if isinstance(doc, dict) else None) or {}
        if isinstance(exported, dict):
            if exported.get("performed") and exported.get("path"):
                candidates.append(Path(str(exported["path"])).name)
            kept = exported.get("kept") or {}
            if exported.get("blocked") and isinstance(kept, dict) and kept.get("path"):
                candidates.append(Path(str(kept["path"])).name)
    for name in (*candidates, *_KEPT_MODEL_SUBDIRS):
        sub = path / name
        if (sub / "config.json").is_file() or (sub / "adapter_config.json").is_file():
            return sub
    return path


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _dir_has_processor(folder: Path | None) -> bool:
    if folder is None or not folder.is_dir():
        return False
    return any((folder / name).is_file() for name in _PROCESSOR_FILES)


def _traits_from_config(
    source: str,
    config: Mapping[str, Any],
    *,
    model_dir: Path | None = None,
    blocked_run_dir: str | None = None,
) -> ModelTraits:
    text_sub = (
        config.get("text_config")
        if isinstance(config.get("text_config"), Mapping)
        else config.get("decoder")
        if isinstance(config.get("decoder"), Mapping)
        else {}
    )
    text: dict[str, Any] = {**config, **text_sub}

    raw_archs = config.get("architectures")
    architectures = (
        tuple(str(a) for a in raw_archs if isinstance(a, str))
        if isinstance(raw_archs, Sequence) and not isinstance(raw_archs, str)
        else ()
    )
    model_type_raw = text.get("model_type") or config.get("model_type")
    model_type = str(model_type_raw) if isinstance(model_type_raw, str) else None

    hidden_size = text.get("hidden_size")
    hidden_size = int(hidden_size) if isinstance(hidden_size, int) and hidden_size > 0 else None
    num_heads = text.get("num_attention_heads")
    num_heads = int(num_heads) if isinstance(num_heads, int) and num_heads > 0 else None
    num_kv_heads = text.get("num_key_value_heads")
    num_kv_heads = int(num_kv_heads) if isinstance(num_kv_heads, int) and num_kv_heads > 0 else None
    raw_head_dim = text.get("head_dim")
    if isinstance(raw_head_dim, int) and raw_head_dim > 0:
        head_dim: int | None = raw_head_dim
    elif hidden_size and num_heads and hidden_size % num_heads == 0:
        head_dim = hidden_size // num_heads
    else:
        head_dim = None

    vocab_size = text.get("vocab_size")
    vocab_size = int(vocab_size) if isinstance(vocab_size, int) and vocab_size > 0 else None

    tie_raw = text.get("tie_word_embeddings")
    tie_word_embeddings = tie_raw if isinstance(tie_raw, bool) else None

    qcfg_raw = config.get("quantization_config")
    quantization_config = dict(qcfg_raw) if isinstance(qcfg_raw, Mapping) else None
    mlx_quant_raw = config.get("quantization")
    has_mlx_quant = isinstance(mlx_quant_raw, Mapping) and (
        "bits" in mlx_quant_raw or "group_size" in mlx_quant_raw
    )

    # Determine ArtifactKind from config metadata.
    artifact_kind: ArtifactKind = "hf-16bit"
    q_method = (
        str(quantization_config.get("quant_method") or "").lower()
        if quantization_config is not None
        else ""
    )
    if q_method == "compressed-tensors":
        artifact_kind = "compressed-tensors"
    elif q_method == "torchao":
        artifact_kind = "torchao"
    elif q_method == "mlx" or (has_mlx_quant and quantization_config is None):
        artifact_kind = "mlx"
        if quantization_config is None and isinstance(mlx_quant_raw, Mapping):
            quantization_config = {"quant_method": "mlx", **mlx_quant_raw}
    elif any("eagle" in a.lower() or "draft" in a.lower() for a in architectures):
        artifact_kind = "draft-head"

    expert_count = 0
    for key in _EXPERT_COUNT_KEYS:
        val = text.get(key)
        if isinstance(val, int) and val > expert_count:
            expert_count = val
    is_moe = expert_count > 1 or (model_type is not None and "moe" in model_type.lower())

    raw_nextn = text.get("num_nextn_predict_layers")
    num_nextn = int(raw_nextn) if isinstance(raw_nextn, int) and raw_nextn > 0 else 0

    has_processor = _dir_has_processor(model_dir)
    if not has_processor and model_dir is None:
        has_processor = any(
            isinstance(config.get(k), Mapping) for k in ("vision_config", "visual_config")
        )

    is_reward_model = any(a.endswith("ForSequenceClassification") for a in architectures)

    model_type_low = (model_type or "").lower()
    is_mla = (
        (isinstance(text.get("kv_lora_rank"), int) and text["kv_lora_rank"] > 0)
        or (isinstance(text.get("qk_nope_head_dim"), int) and text["qk_nope_head_dim"] > 0)
        or (isinstance(text.get("qk_rope_head_dim"), int) and text["qk_rope_head_dim"] > 0)
        or model_type_low in _MLA_MODEL_TYPES
    )
    is_fused_qkv = (
        model_type_low in _FUSED_QKV_MODEL_TYPES
        or bool(text.get("fused_qkv"))
        or bool(text.get("multi_query"))
    )

    gguf_drops_output = (
        any(a in GGUF_DROPS_OUTPUT for a in architectures) and tie_word_embeddings is False
    )

    raw_num_layers = text.get("num_hidden_layers")
    num_hidden_layers = (
        int(raw_num_layers)
        if isinstance(raw_num_layers, int)
        and not isinstance(raw_num_layers, bool)
        and raw_num_layers > 0
        else None
    )
    raw_hidden_act = text.get("hidden_act")
    hidden_act = (
        str(raw_hidden_act).strip().lower()
        if isinstance(raw_hidden_act, str) and raw_hidden_act.strip()
        else None
    )
    raw_layer_types = text.get("layer_types")
    has_layer_types = raw_layer_types is not None
    layer_types_valid = (
        isinstance(raw_layer_types, Sequence)
        and not isinstance(raw_layer_types, (str, bytes))
        and len(raw_layer_types) > 0
        and all(isinstance(lt, str) for lt in raw_layer_types)
    )
    layer_types: tuple[str, ...] | None = (
        tuple(raw_layer_types) if layer_types_valid else None
    )
    is_hybrid = any(tok in model_type_low for tok in _HYBRID_MODEL_TYPE_TOKENS) or (
        layer_types is not None and any(lt != "full_attention" for lt in layer_types)
    )
    is_qwen_hybrid = model_type_low in {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    }
    raw_interval = text.get("full_attention_interval")
    raw_interval_invalid = raw_interval is not None and not (
        isinstance(raw_interval, int) and not isinstance(raw_interval, bool) and raw_interval >= 1
    )
    if raw_interval is None:
        effective_cfg_interval: int | None = 4 if is_qwen_hybrid else None
    elif not raw_interval_invalid:
        effective_cfg_interval = int(raw_interval)
    else:
        effective_cfg_interval = None
    full_attention_interval: int | None = effective_cfg_interval
    non_interval_hybrid = False
    if is_hybrid:
        if raw_interval_invalid:
            non_interval_hybrid = True
        elif has_layer_types:
            if (
                not layer_types_valid
                or layer_types is None
                or (num_hidden_layers is not None and len(layer_types) != num_hidden_layers)
            ):
                non_interval_hybrid = True
            else:
                from actuator.doors.convert import fixed_interval

                computed_interval = fixed_interval(layer_types)
                if (
                    computed_interval is None
                    or (
                        effective_cfg_interval is not None
                        and computed_interval != effective_cfg_interval
                    )
                    or (
                        is_qwen_hybrid
                        and not all(lt in ("full_attention", "linear_attention") for lt in layer_types)
                    )
                ):
                    non_interval_hybrid = True
                else:
                    if full_attention_interval is None:
                        full_attention_interval = computed_interval
                    non_interval_hybrid = False

    ple_raw = text.get("ple") if isinstance(text.get("ple"), Mapping) else (
        config.get("ple") if isinstance(config.get("ple"), Mapping) else None
    )
    ple_ngram_raw = (
        ple_raw.get("ngram_size") if ple_raw is not None else None
    ) or text.get("ple_ngram_size") or config.get("ple_ngram_size") or text.get("ple.ngram_size") or config.get("ple.ngram_size")
    ple_ngram_size = (
        int(ple_ngram_raw)
        if isinstance(ple_ngram_raw, int) and not isinstance(ple_ngram_raw, bool) and ple_ngram_raw > 0
        else None
    )
    has_ple_cfg = bool(ple_ngram_size is not None or text.get("ple_layer_ids") or config.get("ple_layer_ids"))

    return ModelTraits(
        source=source,
        artifact_kind=artifact_kind,
        architectures=architectures,
        model_type=model_type,
        hidden_size=hidden_size,
        head_dim=head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        tie_word_embeddings=tie_word_embeddings,
        quantization_config=quantization_config,
        is_moe=is_moe,
        num_nextn_predict_layers=num_nextn,
        has_processor=has_processor,
        is_reward_model=is_reward_model,
        is_fused_qkv=is_fused_qkv,
        is_mla=is_mla,
        gguf_drops_output=gguf_drops_output,
        blocked_run_dir=blocked_run_dir,
        vocab_size=vocab_size,
        config_loaded=True,
        num_hidden_layers=num_hidden_layers,
        has_ple=has_ple_cfg,
        ple_ngram_size=ple_ngram_size,
        hidden_act=hidden_act,
        is_hybrid=is_hybrid,
        layer_types=layer_types,
        full_attention_interval=full_attention_interval,
        non_interval_hybrid=non_interval_hybrid,
    )


def _traits_from_gguf(
    source: str,
    shard_path: Path,
    *,
    blocked_run_dir: str | None = None,
    gguf_file: str | None = None,
) -> ModelTraits:
    """Populate :class:`ModelTraits` from a local ``.gguf`` shard header (zero torch)."""
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths
    from actuator.compress._gguf_io import read_gguf_header

    shards = resolve_gguf_shard_paths(shard_path) or ((shard_path,) if shard_path.is_file() else ())
    if not shards:
        return ModelTraits(
            source=source,
            artifact_kind="gguf",
            blocked_run_dir=blocked_run_dir,
            config_loaded=False,
            gguf_file=gguf_file,
        )
    kv_map: dict[str, Any] = {}
    has_engram = False
    has_ple = False
    has_output_weight = False
    has_vision = shard_path.name.lower().startswith("mmproj")
    for shard in shards:
        try:
            hdr = read_gguf_header(shard)
        except Exception:  # noqa: BLE001
            return ModelTraits(
                source=source,
                artifact_kind="gguf",
                blocked_run_dir=blocked_run_dir,
                config_loaded=False,
                gguf_file=gguf_file,
            )
        for k, v in hdr.kv_map.items():
            kv_map.setdefault(k, v)
            k_low = k.lower()
            if k_low == "clip.has_vision_encoder":
                try:
                    if v.decode():
                        has_vision = True
                except Exception:  # noqa: BLE001
                    has_vision = True
            elif k_low.startswith("clip.vision.") or ".vision." in k_low:
                has_vision = True
        for t in hdr.tensors:
            low = t.name.lower()
            if t.name == "output.weight":
                has_output_weight = True
            if "engram" in low or "ngram_embedding" in low:
                has_engram = True
            if "per_layer_token_embd" in low or "embed_tokens_per_layer" in low:
                has_ple = True
            if low.startswith(("v.", "mm.", "visual.", "vision.")):
                has_vision = True

    def _kv_int(key: str) -> int | None:
        entry = kv_map.get(key)
        if entry is None:
            return None
        try:
            val = entry.decode()
            return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None
        except Exception:  # noqa: BLE001
            return None

    arch_entry = kv_map.get("general.architecture")
    arch = str(arch_entry.decode()).strip().lower() if arch_entry is not None else None
    n_layers = _kv_int(f"{arch}.block_count") if arch else None
    hidden = _kv_int(f"{arch}.embedding_length") if arch else None
    heads = _kv_int(f"{arch}.attention.head_count") if arch else None
    kv_heads = (_kv_int(f"{arch}.attention.head_count_kv") if arch else None) or heads
    head_dim = _kv_int(f"{arch}.attention.key_length") if arch else None
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads
    vocab = _kv_int(f"{arch}.vocab_size") if arch else None
    if vocab is None and "tokenizer.ggml.tokens" in kv_map:
        try:
            vocab = len(kv_map["tokenizer.ggml.tokens"].decode())
        except Exception:  # noqa: BLE001
            vocab = None
    n_experts = _kv_int(f"{arch}.expert_count") if arch else None
    is_moe = bool(n_experts and n_experts > 1)
    is_mla = bool(arch and ("deepseek" in arch) and _kv_int(f"{arch}.attention.kv_lora_rank"))
    if arch and f"{arch}.engram_layer_ids" in kv_map:
        has_engram = True
    if arch and f"{arch}.ple_layer_ids" in kv_map:
        has_ple = True
    gguf_ple_ngram = _kv_int(f"{arch}.ple.ngram_size") if arch else None
    if gguf_ple_ngram is None:
        gguf_ple_ngram = _kv_int("ple.ngram_size")
    if gguf_ple_ngram is not None and gguf_ple_ngram > 0:
        has_ple = True
    if arch and (arch in _GGUF_VISION_ARCH_NAMES or arch.endswith(("vl", "vision", "vlmoe"))):
        has_vision = True
    return ModelTraits(
        source=source,
        artifact_kind="gguf",
        model_type=arch,
        hidden_size=hidden,
        head_dim=head_dim,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        tie_word_embeddings=not has_output_weight,
        is_moe=is_moe,
        has_processor=has_vision,
        is_mla=is_mla,
        blocked_run_dir=blocked_run_dir,
        vocab_size=vocab,
        config_loaded=True,
        num_hidden_layers=n_layers,
        has_engram=has_engram,
        has_ple=has_ple,
        ple_ngram_size=gguf_ple_ngram,
        gguf_file=gguf_file,
    )


def inspect_model_traits(
    source: str | Path, *, allow_hub: bool = False, gguf_file: str | None = None
) -> ModelTraits:
    """Inspect model metadata from local disk, GGUF headers, or Hub ``config.json`` without importing torch."""
    raw = str(source)
    path = Path(raw).expanduser()

    # 1. Single .gguf file (existing or by extension).
    if path.suffix.lower() == ".gguf":
        blocked = _find_blocked_run_dir(path.parent) if path.parent.exists() else None
        if path.is_file():
            return _traits_from_gguf(raw, path, blocked_run_dir=blocked, gguf_file=gguf_file)
        return ModelTraits(
            source=raw,
            artifact_kind="gguf",
            blocked_run_dir=blocked,
            config_loaded=False,
            gguf_file=gguf_file,
        )

    # 2. Existing local directory (model folder, adapter folder, or Actuator run folder).
    if path.is_dir():
        blocked = _find_blocked_run_dir(path)
        resolved = _resolve_local_model_dir(path)
        if blocked is None:
            blocked = _find_blocked_run_dir(resolved)

        if gguf_file and (resolved / gguf_file).is_file():
            return _traits_from_gguf(
                raw, resolved / gguf_file, blocked_run_dir=blocked, gguf_file=gguf_file
            )

        # Directory holding .gguf files with no config.json.
        if not (resolved / "config.json").is_file() and not (
            resolved / "adapter_config.json"
        ).is_file():
            ggufs = sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
            if ggufs:
                return _traits_from_gguf(raw, ggufs[0], blocked_run_dir=blocked, gguf_file=gguf_file)

        # Unmerged PEFT adapter directory (adapter_config.json without config.json).
        if (resolved / "adapter_config.json").is_file() and not (resolved / "config.json").is_file():
            adp = _read_json_dict(resolved / "adapter_config.json") or {}
            base = adp.get("base_model_name_or_path")
            base_str = str(base) if isinstance(base, str) and base else None
            task_type = str(adp.get("task_type") or "").upper() or None
            is_reward = task_type == "SEQ_CLS"
            has_proc = _dir_has_processor(resolved)
            base_traits: ModelTraits | None = None
            if base_str:
                base_path = Path(base_str).expanduser()
                same_dir = False
                if base_path.is_dir():
                    try:
                        same_dir = base_path.resolve() == resolved.resolve()
                    except OSError:
                        same_dir = False
                if not same_dir:
                    base_traits = inspect_model_traits(base_str, allow_hub=allow_hub)
                    has_proc = has_proc or base_traits.has_processor
                    is_reward = is_reward or base_traits.is_reward_model
            return ModelTraits(
                source=raw,
                artifact_kind="peft-adapter",
                architectures=base_traits.architectures if base_traits else (),
                model_type=base_traits.model_type if base_traits else None,
                hidden_size=base_traits.hidden_size if base_traits else None,
                head_dim=base_traits.head_dim if base_traits else None,
                num_attention_heads=base_traits.num_attention_heads if base_traits else None,
                num_key_value_heads=base_traits.num_key_value_heads if base_traits else None,
                tie_word_embeddings=base_traits.tie_word_embeddings if base_traits else None,
                quantization_config=base_traits.quantization_config if base_traits else None,
                is_moe=base_traits.is_moe if base_traits else False,
                num_nextn_predict_layers=base_traits.num_nextn_predict_layers if base_traits else 0,
                has_processor=has_proc,
                is_reward_model=is_reward,
                is_fused_qkv=base_traits.is_fused_qkv if base_traits else False,
                is_mla=base_traits.is_mla if base_traits else False,
                gguf_drops_output=base_traits.gguf_drops_output if base_traits else False,
                blocked_run_dir=blocked,
                vocab_size=base_traits.vocab_size if base_traits else None,
                base_model=base_str,
                adapter_task_type=task_type,
                config_loaded=bool(base_traits and base_traits.config_loaded),
                num_hidden_layers=base_traits.num_hidden_layers if base_traits else None,
                hidden_act=base_traits.hidden_act if base_traits else None,
                is_hybrid=base_traits.is_hybrid if base_traits else False,
                layer_types=base_traits.layer_types if base_traits else None,
                full_attention_interval=base_traits.full_attention_interval if base_traits else None,
                non_interval_hybrid=base_traits.non_interval_hybrid if base_traits else False,
            )

        # Cartridge / CSPD soft-prompt bundle directory (cartridge_config.json + cartridge.safetensors).
        if (resolved / "cartridge_config.json").is_file() and (
            resolved / "cartridge.safetensors"
        ).is_file():
            cart_cfg = _read_json_dict(resolved / "cartridge_config.json") or {}
            base_str = (
                str(cart_cfg.get("base_model"))
                if isinstance(cart_cfg.get("base_model"), str) and cart_cfg.get("base_model")
                else None
            )
            hid = cart_cfg.get("hidden_size")
            return ModelTraits(
                source=raw,
                artifact_kind="cartridge-bundle",
                hidden_size=int(hid) if isinstance(hid, int) and not isinstance(hid, bool) else None,
                base_model=base_str,
                blocked_run_dir=blocked,
                config_loaded=True,
            )

        cfg = _read_json_dict(resolved / "config.json")
        if cfg is not None:
            return _traits_from_config(raw, cfg, model_dir=resolved, blocked_run_dir=blocked)

        return ModelTraits(source=raw, artifact_kind="hf-16bit", blocked_run_dir=blocked)

    # 3. Non-existent local path: do not treat as a Hub repo.
    if _looks_local_path(raw):
        return ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)

    # 4. External Hugging Face Hub ID (check local cache first; fetch only config.json if allow_hub).
    repo, revision = _split_hub_source(raw)
    if gguf_file:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached_gguf = try_to_load_from_cache(repo, gguf_file, revision=revision)
            if isinstance(cached_gguf, str) and Path(cached_gguf).is_file():
                return _traits_from_gguf(raw, Path(cached_gguf), gguf_file=gguf_file)
        except Exception:  # noqa: BLE001
            pass
        return ModelTraits(
            source=raw,
            artifact_kind="gguf",
            config_loaded=False,
            gguf_file=gguf_file,
        )
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
    except ImportError:
        if _is_offline():
            return ModelTraits(
                source=raw,
                artifact_kind="hf-16bit",
                offline_missing=True,
                offline_reason=(
                    f"Offline mode is enabled and {repo}'s config.json cannot be checked "
                    "without huggingface_hub."
                ),
            )
        return ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)

    cached: Any = None
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except Exception:
        cached = None

    if isinstance(cached, str) and Path(cached).is_file():
        cfg_path = Path(cached)
        cfg = _read_json_dict(cfg_path)
        if cfg is not None:
            return _traits_from_config(raw, cfg, model_dir=cfg_path.parent)

    if _is_offline():
        return ModelTraits(
            source=raw,
            artifact_kind="hf-16bit",
            offline_missing=True,
            offline_reason=(
                f"Offline mode is active (HF_HUB_OFFLINE/ACTUATOR_OFFLINE) and {repo}'s "
                "config.json is not in the local Hugging Face cache."
            ),
        )

    if not allow_hub:
        return ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)

    try:
        downloaded = hf_hub_download(repo, "config.json", revision=revision)
    except Exception as exc:
        return ModelTraits(
            source=raw,
            artifact_kind="hf-16bit",
            offline_missing=True,
            offline_reason=f"Could not fetch {repo}'s config.json from Hugging Face Hub ({exc}).",
        )

    cfg_path = Path(downloaded)
    cfg = _read_json_dict(cfg_path)
    if cfg is not None:
        return _traits_from_config(raw, cfg, model_dir=cfg_path.parent)
    return ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)


def _worst_state(issues: Sequence[CompatIssue]) -> CompatState:
    best: CompatState = "compatible"
    for issue in issues:
        if _STATE_RANK[issue.state] > _STATE_RANK[best]:
            best = issue.state
    return best


def _canonical_data_ref(ref: str | None) -> str | None:
    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    p = Path(text).expanduser()
    if p.exists() or text.startswith(("/", "./", "../", "~")):
        try:
            return str(p.resolve())
        except OSError:
            return str(p.absolute())
    return text


def _find_local_run_dir(source: str | None) -> Path | None:
    if not source:
        return None
    p = Path(source).expanduser()
    if not p.exists():
        return None
    try:
        resolved = p.absolute()
    except OSError:
        return None
    for folder in (resolved, resolved.parent):
        if (folder / "receipt.json").is_file():
            return folder
    return None


def _local_run_has_train_rows(source: str | None) -> bool:
    run_dir = _find_local_run_dir(source)
    if run_dir is None:
        return False
    doc = _read_json_dict(run_dir / "receipt.json") or {}
    dataset = (doc.get("run") or {}).get("dataset") if isinstance(doc.get("run"), Mapping) else None
    if not dataset:
        return False
    return Path(str(dataset)).expanduser().is_file()


def _local_run_has_unseen_split(source: str | None) -> bool:
    run_dir = _find_local_run_dir(source)
    if run_dir is None:
        return False
    doc = _read_json_dict(run_dir / "receipt.json") or {}
    dataset = (doc.get("run") or {}).get("dataset") if isinstance(doc.get("run"), Mapping) else None
    if not dataset:
        return False
    try:
        from actuator.eval import heldout

        return heldout.unseen(str(dataset)) is not None
    except Exception:
        return False


def _check_data_overlap(
    cal_raw: str | None,
    eval_raw: str | None,
    *,
    block: str,
    cal_label: str | None = None,
    eval_label: str | None = None,
) -> CompatIssue | None:
    cal_ref = _canonical_data_ref(cal_raw)
    eval_ref = _canonical_data_ref(eval_raw)
    if not cal_ref or not eval_ref:
        return None
    if cal_ref == eval_ref:
        if cal_label and eval_label:
            msg = (
                f"{cal_label} and {eval_label} both resolve to {cal_ref}; "
                "calibration data must be strictly disjoint from evaluation data."
            )
            facts: dict[str, Any] = {
                "calibration_source": cal_label,
                "eval_source": eval_label,
                "path": cal_ref,
            }
        else:
            msg = (
                f"Calibration data ({cal_ref}) and evaluation data ({eval_ref}) resolve to "
                "the exact same dataset; calibration must be strictly disjoint from verdict data."
            )
            facts = {"calibration_data": cal_ref, "eval_data": eval_ref}
        return CompatIssue(
            state="incompatible",
            code="calibration_eval_overlap",
            block=block,
            message=msg,
            remedy="Provide a separate held-out file for eval_data / --eval-data.",
            facts=facts,
        )
    cal_path = Path(cal_ref)
    eval_path = Path(eval_ref)
    if cal_path.is_file() and eval_path.is_file():
        from actuator.actuators._calibration import assert_disjoint_files

        try:
            assert_disjoint_files(cal_path, eval_path)
        except ActuatorRefusal as exc:
            return CompatIssue(
                state="incompatible",
                code="calibration_eval_overlap",
                block=block,
                message=str(exc),
                remedy="Provide a separate held-out file for eval_data / --eval-data.",
                facts=dict(exc.facts),
            )
    return None


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _resolve_host(
    machine: Machine | None,
    host_os: str | None,
    host_arch: str | None,
) -> tuple[Machine, str, str]:
    resolved_machine = machine if machine is not None else detect()
    os_name = (host_os or platform.system()).lower()
    arch_name = (host_arch or platform.machine()).lower()
    if resolved_machine.kind == "mps" and host_os is None and host_arch is None:
        os_name, arch_name = "darwin", "arm64"
    return resolved_machine, os_name, arch_name


def _normalize_kv(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


_IMAGE_COLUMN_NAMES: frozenset[str] = frozenset({"image", "images"})
_GGUF_VISION_ARCH_NAMES: frozenset[str] = frozenset(
    {
        "clip",
        "llava",
        "mllama",
        "pixtral",
        "qwen2vl",
        "qwen25vl",
        "qwen3vl",
        "qwen35vl",
        "internvl",
        "minicpmv",
        "paligemma",
        "idefics3",
    }
)


def _row_has_vision_content(row: Mapping[str, Any]) -> bool:
    """Whether a single parsed dataset row declares image columns or multimodal image parts."""
    for key in row:
        if str(key).strip().lower() in _IMAGE_COLUMN_NAMES:
            return True
    for key in ("messages", "conversations"):
        turns = row.get(key)
        if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
            continue
        for turn in turns:
            if not isinstance(turn, Mapping):
                continue
            content = turn.get("content")
            if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
                continue
            for part in content:
                if isinstance(part, Mapping):
                    ptype = str(part.get("type") or "").strip().lower()
                    if ptype in ("image", "image_url"):
                        return True
    return False


def _first_local_dataset_row(dataset: Any) -> Mapping[str, Any] | None:
    """Read only the first row of a local JSONL/JSON/CSV/TSV file (stdlib only, zero torch)."""
    if not isinstance(dataset, (str, Path)):
        return None
    raw = str(dataset).strip()
    if not raw or raw.startswith(("example:", "local:", "env:", "harbor:", "openenv:", "vf:")):
        return None
    path = Path(raw).expanduser()
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    return obj if isinstance(obj, Mapping) else None
            return None
        if suffix in (".csv", ".tsv"):
            import csv

            delim = "\t" if suffix == ".tsv" else ","
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                for row in reader:
                    return dict(row)
                if reader.fieldnames:
                    return {str(name): "" for name in reader.fieldnames if name is not None}
            return None
        if suffix == ".json":
            if path.stat().st_size > 2 * 1024 * 1024:
                return None
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, Mapping):
                return obj
            if isinstance(obj, list) and obj and isinstance(obj[0], Mapping):
                return obj[0]
            return None
    except (OSError, ValueError, TypeError):
        return None
    return None


def _has_vision_dataset(
    transform: Mapping[str, Any] | None,
    *,
    opts: Mapping[str, Any] | None = None,
    dataset_columns: Sequence[str] | None = None,
) -> bool:
    """Whether recipe/block options or a local dataset file declare vision/image training inputs."""
    o = opts or {}
    if _schema_bool(o.get("has_images")) or _schema_bool(o.get("vision")):
        return True
    raw_images = o.get("images")
    if isinstance(raw_images, bool):
        if raw_images:
            return True
    elif isinstance(raw_images, (int, float)) and raw_images > 0:
        return True
    elif (
        isinstance(raw_images, Sequence)
        and not isinstance(raw_images, (str, bytes))
        and len(raw_images) > 0
    ):
        return True

    cols = dataset_columns if dataset_columns is not None else o.get("dataset_columns")
    if isinstance(cols, Sequence) and not isinstance(cols, (str, bytes)):
        if any(str(c).strip().lower() in _IMAGE_COLUMN_NAMES for c in cols):
            return True

    tr = transform or {}
    col_map = tr.get("columns") if isinstance(tr.get("columns"), Mapping) else o.get("columns")
    if isinstance(col_map, Mapping):
        if any(str(v).strip().lower() in _IMAGE_COLUMN_NAMES for v in col_map.values()):
            return True

    dataset = tr.get("dataset") or o.get("dataset")
    row = _first_local_dataset_row(dataset)
    if row is not None and _row_has_vision_content(row):
        return True
    return False


def _resolve_explicit_use_vllm(
    *sources: Any,
    vllm_mode: Any = None,
    default_use_vllm: bool = False,
) -> bool:
    """Resolve effective ``use_vllm`` honoring explicit ``False`` over ``vllm_mode`` and defaults."""
    explicit: bool | None = None
    for val in sources:
        if val is None:
            continue
        if isinstance(val, bool):
            explicit = val
            break
        if isinstance(val, str) and val.strip().lower() in ("false", "0", "no", "off"):
            explicit = False
            break
        if _schema_bool(val):
            explicit = True
            break
    if explicit is False:
        return False
    if explicit is True:
        return True
    return bool(vllm_mode) or bool(default_use_vllm)


def _is_colocated_vllm(use_vllm: Any, vllm_mode: Any) -> bool:
    """Whether vLLM is configured to run colocated on the training GPU.

    Delegates to :func:`actuator.adapters.trl.vllm_placement.is_colocated_vllm`.
    """
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm

    return is_colocated_vllm(use_vllm, vllm_mode)


_CHECKPOINTING_KWARGS_KEYS: tuple[str, ...] = (
    "gradient_checkpointing_kwargs",
    "activation_checkpointing_kwargs",
)


def _explicit_use_reentrant_true(*sources: Any) -> bool:
    """Whether any config mapping declares an invalid or truthy ``use_reentrant`` on
    ``gradient_checkpointing_kwargs`` or its Transformers 5.26+ alias
    ``activation_checkpointing_kwargs``.

    For ``training.cpu_offload_activations: true``, both kwargs dicts (when present) must be a
    mapping (or JSON object string) whose ``use_reentrant`` value is absent, ``None``, or strict
    Python ``False``. Any non-bool value (e.g. ``1``, ``0``, ``"false"``, ``"true"``), ``True``,
    or unparseable/non-mapping value on EITHER alias is rejected.
    """
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        for key in _CHECKPOINTING_KWARGS_KEYS:
            if key not in src:
                continue
            gc_kwargs = src.get(key)
            if gc_kwargs is None:
                continue
            if isinstance(gc_kwargs, str):
                try:
                    gc_kwargs = json.loads(gc_kwargs)
                except ValueError:
                    return True
            if not isinstance(gc_kwargs, Mapping):
                return True
            if "use_reentrant" in gc_kwargs:
                val = gc_kwargs.get("use_reentrant")
                if val is not None and (not isinstance(val, bool) or val is True):
                    return True
    return False


def _check_sequential_judge_same_family(
    policy_model: Any,
    judge_model: Any,
) -> tuple[bool, str]:
    """Check whether ``judge_model`` shares a normalized model family with ``policy_model``."""
    p_str = str(policy_model or "").strip()
    j_str = str(judge_model or "").strip()
    if not p_str or not j_str:
        return False, ""
    from actuator.eval.providers import validate_judge_against_policy

    try:
        validate_judge_against_policy(
            j_str,
            p_str,
            allow_smaller_judge=True,
            context="training.sequential_judge_model",
        )
    except ActuatorRefusal as exc:
        return True, str(exc.facts.get("family") or "")
    return False, ""


def _builtin_env_is_multiturn(env_str: str) -> bool:
    """Return True when a built-in ``env:<name>`` environment declares ``multi_turn = True``."""
    low = env_str.strip().lower()
    if not low.startswith("env:"):
        return False
    from actuator.probes.envs import _REGISTRY

    factory = _REGISTRY.get(low.removeprefix("env:").strip())
    return bool(getattr(factory, "multi_turn", False))


def _has_sequential_multiturn_env(
    transform: Mapping[str, Any] | None,
    *,
    opts: Mapping[str, Any] | None = None,
    trainer_args: Mapping[str, Any] | None = None,
) -> bool:
    """Whether a recipe/block configures a multi-turn environment unsupported by stop-and-swap GRPO."""
    tr = transform or {}
    o = opts or {}
    ta = trainer_args or {}
    env_raw = tr.get("environment") or o.get("environment")
    env_str = str(env_raw).strip() if env_raw is not None else ""
    if env_str:
        if not env_str.startswith(("env:", VERIFIERS)):
            return True
        if _builtin_env_is_multiturn(env_str):
            return True
    if tr.get("environment_factory") is not None or o.get("environment_factory") is not None or ta.get("environment_factory") is not None:
        return True
    if tr.get("tools") or o.get("tools"):
        return True
    harness_val = tr.get("harness") or o.get("harness")
    if isinstance(harness_val, str) and harness_val.strip():
        return True
    return False


def _is_per_reward_normalization(*sources: Any) -> bool:
    """Whether any source requests per-reward normalization (``per_reward``/``gdpo``/``normalize_then_sum``)."""
    for src in sources:
        if src is None:
            continue
        get = src.get if isinstance(src, Mapping) else (lambda k, _s=src: getattr(_s, k, None))
        rn = get("reward_normalization")
        if isinstance(rn, str) and rn.strip().lower() in ("per_reward", "gdpo"):
            return True
        moa = get("multi_objective_aggregation")
        if isinstance(moa, str) and moa.strip().lower() == "normalize_then_sum":
            return True
    return False


def _norm_artifact_kind(kind: Any) -> str:
    """Canonicalize artifact kind spellings (e.g. ``cartridge_bundle`` -> ``cartridge-bundle``)."""
    return str(kind or "").strip().lower().replace("_", "-")


def _coerce_sampling_number(raw: Any) -> tuple[float | None, bool]:
    """Coerce numeric or quoted numeric sampling controls; return ``(value, is_invalid)``."""
    if raw is None:
        return None, False
    if isinstance(raw, bool):
        return None, True
    if isinstance(raw, (int, float)):
        val = float(raw)
        return (val, False) if math.isfinite(val) else (None, True)
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() in ("none", "null"):
            return None, False
        try:
            val = float(s)
        except ValueError:
            return None, True
        return (val, False) if math.isfinite(val) else (None, True)
    return None, True


def _streamed_gguf_non_neutral_sampling(*sources: Any) -> dict[str, Any]:
    """Return any non-neutral or invalid sampling controls unsupported by temperature-only streamed GGUF GRPO."""
    bad: dict[str, Any] = {}
    for src in sources:
        if src is None:
            continue
        get = src.get if isinstance(src, Mapping) else (lambda k, _s=src: getattr(_s, k, None))
        top_k = get("top_k")
        tk_val, tk_bad = _coerce_sampling_number(top_k)
        if tk_bad or (tk_val is not None and abs(tk_val) > 1e-9):
            bad.setdefault("top_k", top_k)
        top_p = get("top_p")
        tp_val, tp_bad = _coerce_sampling_number(top_p)
        if tp_bad or (tp_val is not None and abs(tp_val - 1.0) > 1e-9):
            bad.setdefault("top_p", top_p)
        min_p = get("min_p")
        mp_val, mp_bad = _coerce_sampling_number(min_p)
        if mp_bad or (mp_val is not None and abs(mp_val) > 1e-9):
            bad.setdefault("min_p", min_p)
        for rp_key in ("repetition_penalty", "repeat_penalty"):
            rp = get(rp_key)
            rp_val, rp_bad = _coerce_sampling_number(rp)
            if rp_bad or (rp_val is not None and abs(rp_val - 1.0) > 1e-9):
                bad.setdefault(rp_key, rp)
    return bad


def _has_sequential_eval_selection(
    training_map: Mapping[str, Any] | None,
    *,
    raw_training: Any = None,
    opts: Mapping[str, Any] | None = None,
    trainer_args: Mapping[str, Any] | None = None,
) -> bool:
    """Whether ``select_best``, ``early_stop``, ``early_stopping_patience``, or ``load_best_model_at_end`` is requested."""
    tr = training_map or {}
    o = opts or {}
    ta = trainer_args or {}
    select_best = (
        _attr(raw_training, "select_best")
        if raw_training is not None and _attr(raw_training, "select_best") is not None
        else (o.get("select_best") if o.get("select_best") is not None else tr.get("select_best"))
    )
    if _schema_bool(select_best):
        return True
    if _schema_bool(o.get("early_stop")) or _schema_bool(tr.get("early_stop")):
        return True
    patience = (
        _attr(raw_training, "early_stopping_patience")
        if raw_training is not None and _attr(raw_training, "early_stopping_patience") is not None
        else (
            o.get("early_stopping_patience")
            if o.get("early_stopping_patience") is not None
            else tr.get("early_stopping_patience")
        )
    )
    if patience is not None:
        return True
    if (
        _schema_bool(ta.get("load_best_model_at_end"))
        or _schema_bool(o.get("load_best_model_at_end"))
        or _schema_bool(tr.get("load_best_model_at_end"))
    ):
        return True
    return False


def _has_sequential_adaptive_entropy(*sources: Any) -> bool:
    """Whether any mapping requests TRL's ``use_adaptive_entropy`` / ``adaptive_entropy``."""
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        if _schema_bool(src.get("use_adaptive_entropy")) or _schema_bool(src.get("adaptive_entropy")):
            return True
    return False


def _gguf_uses_k_quants(quant_spec: Any, target_vram: Any, max_kld: Any) -> bool:
    if target_vram is not None or max_kld is not None:
        return True
    if quant_spec is None:
        return True  # default GGUF export is q4_k_m
    if isinstance(quant_spec, str):
        items = [part.strip() for part in quant_spec.split(",") if part.strip()]
    elif isinstance(quant_spec, Sequence):
        items = [str(part).strip() for part in quant_spec if str(part).strip()]
    else:
        return False
    return any(_GGUF_K_QUANT_RE.match(item) for item in items)


def _read_cartridge_tokenizer_fingerprint(raw_cartridge: Any) -> str | None:
    if isinstance(raw_cartridge, Mapping):
        fp = raw_cartridge.get("tokenizer_fingerprint")
        if isinstance(fp, str) and fp.strip():
            return fp.strip()
        for key in ("bundle_dir", "path", "cartridge_path", "dir"):
            sub = raw_cartridge.get(key)
            if isinstance(sub, (str, Path)) and str(sub).strip():
                return _read_cartridge_tokenizer_fingerprint(sub)
        return None
    if isinstance(raw_cartridge, (str, Path)):
        folder = Path(str(raw_cartridge)).expanduser()
        cfg_file = folder / "cartridge_config.json" if folder.is_dir() else folder
        if cfg_file.is_file():
            doc = _read_json_dict(cfg_file)
            if isinstance(doc, Mapping):
                fp = doc.get("tokenizer_fingerprint")
                if isinstance(fp, str) and fp.strip():
                    return fp.strip()
    return None


def _collect_vocab_adapt_findings(
    *,
    vocab_adapt: Any,
    is_gguf: bool = False,
    engine: str | None = None,
    quantization: str | None = None,
    gpus: int = 1,
    fsdp_enabled: bool = False,
    distributed: bool = False,
    export_mode: str | None = None,
    has_hashed_ple: bool = False,
    ple_ngram_size: int | None = None,
    use_vllm: bool = False,
    vllm_mode: str | None = None,
    transform_kind: str | None = None,
    teacher_model_kind: str | None = None,
    distill_teacher_source: str | None = None,
    cartridge_present: bool = False,
    cartridge_tokenizer_fingerprint: str | None = None,
    adapted_tokenizer_fingerprint: str | None = None,
    after_stage: str | None = None,
    has_prior_train: bool = False,
    tokenizer_source: str | None = None,
    tokenizer_type: str | None = None,
    init_adapter_path: str | None = None,
    safety_audit: bool = False,
    epistemic: bool = False,
    has_lora: bool | None = None,
    optim: str | None = None,
    route_flagged: bool = False,
) -> list[tuple[str, str, str, str, dict[str, Any]]]:
    """Return ``[(code, block_b, message, remedy, facts), ...]`` for all v1 ``vocab_adapt`` refusals."""
    if vocab_adapt is None or vocab_adapt is False:
        return []
    va_map = _as_mapping(vocab_adapt) if not isinstance(vocab_adapt, bool) else {}
    out: list[tuple[str, str, str, str, dict[str, Any]]] = []

    # 1. Packed GGUF base
    if is_gguf:
        out.append(
            (
                "vocab_adapt_gguf_incompatible",
                "gguf",
                "`vocab_adapt` requires a 16-bit Hugging Face base model and cannot run on a packed GGUF base.",
                "Use a 16-bit Hugging Face checkpoint with `vocab_adapt` (then export to GGUF after merging).",
                {"is_gguf": True},
            )
        )

    # 2. Unsupported engines (mlx, unsloth)
    eng = str(engine or "").strip().lower()
    if eng in ("mlx", "unsloth"):
        out.append(
            (
                "vocab_adapt_engine_unsupported",
                eng,
                f"`vocab_adapt` is not supported on `training.engine: {eng}`; v1 requires the 1-GPU PyTorch engine (`actuator` or `trl`).",
                "Set `training.engine: actuator` (or `trl`) to use `vocab_adapt`.",
                {"engine": eng},
            )
        )

    # 3. 4-bit quantization (nf4 / affine4)
    quant = str(quantization or "").strip().lower()
    if quant in ("nf4", "affine4"):
        out.append(
            (
                "vocab_adapt_quantization_incompatible",
                quant,
                f"`vocab_adapt` cannot combine with 4-bit quantization (`quantization: {quant}`) in v1 because 4-bit fresh-process merge replay is deferred to v2.",
                "Remove `quantization` to train 16-bit LoRA (`modules_to_save`) or 16-bit full fine-tuning with `vocab_adapt`.",
                {"quantization": quant},
            )
        )

    # 4. Multi-GPU / DDP / FSDP2
    if gpus > 1 or fsdp_enabled or distributed:
        out.append(
            (
                "vocab_adapt_multigpu_incompatible",
                "multi_gpu",
                f"`vocab_adapt` requires a single GPU in v1 and cannot run with multi-GPU DDP/FSDP2 (gpus={gpus}, fsdp={fsdp_enabled}).",
                "Run `vocab_adapt` on 1 GPU without FSDP2/DDP.",
                {"gpus": gpus, "fsdp_enabled": fsdp_enabled, "distributed": distributed},
            )
        )

    # 5. export_mode != "merged"
    exp = str(export_mode or "adapter").strip().lower()
    if exp != "merged":
        out.append(
            (
                "vocab_adapt_requires_merged_export",
                f"export:{exp}",
                f"`vocab_adapt` requires `export_mode: merged` in v1 (got {exp!r}) so resized embeddings and the adapted tokenizer ship as a standalone 16-bit Hugging Face model.",
                "Set `export_mode: merged` (or `export: {format: merged}`).",
                {"export_mode": exp},
            )
        )

    # 6. Hashed n-gram PLE architectures
    ple_bad = bool(has_hashed_ple) or (
        isinstance(ple_ngram_size, (int, float))
        and not isinstance(ple_ngram_size, bool)
        and ple_ngram_size > 0
    )
    if ple_bad:
        out.append(
            (
                "vocab_adapt_hashed_ple_incompatible",
                "ple",
                "`vocab_adapt` is incompatible with hashed n-gram per-layer embedding (PLE) architectures (`ple.ngram_size`).",
                "Omit `vocab_adapt` on models that use hashed n-gram per-layer embeddings.",
                {"has_hashed_ple": True, "ple_ngram_size": ple_ngram_size},
            )
        )

    # 7. vLLM rollouts / serving
    if use_vllm or (vllm_mode is not None and str(vllm_mode).strip() != ""):
        out.append(
            (
                "vocab_adapt_vllm_incompatible",
                "vllm",
                "`vocab_adapt` cannot combine with `training.use_vllm: true` or `training.vllm_mode` because vLLM cannot sync dynamically resized embedding tables in v1.",
                "Set `training.use_vllm: false` and omit `training.vllm_mode`.",
                {"use_vllm": bool(use_vllm), "vllm_mode": vllm_mode},
            )
        )

    # 8. self_distill with EMA teacher (reads teacher_model_kind first; explicit base/live is not EMA)
    kind_norm = str(transform_kind or "").strip().lower().replace("-", "_")
    raw_teacher_kind = (
        teacher_model_kind
        if teacher_model_kind is not None and str(teacher_model_kind).strip() != ""
        else distill_teacher_source
    )
    teacher_src = str(raw_teacher_kind or "ema").strip().lower()
    if kind_norm in ("self_distill", "sdft", "opsd", "sdpo") and teacher_src == "ema":
        out.append(
            (
                "vocab_adapt_self_distill_ema_incompatible",
                "self_distill_ema",
                "`vocab_adapt` cannot combine with `transform.kind: self_distill` using an EMA teacher because resized vocabularies diverge from the base EMA reference.",
                "Run `vocab_adapt` with `transform.kind: sft` (then chain downstream stages on the merged adapted model).",
                {"transform_kind": kind_norm, "teacher_model_kind": teacher_src},
            )
        )

    # 8b. v1 transform allowlist: SFT only (refuses dpo/kto/orpo/grpo/circuit_breaker/es/embed/rerank/reward/distill/self_distill)
    if kind_norm and kind_norm not in ("sft", "cartridge"):
        out.append(
            (
                "vocab_adapt_transform_unsupported",
                f"transform:{kind_norm}",
                f"`vocab_adapt` supports only `transform.kind: sft` in v1 (got {kind_norm!r}). "
                "Running vocabulary adaptation directly on preference, RL, distillation, circuit-breaker, ES, or embedding transforms would break reference models or silently skip embedding resizing.",
                "Run `vocab_adapt` in an SFT stage with `export_mode: merged`, then pass the merged 16-bit checkpoint into downstream DPO/GRPO/other stages.",
                {"transform_kind": kind_norm},
            )
        )

    # 8c. init_adapter_path continuation leaves new embeddings frozen
    if init_adapter_path is not None and str(init_adapter_path).strip():
        out.append(
            (
                "vocab_adapt_init_adapter_incompatible",
                "init_adapter_path",
                "`vocab_adapt` cannot combine with `transform.init_adapter_path` because linear-only adapter continuation leaves newly resized embedding rows frozen.",
                "Merge the prior adapter first (or drop `transform.init_adapter_path`), then run `vocab_adapt` with `export_mode: merged`.",
                {"init_adapter_path": str(init_adapter_path)},
            )
        )

    # 8d. safety_audit / epistemic pre-resize baseline not yet wired for vocab_adapt
    if safety_audit or epistemic:
        flags = [name for name, on in (("safety_audit", safety_audit), ("epistemic", epistemic)) if on]
        out.append(
            (
                "vocab_adapt_safety_epistemic_incompatible",
                "+".join(flags),
                f"`vocab_adapt` cannot combine with {', '.join(flags)} in v1 because pre-resize safety/epistemic baseline capture is not yet wired (scoring the base arm after resizing would misreport the baseline).",
                "Disable `safety_audit`/`epistemic` during the `vocab_adapt` SFT run and run safety/epistemic evaluation afterward against the untouched base and merged adapted models.",
                {"safety_audit": bool(safety_audit), "epistemic": bool(epistemic)},
            )
        )

    # 8e. embedding_training enforcement (modules_to_save vs full + actgra)
    emb_train = str(va_map.get("embedding_training") or "modules_to_save").strip().lower()
    optim_norm = str(optim or "").strip().lower()
    if emb_train == "modules_to_save" and has_lora is False:
        out.append(
            (
                "vocab_adapt_embedding_training_requires_lora",
                "embedding_training:modules_to_save",
                "`vocab_adapt.embedding_training: modules_to_save` requires a `lora:` configuration, but none was provided.",
                "Add a `lora:` block or set `vocab_adapt.embedding_training: full` for full fine-tuning.",
                {"embedding_training": emb_train, "has_lora": False},
            )
        )
    elif emb_train == "full":
        if has_lora is True:
            out.append(
                (
                    "vocab_adapt_embedding_training_full_conflicts_lora",
                    "embedding_training:full",
                    "`vocab_adapt.embedding_training: full` requires full fine-tuning (`lora: null`), but a `lora:` block is configured.",
                    "Remove `lora:` for full fine-tuning or set `vocab_adapt.embedding_training: modules_to_save`.",
                    {"embedding_training": emb_train, "has_lora": True},
                )
            )
        if optim_norm == "actgra":
            out.append(
                (
                    "vocab_adapt_full_actgra_incompatible",
                    "optim:actgra",
                    "`vocab_adapt.embedding_training: full` cannot combine with `training.optim: actgra` because ActGRA freezes embedding parameters.",
                    "Use a standard optimizer (such as `adamw_torch` or `adamw_8bit`) when training resized embeddings with `embedding_training: full`.",
                    {"embedding_training": emb_train, "optim": optim_norm},
                )
            )

    # 8f. Gradient routing (GRAFT / training.route_flagged) freezes embeddings even under full fine-tuning
    if route_flagged:
        out.append(
            (
                "vocab_adapt_graft_incompatible",
                "training:route_flagged",
                "`vocab_adapt` cannot combine with `training.route_flagged` (GRAFT) because GRAFT freezes embedding parameters even under `embedding_training: full`.",
                "Remove `training.route_flagged` when using `vocab_adapt` (or merge the adapted model first and run GRAFT in a subsequent stage).",
                {"route_flagged": True},
            )
        )

    # 9. Composing with an existing cartridge whose tokenizer_fingerprint mismatches
    cart_mismatch = False
    if cartridge_tokenizer_fingerprint is not None:
        if (
            adapted_tokenizer_fingerprint is None
            or cartridge_tokenizer_fingerprint != adapted_tokenizer_fingerprint
        ):
            cart_mismatch = True
    elif cartridge_present or kind_norm == "cartridge":
        cart_mismatch = True
    if cart_mismatch:
        out.append(
            (
                "vocab_adapt_cartridge_fingerprint_mismatch",
                "cartridge",
                "`vocab_adapt` alters the tokenizer fingerprint and cannot compose with an existing soft-prompt cartridge whose `tokenizer_fingerprint` does not match the adapted tokenizer.",
                "Remove `vocab_adapt` when loading an existing cartridge, or re-train the cartridge on the merged adapted model.",
                {
                    "cartridge_tokenizer_fingerprint": cartridge_tokenizer_fingerprint,
                    "adapted_tokenizer_fingerprint": adapted_tokenizer_fingerprint,
                },
            )
        )

    # 10. Placement after core_train, merge_base, or quantize
    bad_prior_stages = {
        "core_train",
        "train",
        "sft",
        "dpo",
        "grpo",
        "merge_base",
        "merge_adapter",
        "merge",
        "quantize",
        "quantize_gguf",
        "dynamic_gguf",
        "quantize_vllm",
        "quantize_torchao",
        "quantize_mlx",
    }
    after_norm = str(after_stage or "").strip().lower().replace("-", "_")
    if has_prior_train or after_norm in bad_prior_stages:
        out.append(
            (
                "vocab_adapt_stage_order_invalid",
                after_norm or "core_train",
                f"`vocab_adapt` must run before `core_train`, `merge_base`, and `quantize` (cannot be placed after {after_norm or 'core_train'!r}).",
                "Declare `vocab_adapt` on the training recipe so it runs strictly after untouched-base baseline evaluation and before training.",
                {"after_stage": after_norm or "core_train", "has_prior_train": bool(has_prior_train)},
            )
        )

    # 11. expand_k > 0 on non-BPE base tokenizer
    raw_expand_k = va_map.get("expand_k", 0)
    expand_k_val = (
        int(raw_expand_k)
        if isinstance(raw_expand_k, int) and not isinstance(raw_expand_k, bool)
        else 0
    )
    if expand_k_val > 0:
        detected_tok = str(tokenizer_type or "").strip() or None
        if detected_tok is None and tokenizer_source:
            from actuator.compress.vocab_adapt import inspect_tokenizer_model_type

            detected_tok = inspect_tokenizer_model_type(tokenizer_source, allow_hub=False)
        if detected_tok is not None and detected_tok != "BPE":
            out.append(
                (
                    "vocab_adapt_non_bpe_tokenizer",
                    f"tokenizer:{detected_tok}",
                    f"`vocab_adapt.expand_k={expand_k_val}` requires a fast BPE base tokenizer (`model.type == 'BPE'`), but detected {detected_tok!r}.",
                    "Set `vocab_adapt.expand_k: 0` and use explicit `add_tokens`/`add_special_tokens`, or use a BPE base tokenizer.",
                    {"expand_k": expand_k_val, "detected_tokenizer_type": detected_tok},
                )
            )

    return out


def validate_block(
    block: str,
    traits: ModelTraits,
    *,
    options: Mapping[str, Any] | None = None,
    machine: Machine | None = None,
    export_anyway: bool = False,
    calibration_data: str | None = None,
    eval_data: str | None = None,
    host_os: str | None = None,
    host_arch: str | None = None,
    has_reference_16bit: bool = False,
    basis_rotated: bool = False,
    embeddings_untied: bool = False,
    experts_pruned: bool = False,
    last_export_runtime: str | None = None,
    last_export_kv_quant: str | None = None,
    require_data: bool = True,
    has_prior_train: bool = False,
    allow_unavailable: bool = False,
) -> CompatReport:
    """Validate one block against model traits, options, hardware, and pipeline state."""
    if block not in BLOCKS:
        issue = CompatIssue(
            state="incompatible",
            code="unknown_block",
            block=block,
            message=f"Unknown block {block!r}.",
            remedy=f"Use one of the registered blocks: {', '.join(sorted(BLOCKS))}.",
            facts={"block": block, "known_blocks": sorted(BLOCKS)},
        )
        return CompatReport(state="incompatible", issues=(issue,))

    contract = BLOCKS[block]
    opts = dict(options or {})
    resolved_machine, os_name, arch_name = _resolve_host(machine, host_os, host_arch)
    issues: list[CompatIssue] = []

    if block in UNAVAILABLE_BLOCKS and not allow_unavailable:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="unsupported_stage",
                block=block,
                message=f"Stage `{block}` is not yet available in this release.",
                remedy=f"Remove `{block}` from the pipeline recipe or supply a custom stage executor.",
                facts={"block": block},
            )
        )

    # 0. Offline missing Hub config check.
    if traits.offline_missing:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="offline_missing",
                block=block,
                message=traits.offline_reason or f"{traits.source} is unavailable offline.",
                remedy="Connect to the network and disable HF_HUB_OFFLINE/ACTUATOR_OFFLINE, "
                "or point to a locally cached model directory.",
                facts={"source": traits.source},
            )
        )

    # 1. Ship-Gate blocked check.
    if traits.blocked_run_dir and contract.requires_unblocked_gate and not export_anyway:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="ship_gate_blocked",
                block=block,
                message=(
                    f"The Ship-Gate of run {traits.blocked_run_dir} blocked its export, so "
                    f"{block} refuses to consume {traits.source}."
                ),
                remedy=(
                    f"Inspect the verdict with `actuator explain {traits.blocked_run_dir}` or "
                    "pass --export-anyway / export_anyway=True."
                ),
                facts={"blocked_run_dir": traits.blocked_run_dir, "source": traits.source},
            )
        )

    # 2. Calibration vs eval disjointness check (path equality + row-level overlap on disk).
    overlap_issue = _check_data_overlap(
        calibration_data or opts.get("calibration_data"),
        eval_data or opts.get("eval_data") or opts.get("data"),
        block=block,
    )
    if overlap_issue is not None:
        issues.append(overlap_issue)

    # 3. Artifact handoff check (canonicalize underscore/hyphen spellings before comparing).
    norm_received_kind = _norm_artifact_kind(traits.artifact_kind)
    norm_accepted_kinds = {_norm_artifact_kind(a) for a in contract.accepts}
    if norm_received_kind not in norm_accepted_kinds:
        if norm_received_kind == "peft-adapter" and "hf-16bit" in norm_accepted_kinds:
            remedy = (
                "Insert a `merge` stage (or run `actuator export <adapter> --merged`) to fold the "
                f"LoRA adapter into 16-bit weights before `{block}`."
            )
            code = "unmerged_adapter"
        elif block == "recover-eora":
            remedy = (
                "Run `export` with `runtime: vllm` first so `recover-eora` receives a "
                "compressed-tensors checkpoint paired with a 16-bit HF reference."
            )
            code = "artifact_kind_mismatch"
        elif block == "surgery":
            remedy = "Run surgery on 16-bit HF weights before export."
            code = "surgery_on_quantized_weights"
        elif block == "convert":
            remedy = (
                "Architecture conversion requires unquantized 16-bit Hugging Face weights "
                "(BF16/FP16/FP32). Run `convert` before quantization or export."
            )
            code = "compat_conflict"
        elif block == "draft-head":
            remedy = (
                "Provide a 16-bit Hugging Face model directory (not a .gguf file) as the "
                "reference model for `draft-head`."
            )
            code = "artifact_kind_mismatch"
        elif norm_received_kind == "cartridge-bundle" and block in {
            "export-gguf",
            "export-lora-gguf",
            "export-vllm",
            "export-mlx",
            "export-torchao",
        }:
            remedy = (
                "Soft-prompt cartridge bundles support Hugging Face inputs_embeds serving only "
                "(load with `actuator.load_cartridge(bundle_dir).prepare_inputs_embeds(model, input_ids)`). "
                "GGUF, Ollama, MLX, vLLM, and TorchAO exports are not supported for soft-prompt cartridges."
            )
            code = "cartridge_unsupported_target"
        else:
            remedy = (
                f"`{block}` accepts {sorted(contract.accepts)}; run it on a 16-bit HF checkpoint "
                f"before converting to {traits.artifact_kind}."
            )
            code = "artifact_kind_mismatch"
        issues.append(
            CompatIssue(
                state="incompatible",
                code=code,
                block=block,
                message=(
                    f"`{block}` accepts {sorted(contract.accepts)} artifacts, but received "
                    f"{traits.artifact_kind!r}."
                ),
                remedy=remedy,
                facts={
                    "received": traits.artifact_kind,
                    "accepted": sorted(contract.accepts),
                },
            )
        )

    # 4. Reward model & vision-processor guards on text-only exporters & transforms.
    text_only_blocks = {
        "export-gguf",
        "export-vllm",
        "export-mlx",
        "export-torchao",
        "convert",
        "rotate",
        "prune",
        "draft-head",
        "compress-search",
    }
    if traits.is_reward_model and block in text_only_blocks:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="model_unsupported",
                block=block,
                message=(
                    f"{traits.source} is a sequence-classification reward model, which is not "
                    f"supported by `{block}`."
                ),
                remedy="Use the reward model directly with GRPO (`rm:<path>`) or export its adapter.",
                facts={"architectures": list(traits.architectures), "task_type": traits.adapter_task_type},
            )
        )

    if traits.has_processor and block in {
        "export-gguf",
        "export-vllm",
        "export-mlx",
        "export-torchao",
        "convert",
        "compress-search",
    }:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="images_unsupported",
                block=block,
                message=(
                    f"{traits.source} holds a vision/multimodal processor, and `{block}` exports "
                    "text-only weights without the image processor."
                ),
                remedy="Serve the merged multimodal checkpoint in transformers or export its adapter.",
                facts={"source": traits.source},
            )
        )

    # 5. Hardware OS / architecture / SM host gates.
    if "darwin-arm64" in contract.allowed_hosts and not (
        resolved_machine.kind == "mps" or (os_name == "darwin" and arch_name == "arm64")
    ):
        issues.append(
            CompatIssue(
                state="incompatible",
                code="engine_unavailable",
                block=block,
                message=(
                    f"`{block}` requires an Apple Silicon Mac (Darwin arm64 / MPS), "
                    f"not {os_name}/{arch_name} ({resolved_machine.kind})."
                ),
                remedy="Run on an Apple Silicon Mac, or use `export-gguf` or `export-vllm` instead.",
                facts={"host_os": os_name, "host_arch": arch_name, "machine_kind": resolved_machine.kind},
            )
        )

    if "linux-x86_64" in contract.allowed_hosts and not (
        os_name == "linux" and arch_name in {"x86_64", "amd64"}
    ):
        issues.append(
            CompatIssue(
                state="incompatible",
                code="engine_unavailable",
                block=block,
                message=(
                    f"`{block}` requires Linux x86_64, not {os_name}/{arch_name}."
                ),
                remedy="Run on a Linux x86_64 machine, or export to `gguf` or `mlx` on this host.",
                facts={"host_os": os_name, "host_arch": arch_name},
            )
        )

    if "linux-cuda" in contract.allowed_hosts and not (
        os_name == "linux" and resolved_machine.kind == "cuda"
    ):
        issues.append(
            CompatIssue(
                state="incompatible",
                code="engine_unavailable",
                block=block,
                message=(
                    f"`{block}` (SpecForge) requires Linux with an NVIDIA CUDA GPU, "
                    f"not {os_name}/{resolved_machine.kind}."
                ),
                remedy="Run `draft-head` on a Linux host with an NVIDIA CUDA GPU.",
                facts={"host_os": os_name, "machine_kind": resolved_machine.kind},
            )
        )

    # 6. Per-block specialized rules.
    sm = resolved_machine.min_compute_cap_sm

    if block == "train":
        quant = opts.get("quantization")
        qat = opts.get("qat_scheme")
        engine = opts.get("engine")
        transform_opt = opts.get("transform")
        if isinstance(transform_opt, Mapping) and transform_opt:
            raw_method = transform_opt.get("kind") or opts.get("method") or opts.get("kind") or "sft"
        else:
            raw_method = opts.get("method") or opts.get("kind") or "sft"
        method = str(raw_method).strip().lower()
        if method == "circuit-breaker":
            method = "circuit_breaker"
        training_cfg = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
        control_cfg = opts.get("control") if isinstance(opts.get("control"), Mapping) else {}
        transform_cfg = opts.get("transform") if isinstance(opts.get("transform"), Mapping) else {}
        trainer_args = opts.get("trainer_args") if isinstance(opts.get("trainer_args"), Mapping) else {}
        engine_args = opts.get("engine_args") if isinstance(opts.get("engine_args"), Mapping) else {}
        route_flagged = (
            opts.get("route_flagged")
            or training_cfg.get("route_flagged")
            or control_cfg.get("route_flagged")
            or transform_cfg.get("route_flagged")
        )
        uses_graft = bool(route_flagged)
        lora_opt = opts.get("lora")
        lora_args = opts.get("lora_args")
        uses_lora = (
            lora_opt is True
            or (isinstance(lora_opt, Mapping) and bool(lora_opt))
            or (isinstance(lora_args, Mapping) and bool(lora_args))
        )
        uses_mlx = engine == "mlx" or quant == "affine4"

        qat_warmup = opts.get("qat_warmup_steps")
        if qat_warmup is None and isinstance(training_cfg, Mapping):
            qat_warmup = training_cfg.get("qat_warmup_steps")
        fp8_train = opts.get("fp8_training")
        if fp8_train is None and isinstance(training_cfg, Mapping):
            fp8_train = training_cfg.get("fp8_training")
        offload_layers_opt = (
            opts.get("offload_layers")
            if opts.get("offload_layers") is not None
            else training_cfg.get("offload_layers")
        )
        cpu_offload_act_opt = bool(
            opts.get("cpu_offload_activations")
            if opts.get("cpu_offload_activations") is not None
            else training_cfg.get("cpu_offload_activations")
        )
        grad_ckpt_opt = (
            opts.get("gradient_checkpointing")
            if "gradient_checkpointing" in opts
            else training_cfg.get("gradient_checkpointing")
        )
        export_dict = opts.get("export") if isinstance(opts.get("export"), Mapping) else {}
        export_mode_opt = str(
            opts.get("export_mode") or export_dict.get("format") or ""
        ).strip().lower()
        vllm_mode_opt = (
            opts.get("vllm_mode")
            if opts.get("vllm_mode") is not None
            else (
                training_cfg.get("vllm_mode")
                if training_cfg.get("vllm_mode") is not None
                else (
                    trainer_args.get("vllm_mode")
                    if trainer_args.get("vllm_mode") is not None
                    else ("async" if method == "mopd" else None)
                )
            )
        )
        use_vllm_opt = _resolve_explicit_use_vllm(
            opts.get("use_vllm"),
            training_cfg.get("use_vllm"),
            trainer_args.get("use_vllm"),
            engine_args.get("use_vllm"),
            opts.get("vllm"),
            vllm_mode=vllm_mode_opt,
            default_use_vllm=(method == "mopd"),
        )

        from actuator.recipes.schema import offload_layers_active as _offload_active

        va_opt = opts.get("vocab_adapt")
        if va_opt is not None and va_opt is not False:
            va_gpus = int(
                _as_int(opts.get("gpus") or training_cfg.get("gpus") or os.environ.get("WORLD_SIZE"))
                or 1
            )
            va_fsdp = bool(
                opts.get("fsdp")
                or training_cfg.get("fsdp")
                or trainer_args.get("fsdp")
                or trainer_args.get("fsdp_config")
                or os.environ.get("ACCELERATE_USE_FSDP")
                or os.environ.get("FSDP_SHARDING_STRATEGY")
            )
            va_exp = (
                export_dict.get("format")
                or opts.get("export_mode")
                or opts.get("export_format")
                or "adapter"
            )
            va_cart_fp = opts.get("cartridge_tokenizer_fingerprint") or _read_cartridge_tokenizer_fingerprint(
                opts.get("cartridge")
            )
            va_has_lora: bool | None = (
                (opts.get("lora") is not None and opts.get("lora") is not False)
                if "lora" in opts
                else None
            )
            va_eval_opt = opts.get("evaluation") if isinstance(opts.get("evaluation"), Mapping) else {}
            va_canary_opt = va_eval_opt.get("canary") or opts.get("canary") or ()
            va_canary_set = (
                {str(va_canary_opt).strip().lower()}
                if isinstance(va_canary_opt, str)
                else {str(c).strip().lower() for c in va_canary_opt}
                if isinstance(va_canary_opt, Sequence)
                else set()
            )
            for code, _block_b, msg, rem, facts in _collect_vocab_adapt_findings(
                vocab_adapt=va_opt,
                is_gguf=bool(traits.artifact_kind == "gguf" or opts.get("is_gguf") or training_cfg.get("gguf_packed") is True),
                engine=engine or training_cfg.get("engine"),
                quantization=opts.get("quantization"),
                gpus=va_gpus,
                fsdp_enabled=va_fsdp,
                distributed=bool(opts.get("distributed") or training_cfg.get("distributed")),
                export_mode=str(va_exp),
                has_hashed_ple=bool(traits.has_ple or opts.get("has_hashed_ple")),
                ple_ngram_size=opts.get("ple_ngram_size") if opts.get("ple_ngram_size") is not None else traits.ple_ngram_size,
                use_vllm=bool(use_vllm_opt),
                vllm_mode=vllm_mode_opt,
                transform_kind=method,
                teacher_model_kind=opts.get("teacher_model_kind") or training_cfg.get("teacher_model_kind"),
                distill_teacher_source=opts.get("distill_teacher_source") or training_cfg.get("distill_teacher_source"),
                cartridge_present=bool(opts.get("cartridge") or method == "cartridge"),
                cartridge_tokenizer_fingerprint=va_cart_fp,
                adapted_tokenizer_fingerprint=opts.get("adapted_tokenizer_fingerprint"),
                after_stage=opts.get("after_stage"),
                has_prior_train=has_prior_train,
                tokenizer_source=opts.get("tokenizer") or traits.source,
                tokenizer_type=opts.get("tokenizer_type"),
                init_adapter_path=opts.get("init_adapter_path") or opts.get("init_adapter"),
                safety_audit=bool(
                    opts.get("safety_audit")
                    or va_eval_opt.get("safety_audit")
                    or ("safety" in va_canary_set)
                ),
                epistemic=bool(
                    opts.get("epistemic")
                    or va_eval_opt.get("epistemic")
                    or ("science" in va_canary_set)
                ),
                has_lora=va_has_lora,
                optim=opts.get("optim") or training_cfg.get("optim"),
                route_flagged=uses_graft,
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code=code,
                        block=block,
                        message=msg,
                        remedy=rem,
                        facts=facts,
                    )
                )

        if method == "cartridge":
            from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

            exp_ollama_opt = bool(export_dict.get("ollama") or opts.get("ollama"))
            bad_cart_targets = unsupported_cartridge_export_targets(
                opts.get("export_mode"),
                opts.get("format"),
                opts.get("export_format"),
                export_dict.get("format"),
                export_dict.get("export_format"),
                ollama=exp_ollama_opt,
            )
            if bad_cart_targets:
                bad_tgt = bad_cart_targets[0]
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="cartridge_unsupported_target",
                        block=block,
                        message=(
                            f"`transform.kind: cartridge` does not support export/serving target "
                            f"{bad_tgt!r}; soft-prompt cartridges support Hugging Face inputs_embeds "
                            "serving only."
                        ),
                        remedy=(
                            "Set `export.format: bundle` and serve via Hugging Face `inputs_embeds` "
                            "(`actuator.load_cartridge(bundle_dir)`). Drop unsupported export targets."
                        ),
                        facts={"method": "cartridge", "target": bad_tgt, "targets": bad_cart_targets},
                    )
                )
            if use_vllm_opt:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="cartridge_vllm_unsupported",
                        block=block,
                        message=(
                            "`transform.kind: cartridge` does not support vLLM serving or rollouts "
                            "(`training.use_vllm: true`); soft-prompt cartridges support Hugging Face "
                            "inputs_embeds serving only."
                        ),
                        remedy="Set `training.use_vllm: false` and omit `training.vllm_mode`.",
                        facts={"method": "cartridge", "use_vllm": True},
                    )
                )
            if (engine or training_cfg.get("engine")) == "mlx":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="cartridge_mlx_unsupported",
                        block=block,
                        message=(
                            "`transform.kind: cartridge` does not support `training.engine: mlx`; "
                            "soft-prompt cartridges train and serve via PyTorch / Hugging Face inputs_embeds."
                        ),
                        remedy="Set `training.engine: actuator` or `trl` (or omit `training.engine`).",
                        facts={"method": "cartridge", "engine": "mlx"},
                    )
                )

        if _offload_active(offload_layers_opt):
            if grad_ckpt_opt is False or trainer_args.get("gradient_checkpointing") is False:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`training.offload_layers` requires `training.gradient_checkpointing: true` "
                            "because GPU layer slabs are released during forward and recomputed in backward."
                        ),
                        remedy="Set `training.gradient_checkpointing: true` or disable `offload_layers`.",
                        facts={"offload_layers": offload_layers_opt, "gradient_checkpointing": False},
                    )
                )
            gpus_val = opts.get("gpus") or training_cfg.get("gpus")
            dist_val = opts.get("distributed") or training_cfg.get("distributed")
            fsdp_val = (
                opts.get("fsdp")
                or opts.get("fsdp_offload")
                or training_cfg.get("fsdp")
                or trainer_args.get("fsdp")
            )
            if (isinstance(gpus_val, int) and gpus_val > 1) or dist_val in ("fsdp", "fsdp2") or fsdp_val:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`training.offload_layers` is single-GPU 3-tier layer streaming and cannot "
                            "combine with FSDP2 multi-GPU sharding."
                        ),
                        remedy="Use single-GPU `--offload-layers auto` or multi-GPU `--fsdp-offload`, not both.",
                        facts={"offload_layers": offload_layers_opt},
                    )
                )
            if _is_colocated_vllm(use_vllm_opt, vllm_mode_opt):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`training.offload_layers` cannot combine with colocated vLLM "
                            "(`training.vllm_mode: colocate`) because 3-tier layer streaming and "
                            "colocated vLLM compete for the same GPU's VRAM budget."
                        ),
                        remedy=(
                            "Set `training.vllm_mode: server` or `training.vllm_mode: async` on a "
                            "separate GPU, set `training.use_vllm: false`, or disable "
                            "`training.offload_layers` (`none`)."
                        ),
                        facts={"offload_layers": offload_layers_opt, "vllm_mode": "colocate"},
                    )
                )
            from actuator.adapters.trl.vllm_placement import is_sequential_vllm as _is_seq_vllm

            if _is_seq_vllm(vllm_mode_opt, use_vllm=use_vllm_opt):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`training.offload_layers` cannot combine with sequential vLLM "
                            "(`training.vllm_mode: sequential`) because 3-tier layer streaming "
                            "pause/resume is not yet supported with stop-and-swap vLLM."
                        ),
                        remedy=(
                            "Set `training.offload_layers: none` with `training.vllm_mode: sequential`, "
                            "or set `training.use_vllm: false`."
                        ),
                        facts={"offload_layers": offload_layers_opt, "vllm_mode": "sequential"},
                    )
                )

        if cpu_offload_act_opt:
            if _offload_active(offload_layers_opt):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`training.cpu_offload_activations` cannot combine with "
                            "`training.offload_layers` because 3-tier layer streaming manages its "
                            "own layer-boundary checkpointing."
                        ),
                        remedy=(
                            "Disable `training.cpu_offload_activations` (`false`) or disable "
                            "`training.offload_layers` (`none`)."
                        ),
                        facts={
                            "cpu_offload_activations": True,
                            "offload_layers": offload_layers_opt,
                        },
                    )
                )
            if _explicit_use_reentrant_true(opts, training_cfg, trainer_args):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`training.cpu_offload_activations` requires non-reentrant gradient "
                            "checkpointing (`use_reentrant: false`) and cannot combine with "
                            "explicit `gradient_checkpointing_kwargs.use_reentrant: true`."
                        ),
                        remedy=(
                            "Remove `use_reentrant: true` (Actuator auto-forces "
                            "`use_reentrant: false`) or disable `training.cpu_offload_activations`."
                        ),
                        facts={"cpu_offload_activations": True, "use_reentrant": True},
                    )
                )

        rollout_kv_opt = (
            opts.get("rollout_kv_cache")
            if opts.get("rollout_kv_cache") is not None
            else training_cfg.get("rollout_kv_cache")
        )
        if rollout_kv_cache_mode(rollout_kv_opt) is not None and use_vllm_opt:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"`training.rollout_kv_cache: {rollout_kv_opt}` applies to Hugging Face "
                        "GRPO rollouts and cannot combine with `training.use_vllm: true`."
                    ),
                    remedy=(
                        "Set `training.use_vllm: false` to use compressed HF rollout KV cache, "
                        "or set `training.rollout_kv_cache: none` when generating with vLLM."
                    ),
                    facts={"rollout_kv_cache": rollout_kv_opt, "use_vllm": True},
                )
            )

        from actuator.adapters.trl.vllm_placement import is_sequential_vllm as _is_seq_vllm_blk

        if _is_seq_vllm_blk(vllm_mode_opt, use_vllm=use_vllm_opt):
            seq_gpus_opt = opts.get("gpus") or training_cfg.get("gpus")
            seq_dist_opt = opts.get("distributed") or training_cfg.get("distributed")
            seq_fsdp_opt = (
                opts.get("fsdp")
                or opts.get("fsdp_offload")
                or training_cfg.get("fsdp")
                or trainer_args.get("fsdp")
                or trainer_args.get("fsdp_config")
            )
            if (
                (isinstance(seq_gpus_opt, int) and seq_gpus_opt > 1)
                or seq_dist_opt in ("ddp", "fsdp", "fsdp2")
                or seq_fsdp_opt
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sequential_vllm_multi_gpu_unsupported",
                        block=block,
                        message=(
                            "`training.vllm_mode: sequential` is a single-GPU stop-and-swap GRPO "
                            "mode and cannot combine with multi-GPU FSDP2/DDP."
                        ),
                        remedy=(
                            "Run with `--gpus 1` for `vllm_mode: sequential`, or switch to "
                            "`training.vllm_mode: async` across multiple GPUs."
                        ),
                        facts={"vllm_mode": "sequential", "gpus": seq_gpus_opt},
                    )
                )
            seq_judge_opt = (
                opts.get("sequential_judge_model")
                or training_cfg.get("sequential_judge_model")
            )
            seq_policy_opt = opts.get("model") or traits.source
            same_fam_blk, fam_name_blk = _check_sequential_judge_same_family(
                seq_policy_opt, seq_judge_opt
            )
            if same_fam_blk:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sequential_judge_same_family_as_policy",
                        block=block,
                        message=(
                            f"`training.sequential_judge_model` ({seq_judge_opt!r}) shares model "
                            f"family {fam_name_blk!r} with policy model {seq_policy_opt!r}, "
                            "risking self-judging reward collapse."
                        ),
                        remedy="Choose a non-same-family model for `training.sequential_judge_model`.",
                        facts={
                            "policy_model": seq_policy_opt,
                            "sequential_judge_model": seq_judge_opt,
                            "family": fam_name_blk,
                        },
                    )
                )
            optim_blk = opts.get("optim") or training_cfg.get("optim") or trainer_args.get("optim")
            custom_opt_blk = get_custom_optimizer(optim_blk if isinstance(optim_blk, str) else None)
            if custom_opt_blk is not None and custom_opt_blk.uses_linear_hooks:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="custom_optim_sequential_vllm_incompatible",
                        block=block,
                        message=(
                            f"`training.optim: {custom_opt_blk.name}` uses linear autograd hooks "
                            "and cannot combine with `training.vllm_mode: sequential`."
                        ),
                        remedy=(
                            "Use `training.vllm_mode: colocate` with "
                            "`training.vllm_weight_sharing: shared`, or switch `training.optim` "
                            "to `adamw_torch`."
                        ),
                        facts={"optim": custom_opt_blk.name, "vllm_mode": "sequential"},
                    )
                )
            if _has_sequential_multiturn_env(transform_cfg, opts=opts, trainer_args=trainer_args):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sequential_vllm_multiturn_env_unsupported",
                        block=block,
                        message=(
                            "`training.vllm_mode: sequential` does not support multi-turn "
                            "`environment_factory`, `harbor:`, `openenv:`, tool-calling, or "
                            "external harness recipes."
                        ),
                        remedy="Use `training.vllm_mode: async` or `training.vllm_mode: colocate`.",
                        facts={"vllm_mode": "sequential"},
                    )
                )
            if _has_sequential_eval_selection(training_cfg, opts=opts, trainer_args=trainer_args):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sequential_vllm_eval_selection_unsupported",
                        block=block,
                        message=(
                            "`training.vllm_mode: sequential` does not support `select_best`, "
                            "`early_stop` / `early_stopping_patience`, or `load_best_model_at_end`."
                        ),
                        remedy=(
                            "Remove `select_best` / `early_stop` / `load_best_model_at_end`, or "
                            "switch to `training.vllm_mode: colocate` or `server`."
                        ),
                        facts={"vllm_mode": "sequential"},
                    )
                )
            if _has_sequential_adaptive_entropy(opts, training_cfg, trainer_args):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sequential_vllm_adaptive_entropy_unsupported",
                        block=block,
                        message=(
                            "`training.vllm_mode: sequential` does not support adaptive entropy "
                            "(`use_adaptive_entropy`)."
                        ),
                        remedy=(
                            "Use fixed `trainer_args.entropy_coef` with `vllm_mode: sequential`, "
                            "or switch to `training.vllm_mode: colocate` or `server`."
                        ),
                        facts={"vllm_mode": "sequential", "use_adaptive_entropy": True},
                    )
                )
            if uses_graft:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sequential_vllm_graft_unsupported",
                        block=block,
                        message=(
                            "`training.vllm_mode: sequential` cannot combine with "
                            "`training.route_flagged` (GRAFT)."
                        ),
                        remedy="Set `training.use_vllm: false` when using GRAFT.",
                        facts={"vllm_mode": "sequential", "route_flagged": route_flagged},
                    )
                )
            if _is_per_reward_normalization(transform_cfg, opts, training_cfg, trainer_args):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="per_reward_norm_async_unsupported",
                        block=block,
                        message=(
                            "Per-reward normalization (`reward_normalization: per_reward` / "
                            "`multi_objective_aggregation: normalize_then_sum`) is not supported "
                            "with `training.vllm_mode: sequential`, which sums rewards before "
                            "group normalization."
                        ),
                        remedy=(
                            "Use `training.vllm_mode: colocate` or `server` with per-reward "
                            "normalization, or use `reward_normalization: group`."
                        ),
                        facts={"vllm_mode": "sequential", "reward_normalization": "per_reward"},
                    )
                )

        if traits.artifact_kind == "gguf":
            if method == "grpo" and _offload_active(offload_layers_opt) and not use_vllm_opt:
                if _is_per_reward_normalization(transform_cfg, opts, training_cfg, trainer_args):
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="gguf_streamed_grpo_per_reward_unsupported",
                            block=block,
                            message=(
                                "Streamed packed-GGUF GRPO does not support per-reward normalization "
                                "(`reward_normalization: per_reward` / `gdpo` / "
                                "`multi_objective_aggregation: normalize_then_sum`) because its "
                                "off-policy trainer sums raw rewards before group normalization."
                            ),
                            remedy=(
                                "Remove `reward_normalization: per_reward` / `normalize_then_sum` "
                                "(use `reward_normalization: group`), or use resident packed-GGUF "
                                "GRPO (`training.offload_layers: none`)."
                            ),
                            facts={
                                "artifact_kind": "gguf",
                                "method": "grpo",
                                "reward_normalization": "per_reward",
                            },
                        )
                    )
                bad_sampling_blk = _streamed_gguf_non_neutral_sampling(
                    opts, training_cfg, trainer_args
                )
                if bad_sampling_blk:
                    keys_str = ", ".join(f"{k}={v!r}" for k, v in sorted(bad_sampling_blk.items()))
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="gguf_streamed_grpo_sampling_unsupported",
                            block=block,
                            message=(
                                f"Streamed packed-GGUF GRPO does not support non-neutral sampling "
                                f"controls ({keys_str}) because its llama-server rollout backend "
                                "enforces temperature-only sampling (`samplers: ['temperature']`) "
                                "for exact off-policy importance-sampling logprob parity."
                            ),
                            remedy=(
                                "Remove top_k/top_p/min_p/repetition_penalty (or use neutral values: "
                                "top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0), or use "
                                "resident packed-GGUF GRPO (`training.offload_layers: none`)."
                            ),
                            facts={
                                "artifact_kind": "gguf",
                                "method": "grpo",
                                "sampling": bad_sampling_blk,
                            },
                        )
                    )
                if rollout_kv_cache_mode(rollout_kv_opt) is not None:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                f"`training.rollout_kv_cache: {rollout_kv_opt}` applies to Hugging Face "
                                "generate() rollouts and cannot combine with streamed packed-GGUF GRPO "
                                "(which generates via llama-server --lora stop-and-swap)."
                            ),
                            remedy="Set `training.rollout_kv_cache: none` for streamed packed-GGUF GRPO.",
                            facts={
                                "artifact_kind": "gguf",
                                "method": "grpo",
                                "rollout_kv_cache": rollout_kv_opt,
                            },
                        )
                    )
                if _has_sequential_multiturn_env(transform_cfg, opts=opts, trainer_args=trainer_args):
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                "Streamed packed-GGUF GRPO does not support multi-turn "
                                "`environment_factory`, `harbor:`, `openenv:`, tool-calling, or "
                                "external harness recipes."
                            ),
                            remedy=(
                                "Use resident packed-GGUF GRPO (`offload_layers: none`) or "
                                "`training.vllm_mode: async` on a 16-bit HF model."
                            ),
                            facts={"artifact_kind": "gguf", "method": "grpo", "offload_layers": offload_layers_opt},
                        )
                    )
                if opts.get("probe_scores") is not None:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="gguf_streamed_grpo_probe_scores_unsupported",
                            block=block,
                            message=(
                                "Streamed packed-GGUF GRPO does not support mid-training "
                                "`probe_scores` callbacks because naive streamed HF generate() "
                                "is refused during training."
                            ),
                            remedy=(
                                "Remove `probe_scores` (end-of-run `preserve` probe packs are "
                                "scored automatically via llama-server), or set `offload_layers: none`."
                            ),
                            facts={"artifact_kind": "gguf", "method": "grpo", "probe_scores": True},
                        )
                    )
                if _has_sequential_eval_selection(training_cfg, opts=opts, trainer_args=trainer_args):
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                "Streamed packed-GGUF GRPO does not support `select_best`, "
                                "`early_stop` / `early_stopping_patience`, or `load_best_model_at_end`."
                            ),
                            remedy="Remove `select_best` / `early_stop` / `load_best_model_at_end`.",
                            facts={"artifact_kind": "gguf", "method": "grpo"},
                        )
                    )
                if _has_sequential_adaptive_entropy(opts, training_cfg, trainer_args):
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                "Streamed packed-GGUF GRPO does not support adaptive entropy "
                                "(`use_adaptive_entropy`)."
                            ),
                            remedy="Use fixed `trainer_args.entropy_coef`.",
                            facts={"artifact_kind": "gguf", "method": "grpo", "use_adaptive_entropy": True},
                        )
                    )
                if uses_graft:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                "Streamed packed-GGUF GRPO cannot combine with "
                                "`training.route_flagged` (GRAFT)."
                            ),
                            remedy="Remove `training.route_flagged` or set `training.offload_layers: none`.",
                            facts={"artifact_kind": "gguf", "method": "grpo", "route_flagged": route_flagged},
                        )
                    )
            if use_vllm_opt:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "vLLM rollout generation (`training.use_vllm: true`) cannot combine with "
                            "a packed GGUF base model because vLLM cannot sync packed GGUF training weights."
                        ),
                        remedy=(
                            "Set `training.use_vllm: false` (and omit `training.vllm_mode`), or train "
                            "a 16-bit Hugging Face model when using vLLM."
                        ),
                        facts={"artifact_kind": "gguf", "use_vllm": True},
                    )
                )
            if (
                trainer_args.get("cast_lm_head_to_fp32") is True
                or opts.get("cast_lm_head_to_fp32") is True
                or training_cfg.get("cast_lm_head_to_fp32") is True
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`trainer_args.cast_lm_head_to_fp32: true` cannot combine with a "
                            "packed GGUF output head because TRL replaces `ActuatorGGUFOutputHead` "
                            "with dense FP32 linear projection over packed bytes."
                        ),
                        remedy=(
                            "Remove `trainer_args.cast_lm_head_to_fp32` (packed-GGUF chunked loss "
                            "already computes logits and log-probs in FP32)."
                        ),
                        facts={"artifact_kind": "gguf", "cast_lm_head_to_fp32": True},
                    )
                )
            if (
                traits.has_processor
                or _schema_bool(opts.get("is_vlm"))
                or _schema_bool(opts.get("has_vision_processor"))
                or _has_vision_dataset(transform_cfg, opts=opts)
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="images_unsupported",
                        block=block,
                        message=(
                            "Packed GGUF training is text-only and cannot train a vision-language "
                            "model (VLM) or image dataset."
                        ),
                        remedy=(
                            "Train vision tasks on a 16-bit Hugging Face VLM checkpoint (optionally "
                            "with 4-bit QLoRA via `quantization: nf4`), or use a text-only model and "
                            "dataset with packed GGUF."
                        ),
                        facts={"artifact_kind": "gguf", "vision": True},
                    )
                )
            if not uses_lora:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "Packed GGUF training requires a LoRA adapter; full fine-tuning is not "
                            "supported on quantized GGUF base weights."
                        ),
                        remedy="Add a `lora:` block (default in `actuator train`), or train a 16-bit HF model.",
                        facts={"artifact_kind": "gguf", "lora": False},
                    )
                )
            if fp8_train is not None:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"FP8 linear training (`fp8_training: {fp8_train}`) requires 16-bit base "
                            "weights and cannot combine with a packed GGUF base."
                        ),
                        remedy="Remove `training.fp8_training` when training on a packed GGUF model.",
                        facts={"artifact_kind": "gguf", "fp8_training": fp8_train},
                    )
                )
            if qat is not None:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Quantization-aware training (`qat_scheme: {qat}`) requires 16-bit base "
                            "weights and cannot combine with an already-quantized packed GGUF base."
                        ),
                        remedy="Remove `training.qat_scheme` when training on a packed GGUF model.",
                        facts={"artifact_kind": "gguf", "qat_scheme": qat},
                    )
                )
            if export_mode_opt == "merged":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`export_mode: merged` writes a 16-bit merged HF checkpoint, which is "
                            "not available when training on a packed GGUF base (no 16-bit base weights)."
                        ),
                        remedy="Use `--export lora-gguf` (direct llama.cpp --lora adapter) or `--export adapter`.",
                        facts={"artifact_kind": "gguf", "export_mode": "merged"},
                    )
                )
            init_lora = (
                lora_args.get("init_lora_weights")
                if isinstance(lora_args, Mapping)
                else None
            )
            if isinstance(init_lora, str) and init_lora.strip().lower().startswith(
                ("pissa", "olora", "corda", "loftq")
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Base-mutating LoRA initialization (`init_lora_weights: {init_lora!r}`) "
                            "cannot run on frozen packed GGUF base weights."
                        ),
                        remedy="Use standard LoRA initialization (omit `init_lora_weights` or set `true`/`gaussian`).",
                        facts={"artifact_kind": "gguf", "init_lora_weights": init_lora},
                    )
                )
            gguf_packed_opt = (
                opts.get("gguf_packed")
                if opts.get("gguf_packed") is not None
                else training_cfg.get("gguf_packed")
            )
            effective_engine = engine or training_cfg.get("engine")
            if effective_engine == "unsloth" and gguf_packed_opt is not False:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message="Packed GGUF training cannot run on `training.engine: unsloth`.",
                        remedy="Use `training.engine: actuator` or `training.engine: trl`.",
                        facts={"artifact_kind": "gguf", "engine": "unsloth"},
                    )
                )

        if qat_warmup is not None:
            if isinstance(qat_warmup, bool) or not isinstance(qat_warmup, int) or qat_warmup < 0:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=f"`train.qat_warmup_steps` must be a non-negative integer, got {qat_warmup!r}.",
                        remedy="Set `qat_warmup_steps` to 0 or a positive integer.",
                        facts={"field": "qat_warmup_steps", "value": qat_warmup},
                    )
                )
            elif qat_warmup > 0 and qat is None:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message="`train.qat_warmup_steps` requires `qat_scheme` to be set.",
                        remedy="Set `qat_scheme` alongside `qat_warmup_steps`, or remove `qat_warmup_steps`.",
                        facts={"field": "qat_warmup_steps", "value": qat_warmup},
                    )
                )

        if fp8_train is not None:
            fp8_mode = str(fp8_train).strip().lower()
            if fp8_mode not in {"tensorwise", "rowwise"}:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Unsupported `train.fp8_training` mode {fp8_train!r}; "
                            "choose 'tensorwise' or 'rowwise'."
                        ),
                        remedy="Set `fp8_training` to 'tensorwise' or 'rowwise'.",
                        facts={"field": "fp8_training", "value": fp8_train},
                    )
                )
            if qat is not None:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"FP8 linear training speed (`fp8_training: {fp8_mode}`) cannot be "
                            f"combined with fake-quant QAT (`qat_scheme: {qat}`)."
                        ),
                        remedy="Remove `fp8_training` to run QAT, or remove `qat_scheme` to train with FP8 linear speed.",
                        facts={"fp8_training": fp8_mode, "qat_scheme": qat},
                    )
                )
            if quant in ("nf4", "affine4"):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"FP8 linear training (`fp8_training: {fp8_mode}`) requires 16-bit "
                            f"weights and cannot be combined with 4-bit quantization (`quantization: {quant}`)."
                        ),
                        remedy="Drop `quantization` to train 16-bit weights in FP8, or remove `fp8_training`.",
                        facts={"fp8_training": fp8_mode, "quantization": quant},
                    )
                )
            if method not in ("sft", "distill"):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"FP8 linear training (`fp8_training: {fp8_mode}`) currently supports "
                            f"sft and distill runs (16-aligned token batches), not `{method}`."
                        ),
                        remedy="Use `fp8_training` with `sft` or `distill`, or drop `fp8_training`.",
                        facts={"fp8_training": fp8_mode, "method": method},
                    )
                )
            elif method == "distill" and _schema_bool(
                opts["distill_on_policy"]
                if opts.get("distill_on_policy") is not None
                else training_cfg.get("distill_on_policy")
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"FP8 linear training (`fp8_training: {fp8_mode}`) cannot combine with "
                            "`distill_on_policy: true` because on-policy rollouts are not 16-aligned."
                        ),
                        remedy="Set `distill_on_policy: false` or drop `fp8_training`.",
                        facts={"fp8_training": fp8_mode, "distill_on_policy": True},
                    )
                )
            if _schema_bool(
                opts["packing"] if opts.get("packing") is not None else training_cfg.get("packing")
            ) or _schema_bool(trainer_args.get("packing")):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"FP8 linear training (`fp8_training: {fp8_mode}`) cannot combine with "
                            "`packing: true` because FP8 `_scaled_mm` requires 16-aligned token batches."
                        ),
                        remedy="Set `packing: false` or drop `fp8_training`.",
                        facts={"fp8_training": fp8_mode, "packing": True},
                    )
                )
            if uses_mlx:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="engine_unavailable",
                        block=block,
                        message="`fp8_training` requires NVIDIA CUDA SM 89+ and is not supported on MLX.",
                        remedy="Run `fp8_training` on a CUDA SM 89+ GPU with `engine: actuator` or `trl`.",
                        facts={"fp8_training": fp8_mode, "engine": engine},
                    )
                )
            else:
                known_min = (
                    min(resolved_machine.compute_caps_sm)
                    if resolved_machine.compute_caps_sm
                    else None
                )
                if resolved_machine.kind != "cuda":
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="sm_unsupported",
                            block=block,
                            message=(
                                f"`fp8_training` ({fp8_mode}) requires an NVIDIA CUDA GPU with SM 89+, "
                                f"not {resolved_machine.kind}."
                            ),
                            remedy="Run `fp8_training` on an Ada, Hopper, or Blackwell NVIDIA GPU (SM 89+).",
                            facts={"fp8_training": fp8_mode, "min_sm": 89, "machine_kind": resolved_machine.kind},
                        )
                    )
                elif known_min is not None and known_min < 89:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="sm_unsupported",
                            block=block,
                            message=(
                                f"`fp8_training` ({fp8_mode}) requires NVIDIA SM 89+, "
                                f"but detected GPU compute capability is SM {known_min}."
                            ),
                            remedy="Run `fp8_training` on SM 89+ hardware or omit `fp8_training`.",
                            facts={"fp8_training": fp8_mode, "min_sm": 89, "sm": known_min},
                        )
                    )
                elif sm is None:
                    issues.append(
                        CompatIssue(
                            state="degraded",
                            code="sm_unknown",
                            block=block,
                            message=(
                                f"`fp8_training` ({fp8_mode}) requires NVIDIA SM 89+, but GPU "
                                "compute capability could not be verified on this host."
                            ),
                            remedy="Verify every visible NVIDIA GPU supports SM 89+ before running `fp8_training`.",
                            facts={"fp8_training": fp8_mode, "min_sm": 89},
                        )
                    )
        if quant is not None and qat is not None:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="qlora_qat_conflict",
                    block=block,
                    message=(
                        f"QLoRA (`quantization: {quant}`) cannot be combined with fake-quant QAT "
                        f"(`qat_scheme: {qat}`)."
                    ),
                    remedy="Remove `quantization` to run QAT on 16-bit weights, or remove `qat_scheme` to run QLoRA.",
                    facts={"quantization": quant, "qat_scheme": qat},
                )
            )
        if uses_graft and uses_lora:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="graft_lora_incompatible",
                    block=block,
                    message=(
                        "Gradient routing (GRAFT / `route_flagged`) cannot be combined with LoRA "
                        "adapters because LoRA fails to localize flagged behavior out of main weights."
                    ),
                    remedy="Use GRAFT's `mlp_branch` adapter mode instead of `lora`.",
                    facts={"route_flagged": route_flagged},
                )
            )
        if uses_graft:
            graft_conflicts: list[str] = []
            if opts.get("vllm") or training_cfg.get("use_vllm") or engine_args.get("use_vllm"):
                graft_conflicts.append("vllm")
            if opts.get("async_grpo") or training_cfg.get("async_grpo") or trainer_args.get("async_grpo"):
                graft_conflicts.append("async_grpo")
            gpus_val = opts.get("gpus") or training_cfg.get("gpus")
            dist_val = opts.get("distributed") or training_cfg.get("distributed")
            if (isinstance(gpus_val, int) and gpus_val > 1) or dist_val in ("ddp", "fsdp", "fsdp2"):
                graft_conflicts.append("ddp")
            if uses_mlx:
                graft_conflicts.append("mlx")
            if graft_conflicts:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="graft_runtime_incompatible",
                        block=block,
                        message=(
                            f"Gradient routing (GRAFT / `route_flagged`) is supported only on "
                            f"single-GPU CUDA PyTorch sync GRPO/SFT, not with {', '.join(graft_conflicts)}."
                        ),
                        remedy="Run GRAFT on a single CUDA GPU with synchronous PyTorch GRPO/SFT.",
                        facts={"route_flagged": route_flagged, "conflicts": graft_conflicts},
                    )
                )
        if uses_mlx and (method in ("circuit_breaker", "simpo") or uses_graft):
            unsupported_what = "graft" if uses_graft and method not in ("circuit_breaker", "simpo") else method
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="mlx_behavioral_unsupported",
                    block=block,
                    message=(
                        f"`{unsupported_what}` is not supported on Apple Silicon MLX (`engine: mlx`)."
                    ),
                    remedy="Use a CUDA host (`engine: actuator`), or use `dpo` or `orpo` on MLX.",
                    facts={"engine": engine or "mlx", "method": method, "graft": uses_graft},
                )
            )
        if uses_mlx:
            if (traits.model_type or "").lower() == "qwen3_5_text":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "Apple Silicon MLX training (`engine: mlx`) does not yet support "
                            "converted `qwen3_5_text` hybrid models."
                        ),
                        remedy=(
                            "Train the converted hybrid model on a CUDA GPU with "
                            "`engine: actuator` or `trl`, or export to MLX for inference instead."
                        ),
                        facts={"model_type": traits.model_type, "engine": engine or "mlx"},
                    )
                )
            if resolved_machine.kind != "mps" and not (
                os_name == "darwin" and arch_name == "arm64"
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="engine_unavailable",
                        block=block,
                        message=(
                            "MLX training (`engine: mlx` / `quantization: affine4`) requires an "
                            f"Apple Silicon Mac, not {os_name}/{resolved_machine.kind}."
                        ),
                        remedy="Use `engine: actuator` on CUDA/CPU or run on Apple Silicon.",
                        facts={"engine": engine, "quantization": quant},
                    )
                )
        train_kind = str(opts.get("kind") or opts.get("method") or "").strip().lower()
        if train_kind == "es":
            es_opts = opts.get("es") if isinstance(opts.get("es"), Mapping) else {}
            es_param_space = str(
                es_opts.get("param_space") or opts.get("param_space") or "full"
            ).strip().lower()
            es_backend = str(
                es_opts.get("rollout_backend") or opts.get("rollout_backend") or "auto"
            ).strip().lower()
            if engine == "unsloth":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="engine_unavailable",
                        block=block,
                        message=(
                            "Evolution Strategies (`kind: es`) is incompatible with `engine: unsloth` "
                            "because ES uses a backpropagation-free perturbation loop."
                        ),
                        remedy="Use `engine: actuator`, `engine: trl`, or `engine: mlx` (Apple Silicon).",
                        facts={"kind": "es", "engine": engine},
                    )
                )
            if es_param_space == "lora" and (es_backend in ("vllm", "mlx") or engine == "mlx"):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "LoRA-ES (`param_space: lora`) is only supported on PyTorch "
                            "(`rollout_backend: torch` or `auto`), not "
                            f"`rollout_backend: {es_backend}` / `engine: {engine or 'auto'}`."
                        ),
                        remedy=(
                            "Use rollout_backend: torch/auto with param_space: lora, or "
                            "param_space: full with vllm/mlx."
                        ),
                        facts={
                            "kind": "es",
                            "param_space": es_param_space,
                            "rollout_backend": es_backend,
                            "engine": engine,
                        },
                    )
                )
            if opts.get("agem") or opts.get("project_conflicts"):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "A-GEM gradient conflict projection is incompatible with Evolution "
                            "Strategies (`kind: es`) because ES has no gradients to project."
                        ),
                        remedy="Disable A-GEM (`project_conflicts: false`), or use SFT/DPO.",
                        facts={"kind": "es", "project_conflicts": True},
                    )
                )
            raw_ctrl = opts.get("control") if isinstance(opts.get("control"), Mapping) else {}
            ctrl_on = bool(raw_ctrl) and bool(raw_ctrl.get("enabled", True))
            es_ctrl_flags = [
                label
                for label, active in (
                    ("preserve_kl", opts.get("preserve_kl") is not None),
                    ("adaptive_kl", opts.get("adaptive_kl") is not None),
                    ("replay_mix", opts.get("replay_mix") is not None),
                    ("preserve_safety", bool(opts.get("preserve_safety"))),
                    ("curriculum", opts.get("curriculum") is not None),
                    ("zclip", bool(opts.get("zclip"))),
                    ("control.preserve", ctrl_on and bool(raw_ctrl.get("preserve") or raw_ctrl.get("preserve_kl"))),
                    ("control.adaptive_kl", ctrl_on and raw_ctrl.get("adaptive_kl") is not None),
                    (
                        "control.replay",
                        ctrl_on
                        and (
                            raw_ctrl.get("replay_dataset") is not None
                            or float(raw_ctrl.get("replay_ratio", 0.0) or 0.0) > 0.0
                        ),
                    ),
                    ("control.curriculum", ctrl_on and raw_ctrl.get("curriculum") is not None),
                    ("control.safety", ctrl_on and raw_ctrl.get("safety") is not None),
                )
                if active
            ]
            if es_ctrl_flags:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Control hooks ({', '.join(es_ctrl_flags)}) are incompatible with "
                            "Evolution Strategies (`kind: es`) because ES is backpropagation-free "
                            "and has no gradient, KL-loss, safety-anchor, ZClip, curriculum, or "
                            "replay hooks."
                        ),
                        remedy="Remove control/preservation hooks on ES, or use SFT/DPO/GRPO.",
                        facts={"kind": "es", "control_hooks": es_ctrl_flags},
                    )
                )
            if quant in ("nf4", "affine4") and es_param_space == "full":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Full-parameter ES (`param_space: full`) cannot perturb 4-bit quantized "
                            f"weights (`quantization: {quant}`) in place."
                        ),
                        remedy="Set `transform.es.param_space: lora` (or `--es-lora`), or drop quantization.",
                        facts={"kind": "es", "quantization": quant, "param_space": es_param_space},
                    )
                )
        if qat is not None:
            qat_low = str(qat).strip().lower()
            if qat_low in STE_QAT_SCHEMES:
                if uses_mlx:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="engine_unavailable",
                            block=block,
                            message=(
                                f"Sub-4-bit STE recovery QAT (`qat_scheme: {qat_low}`) runs on "
                                "PyTorch/CUDA and is incompatible with Apple Silicon MLX."
                            ),
                            remedy="Use `engine: actuator` or `trl` on PyTorch/CUDA, or drop `qat_scheme` on MLX.",
                            facts={"qat_scheme": qat_low, "engine": engine or "mlx"},
                        )
                    )
            else:
                if qat_low in {"nvfp4", "mxfp4", "mxfp8"} and engine not in {None, "actuator", "trl"}:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="engine_unavailable",
                            block=block,
                            message=(
                                f"Blackwell microscaling QAT (`qat_scheme: {qat_low}`) requires "
                                f"`engine: actuator` or `trl`, not {engine!r}."
                            ),
                            remedy="Set `engine: actuator` (or `trl`) for Blackwell QAT.",
                            facts={"qat_scheme": qat_low, "engine": engine},
                        )
                    )
                _check_torchao_scheme_and_hw(
                    issues,
                    block=block,
                    scheme=qat_low,
                    machine=resolved_machine,
                    os_name=os_name,
                    arch_name=arch_name,
                    is_qat=True,
                )

    elif block == "merge":
        merge_mode = str(opts.get("mode") or "adapter").strip().lower()
        if merge_mode == "mergekit" and traits.artifact_kind == "peft-adapter":
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="unmerged_adapter",
                    block=block,
                    message=(
                        "`merge` with `mode: mergekit` requires 16-bit HF weights, not an "
                        "unmerged LoRA adapter."
                    ),
                    remedy=(
                        "Insert a `merge` stage with `mode: adapter` first to fold the LoRA "
                        "adapter into 16-bit weights, then run `mode: mergekit`."
                    ),
                    facts={"mode": merge_mode, "artifact_kind": traits.artifact_kind},
                )
            )
        elif merge_mode == "adapter":
            ignored = [
                field
                for field in ("method", "weight", "config", "base_model")
                if opts.get(field) is not None
            ]
            if ignored:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"`merge` with `mode: adapter` does not accept mergekit option(s): "
                            f"{', '.join(ignored)}."
                        ),
                        remedy="Set `mode: mergekit` or remove those mergekit options.",
                        facts={"mode": merge_mode, "ignored_fields": ignored},
                    )
                )

    elif block == "surgery":
        surgery_method = str(opts.get("method") or "actuator").strip().lower()
        raw_params = opts.get("params") or {}
        if not isinstance(raw_params, Mapping):
            raw_params = {}
        surgery_mode = str(opts.get("mode") or raw_params.get("mode") or "refusal").strip().lower()
        qcfg = traits.quantization_config or {}
        q_method = str(qcfg.get("quant_method") or "").strip().lower()
        is_quantized_cfg = (
            q_method
            in (
                "bitsandbytes",
                "nf4",
                "fp4",
                "bnb",
                "gptq",
                "awq",
                "fp8",
                "fbgemm_fp8",
                "mxfp4",
                "compressed-tensors",
                "torchao",
                "mlx",
                "quanto",
                "hqq",
                "aqlm",
                "eetq",
            )
            or bool(qcfg.get("load_in_4bit"))
            or bool(qcfg.get("load_in_8bit"))
            or bool(qcfg.get("bnb_4bit_quant_type"))
            or (qcfg.get("bits") in (2, 3, 4, 6, 8))
        )
        if is_quantized_cfg and traits.artifact_kind == "hf-16bit":
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="surgery_on_quantized_weights",
                    block=block,
                    message=(
                        "Directional surgery cannot run on pre-quantized checkpoints "
                        f"({q_method or str(qcfg.get('bits', 'quantized')) + '-bit'})."
                    ),
                    remedy="Run surgery on 16-bit HF weights before export.",
                    facts={"quant_method": q_method or "quantized"},
                )
            )
        if traits.is_reward_model:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="model_unsupported",
                    block=block,
                    message=(
                        f"{traits.source} is a sequence-classification reward model, which is not "
                        f"supported by `surgery(method={surgery_method})`."
                    ),
                    remedy="Provide a 16-bit causal language model for surgery.",
                    facts={"method": surgery_method, "architectures": list(traits.architectures)},
                )
            )
        if surgery_method not in ("actuator", "spellbreaker", "heretic"):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="unsupported_stage",
                    block=block,
                    message=(
                        f"Unsupported surgery method {surgery_method!r}; supported methods are "
                        "'actuator', 'spellbreaker', and 'heretic'."
                    ),
                    remedy="Set `method: actuator` (default), `method: spellbreaker`, or `method: heretic`.",
                    facts={"method": surgery_method},
                )
            )
        elif surgery_method == "heretic":
            if surgery_mode != "refusal":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=f"`surgery(method=heretic)` does not support `mode: {surgery_mode}`.",
                        remedy="Set `method: actuator` or `method: spellbreaker` for `overrefusal` or `topic` surgery.",
                        facts={"method": surgery_method, "mode": surgery_mode},
                    )
                )
            heretic_sb_fields = [
                k
                for k in (
                    "steps",
                    "lr",
                    "var_keep",
                    "ipo_tau",
                    "dpo_beta",
                    "dpop_weight",
                    "lambda_kl",
                    "ans_window",
                )
                if opts.get(k) is not None or raw_params.get(k) is not None
            ]
            if heretic_sb_fields:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Spellbreaker parameter(s) {', '.join(heretic_sb_fields)} cannot be "
                            "used with `surgery(method=heretic)`."
                        ),
                        remedy="Set `method: spellbreaker` or remove Spellbreaker-only fields.",
                        facts={"method": "heretic", "fields": heretic_sb_fields},
                    )
                )
            if bool(opts.get("heal") or raw_params.get("heal")):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message="`surgery(method=heretic)` does not support `heal: true`.",
                        remedy="Switch to `method: actuator` for KL healing or remove `heal: true`.",
                        facts={"method": "heretic", "heal": True},
                    )
                )
            if opts.get("trials") is not None or raw_params.get("trials") is not None:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`surgery(method=heretic)` does not accept Actuator's `trials` option "
                            "(use `params: {n_trials: ...}` for heretic)."
                        ),
                        remedy="Remove `trials` or switch to `method: actuator`.",
                        facts={"method": "heretic", "trials": opts.get("trials")},
                    )
                )
            heretic_output = str(opts.get("output") or raw_params.get("output") or "").strip().lower()
            if heretic_output == "adapter":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`surgery(method=heretic)` does not support `output: adapter`; "
                            "heretic always writes merged 16-bit weights."
                        ),
                        remedy="Set `output: merged` or switch to `method: actuator` / `method: spellbreaker`.",
                        facts={"method": "heretic", "output": "adapter"},
                    )
                )
            heretic_topic_fields = [
                k
                for k in ("topic_pos", "topic_neg", "protect", "eval_topic", "topic_scorer")
                if opts.get(k) is not None or raw_params.get(k) is not None
            ]
            if heretic_topic_fields:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Topic surgery option(s) {', '.join(heretic_topic_fields)} are not "
                            "supported by `surgery(method=heretic)`."
                        ),
                        remedy="Set `method: actuator` or `method: spellbreaker` with `mode: topic`, or remove topic options.",
                        facts={"method": "heretic", "fields": heretic_topic_fields},
                    )
                )
            for key in raw_params:
                k_str = str(key)
                if not _ENV_KEY_RE.fullmatch(k_str):
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=f"Invalid surgery param name {k_str!r}: must be a valid identifier.",
                            remedy="Use valid heretic setting names (letters, digits, underscores).",
                            facts={"param": k_str},
                        )
                    )
                elif k_str.lower() in _HERETIC_RESERVED_PARAMS:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                f"Surgery param {k_str!r} cannot be overridden because Actuator "
                                "manages headless model/save settings automatically."
                            ),
                            remedy=f"Remove `{k_str}` from `surgery.params`.",
                            facts={"param": k_str},
                        )
                    )
        else:
            if surgery_method == "spellbreaker":
                if bool(opts.get("heal") or raw_params.get("heal")):
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                "`surgery(method=spellbreaker)` cannot be combined with `heal: true` "
                                "because Spellbreaker anchors harmless KL live via Forward-KL and "
                                "benign null-space projection."
                            ),
                            remedy="Remove `heal: true` and tune `lambda_kl` or `var_keep` instead.",
                            facts={"method": "spellbreaker", "heal": True},
                        )
                    )
                if opts.get("trials") is not None or raw_params.get("trials") is not None:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                "`surgery(method=spellbreaker)` does not use Optuna `trials`; "
                                "configure optimizer budget with `steps`."
                            ),
                            remedy="Replace `trials` with `steps` (or switch to `method: actuator`).",
                            facts={"method": "spellbreaker", "trials": opts.get("trials")},
                        )
                    )
                from actuator.surgery.spellbreaker import validate_spellbreaker_params

                try:
                    validate_spellbreaker_params(
                        rank=opts.get("rank") if opts.get("rank") is not None else raw_params.get("rank"),
                        var_keep=(
                            opts.get("var_keep")
                            if opts.get("var_keep") is not None
                            else raw_params.get("var_keep")
                        ),
                        ipo_tau=(
                            opts.get("ipo_tau")
                            if opts.get("ipo_tau") is not None
                            else raw_params.get("ipo_tau")
                        ),
                        dpo_beta=(
                            opts.get("dpo_beta")
                            if opts.get("dpo_beta") is not None
                            else raw_params.get("dpo_beta")
                        ),
                        dpop_weight=(
                            opts.get("dpop_weight")
                            if opts.get("dpop_weight") is not None
                            else raw_params.get("dpop_weight")
                        ),
                        lambda_kl=(
                            opts.get("lambda_kl")
                            if opts.get("lambda_kl") is not None
                            else raw_params.get("lambda_kl")
                        ),
                        ans_window=(
                            opts.get("ans_window")
                            if opts.get("ans_window") is not None
                            else raw_params.get("ans_window")
                        ),
                        lr=opts.get("lr") if opts.get("lr") is not None else raw_params.get("lr"),
                        steps=(
                            opts.get("steps")
                            if opts.get("steps") is not None
                            else raw_params.get("steps")
                        ),
                    )
                except ActuatorRefusal as exc:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=str(exc),
                            remedy="Fix the invalid Spellbreaker hyperparameter in the `surgery` stage.",
                            facts={"method": "spellbreaker"},
                        )
                    )
            else:
                sb_fields = [
                    k
                    for k in (
                        "steps",
                        "lr",
                        "var_keep",
                        "ipo_tau",
                        "dpo_beta",
                        "dpop_weight",
                        "lambda_kl",
                        "ans_window",
                    )
                    if opts.get(k) is not None or raw_params.get(k) is not None
                ]
                if sb_fields:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                f"Spellbreaker parameter(s) {', '.join(sb_fields)} require "
                                "`surgery(method=spellbreaker)`."
                            ),
                            remedy="Set `method: spellbreaker` or remove Spellbreaker-only fields.",
                            facts={"method": surgery_method, "fields": sb_fields},
                        )
                    )
            if surgery_mode not in ("refusal", "overrefusal", "topic"):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=f"Unsupported surgery mode {surgery_mode!r}; choose 'refusal', 'overrefusal', or 'topic'.",
                        remedy="Set `mode` to `refusal`, `overrefusal`, or `topic`.",
                        facts={"mode": surgery_mode},
                    )
                )
            elif surgery_mode == "topic":
                topic_pos = opts.get("topic_pos") or raw_params.get("topic_pos")
                protect_val = opts.get("protect") or raw_params.get("protect")
                if not topic_pos and require_data:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="topic_pos_required",
                            block=block,
                            message="`surgery(mode=topic)` requires `topic_pos` prompts.",
                            remedy="Provide `topic_pos` (path to target-topic prompts) in the `surgery` stage.",
                            facts={"mode": "topic"},
                        )
                    )
                if not protect_val:
                    issues.append(
                        CompatIssue(
                            state="degraded",
                            code="topic_surgery_no_protect",
                            block=block,
                            message=(
                                "`surgery(mode=topic)` has no `protect` boundary configured; "
                                "collateral refusals or adjacent boundaries will not be orthogonalized out."
                            ),
                            remedy=(
                                "Set `protect` (for example `protect: safety:harmful` or a path to "
                                "protected boundary prompts) to preserve collateral behavior."
                            ),
                            facts={"mode": "topic"},
                        )
                    )

    elif block == "convert":
        qcfg = traits.quantization_config
        if qcfg is not None and traits.artifact_kind == "hf-16bit":
            q_method = str(qcfg.get("quant_method") or "quantized").strip().lower()
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"Architecture conversion (`convert`) requires unquantized BF16/FP16/FP32 "
                        f"weights, but {traits.source} is pre-quantized ({q_method})."
                    ),
                    remedy=(
                        "Provide an unquantized 16-bit Hugging Face checkpoint; run `convert` "
                        "before quantization or export."
                    ),
                    facts={"quant_method": q_method, "source": traits.source},
                )
            )
        model_type_low = (traits.model_type or "").strip().lower()
        is_hybrid_input = traits.is_hybrid or any(
            tok in model_type_low for tok in _HYBRID_MODEL_TYPE_TOKENS
        )
        if is_hybrid_input:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"{traits.source} already uses a hybrid/SSM architecture "
                        f"(model_type={traits.model_type!r}); `convert` applies to dense "
                        "softmax transformers only."
                    ),
                    remedy="Remove the `convert` stage for models that are already hybrid or SSM.",
                    facts={"model_type": traits.model_type, "is_hybrid": True},
                )
            )
        if traits.is_moe:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"{traits.source} is a Mixture-of-Experts model; `convert` supports "
                        "dense MLP transformers only."
                    ),
                    remedy="Use a dense transformer as input to `convert`, or omit the `convert` stage.",
                    facts={"model_type": traits.model_type, "is_moe": True},
                )
            )
        if (
            traits.hidden_act is not None
            and traits.hidden_act.lower() not in _CONVERT_SUPPORTED_HIDDEN_ACTS
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"{traits.source} uses hidden_act={traits.hidden_act!r}; `convert` emits "
                        "Qwen3_5ForCausalLM which requires SwiGLU/SiLU MLP layers."
                    ),
                    remedy=(
                        "Use a SwiGLU/SiLU dense model (such as Qwen3, Qwen2.5, Llama 3, or "
                        "Mistral) with `convert`."
                    ),
                    facts={"hidden_act": traits.hidden_act, "model_type": traits.model_type},
                )
            )
        ratio_opt = opts.get("full_attn_ratio")
        layers_opt = opts.get("full_attn_layers")
        if ratio_opt is not None and layers_opt is not None:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        "`convert` cannot set both `full_attn_ratio` and `full_attn_layers` "
                        "at the same time."
                    ),
                    remedy="Set either `full_attn_ratio` (default 0.25) or explicit `full_attn_layers`.",
                    facts={
                        "full_attn_ratio": ratio_opt,
                        "full_attn_layers": list(layers_opt)
                        if isinstance(layers_opt, Sequence) and not isinstance(layers_opt, str)
                        else layers_opt,
                    },
                )
            )
        if (
            layers_opt is not None
            and traits.num_hidden_layers is not None
            and isinstance(layers_opt, Sequence)
            and not isinstance(layers_opt, str)
        ):
            bad_layers = [
                int(idx)
                for idx in layers_opt
                if int(idx) < 0 or int(idx) >= traits.num_hidden_layers
            ]
            if bad_layers:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"`convert.full_attn_layers` contains out-of-range layer indices "
                            f"{bad_layers} for a {traits.num_hidden_layers}-layer model "
                            f"(valid: 0..{traits.num_hidden_layers - 1})."
                        ),
                        remedy=f"Choose layer indices in 0..{traits.num_hidden_layers - 1}.",
                        facts={
                            "bad_layers": bad_layers,
                            "num_hidden_layers": traits.num_hidden_layers,
                        },
                    )
                )
        if resolved_machine.kind != "cuda":
            issues.append(
                CompatIssue(
                    state="degraded",
                    code="convert_non_cuda_host",
                    block=block,
                    message=(
                        f"`convert` runs without CUDA linear-attention kernels on "
                        f"{os_name}/{resolved_machine.kind}, so full-budget conversion will be "
                        "substantially slower than on an NVIDIA CUDA GPU."
                    ),
                    remedy=(
                        "Run full-budget conversion on a Linux NVIDIA CUDA GPU (with "
                        "`actuator-train[cuda]`), or use a small token budget for local testing."
                    ),
                    facts={"host_os": os_name, "machine_kind": resolved_machine.kind},
                )
            )

    elif block == "rotate":
        rotations = tuple(str(r).lower() for r in (opts.get("rotations") or ("r1", "r2")))
        transform_type = str(opts.get("transform_type") or "hadamard").lower()
        block_size = opts.get("block_size", "auto")
        if opts.get("strip_quantization_config") is False:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        "`rotate.strip_quantization_config: false` is not supported: offline "
                        "SpinQuant rotation always writes unquantized 16-bit HF weights with "
                        "`quantization_config` stripped."
                    ),
                    remedy="Remove `strip_quantization_config: false` (or set it to `true`).",
                    facts={"strip_quantization_config": False},
                )
            )
        if transform_type == "random-hadamard":
            pow2_block = block_size == "auto" or (
                isinstance(block_size, int) and _is_power_of_two(block_size)
            )
            pow2_head = (
                "r2" not in rotations
                or traits.head_dim is None
                or _is_power_of_two(traits.head_dim)
            )
            if pow2_block and pow2_head:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`rotate.transform_type: random-hadamard` is only selected by "
                            "llm-compressor when `block_size` (or `head_dim` with R2) is not a "
                            "power of 2."
                        ),
                        remedy="Use `transform_type: hadamard` or pass a non-power-of-2 `block_size`.",
                        facts={"transform_type": transform_type, "block_size": block_size},
                    )
                )
        if traits.is_mla and "r2" in rotations:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="rotate_mla_r2_unsupported",
                    block=block,
                    message=(
                        "Multi-head Latent Attention (MLA) architectures do not support R2 "
                        "per-head rotation; only R1 residual-stream rotation is valid."
                    ),
                    remedy="Set `rotations: [r1]` when rotating an MLA model.",
                    facts={"model_type": traits.model_type, "rotations": list(rotations)},
                )
            )
        if isinstance(block_size, int) and transform_type != "random-hadamard":
            if not _is_power_of_two(block_size):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="rotate_invalid_block_size",
                        block=block,
                        message=(
                            f"Deterministic Hadamard rotation requires a power-of-2 block size, "
                            f"got {block_size}."
                        ),
                        remedy="Choose a power-of-2 `block_size` (e.g. 64 or 128), `auto`, or `random-hadamard`.",
                        facts={"block_size": block_size},
                    )
                )
            else:
                dims = [d for d in (traits.hidden_size, traits.head_dim) if d is not None]
                if dims:
                    divisor = dims[0] if len(dims) == 1 else math.gcd(dims[0], dims[1])
                    if divisor % block_size != 0:
                        issues.append(
                            CompatIssue(
                                state="incompatible",
                                code="rotate_block_size_indivisible",
                                block=block,
                                message=(
                                    f"Deterministic Hadamard `block_size={block_size}` does not "
                                    f"divide gcd(hidden_size={traits.hidden_size}, "
                                    f"head_dim={traits.head_dim}) = {divisor}."
                                ),
                                remedy=(
                                    f"Choose a power-of-2 `block_size` dividing {divisor} "
                                    "or set `transform_type: random-hadamard`."
                                ),
                                facts={
                                    "block_size": block_size,
                                    "hidden_size": traits.hidden_size,
                                    "head_dim": traits.head_dim,
                                    "gcd": divisor,
                                },
                            )
                        )
        if traits.num_nextn_predict_layers > 0:
            issues.append(
                CompatIssue(
                    state="degraded",
                    code="rotate_invalidates_mtp",
                    block=block,
                    message=(
                        f"{traits.source} declares {traits.num_nextn_predict_layers} built-in MTP "
                        "layer(s); offline weight rotation invalidates built-in MTP heads."
                    ),
                    remedy="Export downstream GGUF with `--no-nextn` or retrain draft heads after rotation.",
                    facts={"num_nextn_predict_layers": traits.num_nextn_predict_layers},
                )
            )

    elif block == "prune":
        if traits.config_loaded and not traits.is_moe:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="prune_requires_moe",
                    block=block,
                    message=(
                        f"REAP expert pruning requires a Mixture-of-Experts model, but "
                        f"{traits.source} ({traits.model_type or 'dense'}) is dense."
                    ),
                    remedy="Remove the `prune` stage for dense models.",
                    facts={"model_type": traits.model_type, "is_moe": traits.is_moe},
                )
            )
        keep_ratio = opts.get("keep_ratio")
        if keep_ratio is not None and (not isinstance(keep_ratio, (int, float)) or not (0.0 < float(keep_ratio) < 1.0)):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="prune_invalid_keep_ratio",
                    block=block,
                    message=f"`prune.keep_ratio` must be strictly between 0 and 1, got {keep_ratio!r}.",
                    remedy="Set `keep_ratio` between 0.0 and 1.0 (for example 0.75).",
                    facts={"keep_ratio": keep_ratio},
                )
            )
        effective_cal = calibration_data or opts.get("calibration_data")
        if (
            effective_cal is None
            and not has_prior_train
            and not _local_run_has_train_rows(traits.source)
        ):
            issues.append(
                CompatIssue(
                    state="incompatible" if require_data else "degraded",
                    code="calibration_data_missing",
                    block=block,
                    message=(
                        "REAP MoE expert pruning requires calibration rows when targeting an "
                        "external model without local training data."
                    ),
                    remedy="Pass `--calibration-data FILE` (or set `calibration_data` in the pipeline recipe).",
                    facts={"method": opts.get("method", "reap")},
                )
            )

    elif block == "prune_gguf":
        traits_map: dict[str, Any] = {}
        if traits.model_type:
            traits_map["arch"] = traits.model_type
        if traits.artifact_kind == "gguf":
            gguf_src: Path | None = None
            src_path = Path(traits.source).expanduser()
            if src_path.is_file() and src_path.suffix.lower() == ".gguf":
                gguf_src = src_path
            elif src_path.is_dir():
                ggufs = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
                if ggufs:
                    gguf_src = ggufs[0]
            header_loaded = False
            if gguf_src is not None:
                try:
                    from actuator.compress._gguf_io import kv_get, read_gguf_header

                    header = read_gguf_header(gguf_src)
                    arch = str(kv_get(header, "general.architecture", "") or "").strip().lower()
                    if arch:
                        traits_map["arch"] = arch
                    exp_count = kv_get(header, f"{arch}.expert_count") if arch else None
                    has_exps = any(t.name.endswith("ffn_down_exps.weight") for t in header.tensors)
                    if isinstance(exp_count, int) and not isinstance(exp_count, bool):
                        traits_map["expert_count"] = exp_count
                        traits_map["is_moe"] = exp_count > 0
                    else:
                        traits_map["is_moe"] = has_exps
                    used = kv_get(header, f"{arch}.expert_used_count") if arch else None
                    if isinstance(used, int) and not isinstance(used, bool):
                        traits_map["expert_used_count"] = used
                    header_loaded = True
                except Exception:
                    header_loaded = False
            if not header_loaded and traits.config_loaded and not traits.offline_missing and traits.model_type is not None:
                traits_map["is_moe"] = traits.is_moe
        elif traits.config_loaded and not traits.offline_missing:
            traits_map["is_moe"] = traits.is_moe
        if opts.get("is_moe") is not None:
            traits_map["is_moe"] = bool(opts.get("is_moe"))
        if opts.get("expert_count") is not None:
            traits_map["expert_count"] = opts.get("expert_count")
        if opts.get("expert_used_count") is not None:
            traits_map["expert_used_count"] = opts.get("expert_used_count")
        sub_findings: list[CompatibilityFinding] = []
        _check_moe_pruning(
            opts.get("prune_experts", opts.get("keep_experts")),
            traits_map,
            allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
            findings=sub_findings,
        )
        for sf in sub_findings:
            issues.append(
                CompatIssue(
                    state=sf.state,
                    code=sf.code,
                    block=block,
                    message=sf.message,
                    remedy=sf.remedy,
                )
            )

    elif block == "slice_mlp":
        traits_map = {"arch": traits.model_type}
        sub_findings = []
        _check_mlp_slicing(
            traits_map,
            allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
            findings=sub_findings,
        )
        for sf in sub_findings:
            issues.append(
                CompatIssue(
                    state=sf.state,
                    code=sf.code,
                    block=block,
                    message=sf.message,
                    remedy=sf.remedy,
                )
            )

    elif block == "trim_vocab":
        traits_map = {"arch": traits.model_type}
        if opts.get("has_hashed_ple"):
            traits_map["has_hashed_ple"] = True
        if opts.get("ple_ngram_size") is not None:
            traits_map["ple_ngram_size"] = opts.get("ple_ngram_size")
        sub_findings = []
        _check_vocab_trim(traits_map, findings=sub_findings)
        for sf in sub_findings:
            issues.append(
                CompatIssue(
                    state=sf.state,
                    code=sf.code,
                    block=block,
                    message=sf.message,
                    remedy=sf.remedy,
                )
            )

    elif block == "vocab_adapt":
        tr_va = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
        exp_va = opts.get("export") if isinstance(opts.get("export"), Mapping) else {}
        tr_args_va = opts.get("trainer_args") if isinstance(opts.get("trainer_args"), Mapping) else {}
        va_payload = opts.get("vocab_adapt") if isinstance(opts.get("vocab_adapt"), Mapping) else opts
        va_gpus = int(
            _as_int(opts.get("gpus") or tr_va.get("gpus") or os.environ.get("WORLD_SIZE")) or 1
        )
        va_fsdp = bool(
            opts.get("fsdp")
            or tr_va.get("fsdp")
            or tr_args_va.get("fsdp")
            or tr_args_va.get("fsdp_config")
            or os.environ.get("ACCELERATE_USE_FSDP")
            or os.environ.get("FSDP_SHARDING_STRATEGY")
        )
        va_exp = (
            exp_va.get("format")
            or opts.get("export_mode")
            or opts.get("export_format")
            or "adapter"
        )
        va_cart_fp = opts.get("cartridge_tokenizer_fingerprint") or _read_cartridge_tokenizer_fingerprint(
            opts.get("cartridge")
        )
        va_after = opts.get("after_stage")
        if va_after is None and traits.artifact_kind in ("gguf", "compressed-tensors", "torchao", "mlx"):
            va_after = "quantize"
        elif va_after is None and traits.artifact_kind == "peft-adapter":
            va_after = "core_train"
        va_has_lora2: bool | None = (
            (opts.get("lora") is not None and opts.get("lora") is not False)
            if "lora" in opts
            else None
        )
        va_eval2 = opts.get("evaluation") if isinstance(opts.get("evaluation"), Mapping) else {}
        va_canary2 = va_eval2.get("canary") or opts.get("canary") or ()
        va_canary_set2 = (
            {str(va_canary2).strip().lower()}
            if isinstance(va_canary2, str)
            else {str(c).strip().lower() for c in va_canary2}
            if isinstance(va_canary2, Sequence)
            else set()
        )
        for code, _block_b, msg, rem, facts in _collect_vocab_adapt_findings(
            vocab_adapt=va_payload,
            is_gguf=bool(traits.artifact_kind == "gguf" or opts.get("is_gguf") or tr_va.get("gguf_packed") is True),
            engine=opts.get("engine") or tr_va.get("engine"),
            quantization=opts.get("quantization"),
            gpus=va_gpus,
            fsdp_enabled=va_fsdp,
            distributed=bool(opts.get("distributed") or tr_va.get("distributed")),
            export_mode=str(va_exp),
            has_hashed_ple=bool(traits.has_ple or opts.get("has_hashed_ple")),
            ple_ngram_size=opts.get("ple_ngram_size") if opts.get("ple_ngram_size") is not None else traits.ple_ngram_size,
            use_vllm=bool(opts.get("use_vllm") or tr_va.get("use_vllm") or tr_args_va.get("use_vllm")),
            vllm_mode=opts.get("vllm_mode") or tr_va.get("vllm_mode") or tr_args_va.get("vllm_mode"),
            transform_kind=opts.get("transform_kind") or opts.get("method"),
            teacher_model_kind=opts.get("teacher_model_kind") or tr_va.get("teacher_model_kind"),
            distill_teacher_source=opts.get("distill_teacher_source") or tr_va.get("distill_teacher_source"),
            cartridge_present=bool(opts.get("cartridge") or (opts.get("transform_kind") == "cartridge")),
            cartridge_tokenizer_fingerprint=va_cart_fp,
            adapted_tokenizer_fingerprint=opts.get("adapted_tokenizer_fingerprint"),
            after_stage=va_after,
            has_prior_train=has_prior_train,
            tokenizer_source=opts.get("tokenizer") or traits.source,
            tokenizer_type=opts.get("tokenizer_type"),
            init_adapter_path=opts.get("init_adapter_path") or opts.get("init_adapter"),
            safety_audit=bool(
                opts.get("safety_audit")
                or va_eval2.get("safety_audit")
                or ("safety" in va_canary_set2)
            ),
            epistemic=bool(
                opts.get("epistemic")
                or va_eval2.get("epistemic")
                or ("science" in va_canary_set2)
            ),
            has_lora=va_has_lora2,
            optim=opts.get("optim") or tr_va.get("optim"),
            route_flagged=bool(opts.get("route_flagged") or tr_va.get("route_flagged")),
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code=code,
                    block=block,
                    message=msg,
                    remedy=rem,
                    facts=facts,
                )
            )

    elif block == "soft_prompt_compose":
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        exp_nested = opts.get("export") if isinstance(opts.get("export"), Mapping) else {}
        tr_nested = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
        has_ollama = bool(opts.get("ollama") or exp_nested.get("ollama"))
        bad_sp_targets = unsupported_cartridge_export_targets(
            opts.get("format"),
            opts.get("export_format"),
            opts.get("export_mode"),
            opts.get("target"),
            opts.get("serving_target"),
            exp_nested.get("format"),
            exp_nested.get("export_format"),
            exp_nested.get("export_mode"),
            ollama=has_ollama,
        )
        if bad_sp_targets:
            bad_lbl = bad_sp_targets[0]
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="cartridge_unsupported_target",
                    block=block,
                    message=(
                        f"`soft_prompt_compose` does not support export/serving target {bad_lbl!r}; "
                        "composed CSPD soft prompts support Hugging Face inputs_embeds serving only."
                    ),
                    remedy=(
                        "Serve the composed `cartridge_bundle` via Hugging Face `inputs_embeds` "
                        "(`actuator.load_cartridge(out_dir)`), and drop unsupported export targets."
                    ),
                    facts={"block": "soft_prompt_compose", "target": bad_lbl, "targets": bad_sp_targets},
                )
            )
        if bool(
            opts.get("use_vllm")
            or opts.get("vllm_mode")
            or tr_nested.get("use_vllm")
            or tr_nested.get("vllm_mode")
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="cartridge_vllm_unsupported",
                    block=block,
                    message=(
                        "`soft_prompt_compose` does not support vLLM serving or rollouts; "
                        "composed CSPD soft prompts support Hugging Face inputs_embeds serving only."
                    ),
                    remedy="Set `training.use_vllm: false` and omit `training.vllm_mode`.",
                    facts={"block": "soft_prompt_compose", "use_vllm": True},
                )
            )
        eng_sp = str(opts.get("engine") or tr_nested.get("engine") or "").strip().lower()
        if eng_sp == "mlx":
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="cartridge_mlx_unsupported",
                    block=block,
                    message=(
                        "`soft_prompt_compose` does not support `engine: mlx`; "
                        "composed CSPD soft prompts serve via PyTorch / Hugging Face inputs_embeds."
                    ),
                    remedy="Use `engine: actuator` or `trl` (or omit `engine`).",
                    facts={"block": "soft_prompt_compose", "engine": "mlx"},
                )
            )

    elif block == "export-gguf":
        raw_quant = opts.get("quant")
        if raw_quant is not None and (
            opts.get("target_vram") is not None or opts.get("max_kld") is not None
        ):
            if isinstance(raw_quant, str):
                q_items = [p.strip().lower() for p in raw_quant.split(",") if p.strip()]
            elif isinstance(raw_quant, Sequence):
                q_items = [str(p).strip().lower() for p in raw_quant if str(p).strip()]
            else:
                q_items = [str(raw_quant).strip().lower()]
            if q_items and q_items != ["q4_k_m"]:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Explicit `--quant {raw_quant}` cannot be combined with "
                            "`--target-vram` or `--max-kld`, which choose dynamic quantization tiers."
                        ),
                        remedy="Omit `--quant` for dynamic allocation, or omit `--target-vram`/`--max-kld` for a fixed quant type.",
                        facts={
                            "quant": raw_quant,
                            "target_vram": opts.get("target_vram"),
                            "max_kld": opts.get("max_kld"),
                        },
                    )
                )
        if opts.get("allocation") is not None and (
            opts.get("target_vram") is not None or opts.get("max_kld") is not None
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        "`--allocation` cannot be combined with `--target-vram` or `--max-kld`; "
                        "pass either a saved allocation mask or a dynamic target."
                    ),
                    remedy="Omit `--allocation`, or omit `--target-vram` and `--max-kld`.",
                    facts={
                        "allocation": str(opts.get("allocation")),
                        "target_vram": opts.get("target_vram"),
                        "max_kld": opts.get("max_kld"),
                    },
                )
            )
        if opts.get("prune_experts") is not None:
            traits_map = {"arch": traits.model_type}
            if traits.config_loaded and not traits.offline_missing and traits.artifact_kind != "gguf":
                traits_map["is_moe"] = traits.is_moe
            prune_findings: list[CompatibilityFinding] = []
            _check_moe_pruning(
                opts.get("prune_experts"),
                traits_map,
                allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
                findings=prune_findings,
            )
            for pf in prune_findings:
                issues.append(
                    CompatIssue(
                        state=pf.state,
                        code=pf.code,
                        block=block,
                        message=pf.message,
                        remedy=pf.remedy,
                        facts={"prune_experts": opts.get("prune_experts")},
                    )
                )
        if opts.get("trim_vocab") is not None:
            raw_q = opts.get("quant")
            q_list = _normalize_quant_list(raw_q)
            if (
                q_list
                and opts.get("target_vram") is None
                and opts.get("max_kld") is None
                and opts.get("allocation") is None
                and all(q in _UNQUANTIZED_GGUF_TYPES for q in q_list)
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="vocab_trim_after_quantization",
                        block=block,
                        message=(
                            "Rule-P BPE vocabulary trimming must run on a quantized GGUF so kept "
                            "quantized tensor rows are copied without requantizing."
                        ),
                        remedy="Quantize the GGUF (for example q4_k_m or --target-vram) before applying --trim-vocab.",
                        facts={"quant": raw_q, "trim_vocab": opts.get("trim_vocab")},
                    )
                )
        if opts.get("max_kld") is not None and bool(opts.get("no_judge")):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        "`--max-kld` requires judging quantized tiers against the 16-bit "
                        "reference and cannot be combined with `--no-judge`."
                    ),
                    remedy="Remove `--no-judge` or omit `--max-kld`.",
                    facts={"max_kld": opts.get("max_kld"), "no_judge": True},
                )
            )
        gguf_cal_mode = str(opts.get("calibration_mode") or "full").strip().lower()
        effective_gguf_cal = calibration_data or opts.get("calibration_data")
        has_imatrix_path = bool(opts.get("imatrix_path"))
        if (
            (bool(opts.get("imatrix")) or gguf_cal_mode in {"assistant-dense", "assistant-masked"})
            and not has_imatrix_path
            and effective_gguf_cal is None
            and not has_prior_train
            and not _local_run_has_train_rows(traits.source)
        ):
            issues.append(
                CompatIssue(
                    state="incompatible" if require_data else "degraded",
                    code="calibration_data_missing",
                    block=block,
                    message=(
                        "GGUF importance-matrix calibration (`--imatrix` / "
                        f"`calibration_mode={gguf_cal_mode}`) requires calibration rows when "
                        "targeting an external model without local training data."
                    ),
                    remedy="Pass `--calibration-data FILE` / `--data FILE` (or omit `--imatrix`).",
                    facts={
                        "imatrix": bool(opts.get("imatrix")),
                        "calibration_mode": gguf_cal_mode,
                    },
                )
            )
        untied_output = traits.gguf_drops_output or (
            embeddings_untied and any(a in GGUF_DROPS_OUTPUT for a in traits.architectures)
        )
        if untied_output:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="gguf_drops_output",
                    block=block,
                    message=(
                        f"llama.cpp's GGUF converter drops untied `lm_head.weight` on "
                        f"{list(traits.architectures)}; exporting this model to GGUF would "
                        "corrupt outputs."
                    ),
                    remedy="Skip `rotate` before GGUF on this family, or export to `vllm` / `torchao`.",
                    facts={
                        "architectures": list(traits.architectures),
                        "embeddings_untied": embeddings_untied,
                    },
                )
            )

        if basis_rotated and opts.get("imatrix_path"):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="stale_imatrix_after_rotate",
                    block=block,
                    message=(
                        "Offline weight rotation changes the activation basis and invalidates any "
                        "pre-computed `imatrix_path`."
                    ),
                    remedy="Recompute the importance matrix after `rotate` (`imatrix: true`, no pre-rotation `imatrix_path`).",
                    facts={"imatrix_path": opts.get("imatrix_path")},
                )
            )

        if basis_rotated and _gguf_uses_k_quants(
            opts.get("quant"), opts.get("target_vram"), opts.get("max_kld")
        ):
            issues.append(
                CompatIssue(
                    state="degraded",
                    code="rotate_gguf_kquant_unproven",
                    block=block,
                    message=(
                        "Feeding rotated weights into GGUF K-quants is opt-in and not generally "
                        "proven to improve quality over unrotated imatrix K-quants."
                    ),
                    remedy="Verify quality with downstream quantized evaluation or remove `rotate` for K-quant GGUF.",
                    facts={"quant": opts.get("quant")},
                )
            )

        kv = _normalize_kv(opts.get("kv_quant"))
        kv_v = _normalize_kv(opts.get("kv_quant_v"))
        for kv_label, kv_val in (("kv_quant", kv), ("kv_quant_v", kv_v)):
            if kv_val is not None and kv_val not in GGUF_KV_DTYPES:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="kv_quant_unsupported_runtime",
                        block=block,
                        message=(
                            f"GGUF / llama.cpp does not support `{kv_label}={kv_val!r}`."
                        ),
                        remedy=f"Use one of GGUF's supported KV cache types: {sorted(GGUF_KV_DTYPES)}.",
                        facts={"runtime": "gguf", "kv_quant": kv_val, "allowed": sorted(GGUF_KV_DTYPES)},
                    )
                )
        effective_kv_v = kv_v or kv
        if effective_kv_v is not None and effective_kv_v in GGUF_KV_DTYPES - _GGUF_UNQUANTIZED_KV:
            if traits.head_dim is not None and traits.head_dim % 32 != 0:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="gguf_vcache_head_dim",
                        block=block,
                        message=(
                            f"Quantized GGUF V-cache (`{effective_kv_v}`) requires `head_dim` "
                            f"divisible by 32, but this model has `head_dim={traits.head_dim}`."
                        ),
                        remedy="Use `kv_quant: f16` (or `bf16`) for models whose head_dim is not a multiple of 32.",
                        facts={"head_dim": traits.head_dim, "kv_quant": effective_kv_v},
                    )
                )
        if traits.is_mla and kv is not None and kv_v is not None and kv != kv_v:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="gguf_mla_asymmetric_kv",
                    block=block,
                    message=(
                        f"MLA models require symmetric K and V cache quantization in llama.cpp, "
                        f"got K={kv!r} and V={kv_v!r}."
                    ),
                    remedy="Set matching K and V cache types (omit `kv_quant_v` or match `kv_quant`).",
                    facts={"kv_quant": kv, "kv_quant_v": kv_v},
                )
            )

    elif block == "export-vllm":
        pre = str(opts.get("pre_transform") or "none").strip().lower()
        algo = str(opts.get("algorithm") or "rtn").strip().lower()
        scheme = str(opts.get("scheme") or "FP8_DYNAMIC").strip().upper()
        fp4_flag = bool(opts.get("fp4"))

        if pre in {"quarot", "sparsegpt", "2:4"}:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="vllm_modifier_unavailable",
                    block=block,
                    message=(
                        f"llm-compressor 0.15.0 does not ship `{pre}` (QuaRot and SparseGPT are "
                        "absent / unsupported in vLLM)."
                    ),
                    remedy="Use one of `none`, `spinquant`, `smoothquant`, `awq`, or `quip`.",
                    facts={"pre_transform": pre},
                )
            )
        elif pre == "awq" and algo in {"", "none"}:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="vllm_awq_requires_quantizer",
                    block=block,
                    message="`awq` is a scaling pre-transform only and must be paired with `rtn` or `gptq`.",
                    remedy="Set `algorithm: rtn` or `algorithm: gptq` alongside `pre_transform: awq`.",
                    facts={"pre_transform": pre, "algorithm": algo},
                )
            )
        elif (pre, algo) not in _VLLM_VERIFIED_PAIRS:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="vllm_unverified_modifier_pair",
                    block=block,
                    message=(
                        f"Unsupported llm-compressor modifier combination "
                        f"`pre_transform={pre!r}` + `algorithm={algo!r}`."
                    ),
                    remedy=(
                        "Use an upstream-verified pair: (none + rtn/gptq/autoround), "
                        "(spinquant + rtn), (smoothquant + rtn on W8A8/FP8), "
                        "(awq + rtn/gptq), or (quip + gptq)."
                    ),
                    facts={"pre_transform": pre, "algorithm": algo},
                )
            )
        elif pre == "smoothquant" and not (scheme == "W8A8" or scheme.startswith("FP8")):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="vllm_smoothquant_scheme_mismatch",
                    block=block,
                    message=(
                        f"`smoothquant` is verified only with W8A8 or FP8 schemes, got {scheme!r}."
                    ),
                    remedy="Use `scheme: W8A8`, `FP8_DYNAMIC`, or `FP8_BLOCK` with `smoothquant`, or switch to `awq`/`none`.",
                    facts={"pre_transform": pre, "scheme": scheme},
                )
            )

        if scheme in _VLLM_FP4_AMBIGUOUS or (scheme == "W4A4" and fp4_flag):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="vllm_w4a4_fp4_conflation",
                    block=block,
                    message=(
                        f"Scheme {scheme!r} conflates integer W4A4 with floating-point FP4; "
                        "in llm-compressor `W4A4` is integer 4-bit, not FP4."
                    ),
                    remedy="Use `NVFP4` or `MXFP4` for 4-bit floating-point, or `W4A4` without FP4 for integer 4-bit.",
                    facts={"scheme": scheme, "fp4": fp4_flag},
                )
            )
        elif scheme not in _VLLM_KNOWN_SCHEMES:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="vllm_unknown_scheme",
                    block=block,
                    message=f"Unknown llm-compressor scheme {scheme!r}.",
                    remedy=f"Use a supported scheme: {sorted(_VLLM_KNOWN_SCHEMES)}.",
                    facts={"scheme": scheme},
                )
            )

        kv = _normalize_kv(opts.get("kv_quant"))
        if kv is not None:
            if kv not in VLLM_KV_DTYPES:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="kv_quant_unsupported_runtime",
                        block=block,
                        message=f"vLLM does not support `kv_quant={kv!r}`.",
                        remedy=f"Use one of vLLM's supported KV cache types: {sorted(VLLM_KV_DTYPES)}.",
                        facts={"runtime": "vllm", "kv_quant": kv, "allowed": sorted(VLLM_KV_DTYPES)},
                    )
                )
            elif kv == "fp8" and (traits.is_fused_qkv or traits.is_mla):
                reason = "MLA" if traits.is_mla else "fused QKV"
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="vllm_kv_fp8_requires_separate_kv",
                        block=block,
                        message=(
                            f"vLLM FP8 KV-cache quantization requires separate `k_proj`/`v_proj` "
                            f"layers, which this {reason} model ({traits.model_type}) does not have."
                        ),
                        remedy="Remove `kv_quant: fp8` (use `f16` or `bf16` KV cache).",
                        facts={
                            "model_type": traits.model_type,
                            "is_fused_qkv": traits.is_fused_qkv,
                            "is_mla": traits.is_mla,
                        },
                    )
                )

        gguf_only = [
            f
            for f in ("ollama", "kv_quant_v", "imatrix_path")
            if opts.get(f) is not None
        ]
        if gguf_only:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`export-vllm` does not support GGUF-only option(s): {', '.join(gguf_only)}.",
                    remedy="Remove those options or switch `runtime: gguf`.",
                    facts={"runtime": "vllm", "unsupported_fields": gguf_only},
                )
            )
        if fp4_flag and scheme not in {"NVFP4", "MXFP4", "W4A4"} and scheme not in _VLLM_FP4_AMBIGUOUS:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`fp4: true` conflicts with non-FP4 scheme {scheme!r}.",
                    remedy="Use `scheme: NVFP4` or `MXFP4`, or remove `fp4: true`.",
                    facts={"scheme": scheme, "fp4": True},
                )
            )

        known_min_sm = (
            min(resolved_machine.compute_caps_sm) if resolved_machine.compute_caps_sm else None
        )
        if scheme == "NVFP4" and resolved_machine.kind == "cuda":
            if known_min_sm is not None and known_min_sm < 75:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="sm_unsupported",
                        block=block,
                        message=f"vLLM NVFP4 requires at least SM 75, found SM {known_min_sm}.",
                        remedy="Use a Turing (SM 75) or newer NVIDIA GPU, or export to GGUF.",
                        facts={"sm": known_min_sm, "min_sm": 75, "scheme": scheme},
                    )
                )
            elif known_min_sm is not None and known_min_sm < 100:
                issues.append(
                    CompatIssue(
                        state="degraded",
                        code="vllm_nvfp4_below_sm100",
                        block=block,
                        message=(
                            f"NVFP4 on SM {known_min_sm} (below Blackwell SM 100) runs in degraded "
                            "weight-only fallback mode without native FP4 tensor cores."
                        ),
                        remedy="Use Blackwell (SM 100+) for native NVFP4 speed, or `W4A16`/`FP8_DYNAMIC` on Ada/Ampere.",
                        facts={"sm": known_min_sm, "recommended_sm": 100, "scheme": scheme},
                    )
                )
            elif sm is None:
                issues.append(
                    CompatIssue(
                        state="degraded",
                        code="sm_unknown",
                        block=block,
                        message=(
                            "vLLM `NVFP4` is hardware-sensitive (requires SM 75+, native FP4 on "
                            "Blackwell SM 100+), but GPU compute capability could not be verified "
                            "on this host."
                        ),
                        remedy=(
                            "Verify every visible NVIDIA GPU's compute capability supports NVFP4, "
                            "or choose a portable scheme such as `W4A16`."
                        ),
                        facts={
                            "scheme": scheme,
                            "recommended_sm": 100,
                            "known_sm": list(resolved_machine.compute_caps_sm),
                        },
                    )
                )
        elif resolved_machine.kind == "cuda" and sm is None and (
            scheme in {"FP8", "FP8_DYNAMIC", "FP8_BLOCK", "MXFP4"} or kv == "fp8"
        ):
            rec_sm = 100 if scheme == "MXFP4" else 89
            issues.append(
                CompatIssue(
                    state="degraded",
                    code="sm_unknown",
                    block=block,
                    message=(
                        f"vLLM `{scheme}`"
                        + (" with FP8 KV cache" if kv == "fp8" and not scheme.startswith("FP8") else "")
                        + f" is hardware-sensitive (native support on SM {rec_sm}+), but GPU "
                        "compute capability could not be verified on this host."
                    ),
                    remedy=(
                        f"Verify every visible NVIDIA GPU supports SM {rec_sm}+, or choose a "
                        "portable scheme such as `W4A16`."
                    ),
                    facts={
                        "scheme": scheme,
                        "kv_quant": kv,
                        "recommended_sm": rec_sm,
                        "known_sm": list(resolved_machine.compute_caps_sm),
                    },
                )
            )

        vllm_needs_cal = (
            algo in {"gptq", "autoround"}
            or pre in {"smoothquant", "awq"}
            or kv == "fp8"
        )
        effective_vllm_cal = calibration_data or opts.get("calibration_data")
        if (
            vllm_needs_cal
            and effective_vllm_cal is None
            and not has_prior_train
            and not _local_run_has_train_rows(traits.source)
        ):
            issues.append(
                CompatIssue(
                    state="incompatible" if require_data else "degraded",
                    code="calibration_data_missing",
                    block=block,
                    message=(
                        f"`export-vllm` ({scheme}, pre_transform={pre}, algorithm={algo}, "
                        f"kv_quant={kv or 'none'}) requires calibration rows when targeting an "
                        "external model without local training data."
                    ),
                    remedy="Pass `--calibration-data FILE` (or set `calibration_data` in the pipeline recipe).",
                    facts={
                        "scheme": scheme,
                        "pre_transform": pre,
                        "algorithm": algo,
                        "kv_quant": kv,
                    },
                )
            )

    elif block == "export-mlx":
        if traits.non_interval_hybrid:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        "Apple Silicon MLX (`export-mlx`) requires a fixed full-attention "
                        "interval (`(layer + 1) % k == 0`), but this hybrid model uses "
                        "non-interval full-attention layer placement."
                    ),
                    remedy=(
                        "Use a fixed-interval layout in `convert` (default `full_attn_ratio: 0.25` "
                        "or evenly spaced `full_attn_layers` such as `3,7,11,...`), or export "
                        "to `gguf` or `vllm` instead."
                    ),
                    facts={
                        "model_type": traits.model_type,
                        "full_attention_interval": traits.full_attention_interval,
                        "non_interval_hybrid": True,
                    },
                )
            )
        mlx_method = str(opts.get("mlx_method") or "convert").strip().lower()
        q_mode = str(opts.get("q_mode") or "affine").strip().lower()
        q_bits = opts.get("q_bits")
        q_group_size = opts.get("q_group_size")
        quant_predicate = opts.get("quant_predicate")

        if mlx_method not in _MLX_METHODS:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="mlx_unknown_method",
                    block=block,
                    message=f"Unknown MLX compression method {mlx_method!r}.",
                    remedy=f"Choose one of {sorted(_MLX_METHODS)}.",
                    facts={"mlx_method": mlx_method},
                )
            )

        if q_mode in MLX_FIXED_MODES:
            if mlx_method not in {"convert", "dwq"}:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"MLX `{mlx_method}` only supports `q_mode: affine`, got {q_mode!r}."
                        ),
                        remedy=f"Use `mlx_method: convert` for `{q_mode}` or set `q_mode: affine`.",
                        facts={"mlx_method": mlx_method, "q_mode": q_mode},
                    )
                )
            req_group, req_bits = MLX_FIXED_MODES[q_mode]
            if (q_bits is not None and int(q_bits) != req_bits) or (
                q_group_size is not None and int(q_group_size) != req_group
            ):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_mode_fixed_params",
                        block=block,
                        message=(
                            f"MLX `q_mode={q_mode!r}` requires fixed "
                            f"`q_group_size={req_group}` and `q_bits={req_bits}`, got "
                            f"q_group_size={q_group_size!r}, q_bits={q_bits!r}."
                        ),
                        remedy=f"Set `q_group_size: {req_group}` and `q_bits: {req_bits}` (or omit both).",
                        facts={
                            "q_mode": q_mode,
                            "required_group_size": req_group,
                            "required_bits": req_bits,
                            "q_group_size": q_group_size,
                            "q_bits": q_bits,
                        },
                    )
                )
        elif q_mode == "affine":
            if q_bits is not None and int(q_bits) not in _MLX_AFFINE_BITS:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_invalid_q_bits",
                        block=block,
                        message=f"MLX affine quantization supports bits {sorted(_MLX_AFFINE_BITS)}, got {q_bits!r}.",
                        remedy="Choose `q_bits` in {2, 3, 4, 5, 6, 8}.",
                        facts={"q_bits": q_bits},
                    )
                )
            if q_group_size is not None and int(q_group_size) not in _MLX_AFFINE_GROUP_SIZES:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_invalid_group_size",
                        block=block,
                        message=(
                            f"MLX affine quantization supports group sizes "
                            f"{sorted(_MLX_AFFINE_GROUP_SIZES)}, got {q_group_size!r}."
                        ),
                        remedy="Choose `q_group_size` in {32, 64, 128}.",
                        facts={"q_group_size": q_group_size},
                    )
                )
        else:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="mlx_unknown_mode",
                    block=block,
                    message=f"Unknown MLX quantization mode {q_mode!r}.",
                    remedy="Choose `q_mode` in {affine, mxfp4, nvfp4, mxfp8}.",
                    facts={"q_mode": q_mode},
                )
            )

        if quant_predicate is not None:
            pred = str(quant_predicate).strip()
            if q_mode != "affine":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_predicate_requires_affine",
                        block=block,
                        message=(
                            f"`--quant-predicate` ({pred}) requires `q_mode: affine`, "
                            f"not {q_mode!r}."
                        ),
                        remedy="Set `q_mode: affine` or remove `quant_predicate`.",
                        facts={"quant_predicate": pred, "q_mode": q_mode},
                    )
                )
            elif pred not in MLX_QUANT_PREDICATES:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_unknown_predicate",
                        block=block,
                        message=f"Unknown MLX quant predicate {pred!r}.",
                        remedy=f"Use one of {sorted(MLX_QUANT_PREDICATES)}.",
                        facts={"quant_predicate": pred},
                    )
                )

        if mlx_method == "dwq":
            if q_mode != "affine":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_dwq_requires_affine",
                        block=block,
                        message=f"MLX `dwq` requires `q_mode: affine`, got {q_mode!r}.",
                        remedy="Set `q_mode: affine` with `q_bits < 8` for DWQ.",
                        facts={"mlx_method": mlx_method, "q_mode": q_mode},
                    )
                )
            if q_bits is not None and int(q_bits) >= 8:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_dwq_requires_lt8",
                        block=block,
                        message=f"MLX `dwq` requires `q_bits < 8`, got `q_bits={q_bits}`.",
                        remedy="Use `q_bits: 4` (or 2, 3, 5, 6) for DWQ, or `mlx_method: convert` for 8-bit.",
                        facts={"mlx_method": mlx_method, "q_bits": q_bits},
                    )
                )

        if mlx_method == "awq":
            if traits.config_loaded and (traits.model_type or "").lower() not in MLX_AWQ_MODEL_TYPES:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="mlx_awq_unsupported_model",
                        block=block,
                        message=(
                            f"mlx-lm AWQ does not support model type {traits.model_type!r}; "
                            f"supported types: {sorted(MLX_AWQ_MODEL_TYPES)}."
                        ),
                        remedy="Use `mlx_method: gptq`, `dwq`, or `convert` for this model family.",
                        facts={
                            "model_type": traits.model_type,
                            "supported": sorted(MLX_AWQ_MODEL_TYPES),
                        },
                    )
                )
            if _is_offline() and not bool(opts.get("awq_cached")):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="offline_missing",
                        block=block,
                        message=(
                            "mlx-lm AWQ fetches calibration/config data online and cannot run "
                            "offline unless cached."
                        ),
                        remedy="Disable offline mode or use `mlx_method: gptq` / `dwq` with local data.",
                        facts={"mlx_method": mlx_method},
                    )
                )

        if mlx_method == "dynamic-quant":
            from actuator.actuators import _mlx_compress

            target_bpw = opts.get("target_bpw")
            eff_group = int(q_group_size) if q_group_size is not None else 64
            min_bpw, max_bpw = _mlx_compress.dynamic_quant_bpw_bounds(eff_group)
            if target_bpw is None:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message="MLX `dynamic-quant` requires `--target-bpw` (for example 4.5).",
                        remedy=(
                            f"Set `target_bpw` between {min_bpw:.2f} and {max_bpw:.2f} "
                            "(for example `--target-bpw 4.5`)."
                        ),
                        facts={"mlx_method": mlx_method},
                    )
                )
            elif not (min_bpw - 1e-9 <= float(target_bpw) <= max_bpw + 1e-9):
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="budget_infeasible",
                        block=block,
                        message=(
                            f"MLX `dynamic-quant` `target_bpw={target_bpw!r}` is outside the "
                            f"achievable affine range [{min_bpw:.2f}, {max_bpw:.2f}] at "
                            f"`q_group_size={eff_group}`."
                        ),
                        remedy=(
                            f"Set `target_bpw` between {min_bpw:.2f} and {max_bpw:.2f}, or adjust "
                            "`q_group_size`."
                        ),
                        facts={
                            "mlx_method": mlx_method,
                            "target_bpw": target_bpw,
                            "min_bpw": min_bpw,
                            "max_bpw": max_bpw,
                            "q_group_size": eff_group,
                        },
                    )
                )
            elif q_bits is not None:
                low_eff = _mlx_compress.affine_effective_bpw(int(q_bits), eff_group)
                if low_eff > float(target_bpw) + 1e-9 or int(q_bits) >= 8:
                    issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="compat_conflict",
                            block=block,
                            message=(
                                f"Explicit `q_bits={q_bits}` (effective {low_eff:.2f} bpw at "
                                f"q_group_size={eff_group}) conflicts with `target_bpw={target_bpw}`."
                            ),
                            remedy="Omit `q_bits` for `dynamic-quant`, or choose a compatible `q_bits` / `target_bpw`.",
                            facts={
                                "mlx_method": mlx_method,
                                "q_bits": q_bits,
                                "q_group_size": eff_group,
                                "effective_bpw": low_eff,
                                "target_bpw": target_bpw,
                            },
                        )
                    )

        if mlx_method == "gptq":
            if q_bits is not None and int(q_bits) not in {2, 4, 8}:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"MLX `gptq` only supports `q_bits` in {{2, 4, 8}}, "
                            f"got `q_bits={q_bits}`."
                        ),
                        remedy="Choose `q_bits` in {2, 4, 8} for MLX GPTQ.",
                        facts={"mlx_method": mlx_method, "q_bits": q_bits},
                    )
                )

        effective_mlx_cal = calibration_data or opts.get("calibration_data")
        if mlx_method in {"gptq", "awq", "dynamic-quant"} and effective_mlx_cal is not None:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"MLX `{mlx_method}` uses mlx-lm's built-in calibration corpus and does "
                        f"not accept `--calibration-data` ({effective_mlx_cal})."
                    ),
                    remedy="Omit `--calibration-data`, or use `mlx_method: dwq` for local calibration data.",
                    facts={"mlx_method": mlx_method, "calibration_data": str(effective_mlx_cal)},
                )
            )

        kv = _normalize_kv(opts.get("kv_quant"))
        if kv is not None:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"`--kv-quant {kv}` is not supported on `export-mlx` because mlx-lm "
                        "export does not write KV-cache quantization into the exported model."
                    ),
                    remedy="Omit `--kv-quant` during `export-mlx` and pass `--kv-quant 4` or `8` to `actuator eval` or your MLX server instead.",
                    facts={"runtime": "mlx", "kv_quant": kv},
                )
            )

        mlx_gguf_only = [
            f
            for f in ("ollama", "kv_quant_v", "imatrix_path")
            if opts.get(f) is not None
        ]
        if mlx_gguf_only:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`export-mlx` does not support GGUF-only option(s): {', '.join(mlx_gguf_only)}.",
                    remedy="Remove those options or switch `runtime: gguf`.",
                    facts={"runtime": "mlx", "unsupported_fields": mlx_gguf_only},
                )
            )

    elif block == "export-torchao":
        tao_gguf_only = [
            f
            for f in ("ollama", "kv_quant_v", "imatrix_path")
            if opts.get(f) is not None
        ]
        if tao_gguf_only:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`export-torchao` does not support GGUF-only option(s): {', '.join(tao_gguf_only)}.",
                    remedy="Remove those options or switch `runtime: gguf`.",
                    facts={"runtime": "torchao", "unsupported_fields": tao_gguf_only},
                )
            )
        scheme = str(opts.get("scheme") or "int4").strip().lower()
        _check_torchao_scheme_and_hw(
            issues,
            block=block,
            scheme=scheme,
            machine=resolved_machine,
            os_name=os_name,
            arch_name=arch_name,
            is_qat=False,
        )

    elif block == "recover-eora":
        if not has_reference_16bit and not opts.get("against"):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="eora_missing_reference_16bit",
                    block=block,
                    message=(
                        "`recover-eora` requires both the quantized `compressed-tensors` "
                        "checkpoint and its paired 16-bit HF reference model."
                    ),
                    remedy="Run `recover` after a 16-bit -> `export` (`runtime: vllm`) pipeline stage or pass `--against <base_16bit>`.",
                    facts={"has_reference_16bit": has_reference_16bit},
                )
            )
        if traits.is_moe:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        "`recover-eora` is strictly gated to vLLM-verified dense quantized + LoRA "
                        "linear layers and refuses Mixture-of-Experts models."
                    ),
                    remedy="Use `recover-eora` on dense models only, or omit the `recover` stage for MoE checkpoints.",
                    facts={"is_moe": True, "model_type": traits.model_type},
                )
            )
        rank_val = opts.get("rank")
        if rank_val is not None and (
            isinstance(rank_val, bool) or not isinstance(rank_val, int) or rank_val <= 0
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`recover-eora` rank must be a positive integer, got {rank_val!r}.",
                    remedy="Set `rank` to a positive integer (e.g. 64).",
                    facts={"rank": rank_val},
                )
            )
        tikh_val = opts.get("tikhonov")
        if tikh_val is not None and (
            isinstance(tikh_val, bool) or not isinstance(tikh_val, (int, float)) or tikh_val <= 0
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`recover-eora` tikhonov damping must be positive, got {tikh_val!r}.",
                    remedy="Set `tikhonov` to a small positive value (e.g. 1e-4).",
                    facts={"tikhonov": tikh_val},
                )
            )
        adp_check = opts.get("adapter_dir")
        q_check = opts.get("quantized_dir")
        if adp_check and q_check:
            from actuator.compress.eora import verify_eora_binding

            bound_ok, bound_reason = verify_eora_binding(adp_check, q_check)
            if not bound_ok:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="eora_digest_mismatch",
                        block=block,
                        message=bound_reason,
                        remedy="Re-run `actuator compress recover` against the current quantized checkpoint.",
                        facts={"adapter_dir": str(adp_check), "quantized_dir": str(q_check)},
                    )
                )

    elif block == "draft-head":
        if not has_reference_16bit and traits.artifact_kind != "hf-16bit":
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="draft_head_missing_reference_16bit",
                    block=block,
                    message="`draft-head` requires a 16-bit Hugging Face target model directory.",
                    remedy="Provide a 16-bit HF checkpoint (not a .gguf file) as the pipeline model or reference.",
                    facts={"artifact_kind": traits.artifact_kind},
                )
            )
        dh_method = str(opts.get("method") or "eagle3").strip().lower()
        if dh_method not in {"eagle3", "mtp"}:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"Unsupported `draft-head` method {dh_method!r}; choose 'eagle3' or 'mtp'.",
                    remedy="Set `method` to 'eagle3' or 'mtp'.",
                    facts={"method": dh_method},
                )
            )
        gguf_out = opts.get("gguf_out")
        if gguf_out:
            if dh_method == "mtp":
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            "`draft-head` with `--gguf-out` supports `method: eagle3` only; "
                            "MTP draft heads are exported on the target model with `actuator export --gguf --mtp`."
                        ),
                        remedy="Remove `--gguf-out` for MTP or switch `--method eagle3`.",
                        facts={"method": dh_method, "gguf_out": str(gguf_out)},
                    )
                )
            draft_arch = opts.get("draft_arch")
            if draft_arch is not None and str(draft_arch) not in EAGLE3_GGUF_ARCHITECTURES:
                supported = ", ".join(sorted(EAGLE3_GGUF_ARCHITECTURES))
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Unsupported EAGLE-3 GGUF draft architecture {draft_arch!r}; "
                            f"llama.cpp supports only: {supported}."
                        ),
                        remedy=f"Export a draft head using one of ({supported}) or omit `--gguf-out`.",
                        facts={
                            "draft_arch": str(draft_arch),
                            "supported": sorted(EAGLE3_GGUF_ARCHITECTURES),
                        },
                    )
                )
            if (
                traits.artifact_kind == "draft-head"
                and traits.architectures
                and not any(a in EAGLE3_GGUF_ARCHITECTURES for a in traits.architectures)
            ):
                supported = ", ".join(sorted(EAGLE3_GGUF_ARCHITECTURES))
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=(
                            f"Draft architecture {list(traits.architectures)!r} is not supported "
                            f"for llama.cpp EAGLE-3 GGUF conversion ({supported})."
                        ),
                        remedy="Omit `--gguf-out` or use a supported EAGLE-3 architecture.",
                        facts={
                            "architectures": list(traits.architectures),
                            "supported": sorted(EAGLE3_GGUF_ARCHITECTURES),
                        },
                    )
                )

    elif block == "compress-search":
        if traits.gguf_drops_output:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="gguf_drops_output",
                    block=block,
                    message=(
                        f"{traits.source} has untied output weights on an architecture where "
                        "llama.cpp drops lm_head during GGUF conversion."
                    ),
                    remedy="Use vLLM or MLX export instead of GGUF quant search for this checkpoint.",
                    facts={"architectures": list(traits.architectures)},
                )
            )
        target_vram = opts.get("target_vram")
        if target_vram is not None:
            from actuator.actuators.dynamic_gguf import parse_vram_budget

            try:
                parse_vram_budget(str(target_vram))
            except Exception as exc:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="compat_conflict",
                        block=block,
                        message=f"Invalid `target_vram` {target_vram!r}: {exc}",
                        remedy="Pass a byte size like `12GB` or `8GiB`.",
                        facts={"target_vram": str(target_vram)},
                    )
                )
        ctx_val = opts.get("context")
        if ctx_val is not None and (
            isinstance(ctx_val, bool) or not isinstance(ctx_val, int) or ctx_val <= 0
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`compress-search` context must be positive, got {ctx_val!r}.",
                    remedy="Pass a positive integer `--context` (e.g. 32768).",
                    facts={"context": ctx_val},
                )
            )
        trials_val = opts.get("trials")
        if trials_val is not None and (
            isinstance(trials_val, bool) or not isinstance(trials_val, int) or trials_val <= 0
        ):
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=f"`compress-search` trials must be positive, got {trials_val!r}.",
                    remedy="Pass a positive integer `--trials` (e.g. 8).",
                    facts={"trials": trials_val},
                )
            )
        kv_list = opts.get("kv_quants")
        if isinstance(kv_list, Sequence) and not isinstance(kv_list, str):
            bad_kvs = [str(k) for k in kv_list if str(k).strip().lower() not in GGUF_KV_DTYPES]
            if bad_kvs:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="kv_quant_unsupported_runtime",
                        block=block,
                        message=f"GGUF search does not support KV quant(s): {', '.join(bad_kvs)}.",
                        remedy=f"Choose from GGUF KV cache types: {sorted(GGUF_KV_DTYPES)}.",
                        facts={"bad_kv_quants": bad_kvs, "allowed": sorted(GGUF_KV_DTYPES)},
                    )
                )

    elif block == "eval-quantized":
        quantized_eval_specs = frozenset({"quantized", "long-context", "agent-env"})
        quantized_artifact_kinds = frozenset({"gguf", "compressed-tensors", "mlx", "torchao"})
        raw_eval = opts.get("eval")
        has_behavioral = bool(
            opts.get("behavioral_checks")
            or opts.get("criteria")
            or opts.get("rubric")
            or opts.get("canary")
            or opts.get("redteam")
            or opts.get("redteam_pack")
        )
        if raw_eval is None:
            eval_specs: tuple[str, ...] = () if has_behavioral else ("quantized",)
        elif isinstance(raw_eval, str):
            eval_specs = tuple(p.strip() for p in raw_eval.split(",") if p.strip())
        elif isinstance(raw_eval, Sequence):
            flattened: list[str] = []
            for item in raw_eval:
                for part in str(item).split(","):
                    cleaned = part.strip()
                    if cleaned:
                        flattened.append(cleaned)
            eval_specs = tuple(flattened)
        else:
            eval_specs = ()
        eval_specs_lower = tuple(s.lower() for s in eval_specs)
        has_quantized_spec = any(s in quantized_eval_specs for s in eval_specs_lower)
        non_quantized_others = [s for s in eval_specs if s.lower() not in quantized_eval_specs]
        if not eval_specs and not has_behavioral:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message="`eval` stage must name at least one evaluation spec (for example `quantized`) or `behavioral_checks`.",
                    remedy="Set `eval: quantized`, a benchmark name, or `behavioral_checks`.",
                    facts={"eval": raw_eval},
                )
            )
        elif has_quantized_spec and non_quantized_others:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"Quantized evaluation ({', '.join(s for s in eval_specs if s.lower() in quantized_eval_specs)}) "
                        f"cannot be mixed with {', '.join(non_quantized_others)} in a single `eval` stage."
                    ),
                    remedy="Split quantized evaluation specs (`quantized`, `long-context`, `agent-env`) and non-quantized benchmarks into separate `eval` stages.",
                    facts={"eval": list(eval_specs), "others": non_quantized_others},
                )
            )
        elif traits.artifact_kind in quantized_artifact_kinds and not has_quantized_spec:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block=block,
                    message=(
                        f"Quantized artifact kind {traits.artifact_kind!r} only supports "
                        f"quantized evaluation specs (`quantized`, `long-context`, `agent-env`) "
                        f"in a pipeline stage, got {', '.join(eval_specs) or 'behavioral_checks'}."
                    ),
                    remedy="Set `eval: quantized` (optionally with `long-context` or `agent-env`) on this `eval` stage.",
                    facts={"artifact_kind": traits.artifact_kind, "eval": list(eval_specs)},
                )
            )

        runtime = str(opts.get("runtime") or "auto").strip().lower()
        if runtime == "auto":
            runtime = last_export_runtime or {
                "gguf": "gguf",
                "compressed-tensors": "vllm",
                "mlx": "mlx",
                "torchao": "torchao",
            }.get(traits.artifact_kind, "auto")
        kv = _normalize_kv(opts.get("kv_quant"))
        if kv is not None:
            allowed_map = {
                "gguf": GGUF_KV_DTYPES,
                "vllm": VLLM_KV_DTYPES,
                "mlx": MLX_KV_DTYPES,
            }
            if runtime in allowed_map and kv not in allowed_map[runtime]:
                issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="kv_quant_unsupported_runtime",
                        block=block,
                        message=(
                            f"Evaluation runtime {runtime!r} does not support `kv_quant={kv!r}`."
                        ),
                        remedy=f"Use a KV dtype supported by {runtime}: {sorted(allowed_map[runtime])}.",
                        facts={
                            "runtime": runtime,
                            "kv_quant": kv,
                            "allowed": sorted(allowed_map[runtime]),
                        },
                    )
                )
        export_kv = _normalize_kv(last_export_kv_quant)
        if export_kv is not None and kv != export_kv:
            issues.append(
                CompatIssue(
                    state="degraded",
                    code="kv_quant_eval_mismatch",
                    block=block,
                    message=(
                        f"Upstream export configured `kv_quant={export_kv!r}`, but `eval` runs "
                        f"with `kv_quant={kv!r}`; verdict scores may not match serving numerics."
                    ),
                    remedy=f"Set `kv_quant: {export_kv}` on the `eval` stage to match the export.",
                    facts={"export_kv_quant": export_kv, "eval_kv_quant": kv},
                )
            )

    if experts_pruned and block in {"export-gguf", "export-vllm", "export-mlx", "export-torchao"}:
        issues.append(
            CompatIssue(
                state="ordered",
                code="ordered_prune_before_export",
                block=block,
                message="MoE expert pruning runs on 16-bit weights before quantization/export.",
                remedy="Keep `prune` strictly before `export`.",
                facts={},
            )
        )

    return CompatReport(state=_worst_state(issues), issues=tuple(issues))


def _check_torchao_scheme_and_hw(
    issues: list[CompatIssue],
    *,
    block: str,
    scheme: str,
    machine: Machine,
    os_name: str,
    arch_name: str,
    is_qat: bool,
) -> None:
    low = scheme.strip().lower()
    if low in TORCHAO_UNSUPPORTED:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="torchao_scheme_unsupported",
                block=block,
                message=f"TorchAO scheme {low!r} cannot be written cleanly on this install.",
                remedy=f"Choose one of {sorted(TORCHAO_SCHEMES)} instead.",
                facts={"scheme": low},
            )
        )
        return
    if low not in TORCHAO_SCHEMES:
        issues.append(
            CompatIssue(
                state="incompatible",
                code="torchao_scheme_unknown",
                block=block,
                message=f"Unknown TorchAO scheme {low!r}.",
                remedy=f"Choose one of {sorted(TORCHAO_SCHEMES)}.",
                facts={"scheme": low},
            )
        )
        return

    if is_qat and not (os_name == "linux" and arch_name in {"x86_64", "amd64"}):
        issues.append(
            CompatIssue(
                state="incompatible",
                code="engine_unavailable",
                block=block,
                message=f"TorchAO QAT ({low}) requires Linux x86_64, not {os_name}/{arch_name}.",
                remedy="Run TorchAO QAT on a Linux x86_64 NVIDIA host.",
                facts={"scheme": low, "host_os": os_name, "host_arch": arch_name},
            )
        )

    min_sm: int | None = None
    if low in {"nvfp4", "mxfp4", "mxfp8"}:
        min_sm = 100
    elif low == "fp8-fp8":
        min_sm = 89
    elif low == "int4":
        min_sm = 80

    if min_sm is not None:
        sm = machine.min_compute_cap_sm
        known_min = min(machine.compute_caps_sm) if machine.compute_caps_sm else None
        if machine.kind != "cuda":
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="sm_unsupported",
                    block=block,
                    message=(
                        f"TorchAO `{low}` requires an NVIDIA CUDA GPU with SM {min_sm}+, "
                        f"not {machine.kind}."
                    ),
                    remedy=f"Run on an NVIDIA SM {min_sm}+ GPU or choose a portable format like GGUF.",
                    facts={"scheme": low, "min_sm": min_sm, "machine_kind": machine.kind},
                )
            )
        elif known_min is not None and known_min < min_sm:
            issues.append(
                CompatIssue(
                    state="incompatible",
                    code="sm_unsupported",
                    block=block,
                    message=(
                        f"TorchAO `{low}` requires NVIDIA SM {min_sm}+, "
                        f"but detected GPU compute capability is SM {known_min}."
                    ),
                    remedy=f"Run on SM {min_sm}+ hardware or select a lower-SM scheme.",
                    facts={"scheme": low, "min_sm": min_sm, "sm": known_min},
                )
            )
        elif sm is None:
            issues.append(
                CompatIssue(
                    state="degraded",
                    code="sm_unknown",
                    block=block,
                    message=(
                        f"TorchAO `{low}` requires NVIDIA SM {min_sm}+, but GPU compute "
                        "capability could not be verified on this host."
                    ),
                    remedy=(
                        f"Verify every visible NVIDIA GPU supports SM {min_sm}+ before running "
                        f"`{low}`, or choose a portable format like GGUF."
                    ),
                    facts={
                        "scheme": low,
                        "min_sm": min_sm,
                        "known_sm": list(machine.compute_caps_sm),
                    },
                )
            )


def _stage_to_block_name(stage: StageSpec) -> str:
    kind = stage.kind
    if kind == "export":
        return f"export-{stage.runtime}"
    if kind == "recover":
        return "recover-eora"
    if kind == "draft_head":
        return "draft-head"
    if kind == "eval":
        return "eval-quantized"
    return kind


def _stage_options(stage: StageSpec) -> dict[str, Any]:
    data = stage.model_dump(mode="python")
    if stage.kind == "train":
        training = data.get("training") or {}
        if isinstance(training, Mapping):
            if data.get("qat_scheme") is None and training.get("qat_scheme") is not None:
                data["qat_scheme"] = training.get("qat_scheme")
            if data.get("qat_warmup_steps") is None and training.get("qat_warmup_steps") is not None:
                data["qat_warmup_steps"] = training.get("qat_warmup_steps")
            if data.get("fp8_training") is None and training.get("fp8_training") is not None:
                data["fp8_training"] = training.get("fp8_training")
            if data.get("engine") is None and training.get("engine") is not None:
                data["engine"] = training.get("engine")
    return data


def _train_emits_kind(stage: StageSpec) -> ArtifactKind:
    export_mode = getattr(stage, "export_mode", "adapter")
    lora = getattr(stage, "lora", None)
    engine = getattr(stage, "engine", None)
    training = getattr(stage, "training", None)
    if engine is None and isinstance(training, Mapping):
        engine = training.get("engine")
    if export_mode == "merged" or engine == "mlx":
        return "hf-16bit"
    if lora is False:
        return "hf-16bit"
    return "peft-adapter"


def _simulate_convert_layout(
    *,
    num_layers: int | None,
    full_attn_ratio: float | None,
    full_attn_layers: Sequence[int] | None,
) -> tuple[int | None, bool, tuple[str, ...] | None]:
    """Compute simulated ``(full_attention_interval, non_interval_hybrid, layer_types)`` after ``convert``."""
    from actuator.doors.convert import fixed_interval, select_full_attention_layers

    explicit: tuple[int, ...] | None = None
    if full_attn_layers is not None:
        explicit = tuple(sorted({int(i) for i in full_attn_layers}))

    if num_layers is not None and num_layers > 0:
        if explicit is not None and any(i < 0 or i >= num_layers for i in explicit):
            return None, True, None
        ratio = 0.25 if full_attn_ratio is None else float(full_attn_ratio)
        full_set = set(
            select_full_attention_layers(
                num_layers,
                full_attn_ratio=ratio,
                explicit_layers=explicit,
            )
        )
        layer_types = tuple(
            "full_attention" if i in full_set else "linear_attention" for i in range(num_layers)
        )
        interval = fixed_interval(layer_types)
        return interval, interval is None, layer_types

    if explicit is not None:
        if not explicit:
            return None, True, None
        step = explicit[0] + 1
        if step < 1:
            return None, True, None
        expected = tuple(step * (j + 1) - 1 for j in range(len(explicit)))
        if expected == explicit:
            return step, False, None
        return None, True, None

    ratio = 0.25 if full_attn_ratio is None else float(full_attn_ratio)
    if ratio <= 0.0:
        return None, True, None
    inv = 1.0 / ratio
    nearest = round(inv)
    if nearest >= 1 and abs(inv - nearest) < 1e-6:
        return int(nearest), False, None
    return None, True, None


def validate_sequence(
    recipe: PipelineRecipe,
    *,
    machine: Machine | None = None,
    allow_hub: bool = False,
    export_anyway: bool = False,
    host_os: str | None = None,
    host_arch: str | None = None,
    require_data: bool = False,
    available_stages: Collection[str] | None = None,
) -> CompatReport:
    """Validate an entire linear ``PipelineRecipe`` before loading weights or touching disk."""
    resolved_machine, os_name, arch_name = _resolve_host(machine, host_os, host_arch)
    initial_traits = inspect_model_traits(recipe.model, allow_hub=allow_hub)

    all_issues: list[CompatIssue] = []

    # Check global calibration vs eval disjointness (path + row-level overlap) across recipe + all stages.
    cal_refs: list[tuple[str, str]] = []
    eval_refs: list[tuple[str, str]] = []
    top_cal = _canonical_data_ref(recipe.calibration_data)
    top_eval = _canonical_data_ref(recipe.eval_data)
    if top_cal:
        cal_refs.append(("recipe.calibration_data", top_cal))
    if top_eval:
        eval_refs.append(("recipe.eval_data", top_eval))
    for idx, stage in enumerate(recipe.stages, start=1):
        s_cal = _canonical_data_ref(getattr(stage, "calibration_data", None))
        if s_cal:
            cal_refs.append((f"stages[{idx - 1}].calibration_data", s_cal))
        if stage.kind == "convert":
            for field_name in ("web_data", "chat_data"):
                s_conv = _canonical_data_ref(getattr(stage, field_name, None))
                if s_conv:
                    cal_refs.append((f"stages[{idx - 1}].{field_name}", s_conv))
        s_eval = _canonical_data_ref(
            getattr(stage, "eval_data", None) or (getattr(stage, "data", None) if stage.kind == "eval" else None)
        )
        if s_eval:
            eval_refs.append((f"stages[{idx - 1}].eval_data", s_eval))

    overlap_reported: set[tuple[str, str]] = set()
    for cal_src, cal_val in cal_refs:
        for eval_src, eval_val in eval_refs:
            pair_key = (cal_val, eval_val)
            if pair_key in overlap_reported:
                continue
            ov_issue = _check_data_overlap(
                cal_val,
                eval_val,
                block="pipeline",
                cal_label=cal_src,
                eval_label=eval_src,
            )
            if ov_issue is not None:
                overlap_reported.add(pair_key)
                all_issues.append(ov_issue)

    quantized_eval_specs = frozenset({"quantized", "long-context", "agent-env"})
    quantized_artifact_kinds = frozenset({"gguf", "compressed-tensors", "mlx", "torchao"})
    current_traits = initial_traits
    has_reference_16bit = initial_traits.artifact_kind == "hf-16bit"
    has_prior_train = False
    has_prior_circuit_breaker = False
    has_prior_surgery = False
    has_prior_surgery_heal = False
    has_prior_convert = False
    post_convert_only_seen: list[str] = []
    has_initial_unseen = _local_run_has_unseen_split(recipe.model)
    active_calibration_data: str | None = recipe.calibration_data
    basis_rotated = False
    embeddings_untied = initial_traits.tie_word_embeddings is False
    experts_pruned = False
    has_draft_head = False
    has_eora_adapter = False
    last_quantized_kind: ArtifactKind | None = (
        initial_traits.artifact_kind
        if initial_traits.artifact_kind in quantized_artifact_kinds
        else None
    )
    last_export_runtime: str | None = None
    last_export_kv_quant: str | None = None
    weight_mutating_kinds = {"train", "merge", "surgery", "convert", "rotate", "prune", "export"}

    # Pre-scan for opposing behavioral objectives in one pipeline (advisory `degraded` warning,
    # NOT `incompatible` — reserve `incompatible` strictly for mechanical/artifact constraints).
    pipeline_has_preserve_safety = False
    pipeline_has_refusal_surgery = False
    for st in recipe.stages:
        if st.kind == "train":
            st_opts = _stage_options(st)
            st_ctrl = st_opts.get("control") if isinstance(st_opts.get("control"), Mapping) else {}
            st_pres = st_ctrl.get("preserve") if isinstance(st_ctrl.get("preserve"), Mapping) else {}
            if bool(st_opts.get("preserve_safety")) or bool(st_pres.get("safety_anchor")):
                pipeline_has_preserve_safety = True
        elif st.kind == "surgery":
            st_opts = _stage_options(st)
            st_params = st_opts.get("params") if isinstance(st_opts.get("params"), Mapping) else {}
            st_method = str(st_opts.get("method") or "actuator").strip().lower()
            st_mode = str(st_opts.get("mode") or st_params.get("mode") or "refusal").strip().lower()
            if st_method == "heretic" or st_mode == "refusal":
                pipeline_has_refusal_surgery = True
    if pipeline_has_preserve_safety and pipeline_has_refusal_surgery:
        all_issues.append(
            CompatIssue(
                state="degraded",
                code="goal_conflict_preserve_safety_refusal",
                block="surgery",
                message=(
                    "Pipeline combines `train(preserve_safety=True)` with `surgery(mode=refusal)`, "
                    "which have opposing behavioral objectives (anchoring safety refusals then "
                    "removing all refusals)."
                ),
                remedy=(
                    "Use `mode: overrefusal` or `mode: topic` with `protect: safety:harmful` to "
                    "keep safety boundaries intact, or remove `preserve_safety` if full refusal "
                    "removal is intentional."
                ),
                facts={"preserve_safety": True, "surgery_mode": "refusal"},
            )
        )

    for idx, stage in enumerate(recipe.stages, start=1):
        block = _stage_to_block_name(stage)
        opts = _stage_options(stage)

        # Enforce ordering invariants after draft_head and recover-eora.
        if stage.kind == "convert" and post_convert_only_seen:
            seen_list = ", ".join(dict.fromkeys(post_convert_only_seen))
            all_issues.append(
                CompatIssue(
                    state="incompatible",
                    code="compat_conflict",
                    block="convert",
                    message=(
                        f"Stage {idx} (`convert`) cannot run after `{seen_list}`; "
                        "architecture conversion must precede rotate, prune, export, "
                        "recover, draft_head, eval, and quant_search."
                    ),
                    remedy=(
                        f"Move `convert` before `{post_convert_only_seen[0]}` "
                        "(only `merge`, `surgery`, or pre-conversion 16-bit `train` may precede `convert`)."
                    ),
                    facts={
                        "stage_index": idx,
                        "preceded_by": list(dict.fromkeys(post_convert_only_seen)),
                    },
                )
            )
        if has_draft_head and stage.kind in weight_mutating_kinds:
            all_issues.append(
                CompatIssue(
                    state="incompatible",
                    code="mutation_after_draft_head",
                    block=block,
                    message=(
                        f"Stage {idx} (`{block}`) mutates weights after `draft-head`; "
                        "draft heads must run last after all weight mutations."
                    ),
                    remedy=f"Move `{block}` before `draft_head` (only `eval` may follow `draft_head`).",
                    facts={"stage_index": idx, "block": block},
                )
            )
        if has_eora_adapter and stage.kind in weight_mutating_kinds:
            all_issues.append(
                CompatIssue(
                    state="incompatible",
                    code="mutation_after_eora",
                    block=block,
                    message=(
                        f"Stage {idx} (`{block}`) mutates or requantizes weights after `recover-eora`, "
                        "which invalidates the EoRA recovery adapter bound to the quantized checkpoint."
                    ),
                    remedy="Keep `recover` after final quantization; only `eval` or `draft_head` may follow.",
                    facts={"stage_index": idx, "block": block},
                )
            )

        # Draft head consumes reference_16bit even after an export stage!
        stage_traits = current_traits
        eval_specs_seq: tuple[str, ...] = ()
        is_quantized_eval = False
        run_kld = False
        if stage.kind == "eval":
            raw_ev = stage.eval
            if raw_ev is None:
                eval_specs_seq = ()
            elif isinstance(raw_ev, str):
                eval_specs_seq = tuple(p.strip() for p in raw_ev.split(",") if p.strip())
            else:
                flat_ev: list[str] = []
                for item in raw_ev:
                    for part in str(item).split(","):
                        cleaned = part.strip()
                        if cleaned:
                            flat_ev.append(cleaned)
                eval_specs_seq = tuple(flat_ev)
            eval_specs_lower_seq = tuple(s.lower() for s in eval_specs_seq)
            eval_specs_set = set(eval_specs_lower_seq)
            is_implicit_quantized = (
                not eval_specs_seq
                and not stage.behavioral_checks
                and current_traits.artifact_kind in quantized_artifact_kinds
            )
            run_kld = ("quantized" in eval_specs_set) or is_implicit_quantized
            is_quantized_eval = bool(eval_specs_set & quantized_eval_specs) or is_implicit_quantized
            if is_quantized_eval:
                effective_q_kind: ArtifactKind | None = None
                if current_traits.artifact_kind in quantized_artifact_kinds:
                    effective_q_kind = current_traits.artifact_kind
                elif current_traits.artifact_kind == "draft-head" or (
                    current_traits.artifact_kind == "peft-adapter" and has_eora_adapter
                ):
                    effective_q_kind = last_quantized_kind

                if effective_q_kind is not None:
                    if stage_traits.artifact_kind != effective_q_kind:
                        stage_traits = ModelTraits(
                            **{**current_traits.__dict__, "artifact_kind": effective_q_kind}
                        )
                else:
                    stage_runtime = str(opts.get("runtime") or "auto").strip().lower()
                    all_issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="artifact_kind_mismatch",
                            block="eval-quantized",
                            message=(
                                f"Stage {idx} (`eval: {', '.join(eval_specs_seq) or 'quantized'}`) "
                                f"requires a preceding quantized artifact (gguf, compressed-tensors, "
                                f"mlx, or torchao), but the active artifact is unquantized "
                                f"{current_traits.artifact_kind!r} (runtime={stage_runtime!r})."
                            ),
                            remedy=(
                                "Add a quantized `export` stage before `eval: quantized`, or use a "
                                "non-quantized evaluation spec (for example `eval: heldout` or "
                                "`eval: canary`) for unquantized 16-bit / draft-head pipelines."
                            ),
                            facts={
                                "stage_index": idx,
                                "artifact_kind": current_traits.artifact_kind,
                                "runtime": stage_runtime,
                                "eval": list(eval_specs_seq),
                            },
                        )
                    )
        if stage.kind == "draft_head" and has_reference_16bit:
            stage_traits = ModelTraits(
                **{
                    **current_traits.__dict__,
                    "artifact_kind": "hf-16bit",
                }
            )
            if current_traits.artifact_kind != "hf-16bit":
                all_issues.append(
                    CompatIssue(
                        state="ordered",
                        code="ordered_draft_head_after_export",
                        block=block,
                        message=(
                            "`draft-head` runs after weight quantization using the preserved "
                            "16-bit HF reference checkpoint."
                        ),
                        remedy="Keep `draft_head` after all weight mutations.",
                        facts={"stage_index": idx},
                    )
                )

        # Record valid ordering contracts when stages compose in required sequence.
        if stage.kind == "merge" and current_traits.artifact_kind == "peft-adapter":
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_merge_adapter",
                    block=block,
                    message="LoRA adapter is merged into 16-bit weights before downstream stages.",
                    remedy="Keep `merge` before `rotate`, `prune`, or `export`.",
                    facts={"stage_index": idx},
                )
            )
        if stage.kind == "surgery":
            if basis_rotated:
                all_issues.append(
                    CompatIssue(
                        state="incompatible",
                        code="surgery_after_rotate",
                        block=block,
                        message=(
                            f"Stage {idx} (`surgery`) runs after offline weight rotation (`rotate`), "
                            "which changes the residual/attention basis and invalidates directional "
                            "and null-space surgery."
                        ),
                        remedy="Move `surgery` strictly before `rotate` (and before `export`).",
                        facts={"stage_index": idx, "basis_rotated": True},
                    )
                )
            s_params = opts.get("params") if isinstance(opts.get("params"), Mapping) else {}
            s_method = str(opts.get("method") or "actuator").strip().lower()
            s_mode = str(opts.get("mode") or s_params.get("mode") or "refusal").strip().lower()
            s_heal = bool(opts.get("heal") or s_params.get("heal"))
            if has_prior_circuit_breaker and s_mode == "overrefusal":
                all_issues.append(
                    CompatIssue(
                        state="ordered",
                        code="ordered_circuit_breaker_before_overrefusal",
                        block=block,
                        message=(
                            "Circuit breaker hardening precedes over-refusal calibration "
                            "(V_over orthogonal to V_harm)."
                        ),
                        remedy="Keep `train(method=circuit_breaker)` before `surgery(mode=overrefusal)`.",
                        facts={"stage_index": idx, "mode": s_mode},
                    )
                )
            elif has_prior_train and current_traits.artifact_kind in ("hf-16bit", "peft-adapter"):
                all_issues.append(
                    CompatIssue(
                        state="ordered",
                        code="ordered_train_before_surgery",
                        block=block,
                        message=(
                            "Surgery runs after training on 16-bit weights "
                            "(merging any LoRA adapter before weight modification)."
                        ),
                        remedy="Keep `train` before `surgery` and `surgery` before `rotate`/`export`.",
                        facts={"stage_index": idx, "method": s_method, "mode": s_mode},
                    )
                )
            if s_heal and current_traits.artifact_kind in ("hf-16bit", "peft-adapter"):
                all_issues.append(
                    CompatIssue(
                        state="ordered",
                        code="ordered_surgery_heal",
                        block=block,
                        message=(
                            "Post-surgery KL recovery healing runs immediately after directional "
                            "orthogonalization on 16-bit weights before export."
                        ),
                        remedy="Keep `heal: true` inside `surgery` before any `export` stage.",
                        facts={"stage_index": idx, "heal": True},
                    )
                )
        if stage.kind == "rotate" and has_prior_surgery:
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_surgery_before_rotate",
                    block=block,
                    message=(
                        "Surgery runs on 16-bit weights strictly before offline orthogonal "
                        "rotation (`rotate`)."
                    ),
                    remedy="Keep `surgery` strictly before `rotate` and `export`.",
                    facts={"stage_index": idx},
                )
            )
        if stage.kind == "export" and has_prior_surgery:
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code=(
                        "ordered_surgery_heal_before_export"
                        if has_prior_surgery_heal
                        else "ordered_surgery_before_export"
                    ),
                    block=block,
                    message=(
                        "Directional surgery (and KL healing) runs on 16-bit weights before "
                        "quantization/export."
                        if has_prior_surgery_heal
                        else "Directional surgery runs on 16-bit weights before quantization/export."
                    ),
                    remedy="Keep `surgery` strictly before `export`.",
                    facts={"stage_index": idx, "healed": has_prior_surgery_heal},
                )
            )
        if stage.kind == "export" and basis_rotated:
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_rotate_before_export",
                    block=block,
                    message="Offline weight rotation precedes quantization/export.",
                    remedy="Keep `rotate` strictly before `export`.",
                    facts={"stage_index": idx},
                )
            )
        if stage.kind in {"rotate", "export"} and has_prior_convert:
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code=f"ordered_convert_before_{stage.kind}",
                    block=block,
                    message=(
                        f"Architecture conversion runs on 16-bit dense weights before `{stage.kind}`."
                    ),
                    remedy=f"Keep `convert` strictly before `{stage.kind}`.",
                    facts={"stage_index": idx},
                )
            )
        if stage.kind == "recover" and current_traits.artifact_kind == "compressed-tensors" and has_reference_16bit:
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_eora_after_vllm_export",
                    block=block,
                    message="`recover-eora` runs on the quantized compressed-tensors checkpoint paired with the 16-bit reference.",
                    remedy="Do not requantize after `recover`.",
                    facts={"stage_index": idx},
                )
            )

        stage_cal = opts.get("calibration_data")
        effective_stage_cal = stage_cal or active_calibration_data
        stage_eval = (
            opts.get("eval_data")
            or (opts.get("data") if stage.kind == "eval" else None)
            or recipe.eval_data
        )
        stage_report = validate_block(
            block,
            stage_traits,
            options=opts,
            machine=resolved_machine,
            export_anyway=export_anyway,
            calibration_data=effective_stage_cal,
            eval_data=stage_eval,
            host_os=os_name,
            host_arch=arch_name,
            has_reference_16bit=has_reference_16bit,
            basis_rotated=basis_rotated,
            embeddings_untied=embeddings_untied,
            experts_pruned=experts_pruned,
            last_export_runtime=last_export_runtime,
            last_export_kv_quant=last_export_kv_quant,
            require_data=require_data,
            has_prior_train=has_prior_train,
            allow_unavailable=(available_stages is not None and stage.kind in available_stages),
        )
        # Avoid duplicating offline_missing or calibration_eval_overlap across every stage.
        for issue in stage_report.issues:
            if issue.code == "calibration_eval_overlap" and overlap_reported:
                continue
            if issue.code == "offline_missing" and any(
                existing.code == "offline_missing" for existing in all_issues
            ):
                continue
            all_issues.append(issue)

        if stage.kind == "eval":
            if run_kld and not has_prior_train and not has_initial_unseen and not stage_eval:
                all_issues.append(
                    CompatIssue(
                        state="incompatible" if require_data else "degraded",
                        code="eval_data_missing",
                        block="eval-quantized",
                        message=(
                            "Quantized evaluation stage requires unseen evaluation rows, but "
                            "this pipeline has no prior `train` stage, no local run with a "
                            "held-out split, and no `eval_data`."
                        ),
                        remedy="Pass `--eval-data FILE` (or set `eval_data` in the pipeline recipe).",
                        facts={"stage_index": idx},
                    )
                )

        if stage_cal:
            active_calibration_data = str(stage_cal)

        # Advance virtual pipeline state for the next stage.
        contract = BLOCKS[block]
        if stage.kind == "train":
            has_prior_train = True
            last_quantized_kind = None
            t_method = str(opts.get("method") or "sft").strip().lower()
            if t_method in ("circuit_breaker", "circuit-breaker"):
                has_prior_circuit_breaker = True
            emitted = _train_emits_kind(stage)
            current_traits = ModelTraits(**{**current_traits.__dict__, "artifact_kind": emitted})
            if emitted == "hf-16bit":
                has_reference_16bit = True
        elif stage.kind == "merge":
            last_quantized_kind = None
            current_traits = ModelTraits(**{**current_traits.__dict__, "artifact_kind": "hf-16bit"})
            has_reference_16bit = True
        elif stage.kind == "convert":
            has_prior_convert = True
            last_quantized_kind = None
            sim_interval, sim_non_interval, sim_layer_types = _simulate_convert_layout(
                num_layers=current_traits.num_hidden_layers,
                full_attn_ratio=opts.get("full_attn_ratio"),
                full_attn_layers=opts.get("full_attn_layers"),
            )
            current_traits = ModelTraits(
                **{
                    **current_traits.__dict__,
                    "artifact_kind": "hf-16bit",
                    "architectures": ("Qwen3_5ForCausalLM",),
                    "model_type": "qwen3_5_text",
                    "quantization_config": None,
                    "is_moe": False,
                    "is_mla": False,
                    "is_fused_qkv": False,
                    "gguf_drops_output": False,
                    "num_nextn_predict_layers": 0,
                    "is_hybrid": True,
                    "layer_types": sim_layer_types,
                    "full_attention_interval": sim_interval,
                    "non_interval_hybrid": sim_non_interval,
                    "config_loaded": True,
                }
            )
            has_reference_16bit = True
        elif stage.kind == "rotate":
            last_quantized_kind = None
            basis_rotated = True
            embeddings_untied = True
            current_traits = ModelTraits(
                **{
                    **current_traits.__dict__,
                    "artifact_kind": "hf-16bit",
                    "tie_word_embeddings": False,
                    "gguf_drops_output": any(
                        a in GGUF_DROPS_OUTPUT for a in current_traits.architectures
                    ),
                }
            )
            has_reference_16bit = True
        elif stage.kind == "prune":
            last_quantized_kind = None
            experts_pruned = True
            current_traits = ModelTraits(**{**current_traits.__dict__, "artifact_kind": "hf-16bit"})
            has_reference_16bit = True
        elif stage.kind == "surgery":
            last_quantized_kind = None
            has_prior_surgery = True
            s_params = opts.get("params") if isinstance(opts.get("params"), Mapping) else {}
            if bool(opts.get("heal") or s_params.get("heal")):
                has_prior_surgery_heal = True
            s_method = str(opts.get("method") or "actuator").strip().lower()
            s_output = str(opts.get("output") or s_params.get("output") or "merged").strip().lower()
            emitted_s: ArtifactKind = (
                "peft-adapter"
                if s_method in ("actuator", "spellbreaker") and s_output == "adapter"
                else "hf-16bit"
            )
            current_traits = ModelTraits(**{**current_traits.__dict__, "artifact_kind": emitted_s})
            if emitted_s == "hf-16bit":
                has_reference_16bit = True
        elif stage.kind == "export":
            last_export_runtime = stage.runtime
            last_export_kv_quant = _normalize_kv(opts.get("kv_quant"))
            last_quantized_kind = contract.emits
            current_traits = ModelTraits(
                **{**current_traits.__dict__, "artifact_kind": contract.emits}
            )
        elif stage.kind == "recover":
            has_eora_adapter = True
            current_traits = ModelTraits(
                **{**current_traits.__dict__, "artifact_kind": "peft-adapter"}
            )
        elif stage.kind == "draft_head":
            has_draft_head = True
            current_traits = ModelTraits(
                **{**current_traits.__dict__, "artifact_kind": "draft-head"}
            )
        elif stage.kind == "eval":
            # Evaluation does not mutate the active artifact.
            pass

        if stage.kind in _POST_CONVERT_ONLY_STAGES:
            post_convert_only_seen.append(stage.kind)

    return CompatReport(state=_worst_state(all_issues), issues=tuple(all_issues))


validate_pipeline = validate_sequence

# ---------------------------------------------------------------------------
# 7-stage recipe & GGUF structural compatibility validator
# ---------------------------------------------------------------------------

CompatibilityState = Literal["compatible", "ordered", "degraded", "incompatible"]

CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "train",
    "surgery_or_condition",
    "merge_adapter",
    "pre_ptq_structural",
    "quantize_and_package",
    "draft_head",
    "verify",
)
"""Exact 7-stage order for composing model-transformation blocks."""

STAGE_DESCRIPTIONS: dict[str, str] = {
    "train": (
        "Fine-tune, RL, safe SFT, circuit breaker, or QAT "
        "(optional hooks: zclip, fused KL, A-GEM, safety anchor)"
    ),
    "surgery_or_condition": (
        "Directional surgery, over-refusal calibration, or steer bake plus optional "
        "post-surgery healing"
    ),
    "merge_adapter": "Merge a LoRA adapter onto its 16-bit base checkpoint",
    "pre_ptq_structural": (
        "Pre-PTQ transforms in strict sub-order: offline weight rotation, "
        "16-bit GGUF conversion and imatrix calibration, then MoE expert pruning "
        "or stock-safe MLP width slicing with imatrix subsetting"
    ),
    "quantize_and_package": (
        "Post-training quantization (GGUF, vLLM, TorchAO, or MLX) and KV-cache "
        "calibration, followed by Rule-P BPE vocabulary trimming"
    ),
    "draft_head": (
        "Speculative draft-head training (EAGLE-3 or MTP) against the final "
        "frozen target weights and final vocabulary"
    ),
    "verify": (
        "Paired Verdict, behavioral diff, safety/science checks, and "
        "quantized/agent verification on the actual final artifact"
    ),
}

STOCK_ARRAY_FFN_ARCHS: frozenset[str] = frozenset(
    {
        "llama",
        "llama4",
        "deci",
        "gemma3n",
        "hunyuan_dense",
    }
)
"""GGUF architectures whose stock pinned ``llama.cpp`` natively reads per-layer
array ``feed_forward_length`` metadata. Per-layer Wanda MLP width slicing on
architectures outside this set requires a patched runtime
(``allow_custom_runtime=True``)."""

_STAGE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_STAGE_ORDER)}


@dataclass(frozen=True)
class BlockSpec:
    """Declarative metadata for a composable model-transformation block."""

    name: str
    stage: str
    sub_stage: str
    input_format: str
    output_format: str
    stock_runtime_safe: bool
    summary: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stage": self.stage,
            "sub_stage": self.sub_stage,
            "input_format": self.input_format,
            "output_format": self.output_format,
            "stock_runtime_safe": self.stock_runtime_safe,
            "summary": self.summary,
        }


def _spec(
    name: str,
    stage: str,
    sub_stage: str,
    input_format: str,
    output_format: str,
    stock_runtime_safe: bool,
    summary: str,
) -> BlockSpec:
    return BlockSpec(
        name=name,
        stage=stage,
        sub_stage=sub_stage,
        input_format=input_format,
        output_format=output_format,
        stock_runtime_safe=stock_runtime_safe,
        summary=summary,
    )


BLOCK_SPECS: dict[str, BlockSpec] = {
    # Stage 1 (sub-stage 0): pre-train vocabulary adaptation (strictly before core_train / merge / quantize)
    "vocab_adapt": _spec(
        "vocab_adapt",
        "train",
        "0",
        "hf_16bit",
        "hf_16bit",
        True,
        "Opt-in 1-GPU 16-bit vocabulary adaptation (explicit tokens + additive BPE merges) before training.",
    ),
    # Stage 1: train (methods + in-loop hooks share the training stage)
    "sft": _spec(
        "sft",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Supervised fine-tuning (LoRA, QLoRA, or full-weight).",
    ),
    "dpo": _spec(
        "dpo",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Direct Preference Optimization.",
    ),
    "orpo": _spec(
        "orpo",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Odds Ratio Preference Optimization.",
    ),
    "simpo": _spec(
        "simpo",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Simple Preference Optimization (reference-free length-normalized preference loss).",
    ),
    "graft": _spec(
        "graft",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "hf_16bit",
        True,
        "Opt-in GRAFT gradient routing using parallel MLP branches and split-moment AdamW.",
    ),
    "kto": _spec(
        "kto",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Kahneman-Tversky Optimization on unpaired feedback.",
    ),
    "grpo": _spec(
        "grpo",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Group Relative Policy Optimization with verifiable rewards or environments.",
    ),
    "es": _spec(
        "es",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "hf_or_adapter",
        True,
        "Backpropagation-free Evolution Strategies (ES) post-training for verifiable rewards.",
    ),
    "embed": _spec(
        "embed",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "hf_or_adapter",
        True,
        "Bi-encoder text embedding fine-tuning (MNRL, CachedMNRL, CoSENT, Matryoshka).",
    ),
    "rerank": _spec(
        "rerank",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "hf_or_adapter",
        True,
        "Cross-encoder search/retrieval reranker fine-tuning (BCE, CachedMNRL, LambdaLoss).",
    ),
    "decision": _spec(
        "decision",
        "train",
        "1",
        "hf_16bit",
        "specialist_bundle",
        True,
        "Frozen-backbone calibrated decision/classifier ResidualHead specialist (noul, choice, score).",
    ),
    "router": _spec(
        "router",
        "train",
        "1",
        "hf_16bit",
        "specialist_bundle",
        True,
        "Frozen-backbone cost-quality model router MLP specialist with exact upper-envelope lambda sweep.",
    ),
    "cartridge": _spec(
        "cartridge",
        "train",
        "1",
        "hf_16bit",
        "cartridge_bundle (HF inputs_embeds only)",
        True,
        "Frozen-backbone soft-prompt cartridge (context Top-K KL or CSPD RL expert; HF inputs_embeds serving only).",
    ),
    "soft_prompt_compose": _spec(
        "soft_prompt_compose",
        "merge_adapter",
        "3",
        "cartridge_bundle",
        "cartridge_bundle (HF inputs_embeds only)",
        True,
        "Zero-torch CSPD concatenation [P_1; ...; P_N] of compatible soft-prompt cartridge bundles (HF inputs_embeds serving only).",
    ),
    "reward_head": _spec(
        "reward_head",
        "train",
        "1",
        "hf_16bit",
        "specialist_bundle",
        True,
        "Frozen-backbone scalar Linear(H, 1) mixed Bradley-Terry + pointwise BCE reward specialist.",
    ),
    "forge": _spec(
        "forge",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Generational recursive self-improvement (RSI) Forge orchestrator with disjoint confirmation gates and rollback.",
    ),
    "kernel_opt": _spec(
        "kernel_opt",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "hf_or_adapter",
        True,
        "Custom GPU kernel profiling, roofline calibration, 5-stage anti-cheat verification, and serving-kit synthesis.",
    ),
    "distill": _spec(
        "distill",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Off-policy or on-policy knowledge distillation from a teacher model.",
    ),
    "reward": _spec(
        "reward",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Sequence-classification reward model training.",
    ),
    "safe_sft": _spec(
        "safe_sft",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Domain SFT paired with a safety-boundary KL preservation anchor.",
    ),
    "circuit_breaker": _spec(
        "circuit_breaker",
        "train",
        "1",
        "hf_16bit_or_4bit",
        "adapter_or_hf",
        True,
        "Representation rerouting (circuit breakers) with capability-preserving retain loss.",
    ),
    "qat": _spec(
        "qat",
        "train",
        "1",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "Quantization-aware training on full-precision base weights.",
    ),
    "recovery_qat": _spec(
        "recovery_qat",
        "train",
        "1",
        "hf_16bit",
        "hf_16bit",
        True,
        "Sub-4-bit (1.58-bit / 2-bit) straight-through recovery QAT with KL self-distillation.",
    ),
    "zclip": _spec(
        "zclip",
        "train",
        "1",
        "training_loop",
        "training_loop",
        True,
        "Adaptive gradient spike clipping hook during training.",
    ),
    "fused_kl": _spec(
        "fused_kl",
        "train",
        "1",
        "training_loop",
        "training_loop",
        True,
        "Chunked logitless fused CE + KL preservation anchor during training.",
    ),
    "agem": _spec(
        "agem",
        "train",
        "1",
        "training_loop",
        "training_loop",
        True,
        "A-GEM orthogonal gradient projection against an active retain/KL anchor.",
    ),
    "safety_anchor": _spec(
        "safety_anchor",
        "train",
        "1",
        "training_loop",
        "training_loop",
        True,
        "Interleaved safety-boundary KL retain anchor during SFT.",
    ),
    # Stage 2: surgery_or_condition (2b surgery/steer -> 2c heal)
    "abliterate": _spec(
        "abliterate",
        "surgery_or_condition",
        "2b",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "Directional weight orthogonalization for refusal removal.",
    ),
    "spellbreaker": _spec(
        "spellbreaker",
        "surgery_or_condition",
        "2b",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "Attention-only null-space projected Zero-SFT Bounded-IPO uncensoring for reasoning models.",
    ),
    "overrefusal": _spec(
        "overrefusal",
        "surgery_or_condition",
        "2b",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "Gram-Schmidt over-refusal calibration orthogonal to genuine harm directions.",
    ),
    "topic_abliterate": _spec(
        "topic_abliterate",
        "surgery_or_condition",
        "2b",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "User-defined topic directional surgery with optional Gram-Schmidt protected boundary.",
    ),
    "steer_bake": _spec(
        "steer_bake",
        "surgery_or_condition",
        "2b",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "Permanent baking of a steering vector into weights or a LoRA adapter.",
    ),
    "steer_live": _spec(
        "steer_live",
        "surgery_or_condition",
        "2b",
        "hf_16bit",
        "runtime_hook",
        True,
        "Interactive forward-hook steering on a warm PyTorch chat model.",
    ),
    "heal": _spec(
        "heal",
        "surgery_or_condition",
        "2c",
        "hf_16bit",
        "adapter_or_hf",
        True,
        "Short post-surgery adaptive-KL healing pass on harmless prompts.",
    ),
    # Stage 3: merge_adapter
    "merge_adapter": _spec(
        "merge_adapter",
        "merge_adapter",
        "3",
        "adapter_or_hf",
        "hf_16bit",
        True,
        "Merge a LoRA adapter into a standalone 16-bit Hugging Face checkpoint.",
    ),
    # Stage 4: pre_ptq_structural (4a convert -> rotate -> 4b gguf_convert/imatrix -> 4c prune/slice)
    "convert": _spec(
        "convert",
        "pre_ptq_structural",
        "4a",
        "hf_16bit",
        "hf_16bit",
        True,
        "Dense-to-hybrid Gated DeltaNet architecture conversion (Qwen3_5ForCausalLM).",
    ),
    "rotate": _spec(
        "rotate",
        "pre_ptq_structural",
        "4a",
        "hf_16bit",
        "hf_16bit",
        True,
        "Offline orthogonal weight rotation (SpinQuant/Hadamard) before calibration and PTQ.",
    ),
    "gguf_convert": _spec(
        "gguf_convert",
        "pre_ptq_structural",
        "4b",
        "hf_16bit",
        "gguf_16bit",
        True,
        "Convert a 16-bit Hugging Face checkpoint into an unquantized 16-bit GGUF file.",
    ),
    "imatrix": _spec(
        "imatrix",
        "pre_ptq_structural",
        "4b",
        "gguf_16bit",
        "gguf_16bit",
        True,
        "Compute activation importance matrix (imatrix) statistics on 16-bit weights.",
    ),
    "prune_experts": _spec(
        "prune_experts",
        "pre_ptq_structural",
        "4c",
        "gguf_16bit",
        "gguf_16bit",
        True,
        "Physical MoE expert pruning with uniform expert count and automatic imatrix subsetting.",
    ),
    "slice_mlp": _spec(
        "slice_mlp",
        "pre_ptq_structural",
        "4c",
        "gguf_16bit",
        "gguf_16bit",
        False,
        "Wanda per-layer MLP width slicing (stock-safe only on array-FFN GGUF architectures).",
    ),
    "drop_subblocks": _spec(
        "drop_subblocks",
        "pre_ptq_structural",
        "4c",
        "gguf_16bit",
        "gguf_16bit",
        False,
        "Attention or MLP sub-block dropping (requires a custom/patched runtime).",
    ),
    # Stage 5: quantize_and_package (5a PTQ + KV calib -> 5b vocab trim)
    "quantize_gguf": _spec(
        "quantize_gguf",
        "quantize_and_package",
        "5a",
        "gguf_16bit",
        "gguf_quantized",
        True,
        "Uniform GGUF post-training quantization via pinned llama-quantize.",
    ),
    "dynamic_gguf": _spec(
        "dynamic_gguf",
        "quantize_and_package",
        "5a",
        "gguf_16bit",
        "gguf_quantized",
        True,
        "Dynamic mixed-precision GGUF PTQ targeting a VRAM or KLD budget.",
    ),
    "quantize_vllm": _spec(
        "quantize_vllm",
        "quantize_and_package",
        "5a",
        "hf_16bit",
        "vllm_quantized",
        True,
        "vLLM compressed-tensors post-training quantization via llm-compressor.",
    ),
    "quantize_torchao": _spec(
        "quantize_torchao",
        "quantize_and_package",
        "5a",
        "hf_16bit",
        "torchao_quantized",
        True,
        "TorchAO post-training quantization for PyTorch and vLLM.",
    ),
    "quantize_mlx": _spec(
        "quantize_mlx",
        "quantize_and_package",
        "5a",
        "hf_16bit",
        "mlx_quantized",
        True,
        "Apple Silicon MLX post-training quantization via mlx-lm.",
    ),
    "kv_calib": _spec(
        "kv_calib",
        "quantize_and_package",
        "5a",
        "any_model",
        "quantized_artifact",
        True,
        "Long-context KV-cache quantization calibration.",
    ),
    "trim_vocab": _spec(
        "trim_vocab",
        "quantize_and_package",
        "5b",
        "gguf_quantized",
        "gguf_quantized",
        True,
        "Multi-format GGUF vocabulary trimming (gpt2/bpe/gemma4 Rule-P, llama Rule-L, t5 Rule-U) via byte-for-byte quantized row copy with llama-tokenize parity verification.",
    ),
    # Stage 6: draft_head
    "draft_head": _spec(
        "draft_head",
        "draft_head",
        "6",
        "any_artifact",
        "draft_head",
        True,
        "Speculative draft-head training (EAGLE-3 or MTP) against frozen final weights.",
    ),
    # Stage 7: verify
    "verify": _spec(
        "verify",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "End-to-end verification on the final artifact.",
    ),
    "eval_verdict": _spec(
        "eval_verdict",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "Paired statistical held-out Verdict against the original model.",
    ),
    "eval_diff": _spec(
        "eval_diff",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "Behavioral token KL, layer drift, spectral, and concept diff inspector.",
    ),
    "eval_safety": _spec(
        "eval_safety",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "Dual-axis safety refusal and benign over-refusal calibration audit.",
    ),
    "eval_science": _spec(
        "eval_science",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "Scientific retention canary and epistemic calibration check.",
    ),
    "eval_quantized": _spec(
        "eval_quantized",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "Quantized artifact logit parity, perplexity, and speed judgement.",
    ),
    "eval_agent": _spec(
        "eval_agent",
        "verify",
        "7",
        "any_artifact",
        "receipt",
        True,
        "Multi-turn tool-calling and agent episode sanity evaluation.",
    ),
}

_BLOCK_ALIASES: dict[str, str] = {
    "evolution-strategies": "es",
    "evolution_strategies": "es",
    "safe-sft": "safe_sft",
    "circuit-breaker": "circuit_breaker",
    "recovery-qat": "recovery_qat",
    "fused-kl": "fused_kl",
    "safety-anchor": "safety_anchor",
    "surgery": "abliterate",
    "steer": "steer_live",
    "steer-live": "steer_live",
    "steer-bake": "steer_bake",
    "merge": "merge_adapter",
    "merge-adapter": "merge_adapter",
    "gguf-convert": "gguf_convert",
    "moe_prune": "prune_experts",
    "moe-prune": "prune_experts",
    "prune-experts": "prune_experts",
    "prune_gguf": "prune_experts",
    "prune-gguf": "prune_experts",
    "slice-mlp": "slice_mlp",
    "drop-subblocks": "drop_subblocks",
    "gguf": "quantize_gguf",
    "quantize-gguf": "quantize_gguf",
    "dynamic-gguf": "dynamic_gguf",
    "vllm": "quantize_vllm",
    "quantize-vllm": "quantize_vllm",
    "torchao": "quantize_torchao",
    "quantize-torchao": "quantize_torchao",
    "mlx": "quantize_mlx",
    "quantize-mlx": "quantize_mlx",
    "kv-calib": "kv_calib",
    "vocab_trim": "trim_vocab",
    "vocab-trim": "trim_vocab",
    "trim-vocab": "trim_vocab",
    "vocab-adapt": "vocab_adapt",
    "core_train": "sft",
    "core-train": "sft",
    "merge_base": "merge_adapter",
    "merge-base": "merge_adapter",
    "quantize": "quantize_gguf",
    "draft-head": "draft_head",
    "verdict": "eval_verdict",
    "diff": "eval_diff",
    "safety": "eval_safety",
    "science": "eval_science",
    "quantized": "eval_quantized",
    "agent": "eval_agent",
}

_SUB_STAGE_RANK: dict[str, int] = {
    "0": -1,
    "1": 0,
    "2b": 1,
    "2c": 2,
    "3": 0,
    "4a": 0,
    "4b": 1,
    "4c": 2,
    "5a": 0,
    "5b": 1,
    "6": 0,
    "7": 0,
}

# Within sub-stage 4a, convert precedes rotate; within 4c, MoE expert pruning precedes MLP slicing.
_FINE_RANK: dict[str, int] = {
    "convert": -1,
    "rotate": 0,
    "prune_experts": 0,
    "slice_mlp": 1,
    "drop_subblocks": 2,
    "gguf_convert": 0,
    "imatrix": 1,
}

_SURGERY_BLOCKS = frozenset({"abliterate", "spellbreaker", "overrefusal", "steer_bake"})
_PTQ_BLOCKS = frozenset(
    {"quantize_gguf", "dynamic_gguf", "quantize_vllm", "quantize_torchao", "quantize_mlx"}
)
_TEXT_ONLY_EXPORT_FORMATS = frozenset({"gguf", "torchao", "vllm", "mlx"})
_UNQUANTIZED_GGUF_TYPES = frozenset({"f16", "bf16", "f32"})
_SUB3BIT_PREFIXES = ("iq1_", "iq2_", "tq1_", "tq2_", "q1_", "q2_")
_RECOVERY_QAT_MATCHING_QUANTS = frozenset({"tq1_0", "tq2_0", "mlx_2bit", "2bit", "q2_0"})
_RETAIN_ANCHOR_BLOCKS = frozenset({"fused_kl", "safety_anchor", "safe_sft", "heal", "circuit_breaker"})

_BLACKWELL_SCHEMES = frozenset({"nvfp4", "mxfp4", "mxfp4_moe"})
_ADA_PLUS_SCHEMES = frozenset({"fp8", "fp8-fp8", "fp8-int4"})
_OLDER_CUDA_HOSTS = frozenset(
    {"cuda_volta", "volta", "cuda_turing", "turing", "cuda_ampere", "ampere"}
)
_ADA_HOPPER_HOSTS = frozenset({"cuda_ada", "ada", "cuda_hopper", "hopper"})
_APPLE_HOSTS = frozenset({"mps", "apple", "apple_silicon", "mlx"})


@dataclass(frozen=True)
class CompatibilityFinding:
    """One compatibility, ordering, or degradation finding from validation."""

    state: CompatibilityState
    blocks: tuple[str, ...]
    code: str
    message: str
    remedy: str
    stage_order: tuple[str, ...] | None = None
    enforced_blocking: bool | None = None

    @property
    def is_blocking(self) -> bool:
        if self.enforced_blocking is not None:
            return self.enforced_blocking
        return self.state in ("incompatible", "ordered")

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "blocks": list(self.blocks),
            "code": self.code,
            "message": self.message,
            "remedy": self.remedy,
            "stage_order": list(self.stage_order) if self.stage_order is not None else None,
            "blocking": self.is_blocking,
        }


@dataclass(frozen=True)
class CompatibilityReport:
    """Structured compatibility validation outcome."""

    findings: tuple[CompatibilityFinding, ...]
    canonical_order: tuple[str, ...]
    ok: bool
    blocking: tuple[CompatibilityFinding, ...]
    warnings: tuple[CompatibilityFinding, ...]

    @property
    def state(self) -> CompatibilityState:
        """Aggregate compatibility state across all findings."""
        if any(f.state == "incompatible" for f in self.blocking):
            return "incompatible"
        if any(f.state == "ordered" for f in self.findings):
            return "ordered"
        if self.warnings or any(f.state == "degraded" for f in self.findings):
            return "degraded"
        return "compatible"

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "state": self.state,
            "canonical_order": list(self.canonical_order),
            "findings": [f.as_dict() for f in self.findings],
            "blocking": [f.as_dict() for f in self.blocking],
            "warnings": [f.as_dict() for f in self.warnings],
        }

    def raise_if_blocked(self) -> None:
        """Raise :class:`ActuatorRefusal` if any blocking finding is present."""
        if not self.blocking:
            return
        lines = [f"{item.message} Remedy: {item.remedy}" if item.remedy else item.message for item in self.blocking]
        message = (
            lines[0]
            if len(lines) == 1
            else f"{len(lines)} compatibility problems:\n" + "\n".join(f"- {line}" for line in lines)
        )
        facts: dict[str, Any] = {
            "codes": [item.code for item in self.blocking],
            "canonical_order": list(self.canonical_order),
            "findings": [item.as_dict() for item in self.blocking],
        }
        remedies = tuple(
            {"hint": item.remedy, "code": item.code}
            for item in self.blocking
            if item.remedy
        )
        raise ActuatorRefusal(message, code="refused", facts=facts, remedies=remedies)


def _build_report(
    findings: list[CompatibilityFinding],
    canonical_order: tuple[str, ...],
    *,
    clean_blocks: tuple[str, ...] = (),
) -> CompatibilityReport:
    blocking = tuple(item for item in findings if item.is_blocking)
    warnings = tuple(item for item in findings if item.state == "degraded")
    all_findings = list(findings)
    if not all_findings:
        all_findings.append(
            CompatibilityFinding(
                state="compatible",
                blocks=clean_blocks or canonical_order,
                code="compatible",
                message="All requested blocks and settings are compatible in canonical stage order.",
                remedy="",
                stage_order=canonical_order if canonical_order else None,
                enforced_blocking=False,
            )
        )
    return CompatibilityReport(
        findings=tuple(all_findings),
        canonical_order=canonical_order,
        ok=len(blocking) == 0,
        blocking=blocking,
        warnings=warnings,
    )


def _normalize_block(name: str) -> str | None:
    key = str(name).strip().lower().replace(" ", "_")
    if key in BLOCK_SPECS:
        return key
    if key in _BLOCK_ALIASES:
        return _BLOCK_ALIASES[key]
    underscored = key.replace("-", "_")
    if underscored in BLOCK_SPECS:
        return underscored
    if underscored in _BLOCK_ALIASES:
        return _BLOCK_ALIASES[underscored]
    return None


def _block_rank(block_name: str) -> tuple[int, int, int]:
    spec = BLOCK_SPECS[block_name]
    return (
        _STAGE_INDEX[spec.stage],
        _SUB_STAGE_RANK[spec.sub_stage],
        _FINE_RANK.get(block_name, 0),
    )


def _canonicalize_blocks(blocks: Sequence[str]) -> tuple[str, ...]:
    indexed = list(enumerate(blocks))
    indexed.sort(key=lambda pair: (_block_rank(pair[1]), pair[0]))
    return tuple(name for _, name in indexed)


def _normalize_host(host_kind: Any) -> str | None:
    if host_kind is None:
        return None
    if hasattr(host_kind, "kind"):
        host_kind = host_kind.kind
    text = str(host_kind).strip().lower().replace("-", "_")
    return text or None


def _compute_capability(
    model_traits: Mapping[str, Any] | None,
    context: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    for source in (context, model_traits):
        if not isinstance(source, Mapping):
            continue
        raw = source.get("compute_capability")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) >= 2:
            try:
                return int(raw[0]), int(raw[1])
            except (TypeError, ValueError):
                return None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            major = int(raw)
            minor = round((float(raw) - major) * 10)
            return major, minor
        if isinstance(raw, str) and "." in raw:
            parts = raw.strip().split(".", 1)
            try:
                return int(parts[0]), int(parts[1])
            except ValueError:
                return None
    return None


def _arch_of(traits: Mapping[str, Any]) -> str | None:
    for key in ("arch", "architecture", "gguf_arch", "model_type"):
        val = traits.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return None


def _is_vlm(traits: Mapping[str, Any]) -> bool:
    return bool(
        traits.get("is_vlm")
        or traits.get("has_vision_processor")
        or traits.get("has_processor")
        or traits.get("vision")
        or traits.get("has_vision_tower")
    )


def _is_sub3bit_quant(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith(_SUB3BIT_PREFIXES)


def _normalize_quant_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return tuple(str(part).strip().lower() for part in raw if str(part).strip())
    return ()


def _check_hardware_scheme(
    scheme: str,
    *,
    host: str | None,
    cc: tuple[int, int] | None,
    blocks: tuple[str, ...],
    findings: list[CompatibilityFinding],
) -> None:
    low = scheme.strip().lower()
    if low in _BLACKWELL_SCHEMES:
        unsupported = False
        if host is not None and host in ("cpu", *_APPLE_HOSTS, *_OLDER_CUDA_HOSTS, *_ADA_HOPPER_HOSTS):
            unsupported = True
        if cc is not None and cc < (10, 0):
            unsupported = True
        if unsupported:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=blocks,
                    code="hardware_blackwell_required",
                    message=(
                        f"{low} requires a Blackwell-generation NVIDIA CUDA GPU; "
                        f"current host ({host or cc}) cannot execute it."
                    ),
                    remedy=(
                        "Use a portable quantization format such as GGUF, int4, "
                        "or fp8-fp8 (on Ada/Hopper GPUs), or run on a Blackwell GPU."
                    ),
                )
            )
    elif low in _ADA_PLUS_SCHEMES:
        unsupported = False
        if host is not None and host in ("cpu", *_APPLE_HOSTS, *_OLDER_CUDA_HOSTS):
            unsupported = True
        if cc is not None and cc < (8, 9):
            unsupported = True
        if unsupported:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=blocks,
                    code="hardware_ada_required",
                    message=(
                        f"{low} requires an Ada or newer NVIDIA CUDA GPU; "
                        f"current host ({host or cc}) cannot execute it."
                    ),
                    remedy="Use int4, nf4, GGUF, or MLX (on Apple Silicon) instead.",
                )
            )


def _check_moe_pruning(
    prune_experts: Any,
    traits: Mapping[str, Any],
    *,
    allow_custom_runtime: bool,
    findings: list[CompatibilityFinding],
) -> None:
    expert_count = traits.get("expert_count")
    if traits.get("is_moe") is False or (
        "expert_count" in traits and (expert_count is None or int(expert_count) <= 0)
    ):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("prune_experts",),
                code="moe_prune_dense_model",
                message="Physical MoE expert pruning requires a Mixture-of-Experts model; this model is dense.",
                remedy="Drop --prune-experts for dense models, or use dynamic GGUF quantization instead.",
            )
        )
        return

    counts: list[int] = []
    non_uniform = False
    if isinstance(prune_experts, bool):
        pass
    elif isinstance(prune_experts, int):
        counts = [prune_experts]
    elif isinstance(prune_experts, Mapping):
        vals = [int(v) for v in prune_experts.values()]
        counts = vals
        non_uniform = len(set(vals)) > 1
    elif isinstance(prune_experts, Sequence) and not isinstance(prune_experts, (str, bytes)):
        vals = [int(v) for v in prune_experts]
        counts = vals
        non_uniform = len(set(vals)) > 1

    if non_uniform and not allow_custom_runtime:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("prune_experts",),
                code="moe_prune_non_uniform",
                message=(
                    "Non-uniform per-layer expert counts are not supported by stock llama.cpp "
                    "or Ollama, which require a single uniform expert_count across layers."
                ),
                remedy=(
                    "Pass a single uniform integer to --prune-experts, or pass "
                    "--allow-custom-runtime if targeting a patched runtime."
                ),
            )
        )

    if counts:
        min_kept = min(counts)
        max_kept = max(counts)
        used = traits.get("expert_used_count")
        if min_kept <= 0 or (used is not None and min_kept < int(used)):
            active_note = (
                f"active expert_used_count ({int(used)})" if used is not None else "1"
            )
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("prune_experts",),
                    code="moe_prune_below_active",
                    message=(
                        f"Requested kept expert count ({min_kept}) is below {active_note}; "
                        "the router cannot select more active experts than remain in the model."
                    ),
                    remedy=f"Set --prune-experts to at least {int(used) if used is not None else 1}.",
                )
            )
        if expert_count is not None and int(expert_count) > 0 and max_kept > int(expert_count):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("prune_experts",),
                    code="moe_prune_exceeds_total",
                    message=(
                        f"Requested kept expert count ({max_kept}) exceeds the model's total "
                        f"expert_count ({int(expert_count)})."
                    ),
                    remedy=f"Choose a kept expert count strictly below {int(expert_count)}.",
                )
            )


def _check_mlp_slicing(
    traits: Mapping[str, Any],
    *,
    allow_custom_runtime: bool,
    findings: list[CompatibilityFinding],
) -> None:
    if allow_custom_runtime:
        return
    arch = _arch_of(traits)
    if arch not in STOCK_ARRAY_FFN_ARCHS:
        supported = ", ".join(sorted(STOCK_ARRAY_FFN_ARCHS))
        which = f"architecture {arch!r}" if arch else "an unspecified architecture"
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("slice_mlp",),
                code="mlp_slice_unsupported_arch",
                message=(
                    f"Wanda per-layer MLP width slicing on {which} is not natively supported "
                    f"by stock llama.cpp (array feed_forward_length is stock-safe only on: "
                    f"{supported})."
                ),
                remedy=(
                    "Omit --slice-mlp to preserve stock llama.cpp/Ollama compatibility, "
                    "use dynamic GGUF quantization, or opt in with --allow-custom-runtime."
                ),
            )
        )


def _check_drop_subblocks(
    *,
    allow_custom_runtime: bool,
    findings: list[CompatibilityFinding],
) -> None:
    if not allow_custom_runtime:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("drop_subblocks",),
                code="custom_runtime_required",
                message=(
                    "Sub-block dropping requires runtime skip metadata not supported by "
                    "stock llama.cpp, Ollama, vLLM, or MLX."
                ),
                remedy=(
                    "Drop the drop_subblocks block for stock runtimes, or explicitly opt in with "
                    "--allow-custom-runtime."
                ),
            )
        )


def _check_vocab_trim(
    traits: Mapping[str, Any],
    *,
    findings: list[CompatibilityFinding],
) -> None:
    ple_ngram = traits.get("ple_ngram_size")
    has_hashed_ple = bool(traits.get("has_hashed_ple")) or (
        isinstance(ple_ngram, (int, float)) and not isinstance(ple_ngram, bool) and ple_ngram > 0
    )
    if has_hashed_ple:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("trim_vocab",),
                code="vocab_trim_hashed_ple",
                message=(
                    "GGUF vocabulary trimming (gpt2/bpe/gemma4/llama/t5) is incompatible with hashed "
                    "n-gram per-layer embedding architectures because renumbering token IDs "
                    "invalidates the n-gram hash table."
                ),
                remedy="Omit --trim-vocab for models with hashed n-gram per-layer embeddings.",
            )
        )


def _check_chain_ordering(
    known_blocks: Sequence[str],
    canonical: tuple[str, ...],
    findings: list[CompatibilityFinding],
) -> None:
    if tuple(known_blocks) == canonical:
        return
    pos: dict[str, list[int]] = {}
    for idx, name in enumerate(known_blocks):
        pos.setdefault(name, []).append(idx)

    specific_hit = False

    def _appears_after(first: str, second: str) -> bool:
        """True if any occurrence of ``first`` comes after any occurrence of ``second``."""
        return first in pos and second in pos and max(pos[first]) > min(pos[second])

    # Specific high-signal ordering diagnostics
    if "vocab_adapt" in pos:
        for prior in (
            "sft",
            "dpo",
            "orpo",
            "simpo",
            "kto",
            "grpo",
            "es",
            "embed",
            "rerank",
            "distill",
            "self_distill",
            "sdpo",
            "mopd",
            "safe_sft",
            "circuit_breaker",
            "qat",
            "recovery_qat",
            "graft",
            "merge_adapter",
            *sorted(_PTQ_BLOCKS),
        ):
            if _appears_after("vocab_adapt", prior):
                specific_hit = True
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("vocab_adapt", prior),
                        code="vocab_adapt_stage_order_invalid",
                        message=(
                            f"`vocab_adapt` must run before `core_train`, `merge_base`, and `quantize` "
                            f"(cannot be placed after {prior!r})."
                        ),
                        remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                        stage_order=canonical,
                        enforced_blocking=True,
                    )
                )
                break

    for surg in sorted(_SURGERY_BLOCKS):
        if _appears_after(surg, "heal"):
            specific_hit = True
            findings.append(
                CompatibilityFinding(
                    state="ordered",
                    blocks=(surg, "heal"),
                    code="surgery_before_heal",
                    message=f"Post-surgery healing must run after {surg}, not before it.",
                    remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )
        for ptq in sorted(_PTQ_BLOCKS):
            if _appears_after(surg, ptq):
                specific_hit = True
                findings.append(
                    CompatibilityFinding(
                        state="ordered",
                        blocks=(surg, ptq),
                        code="surgery_before_ptq",
                        message=(
                            f"Directional surgery ({surg}) must run on 16-bit weights before "
                            f"post-training quantization ({ptq})."
                        ),
                        remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                        stage_order=canonical,
                        enforced_blocking=True,
                    )
                )

    for target in ("rotate", "imatrix", "gguf_convert", "prune_experts", "slice_mlp", "drop_subblocks", *sorted(_PTQ_BLOCKS), "trim_vocab", "draft_head"):
        if _appears_after("convert", target):
            specific_hit = True
            findings.append(
                CompatibilityFinding(
                    state="ordered",
                    blocks=("convert", target),
                    code="convert_before_compression_and_ptq",
                    message=(
                        f"Architecture conversion (`convert`) must run on 16-bit dense weights "
                        f"before {target}."
                    ),
                    remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )
            break

    for target in ("imatrix", "gguf_convert", "prune_experts", "slice_mlp", "drop_subblocks", *sorted(_PTQ_BLOCKS)):
        if _appears_after("rotate", target):
            specific_hit = True
            findings.append(
                CompatibilityFinding(
                    state="ordered",
                    blocks=("rotate", target),
                    code="rotate_before_calibration_and_ptq",
                    message=(
                        f"Offline weight rotation must run on 16-bit weights before {target} "
                        "so calibration statistics and pruning match the rotated basis."
                    ),
                    remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )
            break

    if _appears_after("imatrix", "prune_experts") or _appears_after("imatrix", "slice_mlp"):
        specific_hit = True
        findings.append(
            CompatibilityFinding(
                state="ordered",
                blocks=("imatrix", "prune_experts"),
                code="imatrix_before_structural_slicing",
                message=(
                    "16-bit imatrix calibration must precede MoE expert pruning and MLP "
                    "slicing so importance statistics guide slicing and subset cleanly."
                ),
                remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                stage_order=canonical,
                enforced_blocking=True,
            )
        )

    for ptq in sorted(_PTQ_BLOCKS):
        if _appears_after(ptq, "trim_vocab"):
            specific_hit = True
            findings.append(
                CompatibilityFinding(
                    state="ordered",
                    blocks=(ptq, "trim_vocab"),
                    code="vocab_trim_after_quantization",
                    message=(
                        "Rule-P BPE vocabulary trimming copies kept quantized rows "
                        f"byte-for-byte and must run after {ptq}."
                    ),
                    remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )
            break

    if "draft_head" in pos:
        earliest_draft = min(pos["draft_head"])
        later_mutators = [
            name
            for name, idxs in pos.items()
            if name != "draft_head"
            and BLOCK_SPECS[name].stage != "verify"
            and max(idxs) > earliest_draft
        ]
        if later_mutators:
            specific_hit = True
            findings.append(
                CompatibilityFinding(
                    state="ordered",
                    blocks=("draft_head", *tuple(sorted(later_mutators))),
                    code="draft_head_after_mutations",
                    message=(
                        "Speculative draft-head training must run against the final frozen "
                        f"target weights and vocabulary, after {', '.join(sorted(later_mutators))}."
                    ),
                    remedy=f"Run blocks in canonical order: {' -> '.join(canonical)}.",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )

    if not specific_hit:
        findings.append(
            CompatibilityFinding(
                state="ordered",
                blocks=tuple(known_blocks),
                code="out_of_order",
                message=(
                    f"Requested block order ({' -> '.join(known_blocks)}) violates the "
                    f"canonical pipeline stage order ({' -> '.join(canonical)})."
                ),
                remedy=f"Reorder blocks to: {' -> '.join(canonical)}.",
                stage_order=canonical,
                enforced_blocking=True,
            )
        )


def validate_transform_chain(
    blocks: Sequence[str],
    *,
    model_traits: Mapping[str, Any] | None = None,
    host_kind: str | None = None,
    allow_custom_runtime: bool = False,
    context: Mapping[str, Any] | None = None,
) -> CompatibilityReport:
    """Validate pairwise compatibility, traits, hardware, and stage ordering of a block chain."""
    traits = dict(model_traits or {})
    ctx = dict(context or {})
    host = _normalize_host(host_kind)
    cc = _compute_capability(traits, ctx)
    findings: list[CompatibilityFinding] = []

    known: list[str] = []
    for raw in blocks:
        norm = _normalize_block(raw)
        if norm is None:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(str(raw),),
                    code="unknown_block",
                    message=f"Unknown transformation block {raw!r}.",
                    remedy=(
                        "Use a known block from BLOCK_SPECS such as sft, abliterate, "
                        "merge_adapter, rotate, imatrix, dynamic_gguf, trim_vocab, or verify."
                    ),
                )
            )
        else:
            known.append(norm)

    canonical = _canonicalize_blocks(known) if known else CANONICAL_STAGE_ORDER
    block_set = set(known)

    # 1. Stage-order checks
    if known:
        _check_chain_ordering(known, canonical, findings)

    # 2. QLoRA + QAT conflict
    quant_mode = str(ctx.get("quantization") or "").strip().lower()
    qat_scheme = str(ctx.get("qat_scheme") or "").strip().lower()
    if quant_mode in ("nf4", "affine4") and (
        "qat" in block_set or "recovery_qat" in block_set or bool(qat_scheme)
    ):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("qlora", "qat"),
                code="qlora_qat_incompatible",
                message=(
                    f"QLoRA ({quant_mode}) cannot be combined with quantization-aware training "
                    "because fake-quant QAT requires 16-bit base weights."
                ),
                remedy="Remove 4-bit QLoRA quantization to run QAT on 16-bit weights, or drop QAT and use PTQ export.",
            )
        )

    # 3. A-GEM without active retain/KL anchor (or alongside ES)
    if "agem" in block_set:
        if "es" in block_set:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("agem", "es"),
                    code="agem_unsupported_on_es",
                    message=(
                        "A-GEM orthogonal gradient projection is incompatible with Evolution "
                        "Strategies (`es`), which is backpropagation-free and has no gradients."
                    ),
                    remedy="Remove the agem block when training with es, or use SFT/DPO.",
                )
            )
        has_anchor = bool(
            (block_set & _RETAIN_ANCHOR_BLOCKS)
            or float(ctx.get("kl_coef") or 0.0) > 0.0
            or bool(ctx.get("adaptive_kl"))
            or bool(ctx.get("safety_anchor"))
        )
        if not has_anchor:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("agem",),
                    code="agem_without_retain_anchor",
                    message="A-GEM orthogonal gradient projection requires an active retain or KL anchor.",
                    remedy=(
                        "Enable --preserve-kl or --adaptive-kl (or the fused_kl, safety_anchor, "
                        "or heal block) alongside A-GEM."
                    ),
                )
            )

    # 4. Directional surgery / conversion / rotation / structural pre-PTQ cuts on pre-quantized input
    is_quantized_input = bool(ctx.get("is_quantized_input") or traits.get("is_quantized"))
    if is_quantized_input:
        for blk in sorted(
            block_set & (_SURGERY_BLOCKS | {"convert", "rotate", "prune_experts", "slice_mlp"})
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(blk,),
                    code=f"{blk}_on_quantized_weights",
                    message=(
                        f"Block {blk!r} cannot run in place on already-quantized 4-bit/8-bit "
                        "or GGUF weights without severe distortion."
                    ),
                    remedy=f"Run {blk} on the 16-bit base or merged checkpoint first, then quantize afterward.",
                )
            )

    if "convert" in block_set:
        conv_arch = _arch_of(traits) or ""
        if traits.get("is_hybrid") or any(tok in conv_arch for tok in _HYBRID_MODEL_TYPE_TOKENS):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("convert",),
                    code="convert_already_hybrid",
                    message="Architecture conversion (`convert`) applies to dense softmax transformers only, not already-hybrid/SSM models.",
                    remedy="Remove `convert` for models that already use hybrid/linear attention.",
                )
            )
        if traits.get("is_moe"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("convert",),
                    code="convert_requires_dense",
                    message="Architecture conversion (`convert`) supports dense MLP transformers only, not Mixture-of-Experts models.",
                    remedy="Use a dense transformer as input to `convert`, or omit `convert`.",
                )
            )
        conv_act = traits.get("hidden_act")
        if isinstance(conv_act, str) and conv_act.strip().lower() not in _CONVERT_SUPPORTED_HIDDEN_ACTS:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("convert",),
                    code="convert_requires_swiglu",
                    message=f"Architecture conversion (`convert`) requires SwiGLU/SiLU MLP layers, got hidden_act={conv_act!r}.",
                    remedy="Use a SwiGLU/SiLU dense model (such as Qwen3, Qwen2.5, Llama 3, or Mistral).",
                )
            )

    # 5. Unbaked live steering paired with quantized export
    if "steer_live" in block_set and (block_set & _PTQ_BLOCKS) and "steer_bake" not in block_set:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("steer_live", *tuple(sorted(block_set & _PTQ_BLOCKS))),
                code="unbaked_steering_export",
                message=(
                    "Live steering hooks apply only to a warm PyTorch session and are not "
                    "carried into GGUF, vLLM, TorchAO, or MLX exports."
                ),
                remedy="Bake the steering vector with the steer_bake block before running PTQ export.",
            )
        )

    # 6. Offline weight rotation absorbability trait check
    if "rotate" in block_set and traits.get("absorbable_rotation") is False:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("rotate",),
                code="rotation_non_absorbable_arch",
                message=(
                    "Offline orthogonal weight rotation cannot be absorbed cleanly into this "
                    "architecture's normalization and residual structure."
                ),
                remedy="Skip offline weight rotation and use imatrix-guided dynamic GGUF quantization instead.",
            )
        )

    # 7. Recovery QAT + mismatched export quant format
    export_quants = _normalize_quant_list(ctx.get("quant_types") or ctx.get("export_quant"))
    if "recovery_qat" in block_set and export_quants:
        mismatched = [q for q in export_quants if q not in _RECOVERY_QAT_MATCHING_QUANTS]
        if mismatched:
            findings.append(
                CompatibilityFinding(
                    state="degraded",
                    blocks=("recovery_qat", *tuple(sorted(block_set & _PTQ_BLOCKS))),
                    code="recovery_qat_grid_mismatch",
                    message=(
                        f"Sub-4-bit recovery QAT aligns weights to tq2_0/tq1_0 or 2-bit MLX grids, "
                        f"which does not match export quant(s) {', '.join(mismatched)}."
                    ),
                    remedy="Export to tq2_0, tq1_0, or 2-bit MLX to match the recovery QAT grid.",
                )
            )

    # 8. Vision model + text-only quantized exports
    if _is_vlm(traits) and (block_set & _PTQ_BLOCKS):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=tuple(sorted(block_set & _PTQ_BLOCKS)),
                code="vlm_text_only_export",
                message=(
                    "Text-only quantized exporters (GGUF, TorchAO, vLLM, MLX) cannot export "
                    "a vision-language model with its vision processor intact."
                ),
                remedy="Export the LoRA adapter or merged 16-bit checkpoint instead.",
            )
        )

    # 9. Structural & stock-runtime guards
    if "prune_experts" in block_set:
        _check_moe_pruning(
            ctx.get("prune_experts"),
            traits,
            allow_custom_runtime=allow_custom_runtime,
            findings=findings,
        )
    if "slice_mlp" in block_set:
        _check_mlp_slicing(traits, allow_custom_runtime=allow_custom_runtime, findings=findings)
    if "drop_subblocks" in block_set:
        _check_drop_subblocks(allow_custom_runtime=allow_custom_runtime, findings=findings)
    if "trim_vocab" in block_set:
        _check_vocab_trim(traits, findings=findings)

    # 10. Hardware-specific checks
    if "quantize_mlx" in block_set and host is not None and host not in _APPLE_HOSTS:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("quantize_mlx",),
                code="hardware_mlx_requires_apple_silicon",
                message=f"MLX quantization requires Apple Silicon (mps); current host is {host!r}.",
                remedy="Export with GGUF, TorchAO, or vLLM on this host instead.",
            )
        )
    if qat_scheme:
        _check_hardware_scheme(qat_scheme, host=host, cc=cc, blocks=("qat",), findings=findings)
    for q_name in export_quants:
        _check_hardware_scheme(
            q_name,
            host=host,
            cc=cc,
            blocks=tuple(sorted(block_set & _PTQ_BLOCKS)) or ("quantize_gguf",),
            findings=findings,
        )

    # 11. Fused KL eager fallback caveat
    if "fused_kl" in block_set:
        reasons: list[str] = []
        if host in ("cpu", *_APPLE_HOSTS):
            reasons.append(f"host device {host!r} has no CUDA Triton fused kernel")
        if str(ctx.get("dtype") or "").strip().lower() == "float16":
            reasons.append("float16 GradScaler disables the fused kernel")
        if ctx.get("trainable_lm_head") is True or traits.get("trainable_lm_head") is True or ctx.get("full_finetune") is True:
            reasons.append("trainable lm_head requires eager logits")
        if reasons:
            findings.append(
                CompatibilityFinding(
                    state="degraded",
                    blocks=("fused_kl",),
                    code="fused_kl_eager_fallback",
                    message=(
                        "Chunked fused KL will fall back safely to eager PreservationAnchor "
                        f"with higher memory usage ({'; '.join(reasons)})."
                    ),
                    remedy=(
                        "Use a CUDA GPU with bfloat16 and a frozen lm_head (LoRA/QLoRA) "
                        "to run the low-VRAM fused KL kernel."
                    ),
                )
            )

    # 12. Sub-3-bit uniform PTQ without imatrix caveat
    if (
        "quantize_gguf" in block_set
        and "imatrix" not in block_set
        and "dynamic_gguf" not in block_set
        and "recovery_qat" not in block_set
        and not ctx.get("imatrix")
        and any(_is_sub3bit_quant(q) for q in export_quants)
    ):
        low_quants = [q for q in export_quants if _is_sub3bit_quant(q)]
        findings.append(
            CompatibilityFinding(
                state="degraded",
                blocks=("quantize_gguf",),
                code="sub3bit_without_imatrix",
                message=(
                    f"Sub-3-bit uniform GGUF quantization ({', '.join(low_quants)}) without "
                    "imatrix calibration risks severe quality and multi-turn agent degradation."
                ),
                remedy=(
                    "Pass --imatrix --calibration-mode assistant-only, or use "
                    "--target-vram for sensitivity-weighted dynamic mixed-precision GGUF."
                ),
            )
        )

    return _build_report(findings, canonical, clean_blocks=tuple(known))


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump())
    return {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_")}


@dataclass(frozen=True)
class _SharedVllmOptimFinding:
    """Normalized finding shared between ``validate_recipe_compatibility`` and
    ``check_recipe_compatibility`` so both validators stay strictly in sync."""

    rule_id: str
    blocks: tuple[str, ...]
    block_a: str
    block_b: str
    state: CompatState
    message: str
    remedy: str | None = None
    plain: str = ""
    remedies: tuple[Mapping[str, Any], ...] = ()
    blocks_run: bool = False
    auto_action: str | None = None
    changes_run: bool = False


_HYBRID_MODEL_TYPE_TOKENS: frozenset[str] = frozenset(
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


def _is_hybrid_traits(traits: Mapping[str, Any]) -> bool:
    if not traits:
        return False
    if traits.get("is_hybrid") is True or traits.get("non_interval_hybrid") is True:
        return True
    model_type = str(traits.get("model_type") or "").strip().lower()
    if model_type in _HYBRID_MODEL_TYPE_TOKENS:
        return True
    layer_types = traits.get("layer_types")
    if isinstance(layer_types, Sequence) and not isinstance(layer_types, (str, bytes)):
        for lt in layer_types:
            low = str(lt).strip().lower()
            if any(
                tok in low
                for tok in ("linear", "mamba", "ssm", "conv", "gdn", "delta", "recurrent", "rwkv")
            ):
                return True
    return False


def _normalize_sharing_value(raw: Any) -> str | None:
    if raw is None or raw is False:
        return "none" if raw is False else None
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("none", "off"):
            return "none"
        if low in ("auto", "shared", "sleep"):
            return low
    return None


def _collect_vllm_sharing_and_custom_optim_findings(
    *,
    kind: str,
    distill_on_policy: bool,
    has_harness: bool,
    engine: str | None,
    raw_use_vllm: Any,
    vllm_mode: str | None,
    vllm_weight_sharing: str | None,
    optim: str | None,
    lora_present: bool,
    lora_obj: Any = None,
    lora_args: Mapping[str, Any] | None = None,
    lora_merge_aware: Any = None,
    init_adapter_path: Any = None,
    uni_mopd_adapters: Sequence[Any] | None = None,
    uni_mopd_merge_method: str | None = "svd",
    uni_mopd_target_rank: int | None = None,
    model_args: Mapping[str, Any] | None = None,
    quantization: str | None,
    is_gguf: bool,
    experts_in_4bit: bool,
    dtype: str,
    device: str | None,
    effective_host: str | None,
    cc: tuple[int, int] | None,
    gpus: int,
    fsdp_enabled: bool,
    deepspeed_enabled: bool,
    offload_layers_on: bool,
    activation_offloading: bool,
    route_flagged: bool,
    qat_scheme: Any,
    fp8_training: Any,
    engram_offload: Any = None,
    chat_template: Any = None,
    expandable_segments: bool,
    compile_layers_on: bool,
    use_liger_kernel: bool,
    cast_lm_head_to_fp32: bool,
    vllm_enable_sleep_mode: bool,
    grpo_beta: float,
    precompute_ref_log_probs: bool,
    control_enabled: bool,
    project_conflicts: bool,
    kl_coef: float,
    adaptive_kl: Any,
    safety_anchor: bool,
    is_vlm: bool,
    is_moe: bool,
    is_hybrid: bool,
) -> list[_SharedVllmOptimFinding]:
    """Evaluate all colocated vLLM weight-sharing and custom-optimizer compatibility rules."""
    out: list[_SharedVllmOptimFinding] = []
    sharing = _normalize_sharing_value(vllm_weight_sharing)
    custom_opt = get_custom_optimizer(optim)

    # Rule 1: vllm_weight_sharing: shared|sleep scope check.
    from actuator.adapters.trl.vllm_placement import is_non_colocated_vllm

    colocated_vllm_eligible = (
        raw_use_vllm is not False
        and not is_non_colocated_vllm(vllm_mode, use_vllm=True)
        and engine not in ("mlx", "unsloth")
        and not has_harness
        and (kind in ("grpo", "sdpo") or (kind == "distill" and distill_on_policy))
    )
    bad_colocated_model_args = unsupported_shared_vllm_model_args(model_args)
    colocated_lora_blockers = (
        lora_colocated_vllm_ineligible_reasons(
            lora_obj,
            lora_args=lora_args,
            init_adapter_path=init_adapter_path,
            uni_mopd_adapters=uni_mopd_adapters,
        )
        if (lora_present or init_adapter_path or uni_mopd_adapters)
        else []
    )

    if colocated_vllm_eligible and (bad_colocated_model_args or colocated_lora_blockers):
        colocated_reasons: list[str] = []
        if bad_colocated_model_args:
            colocated_reasons.append(
                "model_args contains override(s) not forwarded to colocated vLLM: "
                + ", ".join(bad_colocated_model_args)
            )
        colocated_reasons.extend(colocated_lora_blockers)
        out.append(
            _SharedVllmOptimFinding(
                rule_id="colocated_vllm_config_incompatible",
                blocks=("use_vllm", kind),
                block_a="vllm_mode:colocate",
                block_b="model_or_lora_args",
                state="incompatible",
                message=(
                    "Colocated vLLM cannot honor these model/LoRA settings "
                    f"({'; '.join(colocated_reasons)})."
                ),
                remedy=(
                    "Set training.use_vllm: false (native generation), or remove the "
                    "unsupported model_args / lora_bias overrides."
                ),
                plain=(
                    "Fast colocated vLLM rollouts cannot apply these model or LoRA bias "
                    "overrides. Disable vLLM rollouts or remove those overrides."
                ),
                remedies=(
                    {"set": {"use_vllm": False}, "label": "Use native rollout generation"},
                ),
                blocks_run=True,
            )
        )

    if sharing in ("shared", "sleep"):
        scope_reasons: list[str] = []
        if raw_use_vllm is False:
            scope_reasons.append("training.use_vllm is false")
        if is_non_colocated_vllm(vllm_mode, use_vllm=True):
            scope_reasons.append(f"training.vllm_mode is {vllm_mode!r}")
        if kind not in ("grpo", "distill", "sdpo"):
            scope_reasons.append(f"transform.kind is {kind!r}")
        elif kind == "distill" and not distill_on_policy:
            scope_reasons.append("distill is off-policy (training.distill_on_policy is false)")
        if has_harness:
            scope_reasons.append("transform.harness uses managed HTTP vLLM servers")
        if bad_colocated_model_args:
            scope_reasons.append(
                "model_args contains override(s) not forwarded to colocated vLLM: "
                + ", ".join(bad_colocated_model_args)
            )
        scope_reasons.extend(colocated_lora_blockers)
        if scope_reasons:
            out.append(
                _SharedVllmOptimFinding(
                    rule_id="vllm_weight_sharing_scope_incompatible",
                    blocks=("vllm_weight_sharing", kind),
                    block_a=f"vllm_weight_sharing:{sharing}",
                    block_b=f"transform:{kind}",
                    state="incompatible",
                    message=(
                        f"training.vllm_weight_sharing: {sharing} applies only to single-GPU "
                        f"colocated GRPO, SDPO, and on-policy distillation ({'; '.join(scope_reasons)})."
                    ),
                    remedy=(
                        "Set training.vllm_weight_sharing: none, or use single-GPU colocated "
                        "GRPO / SDPO / on-policy distill with training.use_vllm: true."
                    ),
                    plain=(
                        "Single-GPU vLLM weight sharing only applies to single-GPU colocated "
                        "GRPO, SDPO, or on-policy distillation. Turn it off for this run."
                    ),
                    remedies=(
                        {
                            "set": {"vllm_weight_sharing": "none"},
                            "label": "Turn off vLLM weight sharing",
                        },
                    ),
                    blocks_run=True,
                )
            )

    # Rule 2: vllm_weight_sharing: shared eligibility check.
    if sharing == "shared":
        shared_reasons: list[str] = []
        if gpus > 1 or fsdp_enabled:
            shared_reasons.append(
                f"multi-GPU / FSDP ({gpus} GPUs)" if gpus > 1 else "FSDP is enabled"
            )
        if engine in ("mlx", "unsloth"):
            shared_reasons.append(f"training.engine is {engine!r}")
        if quantization in ("nf4", "affine4"):
            shared_reasons.append(f"quantization is {quantization!r}")
        if is_gguf:
            shared_reasons.append("packed GGUF base weights")
        if experts_in_4bit:
            shared_reasons.append("training.experts_in_4bit is true")
        if lora_present or init_adapter_path or uni_mopd_adapters:
            shared_reasons.extend(
                lora_shared_vllm_ineligible_reasons(
                    lora_obj,
                    lora_args=lora_args,
                    lora_merge_aware=lora_merge_aware,
                    init_adapter_path=init_adapter_path,
                    uni_mopd_adapters=uni_mopd_adapters,
                    uni_mopd_merge_method=uni_mopd_merge_method,
                    uni_mopd_target_rank=uni_mopd_target_rank,
                )
            )
        bad_model_args = unsupported_shared_vllm_model_args(model_args)
        if bad_model_args:
            shared_reasons.append(
                "model_args contains override(s) not forwarded by zero-copy shared vLLM: "
                + ", ".join(bad_model_args)
            )
        if is_vlm:
            shared_reasons.append("vision-language (VLM) architecture")
        if is_moe:
            shared_reasons.append("mixture-of-experts (MoE) architecture")
        if is_hybrid:
            shared_reasons.append("hybrid / linear-attention architecture")
        if dtype == "float32":
            shared_reasons.append("training.dtype is float32")
        elif not dtype and not lora_present and custom_opt is None:
            shared_reasons.append(
                "training.dtype is unset on stock full-weight training (loads FP32; set training.dtype: bfloat16 or float16)"
            )
        if cast_lm_head_to_fp32:
            shared_reasons.append("trainer_args.cast_lm_head_to_fp32 is true")
        if vllm_enable_sleep_mode:
            shared_reasons.append("trainer_args.vllm_enable_sleep_mode is true")
        engram_active = (
            engram_offload is not None
            and engram_offload is not False
            and str(engram_offload).strip().lower() not in ("", "none", "off")
        )
        chat_template_active = isinstance(chat_template, str) and bool(chat_template.strip())
        if engram_active:
            shared_reasons.append(
                f"training.engram_offload ({engram_offload!r}) offloads embedding tables after load"
            )
        if chat_template_active:
            shared_reasons.append(
                f"training.chat_template ({chat_template!r}) resizes embeddings after load"
            )
        if qat_scheme:
            shared_reasons.append(
                f"training.qat_scheme ({qat_scheme!r}) wraps linear layers after load"
            )
        if fp8_training:
            shared_reasons.append(
                f"training.fp8_training ({fp8_training!r}) swaps linear modules after load"
            )
        if shared_reasons:
            colocated_blockers = bool(bad_model_args) or bool(
                lora_colocated_vllm_ineligible_reasons(
                    lora_obj,
                    lora_args=lora_args,
                    init_adapter_path=init_adapter_path,
                    uni_mopd_adapters=uni_mopd_adapters,
                )
                if (lora_present or init_adapter_path or uni_mopd_adapters)
                else False
            )
            can_sleep = (
                gpus <= 1
                and not fsdp_enabled
                and engine not in ("mlx", "unsloth")
                and not is_gguf
                and not colocated_blockers
            )
            remedy_list: tuple[Mapping[str, Any], ...] = (
                (
                    {"set": {"vllm_weight_sharing": "sleep"}, "label": "Switch to sleep mode"},
                    {"set": {"vllm_weight_sharing": "none"}, "label": "Turn off weight sharing"},
                )
                if can_sleep
                else (
                    {"set": {"vllm_weight_sharing": "none"}, "label": "Turn off weight sharing"},
                )
            )
            out.append(
                _SharedVllmOptimFinding(
                    rule_id="vllm_weight_sharing_shared_incompatible",
                    blocks=("vllm_weight_sharing", "train"),
                    block_a="vllm_weight_sharing:shared",
                    block_b="model_or_training",
                    state="incompatible",
                    message=(
                        "training.vllm_weight_sharing: shared requires a single-GPU dense "
                        "BF16/FP16 text-only causal LM (full-weight or compatible LoRA) on "
                        f"actuator or trl ({'; '.join(shared_reasons)})."
                    ),
                    remedy=(
                        "Use training.vllm_weight_sharing: sleep (or auto) for 4-bit, GGUF, "
                        "non-dense architectures, or unsupported LoRA options, or drop the "
                        "conflicting setting."
                    ),
                    plain=(
                        "Zero-copy vLLM weight sharing works on single-GPU 16-bit dense text "
                        "models (full-weight or compatible LoRA). Switch to sleep mode or turn it off."
                    ),
                    remedies=remedy_list,
                    blocks_run=True,
                )
            )

    # Rule 3: vllm_weight_sharing: sleep + expandable_segments -> ordered auto-disable.
    if sharing == "sleep" and expandable_segments:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="vllm_weight_sharing_sleep_disables_expandable_segments",
                blocks=("vllm_weight_sharing", "expandable_segments"),
                block_a="vllm_weight_sharing:sleep",
                block_b="expandable_segments:true",
                state="ordered",
                message=(
                    "training.vllm_weight_sharing: sleep conflicts with CUDA expandable_segments "
                    "(vLLM CuMemAllocator); Actuator automatically disables expandable_segments "
                    "before CUDA initialization."
                ),
                remedy="Leave training.expandable_segments unset or false when using sleep mode.",
                plain=(
                    "Sleep mode for fast rollouts conflicts with expandable GPU memory segments, "
                    "so Actuator turns expandable segments off automatically for this run."
                ),
                remedies=(
                    {"set": {"expandable_segments": False}, "label": "Disable expandable segments"},
                ),
                blocks_run=False,
                auto_action="disable_expandable_segments",
                changes_run=True,
            )
        )

    if custom_opt is None:
        return out

    opt_name = custom_opt.name

    # Rule 4: custom_opt vs LoRA, quantization, GGUF, dtype, non-CUDA / SM < 8.0 / engine.
    hw_weight_reasons: list[str] = []
    if custom_opt.requires_full_weights and lora_present:
        hw_weight_reasons.append("lora adapter is enabled (requires full-weight training)")
    if quantization in ("nf4", "affine4"):
        hw_weight_reasons.append(f"quantization: {quantization} is set")
    if is_gguf:
        hw_weight_reasons.append("packed GGUF base weights are not full BF16")
    if experts_in_4bit:
        hw_weight_reasons.append("training.experts_in_4bit is true")
    if custom_opt.requires_bf16_weights and dtype in ("float32", "float16"):
        hw_weight_reasons.append(f"training.dtype is {dtype!r} (requires bfloat16)")
    if engine in ("mlx", "unsloth"):
        hw_weight_reasons.append(f"training.engine is {engine!r} (requires actuator or trl)")
    if custom_opt.cuda_only and (
        effective_host in ("cpu", "mps", "apple", "apple_silicon", "rocm")
        or device in ("cpu", "mps")
    ):
        target_label = device or effective_host or "non-CUDA"
        hw_weight_reasons.append(f"target hardware is {target_label!r} (CUDA-only)")
    if cc is not None and cc < custom_opt.min_compute_capability:
        min_maj, min_min = custom_opt.min_compute_capability
        hw_weight_reasons.append(
            f"GPU compute capability {cc[0]}.{cc[1]} is below required {min_maj}.{min_min} (native BF16)"
        )
    if hw_weight_reasons:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_weights_or_hardware_incompatible",
                blocks=(opt_name, "train"),
                block_a=f"optim:{opt_name}",
                block_b="weights_or_hardware",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} is a CUDA BF16 (compute capability >= 8.0) "
                    f"full-weight optimizer ({'; '.join(hw_weight_reasons)})."
                ),
                remedy=(
                    "Train full weights in bfloat16 on an NVIDIA Ampere or newer GPU with "
                    "training.engine: actuator or trl, or switch training.optim to adamw_torch."
                ),
                plain=(
                    f"The {opt_name} optimizer trains full 16-bit weights on modern NVIDIA GPUs "
                    "without LoRA or 4-bit quantization. Switch back to the standard optimizer "
                    "or remove LoRA/quantization."
                ),
                remedies=(
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 5: custom_opt vs multi-GPU (when not DDP-safe), FSDP2, DeepSpeed, offload_layers, activation_offloading.
    dist_reasons: list[str] = []
    if (not custom_opt.fsdp2_safe) and fsdp_enabled:
        dist_reasons.append("FSDP2 sharding is enabled")
    if (not custom_opt.ddp_safe) and gpus > 1:
        dist_reasons.append(f"--gpus {gpus} multi-GPU training is requested")
    if deepspeed_enabled:
        dist_reasons.append("DeepSpeed is enabled")
    if offload_layers_on:
        dist_reasons.append("training.offload_layers layer streaming is active")
    if activation_offloading:
        dist_reasons.append("training.activation_offloading is true")
    if dist_reasons:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_distributed_or_offload_incompatible",
                blocks=(opt_name, "distributed"),
                block_a=f"optim:{opt_name}",
                block_b="distributed_or_offload",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} runs on single-GPU or multi-GPU DDP CUDA "
                    f"without FSDP2, DeepSpeed, layer streaming, or activation offloading "
                    f"({'; '.join(dist_reasons)})."
                ),
                remedy=(
                    "Disable FSDP2/DeepSpeed/offload_layers/activation_offloading (using single-GPU "
                    "or DDP), or switch training.optim to adamw_torch for FSDP2."
                ),
                plain=(
                    f"The {opt_name} optimizer does not support FSDP2 sharding, DeepSpeed, layer "
                    "streaming, or activation offloading. Train with DDP/single GPU or switch to "
                    "the standard optimizer."
                ),
                remedies=(
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 5b: custom_opt with linear autograd hooks vs vllm_mode: sequential.
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm as _is_seq_vllm_opt

    if custom_opt.uses_linear_hooks and _is_seq_vllm_opt(
        vllm_mode, use_vllm=(raw_use_vllm is not False)
    ):
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_sequential_vllm_incompatible",
                blocks=(opt_name, "vllm_mode:sequential"),
                block_a=f"optim:{opt_name}",
                block_b="vllm_mode:sequential",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} uses linear autograd hooks and cannot combine "
                    "with training.vllm_mode: sequential."
                ),
                remedy=(
                    "Use training.vllm_mode: colocate with training.vllm_weight_sharing: shared "
                    f"for {opt_name}, or switch training.optim to adamw_torch."
                ),
                plain=(
                    f"The {opt_name} optimizer cannot combine with sequential stop-and-swap vLLM. "
                    "Use colocated shared-weight vLLM or switch back to the standard optimizer."
                ),
                remedies=(
                    {
                        "set": {"vllm_mode": "colocate", "vllm_weight_sharing": "shared"},
                        "label": "Use colocated shared-weight vLLM",
                    },
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 6: custom_opt vs mutually exclusive wrappers and adapter-dependent control hooks.
    wrapper_reasons: list[str] = []
    if route_flagged:
        wrapper_reasons.append("training.route_flagged (GRAFT) uses its own SplitMomentAdamW optimizer")
    if qat_scheme:
        wrapper_reasons.append(f"training.qat_scheme ({qat_scheme!r}) wraps linear layers")
    if fp8_training:
        wrapper_reasons.append(f"training.fp8_training ({fp8_training!r}) swaps linear modules")
    if project_conflicts:
        wrapper_reasons.append("control.preserve.project_conflicts (A-GEM) requires dense parameter grads")
    if control_enabled:
        if safety_anchor:
            wrapper_reasons.append("control.preserve.safety_anchor requires LoRA adapter toggling")
        if (kl_coef > 0.0 or bool(adaptive_kl)) and kind != "grpo":
            wrapper_reasons.append(
                "control.preserve KL / adaptive_kl uses LoRA adapter toggling on non-ref methods"
            )
    if wrapper_reasons:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_wrapper_or_control_incompatible",
                blocks=(opt_name, "wrappers"),
                block_a=f"optim:{opt_name}",
                block_b="wrappers_or_control",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} cannot combine with mutually exclusive linear "
                    f"wrappers or adapter-toggling control hooks ({'; '.join(wrapper_reasons)})."
                ),
                remedy=(
                    "Disable route_flagged, qat_scheme, fp8_training, A-GEM, and non-ref "
                    "control.preserve hooks, or switch training.optim to adamw_torch."
                ),
                plain=(
                    f"The {opt_name} optimizer cannot combine with GRAFT, QAT, FP8, A-GEM, or "
                    "adapter-based forgetting hooks. Turn those off or use the standard optimizer."
                ),
                remedies=(
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 7: custom_opt unsupported transform.kind.
    if kind not in custom_opt.supported_kinds:
        supported = ", ".join(custom_opt.supported_kinds)
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_method_unsupported",
                blocks=(opt_name, kind),
                block_a=f"optim:{opt_name}",
                block_b=f"transform:{kind}",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} supports transform.kind in ({supported}), "
                    f"not {kind!r}."
                ),
                remedy=f"Use training.optim: {opt_name} with {supported}, or switch training.optim to adamw_torch.",
                plain=(
                    f"The {opt_name} optimizer supports {supported} runs only, not {kind}. "
                    "Switch to the standard optimizer for this method."
                ),
                remedies=(
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 7b: custom_opt is not supported on external agent-harness GRPO runs.
    if has_harness:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_harness_unsupported",
                blocks=(opt_name, "harness"),
                block_a=f"optim:{opt_name}",
                block_b="transform:harness",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} is not supported with external transform.harness "
                    "runs (agent-harness GRPO uses its own trainer loop)."
                ),
                remedy=(
                    "Switch training.optim to adamw_torch for agent-harness GRPO runs, "
                    "or train without transform.harness."
                ),
                plain=(
                    f"The {opt_name} optimizer does not support external agent-harness runs. "
                    "Switch back to the standard optimizer for harness GRPO."
                ),
                remedies=(
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 8: custom_opt + 3D stacked MoE expert weights.
    if is_moe:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_moe_unsupported",
                blocks=(opt_name, "moe"),
                block_a=f"optim:{opt_name}",
                block_b="model:moe",
                state="incompatible",
                message=(
                    f"training.optim: {opt_name} does not support 3D stacked Mixture-of-Experts "
                    "expert weights."
                ),
                remedy="Use LoRA/QLoRA (or --offload-layers auto) for MoE models, or switch training.optim to adamw_torch.",
                plain=(
                    f"The {opt_name} optimizer works on dense models and does not support "
                    "mixture-of-experts models. Use LoRA or the standard optimizer instead."
                ),
                remedies=(
                    {"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},
                ),
                blocks_run=True,
            )
        )

    # Rule 9: ActGRA + GRPO(beta > 0) or DPO without precompute_ref_log_probs -> degraded 2x VRAM warning.
    if is_actgra_optimizer(opt_name) and not lora_present:
        if kind == "grpo" and grpo_beta > 0.0:
            out.append(
                _SharedVllmOptimFinding(
                    rule_id="actgra_ref_model_double_vram_warning",
                    blocks=(opt_name, "grpo_ref_model"),
                    block_a=f"optim:{opt_name}",
                    block_b=f"grpo:beta={grpo_beta:g}",
                    state="degraded",
                    message=(
                        f"Full-weight GRPO with training.optim: {opt_name} and beta={grpo_beta:g} > 0 "
                        "loads a second full BF16 reference model copy (2x weight VRAM, roughly +14.2 GiB at 7B)."
                    ),
                    remedy="Set training.beta: 0.0 for single-GPU 24-32 GB fits, or use a larger GPU.",
                    plain=(
                        "With a non-zero KL penalty, full-weight GRPO keeps a second full copy of "
                        "the model in GPU memory. Set beta to 0 to fit on a 24-32 GB GPU."
                    ),
                    remedies=(
                        {"set": {"beta": 0.0}, "label": "Set GRPO beta to 0.0"},
                    ),
                    blocks_run=False,
                )
            )
        elif kind == "dpo" and not precompute_ref_log_probs:
            out.append(
                _SharedVllmOptimFinding(
                    rule_id="actgra_ref_model_double_vram_warning",
                    blocks=(opt_name, "dpo_ref_model"),
                    block_a=f"optim:{opt_name}",
                    block_b="dpo:live_ref_model",
                    state="degraded",
                    message=(
                        f"Full-weight DPO with training.optim: {opt_name} without "
                        "trainer_args.precompute_ref_log_probs: true loads a second full BF16 "
                        "reference model copy (2x weight VRAM, roughly +14.2 GiB at 7B)."
                    ),
                    remedy="Set trainer_args.precompute_ref_log_probs: true for single-GPU 24-32 GB fits.",
                    plain=(
                        "Full-weight DPO keeps a second full copy of the model in GPU memory "
                        "unless reference scores are precomputed. Enable precompute_ref_log_probs "
                        "to fit on a 24-32 GB GPU."
                    ),
                    remedies=(
                        {
                            "set": {"trainer_args.precompute_ref_log_probs": True},
                            "label": "Precompute DPO reference scores",
                        },
                    ),
                    blocks_run=False,
                )
            )

    # Rule 10: custom_opt with linear hooks + fastpath.compile_layers -> ordered auto-disable.
    if custom_opt.uses_linear_hooks and engine in (None, "actuator") and compile_layers_on:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_disables_compile_layers",
                blocks=(opt_name, "compile_layers"),
                block_a=f"optim:{opt_name}",
                block_b="fastpath:compile_layers",
                state="ordered",
                message=(
                    f"training.optim: {opt_name} uses custom linear autograd hooks and stands "
                    "fastpath.compile_layers aside while keeping fast_attention, fused_norm, "
                    "fused_loss, and lean_step active."
                ),
                remedy="Leave engine_args.compile_layers unset (auto-disabled) or set it to false.",
                plain=(
                    f"To keep {opt_name}'s low-memory hooks safe, Actuator turns off layer "
                    "compilation while keeping attention, norm, and fused loss speed-ups on."
                ),
                remedies=(
                    {"set": {"engine_args.compile_layers": False}, "label": "Disable compile_layers"},
                ),
                blocks_run=False,
                auto_action="disable_compile_layers",
                changes_run=True,
            )
        )

    # Rule 11: custom_opt with linear hooks + use_liger_kernel -> ordered guard.
    if custom_opt.uses_linear_hooks and use_liger_kernel:
        out.append(
            _SharedVllmOptimFinding(
                rule_id="custom_optim_guards_liger_kernel",
                blocks=(opt_name, "use_liger_kernel"),
                block_a=f"optim:{opt_name}",
                block_b="training:use_liger_kernel",
                state="ordered",
                message=(
                    f"training.optim: {opt_name} freezes lm_head; Actuator guards Liger fused "
                    "cross-entropy so frozen lm_head weights never crash (Actuator's fused_loss "
                    "handles frozen lm_head natively)."
                ),
                remedy="Disable training.use_liger_kernel on the actuator engine, or rely on the pre-load guard.",
                plain=(
                    f"Actuator guards Liger's loss kernel when using {opt_name} so the frozen "
                    "output layer never errors."
                ),
                remedies=(
                    {"set": {"use_liger_kernel": False}, "label": "Disable Liger kernel"},
                ),
                blocks_run=False,
                auto_action="guard_liger_frozen_lm_head",
                changes_run=True,
            )
        )

    return out


def validate_recipe_compatibility(
    recipe: Any,
    *,
    host_kind: str | None = None,
    model_traits: Mapping[str, Any] | ModelTraits | None = None,
    allow_custom_runtime: bool = False,
) -> CompatibilityReport:
    """Validate an :class:`ApplianceRecipe` or plain recipe dict before loading weights."""
    traits_obj: ModelTraits | None = model_traits if isinstance(model_traits, ModelTraits) else None
    if traits_obj is not None:
        traits: dict[str, Any] = {
            "artifact_kind": traits_obj.artifact_kind,
            "model_type": traits_obj.model_type,
            "architectures": list(traits_obj.architectures),
            "is_moe": traits_obj.is_moe,
            "is_mla": traits_obj.is_mla,
            "is_hybrid": traits_obj.is_hybrid,
            "layer_types": traits_obj.layer_types,
            "has_processor": traits_obj.has_processor,
            "has_engram": traits_obj.has_engram,
            "has_ple": traits_obj.has_ple,
            "ple_ngram_size": traits_obj.ple_ngram_size,
        }
    else:
        traits = dict(model_traits or {})
    host = _normalize_host(host_kind)
    cc = _compute_capability(traits, None)
    if cc is None and host_kind is not None:
        host_caps = getattr(host_kind, "compute_caps", None)
        if host_caps:
            cc = min(host_caps)
    findings: list[CompatibilityFinding] = []

    quantization = _get_attr_or_key(recipe, "quantization")
    lora = _get_attr_or_key(recipe, "lora")
    lora_args = _as_mapping(_get_attr_or_key(recipe, "lora_args"))
    trainer_args = _as_mapping(_get_attr_or_key(recipe, "trainer_args"))
    training_raw = _get_attr_or_key(recipe, "training")
    # If ApplianceRecipe, trainer_settings resolves defaults, while training holds explicit values.
    training = _as_mapping(training_raw)
    transform = _as_mapping(_get_attr_or_key(recipe, "transform"))
    control = _as_mapping(_get_attr_or_key(recipe, "control"))
    export = _as_mapping(_get_attr_or_key(recipe, "export"))
    model_spec = _get_attr_or_key(recipe, "model")
    gguf_file = _get_attr_or_key(recipe, "gguf_file")

    kind = str(transform.get("kind") or "sft").strip().lower().replace("-", "_")
    qat_scheme = training.get("qat_scheme")
    fp8_training = training.get("fp8_training")
    offload_layers = training.get("offload_layers")
    engine = training.get("engine")
    declared_device = _normalize_host(training.get("device"))
    effective_host = declared_device or host
    dtype = str(training.get("dtype") or "").strip().lower()
    export_format = str(
        export.get("format")
        or _get_attr_or_key(recipe, "export_mode")
        or ("bundle" if kind == "cartridge" else "adapter")
    ).strip().lower()
    is_gguf = (
        traits.get("artifact_kind") == "gguf"
        or training.get("gguf_packed") is True
        or is_gguf_source(
            str(model_spec) if model_spec is not None else None,
            str(gguf_file) if gguf_file is not None else None,
        )
    )
    ts_obj = getattr(recipe, "trainer_settings", None)
    ts_vllm_mode = getattr(ts_obj, "vllm_mode", None) if ts_obj is not None else None
    ts_use_vllm = getattr(ts_obj, "use_vllm", None) if ts_obj is not None else None
    vllm_mode_req = (
        training.get("vllm_mode")
        if training.get("vllm_mode") is not None
        else (
            trainer_args.get("vllm_mode")
            if trainer_args.get("vllm_mode") is not None
            else (ts_vllm_mode if ts_vllm_mode is not None else ("async" if kind == "mopd" else None))
        )
    )
    use_vllm_req = _resolve_explicit_use_vllm(
        training.get("use_vllm"),
        trainer_args.get("use_vllm"),
        ts_use_vllm if "use_vllm" not in training else None,
        vllm_mode=vllm_mode_req,
        default_use_vllm=(kind == "mopd"),
    )
    rollout_kv_req = training.get("rollout_kv_cache")
    if rollout_kv_cache_mode(rollout_kv_req) is not None and use_vllm_req:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("train", "vllm"),
                code="rollout_kv_cache_vllm_incompatible",
                message=(
                    f"`training.rollout_kv_cache: {rollout_kv_req}` applies to Hugging Face "
                    "GRPO rollouts and cannot combine with `training.use_vllm: true`."
                ),
                remedy=(
                    "Set `training.use_vllm: false` to use compressed HF rollout KV cache, "
                    "or set `training.rollout_kv_cache: none` when generating with vLLM."
                ),
            )
        )
    if is_gguf:
        if kind == "grpo" and offload_layers_active(offload_layers) and not use_vllm_req:
            if _is_per_reward_normalization(transform, training, trainer_args, ts_obj):
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_per_reward_unsupported",
                        message=(
                            "Streamed packed-GGUF GRPO does not support per-reward normalization "
                            "(`reward_normalization: per_reward` / `gdpo` / "
                            "`multi_objective_aggregation: normalize_then_sum`) because its "
                            "off-policy trainer sums raw rewards before group normalization."
                        ),
                        remedy=(
                            "Remove `reward_normalization: per_reward` / `normalize_then_sum` "
                            "(use `reward_normalization: group`), or use resident packed-GGUF "
                            "GRPO (`training.offload_layers: none`)."
                        ),
                    )
                )
            bad_sampling_rc = _streamed_gguf_non_neutral_sampling(training, trainer_args, ts_obj)
            if bad_sampling_rc:
                keys_str = ", ".join(f"{k}={v!r}" for k, v in sorted(bad_sampling_rc.items()))
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_sampling_unsupported",
                        message=(
                            f"Streamed packed-GGUF GRPO does not support non-neutral sampling "
                            f"controls ({keys_str}) because its llama-server rollout backend "
                            "enforces temperature-only sampling (`samplers: ['temperature']`) "
                            "for exact off-policy importance-sampling logprob parity."
                        ),
                        remedy=(
                            "Remove top_k/top_p/min_p/repetition_penalty (or use neutral values: "
                            "top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0), or use "
                            "resident packed-GGUF GRPO (`training.offload_layers: none`)."
                        ),
                    )
                )
            if rollout_kv_cache_mode(rollout_kv_req) is not None:
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_rollout_kv_incompatible",
                        message=(
                            f"`training.rollout_kv_cache: {rollout_kv_req}` applies to Hugging Face "
                            "generate() rollouts and cannot combine with streamed packed-GGUF GRPO "
                            "(which generates via llama-server --lora stop-and-swap)."
                        ),
                        remedy="Set `training.rollout_kv_cache: none` for streamed packed-GGUF GRPO.",
                    )
                )
            if _has_sequential_multiturn_env(transform, trainer_args=trainer_args):
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_multiturn_unsupported",
                        message=(
                            "Streamed packed-GGUF GRPO does not support multi-turn "
                            "`environment_factory`, `harbor:`, `openenv:`, tool-calling, or "
                            "external harness recipes."
                        ),
                        remedy=(
                            "Use resident packed-GGUF GRPO (`offload_layers: none`) or "
                            "`training.vllm_mode: async` on a 16-bit HF model."
                        ),
                    )
                )
            if _get_attr_or_key(recipe, "probe_scores") is not None:
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers", "probe_scores"),
                        code="gguf_streamed_grpo_probe_scores_unsupported",
                        message=(
                            "Streamed packed-GGUF GRPO does not support mid-training "
                            "`probe_scores` callbacks because naive streamed HF generate() "
                            "is refused during training."
                        ),
                        remedy=(
                            "Remove `probe_scores` (end-of-run `preserve` probe packs are "
                            "scored automatically via llama-server), or set `offload_layers: none`."
                        ),
                    )
                )
            if _has_sequential_eval_selection(training, trainer_args=trainer_args):
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_eval_selection_unsupported",
                        message=(
                            "Streamed packed-GGUF GRPO does not support `select_best`, "
                            "`early_stop` / `early_stopping_patience`, or `load_best_model_at_end`."
                        ),
                        remedy="Remove `select_best` / `early_stop` / `load_best_model_at_end`.",
                    )
                )
            if _has_sequential_adaptive_entropy({}, training, trainer_args):
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_adaptive_entropy_unsupported",
                        message=(
                            "Streamed packed-GGUF GRPO does not support adaptive entropy "
                            "(`use_adaptive_entropy`)."
                        ),
                        remedy="Use fixed `trainer_args.entropy_coef`.",
                    )
                )
            if training.get("route_flagged") is not None:
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("train", "grpo", "offload_layers"),
                        code="gguf_streamed_grpo_graft_unsupported",
                        message=(
                            "Streamed packed-GGUF GRPO cannot combine with "
                            "`training.route_flagged` (GRAFT)."
                        ),
                        remedy="Remove `training.route_flagged` or set `training.offload_layers: none`.",
                    )
                )
        if use_vllm_req:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train", "vllm"),
                    code="gguf_vllm_incompatible",
                    message=(
                        "vLLM rollout generation (`training.use_vllm: true`) cannot combine with "
                        "a packed GGUF base model because vLLM cannot sync packed GGUF training weights."
                    ),
                    remedy=(
                        "Set `training.use_vllm: false` (and omit `training.vllm_mode`), or train "
                        "a 16-bit Hugging Face model when using vLLM."
                    ),
                )
            )
        is_gguf_vlm = _is_vlm(traits) or _has_vision_dataset(transform)
        if not is_gguf_vlm and not traits and model_spec is not None:
            inspected = inspect_model_traits(
                str(model_spec),
                allow_hub=False,
                gguf_file=str(gguf_file) if gguf_file is not None else None,
            )
            is_gguf_vlm = inspected.has_processor
        if is_gguf_vlm:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="gguf_vlm_incompatible",
                    message=(
                        "Packed GGUF training is text-only and cannot train a vision-language "
                        "model (VLM) or image dataset."
                    ),
                    remedy=(
                        "Train vision tasks on a 16-bit Hugging Face VLM checkpoint (optionally "
                        "with 4-bit QLoRA via `quantization: nf4`), or use a text-only model and "
                        "dataset with packed GGUF."
                    ),
                )
            )
        if lora is None:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="gguf_requires_lora",
                    message=(
                        "Packed GGUF training requires a LoRA adapter; full fine-tuning is not "
                        "supported on quantized GGUF base weights."
                    ),
                    remedy="Add a `lora:` block (default in `actuator train`), or train a 16-bit HF model.",
                )
            )
        if fp8_training:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="gguf_fp8_incompatible",
                    message=(
                        f"FP8 linear training (training.fp8_training={fp8_training!r}) requires 16-bit "
                        "base weights and cannot combine with a packed GGUF model."
                    ),
                    remedy="Remove training.fp8_training when training on a packed GGUF model.",
                )
            )
        if qat_scheme:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train", "qat"),
                    code="gguf_qat_incompatible",
                    message=(
                        f"Quantization-aware training (training.qat_scheme={qat_scheme!r}) requires "
                        "16-bit base weights and cannot combine with a packed GGUF model."
                    ),
                    remedy="Remove training.qat_scheme when training on a packed GGUF model.",
                )
            )
        if export_format == "merged":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="gguf_merged_export_incompatible",
                    message=(
                        "export_mode='merged' requires a 16-bit base checkpoint to merge into, "
                        "which is not present for packed GGUF training."
                    ),
                    remedy="Use `--export lora-gguf` or `--export adapter`.",
                )
            )
        init_lora = lora_args.get("init_lora_weights")
        if isinstance(init_lora, str) and init_lora.strip().lower().startswith(
            ("pissa", "olora", "corda", "loftq")
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="gguf_mutating_lora_init_incompatible",
                    message=(
                        f"Base-mutating LoRA initialization (lora_args.init_lora_weights={init_lora!r}) "
                        "is incompatible with frozen packed GGUF base weights."
                    ),
                    remedy="Remove `lora_args.init_lora_weights` or use standard LoRA initialization.",
                )
            )
        if engine == "unsloth" and training.get("gguf_packed") is not False:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train", "unsloth"),
                    code="gguf_unsloth_incompatible",
                    message="Packed GGUF training cannot run on `training.engine: unsloth`.",
                    remedy="Use `training.engine: actuator` or `training.engine: trl`.",
                )
            )
        if trainer_args.get("cast_lm_head_to_fp32") is True:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train", "gguf"),
                    code="gguf_cast_lm_head_fp32_incompatible",
                    message=(
                        "`trainer_args.cast_lm_head_to_fp32: true` cannot combine with a packed "
                        "GGUF output head because TRL replaces `ActuatorGGUFOutputHead` with "
                        "dense FP32 linear projection over packed bytes."
                    ),
                    remedy=(
                        "Remove `trainer_args.cast_lm_head_to_fp32` (packed-GGUF chunked loss "
                        "already computes logits and log-probs in FP32)."
                    ),
                )
            )
    if offload_layers_active(offload_layers):
        if training.get("gradient_checkpointing") is False or trainer_args.get("gradient_checkpointing") is False:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="offload_layers_requires_grad_ckpt",
                    message=(
                        "training.offload_layers requires training.gradient_checkpointing: true."
                    ),
                    remedy="Set training.gradient_checkpointing: true or disable training.offload_layers.",
                )
            )
        if training.get("fsdp") or trainer_args.get("fsdp"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="offload_layers_fsdp_incompatible",
                    message=(
                        "training.offload_layers cannot combine with FSDP2 multi-GPU sharding."
                    ),
                    remedy="Use single-GPU `--offload-layers auto` or multi-GPU `--fsdp-offload`.",
                )
            )
        if _is_colocated_vllm(use_vllm_req, vllm_mode_req):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train", "vllm"),
                    code="offload_layers_vllm_colocate_incompatible",
                    message=(
                        "`training.offload_layers` cannot combine with colocated vLLM "
                        "(`training.vllm_mode: colocate`) because 3-tier layer streaming and "
                        "colocated vLLM compete for the same GPU's VRAM budget."
                    ),
                    remedy=(
                        "Set `training.vllm_mode: server` or `training.vllm_mode: async` on a "
                        "separate GPU, set `training.use_vllm: false`, or disable "
                        "`training.offload_layers` (`none`)."
                    ),
                )
            )
        from actuator.adapters.trl.vllm_placement import is_sequential_vllm as _is_seq_vllm_rc

        if _is_seq_vllm_rc(vllm_mode_req, use_vllm=use_vllm_req):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train", "vllm"),
                    code="offload_layers_vllm_sequential_incompatible",
                    message=(
                        "`training.offload_layers` cannot combine with sequential vLLM "
                        "(`training.vllm_mode: sequential`) because 3-tier layer streaming "
                        "pause/resume is not yet supported with stop-and-swap vLLM."
                    ),
                    remedy=(
                        "Set `training.offload_layers: none` with `training.vllm_mode: sequential`, "
                        "or set `training.use_vllm: false`."
                    ),
                )
            )
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm as _is_seq_vllm_rc2

    if _is_seq_vllm_rc2(vllm_mode_req, use_vllm=use_vllm_req):
        seq_gpus_rc = _as_int(training.get("gpus") or _get_attr_or_key(recipe, "gpus")) or 1
        seq_fsdp_rc = bool(
            training.get("fsdp")
            or trainer_args.get("fsdp")
            or trainer_args.get("fsdp_config")
            or training.get("distributed") in ("ddp", "fsdp", "fsdp2")
        )
        if seq_gpus_rc > 1 or seq_fsdp_rc:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "distributed"),
                    code="sequential_vllm_multi_gpu_unsupported",
                    message=(
                        "training.vllm_mode: sequential is a single-GPU stop-and-swap GRPO mode "
                        "and cannot combine with multi-GPU FSDP2/DDP."
                    ),
                    remedy=(
                        "Run with --gpus 1 for vllm_mode: sequential, or switch to "
                        "training.vllm_mode: async across multiple GPUs."
                    ),
                )
            )
        seq_judge_rc = training.get("sequential_judge_model") or (
            getattr(ts_obj, "sequential_judge_model", None) if ts_obj is not None else None
        )
        same_fam_rc, fam_name_rc = _check_sequential_judge_same_family(model_spec, seq_judge_rc)
        if same_fam_rc:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "sequential_judge"),
                    code="sequential_judge_same_family_as_policy",
                    message=(
                        f"training.sequential_judge_model ({seq_judge_rc!r}) shares model family "
                        f"{fam_name_rc!r} with policy model {model_spec!r}, risking self-judging "
                        "reward collapse."
                    ),
                    remedy="Choose a non-same-family model for training.sequential_judge_model.",
                )
            )
        if _has_sequential_multiturn_env(transform, trainer_args=trainer_args):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "environment"),
                    code="sequential_vllm_multiturn_env_unsupported",
                    message=(
                        "training.vllm_mode: sequential does not support multi-turn "
                        "environment_factory, harbor:, openenv:, tool-calling, or external harness "
                        "recipes."
                    ),
                    remedy="Use training.vllm_mode: async or training.vllm_mode: colocate.",
                )
            )
        if _has_sequential_eval_selection(
            training, raw_training=ts_obj, trainer_args=trainer_args
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "eval"),
                    code="sequential_vllm_eval_selection_unsupported",
                    message=(
                        "training.vllm_mode: sequential does not support training.select_best, "
                        "training.early_stopping_patience, or trainer_args.load_best_model_at_end."
                    ),
                    remedy=(
                        "Remove select_best / early_stop / load_best_model_at_end, or switch to "
                        "training.vllm_mode: colocate or server."
                    ),
                )
            )
        if _has_sequential_adaptive_entropy(training, trainer_args):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "entropy"),
                    code="sequential_vllm_adaptive_entropy_unsupported",
                    message=(
                        "training.vllm_mode: sequential does not support adaptive entropy "
                        "(trainer_args.use_adaptive_entropy)."
                    ),
                    remedy=(
                        "Use fixed trainer_args.entropy_coef with vllm_mode: sequential, or "
                        "switch to training.vllm_mode: colocate or server."
                    ),
                )
            )
        if training.get("route_flagged") is not None or (
            ts_obj is not None and getattr(ts_obj, "route_flagged", None) is not None
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "graft"),
                    code="sequential_vllm_graft_unsupported",
                    message=(
                        "training.vllm_mode: sequential cannot combine with "
                        "training.route_flagged (GRAFT)."
                    ),
                    remedy="Set training.use_vllm: false when using GRAFT.",
                )
            )
        if _is_per_reward_normalization(transform, training, trainer_args, ts_obj):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vllm_mode:sequential", "reward_normalization"),
                    code="per_reward_norm_async_unsupported",
                    message=(
                        "Per-reward normalization (`reward_normalization: per_reward` / "
                        "`multi_objective_aggregation: normalize_then_sum`) is not supported "
                        "with `training.vllm_mode: sequential`, which sums raw rewards before "
                        "group normalization."
                    ),
                    remedy=(
                        "Use `training.vllm_mode: colocate` or `server` with per-reward "
                        "normalization, or use `reward_normalization: group`."
                    ),
                )
            )
    cpu_offload_act = bool(
        training.get("cpu_offload_activations")
        or (getattr(ts_obj, "cpu_offload_activations", False) if ts_obj is not None else False)
    )
    if cpu_offload_act:
        if offload_layers_active(offload_layers):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="cpu_offload_activations_offload_layers_incompatible",
                    message=(
                        "`training.cpu_offload_activations` cannot combine with "
                        "`training.offload_layers` because 3-tier layer streaming manages its "
                        "own layer-boundary checkpointing."
                    ),
                    remedy=(
                        "Disable `training.cpu_offload_activations` (`false`) or disable "
                        "`training.offload_layers` (`none`)."
                    ),
                )
            )
        if _explicit_use_reentrant_true(training, trainer_args):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="cpu_offload_activations_reentrant_incompatible",
                    message=(
                        "`training.cpu_offload_activations` requires non-reentrant gradient "
                        "checkpointing (`use_reentrant: false`) and cannot combine with "
                        "explicit `gradient_checkpointing_kwargs.use_reentrant: true`."
                    ),
                    remedy=(
                        "Remove `use_reentrant: true` (Actuator auto-forces "
                        "`use_reentrant: false`) or disable `training.cpu_offload_activations`."
                    ),
                )
            )

    control_enabled = bool(control) and bool(control.get("enabled", True))
    preserve = _as_mapping(control.get("preserve") or control.get("preserve_kl")) if control_enabled else {}
    adaptive_kl = control.get("adaptive_kl") if control_enabled else None
    kl_coef = float(preserve.get("kl_coef", preserve.get("beta", 0.0)) or 0.0)
    project_conflicts = bool(preserve.get("project_conflicts", False))
    safety_anchor = bool(preserve.get("safety_anchor", False))
    fused_kl_requested = preserve.get("fused", True)
    kl_active = control_enabled and (kl_coef > 0.0 or bool(adaptive_kl) or safety_anchor)

    active_blocks: list[str] = []
    norm_kind = _normalize_block(kind)
    if norm_kind is not None:
        active_blocks.append(norm_kind)
    if qat_scheme:
        active_blocks.append("qat")
    if kl_active and fused_kl_requested is not False:
        active_blocks.append("fused_kl")
    if project_conflicts:
        active_blocks.append("agem")
    if safety_anchor:
        active_blocks.append("safety_anchor")
    if export_format in _TEXT_ONLY_EXPORT_FORMATS:
        exp_block = _normalize_block(f"quantize_{export_format}")
        if exp_block is not None:
            active_blocks.append(exp_block)

    canonical = _canonicalize_blocks(active_blocks) if active_blocks else CANONICAL_STAGE_ORDER

    # 1. QLoRA (4-bit quantization) + QAT -> incompatible
    if quantization in ("nf4", "affine4") and qat_scheme:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("qlora", "qat"),
                code="qlora_qat_incompatible",
                message=(
                    f"Recipe combines 4-bit QLoRA (quantization={quantization!r}) with "
                    f"quantization-aware training (training.qat_scheme={qat_scheme!r}), "
                    "which requires full-precision 16-bit base weights."
                ),
                remedy=(
                    "Drop quantization to train QAT on 16-bit weights, or remove "
                    "training.qat_scheme and quantize after training via export."
                ),
            )
        )
    if qat_scheme and str(qat_scheme).strip().lower() in STE_QAT_SCHEMES and (
        engine == "mlx" or quantization == "affine4"
    ):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("qat", "mlx"),
                code="ste_qat_unsupported_on_mlx",
                message=(
                    f"Sub-4-bit STE recovery QAT (training.qat_scheme={qat_scheme!r}) "
                    "is incompatible with Apple Silicon MLX."
                ),
                remedy="Use training.engine: actuator or trl on PyTorch/CUDA, or drop training.qat_scheme.",
            )
        )
    if fp8_training:
        if qat_scheme:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("qat",),
                    code="fp8_training_qat_incompatible",
                    message=(
                        f"Recipe combines FP8 linear training (training.fp8_training={fp8_training!r}) "
                        f"with QAT (training.qat_scheme={qat_scheme!r})."
                    ),
                    remedy="Remove training.fp8_training or training.qat_scheme.",
                )
            )
        if quantization in ("nf4", "affine4"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("qlora",),
                    code="fp8_training_qlora_incompatible",
                    message=(
                        f"Recipe combines FP8 linear training (training.fp8_training={fp8_training!r}) "
                        f"with 4-bit quantization (quantization={quantization!r})."
                    ),
                    remedy="Drop quantization to train 16-bit weights in FP8, or remove training.fp8_training.",
                )
            )
        if kind not in ("sft", "distill"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="fp8_training_method_unsupported",
                    message=(
                        f"FP8 linear training (training.fp8_training={fp8_training!r}) currently "
                        f"supports sft and distill runs, not {kind!r}."
                    ),
                    remedy="Use training.fp8_training with sft or distill, or disable it.",
                )
            )
        elif kind == "distill" and _schema_bool(training.get("distill_on_policy")):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="fp8_training_distill_on_policy_incompatible",
                    message=(
                        f"FP8 linear training (training.fp8_training={fp8_training!r}) cannot "
                        "combine with training.distill_on_policy: true (rollouts are not 16-aligned)."
                    ),
                    remedy="Set training.distill_on_policy: false or disable training.fp8_training.",
                )
            )
        if _schema_bool(training.get("packing")) or _schema_bool(
            _as_mapping(_get_attr_or_key(recipe, "trainer_args")).get("packing")
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="fp8_training_packing_incompatible",
                    message=(
                        f"FP8 linear training (training.fp8_training={fp8_training!r}) cannot "
                        "combine with packing=true (token batches must be 16-aligned)."
                    ),
                    remedy="Set training.packing: false or disable training.fp8_training.",
                )
            )
        if effective_host is not None and effective_host != "cuda":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="fp8_training_requires_sm89",
                    message=(
                        f"FP8 linear training requires an NVIDIA CUDA SM 89+ GPU; "
                        f"target host is {effective_host!r}."
                    ),
                    remedy="Run fp8_training on an Ada/Hopper/Blackwell CUDA GPU or disable it.",
                )
            )
        elif cc is not None and cc < (8, 9):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("train",),
                    code="fp8_training_requires_sm89",
                    message=(
                        f"FP8 linear training requires NVIDIA SM 89+; "
                        f"detected compute capability is {cc[0]}.{cc[1]}."
                    ),
                    remedy="Run fp8_training on SM 89+ hardware or disable it.",
                )
            )

    # 2. A-GEM (project_conflicts=True) without active retain/KL anchor or on MLX -> incompatible
    if project_conflicts and not kl_active:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("agem",),
                code="agem_without_retain_anchor",
                message=(
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: true) "
                    "requires an active retain or KL anchor (kl_coef > 0, adaptive_kl, or safety_anchor)."
                ),
                remedy=(
                    "Enable --preserve-kl or --adaptive-kl (or safety_anchor), "
                    "or set project_conflicts: false."
                ),
            )
        )
    if project_conflicts and engine == "mlx":
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("agem", "mlx"),
                code="agem_unsupported_on_mlx",
                message=(
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: true) "
                    "is not supported by the Apple Silicon MLX engine (mlx-lm)."
                ),
                remedy=(
                    "Use the PyTorch/TRL engine (leave out --engine mlx / training.engine: mlx), "
                    "or disable --agem / project_conflicts."
                ),
            )
        )
    if project_conflicts and kind == "grpo":
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("agem", "grpo"),
                code="agem_unsupported_on_grpo",
                message=(
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: true) "
                    "is not supported on GRPO because TRL's GRPOTrainer computes KL natively via "
                    "`beta` without exposing separate logits from compute_loss."
                ),
                remedy="Disable --agem / project_conflicts on GRPO, or use SFT/DPO.",
            )
        )
    if kind == "es":
        es_block = _as_mapping(transform.get("es"))
        es_param_space = str(es_block.get("param_space") or "full").strip().lower()
        es_backend = str(es_block.get("rollout_backend") or "auto").strip().lower()
        if project_conflicts:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("agem", "es"),
                    code="agem_unsupported_on_es",
                    message=(
                        "A-GEM gradient conflict projection (control.preserve.project_conflicts: true) "
                        "is not supported on Evolution Strategies (`transform.kind: es`) because ES "
                        "is backpropagation-free and has no gradients to project."
                    ),
                    remedy="Disable --agem / project_conflicts on ES, or use SFT/DPO.",
                )
            )
        if control_enabled:
            es_control_hooks: list[str] = []
            if preserve:
                if safety_anchor:
                    es_control_hooks.append("control.preserve.safety_anchor")
                if kl_coef > 0.0:
                    es_control_hooks.append("control.preserve.kl_coef")
                if (
                    preserve.get("replay_dataset") is not None
                    or float(preserve.get("replay_ratio", 0.0) or 0.0) > 0.0
                ):
                    es_control_hooks.append("control.preserve.replay")
                if not project_conflicts and not es_control_hooks:
                    es_control_hooks.append("control.preserve")
            if (
                control.get("replay_dataset") is not None
                or float(control.get("replay_ratio", 0.0) or 0.0) > 0.0
            ) and "control.preserve.replay" not in es_control_hooks:
                es_control_hooks.append("control.replay")
            if adaptive_kl is not None:
                es_control_hooks.append("control.adaptive_kl")
            if control.get("curriculum") is not None:
                es_control_hooks.append("control.curriculum")
            safety_ctrl = control.get("safety")
            if safety_ctrl is not None:
                safety_map = _as_mapping(safety_ctrl)
                if safety_map.get("zclip", True):
                    es_control_hooks.append("control.safety.zclip")
                elif safety_map.get("interlock", True):
                    es_control_hooks.append("control.safety.interlock")
                else:
                    es_control_hooks.append("control.safety")
            if es_control_hooks:
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("control", "es"),
                        code="es_control_unsupported",
                        message=(
                            f"Control hook(s) {', '.join(es_control_hooks)} are not supported on "
                            "Evolution Strategies (`transform.kind: es`) because ES is "
                            "backpropagation-free and has no gradient, KL-loss, safety-anchor, "
                            "ZClip, curriculum, or replay hooks."
                        ),
                        remedy=(
                            "Remove the control: block (or set control.enabled: false) on ES, "
                            "or use SFT/DPO/GRPO."
                        ),
                    )
                )
        if engine == "unsloth":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("es", "unsloth"),
                    code="es_unsupported_on_unsloth",
                    message=(
                        "Evolution Strategies (`transform.kind: es`) cannot run on `training.engine: unsloth` "
                        "because Unsloth patches backprop LoRA trainers."
                    ),
                    remedy="Use training.engine: actuator or trl (or mlx on Apple Silicon).",
                )
            )
        if es_param_space == "lora" and (es_backend in ("vllm", "mlx") or engine == "mlx"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("es", "lora", es_backend if es_backend in ("vllm", "mlx") else "mlx"),
                    code="es_lora_backend_incompatible",
                    message=(
                        "LoRA-ES (`transform.es.param_space: lora`) is only supported on PyTorch "
                        "(`rollout_backend: torch` or `auto`), not "
                        f"`rollout_backend: {es_backend}` / `training.engine: {engine or 'auto'}`."
                    ),
                    remedy=(
                        "Use rollout_backend: torch/auto with param_space: lora, or "
                        "param_space: full with vllm/mlx."
                    ),
                )
            )
        if quantization in ("nf4", "affine4") and es_param_space == "full":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("es", "qlora"),
                    code="es_full_quantized_incompatible",
                    message=(
                        f"Full-parameter ES (`transform.es.param_space: full`) cannot perturb 4-bit "
                        f"quantized weights (`quantization: {quantization}`) in place."
                    ),
                    remedy=(
                        "Set transform.es.param_space: lora (or --es-lora), or drop quantization."
                    ),
                )
            )
    if kind in ("embed", "rerank"):
        embed_block = _as_mapping(transform.get("embed"))
        if engine in ("mlx", "unsloth"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(kind, engine),
                    code="embed_rerank_unsupported_engine",
                    message=(
                        f"`transform.kind: {kind}` trains through SentenceTransformers on PyTorch "
                        f"and does not support `training.engine: {engine}`."
                    ),
                    remedy="Use training.engine: actuator or trl.",
                )
            )
        if quantization in ("nf4", "affine4") and not lora:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(kind, "qlora"),
                    code="embed_rerank_quantized_requires_lora",
                    message=(
                        f"`transform.kind: {kind}` with `quantization: {quantization}` requires "
                        "a LoRA adapter (`lora:`) because 4-bit weights cannot be updated directly."
                    ),
                    remedy="Add a `lora:` block (or `--lora-r 16`), or drop 4-bit quantization.",
                )
            )
        if kind == "rerank" and embed_block.get("matryoshka_dims"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("rerank", "matryoshka"),
                    code="matryoshka_only_for_embed",
                    message=(
                        "`transform.embed.matryoshka_dims` applies only to bi-encoder embeddings "
                        "(`transform.kind: embed`), not cross-encoder rerankers (`rerank`)."
                    ),
                    remedy="Remove matryoshka_dims, or switch to transform.kind: embed.",
                )
            )
        if control_enabled and (preserve or adaptive_kl is not None or project_conflicts):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("control", kind),
                    code="embed_rerank_control_unsupported",
                    message=(
                        f"LLM preservation/KL control hooks are not supported on `transform.kind: {kind}`."
                    ),
                    remedy="Remove the control: block (or set control.enabled: false).",
                )
            )
    if kind in ("decision", "router", "cartridge", "reward_head"):
        if engine in ("mlx", "unsloth"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(kind, engine),
                    code="specialist_unsupported_engine",
                    message=(
                        f"`transform.kind: {kind}` runs frozen-backbone feature extraction and head "
                        f"training on PyTorch and does not support `training.engine: {engine}`."
                    ),
                    remedy="Use training.engine: actuator or trl (or leave it unset).",
                )
            )
        if lora:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(kind, "lora"),
                    code="specialist_lora_unsupported",
                    message=(
                        f"`transform.kind: {kind}` trains a lightweight head on frozen backbone "
                        "features and does not attach a LoRA adapter."
                    ),
                    remedy="Remove the `lora:` block.",
                )
            )
        if quantization in ("nf4", "affine4"):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(kind, quantization),
                    code="specialist_quantization_unsupported",
                    message=(
                        f"`transform.kind: {kind}` extracts frozen hidden states in native precision "
                        f"and does not support `quantization: {quantization}`."
                    ),
                    remedy="Remove `quantization:` to extract frozen backbone features cleanly.",
                )
            )
        if control_enabled and (
            control.get("enabled") is True
            or preserve
            or adaptive_kl is not None
            or project_conflicts
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("control", kind),
                    code="specialist_control_unsupported",
                    message=(
                        f"Generative KL/A-GEM control hooks are not supported on `transform.kind: {kind}`."
                    ),
                    remedy="Remove the control: block (or set control.enabled: false).",
                )
            )
        eval_block = _as_mapping(_get_attr_or_key(recipe, "eval"))
        eff_eval_mode = str(
            _get_attr_or_key(recipe, "eval_mode") or eval_block.get("mode") or ""
        ).strip().lower()
        if eff_eval_mode == "strict":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(kind, "eval_strict"),
                    code="specialist_strict_eval_unsupported",
                    message=(
                        f"`transform.kind: {kind}` does not support `eval.mode: strict` (--verify-export); "
                        "fast Verdict already scores the specialist bundle on untouched report_fold."
                    ),
                    remedy="Use eval.mode: fast (the default) or eval.mode: none.",
                )
            )
        if kind == "cartridge":
            from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

            exp_ollama = bool(export.get("ollama"))
            bad_rc_targets = unsupported_cartridge_export_targets(
                export.get("format"),
                export.get("export_format"),
                _get_attr_or_key(recipe, "export_mode"),
                ollama=exp_ollama,
            )
            if bad_rc_targets:
                bad_tgt = bad_rc_targets[0]
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("cartridge", bad_tgt),
                        code="cartridge_unsupported_target",
                        message=(
                            f"`transform.kind: cartridge` does not support export/serving target "
                            f"{bad_tgt!r}; soft-prompt cartridges support Hugging Face inputs_embeds "
                            "serving only (not GGUF, Ollama, MLX, vLLM, TorchAO, adapter, or merged checkpoints)."
                        ),
                        remedy=(
                            "Set `export.format: bundle` and serve via Hugging Face `inputs_embeds` "
                            "with `actuator.load_cartridge(...)`."
                        ),
                    )
                )
            if use_vllm_req:
                findings.append(
                    CompatibilityFinding(
                        state="incompatible",
                        blocks=("cartridge", "vllm"),
                        code="cartridge_vllm_unsupported",
                        message=(
                            "`transform.kind: cartridge` does not support vLLM serving or rollouts "
                            "(`training.use_vllm: true`); soft-prompt cartridges support Hugging Face "
                            "inputs_embeds serving only."
                        ),
                        remedy="Set `training.use_vllm: false` and omit `training.vllm_mode`.",
                    )
                )
        if kind == "router":
            router_block = _as_mapping(transform.get("router"))
            cands = router_block.get("candidates")
            fb = router_block.get("fallback")
            if isinstance(cands, Sequence) and not isinstance(cands, (str, bytes)):
                if len(set(cands)) < 2:
                    findings.append(
                        CompatibilityFinding(
                            state="incompatible",
                            blocks=("router", "candidates"),
                            code="router_too_few_candidates",
                            message="Router requires at least 2 distinct candidate models.",
                            remedy="List >= 2 models in transform.router.candidates.",
                        )
                    )
                if fb is not None and fb not in cands:
                    findings.append(
                        CompatibilityFinding(
                            state="incompatible",
                            blocks=("router", "fallback"),
                            code="router_fallback_not_in_candidates",
                            message=f"transform.router.fallback {fb!r} must be listed in transform.router.candidates.",
                            remedy="Set transform.router.fallback to one of transform.router.candidates.",
                        )
                    )

    # 3. Vision model (VLM w/ processor) + text-only quantized export -> incompatible
    if _is_vlm(traits) and export_format in _TEXT_ONLY_EXPORT_FORMATS:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=(f"quantize_{export_format}",),
                code="vlm_text_only_export",
                message=(
                    f"Export format {export_format!r} is text-only and cannot export a "
                    "vision-language model with its processor intact."
                ),
                remedy="Set export.format to 'adapter' or 'merged' for vision-language models.",
            )
        )

    # 4. Hardware-specific kernels on unsupported host_kind -> incompatible
    if qat_scheme:
        _check_hardware_scheme(
            str(qat_scheme),
            host=effective_host,
            cc=cc,
            blocks=("qat",),
            findings=findings,
        )
    export_scheme = export.get("scheme")
    if export_scheme:
        _check_hardware_scheme(
            str(export_scheme),
            host=effective_host,
            cc=cc,
            blocks=(f"quantize_{export_format}" if export_format in _TEXT_ONLY_EXPORT_FORMATS else "export",),
            findings=findings,
        )
    if (engine == "mlx" or quantization == "affine4" or export_format == "mlx") and (
        effective_host is not None and effective_host not in _APPLE_HOSTS
    ):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("mlx",),
                code="hardware_mlx_requires_apple_silicon",
                message=(
                    f"MLX training/export requires Apple Silicon (mps); "
                    f"target host is {effective_host!r}."
                ),
                remedy="Use training.engine: actuator or trl (and quantization: nf4 on CUDA) on this host.",
            )
        )
    if quantization == "nf4" and effective_host is not None and effective_host in ("cpu", *_APPLE_HOSTS):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("qlora",),
                code="hardware_nf4_requires_cuda",
                message=f"4-bit NF4 QLoRA requires an NVIDIA CUDA GPU; target host is {effective_host!r}.",
                remedy=(
                    "Use quantization: affine4 with training.engine: mlx on Apple Silicon, "
                    "or train without 4-bit NF4 on CPU."
                ),
            )
        )

    # 5. Fused KL on cpu/mps, float16, or trainable lm_head -> degraded
    if kl_active and fused_kl_requested is not False:
        fallback_reasons: list[str] = []
        if effective_host in ("cpu", *_APPLE_HOSTS):
            fallback_reasons.append(f"device {effective_host!r} has no CUDA Triton kernel")
        if dtype == "float16":
            fallback_reasons.append("float16 GradScaler disables the fused kernel")
        if lora is None or traits.get("trainable_lm_head") is True:
            fallback_reasons.append("trainable lm_head (full-weight fine-tuning) requires eager logits")
        if fallback_reasons:
            findings.append(
                CompatibilityFinding(
                    state="degraded",
                    blocks=("fused_kl",),
                    code="fused_kl_eager_fallback",
                    message=(
                        "Fused chunked KL will automatically fall back to eager PreservationAnchor "
                        f"with higher VRAM usage ({'; '.join(fallback_reasons)})."
                    ),
                    remedy=(
                        "Run LoRA/QLoRA in bfloat16 on CUDA to use the low-VRAM fused KL kernel, "
                        "or keep the safe eager fallback."
                    ),
                )
            )

    # 6. Sub-3-bit uniform PTQ without imatrix/calibration -> degraded
    raw_quants = export.get("quant_types", export.get("quant"))
    quant_list = _normalize_quant_list(raw_quants)
    has_imatrix = bool(export.get("imatrix") or export.get("calibration_mode") or export.get("calibration"))
    has_target_vram = export.get("target_vram") is not None or export.get("max_kld") is not None
    if quant_list and not has_imatrix and not has_target_vram:
        sub3 = [q for q in quant_list if _is_sub3bit_quant(q)]
        if sub3:
            findings.append(
                CompatibilityFinding(
                    state="degraded",
                    blocks=("quantize_gguf",),
                    code="sub3bit_without_imatrix",
                    message=(
                        f"Sub-3-bit uniform quantization ({', '.join(sub3)}) without imatrix "
                        "calibration risks severe degradation on reasoning and multi-turn agents."
                    ),
                    remedy=(
                        "Enable --imatrix --calibration-mode assistant-only, or use "
                        "--target-vram for dynamic mixed-precision allocation."
                    ),
                )
            )

    # Forward optional structural export fields if declared on export section
    if export.get("drop_subblocks"):
        _check_drop_subblocks(allow_custom_runtime=allow_custom_runtime, findings=findings)
    if export.get("slice_mlp"):
        _check_mlp_slicing(traits, allow_custom_runtime=allow_custom_runtime, findings=findings)
    if export.get("prune_experts") is not None:
        _check_moe_pruning(
            export.get("prune_experts"),
            traits,
            allow_custom_runtime=allow_custom_runtime,
            findings=findings,
        )
    if export.get("trim_vocab") is not None:
        _check_vocab_trim(traits, findings=findings)

    engine_args_map = _as_mapping(_get_attr_or_key(recipe, "engine_args"))
    gpus_val = _as_int(
        training.get("gpus")
        or _get_attr_or_key(recipe, "gpus")
        or traits.get("gpus")
        or traits.get("num_processes")
        or os.environ.get("WORLD_SIZE")
    ) or 1
    fsdp_val = bool(
        training.get("fsdp")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
        or traits.get("fsdp_enabled")
        or os.environ.get("ACCELERATE_USE_FSDP")
        or os.environ.get("FSDP_SHARDING_STRATEGY")
    )

    vocab_adapt_cfg = _get_attr_or_key(recipe, "vocab_adapt")
    if vocab_adapt_cfg is not None:
        cart_raw = transform.get("cartridge") or _get_attr_or_key(recipe, "cartridge") or traits.get("cartridge")
        cart_fp = (
            traits.get("cartridge_tokenizer_fingerprint")
            or _read_cartridge_tokenizer_fingerprint(cart_raw)
        )
        tok_spec = _get_attr_or_key(recipe, "tokenizer") or model_spec
        va_export_mode = (
            _get_attr_or_key(recipe, "export_mode")
            or export.get("format")
            or ("bundle" if kind == "cartridge" else "adapter")
        )
        va_eval_rec = _as_mapping(_get_attr_or_key(recipe, "evaluation"))
        va_canary_rec = va_eval_rec.get("canary") or ()
        va_canary_rec_set = (
            {str(va_canary_rec).strip().lower()}
            if isinstance(va_canary_rec, str)
            else {str(c).strip().lower() for c in va_canary_rec}
            if isinstance(va_canary_rec, Sequence)
            else set()
        )
        va_lora_rec = _get_attr_or_key(recipe, "lora")
        for code, block_b, msg, rem, _facts in _collect_vocab_adapt_findings(
            vocab_adapt=vocab_adapt_cfg,
            is_gguf=bool(is_gguf or training.get("gguf_packed") is True),
            engine=engine,
            quantization=quantization,
            gpus=gpus_val,
            fsdp_enabled=fsdp_val,
            distributed=bool(training.get("distributed") or traits.get("distributed")),
            export_mode=str(va_export_mode),
            has_hashed_ple=bool(traits.get("has_ple") or traits.get("has_hashed_ple")),
            ple_ngram_size=traits.get("ple_ngram_size"),
            use_vllm=bool(use_vllm_req),
            vllm_mode=str(vllm_mode_req) if vllm_mode_req is not None else None,
            transform_kind=kind,
            teacher_model_kind=transform.get("teacher_model_kind") or training.get("teacher_model_kind"),
            distill_teacher_source=training.get("distill_teacher_source") or transform.get("distill_teacher_source"),
            cartridge_present=bool(cart_raw is not None or kind == "cartridge"),
            cartridge_tokenizer_fingerprint=cart_fp,
            adapted_tokenizer_fingerprint=traits.get("adapted_tokenizer_fingerprint"),
            after_stage=traits.get("after_stage"),
            has_prior_train=bool(traits.get("has_prior_train")),
            tokenizer_source=str(tok_spec) if tok_spec is not None else None,
            tokenizer_type=traits.get("tokenizer_type"),
            init_adapter_path=transform.get("init_adapter_path"),
            safety_audit=bool(
                _get_attr_or_key(recipe, "safety_audit")
                or va_eval_rec.get("safety_audit")
                or ("safety" in va_canary_rec_set)
            ),
            epistemic=bool(
                _get_attr_or_key(recipe, "epistemic")
                or va_eval_rec.get("epistemic")
                or ("science" in va_canary_rec_set)
            ),
            has_lora=va_lora_rec is not None and va_lora_rec is not False,
            optim=training.get("optim"),
            route_flagged=bool(training.get("route_flagged")),
        ):
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("vocab_adapt", block_b),
                    code=code,
                    message=msg,
                    remedy=rem,
                    enforced_blocking=True,
                )
            )
    grpo_beta_val = (
        float(recipe.effective_grpo_beta())
        if hasattr(recipe, "effective_grpo_beta") and callable(recipe.effective_grpo_beta)
        else float(
            _as_float(training.get("beta"))
            if _as_float(training.get("beta")) is not None
            else (_as_float(trainer_args.get("beta")) or kl_coef or 0.0)
        )
    )
    lora_args_map = _as_mapping(_get_attr_or_key(recipe, "lora_args"))
    model_args_map = _as_mapping(_get_attr_or_key(recipe, "model_args"))
    raw_uni_compat = transform.get("uni_mopd_init_adapters")
    uni_compat_adapters = (
        tuple(raw_uni_compat)
        if isinstance(raw_uni_compat, (list, tuple))
        else ((raw_uni_compat,) if isinstance(raw_uni_compat, str) and raw_uni_compat.strip() else ())
    )
    shared_optim_findings = _collect_vllm_sharing_and_custom_optim_findings(
        kind=kind,
        distill_on_policy=_schema_bool(training.get("distill_on_policy")),
        has_harness=bool(str(transform.get("harness") or "").strip()),
        engine=engine,
        raw_use_vllm=training.get("use_vllm"),
        vllm_mode=training.get("vllm_mode"),
        vllm_weight_sharing=training.get("vllm_weight_sharing"),
        optim=training.get("optim") or trainer_args.get("optim"),
        lora_present=lora is not None,
        lora_obj=lora,
        lora_args=lora_args_map,
        lora_merge_aware=training.get("lora_merge_aware"),
        init_adapter_path=transform.get("init_adapter_path"),
        uni_mopd_adapters=uni_compat_adapters,
        uni_mopd_merge_method=str(transform.get("uni_mopd_merge_method") or "svd"),
        uni_mopd_target_rank=_as_int(transform.get("uni_mopd_target_rank")),
        model_args=model_args_map,
        quantization=quantization,
        is_gguf=bool(is_gguf or training.get("gguf_packed") is True),
        experts_in_4bit=training.get("experts_in_4bit") is True,
        dtype=dtype,
        device=declared_device,
        effective_host=effective_host,
        cc=cc,
        gpus=gpus_val,
        fsdp_enabled=fsdp_val,
        deepspeed_enabled=bool(trainer_args.get("deepspeed") or training.get("deepspeed")),
        offload_layers_on=offload_layers_active(offload_layers),
        activation_offloading=bool(
            _schema_bool(training.get("activation_offloading"))
            or _schema_bool(trainer_args.get("activation_offloading"))
        ),
        route_flagged=bool(training.get("route_flagged")),
        qat_scheme=qat_scheme,
        fp8_training=fp8_training,
        engram_offload=(
            training.get("engram_offload")
            if training.get("engram_offload") is not None
            else ("ram" if training.get("ple_cpu_offload") is True else None)
        ),
        chat_template=training.get("chat_template"),
        expandable_segments=training.get("expandable_segments") is True,
        compile_layers_on=engine_args_map.get("compile_layers", True) is not False,
        use_liger_kernel=bool(
            _schema_bool(training.get("use_liger_kernel"))
            or _schema_bool(trainer_args.get("use_liger_kernel"))
        ),
        cast_lm_head_to_fp32=trainer_args.get("cast_lm_head_to_fp32") is True,
        vllm_enable_sleep_mode=trainer_args.get("vllm_enable_sleep_mode") is True,
        grpo_beta=grpo_beta_val,
        precompute_ref_log_probs=trainer_args.get("precompute_ref_log_probs") is True,
        control_enabled=control_enabled,
        project_conflicts=project_conflicts,
        kl_coef=kl_coef,
        adaptive_kl=adaptive_kl,
        safety_anchor=safety_anchor,
        is_vlm=_is_vlm(traits),
        is_moe=bool(traits.get("is_moe")),
        is_hybrid=_is_hybrid_traits(traits),
    )
    for item in shared_optim_findings:
        findings.append(
            CompatibilityFinding(
                state=item.state,
                blocks=item.blocks,
                code=item.rule_id,
                message=item.message,
                remedy=item.remedy,
                enforced_blocking=item.blocks_run,
            )
        )

    return _build_report(findings, canonical, clean_blocks=tuple(active_blocks))


def validate_export_compatibility(
    *,
    format: str,
    model_traits: Mapping[str, Any] | None = None,
    quant_types: Sequence[str] = (),
    target_vram: str | float | None = None,
    max_kld: float | None = None,
    imatrix: bool = False,
    prune_experts: int | Sequence[int] | Mapping[Any, int] | None = None,
    slice_mlp: bool = False,
    drop_subblocks: bool = False,
    trim_vocab: str | int | None = None,
    allow_custom_runtime: bool = False,
    is_quantized_input: bool = False,
    draft_head: bool = False,
    rotate: bool = False,
    surgery: bool = False,
    host_kind: str | None = None,
) -> CompatibilityReport:
    """Validate an export or compression pipeline request before running external tools."""
    fmt = str(format).strip().lower()
    traits = dict(model_traits or {})
    quants = _normalize_quant_list(quant_types)
    host = _normalize_host(host_kind)
    cc = _compute_capability(traits, None)
    findings: list[CompatibilityFinding] = []

    # Build the implied block sequence in canonical order
    active: list[str] = []
    if surgery:
        active.append("abliterate")
    if rotate:
        active.append("rotate")
    if imatrix:
        active.append("imatrix")
    if prune_experts is not None:
        active.append("prune_experts")
    if slice_mlp:
        active.append("slice_mlp")
    if drop_subblocks:
        active.append("drop_subblocks")

    is_dynamic_gguf = fmt == "gguf" and (target_vram is not None or max_kld is not None)
    export_block = (
        "dynamic_gguf"
        if is_dynamic_gguf
        else (_normalize_block(f"quantize_{fmt}") if fmt in _TEXT_ONLY_EXPORT_FORMATS else None)
    )
    if export_block is not None:
        active.append(export_block)
    if trim_vocab is not None:
        active.append("trim_vocab")
    if draft_head:
        active.append("draft_head")

    canonical = _canonicalize_blocks(active) if active else CANONICAL_STAGE_ORDER

    # 0. Soft-prompt cartridge bundles only support HF inputs_embeds serving
    from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

    norm_art_kind = _norm_artifact_kind(traits.get("artifact_kind"))
    if norm_art_kind == "cartridge-bundle" and unsupported_cartridge_export_targets(fmt):
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("cartridge", fmt),
                code="cartridge_unsupported_target",
                message=(
                    f"Soft-prompt cartridge bundles cannot be exported to {fmt!r}; "
                    "only Hugging Face `inputs_embeds` serving is supported."
                ),
                remedy=(
                    "Load the cartridge bundle directly with `actuator.load_cartridge(bundle_dir)` "
                    "and serve on a 16-bit Hugging Face model via `prepare_inputs_embeds(...)`."
                ),
            )
        )

    # 1. VLM + text-only quantized export
    if _is_vlm(traits) and fmt in _TEXT_ONLY_EXPORT_FORMATS:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=(export_block or fmt,),
                code="vlm_text_only_export",
                message=(
                    f"Text-only quantized export format {fmt!r} cannot export a "
                    "vision-language model with its vision processor intact."
                ),
                remedy="Export the LoRA adapter or merged 16-bit checkpoint instead.",
            )
        )

    # 2. Hardware checks
    if fmt == "mlx" and host is not None and host not in _APPLE_HOSTS:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("quantize_mlx",),
                code="hardware_mlx_requires_apple_silicon",
                message=f"MLX export requires Apple Silicon (mps); current host is {host!r}.",
                remedy="Export to GGUF, TorchAO, or vLLM on this host instead.",
            )
        )
    for q_name in quants:
        _check_hardware_scheme(
            q_name,
            host=host,
            cc=cc,
            blocks=(export_block or fmt,),
            findings=findings,
        )

    # 3. Pre-quantized input incompatible with 16-bit transforms
    if is_quantized_input:
        if surgery:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("abliterate",),
                    code="surgery_on_quantized_weights",
                    message=(
                        "Directional surgery cannot run cleanly in place on already-quantized "
                        "4-bit/8-bit or GGUF weights."
                    ),
                    remedy="Run surgery on the 16-bit base or merged checkpoint first, then quantize afterward.",
                )
            )
        if rotate:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("rotate",),
                    code="rotate_on_quantized_weights",
                    message="Offline weight rotation requires 16-bit weights prior to quantization.",
                    remedy="Apply rotation to the 16-bit checkpoint before quantizing.",
                )
            )
        if prune_experts is not None:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("prune_experts",),
                    code="prune_experts_on_quantized_weights",
                    message=(
                        "Physical MoE expert pruning requires an unquantized 16-bit GGUF file; "
                        "this input GGUF is already quantized."
                    ),
                    remedy="Run --prune-experts on the 16-bit base or merged checkpoint before quantizing.",
                )
            )
        if slice_mlp:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("slice_mlp",),
                    code="slice_mlp_on_quantized_weights",
                    message=(
                        "Wanda per-layer MLP width slicing requires an unquantized 16-bit GGUF file; "
                        "this input GGUF is already quantized."
                    ),
                    remedy="Run --slice-mlp on the 16-bit base or merged checkpoint before quantizing.",
                )
            )

    if rotate and traits.get("absorbable_rotation") is False:
        findings.append(
            CompatibilityFinding(
                state="incompatible",
                blocks=("rotate",),
                code="rotation_non_absorbable_arch",
                message=(
                    "Offline orthogonal weight rotation cannot be absorbed cleanly into this "
                    "architecture's normalization layers."
                ),
                remedy="Skip the rotate block and calibrate with --imatrix or --target-vram instead.",
            )
        )

    # 4. Dynamic budget (--target-vram / --max-kld) conflicts
    if target_vram is not None or max_kld is not None:
        if fmt != "gguf":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=(fmt,),
                    code="dynamic_budget_requires_gguf",
                    message="--target-vram and --max-kld mixed-precision allocation apply only to --gguf exports.",
                    remedy="Pass --gguf alongside --target-vram or --max-kld.",
                )
            )
        if len(quants) > 1:
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("dynamic_gguf",),
                    code="multi_quant_with_dynamic_budget",
                    message=(
                        f"Cannot combine multiple explicit --quant types ({', '.join(quants)}) "
                        "with --target-vram or --max-kld auto-allocation."
                    ),
                    remedy="Omit --quant (or pass at most one floor type) when using --target-vram or --max-kld.",
                )
            )

    # 5. MoE pruning, MLP slicing, sub-block dropping
    if prune_experts is not None:
        _check_moe_pruning(
            prune_experts,
            traits,
            allow_custom_runtime=allow_custom_runtime,
            findings=findings,
        )
    if slice_mlp:
        _check_mlp_slicing(traits, allow_custom_runtime=allow_custom_runtime, findings=findings)
    if drop_subblocks:
        _check_drop_subblocks(allow_custom_runtime=allow_custom_runtime, findings=findings)

    # 6. Multi-format GGUF vocabulary trimming (gpt2/bpe/gemma4, llama, t5)
    unquantized_only = (
        not is_quantized_input
        and not is_dynamic_gguf
        and all(q in _UNQUANTIZED_GGUF_TYPES for q in quants)
    )
    if trim_vocab is not None:
        if fmt != "gguf":
            findings.append(
                CompatibilityFinding(
                    state="incompatible",
                    blocks=("trim_vocab", fmt),
                    code="vocab_trim_requires_gguf",
                    message="Multi-format GGUF vocabulary trimming (gpt2/bpe/gemma4/llama/t5) operates on quantized GGUF files.",
                    remedy="Use --gguf with --trim-vocab.",
                )
            )
        elif unquantized_only:
            findings.append(
                CompatibilityFinding(
                    state="ordered",
                    blocks=("trim_vocab", "quantize_gguf"),
                    code="vocab_trim_after_quantization",
                    message=(
                        "Multi-format GGUF vocabulary trimming must run after quantization "
                        "so kept quantized tensor rows are copied byte-for-byte without requantizing."
                    ),
                    remedy="Quantize the GGUF (for example q4_k_m or --target-vram) before applying --trim-vocab.",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )
        _check_vocab_trim(traits, findings=findings)

    # 7. Explicit canonical ordering constraints (non-blocking when unordered kwargs can execute in order)
    if rotate and not is_quantized_input and (imatrix or prune_experts is not None or slice_mlp):
        downstream = tuple(
            name
            for name, active_flag in (
                ("imatrix", imatrix),
                ("prune_experts", prune_experts is not None),
                ("slice_mlp", slice_mlp),
            )
            if active_flag
        )
        findings.append(
            CompatibilityFinding(
                state="ordered",
                blocks=("rotate", *downstream),
                code="rotate_before_calibration_and_slicing",
                message=(
                    "Offline weight rotation must precede imatrix calibration and "
                    "MoE/MLP structural slicing so activation statistics match the rotated basis."
                ),
                remedy=f"Execute in canonical order: {' -> '.join(canonical)}.",
                stage_order=canonical,
                enforced_blocking=False,
            )
        )
    if trim_vocab is not None and draft_head and fmt == "gguf" and not unquantized_only:
        findings.append(
            CompatibilityFinding(
                state="ordered",
                blocks=("trim_vocab", "draft_head"),
                code="vocab_trim_before_draft_head",
                message=(
                    "Multi-format GGUF vocabulary trimming must run after quantization "
                    "and before draft-head training so the draft head matches the final vocabulary."
                ),
                remedy=f"Execute in canonical order: {' -> '.join(canonical)}.",
                stage_order=canonical,
                enforced_blocking=False,
            )
        )

    # 9. Sub-3-bit uniform PTQ without imatrix caveat
    if (
        fmt == "gguf"
        and not imatrix
        and not is_dynamic_gguf
        and any(_is_sub3bit_quant(q) for q in quants)
    ):
        low_quants = [q for q in quants if _is_sub3bit_quant(q)]
        findings.append(
            CompatibilityFinding(
                state="degraded",
                blocks=("quantize_gguf",),
                code="sub3bit_without_imatrix",
                message=(
                    f"Sub-3-bit uniform GGUF quantization ({', '.join(low_quants)}) without "
                    "imatrix calibration risks severe quality and multi-turn agent degradation."
                ),
                remedy=(
                    "Pass --imatrix --calibration-mode assistant-only, or use "
                    "--target-vram for sensitivity-weighted dynamic mixed-precision GGUF."
                ),
            )
        )

    return _build_report(findings, canonical, clean_blocks=tuple(active))


# ===========================================================================
# Recipe-level compatibility rules & canonical stage order
# ===========================================================================

STAGE_ORDER: tuple[str, ...] = (
    "pre_flight",
    "env_rollout",
    "core_train",
    "surgery",
    "merge_adapter",
    "pre_ptq",
    "export_quant",
    "verify_audit",
)

STAGE_LABELS: dict[str, str] = {
    "pre_flight": "Check the environment and choose examples",
    "env_rollout": "Try tasks in the environment",
    "core_train": "Train",
    "surgery": "Edit the model's behaviour directly",
    "merge_adapter": "Merge the adapter into the model",
    "pre_ptq": "Prepare the weights for compression",
    "export_quant": "Export and compress",
    "verify_audit": "Judge the result",
}

_LOWBIT_OPTIM_TOKENS = ("8bit", "4bit")
_ADAM_LOWBIT_EPS_FLOOR = 1e-10
_QLORA_GRPO_MAX_ROLLOUTS = 32
_QLORA_GRPO_EFFECTIVE_LR_CEILING = 5e-5
_SAFE_QLORA_GRPO_LR = 1e-5
_SDFT_ONLY_KINDS = frozenset(("self-distill", "self_distill", "sdft", "opsd"))
_SELF_DISTILL_KINDS = _SDFT_ONLY_KINDS | frozenset(("sdpo",))
_HINT_COLUMNS = frozenset(("hint", "reference", "demonstration", "solution"))
_HINT_FALLBACK_COLUMNS = frozenset(("answer", "completion"))
_JUDGE_PREFIXES = ("judge:", "rubric:")
_NON_DETERMINISTIC_REWARD_PREFIXES = (*_JUDGE_PREFIXES, "rm:")
_QUANT_EXPORT_FORMATS = frozenset(("gguf", "torchao", "vllm", "mlx", "awq", "fp8", "nvfp4"))
_DOCKER_INFO_TIMEOUT = 5.0
_OVERRIDE_HOW = (
    "set pre_flight.allow_high_lr: true in the recipe (--allow-high-lr on actuator train or "
    "actuator run) to run anyway"
)
_RUN_ANYWAY = {"set": {"allow_high_lr": True}, "label": "Run anyway (skip the safety check)"}
_ENGINE_WORDS = {"mlx": "the Mac engine", "unsloth": "the Unsloth engine"}


# ---------------------------------------------------------------------------
# Context: one computation for every caller
# ---------------------------------------------------------------------------


def _docker_running() -> bool:
    """Whether a Docker daemon answers here (``docker info`` exits 0), as ``env:python-exec``
    and the OpenEnv client ask it; a missing CLI or a stopped daemon is ``False``."""
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        return False
    try:
        probe = subprocess.run(
            [docker_bin, "info"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_DOCKER_INFO_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _cached_is_moe(model: str | None) -> bool | None:
    """Whether ``model`` routes tokens to experts, from its ``config.json`` on this computer
    (a local folder or the Hugging Face cache; never downloaded here); ``None`` when unknown."""
    if not isinstance(model, str) or not model.strip():
        return None
    try:
        from actuator.recipes import memory

        config = memory._config_json(model, read_hub=False)
        shape = memory._extract_shape(config)
    except Exception:  # noqa: BLE001 - an unreadable or uncached config is simply unknown
        return None
    return None if shape is None else shape.num_experts > 0


def compat_context_for(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
    hardware: Any = None,
) -> CompatContext:
    """The context every check reads, from ``recipe`` and this computer: the recipe's own
    ``pre_flight.allow_high_lr``, the processes it trains on (``processes``, else
    ``WORLD_SIZE``), FSDP, whether a Docker daemon runs (only for ``openenv:docker://``),
    whether the model has experts (from its cached ``config.json``) and, for learning from
    hints, the columns of the dataset's first row."""
    pre_flight = getattr(recipe, "pre_flight", None)
    allow_high_lr = bool(pre_flight is not None and getattr(pre_flight, "allow_high_lr", False))
    num_processes = int(processes if processes is not None else os.environ.get("WORLD_SIZE", "1"))
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    fsdp_enabled = bool(
        os.environ.get("ACCELERATE_USE_FSDP")
        or os.environ.get("FSDP_SHARDING_STRATEGY")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
    )
    transform = getattr(recipe, "transform", None)
    kind = str(getattr(transform, "kind", "") or "").strip().lower()
    env_spec = str(getattr(transform, "environment", None) or "")
    docker_available = _docker_running() if _is_openenv_docker(env_spec) else None

    dataset_columns: tuple[str, ...] | None = None
    dataset = getattr(transform, "dataset", None)
    skald_enabled = bool(getattr(transform, "skald_enabled", False))
    if _is_sdft_only(recipe, transform) and not skald_enabled and dataset is not None:
        from actuator.recipes.pipeline import FlowError, _first_row, local_dataset_path

        try:
            local_path = local_dataset_path(dataset)
        except FlowError:
            local_path = None
        if local_path is not None and local_path.is_file():
            row = _first_row(local_path, transform.kind)
            if isinstance(row, Mapping):
                dataset_columns = tuple(str(k) for k in row.keys())

    resolved_hw = hardware
    if resolved_hw is None and kind == "mopd":
        resolved_hw = detect()

    return CompatContext(
        docker_available=docker_available,
        is_moe=_cached_is_moe(getattr(recipe, "model", None)),
        dataset_columns=dataset_columns,
        allow_high_lr=allow_high_lr,
        fsdp_enabled=fsdp_enabled,
        num_processes=num_processes,
        hardware=resolved_hw,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            out = float(text)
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
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None
    return None


def _decimal(value: float) -> str:
    """A learning rate as a person types it: ``0.00001``, never ``1e-05``."""
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    return text or "0"


def _is_loopback_host(host: str | None) -> bool:
    if not host or not isinstance(host, str):
        return False
    text = host.strip().lower()
    if not text:
        return False
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _resolved_training_values(recipe: Any) -> dict[str, Any]:
    """Effective training values from an ``ApplianceRecipe`` or a duck-typed object."""
    transform = _attr(recipe, "transform")
    kind = str(_attr(transform, "kind", "sft") or "sft").strip().lower()
    raw_training = _attr(recipe, "training")
    lora = _attr(recipe, "lora")
    on_policy = bool(_attr(raw_training, "distill_on_policy", False))

    defaults: dict[str, Any] = {}
    base_kind = "self_distill" if kind in _SDFT_ONLY_KINDS else kind
    for key, (val, _why) in training_defaults(
        base_kind,
        lora=lora is not None,
        on_policy=on_policy or kind in _SELF_DISTILL_KINDS or kind == "mopd",
    ).items():
        if key.startswith("training."):
            defaults[key.removeprefix("training.")] = val

    resolved_obj: Any = None
    if isinstance(recipe, ApplianceRecipe) or hasattr(recipe, "trainer_settings"):
        try:
            resolved_obj = recipe.trainer_settings
        except Exception:  # noqa: BLE001 - a duck-typed recipe may not resolve
            resolved_obj = None

    values = dict(defaults)
    if resolved_obj is not None:
        if isinstance(resolved_obj, Mapping):
            values.update({k: v for k, v in resolved_obj.items() if v is not None})
        else:
            fields = getattr(type(resolved_obj), "model_fields", None)
            names = list(fields) if fields is not None else list(vars(resolved_obj))
            for k in names:
                v = getattr(resolved_obj, k, None)
                if v is not None:
                    values[k] = v

    if raw_training is not None:
        if isinstance(raw_training, Mapping):
            values.update({k: v for k, v in raw_training.items() if v is not None})
        else:
            declared = getattr(raw_training, "model_fields_set", None)
            if declared:
                names = list(declared)
            else:
                fields = getattr(type(raw_training), "model_fields", None)
                names = list(fields) if fields is not None else list(vars(raw_training))
            for k in names:
                if k.startswith("_"):
                    continue
                v = getattr(raw_training, k, None)
                if v is not None:
                    values[k] = v
    return values


def _is_sdft_only(recipe: Any, transform: Any) -> bool:
    kind = str(_attr(transform, "kind", "") or "").strip().lower()
    if kind in _SDFT_ONLY_KINDS:
        return True
    goal = str(_attr(transform, "goal", "") or _attr(recipe, "goal", "") or "").strip().lower()
    return goal in _SDFT_ONLY_KINDS


def _is_self_distill(recipe: Any, transform: Any) -> bool:
    kind = str(_attr(transform, "kind", "") or "").strip().lower()
    if kind in _SELF_DISTILL_KINDS:
        return True
    goal = str(_attr(transform, "goal", "") or _attr(recipe, "goal", "") or "").strip().lower()
    return goal in _SELF_DISTILL_KINDS


def _has_eager_preserve_kl(recipe: Any) -> bool:
    control = _attr(recipe, "control")
    if control is None or _attr(control, "enabled", True) is False:
        return False
    preserve = _attr(control, "preserve")
    if preserve is None:
        preserve = _attr(control, "preserve_kl")
    if preserve is None or _attr(preserve, "fused") is True:
        return False
    kl_coef = _as_float(_attr(preserve, "kl_coef"))
    if kl_coef is None:
        kl_coef = _as_float(_attr(preserve, "beta"))
    return (kl_coef is not None and kl_coef > 0.0) or bool(_attr(preserve, "safety_anchor", False))


def _is_openenv(environment: str | None) -> bool:
    return bool(environment) and str(environment).strip().lower().startswith(OPENENV)


def _is_openenv_docker(environment: str | None) -> bool:
    if not _is_openenv(environment):
        return False
    target = str(environment).strip()[len(OPENENV) :].strip().lower()
    return target.startswith("docker://")


def _is_remote_openenv(environment: str | None) -> bool:
    return _is_openenv(environment) and not _is_openenv_docker(environment)


def _is_verifiers_env(environment: str | None) -> bool:
    return bool(environment) and str(environment).strip().lower().startswith(VERIFIERS)


def _plays_episodes(environment: str) -> bool:
    """Whether ``environment`` scores more than one answer to a prompt: an OpenEnv server or a
    ``verifiers`` environment (episodes on their own runtime), or a built-in ``env:`` one that
    plays several turns (its class's ``multi_turn``, read without building it)."""
    text = environment.strip().lower()
    if text.startswith((OPENENV, VERIFIERS)):
        return True
    if text.startswith("env:"):
        from actuator.probes.envs import _REGISTRY

        factory = _REGISTRY.get(text.removeprefix("env:").strip())
        return bool(getattr(factory, "multi_turn", False))
    return False


def _pre_flight_check_env(recipe: Any) -> bool:
    return bool(_attr(_attr(recipe, "pre_flight"), "check_env", False))


def _filter_band(recipe: Any) -> Any:
    return _attr(_attr(recipe, "pre_flight"), "filter_pass_rate")


def _external_agent_proxy_spec(recipe: Any, transform: Any, trainer_args: Mapping[str, Any]) -> Any:
    """The agent program a recipe trains (``transform.external_agent``), whose calls go through
    the exact-token proxy; ``None`` when it trains none."""
    return _attr(transform, "external_agent")


def _reward_entries(spec: Any) -> list[str]:
    if not isinstance(spec, str):
        return []
    return [part.split("=", 1)[0].strip() for part in spec.split(",") if part.strip()]


def _is_judge_spec(spec: Any) -> bool:
    if isinstance(spec, Mapping):
        return True  # an inline rubric
    return isinstance(spec, str) and spec.strip().lower().startswith(_JUDGE_PREFIXES)


def _is_deterministic_reward_spec(spec: Any) -> bool:
    return any(
        not entry.lower().startswith(_NON_DETERMINISTIC_REWARD_PREFIXES)
        for entry in _reward_entries(spec)
    )


def veto_requested(transform: Any, trainer_args: Mapping[str, Any] | None = None) -> bool:
    """Whether a judge may only take points away in this recipe, the one rule the checks and
    the GRPO builder (``methods._apply_reward_combinator``) share: ``transform.rubric_mode``
    where set; else the combinator's own ``rubric_mode``; else a ``gate`` combinator (its judge
    gates the checker by default) or one naming a ``veto_rubric``."""
    explicit = _attr(transform, "rubric_mode") or (trainer_args or {}).get("rubric_mode")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower() == "veto"
    combinator = _attr(transform, "reward_combinator")
    if isinstance(combinator, Mapping) and combinator:
        comb_mode = combinator.get("rubric_mode")
        if isinstance(comb_mode, str) and comb_mode.strip():
            return comb_mode.strip().lower() == "veto"
        if str(combinator.get("mode") or "gate").strip().lower() == "gate":
            return True
        return bool(combinator.get("veto_rubric"))
    return False


def _combinator_mode(transform: Any) -> str | None:
    combinator = _attr(transform, "reward_combinator")
    if not isinstance(combinator, Mapping) or not combinator:
        return None
    return str(combinator.get("mode") or "gate").strip().lower()


def _combinator_has_judge(transform: Any) -> bool:
    """Whether a ``sequential`` or ``weighted_sum`` combinator scores with a judge: a stage or
    entry naming a ``judge:``/``rubric:`` spec or an inline rubric, or one that falls back to
    ``transform.reward`` while that reward holds a judge."""
    combinator = _attr(transform, "reward_combinator")
    if not isinstance(combinator, Mapping):
        return False
    reward_has_judge = any(_is_judge_spec(entry) for entry in _reward_entries(_attr(transform, "reward")))
    entries = combinator.get("stages") or combinator.get("rewards") or ()
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        return reward_has_judge
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("rubric") is not None:
            return True
        spec = entry.get("reward")
        if spec is None:
            if reward_has_judge:
                return True
            continue
        if _is_judge_spec(spec):
            return True
    return False


def _has_deterministic_verifier(transform: Any) -> bool:
    environment = _attr(transform, "environment")
    if isinstance(environment, str) and environment.strip():
        return True
    if _is_deterministic_reward_spec(_attr(transform, "reward")):
        return True
    combinator = _attr(transform, "reward_combinator")
    return combinator is not None and _is_deterministic_reward_spec(_attr(combinator, "primary"))


def _discover_filter_metadata(
    recipe: Any,
) -> tuple[Mapping[str, Any] | None, Path | None, str | None]:
    """``(metadata, source_path, parse_error)`` of the record ``actuator data filter`` (or a
    run's own example choice) wrote beside the dataset (``<dataset>.filter.json``)."""
    dataset = _attr(_attr(recipe, "transform"), "dataset")
    if not isinstance(dataset, str) or not dataset.strip():
        return None, None, None
    raw = dataset.strip()
    candidates = [Path(f"{raw}.filter.json")]
    ds_path = Path(raw)
    if ds_path.suffix:
        alt = ds_path.with_suffix(".filter.json")
        if alt != candidates[0]:
            candidates.append(alt)
    for candidate in candidates:
        try:
            if candidate.is_file():
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
                if not isinstance(parsed, Mapping):
                    return None, candidate, "it does not hold a JSON object"
                return parsed, candidate, None
        except (OSError, json.JSONDecodeError) as exc:
            return None, candidate, str(exc)
    return None, None, None


def _export_format(recipe: Any) -> str | None:
    fmt = _attr(_attr(recipe, "export"), "format")
    if isinstance(fmt, str) and fmt.strip():
        return fmt.strip().lower()
    mode = _attr(recipe, "export_mode")
    if isinstance(mode, str) and mode.strip():
        return mode.strip().lower()
    return None


# ---------------------------------------------------------------------------
# Public network & stage helpers
# ---------------------------------------------------------------------------


def check_mcp_network_policy(
    host: str,
    *,
    allow_remote: bool,
    has_bearer_key: bool,
) -> CompatFinding | None:
    """Fail-closed network guard for the embedded ``/mcp`` endpoint: a loopback bind
    (``127.0.0.1``, ``::1``, ``localhost``) is allowed; any other needs both
    ``allow_remote=True`` and a bearer key."""
    if _is_loopback_host(host):
        return None
    missing: list[str] = []
    if not allow_remote:
        missing.append("--allow-remote")
    if not has_bearer_key:
        missing.append("a bearer token")
    if not missing:
        return None
    missing_text = " and ".join(missing)
    host_label = host.strip() if isinstance(host, str) and host.strip() else "<unset>"
    return CompatFinding(
        rule_id="mcp_non_loopback_refused",
        block_a="mcp_server",
        block_b=f"host:{host_label}",
        state="incompatible",
        message=(
            f"Refusing to expose the AI-assistant connection (/mcp) on {host_label!r} without "
            f"{missing_text}: it listens only on this computer unless both are given."
        ),
        remedy="Bind to 127.0.0.1, or pass --allow-remote together with a bearer key.",
        blocks_run=True,
        plain=(
            "The connection for AI assistants listens only on this computer unless remote "
            "access and a key are both set."
        ),
    )


def resolve_stage_order(recipe: Any, *, context: CompatContext | None = None) -> tuple[str, ...]:
    """The active canonical pipeline stages for ``recipe``, in execution order."""
    transform = _attr(recipe, "transform")
    kind = str(_attr(transform, "kind", "sft") or "sft").strip().lower()
    training = _resolved_training_values(recipe)
    trainer_args = _attr(recipe, "trainer_args") or {}
    eval_section = _attr(recipe, "eval")
    export_section = _attr(recipe, "export")
    lora = _attr(recipe, "lora")
    export_fmt = _export_format(recipe)
    filter_meta, _filter_path, _filter_err = _discover_filter_metadata(recipe)

    active: list[str] = []
    if _pre_flight_check_env(recipe) or _filter_band(recipe) is not None or filter_meta is not None:
        active.append("pre_flight")
    if (
        _attr(transform, "environment")
        or _attr(transform, "tools")
        or _external_agent_proxy_spec(recipe, transform, trainer_args) is not None
        or (kind == "grpo" and bool(training.get("use_vllm")))
    ):
        active.append("env_rollout")
    if kind not in ("abliterate", "steer"):
        active.append("core_train")
    if kind in ("abliterate", "steer") or _attr(transform, "surgery") is not None:
        active.append("surgery")
    if lora is not None and (
        _attr(recipe, "export_mode") == "merged"
        or _attr(transform, "merge_back") is not None
        or export_fmt in ("merged", *_QUANT_EXPORT_FORMATS)
    ):
        active.append("merge_adapter")
    if (
        _attr(recipe, "pre_ptq") is not None
        or _attr(export_section, "rotate") is not None
        or _attr(export_section, "prune_experts") is not None
    ):
        active.append("pre_ptq")
    if (
        export_fmt in _QUANT_EXPORT_FORMATS
        or _attr(export_section, "gguf")
        or _attr(export_section, "target_vram") is not None
        or _attr(export_section, "quant") is not None
        or _attr(export_section, "draft_head") is not None
    ):
        active.append("export_quant")
    eval_mode = str(_attr(recipe, "eval_mode", "fast") or "fast").strip().lower()
    if (
        eval_mode != "none"
        or _attr(recipe, "canary", False)
        or _attr(recipe, "judge")
        or _attr(recipe, "integrity_audit", False)
        or _attr(eval_section, "integrity_audit", False)
    ):
        active.append("verify_audit")
    return tuple(stage for stage in STAGE_ORDER if stage in active)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------


def check_recipe_compatibility(
    recipe: Any,
    *,
    context: CompatContext | None = None,
) -> CompatReport:
    """Every compatibility, safety-guard and stage-ordering check, before anything loads.

    Without ``context`` it is :func:`compat_context_for`'s (a duck-typed recipe gets an empty
    one); the recipe's own ``pre_flight.allow_high_lr`` is always honoured, so no caller can
    disagree with the run about the override."""
    if context is not None:
        ctx = context
    elif isinstance(recipe, ApplianceRecipe):
        ctx = compat_context_for(recipe)
    else:
        ctx = CompatContext()
    findings: list[CompatFinding] = []

    transform = _attr(recipe, "transform")
    kind = str(_attr(transform, "kind", "sft") or "sft").strip().lower()
    raw_training = _attr(recipe, "training")
    training = _resolved_training_values(recipe)
    trainer_args: Mapping[str, Any] = _attr(recipe, "trainer_args") or {}
    engine_args: Mapping[str, Any] = _attr(recipe, "engine_args") or {}
    lora = _attr(recipe, "lora")
    quantization = _attr(recipe, "quantization")

    engine = training.get("engine")
    environment = _attr(transform, "environment")
    env_str = str(environment).strip() if isinstance(environment, str) else None
    use_vllm = bool(training.get("use_vllm", False))
    vllm_mode = training.get("vllm_mode")
    lora_merge_aware = _attr(raw_training, "lora_merge_aware") or training.get("lora_merge_aware")
    allow_high_lr = bool(
        ctx.allow_high_lr or _attr(_attr(recipe, "pre_flight"), "allow_high_lr", False)
    )
    is_self_distill = _is_self_distill(recipe, transform)

    # Rule 1: a consumer of the model's full output scores (off-policy distillation, the eager
    # KL anchor) computes its loss without TRL's fused output layer (distill.py, preserve.py).
    off_policy_distill = (
        kind == "distill" and not is_self_distill and not bool(training.get("distill_on_policy"))
    )
    eager_preserve = _has_eager_preserve_kl(recipe)
    if engine in (None, "actuator", "trl") and (off_policy_distill or eager_preserve):
        consumers = [
            name
            for name, on in (("distillation", off_policy_distill), ("the KL anchor", eager_preserve))
            if on
        ]
        who = " and ".join(consumers)
        who = who[:1].upper() + who[1:]
        findings.append(
            CompatFinding(
                rule_id="trl_fused_lm_head_logits_consumer",
                block_a="trl_fused_lm_head",
                block_b="+".join(
                    tag
                    for tag, on in (
                        ("distill_off_policy", off_policy_distill),
                        ("control_preserve_kl", eager_preserve),
                    )
                    if on
                ),
                state="ordered",
                message=(
                    f"{who} {'need' if len(consumers) > 1 else 'needs'} the full token logits that "
                    "TRL's fused output layer does not build; Actuator computes them from the same "
                    "forward pass, so the KL loss is never skipped silently."
                ),
                auto_action="keep_full_logits",
                plain="Actuator keeps the model's full output scores, which this method needs.",
            )
        )

    # Rule 2: on the actuator engine, SFT and DPO loss is Actuator's fused loss.
    fused_loss_opt = engine_args.get("fused_loss")
    if (
        kind in ("sft", "dpo")
        and not bool(training.get("use_liger_kernel", False))
        and (
            (engine == "actuator" and fused_loss_opt is not False)
            or (engine is None and fused_loss_opt is True)
        )
    ):
        findings.append(
            CompatFinding(
                rule_id="trl_fused_lm_head_fastpath_ownership",
                block_a="trl_fused_lm_head",
                block_b="fastpath_fused_loss",
                state="ordered",
                message=(
                    f"On the actuator engine Actuator's fused loss computes the {kind.upper()} "
                    "loss (engine_args.fused_loss: false hands it to TRL)."
                ),
                auto_action="use_fastpath_fused_loss",
                plain="Actuator's own fused loss computes this method's loss.",
            )
        )

    # Rule 4: openenv:docker://... where no Docker daemon answers.
    if _is_openenv_docker(env_str) and ctx.docker_available is False:
        findings.append(
            CompatFinding(
                rule_id="openenv_docker_unavailable",
                block_a="openenv:docker",
                block_b="docker_daemon",
                state="incompatible",
                message=(
                    f"transform.environment {env_str} starts a local Docker container, and no "
                    "Docker daemon answers here (docker info failed)."
                ),
                remedy=(
                    "Start Docker, or point transform.environment at the environment's remote "
                    "server (openenv:https://<space>.hf.space or openenv:ws://host:port)."
                ),
                blocks_run=True,
                plain=(
                    "This environment runs in Docker, and Docker is not running on this "
                    "computer. Start Docker, or use the environment's online address instead."
                ),
            )
        )

    # Rule 7: lora_merge_aware: bf16 turns off fused LoRA on adapted layers (fastpath/lora.py).
    if (
        lora_merge_aware == "bf16"
        and lora is not None
        and engine in (None, "actuator")
        and engine_args.get("fused_lora", True) is not False
    ):
        findings.append(
            CompatFinding(
                rule_id="lora_merge_aware_disables_fused_lora",
                block_a="lora_merge_aware:bf16",
                block_b="fastpath:fused_lora",
                state="ordered",
                message=(
                    "training.lora_merge_aware: bf16 turns off fused LoRA on the adapted layers "
                    "(it would skip the merged weights' 16-bit rounding): training runs a little "
                    "slower and uses a little more memory."
                ),
                auto_action="disable_fused_lora",
                plain=(
                    "So training matches the merged model exactly, Actuator turns off one "
                    "speed-up: training runs a little slower and uses a little more memory."
                ),
                changes_run=True,
            )
        )

    # Rule 8: lora_merge_aware: bf16 + the LoRA sent to vLLM unmerged (training.vllm_sync:
    # adapter, the agentic-RL lane's field): the answer server would not run the model trained.
    if lora_merge_aware == "bf16" and (
        _attr(raw_training, "vllm_sync", None) == "adapter" or training.get("vllm_sync") == "adapter"
    ):
        findings.append(
            CompatFinding(
                rule_id="lora_merge_aware_http_lora_sync_incompatible",
                block_a="lora_merge_aware:bf16",
                block_b="vllm_sync:adapter",
                state="incompatible",
                message=(
                    "training.lora_merge_aware: bf16 trains the model to match its merged 16-bit "
                    "copy, and training.vllm_sync: adapter has the answer server run the base model "
                    "and the LoRA unmerged, so its answers would not come from the model trained."
                ),
                remedy=(
                    "Pick one: keep training.lora_merge_aware: bf16 and remove training.vllm_sync "
                    "(the merged weights are sent), or remove lora_merge_aware to keep "
                    "training.vllm_sync: adapter."
                ),
                blocks_run=True,
                plain=(
                    "This recipe trains for the merged model but sends the answer server the "
                    "adapter on its own. In the recipe, remove training.vllm_sync or remove "
                    "training.lora_merge_aware."
                ),
            )
        )

    # Rule 9: prefix-cache salting on vllm_mode: async (async_grpo.apply_cache_salt).
    cache_salt = _attr(raw_training, "cache_salt")
    if cache_salt is None:
        cache_salt = training.get("cache_salt")
    if cache_salt is None:
        cache_salt = trainer_args.get("cache_salt")
    if vllm_mode == "async" and use_vllm and cache_salt is not False:
        findings.append(
            CompatFinding(
                rule_id="cache_salt_async_auto_enabled",
                block_a="cache_salt",
                block_b="vllm_mode:async",
                state="ordered",
                message=(
                    "Under training.vllm_mode: async the answer server's prefix cache is salted "
                    "by policy version, so it never reuses text cached before an update."
                ),
                auto_action="enable_cache_salt",
                plain="The answer server never reuses text it cached before the model changed.",
            )
        )
    elif cache_salt is True or (isinstance(cache_salt, str) and cache_salt.strip()):
        mode_label = f"vllm_mode:{vllm_mode}" if use_vllm and vllm_mode else "use_vllm:false"
        findings.append(
            CompatFinding(
                rule_id="cache_salt_non_async_noop",
                block_a="cache_salt",
                block_b=mode_label,
                state="ordered",
                message=f"cache_salt does nothing under {mode_label}; it applies to vllm_mode: async.",
                auto_action="noop_cache_salt",
                plain="Cache salting applies only to the separate answer server; it does nothing here.",
            )
        )

    # Rule 10: moe_router: freeze on a dense model is a no-op.
    moe_router = _attr(raw_training, "moe_router") or training.get("moe_router")
    if ctx.is_moe is False and (moe_router == "freeze" or (kind == "grpo" and moe_router is None)):
        findings.append(
            CompatFinding(
                rule_id="moe_router_freeze_dense_noop",
                block_a="moe_router:freeze",
                block_b="model:dense",
                state="ordered",
                message="The model has no experts, so the expert-router freeze does nothing.",
                auto_action="noop_moe_router_freeze",
                plain="This model has no experts, so keeping the expert router fixed does nothing.",
            )
        )

    # Rule 11: tiny Adam epsilon under an 8-bit/4-bit optimizer the recipe names.
    raw_eps = trainer_args.get("adam_epsilon")
    if raw_eps is None:
        raw_eps = _attr(raw_training, "adam_epsilon")
    if raw_eps is None:
        raw_eps = training.get("adam_epsilon")
    adam_eps = _as_float(raw_eps)
    raw_optim = _attr(raw_training, "optim") or training.get("optim") or trainer_args.get("optim")
    # Unset, the run passes TRL's own 32-bit default (appliance._STOCK), on every engine.
    optim_text = raw_optim.strip() if isinstance(raw_optim, str) else ""
    if (
        any(tok in optim_text.lower() for tok in _LOWBIT_OPTIM_TOKENS)
        and adam_eps is not None
        and adam_eps < _ADAM_LOWBIT_EPS_FLOOR
    ):
        if allow_high_lr:
            findings.append(
                CompatFinding(
                    rule_id="adam_lowbit_tiny_epsilon",
                    block_a="adam_epsilon",
                    block_b=f"optim:{optim_text}",
                    state="degraded",
                    message=(
                        f"Optimizer safety check off (pre_flight.allow_high_lr): adam_epsilon "
                        f"{adam_eps:.0e} with the {optim_text} optimizer can make the first "
                        "updates unstable."
                    ),
                    auto_action="override_allow_high_lr",
                    plain=(
                        "Running with the optimizer safety check off: the first updates may be "
                        "unstable."
                    ),
                )
            )
        else:
            findings.append(
                CompatFinding(
                    rule_id="adam_lowbit_tiny_epsilon",
                    block_a="adam_epsilon",
                    block_b=f"optim:{optim_text}",
                    state="incompatible",
                    message=(
                        f"trainer_args.adam_epsilon {adam_eps:.0e} is below 1e-10 with the "
                        f"{optim_text} optimizer, whose 8-bit/4-bit state underflows at the start "
                        "of LoRA training and can blow up the first updates."
                    ),
                    remedy=(
                        "Use adam_epsilon 1e-8 or a 32-bit optimizer (training.optim: "
                        f"adamw_torch), or {_OVERRIDE_HOW}."
                    ),
                    blocks_run=True,
                    plain=(
                        "The optimizer's epsilon is too small for an 8-bit optimizer: its first "
                        "updates can blow up. Use the 32-bit optimizer, or run anyway without "
                        "this safety check."
                    ),
                    remedies=(
                        {"set": {"optim": "adamw_torch"}, "label": "Use the 32-bit optimizer"},
                        _RUN_ANYWAY,
                    ),
                )
            )

    # Rule 12: consumer 4-bit GRPO effective learning-rate guard (it blocks the run).
    if kind == "grpo" and quantization == "nf4":
        lr = _as_float(training.get("learning_rate"))
        explicit_rollouts = _as_int(trainer_args.get("rollouts_per_step"))
        if explicit_rollouts is not None and explicit_rollouts > 0:
            rollouts_per_step = explicit_rollouts
        else:
            per_device = _as_int(training.get("per_device_train_batch_size")) or 4
            grad_accum = _as_int(training.get("gradient_accumulation_steps")) or 2
            rollouts_per_step = per_device * grad_accum * max(1, ctx.num_processes)
        if lr is not None and rollouts_per_step <= _QLORA_GRPO_MAX_ROLLOUTS:
            lora_r = _as_float(_attr(lora, "r")) if lora is not None else None
            lora_alpha = _as_float(_attr(lora, "alpha")) if lora is not None else None
            scale = (
                lora_alpha / lora_r
                if lora_r is not None and lora_r > 0 and lora_alpha is not None
                else 1.0
            )
            effective_lr = lr * scale
            if effective_lr >= _QLORA_GRPO_EFFECTIVE_LR_CEILING - 1e-12:
                safe = _SAFE_QLORA_GRPO_LR
                if safe * scale >= _QLORA_GRPO_EFFECTIVE_LR_CEILING:
                    safe = float(f"{_QLORA_GRPO_EFFECTIVE_LR_CEILING / scale / 2:.0e}")
                said = _decimal(safe)
                described = (
                    f"4-bit (NF4) GRPO with {rollouts_per_step} answers per step and an effective "
                    f"learning rate of {effective_lr:.1e} (training.learning_rate {lr:g} x lora "
                    f"alpha/r {scale:g})"
                )
                if allow_high_lr:
                    findings.append(
                        CompatFinding(
                            rule_id="qlora_grpo_high_effective_lr",
                            block_a="grpo:nf4",
                            block_b=f"effective_lr:{effective_lr:.2e}",
                            state="degraded",
                            message=(
                                f"Learning-rate safety check off (pre_flight.allow_high_lr): "
                                f"{described} tends to collapse within a few steps."
                            ),
                            auto_action="override_allow_high_lr",
                            plain="Running with the learning-rate safety check off.",
                        )
                    )
                else:
                    findings.append(
                        CompatFinding(
                            rule_id="qlora_grpo_high_effective_lr",
                            block_a="grpo:nf4",
                            block_b=f"effective_lr:{effective_lr:.2e}",
                            state="incompatible",
                            message=(
                                f"{described} is at or above 5e-5, where 4-bit reinforcement "
                                "learning collapsed within a few steps in our tests."
                            ),
                            remedy=f"Use training.learning_rate {said}, or {_OVERRIDE_HOW}.",
                            blocks_run=True,
                            plain=(
                                "This learning rate is too high for reinforcement learning on a "
                                "4-bit model with this few answers per step: training tends to "
                                f"collapse within a few steps. Use {said}, or run anyway without "
                                "this safety check."
                            ),
                            remedies=(
                                {"set": {"learning_rate": safe}, "label": f"Use {said}"},
                                _RUN_ANYWAY,
                            ),
                        )
                    )

    # Rule 13: pre_flight.check_env on a remote openenv: server or a vf: environment.
    check_env_enabled = _pre_flight_check_env(recipe)
    if check_env_enabled and (_is_remote_openenv(env_str) or _is_verifiers_env(env_str)):
        findings.append(
            CompatFinding(
                rule_id="check_env_remote_scope",
                block_a="pre_flight:check_env",
                block_b="openenv:remote" if _is_remote_openenv(env_str) else "vf",
                state="degraded",
                message=(
                    f"pre_flight.check_env on {env_str} checks its scoring only: the cheating "
                    "probes need the environment's own files, so they are reported as not run."
                ),
                auto_action="mark_local_checks_not_applicable",
                plain=(
                    "This environment's files are out of reach, so its check tests the scoring "
                    "only and says the rest was not checked."
                ),
            )
        )

    # Rule 14: pre_flight.check_env runs before training loads anything.
    if check_env_enabled:
        findings.append(
            CompatFinding(
                rule_id="pre_flight_before_training",
                block_a="pre_flight:check_env",
                block_b="core_train",
                state="ordered",
                message=(
                    "pre_flight.check_env runs before the model loads; a failed check stops the "
                    "run before anything is downloaded or trained."
                ),
                stage_order=(
                    ("pre_flight", "env_rollout", "core_train")
                    if env_str
                    else ("pre_flight", "core_train")
                ),
                auto_action="run_pre_flight_before_weight_load",
                plain="The environment is checked before anything is downloaded or trained.",
            )
        )

    # Rule 15: a judge that may only take points away, with nothing that gives points.
    veto = veto_requested(transform, trainer_args)
    if veto and not _has_deterministic_verifier(transform):
        findings.append(
            CompatFinding(
                rule_id="veto_rubric_requires_deterministic_verifier",
                block_a="rubric_mode:veto",
                block_b="deterministic_verifier",
                state="incompatible",
                message=(
                    "transform.rubric_mode: veto lets the judge only take points away, and "
                    "nothing here gives points (no transform.environment and no transform.reward "
                    "that is not a judge), so every answer would score 0."
                ),
                remedy=(
                    "Add a checker that scores answers (transform.environment, or a "
                    "transform.reward such as env:math-verify or file.py:function), or set "
                    "transform.rubric_mode: score."
                ),
                blocks_run=True,
                plain=(
                    "The judge here can only take points away, and nothing gives points, so "
                    "every answer would score zero. Add a checker that scores answers, or let "
                    "the judge give points."
                ),
                remedies=(
                    {"choose": "reward"},
                    {"set": {"rubric_mode": "score"}, "label": "Let the judge give points"},
                ),
            )
        )

    # Rule 15b: under veto, no combinator may let a judge's own score count.
    comb_mode = _combinator_mode(transform)
    if veto and comb_mode in ("sequential", "weighted_sum") and _combinator_has_judge(transform):
        findings.append(
            CompatFinding(
                rule_id="veto_rubric_combinator_adds_reward",
                block_a="rubric_mode:veto",
                block_b=f"reward_combinator:{comb_mode}",
                state="incompatible",
                message=(
                    f"transform.reward_combinator mode: {comb_mode} lets a judge's own score "
                    "count toward the reward, and transform.rubric_mode: veto allows a judge only "
                    "to take points away."
                ),
                remedy=(
                    "Use reward_combinator mode: gate with veto_rubric, or set "
                    "transform.rubric_mode: score."
                ),
                blocks_run=True,
                plain=(
                    "This way of combining scores lets the judge add points, and the judge here "
                    "may only take points away. Gate the judge behind the checker, or let the "
                    "judge give points."
                ),
                remedies=({"set": {"rubric_mode": "score"}, "label": "Let the judge give points"},),
            )
        )

    # Rule 16: the record of how a filtered dataset was chosen, against this recipe.
    filter_meta, filter_path, filter_err = _discover_filter_metadata(recipe)
    if filter_err is not None:
        findings.append(
            CompatFinding(
                rule_id="filter_metadata_unreadable",
                block_a="pre_flight:filter_metadata",
                block_b="core_train",
                state="degraded",
                message=(
                    f"The record of how these examples were chosen ({filter_path}) cannot be "
                    f"read ({filter_err}), so it is not known whether they suit this model."
                ),
                remedy="Choose them again with actuator data filter.",
                stage_order=("pre_flight", "core_train"),
                plain=(
                    "The record of how these examples were chosen cannot be read, so Actuator "
                    "cannot tell whether they suit this model."
                ),
            )
        )
    elif filter_meta is not None:
        mismatches: list[str] = []
        meta_model = filter_meta.get("model_id") or filter_meta.get("model")
        recipe_model = _attr(recipe, "model")
        if (
            isinstance(meta_model, str)
            and meta_model.strip()
            and isinstance(recipe_model, str)
            and recipe_model.strip()
            and meta_model.strip() != recipe_model.strip()
        ):
            mismatches.append(f"chosen with {meta_model.strip()}, trained on {recipe_model.strip()}")
        meta_max_len = _as_int(
            filter_meta.get("max_length")
            if "max_length" in filter_meta
            else filter_meta.get("max_new_tokens")
        )
        recipe_max_len = _as_int(training.get("max_length"))
        if meta_max_len is not None and recipe_max_len is not None and meta_max_len != recipe_max_len:
            mismatches.append(f"answers up to {meta_max_len} tokens, training allows {recipe_max_len}")
        meta_thinking = filter_meta.get("enable_thinking")
        recipe_thinking = training.get("enable_thinking")
        if (
            isinstance(meta_thinking, bool)
            and isinstance(recipe_thinking, bool)
            and meta_thinking != recipe_thinking
        ):
            mismatches.append(
                f"thinking {'on' if meta_thinking else 'off'} when chosen, "
                f"{'on' if recipe_thinking else 'off'} in training"
            )
        if mismatches:
            findings.append(
                CompatFinding(
                    rule_id="filter_metadata_mismatch",
                    block_a="pre_flight:filter_metadata",
                    block_b="core_train",
                    state="degraded",
                    message=(
                        f"These examples were chosen by pass rate under other settings "
                        f"({'; '.join(mismatches)}; {filter_path}), so some may be always or "
                        "never solved here and teach nothing."
                    ),
                    remedy=(
                        "Choose them again with actuator data filter and this recipe's model, "
                        "training.max_length and training.enable_thinking."
                    ),
                    stage_order=("pre_flight", "core_train"),
                    plain=(
                        "These examples were chosen for a different model or settings, so some "
                        "may be too easy or too hard for this one. Choose them again with this "
                        "model."
                    ),
                )
            )
        else:
            findings.append(
                CompatFinding(
                    rule_id="filter_metadata_aligned",
                    block_a="pre_flight:filter_metadata",
                    block_b="core_train",
                    state="ordered",
                    message="These examples were chosen with this model and these settings.",
                    stage_order=("pre_flight", "core_train"),
                    plain="These examples were chosen with this model and these settings.",
                )
            )

    # Rule 16b: choosing examples before training needs the general engine and prompt rows.
    if _filter_band(recipe) is not None:
        if engine == "mlx":
            findings.append(
                CompatFinding(
                    rule_id="filter_pass_rate_engine_unsupported",
                    block_a="pre_flight:filter_pass_rate",
                    block_b="engine:mlx",
                    state="incompatible",
                    message=(
                        "pre_flight.filter_pass_rate answers each prompt with the model through "
                        "PyTorch, which the Mac engine (training.engine: mlx) does not use."
                    ),
                    remedy=(
                        "Train on the general engine (training.engine: trl), or choose the "
                        "examples first with actuator data filter and remove the key."
                    ),
                    blocks_run=True,
                    plain=(
                        "Choosing examples by how often the model solves them runs on the "
                        "general engine, not the Mac engine. Use the general engine."
                    ),
                    remedies=({"set": {"engine": "trl"}, "label": "Use the general engine"},),
                )
            )
        if isinstance(env_str, str) and env_str.startswith(HARBOR):
            findings.append(
                CompatFinding(
                    rule_id="filter_pass_rate_task_set",
                    block_a="pre_flight:filter_pass_rate",
                    block_b="harbor",
                    state="incompatible",
                    message=(
                        "pre_flight.filter_pass_rate answers prompt rows; a container task set "
                        f"({env_str}) holds tasks played in containers, not prompts."
                    ),
                    remedy="Remove pre_flight.filter_pass_rate for this environment.",
                    blocks_run=True,
                    plain=(
                        "Choosing examples by how often the model solves them works on "
                        "questions, not on tasks played in containers."
                    ),
                )
            )
        elif isinstance(env_str, str) and _plays_episodes(env_str):
            findings.append(
                CompatFinding(
                    rule_id="filter_pass_rate_episodes",
                    block_a="pre_flight:filter_pass_rate",
                    block_b=f"environment:{env_str}",
                    state="incompatible",
                    message=(
                        "pre_flight.filter_pass_rate answers each prompt once and scores that "
                        f"answer, and {env_str} plays its tasks over several turns or on its own "
                        "server, so the pass rate it measured would not be the one training sees."
                    ),
                    remedy="Remove pre_flight.filter_pass_rate for this environment.",
                    blocks_run=True,
                    plain=(
                        "Choosing examples by how often the model solves them answers each "
                        "question once, and this environment plays its tasks over several turns."
                    ),
                )
            )

    # Rule 17: under LoRA the moving-average teacher (the default) averages only the adapter's
    # matrices. Under full fine-tuning the base and ema teachers are a frozen copy TRL loads
    # (adapters.trl.self_distill._copy_options), so neither needs LoRA.
    is_sdft_only = _is_sdft_only(recipe, transform)
    if is_self_distill:
        teacher_model_kind = (
            _attr(transform, "teacher_model_kind")
            or _attr(raw_training, "teacher_model_kind")
            or training.get("teacher_model_kind")
            or trainer_args.get("teacher_model_kind")
            or "ema"  # adapters.trl.self_distill.DEFAULT_TEACHER
        )
        tmk_norm = str(teacher_model_kind).strip().lower()
        lora_args: Mapping[str, Any] = _attr(recipe, "lora_args") or {}
        outside = [k for k in ("modules_to_save", "trainable_token_indices") if lora_args.get(k)]
        if lora_args.get("use_dora") is True:
            outside.append("use_dora")
        if lora_args.get("bias") not in (None, "none"):
            outside.append(f"bias: {lora_args.get('bias')}")
        if tmk_norm == "ema" and lora is not None and outside:
            is_sdpo_kind = kind == "sdpo"
            findings.append(
                CompatFinding(
                    rule_id="sdpo_ema_needs_plain_lora" if is_sdpo_kind else "self_distill_ema_needs_plain_lora",
                    block_a="sdpo:ema" if is_sdpo_kind else "self_distill:ema",
                    block_b="lora_args",
                    state="incompatible",
                    message=(
                        "The moving-average teacher (teacher_model_kind: ema, the default) is kept "
                        "as a second LoRA adapter, and lora_args trains weights outside plain LoRA "
                        f"matrices ({', '.join(outside)}), which it cannot average."
                    ),
                    remedy=(
                        "Set transform.teacher_model_kind: base or live, or drop those lora_args."
                    ),
                    blocks_run=True,
                    plain=(
                        "Self-distillation keeps an average of the model as its teacher, and "
                        "this run also trains weights that average cannot hold. Use the starting "
                        "model or the current model as teacher."
                    ),
                    remedies=(
                        {
                            "set": {"teacher_model_kind": "base"},
                            "label": "Use the starting model as teacher",
                        },
                        {
                            "set": {"teacher_model_kind": "live"},
                            "label": "Use the current model as teacher",
                        },
                    ),
                )
            )

        # Rule 18: self-distillation + an outside teacher, no hint column, several GPUs, or an
        # engine that does not run it.
        external_teacher = _attr(transform, "teacher_model")
        if isinstance(external_teacher, str) and external_teacher.strip():
            findings.append(
                CompatFinding(
                    rule_id="self_distill_external_teacher_conflict",
                    block_a="sdpo" if kind == "sdpo" else "self_distill",
                    block_b="transform.teacher_model",
                    state="incompatible",
                    message=(
                        "Self-distillation uses the model as its own teacher, so it cannot also "
                        "take transform.teacher_model."
                    ),
                    remedy=(
                        "Remove transform.teacher_model, or use transform.kind: distill for an "
                        "outside teacher."
                    ),
                    blocks_run=True,
                    plain=(
                        "Self-distillation uses the model as its own teacher, so it cannot "
                        "also take a separate teacher model. Remove the teacher model."
                    ),
                    remedies=({"set": {"teacher": None}, "label": "Remove the teacher model"},),
                )
            )
        if is_sdft_only and not bool(_attr(transform, "skald_enabled", False)) and ctx.dataset_columns is not None:
            normalized_cols = {str(col).strip().lower() for col in ctx.dataset_columns}
            if not (normalized_cols & (_HINT_COLUMNS | _HINT_FALLBACK_COLUMNS | {"messages"})):
                findings.append(
                    CompatFinding(
                        rule_id="self_distill_missing_hint_column",
                        block_a="self_distill",
                        block_b="dataset_columns",
                        state="incompatible",
                        message=(
                            "Self-distillation needs a hint, reference, demonstration, solution, "
                            "answer or completion column for the teacher's view (or conversations "
                            "whose answer is the hint), and the dataset has none."
                        ),
                        remedy="Add such a column, or map one with --columns COL=hint.",
                        blocks_run=True,
                        plain=(
                            "Learning from hints needs a hint or reference answer in each "
                            "example, and these examples have none. Choose examples that have "
                            "one, or say which column holds it."
                        ),
                        remedies=({"choose": "data"},),
                    )
                )
        if is_sdft_only and (ctx.fsdp_enabled or ctx.num_processes > 1):
            findings.append(
                CompatFinding(
                    rule_id="self_distill_multi_gpu_unsupported",
                    block_a="self_distill",
                    block_b=(
                        "distributed:fsdp2"
                        if ctx.fsdp_enabled
                        else f"distributed:gpus={ctx.num_processes}"
                    ),
                    state="incompatible",
                    message="Self-distillation trains on one GPU for now.",
                    remedy="Train with --gpus 1.",
                    blocks_run=True,
                    plain="Learning from hints trains on one graphics card for now. Train on one.",
                    remedies=({"set": {"gpus": 1}, "label": "Train on one graphics card"},),
                )
            )
        if engine in ("mlx", "unsloth"):
            findings.append(
                CompatFinding(
                    rule_id="self_distill_engine_unsupported",
                    block_a="sdpo" if kind == "sdpo" else "self_distill",
                    block_b=f"engine:{engine}",
                    state="incompatible",
                    message=f"Self-distillation does not run on training.engine: {engine}.",
                    remedy="Use training.engine: actuator or trl.",
                    blocks_run=True,
                    plain=(
                        f"Self-distillation does not run on {_ENGINE_WORDS[engine]}. Use "
                        "Actuator's own engine."
                    ),
                    remedies=({"set": {"engine": "actuator"}, "label": "Use Actuator's engine"},),
                )
            )

    # Rule 19: an external agent (transform.external_agent) trains on the exact tokens and
    # log-probabilities the run's own async vLLM server sampled for it.
    if _external_agent_proxy_spec(recipe, transform, trainer_args) is not None:
        if _attr(transform, "harness") is not None or bool(_attr(transform, "harnesses")):
            findings.append(
                CompatFinding(
                    rule_id="external_agent_harness_conflict",
                    block_a="external_agent",
                    block_b="harness",
                    state="incompatible",
                    message=(
                        "transform.external_agent cannot combine with transform.harness / "
                        "transform.harnesses: external-harness GRPO runs inside Harbor containers "
                        "while transform.external_agent runs an outside agent program over task.md tasks."
                    ),
                    remedy="Choose one: drop transform.harness/harnesses or drop transform.external_agent.",
                    blocks_run=True,
                    plain=(
                        "External-agent training and external-harness training are two separate "
                        "routes and cannot be enabled in the same recipe."
                    ),
                )
            )
        rl_conflicts: list[str] = []
        if engine == "mlx":
            rl_conflicts.append("engine:mlx")
        if quantization in ("nf4", "affine4"):
            rl_conflicts.append(f"quantization:{quantization}")
        if not use_vllm:
            rl_conflicts.append("use_vllm:false")
        elif vllm_mode != "async":
            rl_conflicts.append(f"vllm_mode:{vllm_mode or 'unset'}")
        if rl_conflicts:
            fixes: list[dict[str, Any]] = []
            if not use_vllm or vllm_mode != "async":
                fixes.append(
                    {
                        "set": {"use_vllm": True, "vllm_mode": "async"},
                        "label": "Use a separate answer server",
                    }
                )
            if quantization in ("nf4", "affine4"):
                fixes.append({"set": {"quantization": None}, "label": "Train on full-precision weights"})
            findings.append(
                CompatFinding(
                    rule_id="external_agent_proxy_rl_incompatible",
                    block_a="external_agent",
                    block_b="+".join(rl_conflicts),
                    state="incompatible",
                    message=(
                        "An external agent trains on the exact tokens and log-probabilities the "
                        "run's own async vLLM server sampled for it, with 16-bit weights, which "
                        f"conflicts with {', '.join(rl_conflicts)}."
                    ),
                    remedy=(
                        "Use training.engine: actuator or trl, 16-bit base weights (drop "
                        "quantization), training.use_vllm: true and training.vllm_mode: async."
                    ),
                    blocks_run=True,
                    plain=(
                        "Training on an outside agent's work needs a separate answer server "
                        "running beside training, on a full-precision model."
                    ),
                    remedies=tuple(fixes),
                )
            )

    # Rule 20: scoring each reward separately vs the no-scaling (Dr. GRPO) loss.
    is_per_reward = _is_per_reward_normalization(transform, raw_training, training, trainer_args)
    loss_type = str(trainer_args.get("loss_type") or training.get("loss_type") or "").strip().lower()
    scale_rewards = trainer_args.get("scale_rewards")
    scale_none = scale_rewards is False or (
        isinstance(scale_rewards, str) and scale_rewards.strip().lower() == "none"
    )
    if is_per_reward and (loss_type == "dr_grpo" or scale_none):
        findings.append(
            CompatFinding(
                rule_id="per_reward_norm_dr_grpo_conflict",
                block_a="reward_normalization:per_reward",
                block_b="loss_type:dr_grpo" if loss_type == "dr_grpo" else "scale_rewards:none",
                state="incompatible",
                message=(
                    "reward_normalization: per_reward divides each reward by its spread in the "
                    "group, and loss_type: dr_grpo / scale_rewards: none turns that division off."
                ),
                remedy="Choose one: remove reward_normalization: per_reward, or the dr_grpo loss.",
                blocks_run=True,
                plain=(
                    "Scoring each reward separately and the no-scaling loss work against each "
                    "other. Choose one."
                ),
                remedies=(
                    {"set": {"reward_normalization": "group"}, "label": "Score rewards together"},
                ),
            )
        )
    # Rule 20b: scoring each reward separately is the standard GRPO trainer's
    # (multi_objective_aggregation), and vllm_mode: async / sequential train with Actuator's own.
    if is_per_reward and use_vllm and vllm_mode in ("async", "sequential"):
        findings.append(
            CompatFinding(
                rule_id="per_reward_norm_async_unsupported",
                block_a="reward_normalization:per_reward",
                block_b=f"vllm_mode:{vllm_mode}",
                state="incompatible",
                message=(
                    "Balancing each reward separately is done by the standard GRPO trainer, and "
                    f"training.vllm_mode: {vllm_mode} trains with Actuator's off-policy trainer, "
                    "which adds its rewards together without it."
                ),
                remedy=(
                    "Use training.vllm_mode: colocate or server with reward_normalization: "
                    f"per_reward, or drop reward_normalization to keep vllm_mode: {vllm_mode}."
                ),
                blocks_run=True,
                plain=(
                    "Scoring each reward separately does not work with this off-policy vLLM mode. "
                    "Score the rewards together, or switch to colocated GRPO."
                ),
                remedies=(
                    {"set": {"reward_normalization": "group"}, "label": "Score rewards together"},
                    {"set": {"vllm_mode": "colocate"}, "label": "Answer and train in turn"},
                ),
            )
        )

    # Rule 20c: vllm_mode: sequential is single-GPU stop-and-swap (refuse multi-GPU, same-family judge,
    # multi-turn environments, eval-based best-model selection, adaptive entropy, and GRAFT).
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    seq_use_vllm_20c = _resolve_explicit_use_vllm(
        _attr(raw_training, "use_vllm"),
        trainer_args.get("use_vllm"),
        training.get("use_vllm"),
        vllm_mode=vllm_mode,
    )
    if is_sequential_vllm(vllm_mode, use_vllm=seq_use_vllm_20c):
        seq_gpus = max(1, ctx.num_processes, _as_int(training.get("gpus")) or 1)
        seq_fsdp = bool(
            ctx.fsdp_enabled
            or training.get("fsdp")
            or trainer_args.get("fsdp")
            or trainer_args.get("fsdp_config")
            or training.get("distributed") in ("ddp", "fsdp", "fsdp2")
        )
        if seq_gpus > 1 or seq_fsdp:
            findings.append(
                CompatFinding(
                    rule_id="sequential_vllm_multi_gpu_unsupported",
                    block_a="vllm_mode:sequential",
                    block_b="distributed:multi_gpu",
                    state="incompatible",
                    message=(
                        "training.vllm_mode: sequential is a single-GPU stop-and-swap GRPO mode "
                        "and cannot combine with multi-GPU FSDP2/DDP."
                    ),
                    remedy=(
                        "Run with --gpus 1 for vllm_mode: sequential, or switch to "
                        "training.vllm_mode: async across multiple GPUs."
                    ),
                    blocks_run=True,
                    plain=(
                        "Sequential stop-and-swap vLLM runs on one GPU. Use --gpus 1, or switch "
                        "to async mode for multiple GPUs."
                    ),
                )
            )
        seq_judge = _attr(raw_training, "sequential_judge_model") or training.get(
            "sequential_judge_model"
        )
        policy_model = _attr(recipe, "model")
        same_fam, fam_name = _check_sequential_judge_same_family(policy_model, seq_judge)
        if same_fam:
            findings.append(
                CompatFinding(
                    rule_id="sequential_judge_same_family_as_policy",
                    block_a=f"sequential_judge:{seq_judge}",
                    block_b=f"policy:{policy_model}",
                    state="incompatible",
                    message=(
                        f"training.sequential_judge_model ({seq_judge!r}) shares model family "
                        f"{fam_name!r} with policy model {policy_model!r}, risking self-judging "
                        "reward collapse."
                    ),
                    remedy="Choose a non-same-family model for training.sequential_judge_model.",
                    blocks_run=True,
                    plain=(
                        "The sequential judge belongs to the same model family as the policy "
                        "being trained. Pick a judge from a different model family."
                    ),
                )
            )
        if _has_sequential_multiturn_env(_as_mapping(transform), trainer_args=trainer_args):
            findings.append(
                CompatFinding(
                    rule_id="sequential_vllm_multiturn_env_unsupported",
                    block_a="vllm_mode:sequential",
                    block_b="transform:environment",
                    state="incompatible",
                    message=(
                        "training.vllm_mode: sequential does not support multi-turn "
                        "environment_factory, harbor:, openenv:, tool-calling, or external harness "
                        "recipes."
                    ),
                    remedy="Use training.vllm_mode: async or training.vllm_mode: colocate.",
                    blocks_run=True,
                    plain=(
                        "Sequential stop-and-swap vLLM only supports single-turn prompt rollouts. "
                        "Use async or colocated vLLM for multi-turn environments."
                    ),
                )
            )
        if _has_sequential_eval_selection(
            training, raw_training=raw_training, trainer_args=trainer_args
        ):
            findings.append(
                CompatFinding(
                    rule_id="sequential_vllm_eval_selection_unsupported",
                    block_a="vllm_mode:sequential",
                    block_b="training:select_best",
                    state="incompatible",
                    message=(
                        "training.vllm_mode: sequential does not support training.select_best, "
                        "training.early_stopping_patience, or trainer_args.load_best_model_at_end."
                    ),
                    remedy=(
                        "Remove select_best / early_stop / load_best_model_at_end, or switch to "
                        "training.vllm_mode: colocate or server."
                    ),
                    blocks_run=True,
                    plain=(
                        "Sequential stop-and-swap vLLM does not run mid-training best-checkpoint "
                        "selection or early stopping. Turn those off or switch vLLM modes."
                    ),
                )
            )
        if _has_sequential_adaptive_entropy(training, trainer_args):
            findings.append(
                CompatFinding(
                    rule_id="sequential_vllm_adaptive_entropy_unsupported",
                    block_a="vllm_mode:sequential",
                    block_b="trainer_args:use_adaptive_entropy",
                    state="incompatible",
                    message=(
                        "training.vllm_mode: sequential does not support adaptive entropy "
                        "(trainer_args.use_adaptive_entropy)."
                    ),
                    remedy=(
                        "Use fixed trainer_args.entropy_coef with vllm_mode: sequential, or "
                        "switch to training.vllm_mode: colocate or server."
                    ),
                    blocks_run=True,
                    plain=(
                        "Adaptive entropy is not supported in sequential stop-and-swap vLLM mode. "
                        "Use a fixed entropy coefficient or switch vLLM modes."
                    ),
                )
            )
        if (
            _attr(raw_training, "route_flagged") is not None
            or training.get("route_flagged") is not None
        ):
            findings.append(
                CompatFinding(
                    rule_id="sequential_vllm_graft_unsupported",
                    block_a="vllm_mode:sequential",
                    block_b="training:route_flagged",
                    state="incompatible",
                    message=(
                        "training.vllm_mode: sequential cannot combine with "
                        "training.route_flagged (GRAFT)."
                    ),
                    remedy="Set training.use_vllm: false when using GRAFT.",
                    blocks_run=True,
                    plain="Sequential vLLM cannot combine with GRAFT gradient routing.",
                )
            )

    # Rule 21: FSDP2 (DTensor sharded weights) + bitsandbytes 8-bit/paged optimizers fail on
    # step 1 with a mixed Tensor/DTensor error inside bitsandbytes' blockwise update kernel.
    if ctx.fsdp_enabled:
        optim_raw = str(_attr(raw_training, "optim") or training.get("optim") or "").strip()
        optim_low = optim_raw.lower()
        if optim_low and (
            "bnb" in optim_low or "8bit" in optim_low or optim_low.startswith("paged_")
        ):
            findings.append(
                CompatFinding(
                    rule_id="fsdp2_bnb_optim_unsupported",
                    block_a="distributed:fsdp2",
                    block_b=f"optim:{optim_raw}",
                    state="incompatible",
                    message=(
                        f"FSDP2 shards parameters as PyTorch DTensors, and training.optim: "
                        f"{optim_raw} is a bitsandbytes optimizer that fails on DTensors on the "
                        f"first step."
                    ),
                    remedy="Set training.optim: adamw_torch when training with FSDP2.",
                    blocks_run=True,
                    plain=(
                        "Sharing the model across graphics cards does not work with an 8-bit or "
                        "paged optimizer. Switch to PyTorch's standard AdamW optimizer."
                    ),
                    remedies=({"set": {"optim": "adamw_torch"}, "label": "Use PyTorch AdamW"},),
                )
            )

    # Rule 21b: modular embedding & reranker blocks (transform.kind in ("embed", "rerank")).
    if kind in ("embed", "rerank"):
        embed_cfg = _attr(transform, "embed")
        embed_dims = _attr(embed_cfg, "matryoshka_dims") if embed_cfg is not None else None
        if engine in ("mlx", "unsloth"):
            findings.append(
                CompatFinding(
                    rule_id="embed_rerank_engine_unsupported",
                    block_a=f"transform:{kind}",
                    block_b=f"engine:{engine}",
                    state="incompatible",
                    message=(
                        f"transform.kind: {kind} runs through sentence-transformers on PyTorch "
                        f"and does not support training.engine: {engine}."
                    ),
                    remedy="Set training.engine: actuator or trl (or leave it unset).",
                    blocks_run=True,
                    plain=(
                        f"{'Embedding' if kind == 'embed' else 'Reranker'} training does not run "
                        f"on {_ENGINE_WORDS[engine]}. Switch to Actuator's own engine."
                    ),
                    remedies=({"set": {"engine": "actuator"}, "label": "Use Actuator's engine"},),
                )
            )
        if kind == "rerank" and embed_dims:
            findings.append(
                CompatFinding(
                    rule_id="matryoshka_only_for_embed",
                    block_a="transform:rerank",
                    block_b="matryoshka_dims",
                    state="incompatible",
                    message=(
                        "Matryoshka dimension truncation (transform.embed.matryoshka_dims) "
                        "applies to bi-encoder embeddings (kind: embed), not cross-encoder "
                        "rerankers (kind: rerank)."
                    ),
                    remedy="Remove matryoshka_dims for rerankers, or switch to --goal embed.",
                    blocks_run=True,
                    plain=(
                        "Matryoshka dimensions only apply to embedding models, not rerankers. "
                        "Clear Matryoshka dimensions or switch What It Learns to Embeddings."
                    ),
                    remedies=({"set": {"matryoshka_dims": ""}, "label": "Clear Matryoshka dimensions"},),
                )
            )
        if quantization in ("nf4", "affine4") and lora is None:
            findings.append(
                CompatFinding(
                    rule_id="embed_rerank_quantized_requires_lora",
                    block_a=f"transform:{kind}",
                    block_b=f"quantization:{quantization}",
                    state="incompatible",
                    message=(
                        f"4-bit {kind} training requires a LoRA adapter; full fine-tuning "
                        f"cannot update quantized {quantization} weights."
                    ),
                    remedy="Pass --lora-r 16 (or add a lora block) or drop 4-bit quantization.",
                    blocks_run=True,
                    plain=(
                        "4-bit training needs a LoRA adapter. Turn on LoRA or switch back to "
                        "full-precision weights."
                    ),
                    remedies=(
                        {"set": {"lora_r": 16}, "label": "Use LoRA (rank 16)"},
                        {"set": {"quant": None}, "label": "Train in full precision"},
                    ),
                )
            )
        ctrl = _attr(recipe, "control")
        ctrl_active = ctrl is not None and _attr(ctrl, "enabled", True) is not False
        if ctrl_active:
            findings.append(
                CompatFinding(
                    rule_id="embed_rerank_control_unsupported",
                    block_a=f"transform:{kind}",
                    block_b="control",
                    state="incompatible",
                    message=(
                        f"Generative KL/A-GEM control hooks are not supported with "
                        f"transform.kind: {kind}."
                    ),
                    remedy="Remove the control section when training embeddings or rerankers.",
                    blocks_run=True,
                    plain=(
                        "Generative forgetting-control hooks do not apply to embedding or "
                        "reranker training. Turn them off to continue."
                    ),
                    remedies=(
                        {
                            "set": {"preserve_kl": None, "adaptive_kl": None, "agem": False},
                            "label": "Turn off KL / A-GEM hooks",
                        },
                    ),
                )
            )
        if _attr(recipe, "eval_mode") == "strict":
            findings.append(
                CompatFinding(
                    rule_id="embed_rerank_strict_eval_unsupported",
                    block_a=f"transform:{kind}",
                    block_b="eval_mode:strict",
                    state="incompatible",
                    message=(
                        f"transform.kind: {kind} does not support eval_mode: strict (--verify-export); "
                        "fast Verdict already scores the full model before and after training."
                    ),
                    remedy="Use --eval fast (the default) or --no-eval.",
                    blocks_run=True,
                    plain=(
                        "Embedding and reranker runs already judge the whole model in the default "
                        "fast check. Turn off Judge the saved file to continue."
                    ),
                    remedies=({"set": {"verify_export": False}, "label": "Use fast Verdict"},),
                )
            )
        if ctx.fsdp_enabled or ctx.num_processes > 1:
            findings.append(
                CompatFinding(
                    rule_id="embed_rerank_multi_gpu_unsupported",
                    block_a=f"transform:{kind}",
                    block_b=f"distributed:gpus={ctx.num_processes}",
                    state="incompatible",
                    message=f"transform.kind: {kind} trains on one GPU in this release.",
                    remedy="Train with --gpus 1.",
                    blocks_run=True,
                    plain="Embedding and reranker training runs on one graphics card for now. Train on one.",
                    remedies=({"set": {"gpus": 1}, "label": "Train on one graphics card"},),
                )
            )

    # Rule 21b-specialist: frozen-backbone specialist blocks (decision, router, cartridge, reward_head).
    if kind in ("decision", "router", "cartridge", "reward_head"):
        _specialist_label = {
            "decision": "Decision",
            "router": "Router",
            "cartridge": "Context cartridge",
            "reward_head": "Reward head",
        }.get(kind, "Specialist")
        if engine in ("mlx", "unsloth"):
            findings.append(
                CompatFinding(
                    rule_id="specialist_engine_unsupported",
                    block_a=f"transform:{kind}",
                    block_b=f"engine:{engine}",
                    state="incompatible",
                    message=(
                        f"transform.kind: {kind} runs frozen-backbone feature extraction on PyTorch "
                        f"and does not support training.engine: {engine}."
                    ),
                    remedy="Set training.engine: actuator or trl (or leave it unset).",
                    blocks_run=True,
                    plain=(
                        f"{_specialist_label} specialist training does "
                        f"not run on {_ENGINE_WORDS[engine]}. Switch to Actuator's own engine."
                    ),
                    remedies=({"set": {"engine": "actuator"}, "label": "Use Actuator's engine"},),
                )
            )
        if lora is not None:
            findings.append(
                CompatFinding(
                    rule_id="specialist_lora_unsupported",
                    block_a=f"transform:{kind}",
                    block_b="lora",
                    state="incompatible",
                    message=(
                        f"transform.kind: {kind} trains a frozen-backbone head without LoRA weights."
                    ),
                    remedy="Remove the lora section from the recipe.",
                    blocks_run=True,
                    plain=(
                        f"{_specialist_label} specialists train a "
                        "lightweight head on a frozen model and do not use LoRA."
                    ),
                    remedies=({"set": {"lora_r": None}, "label": "Remove LoRA"},),
                )
            )
        if quantization in ("nf4", "affine4"):
            findings.append(
                CompatFinding(
                    rule_id="specialist_quantization_unsupported",
                    block_a=f"transform:{kind}",
                    block_b=f"quantization:{quantization}",
                    state="incompatible",
                    message=(
                        f"transform.kind: {kind} extracts frozen hidden states in native precision "
                        f"and does not support quantization: {quantization}."
                    ),
                    remedy="Remove quantization from the recipe.",
                    blocks_run=True,
                    plain="Specialist head training extracts full-precision frozen features. Turn off 4-bit quantization.",
                    remedies=({"set": {"quant": None}, "label": "Use full-precision frozen backbone"},),
                )
            )
        ctrl = _attr(recipe, "control")
        ctrl_active = ctrl is not None and _attr(ctrl, "enabled", True) is not False
        if ctrl_active:
            findings.append(
                CompatFinding(
                    rule_id="specialist_control_unsupported",
                    block_a=f"transform:{kind}",
                    block_b="control",
                    state="incompatible",
                    message=(
                        f"Generative KL/A-GEM control hooks are not supported with transform.kind: {kind}."
                    ),
                    remedy="Remove the control section when training decision or router specialists.",
                    blocks_run=True,
                    plain="Generative forgetting-control hooks do not apply to specialist head training. Turn them off to continue.",
                    remedies=(
                        {
                            "set": {"preserve_kl": None, "adaptive_kl": None, "agem": False},
                            "label": "Turn off KL / A-GEM hooks",
                        },
                    ),
                )
            )
        if kind == "cartridge":
            from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

            export_sec = _attr(recipe, "export")
            exp_extra = getattr(export_sec, "model_extra", None)
            exp_ollama = bool(
                (isinstance(exp_extra, Mapping) and exp_extra.get("ollama"))
                or (isinstance(export_sec, Mapping) and export_sec.get("ollama"))
                or _attr(export_sec, "ollama", False)
            )
            bad_chk_targets = unsupported_cartridge_export_targets(
                _attr(export_sec, "format"),
                _attr(export_sec, "export_format"),
                _attr(recipe, "export_mode"),
                ollama=exp_ollama,
            )
            if bad_chk_targets:
                bad_tgt = bad_chk_targets[0]
                findings.append(
                    CompatFinding(
                        rule_id="cartridge_unsupported_target",
                        block_a="transform:cartridge",
                        block_b=f"export:{bad_tgt}",
                        state="incompatible",
                        message=(
                            f"transform.kind: cartridge does not support export/serving target "
                            f"{bad_tgt!r}; soft-prompt cartridges support Hugging Face inputs_embeds "
                            "serving only (not GGUF, Ollama, MLX, vLLM, TorchAO, adapter, or merged checkpoints)."
                        ),
                        remedy=(
                            "Set export.format: bundle and load via actuator.load_cartridge(...) "
                            "with Hugging Face inputs_embeds."
                        ),
                        blocks_run=True,
                        plain=(
                            f"Soft-prompt cartridges cannot export to {bad_tgt.upper()}. "
                            "Save as a cartridge bundle and serve with Hugging Face inputs_embeds."
                        ),
                        remedies=({"set": {"export_format": "bundle"}, "label": "Save as bundle"},),
                    )
                )
            if use_vllm or vllm_mode is not None:
                findings.append(
                    CompatFinding(
                        rule_id="cartridge_vllm_unsupported",
                        block_a="transform:cartridge",
                        block_b="vllm",
                        state="incompatible",
                        message=(
                            "transform.kind: cartridge does not support vLLM serving or rollouts "
                            "(training.use_vllm: true); soft-prompt cartridges support Hugging Face "
                            "inputs_embeds serving only."
                        ),
                        remedy="Set training.use_vllm: false and omit training.vllm_mode.",
                        blocks_run=True,
                        plain="Soft-prompt cartridges do not run on vLLM. Turn off vLLM to continue.",
                        remedies=({"set": {"use_vllm": False}, "label": "Turn off vLLM"},),
                    )
                )
        if _attr(recipe, "eval_mode") == "strict":
            findings.append(
                CompatFinding(
                    rule_id="specialist_strict_eval_unsupported",
                    block_a=f"transform:{kind}",
                    block_b="eval_mode:strict",
                    state="incompatible",
                    message=(
                        f"transform.kind: {kind} does not support eval_mode: strict (--verify-export); "
                        "fast Verdict already scores the trained specialist bundle on untouched report_fold."
                    ),
                    remedy="Use --eval fast (the default) or --no-eval.",
                    blocks_run=True,
                    plain="Specialist runs already judge the trained head on an untouched report fold in fast mode.",
                    remedies=({"set": {"verify_export": False}, "label": "Use fast Verdict"},),
                )
            )
        if ctx.fsdp_enabled or ctx.num_processes > 1:
            findings.append(
                CompatFinding(
                    rule_id="specialist_multi_gpu_unsupported",
                    block_a=f"transform:{kind}",
                    block_b=f"distributed:gpus={ctx.num_processes}",
                    state="incompatible",
                    message=f"transform.kind: {kind} trains on a single GPU or CPU.",
                    remedy="Train with --gpus 1.",
                    blocks_run=True,
                    plain="Specialist head training runs on one graphics card or CPU. Train with 1 GPU.",
                    remedies=({"set": {"gpus": 1}, "label": "Train on one GPU"},),
                )
            )

    # Rule 21c: On-policy distillation, SDPO, MOPD, TRSD, SKALD, and Uni-MOPD pre-load rules.
    on_policy_distill_flag = bool(training.get("distill_on_policy"))
    is_on_policy_distill = (
        kind in _SELF_DISTILL_KINDS
        or kind == "mopd"
        or (kind == "distill" and on_policy_distill_flag)
    )
    hw_info = _normalize_hardware(ctx.hardware) if ctx.hardware is not None else None
    device_val = str(
        _attr(raw_training, "device") or training.get("device") or ""
    ).strip().lower()
    enable_thinking_val = training.get("enable_thinking")
    if not isinstance(enable_thinking_val, bool):
        enable_thinking_val = None
    model_name = str(_attr(recipe, "model", "") or "").strip() or None
    traits = _normalize_model_traits(
        ctx.model_traits,
        model_name,
        enable_thinking=enable_thinking_val,
    )

    # MOPD hardware (>=2 CUDA GPUs for managed launch; >=1 CUDA GPU when external servers
    # or an already-partitioned launcher training child is active), runtime constraints, and beta advisory
    if kind == "mopd":
        ext_student_url_mopd = str(trainer_args.get("vllm_server_base_url") or "").strip()
        has_teacher_urls_mopd = bool(_attr(transform, "teacher_server_urls"))
        mopd_ext_or_partitioned = (
            (bool(ext_student_url_mopd) and has_teacher_urls_mopd)
            or bool(
                os.environ.get("ACTUATOR_TRAINING_STAGE")
                and os.environ.get("ACTUATOR_VLLM_SERVER")
            )
        )
        min_mopd_gpus = 1 if mopd_ext_or_partitioned else 2
        too_few_gpus = (
            device_val in ("cpu", "mps")
            or engine == "mlx"
            or (
                hw_info is not None
                and (
                    hw_info.kind in ("cpu", "mps")
                    or (
                        hw_info.kind == "cuda"
                        and hw_info.gpu_count is not None
                        and hw_info.gpu_count < min_mopd_gpus
                    )
                )
            )
        )
        if too_few_gpus:
            hw_label = hw_info.label if hw_info is not None else (device_val or engine or "unknown")
            findings.append(
                CompatFinding(
                    rule_id="mopd_requires_two_cuda_gpus",
                    block_a="transform:mopd",
                    block_b=f"hardware:{hw_label}",
                    state="incompatible",
                    message=(
                        "Multi-server on-policy distillation (transform.kind: mopd) requires "
                        f"at least {min_mopd_gpus} NVIDIA CUDA GPU(s) for dedicated student and "
                        f"teacher vLLM servers; target host is {hw_label}."
                    ),
                    remedy=(
                        "Run on a host with 2 or more NVIDIA CUDA GPUs, or use single-GPU "
                        "on-policy distill (transform.kind: distill with training.distill_on_policy: true)."
                    ),
                    blocks_run=True,
                    plain=(
                        "Multi-server distillation needs at least two NVIDIA graphics cards. "
                        "Run it on a multi-GPU machine or switch to single-GPU distillation."
                    ),
                )
            )

        use_liger_mopd = bool(
            _attr(raw_training, "use_liger_kernel", False)
            or training.get("use_liger_kernel")
            or trainer_args.get("use_liger_kernel")
        )
        raw_staleness = trainer_args.get("max_staleness")
        bad_staleness = raw_staleness is not None and (
            isinstance(raw_staleness, bool)
            or _as_int(raw_staleness) is None
            or (_as_int(raw_staleness) or 0) < 0
        )
        bad_vllm_mopd = (
            _attr(raw_training, "use_vllm") is False
            or (vllm_mode is not None and str(vllm_mode).strip().lower() not in ("", "async"))
        )
        bad_engine_mopd = engine in ("mlx", "unsloth")
        bad_quant_mopd = quantization is not None and str(quantization).strip() != ""
        has_managed_teachers_mopd = bool(
            _attr(transform, "teacher_models") or _attr(transform, "teacher_model")
        )
        bad_ext_teachers_mopd = (
            bool(ext_student_url_mopd) and has_managed_teachers_mopd and not has_teacher_urls_mopd
        )
        if (
            use_liger_mopd
            or bad_staleness
            or bad_vllm_mopd
            or bad_engine_mopd
            or bad_quant_mopd
            or bad_ext_teachers_mopd
        ):
            mopd_reasons: list[str] = []
            if use_liger_mopd:
                mopd_reasons.append("use_liger_kernel: true is incompatible with AsyncDistillationTrainer")
            if bad_staleness:
                mopd_reasons.append(f"max_staleness must be an integer >= 0 (got {raw_staleness!r})")
            if bad_vllm_mopd:
                mopd_reasons.append("MOPD requires training.use_vllm: true and training.vllm_mode: async")
            if bad_engine_mopd:
                mopd_reasons.append(f"training.engine: {engine} does not run MOPD (use actuator or trl)")
            if bad_quant_mopd:
                mopd_reasons.append(
                    f"quantization: {quantization} is incompatible with MOPD (16-bit vLLM student server mismatch)"
                )
            if bad_ext_teachers_mopd:
                mopd_reasons.append(
                    "external trainer_args.vllm_server_base_url with teacher_models/teacher_model "
                    "requires transform.teacher_server_urls"
                )
            findings.append(
                CompatFinding(
                    rule_id="mopd_runtime_requirements",
                    block_a="transform:mopd",
                    block_b="runtime",
                    state="incompatible",
                    message="MOPD runtime constraint violated: " + "; ".join(mopd_reasons) + ".",
                    remedy=(
                        "Set use_liger_kernel: false, max_staleness >= 0, use_vllm: true, "
                        "vllm_mode: async, engine: actuator or trl, drop quantization, and either "
                        "omit vllm_server_base_url for managed servers or supply teacher_server_urls."
                    ),
                    blocks_run=True,
                    plain=(
                        "This multi-server distillation setting is not supported by the async "
                        "distillation trainer. Disable Liger kernels, drop quantization, and keep "
                        "managed or matching external servers."
                    ),
                )
            )

        beta_mopd = _as_float(
            _attr(raw_training, "beta")
            if _attr(raw_training, "beta") is not None
            else (
                training.get("beta")
                if training.get("beta") is not None
                else trainer_args.get("beta")
            )
        )
        top_k_mopd = _as_int(trainer_args.get("teacher_top_k"))
        eff_top_k = top_k_mopd if top_k_mopd is not None else 8
        if beta_mopd is not None and abs(beta_mopd - 1.0) < 1e-9 and eff_top_k > 1:
            findings.append(
                CompatFinding(
                    rule_id="mopd_beta_support_advisory",
                    block_a="transform:mopd",
                    block_b="beta:1.0",
                    state="degraded",
                    message=(
                        f"MOPD with beta=1.0 and teacher_top_k={eff_top_k} narrows TRL "
                        "AsyncDistillationTrainer's support to the single realized token "
                        "(width 1), ignoring teacher_top_k > 1."
                    ),
                    remedy=(
                        "Use beta=0.0 (forward KL) to score all teacher_top_k tokens, or set "
                        "teacher_top_k=1 when using beta=1.0."
                    ),
                    blocks_run=False,
                    plain=(
                        "Setting beta to 1.0 scores only the single generated token rather than "
                        "all top-k teacher tokens."
                    ),
                )
            )

    # SDPO pre-load checks: reward/feedback, external harness refusal, teacher_server constraints
    if kind == "sdpo":
        has_reward = bool(_attr(transform, "reward"))
        has_env = bool(_attr(transform, "environment"))
        include_fb = bool(trainer_args.get("include_environment_feedback"))
        skald_on = bool(_attr(transform, "skald_enabled", False))
        if not (has_reward or has_env or include_fb or skald_on):
            findings.append(
                CompatFinding(
                    rule_id="sdpo_requires_reward_or_feedback",
                    block_a="transform:sdpo",
                    block_b="reward",
                    state="incompatible",
                    message=(
                        "transform.kind: sdpo requires transform.reward, transform.environment, "
                        "trainer_args.include_environment_feedback: true, or transform.skald_enabled: true."
                    ),
                    remedy=(
                        "Set transform.reward (for example 'env:math-verify'), transform.environment, "
                        "include_environment_feedback: true, or skald_enabled: true."
                    ),
                    blocks_run=True,
                    plain=(
                        "SDPO needs a verifier, reward, environment feedback, or skill cards to "
                        "guide self-distillation."
                    ),
                )
            )
        elif not (has_reward or has_env):
            dw_fb_val = _as_float(trainer_args.get("distillation_weight"))
            dw_fb_eff = 1.0 if dw_fb_val is None else dw_fb_val
            if abs(dw_fb_eff - 1.0) > 1e-9:
                findings.append(
                    CompatFinding(
                        rule_id="sdpo_feedback_only_requires_pure_distillation",
                        block_a="transform:sdpo",
                        block_b="distillation_weight",
                        state="incompatible",
                        message=(
                            "Feedback-only SDPO (without transform.reward or transform.environment) "
                            f"requires distillation_weight: 1.0, got {dw_fb_eff:g} (constant zero "
                            "rewards produce a degenerate policy-gradient loss)."
                        ),
                        remedy=(
                            "Set trainer_args.distillation_weight: 1.0 for pure feedback "
                            "self-distillation, or add transform.reward / transform.environment."
                        ),
                        blocks_run=True,
                        plain=(
                            "Feedback-only SDPO without a reward function requires pure "
                            "self-distillation (distillation weight 1.0)."
                        ),
                    )
                )
        if _attr(transform, "harness") or _attr(transform, "harnesses"):
            findings.append(
                CompatFinding(
                    rule_id="sdpo_external_harness_not_supported",
                    block_a="transform:sdpo",
                    block_b="transform.harness",
                    state="incompatible",
                    message=(
                        "transform.kind: sdpo runs single-turn on-policy self-distillation and "
                        "does not support external agent harnesses (transform.harness)."
                    ),
                    remedy="Use transform.kind: grpo for external agent harnesses, or drop transform.harness.",
                    blocks_run=True,
                    plain=(
                        "SDPO runs single-turn rollouts and cannot wrap an external agent harness. "
                        "Switch to GRPO for agent harnesses."
                    ),
                )
            )
        sdpo_mode = str(trainer_args.get("distillation_mode") or "sampled_token").strip().lower()
        sdpo_topk = trainer_args.get("distillation_topk")
        if sdpo_mode == "topk_logits" and (
            sdpo_topk is None
            or isinstance(sdpo_topk, bool)
            or (_as_int(sdpo_topk) or 0) <= 0
        ):
            findings.append(
                CompatFinding(
                    rule_id="sdpo_topk_requires_distillation_topk",
                    block_a="transform:sdpo",
                    block_b="distillation_topk",
                    state="incompatible",
                    message=(
                        "transform.kind: sdpo with distillation_mode='topk_logits' requires a "
                        "positive integer trainer_args.distillation_topk (for example 100 or 16)."
                    ),
                    remedy=(
                        "Set trainer_args.distillation_topk to a positive integer (e.g. 100), "
                        "or use distillation_mode='sampled_token' / 'full_logits'."
                    ),
                    blocks_run=True,
                    plain=(
                        "Top-k SDPO requires specifying how many top teacher tokens to compare "
                        "(distillation_topk)."
                    ),
                )
            )
        if bool(trainer_args.get("use_teacher_server")):
            dw_raw = trainer_args.get("distillation_weight")
            dw_val = _as_float(dw_raw)
            dw_eff = 1.0 if dw_val is None else dw_val
            tmk_eff = str(
                _attr(transform, "teacher_model_kind")
                or trainer_args.get("teacher_model_kind")
                or "ema"
            ).strip().lower()
            dmode_eff = str(
                trainer_args.get("distillation_mode") or "sampled_token"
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
            if not use_vllm:
                bad_ts.append("training.use_vllm must be true")
            if str(vllm_mode or "").strip().lower() != "server":
                bad_ts.append(
                    f"training.vllm_mode must be 'server' (got {vllm_mode or 'unset'!r})"
                )
            if bad_ts:
                findings.append(
                    CompatFinding(
                        rule_id="sdpo_teacher_server_constraints",
                        block_a="transform:sdpo",
                        block_b="use_teacher_server",
                        state="incompatible",
                        message=(
                            "SDPO with use_teacher_server: true violates TRL SDPOConfig "
                            "requirements: " + "; ".join(bad_ts) + "."
                        ),
                        remedy=(
                            "Set distillation_weight: 1.0, teacher_model_kind: live, "
                            "distillation_mode: sampled_token or topk_logits, use_vllm: true, "
                            "and vllm_mode: server (or disable use_teacher_server)."
                        ),
                        blocks_run=True,
                        plain=(
                            "Using a teacher server with SDPO requires a live teacher, full "
                            "distillation weight, and vLLM in server mode."
                        ),
                    )
                )

    # TRSD sample-wise trust-region guard
    trsd_on = bool(
        _attr(transform, "trsd_trust_region", False)
        or trainer_args.get("trsd_trust_region", False)
    )
    trsd_div = str(
        _attr(transform, "trsd_divergence")
        or trainer_args.get("trsd_divergence")
        or "reverse_kl"
    ).strip().lower()
    trsd_div_explicit = (
        "trsd_divergence" in getattr(transform, "model_fields_set", ())
        or (isinstance(transform, Mapping) and "trsd_divergence" in transform)
        or "trsd_divergence" in trainer_args
    )
    if trsd_on:
        if not is_on_policy_distill:
            findings.append(
                CompatFinding(
                    rule_id="trsd_requires_on_policy_distill",
                    block_a=f"transform:{kind}",
                    block_b="trsd_trust_region",
                    state="incompatible",
                    message=(
                        f"transform.trsd_trust_region applies only to on-policy distillation "
                        f"(self_distill, sdpo, mopd, or distill with distill_on_policy: true), "
                        f"not {kind!r}."
                    ),
                    remedy="Set transform.trsd_trust_region: false, or switch to on-policy distillation.",
                    blocks_run=True,
                    plain=(
                        "Trust-region distillation only applies to on-policy distillation runs. "
                        "Turn it off for this training method."
                    ),
                )
            )
        elif kind in ("mopd", "distill"):
            default_beta = 0.0 if kind == "mopd" else 1.0
            raw_trsd_beta = (
                _attr(raw_training, "beta")
                if _attr(raw_training, "beta") is not None
                else (
                    training.get("beta")
                    if training.get("beta") is not None
                    else trainer_args.get("beta")
                )
            )
            eff_trsd_beta = _as_float(raw_trsd_beta)
            beta_val = default_beta if eff_trsd_beta is None else eff_trsd_beta
            div_conflict: str | None = None
            if trsd_div == "hellinger":
                div_conflict = (
                    f"transform.trsd_divergence: hellinger is not supported on chunked {kind} "
                    "(TRSD damps using the trainer's beta-controlled generalized JSD loss without "
                    "materializing full logits)."
                )
            elif trsd_div == "forward_kl" and abs(beta_val - 1.0) < 1e-9:
                div_conflict = (
                    f"transform.trsd_divergence: forward_kl conflicts with training.beta=1.0 "
                    f"(pure reverse KL) on chunked {kind}."
                )
            elif trsd_div == "reverse_kl" and abs(beta_val - 0.0) < 1e-9 and trsd_div_explicit:
                div_conflict = (
                    f"transform.trsd_divergence: reverse_kl conflicts with training.beta=0.0 "
                    f"(pure forward KL) on chunked {kind}."
                )
            if div_conflict is not None:
                findings.append(
                    CompatFinding(
                        rule_id="trsd_divergence_beta_conflict",
                        block_a=f"transform:{kind}",
                        block_b=f"trsd_divergence:{trsd_div}",
                        state="incompatible",
                        message=div_conflict,
                        remedy=(
                            "Match transform.trsd_divergence to training.beta (beta=0.0 for "
                            "forward_kl, beta=1.0 for reverse_kl), or omit trsd_divergence."
                        ),
                        blocks_run=True,
                        plain=(
                            "This trust-region divergence setting conflicts with the distillation "
                            "trainer's beta setting."
                        ),
                    )
                )
        elif trsd_div == "hellinger":
            raw_dmode = trainer_args.get("distillation_mode")
            eff_dmode = (
                str(raw_dmode).strip().lower()
                if raw_dmode is not None
                else ("sampled_token" if kind == "sdpo" else "topk_logits")
            )
            if eff_dmode == "sampled_token":
                findings.append(
                    CompatFinding(
                        rule_id="trsd_requires_on_policy_distill",
                        block_a=f"transform:{kind}",
                        block_b="trsd_divergence:hellinger",
                        state="incompatible",
                        message=(
                            "transform.trsd_divergence: hellinger requires full or top-k logit "
                            "support and cannot run with distillation_mode: sampled_token."
                        ),
                        remedy=(
                            "Set trainer_args.distillation_mode: topk_logits or full_logits, "
                            "or set transform.trsd_divergence: reverse_kl or forward_kl."
                        ),
                        blocks_run=True,
                        plain=(
                            "Hellinger trust-region projection requires top-k or full logits, "
                            "not single-token sampling."
                        ),
                    )
                )

    # SKALD abstract skill-card teacher view guard
    skald_enabled = bool(_attr(transform, "skald_enabled", False))
    skald_dir = _attr(transform, "skald_skill_cards_dir")
    skald_tilt = _as_float(_attr(transform, "skald_tilt_init"))
    skald_adv_gate = bool(_attr(transform, "skald_advantage_gate", False))
    skald_requested = (
        skald_enabled
        or bool(skald_dir)
        or (skald_tilt is not None and skald_tilt > 0.0)
        or skald_adv_gate
    )
    if skald_requested and kind not in _SELF_DISTILL_KINDS:
        findings.append(
            CompatFinding(
                rule_id="skald_requires_self_distill_or_sdpo",
                block_a=f"transform:{kind}",
                block_b="skald",
                state="incompatible",
                message=(
                    f"SKALD skill-card teacher views (skald_enabled / skald_skill_cards_dir) "
                    f"apply only to self_distill or sdpo, not {kind!r}."
                ),
                remedy="Disable SKALD settings or switch transform.kind to self_distill or sdpo.",
                blocks_run=True,
                plain=(
                    "Skill-card teacher views only work with self-distillation or SDPO."
                ),
            )
        )
    elif skald_adv_gate and kind != "sdpo":
        findings.append(
            CompatFinding(
                rule_id="skald_requires_self_distill_or_sdpo",
                block_a=f"transform:{kind}",
                block_b="skald_advantage_gate",
                state="incompatible",
                message=(
                    f"transform.skald_advantage_gate requires group rewards from sdpo, not {kind!r}."
                ),
                remedy="Set transform.skald_advantage_gate: false, or switch transform.kind to sdpo.",
                blocks_run=True,
                plain="Advantage gating for skill cards only applies to SDPO.",
            )
        )
    if skald_tilt is not None and skald_tilt > 0.0 and kind in _SELF_DISTILL_KINDS:
        raw_tilt_dmode = trainer_args.get("distillation_mode")
        eff_tilt_dmode = (
            str(raw_tilt_dmode).strip().lower()
            if raw_tilt_dmode is not None
            else ("sampled_token" if kind == "sdpo" else "topk_logits")
        )
        if eff_tilt_dmode == "sampled_token":
            findings.append(
                CompatFinding(
                    rule_id="skald_tilt_requires_logits",
                    block_a=f"transform:{kind}",
                    block_b="skald_tilt_init",
                    state="incompatible",
                    message=(
                        "transform.skald_tilt_init > 0.0 requires token-distribution logits and "
                        "cannot run with distillation_mode: sampled_token."
                    ),
                    remedy=(
                        "Set trainer_args.distillation_mode: topk_logits or full_logits, "
                        "or set transform.skald_tilt_init: 0.0."
                    ),
                    blocks_run=True,
                    plain=(
                        "Teacher distribution tilting requires top-k or full logits rather than "
                        "single-token sampling."
                    ),
                )
            )

    # Uni-MOPD adapter warm-start guard
    uni_adapters_raw = _attr(transform, "uni_mopd_init_adapters") or ()
    uni_adapters = (
        tuple(uni_adapters_raw)
        if isinstance(uni_adapters_raw, (list, tuple))
        else ((uni_adapters_raw,) if isinstance(uni_adapters_raw, str) and uni_adapters_raw.strip() else ())
    )
    if uni_adapters:
        if not (kind == "mopd" or (kind == "distill" and on_policy_distill_flag)):
            findings.append(
                CompatFinding(
                    rule_id="uni_mopd_adapter_compat",
                    block_a=f"transform:{kind}",
                    block_b="uni_mopd_init_adapters",
                    state="incompatible",
                    message=(
                        f"transform.uni_mopd_init_adapters applies only to on-policy distill or "
                        f"mopd, not {kind!r}."
                    ),
                    remedy=(
                        "Enable training.distill_on_policy: true on distill, switch to mopd, "
                        "or clear transform.uni_mopd_init_adapters."
                    ),
                    blocks_run=True,
                    plain=(
                        "Merging specialist adapters as a distillation starting point only works "
                        "with on-policy distillation or MOPD."
                    ),
                )
            )
        else:
            uni_errors = _validate_uni_mopd_adapters_preload(
                uni_adapters,
                merge_method=str(_attr(transform, "uni_mopd_merge_method") or "svd"),
                target_rank=_as_int(_attr(transform, "uni_mopd_target_rank")),
                student_model=model_name,
                target_acl_scope=_attr(transform, "acl_scope"),
            )
            for err in uni_errors:
                findings.append(
                    CompatFinding(
                        rule_id="uni_mopd_adapter_compat",
                        block_a=f"transform:{kind}",
                        block_b="uni_mopd_init_adapters",
                        state="incompatible",
                        message=err,
                        remedy=(
                            "Provide at least 2 valid same-base LoRA adapters with compatible "
                            "ACL scopes and merge method 'svd' or 'cat'."
                        ),
                        blocks_run=True,
                        plain=err,
                    )
                )

    # Multi-teacher local on-policy distill constraints
    teacher_models = _attr(transform, "teacher_models")
    if kind == "distill" and teacher_models:
        mt_reasons: list[str] = []
        if not on_policy_distill_flag:
            mt_reasons.append("off-policy distill takes a single teacher_model, not teacher_models")
        if ctx.fsdp_enabled:
            mt_reasons.append("multi-teacher local on-policy distill does not support FSDP")
        has_vision_cols = bool(
            ctx.dataset_columns
            and ({str(c).strip().lower() for c in ctx.dataset_columns} & {"image", "images"})
        )
        if traits.is_vlm or has_vision_cols:
            mt_reasons.append("multi-teacher local on-policy distill does not support vision/VLM data")
        if mt_reasons:
            findings.append(
                CompatFinding(
                    rule_id="distill_multi_teacher_constraints",
                    block_a="distill:teacher_models",
                    block_b="constraints",
                    state="incompatible",
                    message="Multi-teacher distillation constraint violated: " + "; ".join(mt_reasons) + ".",
                    remedy=(
                        "Use on-policy text distillation without FSDP for local teacher_models, "
                        "or switch to transform.kind: mopd for multi-GPU multi-teacher distillation."
                    ),
                    blocks_run=True,
                    plain=(
                        "Local multi-teacher distillation supports text models without FSDP. "
                        "Use MOPD on multiple GPUs or disable FSDP."
                    ),
                )
            )

    # On-policy distillation thinking-model advisory
    if is_on_policy_distill and traits.is_thinking:
        findings.append(
            CompatFinding(
                rule_id="on_policy_distill_thinking_advisory",
                block_a=f"transform:{kind}",
                block_b="trsd_trust_region",
                state="degraded",
                message=(
                    f"On-policy distillation ({kind}) on a thinking/reasoning model can trigger "
                    "reasoning-length collapse; monitor chain-of-thought health on dev and "
                    "consider opt-in transform.trsd_trust_region: true."
                ),
                remedy=(
                    "Monitor reasoning token counts on dev and enable transform.trsd_trust_region: "
                    "true if reasoning collapse appears."
                ),
                blocks_run=False,
                plain=(
                    "On-policy distillation on a reasoning model can shorten thinking chains. "
                    "Watch reasoning length and enable trust-region stabilization if needed."
                ),
            )
        )

    # Rule 21d: Single-GPU colocated vLLM weight sharing & custom optimizers (e.g. ActGRA).
    raw_traits_map = _as_mapping(ctx.model_traits) if ctx.model_traits is not None else {}
    if isinstance(ctx.model_traits, ModelTraits):
        raw_traits_map.setdefault("is_hybrid", ctx.model_traits.is_hybrid)
        raw_traits_map.setdefault("layer_types", ctx.model_traits.layer_types)
        raw_traits_map.setdefault("is_moe", ctx.model_traits.is_moe)
        raw_traits_map.setdefault("artifact_kind", ctx.model_traits.artifact_kind)
        raw_traits_map.setdefault("model_type", ctx.model_traits.model_type)
        raw_traits_map.setdefault("has_processor", ctx.model_traits.has_processor)
    ctx_cc = hw_info.compute_capability if hw_info is not None else None
    if ctx_cc is None and ctx.hardware is not None:
        hw_caps = getattr(ctx.hardware, "compute_caps", None)
        if hw_caps:
            ctx_cc = min(hw_caps)
    if ctx_cc is None:
        ctx_cc = _compute_capability(raw_traits_map, None)
    ctrl_map = _as_mapping(_attr(recipe, "control"))
    ctrl_on = bool(ctrl_map) and bool(ctrl_map.get("enabled", True))
    preserve_map = (
        _as_mapping(ctrl_map.get("preserve") or ctrl_map.get("preserve_kl")) if ctrl_on else {}
    )
    kl_coef_ctx = float(preserve_map.get("kl_coef", preserve_map.get("beta", 0.0)) or 0.0)
    adaptive_kl_ctx = ctrl_map.get("adaptive_kl") if ctrl_on else None
    project_conflicts_ctx = bool(preserve_map.get("project_conflicts", False))
    safety_anchor_ctx = bool(preserve_map.get("safety_anchor", False))
    grpo_beta_ctx = (
        float(recipe.effective_grpo_beta())
        if hasattr(recipe, "effective_grpo_beta") and callable(recipe.effective_grpo_beta)
        else float(
            _as_float(_attr(raw_training, "beta"))
            if _as_float(_attr(raw_training, "beta")) is not None
            else (
                _as_float(training.get("beta"))
                if _as_float(training.get("beta")) is not None
                else (_as_float(trainer_args.get("beta")) or kl_coef_ctx or 0.0)
            )
        )
    )
    raw_use_vllm_ctx = (
        _attr(raw_training, "use_vllm")
        if _attr(raw_training, "use_vllm") is not None
        else training.get("use_vllm")
    )
    raw_sharing_ctx = (
        _attr(raw_training, "vllm_weight_sharing")
        if _attr(raw_training, "vllm_weight_sharing") is not None
        else training.get("vllm_weight_sharing")
    )
    raw_optim_ctx = (
        _attr(raw_training, "optim")
        or training.get("optim")
        or trainer_args.get("optim")
    )
    raw_dtype_ctx = str(
        _attr(raw_training, "dtype") or training.get("dtype") or ""
    ).strip().lower()
    raw_gguf_file = _attr(recipe, "gguf_file")
    is_gguf_ctx = (
        raw_traits_map.get("artifact_kind") == "gguf"
        or _attr(raw_training, "gguf_packed") is True
        or training.get("gguf_packed") is True
        or is_gguf_source(model_name, str(raw_gguf_file) if raw_gguf_file is not None else None)
    )
    eff_host_ctx = device_val or (hw_info.kind if hw_info is not None else None)
    gpus_ctx = max(1, ctx.num_processes, _as_int(training.get("gpus")) or 1)
    fsdp_ctx = bool(
        ctx.fsdp_enabled
        or training.get("fsdp")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
    )
    lora_args_ctx = _as_mapping(_attr(recipe, "lora_args"))
    model_args_ctx = _as_mapping(_attr(recipe, "model_args"))
    shared_optim_ctx_findings = _collect_vllm_sharing_and_custom_optim_findings(
        kind=kind,
        distill_on_policy=on_policy_distill_flag,
        has_harness=bool(str(_attr(transform, "harness") or "").strip()),
        engine=engine,
        raw_use_vllm=raw_use_vllm_ctx,
        vllm_mode=vllm_mode,
        vllm_weight_sharing=raw_sharing_ctx,
        optim=raw_optim_ctx,
        lora_present=lora is not None,
        lora_obj=lora,
        lora_args=lora_args_ctx,
        lora_merge_aware=(
            _attr(raw_training, "lora_merge_aware")
            if _attr(raw_training, "lora_merge_aware") is not None
            else training.get("lora_merge_aware")
        ),
        init_adapter_path=_attr(transform, "init_adapter_path"),
        uni_mopd_adapters=uni_adapters,
        uni_mopd_merge_method=str(_attr(transform, "uni_mopd_merge_method") or "svd"),
        uni_mopd_target_rank=_as_int(_attr(transform, "uni_mopd_target_rank")),
        model_args=model_args_ctx,
        quantization=quantization,
        is_gguf=is_gguf_ctx,
        experts_in_4bit=(
            _attr(raw_training, "experts_in_4bit") is True
            or training.get("experts_in_4bit") is True
        ),
        dtype=raw_dtype_ctx,
        device=device_val or None,
        effective_host=eff_host_ctx,
        cc=ctx_cc,
        gpus=gpus_ctx,
        fsdp_enabled=fsdp_ctx,
        deepspeed_enabled=bool(trainer_args.get("deepspeed") or training.get("deepspeed")),
        offload_layers_on=offload_layers_active(
            _attr(raw_training, "offload_layers")
            if _attr(raw_training, "offload_layers") is not None
            else training.get("offload_layers")
        ),
        activation_offloading=bool(
            _attr(raw_training, "activation_offloading")
            or training.get("activation_offloading")
            or trainer_args.get("activation_offloading")
        ),
        route_flagged=bool(
            _attr(raw_training, "route_flagged") or training.get("route_flagged")
        ),
        qat_scheme=_attr(raw_training, "qat_scheme") or training.get("qat_scheme"),
        fp8_training=_attr(raw_training, "fp8_training") or training.get("fp8_training"),
        engram_offload=(
            _attr(raw_training, "engram_offload")
            if _attr(raw_training, "engram_offload") is not None
            else (
                training.get("engram_offload")
                if training.get("engram_offload") is not None
                else (
                    "ram"
                    if (
                        _attr(raw_training, "ple_cpu_offload") is True
                        or training.get("ple_cpu_offload") is True
                    )
                    else None
                )
            )
        ),
        chat_template=_attr(raw_training, "chat_template") or training.get("chat_template"),
        expandable_segments=(
            _attr(raw_training, "expandable_segments") is True
            or training.get("expandable_segments") is True
        ),
        compile_layers_on=engine_args.get("compile_layers", True) is not False,
        use_liger_kernel=bool(
            _attr(raw_training, "use_liger_kernel")
            or training.get("use_liger_kernel")
            or trainer_args.get("use_liger_kernel")
        ),
        cast_lm_head_to_fp32=trainer_args.get("cast_lm_head_to_fp32") is True,
        vllm_enable_sleep_mode=trainer_args.get("vllm_enable_sleep_mode") is True,
        grpo_beta=grpo_beta_ctx,
        precompute_ref_log_probs=trainer_args.get("precompute_ref_log_probs") is True,
        control_enabled=ctrl_on,
        project_conflicts=project_conflicts_ctx,
        kl_coef=kl_coef_ctx,
        adaptive_kl=adaptive_kl_ctx,
        safety_anchor=safety_anchor_ctx,
        is_vlm=bool(traits.is_vlm or _is_vlm(raw_traits_map)),
        is_moe=bool(ctx.is_moe is True or raw_traits_map.get("is_moe")),
        is_hybrid=_is_hybrid_traits(raw_traits_map),
    )
    for item in shared_optim_ctx_findings:
        findings.append(
            CompatFinding(
                rule_id=item.rule_id,
                block_a=item.block_a,
                block_b=item.block_b,
                state=item.state,
                message=item.message,
                remedy=item.remedy,
                plain=item.plain,
                remedies=item.remedies,
                blocks_run=item.blocks_run,
                auto_action=item.auto_action,
                changes_run=item.changes_run,
            )
        )

    # Rule 21e: Packed GGUF and 3-tier offload_layers preflight refusals (mirrored in
    # validate_block and validate_recipe_compatibility so `actuator validate` refuses up front
    # on every host before hardware or weight-load checks).
    gguf_file_str = str(raw_gguf_file) if raw_gguf_file is not None else None
    eff_vllm_mode = (
        vllm_mode
        if vllm_mode is not None
        else (
            trainer_args.get("vllm_mode")
            if trainer_args.get("vllm_mode") is not None
            else ("async" if kind == "mopd" else None)
        )
    )
    eff_use_vllm = _resolve_explicit_use_vllm(
        raw_use_vllm_ctx,
        trainer_args.get("use_vllm"),
        training.get("use_vllm"),
        vllm_mode=eff_vllm_mode,
        default_use_vllm=(kind == "mopd"),
    )
    turn_off_vllm_set: dict[str, Any] = {"use_vllm": False, "vllm_mode": None}
    if raw_sharing_ctx is not None and str(raw_sharing_ctx).strip().lower() not in (
        "",
        "none",
        "false",
    ):
        turn_off_vllm_set["vllm_weight_sharing"] = "none"
    offload_layers_val = (
        _attr(raw_training, "offload_layers")
        if _attr(raw_training, "offload_layers") is not None
        else training.get("offload_layers")
    )
    rollout_kv_val = (
        _attr(raw_training, "rollout_kv_cache")
        if _attr(raw_training, "rollout_kv_cache") is not None
        else training.get("rollout_kv_cache")
    )
    if rollout_kv_cache_mode(rollout_kv_val) is not None and eff_use_vllm:
        findings.append(
            CompatFinding(
                rule_id="rollout_kv_cache_vllm_incompatible",
                block_a="rollout_kv_cache",
                block_b="use_vllm",
                state="incompatible",
                message=(
                    f"`training.rollout_kv_cache: {rollout_kv_val}` applies to Hugging Face "
                    "GRPO rollouts and cannot combine with `training.use_vllm: true`."
                ),
                remedy=(
                    "Set `training.use_vllm: false` to use compressed HF rollout KV cache, "
                    "or set `training.rollout_kv_cache: none` when generating with vLLM."
                ),
                blocks_run=True,
                plain=(
                    "Compressed HF rollout KV cache cannot combine with vLLM rollouts. "
                    "Turn off vLLM or disable training.rollout_kv_cache."
                ),
                remedies=(
                    {"set": dict(turn_off_vllm_set), "label": "Turn off vLLM"},
                    {"set": {"rollout_kv_cache": "none"}, "label": "Disable rollout KV cache"},
                ),
            )
        )
    if is_gguf_ctx:
        if kind == "grpo" and offload_layers_active(offload_layers_val) and not eff_use_vllm:
            if _is_per_reward_normalization(transform, raw_training, training, trainer_args):
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_per_reward_unsupported",
                        block_a="reward_normalization:per_reward",
                        block_b="gguf:offload_layers",
                        state="incompatible",
                        message=(
                            "Streamed packed-GGUF GRPO does not support per-reward normalization "
                            "(`reward_normalization: per_reward` / `gdpo` / "
                            "`multi_objective_aggregation: normalize_then_sum`) because its "
                            "off-policy trainer sums raw rewards before group normalization."
                        ),
                        remedy=(
                            "Remove `reward_normalization: per_reward` / `normalize_then_sum` "
                            "(use `reward_normalization: group`), or use resident packed-GGUF "
                            "GRPO (`training.offload_layers: none`)."
                        ),
                        blocks_run=True,
                        plain=(
                            "Scoring each reward separately does not work with streamed packed-GGUF "
                            "GRPO. Score rewards together, or turn off layer offloading."
                        ),
                        remedies=(
                            {"set": {"reward_normalization": "group"}, "label": "Score rewards together"},
                            {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                        ),
                    )
                )
            bad_sampling_ctx = _streamed_gguf_non_neutral_sampling(
                raw_training, training, trainer_args
            )
            if bad_sampling_ctx:
                keys_str = ", ".join(f"{k}={v!r}" for k, v in sorted(bad_sampling_ctx.items()))
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_sampling_unsupported",
                        block_a="gguf:offload_layers",
                        block_b="sampling",
                        state="incompatible",
                        message=(
                            f"Streamed packed-GGUF GRPO does not support non-neutral sampling "
                            f"controls ({keys_str}) because its llama-server rollout backend "
                            "enforces temperature-only sampling (`samplers: ['temperature']`) "
                            "for exact off-policy importance-sampling logprob parity."
                        ),
                        remedy=(
                            "Remove top_k/top_p/min_p/repetition_penalty (or use neutral values: "
                            "top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0), or use "
                            "resident packed-GGUF GRPO (`training.offload_layers: none`)."
                        ),
                        blocks_run=True,
                        plain=(
                            f"Streamed packed-GGUF GRPO only supports temperature sampling and "
                            f"cannot apply {keys_str}. Remove those sampling overrides or turn off "
                            "layer offloading."
                        ),
                    )
                )
            if rollout_kv_cache_mode(rollout_kv_val) is not None:
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_rollout_kv_incompatible",
                        block_a="gguf",
                        block_b="rollout_kv_cache",
                        state="incompatible",
                        message=(
                            f"`training.rollout_kv_cache: {rollout_kv_val}` applies to Hugging Face "
                            "generate() rollouts and cannot combine with streamed packed-GGUF GRPO "
                            "(which generates via llama-server --lora stop-and-swap)."
                        ),
                        remedy="Set `training.rollout_kv_cache: none` for streamed packed-GGUF GRPO.",
                        blocks_run=True,
                        plain=(
                            "Compressed HF rollout KV cache cannot combine with streamed packed-GGUF "
                            "GRPO (which uses llama-server rollouts). Disable training.rollout_kv_cache."
                        ),
                        remedies=(
                            {"set": {"rollout_kv_cache": "none"}, "label": "Disable rollout KV cache"},
                        ),
                    )
                )
            if _has_sequential_multiturn_env(_as_mapping(transform), trainer_args=trainer_args):
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_multiturn_unsupported",
                        block_a="gguf",
                        block_b="offload_layers",
                        state="incompatible",
                        message=(
                            "Streamed packed-GGUF GRPO does not support multi-turn "
                            "`environment_factory`, `harbor:`, `openenv:`, tool-calling, or "
                            "external harness recipes."
                        ),
                        remedy=(
                            "Use resident packed-GGUF GRPO (`offload_layers: none`) or "
                            "`training.vllm_mode: async` on a 16-bit HF model."
                        ),
                        blocks_run=True,
                        plain=(
                            "Streamed packed-GGUF GRPO does not support multi-turn environments or "
                            "tools. Disable layer offloading or switch to a 16-bit model."
                        ),
                    )
                )
            if _attr(recipe, "probe_scores") is not None:
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_probe_scores_unsupported",
                        block_a="gguf:offload_layers",
                        block_b="probe_scores",
                        state="incompatible",
                        message=(
                            "Streamed packed-GGUF GRPO does not support mid-training "
                            "`probe_scores` callbacks because naive streamed HF generate() "
                            "is refused during training."
                        ),
                        remedy=(
                            "Remove `probe_scores` (end-of-run `preserve` probe packs are "
                            "scored automatically via llama-server), or set `offload_layers: none`."
                        ),
                        blocks_run=True,
                        plain=(
                            "Mid-training probe score callbacks do not work with streamed "
                            "packed-GGUF GRPO. Remove probe_scores or disable layer offloading."
                        ),
                    )
                )
            if _has_sequential_eval_selection(training, trainer_args=trainer_args):
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_eval_selection_unsupported",
                        block_a="gguf",
                        block_b="offload_layers",
                        state="incompatible",
                        message=(
                            "Streamed packed-GGUF GRPO does not support `select_best`, "
                            "`early_stop` / `early_stopping_patience`, or `load_best_model_at_end`."
                        ),
                        remedy="Remove `select_best` / `early_stop` / `load_best_model_at_end`.",
                        blocks_run=True,
                        plain=(
                            "Streamed packed-GGUF GRPO cannot combine with select_best, early_stop, "
                            "or load_best_model_at_end."
                        ),
                    )
                )
            if _has_sequential_adaptive_entropy({}, training, trainer_args):
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_adaptive_entropy_unsupported",
                        block_a="gguf",
                        block_b="offload_layers",
                        state="incompatible",
                        message=(
                            "Streamed packed-GGUF GRPO does not support adaptive entropy "
                            "(`use_adaptive_entropy`)."
                        ),
                        remedy="Use fixed `trainer_args.entropy_coef`.",
                        blocks_run=True,
                        plain=(
                            "Streamed packed-GGUF GRPO does not support adaptive entropy; use fixed "
                            "entropy_coef."
                        ),
                    )
                )
            if (
                _attr(raw_training, "route_flagged") is not None
                or training.get("route_flagged") is not None
            ):
                findings.append(
                    CompatFinding(
                        rule_id="gguf_streamed_grpo_graft_unsupported",
                        block_a="gguf",
                        block_b="route_flagged",
                        state="incompatible",
                        message=(
                            "Streamed packed-GGUF GRPO cannot combine with "
                            "`training.route_flagged` (GRAFT)."
                        ),
                        remedy="Remove `training.route_flagged` or set `training.offload_layers: none`.",
                        blocks_run=True,
                        plain="Streamed packed-GGUF GRPO cannot combine with GRAFT (route_flagged).",
                    )
                )
        if eff_use_vllm:
            findings.append(
                CompatFinding(
                    rule_id="gguf_vllm_incompatible",
                    block_a="gguf",
                    block_b="use_vllm",
                    state="incompatible",
                    message=(
                        "vLLM rollout generation (`training.use_vllm: true`) cannot combine with "
                        "a packed GGUF base model because vLLM cannot sync packed GGUF training weights."
                    ),
                    remedy=(
                        "Set `training.use_vllm: false` (and omit `training.vllm_mode`), or train "
                        "a 16-bit Hugging Face model when using vLLM."
                    ),
                    blocks_run=True,
                    plain=(
                        "vLLM rollouts cannot combine with a packed GGUF base model. "
                        "Turn off vLLM or switch to a 16-bit Hugging Face model."
                    ),
                    remedies=({"set": dict(turn_off_vllm_set), "label": "Turn off vLLM"},),
                )
            )
        is_gguf_vision = traits.is_vlm or _has_vision_dataset(
            _as_mapping(transform), dataset_columns=ctx.dataset_columns
        )
        if not is_gguf_vision and model_name:
            is_gguf_vision = inspect_model_traits(
                model_name, allow_hub=False, gguf_file=gguf_file_str
            ).has_processor
        if is_gguf_vision:
            findings.append(
                CompatFinding(
                    rule_id="gguf_vlm_incompatible",
                    block_a="gguf",
                    block_b="vision",
                    state="incompatible",
                    message=(
                        "Packed GGUF training is text-only and cannot train a vision-language "
                        "model (VLM) or image dataset."
                    ),
                    remedy=(
                        "Train vision tasks on a 16-bit Hugging Face VLM checkpoint (optionally "
                        "with 4-bit QLoRA via `quantization: nf4`), or use a text-only model and "
                        "dataset with packed GGUF."
                    ),
                    blocks_run=True,
                    plain=(
                        "Packed GGUF training only supports text models and text datasets. "
                        "Use a 16-bit Hugging Face vision model for image training."
                    ),
                )
            )
        if trainer_args.get("cast_lm_head_to_fp32") is True:
            findings.append(
                CompatFinding(
                    rule_id="gguf_cast_lm_head_fp32_incompatible",
                    block_a="gguf",
                    block_b="cast_lm_head_to_fp32",
                    state="incompatible",
                    message=(
                        "`trainer_args.cast_lm_head_to_fp32: true` cannot combine with a packed "
                        "GGUF output head because TRL replaces `ActuatorGGUFOutputHead` with "
                        "dense FP32 linear projection over packed bytes."
                    ),
                    remedy=(
                        "Remove `trainer_args.cast_lm_head_to_fp32` (packed-GGUF chunked loss "
                        "already computes logits and log-probs in FP32)."
                    ),
                    blocks_run=True,
                    plain=(
                        "FP32 output head casting cannot combine with a packed GGUF base model. "
                        "Remove cast_lm_head_to_fp32."
                    ),
                )
            )

    cpu_offload_act_val = bool(
        _attr(raw_training, "cpu_offload_activations") is True
        or training.get("cpu_offload_activations") is True
    )
    if offload_layers_active(offload_layers_val) and _is_colocated_vllm(
        eff_use_vllm, eff_vllm_mode
    ):
        findings.append(
            CompatFinding(
                rule_id="offload_layers_vllm_colocate_incompatible",
                block_a="offload_layers",
                block_b="vllm_mode:colocate",
                state="incompatible",
                message=(
                    "`training.offload_layers` cannot combine with colocated vLLM "
                    "(`training.vllm_mode: colocate`) because 3-tier layer streaming and "
                    "colocated vLLM compete for the same GPU's VRAM budget."
                ),
                remedy=(
                    "Set `training.vllm_mode: server` or `training.vllm_mode: async` on a "
                    "separate GPU, set `training.use_vllm: false`, or disable "
                    "`training.offload_layers` (`none`)."
                ),
                blocks_run=True,
                plain=(
                    "3-tier layer offloading cannot run alongside colocated vLLM on the same GPU. "
                    "Move vLLM to a separate GPU (server/async), turn off vLLM, or disable layer offloading."
                ),
                remedies=(
                    {"set": dict(turn_off_vllm_set), "label": "Turn off vLLM"},
                    {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                ),
            )
        )
    if offload_layers_active(offload_layers_val) and is_sequential_vllm(
        eff_vllm_mode, use_vllm=eff_use_vllm
    ):
        findings.append(
            CompatFinding(
                rule_id="offload_layers_vllm_sequential_incompatible",
                block_a="offload_layers",
                block_b="vllm_mode:sequential",
                state="incompatible",
                message=(
                    "`training.offload_layers` cannot combine with sequential vLLM "
                    "(`training.vllm_mode: sequential`) because 3-tier layer streaming "
                    "pause/resume is not yet supported with stop-and-swap vLLM."
                ),
                remedy=(
                    "Set `training.offload_layers: none` with `training.vllm_mode: sequential`, "
                    "or set `training.use_vllm: false`."
                ),
                blocks_run=True,
                plain=(
                    "3-tier layer offloading cannot yet combine with sequential stop-and-swap "
                    "vLLM. Disable layer offloading or turn off vLLM."
                ),
                remedies=(
                    {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                    {"set": dict(turn_off_vllm_set), "label": "Turn off vLLM"},
                ),
            )
        )
    if cpu_offload_act_val and offload_layers_active(offload_layers_val):
        findings.append(
            CompatFinding(
                rule_id="cpu_offload_activations_offload_layers_incompatible",
                block_a="cpu_offload_activations",
                block_b="offload_layers",
                state="incompatible",
                message=(
                    "`training.cpu_offload_activations` cannot combine with "
                    "`training.offload_layers` because 3-tier layer streaming manages its "
                    "own layer-boundary checkpointing."
                ),
                remedy=(
                    "Disable `training.cpu_offload_activations` (`false`) or disable "
                    "`training.offload_layers` (`none`)."
                ),
                blocks_run=True,
                plain=(
                    "CPU activation offloading cannot run alongside 3-tier layer offloading. "
                    "Turn off either CPU activation offloading or layer offloading."
                ),
                remedies=(
                    {"set": {"cpu_offload_activations": False}, "label": "Disable CPU activation offloading"},
                    {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                ),
            )
        )
    if cpu_offload_act_val and _explicit_use_reentrant_true(training, trainer_args):
        findings.append(
            CompatFinding(
                rule_id="cpu_offload_activations_reentrant_incompatible",
                block_a="cpu_offload_activations",
                block_b="use_reentrant",
                state="incompatible",
                message=(
                    "`training.cpu_offload_activations` requires non-reentrant gradient "
                    "checkpointing (`use_reentrant: false`) and cannot combine with "
                    "explicit `gradient_checkpointing_kwargs.use_reentrant: true`."
                ),
                remedy=(
                    "Remove `use_reentrant: true` (Actuator auto-forces "
                    "`use_reentrant: false`) or disable `training.cpu_offload_activations`."
                ),
                blocks_run=True,
                plain=(
                    "CPU activation offloading requires non-reentrant gradient checkpointing. "
                    "Remove use_reentrant: true or turn off CPU activation offloading."
                ),
                remedies=(
                    {"set": {"cpu_offload_activations": False}, "label": "Disable CPU activation offloading"},
                ),
            )
        )

    vocab_adapt_chk = _attr(recipe, "vocab_adapt")
    if vocab_adapt_chk is not None:
        raw_exp_chk = _attr(recipe, "export")
        exp_fmt_chk = (
            _attr(recipe, "export_mode")
            or _attr(raw_exp_chk, "format")
            or ("bundle" if kind == "cartridge" else "adapter")
        )
        ctx_traits = ctx.model_traits
        ctx_traits_map = (
            _as_mapping(ctx_traits)
            if isinstance(ctx_traits, Mapping)
            else {
                "has_ple": bool(getattr(ctx_traits, "has_ple", False)),
                "ple_ngram_size": getattr(ctx_traits, "ple_ngram_size", None),
                "artifact_kind": getattr(ctx_traits, "artifact_kind", None),
            }
            if ctx_traits is not None
            else {}
        )
        if not ctx_traits_map and model_name:
            inspected_va = inspect_model_traits(
                model_name, allow_hub=False, gguf_file=gguf_file_str
            )
            ctx_traits_map = {
                "has_ple": bool(inspected_va.has_ple),
                "ple_ngram_size": inspected_va.ple_ngram_size,
                "artifact_kind": inspected_va.artifact_kind,
            }
        va_cart_raw = _attr(transform, "cartridge") or _attr(recipe, "cartridge") or ctx_traits_map.get("cartridge")
        va_cart_fp = (
            ctx_traits_map.get("cartridge_tokenizer_fingerprint")
            or _read_cartridge_tokenizer_fingerprint(va_cart_raw)
        )
        va_tok_src = _attr(recipe, "tokenizer") or model_name
        va_gpus_chk = max(
            int(ctx.num_processes or 1),
            int(_as_int(training.get("gpus") or _attr(recipe, "gpus")) or 1),
        )
        va_eval_chk = _as_mapping(_attr(recipe, "evaluation"))
        va_canary_chk = va_eval_chk.get("canary") or ()
        va_canary_chk_set = (
            {str(va_canary_chk).strip().lower()}
            if isinstance(va_canary_chk, str)
            else {str(c).strip().lower() for c in va_canary_chk}
            if isinstance(va_canary_chk, Sequence)
            else set()
        )
        va_lora_chk = _attr(recipe, "lora")
        for code, block_b, msg, rem, _facts in _collect_vocab_adapt_findings(
            vocab_adapt=vocab_adapt_chk,
            is_gguf=bool(is_gguf_ctx or ctx_traits_map.get("artifact_kind") == "gguf"),
            engine=engine,
            quantization=quantization,
            gpus=va_gpus_chk,
            fsdp_enabled=bool(ctx.fsdp_enabled),
            distributed=bool(training.get("distributed")),
            export_mode=str(exp_fmt_chk),
            has_hashed_ple=bool(ctx_traits_map.get("has_ple") or ctx_traits_map.get("has_hashed_ple")),
            ple_ngram_size=ctx_traits_map.get("ple_ngram_size"),
            use_vllm=bool(eff_use_vllm),
            vllm_mode=str(eff_vllm_mode) if eff_vllm_mode is not None else None,
            transform_kind=kind,
            teacher_model_kind=_attr(transform, "teacher_model_kind") or training.get("teacher_model_kind"),
            distill_teacher_source=_attr(transform, "distill_teacher_source") or training.get("distill_teacher_source"),
            cartridge_present=bool(va_cart_raw is not None or kind == "cartridge"),
            cartridge_tokenizer_fingerprint=va_cart_fp,
            adapted_tokenizer_fingerprint=ctx_traits_map.get("adapted_tokenizer_fingerprint"),
            after_stage=ctx_traits_map.get("after_stage"),
            has_prior_train=bool(ctx_traits_map.get("has_prior_train")),
            tokenizer_source=str(va_tok_src) if va_tok_src else None,
            tokenizer_type=ctx_traits_map.get("tokenizer_type"),
            init_adapter_path=_attr(transform, "init_adapter_path"),
            safety_audit=bool(
                _attr(recipe, "safety_audit")
                or va_eval_chk.get("safety_audit")
                or ("safety" in va_canary_chk_set)
            ),
            epistemic=bool(
                _attr(recipe, "epistemic")
                or va_eval_chk.get("epistemic")
                or ("science" in va_canary_chk_set)
            ),
            has_lora=va_lora_chk is not None and va_lora_chk is not False,
            optim=training.get("optim"),
            route_flagged=bool(_attr(raw_training, "route_flagged") or training.get("route_flagged")),
        ):
            findings.append(
                CompatFinding(
                    rule_id=code,
                    block_a="vocab_adapt",
                    block_b=block_b,
                    state="incompatible",
                    message=msg,
                    remedy=rem,
                    blocks_run=True,
                    plain=msg,
                )
            )

    # Rule 22: the canonical stage order (an ordering note, never shown).
    stages = resolve_stage_order(recipe, context=ctx)
    if len(stages) >= 2:
        findings.append(
            CompatFinding(
                rule_id="canonical_stage_order",
                block_a=stages[0],
                block_b=stages[-1],
                state="ordered",
                message="Stages run in order: " + " -> ".join(stages) + ".",
                stage_order=stages,
                auto_action="enforce_canonical_stage_order",
                plain="Steps run in order: " + ", then ".join(STAGE_LABELS[s].lower() for s in stages) + ".",
            )
        )

    return CompatReport(findings=tuple(findings))
