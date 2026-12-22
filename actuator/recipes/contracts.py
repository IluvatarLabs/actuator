"""Acyclic leaf contracts, compatibility report types, and lazy block executor registry.

Pure stdlib and Pydantic leaf module with zero imports from ``schema``, ``compat``,
``pipeline``, ``sequence``, ``train``, ``torch``, ``transformers``, ``trl``, or
``actuator.server``.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from actuator.recipes._contracts_specs import (
    _BLOCK_ALIASES as _BLOCK_ALIASES,
    BLOCK_SPECS,
    BlockSpec,
)

__all__ = [
    "BARE_EXPORT_ARTIFACT_ORDER",
    "BLOCKS",
    "BLOCK_SPECS",
    "CANONICAL_STAGE_ORDER",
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
    "UNAVAILABLE_BLOCKS",
    "UNAVAILABLE_STAGE_KINDS",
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
    "get_block_executor",
    "has_block_executor",
    "register_block",
    "registered_block_kinds",
    "unregister_block",
]

ArtifactKind = Literal[
    "hf-16bit",
    "peft-adapter",
    "gguf",
    "compressed-tensors",
    "mlx",
    "torchao",
    "decision-bundle",
    "router-bundle",
    "cartridge-bundle",
    "reward-head-bundle",
    "serving-kit",
]
CompatState = Literal["compatible", "ordered", "degraded", "incompatible"]
CompatLevel = Literal["incompatible", "ordered", "degraded", "compatible"]
CompatibilityState = Literal["compatible", "ordered", "degraded", "incompatible"]

_STATE_RANK: dict[CompatState, int] = {
    "compatible": 0,
    "ordered": 1,
    "degraded": 2,
    "incompatible": 3,
}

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
CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "train",
    "surgery_or_condition",
    "merge_adapter",
    "pre_ptq_structural",
    "quantize_and_package",
    "verify",
)
STAGE_DESCRIPTIONS: dict[str, str] = {
    "train": (
        "Fine-tune, RL, safe SFT, circuit breaker, or QAT (optional hooks: zclip, fused KL, "
        "A-GEM, safety anchor)"
    ),
    "surgery_or_condition": (
        "Directional surgery, over-refusal calibration, or steer bake plus optional "
        "post-surgery healing"
    ),
    "merge_adapter": "Merge a LoRA adapter onto its 16-bit base checkpoint",
    "pre_ptq_structural": (
        "Pre-PTQ transforms in strict sub-order: offline weight rotation, 16-bit GGUF "
        "conversion and imatrix calibration, then MoE expert pruning or stock-safe MLP width "
        "slicing with imatrix subsetting"
    ),
    "quantize_and_package": (
        "Post-training quantization (GGUF, vLLM, TorchAO, or MLX) and KV-cache calibration, "
        "followed by Rule-P BPE vocabulary trimming"
    ),
    "verify": (
        "Paired Verdict, behavioral diff, safety/science checks, and quantized/agent "
        "verification on the actual final artifact"
    ),
}

GGUF_DROPS_OUTPUT: frozenset[str] = frozenset(
    {"GemmaForCausalLM", "Gemma2ForCausalLM", "GraniteSwitchForCausalLM"}
)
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
MLX_FIXED_MODES: dict[str, tuple[int, int]] = {"mxfp4": (32, 4), "nvfp4": (16, 4), "mxfp8": (32, 8)}
MLX_QUANT_PREDICATES: frozenset[str] = frozenset(
    {"mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"}
)
TORCHAO_SCHEMES: frozenset[str] = frozenset(
    {"int4", "int8", "fp8-fp8", "nvfp4", "mxfp4", "mxfp8", "cactus"}
)
TORCHAO_UNSUPPORTED: frozenset[str] = frozenset({"fp8-int4", "int8-int4", "phone-deployment"})
STE_QAT_SCHEMES: frozenset[str] = frozenset({"ste-1.58", "ste-2bit"})
STOCK_ARRAY_FFN_ARCHS: frozenset[str] = frozenset(
    {"llama", "llama4", "deci", "gemma3n", "hunyuan_dense"}
)

_HYBRID_MODEL_TYPE_TOKENS: frozenset[str] = frozenset(
    {
        "bamba",
        "falcon_h1",
        "falcon_mamba",
        "granite_hybrid",
        "granitemoehybrid",
        "hybrid",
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
BARE_EXPORT_ARTIFACT_ORDER: tuple[str, ...] = (
    "decision_bundle",
    "router_bundle",
    "reward_head_bundle",
    "cartridge_bundle",
    "gguf",
    "vllm",
    "mlx",
    "torchao",
    "lora_gguf",
    "merged",
    "adapter",
    "serving_kit",
    "bundle",
)
_ALL_HOSTS: frozenset[str] = frozenset({"linux", "darwin", "windows"})
UNAVAILABLE_STAGE_KINDS: frozenset[str] = frozenset()
UNAVAILABLE_BLOCKS: frozenset[str] = frozenset()
_STAGE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_STAGE_ORDER)}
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
_FINE_RANK: dict[str, int] = {
    "convert": -1,
    "rotate": 0,
    "prune_experts": 0,
    "slice_mlp": 1,
    "drop_subblocks": 2,
    "gguf_convert": 0,
    "imatrix": 1,
}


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


def _blk(
    name: str, accepts: Sequence[ArtifactKind], emits: ArtifactKind, **kw: Any
) -> BlockContract:
    return BlockContract(name=name, accepts=frozenset(accepts), emits=emits, **kw)


BLOCKS: dict[str, BlockContract] = {
    "train": _blk(
        "train", ("hf-16bit", "peft-adapter", "gguf"), "peft-adapter", requires_unblocked_gate=False
    ),
    "merge": _blk("merge", ("hf-16bit", "peft-adapter"), "hf-16bit"),
    "surgery": _blk("surgery", ("hf-16bit", "peft-adapter"), "hf-16bit"),
    "convert": _blk("convert", ("hf-16bit",), "hf-16bit", invalidates_basis=True),
    "rotate": _blk("rotate", ("hf-16bit",), "hf-16bit", invalidates_basis=True),
    "prune": _blk("prune", ("hf-16bit",), "hf-16bit", changes_expert_count=True),
    "prune_gguf": _blk("prune_gguf", ("gguf",), "gguf", changes_expert_count=True),
    "slice_mlp": _blk("slice_mlp", ("gguf",), "gguf"),
    "trim_vocab": _blk("trim_vocab", ("gguf",), "gguf"),
    "export-gguf": _blk("export-gguf", ("hf-16bit",), "gguf", allowed_kv_dtypes=GGUF_KV_DTYPES),
    "export-lora-gguf": _blk("export-lora-gguf", ("peft-adapter",), "gguf"),
    "export-vllm": _blk(
        "export-vllm", ("hf-16bit",), "compressed-tensors", allowed_kv_dtypes=VLLM_KV_DTYPES
    ),
    "kernel_opt": _blk(
        "kernel_opt", ("hf-16bit", "peft-adapter"), "hf-16bit", requires_unblocked_gate=False
    ),
    "export-kernel-kit": _blk(
        "export-kernel-kit",
        ("hf-16bit", "peft-adapter"),
        "compressed-tensors",
        requires_unblocked_gate=False,
    ),
    "export-mlx": _blk(
        "export-mlx",
        ("hf-16bit",),
        "mlx",
        allowed_hosts=frozenset({"darwin-arm64"}),
        allowed_kv_dtypes=MLX_KV_DTYPES,
    ),
    "export-torchao": _blk(
        "export-torchao", ("hf-16bit",), "torchao", allowed_hosts=frozenset({"linux-x86_64"})
    ),
    "recover-eora": _blk("recover-eora", ("compressed-tensors",), "peft-adapter"),
    "soft_prompt_compose": _blk(
        "soft_prompt_compose",
        ("cartridge-bundle", "hf-16bit"),
        "cartridge-bundle",
        requires_unblocked_gate=False,
    ),
    "vocab_adapt": _blk("vocab_adapt", ("hf-16bit",), "hf-16bit", requires_unblocked_gate=False),
    "eval-quantized": _blk(
        "eval-quantized",
        ("gguf", "compressed-tensors", "mlx", "torchao", "hf-16bit", "peft-adapter"),
        "hf-16bit",
        requires_unblocked_gate=False,
        allowed_kv_dtypes=GGUF_KV_DTYPES | VLLM_KV_DTYPES | MLX_KV_DTYPES,
    ),
}


_BLOCK_EXECUTORS: dict[str, Callable[..., Any] | str] = {}


def register_block(kind: str, executor: Callable[..., Any] | str, *, replace: bool = False) -> None:
    """Register a callable or ``'module.path:attr'`` lazy import path for a block ``kind``."""
    key = str(kind or "").strip()
    if not key:
        raise ValueError("block kind must be a non-empty string")
    if isinstance(executor, str):
        if ":" not in executor or not all(part.strip() for part in executor.split(":", 1)):
            raise ValueError(
                f"lazy block executor path must be 'module.path:attr', got {executor!r}"
            )
    elif not callable(executor):
        raise TypeError(
            (
                "block executor must be callable or 'module:attr' string, got "
                f"{type(executor).__name__}"
            )
        )
    if key in _BLOCK_EXECUTORS and not replace:
        raise ValueError(f"block executor for {key!r} is already registered")
    _BLOCK_EXECUTORS[key] = executor


def has_block_executor(kind: str) -> bool:
    return str(kind or "").strip() in _BLOCK_EXECUTORS


def registered_block_kinds() -> tuple[str, ...]:
    return tuple(sorted(_BLOCK_EXECUTORS))


def unregister_block(kind: str) -> None:
    _BLOCK_EXECUTORS.pop(str(kind or "").strip(), None)


def get_block_executor(kind: str) -> Callable[..., Any]:
    """Resolve and return the callable executor for ``kind``, importing lazy paths on demand."""
    key = str(kind or "").strip()
    if key not in _BLOCK_EXECUTORS:
        raise KeyError(f"no block executor registered for {key!r}")
    entry = _BLOCK_EXECUTORS[key]
    if callable(entry):
        return entry
    mod_name, attr_name = (part.strip() for part in entry.split(":", 1))
    fn = getattr(importlib.import_module(mod_name), attr_name)
    if not callable(fn):
        raise TypeError(f"resolved block executor {entry!r} is not callable")
    _BLOCK_EXECUTORS[key] = fn
    return fn


@dataclass(frozen=True)
class _RuleHit:
    """Internal normalized rule finding projected to any public compatibility report type."""

    code: str
    block_a: str
    block_b: str
    state: CompatState
    message: str
    remedy: str = ""
    plain: str = ""
    remedies: tuple[Mapping[str, Any], ...] = ()
    blocks: tuple[str, ...] = ()
    facts: Mapping[str, Any] = field(default_factory=dict)
    blocks_run: bool | None = None
    auto_action: str | None = None
    changes_run: bool = False
    overridable: bool = False
    spec_label: str | None = None
    block_issue_code: str | None = None
    recipe_compat_code: str | None = None

    @property
    def is_blocking(self) -> bool:
        return (self.state == "incompatible") if self.blocks_run is None else self.blocks_run


def _rule_hit(
    code: str,
    block_a: str,
    block_b: str,
    message: str,
    remedy: str = "",
    *,
    state: CompatState = "incompatible",
    **kw: Any,
) -> _RuleHit:
    return _RuleHit(
        code=code,
        block_a=block_a,
        block_b=block_b,
        state=state,
        message=message,
        remedy=remedy,
        **kw,
    )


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
    """One compatibility, safety-guard, or stage-ordering finding."""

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
        return {
            "rule_id": self.rule_id,
            "block_a": self.block_a,
            "block_b": self.block_b,
            "state": self.state,
            "message": self.message,
            "remedy": self.remedy,
            "plain": self.plain,
            "remedies": [dict(r) for r in self.remedies],
            "stage_order": list(self.stage_order) if self.stage_order is not None else None,
            "blocks_run": self.blocks_run,
            "auto_action": self.auto_action,
            "changes_run": self.changes_run,
        }


@dataclass(frozen=True)
class CompatContext:
    """Host and data facts the checks read beside a single-stage recipe."""

    docker_available: bool | None = None
    is_moe: bool | None = None
    dataset_columns: Sequence[str] | None = None
    allow_high_lr: bool = False
    fsdp_enabled: bool = False
    num_processes: int = 1
    hardware: Any = None
    model_traits: Any = None


def worst_state(issues: Sequence[CompatIssue]) -> CompatState:
    return max((i.state for i in issues), key=lambda s: _STATE_RANK[s], default="compatible")


@dataclass(frozen=True)
class CompatReport:
    """Aggregate compatibility verdict for one block, a sequence, or a single recipe."""

    state: CompatState | None = None
    issues: tuple[CompatIssue, ...] = ()
    findings: tuple[CompatFinding, ...] = ()

    def __post_init__(self) -> None:
        if self.state is None:
            inferred = (
                worst_state(self.issues)
                if self.issues
                else max(
                    (f.state for f in self.findings),
                    key=lambda s: _STATE_RANK[s],
                    default="compatible",
                )
            )
            object.__setattr__(self, "state", inferred)

    def _by_state(self, s: CompatState) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.state == s)

    incompatible = property(lambda self: self._by_state("incompatible"))
    degraded = property(lambda self: self._by_state("degraded"))
    ordered = property(lambda self: self._by_state("ordered"))
    compatible = property(lambda self: self._by_state("compatible"))
    blocking = property(lambda self: tuple(f for f in self.findings if f.blocks_run))
    blocking_issues = property(
        lambda self: tuple(i for i in self.issues if i.state == "incompatible")
    )
    ok = property(
        lambda self: (
            (self.state != "incompatible" and not self.blocking)
            if (self.issues or not self.findings)
            else (not self.blocking)
        )
    )

    def as_dict(self) -> dict[str, Any]:
        return {"state": self.state, "ok": self.ok, "issues": [i.as_dict() for i in self.issues]}

    def raise_if_incompatible(self) -> None:
        if self.ok:
            return
        from actuator.errors import CODES, ActuatorRefusal

        blocking_issues = list(self.blocking_issues)
        if blocking_issues:
            primary = blocking_issues[0]
            code = primary.code if primary.code in CODES else "refused"
            lines = [f"[{i.block}] {i.message} Remedy: {i.remedy}" for i in blocking_issues]
            remedies = [{"command": i.remedy} for i in blocking_issues if i.remedy]
            facts = {
                "compat_state": self.state,
                "primary_code": primary.code,
                "block": primary.block,
                **primary.facts,
                "issues": [i.as_dict() for i in blocking_issues],
            }
            raise ActuatorRefusal(
                "\n".join(lines) + "\nNothing was run.", code=code, facts=facts, remedies=remedies
            )
        parts = self.refusal_parts()
        if parts is not None:
            raise ActuatorRefusal(parts[0], code="incompatible", facts=parts[1], remedies=parts[2])

    def visible(self) -> tuple[CompatFinding, ...]:
        return tuple(
            f
            for f in self.findings
            if f.blocks_run or f.state in ("incompatible", "degraded") or f.changes_run
        )

    def notes(self) -> list[str]:
        return [
            f"{f.message} {f.remedy}" if f.remedy else f.message
            for f in self.visible()
            if not f.blocks_run
        ]

    def refusal_parts(self) -> tuple[str, dict[str, Any], list[dict[str, Any]]] | None:
        blocking = self.blocking
        if not blocking:
            return None
        lines = [f"{f.message} {f.remedy}" if f.remedy else f.message for f in blocking]
        remedies: list[dict[str, Any]] = []
        for f in blocking:
            for r in f.remedies:
                item = dict(r)
                if item not in remedies:
                    remedies.append(item)
        facts = {
            "plain": " ".join(f.plain for f in blocking if f.plain),
            "findings": [
                {"rule_id": f.rule_id, "plain": f.plain, "message": f.message} for f in blocking
            ],
        }
        return "\n".join(lines) + "\nNothing was run.", facts, remedies

    def _effective_findings(self) -> tuple[CompatFinding, ...]:
        if self.findings or not self.issues:
            return self.findings
        return tuple(
            CompatFinding(
                rule_id=i.code,
                block_a=i.block,
                block_b=i.block,
                state=i.state,
                message=i.message,
                remedy=i.remedy or None,
                blocks_run=(i.state == "incompatible"),
                plain=i.message,
                remedies=({"command": i.remedy},) if i.remedy else (),
            )
            for i in self.issues
        )

    def to_dict(self) -> dict[str, Any]:
        eff = self._effective_findings()
        vis = (
            self.visible()
            if self.findings
            else tuple(
                f
                for f in eff
                if f.blocks_run or f.state in ("incompatible", "degraded") or f.changes_run
            )
        )
        ic = {
            lvl: sum(1 for i in self.issues if i.state == lvl)
            for lvl in ("incompatible", "degraded", "ordered", "compatible")
        }
        return {
            "ok": self.ok,
            "state": self.state,
            "blocking_count": len(self.blocking) + len(self.blocking_issues),
            "counts": {
                k: len(self._by_state(k)) + ic[k]
                for k in ("incompatible", "degraded", "ordered", "compatible")
            },
            "stage_order": list(STAGE_ORDER),
            "findings": [f.to_dict() for f in eff],
            "visible": [f.to_dict() for f in vis],
            **({"issues": [i.as_dict() for i in self.issues]} if self.issues else {}),
        }


@dataclass(frozen=True)
class CompatibilityFinding:
    """One compatibility, ordering, or degradation finding from transform-chain/export checks."""

    state: CompatibilityState
    blocks: tuple[str, ...]
    code: str
    message: str
    remedy: str
    stage_order: tuple[str, ...] | None = None
    enforced_blocking: bool | None = None

    @property
    def is_blocking(self) -> bool:
        return (
            self.enforced_blocking
            if self.enforced_blocking is not None
            else self.state in ("incompatible", "ordered")
        )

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
    """Structured compatibility validation outcome for transform chains, recipes, and exports."""

    findings: tuple[CompatibilityFinding, ...]
    canonical_order: tuple[str, ...]
    ok: bool
    blocking: tuple[CompatibilityFinding, ...]
    warnings: tuple[CompatibilityFinding, ...]

    @property
    def state(self) -> CompatibilityState:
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
            "blocking_count": len(self.blocking),
            "canonical_order": list(self.canonical_order),
            "findings": [f.as_dict() for f in self.findings],
            "blocking": [f.as_dict() for f in self.blocking],
            "warnings": [f.as_dict() for f in self.warnings],
        }

    def to_dict(self) -> dict[str, Any]:
        return self.as_dict()

    def raise_if_blocked(self) -> None:
        if not self.blocking:
            return
        from actuator.errors import ActuatorRefusal

        lines = [
            f"{i.message} Remedy: {i.remedy}" if i.remedy else i.message for i in self.blocking
        ]
        msg = (
            lines[0]
            if len(lines) == 1
            else f"{len(lines)} compatibility problems:\n" + "\n".join(f"- {ln}" for ln in lines)
        )
        facts = {
            "codes": [i.code for i in self.blocking],
            "canonical_order": list(self.canonical_order),
            "findings": [i.as_dict() for i in self.blocking],
        }
        remedies = tuple({"hint": i.remedy, "code": i.code} for i in self.blocking if i.remedy)
        raise ActuatorRefusal(msg, code="refused", facts=facts, remedies=remedies)


def build_compatibility_report(
    findings: list[CompatibilityFinding],
    canonical_order: tuple[str, ...],
    *,
    clean_blocks: tuple[str, ...] = (),
) -> CompatibilityReport:
    blocking = tuple(i for i in findings if i.is_blocking)
    warnings = tuple(i for i in findings if i.state == "degraded")
    all_findings = list(findings) or [
        CompatibilityFinding(
            state="compatible",
            blocks=clean_blocks or canonical_order,
            code="compatible",
            message="All requested blocks and settings are compatible in canonical stage order.",
            remedy="",
            stage_order=canonical_order or None,
            enforced_blocking=False,
        )
    ]
    return CompatibilityReport(
        findings=tuple(all_findings),
        canonical_order=canonical_order,
        ok=not blocking,
        blocking=blocking,
        warnings=warnings,
    )


class _StrictContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HarnessCompatFinding(_StrictContractModel):
    """Single deterministic finding emitted by pipeline compatibility checks."""

    level: CompatLevel
    code: str = Field(min_length=1)
    block_a: str = Field(min_length=1)
    block_b: str = Field(min_length=1)
    stage_ids: tuple[str, ...] = ()
    message: str = Field(min_length=1)
    remedy: str = ""
    overridable: bool = False
    spec_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "block_a": self.block_a,
            "block_b": self.block_b,
            "stage_ids": list(self.stage_ids),
            "message": self.message,
            "remedy": self.remedy,
            "overridable": self.overridable,
            **({"spec_label": self.spec_label} if self.spec_label else {}),
        }


class HarnessCompatReport(_StrictContractModel):
    """Aggregate compatibility report across a multi-step pipeline or harness check."""

    findings: tuple[HarnessCompatFinding, ...] = ()

    def _by_level(self, lvl: CompatLevel) -> tuple[HarnessCompatFinding, ...]:
        return tuple(f for f in self.findings if f.level == lvl)

    ok = property(lambda self: not any(f.level == "incompatible" for f in self.findings))
    incompatible = property(lambda self: self._by_level("incompatible"))
    ordered = property(lambda self: self._by_level("ordered"))
    degraded = property(lambda self: self._by_level("degraded"))
    compatible = property(lambda self: self._by_level("compatible"))
    blocking = property(lambda self: self.incompatible)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "blocking_count": len(self.incompatible),
            "counts": {
                k: len(self._by_level(k))
                for k in ("incompatible", "ordered", "degraded", "compatible")
            },
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary_lines(self) -> list[str]:
        return [
            (
                f"[{f.level.upper()}] ({f.code}) {f.message}"
                f"{f' Remedy: {f.remedy}' if f.remedy else ''}"
            )
            for f in self.findings
        ]
