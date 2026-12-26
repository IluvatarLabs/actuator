"""What a check of a recipe reports, and the facts about formats that several modules share."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from actuator.errors import ActuatorRefusal

CompatState = Literal["compatible", "ordered", "degraded", "incompatible"]
_STATES: tuple[CompatState, ...] = ("incompatible", "ordered", "degraded", "compatible")

GGUF_DROPS_OUTPUT = frozenset({"GemmaForCausalLM", "Gemma2ForCausalLM", "GraniteSwitchForCausalLM"})
GGUF_UNQUANTIZED_KV = frozenset({"f32", "f16", "bf16"})
GGUF_K_QUANT_RE = re.compile(r"^q[2-6]_k(?:_[sml])?$", re.IGNORECASE)
MLX_AWQ_MODEL_TYPES = frozenset(
    {"llama", "mistral", "ministral3", "mistral3", "llava", "qwen2", "qwen3"}
    | {"gemma3_text", "gemma3", "deepseek_v2"}
)
MLX_FIXED_MODES = {"mxfp4": (32, 4), "nvfp4": (16, 4), "mxfp8": (32, 8)}
MLX_QUANT_PREDICATES = frozenset({"mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"})
VLLM_SCHEMES = frozenset(
    {"FP8", "FP8_BLOCK", "FP8_DYNAMIC", "MXFP4", "NVFP4", "W4A16", "W4A16_ASYM", "W4A16_SYM"}
    | {"W4A4", "W8A16", "W8A8"}
)
STE_QAT_SCHEMES = frozenset({"ste-1.58", "ste-2bit"})
STOCK_ARRAY_FFN_ARCHS = frozenset({"llama", "llama4", "deci", "gemma3n", "hunyuan_dense"})
_HYBRID_MODEL_TYPE_TOKENS = frozenset(
    {"bamba", "falcon_h1", "falcon_mamba", "granite_hybrid", "granitemoehybrid", "hybrid", "jamba"}
    | {"lfm2", "mamba", "mamba2", "minimax", "nemotron_h", "qwen3_5", "qwen3_5_text", "qwen3_next"}
    | {"recurrent_gemma", "rwkv", "zamba", "zamba2"}
)
BUNDLES = ("decision_bundle", "router_bundle", "cartridge_bundle", "reward_head_bundle")
PACKED = ("gguf", "torchao", "vllm", "mlx")
WEIGHTS = ("adapter", "lora_gguf", "merged", *PACKED)
# What a bundle packs when its inputs name nothing or only verdicts: the newest of the first of these
# groups that the pipeline made.
BUNDLE_PACKS: tuple[tuple[str, ...], ...] = (BUNDLES, WEIGHTS, ("harness_patch",))
# What an ``export`` step can make each format of: any, of a file that is in it already.
EXPORT_READS = {kind: ("merged", kind) for kind in PACKED}
EXPORT_READS |= {"adapter": ("adapter",), "lora_gguf": ("lora_gguf",), "merged": WEIGHTS[:3]}


@dataclass(frozen=True)
class CompatFinding:
    """One thing that is wrong with a request, or worth knowing about it.

    ``message`` says what in plain words and ``remedy`` what to change; ``remedies`` are the changes
    Studio offers as buttons. ``block`` is what the finding is about and ``other`` what it clashes
    with. ``stage_ids`` are the steps it names.
    """

    code: str
    state: CompatState = "incompatible"
    message: str = ""
    remedy: str = ""
    remedies: tuple[Mapping[str, Any], ...] = ()
    facts: Mapping[str, Any] = field(default_factory=dict)
    block: str = ""
    other: str = ""
    stage_ids: tuple[str, ...] = ()
    blocks_run: bool | None = None
    stage_order: tuple[str, ...] | None = None

    @property
    def blocks(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(b for b in (self.block, self.other) if b))

    @property
    def enforced_blocking(self) -> bool | None:
        return self.blocks_run

    @property
    def is_blocking(self) -> bool:
        if self.blocks_run is not None:
            return self.blocks_run
        return self.state in ("incompatible", "ordered")

    @property
    def sentence(self) -> str:
        """The message, with the step it is about where it does not say so, and the remedy."""
        named = (re.search(rf"(?<!\w){re.escape(s)}(?!\w)", self.message) for s in self.stage_ids)
        about = f"[{', '.join(self.stage_ids)}] " if self.stage_ids and not any(named) else ""
        return f"{about}{self.message} {self.remedy}".strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "state": self.state,
            "block": self.block,
            "other": self.other,
            "blocks": list(self.blocks),
            "message": self.message,
            "remedy": self.remedy or None,
            "remedies": [dict(remedy) for remedy in self.remedies],
            "facts": dict(self.facts),
            "stage_ids": list(self.stage_ids),
            "stage_order": list(self.stage_order) if self.stage_order is not None else None,
            "blocks_run": self.is_blocking,
            "blocking": self.is_blocking,
        }

    as_dict = to_dict


@dataclass(frozen=True)
class CompatReport:
    """Every finding of one check, the order its steps run in, and the recipes that train."""

    findings: tuple[CompatFinding, ...] = ()
    canonical_order: tuple[str, ...] = ()
    recipes: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def state(self) -> CompatState:
        found = {f.state for f in self.findings}
        return next((state for state in _STATES if state in found), "compatible")

    @property
    def blocking(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.is_blocking)

    @property
    def notes(self) -> tuple[CompatFinding, ...]:
        """What does not stop the run."""
        return tuple(f for f in self.findings if not f.is_blocking)

    @property
    def warnings(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.state == "degraded")

    @property
    def ok(self) -> bool:
        return not self.blocking

    def to_dict(self) -> dict[str, Any]:
        states = [f.state for f in self.findings]
        return {
            "ok": self.ok,
            "state": self.state,
            "counts": {state: states.count(state) for state in _STATES},
            "canonical_order": list(self.canonical_order),
            "findings": [f.to_dict() for f in self.findings],
            "blocking": [f.to_dict() for f in self.blocking],
            "warnings": [f.to_dict() for f in self.warnings],
        }

    as_dict = to_dict

    def raise_if_incompatible(self, error: type[ActuatorRefusal] = ActuatorRefusal) -> None:
        """Refuse the run with everything that blocks it, and the fixes for it."""
        if self.ok:
            return
        blocking = self.blocking
        first = blocking[0]
        facts = {
            "block": first.block,
            **first.facts,
            "compat_state": self.state,
            "canonical_order": list(self.canonical_order),
            "findings": [f.to_dict() for f in blocking],
        }
        fixes = [dict(remedy) for f in blocking for remedy in f.remedies]
        raise error(
            "\n".join([*(f.sentence for f in blocking), "Nothing was run."]),
            code=first.code,
            facts=facts,
            remedies=[fix for at, fix in enumerate(fixes) if fix not in fixes[:at]],
        )

    raise_if_blocked = raise_if_incompatible


def refuse(
    code: str, message: str, remedy: str, *fixes: Mapping[str, Any], **facts: Any
) -> CompatFinding:
    """What stops a run. ``fixes`` are the changes Studio offers as buttons."""
    return CompatFinding(code, "incompatible", message, remedy, fixes, facts)


def warn(
    code: str, message: str, remedy: str, *fixes: Mapping[str, Any], **facts: Any
) -> CompatFinding:
    """What a user should know about a run that can go ahead."""
    return CompatFinding(code, "degraded", message, remedy, fixes, facts)


def fix(label: str, **settings: Any) -> dict[str, Any]:
    """A button that changes these settings of the form."""
    return {"label": label, "set": settings}


@dataclass(frozen=True)
class StepContext:
    """Pipeline execution context passed to a capability's ``run(options, out_dir, *, ctx)``."""

    run: Any
    step: Any
    inputs: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class CapabilityRun(Protocol):
    """Frozen Lego-block seam ``run(options, out_dir, *, ctx=None)`` for CLI/SDK and pipelines."""

    def __call__(self, options: Any, out_dir: Path, *, ctx: StepContext | None = None) -> Any: ...
