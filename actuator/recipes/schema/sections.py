"""Recipe section Pydantic models and coherent method-aware defaults."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from actuator.errors import ActuatorRefusal
from actuator.eval.spec import normalize_canary_suites
from actuator.recipes.schema._sections_methods import (
    CartridgeSection as CartridgeSection,
    DecisionSection as DecisionSection,
    EmbedSection as EmbedSection,
    ExternalAgentSection as ExternalAgentSection,
    MergeBack as MergeBack,
    RewardHeadSection as RewardHeadSection,
    RouterSection as RouterSection,
    SurgerySection as SurgerySection,
    VocabAdaptSection as VocabAdaptSection,
    _reject_bool,
    _Strict,
    _validate_float_pair,
    _validate_positive_lrs as _validate_positive_lrs,
)
from actuator.recipes.schema.constants import (
    _BETA_KINDS,
    _CADENCE_RE,
    _LORA_KINDS,
    _WITHIN_RE,
    DEFAULT_DPO_BETA,
    DEFAULT_SAVE_STEPS,
    DEFAULT_SAVE_TOTAL_LIMIT,
    DEFAULT_SIMPO_BETA,
    DEFAULT_SIMPO_CPO_ALPHA,
    DEFAULT_SIMPO_GAMMA,
    LORA_DEFAULTS_WHY,
    SCHEDULE_DEFAULTS,
    SDPO_NUM_GENERATIONS,
    DPOLossType,
    _names,
    _normalize_engram_offload,
    _normalize_gguf_packed,
    _normalize_offload_layers,
    _normalize_rollout_kv_cache,
    _normalize_vllm_weight_sharing,
    _reject_bool_vram_limit_gb,
)


class RunSection(_Strict):
    id: str = Field(min_length=1, default="run")
    seed: int = 0


class PreFlightSection(_Strict):
    """Pre-flight environment checks, difficulty filtering, and LR guard overrides."""

    check_env: bool = False
    filter_pass_rate: tuple[float, float] | None = None
    filter_samples: int = Field(default=8, ge=2)
    allow_high_lr: bool = False

    @field_validator("filter_pass_rate", mode="before")
    @classmethod
    def _validate_filter_pass_rate(cls, value: Any) -> Any:
        return _validate_float_pair(value, "pre_flight.filter_pass_rate", unit_band=True)


class BudgetSection(_Strict):
    steps: int | None = Field(
        default=None,
        gt=0,
        description="Optimizer steps to train for. Declare steps or epochs, not both.",
    )
    epochs: int | None = Field(
        default=None,
        gt=0,
        description="Passes over the training rows (compiled to a fixed step count before training).",
    )
    max_cost_usd: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    gpu_hourly_usd: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @field_validator("max_cost_usd", "gpu_hourly_usd", mode="before")
    @classmethod
    def _reject_bool_cost(cls, value: Any) -> Any:
        return _reject_bool(value, "budget cost fields must be positive numbers, not booleans")

    @model_validator(mode="after")
    def _one_length(self) -> BudgetSection:
        if (self.steps is None) == (self.epochs is None):
            raise ValueError(
                (
                    "declare the run's length once: budget.steps or budget.epochs, not both "
                    "and not neither"
                )
            )
        return self


class SetpointSpec(_Strict):
    """Parsed preservation threshold for a :class:`PreserveSpec`."""

    text: str = "no-regression"
    kind: Literal["no_regression", "relative", "absolute"] = "no_regression"
    alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    value: float | None = None

    @property
    def is_invariant(self) -> bool:
        return self.kind == "no_regression"

    @classmethod
    def parse(cls, raw: Any) -> SetpointSpec:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            text = raw.strip()
            if text == "no-regression":
                return cls(text=text, kind="no_regression", alpha=0.0)
            match = _WITHIN_RE.match(text)
            if match is not None:
                return cls(text=text, kind="relative", alpha=float(match.group(1)) / 100.0)
        elif isinstance(raw, Mapping):
            sp_kind = raw.get("kind")
            if sp_kind == "no_regression":
                return cls(
                    text=str(raw.get("text") or "no-regression"), kind="no_regression", alpha=0.0
                )
            if sp_kind == "relative" and "alpha" in raw:
                return cls(text=repr(dict(raw)), kind="relative", alpha=float(raw["alpha"]))
            if sp_kind == "absolute" and "value" in raw:
                return cls(text=repr(dict(raw)), kind="absolute", value=float(raw["value"]))
        raise ValueError(f"setpoint {raw!r} must be 'no-regression' or 'within <N>% of reference'")


class PreserveSpec(_Strict):
    """One evaluation check compared between original and trained models."""

    probe: str = Field(min_length=1)
    setpoint: SetpointSpec = Field(default_factory=SetpointSpec)

    @field_validator("setpoint", mode="before")
    @classmethod
    def _parse_setpoint(cls, value: Any) -> SetpointSpec:
        return SetpointSpec.parse(value)

    @property
    def tolerance(self) -> float:
        return self.setpoint.alpha

    @property
    def kind(self) -> str:
        return self.setpoint.kind

    @property
    def is_invariant(self) -> bool:
        return self.setpoint.is_invariant


PreserveEntry = PreserveSpec


class EvalSection(_Strict):
    """Optional ``eval:`` YAML block synced onto top-level evaluation fields."""

    mode: str = "fast"
    heldout_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)
    generation_samples: int | None = Field(default=None, ge=0)
    canary: bool | str | tuple[str, ...] | list[str] = False
    safety_audit: bool = False
    epistemic: bool = False
    strict_gate: bool = False
    integrity_audit: bool = False
    judge: str | None = Field(default=None, min_length=1)
    checks: tuple[str, ...] = ()
    batch_size: int | None = Field(default=None, gt=0)
    samples: int | None = Field(default=None, gt=0)

    @field_validator("mode")
    @classmethod
    def _valid_mode(cls, value: str) -> str:
        if value.startswith("judge:group:"):
            raise ValueError(
                "eval.mode cannot be 'judge:group:<model>' (group judging is a GRPO reward "
                "spec for transform.reward; use 'judge:<model>' for pairwise Verdict evaluation)"
            )
        if value in ("fast", "strict", "none") or value.startswith("judge:"):
            return value
        raise ValueError(
            f"eval.mode must be 'fast', 'strict', 'none', or 'judge:<model>', got {value!r}"
        )

    @field_validator("canary")
    @classmethod
    def _valid_canary(
        cls, value: bool | str | tuple[str, ...] | list[str]
    ) -> bool | str | tuple[str, ...] | list[str]:
        try:
            normalize_canary_suites(value)
        except ActuatorRefusal as exc:
            raise ValueError(str(exc)) from None
        return value


class ExportSection(BaseModel):
    """Optional ``export:`` YAML block synced onto ``export_mode``."""

    model_config = ConfigDict(extra="allow", frozen=True)

    format: str = Field(default="adapter", min_length=1)
    lora_dtype: Literal["q8_0", "f16", "bf16", "f32"] = "q8_0"
    imatrix: bool | None = None
    target_vram: str | int | None = None
    max_kld: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    alloc_mode: Literal["imatrix", "kl-surrogate"] | None = None
    allocation: str | None = None
    calibration_mode: (
        Literal["full", "assistant-only", "assistant-dense", "assistant-masked"] | None
    ) = None
    calibration_mix: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    context: int | None = Field(default=None, gt=0)
    kv_quant: Literal["f16", "q8_0", "q4_0"] | None = None
    prune_experts: int | None = Field(default=None, gt=0)
    trim_vocab: str | int | None = None
    allow_custom_runtime: bool = False

    @field_validator("format")
    @classmethod
    def _valid_format(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("export.format must be a non-empty string")
        return cleaned


class TrainingSettings(_Strict):
    """Trainer settings shared across methods. Omitted fields inherit sane method defaults."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, use_attribute_docstrings=True
    )

    learning_rate: float | None = Field(
        default=None,
        ge=0,
        description="Optimizer learning rate. Omitted values resolve from method-aware defaults.",
    )
    lr_mode: Literal["fixed", "auto"] = Field(
        default="fixed",
        description=(
            "Learning-rate mode: ``fixed`` (default) or ``auto`` (opt-in automatic LR scaling)."
        ),
    )
    max_length: int | None = Field(
        default=None,
        gt=0,
        description="Maximum tokens per example (or max completion length on GRPO).",
    )
    per_device_train_batch_size: int | None = Field(
        default=None, gt=0, description="Micro-batch size per device."
    )
    gradient_accumulation_steps: int | None = Field(
        default=None, gt=0, description="Gradient accumulation steps per optimizer update."
    )
    beta: float | None = Field(
        default=None, ge=0, description="Regularization beta for DPO, KTO, ORPO, SimPO, or GRPO."
    )
    dpo_loss_type: DPOLossType | None = Field(
        default=None,
        description=(
            "TRL DPO loss variant (for example ``sigmoid``, ``ipo``, ``apo_zero``, ``robust``)."
        ),
    )
    simpo_gamma: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Target reward margin gamma for SimPO (default 0.5 when ``transform.kind == 'simpo'``)."
        ),
    )
    cpo_alpha: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Auxiliary SFT weight for CPO/SimPO (default 0.0 for pure SimPO).",
    )
    route_flagged: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Opt-in GRAFT gradient-routing checker spec (e.g. ``ast-cheat-checker`` or "
            "``file.py:fn``)."
        ),
    )
    graft_branch_width: int | None = Field(
        default=None,
        ge=16,
        le=1024,
        description=(
            "Hidden width of each parallel GRAFT MLP branch (default 128 when "
            "``route_flagged`` is set)."
        ),
    )
    graft_anchor_weight: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Optional retain-only anchor objective weight for GRAFT (default 0.0).",
    )
    graft_anchor_dataset: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional labeled anchor dataset path or Hugging Face dataset ID for GRAFT "
            "retain-only anchoring."
        ),
    )
    distill_weight: float | None = Field(
        default=None, ge=0, description="Teacher KL weight for off-policy distillation."
    )
    packing: bool = Field(
        default=False, description="Pack multiple short SFT sequences into one context window."
    )
    optim: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optimizer name (for example ``adamw_torch_fused``, ``paged_adamw_8bit``, or "
            "``actgra``)."
        ),
    )
    actgra_rank: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Projection basis rank for the ActGRA low-memory full-weight optimizer (default 128)."
        ),
    )
    actgra_remainder_bits: Literal[4, 8] | None = Field(
        default=None,
        description=(
            "Compact stochastic rounding remainder precision in bits for ActGRA (``4`` or "
            "``8``, default ``4``)."
        ),
    )
    gradient_checkpointing: bool | None = Field(
        default=None,
        description="Recompute activations in backward pass to save memory (on by default in TRL).",
    )
    activation_offloading: bool = Field(
        default=False, description="Offload saved backward activations to host RAM on CUDA."
    )
    padding_free: bool = Field(
        default=False, description="Concatenate micro-batch sequences without padding tokens (SFT)."
    )
    use_liger_kernel: bool = Field(
        default=False,
        description="Enable Liger Triton kernels / chunked log-probability scoring on CUDA.",
    )
    engine: Literal["actuator", "trl", "unsloth", "mlx"] | None = Field(
        default=None,
        description=(
            "Training engine: ``actuator`` (default on CUDA), ``trl``, ``unsloth``, or ``mlx``."
        ),
    )
    use_vllm: bool | None = Field(
        default=None,
        description="Use vLLM for fast rollout generation during GRPO or on-policy distillation.",
    )
    vllm_mode: Literal["colocate", "server", "async", "sequential"] | None = Field(
        default=None,
        description="vLLM execution mode: ``colocate``, ``server``, ``async``, or ``sequential``.",
    )
    stop_after_round: int | None = Field(
        default=None,
        gt=0,
        description=(
            "In ``vllm_mode: sequential``, stop cleanly after completing this 1-indexed "
            "round and save an atomic resumable checkpoint."
        ),
    )
    sequential_judge_model: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional non-same-family judge model served sequentially on the same GPU "
            "between vLLM rollout shutdown and trainer resume in ``vllm_mode: sequential``."
        ),
    )
    sequential_judge_reasoning_effort: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional ``reasoning_effort`` forwarded to ``training.sequential_judge_model`` "
            "(for example ``low``)."
        ),
    )
    vllm_weight_sharing: Annotated[
        Literal["none", "auto", "shared", "sleep"] | None,
        BeforeValidator(_normalize_vllm_weight_sharing),
    ] = Field(
        default=None,
        description=(
            "Single-GPU colocated vLLM weight sharing mode (``none``, ``auto``, ``shared``, "
            "or ``sleep``)."
        ),
    )
    rollout_kv_cache: Annotated[
        Literal["none", "int4", "int3"] | None, BeforeValidator(_normalize_rollout_kv_cache)
    ] = Field(
        default=None,
        description=(
            "Compress full-attention KV cache during Hugging Face GRPO rollouts (``none``, "
            "``int4``, or ``int3``)."
        ),
    )
    microbatch_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Most padded tokens (rows x longest row) one forward pass takes on ``vllm_mode: "
            "async``; rows of similar length share a pass. Omitted: "
            "``per_device_train_batch_size`` rows a pass."
        ),
    )
    vllm_sync: Literal["merged", "adapter"] | None = Field(
        default=None,
        description=(
            "How the trained weights reach the run's vLLM server after each update on "
            "``vllm_mode: async``: ``merged`` (default) sends the whole model with the LoRA "
            "merged in; ``adapter`` sends only the LoRA adapter (about 1% of the bytes), "
            "which the server loads under a new name each update and serves as a runtime "
            "LoRA."
        ),
    )
    assistant_only_loss: bool | None = Field(
        default=None,
        description="Compute SFT loss on assistant turns only when the chat template supports it.",
    )
    warmup_ratio: float | None = Field(
        default=None,
        ge=0,
        lt=1,
        description="Fraction of total steps spent warming up the learning rate.",
    )
    weight_decay: float | None = Field(
        default=None, ge=0, description="AdamW weight decay coefficient."
    )
    lr_scheduler_type: str | None = Field(
        default=None,
        min_length=1,
        description="Learning-rate schedule (for example ``cosine``, ``linear``, ``constant``).",
    )
    select_best: bool | None = Field(
        default=None,
        description="Evaluate on dev split and restore the best checkpoint at the end of training.",
    )
    early_stopping_patience: int | None = Field(
        default=None,
        gt=0,
        description="Stop training if dev metric does not improve for this many evaluations.",
    )
    save_steps: int | None = Field(
        default=None,
        ge=0,
        description="Rolling checkpoint interval in optimizer steps (default on; set 0 to disable).",
    )
    save_total_limit: int | None = Field(
        default=None, gt=0, description="Maximum rolling checkpoints kept on disk (default 2)."
    )
    resume_from_checkpoint: str | None = Field(
        default=None, min_length=1, description="Checkpoint directory to resume training from."
    )
    report_to: Annotated[tuple[str, ...], BeforeValidator(_names)] = Field(
        default=(),
        description="Optional external metric trackers (``wandb``, ``tensorboard``, ``trackio``).",
    )
    qat_scheme: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Quantization-aware training scheme (for example ``int4``, ``nvfp4``, ``mxfp4``, "
            "``mxfp8``, ``ste-1.58``, ``ste-2bit``)."
        ),
    )
    qat_warmup_steps: int = Field(
        default=0,
        ge=0,
        description=(
            "Optimizer steps to train in full precision before enabling QAT "
            "fake-quantization (0 enables immediately)."
        ),
    )
    fp8_training: Literal["tensorwise", "rowwise"] | None = Field(
        default=None,
        description=(
            "FP8 training-speed linear compute via torchao (``tensorwise`` or ``rowwise``; "
            "CUDA SM89+, distinct from QAT)."
        ),
    )
    distill_teacher: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Frozen teacher model id, local path, or ``self`` (distill from the frozen base "
            "model, e.g. for recovery QAT)."
        ),
    )
    distill_on_policy: bool = Field(
        default=False, description="Sample student rollouts on-policy during distillation."
    )
    chat_template: str | None = Field(
        default=None,
        min_length=1,
        description="Model id or path whose chat template is cloned onto the tokenizer.",
    )
    enable_thinking: bool | None = Field(
        default=None,
        description=(
            "Toggle reasoning-model thinking tags in chat templates (False by default on GRPO)."
        ),
    )
    expandable_segments: bool | None = Field(
        default=None,
        description="Enable PyTorch CUDA expandable allocator segments to reduce fragmentation.",
    )
    experts_in_4bit: bool | None = Field(
        default=None,
        description=(
            "Hold frozen stacked 3D MoE expert weights in 4-bit NF4 while keeping adapted "
            "linears in their declared dtype (CUDA)."
        ),
    )
    moe_chunk_size: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional sequence chunk size for sparse MoE MLP blocks to cap long-context "
            "backward VRAM (0 disables)."
        ),
    )
    moe_router: Literal["freeze", "train"] | None = Field(
        default=None,
        description="MoE router handling during RL: freeze (default on MoE RL) or train.",
    )
    lora_merge_aware: Literal["bf16"] | None = Field(
        default=None,
        description=(
            "Simulate BF16-merged LoRA weights during forward passes to eliminate "
            "rollout-trainer rounding drift (requires 16-bit base weights)."
        ),
    )
    ple_cpu_offload: bool | None = Field(
        default=None,
        description=(
            "Keep frozen per-layer / n-gram embedding tables in host CPU RAM during CUDA training."
        ),
    )
    cpu_offload_activations: bool = Field(
        default=False,
        description=(
            "Offload large forward-saved activations to pinned host RAM via forward-scoped "
            "``torch.autograd.graph.saved_tensors_hooks`` (CUDA; auto-forces "
            "``use_reentrant=False``)."
        ),
    )
    gguf_packed: Annotated[Literal["auto"] | bool, BeforeValidator(_normalize_gguf_packed)] = Field(
        default="auto",
        description=(
            "Load packed GGUF weights directly on CUDA without 16-bit inflation (``auto``, "
            "``true``, or ``false``)."
        ),
    )
    offload_layers: Annotated[
        Literal["none", "auto"] | Annotated[int, Field(ge=0)] | None,
        BeforeValidator(_normalize_offload_layers),
    ] = Field(
        default=None,
        description=(
            "3-tier single-GPU layer streaming (``none``, ``auto``, or integer count of "
            "layers offloaded)."
        ),
    )
    engram_offload: Annotated[
        Literal["auto", "gpu", "ram", "ssd", "none"] | None,
        BeforeValidator(_normalize_engram_offload),
    ] = Field(
        default=None,
        description=(
            "Tier placement for frozen Engram / PLE embedding tables (``auto``, ``gpu``, "
            "``ram``, ``ssd``, or ``none``)."
        ),
    )
    vram_limit_gb: Annotated[float | None, BeforeValidator(_reject_bool_vram_limit_gb)] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional hard per-process CUDA VRAM cap in GiB (or ``ACTUATOR_VRAM_LIMIT_GB``).",
    )
    device: Literal["cpu", "mps", "cuda"] | None = Field(
        default=None, description="Explicit training device, declared together with ``dtype``."
    )
    dtype: Literal["float32", "float16", "bfloat16"] | None = Field(
        default=None,
        description="Explicit weight precision without autocast, declared together with ``device``.",
    )

    @field_validator(
        "qat_warmup_steps",
        "moe_chunk_size",
        "graft_branch_width",
        "actgra_rank",
        "actgra_remainder_bits",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value, f"integer training setting cannot be a boolean, got {value!r}")


class LoRASettings(_Strict):
    """PEFT LoRA adapter configuration (defaults: r=16, alpha=16, dropout=0.0, all-linear)."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, use_attribute_docstrings=True
    )

    r: int = Field(default=16, gt=0, description="LoRA rank (default 16).")
    alpha: float = Field(
        default=16.0, gt=0, description="LoRA scaling alpha (default 16, giving alpha/r = 1.0)."
    )
    dropout: float = Field(
        default=0.0,
        ge=0,
        lt=1,
        description="LoRA dropout probability (default 0.0 for fastest fused kernels).",
    )
    targets: Literal["all-linear", "shared-backbone"] | tuple[str, ...] = Field(
        default="all-linear",
        description=(
            "Target modules for LoRA (``all-linear`` across attention and MLP projections, "
            "``shared-backbone`` for attention/linear-attention/shared-expert MLPs while "
            "freezing routed MoE experts and routers, or explicit module names)."
        ),
    )


def _method_profile(
    kind: str, *, lora: bool, on_policy: bool
) -> tuple[tuple[float, str], int, int, int, float]:
    if kind in ("dpo", "orpo", "kto", "simpo"):
        lr = (
            (1e-5, f"safe LoRA {kind.upper()} learning rate (avoids preference over-optimization)")
            if lora
            else (1e-6, f"full-parameter {kind.upper()} learning rate")
        )
        return lr, 2, 4, (2048 if lora else 1024), 0.1
    if kind in ("embed", "rerank"):
        lr = (
            (1e-4, f"LoRA {kind} learning rate")
            if lora
            else (2e-5, f"full-parameter {kind} encoder learning rate")
        )
        return lr, 16, 1, 512, 0.1
    if kind in ("decision", "router", "reward_head"):
        return (
            (1e-3, f"cached-feature frozen-backbone {kind} head rate (swept on select_fold)"),
            64,
            1,
            4096,
            0.0,
        )
    if kind == "distill":
        lr = (
            ((1e-5, "on-policy LoRA distillation rate") if lora else (1e-6, "on-policy full rate"))
            if on_policy
            else (
                (1.5e-4, "off-policy LoRA distillation rate")
                if lora
                else (2e-5, "off-policy full rate")
            )
        )
        return lr, 1, 8, 2048, 0.05
    table: dict[str, tuple[tuple[float, str], tuple[float, str], int, int, int, float]] = {
        "sft": (
            (2e-4, "standard LoRA SFT learning rate"),
            (2e-5, "full-parameter SFT rate"),
            2,
            4,
            2048,
            0.05,
        ),
        "grpo": (
            (5e-6, "LoRA GRPO policy learning rate"),
            (1e-6, "full-parameter GRPO rate"),
            4,
            2,
            2048,
            0.05,
        ),
        "reward": (
            (1e-4, "LoRA reward-model rate"),
            (1e-5, "full-parameter reward rate"),
            2,
            4,
            1024,
            0.05,
        ),
        "cartridge": (
            (1e-2, "KV-cache cartridge virtual-prefix optimization rate"),
            (1e-2, "KV-cache cartridge virtual-prefix optimization rate"),
            2,
            4,
            2048,
            0.05,
        ),
        "circuit_breaker": (
            (1e-4, "LoRA Circuit Breaker representation-rerouting rate"),
            (1e-4, "LoRA Circuit Breaker representation-rerouting rate"),
            4,
            1,
            512,
            0.05,
        ),
        "self_distill": (
            (1e-5, "on-policy LoRA self-distillation rate"),
            (1e-6, "on-policy full self-distillation rate"),
            2,
            4,
            2048,
            0.05,
        ),
        "sdpo": (
            (5e-6, "on-policy LoRA SDPO self-distillation rate"),
            (1e-6, "on-policy full SDPO self-distillation rate"),
            2,
            4,
            1024,
            0.05,
        ),
        "mopd": (
            (1e-6, "async multi-teacher on-policy distillation rate"),
            (1e-6, "async multi-teacher on-policy distillation rate"),
            2,
            4,
            1024,
            0.05,
        ),
    }
    lr_lora, lr_full, b, a, ml, wu = table.get(
        kind, ((2e-4, "default LoRA rate"), (2e-5, "default full rate"), 2, 4, 2048, 0.05)
    )
    return (lr_lora if lora else lr_full), b, a, ml, wu


def training_defaults(
    kind: str, *, lora: bool, on_policy: bool = False
) -> dict[str, tuple[Any, str]]:
    """Coherent, validated defaults for ``kind``: ``{recipe_key: (value, why)}``."""
    lora = lora and kind in _LORA_KINDS
    on_policy = on_policy and kind == "distill"
    lr, batch, accum, max_len, warmup = _method_profile(kind, lora=lora, on_policy=on_policy)
    out: dict[str, tuple[Any, str]] = {
        "training.learning_rate": lr,
        "training.max_length": (
            max_len,
            "max completion tokens for GRPO rollouts"
            if kind == "grpo" or on_policy
            else "max tokens of each answer the model samples"
            if kind in ("self_distill", "sdpo", "mopd")
            else "max sequence tokens per example",
        ),
        "training.per_device_train_batch_size": (
            batch,
            f"effective batch {batch * accum} ({batch} per device × {accum} accumulation)",
        ),
        "training.gradient_accumulation_steps": (
            accum,
            f"keeps effective batch size at {batch * accum}",
        ),
        "training.warmup_ratio": (warmup, f"{int(warmup * 100)}% warmup ratio"),
        "training.weight_decay": SCHEDULE_DEFAULTS["training.weight_decay"],
        "training.lr_scheduler_type": SCHEDULE_DEFAULTS["training.lr_scheduler_type"],
        "training.save_steps": (
            DEFAULT_SAVE_STEPS,
            "rolling checkpoints enabled by default so cancel or crash never loses progress",
        ),
        "training.save_total_limit": (
            DEFAULT_SAVE_TOTAL_LIMIT,
            "keep the 2 latest rolling checkpoints on disk",
        ),
    }
    if kind in _BETA_KINDS:
        beta = (
            0.0 if kind == "grpo" else (DEFAULT_SIMPO_BETA if kind == "simpo" else DEFAULT_DPO_BETA)
        )
        out["training.beta"] = (beta, f"default KL/preference beta for {kind.upper()}")
    if kind == "simpo":
        out["training.simpo_gamma"] = (
            DEFAULT_SIMPO_GAMMA,
            "default SimPO target reward margin (Meng et al. 2024)",
        )
        out["training.cpo_alpha"] = (
            DEFAULT_SIMPO_CPO_ALPHA,
            "pure SimPO without auxiliary NLL term (set >0 to blend CPO)",
        )
    if kind == "grpo":
        out["training.enable_thinking"] = (
            False,
            (
                "disabled by default on short tool/math RL tasks (pass --enable-thinking for "
                "reasoning)"
            ),
        )
    if kind == "distill" and not on_policy:
        out["training.distill_weight"] = (
            0.5,
            "balanced supervised + teacher KL distillation weight",
        )
    if kind == "sdpo":
        out["trainer_args.num_generations"] = (
            SDPO_NUM_GENERATIONS,
            "default SDPO rollout group size for self-distilled feedback",
        )
    if kind == "mopd":
        out["training.use_vllm"] = (
            True,
            "MOPD generates student rollouts asynchronously via a vLLM server",
        )
        out["training.vllm_mode"] = (
            "async",
            "MOPD runs asynchronous student and teacher vLLM rollout servers",
        )
    if lora:
        for key, why in LORA_DEFAULTS_WHY.items():
            out[f"lora.{key}"] = (LoRASettings.model_fields[key].default, why)
    return out


class ProbeScores(_Strict):
    """Periodic mid-run probe scoring cadence (used by hyperparameter search pruning)."""

    cadence: str
    items: dict[str, tuple[Annotated[int, Field(ge=0)], ...]] | None = None

    @field_validator("cadence")
    @classmethod
    def _steps_only(cls, value: str) -> str:
        if not isinstance(value, str) or not _CADENCE_RE.match(value.strip()):
            raise ValueError(f"{value!r}: cadence must be '<N>step' with positive integer N")
        return value.strip()

    @property
    def every(self) -> int:
        match = _CADENCE_RE.match(self.cadence)
        assert match is not None
        return int(match.group(1))


class NamedRecipes(_Strict):
    """Composition record written by ``actuator train``."""

    names: tuple[str, ...] = Field(min_length=1)
    overrides: dict[str, bool | int | float | str | tuple[str, ...] | dict[str, Any] | None] = (
        Field(default_factory=dict)
    )
    chosen: dict[str, str] = Field(default_factory=dict)
