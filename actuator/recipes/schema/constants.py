"""Recipe schema constants, owned passthrough maps, and pure normalization helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

EvalMode = Literal["fast", "strict", "none"]
ExportMode = Literal["adapter", "merged", "lora-gguf", "bundle"]
EXPORT_MODES: tuple[str, ...] = get_args(ExportMode)
EXPORT_FORMATS: tuple[str, ...] = (
    "adapter",
    "merged",
    "lora-gguf",
    "gguf",
    "vllm",
    "mlx",
    "torchao",
    "bundle",
    "harness_patch",
    "kernel-kit",
)

HARBOR = "harbor:"
VERIFIERS = "vf:"
BUILTIN_ENV = "env:"
OPENENV = "openenv:"
MANAGED_ENV_PREFIXES: tuple[str, ...] = (HARBOR, VERIFIERS, BUILTIN_ENV, OPENENV)

DEFAULT_DPO_BETA = 0.1
DEFAULT_SIMPO_BETA = 2.0
DEFAULT_SIMPO_GAMMA = 0.5
DEFAULT_SIMPO_CPO_ALPHA = 0.0
DEFAULT_GRAFT_BRANCH_WIDTH = 128
DEFAULT_MAX_LENGTH = 2048
DEFAULT_SAVE_STEPS = 50
DEFAULT_SAVE_TOTAL_LIMIT = 2

DPOLossType = Literal[
    "sigmoid",
    "hinge",
    "ipo",
    "exo_pair",
    "nca_pair",
    "robust",
    "bco_pair",
    "sppo_hard",
    "aot",
    "aot_pair",
    "aot_unpaired",
    "discopop",
    "apo_zero",
    "apo_down",
    "sft",
    "sigmoid_norm",
    "wpo",
]
DPO_LOSS_TYPES: tuple[str, ...] = get_args(DPOLossType)

GRPO_NUM_GENERATIONS = 8
GRPO_NUM_ITERATIONS = 1
SDPO_NUM_GENERATIONS = 4
ASYNC_IMPORTANCE_SAMPLING_MODE = "token_truncate"
ASYNC_DEFAULT_LOSS = "icepop"
ASYNC_LOSSES = ("icepop", "ipo", "ppo", "cispo", "dapo", "dr_grpo")
_TRL_GRPO_LOSSES = ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo", "vespo")

_BETA_KINDS = ("dpo", "kto", "orpo", "simpo", "grpo")
INIT_ADAPTER_ALLOWED_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "simpo",
        "kto",
        "orpo",
        "grpo",
        "self_distill",
        "sdft",
        "sdpo",
        "trace_sft",
        "trace_repair",
    }
)
_LORA_KINDS = (
    "sft",
    "dpo",
    "kto",
    "orpo",
    "simpo",
    "grpo",
    "embed",
    "rerank",
    "reward",
    "distill",
    "self_distill",
    "sdpo",
    "mopd",
    "circuit_breaker",
)
DENSE_UNSCALED_MODEL_TYPES = frozenset({"llama", "mistral", "qwen2", "qwen3", "qwen3_5_text"})
FAST_PATH_PARTS = (
    "fused_lora",
    "fast_attention",
    "fast_qsa",
    "fused_nf4",
    "fused_norm",
    "fused_loss",
    "compile_layers",
    "lean_step",
)
FAST_PATH_OPTIONS = ("checkpoint_skip_layers", "actgra_refresh", "actgra_min_sketch_tokens")
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
VLLM_ADAPTER_SLOTS = 4

LORA_DEFAULTS_WHY: dict[str, str] = {
    "r": "rank 16 balances capacity and memory for consumer and workstation GPUs",
    "alpha": "alpha 16 keeps alpha/r = 1.0 scaling coherent with learning rate 2e-4",
    "dropout": "0.0 dropout preserves fused LoRA kernel speed",
    "targets": "all-linear adapts attention and MLP projections across any model architecture",
}

SCHEDULE_DEFAULTS: dict[str, tuple[Any, str]] = {
    "training.warmup_ratio": (0.05, "5% linear warmup stabilizes initial LoRA updates"),
    "training.weight_decay": (0.01, "standard 0.01 weight decay regularizes against overfitting"),
    "training.lr_scheduler_type": ("cosine", "cosine decay smoothly anneals learning rate to zero"),
}

ENGINE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    "unsloth": (
        ("sft", "dpo", "grpo", "kto", "orpo", "reward"),
        (
            "the unsloth engine trains SFT, DPO, GRPO, KTO, ORPO and reward models; "
            "distillation trains on actuator or trl"
        ),
    ),
    "mlx": (
        ("sft", "dpo", "orpo", "grpo"),
        (
            "the mlx engine trains SFT with mlx-lm and DPO, ORPO and GRPO with mlx-lm-lora "
            "natively on Apple Silicon; KTO, SimPO, reward models and distillation train with PyTorch"
        ),
    ),
}

_VLLM_KINDS_WHY = (
    "only GRPO, SDPO, MOPD, and on-policy distillation generate completions during training"
)
TOGGLE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    "padding_free": (("sft",), "padding-free batching applies to SFT"),
    "activation_offloading": (
        ("sft", "distill", "dpo", "kto"),
        "ORPO, SimPO and GRPO configs do not expose activation_offloading",
    ),
    "use_liger_kernel": (
        ("sft", "dpo", "orpo", "simpo", "grpo"),
        "distillation requires student logits and KTO fused reference scoring is disabled",
    ),
    "assistant_only_loss": (("sft",), "assistant_only_loss applies to SFT"),
    "use_vllm": (("grpo", "distill", "sdpo", "mopd"), _VLLM_KINDS_WHY),
    "vllm_mode": (("grpo", "distill", "sdpo", "mopd"), _VLLM_KINDS_WHY),
    "stop_after_round": (
        ("grpo",),
        "sequential round stop-and-checkpoint applies to GRPO with training.vllm_mode: sequential",
    ),
    "sequential_judge_model": (
        ("grpo",),
        "sequential non-same-family judge applies to GRPO with training.vllm_mode: sequential",
    ),
    "sequential_judge_reasoning_effort": (
        ("grpo",),
        "sequential judge reasoning_effort applies to GRPO with training.vllm_mode: sequential",
    ),
    "vllm_weight_sharing": (
        ("grpo", "distill", "sdpo"),
        (
            "single-GPU colocated vLLM weight sharing applies only to GRPO, SDPO, and "
            "on-policy distillation"
        ),
    ),
    "select_best": (
        ("sft", "dpo", "grpo"),
        "best-checkpoint evaluation is wired for SFT, DPO and GRPO",
    ),
    "moe_router": (("grpo",), "MoE router freeze/train control applies to GRPO"),
    "lora_merge_aware": (("grpo",), "merge-aware BF16 LoRA applies to GRPO"),
    "rollout_kv_cache": (
        ("grpo",),
        "compressed rollout KV cache applies to Hugging Face GRPO rollouts",
    ),
}

_SET_BY_LORA = {
    "r": "lora.r",
    "lora_alpha": "lora.alpha",
    "lora_dropout": "lora.dropout",
    "target_modules": "lora.targets",
}
OWNED_LORA_ARGS: dict[str, str] = {**_SET_BY_LORA, "task_type": "transform.kind"}
_LOADED_IN_PLACE = "training.device"
OWNED_MODEL_ARGS: dict[str, str] = {
    "pretrained_model_name_or_path": "model",
    "revision": "model (its @revision)",
    "dtype": "training.dtype",
    "torch_dtype": "training.dtype",
    "quantization_config": "quantization",
    "load_in_4bit": "quantization",
    "load_in_8bit": "quantization",
    "device_map": _LOADED_IN_PLACE,
    "max_memory": _LOADED_IN_PLACE,
}
OWNED_ENGINE_ARGS: dict[str, str] = {
    **_SET_BY_LORA,
    "model_name": "model",
    "revision": "model (its @revision)",
    "dtype": "training.dtype",
    "load_in_4bit": "quantization",
    "load_in_8bit": "quantization",
    "load_in_16bit": "quantization",
    "full_finetuning": "lora",
    "use_exact_model_name": "model",
    "fix_tokenizer": "tokenizer",
    "device_map": _LOADED_IN_PLACE,
    "use_gradient_checkpointing": "training.gradient_checkpointing",
    "random_state": "run.seed",
    "fast_inference": "training.use_vllm",
    "max_seq_length": "training.max_length",
    "num_labels": "transform.kind: reward",
    "max_lora_rank": "lora.r",
    "gpu_memory_utilization": "trainer_args.vllm_gpu_memory_utilization",
    "qat_scheme": "training.qat_scheme",
    "bias": "lora_args.bias",
}
OWNED_TRAINER_ARGS: dict[str, str] = {
    "output_dir": "report",
    "max_steps": "budget.steps",
    "num_train_epochs": "budget.epochs",
    "learning_rate": "training.learning_rate",
    "per_device_train_batch_size": "training.per_device_train_batch_size",
    "gradient_accumulation_steps": "training.gradient_accumulation_steps",
    "max_length": "training.max_length",
    "max_completion_length": "training.max_length",
    "beta": "training.beta",
    "simpo_gamma": "training.simpo_gamma",
    "cpo_alpha": "training.cpo_alpha",
    "packing": "training.packing",
    "padding_free": "training.padding_free",
    "optim": "training.optim",
    "gradient_checkpointing": "training.gradient_checkpointing",
    "activation_offloading": "training.activation_offloading",
    "use_liger_kernel": "training.use_liger_kernel",
    "assistant_only_loss": "training.assistant_only_loss",
    "warmup_steps": "training.warmup_ratio",
    "warmup_ratio": "training.warmup_ratio",
    "weight_decay": "training.weight_decay",
    "lr_scheduler_type": "training.lr_scheduler_type",
    "save_steps": "training.save_steps",
    "save_total_limit": "training.save_total_limit",
    "resume_from_checkpoint": "training.resume_from_checkpoint",
    "report_to": "training.report_to",
    "use_vllm": "training.use_vllm",
    "vllm_mode": "training.vllm_mode",
    "seed": "run.seed",
    "use_cpu": "training.device",
    "temperature": "transform.temperature",
    "teacher_model_kind": "transform.teacher_model_kind",
}

_WITHIN_RE = re.compile(r"^within\s+(\d+(?:\.\d+)?)%\s+of\s+(?:reference|baseline)$")
_CADENCE_RE = re.compile(r"^([1-9]\d*)step$")
_PRESERVE_KEY_MAP: dict[str, tuple[str, Any]] = {
    "beta": ("kl_coef", float),
    "every_steps": ("every_n_steps", int),
    "replay_ratio": ("replay_ratio", float),
    "safety_every_n_steps": ("safety_every_n_steps", int),
    **{k: (k, bool) for k in ("fused", "step_mean", "safety_anchor", "project_conflicts")},
}


def _check_rules(rules: Sequence[tuple[bool, str]]) -> None:
    for failed, msg in rules:
        if failed:
            raise ValueError(msg)


def _valid_checkpoint_skip(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return value >= 0
    return isinstance(value, str) and value.strip().lower() in ("auto", "max")


def vllm_lora_rank(rank: int) -> int | None:
    """Smallest vLLM ``--max-lora-rank`` serving ``rank``, or ``None`` above 512."""
    return next((each for each in VLLM_LORA_RANKS if each >= rank), None)


def resolve_distill_teacher(teacher: str | None, model: str) -> str | None:
    """Resolve ``teacher`` for distillation, mapping ``'self'`` to ``model``."""
    return None if teacher is None else (model if teacher.strip().lower() == "self" else teacher)


def _names(value: Any) -> Any:
    return (
        [name.strip() for name in value.split(",") if name.strip()]
        if isinstance(value, str)
        else value
    )


def _normalize_reward_normalization(value: Any) -> Any:
    if value is None or not isinstance(value, str):
        return value
    cleaned = value.strip().lower()
    return "per_reward" if cleaned == "gdpo" else cleaned


def _is_managed_env(environment: str | None) -> bool:
    return bool(environment) and str(environment).startswith(MANAGED_ENV_PREFIXES)


def _normalize_gguf_packed(value: Any) -> Any:
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "auto":
            return "auto"
        if low in ("true", "false"):
            return low == "true"
    raise ValueError(f"training.gguf_packed must be 'auto', true, or false, got {value!r}")


def _normalize_enum_toggle(
    value: Any,
    field: str,
    allowed: tuple[str, ...],
    *,
    none_aliases: tuple[str, ...] = ("none", "off"),
) -> Any:
    if value is None:
        return None
    if value is False:
        return "none"
    opts = ", ".join(repr(x) for x in allowed[:-1]) + f", or {allowed[-1]!r}"
    if value is True:
        raise ValueError(f"{field} cannot be boolean true; use {opts}")
    if isinstance(value, str):
        low = value.strip().lower()
        if low in none_aliases:
            return "none"
        if low in allowed:
            return low
    raise ValueError(f"{field} must be {opts}, got {value!r}")


def _normalize_offload_layers(value: Any) -> Any:
    if value is None:
        return None
    if value is False:
        return "none"
    if value is True:
        raise ValueError(
            (
                "training.offload_layers cannot be boolean true; use 'none', 'auto', or a "
                "non-negative integer"
            )
        )
    if isinstance(value, int):
        if value < 0:
            raise ValueError(
                f"training.offload_layers must be 'none', 'auto', or >= 0, got {value!r}"
            )
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("none", "off"):
            return "none"
        if low == "auto":
            return "auto"
        if low.isdigit():
            return int(low)
    raise ValueError(
        f"training.offload_layers must be 'none', 'auto', or a non-negative integer, got {value!r}"
    )


def _normalize_engram_offload(value: Any) -> Any:
    return _normalize_enum_toggle(
        value, "training.engram_offload", ("auto", "gpu", "ram", "ssd", "none")
    )


def _normalize_vllm_weight_sharing(value: Any) -> Any:
    return _normalize_enum_toggle(
        value, "training.vllm_weight_sharing", ("none", "auto", "shared", "sleep")
    )


def vllm_weight_sharing_active(value: Any) -> bool:
    """True when ``training.vllm_weight_sharing`` enables colocated sharing or sleep mode."""
    return value in ("auto", "shared", "sleep")


def _normalize_rollout_kv_cache(value: Any) -> Any:
    return _normalize_enum_toggle(
        value,
        "training.rollout_kv_cache",
        ("none", "int4", "int3"),
        none_aliases=("none", "off", "false", ""),
    )


def rollout_kv_cache_mode(value: Any) -> str | None:
    """Return ``'int4'`` or ``'int3'`` when compressed HF rollout KV cache is active, else ``None``."""
    return (
        low
        if (isinstance(value, str) and (low := value.strip().lower()) in ("int4", "int3"))
        else None
    )


def _reject_bool_vram_limit_gb(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"training.vram_limit_gb must be a positive number in GiB, not {value!r}")
    return value


def offload_layers_active(value: Any) -> bool:
    """True when ``training.offload_layers`` enables layer streaming (``'auto'`` or ``int > 0``)."""
    return value == "auto" or (isinstance(value, int) and not isinstance(value, bool) and value > 0)


def is_gguf_source(model: str | None, gguf_file: str | None = None) -> bool:
    """True when ``(model, gguf_file)`` points to a packed GGUF model (local or Hub)."""
    if gguf_file and str(gguf_file).strip():
        return True
    if not model:
        return False
    raw = str(model).strip()
    if raw.lower().endswith(".gguf"):
        return True
    try:
        local = Path(raw).expanduser()
        if (
            local.is_dir()
            and not (local / "config.json").is_file()
            and not (local / "adapter_config.json").is_file()
        ):
            return any(p.is_file() and p.suffix.lower() == ".gguf" for p in local.iterdir())
    except OSError:
        return False
    return False


def default_save_steps(budget_steps: int | None) -> int:
    """Periodic rolling-checkpoint interval: 50 steps, or ~25% of shorter runs."""
    if budget_steps is None or budget_steps >= DEFAULT_SAVE_STEPS * 4:
        return DEFAULT_SAVE_STEPS
    return 1 if budget_steps <= 1 else max(1, budget_steps // 4)


def run_dtype(declared: str | None, device: str, *, fast_bfloat16: bool) -> str | None:
    """Resolve effective model dtype: declared, else float32 on CPUs lacking fast BF16, else None."""
    return (
        declared
        if declared is not None
        else ("float32" if device == "cpu" and not fast_bfloat16 else None)
    )


def normalize_control_dict(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize shorthand YAML ``control:`` blocks into :class:`ControlConfig` fields."""
    if not raw:
        return {}
    out: dict[str, Any] = {}
    if "enabled" in raw:
        out["enabled"] = bool(raw["enabled"])
    safety = raw.get("safety")
    if safety is not None:
        if isinstance(safety, Mapping):
            km = {"nan_guard": ("interlock", bool), "rollback_on_spike": ("halt_on_rollback", bool)}
            out["safety"] = {
                (km[k][0] if k in km else k): (km[k][1](v) if k in km else v)
                for k, v in safety.items()
            }
        else:
            out["safety"] = safety
    preserve_raw = raw.get("preserve") if "preserve" in raw else raw.get("preserve_kl")
    if preserve_raw is not None:
        if isinstance(preserve_raw, Mapping):
            mapped: dict[str, Any] = {}
            for k, v in preserve_raw.items():
                if k in _PRESERVE_KEY_MAP:
                    nk, cast = _PRESERVE_KEY_MAP[k]
                    mapped[nk] = cast(v)
                elif k in ("replay_dataset", "safety_dataset"):
                    mapped[k] = str(v) if v is not None else None
                else:
                    mapped[k] = v
            out["preserve"] = mapped
        else:
            out["preserve"] = preserve_raw
    if raw.get("replay_dataset") is not None:
        rds = str(raw["replay_dataset"])
        out["replay_dataset"] = rds
        out["preserve"] = (
            {
                **(dict(out["preserve"]) if isinstance(out.get("preserve"), Mapping) else {}),
                "replay_dataset": rds,
            }
            if "replay_dataset" not in (out.get("preserve") or {})
            else out["preserve"]
        )
    if raw.get("replay_ratio") is not None:
        pres = dict(out["preserve"]) if isinstance(out.get("preserve"), Mapping) else {}
        pres.setdefault("replay_ratio", float(raw["replay_ratio"]))
        out["preserve"] = pres
    akl = raw.get("adaptive_kl")
    if akl is not None:
        if isinstance(akl, Mapping):
            mapped_akl: dict[str, Any] = {}
            for k, v in akl.items():
                if k == "floor":
                    mapped_akl["target"] = float(v)
                elif k == "bounds" and isinstance(v, Sequence) and len(v) == 2:
                    mapped_akl["min_value"], mapped_akl["max_value"] = float(v[0]), float(v[1])
                else:
                    mapped_akl[k] = v
            if "init_value" not in mapped_akl:
                if isinstance(out.get("preserve"), Mapping):
                    mapped_akl["init_value"] = float(out["preserve"].get("kl_coef", 0.1))
                elif "min_value" in mapped_akl and "max_value" in mapped_akl:
                    mapped_akl["init_value"] = max(
                        mapped_akl["min_value"], min(0.1, mapped_akl["max_value"])
                    )
                else:
                    mapped_akl["init_value"] = 0.1
            out["adaptive_kl"] = mapped_akl
        else:
            out["adaptive_kl"] = akl
    known_top = {
        "enabled",
        "safety",
        "preserve",
        "preserve_kl",
        "replay_dataset",
        "replay_ratio",
        "adaptive_kl",
    }
    unknown = sorted(set(raw) - known_top)
    if unknown:
        raise ValueError(f"unknown control key(s) {unknown}; accepted keys are {sorted(known_top)}")
    return out


def merge_control(recipe: Mapping[str, Any] | None, typed: Mapping[str, Any]) -> dict[str, Any]:
    """Overlay ``typed`` control settings onto ``recipe``'s ``control:`` block key-by-key."""
    base = normalize_control_dict(recipe)
    merged = dict(base)
    for key, value in normalize_control_dict(typed).items():
        merged[key] = (
            {**base[key], **value}
            if isinstance(value, Mapping) and isinstance(base.get(key), Mapping)
            else value
        )
    return {key: merged[key] for key in sorted(merged, key=lambda key: key != "enabled")}
