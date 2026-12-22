"""Opt-in Gradient Routing / GRAFT (clean-room Apache-2.0, Ward et al. arXiv:2610.17062)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import torch

from actuator.adapters.trl._graft_branches import (
    GraftMLPWrapper,
    GraftMode,
    attach_graft_branches,
    fold_graft_branches,
    graft_branch_parameters,
    graft_mode,
    has_graft_branches,
    set_graft_mode,
)
from actuator.adapters.trl._graft_train import (
    GRAFT_BRANCHES_FILE,
    GRAFT_CONFIG_FILE,
    GRAFT_OPTIM_FILE,
    SplitMomentAdamW,
    _refuse_builtin_anchor,
    clip_graft_gradients,
    graft_routed_backward,
    load_graft_anchor_batches,
    load_graft_checkpoint,
    prepare_graft_anchor_batches,
    resolve_graft_checker,
    save_graft_checkpoint,
    unscale_graft_pre_grads,
)
from actuator.adapters.trl._graft_train import (
    _slice_batch as _slice_batch,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "GRAFT_BRANCHES_FILE",
    "GRAFT_CONFIG_FILE",
    "GRAFT_OPTIM_FILE",
    "GraftConfig",
    "GraftMLPWrapper",
    "GraftMode",
    "SplitMomentAdamW",
    "attach_graft_branches",
    "clip_graft_gradients",
    "fold_graft_branches",
    "graft_branch_parameters",
    "graft_mode",
    "graft_routed_backward",
    "has_graft_branches",
    "load_graft_anchor_batches",
    "load_graft_checkpoint",
    "prepare_graft_anchor_batches",
    "resolve_graft_checker",
    "save_graft_checkpoint",
    "set_graft_mode",
    "unscale_graft_pre_grads",
    "validate_graft_runtime",
]


@dataclass(frozen=True)
class GraftConfig:
    """Validated GRAFT gradient-routing configuration."""

    checker: str
    branch_width: int = 128
    anchor_weight: float = 0.0
    anchor_dataset: str | None = None

    def __post_init__(self) -> None:
        if not self.checker or not str(self.checker).strip():
            raise ActuatorRefusal("GRAFT requires a non-empty route_flagged checker spec.")
        if isinstance(self.branch_width, bool) or not (16 <= int(self.branch_width) <= 1024):
            raise ActuatorRefusal(
                f"GRAFT branch_width must be an integer in [16, 1024], got {self.branch_width!r}."
            )
        if not math.isfinite(float(self.anchor_weight)) or float(self.anchor_weight) < 0.0:
            raise ActuatorRefusal(
                (
                    "GRAFT anchor_weight must be a finite non-negative float, got "
                    f"{self.anchor_weight!r}."
                )
            )
        if self.anchor_dataset is not None:
            cleaned = str(self.anchor_dataset).strip()
            if not cleaned:
                raise ActuatorRefusal(
                    "GRAFT anchor_dataset must be a non-empty path or Hugging Face dataset "
                    "identifier containing labeled assistant answers.",
                    code="missing_anchor_data",
                )
            _refuse_builtin_anchor(cleaned)


def _distributed_active() -> str | None:
    world = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world > 1:
        return f"WORLD_SIZE={world} (DDP/multi-GPU)"
    for env_key, label in (
        ("ACCELERATE_USE_FSDP", "FSDP"),
        ("ACCELERATE_USE_DEEPSPEED", "DeepSpeed"),
    ):
        if str(os.environ.get(env_key, "")).strip().lower() in ("1", "true", "yes"):
            return label
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            if torch.distributed.get_world_size() > 1:
                return f"torch.distributed world_size={torch.distributed.get_world_size()}"
        except RuntimeError:
            pass
    return None


def validate_graft_runtime(
    recipe: Any,
    *,
    model: Any | None = None,
    args: Any | None = None,
    require_cuda: bool = True,
    has_explicit_anchor: bool = False,
) -> GraftConfig:
    """Validate the explicit GRAFT trainer/runtime contract BEFORE loading weights or training."""
    settings = recipe.trainer_settings
    checker = getattr(settings, "route_flagged", None)
    if not checker:
        raise ActuatorRefusal("validate_graft_runtime called without training.route_flagged set.")

    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if kind not in ("sft", "grpo"):
        raise ActuatorRefusal(
            f"GRAFT (--route-flagged) supports only synchronous SFT ('sft') and GRPO ('grpo'), "
            f"not transform.kind={kind!r}.",
            code="compat_conflict",
        )
    if getattr(recipe, "lora", None) is not None:
        raise ActuatorRefusal(
            "GRAFT (--route-flagged) cannot combine with LoRA (lora:). Per Ward et al. "
            "(arXiv:2610.17062), LoRA fails to localize flagged behavior out of the retained "
            "weights. Remove lora: so GRAFT attaches parallel MLP branches to the base model.",
            code="compat_conflict",
        )
    if getattr(recipe, "quantization", None) is not None:
        raise ActuatorRefusal(
            f"GRAFT (--route-flagged) requires unquantized 16-bit/bf16/fp16 base weights so "
            f"retain branches fold cleanly into wider MLP matrices, not quantization={recipe.quantization!r}.",
            code="compat_conflict",
        )
    engine = getattr(settings, "engine", None) or "trl"
    if engine in ("mlx", "unsloth"):
        raise ActuatorRefusal(
            f"GRAFT (--route-flagged) requires single-GPU CUDA PyTorch (engine: trl or actuator), "
            f"not training.engine={engine!r}.",
            code="compat_conflict",
        )
    if getattr(settings, "use_vllm", False) or getattr(settings, "vllm_mode", None) is not None:
        raise ActuatorRefusal(
            "GRAFT (--route-flagged) does not support vLLM or async GRPO rollout weight sync "
            "(AsyncAgenticGRPOTrainer / colocate / server vLLM). Disable training.use_vllm to "
            "run synchronous single-GPU ActuatorGRPOTrainer with GRAFT.",
            code="compat_conflict",
        )
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    for flag_name, reason in (
        (
            "packing",
            (
                "packing merges flagged and unflagged examples into shared sequences and "
                "strips per-row flags. Disable packing."
            ),
        ),
        (
            "padding_free",
            (
                "flattening microbatches breaks 1-to-1 per-sample flag alignment. Disable "
                "padding_free."
            ),
        ),
        (
            "use_liger_kernel",
            "Liger dataset pruning strips per-row GRAFT routing flags. Disable use_liger_kernel.",
        ),
    ):
        if (
            getattr(settings, flag_name, False)
            or bool(trainer_args.get(flag_name, False))
            or getattr(args, flag_name, False)
        ):
            raise ActuatorRefusal(
                f"GRAFT (--route-flagged) cannot combine with {flag_name}=True: {reason}",
                code="compat_conflict",
            )
    dist_reason = _distributed_active()
    if dist_reason is not None:
        raise ActuatorRefusal(
            f"GRAFT (--route-flagged) is supported only on single-GPU CUDA PyTorch, not "
            f"{dist_reason}. Run on a single GPU without DDP/FSDP/DeepSpeed.",
            code="compat_conflict",
        )
    declared_device = getattr(settings, "device", None)
    if declared_device is not None and declared_device != "cuda":
        raise ActuatorRefusal(
            (
                "GRAFT (--route-flagged) requires CUDA PyTorch, not training.device="
                f"{declared_device!r}."
            ),
            code="compat_conflict",
        )
    if require_cuda and not torch.cuda.is_available():
        raise ActuatorRefusal(
            "GRAFT (--route-flagged) requires a CUDA GPU (torch.cuda.is_available() is False).",
            code="compat_conflict",
        )

    if model is not None:
        if getattr(model, "peft_config", None) is not None:
            raise ActuatorRefusal(
                "GRAFT (--route-flagged) cannot attach to a PEFT/LoRA-wrapped model; load the "
                "unadapted 16-bit base model instead.",
                code="compat_conflict",
            )
        if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
            raise ActuatorRefusal(
                "GRAFT (--route-flagged) requires unquantized 16-bit/bf16/fp16/fp32 weights; "
                "the loaded model is 4-bit or 8-bit quantized.",
                code="compat_conflict",
            )
        if getattr(getattr(model, "config", None), "quantization_config", None) is not None:
            raise ActuatorRefusal(
                "GRAFT (--route-flagged) requires unquantized base weights, but model.config "
                "declares quantization_config.",
                code="compat_conflict",
            )

    branch_width = (
        int(settings.graft_branch_width)
        if getattr(settings, "graft_branch_width", None) is not None
        else 128
    )
    anchor_weight = (
        float(settings.graft_anchor_weight)
        if getattr(settings, "graft_anchor_weight", None) is not None
        else 0.0
    )
    raw_anchor_ds = getattr(settings, "graft_anchor_dataset", None)
    anchor_dataset = str(raw_anchor_ds).strip() if raw_anchor_ds is not None else None
    if anchor_weight > 0.0 and not anchor_dataset and not has_explicit_anchor:
        raise ActuatorRefusal(
            "GRAFT graft_anchor_weight > 0 requires a labeled anchor dataset: set "
            "training.graft_anchor_dataset to a JSONL/JSON/Parquet/CSV or Hugging Face dataset "
            "containing genuine assistant responses (`prompt` + `completion` or `messages`), "
            "or pass anchor_dataset/graft_anchor_batches explicitly.",
            code="missing_anchor_data",
        )
    return GraftConfig(
        checker=str(checker).strip(),
        branch_width=branch_width,
        anchor_weight=anchor_weight,
        anchor_dataset=anchor_dataset,
    )
