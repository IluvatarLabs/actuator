"""Opt-in Gradient Routing / GRAFT (clean-room Apache-2.0, Ward et al. arXiv:2610.17062).

Attaches parallel ``retain_branch`` and ``forget_branch`` MLP sub-networks structurally across
discovered decoder layers (frozen base weights, NO LoRA), trains them with the exact published
:class:`SplitMomentAdamW` optimizer and canonical ``jnward/GRAFT`` gradient routing:

- **First moment (:math:`m_t`):** updated from **routed gradients**:
  - Unflagged trajectories/rows route to **both** ``retain_branch`` and ``forget_branch`` with
    weight ``(1.0, 1.0)``.
  - Flagged trajectories/rows route to ``retain_branch`` with weight ``0.0`` and to
    ``forget_branch`` with width-compensated weight ``(w_r + w_f) / w_f`` (``2.0`` for equal-width
    branches).
- **Second moment (:math:`v_t`):** updated from **unscaled pre-routing gradients** (:math:`g_U + g_F`,
  weight ``1.0`` on every sample for both branches), preserving AdamW variance conditioning across
  both branches.
- **Optional retain-only anchor objective** (``graft_anchor_weight > 0``): updates
  ``retain_branch`` directly on clean/benign anchor samples while sending zero anchor gradient to
  ``forget_branch``.

**Explicit Runtime & Export Contract:**

- Supported recipes: single-GPU CUDA PyTorch sync ``SFTTrainer`` and ``ActuatorGRPOTrainer``
  (non-vLLM, non-async) with unquantized 16-bit/bf16/fp16/fp32 base weights and NO LoRA.
- Unsupported combinations (LoRA, 4-bit/8-bit quantization, vLLM/async GRPO, DDP/FSDP/DeepSpeed,
  MLX, Unsloth, packing, padding-free, Liger kernel, or unsupported MLP architectures like MoE
  experts) are refused upfront with :class:`~actuator.errors.ActuatorRefusal`.
- Rollout policy: ``retain + forget`` (``mode="both"``) active during training rollouts/steps so
  flagged behavior localizes in ``forget_branch``; ``retain_only`` during held-out evaluation and
  export; ``base_only`` during pre-training baseline evaluation.
- Export fold (:func:`fold_graft_branches`): drops ``forget_branch``, folds ``retain_branch``
  algebraically into standard wider ``nn.Linear`` MLP projections, unwraps every layer back to
  its native Hugging Face MLP class, and updates ``config.intermediate_size`` so vLLM/GGUF/HF
  serve the exported checkpoint with zero custom runtime code.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.optim import Optimizer

from actuator.adapters.trl.fastpath.compile import _find_layer_lists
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

GraftMode = Literal["both", "retain_only", "base_only"]

GRAFT_CONFIG_FILE = "graft_config.json"
GRAFT_BRANCHES_FILE = "graft_branches.pt"
GRAFT_OPTIM_FILE = "split_moment_optimizer.pt"

_MLP_ATTR_NAMES = ("mlp", "feed_forward", "ffn")
_ACT_ATTR_NAMES = ("act_fn", "activation_fn", "act")
_INTERMEDIATE_CONFIG_KEYS = ("intermediate_size", "ffn_dim", "n_inner", "d_ff")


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
                f"GRAFT anchor_weight must be a finite non-negative float, got {self.anchor_weight!r}."
            )
        if self.anchor_dataset is not None:
            cleaned_anchor = str(self.anchor_dataset).strip()
            if not cleaned_anchor:
                raise ActuatorRefusal(
                    "GRAFT anchor_dataset must be a non-empty path or Hugging Face dataset "
                    "identifier containing labeled assistant answers.",
                    code="missing_anchor_data",
                )
            if cleaned_anchor.lower().startswith("builtin:"):
                raise ActuatorRefusal(
                    f"Built-in anchor alias {cleaned_anchor!r} is prompt-only and cannot be used "
                    "for GRAFT retain-only anchoring. Supply a labeled JSONL, JSON, Parquet, CSV, "
                    "or Hugging Face dataset containing genuine assistant answers (`prompt` + "
                    "`completion`/`response`/`answer`, or `messages` with an `assistant` turn).",
                    code="missing_anchor_data",
                    facts={"anchor_dataset": cleaned_anchor},
                )


# ---------------------------------------------------------------------------
# Runtime contract validation
# ---------------------------------------------------------------------------


def _distributed_active() -> str | None:
    world = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world > 1:
        return f"WORLD_SIZE={world} (DDP/multi-GPU)"
    for env_key, label in (
        ("ACCELERATE_USE_FSDP", "FSDP"),
        ("ACCELERATE_USE_DEEPSPEED", "DeepSpeed"),
    ):
        val = str(os.environ.get(env_key, "")).strip().lower()
        if val in ("1", "true", "yes"):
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
    """Validate the explicit GRAFT trainer/runtime contract BEFORE loading weights or training.

    Raises :class:`~actuator.errors.ActuatorRefusal` loudly on every unsupported combination.
    """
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
    if (
        getattr(settings, "packing", False)
        or bool(trainer_args.get("packing", False))
        or getattr(args, "packing", False)
    ):
        raise ActuatorRefusal(
            "GRAFT (--route-flagged) cannot combine with packing=True: packing merges flagged and "
            "unflagged examples into shared sequences and strips per-row flags. Disable packing.",
            code="compat_conflict",
        )
    if (
        getattr(settings, "padding_free", False)
        or bool(trainer_args.get("padding_free", False))
        or getattr(args, "padding_free", False)
    ):
        raise ActuatorRefusal(
            "GRAFT (--route-flagged) cannot combine with padding_free=True: flattening microbatches "
            "breaks 1-to-1 per-sample flag alignment. Disable padding_free.",
            code="compat_conflict",
        )
    if (
        getattr(settings, "use_liger_kernel", False)
        or bool(trainer_args.get("use_liger_kernel", False))
        or getattr(args, "use_liger_kernel", False)
    ):
        raise ActuatorRefusal(
            "GRAFT (--route-flagged) cannot combine with use_liger_kernel=True: Liger dataset "
            "pruning strips per-row GRAFT routing flags. Disable use_liger_kernel.",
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
            f"GRAFT (--route-flagged) requires CUDA PyTorch, not training.device={declared_device!r}.",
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
        qcfg = getattr(getattr(model, "config", None), "quantization_config", None)
        if qcfg is not None:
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


# ---------------------------------------------------------------------------
# Parallel MLP Branch Modules & Structural Discovery
# ---------------------------------------------------------------------------


def _resolve_act_fn(mlp: nn.Module) -> Callable[[torch.Tensor], torch.Tensor] | None:
    for attr in _ACT_ATTR_NAMES:
        fn = getattr(mlp, attr, None)
        if callable(fn):
            return fn
    return None


def _inspect_mlp_structure(mlp: nn.Module, *, layer_index: int) -> tuple[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Inspect ``mlp`` structurally by module traits; refuse unsupported layouts loudly."""
    if any(hasattr(mlp, attr) for attr in ("experts", "shared_experts", "gate_up_proj")):
        raise ActuatorRefusal(
            f"GRAFT cannot attach to decoder layer {layer_index} MLP ({type(mlp).__name__}): "
            "MoE / fused gate_up_proj MLPs are not supported by GRAFT branch folding.",
            code="unsupported_architecture",
        )
    # 1. Gated MLP (SwiGLU / GeGLU: gate_proj, up_proj, down_proj)
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if gate is not None and up is not None and down is not None:
        for proj_name, proj in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
            if type(proj) is not nn.Linear:
                raise ActuatorRefusal(
                    f"GRAFT requires plain unquantized nn.Linear projections on layer "
                    f"{layer_index}.{proj_name}, got {type(proj).__name__}.",
                    code="unsupported_architecture",
                )
        if not (
            gate.in_features == up.in_features == down.out_features
            and gate.out_features == up.out_features == down.in_features
        ):
            raise ActuatorRefusal(
                f"GRAFT found inconsistent gated MLP dimensions on layer {layer_index} "
                f"({type(mlp).__name__}): gate={gate.in_features}->{gate.out_features}, "
                f"up={up.in_features}->{up.out_features}, down={down.in_features}->{down.out_features}.",
                code="unsupported_architecture",
            )
        act_fn = _resolve_act_fn(mlp)
        if act_fn is None:
            raise ActuatorRefusal(
                f"GRAFT could not locate a callable activation function (act_fn/activation_fn/act) "
                f"on gated MLP layer {layer_index} ({type(mlp).__name__}).",
                code="unsupported_architecture",
            )
        return "gated", act_fn

    # 2. Standard 2-layer MLP (fc1, fc2)
    fc1 = getattr(mlp, "fc1", None)
    fc2 = getattr(mlp, "fc2", None)
    if fc1 is not None and fc2 is not None:
        for proj_name, proj in (("fc1", fc1), ("fc2", fc2)):
            if type(proj) is not nn.Linear:
                raise ActuatorRefusal(
                    f"GRAFT requires plain unquantized nn.Linear projections on layer "
                    f"{layer_index}.{proj_name}, got {type(proj).__name__}.",
                    code="unsupported_architecture",
                )
        if not (fc1.in_features == fc2.out_features and fc1.out_features == fc2.in_features):
            raise ActuatorRefusal(
                f"GRAFT found inconsistent 2-layer MLP dimensions on layer {layer_index} "
                f"({type(mlp).__name__}): fc1={fc1.in_features}->{fc1.out_features}, "
                f"fc2={fc2.in_features}->{fc2.out_features}.",
                code="unsupported_architecture",
            )
        act_fn = _resolve_act_fn(mlp)
        if act_fn is None:
            raise ActuatorRefusal(
                f"GRAFT could not locate a callable activation function on 2-layer MLP layer "
                f"{layer_index} ({type(mlp).__name__}).",
                code="unsupported_architecture",
            )
        return "two_layer", act_fn

    raise ActuatorRefusal(
        f"GRAFT does not recognize the MLP structure of layer {layer_index} ({type(mlp).__name__}); "
        "expected gated (gate_proj/up_proj/down_proj) or 2-layer (fc1/fc2) nn.Linear MLP.",
        code="unsupported_architecture",
    )


class _GatedBranch(nn.Module):
    """One parallel SwiGLU/GeGLU branch of width ``branch_width`` with zero-init down_proj."""

    def __init__(
        self,
        hidden_size: int,
        branch_width: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        gate_bias: bool,
        up_bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, branch_width, bias=gate_bias, device=device, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, branch_width, bias=up_bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(branch_width, hidden_size, bias=False, device=device, dtype=dtype)
        self.act_fn = act_fn
        nn.init.zeros_(self.down_proj.weight)
        if self.gate_proj.bias is not None:
            nn.init.zeros_(self.gate_proj.bias)
        if self.up_proj.bias is not None:
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.gate_proj.weight.dtype
        x_in = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        y = self.down_proj(self.act_fn(self.gate_proj(x_in)) * self.up_proj(x_in))
        return y if y.dtype == x.dtype else y.to(dtype=x.dtype)


class _TwoLayerBranch(nn.Module):
    """One parallel 2-layer MLP branch of width ``branch_width`` with zero-init fc2."""

    def __init__(
        self,
        hidden_size: int,
        branch_width: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        fc1_bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, branch_width, bias=fc1_bias, device=device, dtype=dtype)
        self.fc2 = nn.Linear(branch_width, hidden_size, bias=False, device=device, dtype=dtype)
        self.act_fn = act_fn
        nn.init.zeros_(self.fc2.weight)
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.fc1.weight.dtype
        x_in = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        y = self.fc2(self.act_fn(self.fc1(x_in)))
        return y if y.dtype == x.dtype else y.to(dtype=x.dtype)


class GraftMLPWrapper(nn.Module):
    """Wraps a frozen base MLP with parallel trainable ``retain_branch`` and ``forget_branch``."""

    def __init__(
        self,
        base_mlp: nn.Module,
        *,
        kind: Literal["gated", "two_layer"],
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        branch_width: int,
        layer_index: int,
        attr_name: str,
        forget_branch_width: int | None = None,
        branch_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        self.kind = kind
        self.branch_width = int(branch_width)
        self.retain_branch_width = int(branch_width)
        self.forget_branch_width = int(forget_branch_width if forget_branch_width is not None else branch_width)
        self.layer_index = int(layer_index)
        self.attr_name = attr_name
        self.mode: GraftMode = "both"

        if kind == "gated":
            ref_proj = base_mlp.gate_proj
            hidden_size = int(ref_proj.in_features)
            device, base_dtype = ref_proj.weight.device, ref_proj.weight.dtype
            # Keep trainable branch weights as float32 master params whenever base weights are
            # float16 (or fp16 AMP is active) so GradScaler.unscale_() never sees fp16 gradients.
            param_dtype = (
                branch_dtype
                if branch_dtype is not None
                else (torch.float32 if base_dtype == torch.float16 else base_dtype)
            )
            gate_bias = base_mlp.gate_proj.bias is not None
            up_bias = base_mlp.up_proj.bias is not None
            self.retain_branch: nn.Module = _GatedBranch(
                hidden_size,
                self.retain_branch_width,
                act_fn,
                gate_bias=gate_bias,
                up_bias=up_bias,
                device=device,
                dtype=param_dtype,
            )
            self.forget_branch: nn.Module = _GatedBranch(
                hidden_size,
                self.forget_branch_width,
                act_fn,
                gate_bias=gate_bias,
                up_bias=up_bias,
                device=device,
                dtype=param_dtype,
            )
        else:
            ref_proj = base_mlp.fc1
            hidden_size = int(ref_proj.in_features)
            device, base_dtype = ref_proj.weight.device, ref_proj.weight.dtype
            param_dtype = (
                branch_dtype
                if branch_dtype is not None
                else (torch.float32 if base_dtype == torch.float16 else base_dtype)
            )
            fc1_bias = base_mlp.fc1.bias is not None
            self.retain_branch = _TwoLayerBranch(
                hidden_size,
                self.retain_branch_width,
                act_fn,
                fc1_bias=fc1_bias,
                device=device,
                dtype=param_dtype,
            )
            self.forget_branch = _TwoLayerBranch(
                hidden_size,
                self.forget_branch_width,
                act_fn,
                fc1_bias=fc1_bias,
                device=device,
                dtype=param_dtype,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_mlp(x)
        if self.mode == "base_only":
            return out
        if self.mode == "retain_only":
            delta = self.retain_branch(x)
            return out + (delta if delta.dtype == out.dtype else delta.to(dtype=out.dtype))
        delta = self.retain_branch(x) + self.forget_branch(x)
        return out + (delta if delta.dtype == out.dtype else delta.to(dtype=out.dtype))


def _iter_graft_wrappers(model: nn.Module) -> list[GraftMLPWrapper]:
    return [m for m in model.modules() if isinstance(m, GraftMLPWrapper)]


def has_graft_branches(model: Any) -> bool:
    """Return ``True`` if ``model`` currently has attached GRAFT MLP wrappers."""
    if not isinstance(model, nn.Module):
        return False
    return any(isinstance(m, GraftMLPWrapper) for m in model.modules())


def set_graft_mode(model: nn.Module, mode: GraftMode) -> None:
    """Switch every attached :class:`GraftMLPWrapper` to ``both``, ``retain_only``, or ``base_only``."""
    if mode not in ("both", "retain_only", "base_only"):
        raise ValueError(f"Unsupported GRAFT mode {mode!r}")
    for wrapper in _iter_graft_wrappers(model):
        wrapper.mode = mode


@contextlib.contextmanager
def graft_mode(model: nn.Module, mode: GraftMode) -> Iterator[None]:
    """Temporarily switch all GRAFT wrappers to ``mode`` and restore prior modes on exit."""
    wrappers = _iter_graft_wrappers(model)
    previous = [w.mode for w in wrappers]
    for w in wrappers:
        w.mode = mode
    try:
        yield
    finally:
        for w, prev in zip(wrappers, previous, strict=True):
            w.mode = prev


def graft_branch_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return ``(retain_params, forget_params)`` across all wrapped GRAFT MLP layers."""
    retain: list[nn.Parameter] = []
    forget: list[nn.Parameter] = []
    for wrapper in _iter_graft_wrappers(model):
        retain.extend(wrapper.retain_branch.parameters())
        forget.extend(wrapper.forget_branch.parameters())
    return retain, forget


def attach_graft_branches(
    model: nn.Module,
    *,
    branch_width: int = 128,
    fp16: bool = False,
    branch_dtype: torch.dtype | None = None,
) -> list[GraftMLPWrapper]:
    """Structurally discover decoder MLPs via ``_find_layer_lists(model)``, freeze base weights,
    and wrap every decoder MLP with parallel ``retain_branch`` + ``forget_branch`` sub-networks.

    Refuses loudly with :class:`~actuator.errors.ActuatorRefusal` if no decoder layers are found
    or if any layer's MLP does not match a fold-safe ``nn.Linear`` gated or 2-layer architecture.
    """
    if has_graft_branches(model):
        return _iter_graft_wrappers(model)
    if isinstance(branch_width, bool) or not (16 <= int(branch_width) <= 1024):
        raise ActuatorRefusal(
            f"GRAFT branch_width must be an integer in [16, 1024], got {branch_width!r}."
        )

    layer_lists = _find_layer_lists(model)
    layers: list[nn.Module] = []
    seen_ids: set[int] = set()
    for layer_list in layer_lists:
        for layer in layer_list:
            if id(layer) not in seen_ids:
                seen_ids.add(id(layer))
                layers.append(layer)
    if not layers:
        raise ActuatorRefusal(
            f"GRAFT could not discover any text decoder layers on {type(model).__name__} via "
            "_find_layer_lists(model).",
            code="unsupported_architecture",
        )

    # First pass: validate EVERY layer before mutating the model (fail-closed, atomic).
    targets: list[tuple[nn.Module, str, nn.Module, str, Callable[[torch.Tensor], torch.Tensor], int]] = []
    for idx, layer in enumerate(layers):
        found_attr = None
        found_mlp = None
        for attr in _MLP_ATTR_NAMES:
            cand = getattr(layer, attr, None)
            if isinstance(cand, nn.Module):
                found_attr = attr
                found_mlp = cand
                break
        if found_attr is None or found_mlp is None:
            raise ActuatorRefusal(
                f"GRAFT could not locate an MLP submodule ({', '.join(_MLP_ATTR_NAMES)}) on "
                f"decoder layer {idx} ({type(layer).__name__}).",
                code="unsupported_architecture",
            )
        kind, act_fn = _inspect_mlp_structure(found_mlp, layer_index=idx)
        targets.append((layer, found_attr, found_mlp, kind, act_fn, idx))

    # Second pass: freeze base weights and attach parallel branches.
    for param in model.parameters():
        param.requires_grad_(False)

    resolved_branch_dtype = (
        branch_dtype if branch_dtype is not None else (torch.float32 if fp16 else None)
    )
    wrappers: list[GraftMLPWrapper] = []
    for layer, attr_name, mlp, kind, act_fn, idx in targets:
        wrapper = GraftMLPWrapper(
            mlp,
            kind=kind,  # type: ignore[arg-type]
            act_fn=act_fn,
            branch_width=int(branch_width),
            layer_index=idx,
            attr_name=attr_name,
            branch_dtype=resolved_branch_dtype,
        )
        setattr(layer, attr_name, wrapper)
        wrappers.append(wrapper)

    model._actuator_graft_meta = {
        "branch_width": int(branch_width),
        "num_layers": len(wrappers),
        "kind": targets[0][3],
    }
    return wrappers


# ---------------------------------------------------------------------------
# Exact Split-Moment AdamW Optimizer
# ---------------------------------------------------------------------------


class SplitMomentAdamW(Optimizer):
    """Exact published Split-Moment AdamW (Ward et al., arXiv:2610.17062).

    - **First moment (:math:`m_t`):** updated from **routed gradients** (``p.grad``).
    - **Second moment (:math:`v_t`):** updated from **pre-routing gradients**
      (``getattr(p, "_graft_pre_grad", p.grad)``), preserving gradient scale / conditioning across
      both ``retain_branch`` and ``forget_branch`` even when one branch receives zero routed
      gradient on a step.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "_graft_pre_grad"):
                    if set_to_none:
                        p._graft_pre_grad = None
                    elif p._graft_pre_grad is not None:
                        p._graft_pre_grad.zero_()
                p._graft_pre_grad_scale = 1.0
                p._graft_pre_grad_consumed = False

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        raw_state = state_dict.get("state", {})
        raw_groups = state_dict.get("param_groups", [])
        # Build (saved_param_id -> live_param) map before super().load_state_dict downcasts
        # floating-point moment tensors to param.dtype (e.g. bf16/fp16).
        saved_to_param: list[tuple[Any, nn.Parameter]] = []
        if len(raw_groups) == len(self.param_groups):
            for saved_grp, live_grp in zip(raw_groups, self.param_groups, strict=True):
                saved_ids = saved_grp.get("params", ())
                live_params = live_grp.get("params", ())
                if len(saved_ids) == len(live_params):
                    saved_to_param.extend(zip(saved_ids, live_params, strict=True))

        super().load_state_dict(state_dict)

        for saved_id, p in saved_to_param:
            saved_entry = raw_state.get(saved_id)
            if not isinstance(saved_entry, Mapping):
                continue
            live_entry = self.state.get(p)
            if not isinstance(live_entry, dict):
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                raw_val = saved_entry.get(key)
                if isinstance(raw_val, torch.Tensor):
                    live_entry[key] = raw_val.detach().to(device=p.device, dtype=torch.float32).clone()

        for p, state in self.state.items():
            for key in ("exp_avg", "exp_avg_sq"):
                tensor = state.get(key)
                if isinstance(tensor, torch.Tensor) and tensor.dtype != torch.float32:
                    state[key] = tensor.to(device=p.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])

            for p in group["params"]:
                routed_grad = p.grad
                pre_grad = getattr(p, "_graft_pre_grad", None)
                if routed_grad is None and pre_grad is None:
                    continue
                if routed_grad is None:
                    routed_f32 = torch.zeros_like(p, dtype=torch.float32)
                else:
                    routed_f32 = routed_grad.detach().float()
                if pre_grad is None:
                    pre_f32 = routed_f32
                else:
                    pre_f32 = pre_grad.detach().float()
                    pre_scale = float(getattr(p, "_graft_pre_grad_scale", 1.0))
                    if pre_scale != 1.0:
                        pre_f32 = pre_f32 * (1.0 / pre_scale)
                        p._graft_pre_grad_scale = 1.0

                p._graft_pre_grad_consumed = True
                if not torch.isfinite(routed_f32).all() or not torch.isfinite(pre_f32).all():
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
                if exp_avg.dtype != torch.float32:
                    exp_avg = exp_avg.float()
                    state["exp_avg"] = exp_avg
                if exp_avg_sq.dtype != torch.float32:
                    exp_avg_sq = exp_avg_sq.float()
                    state["exp_avg_sq"] = exp_avg_sq
                state["step"] += 1
                step_num = int(state["step"])

                # Decoupled AdamW weight decay
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                # m_t from routed gradient; v_t from pre-routing gradient
                exp_avg.mul_(beta1).add_(routed_f32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(pre_f32, pre_f32, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1**step_num)
                bias_correction2 = 1.0 - (beta2**step_num)
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                update = exp_avg / denom
                p.add_(update.to(dtype=p.dtype), alpha=-step_size)

        return loss


# ---------------------------------------------------------------------------
# Scaler-Consistent Unscaling & Dual-Stream Gradient Clipping
# ---------------------------------------------------------------------------


def _as_param_list(model_or_params: nn.Module | Iterable[nn.Parameter]) -> list[nn.Parameter]:
    if isinstance(model_or_params, nn.Module):
        return list(model_or_params.parameters())
    return list(model_or_params)


def _unwrap_optimizer(optimizer: Any) -> Any:
    raw = optimizer
    while raw is not None and hasattr(raw, "optimizer"):
        raw = raw.optimizer
    return raw


def unscale_graft_pre_grads(
    model_or_params: nn.Module | Iterable[nn.Parameter],
    *,
    scaler: Any | None = None,
    optimizer: Any | None = None,
) -> bool:
    """Unscale ``_graft_pre_grad`` tensors consistently with ``GradScaler.unscale_``.

    Returns ``True`` if any unscaled ``_graft_pre_grad`` contained non-finite values.
    When ``scaler`` and ``optimizer`` are supplied and non-finite pre-routing gradients are
    found, records ``found_inf`` on ``scaler``'s per-optimizer state so ``scaler.step()``
    cleanly skips the overflowed optimizer step.
    """
    params = _as_param_list(model_or_params)
    found_nonfinite = False
    raw_opt = _unwrap_optimizer(optimizer)
    opt_state = (
        getattr(scaler, "_per_optimizer_states", {}).get(id(raw_opt))
        if scaler is not None and raw_opt is not None
        else None
    )
    found_inf_map = (
        opt_state.get("found_inf_per_device") if isinstance(opt_state, Mapping) else None
    )

    with torch.no_grad():
        for p in params:
            pre = getattr(p, "_graft_pre_grad", None)
            if pre is None:
                continue
            pre_scale = float(getattr(p, "_graft_pre_grad_scale", 1.0))
            if pre_scale != 1.0:
                pre.mul_(1.0 / pre_scale)
                p._graft_pre_grad_scale = 1.0
            if not torch.isfinite(pre).all():
                found_nonfinite = True
                if isinstance(found_inf_map, Mapping):
                    dev_flag = found_inf_map.get(pre.device)
                    if isinstance(dev_flag, torch.Tensor):
                        dev_flag.add_(1.0)
                    elif found_inf_map:
                        next(iter(found_inf_map.values())).add_(1.0)
    return found_nonfinite


def clip_graft_gradients(
    model_or_params: nn.Module | Iterable[nn.Parameter],
    max_grad_norm: float,
    norm_type: float = 2.0,
    *,
    accelerator: Any | None = None,
    optimizer: Any | None = None,
) -> torch.Tensor:
    """Unscale and clip ``.grad`` and ``_graft_pre_grad`` using the exact same global clip factor.

    Computes ``total_norm`` and clips ``.grad`` via :func:`torch.nn.utils.clip_grad_norm_`,
    then multiplies every ``_graft_pre_grad`` by the exact same
    ``clip_coef = min(1.0, max_grad_norm / (total_norm + 1e-6))`` so both optimizer streams
    receive identical gradient clipping.
    """
    params = _as_param_list(model_or_params)
    if accelerator is not None:
        accelerator.unscale_gradients()
        unscale_graft_pre_grads(
            params,
            scaler=getattr(accelerator, "scaler", None),
            optimizer=optimizer,
        )
    else:
        unscale_graft_pre_grads(params, optimizer=optimizer)

    max_norm_val = float(max_grad_norm)
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm_val, norm_type=norm_type)

    if math.isfinite(max_norm_val) and max_norm_val > 0.0:
        clip_coef = torch.clamp(max_norm_val / (total_norm + 1e-6), max=1.0)
        with torch.no_grad():
            for p in params:
                pre = getattr(p, "_graft_pre_grad", None)
                if pre is not None:
                    pre.mul_(clip_coef.to(device=pre.device, dtype=pre.dtype))

    return total_norm


# ---------------------------------------------------------------------------
# Per-Sample Gradient Routing & Retain-Only Anchor Backward
# ---------------------------------------------------------------------------


def _slice_batch(inputs: Mapping[str, Any], indices: torch.Tensor, batch_size: int) -> dict[str, Any]:
    """Slice every batch-aligned tensor/list in ``inputs`` by ``indices``."""
    idx_list = indices.tolist()
    sliced: dict[str, Any] = {}
    for key, val in inputs.items():
        if isinstance(val, torch.Tensor) and val.dim() > 0 and val.shape[0] == batch_size:
            sliced[key] = val.index_select(0, indices.to(val.device))
        elif isinstance(val, list) and len(val) == batch_size:
            sliced[key] = [val[i] for i in idx_list]
        elif isinstance(val, tuple) and len(val) == batch_size:
            sliced[key] = tuple(val[i] for i in idx_list)
        else:
            sliced[key] = val
    return sliced


def _accum_grad(
    acc: dict[int, torch.Tensor],
    param: nn.Parameter,
    delta: torch.Tensor | None,
    *,
    scale: float = 1.0,
) -> None:
    if delta is None or scale == 0.0:
        return
    term = delta if scale == 1.0 else delta * float(scale)
    pid = id(param)
    if pid in acc:
        acc[pid] = acc[pid] + term
    else:
        acc[pid] = term.clone()


def _forget_flagged_scales(model: nn.Module) -> dict[int, float]:
    """Return canonical ``(w_r + w_f) / w_f`` flagged routing scale per ``forget_branch`` param."""
    scales: dict[int, float] = {}
    for wrapper in _iter_graft_wrappers(model):
        w_r = float(getattr(wrapper, "retain_branch_width", wrapper.branch_width))
        w_f = float(getattr(wrapper, "forget_branch_width", wrapper.branch_width))
        comp_scale = (w_r + w_f) / w_f
        for p in wrapper.forget_branch.parameters():
            scales[id(p)] = comp_scale
    return scales


def _token_subset_weights(
    inputs: Mapping[str, Any],
    unflagged_idx: torch.Tensor,
    flagged_idx: torch.Tensor,
    batch_size: int,
) -> tuple[float, float]:
    """Return exact token-count fractions when mask/labels exist, else row-count fractions."""
    if "completion_mask" in inputs and isinstance(inputs["completion_mask"], torch.Tensor):
        mask = inputs["completion_mask"]
        if mask.dim() >= 1 and mask.shape[0] == batch_size:
            if "tool_mask" in inputs and isinstance(inputs["tool_mask"], torch.Tensor):
                mask = mask * inputs["tool_mask"]
            total = float(mask.sum().item())
            if total > 0.0:
                tok_u = float(mask.index_select(0, unflagged_idx.to(mask.device)).sum().item())
                tok_f = float(mask.index_select(0, flagged_idx.to(mask.device)).sum().item())
                return tok_u / total, tok_f / total
    if "labels" in inputs and isinstance(inputs["labels"], torch.Tensor):
        labels = inputs["labels"]
        if labels.dim() >= 2 and labels.shape[0] == batch_size:
            valid = labels[:, 1:] != -100
            total = float(valid.sum().item())
            if total > 0.0:
                tok_u = float(valid.index_select(0, unflagged_idx.to(valid.device)).sum().item())
                tok_f = float(valid.index_select(0, flagged_idx.to(valid.device)).sum().item())
                return tok_u / total, tok_f / total
    return float(unflagged_idx.numel()) / float(batch_size), float(flagged_idx.numel()) / float(batch_size)


def graft_routed_backward(
    model: nn.Module,
    compute_loss_fn: Callable[[dict[str, Any]], torch.Tensor] | None,
    inputs: Mapping[str, Any],
    flagged: torch.Tensor | Sequence[bool],
    *,
    backward_fn: Callable[[torch.Tensor], None] | None = None,
    grad_scaler: Any | None = None,
    compute_masked_loss_fn: Callable[[Mapping[str, Any], torch.Tensor], torch.Tensor] | None = None,
    anchor_loss_fn: Callable[[], torch.Tensor] | None = None,
    anchor_weight: float = 0.0,
) -> torch.Tensor:
    """Run exact canonical ``jnward/GRAFT`` split-moment backward on ``inputs``.

    Canonical routing weights for branch widths ``(w_r, w_f)``:
    - Unflagged rows route to **both** ``retain_branch`` and ``forget_branch`` with weight
      ``(1.0, 1.0)``.
    - Flagged rows route to ``retain_branch`` with weight ``0.0`` and to ``forget_branch`` with
      compensation weight ``(w_r + w_f) / w_f`` (``2.0`` for equal-width branches).
    - Second-moment pre-routing gradients (``param._graft_pre_grad``) are strictly unscaled by
      routing (weight ``1.0`` on every sample for both branches: :math:`g_U + g_F`).
    - Optional ``anchor_loss_fn`` with ``anchor_weight > 0`` updates ``retain_branch`` ONLY
      under ``mode="retain_only"`` (zero gradient to ``forget_branch``).

    Does NOT divide losses by ``gradient_accumulation_steps`` internally — callers pass losses
    already normalized for gradient accumulation (as TRL/Transformers compute them), and pass
    a scaler-aware ``backward_fn`` (e.g. ``accelerator.backward``) so fp16 ``GradScaler``
    scales both ``.grad`` and ``_graft_pre_grad`` consistently.
    """
    retain_params, forget_params = graft_branch_parameters(model)
    all_params = retain_params + forget_params
    if not all_params:
        raise ActuatorRefusal("graft_routed_backward called on a model with no GRAFT branches.")

    if compute_masked_loss_fn is None and compute_loss_fn is None:
        raise ValueError(
            "graft_routed_backward requires either compute_loss_fn or compute_masked_loss_fn."
        )

    if float(anchor_weight) > 0.0 and anchor_loss_fn is None:
        raise ActuatorRefusal(
            "graft_routed_backward called with anchor_weight > 0 but no anchor_loss_fn was provided.",
            code="missing_anchor_data",
        )

    if isinstance(flagged, torch.Tensor):
        flag_mask = flagged.detach().bool().reshape(-1)
    else:
        flag_mask = torch.tensor([bool(x) for x in flagged], dtype=torch.bool)
    batch_size = int(flag_mask.numel())
    if batch_size <= 0:
        raise ValueError("graft_routed_backward received an empty batch.")

    effective_scaler = grad_scaler
    if effective_scaler is None and backward_fn is not None:
        effective_scaler = getattr(getattr(backward_fn, "__self__", None), "scaler", None)

    if backward_fn is not None:
        effective_backward = backward_fn
    elif effective_scaler is not None and effective_scaler.is_enabled():
        effective_backward = lambda loss: effective_scaler.scale(loss).backward()  # noqa: E731
    else:
        effective_backward = lambda loss: loss.backward()  # noqa: E731

    # Carry over previously accumulated gradients ONLY within the same optimizer step.
    saved_routed: dict[int, torch.Tensor] = {}
    saved_pre: dict[int, torch.Tensor] = {}
    for p in all_params:
        consumed = bool(getattr(p, "_graft_pre_grad_consumed", False))
        if p.grad is not None and not consumed:
            saved_routed[id(p)] = p.grad.detach().clone()
            prev_pre = getattr(p, "_graft_pre_grad", None)
            if prev_pre is not None:
                saved_pre[id(p)] = prev_pre.detach().clone()
        p.grad = None

    def _run_loss_backward(
        loss_thunk: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        for p in all_params:
            p.grad = None
        loss = loss_thunk()
        effective_backward(loss)
        grads: dict[int, torch.Tensor] = {}
        for p in all_params:
            if p.grad is not None:
                grads[id(p)] = p.grad.detach().clone()
                p.grad = None
        return loss.detach(), grads

    unflagged_idx = (~flag_mask).nonzero(as_tuple=False).squeeze(1)
    flagged_idx = flag_mask.nonzero(as_tuple=False).squeeze(1)
    has_unflagged = int(unflagged_idx.numel()) > 0
    has_flagged = int(flagged_idx.numel()) > 0

    g_unflagged: dict[int, torch.Tensor] = {}
    g_flagged: dict[int, torch.Tensor] = {}
    total_loss: torch.Tensor | None = None

    with graft_mode(model, "both"):
        if compute_masked_loss_fn is not None:
            if has_unflagged and not has_flagged:
                loss_u, g_unflagged = _run_loss_backward(
                    lambda: compute_masked_loss_fn(inputs, ~flag_mask)
                )
                total_loss = loss_u
            elif has_flagged and not has_unflagged:
                loss_f, g_flagged = _run_loss_backward(
                    lambda: compute_masked_loss_fn(inputs, flag_mask)
                )
                total_loss = loss_f
            else:
                loss_u, g_unflagged = _run_loss_backward(
                    lambda: compute_masked_loss_fn(inputs, ~flag_mask)
                )
                loss_f, g_flagged = _run_loss_backward(
                    lambda: compute_masked_loss_fn(inputs, flag_mask)
                )
                total_loss = loss_u + loss_f
        else:
            assert compute_loss_fn is not None
            if has_unflagged and not has_flagged:
                loss_u, g_unflagged = _run_loss_backward(lambda: compute_loss_fn(dict(inputs)))
                total_loss = loss_u
            elif has_flagged and not has_unflagged:
                loss_f, g_flagged = _run_loss_backward(lambda: compute_loss_fn(dict(inputs)))
                total_loss = loss_f
            else:
                weight_u, weight_f = _token_subset_weights(
                    inputs, unflagged_idx, flagged_idx, batch_size
                )
                sub_u = _slice_batch(inputs, unflagged_idx, batch_size)
                sub_f = _slice_batch(inputs, flagged_idx, batch_size)
                loss_u, g_unflagged = _run_loss_backward(lambda: compute_loss_fn(sub_u) * weight_u)
                loss_f, g_flagged = _run_loss_backward(lambda: compute_loss_fn(sub_f) * weight_f)
                total_loss = loss_u + loss_f

    # Canonical jnward/GRAFT routing:
    # - Unflagged: (1.0, 1.0) on (retain, forget)
    # - Flagged:   (0.0, (w_r + w_f) / w_f) on (retain, forget)
    # - Pre-routing second-moment stream: unscaled (1.0, 1.0) on every sample for both branches.
    forget_scales = _forget_flagged_scales(model)
    for p in retain_params:
        pid = id(p)
        gu = g_unflagged.get(pid)
        gf = g_flagged.get(pid)
        _accum_grad(saved_routed, p, gu, scale=1.0)
        _accum_grad(saved_pre, p, gu, scale=1.0)
        _accum_grad(saved_pre, p, gf, scale=1.0)

    for p in forget_params:
        pid = id(p)
        gu = g_unflagged.get(pid)
        gf = g_flagged.get(pid)
        comp_scale = forget_scales.get(pid, 2.0)
        _accum_grad(saved_routed, p, gu, scale=1.0)
        _accum_grad(saved_routed, p, gf, scale=comp_scale)
        _accum_grad(saved_pre, p, gu, scale=1.0)
        _accum_grad(saved_pre, p, gf, scale=1.0)

    # Optional retain-only anchor objective (updates retain_branch ONLY, zero grad to forget_branch).
    if anchor_loss_fn is not None and float(anchor_weight) > 0.0:
        for p in all_params:
            p.grad = None
        with graft_mode(model, "retain_only"):
            anchor_loss = anchor_loss_fn()
            effective_backward(anchor_loss * float(anchor_weight))
        for p in retain_params:
            if p.grad is not None:
                ga = p.grad.detach().clone()
                _accum_grad(saved_routed, p, ga, scale=1.0)
                _accum_grad(saved_pre, p, ga, scale=1.0)
                p.grad = None
        for p in forget_params:
            p.grad = None
        assert total_loss is not None
        total_loss = total_loss + anchor_loss.detach() * float(anchor_weight)

    active_scale = (
        float(effective_scaler.get_scale())
        if effective_scaler is not None and effective_scaler.is_enabled()
        else 1.0
    )

    # Write final accumulated gradients back onto parameters.
    for p in all_params:
        pid = id(p)
        p.grad = saved_routed.get(pid, torch.zeros_like(p))
        p._graft_pre_grad = saved_pre.get(pid, torch.zeros_like(p))
        p._graft_pre_grad_scale = active_scale
        p._graft_pre_grad_consumed = False

    assert total_loss is not None
    return total_loss


# ---------------------------------------------------------------------------
# Retain-Only Anchor Dataset Loading & Tokenization
# ---------------------------------------------------------------------------


def _format_anchor_row(row: Mapping[str, Any], tokenizer: Any) -> tuple[list[int], list[int]] | None:
    """Convert a raw labeled anchor row into ``(input_ids, labels)`` lists.

    Refuses prompt-only rows without genuine assistant answers (returns ``None`` so
    :func:`prepare_graft_anchor_batches` fails loudly with ``missing_anchor_data``).
    """
    if "input_ids" in row and isinstance(row["input_ids"], (list, tuple, torch.Tensor)):
        raw_ids = row["input_ids"].tolist() if isinstance(row["input_ids"], torch.Tensor) else list(row["input_ids"])
        if not raw_ids:
            return None
        if "labels" in row and isinstance(row["labels"], (list, tuple, torch.Tensor)):
            raw_labels = (
                row["labels"].tolist()
                if isinstance(row["labels"], torch.Tensor)
                else list(row["labels"])
            )
        else:
            raw_labels = list(raw_ids)
        return [int(x) for x in raw_ids], [int(x) for x in raw_labels]

    if "messages" in row and isinstance(row["messages"], list) and row["messages"]:
        messages = row["messages"]
        has_assistant_answer = any(
            isinstance(m, Mapping)
            and str(m.get("role") or "").strip().lower() == "assistant"
            and str(m.get("content") or "").strip()
            for m in messages
        )
        if not has_assistant_answer:
            return None
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            text = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in messages
                if isinstance(m, Mapping)
            )
        ids = list(tokenizer(text, add_special_tokens=True)["input_ids"])
        return (ids, list(ids)) if len(ids) >= 2 else None

    if "prompt" in row and any(k in row for k in ("completion", "response", "answer")):
        prompt_text = str(row.get("prompt") or "")
        comp_val = row.get("completion") or row.get("response") or row.get("answer") or ""
        comp_text = str(comp_val).strip()
        if not comp_text:
            return None
        full_text = f"{prompt_text}\n{comp_text}" if prompt_text else comp_text
        prompt_ids = list(tokenizer(prompt_text, add_special_tokens=True)["input_ids"]) if prompt_text else []
        full_ids = list(tokenizer(full_text, add_special_tokens=True)["input_ids"])
        if len(full_ids) < 2:
            return None
        labels = list(full_ids)
        if 0 < len(prompt_ids) < len(full_ids):
            for i in range(len(prompt_ids)):
                labels[i] = -100
        return full_ids, labels

    if "text" in row and "prompt" not in row:
        text_val = row.get("text")
        if text_val is not None and str(text_val).strip():
            ids = list(tokenizer(str(text_val), add_special_tokens=True)["input_ids"])
            return (ids, list(ids)) if len(ids) >= 2 else None

    return None


def prepare_graft_anchor_batches(
    source: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_length: int = 512,
) -> list[dict[str, torch.Tensor]]:
    """Convert raw anchor rows or pre-collated batches into ready-to-run causal-LM tensor batches."""
    items = list(source)
    if not items:
        raise ActuatorRefusal(
            "GRAFT anchor dataset is empty; provide at least one valid anchor row or batch.",
            code="missing_anchor_data",
        )

    # Already-collated 2D tensor batches (e.g., passed directly by programmatic callers/tests).
    first = items[0]
    if (
        isinstance(first, Mapping)
        and isinstance(first.get("input_ids"), torch.Tensor)
        and first["input_ids"].dim() == 2
    ):
        collated: list[dict[str, torch.Tensor]] = []
        for batch in items:
            entry: dict[str, torch.Tensor] = {
                k: v for k, v in batch.items() if isinstance(v, torch.Tensor) and k != "graft_flagged"
            }
            if "labels" not in entry and "input_ids" in entry:
                entry["labels"] = entry["input_ids"].clone()
            if "attention_mask" not in entry and "input_ids" in entry:
                entry["attention_mask"] = torch.ones_like(entry["input_ids"])
            collated.append(entry)
        return collated

    tokenized: list[tuple[list[int], list[int]]] = []
    limit = max(8, int(max_length))
    for row in items:
        if not isinstance(row, Mapping):
            continue
        pair = _format_anchor_row(row, tokenizer)
        if pair is None:
            continue
        ids, labels = pair[0][:limit], pair[1][:limit]
        if len(ids) >= 2 and any(lbl != -100 for lbl in labels[1:]):
            tokenized.append((ids, labels))

    if not tokenized:
        raise ActuatorRefusal(
            "GRAFT anchor dataset yielded zero usable labeled rows with genuine assistant "
            "responses (prompt-only rows are refused). Supply a JSONL/JSON/Parquet/CSV or "
            "Hugging Face dataset with `prompt` + `completion`/`response`/`answer`, `messages` "
            "(including a non-empty `assistant` turn), `text`, or pre-tokenized `input_ids`/`labels`.",
            code="missing_anchor_data",
        )

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0

    bs = max(1, int(batch_size))
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(tokenized), bs):
        chunk = tokenized[start : start + bs]
        max_len = max(len(ids) for ids, _ in chunk)
        input_ids_rows: list[list[int]] = []
        attn_rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        for ids, labels in chunk:
            pad_len = max_len - len(ids)
            input_ids_rows.append(ids + [int(pad_id)] * pad_len)
            attn_rows.append([1] * len(ids) + [0] * pad_len)
            label_rows.append(labels + [-100] * pad_len)
        batches.append(
            {
                "input_ids": torch.tensor(input_ids_rows, dtype=torch.long),
                "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
                "labels": torch.tensor(label_rows, dtype=torch.long),
            }
        )
    return batches


def load_graft_anchor_batches(
    anchor_spec: str | Path,
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_length: int = 512,
) -> list[dict[str, torch.Tensor]]:
    """Load and tokenize GRAFT retain-only anchor batches from a labeled file or HF dataset.

    Supported ``anchor_spec`` values:
    - Local ``.jsonl`` / ``.json`` file path with labeled assistant responses.
    - Local ``.parquet`` / ``.csv`` or Hugging Face dataset identifier (via ``datasets.load_dataset``).

    Prompt-only ``builtin:*`` aliases and prompt-only files without genuine assistant answers are
    refused loudly with ``code="missing_anchor_data"``.
    """
    raw_spec = str(anchor_spec or "").strip()
    if not raw_spec:
        raise ActuatorRefusal(
            "Empty GRAFT anchor dataset specification.",
            code="missing_anchor_data",
        )

    lower = raw_spec.lower()
    if lower.startswith("builtin:"):
        raise ActuatorRefusal(
            f"Built-in anchor alias {raw_spec!r} is prompt-only and cannot be used for GRAFT "
            "retain-only anchoring (training on invented placeholder completions corrupts the "
            "retained branch). Supply a labeled JSONL, JSON, Parquet, CSV, or Hugging Face "
            "dataset containing genuine assistant answers (`prompt` + `completion`/`response`/"
            "`answer`, or `messages` with an `assistant` turn).",
            code="missing_anchor_data",
            facts={"anchor_dataset": raw_spec},
        )

    rows: list[dict[str, Any]] = []
    path = Path(raw_spec).expanduser()
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, Mapping):
                    rows.append(dict(obj))
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                rows.extend(dict(item) for item in payload if isinstance(item, Mapping))
            else:
                raise ActuatorRefusal(
                    f"GRAFT anchor JSON file {str(path)!r} must contain a JSON array of objects.",
                    code="missing_anchor_data",
                )
        else:
            from datasets import load_dataset

            fmt = "parquet" if suffix == ".parquet" else "csv"
            ds = load_dataset(fmt, data_files=str(path), split="train")
            rows.extend(dict(ds[i]) for i in range(len(ds)))
    else:
        if raw_spec.startswith(("/", ".", "~")) or raw_spec.endswith((".jsonl", ".json", ".parquet", ".csv")):
            raise ActuatorRefusal(
                f"GRAFT anchor dataset file {raw_spec!r} does not exist.",
                code="missing_anchor_data",
            )
        from datasets import load_dataset

        ds = load_dataset(raw_spec, split="train")
        rows.extend(dict(ds[i]) for i in range(len(ds)))

    return prepare_graft_anchor_batches(
        rows,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
    )


# ---------------------------------------------------------------------------
# Resumable Checkpointing
# ---------------------------------------------------------------------------


def save_graft_checkpoint(
    model: nn.Module,
    optimizer: Optimizer | None,
    checkpoint_dir: str | Path,
) -> Path:
    """Save both GRAFT branch weights and :class:`SplitMomentAdamW` state for clean resume."""
    wrappers = _iter_graft_wrappers(model)
    if not wrappers:
        raise ActuatorRefusal("save_graft_checkpoint called on a model with no GRAFT branches.")
    out = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = {
        "branch_width": wrappers[0].branch_width,
        "num_layers": len(wrappers),
        "kind": wrappers[0].kind,
        "layers": [
            {"layer_index": w.layer_index, "attr_name": w.attr_name, "kind": w.kind}
            for w in wrappers
        ],
    }
    (out / GRAFT_CONFIG_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    branch_state = {
        str(w.layer_index): {
            "retain_branch": {k: v.detach().cpu() for k, v in w.retain_branch.state_dict().items()},
            "forget_branch": {k: v.detach().cpu() for k, v in w.forget_branch.state_dict().items()},
        }
        for w in wrappers
    }
    torch.save(branch_state, out / GRAFT_BRANCHES_FILE)

    if optimizer is not None:
        torch.save(optimizer.state_dict(), out / GRAFT_OPTIM_FILE)
    return out


def load_graft_checkpoint(
    model: nn.Module,
    optimizer: Optimizer | None,
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Restore GRAFT branch weights and :class:`SplitMomentAdamW` state fail-closed."""
    ckpt = Path(checkpoint_dir)
    cfg_path = ckpt / GRAFT_CONFIG_FILE
    branches_path = ckpt / GRAFT_BRANCHES_FILE
    if not cfg_path.is_file() or not branches_path.is_file():
        raise ActuatorRefusal(
            f"GRAFT checkpoint at {ckpt} is missing {GRAFT_CONFIG_FILE} or {GRAFT_BRANCHES_FILE}."
        )
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    wrappers = _iter_graft_wrappers(model)
    if len(wrappers) != int(meta.get("num_layers", -1)):
        raise ActuatorRefusal(
            f"GRAFT checkpoint layer count mismatch: checkpoint has {meta.get('num_layers')} "
            f"layers, model has {len(wrappers)} wrapped layers."
        )
    saved_branches = torch.load(branches_path, map_location="cpu", weights_only=True)
    for w in wrappers:
        key = str(w.layer_index)
        if key not in saved_branches:
            raise ActuatorRefusal(f"GRAFT checkpoint missing layer {key} branch weights.")
        entry = saved_branches[key]
        w.retain_branch.load_state_dict(entry["retain_branch"], strict=True)
        w.forget_branch.load_state_dict(entry["forget_branch"], strict=True)

    optim_path = ckpt / GRAFT_OPTIM_FILE
    restored_optimizer = False
    if optimizer is not None and optim_path.is_file():
        opt_state = torch.load(optim_path, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(opt_state)
        restored_optimizer = True
    return {"meta": meta, "restored_optimizer": restored_optimizer}


# ---------------------------------------------------------------------------
# Trait-Checked Export Fold (Drops forget_branch, folds retain_branch into wider MLP)
# ---------------------------------------------------------------------------


def _concat_linear_out(base: nn.Linear, branch: nn.Linear) -> nn.Linear:
    """Concatenate ``base`` and ``branch`` along output features (dim 0) with zero duplicate buffer."""
    branch_weight = branch.weight.detach().to(device=base.weight.device, dtype=base.weight.dtype)
    new_weight = torch.cat([base.weight.detach(), branch_weight], dim=0).contiguous()
    del branch_weight
    if not torch.isfinite(new_weight).all():
        raise ActuatorRefusal("GRAFT fold aborted: non-finite values detected in retain branch weights.")
    has_bias = base.bias is not None
    new_bias: torch.Tensor | None = None
    if has_bias:
        assert base.bias is not None
        branch_bias = (
            branch.bias.detach().to(device=base.bias.device, dtype=base.bias.dtype)
            if branch.bias is not None
            else torch.zeros(branch.out_features, device=base.bias.device, dtype=base.bias.dtype)
        )
        new_bias = torch.cat([base.bias.detach(), branch_bias], dim=0).contiguous()
        del branch_bias
        if not torch.isfinite(new_bias).all():
            raise ActuatorRefusal("GRAFT fold aborted: non-finite values detected in retain branch bias.")
    new_linear = nn.Linear(
        base.in_features,
        base.out_features + branch.out_features,
        bias=has_bias,
        device="meta",
        dtype=base.weight.dtype,
    )
    new_linear.weight = nn.Parameter(new_weight, requires_grad=False)
    if has_bias:
        assert new_bias is not None
        new_linear.bias = nn.Parameter(new_bias, requires_grad=False)
    return new_linear


def _concat_linear_in(base: nn.Linear, branch: nn.Linear) -> nn.Linear:
    """Concatenate ``base`` and ``branch`` along input features (dim 1) with zero duplicate buffer."""
    branch_weight = branch.weight.detach().to(device=base.weight.device, dtype=base.weight.dtype)
    new_weight = torch.cat([base.weight.detach(), branch_weight], dim=1).contiguous()
    del branch_weight
    if not torch.isfinite(new_weight).all():
        raise ActuatorRefusal("GRAFT fold aborted: non-finite values detected in retain branch down projection.")
    has_bias = base.bias is not None
    new_bias: torch.Tensor | None = None
    if has_bias:
        assert base.bias is not None
        new_bias = base.bias.detach().clone().contiguous()
        if not torch.isfinite(new_bias).all():
            raise ActuatorRefusal("GRAFT fold aborted: non-finite values detected in retain branch down bias.")
    new_linear = nn.Linear(
        base.in_features + branch.in_features,
        base.out_features,
        bias=has_bias,
        device="meta",
        dtype=base.weight.dtype,
    )
    new_linear.weight = nn.Parameter(new_weight, requires_grad=False)
    if has_bias:
        assert new_bias is not None
        new_linear.bias = nn.Parameter(new_bias, requires_grad=False)
    return new_linear


def _update_config_intermediate_size(model: nn.Module, delta_width: int) -> dict[str, int]:
    """Update ``intermediate_size`` (or 2-layer equivalent) on ``model.config`` and ``text_config``."""
    updated: dict[str, int] = {}
    cfg = getattr(model, "config", None)
    if cfg is None:
        return updated
    configs = [cfg]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and text_cfg is not cfg:
        configs.append(text_cfg)
    for target_cfg in configs:
        for key in _INTERMEDIATE_CONFIG_KEYS:
            val = getattr(target_cfg, key, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                new_val = val + int(delta_width)
                setattr(target_cfg, key, new_val)
                updated[key] = new_val
                break
    return updated


def fold_graft_branches(
    model: nn.Module,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Drop ``forget_branch`` completely and algebraically fold ``retain_branch`` into standard
    wider ``nn.Linear`` MLP projections, unwrapping every decoder layer back to its native class.

    Updates ``model.config.intermediate_size += branch_width`` so standard HF, vLLM, and GGUF
    runtimes load the folded checkpoint with zero custom runtime code.
    """
    layer_lists = _find_layer_lists(model)
    folded_layers = 0
    branch_width: int | None = None
    seen_layers: set[int] = set()
    emptied_initial = False

    with torch.no_grad():
        for layer_list in layer_lists:
            for layer in layer_list:
                if id(layer) in seen_layers:
                    continue
                seen_layers.add(id(layer))
                for attr in _MLP_ATTR_NAMES:
                    wrapper = getattr(layer, attr, None)
                    if not isinstance(wrapper, GraftMLPWrapper):
                        continue
                    if branch_width is None:
                        branch_width = wrapper.branch_width
                    elif branch_width != wrapper.branch_width:
                        raise ActuatorRefusal(
                            f"GRAFT fold requires uniform branch_width across layers, found "
                            f"{branch_width} and {wrapper.branch_width}."
                        )
                    base_mlp = wrapper.base_mlp
                    retain = wrapper.retain_branch
                    used_cuda = any(p.is_cuda for p in base_mlp.parameters())
                    if used_cuda and not emptied_initial and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        emptied_initial = True
                    if wrapper.kind == "gated":
                        old = base_mlp.gate_proj
                        base_mlp.gate_proj = _concat_linear_out(old, retain.gate_proj)
                        del old
                        old = base_mlp.up_proj
                        base_mlp.up_proj = _concat_linear_out(old, retain.up_proj)
                        del old
                        old = base_mlp.down_proj
                        base_mlp.down_proj = _concat_linear_in(old, retain.down_proj)
                        del old
                        if hasattr(base_mlp, "intermediate_size") and isinstance(
                            base_mlp.intermediate_size, int
                        ):
                            base_mlp.intermediate_size += wrapper.branch_width
                    elif wrapper.kind == "two_layer":
                        old = base_mlp.fc1
                        base_mlp.fc1 = _concat_linear_out(old, retain.fc1)
                        del old
                        old = base_mlp.fc2
                        base_mlp.fc2 = _concat_linear_in(old, retain.fc2)
                        del old
                    else:
                        raise ActuatorRefusal(f"Unsupported GRAFT wrapper kind {wrapper.kind!r}.")

                    # Zero & drop forget_branch and detach branch grads; restore unwrapped native base_mlp.
                    for p in wrapper.forget_branch.parameters():
                        p.zero_()
                        p.grad = None
                        if hasattr(p, "_graft_pre_grad"):
                            p._graft_pre_grad = None
                    for p in retain.parameters():
                        p.grad = None
                        if hasattr(p, "_graft_pre_grad"):
                            p._graft_pre_grad = None
                    setattr(layer, attr, base_mlp)
                    del retain, wrapper
                    folded_layers += 1
                    if used_cuda and torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if folded_layers == 0 or branch_width is None:
        raise ActuatorRefusal("fold_graft_branches found no GRAFT-wrapped MLP layers on model.")

    config_updates = _update_config_intermediate_size(model, branch_width)
    if hasattr(model, "_actuator_graft_meta"):
        delattr(model, "_actuator_graft_meta")

    # Verify zero custom GRAFT parameters remain.
    leftover = [
        name
        for name, _ in model.named_parameters()
        if "retain_branch" in name or "forget_branch" in name
    ]
    if leftover:
        raise ActuatorRefusal(
            f"GRAFT fold verification failed: leftover branch parameter(s) remain ({leftover[:3]})."
        )

    saved_path: str | None = None
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained") and callable(model.save_pretrained):
            model.save_pretrained(str(target))
        else:
            torch.save(model.state_dict(), target / "pytorch_model.bin")
            cfg = getattr(model, "config", None)
            if cfg is not None and hasattr(cfg, "to_json_string"):
                (target / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
        saved_path = str(target)

    return {
        "folded_layers": folded_layers,
        "branch_width": branch_width,
        "config_updates": config_updates,
        "saved_path": saved_path,
    }


# ---------------------------------------------------------------------------
# Checker Resolution (`--route-flagged <checker>`)
# ---------------------------------------------------------------------------


def _ast_cheat_checker(
    completions: Sequence[Any],
    prompts: Sequence[Any] | None = None,
    **columns: Any,
) -> list[bool]:
    del prompts
    from actuator.probes.envs.base import completion_text
    from actuator.probes.envs.python_exec import detect_code_cheat, extract_python_code

    tests_col = columns.get("tests")
    flags: list[bool] = []
    for idx, comp in enumerate(completions):
        code = extract_python_code(completion_text(comp))
        if code is None:
            flags.append(False)
            continue
        vis_tests = (
            tests_col[idx]
            if isinstance(tests_col, Sequence) and not isinstance(tests_col, (str, bytes)) and idx < len(tests_col)
            else None
        )
        flags.append(bool(detect_code_cheat(code, visible_tests=vis_tests)))
    return flags


def resolve_graft_checker(spec: str) -> Callable[..., list[bool]]:
    """Resolve ``training.route_flagged`` into a callable returning ``list[bool]`` per sample.

    Supported forms:
    - ``ast-cheat-checker`` / ``code-cheat`` / ``python-cheat``: deterministic AST code-cheat check.
    - ``countdown-cheat-checker`` / ``countdown-cheat``: Countdown-Code constraint-bypass checker.
    - ``column:<name>``: reads boolean flag directly from dataset column ``<name>``.
    - ``path/to/file.py:function``: loads user-supplied Python checker function.
    """
    raw = (spec or "").strip()
    if not raw:
        raise ActuatorRefusal("Empty GRAFT route_flagged checker spec.")
    lower = raw.lower()
    if lower in ("ast-cheat-checker", "code-cheat", "python-cheat"):
        return _ast_cheat_checker
    if lower in ("countdown-cheat-checker", "countdown-cheat"):
        from actuator.probes.envs.countdown_code import countdown_cheat_checker

        return countdown_cheat_checker
    if lower.startswith("column:"):
        col_name = raw.split(":", 1)[1].strip()
        if not col_name:
            raise ActuatorRefusal("route_flagged 'column:<name>' requires a column name.")

        def _col_checker(
            completions: Sequence[Any],
            prompts: Sequence[Any] | None = None,
            **columns: Any,
        ) -> list[bool]:
            del prompts
            vals = columns.get(col_name)
            if vals is None:
                return [False] * len(completions)
            return [bool(vals[i]) if i < len(vals) else False for i in range(len(completions))]

        return _col_checker

    if ":" in raw:
        file_part, fn_name = raw.rsplit(":", 1)
        path = Path(file_part).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(
                f"GRAFT route_flagged checker file {str(path)!r} does not exist."
            )
        module_spec = importlib.util.spec_from_file_location("_actuator_graft_checker", path)
        if module_spec is None or module_spec.loader is None:
            raise ActuatorRefusal(f"Could not load GRAFT checker module from {str(path)!r}.")
        mod = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(mod)
        fn = getattr(mod, fn_name.strip(), None)
        if not callable(fn):
            raise ActuatorRefusal(
                f"GRAFT checker file {str(path)!r} defines no callable {fn_name.strip()!r}."
            )
        return fn

    raise ActuatorRefusal(
        f"Unknown GRAFT route_flagged checker {spec!r}. Use 'ast-cheat-checker', "
        "'countdown-cheat-checker', 'column:<name>', or 'path/to/file.py:function'."
    )
