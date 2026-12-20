"""Zero-inflation packed-GGUF model loader, modules, PEFT dispatcher & embedded tokenizer.

Clean-room Apache-2.0 implementation (zero dependency on ``unsloth``, ``unsloth_zoo``, or
runtime ``gguf`` PyPI).

Public classes:
- :class:`ActuatorGGUFLinear` — frozen packed ``uint8`` linear layer with optional fused row slice
- :class:`ActuatorGGUFOutputHead` — packed output projection (``lm_head``) with chunked loss hook
- :class:`ActuatorGGUFExpertParam` — frozen packed 3D MoE expert parameter (:class:`PackedExpertProtocol`)
- :class:`ActuatorGGUFLoraLayer` — PEFT ``LoraLayer`` keeping float ``lora_A``/``lora_B`` over packed base

Public loader & dispatch entry points:
- :func:`load_gguf_model_config`
- :func:`load_gguf_tokenizer`
- :func:`load_packed_gguf_model`
- :func:`register_peft_gguf_dispatch`
- :func:`is_gguf_linear`
- :func:`is_gguf_output_head`
"""

from __future__ import annotations

import logging
import math
import os
import types
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import torch
import torch.nn.functional as F
from torch import nn

from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes
from actuator.adapters.trl.fastpath.gguf_archs import (
    GGUFShardTensor,
    MergedGGUFIndex,
    build_fused_slice_specs,
    map_gguf_tensor_to_hf,
    merge_gguf_headers,
    resolve_hf_submodule_for_gguf,
    synthesize_hf_config,
)
from actuator.adapters.trl.fastpath.gguf_formats import (
    dequantize_tensor_torch,
    get_ggml_format,
    is_quantized_ggml_type,
)
from actuator.adapters.trl.fastpath.gguf_kernels import (
    dequantize_gguf,
    gguf_grouped_mm,
    gguf_linear,
)
from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41
from actuator.compress._gguf_contracts import (
    GGUF_SHARD_RE,
    FusedSliceSpec,
    GgufBaseManifest,
    TensorTierSpec,
    TierKind,
    expand_gguf_shard_patterns,
    is_packed_expert_param,
    resolve_gguf_shard_paths,
)
from actuator.compress._gguf_io import UNQUANTIZED_TYPES, sha256_file
from actuator.errors import ActuatorRefusal

__all__ = [
    "ActuatorGGUFExpertParam",
    "ActuatorGGUFLinear",
    "ActuatorGGUFLoraLayer",
    "ActuatorGGUFOutputHead",
    "install_packed_gguf_experts",
    "is_gguf_linear",
    "is_gguf_output_head",
    "load_gguf_model_config",
    "load_gguf_tokenizer",
    "load_packed_gguf_model",
    "register_peft_gguf_dispatch",
]

_LOG = logging.getLogger(__name__)
_REFUSED_LORA_INITS = ("pissa", "olora", "corda", "loftq")


# ---------------------------------------------------------------------------
# Packed GGUF modules & parameter subclasses
# ---------------------------------------------------------------------------

class ActuatorGGUFLinear(nn.Module):
    """Frozen packed GGML ``uint8`` linear layer (supports zero-copy fused row slicing)."""

    is_gguf_linear: bool = True
    is_gguf_output_head: bool = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ggml_type: int | str,
        packed_weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        row_offset: int = 0,
        row_count: int | None = None,
        weight_scale: torch.Tensor | None = None,
        gguf_name: str = "",
        tier_spec: TensorTierSpec | None = None,
        target_device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        spec = get_ggml_format(ggml_type)
        self.in_features = int(in_features)
        self.out_features = int(out_features if row_count is None else row_count)
        self.total_out_features = int(out_features)
        self.ggml_type = spec.type_id
        self.ggml_type_name = spec.name
        self.compute_dtype = compute_dtype
        self.row_offset = int(row_offset)
        self.row_count = int(row_count) if row_count is not None else None
        self.gguf_name = str(gguf_name)
        self.tier_spec = tier_spec
        self.target_device = (
            torch.device(target_device) if target_device is not None else packed_weight.device
        )

        w_u8 = packed_weight.detach()
        if w_u8.dtype != torch.uint8:
            w_u8 = w_u8.contiguous().view(torch.uint8)
        self.weight = nn.Parameter(w_u8, requires_grad=False)

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().to(compute_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        if weight_scale is not None:
            self.register_buffer("weight_scale", weight_scale.detach(), persistent=True)
        else:
            self.register_buffer("weight_scale", None, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> ActuatorGGUFLinear:
        """Preserve ``uint8`` storage on ``self.weight`` when callers cast module dtype."""
        old_weight = self._parameters.get("weight")
        if old_weight is not None:
            # Temporarily hide uint8 weight from dtype-casting fn; only apply device moves.
            self._parameters["weight"] = None
            try:
                super()._apply(fn, recurse=recurse)
            finally:
                if old_weight.is_meta:
                    self._parameters["weight"] = old_weight
                else:
                    probe = torch.empty(0, dtype=torch.float32, device=old_weight.device)
                    moved_probe = fn(probe)
                    if moved_probe.device != old_weight.device:
                        new_data = old_weight.data.to(device=moved_probe.device)
                        self._parameters["weight"] = nn.Parameter(new_data, requires_grad=False)
                    else:
                        self._parameters["weight"] = old_weight
            return self
        return super()._apply(fn, recurse=recurse)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Unpack this linear layer's (sliced) weights into a 2D float tensor ``(out, in)``."""
        from actuator.adapters.trl.fastpath.gguf_kernels import _slice_linear_weight_scale

        dt = dtype or self.compute_dtype
        spec = get_ggml_format(self.ggml_type)
        row_bytes = (self.in_features // spec.block_size) * spec.block_bytes
        w2d = self.weight.data.view(torch.uint8).reshape(-1, row_bytes)
        if self.row_count is not None or self.row_offset != 0:
            w2d = w2d[self.row_offset : self.row_offset + self.out_features]
        sliced_scale = _slice_linear_weight_scale(
            self.weight_scale,
            self.row_offset,
            self.out_features,
            self.total_out_features,
            self.in_features,
        )
        return dequantize_gguf(
            w2d,
            self.ggml_type,
            (self.out_features, self.in_features),
            dtype=dt,
            use_scratch=False,
            weight_scale=sliced_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gguf_linear(
            x,
            self.weight,
            self.ggml_type,
            (self.total_out_features, self.in_features),
            bias=self.bias,
            compute_dtype=self.compute_dtype,
            row_offset=self.row_offset,
            row_count=self.row_count,
            weight_scale=self.weight_scale,
        )

    def extra_repr(self) -> str:
        slice_str = (
            f", slice=[{self.row_offset}:{self.row_offset + self.out_features}]"
            if self.row_count is not None
            else ""
        )
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"ggml_type={self.ggml_type_name}, compute_dtype={self.compute_dtype}, "
            f"bias={self.bias is not None}{slice_str}"
        )


class ActuatorGGUFOutputHead(ActuatorGGUFLinear):
    """Frozen packed GGML ``lm_head`` projection paired with ``packed_chunked_causal_lm_loss``."""

    is_gguf_linear: bool = True
    is_gguf_output_head: bool = True


class ActuatorGGUFExpertParam(nn.Parameter):
    """Frozen packed 3D MoE expert parameter implementing :class:`PackedExpertProtocol`.

    Attributes satisfying :class:`actuator.compress._gguf_contracts.PackedExpertProtocol`:
    - ``is_packed_expert = True``
    - ``logical_shape: torch.Size`` — ``(E, out_features, in_features)``
    - ``compute_dtype: torch.dtype``
    - ``packed_scales: Any``
    - ``packed_transposed: bool``
    - ``dequantize(dtype=None) -> Tensor``
    """

    is_packed_expert: bool = True
    logical_shape: torch.Size
    compute_dtype: torch.dtype
    ggml_type: int
    packed_scales: Any
    packed_transposed: bool
    tier_spec: TensorTierSpec | None

    def __new__(
        cls,
        data: torch.Tensor,
        *,
        ggml_type: int | str,
        logical_shape: Sequence[int],
        compute_dtype: torch.dtype = torch.bfloat16,
        packed_scales: Any = None,
        packed_transposed: bool = False,
        tier_spec: TensorTierSpec | None = None,
        requires_grad: bool = False,
    ) -> Self:
        spec = get_ggml_format(ggml_type)
        raw = data.detach()
        if raw.dtype != torch.uint8:
            raw = raw.contiguous().view(torch.uint8)
        param = torch.Tensor._make_subclass(cls, raw, False)
        param.is_packed_expert = True
        param.ggml_type = spec.type_id
        param.logical_shape = torch.Size(tuple(int(d) for d in logical_shape))
        param.compute_dtype = compute_dtype
        param.packed_scales = packed_scales
        param.packed_transposed = bool(packed_transposed)
        param.tier_spec = tier_spec
        return param

    @property
    def packed_shape(self) -> tuple[int, int, int]:
        """Unpacked GGML storage layout ``(E, out_dim, in_dim)`` before optional transpose."""
        e, d1, d2 = (int(x) for x in self.logical_shape)
        return (e, d2, d1) if self.packed_transposed else (e, d1, d2)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Unpack all experts to ``logical_shape`` (transposed if ``packed_transposed``)."""
        dt = dtype or self.compute_dtype
        num_e, out_dim, in_dim = self.packed_shape
        out = dequantize_tensor_torch(
            self.data, self.ggml_type, (num_e, out_dim, in_dim), dtype=dt
        )
        if self.packed_scales is not None:
            s = self.packed_scales.to(device=out.device, dtype=out.dtype)
            if s.ndim == 1 and s.shape[0] == num_e:
                s = s.reshape(num_e, 1, 1)
            elif s.ndim == 2 and s.shape[0] == num_e:
                s = s.reshape(num_e, out_dim, 1) if s.shape[1] == out_dim else s.reshape(num_e, 1, in_dim)
            out = out * s
        return out.transpose(-1, -2).contiguous() if self.packed_transposed else out

    def dequant_expert_slice(
        self,
        expert_ids: Sequence[int] | torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Unpack only the requested expert indices (in ``logical_shape`` orientation)."""
        dt = dtype or self.compute_dtype
        num_e, out_dim, in_dim = self.packed_shape
        spec = get_ggml_format(self.ggml_type)
        e_bytes = out_dim * (in_dim // spec.block_size) * spec.block_bytes
        flat = self.data.view(torch.uint8).reshape(num_e, e_bytes)
        idx = (
            expert_ids.to(device=flat.device, dtype=torch.long)
            if isinstance(expert_ids, torch.Tensor)
            else torch.tensor(list(expert_ids), dtype=torch.long, device=flat.device)
        )
        sliced = flat.index_select(0, idx)
        k_win = int(idx.numel())
        out = dequantize_tensor_torch(sliced, self.ggml_type, (k_win, out_dim, in_dim), dtype=dt)
        if self.packed_scales is not None:
            sc = self.packed_scales
            if sc.ndim >= 1 and sc.shape[0] == num_e:
                sc = sc.index_select(0, idx.to(device=sc.device, dtype=torch.long))
                if sc.ndim == 1:
                    sc = sc.reshape(k_win, 1, 1)
                elif sc.ndim == 2:
                    sc = sc.reshape(k_win, out_dim, 1) if sc.shape[1] == out_dim else sc.reshape(k_win, 1, in_dim)
            out = out * sc.to(device=out.device, dtype=out.dtype)
        return out.transpose(-1, -2).contiguous() if self.packed_transposed else out

    def to(self, *args: Any, **kwargs: Any) -> ActuatorGGUFExpertParam:
        if self.is_meta:
            return self
        device, _, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is None or torch.device(device) == self.device:
            return self
        scales = (
            self.packed_scales.to(device, non_blocking=non_blocking)
            if isinstance(self.packed_scales, torch.Tensor)
            else self.packed_scales
        )
        return ActuatorGGUFExpertParam(
            self.data.to(device, non_blocking=non_blocking),
            ggml_type=self.ggml_type,
            logical_shape=self.logical_shape,
            compute_dtype=self.compute_dtype,
            packed_scales=scales,
            packed_transposed=self.packed_transposed,
            tier_spec=self.tier_spec,
        )

    def detach(self) -> ActuatorGGUFExpertParam:
        return ActuatorGGUFExpertParam(
            torch.Tensor.detach(self),
            ggml_type=self.ggml_type,
            logical_shape=self.logical_shape,
            compute_dtype=self.compute_dtype,
            packed_scales=self.packed_scales,
            packed_transposed=self.packed_transposed,
            tier_spec=self.tier_spec,
        )

    def __deepcopy__(self, memo: Any) -> ActuatorGGUFExpertParam:
        scales = (
            self.packed_scales.clone()
            if isinstance(self.packed_scales, torch.Tensor)
            else self.packed_scales
        )
        return ActuatorGGUFExpertParam(
            self.data.clone(),
            ggml_type=self.ggml_type,
            logical_shape=self.logical_shape,
            compute_dtype=self.compute_dtype,
            packed_scales=scales,
            packed_transposed=self.packed_transposed,
            tier_spec=self.tier_spec,
        )

    def __reduce_ex__(self, protocol: Any) -> Any:
        return (
            _rebuild_gguf_expert_param,
            (
                self.data,
                self.ggml_type,
                tuple(self.logical_shape),
                self.compute_dtype,
                self.packed_scales,
                self.packed_transposed,
                self.tier_spec,
            ),
        )

    def __repr__(self) -> str:
        spec = get_ggml_format(self.ggml_type)
        return (
            f"ActuatorGGUFExpertParam(logical_shape={tuple(self.logical_shape)}, "
            f"ggml_type={spec.name}, device={self.device})"
        )


def _rebuild_gguf_expert_param(
    data: torch.Tensor,
    ggml_type: int,
    logical_shape: tuple[int, ...],
    compute_dtype: torch.dtype,
    packed_scales: Any,
    packed_transposed: bool,
    tier_spec: TensorTierSpec | None,
) -> ActuatorGGUFExpertParam:
    return ActuatorGGUFExpertParam(
        data,
        ggml_type=ggml_type,
        logical_shape=logical_shape,
        compute_dtype=compute_dtype,
        packed_scales=packed_scales,
        packed_transposed=packed_transposed,
        tier_spec=tier_spec,
    )


def is_gguf_linear(module: Any) -> bool:
    """Return True if ``module`` is an :class:`ActuatorGGUFLinear` (including output head)."""
    return isinstance(module, ActuatorGGUFLinear) or bool(getattr(module, "is_gguf_linear", False))


def is_gguf_output_head(module: Any) -> bool:
    """Return True if ``module`` is an :class:`ActuatorGGUFOutputHead`."""
    return isinstance(module, ActuatorGGUFOutputHead) or bool(
        getattr(module, "is_gguf_output_head", False)
    )


# ---------------------------------------------------------------------------
# PEFT LoraLayer subclass & dispatcher for ActuatorGGUFLinear
# ---------------------------------------------------------------------------

def _build_lora_layer_class() -> type:
    """Build :class:`ActuatorGGUFLoraLayer` extending PEFT's ``LoraLayer``."""
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:  # pragma: no cover - optional peft dependency
        raise ImportError(
            "peft is required to instantiate ActuatorGGUFLoraLayer."
        ) from exc

    class _ActuatorGGUFLoraLayer(nn.Module, LoraLayer):
        """PEFT LoRA wrapper for :class:`ActuatorGGUFLinear` keeping float ``compute_dtype`` adapters."""

        def __init__(
            self,
            base_layer: ActuatorGGUFLinear,
            adapter_name: str,
            config: Any = None,
            r: int = 0,
            lora_alpha: int = 1,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Unsupported layer type .*ActuatorGGUF.* encountered",
                    category=UserWarning,
                )
                LoraLayer.__init__(self, base_layer, **kwargs)
            self._compute_dtype = getattr(base_layer, "compute_dtype", torch.bfloat16)
            self._adapter_device = getattr(base_layer, "target_device", base_layer.weight.device)
            self.fan_in_fan_out = False
            self._active_adapter = adapter_name
            init_opt = getattr(config, "init_lora_weights", True) if config is not None else kwargs.get("init_lora_weights", True)
            if isinstance(init_opt, str) and any(
                init_opt.lower().startswith(bad) for bad in _REFUSED_LORA_INITS
            ):
                raise ActuatorRefusal(
                    f"LoRA init {init_opt!r} mutates base weights and is incompatible with frozen "
                    f"packed-GGUF weights. Use standard Gaussian/default LoRA initialization.",
                    code="incompatible_block",
                    facts={"init_lora_weights": init_opt},
                )
            self.update_layer(
                adapter_name,
                r,
                lora_alpha=lora_alpha,
                config=config,
                **kwargs,
            )

        def _move_adapter_to_device_of_base_layer(
            self,
            adapter_name: str,
            device: torch.device | None = None,
        ) -> None:
            """Place adapter weights on execution device in float ``compute_dtype`` (NEVER ``uint8``)."""
            target_dev = device
            if target_dev is None:
                base = self.get_base_layer()
                target_dev = getattr(base, "target_device", None)
                if target_dev is None or target_dev.type == "meta":
                    w = getattr(base, "weight", None)
                    target_dev = w.device if (w is not None and w.device.type != "meta") else torch.device("cpu")
            # Keep trainable LoRA weights in float32 under float16 mixed precision so
            # AMP GradScaler never encounters FP16 trainable gradients.
            dt = torch.float32 if self._compute_dtype == torch.float16 else self._compute_dtype
            for layer_dict in (self.lora_A, self.lora_B):
                if adapter_name in layer_dict:
                    layer_dict[adapter_name].to(device=target_dev, dtype=dt)

        def merge(self, *args: Any, **kwargs: Any) -> None:
            raise ActuatorRefusal(
                "In-place merge() is not supported on frozen packed-GGUF weights. "
                "Export a llama.cpp-compatible adapter via --export lora-gguf instead.",
                code="incompatible_block",
                facts={"module": "ActuatorGGUFLoraLayer"},
            )

        def unmerge(self, *args: Any, **kwargs: Any) -> None:
            return None

        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            self._check_forward_args(x, *args, **kwargs)
            adapter_names = kwargs.pop("adapter_names", None)
            if adapter_names is not None:
                raise ActuatorRefusal(
                    "Mixed-batch adapter_names is not supported on ActuatorGGUFLoraLayer.",
                    code="incompatible_block",
                )

            result = self.base_layer(x, *args, **kwargs)
            if self.disable_adapters or self.merged:
                return result

            out_dtype = result.dtype
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                lora_a = self.lora_A[active_adapter]
                lora_b = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x_cast = x.to(device=lora_a.weight.device, dtype=lora_a.weight.dtype)
                delta = lora_b(lora_a(dropout(x_cast))) * scaling
                result = result + delta.to(device=result.device, dtype=out_dtype)
            return result

        def __repr__(self) -> str:
            return f"ActuatorGGUFLoraLayer({super().__repr__()})"

    _ActuatorGGUFLoraLayer.__name__ = "ActuatorGGUFLoraLayer"
    _ActuatorGGUFLoraLayer.__qualname__ = "ActuatorGGUFLoraLayer"
    return _ActuatorGGUFLoraLayer


try:
    ActuatorGGUFLoraLayer: type = _build_lora_layer_class()
except ImportError:  # pragma: no cover - allow import on base installs without peft
    ActuatorGGUFLoraLayer = object  # type: ignore[assignment]


_PEFT_DISPATCH_REGISTERED = False


def register_peft_gguf_dispatch() -> None:
    """Register :class:`ActuatorGGUFLinear` -> :class:`ActuatorGGUFLoraLayer` with PEFT cleanly.

    Idempotent and scoped strictly to :class:`ActuatorGGUFLinear`; standard ``nn.Linear`` and
    all other PEFT module types keep their exact upstream dispatch behavior.
    """
    global _PEFT_DISPATCH_REGISTERED, ActuatorGGUFLoraLayer
    if _PEFT_DISPATCH_REGISTERED:
        return
    from peft.tuners.lora.model import LoraModel
    from peft.tuners.tuners_utils import BaseTunerLayer

    if ActuatorGGUFLoraLayer is object:
        ActuatorGGUFLoraLayer = _build_lora_layer_class()

    orig_create = LoraModel._create_new_module
    orig_replace = LoraModel._replace_module
    if getattr(orig_create, "_actuator_gguf_patched", False):
        _PEFT_DISPATCH_REGISTERED = True
        return

    def _create_new_module_with_gguf(
        lora_config: Any,
        adapter_name: str,
        target: Any,
        **kwargs: Any,
    ) -> Any:
        base_target = target.get_base_layer() if isinstance(target, BaseTunerLayer) else target
        if is_gguf_linear(base_target) and kwargs.get("parameter_name") is None:
            r = kwargs.pop("r", lora_config.r)
            lora_alpha = kwargs.pop("lora_alpha", lora_config.lora_alpha)
            return ActuatorGGUFLoraLayer(
                target,
                adapter_name,
                config=lora_config,
                r=r,
                lora_alpha=lora_alpha,
                **kwargs,
            )
        return orig_create(lora_config, adapter_name, target, **kwargs)

    def _replace_module_with_gguf(
        self: Any,
        parent: Any,
        child_name: str,
        new_module: Any,
        child: Any,
    ) -> None:
        base_child = child.get_base_layer() if hasattr(child, "get_base_layer") else getattr(child, "base_layer", child)
        param_name = getattr(new_module, "parameter_name", None)
        exp_param = getattr(base_child, param_name, None) if isinstance(param_name, str) else None
        has_meta_gguf = (
            is_gguf_linear(base_child)
            and getattr(base_child, "weight", None) is not None
            and base_child.weight.is_meta
        ) or (is_packed_expert_param(exp_param) and getattr(exp_param, "is_meta", False))
        if has_meta_gguf:
            # Never let PEFT move trainable LoRA adapters onto meta device for Tier-3 SSD base weights!
            setattr(parent, child_name, new_module)
            target_dev = getattr(base_child, "target_device", None)
            if target_dev is None or target_dev.type == "meta":
                target_dev = torch.device("cpu")
            for name, module in new_module.named_modules():
                if (
                    ((self.prefix in name) or ("ranknum" in name))
                    and not any(p.device.type == "meta" for p in module.parameters())
                ):
                    module.to(target_dev)
            return
        orig_replace(self, parent, child_name, new_module, child)

    _create_new_module_with_gguf._actuator_gguf_patched = True  # type: ignore[attr-defined]
    LoraModel._create_new_module = staticmethod(_create_new_module_with_gguf)  # type: ignore[assignment]
    LoraModel._replace_module = _replace_module_with_gguf  # type: ignore[method-assign]
    _PEFT_DISPATCH_REGISTERED = True


# ---------------------------------------------------------------------------
# Shard resolution (local paths & selective Hub download)
# ---------------------------------------------------------------------------

def _split_repo_revision(ref: str) -> tuple[str, str | None]:
    """Split ``owner/repo@rev`` into ``(owner/repo, rev)`` without touching local paths."""
    if "@" in ref:
        head, tail = ref.rsplit("@", 1)
        if head and tail and "/" not in tail:
            return head, tail
    return ref, None


def _require_complete_gguf_shards(
    anchor: Path,
    shards: tuple[Path, ...],
    *,
    source_desc: str,
) -> tuple[Path, ...]:
    """Verify every numbered sibling exists for a multi-shard GGUF path without resolving symlinks."""
    probe = anchor if GGUF_SHARD_RE.match(anchor.name) else (shards[0] if shards else anchor)
    match = GGUF_SHARD_RE.match(probe.name)
    if match is None:
        return shards
    total = int(match.group("total"))
    prefix = match.group("prefix")
    width = len(match.group("index"))
    expected: list[Path] = []
    missing: list[str] = []
    for idx in range(1, total + 1):
        sib = probe.parent / f"{prefix}-{idx:0{width}d}-of-{total:0{width}d}.gguf"
        if sib.is_file():
            expected.append(sib)
        else:
            missing.append(sib.name)
    if missing:
        raise FileNotFoundError(
            f"Multi-shard GGUF {source_desc!r} is incomplete: missing shard(s) "
            f"{', '.join(missing)} in {probe.parent}."
        )
    return tuple(expected)


def _resolve_gguf_shards(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    local_files_only: bool = False,
) -> tuple[tuple[Path, ...], str | None]:
    """Resolve ``source`` (+ optional ``gguf_file``) to local ordered GGUF shard paths.

    Preserves ``@revision`` pins on Hub repo identifiers and logical snapshot symlink filenames
    (never dereferencing into hash blobs), guarantees zero network access when
    ``local_files_only=True``, and fails loudly if any numbered sibling shard is missing.
    Returns ``(shard_paths, resolved_repo_id)``.
    """
    src_str = str(source).strip()
    src_path = Path(src_str)

    if src_path.is_file() and src_path.suffix.lower() == ".gguf":
        shards = resolve_gguf_shard_paths(src_path)
        resolved = shards if shards else (src_path,)
        return _require_complete_gguf_shards(src_path, resolved, source_desc=src_str), None

    if src_path.is_dir():
        if gguf_file:
            candidate = src_path / gguf_file
            shards = resolve_gguf_shard_paths(candidate)
            if shards:
                return _require_complete_gguf_shards(candidate, shards, source_desc=str(candidate)), None
            if GGUF_SHARD_RE.match(candidate.name) is not None:
                _require_complete_gguf_shards(candidate, (), source_desc=str(candidate))
        shards = resolve_gguf_shard_paths(src_path)
        if shards:
            return _require_complete_gguf_shards(shards[0], shards, source_desc=src_str), None
        raise FileNotFoundError(f"No .gguf files found in directory {src_path}.")

    # Remote Hugging Face Hub repository: preserve optional @revision pin
    repo_id, revision = _split_repo_revision(src_str)
    if not gguf_file:
        raise ActuatorRefusal(
            f"Remote GGUF repo {src_str!r} requires gguf_file to select a quant variant.",
            code="incompatible_block",
            facts={"source": src_str},
        )
    rel_file = gguf_file.strip().lstrip("/")
    patterns = expand_gguf_shard_patterns(rel_file)

    if local_files_only:
        from huggingface_hub import snapshot_download, try_to_load_from_cache

        # Fast path: inspect cache directly via try_to_load_from_cache (zero network I/O)
        cached = try_to_load_from_cache(repo_id=repo_id, filename=rel_file, revision=revision)
        if isinstance(cached, str) and Path(cached).is_file():
            cached_path = Path(cached)
            posix_parent, _, fname = rel_file.rpartition("/")
            m_shard = GGUF_SHARD_RE.match(fname)
            if m_shard is None:
                return (cached_path,), repo_id
            total = int(m_shard.group("total"))
            prefix = m_shard.group("prefix")
            width = len(m_shard.group("index"))
            shard_paths: list[Path] = []
            for idx in range(1, total + 1):
                s_name = f"{prefix}-{idx:0{width}d}-of-{total:0{width}d}.gguf"
                s_rel = f"{posix_parent}/{s_name}" if posix_parent else s_name
                s_cached = try_to_load_from_cache(repo_id=repo_id, filename=s_rel, revision=revision)
                if not isinstance(s_cached, str) or not Path(s_cached).is_file():
                    raise FileNotFoundError(
                        f"Cached multi-shard GGUF {src_str!r} is missing shard {s_rel!r} "
                        f"under local_files_only=True."
                    )
                shard_paths.append(Path(s_cached))
            return tuple(shard_paths), repo_id

        try:
            snap_dir = Path(
                snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    allow_patterns=list(patterns),
                    local_files_only=True,
                )
            )
        except Exception as exc:
            raise FileNotFoundError(
                f"GGUF file {rel_file!r} for {src_str!r} is not cached locally (local_files_only=True)."
            ) from exc
        first_local = snap_dir / rel_file
        shards = resolve_gguf_shard_paths(first_local)
        if not shards:
            raise FileNotFoundError(
                f"Local cached snapshot {snap_dir} for {src_str!r} did not contain {rel_file!r}."
            )
        return _require_complete_gguf_shards(first_local, shards, source_desc=f"{src_str}:{rel_file}"), repo_id

    from huggingface_hub import snapshot_download

    snap_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=list(patterns),
            local_files_only=False,
        )
    )
    first_local = snap_dir / rel_file
    shards = resolve_gguf_shard_paths(first_local)
    if not shards:
        raise FileNotFoundError(
            f"Downloaded snapshot {snap_dir} for {src_str!r} did not contain {rel_file!r}."
        )
    return _require_complete_gguf_shards(first_local, shards, source_desc=f"{src_str}:{rel_file}"), repo_id


# ---------------------------------------------------------------------------
# Frozen entry points: config, tokenizer, packed model loader
# ---------------------------------------------------------------------------

def load_gguf_model_config(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Any:
    """Synthesize a Hugging Face ``PretrainedConfig`` directly from GGUF KV headers."""
    del tokenizer, trust_remote_code  # accepted for frozen signature parity
    register_deepseek_v41()
    shards, _ = _resolve_gguf_shards(source, gguf_file=gguf_file, local_files_only=local_files_only)
    index = merge_gguf_headers(shards)
    return synthesize_hf_config(index.kv, index.tensors)


def load_gguf_tokenizer(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Any:
    """Load an explicit HF tokenizer or build a native ``PreTrainedTokenizerFast`` from GGUF KVs."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if tokenizer:
        tok_path = Path(str(tokenizer).strip())
        if tok_path.exists():
            return AutoTokenizer.from_pretrained(
                str(tok_path),
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )
        tok_repo, tok_rev = _split_repo_revision(str(tokenizer).strip())
        kw: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if tok_rev is not None:
            kw["revision"] = tok_rev
        return AutoTokenizer.from_pretrained(tok_repo, **kw)

    shards, _ = _resolve_gguf_shards(source, gguf_file=gguf_file, local_files_only=local_files_only)
    index = merge_gguf_headers(shards)
    kv = index.kv

    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise ActuatorRefusal(
            f"GGUF file {shards[0]} does not contain embedded tokenizer.ggml.tokens; "
            f"pass --tokenizer <repo_or_path>.",
            code="incompatible_block",
            facts={"path": str(shards[0])},
        )

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    model_kind = str(kv.get("tokenizer.ggml.model", "gpt2")).strip().lower()
    merges_raw = kv.get("tokenizer.ggml.merges")
    scores_raw = kv.get("tokenizer.ggml.scores")
    token_types = kv.get("tokenizer.ggml.token_type")

    vocab_list = [str(t) for t in tokens]
    vocab_dict = {tok: idx for idx, tok in enumerate(vocab_list)}

    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    pad_id = kv.get("tokenizer.ggml.pad_token_id")
    unk_id = kv.get("tokenizer.ggml.unk_token_id")

    def _tok_at(tid: Any) -> str | None:
        if tid is None:
            return None
        i = int(tid)
        return vocab_list[i] if 0 <= i < len(vocab_list) else None

    bos_tok = _tok_at(bos_id)
    eos_tok = _tok_at(eos_id)
    pad_tok = _tok_at(pad_id)
    unk_tok = _tok_at(unk_id)

    use_bpe = model_kind in ("gpt2", "bpe") or (
        isinstance(merges_raw, (list, tuple)) and len(merges_raw) > 0
    )
    if use_bpe:
        merges: list[tuple[str, str]] = []
        if isinstance(merges_raw, (list, tuple)):
            for m in merges_raw:
                parts = str(m).split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
        tok_obj = Tokenizer(
            models.BPE(
                vocab=vocab_dict,
                merges=merges,
                unk_token=unk_tok,
                byte_fallback=True,
            )
        )
        if model_kind == "gpt2":
            tok_obj.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok_obj.decoder = decoders.ByteLevel()
        else:
            tok_obj.pre_tokenizer = pre_tokenizers.Metaspace()
            tok_obj.decoder = decoders.Metaspace()
    elif model_kind in ("llama", "spm", "unigram"):
        scores = (
            [float(s) for s in scores_raw]
            if isinstance(scores_raw, (list, tuple)) and len(scores_raw) == len(vocab_list)
            else [-float(i) for i in range(len(vocab_list))]
        )
        u_id = int(unk_id) if unk_id is not None and 0 <= int(unk_id) < len(vocab_list) else 0
        tok_obj = Tokenizer(
            models.Unigram(list(zip(vocab_list, scores)), unk_id=u_id, byte_fallback=True)
        )
        tok_obj.pre_tokenizer = pre_tokenizers.Metaspace()
        tok_obj.decoder = decoders.Metaspace()
    else:
        tok_obj = Tokenizer(models.WordLevel(vocab=vocab_dict, unk_token=unk_tok or "<unk>"))
        tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()

    # Register control / special tokens (GGUF token_type == 3)
    special_tokens: list[str] = []
    if isinstance(token_types, (list, tuple)) and len(token_types) == len(vocab_list):
        for tok_str, ttype in zip(vocab_list, token_types):
            if int(ttype) == 3:
                special_tokens.append(tok_str)
    for st in (bos_tok, eos_tok, pad_tok, unk_tok):
        if st is not None and st not in special_tokens:
            special_tokens.append(st)
    if special_tokens:
        tok_obj.add_special_tokens(special_tokens)

    chat_template = kv.get("tokenizer.chat_template")
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token=bos_tok,
        eos_token=eos_tok,
        pad_token=pad_tok if pad_tok is not None else eos_tok,
        unk_token=unk_tok,
    )
    if isinstance(chat_template, str) and chat_template.strip():
        fast_tok.chat_template = chat_template
    return fast_tok


# ---------------------------------------------------------------------------
# Tier planning & zero-inflation streaming loader
# ---------------------------------------------------------------------------

def _read_tensor_bytes(entry: GGUFShardTensor) -> torch.Tensor:
    """Read raw tensor bytes from ``entry.shard_path`` directly into a ``uint8`` CPU tensor
    with zero intermediate ``bytes``/``bytearray`` copies."""
    nbytes = int(entry.info.nbytes)
    buf = torch.empty(nbytes, dtype=torch.uint8)
    if nbytes == 0:
        return buf
    mv = memoryview(buf.numpy())
    with entry.shard_path.open("rb") as fh:
        fh.seek(entry.abs_offset)
        pos = 0
        while pos < nbytes:
            got = fh.readinto(mv[pos:])
            if not got:
                raise EOFError(
                    f"Short read for GGUF tensor {entry.info.name!r}: got {pos} of {nbytes} bytes."
                )
            pos += int(got)
    return buf


def _decode_unquantized_tensor(
    raw_u8: torch.Tensor,
    ggml_type: int,
    hf_shape: tuple[int, ...],
    *,
    target_dtype: torch.dtype,
    preserve_f32: bool = False,
) -> torch.Tensor:
    """Convert raw GGUF bytes of an unquantized tensor (F32/F16/BF16) to a float tensor."""
    if ggml_type == 0:  # F32
        t = raw_u8.view(torch.float32).reshape(hf_shape)
        return t if preserve_f32 else t.to(target_dtype)
    if ggml_type == 1:  # F16
        t = raw_u8.view(torch.float16).reshape(hf_shape)
        return t.to(torch.float32 if preserve_f32 else target_dtype)
    if ggml_type == 30:  # BF16
        t = raw_u8.view(torch.bfloat16).reshape(hf_shape)
        return t.to(torch.float32 if preserve_f32 else target_dtype)
    return dequantize_tensor_torch(raw_u8, ggml_type, hf_shape, dtype=torch.float32 if preserve_f32 else target_dtype)


def _plan_layer_tiers(
    index: MergedGGUFIndex,
    num_layers: int,
    *,
    offload_layers: str | int,
    vram_limit_bytes: int | None,
    device: torch.device,
    compute_dtype_itemsize: int = 2,
    _avail_ram_bytes: int | None = None,
) -> dict[int, TierKind]:
    """Assign each decoder layer ``0..num_layers-1`` to ``'vram'``, ``'ram'``, or ``'ssd'``.

    Accounts for non-layer VRAM overhead (decoded ``token_embd``, packed ``output.weight``,
    2-slot streaming pool, and activation/LoRA reserve) and uses available cgroup/``MemAvailable``
    host RAM rather than total physical RAM.
    """
    per_layer_bytes = [0] * num_layers
    non_layer_vram = 0
    for name, entry in index.tensors.items():
        if name.endswith(".scale"):
            continue
        m = map_gguf_tensor_to_hf(name, index.architecture)
        if m is None:
            continue
        if m.is_frozen_table:
            continue
        if m.layer_index is not None:
            if 0 <= m.layer_index < num_layers:
                per_layer_bytes[m.layer_index] += entry.info.nbytes
            continue
        if name == "token_embd.weight":
            # token_embd is decoded to compute_dtype (typically bf16) in VRAM
            non_layer_vram += math.prod(entry.info.dims) * max(2, int(compute_dtype_itemsize))
            if "output.weight" not in index.tensors and is_quantized_ggml_type(entry.info.ggml_type):
                # Tied packed lm_head also holds packed bytes
                non_layer_vram += entry.info.nbytes
        elif name == "output.weight":
            if is_quantized_ggml_type(entry.info.ggml_type):
                non_layer_vram += entry.info.nbytes
            else:
                non_layer_vram += math.prod(entry.info.dims) * max(2, int(compute_dtype_itemsize))
        else:
            non_layer_vram += entry.info.nbytes

    norm_offload: str | int = "none" if offload_layers in (False, "off", None) else offload_layers
    if norm_offload == "none" or norm_offload == 0:
        return {i: "vram" for i in range(num_layers)}

    # Available host RAM via cgroup v1/v2 & /proc/meminfo MemAvailable.
    # Cap Tier-2 RAM conservatively (<=50% of available RAM, leaving >=16 GiB headroom on large hosts)
    # to account for CUDA pin_memory() CachingHostAllocator rounding and unswappable locked pages.
    avail_ram = (
        int(_avail_ram_bytes)
        if _avail_ram_bytes is not None
        else _available_host_ram_bytes()
    )
    if avail_ram > 0:
        if avail_ram > 24 * 1024**3:
            host_ram_budget = min(int(avail_ram * 0.50), max(0, avail_ram - 16 * 1024**3))
        else:
            host_ram_budget = int(avail_ram * 0.55)
    else:
        host_ram_budget = 16 * 1024**3

    if isinstance(norm_offload, int) and not isinstance(norm_offload, bool):
        n_offload = max(0, min(num_layers, int(norm_offload)))
        resident_count = num_layers - n_offload
    else:
        if vram_limit_bytes is not None:
            cuda_ctx_bytes = int(0.85 * 1024**3) if int(vram_limit_bytes) >= 12 * 1024**3 else 0
            vram_avail = max(0, int(vram_limit_bytes) - cuda_ctx_bytes)
        elif device.type == "cuda" and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(device)
            vram_avail = int(free_b)
        else:
            vram_avail = 0
        if vram_avail >= 4 * 1024**3:
            reserve_bytes = min(int(4.75 * 1024**3), max(int(2.25 * 1024**3), int(vram_avail * 0.28)))
        elif vram_avail > 0:
            reserve_bytes = min(2 * 1024**3, max(256 * 1024**2, int(vram_avail * 0.15)))
        else:
            reserve_bytes = 0
        total_layers = sum(per_layer_bytes)
        if vram_avail > 0 and total_layers <= max(0, vram_avail - non_layer_vram - reserve_bytes):
            resident_count = num_layers
        else:
            max_layer_bytes = max(per_layer_bytes) if per_layer_bytes else 0
            streaming_pool = 2 * max_layer_bytes
            vram_budget = max(0, vram_avail - non_layer_vram - streaming_pool - reserve_bytes)
            used_vram = 0
            resident_count = 0
            for i in range(num_layers):
                if used_vram + per_layer_bytes[i] <= vram_budget:
                    used_vram += per_layer_bytes[i]
                    resident_count += 1
                else:
                    break

    tiers: dict[int, TierKind] = {}
    used_ram = 0
    for i in range(num_layers):
        if i < resident_count:
            tiers[i] = "vram"
        elif used_ram + per_layer_bytes[i] <= host_ram_budget:
            tiers[i] = "ram"
            used_ram += per_layer_bytes[i]
        else:
            tiers[i] = "ssd"
    return tiers


def _resolve_frozen_table_tier(
    nbytes: int,
    *,
    engram_offload: str,
    device: torch.device,
    vram_limit_bytes: int | None,
) -> TierKind:
    mode = "none" if engram_offload in (False, "off", None) else str(engram_offload).strip().lower()
    if mode in ("gpu", "none"):
        return "vram"
    if mode == "ram":
        return "ram"
    if mode == "ssd":
        return "ssd"
    # "auto": gpu (<5% VRAM) -> ram (<50% available RAM) -> ssd
    if vram_limit_bytes is not None:
        vram_free = vram_limit_bytes
    elif device.type == "cuda" and torch.cuda.is_available():
        vram_free, _ = torch.cuda.mem_get_info(device)
    else:
        vram_free = 0
    if vram_free > 0 and nbytes < int(vram_free * 0.05):
        return "vram"
    avail_ram = _available_host_ram_bytes()
    ram_budget = avail_ram if avail_ram > 0 else (16 * 1024**3)
    if nbytes < int(ram_budget * 0.50):
        return "ram"
    return "ssd"


def _quant_summary(index: MergedGGUFIndex) -> str:
    counts: Counter[str] = Counter()
    for entry in index.tensors.values():
        if entry.info.ggml_type not in UNQUANTIZED_TYPES:
            counts[entry.info.type_name] += 1
    if not counts:
        return "unquantized"
    top = counts.most_common(3)
    return "+".join(name for name, _ in top)


def _apply_packed_expert_proj(
    mod: Any,
    name: str,
    x_sorted: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Apply one 3D expert projection (packed GGUF or dense), optional bias, and separated PEFT LoRA."""
    weight = getattr(mod, name)
    is_t = bool(getattr(weight, "packed_transposed", getattr(mod, "is_transposed", False)))
    counts_list = counts.detach().to("cpu").tolist()

    if is_packed_expert_param(weight):
        p_shape = (
            weight.packed_shape
            if hasattr(weight, "packed_shape")
            else (
                (int(weight.logical_shape[0]), int(weight.logical_shape[2]), int(weight.logical_shape[1]))
                if is_t
                else tuple(int(d) for d in weight.logical_shape)
            )
        )
        out = gguf_grouped_mm(
            x_sorted,
            weight.data,
            counts,
            weight.ggml_type,
            p_shape,
            compute_dtype=x_sorted.dtype,
            weight_scale=getattr(weight, "packed_scales", None),
        )
    else:
        out_dim = weight.shape[2] if is_t else weight.shape[1]
        out = torch.empty((x_sorted.shape[0], out_dim), dtype=x_sorted.dtype, device=x_sorted.device)
        w_cast = weight.to(device=x_sorted.device, dtype=x_sorted.dtype)
        pos = 0
        for e_idx, cnt in enumerate(counts_list):
            c = int(cnt)
            if c > 0:
                if is_t:
                    out[pos : pos + c] = torch.mm(x_sorted[pos : pos + c], w_cast[e_idx])
                else:
                    out[pos : pos + c] = torch.mm(x_sorted[pos : pos + c], w_cast[e_idx].t())
                pos += c

    bias_param = getattr(mod, f"{name}_bias", None)
    if isinstance(bias_param, torch.Tensor):
        b_cast = bias_param.to(device=out.device, dtype=out.dtype)
        bias_parts: list[torch.Tensor] = []
        for e_idx, cnt in enumerate(counts_list):
            c = int(cnt)
            if c > 0:
                bias_parts.append(b_cast[e_idx].unsqueeze(0).expand(c, -1))
        if bias_parts:
            out = out + torch.cat(bias_parts, dim=0)

    lora = getattr(mod, f"{name}_lora", None)
    if lora is not None:
        lhs, rhs, scaling = lora
        delta_parts: list[torch.Tensor] = []
        pos = 0
        for e_idx, cnt in enumerate(counts_list):
            c = int(cnt)
            if c > 0:
                x_e = x_sorted[pos : pos + c]
                if is_t:
                    d_e = torch.mm(
                        torch.mm(x_e, lhs[e_idx].to(device=x_e.device, dtype=x_e.dtype)),
                        rhs[e_idx].to(device=x_e.device, dtype=x_e.dtype),
                    )
                else:
                    # ParamWrapper returns lhs = weight_B (E, out, r), rhs = weight_A (E, r, in)
                    d_e = torch.mm(
                        torch.mm(x_e, rhs[e_idx].to(device=x_e.device, dtype=x_e.dtype).t()),
                        lhs[e_idx].to(device=x_e.device, dtype=x_e.dtype).t(),
                    )
                delta_parts.append(d_e)
                pos += c
        if delta_parts:
            out = out + scaling * torch.cat(delta_parts, dim=0)
    return out


def _packed_experts_forward(
    self: Any,
    hidden_states: torch.Tensor,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Active-expert ``gguf_grouped_mm`` forward for generic HF ``*Experts`` modules."""
    top_k_index = args[0] if len(args) >= 1 else (
        kwargs.get("top_k_index")
        if kwargs.get("top_k_index") is not None
        else (
            kwargs.get("router_indices")
            if kwargs.get("router_indices") is not None
            else (
                kwargs.get("selected_experts")
                if kwargs.get("selected_experts") is not None
                else kwargs.get("topk_indices")
            )
        )
    )
    top_k_weights = args[1] if len(args) >= 2 else (
        kwargs.get("top_k_weights")
        if kwargs.get("top_k_weights") is not None
        else (
            kwargs.get("routing_weights")
            if kwargs.get("routing_weights") is not None
            else kwargs.get("topk_weights")
        )
    )
    if top_k_index is None or top_k_weights is None:
        raise ValueError(
            f"{type(self).__name__} packed forward requires routing indices and weights."
        )

    orig_shape = hidden_states.shape
    x_flat = hidden_states.reshape(-1, orig_shape[-1])
    num_tokens, hidden_dim = x_flat.shape

    ref_param = next(
        (
            getattr(self, k)
            for k in ("down_proj", "gate_up_proj", "gate_proj")
            if getattr(self, k, None) is not None
        ),
        None,
    )
    if getattr(self, "num_experts", None) is not None:
        num_experts = int(self.num_experts)
    elif ref_param is not None:
        num_experts = int(
            ref_param.logical_shape[0]
            if hasattr(ref_param, "logical_shape")
            else ref_param.shape[0]
        )
    else:
        raise ValueError(f"Could not determine num_experts on {type(self).__name__}.")

    idx_2d = top_k_index.reshape(num_tokens, -1)
    top_k = int(idx_2d.shape[-1])
    if top_k_weights.ndim >= 2 and top_k_weights.shape[-1] == num_experts and top_k != num_experts:
        w_2d = top_k_weights.reshape(num_tokens, num_experts).gather(
            1, idx_2d.clamp(0, num_experts - 1).long()
        )
    else:
        w_2d = top_k_weights.reshape(num_tokens, top_k)

    flat_ids = idx_2d.reshape(-1)
    flat_w = w_2d.reshape(-1)
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    all_valid = bool(valid_mask.all().item())

    if all_valid:
        expert_ids, perm = torch.sort(flat_ids)
        tok_indices = perm // top_k
        x_sorted = x_flat[tok_indices]
        w_sorted = flat_w[perm]
    else:
        valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            return torch.zeros_like(hidden_states)
        expert_ids, perm = torch.sort(flat_ids[valid_pos])
        orig_flat_pos = valid_pos[perm]
        tok_indices = orig_flat_pos // top_k
        x_sorted = x_flat[tok_indices]
        w_sorted = flat_w[orig_flat_pos]

    counts = torch.bincount(expert_ids.long(), minlength=num_experts).to(torch.int32)

    has_fused_gate_up = (
        "gate_up_proj" in getattr(self, "_parameters", {})
        and getattr(self, "gate_up_proj", None) is not None
    )
    if has_fused_gate_up:
        gate_up = _apply_packed_expert_proj(self, "gate_up_proj", x_sorted, counts)
        apply_gate = getattr(self, "_apply_gate", None)
        if callable(apply_gate):
            act = apply_gate(gate_up)
        elif getattr(self, "alpha", None) is not None and getattr(self, "limit", None) is not None:
            gate, up = gate_up[..., ::2], gate_up[..., 1::2]
            gate = gate.clamp(max=float(self.limit))
            up = up.clamp(min=-float(self.limit), max=float(self.limit))
            act = (up + 1.0) * (gate * torch.sigmoid(gate * float(self.alpha)))
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            act_fn = getattr(self, "act_fn", F.silu)
            act = act_fn(gate) * up
    else:
        gate = _apply_packed_expert_proj(self, "gate_proj", x_sorted, counts)
        up = _apply_packed_expert_proj(self, "up_proj", x_sorted, counts)
        apply_gate = getattr(self, "_apply_gate", None)
        if getattr(self, "alpha", None) is not None and getattr(self, "limit", None) is not None:
            gate = gate.clamp(max=float(self.limit))
            up = up.clamp(min=-float(self.limit), max=float(self.limit))
            act = (up + 1.0) * (gate * torch.sigmoid(gate * float(self.alpha)))
        elif callable(apply_gate) and getattr(apply_gate, "__name__", "") != "_default_apply_gate":
            act = apply_gate(torch.cat((gate, up), dim=-1))
        else:
            limit = float(getattr(self, "swiglu_limit", 0.0) or 0.0)
            if limit > 0.0:
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            act_fn = getattr(self, "act_fn", F.silu)
            act = act_fn(gate) * up

    down = _apply_packed_expert_proj(self, "down_proj", act.to(x_flat.dtype), counts)
    weighted = down * w_sorted.to(device=down.device, dtype=down.dtype).unsqueeze(-1)

    if all_valid:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        out = weighted[inv].view(num_tokens, top_k, hidden_dim).sum(dim=1)
    else:
        out = torch.zeros((num_tokens, hidden_dim), dtype=weighted.dtype, device=weighted.device)
        out.index_add_(0, tok_indices, weighted)

    return out.to(hidden_states.dtype).reshape(orig_shape)


_ZERO_CENTERED_RMSNORM_ARCHS = frozenset(
    {"qwen4exp", "qwen35", "qwen35moe", "qwen3next", "gemma", "gemma2", "gemma3"}
)
_TILED_V_HEAD_ARCHS = frozenset({"qwen4exp", "qwen35", "qwen35moe"})


def _untile_v_heads(
    tensor: torch.Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> torch.Tensor:
    """Invert llama.cpp's ``_reorder_v_heads``: tiled ``(r, K, D)`` -> HF grouped ``(K, r, D)``."""
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_v_per_k, num_k_heads, head_dim] + shape[dim + 1 :]
    t = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def _retile_v_heads(
    tensor: torch.Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> torch.Tensor:
    """Apply llama.cpp's ``_reorder_v_heads``: HF grouped ``(K, r, D)`` -> tiled ``(r, K, D)``."""
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1 :]
    t = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def _install_tiled_v_head_hooks(model: Any, arch: str, config: Any) -> int:
    """Align ``qwen4exp``/``qwen35``/``qwen35moe`` GatedDeltaNet tiled V-head weights with HF's
    grouped V-head forward without repacking quantized GGUF bytes.

    ``llama.cpp``'s ``_LinearAttentionVReorderBase`` stores V heads in tiled order
    ``(num_v_per_k, num_k_heads, head_v_dim)`` across ``in_proj_qkv`` (V-slice), ``in_proj_z``,
    ``in_proj_b``, ``in_proj_a``, ``A_log``, ``dt_bias``, ``conv1d`` (V-slice), and ``out_proj``
    (input cols). Unquantized 1D/conv1d tensors are un-tiled at load time; quantized projections
    keep their exact packed bytes and convert tiny activations at module boundaries.
    """
    if arch not in _TILED_V_HEAD_ARCHS:
        return 0
    num_k = int(getattr(config, "linear_num_key_heads", 0) or 0)
    num_v = int(getattr(config, "linear_num_value_heads", 0) or 0)
    head_k = int(getattr(config, "linear_key_head_dim", 0) or 0)
    head_v = int(getattr(config, "linear_value_head_dim", 0) or 0)
    if num_k <= 0 or num_v <= num_k or num_v % num_k != 0 or head_k <= 0 or head_v <= 0:
        return 0
    r = num_v // num_k
    qk_dim = 2 * num_k * head_k

    patched = 0
    for mod in model.modules():
        if not (
            hasattr(mod, "in_proj_qkv")
            and hasattr(mod, "in_proj_z")
            and hasattr(mod, "in_proj_b")
            and hasattr(mod, "in_proj_a")
            and hasattr(mod, "out_proj")
        ):
            continue
        if getattr(mod, "_actuator_tiled_v_hooked", False):
            continue

        def _make_qkv_hook(_qk: int = qk_dim, _nk: int = num_k, _r: int = r, _hv: int = head_v):
            def _hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                qk = out[..., :_qk]
                v = _untile_v_heads(out[..., _qk:], -1, _nk, _r, _hv)
                return torch.cat((qk, v), dim=-1)

            return _hook

        def _make_untile_hook(_nk: int = num_k, _r: int = r, _hd: int = 1):
            def _hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                return _untile_v_heads(out, -1, _nk, _r, _hd)

            return _hook

        def _make_out_pre_hook(_nk: int = num_k, _r: int = r, _hv: int = head_v):
            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                if not args or not isinstance(args[0], torch.Tensor):
                    return args
                return (_retile_v_heads(args[0], -1, _nk, _r, _hv), *args[1:])

            return _pre

        mod.in_proj_qkv.register_forward_hook(_make_qkv_hook())
        mod.in_proj_z.register_forward_hook(_make_untile_hook(num_k, r, head_v))
        mod.in_proj_b.register_forward_hook(_make_untile_hook(num_k, r, 1))
        mod.in_proj_a.register_forward_hook(_make_untile_hook(num_k, r, 1))
        mod.out_proj.register_forward_pre_hook(_make_out_pre_hook())
        mod._actuator_tiled_v_hooked = True
        patched += 1
    return patched


def install_packed_gguf_experts(model: Any) -> dict[str, Any]:
    """Structurally discover ``*Experts`` modules holding ``ActuatorGGUFExpertParam``s and
    patch their ``forward`` to execute active-expert ``gguf_grouped_mm``.

    Skips :class:`DeepseekV41Experts` (which already uses ``gguf_grouped_mm`` natively).
    Idempotent and compatible with PEFT ``ParamWrapper`` separated LoRA factors.
    """
    patched: list[str] = []
    skipped_native: list[str] = []
    for mod_name, mod in model.named_modules():
        if getattr(mod, "_actuator_native_packed_experts", False) or (
            type(mod).__name__ == "DeepseekV41Experts"
        ):
            skipped_native.append(mod_name)
            continue
        own_params = getattr(mod, "_parameters", None)
        if not isinstance(own_params, dict):
            continue
        has_gguf_expert = any(
            isinstance(own_params.get(k), ActuatorGGUFExpertParam)
            or (
                is_packed_expert_param(own_params.get(k))
                and hasattr(own_params.get(k), "ggml_type")
            )
            for k in ("gate_up_proj", "gate_proj", "up_proj", "down_proj")
        )
        if not has_gguf_expert:
            continue
        if not getattr(mod, "_actuator_packed_gguf_experts", False):
            mod.forward = types.MethodType(_packed_experts_forward, mod)
            mod._actuator_packed_gguf_experts = True
        patched.append(mod_name)

    return {
        "active": bool(patched),
        "modules": len(patched),
        "patched": patched,
        "skipped_native": skipped_native,
    }


def load_packed_gguf_model(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    device: Any = "cuda:0",
    compute_dtype: Any = None,
    offload_layers: str | int = "none",
    engram_offload: str = "auto",
    vram_limit_bytes: int | None = None,
    trust_remote_code: bool = False,
    repo_id: str | None = None,
    local_files_only: bool = False,
    attn_implementation: str | None = None,
) -> tuple[Any, GgufBaseManifest, list[TensorTierSpec]]:
    """Zero-inflation packed GGUF loader returning ``(model, GgufBaseManifest, list[TensorTierSpec])``.

    Constructs the HF model skeleton on ``meta`` device (zero 16-bit weight inflation),
    replaces quantized 2D linears with :class:`ActuatorGGUFLinear`, ``lm_head`` with
    :class:`ActuatorGGUFOutputHead`, and 3D MoE experts with :class:`ActuatorGGUFExpertParam`,
    and streams packed bytes directly into Tier 1 (VRAM), Tier 2 (RAM), or Tier 3
    (in-place SSD descriptor with zero RAM/VRAM copy).
    """
    from transformers import AutoModelForCausalLM

    register_deepseek_v41()
    shards, hub_repo = _resolve_gguf_shards(
        source, gguf_file=gguf_file, local_files_only=local_files_only
    )
    resolved_repo = repo_id if repo_id is not None else hub_repo
    index = merge_gguf_headers(shards)
    config = synthesize_hf_config(index.kv, index.tensors)
    if attn_implementation is not None:
        config._attn_implementation = attn_implementation

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        target_device = torch.device("cpu")

    if compute_dtype is None:
        cdtype = (
            torch.bfloat16
            if (target_device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
    elif isinstance(compute_dtype, str):
        cdtype = getattr(torch, compute_dtype)
    else:
        cdtype = compute_dtype

    num_layers = int(getattr(config, "num_hidden_layers", 0))
    layer_tiers = _plan_layer_tiers(
        index,
        num_layers,
        offload_layers=offload_layers,
        vram_limit_bytes=vram_limit_bytes,
        device=target_device,
        compute_dtype_itemsize=cdtype.itemsize,
    )

    # 1. Zero-inflation skeleton construction on meta device
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)

    # Collect companion .scale tensors (e.g. per_layer_token_embd.scale)
    scale_tensors: dict[str, GGUFShardTensor] = {}
    for gname, entry in index.tensors.items():
        if gname.endswith(".scale"):
            scale_tensors[gname[:-6]] = entry

    hf_to_gguf: dict[str, str] = {}
    fused_slices: list[FusedSliceSpec] = []
    tier_specs: list[TensorTierSpec] = []
    processed_concat_targets: set[str] = set()
    output_head_mod = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)

    def _to_tier_device(tensor: torch.Tensor, tier: TierKind) -> torch.Tensor:
        if tier == "vram":
            return tensor.to(device=target_device)
        # Tier-2 ("ram") tensors stay unpinned CPU tensors here because
        # install_layer_stream() packs each streamed layer into a single contiguous
        # pinned host slab and releases these source tensors; pinning twice doubles
        # host RAM peak and page-locking overhead on 20-140 GiB checkpoints.
        return tensor

    # 2. Stream-load every mapped tensor directly into its target tier
    for gname, entry in index.tensors.items():
        if gname.endswith(".scale"):
            continue
        mapping = map_gguf_tensor_to_hf(gname, index.architecture, config)
        if mapping is None:
            continue

        # GGUF dims are reversed relative to PyTorch row-major order: dims=(in, out[, E]) -> hf=(E, out, in)
        hf_shape = tuple(int(d) for d in reversed(entry.info.dims))
        ggml_type = entry.info.ggml_type
        is_quant = is_quantized_ggml_type(ggml_type)

        # Resolve target tier
        if mapping.is_frozen_table:
            tier = _resolve_frozen_table_tier(
                entry.info.nbytes,
                engram_offload=engram_offload,
                device=target_device,
                vram_limit_bytes=vram_limit_bytes,
            )
        elif mapping.layer_index is not None:
            tier = layer_tiers.get(mapping.layer_index, "vram")
        else:
            tier = "vram"

        # Companion scale (if present)
        w_scale: torch.Tensor | None = None
        base_key = gname.removesuffix(".weight")
        sc_entry = scale_tensors.get(base_key)
        if sc_entry is not None and not mapping.is_frozen_table:
            sc_shape = tuple(int(d) for d in reversed(sc_entry.info.dims))
            w_scale = _decode_unquantized_tensor(
                _read_tensor_bytes(sc_entry),
                sc_entry.info.ggml_type,
                sc_shape,
                target_dtype=torch.float32,
                preserve_f32=True,
            )

        # ---- Frozen tables (Engram / PLE) ----
        if mapping.is_frozen_table:
            spec_t = TensorTierSpec(
                name=mapping.hf_targets[0],
                layer_index=mapping.layer_index,
                tier=tier,
                nbytes=entry.info.nbytes,
                ggml_type=ggml_type,
                logical_shape=hf_shape,
                file_path=str(entry.shard_path),
                data_offset=entry.abs_offset,
                alignment=4096 if tier == "ssd" else entry.alignment,
                is_frozen_table=True,
                weight_scale_path=str(sc_entry.shard_path) if sc_entry is not None else None,
                weight_scale_offset=int(sc_entry.abs_offset) if sc_entry is not None else 0,
                weight_scale_nbytes=int(sc_entry.info.nbytes) if sc_entry is not None else 0,
                weight_scale_ggml_type=int(sc_entry.info.ggml_type) if sc_entry is not None else None,
            )
            tier_specs.append(spec_t)
            hf_to_gguf[mapping.hf_targets[0]] = gname
            # Frozen tables stay unmaterialized here (frozen_tables.py mmaps/loads them on demand)
            continue

        # ---- Fused multi-module linear tensors (e.g. attn_qkv_gate, ssm_beta_alpha, attn_qkv) ----
        if mapping.is_fused and len(hf_shape) == 2:
            total_rows, in_features = hf_shape
            fspec = build_fused_slice_specs(model, gname, mapping.hf_targets, total_rows)
            if fspec is None:
                continue
            fused_slices.append(fspec)
            for mod_path in fspec.hf_modules:
                hf_to_gguf[f"{mod_path}.weight"] = gname

            spec_t = TensorTierSpec(
                name=gname,
                layer_index=mapping.layer_index,
                tier=tier,
                nbytes=entry.info.nbytes,
                ggml_type=ggml_type,
                logical_shape=hf_shape,
                file_path=str(entry.shard_path) if tier == "ssd" else None,
                data_offset=entry.abs_offset if tier == "ssd" else 0,
                alignment=4096 if tier == "ssd" else entry.alignment,
                is_frozen_table=False,
            )
            tier_specs.append(spec_t)

            if tier == "ssd":
                shared_packed = torch.empty((entry.info.nbytes,), dtype=torch.uint8, device="meta")
            else:
                shared_packed = _to_tier_device(_read_tensor_bytes(entry), tier)

            for mod_path, r_off, r_cnt in zip(fspec.hf_modules, fspec.row_offsets, fspec.row_counts):
                resolved = resolve_hf_submodule_for_gguf(model, mod_path)
                if resolved is None:
                    continue
                parent, attr = resolved
                old_mod = getattr(parent, attr)
                if is_quant or tier == "ssd":
                    new_lin = ActuatorGGUFLinear(
                        in_features=in_features,
                        out_features=total_rows,
                        ggml_type=ggml_type,
                        packed_weight=shared_packed,
                        bias=None,
                        compute_dtype=cdtype,
                        row_offset=r_off,
                        row_count=r_cnt,
                        weight_scale=w_scale,
                        gguf_name=gname,
                        tier_spec=spec_t,
                        target_device=target_device,
                    )
                    setattr(parent, attr, new_lin)
                else:
                    full_w = _decode_unquantized_tensor(
                        shared_packed.cpu(), ggml_type, hf_shape, target_dtype=cdtype
                    )
                    sliced_w = _to_tier_device(full_w[r_off : r_off + r_cnt].contiguous(), tier)
                    old_mod._parameters["weight"] = nn.Parameter(sliced_w, requires_grad=False)
            continue

        # ---- Concatenated multi-GGUF -> single HF weight (e.g. qwen4exp indexer q_proj + k_proj) ----
        if mapping.concat_sources:
            hf_path = mapping.hf_targets[0]
            if hf_path in processed_concat_targets:
                continue
            resolved = resolve_hf_submodule_for_gguf(model, hf_path)
            if resolved is None:
                continue
            if not all(src in index.tensors for src in mapping.concat_sources):
                continue
            parent, attr = resolved
            parts: list[torch.Tensor] = []
            for src_name in mapping.concat_sources:
                src_entry = index.tensors[src_name]
                src_shape = tuple(int(d) for d in reversed(src_entry.info.dims))
                part = _decode_unquantized_tensor(
                    _read_tensor_bytes(src_entry),
                    src_entry.info.ggml_type,
                    src_shape,
                    target_dtype=cdtype,
                )
                src_sc = scale_tensors.get(src_name.removesuffix(".weight"))
                if src_sc is not None:
                    src_sc_shape = tuple(int(d) for d in reversed(src_sc.info.dims))
                    sc_t = _decode_unquantized_tensor(
                        _read_tensor_bytes(src_sc),
                        src_sc.info.ggml_type,
                        src_sc_shape,
                        target_dtype=torch.float32,
                        preserve_f32=True,
                    )
                    part = part * sc_t.to(part.dtype)
                parts.append(part)
            concat_w = torch.cat(parts, dim=0).contiguous()
            dec_tier_c: TierKind = "ram" if tier == "ssd" else tier
            placed_c = _to_tier_device(concat_w, dec_tier_c)
            if attr in getattr(parent, "_parameters", {}):
                parent._parameters[attr] = nn.Parameter(placed_c, requires_grad=False)
            elif attr in getattr(parent, "_buffers", {}):
                parent._buffers[attr] = placed_c
            tier_specs.append(
                TensorTierSpec(
                    name=hf_path,
                    layer_index=mapping.layer_index,
                    tier=dec_tier_c,
                    nbytes=int(concat_w.numel() * concat_w.element_size()),
                    ggml_type=ggml_type,
                    logical_shape=tuple(int(d) for d in concat_w.shape),
                    file_path=None,
                    data_offset=0,
                    alignment=entry.alignment,
                    is_frozen_table=False,
                )
            )
            hf_to_gguf[hf_path] = mapping.concat_sources[0]
            processed_concat_targets.add(hf_path)
            continue

        # ---- Single-target tensors ----
        hf_path = mapping.hf_targets[0]
        resolved = resolve_hf_submodule_for_gguf(model, hf_path)
        if resolved is None:
            continue
        parent, attr = resolved
        hf_to_gguf[hf_path] = gname

        # 3D MoE expert stack -> ActuatorGGUFExpertParam
        if mapping.is_expert_stack and len(hf_shape) == 3:
            # Handle HF MoE modules defining fused `gate_up_proj` while GGUF stores separate `gate_proj` + `up_proj`.
            if attr in ("gate_proj", "up_proj") and "gate_up_proj" in getattr(parent, "_parameters", {}):
                parent._parameters.pop("gate_up_proj", None)
                parent._actuator_split_gate_up = True

            is_transposed = bool(getattr(parent, "is_transposed", False))
            exp_logical_shape = (
                (hf_shape[0], hf_shape[2], hf_shape[1]) if is_transposed else hf_shape
            )
            spec_t = TensorTierSpec(
                name=hf_path,
                layer_index=mapping.layer_index,
                tier=tier,
                nbytes=entry.info.nbytes,
                ggml_type=ggml_type,
                logical_shape=exp_logical_shape,
                file_path=str(entry.shard_path) if tier == "ssd" else None,
                data_offset=entry.abs_offset if tier == "ssd" else 0,
                alignment=4096 if tier == "ssd" else entry.alignment,
                is_frozen_table=False,
            )
            tier_specs.append(spec_t)
            if tier == "ssd":
                raw_exp = torch.empty((entry.info.nbytes,), dtype=torch.uint8, device="meta")
            else:
                raw_exp = _to_tier_device(_read_tensor_bytes(entry), tier)

            if is_quant or tier == "ssd":
                p_exp = ActuatorGGUFExpertParam(
                    raw_exp,
                    ggml_type=ggml_type,
                    logical_shape=exp_logical_shape,
                    compute_dtype=cdtype,
                    packed_scales=w_scale,
                    packed_transposed=is_transposed,
                    tier_spec=spec_t,
                )
                parent._parameters[attr] = p_exp
            else:
                w_dec = _decode_unquantized_tensor(raw_exp.cpu(), ggml_type, hf_shape, target_dtype=cdtype)
                if is_transposed:
                    w_dec = w_dec.transpose(-1, -2).contiguous()
                parent._parameters[attr] = nn.Parameter(_to_tier_device(w_dec, tier), requires_grad=False)
            # Keep canonical expert parameter order (gate_proj, up_proj, gate_up_proj, down_proj)
            # so nested PEFT ParamWrapper order stays deterministic across architectures.
            if getattr(parent, "_actuator_split_gate_up", False):
                canonical_order = ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
                reordered = {
                    k: parent._parameters[k] for k in canonical_order if k in parent._parameters
                }
                for k, v in parent._parameters.items():
                    if k not in reordered:
                        reordered[k] = v
                parent._parameters.clear()
                parent._parameters.update(reordered)
            continue

        # 2D Linear weights (including lm_head, DeepSeek-V4.1 3D wo_a flattened to 2D, and 1D->(1,D) gate linears)
        is_1d_row_linear = (
            len(hf_shape) == 1
            and getattr(parent, "weight", None) is not None
            and tuple(parent.weight.shape) == (1, hf_shape[0])
        )
        is_linear_weight = (
            attr == "weight"
            and isinstance(parent, nn.Linear)
            and (
                len(hf_shape) == 2
                or is_1d_row_linear
                or (len(hf_shape) == 3 and gname.endswith("attn_output_a.weight"))
            )
        )
        if is_linear_weight:
            if len(hf_shape) == 3:
                eff_shape = (hf_shape[0] * hf_shape[1], hf_shape[2])
            elif is_1d_row_linear:
                eff_shape = (1, hf_shape[0])
            else:
                eff_shape = hf_shape
            out_f, in_f = eff_shape
            spec_t = TensorTierSpec(
                name=hf_path,
                layer_index=mapping.layer_index,
                tier=tier,
                nbytes=entry.info.nbytes,
                ggml_type=ggml_type,
                logical_shape=eff_shape,
                file_path=str(entry.shard_path) if tier == "ssd" else None,
                data_offset=entry.abs_offset if tier == "ssd" else 0,
                alignment=4096 if tier == "ssd" else entry.alignment,
                is_frozen_table=False,
            )
            tier_specs.append(spec_t)

            if is_quant or tier == "ssd":
                raw_w = (
                    torch.empty((entry.info.nbytes,), dtype=torch.uint8, device="meta")
                    if tier == "ssd"
                    else _to_tier_device(_read_tensor_bytes(entry), tier)
                )
                # Locate parent of `parent` to replace nn.Linear -> ActuatorGGUFLinear / OutputHead
                mod_path = hf_path[: -len(".weight")]
                mod_resolved = resolve_hf_submodule_for_gguf(model, mod_path)
                if mod_resolved is not None:
                    grandparent, mod_attr = mod_resolved
                    is_head = parent is output_head_mod or mod_path == "lm_head"
                    lin_cls = ActuatorGGUFOutputHead if is_head else ActuatorGGUFLinear
                    existing_bias = (
                        parent.bias.data
                        if (parent.bias is not None and parent.bias.device.type != "meta")
                        else None
                    )
                    new_lin = lin_cls(
                        in_features=in_f,
                        out_features=out_f,
                        ggml_type=ggml_type,
                        packed_weight=raw_w,
                        bias=existing_bias,
                        compute_dtype=cdtype,
                        weight_scale=w_scale,
                        gguf_name=gname,
                        tier_spec=spec_t,
                        target_device=target_device,
                    )
                    setattr(grandparent, mod_attr, new_lin)
                    if is_head:
                        output_head_mod = new_lin
                continue
            else:
                raw_w = _read_tensor_bytes(entry)
                w_dec = _decode_unquantized_tensor(raw_w, ggml_type, eff_shape, target_dtype=cdtype)
                parent._parameters["weight"] = nn.Parameter(
                    _to_tier_device(w_dec, tier), requires_grad=False
                )
                continue

        # Embeddings, 1D norms, biases, hyper-connection params, router weights, conv1d
        # Always decoded into float tensors (RAM overlay when layer tier is SSD), never streamed raw from disk.
        raw_t = _read_tensor_bytes(entry)
        is_conv_or_emb = isinstance(parent, (nn.Conv1d, nn.Linear, nn.Embedding))
        preserve_f32 = (not is_conv_or_emb) and (
            len(hf_shape) <= 1 or "hc_" in gname or "sinks" in gname or "exp_probs" in gname
        )
        t_dec = _decode_unquantized_tensor(
            raw_t, ggml_type, hf_shape, target_dtype=cdtype, preserve_f32=preserve_f32
        )
        if w_scale is not None:
            t_dec = t_dec * w_scale.to(t_dec.dtype)
        # Invert llama.cpp's +1.0 shift on zero-centered RMSNorm weights (Gemma / Qwen3.5 / Qwen4Exp).
        # linear_attn.norm.weight (ssm_norm.weight) is gated RMSNorm with no +1.0 shift.
        if (
            index.architecture in _ZERO_CENTERED_RMSNORM_ARCHS
            and attr == "weight"
            and (
                gname.endswith("norm.weight")
                or gname.endswith(("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"))
            )
            and not gname.endswith("ssm_norm.weight")
        ):
            t_dec = t_dec - 1.0
        # Invert llama.cpp's -exp(A_log) transform on ssm_a -> A_log.
        if gname.endswith(".ssm_a") and attr == "A_log":
            t_dec = torch.log((-t_dec.float()).clamp_min(1e-30)).to(t_dec.dtype)
        # Un-tile unquantized GatedDeltaNet V-head tensors (A_log, dt_bias, conv1d V-channels)
        # from llama.cpp's tiled (num_v_per_k, num_k_heads, head_v_dim) back to HF grouped order.
        if index.architecture in _TILED_V_HEAD_ARCHS:
            _nk = int(getattr(config, "linear_num_key_heads", 0) or 0)
            _nv = int(getattr(config, "linear_num_value_heads", 0) or 0)
            _hk = int(getattr(config, "linear_key_head_dim", 0) or 0)
            _hv = int(getattr(config, "linear_value_head_dim", 0) or 0)
            if _nk > 0 and _nv > _nk and _nv % _nk == 0:
                _r = _nv // _nk
                if (gname.endswith(".ssm_a") and attr == "A_log") or (
                    gname.endswith(".ssm_dt.bias") and attr == "dt_bias"
                ):
                    if t_dec.ndim == 1 and t_dec.shape[0] == _nv:
                        t_dec = _untile_v_heads(t_dec.unsqueeze(-1), 0, _nk, _r, 1).squeeze(-1)
                elif gname.endswith(".ssm_conv1d.weight") and t_dec.ndim >= 1:
                    _qk_ch = 2 * _nk * _hk
                    if t_dec.shape[0] == _qk_ch + _nv * _hv:
                        t_dec = torch.cat(
                            (
                                t_dec[:_qk_ch],
                                _untile_v_heads(t_dec[_qk_ch:], 0, _nk, _r, _hv),
                            ),
                            dim=0,
                        )
        existing_slot = (
            parent._parameters.get(attr)
            if attr in getattr(parent, "_parameters", {})
            else getattr(parent, "_buffers", {}).get(attr)
        )
        if (
            existing_slot is not None
            and tuple(existing_slot.shape) != tuple(t_dec.shape)
            and existing_slot.numel() == t_dec.numel()
        ):
            t_dec = t_dec.reshape(existing_slot.shape)
        dec_tier: TierKind = "ram" if tier == "ssd" else tier
        spec_t = TensorTierSpec(
            name=hf_path,
            layer_index=mapping.layer_index,
            tier=dec_tier,
            nbytes=int(t_dec.numel() * t_dec.element_size()),
            ggml_type=ggml_type,
            logical_shape=tuple(int(d) for d in t_dec.shape),
            file_path=None,
            data_offset=0,
            alignment=entry.alignment,
            is_frozen_table=False,
        )
        tier_specs.append(spec_t)
        placed = _to_tier_device(t_dec, dec_tier)
        if attr in getattr(parent, "_parameters", {}):
            parent._parameters[attr] = nn.Parameter(placed, requires_grad=False)
        elif attr in getattr(parent, "_buffers", {}):
            parent._buffers[attr] = placed

    # 3. Tie lm_head when output.weight is absent in GGUF
    if "output.weight" not in index.tensors and "token_embd.weight" in index.tensors:
        emb_entry = index.tensors["token_embd.weight"]
        emb_shape = tuple(int(d) for d in reversed(emb_entry.info.dims))
        if is_quantized_ggml_type(emb_entry.info.ggml_type) and hasattr(model, "lm_head"):
            raw_emb = _to_tier_device(_read_tensor_bytes(emb_entry), "vram")
            model.lm_head = ActuatorGGUFOutputHead(
                in_features=emb_shape[1],
                out_features=emb_shape[0],
                ggml_type=emb_entry.info.ggml_type,
                packed_weight=raw_emb,
                compute_dtype=cdtype,
                gguf_name="token_embd.weight",
                target_device=target_device,
            )
            hf_to_gguf["lm_head.weight"] = "token_embd.weight"
        elif hasattr(model, "tie_weights"):
            model.tie_weights()

    # 4. Materialize any remaining non-persistent meta buffers (e.g. RoPE inv_freq) & optional biases,
    #    SKIPPING frozen tables (is_frozen_table=True) and Tier-3 SSD packed weights/experts!
    frozen_param_paths = {s.name for s in tier_specs if s.is_frozen_table}
    frozen_mod_paths = {s.name.removesuffix(".weight") for s in tier_specs if s.is_frozen_table}
    for mod_name, mod in model.named_modules():
        if mod_name in frozen_mod_paths:
            continue
        # Restore PLE / n-gram hash buffers (e.g. Qwen4ExpTextNGramEmbedding) before generic
        # zero-materialization so modulo-by-zero never happens on ngram_heads_vocab_sizes!
        if (
            hasattr(mod, "ngram_heads_vocab_sizes")
            and hasattr(mod, "ngram_heads_offsets")
            and hasattr(mod, "layer_multipliers")
        ):
            ple_idx = int(getattr(mod, "ple_layer_index", 0))
            n_heads_ple = int(getattr(mod, "ngram_heads", 0))
            n_gram_ple = int(getattr(mod, "ngram_size", 0))
            gguf_hv = getattr(config, "_gguf_ple_head_vocab_sizes", None)
            gguf_ho = getattr(config, "_gguf_ple_head_offsets", None)
            gguf_lm = getattr(config, "_gguf_ple_layer_multipliers", None)

            hv_vals = (
                gguf_hv[ple_idx * n_heads_ple : (ple_idx + 1) * n_heads_ple]
                if (gguf_hv and n_heads_ple > 0 and len(gguf_hv) >= (ple_idx + 1) * n_heads_ple)
                else getattr(mod, "head_vocab_sizes", None)
            )
            ho_vals = (
                gguf_ho[ple_idx * n_heads_ple : (ple_idx + 1) * n_heads_ple]
                if (gguf_ho and n_heads_ple > 0 and len(gguf_ho) >= (ple_idx + 1) * n_heads_ple)
                else getattr(mod, "head_offsets", None)
            )
            lm_vals = (
                gguf_lm[ple_idx * n_gram_ple : (ple_idx + 1) * n_gram_ple]
                if (gguf_lm and n_gram_ple > 0 and len(gguf_lm) >= (ple_idx + 1) * n_gram_ple)
                else None
            )
            if hv_vals:
                mod._buffers["ngram_heads_vocab_sizes"] = torch.tensor(
                    [int(x) for x in hv_vals], dtype=torch.long, device=target_device
                )
            if ho_vals:
                mod._buffers["ngram_heads_offsets"] = torch.tensor(
                    [int(x) for x in ho_vals], dtype=torch.long, device=target_device
                )
            if lm_vals:
                mod._buffers["layer_multipliers"] = torch.tensor(
                    [int(x) for x in lm_vals], dtype=torch.long, device=target_device
                )
            else:
                try:
                    import importlib

                    src_mod = importlib.import_module(mod.__class__.__module__)
                    build_fn = getattr(src_mod, "_build_layer_multipliers", None)
                    if callable(build_fn):
                        mod._buffers["layer_multipliers"] = build_fn(
                            int(getattr(mod, "unigram_vocab_size", getattr(config, "vocab_size", 1))),
                            n_gram_ple,
                            ple_idx,
                            int(getattr(mod, "seed", 1234)),
                        ).to(device=target_device)
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug("Skipping PLE multiplier recompute on %s: %s", type(mod).__name__, exc)

        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                full_b = f"{mod_name}.{bname}" if mod_name else bname
                if full_b in frozen_param_paths:
                    continue
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=target_device)
        for pname, param in list(mod._parameters.items()):
            if param is not None and param.device.type == "meta":
                full_p = f"{mod_name}.{pname}" if mod_name else pname
                if full_p in frozen_param_paths:
                    continue
                # Preserve Tier-3 SSD meta placeholders on packed GGUF linears and expert stacks
                if (
                    is_gguf_linear(mod)
                    and pname == "weight"
                    and getattr(mod, "tier_spec", None) is not None
                    and mod.tier_spec.tier == "ssd"
                ):
                    continue
                if (
                    is_packed_expert_param(param)
                    and getattr(param, "tier_spec", None) is not None
                    and param.tier_spec.tier == "ssd"
                ):
                    continue
                mod._parameters[pname] = nn.Parameter(
                    torch.zeros(param.shape, dtype=param.dtype, device=target_device),
                    requires_grad=False,
                )
        # Re-initialize rotary inv_freq (and multi-layer-type *_inv_freq) buffers after meta-init materialization.
        mod_bufs = getattr(mod, "_buffers", {})
        has_inv_freq = hasattr(mod, "inv_freq") or any(
            str(bname).endswith("_inv_freq") for bname in mod_bufs
        )
        if has_inv_freq:
            try:
                if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn") and callable(mod.rope_init_fn):
                    inv_freq, attn_factor = mod.rope_init_fn(getattr(mod, "config", config), target_device)
                    mod.register_buffer("inv_freq", inv_freq.to(device=target_device), persistent=False)
                    if "original_inv_freq" in mod_bufs:
                        mod.register_buffer(
                            "original_inv_freq",
                            inv_freq.clone().to(device=target_device),
                            persistent=False,
                        )
                    if hasattr(mod, "attention_scaling"):
                        mod.attention_scaling = attn_factor
                else:
                    # transformers 5.x RotaryEmbedding classes (incl. multi-layer-type Gemma3/Gemma4/
                    # DeepSeek-V4/Qwen4) compute *_inv_freq buffers and *_attention_scaling in __init__
                    # without storing rope_init_fn on self; re-instantiate on CPU to restore exact state.
                    mod_cfg = getattr(mod, "config", config)
                    fresh = type(mod)(mod_cfg)
                    for rb_name, rb_val in getattr(fresh, "_buffers", {}).items():
                        if isinstance(rb_val, torch.Tensor):
                            is_pers = rb_name not in getattr(fresh, "_non_persistent_buffers_set", set())
                            mod.register_buffer(rb_name, rb_val.to(device=target_device), persistent=is_pers)
                    for attr_name, attr_val in vars(fresh).items():
                        if (
                            attr_name == "attention_scaling"
                            or attr_name.endswith("_attention_scaling")
                        ):
                            setattr(mod, attr_name, attr_val)
            except Exception as exc:  # noqa: BLE001 - best-effort RoPE buffer refresh
                _LOG.debug("Skipping RoPE buffer refresh on %s: %s", type(mod).__name__, exc)

    # 4b. Patch generic HF *Experts modules holding ActuatorGGUFExpertParam to use gguf_grouped_mm
    install_packed_gguf_experts(model)
    # 4c. Align tiled V-head linear_attn projections (qwen4exp / qwen35 / qwen35moe) with HF forward
    _install_tiled_v_head_hooks(model, index.architecture, config)

    # 5. Freeze base model & install Trainer device-placement guard if offloaded
    for p in model.parameters():
        p.requires_grad_(False)
    model._actuator_gguf_packed = True
    model._actuator_execution_device = target_device
    model._actuator_compute_dtype = cdtype
    has_offload = any(spec.tier != "vram" for spec in tier_specs)
    if has_offload:
        model._actuator_offloaded = True
        # Prevents transformers.Trainer from calling model.to("cuda") over offloaded layers
        model.hf_device_map = {"": str(target_device)}

    # 6. Build provenance manifest (actuator_gguf_base.json contract)
    first_shard = shards[0]
    total_size = sum(p.stat().st_size for p in shards if p.is_file())
    # Hash only small local shards eagerly (<512 MiB); large multi-GB shards avoid multi-second startup stall
    first_sha = (
        sha256_file(first_shard)
        if first_shard.is_file() and first_shard.stat().st_size <= 512 * 1024 * 1024
        else None
    )
    manifest = GgufBaseManifest(
        schema_version=1,
        architecture=index.architecture,
        # Preserve logical snapshot filenames (never .resolve() symlinks into hash blobs!) so
        # multi-shard GGUF sibling discovery works for llama-server and direct LoRA GGUF export.
        base_gguf_paths=tuple(os.path.abspath(os.path.expanduser(str(p))) for p in shards),
        base_gguf_repo=resolved_repo,
        base_gguf_file=gguf_file or first_shard.name,
        base_gguf_sha256=first_sha,
        base_gguf_size=total_size,
        quant_summary=_quant_summary(index),
        hf_to_gguf=hf_to_gguf,
        fused_slices=tuple(fused_slices),
        transposed_lora_a=("token_embd.weight",),
    )
    model._actuator_gguf_manifest = manifest
    return model, manifest, tier_specs
