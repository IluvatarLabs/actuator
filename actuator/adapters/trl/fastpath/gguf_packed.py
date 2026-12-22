"""Zero-inflation packed-GGUF model loader, linear/head modules, and PEFT dispatcher."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn

from actuator.adapters.trl.fastpath._gguf_experts import (
    ActuatorGGUFExpertParam,
    _install_tiled_v_head_hooks,
    install_packed_gguf_experts,
)
from actuator.adapters.trl.fastpath._gguf_loader import (
    _GgufLoadCtx,
    _decode_unquantized_tensor,
    _load_concat_tensor,
    _load_dense_param_tensor,
    _load_expert_stack_tensor,
    _load_fused_linear_tensor,
    _load_single_linear_tensor,
    _materialize_meta_and_rope,
    _plan_layer_tiers,
    _quant_summary,
    _read_tensor_bytes,
    _resolve_frozen_table_tier,
    _resolve_gguf_shards,
    load_gguf_model_config,
    load_gguf_tokenizer,
)
from actuator.adapters.trl.fastpath.gguf_archs import (
    GGUFShardTensor,
    map_gguf_tensor_to_hf,
    merge_gguf_headers,
    resolve_hf_submodule_for_gguf,
    synthesize_hf_config,
)
from actuator.adapters.trl.fastpath.gguf_formats import get_ggml_format, is_quantized_ggml_type
from actuator.adapters.trl.fastpath.gguf_kernels import dequantize_gguf, gguf_linear
from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41
from actuator.compress._gguf_contracts import (
    GgufBaseManifest,
    TensorTierSpec,
    is_packed_expert_param,
)
from actuator.compress._gguf_io import sha256_file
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

_REFUSED_LORA_INITS = ("pissa", "olora", "corda", "loftq")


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
            self._parameters["weight"] = None
            try:
                super()._apply(fn, recurse=recurse)
            finally:
                if old_weight.is_meta:
                    self._parameters["weight"] = old_weight
                else:
                    moved = fn(torch.empty(0, dtype=torch.float32, device=old_weight.device))
                    if moved.device != old_weight.device:
                        self._parameters["weight"] = nn.Parameter(
                            old_weight.data.to(device=moved.device), requires_grad=False
                        )
                    else:
                        self._parameters["weight"] = old_weight
            return self
        return super()._apply(fn, recurse=recurse)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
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


def is_gguf_linear(module: Any) -> bool:
    return isinstance(module, ActuatorGGUFLinear) or bool(getattr(module, "is_gguf_linear", False))


def is_gguf_output_head(module: Any) -> bool:
    return isinstance(module, ActuatorGGUFOutputHead) or bool(
        getattr(module, "is_gguf_output_head", False)
    )


def _build_lora_layer_class() -> type:
    try:
        from peft.tuners.lora.layer import LoraLayer
    except ImportError as exc:
        raise ImportError("peft is required to instantiate ActuatorGGUFLoraLayer.") from exc

    class _ActuatorGGUFLoraLayer(nn.Module, LoraLayer):
        """PEFT LoRA wrapper for :class:`ActuatorGGUFLinear` keeping float adapters."""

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
            init_opt = (
                getattr(config, "init_lora_weights", True)
                if config is not None
                else kwargs.get("init_lora_weights", True)
            )
            if isinstance(init_opt, str) and any(
                init_opt.lower().startswith(b) for b in _REFUSED_LORA_INITS
            ):
                raise ActuatorRefusal(
                    f"LoRA init {init_opt!r} mutates base weights and is incompatible with frozen "
                    f"packed-GGUF weights. Use standard Gaussian/default LoRA initialization.",
                    code="incompatible_block",
                    facts={"init_lora_weights": init_opt},
                )
            self.update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)

        def _move_adapter_to_device_of_base_layer(
            self, adapter_name: str, device: torch.device | None = None
        ) -> None:
            target_dev = device
            if target_dev is None:
                base = self.get_base_layer()
                target_dev = getattr(base, "target_device", None)
                if target_dev is None or target_dev.type == "meta":
                    w = getattr(base, "weight", None)
                    target_dev = (
                        w.device
                        if (w is not None and w.device.type != "meta")
                        else torch.device("cpu")
                    )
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
            if kwargs.pop("adapter_names", None) is not None:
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
                x_cast = x.to(device=lora_a.weight.device, dtype=lora_a.weight.dtype)
                delta = (
                    lora_b(lora_a(self.lora_dropout[active_adapter](x_cast)))
                    * self.scaling[active_adapter]
                )
                result = result + delta.to(device=result.device, dtype=out_dtype)
            return result

        def __repr__(self) -> str:
            return f"ActuatorGGUFLoraLayer({super().__repr__()})"

    _ActuatorGGUFLoraLayer.__name__ = "ActuatorGGUFLoraLayer"
    _ActuatorGGUFLoraLayer.__qualname__ = "ActuatorGGUFLoraLayer"
    return _ActuatorGGUFLoraLayer


ActuatorGGUFLoraLayer: Any
try:
    ActuatorGGUFLoraLayer = _build_lora_layer_class()
except ImportError:
    ActuatorGGUFLoraLayer = object

_PEFT_DISPATCH_REGISTERED = False


def register_peft_gguf_dispatch() -> None:
    """Register :class:`ActuatorGGUFLinear` -> :class:`ActuatorGGUFLoraLayer` with PEFT cleanly."""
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
        lora_config: Any, adapter_name: str, target: Any, **kwargs: Any
    ) -> Any:
        base_target = target.get_base_layer() if isinstance(target, BaseTunerLayer) else target
        if is_gguf_linear(base_target) and kwargs.get("parameter_name") is None:
            r = kwargs.pop("r", lora_config.r)
            lora_alpha = kwargs.pop("lora_alpha", lora_config.lora_alpha)
            return ActuatorGGUFLoraLayer(
                target, adapter_name, config=lora_config, r=r, lora_alpha=lora_alpha, **kwargs
            )
        return orig_create(lora_config, adapter_name, target, **kwargs)

    def _replace_module_with_gguf(
        self: Any, parent: Any, child_name: str, new_module: Any, child: Any
    ) -> None:
        base_child = (
            child.get_base_layer()
            if hasattr(child, "get_base_layer")
            else getattr(child, "base_layer", child)
        )
        param_name = getattr(new_module, "parameter_name", None)
        exp_param = getattr(base_child, param_name, None) if isinstance(param_name, str) else None
        has_meta_gguf = (
            is_gguf_linear(base_child)
            and getattr(base_child, "weight", None) is not None
            and base_child.weight.is_meta
        ) or (is_packed_expert_param(exp_param) and getattr(exp_param, "is_meta", False))
        if has_meta_gguf:
            setattr(parent, child_name, new_module)
            target_dev = getattr(base_child, "target_device", None)
            if target_dev is None or target_dev.type == "meta":
                target_dev = torch.device("cpu")
            for name, module in new_module.named_modules():
                if ((self.prefix in name) or ("ranknum" in name)) and not any(
                    p.device.type == "meta" for p in module.parameters()
                ):
                    module.to(target_dev)
            return
        orig_replace(self, parent, child_name, new_module, child)

    setattr(_create_new_module_with_gguf, "_actuator_gguf_patched", True)
    setattr(LoraModel, "_create_new_module", staticmethod(_create_new_module_with_gguf))
    setattr(LoraModel, "_replace_module", _replace_module_with_gguf)
    _PEFT_DISPATCH_REGISTERED = True


def _stream_gguf_tensor(
    ctx: _GgufLoadCtx,
    gname: str,
    entry: GGUFShardTensor,
    layer_tiers: dict[int, Any],
    engram_offload: str,
    vram_limit_bytes: int | None,
) -> None:
    mapping = map_gguf_tensor_to_hf(gname, ctx.index.architecture, ctx.config)
    if mapping is None:
        return
    hf_shape = tuple(int(d) for d in reversed(entry.info.dims))
    if mapping.is_frozen_table:
        tier = _resolve_frozen_table_tier(
            entry.info.nbytes,
            engram_offload=engram_offload,
            device=ctx.target_device,
            vram_limit_bytes=vram_limit_bytes,
        )
    elif mapping.layer_index is not None:
        tier = layer_tiers.get(mapping.layer_index, "vram")
    else:
        tier = "vram"

    sc_entry = ctx.scale_tensors.get(gname.removesuffix(".weight"))
    w_scale: torch.Tensor | None = None
    if sc_entry is not None and not mapping.is_frozen_table:
        sc_shape = tuple(int(d) for d in reversed(sc_entry.info.dims))
        w_scale = _decode_unquantized_tensor(
            _read_tensor_bytes(sc_entry),
            sc_entry.info.ggml_type,
            sc_shape,
            target_dtype=torch.float32,
            preserve_f32=True,
        )

    if mapping.is_frozen_table:
        ctx.tier_specs.append(
            TensorTierSpec(
                name=mapping.hf_targets[0],
                layer_index=mapping.layer_index,
                tier=tier,
                nbytes=entry.info.nbytes,
                ggml_type=entry.info.ggml_type,
                logical_shape=hf_shape,
                file_path=str(entry.shard_path),
                data_offset=entry.abs_offset,
                alignment=4096 if tier == "ssd" else entry.alignment,
                is_frozen_table=True,
                weight_scale_path=str(sc_entry.shard_path) if sc_entry is not None else None,
                weight_scale_offset=int(sc_entry.abs_offset) if sc_entry is not None else 0,
                weight_scale_nbytes=int(sc_entry.info.nbytes) if sc_entry is not None else 0,
                weight_scale_ggml_type=int(sc_entry.info.ggml_type)
                if sc_entry is not None
                else None,
            )
        )
        ctx.hf_to_gguf[mapping.hf_targets[0]] = gname
        return
    if mapping.is_fused and len(hf_shape) == 2:
        _load_fused_linear_tensor(
            ctx, gname, entry, mapping, (hf_shape[0], hf_shape[1]), tier, w_scale
        )
        return
    if mapping.concat_sources:
        _load_concat_tensor(ctx, entry, mapping, tier)
        return

    hf_path = mapping.hf_targets[0]
    resolved = resolve_hf_submodule_for_gguf(ctx.model, hf_path)
    if resolved is None:
        return
    parent, attr = resolved
    ctx.hf_to_gguf[hf_path] = gname
    if mapping.is_expert_stack and len(hf_shape) == 3:
        _load_expert_stack_tensor(
            ctx,
            entry,
            mapping,
            (hf_shape[0], hf_shape[1], hf_shape[2]),
            tier,
            w_scale,
            (parent, attr, hf_path),
        )
        return
    is_1d_row = (
        len(hf_shape) == 1
        and getattr(parent, "weight", None) is not None
        and tuple(parent.weight.shape) == (1, hf_shape[0])
    )
    if (
        attr == "weight"
        and isinstance(parent, nn.Linear)
        and (
            len(hf_shape) == 2
            or is_1d_row
            or (len(hf_shape) == 3 and gname.endswith("attn_output_a.weight"))
        )
    ):
        eff_shape = (
            (hf_shape[0] * hf_shape[1], hf_shape[2])
            if len(hf_shape) == 3
            else ((1, hf_shape[0]) if is_1d_row else (hf_shape[0], hf_shape[1]))
        )
        _load_single_linear_tensor(
            ctx, gname, entry, mapping, eff_shape, tier, w_scale, (parent, hf_path)
        )
        return
    _load_dense_param_tensor(
        ctx, gname, entry, mapping, hf_shape, tier, w_scale, (parent, attr, hf_path)
    )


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
    """Zero-inflation packed GGUF loader returning ``(model, GgufBaseManifest, list[TensorTierSpec])``."""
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

    layer_tiers = _plan_layer_tiers(
        index,
        int(getattr(config, "num_hidden_layers", 0)),
        offload_layers=offload_layers,
        vram_limit_bytes=vram_limit_bytes,
        device=target_device,
        compute_dtype_itemsize=cdtype.itemsize,
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)

    ctx = _GgufLoadCtx(
        model=model,
        index=index,
        config=config,
        scale_tensors={k[:-6]: v for k, v in index.tensors.items() if k.endswith(".scale")},
        target_device=target_device,
        cdtype=cdtype,
        linear_cls=ActuatorGGUFLinear,
        output_head_cls=ActuatorGGUFOutputHead,
        output_head_mod=(
            model.get_output_embeddings()
            if hasattr(model, "get_output_embeddings")
            else getattr(model, "lm_head", None)
        ),
    )
    for gname, entry in index.tensors.items():
        if not gname.endswith(".scale"):
            _stream_gguf_tensor(ctx, gname, entry, layer_tiers, engram_offload, vram_limit_bytes)

    if "output.weight" not in index.tensors and "token_embd.weight" in index.tensors:
        emb_entry = index.tensors["token_embd.weight"]
        emb_shape = tuple(int(d) for d in reversed(emb_entry.info.dims))
        if is_quantized_ggml_type(emb_entry.info.ggml_type) and hasattr(model, "lm_head"):
            model.lm_head = ActuatorGGUFOutputHead(
                in_features=emb_shape[1],
                out_features=emb_shape[0],
                ggml_type=emb_entry.info.ggml_type,
                packed_weight=ctx.place(_read_tensor_bytes(emb_entry), "vram"),
                compute_dtype=cdtype,
                gguf_name="token_embd.weight",
                target_device=target_device,
            )
            ctx.hf_to_gguf["lm_head.weight"] = "token_embd.weight"
        elif hasattr(model, "tie_weights"):
            model.tie_weights()

    _materialize_meta_and_rope(ctx, is_gguf_linear)
    install_packed_gguf_experts(model)
    _install_tiled_v_head_hooks(model, index.architecture, config)

    for p in model.parameters():
        p.requires_grad_(False)
    model._actuator_gguf_packed = True
    model._actuator_execution_device = target_device
    model._actuator_compute_dtype = cdtype
    if any(spec.tier != "vram" for spec in ctx.tier_specs):
        model._actuator_offloaded = True
        model.hf_device_map = {"": str(target_device)}

    first_shard = shards[0]
    first_sha = (
        sha256_file(first_shard)
        if first_shard.is_file() and first_shard.stat().st_size <= 512 * 1024 * 1024
        else None
    )
    manifest = GgufBaseManifest(
        schema_version=1,
        architecture=index.architecture,
        base_gguf_paths=tuple(os.path.abspath(os.path.expanduser(str(p))) for p in shards),
        base_gguf_repo=resolved_repo,
        base_gguf_file=gguf_file or first_shard.name,
        base_gguf_sha256=first_sha,
        base_gguf_size=sum(p.stat().st_size for p in shards if p.is_file()),
        quant_summary=_quant_summary(index),
        hf_to_gguf=ctx.hf_to_gguf,
        fused_slices=tuple(ctx.fused_slices),
        transposed_lora_a=("token_embd.weight",),
    )
    model._actuator_gguf_manifest = manifest
    return model, manifest, ctx.tier_specs
