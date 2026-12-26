"""Models that keep their weights as packed GGUF blocks, and LoRA over them."""

from __future__ import annotations

import math
import os
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch
from peft.tuners import lora
from torch import nn
from transformers.core_model_loading import build_glob_alternation

from actuator.adapters.trl.fastpath import _tiers
from actuator.adapters.trl.fastpath._layer_plan import LayerLayout, layers_asked, place_layers
from actuator.adapters.trl.fastpath.experts import (
    ActuatorGGUFExpertParam as ActuatorGGUFExpertParam,
)
from actuator.adapters.trl.fastpath.experts import install_packed_gguf_experts
from actuator.adapters.trl.fastpath.frozen_tables import place_table, table_mode
from actuator.adapters.trl.fastpath.gguf_archs import (
    INTERLEAVED_ROPE_ARCHS,
    PLE_BUFFERS,
    GGUFIndex,
    GGUFShardTensor,
    find_slot,
    gguf_target,
    load_gguf_model_config as load_gguf_model_config,
    load_gguf_tokenizer as load_gguf_tokenizer,
    open_shards,
    read_index,
    shared_rows,
    synthesize_hf_config,
)
from actuator.adapters.trl.fastpath.gguf_formats import (
    dequantize_tensor_torch,
    get_ggml_format,
    is_quantized_ggml_type,
)
from actuator.adapters.trl.fastpath.gguf_kernels import PackedRows, gguf_linear
from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41
from actuator.compress._gguf_contracts import (
    FusedSliceSpec,
    GgufBaseManifest,
    TensorTierSpec,
    TierKind,
    is_packed_expert_param,
)
from actuator.compress._gguf_io import UNQUANTIZED_TYPES, sha256_file
from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import moves_base

# --- Layers ---


def _unpermute_qk_rows(tensor: torch.Tensor, heads: int) -> torch.Tensor:
    """Undo llama.cpp's classic-RoPE Q/K row permutation along dim 0 (weights or 1D bias)."""
    head_half = tensor.shape[0] // heads // 2
    return (
        tensor.reshape(heads, head_half, 2, *tensor.shape[1:])
        .transpose(1, 2)
        .reshape(tensor.shape)
        .contiguous()
    )


def _unpermute_qk_last(tensor: torch.Tensor, heads: int) -> torch.Tensor:
    """Undo llama.cpp's classic-RoPE Q/K permutation on the last dim of a linear's output."""
    head_half = tensor.shape[-1] // heads // 2
    return tensor.unflatten(-1, (heads, head_half, 2)).transpose(-2, -1).flatten(-3).contiguous()


class ActuatorGGUFLinear(nn.Module):
    """A frozen linear layer over a packed weight, or over ``row_count`` rows of a shared one."""

    is_gguf_linear = True
    is_gguf_output_head = False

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
        tier_spec: TensorTierSpec | None = None,
        target_device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features if row_count is None else row_count
        self.total_out_features = out_features
        self.row_offset = row_offset
        self.ggml_type = get_ggml_format(ggml_type).type_id
        self.compute_dtype = compute_dtype
        self.tier_spec = tier_spec
        self.target_device = torch.device(target_device or packed_weight.device)
        self.unpermute_heads = 0
        packed = packed_weight.detach().contiguous().view(torch.uint8)
        self.weight = nn.Parameter(packed, requires_grad=False)
        bias = None if bias is None else bias.detach().to(compute_dtype)
        self.register_parameter(
            "bias", None if bias is None else nn.Parameter(bias, requires_grad=False)
        )
        self.register_buffer("weight_scale", weight_scale)

    def _apply(self, fn: Callable[..., Any], recurse: bool = True) -> Self:
        weight = self._parameters["weight"]
        streamed = weight.is_meta  # its bytes are in a file, so there is nothing to move
        self._parameters["weight"] = None if streamed else weight
        try:
            return super()._apply(fn, recurse)
        finally:
            if streamed:
                self._parameters["weight"] = weight

    def rows(self, start: int = 0, count: int | None = None) -> PackedRows:
        return PackedRows(
            self.weight,
            self.ggml_type,
            self.total_out_features,
            self.in_features,
            self.row_offset + start,
            self.out_features - start if count is None else count,
            self.weight_scale,
        )

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dense = self.rows().decode(dtype or self.compute_dtype, scratch=False)
        return _unpermute_qk_rows(dense, self.unpermute_heads) if self.unpermute_heads else dense

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.unpermute_heads:
            # Base linear runs in GGUF layout; unpermute output to HF layout before adding HF bias.
            y = _unpermute_qk_last(
                gguf_linear(x, self.rows(), bias=None, compute_dtype=self.compute_dtype),
                self.unpermute_heads,
            )
            return y if self.bias is None else y + self.bias.to(y.dtype)
        return gguf_linear(x, self.rows(), bias=self.bias, compute_dtype=self.compute_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"format={get_ggml_format(self.ggml_type).name}, bias={self.bias is not None}"
        )


class ActuatorGGUFOutputHead(ActuatorGGUFLinear):
    is_gguf_output_head = True


def is_gguf_linear(module: Any) -> bool:
    return bool(getattr(module, "is_gguf_linear", False))


def is_gguf_output_head(module: Any) -> bool:
    return bool(getattr(module, "is_gguf_output_head", False))


# --- LoRA ---


class ActuatorGGUFLoraLayer(lora.Linear):
    """PEFT's LoRA over a layer whose weight it can neither read nor change."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Unsupported layer type", UserWarning)
            super().__init__(*args, **kwargs)

    def update_layer(self, adapter_name: str, r: int, *args: Any, config: Any, **kw: Any) -> None:
        init = config.init_lora_weights
        if moves_base(init) or init == "mica":  # which reads the weights only
            raise ActuatorRefusal(
                f"LoRA init {init!r} mutates base weights and is incompatible with frozen "
                "packed-GGUF weights. Use standard Gaussian/default LoRA initialization.",
                code="incompatible_block",
                facts={"init_lora_weights": init},
            )
        if config.use_dora:
            raise ActuatorRefusal(
                "DoRA needs the norms of the base weight, which a packed-GGUF layer cannot give. "
                "Use plain LoRA.",
                code="incompatible_block",
            )
        super().update_layer(adapter_name, r, *args, config=config, **kw)

    def _get_base_layer_device_and_dtype(self, base_layer: Any) -> tuple[Any, torch.dtype]:
        dtype = base_layer.compute_dtype
        return base_layer.target_device, torch.float32 if dtype == torch.float16 else dtype

    def merge(self, *_: Any, **__: Any) -> None:
        raise ActuatorRefusal(
            "In-place merge() is not supported on frozen packed-GGUF weights. "
            "Export a llama.cpp-compatible adapter via --export lora-gguf instead.",
            code="incompatible_block",
            facts={"module": "ActuatorGGUFLoraLayer"},
        )


def register_peft_gguf_dispatch() -> None:
    """Let PEFT put LoRA on packed layers, and on weights that are streamed from a file."""
    create = lora.LoraModel._create_new_module
    replace = lora.LoraModel._replace_module
    if getattr(create, "_actuator_gguf", False):
        return

    def base_of(module: Any) -> Any:
        return module.get_base_layer() if hasattr(module, "get_base_layer") else module

    def create_new_module(config: Any, name: str, target: Any, **kwargs: Any) -> Any:
        if is_gguf_linear(base_of(target)) and kwargs.get("parameter_name") is None:
            return ActuatorGGUFLoraLayer(target, name, config=config, **kwargs)
        return create(config, name, target, **kwargs)

    def replace_module(self: Any, parent: Any, child_name: str, new: Any, child: Any) -> None:
        weight = getattr(base_of(child), getattr(new, "parameter_name", None) or "weight", None)
        packed = is_gguf_linear(base_of(child)) or is_packed_expert_param(weight)
        if packed and weight.is_meta:  # PEFT would move the adapter there too
            setattr(parent, child_name, new)
        else:
            replace(self, parent, child_name, new, child)

    create_new_module._actuator_gguf = True
    lora.LoraModel._create_new_module = staticmethod(create_new_module)
    lora.LoraModel._replace_module = replace_module


# --- Gated DeltaNet value heads ---


@dataclass(frozen=True)
class _ValueHeads:
    """llama.cpp stores value heads tile by tile; transformers groups them by their key head."""

    keys: int
    tiles: int
    size: int
    skipped: int  # leading query and key features of a fused projection

    @classmethod
    def of(cls, arch: str, config: Any) -> Self | None:
        if arch not in ("qwen4exp", "qwen35", "qwen35moe"):
            return None
        keys = config.linear_num_key_heads
        tiles = config.linear_num_value_heads // keys
        skipped = 2 * keys * config.linear_key_head_dim
        return cls(keys, tiles, config.linear_value_head_dim, skipped) if tiles > 1 else None

    def _swap(self, x: torch.Tensor, outer: int, inner: int) -> torch.Tensor:
        return x.unflatten(-1, (outer, inner, -1)).transpose(-3, -2).flatten(-3).contiguous()

    def group(self, x: torch.Tensor, skipped: int = 0) -> torch.Tensor:
        """The last dimension of ``x``, from the file's order to the model's."""
        if not skipped:
            return self._swap(x, self.tiles, self.keys)
        return torch.cat((x[..., :skipped], self.group(x[..., skipped:])), dim=-1)

    def loaded(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """A tensor stored densely, with the model's order of heads along its first dimension."""
        if name.endswith((".ssm_a", ".ssm_dt.bias")):
            return self.group(x)
        if name.endswith(".ssm_conv1d.weight"):
            return self.group(x.movedim(0, -1), self.skipped).movedim(-1, 0).contiguous()
        return x

    def install(self, model: Any) -> None:
        """Packed projections keep the file's order, so their features are put in the model's."""
        for module in model.modules():
            if not hasattr(module, "in_proj_qkv"):
                continue
            module.in_proj_qkv.register_forward_hook(lambda _m, _i, y: self.group(y, self.skipped))
            for name in ("in_proj_z", "in_proj_b", "in_proj_a"):
                getattr(module, name).register_forward_hook(lambda _m, _i, y: self.group(y))
            module.out_proj.register_forward_pre_hook(
                lambda _m, args: (self._swap(args[0], self.keys, self.tiles), *args[1:])
            )


# --- Loading ---

# These add one to every norm's weight on the way into the file, except the linear attention's.
_NORMS_FROM_ONE = ("qwen4exp", "qwen35", "qwen35moe", "qwen3next", "gemma", "gemma2", "gemma3")
_NORMS = ("norm.weight", "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight")


def _read(entry: GGUFShardTensor) -> torch.Tensor:
    size = entry.info.nbytes
    raw = torch.empty(size, dtype=torch.uint8)  # numpy's own arrays wait minutes for huge pages
    with entry.shard_path.open("rb") as file:
        file.seek(entry.abs_offset)
        got = file.readinto(raw.numpy())
    if got != size:
        raise EOFError(
            f"Short read for GGUF tensor {entry.info.name!r}: got {got} of {size} bytes."
        )
    return raw


def _dense(entry: GGUFShardTensor, dtype: torch.dtype) -> torch.Tensor:
    return dequantize_tensor_torch(_read(entry), entry.info.ggml_type, entry.shape, dtype=dtype)


def _frozen(tensor: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(tensor, requires_grad=False)


def _split_gate_up(model: Any) -> None:
    """Two stacks of experts where the model has one for gate and up, as most files store them."""
    for module in model.modules():
        held = dict(module._parameters)
        if "gate_up_proj" not in held:
            continue
        halves = {}
        for end, dim in (("", 2 if getattr(module, "is_transposed", False) else 1), ("_bias", 1)):
            both = held.pop(f"gate_up_proj{end}", None)
            if both is not None:
                gate, up = both.chunk(2, dim=dim)
                halves[f"gate_proj{end}"] = _frozen(gate)
                halves[f"up_proj{end}"] = _frozen(up)
        module._parameters.clear()
        module._parameters.update(halves | held)


class _Loader:
    def __init__(
        self, index: GGUFIndex, model: Any, device: torch.device, dtype: torch.dtype, table: str
    ) -> None:
        self.index = index
        self.model = model
        self.config = model.config
        self.device = device
        self.dtype = dtype
        # What the model computes in float32 whatever its dtype, as ``from_pretrained`` has it.
        exact = list(model._get_dtype_plan(dtype))
        self.exact = build_glob_alternation(exact)[0] if exact else None
        self.table = table_mode(table)
        self.limit: int | None = None
        self.tiers: tuple[TierKind, ...] = ()
        self.head = model.get_output_embeddings()
        self.heads = _ValueHeads.of(index.architecture, model.config)
        self.names: dict[str, str] = {}
        self.slices: list[FusedSliceSpec] = []
        self.specs: list[TensorTierSpec] = []

    def plan(self, offload_layers: str | int, limit: int | None) -> None:
        """Choose the layers to read into host memory or to leave in the file."""
        self.limit = limit
        asked = layers_asked(offload_layers)
        if asked in ("none", 0):
            return
        layers = [LayerLayout(i, has_file=True) for i in range(self.config.num_hidden_layers)]
        rest = 0
        for name, entry in self.index.tensors.items():
            target = gguf_target(name, self.index.architecture, self.config)
            if target is None or target.is_table:
                continue
            if target.layer is not None:
                layers[target.layer].nbytes += entry.info.nbytes
                continue
            packed = is_quantized_ggml_type(entry.info.ggml_type)
            embeds = name == "token_embd.weight"
            if embeds or not packed:
                rest += math.prod(entry.shape) * self.dtype.itemsize
            if packed and not (embeds and "output.weight" in self.index.tensors):
                rest += entry.info.nbytes
        vram = _tiers.vram_for_model(self.device, limit)
        budget = vram - rest - _tiers.step_reserve(vram, floor_mib=256)
        ram = _tiers.usable_host_ram(_tiers.available_host_ram())
        self.tiers = place_layers(asked, layers, budget, ram)

    def tier_of(self, layer: int | None) -> TierKind:
        return self.tiers[layer] if self.tiers and layer is not None else "vram"

    def scale(self, name: str) -> torch.Tensor | None:
        entry = self.index.tensors.get(f"{name.removesuffix('.weight')}.scale")
        return None if entry is None else _dense(entry, torch.float32)

    def note(
        self,
        path: str,
        entry: GGUFShardTensor,
        layer: int | None,
        tier: TierKind,
        shape: tuple[int, ...],
        **facts: Any,
    ) -> TensorTierSpec:
        streamed = tier == "ssd" or facts.get("is_frozen_table", False)
        spec = TensorTierSpec(
            name=path,
            layer_index=layer,
            tier=tier,
            ggml_type=entry.info.ggml_type,
            logical_shape=shape,
            file_path=str(entry.shard_path) if streamed else None,
            data_offset=entry.abs_offset if streamed else 0,
            alignment=4096 if tier == "ssd" else entry.alignment,
            **{"nbytes": entry.info.nbytes, **facts},
        )
        self.specs.append(spec)
        return spec

    def placed(self, tensor: torch.Tensor, tier: TierKind) -> torch.Tensor:
        return tensor.to(self.device) if tier == "vram" else tensor

    def packed(self, entry: GGUFShardTensor, tier: TierKind) -> torch.Tensor:
        if tier == "ssd":
            return torch.empty(entry.info.nbytes, dtype=torch.uint8, device="meta")
        return self.placed(_read(entry), tier)

    def load(self, name: str, entry: GGUFShardTensor) -> None:
        target = gguf_target(name, self.index.architecture, self.config)
        if target is None or name != next(iter(target.joined), name):
            return
        shape = entry.shape
        if target.is_table:
            self._table(name, entry, target)
            return
        tier = self.tier_of(target.layer)
        rows = None
        if target.sharers and len(shape) == 2:
            rows = shared_rows(self.model, name, target.sharers, shape[0])
        if rows is not None:
            self._shared(rows, entry, target.layer, tier)
            return
        slots = ((path, find_slot(self.model, path)) for path in target.names)
        path, slot = next((pair for pair in slots if pair[1] is not None), ("", None))
        if slot is None:
            return
        module, attr = slot
        self.names[path] = target.joined[0] if target.joined else name
        if target.is_experts:
            self._experts(module, attr, path, entry, target.layer, tier)
        elif isinstance(module, nn.Linear) and attr == "weight" and not target.joined:
            matrix = (math.prod(shape[:-1]), shape[-1])  # one row, or rows in groups
            self._linear(path, name, entry, matrix, target.layer, tier)
        else:
            parts = [(part, self.index.tensors[part]) for part in target.joined or (name,)]
            self._dense(module, attr, path, parts, target.layer, tier)

    def _table(self, name: str, entry: GGUFShardTensor, target: Any) -> None:
        mode = place_table(entry.info.nbytes, self.table, self.device, self.limit)
        scale = self.index.tensors.get(f"{name.removesuffix('.weight')}.scale")
        facts: dict[str, Any] = {}
        if scale is not None:
            facts["weight_scale_path"] = str(scale.shard_path)
            facts["weight_scale_offset"] = scale.abs_offset
            facts["weight_scale_nbytes"] = scale.info.nbytes
            facts["weight_scale_ggml_type"] = scale.info.ggml_type
        tier: TierKind = "vram" if mode in ("gpu", "none") else mode
        path = target.names[0]
        self.note(path, entry, target.layer, tier, entry.shape, is_frozen_table=True, **facts)
        self.names[path] = name

    def _layer(self, path: str, spec: TensorTierSpec, raw: torch.Tensor, **facts: Any) -> None:
        """Put a packed layer over ``raw`` in place of the linear layer at ``path``."""
        unpermute_heads = int(facts.pop("unpermute_heads", 0))
        holder, attr = find_slot(self.model, path)
        old = getattr(holder, attr)
        is_head = old is self.head
        bias = getattr(old, "bias", None)
        rows, columns = spec.logical_shape
        layer = (ActuatorGGUFOutputHead if is_head else ActuatorGGUFLinear)(
            columns,
            rows,
            spec.ggml_type,
            raw,
            bias=None if bias is None or bias.is_meta else bias,
            compute_dtype=self.dtype,
            tier_spec=spec,
            target_device=self.device,
            **facts,
        )
        layer.unpermute_heads = unpermute_heads
        setattr(holder, attr, layer)

    def _keeps_packed(self, entry: GGUFShardTensor, tier: TierKind) -> bool:
        return tier == "ssd" or is_quantized_ggml_type(entry.info.ggml_type)

    def _shared(
        self, rows: FusedSliceSpec, entry: GGUFShardTensor, layer: int | None, tier: TierKind
    ) -> None:
        self.slices.append(rows)
        name = rows.gguf_tensor
        spec = self.note(name, entry, layer, tier, entry.shape)
        packed = self._keeps_packed(entry, tier)
        raw = self.packed(entry, tier) if packed else _dense(entry, self.dtype)
        scale = self.scale(name)
        for path, start, count in zip(rows.hf_modules, rows.row_offsets, rows.row_counts):
            self.names[f"{path}.weight"] = name
            qk_heads = self._qk_heads(
                ".attn_q."
                if path.endswith(".q_proj")
                else ".attn_k."
                if path.endswith(".k_proj")
                else ""
            )
            if packed:
                self._layer(
                    path,
                    spec,
                    raw,
                    row_offset=start,
                    row_count=count,
                    weight_scale=scale,
                    unpermute_heads=qk_heads,
                )
                continue
            holder, attr = find_slot(self.model, path)
            weight = raw[start : start + count].clone()
            if qk_heads:
                weight = _unpermute_qk_rows(weight, qk_heads)
            getattr(holder, attr).weight = _frozen(self.placed(weight, tier))

    def _qk_heads(self, name: str) -> int:
        """Head count for classic-RoPE Q/K reverse permutation, or 0 if not permuted."""
        if self.index.architecture not in INTERLEAVED_ROPE_ARCHS:
            return 0
        if ".attn_q." in name:
            return int(getattr(self.config, "num_attention_heads", 0) or 0)
        if ".attn_k." in name:
            return int(
                getattr(self.config, "num_key_value_heads", None)
                or getattr(self.config, "num_attention_heads", 0)
                or 0
            )
        return 0

    def _linear(
        self,
        path: str,
        name: str,
        entry: GGUFShardTensor,
        shape: tuple[int, int],
        layer: int | None,
        tier: TierKind,
    ) -> None:
        spec = self.note(path, entry, layer, tier, shape)
        qk_heads = self._qk_heads(name)
        if self._keeps_packed(entry, tier):
            raw = self.packed(entry, tier)
            self._layer(
                path.removesuffix(".weight"),
                spec,
                raw,
                weight_scale=self.scale(name),
                unpermute_heads=qk_heads,
            )
            return
        weight = _dense(entry, self.dtype).reshape(shape)
        if qk_heads:
            weight = _unpermute_qk_rows(weight, qk_heads)
        find_slot(self.model, path)[0].weight = _frozen(self.placed(weight, tier))

    def _experts(
        self,
        module: Any,
        attr: str,
        path: str,
        entry: GGUFShardTensor,
        layer: int | None,
        tier: TierKind,
    ) -> None:
        turned = bool(getattr(module, "is_transposed", False))
        experts, rows, columns = entry.shape
        shape = (experts, columns, rows) if turned else entry.shape
        spec = self.note(path, entry, layer, tier, shape)
        if self._keeps_packed(entry, tier):
            module._parameters[attr] = ActuatorGGUFExpertParam(
                self.packed(entry, tier),
                ggml_type=entry.info.ggml_type,
                logical_shape=shape,
                compute_dtype=self.dtype,
                packed_scales=self.scale(entry.info.name),
                packed_transposed=turned,
                tier_spec=spec,
            )
            return
        weight = _dense(entry, self.dtype)
        weight = weight.transpose(1, 2).contiguous() if turned else weight
        module._parameters[attr] = _frozen(self.placed(weight, tier))

    def _dense(
        self,
        module: Any,
        attr: str,
        path: str,
        parts: list[tuple[str, GGUFShardTensor]],
        layer: int | None,
        tier: TierKind,
    ) -> None:
        """A tensor the model needs decoded: a norm, a bias, a convolution, an embedding."""
        name, entry = parts[0]
        dtype = torch.float32 if self.exact and self.exact.search(path) else self.dtype
        # A norm or a state matrix is rounded once, after the arithmetic below.
        work = torch.float32 if name.endswith((*_NORMS, ".ssm_a")) else dtype
        pieces = []
        for part, stored in parts:
            piece = _dense(stored, work)
            scale = self.scale(part)
            pieces.append(piece if scale is None else piece * scale.to(work))
        tensor = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        if self.index.architecture in _NORMS_FROM_ONE and name.endswith(_NORMS):
            tensor = tensor if name.endswith("ssm_norm.weight") else tensor - 1.0
        if name.endswith(".ssm_a"):
            tensor = (-tensor).clamp_min(1e-30).log()
        tensor = tensor.to(dtype)
        if self.heads is not None:
            tensor = self.heads.loaded(name, tensor)
        qk_heads = self._qk_heads(name)
        if qk_heads:
            tensor = _unpermute_qk_rows(tensor, qk_heads)
        slots = module._parameters if attr in module._parameters else module._buffers
        if slots.get(attr) is not None and slots[attr].numel() == tensor.numel():
            tensor = tensor.reshape(slots[attr].shape)
        tier = "ram" if tier == "ssd" else tier
        self.note(path, entry, layer, tier, tuple(tensor.shape), nbytes=tensor.nbytes)
        tensor = self.placed(tensor, tier)
        slots[attr] = _frozen(tensor) if slots is module._parameters else tensor

    def tie(self) -> None:
        """Give a model that shares its embedding with its head a packed copy for the head."""
        entry = self.index.tensors.get("token_embd.weight")
        if entry is None or "output.weight" in self.index.tensors:
            return
        if not is_quantized_ggml_type(entry.info.ggml_type) or not hasattr(self.model, "lm_head"):
            self.model.tie_weights()
            return
        spec = TensorTierSpec(
            "lm_head.weight", None, "vram", entry.info.nbytes, entry.info.ggml_type, entry.shape
        )
        scale = self.scale("token_embd.weight")
        self._layer("lm_head", spec, self.packed(entry, "vram"), weight_scale=scale)
        self.names["lm_head.weight"] = "token_embd.weight"

    @torch.no_grad()
    def finish(self) -> None:
        """Fill the buffers that models compute, and the biases a file leaves out."""
        tables = {spec.name for spec in self.specs if spec.is_frozen_table}
        absent = []
        for prefix, module in self.model.named_modules():
            if f"{prefix}.weight" in tables:
                continue
            for name, tensor in module._parameters.items():
                spec = getattr(tensor, "tier_spec", None) or getattr(module, "tier_spec", None)
                if tensor is None or (spec is not None and spec.tier == "ssd"):
                    continue
                if tensor.is_meta:
                    absent.append(f"{prefix}.{name}")
                    tensor = _frozen(torch.zeros_like(tensor, device=self.device))
                    module._parameters[name] = tensor
                tensor._is_hf_initialized = True
            computed = [
                name for name, held in module._buffers.items() if held is not None and held.is_meta
            ]
            for name in computed:
                module._buffers[name] = torch.zeros_like(module._buffers[name], device=self.device)
            if computed:
                self.model._init_weights(module)
                self._hash_constants(module)
        if "rope_freqs.weight" in self.index.tensors:
            rotary = getattr(getattr(self.model, "model", None), "rotary_emb", None)
            inv = getattr(rotary, "inv_freq", None)
            if isinstance(inv, torch.Tensor):
                factors = _dense(self.index.tensors["rope_freqs.weight"], torch.float32).to(
                    inv.device
                )
                if factors.numel() == inv.numel():
                    rotary.inv_freq = (inv.float() / factors).to(inv.dtype)
        weights = [path for path in absent if not path.endswith("bias")]
        if weights:
            raise ActuatorRefusal(
                f"The GGUF file has no tensor for {len(weights)} of the model's weights, such as "
                f"{weights[0]}, so they would be zero.",
                code="incompatible_block",
                facts={"architecture": self.index.architecture, "missing": weights[:20]},
            )

    def _hash_constants(self, module: Any) -> None:
        for key, buffer in PLE_BUFFERS:
            stated = self.index.fact(key)
            held = module._buffers.get(buffer)
            if stated and held is not None:
                first = module.ple_layer_index * len(held)
                held.copy_(torch.tensor(stated[first : first + len(held)]))


def load_packed_gguf_model(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    device: Any = "cuda:0",
    compute_dtype: torch.dtype | None = None,
    offload_layers: str | int = "none",
    engram_offload: str = "auto",
    vram_limit_bytes: int | None = None,
    trust_remote_code: bool = False,
    repo_id: str | None = None,
    attn_implementation: str | None = None,
) -> tuple[Any, GgufBaseManifest, list[TensorTierSpec]]:
    from transformers import AutoModelForCausalLM

    register_deepseek_v41()
    shards = open_shards(source, gguf_file)
    index = read_index(shards)
    config = synthesize_hf_config(index)
    if attn_implementation is not None:
        config._attn_implementation = attn_implementation
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    if compute_dtype is None:
        native = device.type == "cuda" and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if native else torch.float32
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)
    if any(name.endswith("ffn_gate_exps.weight") for name in index.tensors):
        _split_gate_up(model)
    loader = _Loader(index, model, device, compute_dtype, engram_offload)
    loader.plan(offload_layers, vram_limit_bytes)
    for name, entry in index.tensors.items():
        if not name.endswith(".scale"):
            loader.load(name, entry)
    loader.tie()
    loader.finish()
    install_packed_gguf_experts(model)
    if loader.heads is not None:
        loader.heads.install(model)
    model.requires_grad_(False)
    model._actuator_gguf_packed = True
    model._actuator_execution_device = device
    model._actuator_compute_dtype = compute_dtype
    if any(spec.tier != "vram" for spec in loader.specs):
        model._actuator_offloaded = True
        model.hf_device_map = {"": str(device)}
    kinds = Counter(
        entry.info.type_name
        for entry in index.tensors.values()
        if entry.info.ggml_type not in UNQUANTIZED_TYPES
    )
    small = shards[0].stat().st_size <= 512 * 2**20
    manifest = GgufBaseManifest(
        architecture=index.architecture,
        base_gguf_paths=tuple(os.path.abspath(path) for path in shards),
        base_gguf_repo=repo_id,
        base_gguf_file=gguf_file or shards[0].name,
        base_gguf_sha256=sha256_file(shards[0]) if small else None,
        base_gguf_size=sum(path.stat().st_size for path in shards),
        quant_summary="+".join(name for name, _ in kinds.most_common(3)) or "unquantized",
        hf_to_gguf=loader.names,
        fused_slices=tuple(loader.slices),
    )
    model._actuator_gguf_manifest = manifest
    return model, manifest, loader.specs
