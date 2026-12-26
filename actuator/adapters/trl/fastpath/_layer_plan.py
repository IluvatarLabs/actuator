"""Which decoder layers stay on the GPU, and which stream there from host memory or disk."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from actuator.adapters.trl.fastpath import _tiers
from actuator.compress._gguf_contracts import TensorTierSpec, TierKind, is_packed_expert_param
from actuator.modeling.probes import primary_layer_stack

_SLAB_ALIGN = 16
_EXPERT_SCALES = ("scales", "packed_scales", "weight_scale", "scale", "extra_scales")


@dataclass(frozen=True)
class TensorRef:
    """Where a module keeps one tensor, so that its storage can be moved or swapped."""

    module: Any
    name: str
    path: tuple[str, ...]  # attributes to follow from the parameter, for its quantization state
    key: str
    stays: bool  # trains, or is too small to stream

    def _holder(self) -> Any:
        held = self.module._parameters[self.name]
        for step in self.path[:-1]:
            held = getattr(held, step)
        return held

    def get(self) -> torch.Tensor:
        if self.path:
            return getattr(self._holder(), self.path[-1])
        buffers = self.module._buffers
        return buffers[self.name] if self.name in buffers else self.module._parameters[self.name]

    def set(self, tensor: torch.Tensor) -> None:
        if self.path:
            setattr(self._holder(), self.path[-1], tensor)
            return
        if self.name in self.module._buffers:
            self.module._buffers[self.name] = tensor
            return
        held = self.module._parameters[self.name]
        if not held.is_meta and not tensor.is_meta:
            held.data = tensor
            return
        renewed = torch.Tensor._make_subclass(type(held), tensor, held.requires_grad)
        vars(renewed).update(vars(held))
        self.module._parameters[self.name] = renewed


def is_frozen_table(module: Any) -> bool:
    return getattr(module, "_actuator_frozen_table", False)


def tensor_refs(root: Any) -> Iterator[TensorRef]:
    """Every tensor below ``root`` except those of frozen tables, which place their own."""
    for path, module in root.named_modules():
        if is_frozen_table(module):
            continue
        prefix = f"{path}." if path else ""
        for name, param in module.named_parameters(recurse=False):
            yield TensorRef(module, name, (), prefix + name, param.requires_grad)
            paths: list[tuple[str, ...]] = (
                [(s,) for s in _EXPERT_SCALES] if is_packed_expert_param(param) else []
            )
            if getattr(param, "quant_state", None) is not None:
                paths += [("quant_state", n) for n in ("absmax", "code", "offset")]
                if getattr(param.quant_state, "state2", None) is not None:
                    paths += [("quant_state", "state2", n) for n in ("absmax", "code", "offset")]
            for steps in paths:
                ref = TensorRef(
                    module, name, steps, ".".join((prefix + name, *steps)), steps[-1] == "offset"
                )
                if isinstance(getattr(ref._holder(), steps[-1], None), torch.Tensor):
                    yield ref
        passing = module._non_persistent_buffers_set
        for name, _ in module.named_buffers(recurse=False):
            yield TensorRef(module, name, (), prefix + name, name in passing)


@dataclass
class LayerPart:
    ref: TensorRef
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    place: int  # first byte in the layer's buffer
    spec: TensorTierSpec | None
    shares: bool  # its bytes were already placed for another part


@dataclass
class LayerLayout:
    """One decoder layer's frozen tensors, laid out one after the other in a single buffer."""

    index: int
    layer: Any = None
    parts: list[LayerPart] = field(default_factory=list)
    nbytes: int = 0
    on_card: int = 0
    in_ram: int = 0
    has_file: bool = False
    file_only: bool = False


def in_file(tensor: torch.Tensor, spec: TensorTierSpec | None) -> bool:
    """Whether the tensor's values are still in its weight file only."""
    return tensor.is_meta or (spec is not None and spec.tier == "ssd" and tensor.numel() == 0)


def lay_out(index: int, layer: Any, specs: Sequence[TensorTierSpec]) -> LayerLayout:
    layout = LayerLayout(index, layer, has_file=any(s.file_path for s in specs))
    placed: dict[Any, int] = {}
    for ref in tensor_refs(layer):
        if ref.stays:
            continue
        tensor = ref.get()
        owner = ref.module if not ref.path and ref.name == "weight" else None
        spec = next(
            (
                getattr(c, "tier_spec")
                for c in (tensor, owner)
                if isinstance(getattr(c, "tier_spec", None), TensorTierSpec)
            ),
            None,
        ) or next((s for s in specs if s.name == ref.key or s.name.endswith(f".{ref.key}")), None)
        absent = spec is not None and in_file(tensor, spec)
        nbytes = spec.nbytes if absent else tensor.nbytes
        shape = (
            (nbytes,)
            if (absent and tensor.numel() == 0 and tensor.dtype == torch.uint8)
            else tuple(tensor.shape)
        )
        if spec is not None and spec.file_path is not None:
            key: Any = (spec.file_path, spec.data_offset, spec.nbytes, tensor.dtype)
        elif spec is not None:
            key = (id(spec), tensor.dtype)
        else:
            key = _tiers.storage_key(tensor) or (id(ref.module), ref.name, ref.path)
        shares = key in placed
        place = placed.setdefault(key, layout.nbytes)
        layout.parts.append(LayerPart(ref, shape, tensor.dtype, nbytes, place, spec, shares))
        layout.has_file |= spec is not None and spec.file_path is not None
        layout.file_only |= absent and spec.tier == "ssd" and spec.file_path is not None
        if shares:
            continue
        layout.nbytes = _tiers.align_up(place + nbytes, _SLAB_ALIGN)
        if not absent:
            layout.on_card += nbytes if tensor.is_cuda else 0
            layout.in_ram += nbytes if tensor.device.type == "cpu" else 0
    layout.nbytes = max(layout.nbytes, _SLAB_ALIGN)
    return layout


def lay_out_layers(model: Any, tier_specs: Sequence[TensorTierSpec] | None) -> list[LayerLayout]:
    stack = primary_layer_stack(model)
    by_layer: dict[int, list[TensorTierSpec]] = {}
    for spec in tier_specs or ():
        if not spec.is_frozen_table and spec.layer_index is not None:
            by_layer.setdefault(spec.layer_index, []).append(spec)
    layers = stack[1] if stack is not None else ()
    return [lay_out(i, layer, by_layer.get(i, ())) for i, layer in enumerate(layers)]


@dataclass(frozen=True)
class LayerStreamPlan:
    layer_tiers: tuple[TierKind, ...] = ()
    can_promote_depth: bool = False  # room for a third buffer if copies turn out to be waited for

    @property
    def streamed_layers(self) -> tuple[int, ...]:
        return tuple(i for i, tier in enumerate(self.layer_tiers) if tier != "vram")

    @property
    def ssd_layers(self) -> tuple[int, ...]:
        return tuple(i for i, tier in enumerate(self.layer_tiers) if tier == "ssd")

    @property
    def active(self) -> bool:
        return bool(self.streamed_layers)


def layers_asked(offload_layers: str | int | None) -> str | int:
    """``training.offload_layers`` as ``"none"``, ``"auto"`` or a number of layers."""
    text = str(offload_layers).strip().lower()
    if text in ("none", "off", "false", "0", ""):
        return "none"
    if text == "auto":
        return "auto"
    if not text.isdigit():
        raise ValueError(
            f"Unsupported offload_layers={offload_layers!r}; expected 'none', 'auto', or an integer."
        )
    return int(text)


def _to_disk(streamed: list[int], layouts: Sequence[LayerLayout], ram: int) -> set[int]:
    """The streamed layers read from file on every pass because host memory cannot hold them all.

    The last and the first go first, because they stay on the GPU over the turn between forward and
    backward; then layers spread as far apart as possible.
    """
    disk = {i for i in streamed if layouts[i].file_only}
    excess = sum(layouts[i].nbytes for i in streamed if i not in disk) - ram
    free = [i for i in streamed if layouts[i].has_file and i not in disk]
    for i in dict.fromkeys((streamed[-1], streamed[0])):
        if excess > 0 and i in free:
            disk.add(i)
            excess -= layouts[i].nbytes
    middle = [i for i in free if i not in disk]
    taken: list[int] = []
    while excess > 0 and len(taken) < len(middle):
        rest = [p for p in range(len(middle)) if p not in taken]
        if taken:
            spot = max(rest, key=lambda p: min(abs(p - q) for q in taken))
        else:
            spot = len(middle) // 2
        taken.append(spot)
        disk.add(middle[spot])
        excess -= layouts[middle[spot]].nbytes
    return disk


def _stay_resident(asked: str | int, layouts: Sequence[LayerLayout], budget: int) -> set[int]:
    """The layers that keep their weights on the GPU for the whole run."""
    sizes = [layout.nbytes for layout in layouts]
    everyone = set(range(len(layouts)))
    forced = {i for i in everyone if layouts[i].file_only}
    if asked == "none" or (asked == "auto" and not forced and 0 < budget and sum(sizes) <= budget):
        return everyone
    if isinstance(asked, int):
        last_first = sorted(everyone - forced, reverse=True)
        return everyone - forced - set(last_first[: max(0, asked - len(forced))])
    room = budget - 2 * max(sizes)
    resident = set()
    for i in sorted(everyone - forced):
        if sizes[i] <= room:
            resident.add(i)
            room -= sizes[i]
    return resident


def place_layers(
    asked: str | int, layouts: Sequence[LayerLayout], budget: int, ram: int
) -> tuple[TierKind, ...]:
    """Where each layer's weights live, given the bytes there are for them on the GPU and the host."""
    resident = _stay_resident(asked, layouts, budget)
    streamed = [i for i in range(len(layouts)) if i not in resident]
    disk = _to_disk(streamed, layouts, ram) if streamed else ()
    return tuple(
        "vram" if i in resident else "ssd" if i in disk else "ram" for i in range(len(layouts))
    )


def plan_layer_stream(
    model: Any,
    layouts: Sequence[LayerLayout],
    *,
    offload_layers: str | int,
    device: torch.device,
    vram_limit_bytes: int | None,
    tokens: int,
    lora_params: int,
) -> LayerStreamPlan:
    asked = layers_asked(offload_layers)
    if not layouts:
        return LayerStreamPlan()
    on_card = sum(layout.on_card for layout in layouts)
    vram = _tiers.vram_for_model(device, vram_limit_bytes, on_card)
    trainable = lora_params or sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = model.config.get_text_config()
    hidden = next(
        (
            getattr(cfg, n)
            for n in ("hidden_size", "d_model", "n_embd", "dim")
            if getattr(cfg, n, None)
        ),
        4096,
    )
    step_bytes = trainable * 10 + tokens * hidden * 32
    budget = vram - step_bytes - _tiers.step_reserve(vram, floor_mib=16)

    in_ram = sum(layout.in_ram for layout in layouts)
    ram = _tiers.usable_host_ram(_tiers.available_host_ram() + in_ram)
    tiers = place_layers(asked, layouts, budget, ram)
    streamed = [layout.nbytes for layout, tier in zip(layouts, tiers) if tier != "vram"]
    if not streamed:
        return LayerStreamPlan(tiers)
    resident = sum(layout.nbytes for layout in layouts) - sum(streamed)
    spare = budget - resident - min(len(streamed), 2) * max(streamed)
    return LayerStreamPlan(tiers, can_promote_depth=len(streamed) >= 3 and spare >= max(streamed))
