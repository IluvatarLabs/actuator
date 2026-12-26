"""One forward for mixture-of-experts stacks, packed as GGUF or MXFP4 or dense."""

from __future__ import annotations

import types
from collections.abc import Callable, Sequence
from typing import Any, Self

import torch

from actuator.adapters.trl.fastpath import _expert_products as products
from actuator.adapters.trl.fastpath.gguf_formats import get_ggml_format
from actuator.adapters.trl.fastpath.gguf_kernels import decode, expert_scale, gguf_grouped_mm
from actuator.compress._gguf_contracts import TensorTierSpec, is_packed_expert_param

_STACKS = ("gate_up_proj", "gate_proj", "up_proj", "down_proj")
_INDICES = ("top_k_index", "router_indices", "selected_experts", "topk_indices")
_WEIGHTS = ("top_k_weights", "routing_weights", "topk_weights")


class PackedExperts(torch.nn.Parameter):
    """A frozen stack kept packed; ``logical_shape`` is the shape of the dense one."""

    is_packed_expert = True
    logical_shape: torch.Size

    def _like(self, change: Callable[[torch.Tensor], torch.Tensor]) -> Self:
        copy = torch.Tensor._make_subclass(type(self), change(self.data), False)
        for name, value in vars(self).items():
            setattr(copy, name, change(value) if isinstance(value, torch.Tensor) else value)
        return copy

    def to(self, *args: Any, **kwargs: Any) -> Self:
        device, _, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if self.is_meta or device is None or torch.device(device) == self.device:
            return self
        return self._like(lambda t: t.to(device, non_blocking=non_blocking))

    def detach(self) -> Self:
        return self._like(torch.Tensor.detach)

    def __deepcopy__(self, memo: Any) -> Self:
        return self._like(torch.Tensor.clone)

    def __reduce_ex__(self, protocol: Any) -> Any:
        return _rebuild, (type(self), self.data, dict(vars(self)))


def _rebuild(cls: type, data: torch.Tensor, facts: dict[str, Any]) -> Any:
    param = torch.Tensor._make_subclass(cls, data, False)
    vars(param).update(facts)
    return param


class ActuatorGGUFExpertParam(PackedExperts):
    ggml_type: int
    compute_dtype: torch.dtype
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
    ) -> Self:
        facts = {
            "ggml_type": get_ggml_format(ggml_type).type_id,
            "logical_shape": torch.Size(int(d) for d in logical_shape),
            "compute_dtype": compute_dtype,
            "packed_scales": packed_scales,
            "packed_transposed": packed_transposed,
            "tier_spec": tier_spec,
        }
        return _rebuild(cls, data.detach().contiguous().view(torch.uint8), facts)

    @property
    def packed_shape(self) -> tuple[int, int, int]:
        """``(experts, out, in)``, as the file stores it."""
        experts, first, second = self.logical_shape
        return (experts, second, first) if self.packed_transposed else (experts, first, second)

    def dequant_expert_slice(self, expert_ids: Any, dtype: torch.dtype | None = None) -> Any:
        index = torch.as_tensor(expert_ids, dtype=torch.long, device=self.device)
        experts, *shape = self.packed_shape
        dense = decode(
            self.data.reshape(experts, -1).index_select(0, index),
            self.ggml_type,
            (len(index), *shape),
            dtype=dtype or self.compute_dtype,
            scale=expert_scale(self.packed_scales, index, self.packed_shape),
        )
        return dense.transpose(-1, -2).contiguous() if self.packed_transposed else dense

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        return self.dequant_expert_slice(range(self.logical_shape[0]), dtype)

    def multiply(self, x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        return gguf_grouped_mm(
            x,
            self.data,
            counts,
            self.ggml_type,
            self.packed_shape,
            compute_dtype=x.dtype,
            weight_scale=self.packed_scales,
        )

    def __repr__(self) -> str:
        return (
            f"ActuatorGGUFExpertParam(logical_shape={tuple(self.logical_shape)}, "
            f"ggml_type={get_ggml_format(self.ggml_type).name}, device={self.device})"
        )


class PackedMxfp4(PackedExperts):
    """MXFP4 blocks ``(experts, out, groups, 16)`` with a ``uint8`` scale for each."""

    packed_format = "mxfp4"
    scales: torch.Tensor

    def __new__(cls, data: Any, requires_grad: bool = False, scales: Any = None, **_: Any) -> Self:
        blocks = data.dtype == torch.uint8 and data.dim() == 4 and data.shape[-1] == 16
        if scales is None or not blocks:
            raise ValueError("an MXFP4 expert stack is uint8 blocks (E, N, G, 16) and scales")
        shape = torch.Size((data.shape[0], data.shape[2] * 32, data.shape[1]))
        return _rebuild(cls, data, {"scales": scales, "logical_shape": shape})

    def operands(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.scales = self.scales.to(self.device)
        return self.data, self.scales

    def dequantize(self, dtype: Any = None) -> torch.Tensor:
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors

        return convert_moe_packed_tensors(*self.operands(), dtype=dtype or torch.bfloat16)

    def multiply(self, x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        if products.mxfp4_runs():
            return products.mxfp4_linear(x.to(torch.bfloat16), *self.operands(), counts)
        return products.dense_linear(x, self.dequantize(), counts, many=True)


def _project(module: Any, name: str, x: torch.Tensor, counts: Any, experts: Any) -> torch.Tensor:
    """One projection of the rows of ``x``, sorted by expert, with its bias and its adapter."""
    weight = getattr(module, name)
    turned = getattr(module, "is_transposed", True)
    if is_packed_expert_param(weight):
        turned = getattr(weight, "packed_transposed", True)
        out = weight.multiply(x, counts)
    else:
        weight = weight if turned else weight.transpose(-2, -1)
        out = products.dense_linear(x, weight, counts, many=True)
    bias = getattr(module, f"{name}_bias", None)
    if bias is not None:
        out = out + bias.to(out)[experts]
    factors = getattr(module, f"{name}_lora", None)
    if factors is None:
        return out
    *sides, scaling = factors
    if not turned:
        sides = [side.transpose(-2, -1) for side in reversed(sides)]
    return out + products.low_rank(x.to(out.dtype), *sides, counts) * scaling


def _gated(module: Any, x: torch.Tensor, project: Callable[..., torch.Tensor]) -> torch.Tensor:
    own_gate = getattr(module, "_apply_gate", None)
    alpha = getattr(module, "alpha", None)
    limit = getattr(module, "limit", None)
    clamps = alpha is not None and limit is not None
    split = hasattr(module, "gate_proj")
    both = None if split else project("gate_up_proj", x)
    if both is not None and callable(own_gate):
        return own_gate(both)
    if split:
        gate = project("gate_proj", x)
        up = project("up_proj", x)
        if hasattr(module, "gated"):  # our own experts, which take the two as they are
            return module.gated(gate, up)
    elif clamps:
        gate = both[..., ::2]
        up = both[..., 1::2]
    else:
        gate, up = both.chunk(2, dim=-1)
    if clamps:
        gate = gate.clamp(max=limit)
        return (up.clamp(min=-limit, max=limit) + 1.0) * (gate * torch.sigmoid(gate * alpha))
    if callable(own_gate):
        return own_gate(torch.cat((gate, up), dim=-1))
    return module.act_fn(gate) * up


def forward(
    self: Any, hidden_states: torch.Tensor, indices: Any = None, weights: Any = None, **named: Any
) -> torch.Tensor:
    """The weighted sum of each token's experts, every projection run once over sorted rows."""
    indices = next((named[k] for k in _INDICES if named.get(k) is not None), indices)
    weights = next((named[k] for k in _WEIGHTS if named.get(k) is not None), weights)
    if indices is None or weights is None:
        raise ValueError(
            f"{type(self).__name__} packed forward requires routing indices and weights."
        )
    count = self.num_experts
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    indices = indices.reshape(len(hidden), -1)
    top_k = indices.shape[1]
    weights = weights.reshape(len(hidden), -1)
    if weights.shape[1] != top_k:
        weights = weights.gather(1, indices.clamp(0, count - 1).long())
    ids = indices.reshape(-1)
    # Rows routed to no expert here sort last and contribute zero.
    strays = getattr(self, "_is_expert_parallel", False)
    if isinstance(self._parameters.get("down_proj"), ActuatorGGUFExpertParam):
        strays = strays or bool(((ids < 0) | (ids >= count)).any())
    ids = torch.where(ids < 0, count, ids) if strays else ids
    ids, order = torch.sort(ids)
    x = hidden[order // top_k]
    counted = ids.int() if ids.is_cuda else ids.float()
    counts = torch.histc(counted, bins=count, min=0, max=count - 1).to(torch.int32)
    stray = (ids >= count).unsqueeze(-1) if strays else None
    ids = ids.clamp(max=count - 1) if strays else ids

    def project(name: str, rows: torch.Tensor) -> torch.Tensor:
        rows = rows if stray is None else rows.masked_fill(stray, 0.0)
        out = _project(self, name, rows, counts, ids)
        return out if stray is None else out.masked_fill(stray, 0.0)

    share = weights.reshape(-1)[order].unsqueeze(-1)
    inner = _gated(self, x, project)
    first = hasattr(self, "gated")  # still float32 here, so the gradients are rounded once less
    out = project("down_proj", (inner * share if first else inner).to(x.dtype))
    if getattr(self, "has_post_expert_norm", False):
        out = self._apply_post_expert_norm(out, ids)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=order.device)
    out = (out if first else out * share)[inverse]
    return out.view(len(hidden), top_k, -1).sum(1).to(hidden_states.dtype).view_as(hidden_states)


def _use_shared_forward(module: Any) -> None:
    module.forward = types.MethodType(forward, module)


def install_packed_gguf_experts(model: Any) -> None:
    for module in model.modules():
        stacks = [module._parameters.get(name) for name in _STACKS]
        packed = next((p for p in stacks if isinstance(p, ActuatorGGUFExpertParam)), None)
        if packed is not None and type(module).forward is not forward:
            if getattr(module, "num_experts", None) is None:
                module.num_experts = packed.logical_shape[0]
            _use_shared_forward(module)


def _gate_up_stacks(module: Any) -> tuple[Any, Any] | None:
    """The gate-and-up and down stacks of a module this forward can run, if it has that shape."""
    # Registered parameters only: reading a parametrized stack would decode it.
    stacks = (module._parameters.get("gate_up_proj"), module._parameters.get("down_proj"))
    gates = callable(getattr(module, "_apply_gate", None)) or callable(
        getattr(module, "act_fn", None)
    )
    if None in stacks or not (gates and getattr(module, "has_gate", True)):
        return None
    shapes = [tuple(getattr(p, "logical_shape", p.shape)) for p in stacks]
    if any(len(shape) != 3 or 0 in shape for shape in shapes):
        return None
    (experts, hidden, both), (others, inner, out) = shapes
    fits = experts == others == getattr(module, "num_experts", None)
    return stacks if fits and hidden == out and both == 2 * inner else None


def install_mxfp4(model: Any) -> dict[str, Any]:
    found = []
    for module in model.modules():
        stacks = _gate_up_stacks(module)
        if stacks is not None and all(isinstance(p, PackedMxfp4) for p in stacks):
            found.append(module)
    if not found:
        why = (
            "The model holds no compatible MoE experts module whose expert stacks are kept "
            "in MXFP4."
        )
        return {"active": False, "modules": 0, "why_not": why, "dense": 0}
    names = ("gate_up_proj", "down_proj")
    why = products.prove_mxfp4({name: getattr(found[0], name).operands() for name in names})
    for module in found:
        _use_shared_forward(module)
    packed = len(found) if why is None else 0
    return {
        "active": why is None,
        "modules": packed,
        "why_not": why,
        "dense": len(found) - packed,
    }


def install_dense(model: Any) -> int:
    """Run adapters on dense expert stacks as low-rank products instead of merged weights."""
    from peft.tuners.lora.layer import ParamWrapper

    wrappers = []
    for module in model.modules():
        if not (
            isinstance(module, ParamWrapper)
            and module.parameter_name in ("gate_up_proj", "down_proj")
        ):
            continue
        base = module.get_base_layer()
        stacks = _gate_up_stacks(base)
        if (
            stacks is not None
            and getattr(base, "is_transposed", True)
            and all(not is_packed_expert_param(p) and products.dense_runs(p) for p in stacks)
        ):
            wrappers.append(module)
    for wrapper in wrappers:
        _use_shared_forward(wrapper.get_base_layer())
        wrapper.forward = types.MethodType(_low_rank_forward, wrapper)
    return len(wrappers)


def forward_with_lora_slot(
    wrapper: Any, adapter: str | None, x: Any, *args: Any, **kwargs: Any
) -> Any:
    """Invoke ``wrapper.base_layer`` with delta factors injected onto ``<param>_lora``."""
    wrapper._check_forward_args(x, *args, **kwargs)
    experts = wrapper.get_base_layer()
    slot = f"{wrapper.parameter_name}_lora"
    setattr(experts, slot, wrapper.get_delta_factors(adapter) if adapter is not None else None)
    try:
        return wrapper.base_layer(x, *args, **kwargs)
    finally:
        setattr(experts, slot, None)


def _low_rank_forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
    """``ParamWrapper.forward`` with the adapter's factors handed to the shared forward."""
    active = [name for name in self.active_adapters if name in self.lora_A]
    plain = (
        len(active) == 1
        and not self.use_dora.get(active[0], False)
        and self.lora_B[active[0]].bias is None
        and "adapter_names" not in kwargs
    )
    if self.disable_adapters or self.merged or not plain:
        return type(self).forward(self, x, *args, **kwargs)
    return forward_with_lora_slot(self, active[0], x, *args, **kwargs)
