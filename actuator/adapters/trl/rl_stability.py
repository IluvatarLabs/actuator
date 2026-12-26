"""What keeps reinforcement learning steady: mixture-of-experts routers held still, and LoRA
trained against the bfloat16 weights its merge is served in."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from actuator.recipes.memory import (
    is_excluded_lora_target_name as is_excluded_lora_target_name,
    is_moe_router_name as is_moe_router_name,
)
from actuator.recipes.traits import _EXPERT_COUNT_KEYS

_TEXT_PARTS = ("text_config", "decoder", "generator")
_EXPERTS = ("experts", "routed_experts")
_ROUTERS = ("gate", "router", "moe_router", "expert_router")


def _expert_count(model: Any) -> int | None:
    config = getattr(model, "config", None) or model

    def read(section: Any, key: str) -> Any:
        return section.get(key) if isinstance(section, Mapping) else getattr(section, key, None)

    for section in (config, *(read(config, part) for part in _TEXT_PARTS)):
        for key in _EXPERT_COUNT_KEYS:
            count = read(section, key)
            if type(count) is int and count > 1:
                return count
    return None


def _holds_experts(module: Any) -> bool:
    parts = module._modules
    return any(parts.get(k) for k in _EXPERTS) and any(parts.get(k) for k in _ROUTERS)


def is_moe_model(model: Any) -> bool:
    """Whether ``model`` (or a config) routes tokens between experts."""
    if _expert_count(model) is not None:
        return True
    if not isinstance(model, torch.nn.Module):
        return False
    return any(_holds_experts(m) or (n and is_moe_router_name(n)) for n, m in model.named_modules())


def _discover_moe_routers(model: Any) -> list[tuple[str, Any]]:
    """The modules that score experts, by name: linear layers, or ones that hold the weight."""
    if not is_moe_model(model):
        return []
    experts = _expert_count(model)
    modules = dict(model.named_modules())
    blocks = {name for name, module in modules.items() if _holds_experts(module)}
    found = []
    for name, module in modules.items():
        parent, _, leaf = name.rpartition(".")
        if not name or not (is_moe_router_name(name) or (parent in blocks and leaf in _ROUTERS)):
            continue
        inside = any(not block or f"{name}.".startswith(f"{block}.") for block in blocks)
        weight = getattr(module, "weight", None)
        if isinstance(module, torch.nn.Linear):
            routes = inside or module.out_features == experts
        elif any(isinstance(c, torch.nn.Linear) for c in module.children()):
            routes = False
        else:
            holds = isinstance(weight, torch.nn.Parameter) and weight.ndim == 2
            routes = holds and (inside if experts is None else len(weight) == experts)
        if routes:
            found.append((name, module))
    return sorted(found, key=lambda item: item[0])


def hold_moe_routers(model: Any, *, float32: bool) -> None:
    """Freeze the experts' routers, and have them compute in ``float32`` when asked."""

    def to(value: Any, dtype: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(dtype) if value.is_floating_point() else value
        if isinstance(value, (tuple, list)):
            made = [to(part, dtype) for part in value]
            return type(value)(*made) if hasattr(value, "_fields") else type(value)(made)
        return value

    for _, module in _discover_moe_routers(model):
        module.requires_grad_(False)
        if not float32 or isinstance(module, torch.nn.Linear):
            continue
        compute = module.forward

        @functools.wraps(compute)
        def forward(x: Any, *args: Any, _m: Any = module, _c: Any = compute, **kwargs: Any) -> Any:
            held = {k: p for k, p in _m._parameters.items() if p is not None}
            _m._parameters.update({k: to(p, torch.float32) for k, p in held.items()})
            try:
                with torch.autocast(x.device.type, enabled=False):
                    return to(_c(x.float(), *args, **kwargs), x.dtype)
            finally:
                _m._parameters.update(held)

        module.forward = forward


class _MergedLinear(torch.autograd.Function):
    """A linear layer on ``weight + B @ A`` rounded to bfloat16, as the merged model computes it."""

    @staticmethod
    def _merged(weight: Any, a: Any, b: Any) -> Any:
        return weight.to(torch.bfloat16) + (b.float() @ a.float()).to(torch.bfloat16)

    @staticmethod
    def forward(ctx: Any, x: Any, weight: Any, bias: Any, a: Any, b: Any) -> Any:
        ctx.save_for_backward(x, weight, a, b)
        with torch.autocast(x.device.type, enabled=False):
            bias = None if bias is None else bias.to(torch.bfloat16)
            merged = _MergedLinear._merged(weight, a, b)
            return F.linear(x.to(torch.bfloat16), merged, bias).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> tuple[Any, ...]:
        x, weight, a, b = ctx.saved_tensors
        with torch.autocast(x.device.type, enabled=False):
            back = grad.reshape(-1, grad.shape[-1]).float()
            read = x.reshape(-1, x.shape[-1]).float()
            to_x = to_bias = None
            if ctx.needs_input_grad[0]:
                merged = _MergedLinear._merged(weight, a, b)
                to_x = (grad.to(torch.bfloat16) @ merged).to(x.dtype)
            if ctx.needs_input_grad[2]:
                to_bias = back.sum(0)
            to_a = ((back @ b.float()).t() @ read).to(a.dtype)
            to_b = (back.t() @ (read @ a.float().t())).to(b.dtype)
        return to_x, None, to_bias, to_a, to_b


def _merged_factors(module: Any) -> tuple[Any, Any] | None:
    """``module``'s active LoRA adapters as one ``(A, B)``, or ``None`` when that is not the sum."""
    names = [name for name in module.active_adapters if name in module.lora_A]
    if not names or module.disable_adapters or module.merged or module.fan_in_fan_out:
        return None
    for name in names:
        parts = (module.lora_A[name], module.lora_B[name])
        if name in module.lora_variant:
            return None
        if any(not isinstance(p, torch.nn.Linear) or p.bias is not None for p in parts):
            return None
        if module.training and getattr(module.lora_dropout[name], "p", 0.0) > 0.0:
            return None
    a = [module.lora_A[name].weight for name in names]
    b = [module.lora_B[name].weight.float() * module.scaling[name] for name in names]
    return (a[0], b[0]) if len(names) == 1 else (torch.cat(a), torch.cat(b, dim=1))


def train_as_merged_bf16(model: Any) -> None:
    """Have every LoRA layer compute with its merged weight rounded to bfloat16."""

    def merged_forward(module: Any, compute: Any) -> Any:
        @functools.wraps(compute)
        def forward(x: Any, *args: Any, **kwargs: Any) -> Any:
            factors = None if args or kwargs else _merged_factors(module)
            if factors is None:
                return compute(x, *args, **kwargs)
            base = module.base_layer
            return _MergedLinear.apply(x, base.weight, base.bias, *factors)

        return forward

    from peft.tuners.lora import LoraLayer

    for name, module in model.named_modules():
        base = getattr(module, "base_layer", None)
        if not isinstance(module, LoraLayer) or not module.lora_A or not hasattr(base, "weight"):
            continue
        plain = isinstance(base, torch.nn.Linear) and base.weight.is_floating_point()
        if not plain or hasattr(base, "quant_state"):
            raise ValueError(f"lora_merge_aware='bf16' needs a 16- or 32-bit linear at {name!r}")
        module.forward = merged_forward(module, module.forward)
        module._actuator_merge_aware_bf16 = True  # the fast path leaves these layers alone
