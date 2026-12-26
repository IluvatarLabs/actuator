"""LoRA projections and gated MLPs run as one autograd function each."""

from __future__ import annotations

import functools
import importlib.util
import sys
import types
from collections import Counter
from typing import Any, NamedTuple

import torch

from actuator.adapters.trl.fastpath import checkpoint
from actuator.adapters.trl.fastpath._patch import code_of, inactive
from actuator.adapters.trl.fastpath.families import ASIDE, GATED_MLP, family
from actuator.errors import ActuatorDefect

_HALF = (torch.bfloat16, torch.float16)
_DROPOUTS = (torch.nn.Dropout, torch.nn.Identity)
_ADAPTER = "_fused_lora_adapter"
_ACTIVATION = "_fused_lora_activation"
_OVERWRITE = "_fused_lora_overwrite"
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_LIGER_MLP = {"silu": "swiglu", "gelu_tanh": "geglu"}
_GELU_B = 0.7978845608028654
_GELU_C = 0.044715
_MERGE_AWARE = "lora_merge_aware: bf16 simulates merged weights, so fused_lora stands aside"

# PEFT's and bitsandbytes' classes, once ``install`` has seen which of them are loaded.
_LORA_LINEAR: type | None = None
_LORA_CLASSES: tuple[type, ...] = ()
_LINEAR4BIT: type | None = None
_NF4_DEQUANT: Any = None
_TRITON: Any = None
_KERNEL_KINDS: set[tuple[torch.dtype, str]] = set()
_SKIP_DOWN = False
_COUNTS = {
    f"{mode}_{outcome}": 0
    for mode in ("eager", "traced")
    for outcome in ("fused", "peft", "peft_no_gradient", "peft_dtype", "peft_other")
}


def counts() -> dict[str, int]:
    return dict(_COUNTS)


@torch.compiler.assume_constant_result
def _count_call(traced: bool, reason: str | None) -> None:
    mode = "traced" if traced else "eager"
    for outcome in ("fused",) if reason is None else ("peft", f"peft_{reason}"):
        _COUNTS[f"{mode}_{outcome}"] += 1


def skip_down(value: bool) -> bool:
    """Leave out the last product of every traced MLP, for a replay nobody reads the result of."""
    global _SKIP_DOWN
    previous = _SKIP_DOWN
    _SKIP_DOWN = value
    return previous


# --- Which layers can be fused ---


def install(model: Any) -> dict[str, Any]:
    """Fuse every LoRA MLP and projection of ``model`` whose arithmetic is the standard one."""
    global _LORA_LINEAR, _LORA_CLASSES, _LINEAR4BIT
    if getattr(model, "_actuator_merge_aware_ctx", None) is not None or any(
        getattr(m, "_actuator_merge_aware_bf16", False) for m in model.modules()
    ):
        return inactive(_MERGE_AWARE)
    if not hasattr(model, "get_base_model"):
        return inactive("The model carries no LoRA adapter.")
    from peft.tuners.lora.layer import Linear

    from actuator.adapters.trl.fastpath.experts import install_dense

    four_bit = getattr(sys.modules.get("peft.tuners.lora.bnb"), "Linear4bit", None)
    _LORA_LINEAR = Linear
    _LORA_CLASSES = (Linear,) if four_bit is None else (Linear, four_bit)
    _LINEAR4BIT = getattr(sys.modules.get("bitsandbytes.nn"), "Linear4bit", None)
    base = model.get_base_model()
    key = family(base.config) if hasattr(base, "config") else ""
    aside = ASIDE.get(key, {}).get("mlp")
    mlps: list[tuple[Any, str]] = []
    projections: list[Any] = []
    claimed: set[int] = set()
    not_fused: Counter[str] = Counter()
    for name, module in base.named_modules():
        leaf = name.rpartition(".")[2]
        if _is_gated_mlp(module):
            activation = _activation_of(module.act_fn)
            problem = _mlp_problem(module, activation)
            if problem is None:
                mlps.append((module, activation))
                claimed.update(id(getattr(module, part)) for part in _PROJECTIONS)
            else:
                not_fused[f"mlp: {problem}"] += 1
        elif leaf == "mlp" and aside:
            not_fused[f"mlp: {aside}"] += 1
        elif type(module) in _LORA_CLASSES and id(module) not in claimed:
            replaced = "forward" in vars(module) or "forward" in vars(module.base_layer)
            problem = "its forward is already replaced" if replaced else _problem(module)
            if problem is None:
                projections.append(module)
            else:
                not_fused[f"{leaf or 'linear'}: {problem}"] += 1
    experts = install_dense(model)
    fused = len(mlps) + len(projections) + experts
    if not fused and not not_fused:
        return inactive(f"No eligible LoRA MLP or linear layer found in {key!r}.")
    if not fused:
        reason, count = not_fused.most_common(1)[0]
        return inactive(
            f"No LoRA layer meets fused conditions (most often {reason}, "
            f"{count}/{not_fused.total()}).",
            not_fused=dict(not_fused),
        )
    kernels = "not used: no MLP is fused"
    if mlps:
        kernels = _prepare_kernels(
            {(_compute_dtype(m.gate_proj.base_layer), act) for m, act in mlps}
        )
    for mlp, activation in mlps:
        setattr(mlp, _ADAPTER, mlp.gate_proj.active_adapters[0])
        setattr(mlp, _ACTIVATION, activation)
        setattr(mlp, _OVERWRITE, key in GATED_MLP)
        mlp.forward = types.MethodType(_fused_mlp_forward, mlp)
    for projection in projections:
        setattr(projection, _ADAPTER, projection.active_adapters[0])
        projection.forward = types.MethodType(_fused_projection_forward, projection)
    return {
        "active": True,
        "modules": fused,
        "why_not": None,
        "mlp": len(mlps),
        "projections": len(projections),
        "not_fused": dict(not_fused),
        "activation": kernels,
        **({"experts": experts} if experts else {}),
    }


def liger_switches(model: Any) -> dict[str, bool]:
    activations = {vars(m).get(_ACTIVATION) for m in model.modules()} - {None}
    return {_LIGER_MLP[activation]: False for activation in activations}


def _problem(projection: Any) -> str | None:
    """Why PEFT has to run ``projection`` itself, as it stands now."""
    if type(projection) not in _LORA_CLASSES:
        return "no PEFT LoRA adapter"
    if getattr(projection, "_actuator_merge_aware_bf16", False):
        return "lora_merge_aware: bf16 active"
    base = projection.base_layer
    if type(base) is not torch.nn.Linear and _packed(base) is None:
        return "a base layer that is neither plain nor 4-bit linear"
    if base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return "a base layer that trains"
    if projection.merged:
        return "an adapter merged into the base weight"
    active = projection.active_adapters
    if len(active) != 1 or active[0] not in projection.lora_A:
        return "not exactly one active adapter"
    name = active[0]
    if name in projection.lora_variant:
        return "DoRA or another LoRA variant"
    if projection.lora_bias.get(name, False):
        return "a bias on the adapter"
    if type(projection.lora_dropout[name]) not in _DROPOUTS:
        return "a dropout of another kind"
    return None


def _is_gated_mlp(module: Any) -> bool:
    from transformers.models.llama.modeling_llama import LlamaMLP

    return code_of(type(module).forward) == code_of(LlamaMLP.forward)


def _mlp_problem(mlp: Any, activation: str | None) -> str | None:
    if "forward" in vars(mlp):
        return "its forward is already replaced"
    if activation is None:
        return "an activation other than SiLU or GELU-tanh"
    parts = [getattr(mlp, name) for name in _PROJECTIONS]
    problem = next(filter(None, map(_problem, parts)), None)
    if problem is not None:
        return problem
    if any("forward" in vars(part) or "forward" in vars(part.base_layer) for part in parts):
        return "its forward is already replaced"
    if any(part.base_layer.bias is not None for part in parts):
        return "a bias on a base layer"
    if len({part.active_adapters[0] for part in parts}) != 1:
        return "different active adapters on its projections"
    return None


def _activation_of(act_fn: Any) -> str | None:
    from transformers.activations import GELUTanh, SiLUActivation

    if isinstance(act_fn, (torch.nn.SiLU, SiLUActivation)):
        return "silu"
    inner = getattr(act_fn, "act", None)
    tanh = (
        type(act_fn) is GELUTanh
        and isinstance(inner, functools.partial)
        and inner.func is torch.nn.functional.gelu
        and not inner.args
        and inner.keywords == {"approximate": "tanh"}
    )
    return "gelu_tanh" if tanh else None


def _packed(base: Any) -> Any:
    if _LINEAR4BIT is None:
        return None
    cached = vars(base).get("_actuator_is_4bit")
    if cached is None:
        cached = isinstance(base, _LINEAR4BIT)
        vars(base)["_actuator_is_4bit"] = cached
    return base if cached else None


def _compute_dtype(base: Any) -> torch.dtype | None:
    return base.weight.dtype if _packed(base) is None else getattr(base, "compute_dtype", None)


# --- The replaced forwards ---


def _peft_reason(
    x: torch.Tensor, args: tuple, kwargs: dict[str, Any], name: str, projections: tuple
) -> str | None:
    if not torch.is_grad_enabled() and not checkpoint.forwarding():
        return "no_gradient"
    if args or kwargs:
        return "other"
    device = x.device.type
    autocast = torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) != x.dtype
    if autocast or not x.dtype.is_floating_point:
        return "dtype"
    trains = x.requires_grad
    for projection in projections:
        if (
            projection.disable_adapters
            or projection.active_adapters != [name]
            or _problem(projection) is not None
        ):
            return "other"
        if _compute_dtype(projection.base_layer) not in (None, x.dtype):
            return "dtype"
        weights = (projection.lora_A[name].weight, projection.lora_B[name].weight)
        trains = trains or weights[0].requires_grad or weights[1].requires_grad
    return None if trains else "no_gradient"


def _dropout_mask(
    projection: Any, name: str, x: torch.Tensor, width: int
) -> tuple[torch.Tensor | None, float]:
    dropout = projection.lora_dropout[name]
    p = getattr(dropout, "p", 0.0)
    if not p or not dropout.training:
        return None, 1.0
    dtype = x.dtype
    if getattr(projection, "cast_input_dtype_enabled", True) and not (
        type(projection) is not _LORA_LINEAR and torch.is_autocast_enabled()
    ):
        dtype = projection.lora_A[name].weight.dtype
    ones = torch.ones((*x.shape[:-1], width), dtype=dtype, device=x.device)
    return dropout(ones) != 0, (1.0 / (1.0 - p) if p < 1 else 0.0)


def _operands(projection: Any, name: str, x: torch.Tensor, width: int) -> tuple[tuple, tuple]:
    """The tensors a fused function takes for one projection, and its constants."""
    keep, drop = _dropout_mask(projection, name, x, width)
    base = projection.base_layer
    packed = _packed(base)
    weight = base.weight if packed is None else None
    tensors = (projection.lora_A[name].weight, projection.lora_B[name].weight, weight, keep)
    return tensors, (packed, projection.scaling[name], drop)


def _fused_mlp_forward(self: Any, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    name = getattr(self, _ADAPTER)
    gate = self.gate_proj
    up = self.up_proj
    down = self.down_proj
    compiling = torch.compiler.is_compiling()
    reason = _peft_reason(x, args, kwargs, name, (gate, up, down))
    _count_call(compiling, reason)
    if reason is not None:
        return type(self).forward(self, x, *args, **kwargs)
    width = x.shape[-1]
    gate_tensors, gate_facts = _operands(gate, name, x, width)
    up_tensors, up_facts = _operands(up, name, x, width)
    down_tensors, down_facts = _operands(down, name, x, down.in_features)
    facts = (gate_facts, up_facts, down_facts)
    handed = None if compiling else []
    plan = (facts, getattr(self, _ACTIVATION), getattr(self, _OVERWRITE), handed)
    body = FusedLoraMLPBody.apply(plan, x, *gate_tensors, *up_tensors, *down_tensors)
    if handed is None:
        return body
    return FusedLoraMLP.apply(body, _side(down_tensors, down_facts), handed)


def _fused_projection_forward(
    self: Any, x: torch.Tensor, *args: Any, **kwargs: Any
) -> torch.Tensor:
    name = getattr(self, _ADAPTER)
    reason = _peft_reason(x, args, kwargs, name, (self,))
    _count_call(torch.compiler.is_compiling(), reason)
    if reason is not None:
        return type(self).forward(self, x, *args, **kwargs)
    bias = self.base_layer.bias
    tensors, facts = _operands(self, name, x, x.shape[-1])
    return FusedLoraLinear.apply(facts, x, None if bias is None else bias.to(x.dtype), *tensors)


# --- One projection inside a fused function ---


class _Side(NamedTuple):
    a: torch.Tensor
    b: torch.Tensor
    weight: torch.Tensor | None
    keep: torch.Tensor | None
    packed: Any
    scale: float
    drop: float


def _side(tensors: tuple, facts: tuple) -> _Side:
    a, b, weight, keep = tensors
    packed, scale, drop = facts
    keep = None if keep is None else keep.reshape(-1, keep.shape[-1])
    return _Side(a, b, weight, keep, packed, scale, drop)


def _sides(tensors: tuple, facts: tuple) -> tuple[_Side, _Side, _Side]:
    return (
        _side(tensors[0:4], facts[0]),
        _side(tensors[4:8], facts[1]),
        _side(tensors[8:12], facts[2]),
    )


def _weight(side: _Side, dtype: torch.dtype) -> torch.Tensor:
    global _NF4_DEQUANT
    if side.packed is None:
        return side.weight
    if _NF4_DEQUANT is None:
        from actuator.adapters.trl.fastpath import nf4

        _NF4_DEQUANT = nf4.dequantize
    full = _NF4_DEQUANT(side.packed)
    return full if full.dtype == dtype else full.to(dtype)


def _dropped(rows: torch.Tensor, side: _Side) -> torch.Tensor:
    return rows if side.keep is None else (rows * side.keep).mul_(side.drop)


def _scaled_mm(m1: torch.Tensor, m2: torch.Tensor, scale: float) -> torch.Tensor:
    return m1.new_empty((m1.shape[0], m2.shape[1])).addmm_(m1, m2, beta=0, alpha=scale)


def _run(side: _Side, rows: torch.Tensor, xa: Any = None, bias: Any = None) -> torch.Tensor:
    y = torch.nn.functional.linear(rows, _weight(side, rows.dtype), bias)
    if xa is None:
        xa = torch.mm(_dropped(rows, side), side.a.to(rows.dtype).t())
    return y.addmm_(xa, side.b.to(rows.dtype).t(), alpha=side.scale)


def _input_grad(
    side: _Side, grad: torch.Tensor, gb: torch.Tensor, *, onto: Any = None, out: Any = None
) -> torch.Tensor:
    """The gradient of a projection's input, on top of ``onto``; ``gb`` is ``grad @ b``."""
    weight = _weight(side, grad.dtype)
    dx = torch.mm(grad, weight, out=out) if onto is None else onto.addmm_(grad, weight)
    a = side.a.to(grad.dtype)
    if side.keep is None:
        return dx.addmm_(gb, a, alpha=side.scale)
    return dx.add_(torch.mm(gb, a).mul_(side.keep), alpha=side.drop * side.scale)


def _adapter_grads(
    side: _Side, dropped: torch.Tensor, grad: torch.Tensor, gb: torch.Tensor, need: tuple
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    da = db = None
    if need[0]:
        da = _scaled_mm(gb.t(), dropped, side.scale).to(side.a.dtype)
    if need[1]:
        xa = torch.mm(dropped, side.a.to(grad.dtype).t())
        db = _scaled_mm(grad.t(), xa, side.scale).to(side.b.dtype)
    return da, db


# --- The fused functions ---


class FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, facts, x, bias, *tensors):
        ctx.save_for_backward(x, *tensors)
        ctx.facts = facts
        y = _run(_side(tensors, facts), x.reshape(-1, x.shape[-1]), bias=bias)
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        x, *tensors = ctx.saved_tensors
        _, need_x, need_bias, need_a, need_b, need_weight, _ = ctx.needs_input_grad
        if need_weight or need_bias:
            raise ActuatorDefect("a fused LoRA projection was given a base layer that trains")
        side = _side(tensors, ctx.facts)
        grad = grad.reshape(-1, grad.shape[-1])
        gb = torch.mm(grad, side.b.to(grad.dtype))
        dx = da = db = None
        if need_x:
            dx = _input_grad(side, grad, gb).view(x.shape)
        if need_a or need_b:
            dropped = _dropped(x.reshape(-1, x.shape[-1]), side)
            da, db = _adapter_grads(side, dropped, grad, gb, (need_a, need_b))
        return None, dx, None, da, db, None, None


class FusedLoraMLP(torch.autograd.Function):
    """The down projection of an MLP.

    It saves nothing, so a checkpoint's replay can stop before it, and hands its gradient to the
    body, which can work out the input it needs from what it saved itself.
    """

    @staticmethod
    def forward(ctx, h, down, handed):
        ctx.handed = handed
        ctx.shape = h.shape
        out = _run(down, h.reshape(-1, h.shape[-1]))
        return out.view(*h.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        ctx.handed.append(grad.reshape(-1, grad.shape[-1]))
        return grad.new_zeros(()).expand(ctx.shape), None, None


class FusedLoraMLPBody(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, x, *tensors):
        facts, act, overwrite, handed = plan
        gate, up, down = _sides(tensors, facts)
        rows = x.reshape(-1, x.shape[-1])
        compiling = torch.compiler.is_compiling()
        xa_gate = xa_up = None
        if gate.keep is None and up.keep is None and not compiling:
            stacked = torch.cat((gate.a, up.a)).to(x.dtype)
            xa_gate, xa_up = torch.mm(rows, stacked.t()).split((len(gate.a), len(up.a)), 1)
        e = _run(gate, rows, xa_gate)
        u = _run(up, rows, xa_up)
        if handed is None and _SKIP_DOWN:
            out = rows.new_empty(rows.shape)
        else:
            out = _act_mul(e, u, act)
            if handed is None:
                out = _run(down, out)
        ctx.save_for_backward(x, e, u, *tensors)
        ctx.plan = plan
        ctx.overwrite = overwrite and not compiling and x.grad_fn is not None
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        x = saved[0]
        e = saved[1]
        u = saved[2]
        tensors = saved[3:]
        plan = ctx.plan
        facts = plan[0]
        act = plan[1]
        handed = plan[3]
        need_x = ctx.needs_input_grad[1]
        need_gate = ctx.needs_input_grad[2:6]
        need_up = ctx.needs_input_grad[6:10]
        need_down = ctx.needs_input_grad[10:14]
        if need_gate[2] or need_up[2] or need_down[2]:
            raise ActuatorDefect("a fused LoRA MLP was given a base layer that trains")
        gate, up, down = _sides(tensors, facts)
        rows = x.reshape(-1, x.shape[-1])
        grad = grad.reshape(-1, grad.shape[-1]) if handed is None else handed.pop()
        gb = torch.mm(grad, down.b.to(grad.dtype))
        dh = _input_grad(down, grad, gb)
        h, du, de = _act_mul_backward(dh, e, u, act)
        if down.keep is not None:
            h.mul_(down.keep).mul_(down.drop)
        grads_down = _adapter_grads(down, h, grad, gb, need_down)
        out = rows.detach() if need_x and ctx.overwrite and _owns_storage(x) else None
        if gate.keep is None and up.keep is None:
            grads_gate, grads_up, dx = _stacked_grads(
                rows, (gate, up), (de, du), (need_gate, need_up), need_x, out
            )
        else:
            gb_up = torch.mm(du, up.b.to(du.dtype))
            gb_gate = torch.mm(de, gate.b.to(de.dtype))
            grads_up = _adapter_grads(up, _dropped(rows, up), du, gb_up, need_up)
            grads_gate = _adapter_grads(gate, _dropped(rows, gate), de, gb_gate, need_gate)
            dx = None
            if need_x:
                dx = _input_grad(up, du, gb_up, out=out)
                dx = _input_grad(gate, de, gb_gate, onto=dx)
        dx = None if dx is None else dx.view(x.shape)
        none = (None, None)
        return None, dx, *grads_gate, *none, *grads_up, *none, *grads_down, *none


def _stacked_grads(
    rows: torch.Tensor, sides: tuple, grads: tuple, need: tuple, need_x: bool, out: Any
) -> tuple[Any, Any, Any]:
    """The gradients of two projections of the same rows, their adapters taken together."""
    dtype = rows.dtype
    ranks = [len(side.a) for side in sides]
    stacked = torch.cat([side.a for side in sides]).to(dtype)
    b = [side.b.to(dtype) for side in sides]
    if torch.compiler.is_compiling():
        p = torch.cat([torch.mm(g, f).mul_(s.scale) for g, f, s in zip(grads, b, sides)], 1)
    else:
        p = rows.new_empty((len(rows), sum(ranks)))
        for block, g, f, s in zip(p.split(ranks, 1), grads, b, sides):
            block.addmm_(g, f, beta=0, alpha=s.scale)
    found = [[None, None], [None, None]]
    if need[0][1] or need[1][1]:
        xa = torch.mm(rows, stacked.t()).split(ranks, 1)
        for i, side in enumerate(sides):
            if need[i][1]:
                found[i][1] = _scaled_mm(grads[i].t(), xa[i], side.scale).to(side.b.dtype)
    if need[0][0] or need[1][0]:
        da = torch.mm(p.t(), rows).split(ranks, 0)
        for i, side in enumerate(sides):
            if need[i][0]:
                found[i][0] = da[i].to(side.a.dtype)
    dx = None
    if need_x:
        dx = torch.mm(p, stacked, out=out)
        for i in (1, 0):
            dx.addmm_(grads[i], _weight(sides[i], dtype))
    return found[0], found[1], dx


def _owns_storage(t: torch.Tensor) -> bool:
    whole = t.untyped_storage().nbytes() == t.numel() * t.element_size()
    return whole and t.is_contiguous() and t.storage_offset() == 0


# --- The activation product, ``act(e) * u`` ---


def _act_mul(e: torch.Tensor, u: torch.Tensor, act: str) -> torch.Tensor:
    if _kernel_runs(act, e, u):
        h = torch.empty_like(e)
        _launch("act_mul_forward", act, e, u, h)
        return h
    if act == "gelu_tanh":
        return torch.nn.functional.gelu(e, approximate="tanh").mul_(u)
    return torch.nn.functional.silu(e).mul_(u)


def _act_mul_backward(
    dh: torch.Tensor, e: torch.Tensor, u: torch.Tensor, act: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(act(e) * u, du, de)``; the kernel writes them over its three inputs."""
    if _kernel_runs(act, dh, e, u):
        _launch("act_mul_backward", act, dh, e, u)
        torch.autograd.graph.increment_version((e, u))
        return dh, e, u
    work = torch.float32 if e.dtype in _HALF else e.dtype
    e_work = e.to(work)
    if act == "gelu_tanh":
        t = torch.tanh(_GELU_B * (e_work + _GELU_C * (e_work * e_work * e_work)))
        f = (0.5 * e_work * (1 + t)).to(e.dtype)
        slope = 0.5 * (1 + t) + 0.5 * e_work * (1 - t * t) * _GELU_B * (
            1 + 3 * _GELU_C * e_work * e_work
        )
    else:
        sigma = torch.sigmoid(e_work)
        f = (e_work * sigma).to(e.dtype)
        slope = sigma * (1 + e_work * (1 - sigma))
    de = (dh.to(work) * u.to(work) * slope).to(e.dtype)
    return f * u, dh * f, de


def _launch(kernel: str, act: str, *tensors: torch.Tensor) -> None:
    global _TRITON
    if _TRITON is None:
        from actuator.adapters.trl.fastpath import _lora_triton

        _TRITON = _lora_triton
    n = tensors[0].numel()
    block = _TRITON.BLOCK
    run = getattr(_TRITON, kernel)[(-(-n // block),)]
    run(*tensors, n, GELU=act == "gelu_tanh", BLOCK=block)


def _kernel_runs(act: str, *tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return False
    first = tensors[0]
    return (
        (first.dtype, act) in _KERNEL_KINDS
        and first.is_cuda
        and first.numel() > 0
        and first.device.index == torch.cuda.current_device()
        and all(t.is_contiguous() for t in tensors)
    )


def _prepare_kernels(kinds: set[tuple[torch.dtype | None, str]]) -> str:
    """Build the kernels ``kinds`` need, and say what runs the activation products."""
    wanted = sorted((kind for kind in kinds if kind[0] in _HALF), key=str)
    if not wanted:
        return "torch operations: MLPs compute in neither bfloat16 nor float16"
    if not torch.cuda.is_available():
        return "torch operations: no CUDA device"
    if importlib.util.find_spec("triton") is None:
        return "torch operations: Triton is not installed"
    failures = []
    for dtype, act in wanted:
        try:
            tensors = [torch.ones(4096, device="cuda", dtype=dtype) for _ in range(3)]
            _launch("act_mul_forward", act, *tensors)
            _launch("act_mul_backward", act, *tensors)
            torch.cuda.synchronize()
        except (RuntimeError, OSError, TypeError, ValueError, KeyError, ImportError) as error:
            first_line = (str(error).splitlines() or [""])[0][:200]
            failures.append(f"{dtype} {act}: {type(error).__name__}: {first_line}")
        else:
            _KERNEL_KINDS.add((dtype, act))
    if failures:
        return "torch operations: Triton kernel failed (" + "; ".join(failures) + ")"
    return "one Triton kernel each way"
