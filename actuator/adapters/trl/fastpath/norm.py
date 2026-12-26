"""RMSNorm in one kernel launch each way, with no weight gradient for a frozen weight."""

from __future__ import annotations

import importlib.util
import types
from collections import Counter
from typing import Any, NamedTuple

import torch

from actuator.adapters.trl.fastpath._patch import inactive
from actuator.adapters.trl.fastpath.families import PRE_NORM, family

__all__ = ["FusedRMSNorm", "install", "unavailable"]

_OVERWRITABLE = frozenset(
    {"norm", "input_layernorm", "post_attention_layernorm", "q_norm", "k_norm"}
)
"""Norms of a pre-norm family whose output gradient nothing reads after the norm has."""
_TRITON: Any = None


def _norm_triton() -> Any:
    global _TRITON
    if _TRITON is None:
        from actuator.adapters.trl.fastpath import _norm_triton as mod

        _TRITON = mod
    return _TRITON


class Launch(NamedTuple):
    eps: float
    width: int
    block: int
    warps: int
    programs: int
    offset: float
    """Added to the weight, for families that store it less one."""
    first: bool
    """Whether the normalized input is rounded to its own dtype before the weight scales it."""
    in_place: bool


def unavailable() -> str | None:
    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if importlib.util.find_spec("triton") is None:
        return "Triton is not installed here"
    return None


def install(model: Any) -> dict[str, Any]:
    """Replace the forward of every RMSNorm of ``model`` whose arithmetic the kernels have."""
    key = family(model.config) if hasattr(model, "config") else None
    launches, skipped = _launches(model, key in PRE_NORM)
    if skipped and not launches:
        reason, count = skipped.most_common(1)[0]
        why = (
            f"no norm of the model can take the kernel (most often: {reason}; {count} of "
            f"{skipped.total()})"
        )
    elif not launches:
        why = f"the model holds no eligible RMSNorm layers (family {key!r})"
    else:
        why = _problem(launches)
    if why is not None:
        return inactive(why, skipped=dict(skipped))
    for module, launch in launches.items():
        module._fused_norm_launch = launch
        module.forward = types.MethodType(_forward, module)
    return {"active": True, "modules": len(launches), "why_not": None, "skipped": dict(skipped)}


def _launches(model: Any, pre_norm: bool) -> tuple[dict[Any, Launch], Counter[str]]:
    device = torch.device("cuda", torch.cuda.current_device())
    programs = torch.cuda.get_device_properties(device).multi_processor_count
    probed: dict[Any, tuple[float, bool] | None] = {}
    launches = {}
    skipped: Counter[str] = Counter()
    for name, module in model.named_modules():
        if "norm" not in type(module).__name__.lower():
            continue
        weight = getattr(module, "weight", None)
        if weight is None or getattr(module, "with_scale", True) is False:
            skipped["it has no weight to scale by"] += 1
        elif "forward" in vars(module):
            skipped["its forward is already replaced"] += 1
        elif weight.device != device:
            skipped["its weight is not on the CUDA device this process trains on"] += 1
        else:
            eps = getattr(module, "variance_epsilon", None) or getattr(module, "eps", None)
            kind = (type(module), weight.dtype, weight.shape, eps)
            if kind not in probed:
                probed[kind] = _arithmetic(module, eps)
            if probed[kind] is None:
                skipped["its arithmetic is not an RMSNorm's over the full width"] += 1
                continue
            offset, first = probed[kind]
            width = len(weight)
            block = 1 << (width - 1).bit_length()
            warps = min(max(block // 256, 1), 8)
            in_place = pre_norm and first and name.rpartition(".")[2] in _OVERWRITABLE
            launches[module] = Launch(
                float(eps), width, block, warps, programs, offset, first, in_place
            )
    return launches, skipped


@torch.no_grad()
def _arithmetic(module: Any, eps: Any) -> tuple[float, bool] | None:
    """``(offset, first)`` of the kernel that computes what ``module`` does, found by trying it."""
    weight = module.weight
    if weight.dim() != 1 or getattr(module, "bias", None) is not None or not eps:
        return None
    half = weight.dtype in (torch.bfloat16, torch.float16)
    generator = torch.Generator(weight.device).manual_seed(0)
    x = torch.randn((2, len(weight)), device=weight.device, generator=generator)
    x[1] *= eps**0.5  # as small as eps, so that a norm using another one shows
    x = x.to(weight.dtype if half else torch.bfloat16)
    try:
        got = type(module).forward(module, x)
    except (RuntimeError, TypeError, ValueError):
        return None
    wide = x.float()
    normed = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
    w = weight.float()
    ways = {
        (0.0, True): weight * normed.to(x.dtype),
        (0.0, False): (normed * w).to(x.dtype),
        (1.0, False): (normed * (1.0 + w)).to(x.dtype),
    }
    errors = {
        way: float((got.float() - want.float()).abs().max() / want.abs().max())
        for way, want in ways.items()
        if isinstance(got, torch.Tensor) and (got.shape, got.dtype) == (want.shape, want.dtype)
    }
    best = min(errors, key=errors.get, default=None)
    return best if best is not None and errors[best] <= 1e-2 else None


def _problem(launches: dict[Any, Launch]) -> str | None:
    tried = set()
    try:
        for module, launch in launches.items():
            weight = module.weight
            kind = (weight.dtype, weight.requires_grad, launch)
            if kind in tried:
                continue
            tried.add(kind)
            with torch.enable_grad():
                x = weight.new_ones((2, launch.width)).requires_grad_(True)
                w = weight.detach().clone().requires_grad_(weight.requires_grad)
                y = FusedRMSNorm.apply(x, w, launch)
                y.backward(torch.ones_like(y))
            torch.cuda.synchronize(weight.device)
    except Exception as error:  # the norms still run without the kernels
        lines = str(error).strip().splitlines()
        detail = f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__
        return f"the norm kernels cannot run here ({detail}); the norms are left as they are"
    return None


def _forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.training and not torch.compiler.is_compiling():
        return FusedRMSNorm.apply(hidden_states, self.weight, self._fused_norm_launch)
    return type(self).forward(self, hidden_states)


class FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, launch: Launch) -> torch.Tensor:
        eps, width, block, warps, _, offset, first, _ = launch
        x = x.contiguous()
        dtype = torch.promote_types(weight.dtype, x.dtype) if first else x.dtype
        y = torch.empty_like(x, dtype=dtype)
        _norm_triton().rms_norm_forward[(x.numel() // width,)](
            x, weight, y, eps, width, block, offset, first, num_warps=warps
        )
        ctx.save_for_backward(x, weight)
        ctx.launch = launch
        return y

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, Any, None]:
        x, weight = ctx.saved_tensors
        eps, width, block, warps, programs, offset, first, in_place = ctx.launch
        trains = ctx.needs_input_grad[1]
        grad = grad.contiguous()
        dx = grad if in_place and grad.dtype == x.dtype else torch.empty_like(x)
        rows = x.numel() // width
        programs = min(rows, programs) if trains else rows
        # Each program sums its own rows' share of the weight gradient.
        shares = x
        if trains:
            shares = torch.empty((programs, width), dtype=torch.float32, device=x.device)
        _norm_triton().rms_norm_backward[(programs,)](
            grad,
            x,
            weight,
            dx,
            shares,
            rows,
            eps,
            (width, block),
            (offset, first),
            trains,
            num_warps=warps,
        )
        return dx, shares.sum(0).to(weight.dtype) if trains else None, None
