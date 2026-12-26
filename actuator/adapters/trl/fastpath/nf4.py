"""NF4 base weights decoded by one kernel launch, into a buffer every layer reuses."""

from __future__ import annotations

import sys
import types
from collections import Counter
from typing import Any

import torch

from actuator.adapters.trl.fastpath import checkpoint

_SWITCHED = "actuator_nf4_switched"
_SLOT_ATTR = "_actuator_nf4_slot"
_BUFFERS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_STREAMS: dict[torch.device, Any] = {}
_TRITON: Any = None
_REFUSAL: list[str] = []
"""Why the kernel was found not to work in this process, once it was."""
_COUNTS = {
    f"{mode}_{outcome}": 0
    for mode in ("eager", "traced")
    for outcome in ("kernel", "bitsandbytes", "bitsandbytes_forward")
}


def counts() -> dict[str, int]:
    return dict(_COUNTS)


@torch.compiler.assume_constant_result
def _count_call(traced: bool, outcome: str) -> None:
    _COUNTS[f"{'traced' if traced else 'eager'}_{outcome}"] += 1


# --- Decoding ---


def dequantize(module: Any) -> torch.Tensor:
    """``module``'s weight, bit for bit as bitsandbytes decodes it.

    The next call overwrites it, so use it at once.
    """
    traced = torch.compiler.is_compiling()
    if getattr(module, _SWITCHED, False):
        if traced:
            _count_call(True, "kernel")
            tensors, *facts = _arguments(module)
            state = module.weight.quant_state
            return torch.ops.actuator.decode_nf4(*tensors, list(state.shape), state.dtype, *facts)
        slot = getattr(module, _SLOT_ATTR, None)
        if (
            slot is not None
            and torch.cuda.current_stream() == slot[1]
            and not torch.cuda.is_current_stream_capturing()
        ):
            _count_call(False, "kernel")
            return _decode(module, slot[0])
    _count_call(traced, "bitsandbytes")
    import bitsandbytes.functional
    from bitsandbytes.nn.modules import fix_4bit_weight_quant_state_from_module

    fix_4bit_weight_quant_state_from_module(module)
    return bitsandbytes.functional.dequantize_4bit(module.weight, module.weight.quant_state)


def _arguments(module: Any) -> tuple[tuple[torch.Tensor, ...], int, int]:
    weight = module.weight
    state = weight.quant_state
    if state.nested:
        inner = state.state2
        scales = (state.absmax, inner.absmax, inner.code, state.offset)
        blocksize2 = inner.blocksize
    else:
        scales = (state.absmax,) * 4
        blocksize2 = 0
    return (weight.data, *scales, state.code), state.blocksize, blocksize2


def _decode(module: Any, buffer: torch.Tensor) -> torch.Tensor:
    global _TRITON
    if _TRITON is None:
        from actuator.adapters.trl.fastpath import _nf4_triton

        _TRITON = _nf4_triton
    tensors, *facts = _arguments(module)
    shape = module.weight.quant_state.shape
    out = buffer[: shape.numel()].view(shape)
    _TRITON.launch(_TRITON.decode_nf4, tensors, out, *facts, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(buffer)
    return out


# --- Installing ---


def install(model: Any) -> dict[str, Any]:
    """Decode every NF4 layer of ``model`` with the kernel, once it is proven on each of them."""
    found, skipped = _candidates(model)
    if not skipped and not found:
        why = "The model has no 4-bit layers."
    elif not found:
        why = "No 4-bit layer holds CUDA uint8 NF4 codes; bitsandbytes decodes them."
    else:
        why = _REFUSAL[0] if _REFUSAL else _problem(found)
    if why is None:
        for module in found.values():
            weight = module.weight
            device = weight.device
            stream = _STREAMS.setdefault(device, torch.cuda.default_stream(device))
            setattr(module, _SWITCHED, True)
            setattr(module, _SLOT_ATTR, (_BUFFERS[(device, weight.quant_state.dtype)], stream))
            module.forward = types.MethodType(_forward, module)
    modules = len(found) if why is None else 0
    return {"active": modules > 0, "modules": modules, "why_not": why, "skipped": dict(skipped)}


def _candidates(model: Any) -> tuple[dict[str, Any], Counter[str]]:
    found: dict[str, Any] = {}
    skipped: Counter[str] = Counter()
    bitsandbytes = sys.modules.get("bitsandbytes")
    if bitsandbytes is None:
        return found, skipped
    for name, module in model.named_modules():
        if not isinstance(module, bitsandbytes.nn.Linear4bit):
            continue
        weight = module.weight
        state = getattr(weight, "quant_state", None)
        if state is None:
            skipped["no quantization state"] += 1
        elif state.quant_type != "nf4":
            skipped[f"{state.quant_type} codes, which the kernel does not decode"] += 1
        elif weight.device.type != "cuda":
            skipped["not on a CUDA device"] += 1
        elif weight.dtype != torch.uint8:
            skipped[f"codes stored as {weight.dtype}, not as bytes"] += 1
        else:
            found[name] = module
    return found, skipped


def _problem(found: dict[str, Any]) -> str | None:
    """Why the kernel cannot replace bitsandbytes on these layers; leaves their buffers ready."""
    why = None
    try:
        import bitsandbytes.functional

        for module in found.values():
            state = module.weight.quant_state
            key = (module.weight.device, state.dtype)
            size = state.shape.numel()
            if key not in _BUFFERS or len(_BUFFERS[key]) < size:
                _BUFFERS[key] = torch.empty(size, dtype=state.dtype, device=key[0])
        for name, module in found.items():
            weight = module.weight
            state = weight.quant_state
            with torch.cuda.device(weight.device):
                ours = _decode(module, _BUFFERS[(weight.device, state.dtype)])
            theirs = bitsandbytes.functional.dequantize_4bit(weight.data, state)
            if not torch.equal(ours.view(torch.uint8), theirs.view(torch.uint8)):
                why = f"NF4 decode kernel differed from bitsandbytes on {name}."
                break
    except Exception as error:  # whatever stops the kernel here, bitsandbytes still decodes
        lines = str(error).strip().splitlines()
        detail = f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__
        why = f"NF4 decode kernel cannot run here ({detail})."
    if why is not None:
        _BUFFERS.clear()
        _REFUSAL.append(why)
    return why


# --- The replaced forward ---


def _forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    compute = x.dtype if self.compute_dtype is None else self.compute_dtype
    grads = torch.is_grad_enabled()
    replayed = not grads and checkpoint.forwarding()
    if not self.compute_type_is_set or not (replayed or (grads and x.requires_grad)):
        _count_call(torch.compiler.is_compiling(), "bitsandbytes_forward")
        return type(self).forward(self, x)
    bias = None if self.bias is None else self.bias.to(compute)
    if replayed:
        weight = dequantize(self).to(compute)
        return torch.nn.functional.linear(x.to(compute), weight, bias).to(x.dtype)
    return _Linear4bitFunction.apply(x.to(compute), bias, self).to(x.dtype)


class _Linear4bitFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Any, bias: Any, module: Any) -> Any:
        ctx.module = module
        return torch.nn.functional.linear(x, dequantize(module).to(x.dtype), bias)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> Any:
        grad_x = grad @ dequantize(ctx.module).to(grad.dtype) if ctx.needs_input_grad[0] else None
        grad_bias = grad.reshape(-1, grad.shape[-1]).sum(0) if ctx.needs_input_grad[1] else None
        return grad_x, grad_bias, None
