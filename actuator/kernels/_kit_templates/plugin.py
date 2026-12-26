"""vLLM plugin that runs this kit's verified kernels in place of vLLM's own layers."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)
_REFERENCE_EPS = {"rmsnorm": 1e-6, "layernorm": 1e-5}
_LAYERS = {
    "rmsnorm": ("layernorm", "RMSNorm"),
    "layernorm": ("layernorm", "LayerNorm"),
    "silu_mul": ("activation", "SiluAndMul"),
    "gelu_tanh": ("activation", "GELUTanh"),
}
ACTUATOR_KERNEL_OOT_CALLS_BY_OP: Counter[str] = Counter()


def _run(op: str, kernel: Any, takes_eps: bool, layer: Any, x: Any, residual: Any = None) -> Any:
    """The kernel's answer to one layer call, or None where vLLM's own code has to give it."""
    if not getattr(x, "is_cuda", False):
        return None
    if op == "silu_mul":
        return kernel(*x.chunk(2, dim=-1))
    if op == "gelu_tanh":
        return kernel(x)
    if op == "layernorm":
        weights = [layer.weight, layer.bias]
        eps = layer.eps
        # A layer kept in a wider type is computed in that type.
        special = any(w is None or w.dtype != x.dtype for w in weights)
    else:
        weights = [layer.weight]
        eps = layer.variance_epsilon
        resized = getattr(layer, "variance_size_override", None) is not None
        special = resized or not getattr(layer, "has_weight", True)
    if special or not (takes_eps or eps == _REFERENCE_EPS[op]):
        return None
    summed = x if residual is None else x + residual
    normed = kernel(summed, *(w.data for w in weights), **({"eps": eps} if takes_eps else {}))
    return normed if residual is None else (normed, summed)


def _with_kernel(base: type, op: str, kernel: Any) -> type:
    accepted = inspect.signature(kernel).parameters.values()
    takes_eps = any(p.name == "eps" or p.kind is p.VAR_KEYWORD for p in accepted)

    class Verified(base):
        def forward_native(self, *args: Any) -> Any:
            out = _run(op, kernel, takes_eps, self, *args)
            if out is None:
                return super().forward_native(*args)
            ACTUATOR_KERNEL_OOT_CALLS_BY_OP[op] += 1
            return out

        forward_cuda = forward_oot = forward_native

    Verified.__name__ = f"ActuatorOOT{base.__name__}"
    return Verified


def _bind_layers(kernels: dict[str, Any]) -> list[str]:
    try:
        from vllm.model_executor.custom_op import CustomOp, op_registry_oot
    except ImportError as exc:
        _LOG.warning("vLLM CustomOp unavailable; skipped OOT op registration: %s", exc)
        return []
    bound = []
    for op, (module, name) in _LAYERS.items():
        if op not in kernels:
            continue
        layer = getattr(importlib.import_module(f"vllm.model_executor.layers.{module}"), name)
        if not issubclass(layer, CustomOp):  # LayerNorm before vLLM 0.32
            _LOG.warning("this vLLM can't replace its %s; the kit's %s is not used", name, op)
            continue
        if name not in op_registry_oot:
            CustomOp.register_oot(name=name)(_with_kernel(layer, op, kernels[op]))
        bound.append(f"vllm.oot::{name}")
    return bound


def register() -> list[str]:
    """Entrypoint discovered by vLLM's ``vllm.general_plugins`` loader."""
    named = os.environ.get("ACTUATOR_KERNEL_KIT_DIR")
    kit = Path(named).expanduser().resolve() if named else Path(__file__).resolve().parents[2]
    path = kit / "kernels" / "registry.py"
    if not path.is_file():
        raise RuntimeError(f"Could not load Actuator serving-kit registry from {path}")
    spec = importlib.util.spec_from_file_location("actuator_kernel_kit_registry", path)
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    return registry.register_custom_ops() + _bind_layers(registry.load_kernel_callables())
