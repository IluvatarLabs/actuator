"""vLLM general plugin entrypoint registering verified Actuator ops via CustomOp.register_oot."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import os
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)
ACTUATOR_KERNEL_OOT_CALLS: int = 0
ACTUATOR_KERNEL_OOT_CALLS_BY_OP: dict[str, int] = {}
REGISTERED_OOT_OPS: dict[str, type] = {}


def _record_oot_call(op_name: str, inst: Any, cls: type) -> None:
    global ACTUATOR_KERNEL_OOT_CALLS
    ACTUATOR_KERNEL_OOT_CALLS += 1
    ACTUATOR_KERNEL_OOT_CALLS_BY_OP[op_name] = ACTUATOR_KERNEL_OOT_CALLS_BY_OP.get(op_name, 0) + 1
    cls.ACTUATOR_KERNEL_OOT_CALLS = getattr(cls, "ACTUATOR_KERNEL_OOT_CALLS", 0) + 1
    inst.actuator_oot_calls = getattr(inst, "actuator_oot_calls", 0) + 1


def _accepts_kw(fn: Any, kw: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kw in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _register_oot(
    custom_op: Any, registry_oot: dict[str, type], base_cls: type, op_name: str, runner: Any
) -> str:
    name = base_cls.__name__
    if name in registry_oot:
        REGISTERED_OOT_OPS[name] = registry_oot[name]
        return f"vllm.oot::{name}"

    def _dispatch(self: Any, *args: Any, **kwargs: Any) -> Any:
        out, ran = runner(self, *args, **kwargs)
        if ran:
            _record_oot_call(op_name, self, subcls)
        return out

    subcls = type(
        f"ActuatorOOT{name}",
        (base_cls,),
        {
            "ACTUATOR_KERNEL_OOT_CALLS": 0,
            "forward_cuda": _dispatch,
            "forward_oot": _dispatch,
            "forward_native": _dispatch,
        },
    )
    REGISTERED_OOT_OPS[name] = custom_op.register_oot(name=name)(subcls)
    return f"vllm.oot::{name}"


def _make_oot_runner(op_name: str, base_cls: type, fn: Any, has_eps: bool) -> Any:
    if op_name == "rmsnorm":

        def _rms(self: Any, x: Any, residual: Any = None) -> tuple[Any, bool]:
            if (
                getattr(self, "variance_size_override", None) is not None
                or not getattr(self, "has_weight", True)
                or not getattr(x, "is_cuda", False)
            ):
                return base_cls.forward_native(self, x, residual), False
            w = self.weight.data
            if residual is not None:
                xr = x + residual
                return (fn(xr, w, eps=self.variance_epsilon) if has_eps else fn(xr, w), xr), True
            return (fn(x, w, eps=self.variance_epsilon) if has_eps else fn(x, w)), True

        return _rms
    if op_name == "layernorm":

        def _ln(self: Any, x: Any) -> tuple[Any, bool]:
            if self.weight is None or self.bias is None or not getattr(x, "is_cuda", False):
                return base_cls.forward_native(self, x), False
            return (
                fn(x, self.weight.data, self.bias.data, eps=self.eps)
                if has_eps
                else fn(x, self.weight.data, self.bias.data)
            ), True

        return _ln
    if op_name == "silu_mul":

        def _sm(self: Any, x: Any) -> tuple[Any, bool]:
            if not getattr(x, "is_cuda", False):
                return base_cls.forward_native(x), False
            d = x.shape[-1] // 2
            return fn(x[..., :d], x[..., d:]), True

        return _sm

    def _gt(self: Any, x: Any) -> tuple[Any, bool]:
        if not getattr(x, "is_cuda", False):
            return base_cls.forward_native(self, x), False
        return fn(x), True

    return _gt


_OOT_OP_SPECS: tuple[tuple[str, str, str], ...] = (
    ("rmsnorm", "vllm.model_executor.layers.layernorm", "RMSNorm"),
    ("layernorm", "vllm.model_executor.layers.layernorm", "LayerNorm"),
    ("silu_mul", "vllm.model_executor.layers.activation", "SiluAndMul"),
    ("gelu_tanh", "vllm.model_executor.layers.activation", "GELUTanh"),
)


def _bind_vllm_oot_ops(callables: dict[str, Any]) -> list[str]:
    try:
        from vllm.model_executor.custom_op import CustomOp, op_registry_oot  # noqa: PLC0415
    except ImportError as exc:
        _LOG.warning("vLLM CustomOp unavailable; skipped OOT op registration: %s", exc)
        return []
    bound: list[str] = []
    for op_name, mod_name, cls_name in _OOT_OP_SPECS:
        if op_name not in callables:
            continue
        base_cls = getattr(importlib.import_module(mod_name), cls_name)
        op_fn = callables[op_name]
        bound.append(
            _register_oot(
                CustomOp,
                op_registry_oot,
                base_cls,
                op_name,
                _make_oot_runner(op_name, base_cls, op_fn, _accepts_kw(op_fn, "eps")),
            )
        )
    return bound


def register() -> list[str]:
    """Entrypoint discovered by vLLM's ``vllm.general_plugins`` loader."""
    env_dir = os.environ.get("ACTUATOR_KERNEL_KIT_DIR")
    kit_root = (
        Path(env_dir).expanduser().resolve()
        if env_dir
        else Path(__file__).resolve().parent.parent.parent
    )
    reg_path = kit_root / "kernels" / "registry.py"
    if not reg_path.is_file():
        raise RuntimeError(f"Actuator serving-kit registry not found at {reg_path}")
    spec = importlib.util.spec_from_file_location("actuator_kernel_kit_registry", reg_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Actuator serving-kit registry from {reg_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.register_custom_ops()) + _bind_vllm_oot_ops(mod.load_kernel_callables())
