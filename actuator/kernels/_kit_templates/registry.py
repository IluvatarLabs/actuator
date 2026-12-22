"""PyTorch custom-op registration for verified Actuator serving-kit kernels.

Registers each verified kernel under the ``actuator_kit`` namespace via
``torch.library.custom_op`` and ``torch.library.register_fake`` using real
runtime ``torch.Tensor`` annotations and explicit per-op PyTorch schemas.
NOTE: Intentionally omits ``from __future__ import annotations`` because
``torch.library.custom_op`` requires real runtime Tensor type objects.
"""

import importlib.util
import inspect
from pathlib import Path
from typing import Tuple

OP_MODULES = {}
OP_SIGNATURES = {}
_REGISTERED = set()


def _load_kernel_module(filename):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(f"actuator_kit_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load kernel module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_kernel_callables():
    """Load each verified kernel's ``run_kernel`` callable (zero torch import)."""
    callables = {}
    for op_name, filename in sorted(OP_MODULES.items()):
        mod = _load_kernel_module(filename)
        fn = getattr(mod, "run_kernel", None)
        if not callable(fn):
            raise RuntimeError(f"Kernel {filename} does not define callable run_kernel")
        callables[op_name] = fn
    return callables


def _make_fake_output(torch_mod, fake_kind, num_outputs, args):
    first = args[0]
    if fake_kind == "dequantize_g64":
        return torch_mod.empty(args[0].shape, dtype=args[1].dtype, device=args[0].device)
    if fake_kind == "quantize_g64":
        w = args[0]
        return (
            torch_mod.empty(w.shape, dtype=torch_mod.int8, device=w.device),
            torch_mod.empty((w.shape[0], w.shape[1] // 64), dtype=w.dtype, device=w.device),
        )
    if fake_kind == "topk8":
        out_shape = (*first.shape[:-1], 8)
        return (
            torch_mod.empty(out_shape, dtype=first.dtype, device=first.device),
            torch_mod.empty(out_shape, dtype=torch_mod.int64, device=first.device),
        )
    if fake_kind == "gemv":
        return torch_mod.empty(
            (*first.shape[:-1], args[1].shape[0]), dtype=first.dtype, device=first.device
        )
    if fake_kind == "gemm":
        return torch_mod.empty(
            (*first.shape[:-1], args[1].shape[-1]), dtype=first.dtype, device=first.device
        )
    if fake_kind == "vec_dot":
        return torch_mod.empty(first.shape[:-1], dtype=first.dtype, device=first.device)
    if num_outputs > 1:
        return tuple(torch_mod.empty_like(first) for _ in range(num_outputs))
    return torch_mod.empty_like(first)


def _build_typed_wrappers(torch_mod, kernel_fn, sig_spec):
    inputs = list(sig_spec.get("inputs") or ["x"])
    num_outputs = int(sig_spec.get("num_outputs") or 1)
    fake_kind = str(sig_spec.get("fake_kind") or "like_first")
    tensor_cls = torch_mod.Tensor
    ret_type = (
        tensor_cls if num_outputs == 1 else Tuple[tuple(tensor_cls for _ in range(num_outputs))]
    )
    params_sig = ", ".join(f"{p}: _TENSOR" for p in inputs)
    call_args = ", ".join(inputs)
    src = (
        f"def _op({params_sig}) -> _RET:\n"
        f"    return _kernel_fn({call_args})\n\n"
        f"def _op_fake({params_sig}) -> _RET:\n"
        f"    return _make_fake_output(_torch_mod, _fake_kind, _num_outputs, ({call_args},))\n"
    )
    ns = {
        "_TENSOR": tensor_cls,
        "_RET": ret_type,
        "_kernel_fn": kernel_fn,
        "_torch_mod": torch_mod,
        "_make_fake_output": _make_fake_output,
        "_fake_kind": fake_kind,
        "_num_outputs": num_outputs,
    }
    exec(compile(src, "<actuator_kit_op_wrapper>", "exec"), ns, ns)
    return ns["_op"], ns["_op_fake"]


def _register_single_op(torch_mod, qualname, kernel_fn, sig_spec):
    _op, _op_fake = _build_typed_wrappers(torch_mod, kernel_fn, sig_spec)
    schema_str = str(sig_spec.get("schema") or "")
    custom_op_fn = torch_mod.library.custom_op
    try:
        params = inspect.signature(custom_op_fn).parameters
    except (TypeError, ValueError):
        params = {}
    has_schema = "schema" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if schema_str and has_schema:
        custom_op_fn(qualname, mutates_args=(), schema=schema_str)(_op)
    else:
        custom_op_fn(qualname, mutates_args=())(_op)
    torch_mod.library.register_fake(qualname)(_op_fake)


def register_custom_ops():
    """Register all verified kernels via ``torch.library.custom_op`` (lazy torch)."""
    import torch  # noqa: PLC0415

    registered = []
    for op_name, kernel_fn in sorted(load_kernel_callables().items()):
        qualname = f"actuator_kit::{op_name}"
        if qualname not in _REGISTERED:
            sig_spec = OP_SIGNATURES.get(
                op_name,
                {
                    "inputs": ["x"],
                    "num_outputs": 1,
                    "schema": "(Tensor x) -> Tensor",
                    "fake_kind": "like_first",
                },
            )
            _register_single_op(torch, qualname, kernel_fn, sig_spec)
            _REGISTERED.add(qualname)
        registered.append(qualname)
    return registered
