"""Registers this kit's verified kernels as PyTorch operators, ``torch.ops.actuator_kit.*``."""

import importlib.util
from pathlib import Path

SCHEMAS = {}
_KIT = Path(__file__).resolve().parent.parent
_REGISTERED = set()


def _load(folder, op):
    path = _KIT / folder / f"{op}.py"
    spec = importlib.util.spec_from_file_location(f"actuator_kit_{folder}_{op}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_kernel


def load_kernel_callables():
    return {op: _load("kernels", op) for op in sorted(SCHEMAS)}


def _shapes_like(op):
    """A stand-in ``torch.compile`` can trace: the plain PyTorch reference where the kit has one."""
    if (_KIT / "references" / f"{op}.py").is_file():
        return _load("references", op)
    outputs = SCHEMAS[op].partition("->")[2].count("Tensor")

    def first_input(x, *_):
        return x.new_empty(x.shape) if outputs == 1 else (x.new_empty(x.shape),) * outputs

    return first_input


def register_custom_ops():
    import torch

    names = []
    for op, kernel in load_kernel_callables().items():
        name = f"actuator_kit::{op}"
        if name not in _REGISTERED:
            torch.library.custom_op(name, kernel, mutates_args=(), schema=SCHEMAS[op])
            torch.library.register_fake(name, _shapes_like(op))
            _REGISTERED.add(name)
        names.append(name)
    return names
