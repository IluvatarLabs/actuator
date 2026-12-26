"""Execution launcher facade over canonical runtime process, vLLM, fit, and runner modules."""

import importlib
from typing import Any

_SOURCES = (
    "actuator.runtime._process",
    "actuator.runtime.vllm_server",
    "actuator.runtime.launch.fit",
    "actuator.runtime.launch.runner",
)
_SUBMODULES = {
    "process": "actuator.runtime._process",
    "vllm": "actuator.runtime.vllm_server",
    "fit": "actuator.runtime.launch.fit",
    "runner": "actuator.runtime.launch.runner",
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(_SUBMODULES[name])
    for mod_path in _SOURCES:
        mod = importlib.import_module(mod_path)
        if hasattr(mod, name):
            val = getattr(mod, name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
