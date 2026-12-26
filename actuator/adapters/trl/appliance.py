"""The appliance's TRL backend facade: trainer assembly, preflight checks, and single-process runs."""

from __future__ import annotations

import importlib
from typing import Any

_SUBS = (
    "_appliance_checks",
    "_appliance_data",
    "_appliance_load",
    "_appliance_runtime",
    "_appliance_train",
    "_appliance_run",
)


def __getattr__(name: str) -> Any:
    # Python asks for ``__path__`` on every ``from`` import, which would load all six and PyTorch.
    for sub in () if name.startswith("__") else _SUBS:
        mod = importlib.import_module(f"actuator.adapters.trl.{sub}")
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
