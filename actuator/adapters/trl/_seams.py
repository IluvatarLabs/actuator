"""Runtime structural seam checks for the TRL / Transformers adapter.

The transformers load-time functions 4-bit MoE expert loading patches (:data:`LOAD_HOOKS`),
checked by signature before anything loads, and the ``(major, minor)`` reading of a version
string the training check reads TRL's version with. A run fails with :class:`SeamError` only
when a function it needs is missing or no longer takes the arguments it is called with.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "LOAD_HOOKS",
    "SeamError",
    "load_hooks",
]


class SeamError(ActuatorRefusal, RuntimeError):
    """A required TRL or Transformers symbol/method is missing or incompatible."""


def _minor_of(version: str) -> tuple[int, int] | None:
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


LOAD_HOOKS = (
    ("core_model_loading", "set_param_for_module", ("model", "target_name", "param_value")),
    (
        "modeling_utils",
        "caching_allocator_warmup",
        ("model", "expanded_device_map", "hf_quantizer"),
    ),
)
"""``(transformers module, function, its leading parameters)`` for 4-bit MoE expert loading."""


def load_hooks() -> tuple[Callable[..., Any], ...]:
    """Return the Transformers load-time functions in :data:`LOAD_HOOKS`, checked by signature."""
    import importlib

    found = []
    for module_name, name, leading in LOAD_HOOKS:
        try:
            module = importlib.import_module(f"transformers.{module_name}")
        except ImportError as exc:
            raise SeamError(
                f"transformers.{module_name} could not be imported for 4-bit MoE loading ({exc})."
            ) from exc
        function = getattr(module, name, None)
        try:
            parameters = tuple(inspect.signature(function).parameters)[: len(leading)]
        except (TypeError, ValueError):
            parameters = ()
        if parameters != leading:
            raise SeamError(
                f"transformers.{module_name}.{name} is missing or no longer takes {leading}, "
                f"which 4-bit MoE expert loading requires. Nothing was loaded."
            )
        found.append(function)
    return tuple(found)
