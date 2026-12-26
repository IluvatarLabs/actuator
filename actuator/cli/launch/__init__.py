"""Compatibility facade for :mod:`actuator.runtime.launch`."""

from typing import Any

from actuator.runtime import launch as _launch


def __getattr__(name: str) -> Any:
    return getattr(_launch, name)
