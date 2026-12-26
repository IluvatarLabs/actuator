"""Cutting models down; ``actuator.compress(...)`` runs the CLI's compress on one."""

from __future__ import annotations

import sys
import types
from typing import Any


class _CallablePackage(types.ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from actuator import _compress_sdk

        return _compress_sdk(*args, **kwargs)


sys.modules[__name__].__class__ = _CallablePackage
