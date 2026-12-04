"""The TRL training and measurement adapter package.

Imports stay lightweight at package load time so submodules such as
:mod:`actuator.adapters.trl.unsloth` or :mod:`actuator.adapters.trl._seams` can
be queried before PyTorch, Transformers, or Unsloth are imported.
"""

from __future__ import annotations

from typing import Any

from actuator.adapters.trl._seams import (
    PINNED_MINORS,
    SeamError,
    SeamReport,
    SeamVersionError,
    check_seams,
    installed_versions,
)

__all__ = [
    "PINNED_MINORS",
    "ActuatorDistillTrainer",
    "DistillationTier",
    "SeamError",
    "SeamReport",
    "SeamVersionError",
    "check_seams",
    "installed_versions",
    "masked_kl",
]


def __getattr__(name: str) -> Any:
    if name in ("ActuatorDistillTrainer", "DistillationTier", "masked_kl"):
        from actuator.adapters.trl import distill

        return getattr(distill, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
