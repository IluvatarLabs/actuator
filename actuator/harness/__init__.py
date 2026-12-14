"""Apache-2.0 harness adapters, hygiene, qualification, refinement, and co-optimization package.

Exports lightweight pure-Python contracts at import time; heavy backends
(``openenv``, ``harbor``, ``atif_scan``, ``gepa``, ``skillopt``) load lazily
inside their owning modules.
"""

from __future__ import annotations

from .contracts import (
    DEFAULT_EDITABLE_ALLOWLIST,
    HarnessPatchArtifact,
    HarnessRolloutProtocol,
    HarnessSurface,
    HarnessTarget,
    HarnessVerdictReport,
    HygieneReport,
    HygieneTaskStatus,
    MDEEstimate,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
    RolloutTurn,
    SemanticFloorResult,
    StageRunnerProtocol,
)

__all__ = [
    "DEFAULT_EDITABLE_ALLOWLIST",
    "HarnessPatchArtifact",
    "HarnessRolloutProtocol",
    "HarnessSurface",
    "HarnessTarget",
    "HarnessVerdictReport",
    "HygieneReport",
    "HygieneTaskStatus",
    "MDEEstimate",
    "QualifiedTaskSplit",
    "RolloutRequest",
    "RolloutResult",
    "RolloutTurn",
    "SemanticFloorResult",
    "StageRunnerProtocol",
]
