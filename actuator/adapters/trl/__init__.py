"""The TRL host adapter.

Two tiers:

* **zero-code-change** — :class:`~actuator.adapters.trl.callback.ActuatorCallback`
  on a stock trainer: coefficient actuation, sensing, guardrails, HALT, and
  checkpointed controller state.
* **anchor** — thin ``compute_loss`` subclasses in
  :mod:`actuator.adapters.trl.trainers` that fold ``lambda * L_anchor`` into the
  returned loss, so the extra term costs one *forward*, not a second *backward*.

The seam probe runs at import: TRL's stable-trainer seams were rewritten once
already, and an adapter that discovers that at step 3,000 of a real run is worse
than one that refuses to load.
"""

from actuator.adapters.trl._seams import (
    PINNED_MINORS,
    SeamError,
    SeamReport,
    SeamVersionError,
    check_seams,
    installed_versions,
)
from actuator.adapters.trl.attach import AttachedRun, attach, format_receipt
from actuator.adapters.trl.callback import ActuatorCallback, register_run, unregister_run
from actuator.adapters.trl.distill import (
    ActuatorDistillTrainer,
    DistillationTier,
    distill_kl_signal,
)
from actuator.adapters.trl.host import GradClip, TRLHost, TRLRunResult
from actuator.adapters.trl.trainers import (
    ActuatorDPOTrainer,
    ActuatorSFTTrainer,
    AnchorProbes,
    AnchorState,
    anchor_drift_signal,
)

SEAMS = check_seams()

__all__ = [
    "PINNED_MINORS",
    "SEAMS",
    "ActuatorCallback",
    "ActuatorDPOTrainer",
    "ActuatorDistillTrainer",
    "ActuatorSFTTrainer",
    "AnchorProbes",
    "AnchorState",
    "AttachedRun",
    "DistillationTier",
    "GradClip",
    "SeamError",
    "SeamReport",
    "SeamVersionError",
    "TRLHost",
    "TRLRunResult",
    "anchor_drift_signal",
    "attach",
    "check_seams",
    "distill_kl_signal",
    "format_receipt",
    "installed_versions",
    "register_run",
    "unregister_run",
]
