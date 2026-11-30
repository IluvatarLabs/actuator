"""The four shipped packs.

These are executable Pack values, not names in a listing.  Their sensors adapt host
context keys, their laws implement the declared state transition, their knobs
enforce a bounded apply boundary, and each default recipe references only values
inside its own bundle.
"""

from __future__ import annotations

from actuator.packs.laws import IFCPILaw, NUPILaw, RebalanceLaw, StookePIDLaw, ThresholdLaw
from actuator.packs.runtime import (
    BoundedKnob,
    ContextSensor,
    LoopSpec,
    Pack,
    VectorKnob,
)

__all__ = ["BUILTIN_PACKS"]


_SPIKE_GUARD = Pack(
    name="spike-guard",
    version="1.0",
    sensors={
        "grad_norm_zstats": ContextSensor(
            "grad_norm_zstats", source="stability/grad_zscore"
        )
    },
    laws={
        "threshold": ThresholdLaw(
            output="grad_clip",
            threshold=3.0,
            hysteresis=0.5,
            k=2,
            n=3,
            active_value=1.0,
            verb_patience={"skip_step": 2, "halt": 5},
        )
    },
    knobs={
        "grad_clip": BoundedKnob("grad_clip", minimum=0.0, maximum=100.0, max_delta=1.0),
    },
    recipe=LoopSpec(
        sensor="grad_norm_zstats",
        law="threshold",
        knobs=("grad_clip",),
        cadence="1step",
        mode="guard",
        verbs=("skip_step", "halt"),
    ),
    gains={"threshold": 3.0, "hysteresis": 0.5},
)

_CONSTRAINED_OPT = Pack(
    name="constrained-opt",
    # Its ifc_pi law is the velocity-form PI. A checkpoint records this version, and one
    # written under another version is refused on resume, not adopted.
    version="2.0",
    sensors={"violation": ContextSensor("violation", source="constraint/strict_violation")},
    laws={
        "ifc_pi": IFCPILaw(
            output="loss_weight",
            proportional_gain=2.0,
            integral_gain=0.5,
            output_min=0.0,
            output_max=100.0,
            max_delta=1.0,
        ),
        "nupi": NUPILaw(output="loss_weight"),
    },
    knobs={
        "loss_weight": BoundedKnob(
            "loss_weight", minimum=0.0, maximum=100.0, max_delta=1.0
        )
    },
    recipe=LoopSpec(
        sensor="violation",
        law="ifc_pi",
        alternate_laws=("nupi",),
        knobs=("loss_weight",),
        cadence="1step",
        requires_plant_id=True,
    ),
    gains={"proportional_gain": 2.0, "integral_gain": 0.5},
)

_SAFE_RL = Pack(
    name="safe-rl",
    # Its ifc_pi law is the velocity-form PI. A checkpoint records this version, and one
    # written under another version is refused on resume, not adopted.
    version="2.0",
    sensors={"episode_cost": ContextSensor("episode_cost", source="rl/episode_cost")},
    laws={
        "ifc_pi": IFCPILaw(
            output="loss_weight",
            proportional_gain=0.1,
            integral_gain=0.01,
            output_min=0.0,
            output_max=100.0,
            max_delta=1.0,
        ),
        "stooke_pid": StookePIDLaw(output="loss_weight"),
    },
    knobs={
        "loss_weight": BoundedKnob(
            "loss_weight", minimum=0.0, maximum=100.0, max_delta=1.0
        )
    },
    recipe=LoopSpec(
        sensor="episode_cost",
        law="ifc_pi",
        alternate_laws=("stooke_pid",),
        knobs=("loss_weight",),
        cadence="1step",
        requires_plant_id=True,
    ),
    gains={
        "proportional_gain": 0.1,
        "integral_gain": 0.01,
        "derivative_gain": 0.01,
    },
)

_MULTI_LOSS_BALANCE = Pack(
    name="multi-loss-balance",
    version="1.0",
    sensors={
        "task_losses": ContextSensor("task_losses", source="train/task_losses")
    },
    laws={"rebalance": RebalanceLaw(output="task_weights")},
    knobs={"task_weights": VectorKnob("task_weights", minimum=0.0, maximum=10.0)},
    recipe=LoopSpec(
        sensor="task_losses",
        law="rebalance",
        knobs=("task_weights",),
        cadence="1step",
        verification_value=(4.0, 4.0),
    ),
    gains={"temperature": 2.0},
)

BUILTIN_PACKS: dict[str, Pack] = {
    pack.name: pack
    for pack in (_SPIKE_GUARD, _CONSTRAINED_OPT, _SAFE_RL, _MULTI_LOSS_BALANCE)
}
