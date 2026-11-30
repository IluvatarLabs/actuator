"""AHC v1 — the verb set as data, with latency classes and after-events.

fastai gave the vocabulary; Interactive Training 2
(``yuntian-group/interactive-training``, tag ``v2.0.2``) gave the transport. What
the AHC rejects is fastai's *mechanism*: an exception is control flow local to one
Python stack on one rank, it can fire between collectives, and it carries no
payload, no id and no audit identity — "who cancelled and why" is unrecoverable.
So every verb here is a serializable record, resolved once on the decision rank,
broadcast at the barrier, and executed by the host at the next legal boundary for
that verb.

Two declarations make the degradation honest rather than silent:

* ``default_latency`` — what the verb costs on a host with the right hook;
* ``requires_event`` / ``degraded_latency`` — what it costs without it. A
  guardrail asking for ``skip_step@sync-this-step`` cannot attach to a
  post-step-only host: preflight either degrades it explicitly or refuses.

Stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from actuator.contract.events import EventType

__all__ = [
    "VERB_SPECS",
    "LatencyClass",
    "Verb",
    "VerbKind",
    "VerbSpec",
    "latency_at_least",
    "verb",
    "verb_spec",
]


class VerbKind:
    SKIP_BATCH = "skip_batch"
    SKIP_STEP = "skip_step"
    PAUSE_SUBPROCESS = "pause_subprocess"
    HALT = "halt"
    ROLLBACK = "rollback"
    REQUEST_EVAL = "request_eval"
    SAVE_CHECKPOINT = "save_checkpoint"


class LatencyClass:
    SYNC_THIS_STEP = "sync-this-step"
    NEXT_STEP = "next-step"
    ASYNC = "async"


_LATENCY_ORDER = {
    LatencyClass.SYNC_THIS_STEP: 0,
    LatencyClass.NEXT_STEP: 1,
    LatencyClass.ASYNC: 2,
}


def latency_at_least(offered: str, required: str) -> bool:
    """Is ``offered`` as prompt as ``required``? Lower is prompter."""
    try:
        return _LATENCY_ORDER[offered] <= _LATENCY_ORDER[required]
    except KeyError:
        raise ValueError(
            f"unknown latency class in ({offered!r}, {required!r}); expected one of "
            f"{sorted(_LATENCY_ORDER)}"
        ) from None


@dataclass(frozen=True)
class VerbSpec:
    kind: str
    after_event: str
    default_latency: str
    params: tuple[str, ...] = ()
    plant_mutating: bool = False
    """True when applying this verb changes model/optimizer state. Such verbs
    force ``required_on_load`` semantics on their emitter and are the ones
    that must be replayed rather than broadcast on a per-rank host."""

    requires_event: str | None = None
    """The host event that buys ``default_latency``."""

    degraded_latency: str | None = None
    """What the verb costs without ``requires_event``."""

    description: str = ""


VERB_SPECS: dict[str, VerbSpec] = {
    VerbKind.SKIP_BATCH: VerbSpec(
        kind=VerbKind.SKIP_BATCH,
        after_event=EventType.AFTER_SKIP_BATCH,
        default_latency=LatencyClass.NEXT_STEP,
        description="discard the fetched batch; no fwd/bwd/step for it",
    ),
    VerbKind.SKIP_STEP: VerbSpec(
        kind=VerbKind.SKIP_STEP,
        after_event=EventType.AFTER_SKIP_STEP,
        default_latency=LatencyClass.SYNC_THIS_STEP,
        requires_event=EventType.PRE_STEP,
        degraded_latency=LatencyClass.NEXT_STEP,
        description="run fwd/bwd, do not apply optimizer.step",
    ),
    VerbKind.PAUSE_SUBPROCESS: VerbSpec(
        kind=VerbKind.PAUSE_SUBPROCESS,
        after_event=EventType.AFTER_PAUSE,
        default_latency=LatencyClass.NEXT_STEP,
        params=("watchdog_s",),
        description="quiesce at the next step boundary; host keeps draining control",
    ),
    VerbKind.HALT: VerbSpec(
        kind=VerbKind.HALT,
        after_event=EventType.AFTER_HALT,
        default_latency=LatencyClass.NEXT_STEP,
        params=("reason",),
        description="graceful stop: finish the current step, flush, end the run",
    ),
    VerbKind.ROLLBACK: VerbSpec(
        kind=VerbKind.ROLLBACK,
        after_event=EventType.AFTER_ROLLBACK,
        default_latency=LatencyClass.NEXT_STEP,
        params=("ckpt", "fork", "reason"),
        plant_mutating=True,
        description="host reloads plant state; kernel restores paired controller state",
    ),
    VerbKind.REQUEST_EVAL: VerbSpec(
        kind=VerbKind.REQUEST_EVAL,
        after_event=EventType.EVAL_REPORT,
        default_latency=LatencyClass.ASYNC,
        params=("probe",),
        description="host/eval worker runs the named probe; result returns as a push signal",
    ),
    VerbKind.SAVE_CHECKPOINT: VerbSpec(
        kind=VerbKind.SAVE_CHECKPOINT,
        after_event=EventType.CKPT_SAVED,
        default_latency=LatencyClass.ASYNC,
        params=("tag",),
        description="host saves; kernel bundles controller state",
    ),
}


def verb_spec(kind: str) -> VerbSpec:
    try:
        return VERB_SPECS[kind]
    except KeyError:
        raise ValueError(
            f"unknown verb {kind!r}; the AHC v1 verb set is {sorted(VERB_SPECS)}"
        ) from None


@dataclass(frozen=True)
class Verb:
    """One staged verb. Data at a barrier — never an exception."""

    kind: str
    controller: str
    requested_at_step: int
    params: tuple[tuple[str, Any], ...] = ()
    latency: str = LatencyClass.NEXT_STEP
    valid_until_step: int | None = None
    """The last step at which this verb may be applied. ``None`` means "applies at the
    next legal boundary, whenever that is" — correct where the boundary is the tick
    that decided, as it is for every host here; past it, the barrier records the verb
    ``expired`` instead of applying it."""

    @property
    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)

    @property
    def spec(self) -> VerbSpec:
        return verb_spec(self.kind)

    def expired(self, step: int) -> bool:
        return self.valid_until_step is not None and step > self.valid_until_step

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "controller": self.controller,
            "requested_at_step": self.requested_at_step,
            "params": dict(self.params),
            "latency": self.latency,
            "valid_until_step": self.valid_until_step,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Verb:
        return cls(
            kind=d["kind"],
            controller=d["controller"],
            requested_at_step=int(d["requested_at_step"]),
            params=tuple(sorted(dict(d.get("params", {})).items())),
            latency=d.get("latency", LatencyClass.NEXT_STEP),
            valid_until_step=d.get("valid_until_step"),
        )


def verb(
    kind: str,
    *,
    controller: str,
    step: int,
    latency: str | None = None,
    valid_until_step: int | None = None,
    **params: Any,
) -> Verb:
    """Build a verb, refusing an undeclared kind or an undeclared parameter."""
    spec = verb_spec(kind)
    unknown = sorted(set(params) - set(spec.params))
    if unknown:
        raise ValueError(
            f"verb {kind!r} has no parameter(s) {unknown}; declared parameters are "
            f"{list(spec.params)}"
        )
    return Verb(
        kind=kind,
        controller=controller,
        requested_at_step=int(step),
        params=tuple(sorted(params.items())),
        latency=latency or spec.default_latency,
        valid_until_step=valid_until_step,
    )
