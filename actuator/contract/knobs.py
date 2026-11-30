"""AHC v1 — KnobSpec: the declared write surface, with phase-scoped authority.

Four things Interactive Training 2's ``Knob`` (``yuntian-group/interactive-training``,
tag ``v2.0.2``, ``knobs.py:10-58``) lacks and control engineering requires: a slew
limit, a deadband, declared authority, and *staging* — Interactive Training 2
applies ``set_knob`` immediately at dispatch on rank 0 while every other action is
staged (``session.py:607-614`` vs ``:616-654``); here every write is staged and
applied at one barrier, which deletes that asymmetry.

**Phase-scoped ownership.** Single-writer-per-knob is the right rule, and it has
a cost: an ``ExciterStage`` that drives a knob in ``warm`` so the plant can be
identified, and a ``PINode`` that steers the same knob from ``ramp`` on (the run
:mod:`actuator.contract.simdemo` makes), cannot share one graph under a
graph-wide rule (it would need *two* graphs).
So ownership is a set of :class:`WriterWindow`\\ s keyed to phase names: two
writers collide only when their windows intersect. Outside its window a
controller's write is suppressed with ``not_owner`` and *recorded* — the audit
shows the handoff instead of hiding it.

Write pipeline, in this order, with every stage recorded even when it changed
nothing::

    requested -> deadband -> slew (vs the APPLIED value) -> clamp -> quantum -> applied

Slewing against the applied value rather than the requested one is what keeps
shadow mode honest: in shadow the applied value never moves, so the pipeline
cannot run away.

**The quantum stage exists so a discrete plant cannot make the record lie.** A
plant that holds only whole numbers has no value between them; a setter that rounded
on the way in would leave ``applied`` in the audit saying ``2.37`` over a plant sitting at
``2``. Snapping *inside* the pipeline puts the loss where the other three already
are — ``clamped`` holds the pre-snap value, ``applied`` holds what reached the
plant — so the four-field provenance answers "why is this knob at 2" for a quantum
exactly as it already answers it for a slew limit. Knobs that declare no
``quantum`` are untouched by it.

Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from actuator.contract.events import SuppressionCause
from actuator.errors import ActuatorRefusal

__all__ = [
    "ArbiterNotImplemented",
    "KnobRegistry",
    "KnobSpec",
    "OwnershipError",
    "WriteProvenance",
    "WriterWindow",
    "stage_write",
]

ALL_PHASES = "*"


class OwnershipError(ActuatorRefusal, ValueError):
    """Two controllers claim the same knob in the same phase, or a window is bogus."""


class ArbiterNotImplemented(ActuatorRefusal, NotImplementedError):
    """A recipe declared multi-writer arbitration, which is not implemented."""


@dataclass(frozen=True)
class WriterWindow:
    """One controller's authority over a knob, optionally scoped to phases."""

    controller: str
    phases: tuple[str, ...] | None = None
    """``None`` means every phase — the unscoped default."""

    def __post_init__(self) -> None:
        if self.phases is not None:
            object.__setattr__(self, "phases", tuple(self.phases))
            if not self.phases:
                raise OwnershipError(
                    f"writer {self.controller!r} declares an empty phase window; use "
                    f"phases=None for 'every phase' or name the phases"
                )

    def covers(self, phase: str | None) -> bool:
        if self.phases is None:
            return True
        return phase in self.phases

    def as_dict(self) -> dict[str, Any]:
        return {"controller": self.controller, "phases": list(self.phases or ())}

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | str) -> WriterWindow:
        if isinstance(cfg, str):
            return cls(cfg)
        phases = cfg.get("phases")
        return cls(cfg["controller"], tuple(phases) if phases else None)


def _parse_max_delta(value: float | str | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        text = text.removesuffix("/apply")
        value = float(text)
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"max_delta must be a positive finite number, got {value!r}")
    return value


@dataclass
class KnobSpec:
    """A declared writable scalar."""

    name: str
    min: float
    max: float
    max_delta: float | None = None
    deadband: float = 0.0
    """``|requested - current|`` below this is a recorded no-op, for the level
    writers that share a knob; a controller law's writes pass it
    (``core.graph.Stage.debounced_writes``).

    One of three debounces a recipe can set independently and which compose:
    ``deadband`` (this, per write), the subscription's ``patience`` / ``cooldown``,
    and the controller's own (``halt_patience`` on a guardrail). See
    :attr:`actuator.contract.events.Subscription.patience` for the product and for
    the preflight note that computes it."""

    quantum: float | None = None
    """The grid the plant can actually hold, anchored at :attr:`min`.

    ``None`` (the default) means a continuous scalar and the pipeline is
    unchanged. A positive value snaps ``clamped`` to the nearest multiple of it —
    see the module docstring for why the snap belongs here rather than in a host
    accessor. A ladder whose rungs are not a uniform grid (``(1, 2, 4, 8)``, say) is
    carried as the rung index at ``quantum: 1.0``, with ``max_delta: 1.0`` meaning
    "move at most one rung per control point"."""

    default: float = 0.0
    writers: tuple[WriterWindow, ...] = ()
    scope: str = "replicated"
    """``replicated`` (broadcast the value) or ``per_rank`` (forces the replay
    path — Interactive Training 2's ``_DDP_HANDLED_ACTIONS`` split,
    ``session.py:20-23``)."""

    arbiter: str | None = None
    """Declared multi-writer arbitration (``max``/``min``/``sum``/``override_chain``).

    **Refused.** Honouring the field would switch off the single-writer overlap
    check with nothing arbitrating, so two writers on one knob would be
    last-writer-wins — the exact outcome the check exists to prevent, reachable
    through a public constructor. A flag that disables a safety check and enables
    nothing is worse than an unimplemented feature, so declaring it is an error
    (multi-writer arbitration beyond override-select is not implemented; the honest
    surface is a ``SelectorStage``)."""

    get: Callable[[], float] | None = None
    set: Callable[[float], None] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        self.max_delta = _parse_max_delta(self.max_delta)
        if self.min > self.max:
            raise ValueError(f"knob {self.name!r}: min {self.min} > max {self.max}")
        if self.deadband < 0:
            raise ValueError(f"knob {self.name!r}: deadband must be >= 0")
        if self.quantum is not None:
            self.quantum = float(self.quantum)
            if not math.isfinite(self.quantum) or self.quantum <= 0:
                raise ValueError(
                    f"knob {self.name!r}: quantum must be a positive finite number, "
                    f"got {self.quantum!r}. Omit it for a continuous scalar."
                )
            if self.quantum > (self.max - self.min) and self.max > self.min:
                raise ValueError(
                    f"knob {self.name!r}: quantum {self.quantum} is wider than the "
                    f"envelope [{self.min}, {self.max}], so the knob has exactly one "
                    f"reachable value and is not actuated."
                )
        if self.scope not in ("replicated", "per_rank"):
            raise ValueError(f"knob {self.name!r}: unknown scope {self.scope!r}")
        if self.arbiter is not None:
            raise ArbiterNotImplemented(
                f"knob {self.name!r} declares arbiter={self.arbiter!r}. Multi-writer "
                f"arbitration is NOT implemented: the field would disable the "
                f"single-writer overlap check with no arbitration running, so two "
                f"writers would resolve last-writer-wins. Express "
                f"coordination as a SelectorStage, or scope the writers to disjoint "
                f"phases. Remove 'arbiter' from this knob."
            )
        self.writers = tuple(
            w if isinstance(w, WriterWindow) else WriterWindow.from_config(w)
            for w in self.writers
        )

    # -- binding ------------------------------------------------------------

    def bound(
        self, *, get: Callable[[], float], set: Callable[[float], None]
    ) -> KnobSpec:
        """This spec, with a host's accessors attached. **The only way to bind one.**

        A host that re-constructs a ``KnobSpec`` field by field in its
        ``declare_knob`` derives "what a KnobSpec carries" per host, and a copy
        that forgets a field looks exactly like a copy that does not: a knob
        declared with a ``quantum`` would reach the plant *without* one, silently.

        ``dataclasses.replace`` re-runs ``__post_init__``, so the bound copy is
        validated the same way the original was.
        """
        return replace(self, get=get, set=set)

    # -- authority ----------------------------------------------------------

    @property
    def writer_ids(self) -> tuple[str, ...]:
        return tuple(w.controller for w in self.writers)

    def owner_at(self, phase: str | None) -> str | None:
        for w in self.writers:
            if w.covers(phase):
                return w.controller
        return None

    def may_write(self, controller: str, phase: str | None) -> bool:
        return any(w.controller == controller and w.covers(phase) for w in self.writers)

    def validate_ownership(self, phases: Sequence[str] | None = None) -> None:
        """Registration-time authority check (Composer's conflict spirit, moved earlier).

        Overlapping windows are an assembly error naming both claimants and the
        phase they collide in. There is no arbiter escape hatch: see
        :attr:`arbiter`.
        """
        known = tuple(phases) if phases else None
        for w in self.writers:
            if w.phases is None or known is None:
                continue
            unknown = sorted(set(w.phases) - set(known))
            if unknown:
                raise OwnershipError(
                    f"knob {self.name!r}: writer {w.controller!r} names unknown phase(s) "
                    f"{unknown}; the declared phases are {list(known)}"
                )
        universe = list(known) if known else [ALL_PHASES]
        for phase in universe:
            claimants = [w.controller for w in self.writers if w.covers(phase)]
            if len(claimants) > 1:
                raise OwnershipError(
                    f"knob {self.name!r}: {claimants} both claim it in phase {phase!r}. "
                    f"Single-writer authority is the conflict rule. "
                    f"Scope the writers to disjoint "
                    f"phases (an exciter can own a knob in one phase and hand it "
                    f"to a PI in the next) or arbitrate with a SelectorStage."
                )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "min": self.min,
            "max": self.max,
            "max_delta": self.max_delta,
            "deadband": self.deadband,
            "quantum": self.quantum,
            "default": self.default,
            "writers": [w.as_dict() for w in self.writers],
            "scope": self.scope,
            "arbiter": self.arbiter,
            "description": self.description,
        }

    @classmethod
    def from_config(cls, name: str, cfg: Mapping[str, Any]) -> KnobSpec:
        cfg = dict(cfg)
        writers = tuple(WriterWindow.from_config(w) for w in cfg.get("writers", ()))
        return cls(
            name=name,
            min=float(cfg["min"]),
            max=float(cfg["max"]),
            max_delta=cfg.get("max_delta"),
            deadband=float(cfg.get("deadband", 0.0)),
            quantum=cfg.get("quantum"),
            default=float(cfg.get("default", 0.0)),
            writers=writers,
            scope=cfg.get("scope", "replicated"),
            arbiter=cfg.get("arbiter"),
            get=cfg.get("get"),
            set=cfg.get("set"),
            description=cfg.get("description", ""),
        )


@dataclass(frozen=True)
class WriteProvenance:
    """``requested -> slewed -> clamped -> applied`` — all four, always present.

    A bare float cannot say whether a knob sat at 0.17 because the controller asked
    for 0.17 or because it asked for 0.19 and the slew limit ate the rest. Those are
    different runs.
    """

    knob: str
    controller: str
    current: float
    requested: float
    slewed: float
    clamped: float
    applied: float
    suppressed_by: str | None = None
    phase: str | None = None
    mode: str = "active"

    @property
    def changed(self) -> bool:
        return self.applied != self.current

    def as_dict(self) -> dict[str, Any]:
        return {
            "knob": self.knob,
            "controller": self.controller,
            "current": self.current,
            "requested": self.requested,
            "slewed": self.slewed,
            "clamped": self.clamped,
            "applied": self.applied,
            "suppressed_by": self.suppressed_by,
            "phase": self.phase,
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> WriteProvenance:
        return cls(
            knob=d["knob"],
            controller=d["controller"],
            current=float(d["current"]),
            requested=float(d["requested"]),
            slewed=float(d["slewed"]),
            clamped=float(d["clamped"]),
            applied=float(d["applied"]),
            suppressed_by=d.get("suppressed_by"),
            phase=d.get("phase"),
            mode=d.get("mode", "active"),
        )


def _snap(value: float, spec: KnobSpec) -> float:
    """Round ``value`` onto the declared grid, anchored at ``spec.min``.

    Anchored at the minimum rather than at zero so the envelope's own endpoints
    are always reachable: a rung knob on ``[0, 4]`` and a knob on ``[0.05, 5.0]``
    both have their declared floor on the grid, which is what makes ``default``
    and ``min`` applicable values rather than approximations of one.
    """
    quantum = float(spec.quantum or 0.0)
    steps = round((value - spec.min) / quantum)
    snapped = spec.min + steps * quantum
    return max(spec.min, min(spec.max, snapped))


def stage_write(
    spec: KnobSpec,
    *,
    current: float,
    requested: float,
    controller: str,
    phase: str | None,
    deadband: float | None = None,
    mode: str = "active",
) -> WriteProvenance:
    """Run one requested write through the declared pipeline. Pure."""
    current = float(current)
    requested = float(requested)

    def held(cause: str) -> WriteProvenance:
        return WriteProvenance(
            knob=spec.name,
            controller=controller,
            current=current,
            requested=requested,
            slewed=current,
            clamped=current,
            applied=current,
            suppressed_by=cause,
            phase=phase,
            mode=mode,
        )

    if spec.writers and not spec.may_write(controller, phase):
        return held(SuppressionCause.NOT_OWNER)
    if not spec.writers:
        return held(SuppressionCause.NOT_OWNER)
    if not math.isfinite(requested):
        return held("non_finite")

    band = spec.deadband if deadband is None else float(deadband)
    if band > 0 and abs(requested - current) < band:
        return held(SuppressionCause.DEADBAND)

    if spec.max_delta is None:
        slewed = requested
    else:
        slewed = max(current - spec.max_delta, min(current + spec.max_delta, requested))
    clamped = max(spec.min, min(spec.max, slewed))
    applied = clamped if spec.quantum is None else _snap(clamped, spec)
    return WriteProvenance(
        knob=spec.name,
        controller=controller,
        current=current,
        requested=requested,
        slewed=slewed,
        clamped=clamped,
        applied=applied,
        suppressed_by=None,
        phase=phase,
        mode=mode,
    )


class KnobRegistry:
    """Declared knobs, staged writes, one barrier.

    Nothing here mutates the plant before :meth:`apply_barrier`. That is the whole
    point: an immediate ``set_knob`` (Interactive Training 2's) would make the
    hysteresis machinery inconsistent with the audit, because half the decision
    would already have happened by the time the record is written.
    """

    def __init__(self) -> None:
        self._specs: dict[str, KnobSpec] = {}
        self._staged: list[WriteProvenance] = []
        self._shadow: list[WriteProvenance] = []
        self._cache: dict[str, float] = {}
        self._last_applied_step: int | None = None

    def declare(self, spec: KnobSpec) -> KnobSpec:
        if spec.name in self._specs:
            raise ValueError(f"knob {spec.name!r} is already declared")
        self._specs[spec.name] = spec
        self._cache[spec.name] = float(spec.default)
        return spec

    def spec(self, name: str) -> KnobSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(
                f"knob {name!r} was never declared; the declared write surface is "
                f"{sorted(self._specs)}"
            ) from None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def catalog(self) -> list[dict[str, Any]]:
        return [self._specs[n].as_dict() for n in self.names]

    def validate_ownership(self, phases: Sequence[str] | None = None) -> None:
        for name in self.names:
            self._specs[name].validate_ownership(phases)

    # -- readback -----------------------------------------------------------

    def readback(self) -> dict[str, float]:
        """What the plant actually has. Accessor-bound where the host gave one."""
        out: dict[str, float] = {}
        for name, spec in self._specs.items():
            if spec.get is not None:
                out[name] = float(spec.get())
            else:
                out[name] = float(self._cache.get(name, spec.default))
        return out

    def value(self, name: str) -> float:
        return self.readback()[name]

    # -- staging + barrier --------------------------------------------------

    def stage(
        self,
        name: str,
        requested: float,
        *,
        controller: str,
        phase: str | None,
        deadband: float | None = None,
        mode: str = "active",
        current: float | None = None,
    ) -> WriteProvenance:
        spec = self.spec(name)
        if current is None:
            current = spec.get() if spec.get is not None else self._cache.get(name, spec.default)
        prov = stage_write(
            spec,
            current=float(current),
            requested=requested,
            controller=controller,
            phase=phase,
            deadband=deadband,
            mode=mode,
        )
        if mode == "active" and prov.suppressed_by is None:
            self._staged.append(prov)
        else:
            self._shadow.append(prov)
        return prov

    def staged(self) -> tuple[WriteProvenance, ...]:
        return tuple(self._staged)

    def shadowed(self) -> tuple[WriteProvenance, ...]:
        return tuple(self._shadow)

    def apply_barrier(
        self, *, step: int, writes: Sequence[WriteProvenance] | None = None
    ) -> tuple[WriteProvenance, ...]:
        """Apply writes at one point, through the host's own accessor.

        ``writes`` is the **decide-once-broadcast** entry point: a follower rank has
        an empty ``_staged`` list and must apply exactly the writes the decision rank
        broadcast, not its own (there are none). Omitting it applies what this rank
        staged, which on the decision rank is the same list.
        """
        applied = tuple(self._staged if writes is None else writes)
        for prov in applied:
            spec = self._specs[prov.knob]
            self._cache[prov.knob] = prov.applied
            if spec.set is not None:
                spec.set(prov.applied)
        self._last_applied_step = int(step)
        self._staged.clear()
        self._shadow.clear()
        return applied

    def discard_staged(self) -> tuple[WriteProvenance, ...]:
        dropped = tuple(self._staged) + tuple(self._shadow)
        self._staged.clear()
        self._shadow.clear()
        return dropped

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "values": dict(self.readback()),
            "staged": [w.as_dict() for w in self._staged],
            "shadow": [w.as_dict() for w in self._shadow],
        }

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        if "values" not in d:
            raise ValueError(
                "knob state is missing the 'values' block; refusing to load a "
                "checkpoint that would silently reset every actuator"
            )
        for name, value in d["values"].items():
            if name in self._specs:
                spec = self._specs[name]
                # The restore still goes through the declared bounds: a recipe whose
                # [min, max] tightened between checkpoint and resume must not have an
                # out-of-range value poked straight into the plant.
                restored = max(spec.min, min(spec.max, float(value)))
                self._cache[name] = restored
                if spec.set is not None:
                    spec.set(restored)
        self._staged = [WriteProvenance.from_dict(w) for w in d.get("staged", [])]
        self._shadow = [WriteProvenance.from_dict(w) for w in d.get("shadow", [])]
