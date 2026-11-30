"""AHC v1 — events, cadence subscriptions, kernel-side decimation, anti-chatter.

Three ideas live here:

* **A small required core, richness by capability declaration.** Every host emits
  ``RUN_START | STEP | RUN_END``; anything else is declared. Composer shipped 40
  events and made hosts that cannot emit them second-class; the AHC inverts that.
* **Cadence is a subscription, not a callback.** Hosts emit every ``STEP``; the
  kernel decides which ticks reach which controller. A controller's period can
  change without the host contract changing at all. Cadence is Time-typed
  (``step | sample | token | second``) after Composer's ``TimeUnit``
  (``time.py:54-70``), minus ``epoch`` — epochs are host trivia.
* **Anti-chatter is contract-level, not controller-level.** ``patience`` /
  ``cooldown`` / staleness bounds are declared on the subscription and enforced
  uniformly, and every suppression is *recorded*. fastai reimplemented the same
  ``wait`` counter in three callbacks (``tracker.py``) and none of them survive a
  resume; here the counters are contract state and ride the checkpoint.

Events after the last checkpointable boundary are ``mutable: False`` — Composer's
``FIT_END`` warning (``event.py:137-139``) promoted from docstring to property.
Decisions may only be staged on mutable events.

Stdlib only.
"""

from __future__ import annotations

import itertools
import re
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "AFTER_EVENTS",
    "ALL_EVENTS",
    "OPTIONAL_EVENTS",
    "REQUIRED_EVENTS",
    "AntiChatter",
    "Cadence",
    "CadenceGate",
    "Event",
    "EventBus",
    "EventSpec",
    "EventType",
    "InputSpec",
    "Offer",
    "Subscription",
    "SuppressionCause",
    "TimeUnit",
    "event_spec",
    "ordering_violations",
]

WIRE_VERSION = 1


class EventType:
    """The AHC v1 event names."""

    # -- required: emitted by every host ------------------------------------
    RUN_START = "RUN_START"
    STEP = "STEP"
    RUN_END = "RUN_END"

    # -- optional: the host declares which it emits -------------------------
    PRE_STEP = "PRE_STEP"
    LOSS_READY = "LOSS_READY"
    EVAL_REPORT = "EVAL_REPORT"
    CKPT_SAVED = "CKPT_SAVED"
    PHASE_CHANGE = "PHASE_CHANGE"
    EPOCH_BOUNDARY = "EPOCH_BOUNDARY"

    # -- Kernel-emitted after-events: always available, on every host -------
    AFTER_KNOB_APPLY = "AFTER_KNOB_APPLY"
    AFTER_SKIP_BATCH = "AFTER_SKIP_BATCH"
    AFTER_SKIP_STEP = "AFTER_SKIP_STEP"
    AFTER_PAUSE = "AFTER_PAUSE"
    AFTER_RESUME = "AFTER_RESUME"
    AFTER_HALT = "AFTER_HALT"
    AFTER_ROLLBACK = "AFTER_ROLLBACK"
    AFTER_SHADOW_DECISION = "AFTER_SHADOW_DECISION"

    # -- Kernel bookkeeping (not host-facing, but auditable) ----------------
    MODE_CHANGE = "MODE_CHANGE"
    PREFLIGHT = "PREFLIGHT"
    SUPPRESSED = "SUPPRESSED"


REQUIRED_EVENTS = frozenset({EventType.RUN_START, EventType.STEP, EventType.RUN_END})
OPTIONAL_EVENTS = frozenset(
    {
        EventType.PRE_STEP,
        EventType.LOSS_READY,
        EventType.EVAL_REPORT,
        EventType.CKPT_SAVED,
        EventType.PHASE_CHANGE,
        EventType.EPOCH_BOUNDARY,
    }
)
AFTER_EVENTS = frozenset(
    {
        EventType.AFTER_KNOB_APPLY,
        EventType.AFTER_SKIP_BATCH,
        EventType.AFTER_SKIP_STEP,
        EventType.AFTER_PAUSE,
        EventType.AFTER_RESUME,
        EventType.AFTER_HALT,
        EventType.AFTER_ROLLBACK,
        EventType.AFTER_SHADOW_DECISION,
    }
)
KERNEL_EVENTS = frozenset(
    {EventType.MODE_CHANGE, EventType.PREFLIGHT, EventType.SUPPRESSED}
)
ALL_EVENTS = REQUIRED_EVENTS | OPTIONAL_EVENTS | AFTER_EVENTS | KERNEL_EVENTS


@dataclass(frozen=True)
class EventSpec:
    """Declared properties of one event (Composer's discipline)."""

    name: str
    canonical_name: str
    pairs_with: str | None
    mutable: bool
    tier: str
    """``required`` | ``optional`` | ``after`` | ``kernel``."""


def _canonical(name: str) -> str:
    for prefix in ("AFTER_", "PRE_"):
        name = name.removeprefix(prefix)
    for suffix in ("_START", "_END"):
        name = name.removesuffix(suffix)
    return name


def _build_specs() -> dict[str, EventSpec]:
    pairs = {
        EventType.RUN_START: EventType.RUN_END,
        EventType.RUN_END: EventType.RUN_START,
        EventType.PRE_STEP: EventType.STEP,
        EventType.STEP: EventType.PRE_STEP,
        EventType.AFTER_PAUSE: EventType.AFTER_RESUME,
        EventType.AFTER_RESUME: EventType.AFTER_PAUSE,
    }
    # Only these events are control points: a decision may be staged on them.
    mutable = {
        EventType.STEP,
        EventType.PRE_STEP,
        EventType.LOSS_READY,
        EventType.PHASE_CHANGE,
        EventType.EPOCH_BOUNDARY,
    }
    specs: dict[str, EventSpec] = {}
    for name in sorted(ALL_EVENTS):
        if name in REQUIRED_EVENTS:
            tier = "required"
        elif name in OPTIONAL_EVENTS:
            tier = "optional"
        elif name in AFTER_EVENTS:
            tier = "after"
        else:
            tier = "kernel"
        specs[name] = EventSpec(
            name=name,
            canonical_name=_canonical(name),
            pairs_with=pairs.get(name),
            mutable=name in mutable,
            tier=tier,
        )
    return specs


EVENT_SPECS: dict[str, EventSpec] = _build_specs()


def event_spec(name: str) -> EventSpec:
    try:
        return EVENT_SPECS[name]
    except KeyError:
        raise ValueError(
            f"unknown event {name!r}; the AHC v1 event set is {sorted(ALL_EVENTS)}"
        ) from None


# ---------------------------------------------------------------------------
# Event + bus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    seq: int
    type: str
    step: int
    ts: float
    run_id: str
    branch_id: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "type": self.type,
            "step": self.step,
            "ts": self.ts,
            "run_id": self.run_id,
            "branch_id": self.branch_id,
            "payload": dict(self.payload),
        }


class EventBus:
    """Bounded ring buffer with a monotonic seq and replay-from-seq.

    Interactive Training 2's ``EventBus`` (``yuntian-group/interactive-training``,
    tag ``v2.0.2``, ``core/events.py:22-63``) minus the threading: this bus is
    in-process and synchronous, and a queue nobody drains is a leak. The seq is
    monotone *across* buffer eviction, so a consumer that fell behind can tell.
    """

    def __init__(self, run_id: str, *, capacity: int = 10_000, branch_id: str = "main") -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.run_id = run_id
        self.branch_id = branch_id
        self.capacity = capacity
        self._buf: deque[Event] = deque(maxlen=capacity)
        self._seq = 0
        self._subscribers: list[Any] = []

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def truncated(self) -> bool:
        """Has the ring buffer evicted anything? A consumer that cannot tell would
        read a wrapped buffer as a malformed run."""
        return self._seq > len(self._buf)

    def subscribe(self, fn: Any) -> None:
        self._subscribers.append(fn)

    def publish(
        self, event_type: str, *, step: int, payload: Mapping[str, Any] | None = None
    ) -> Event:
        event_spec(event_type)  # refuses an undeclared type
        event = Event(
            seq=self._seq,
            type=event_type,
            step=int(step),
            ts=time.time(),
            run_id=self.run_id,
            branch_id=self.branch_id,
            payload=dict(payload or {}),
        )
        self._seq += 1
        self._buf.append(event)
        for fn in self._subscribers:
            fn(event)
        return event

    def events(self) -> list[Event]:
        return list(self._buf)

    def since(self, seq: int) -> list[Event]:
        return [e for e in self._buf if e.seq >= seq]


def ordering_violations(
    events: Sequence[Event] | EventBus, *, truncated: bool | None = None
) -> list[str]:
    """Conformance predicate: is this event stream well-formed?

    Any host adapter must satisfy this. The rules are the ones the contract
    actually depends on, not stylistic preferences:

    1. ``seq`` strictly increases;
    2. ``RUN_START`` is first and appears exactly once;
    3. ``RUN_END`` is last and appears exactly once (it fires even after ``halt``);
    4. within one ``branch_id``, ``STEP`` advances by exactly +1 (the canonical
       clock). Across a fork the step legitimately rewinds — that is what
       a rollback *is* — so the rule is per-branch, which is also what makes the
       audit a tree rather than a rewritten timeline;
    5. a ``PRE_STEP`` for step *n* precedes the ``STEP`` for step *n*;
    6. after-events never precede the ``STEP`` they echo — on their own branch or
       on any branch they descend from, since a forked branch inherits its
       parent's history rather than starting a new run;
    7. **declared pairs are matched.** ``AFTER_PAUSE`` and ``AFTER_RESUME`` are
       each other's pair (``EventSpec.pairs_with``) and both fire, so an unmatched
       pause is a real condition — a run that ended while quiesced, or a resume
       nothing paused — and the data to catch it is already on the bus.

    Rules 2, 3 and 7 are skipped on a **truncated** stream: the bus is a ring
    buffer, and a long run legitimately evicts its own ``RUN_START`` or the opening
    half of a pair. Pass the bus itself (rather than ``bus.events()``) and
    truncation is detected for you.
    """
    if isinstance(events, EventBus):
        if truncated is None:
            truncated = events.truncated
        events = events.events()
    problems: list[str] = []
    if not events:
        return ["empty event stream"]

    seqs = [e.seq for e in events]
    if any(b <= a for a, b in itertools.pairwise(seqs)):
        problems.append("seq is not strictly increasing")

    # Kernel bookkeeping legitimately brackets the run: PREFLIGHT happens before
    # there is a run to start, and a mode change is an operator action that may
    # land at any point. Only host-facing events are held to the RUN_START/RUN_END
    # envelope.
    events = [e for e in events if e.type not in KERNEL_EVENTS]
    if not events:
        return [*problems, "event stream contains no host-facing events"]
    types = [e.type for e in events]
    if not truncated:
        if types[0] != EventType.RUN_START:
            problems.append(f"first event is {types[0]!r}, expected RUN_START")
        if types.count(EventType.RUN_START) != 1:
            problems.append(f"RUN_START appears {types.count(EventType.RUN_START)} times")
        if types[-1] != EventType.RUN_END:
            problems.append(f"last event is {types[-1]!r}, expected RUN_END")
        if types.count(EventType.RUN_END) != 1:
            problems.append(f"RUN_END appears {types.count(EventType.RUN_END)} times")

    last_step: dict[str, int] = {}
    for e in events:
        if e.type != EventType.STEP:
            continue
        previous = last_step.get(e.branch_id)
        if previous is not None and e.step != previous + 1:
            problems.append(
                f"STEP index not monotone +1 on branch {e.branch_id!r}: {e.step} "
                f"followed {previous} (seq {e.seq})"
            )
        last_step[e.branch_id] = e.step

    seen_step: set[tuple[str, int]] = set()
    for e in events:
        if e.type == EventType.STEP:
            seen_step.add((e.branch_id, e.step))
        elif e.type == EventType.PRE_STEP and (e.branch_id, e.step) in seen_step:
            problems.append(f"PRE_STEP for step {e.step} arrived after its STEP (seq {e.seq})")
        elif e.type in AFTER_EVENTS and not _step_seen(seen_step, e.branch_id, e.step):
            problems.append(
                f"{e.type} for step {e.step} arrived before that step's STEP (seq {e.seq})"
            )

    if not truncated:
        problems += _pairing_violations(events)
    return problems


_OPENING_HALF = {EventType.AFTER_PAUSE: EventType.AFTER_RESUME}


def _pairing_violations(events: Sequence[Event]) -> list[str]:
    """Rule 7: every ``AFTER_PAUSE`` closes, and every ``AFTER_RESUME`` opened."""
    problems: list[str] = []
    open_at: dict[str, Event] = {}
    for e in events:
        closer = _OPENING_HALF.get(e.type)
        if closer is not None:
            if e.type in open_at:
                problems.append(
                    f"{e.type} at step {e.step} (seq {e.seq}) while an earlier one at "
                    f"step {open_at[e.type].step} is still unmatched by {closer}"
                )
            open_at[e.type] = e
            continue
        opener = next((k for k, v in _OPENING_HALF.items() if v == e.type), None)
        if opener is not None:
            if opener not in open_at:
                problems.append(
                    f"{e.type} at step {e.step} (seq {e.seq}) has no preceding "
                    f"{opener}; ``pairs_with`` declares them a pair"
                )
            open_at.pop(opener, None)
    for opener, e in open_at.items():
        problems.append(
            f"{opener} at step {e.step} (seq {e.seq}) was never matched by "
            f"{_OPENING_HALF[opener]}; the run ended while quiesced"
        )
    return problems


def _step_seen(seen: set[tuple[str, int]], branch: str, step: int) -> bool:
    """Has ``step`` been reported on ``branch`` or any branch it descends from?

    Branch ids are ``parent/child``, so ancestry is a prefix test. This matters for
    ``AFTER_ROLLBACK`` in particular: the rollback is decided on the parent branch
    and confirmed after the fork, so its echo lands on a branch whose first STEP has
    not happened yet — correct behaviour, not a violation.
    """
    for known_branch, known_step in seen:
        if known_step != step:
            continue
        if branch == known_branch or branch.startswith(known_branch + "/"):
            return True
    return False


# ---------------------------------------------------------------------------
# Time-typed cadence
# ---------------------------------------------------------------------------


class TimeUnit:
    STEP = "step"
    SAMPLE = "sample"
    TOKEN = "token"
    SECOND = "second"


_UNITS = (TimeUnit.STEP, TimeUnit.SAMPLE, TimeUnit.TOKEN, TimeUnit.SECOND)
_COUNTER_KEY = {
    TimeUnit.SAMPLE: "samples",
    TimeUnit.TOKEN: "tokens",
    TimeUnit.SECOND: "wall_s",
}
_CADENCE_RE = re.compile(r"^\s*(-?\d+)\s*([a-z]+?)s?\s*$")


@dataclass(frozen=True)
class Cadence:
    """A Time value: ``n`` of ``unit``. Composer ``TimeUnit`` minus ``epoch``."""

    n: int
    unit: str = TimeUnit.STEP

    def __post_init__(self) -> None:
        if self.unit not in _UNITS:
            raise ValueError(f"unknown cadence unit {self.unit!r}; expected one of {_UNITS}")
        if not isinstance(self.n, int) or isinstance(self.n, bool):
            raise TypeError(f"cadence count must be an int, got {self.n!r}")
        if self.n < 1:
            raise ValueError(f"cadence count must be >= 1, got {self.n}")

    @classmethod
    def parse(cls, text: str | Cadence) -> Cadence:
        if isinstance(text, Cadence):
            return text
        if isinstance(text, int) and not isinstance(text, bool):
            return cls(text, TimeUnit.STEP)
        m = _CADENCE_RE.match(str(text))
        if not m:
            raise ValueError(
                f"cannot parse cadence {text!r}; expected forms like '10step', "
                f"'500sample', '2048token', '30second'"
            )
        n, unit = int(m.group(1)), m.group(2)
        if unit not in _UNITS:
            raise ValueError(
                f"unknown cadence unit {unit!r} in {text!r}; expected one of {_UNITS}. "
                f"'epoch' is deliberately absent: epochs are host trivia, and a "
                f"controller period expressed in them changes meaning with the dataset."
            )
        return cls(n, unit)

    def __str__(self) -> str:
        return f"{self.n}{self.unit}"

    def value_from(self, step: int, counters: Mapping[str, float]) -> float:
        """This cadence's clock reading at a frame."""
        if self.unit == TimeUnit.STEP:
            return float(step)
        return float(counters.get(_COUNTER_KEY[self.unit], 0.0))


class SuppressionCause:
    """Why a decision did not become an actuation. Always recorded, never silent."""

    COOLDOWN = "cooldown"
    PATIENCE = "patience"
    DEADBAND = "deadband"
    STALE_INPUT = "stale_input"
    SHADOW = "shadow"
    OFF = "off"
    NOT_OWNER = "not_owner"
    GUARD_MODE = "guard_mode"
    EXPIRED = "expired"


@dataclass(frozen=True)
class InputSpec:
    """One declared controller input, with its staleness bound."""

    name: str
    max_staleness: Cadence | None = None

    @classmethod
    def from_config(cls, name: str, cfg: Mapping[str, Any] | str | None) -> InputSpec:
        if cfg is None:
            return cls(name)
        if isinstance(cfg, str):
            return cls(name, Cadence.parse(cfg))
        stale = cfg.get("max_staleness")
        return cls(name, None if stale is None else Cadence.parse(stale))


@dataclass(frozen=True)
class Subscription:
    """A controller's declared attachment to the event stream."""

    controller_id: str
    event: str = EventType.STEP
    cadence: Cadence = Cadence(1, TimeUnit.STEP)
    offset: int = 0
    align: str = "run"
    requires: tuple[str, ...] = ()
    patience: int = 1
    """Consecutive *offered* ticks on which the intent held before a verb fires.

    **This composes multiplicatively with two other debounces**, and no recipe shows
    the product. A ``GuardrailNode``'s own ``halt_patience`` counts breaching
    *checks*, and a check only happens on a tick the stage runs — i.e. on an offered
    tick — so ``cadence`` multiplies both::

        steps to first actuated verb ~= (halt_patience + patience - 1) * cadence.n

    ``halt_patience: 3`` + ``patience: 3`` + ``cadence: "10step"`` is **50 steps**,
    not 3. Preflight computes the worst case and emits a ``patience.composition``
    note above :data:`~actuator.contract.host.PATIENCE_COMPOSITION_WARN_STEPS`; the
    loader logs the same at WARNING for the host-less path."""

    cooldown: Cadence | None = None
    """Minimum Time between consecutive actuations of the same knob or verb.

    Time-**typed**: a ``"2048token"`` cooldown is compared against the frame's token
    counter, not the step index. Preflight refuses a unit the host does not count
    rather than reinterpreting it (on a 4,096-tokens/step host the reinterpretation
    would be a 4,096x over-suppression, recorded as an honest-looking
    ``suppressed_by: cooldown``)."""
    deadband: float | None = None
    inputs: tuple[InputSpec, ...] = ()

    def __post_init__(self) -> None:
        event_spec(self.event)
        if self.align not in ("run", "phase"):
            raise ValueError(f"align must be 'run' or 'phase', got {self.align!r}")
        if self.offset < 0:
            raise ValueError(f"offset must be >= 0, got {self.offset}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        for name in self.requires:
            event_spec(name)

    @classmethod
    def from_config(cls, controller_id: str, cfg: Mapping[str, Any] | None) -> Subscription:
        cfg = dict(cfg or {})
        inputs = tuple(
            InputSpec.from_config(name, spec)
            for name, spec in (cfg.get("inputs") or {}).items()
        )
        cooldown = cfg.get("cooldown")
        return cls(
            controller_id=controller_id,
            event=cfg.get("event", EventType.STEP),
            cadence=Cadence.parse(cfg.get("cadence", "1step")),
            offset=int(cfg.get("offset", 0)),
            align=cfg.get("align", "run"),
            requires=tuple(cfg.get("requires", ())),
            patience=int(cfg.get("patience", 1)),
            cooldown=None if cooldown is None else Cadence.parse(cooldown),
            deadband=cfg.get("deadband"),
            inputs=inputs,
        )


@dataclass(frozen=True)
class Offer:
    """The kernel's answer to "does this tick reach this controller?"."""

    due: bool
    suppressed_by: str | None = None
    detail: str = ""


class CadenceGate:
    """Kernel-side decimation for one subscription.

    Owns three things a controller must never own itself: which ticks it sees,
    the per-step dedup, and the staleness veto. All three are checkpointed —
    a resumed run must not re-fire a cadence it already fired.
    """

    def __init__(self, subscription: Subscription) -> None:
        self.sub = subscription
        self._last_offered_step: int | None = None
        self._origin: float | None = None
        self._last_fire: float | None = None
        self._phase: str | None = None

    # -- decimation ---------------------------------------------------------

    def offer(self, frame: Any) -> Offer:
        step = int(frame.step)
        if self._last_offered_step is not None and step <= self._last_offered_step:
            return Offer(False, None, "already offered this step")

        phase = getattr(frame, "phase", None)
        counters = getattr(frame, "counters", {}) or {}
        clock = self.sub.cadence.value_from(step, counters)

        if self.sub.align == "phase" and phase != self._phase:
            self._phase = phase
            self._origin = None
            self._last_fire = None
        elif self._phase is None:
            self._phase = phase

        if self._origin is None:
            self._origin = clock + float(self.sub.offset)

        if clock < self._origin:
            return Offer(False, None, "before this subscription's offset")

        if self._last_fire is None:
            due = True
        else:
            due = (clock - self._last_fire) >= self.sub.cadence.n
        if not due:
            return Offer(False, None, "decimated")

        stale = self._staleness_veto(frame, step)
        if stale is not None:
            # A withheld tick consumes the dedup slot *and* the cadence slot. It has
            # to consume both: leaving ``_last_fire`` alone would make the next step
            # due again immediately, so a controller at ``cadence: 10step`` whose
            # input is stale would write a suppression record on every step — 10x its
            # declared rate, from the mechanism whose job is decimation.
            self._last_offered_step = step
            self._last_fire = clock
            return stale

        self._last_offered_step = step
        self._last_fire = clock
        return Offer(True)

    def _staleness_veto(self, frame: Any, step: int) -> Offer | None:
        for spec in self.sub.inputs:
            if spec.max_staleness is None:
                continue
            value = frame.signals.get(spec.name) if hasattr(frame, "signals") else None
            if value is None:
                return Offer(
                    False,
                    SuppressionCause.STALE_INPUT,
                    f"declared input {spec.name!r} is absent from the frame",
                )
            if spec.max_staleness.unit == TimeUnit.STEP:
                age: float = step - int(value.as_of_step)
            else:
                # Non-step bounds compare the frame's counter against the counter
                # reading the value was taken at (the signal carries its own).
                key = _COUNTER_KEY[spec.max_staleness.unit]
                counters = getattr(frame, "counters", {}) or {}
                now = float(counters.get(key, 0.0))
                then = float(getattr(value, "as_of_counters", {}).get(key, now))
                age = now - then
            if age > spec.max_staleness.n:
                return Offer(
                    False,
                    SuppressionCause.STALE_INPUT,
                    f"input {spec.name!r} is {age} {spec.max_staleness.unit}(s) old, "
                    f"declared bound is {spec.max_staleness}",
                )
        return None

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "last_offered_step": self._last_offered_step,
            "origin": self._origin,
            "last_fire": self._last_fire,
            "phase": self._phase,
        }

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self._last_offered_step = d.get("last_offered_step")
        self._origin = d.get("origin")
        self._last_fire = d.get("last_fire")
        self._phase = d.get("phase")


class AntiChatter:
    """Declared patience / cooldown, enforced by the kernel, always recorded.

    fastai's ``TrackerCallback`` family reimplements this per callback
    (``tracker.py:24-137``) and none of the counters survive a resume; Composer
    types patience as ``Time`` but leaves it to each callback. Here it is one
    object per controller, and it is checkpoint state.
    """

    def __init__(self, subscription: Subscription) -> None:
        self.sub = subscription
        self._runs: dict[str, int] = {}
        self._last_actuation: dict[str, float] = {}

    def admit_verb(
        self, kind: str, *, step: int, counters: Mapping[str, float] | None = None
    ) -> tuple[bool, str | None]:
        run = self._runs.get(kind, 0) + 1
        self._runs[kind] = run
        if run < self.sub.patience:
            return False, SuppressionCause.PATIENCE
        return self._cooldown_check(f"verb:{kind}", step, counters)

    def admit_write(
        self, knob: str, *, step: int, counters: Mapping[str, float] | None = None
    ) -> tuple[bool, str | None]:
        return self._cooldown_check(f"knob:{knob}", step, counters)

    def _clock(self, step: int, counters: Mapping[str, float] | None) -> float:
        """The cooldown's own clock reading.

        A ``cooldown: "2048token"`` compared against the raw step index is a
        4,096x over-suppression on a 4,096-tokens/step host, recorded as an
        honest-looking ``suppressed_by: cooldown``. The ``Cadence`` type exists so
        units cannot be confused; this is where it is honoured.
        """
        if self.sub.cooldown is None or self.sub.cooldown.unit == TimeUnit.STEP:
            return float(step)
        return float(self.sub.cooldown.value_from(step, dict(counters or {})))

    def _cooldown_check(
        self, key: str, step: int, counters: Mapping[str, float] | None = None
    ) -> tuple[bool, str | None]:
        if self.sub.cooldown is None:
            return True, None
        last = self._last_actuation.get(key)
        if last is None:
            return True, None
        if (self._clock(step, counters) - last) < self.sub.cooldown.n:
            return False, SuppressionCause.COOLDOWN
        return True, None

    def tick_without(self, kind: str) -> None:
        """The intent lapsed this tick — patience restarts (fastai's ``wait = 0``)."""
        self._runs.pop(kind, None)

    def note_verb_actuation(
        self, kind: str, *, step: int, counters: Mapping[str, float] | None = None
    ) -> None:
        self._last_actuation[f"verb:{kind}"] = self._clock(step, counters)

    def note_write_actuation(
        self, knob: str, *, step: int, counters: Mapping[str, float] | None = None
    ) -> None:
        self._last_actuation[f"knob:{knob}"] = self._clock(step, counters)

    def state_dict(self) -> dict[str, Any]:
        return {"runs": dict(self._runs), "last_actuation": dict(self._last_actuation)}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self._runs = dict(d.get("runs", {}))
        self._last_actuation = dict(d.get("last_actuation", {}))
