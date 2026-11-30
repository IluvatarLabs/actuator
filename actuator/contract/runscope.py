"""Run scope — the state a rollback must NOT rewind, and a resume must NOT forget.

The AHC's rule is *"controller state is plant state"*: a rollback restores the
whole control system so the resumed run is the run that was checkpointed. Some
state has to be exempt. The rollback budget is the first: restoring the counter
that would stop the *next* rollback lets one capability cliff roll the run back
without end, forking a branch each time. The same reasoning applies to its siblings:

* ``GuardrailNode._oscillations`` / ``_had_prior_rollback`` — the checkpoint a
  rollback lands on was written *before* the first rollback, so it always carries
  ``_had_prior_rollback=False``. Rewound, every rollback would record "first
  rollback ever" and the oscillation detector could never count past 1: the
  rollback-budget problem, one level down.
* ``GuardrailNode._latched`` for a ``latch: "permanent"`` guardrail — a permanent
  latch that a rollback silently releases is not permanent. That is a safety
  inversion: the mechanism that exists to stop the run is disarmed by the run's own
  recovery path.
* ``ControllerBinding.mode`` — rewinding it would undo an operator's promotion with
  no ``MODE_CHANGE`` event and no audit row, bypassing the one authority check on
  mode changes.
* ``ControllerGraph._hold_runs`` / ``_escalated_holds`` — a stage 24 holds into a
  25-hold escalation, resumed with the counter at 0, never escalates: the fastai
  ``ReduceLROnPlateau.wait`` bug class inside the kernel.

So the contract says which of the two scopes each piece of state is in, and
says it in one place:

``checkpointed``
    Rewinds with a rollback, restores on resume. Everything that describes *where
    the plant is*: integrators, RLS θ/P, exciter RNG, knob values, phase position,
    cadence position. This is the default and the large majority.

``run_scoped``
    Describes *what has happened to this run*, not where the plant is. Survives a
    rollback and survives a process resume; never rewinds. Persisted in a small
    JSON journal beside the audit log and updated at the barrier, because a
    rollback's whole purpose is to discard the checkpoint's successors and the
    journal must outlive that.

The test of which scope a piece of state belongs in is one question: *would
rewinding it let the run repeat the thing that made us rewind?* If yes, it is
run-scoped.

Stdlib only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_FSYNC_EVERY",
    "GUARDRAIL_RUN_SCOPED",
    "RUN_SCOPE",
    "RunScope",
    "RunStateJournal",
    "ScopedState",
]

JOURNAL_VERSION = 1
JOURNAL_SUFFIX = ".runstate.json"


class RunScope:
    CHECKPOINTED = "checkpointed"
    RUN_SCOPED = "run_scoped"


@dataclass(frozen=True)
class ScopedState:
    """One declared piece of state, and why it is scoped the way it is."""

    key: str
    scope: str
    why: str

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "scope": self.scope, "why": self.why}


GUARDRAIL_RUN_SCOPED: tuple[str, ...] = ("oscillations", "had_prior_rollback")
"""Keys inside a ``GuardrailNode.state_dict()`` that never rewind. ``latched`` joins
them only for a ``latch: "permanent"`` guardrail — a *recoverable* latch is part of
the rewindable state machine by construction."""


RUN_SCOPE: tuple[ScopedState, ...] = (
    ScopedState(
        "session.rollback_history",
        RunScope.RUN_SCOPED,
        "restoring the counter that would stop the next rollback lets one "
        "capability cliff roll back without end, a new branch each time",
    ),
    ScopedState(
        "binding.mode",
        RunScope.RUN_SCOPED,
        "a rollback that demotes a promoted controller leaves the plant unregulated "
        "while every record says that was always the configuration; the contract "
        "reserves mode changes to humans/config and requires them audited",
    ),
    ScopedState(
        "guardrail.oscillations",
        RunScope.RUN_SCOPED,
        "the checkpoint predates the first rollback, so rewinding this pins the "
        "oscillation count at 1 forever no matter how many times the loop runs",
    ),
    ScopedState(
        "guardrail.had_prior_rollback",
        RunScope.RUN_SCOPED,
        "same rewind, same effect: every rollback records 'first rollback ever'",
    ),
    ScopedState(
        "guardrail.latched(permanent)",
        RunScope.RUN_SCOPED,
        "a permanent latch a rollback releases is not permanent; the recovery path "
        "must not disarm the interlock that triggered it",
    ),
    ScopedState(
        "graph.hold_runs",
        RunScope.RUN_SCOPED,
        "consecutive holds are evidence about the run; resetting them on resume is "
        "the fastai ReduceLROnPlateau.wait bug inside the kernel",
    ),
    ScopedState(
        "graph.escalated_holds",
        RunScope.RUN_SCOPED,
        "escalate once per outage, not once per resume",
    ),
    ScopedState(
        "audit.seq / branch tree",
        RunScope.RUN_SCOPED,
        "the log is append-only forever and history is a tree",
    ),
    ScopedState(
        "pi.last_error/EMA, rls.theta/P, exciter.rng, knobs.values, phases, "
        "cadence position, anti-chatter counters",
        RunScope.CHECKPOINTED,
        "these describe where the plant is; a resume that does not restore them is "
        "a different controller (controller state is plant state)",
    ),
)


def catalog() -> list[dict[str, Any]]:
    return [s.as_dict() for s in RUN_SCOPE]


DEFAULT_FSYNC_EVERY = 200
"""Barriers between unconditional fsyncs. See :meth:`RunStateJournal.write`."""


class RunStateJournal:
    """A tiny JSON file holding exactly the run-scoped state.

    Not part of the checkpoint, deliberately: a rollback restores the checkpoint,
    and anything inside it rewinds. Written temp-then-rename so a crash mid-write
    cannot leave a half-file that reads as authoritative.

    **Where it lives.** Beside the audit log when the recipe declares one, otherwise
    in the host's run directory. It is not optional: the whole run-scope guarantee —
    a permanent latch a rollback cannot release, an oscillation counter that counts
    past 1, an operator's promotion a rollback cannot revert — evaporates without
    it. On a configuration that merely omits ``audit.path``, a resume would put
    ``mode`` back to ``shadow``, ``oscillations`` back to ``0`` and
    ``had_prior_rollback`` back to ``False``, with no ``MODE_CHANGE`` and no
    warning. So a session with a checkpoint store and no journal is a **preflight
    refusal**.

    **Durability policy, tiered.** An unconditional ``fsync`` per barrier puts a
    disk sync inside every control point, and on the network filesystems run
    directories normally live on each sync costs far more than on a local SSD. So:

    * a write whose payload is byte-identical to the last one is **skipped**
      entirely (run-scoped state changes rarely; most barriers change nothing);
    * a *safety-relevant* transition — guardrail latch, ``MODE_CHANGE``, rollback,
      checkpoint, run end — is written ``durable=True`` and fsynced;
    * everything else is written buffered and fsynced every ``fsync_every``
      barriers.

    The tradeoff, stated plainly: between two fsyncs, a machine that loses power
    (not a process that crashes — ``rename`` is atomic and the page cache survives
    the process) can lose up to ``fsync_every`` barriers of *non-safety* run-scoped
    drift. It cannot lose a latch, a mode change or a rollback, because those are
    the ones that force the sync.
    """

    def __init__(
        self, path: str | Path, *, fsync_every: int = DEFAULT_FSYNC_EVERY
    ) -> None:
        self.path = Path(path)
        if fsync_every < 1:
            raise ValueError(f"fsync_every must be >= 1, got {fsync_every}")
        self.fsync_every = int(fsync_every)
        self.writes = 0
        self.fsyncs = 0
        self.skipped = 0
        self._last: str | None = None
        self._since_fsync = 0

    @classmethod
    def beside(cls, audit_path: str | Path | None, **kw: Any) -> RunStateJournal | None:
        if audit_path is None:
            return None
        p = Path(audit_path)
        return cls(p.with_name(p.name + JOURNAL_SUFFIX), **kw)

    @classmethod
    def for_run(
        cls,
        *,
        audit_path: str | Path | None = None,
        run_dir: str | Path | None = None,
        **kw: Any,
    ) -> RunStateJournal | None:
        """Resolve the journal from the run: audit log first, run directory second.

        Returns ``None`` only when the run has nowhere to put it, which is the
        condition preflight refuses.
        """
        if audit_path is not None:
            return cls.beside(audit_path, **kw)
        if run_dir is not None:
            return cls(Path(run_dir) / ("run_state" + JOURNAL_SUFFIX), **kw)
        return None

    def write(self, payload: Mapping[str, Any], *, durable: bool = False) -> bool:
        """Persist the run-scoped state. Returns True if anything was written."""
        blob = json.dumps({"v": JOURNAL_VERSION, **dict(payload)}, sort_keys=True, default=str)
        if blob == self._last and not durable:
            self.skipped += 1
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        self._since_fsync += 1
        sync = durable or self._since_fsync >= self.fsync_every
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(blob)
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
        tmp.replace(self.path)
        self._last = blob
        self.writes += 1
        if sync:
            self.fsyncs += 1
            self._since_fsync = 0
        return True

    def read(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        payload = json.loads(self.path.read_text())
        if int(payload.get("v", 0)) != JOURNAL_VERSION:
            raise ValueError(
                f"run-state journal {self.path} is version {payload.get('v')!r}, not "
                f"{JOURNAL_VERSION}; refusing to guess at run-scoped state from "
                f"another contract version"
            )
        return payload
