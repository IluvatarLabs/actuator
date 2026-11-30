"""AHC v1 — controller state is plant state.

The failure mode has one shape wherever it appears: fastai's
``ReduceLROnPlateau.wait`` silently resets on resume, and Interactive Training 2
(``yuntian-group/interactive-training``, tag ``v2.0.2``) saves nothing of the
session's own state inside the checkpoint. A controller that forgets its
integrator on resume is a *different controller*, and the run after the resume is
not the run before it.

Composer is the one system that got this right and its mechanism is the one
adopted: controller state serializes as an **ordered list** of ``(id, version,
state)`` inside the *same artifact* as the plant (``state.py:1043-1047``,
``checkpoint.py:1040-1101``).

Two bundling modes, per host capability:

* ``bundled`` — the host includes the kernel state as an attribute of its own
  checkpoint. Atomicity is inherited; nothing here to do but hand over the dict.
* ``paired`` — the kernel writes ``actuator_state.json`` into the checkpoint
  directory, then a manifest, both temp-then-rename. **A checkpoint directory
  without a matching manifest is not a valid rollback target**, and a mismatched
  pair is a hard error, not a warning: silently resuming with a reinitialized
  controller is exactly the class of bug this module exists to make impossible.
  ``force_detached=True`` is the escape hatch, and it stamps every subsequent
  decision record ``controller_state: "reinitialized"``.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "CheckpointManifest",
    "CheckpointPairError",
    "CheckpointStore",
    "RequiredControllerMissing",
    "state_digest",
]

MANIFEST_VERSION = 1
STATE_FILE = "actuator_state.json"
MANIFEST_FILE = "actuator_manifest.json"


class CheckpointPairError(ActuatorRefusal, RuntimeError):
    """The controller state and the plant checkpoint do not belong together."""


class RequiredControllerMissing(ActuatorRefusal, RuntimeError):
    """A controller that permanently mutated the plant is not attached on resume."""


def state_digest(state: Mapping[str, Any]) -> str:
    payload = json.dumps(state, sort_keys=True, default=repr)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class CheckpointManifest:
    """The pairing record. Written last, so its presence proves the pair is complete."""

    ckpt_id: str
    step: int
    run_id: str
    branch_id: str
    controller_digest: str
    controllers: tuple[str, ...]
    required_on_load: tuple[str, ...] = ()
    contract_v: int = MANIFEST_VERSION
    ts: float = field(default_factory=time.time)
    plant_ref: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "contract_v": self.contract_v,
            "ckpt_id": self.ckpt_id,
            "step": self.step,
            "run_id": self.run_id,
            "branch_id": self.branch_id,
            "controller_digest": self.controller_digest,
            "controllers": list(self.controllers),
            "required_on_load": list(self.required_on_load),
            "ts": self.ts,
            "plant_ref": self.plant_ref,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CheckpointManifest:
        return cls(
            ckpt_id=d["ckpt_id"],
            step=int(d["step"]),
            run_id=d["run_id"],
            branch_id=d["branch_id"],
            controller_digest=d["controller_digest"],
            controllers=tuple(d.get("controllers", ())),
            required_on_load=tuple(d.get("required_on_load", ())),
            contract_v=int(d.get("contract_v", MANIFEST_VERSION)),
            ts=float(d.get("ts", 0.0)),
            plant_ref=d.get("plant_ref"),
        )


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Temp-then-rename. A half-written state file must never look like a whole one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True, default=repr)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


class CheckpointStore:
    """Manifest-paired controller-state checkpoints under a run directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def dir_for(self, ckpt_id: str) -> Path:
        return self.root / ckpt_id

    # -- save --------------------------------------------------------------

    def save(
        self,
        session: Any,
        *,
        ckpt_id: str,
        step: int,
        plant_ref: str | None = None,
    ) -> CheckpointManifest:
        """Write the kernel state, *then* the manifest. Order is the guarantee."""
        state = session.state_dict()
        target = self.dir_for(ckpt_id)
        _atomic_write(target / STATE_FILE, state)
        manifest = CheckpointManifest(
            ckpt_id=ckpt_id,
            step=step,
            run_id=session.run_id,
            branch_id=session.audit.branch_id,
            controller_digest=state_digest(state),
            controllers=tuple(b.controller_id for b in session.bindings),
            required_on_load=tuple(
                b.controller_id for b in session.bindings if b.required_on_load
            ),
            plant_ref=plant_ref,
        )
        _atomic_write(target / MANIFEST_FILE, manifest.as_dict())
        journal = getattr(session, "journal_run_state", None)
        if callable(journal):
            journal(durable=True)
        return manifest

    def bundle(self, session: Any) -> dict[str, Any]:
        """For ``checkpoint: bundled`` hosts: the dict to embed in their artifact."""
        return {"actuator": session.state_dict()}

    # -- load --------------------------------------------------------------

    def manifest(self, ckpt_id: str) -> CheckpointManifest:
        path = self.dir_for(ckpt_id) / MANIFEST_FILE
        if not path.exists():
            raise CheckpointPairError(
                f"checkpoint {ckpt_id!r} has no {MANIFEST_FILE}. A checkpoint directory "
                f"without a matching manifest is not a valid rollback target: the "
                f"controller state either was never written or was written by a run that "
                f"crashed between the state file and the manifest."
            )
        return CheckpointManifest.from_dict(json.loads(path.read_text()))

    def read_pair(self, ckpt_id: str) -> tuple[CheckpointManifest, dict[str, Any]]:
        """Manifest + state, or a :class:`CheckpointPairError` naming the missing half."""
        manifest = self.manifest(ckpt_id)
        state_path = self.dir_for(ckpt_id) / STATE_FILE
        if not state_path.exists():
            raise CheckpointPairError(
                f"checkpoint {ckpt_id!r} has a manifest but no {STATE_FILE}"
            )
        return manifest, json.loads(state_path.read_text())

    def check_pair(
        self,
        session: Any,
        manifest: CheckpointManifest,
        state: Mapping[str, Any],
        *,
        ckpt_id: str,
        expect_step: int | None = None,
    ) -> list[str]:
        """The pair refusal set, in one place, for **both** entry points.

        ``load`` and ``rollback`` enforce the same four checks, so the one path a
        guardrail ever takes is not the weaker one: neither lets a
        ``required_on_load`` controller go missing, nor a manifest claim a step the
        plant file did not.
        Returns the soft problems (digest / step / run_id); the hard one
        (``required_on_load``) raises, because ``force_detached`` must not let it
        through.
        """
        problems: list[str] = []
        if manifest.controller_digest != state_digest(state):
            problems.append(
                f"controller_digest {manifest.controller_digest} does not match the "
                f"state file ({state_digest(state)}) — the pair was edited or truncated"
            )
        if expect_step is not None and manifest.step != expect_step:
            problems.append(
                f"manifest step {manifest.step} does not match the plant checkpoint's "
                f"step {expect_step}"
            )
        if manifest.run_id != session.run_id:
            problems.append(
                f"manifest run_id {manifest.run_id!r} != session run_id "
                f"{session.run_id!r}"
            )
        attached = {b.controller_id for b in session.bindings}
        missing_required = sorted(set(manifest.required_on_load) - attached)
        if missing_required:
            raise RequiredControllerMissing(
                f"checkpoint {ckpt_id!r} was written with plant-mutating controller(s) "
                f"{missing_required} that are not attached now. Composer's "
                f"``required_on_load`` (algorithm.py:62-65): resuming without them "
                f"resumes against a plant they permanently changed."
            )
        return problems

    def load(
        self,
        session: Any,
        *,
        ckpt_id: str,
        expect_step: int | None = None,
        force_detached: bool = False,
    ) -> CheckpointManifest:
        """Restore kernel state, refusing a mismatched pair.

        ``force_detached`` is the documented override and it is not free: every
        decision record from here on carries ``controller_state: "reinitialized"``,
        so the receipt says the controller resumed against a plant it had never
        seen. Note the flag means *do not restore* — the state is left as-is and
        branded — rather than *restore anyway*.
        """
        manifest, state = self.read_pair(ckpt_id)
        problems = self.check_pair(
            session, manifest, state, ckpt_id=ckpt_id, expect_step=expect_step
        )
        if problems and not force_detached:
            raise CheckpointPairError(
                f"refusing to load checkpoint {ckpt_id!r}:\n  - "
                + "\n  - ".join(problems)
                + "\nPass force_detached=True to skip the restore anyway; the "
                "controller keeps its current state and every subsequent decision "
                "record is stamped controller_state='reinitialized'."
            )
        if problems:
            session.controller_state = "reinitialized"
            session.audit.note(
                "checkpoint.force_detached",
                {"ckpt_id": ckpt_id, "problems": problems},
                step=manifest.step,
            )
        else:
            session.load_state_dict(state)
            session.adopt_run_state()
        return manifest

    def list_checkpoints(self) -> tuple[str, ...]:
        if not self.root.exists():
            return ()
        return tuple(
            sorted(
                p.name
                for p in self.root.iterdir()
                if p.is_dir() and (p / MANIFEST_FILE).exists()
            )
        )


def rollback(
    session: Any,
    store: CheckpointStore,
    *,
    ckpt_id: str,
    restore_plant: Any,
    fork: bool = True,
    reason: str = "rollback",
    from_step: int | None = None,
    plant_step: int | None = None,
) -> dict[str, Any]:
    """Restore plant and controller state atomically, forking the audit branch.

    **Two-phase, and held to exactly the refusal set** :meth:`CheckpointStore.load`
    **uses.** The first step validates everything — manifest presence, digest,
    ``run_id``, ``required_on_load``, the manifest-vs-plant step, the attached
    controller set, ``contract_v``, and every stage version — with nothing mutated.
    The second restores the plant and then the kernel.

    Both halves matter. The refusal set is the one ``load`` enforces, so the only
    path a guardrail ever takes is not the weakest. Atomicity: checks made inside
    ``load_state_dict`` after it has begun mutating ``_step`` and ``knobs`` would
    raise mid-loop on stage k+1 — after the plant had already been rewound. Net
    state: plant at 800, some stages at 800, others at 900, and the exception
    propagating out uncaught so the rollback verb's outcome is never patched. That
    is precisely the half-restored control system validating first prevents.

    The branch fork is not bookkeeping: the audit log is append-only forever, seq
    continues monotonically, and ``AFTER_ROLLBACK`` links ``{from_step, to_step,
    ckpt, branch_id}``, so the receipt shows the loop instead of a rewritten
    timeline.
    """
    # -- first: validate everything, touch nothing --------------------------
    manifest, state = store.read_pair(ckpt_id)
    problems = store.check_pair(
        session, manifest, state, ckpt_id=ckpt_id, expect_step=plant_step
    )
    if problems:
        raise CheckpointPairError(
            f"refusing to roll back to {ckpt_id!r}:\n  - " + "\n  - ".join(problems)
        )
    session.validate_state_dict(state)

    # -- second: restore everything ------------------------------------------
    restore_plant(ckpt_id)
    session.load_state_dict(state, preserve_audit=True)
    session.journal_run_state(durable=True)

    parent = session.audit.branch_id
    branch = parent
    if fork:
        branch = session.audit.fork(reason, step=manifest.step)
        session.bus.branch_id = branch
    payload = {
        "from_step": manifest.step if from_step is None else from_step,
        "to_step": manifest.step,
        "ckpt": ckpt_id,
        "branch_id": branch,
        "parent_branch": parent,
        "reason": reason,
    }
    session.audit.note("rollback", payload, step=manifest.step)
    return payload


def controllers_of(manifest: CheckpointManifest) -> Sequence[str]:
    return manifest.controllers
