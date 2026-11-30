"""AHC — controller state is plant state: round-trip, pairing, rollback.

The bug class this exists to close (with the public trainers that have it, in
:mod:`actuator.contract.checkpoint`) is always the same shape: the plant resumes
and the controller does not. So the
central test here is not "state_dict round-trips" — it is **resume bit-identically
mid-run**: two arms that diverge only in that one was checkpointed and reloaded
must produce byte-identical decisions from there on.
"""

from __future__ import annotations

import copy
import json

import pytest

from actuator.contract import (
    CheckpointStore,
    build,
    tree_violations,
)
from actuator.contract.checkpoint import (
    MANIFEST_FILE,
    STATE_FILE,
    rollback,
    state_digest,
)

from .conftest import config, make_host


def _run(cfg, host, steps, *, start=0):
    """Build with a budget of ``start + steps`` and run exactly that.

    The contract owns the step count, so a scenario states its budget rather than
    letting the host imply a second one.
    """
    cfg = copy.deepcopy(cfg)
    cfg["budget"]["total_optimizer_steps"] = start + steps
    assembly = build(cfg, host=host)
    result = host.run(assembly.session, steps=steps, start_step=start)
    return assembly, result


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------


def test_a_mid_run_checkpoint_resumes_bit_identically(tmp_path):
    """The headline guarantee. Same seed, same plant, same everything: the resumed
    arm's decisions must be *identical*, not merely similar."""
    steps_a, steps_b = 160, 120

    # Arm 1: run straight through.
    straight_host = make_host(checkpoint_dir=tmp_path / "straight")
    straight, _ = _run(config(), straight_host, steps_a)

    # Arm 2: run to `steps_b`, checkpoint, rebuild from scratch, resume.
    first_host = make_host(checkpoint_dir=tmp_path / "resume")
    first = build(config(steps=steps_a), host=first_host)
    first_host.run(first.session, until_step=steps_b)
    ckpt = first_host.save_plant_checkpoint("mid", steps_b)
    store = CheckpointStore(tmp_path / "resume")
    store.save(first.session, ckpt_id=ckpt, step=steps_b)

    second_host = make_host(checkpoint_dir=tmp_path / "resume")
    second = build(config(steps=steps_a), host=second_host)
    second_host.restore_plant_checkpoint(ckpt)
    store.load(second.session, ckpt_id=ckpt, expect_step=steps_b)
    second_host.run(second.session, start_step=steps_b)

    def rows(assembly, lo):
        return [
            {
                k: v
                for k, v in r.as_dict().items()
                if k not in ("ts", "seq", "outcome", "round")
            }
            for r in assembly.session.audit.records()
            if r.step_decided >= lo
        ]

    a_rows = rows(straight, steps_b)
    b_rows = rows(second, steps_b)
    assert a_rows, "nothing to compare"
    assert json.dumps(b_rows, sort_keys=True) == json.dumps(a_rows, sort_keys=True)


# ---------------------------------------------------------------------------
# Rollback: fork the branch, keep the history
# ---------------------------------------------------------------------------


def _rollback_run(tmp_path, steps=260, cliff_at=170):
    cfg = config(steps=steps)
    cfg["controllers"]["probe_cliff"]["halt_patience"] = 1
    cfg["controllers"]["probe_cliff"]["rollback_patience"] = 1
    cfg["controllers"]["probe_cliff"]["auto_resume"] = False
    host = make_host(cliff_at=cliff_at, checkpoint_dir=tmp_path, auto_checkpoint_every=40)
    assembly = build(cfg, host=host)
    result = host.run(assembly.session)
    return assembly, result


def test_rollback_forks_the_branch_and_the_seq_keeps_climbing(tmp_path):
    assembly, result = _rollback_run(tmp_path)
    log = assembly.session.audit
    payload = result.rollbacks[0]
    assert payload["branch_id"].startswith(payload["parent_branch"] + "/")
    assert log.tree.parent_of(payload["branch_id"]) == payload["parent_branch"]
    seqs = [row["seq"] for row in log.rows()]
    assert seqs == sorted(seqs) == list(range(len(seqs)))
    assert tree_violations(log.records(), log.tree) == []


def test_rollback_restores_the_controller_and_the_plant_together(tmp_path):
    """Controller state is plant state: the headline property, asserted on both halves.

    Neither half may pass through a condition the fixture guarantees by
    construction (``halt_patience=1`` and ``auto_resume=False`` make
    ``status == "halted"`` certain), and neither compares two fields the payload
    writes itself: each reads what the plant and the controller held at the
    resumed step.
    """
    # The cliff lands while the loop is still converging, so the controller's
    # memory really moves between the checkpoint and the rollback; by step 170 the
    # velocity-form loop has settled and there is nothing left to rewind.
    assembly, result = _rollback_run(tmp_path, cliff_at=100)
    payload = result.rollbacks[0]
    to_step = payload["to_step"]

    # The checkpoint is minted after the control point at ``to_step``, so the run
    # resumes at ``to_step + 1`` — that is the step both arms of the comparison sit on.
    resumed = to_step + 1

    # 1. The PLANT rewound: the trace revisits a step it had already passed, with
    #    the same measured output.
    steps = [t["step"] for t in result.trace]
    assert max(steps[: steps.index(payload["from_step"]) + 1]) > resumed
    assert steps.count(resumed) >= 2, (
        f"step {resumed} must appear twice — once before the rollback and once "
        f"after — in {steps[-12:]}"
    )
    ys = [t["y"] for t in result.trace]
    first = ys[steps.index(resumed)]
    second = ys[len(steps) - 1 - steps[::-1].index(resumed)]
    assert first == pytest.approx(second), (
        f"the plant at the restored step must match the state checkpointed there: "
        f"{first} vs {second}"
    )

    # 2. The CONTROLLER rewound with it: the PI's memory (the previous error its
    #    velocity law differences against) at the resumed step equals the value it
    #    had the first time through, not the value it had by the time the
    #    guardrail fired.
    memory = [
        (r.step_decided, r.internal.get("previous_error"))
        for r in assembly.session.audit.records()
        if r.controller_id == "anchor_pi" and r.internal.get("previous_error") is not None
    ]
    at_resumed = [v for s, v in memory if s == resumed]
    assert len(at_resumed) >= 2, "the PI must have decided twice at the resumed step"
    assert at_resumed[0] == pytest.approx(at_resumed[1])
    at_breach = [v for s, v in memory if s == payload["from_step"] - 1]
    assert at_breach and at_breach[-1] != pytest.approx(at_resumed[0]), (
        "positive control: the controller's memory must really have moved between "
        "the checkpoint and the rollback, or 'it rewound' is untestable here"
    )


def test_a_refused_rollback_leaves_the_control_system_untouched(tmp_path):
    """Validate everything, *then* restore everything.

    Checks made inside ``load_state_dict`` after it has begun mutating ``_step``
    and ``knobs`` would raise mid-loop on stage k+1 — after the plant had already
    been rewound. Net state: plant at the old step, some stages rewound, others
    not, knobs rewound, and the exception propagating out uncaught so the rollback
    verb's outcome is never patched.
    """
    host = make_host(checkpoint_dir=tmp_path)
    assembly, _ = _run(config(), host, 60)
    store = CheckpointStore(tmp_path)
    store.save(assembly.session, ckpt_id="c1", step=60)

    # A stage version the attached graph does not have: the failure lands on the
    # *second* controller, so a non-atomic restore leaves the first one rewound.
    path = tmp_path / "c1" / STATE_FILE
    payload = json.loads(path.read_text())
    payload["graph"]["nodes"][1][1] = "99.9"
    path.write_text(json.dumps(payload, sort_keys=True))
    manifest_path = tmp_path / "c1" / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["controller_digest"] = state_digest(payload)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True))

    before_step = assembly.graph.state_dict()["step"]
    before_knobs = dict(assembly.graph.knobs)
    before_controller = assembly.node("anchor_pi").state_dict()
    plant_before = (host.plant.y, host.step)
    restored: list[str] = []

    with pytest.raises(ValueError, match="version mismatch"):
        rollback(
            assembly.session,
            store,
            ckpt_id="c1",
            restore_plant=restored.append,
        )

    assert restored == [], "the plant must not be touched before the state validates"
    assert (host.plant.y, host.step) == plant_before
    assert assembly.graph.state_dict()["step"] == before_step
    assert assembly.graph.knobs == before_knobs
    assert assembly.node("anchor_pi").state_dict() == before_controller
