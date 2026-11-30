"""Run scope — what a rollback must NOT rewind, and what a resume must NOT forget.

Restoring the counter that would stop the *next* rollback lets one capability cliff
roll the run back without end, so the rollback budget is exempt. This file applies
the same reasoning to its siblings, each with the failure it prevents:

* a permanent latch a rollback releases is not permanent — a **safety inversion**,
  where the run's recovery path disarms the interlock that triggered it;
* an oscillation counter that rewinds can never count past 1, so the detector is
  structurally dead across exactly the event it exists to detect;
* a hold-escalation counter that a resume forgets is fastai's
  ``ReduceLROnPlateau.wait`` inside the kernel;
* a mode that a rollback rewinds is a governance action happening silently, which
  the AHC reserves to humans and requires to be audited.

Plus unit coverage of :class:`RollbackPolicy` itself, the mechanism that bounds
that rollback loop.
"""

from __future__ import annotations

import json

from actuator.contract import (
    CheckpointStore,
    ShadowMode,
    build,
)

from .conftest import config, make_host


def _flapping_quality(period: int = 30):
    """Capability that recovers and degrades again.

    A one-shot cliff cannot oscillate: the guardrail rolls back into the breach and
    stays in ROLLBACK forever because nothing ever looks healthy again. A real
    capability cliff that the rollback *partly* clears does, which is exactly the
    condition the rollback budget has to bound.
    """

    def fn(host, step):
        return 1.4 if (step // period) % 2 == 1 else 0.05

    return fn


def _oscillating(
    tmp_path,
    *,
    steps=400,
    cliff_at=110,
    interval=40,
    latch="none",
    quality=None,
    **policy,
):
    """A run whose rollback target still contains the condition that caused it."""
    cfg = config(steps=steps)
    cfg["controllers"]["probe_cliff"]["halt_patience"] = 1
    cfg["controllers"]["probe_cliff"]["rollback_patience"] = 1
    cfg["controllers"]["probe_cliff"]["auto_resume"] = True
    cfg["controllers"]["probe_cliff"]["halt_max_checks"] = None
    cfg["controllers"]["probe_cliff"]["latch"] = latch
    if policy:
        cfg["rollback"] = dict(policy)
    host = make_host(
        cliff_at=None if quality is not None else cliff_at,
        quality=quality,
        checkpoint_dir=tmp_path,
        auto_checkpoint_every=interval,
    )
    assembly = build(cfg, host=host)
    result = host.run(assembly.session)
    return assembly, result


# ---------------------------------------------------------------------------
# A rollback must never un-latch a tripwire
# ---------------------------------------------------------------------------


def test_a_permanent_latch_survives_a_rollback(tmp_path):
    """The safety inversion, closed.

    ``latch: "permanent"`` guardrails ship (the pack scaffold's non-finite tripwire,
    ``actuator/packs/scaffold.py``). The checkpoint a rollback lands on was written
    *before* the latch, so restoring it would set ``_latched=False``: the run's own
    recovery would disarm the interlock that stopped it.
    """
    assembly, result = _oscillating(tmp_path, latch="permanent")
    assert result.rollbacks, "the scenario must exercise a real rollback"
    node = assembly.node("probe_cliff")
    assert node.latched, "a permanent latch must survive the rollback that follows it"

    # ...and the state it rode in on really was False in the checkpoint.
    ckpt = result.rollbacks[0]["ckpt"]
    state = json.loads((tmp_path / ckpt / "actuator_state.json").read_text())
    by_id = {row[0]: row[2] for row in state["graph"]["nodes"]}
    assert by_id["probe_cliff"]["latched"] is False, (
        "positive control: if the checkpoint already carried the latch, this test "
        "would pass without any run-scope machinery"
    )


def test_a_rollback_does_not_silently_demote_a_promoted_controller(tmp_path):
    """A promotion after the last checkpoint, then a cliff: promote at 250,
    checkpoint every 100, cliff at 255.

    The rollback lands on a checkpoint written before the promotion, which carries
    ``mode: shadow``. Rewound with it, the PI would be silently demoted — no
    ``MODE_CHANGE``, no audit row — and the plant would run unregulated while every
    subsequent record said ``shadow`` as if that had always been the configuration.
    """
    cfg = config(steps=400)
    cfg["controllers"]["anchor_pi"]["mode"] = ShadowMode.SHADOW
    cfg["controllers"]["probe_cliff"]["halt_patience"] = 1
    cfg["controllers"]["probe_cliff"]["rollback_patience"] = 1
    host = make_host(cliff_at=255, checkpoint_dir=tmp_path, auto_checkpoint_every=100)
    assembly = build(cfg, host=host)
    session = assembly.session

    def promote(step, _outcome):
        if step == 250 and session.binding("anchor_pi").mode != ShadowMode.ACTIVE:
            session.set_mode(
                "anchor_pi", ShadowMode.ACTIVE, reason="operator", actor="operator", step=step
            )

    result = host.run(session, on_step=promote)
    assert result.rollbacks, "the scenario must exercise a real rollback"
    assert result.rollbacks[0]["to_step"] < 250, "the rollback must predate the promotion"
    assert session.binding("anchor_pi").mode == ShadowMode.ACTIVE

    # Any mode transition at all is audited; there is exactly one here, the
    # operator's, and no silent demotion beside it.
    changes = [
        r
        for r in session.audit.rows()
        if r.get("type") == "note" and r.get("kind") == "mode.change"
    ]
    assert [(c["from"], c["to"]) for c in changes] == [("shadow", "active")]


# ---------------------------------------------------------------------------
# RollbackPolicy — the mechanism that bounds a rollback loop
# ---------------------------------------------------------------------------


def test_the_branch_count_stays_bounded_under_a_condition_the_rollback_cannot_clear(
    tmp_path,
):
    """A rollback loop, bounded.

    If a rollback restored the anti-chatter cooldown that would stop the next
    rollback, one capability cliff would fork branches without end. The scenario
    below is that shape — the checkpoint still contains the breach — and the run
    must terminate with a handful of branches rather than thousands.
    """
    assembly, result = _oscillating(
        tmp_path, cooldown_steps=0, max_rollbacks=3, quality=_flapping_quality()
    )
    forks = [r for r in assembly.session.audit.rows() if r.get("kind") == "branch.fork"]
    assert len(forks) <= 4, f"{len(forks)} branches from one cliff"
    assert len(assembly.session.audit.rows()) < 5_000
    assert result.status in ("halted", "completed")
    assert result.status != "replay_budget_exhausted", (
        "the rollback budget, not the host's loop guard, must be what stops this"
    )


# ---------------------------------------------------------------------------
# The journal is not optional
# ---------------------------------------------------------------------------


def _promote_latch_and_checkpoint(tmp_path, *, audit_path=None, capped=False):
    """A run that ends with every run-scoped bit set, then checkpoints.

    Promotion to ``active`` at step 10, a permanent latch, a non-zero oscillation
    count and ``had_prior_rollback`` — the four things a resume must not forget.
    ``capped`` declares the guardrail ``active`` on an unqualified signal, so every
    build of this configuration draws a preflight cap (to ``guard``, where its verbs
    stay live).
    """
    cfg = config(steps=200)
    if capped:
        cfg["controllers"]["probe_cliff"]["mode"] = ShadowMode.ACTIVE
        cfg["signals"]["probe/quality"]["qualified"] = False
        del cfg["signals"]["probe/quality"]["qualification"]
    cfg["controllers"]["anchor_pi"]["mode"] = ShadowMode.SHADOW
    cfg["controllers"]["probe_cliff"]["halt_patience"] = 1
    cfg["controllers"]["probe_cliff"]["rollback_patience"] = 1
    cfg["controllers"]["probe_cliff"]["halt_max_checks"] = None
    cfg["controllers"]["probe_cliff"]["auto_resume"] = True
    cfg["controllers"]["probe_cliff"]["latch"] = "permanent"
    cfg["rollback"] = {"cooldown_steps": 0, "max_rollbacks": 8}
    host = make_host(
        quality=_flapping_quality(20), checkpoint_dir=tmp_path, auto_checkpoint_every=20
    )
    assembly = build(cfg, host=host, audit_path=audit_path)
    session = assembly.session

    def promote(step, _outcome):
        if step == 10 and session.binding("anchor_pi").mode != ShadowMode.ACTIVE:
            session.set_mode(
                "anchor_pi", ShadowMode.ACTIVE, reason="operator", actor="operator", step=step
            )

    host.run(session, on_step=promote)
    node = assembly.node("probe_cliff")
    assert node.latched and node.oscillations > 0, "the fixture must set the state"
    ckpt = host.save_plant_checkpoint("mid", host.step)
    CheckpointStore(tmp_path).save(session, ckpt_id=ckpt, step=host.step)
    session.audit.close()
    return cfg, ckpt, {
        "mode": session.binding("anchor_pi").mode,
        "latched": node.latched,
        "oscillations": node.oscillations,
        "had_prior_rollback": node.state_dict()["had_prior_rollback"],
    }


def _resume(tmp_path, cfg, ckpt, *, audit_path=None):
    host = make_host(quality=_flapping_quality(20), checkpoint_dir=tmp_path)
    assembly = build(cfg, host=host, audit_path=audit_path)
    host.restore_plant_checkpoint(ckpt)
    CheckpointStore(tmp_path).load(assembly.session, ckpt_id=ckpt)
    node = assembly.node("probe_cliff")
    return {
        "mode": assembly.session.binding("anchor_pi").mode,
        "latched": node.latched,
        "oscillations": node.oscillations,
        "had_prior_rollback": node.state_dict()["had_prior_rollback"],
    }


def test_a_preflight_cap_on_resume_does_not_overwrite_the_journal(tmp_path):
    """The resumed build's preflight cap is a mode change, and mode changes journal
    durably. Journaled before ``adopt_run_state`` read the journal, it would write
    the fresh session's run-scoped state over the journaled one, so a permanent
    latch would come back disarmed and the operator's promotion would revert.
    Consumer: anyone resuming a run whose declarations draw a cap."""
    cfg, ckpt, before = _promote_latch_and_checkpoint(tmp_path, capped=True)
    assert before["latched"] and before["mode"] == ShadowMode.ACTIVE
    assert _resume(tmp_path, cfg, ckpt) == before


# ---------------------------------------------------------------------------
# Durability policy
# ---------------------------------------------------------------------------


def test_the_journal_skips_the_barriers_that_changed_nothing(tmp_path):
    """Run-scoped state changes rarely, so most barriers write nothing at all.

    That is what makes the durability tier cheap — and it only works because the
    payload excludes the audit *seq*, which changes on every barrier. Putting it in
    would make every tick a write, putting the journal's cost back into every
    control point.
    """
    audit = tmp_path / "records.jsonl"
    host = make_host(checkpoint_dir=tmp_path)
    assembly = build(config(steps=120), host=host, audit_path=audit)
    journal = assembly.session.run_journal
    host.run(assembly.session)
    assert journal.skipped > journal.writes * 5, (
        f"{journal.writes} writes against {journal.skipped} skips over 120 barriers"
    )
    assert journal.writes >= 1, "the journal must exist by the end of the run"
