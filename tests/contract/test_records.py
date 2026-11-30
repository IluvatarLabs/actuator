"""AHC — the DecisionRecord, the append-only log, and the audit tree.

One record per sense->decide->actuate cycle, with the four things Interactive
Training 2's ``action_result`` (``yuntian-group/interactive-training``, tag
``v2.0.2``) and Composer's ``Trace`` both lack: the *inputs* the controller
saw, their staleness, the staging provenance, and the suppression cause.
"""

from __future__ import annotations

import json

from actuator.contract.knobs import WriteProvenance
from actuator.contract.records import (
    AUDIT_CHAIN_GENESIS,
    AuditLog,
    DecisionRecord,
    JsonlWriter,
    RecordInput,
    read_audit_log,
)


def _record(**kw):
    base = {
        "run_id": "run",
        "branch_id": "main",
        "step_decided": 12873,
        "controller_id": "kl_pi",
        "controller_version": "1.0",
        "mode": "active",
        "inputs": (RecordInput("loss/kl", 0.041, 12873, 0),),
        "internal": {"error": 0.011, "integrator": 0.34},
        "writes": (
            WriteProvenance(
                knob="loss.kl_weight",
                controller="kl_pi",
                current=0.12,
                requested=0.19,
                slewed=0.17,
                clamped=0.17,
                applied=0.17,
            ),
        ),
        "verbs": (),
        "cause": "kl above setpoint band 3 consecutive ticks",
    }
    base.update(kw)
    return DecisionRecord(**base)


# ---------------------------------------------------------------------------
# Append-only log with monotone seq
# ---------------------------------------------------------------------------


def test_every_persisted_audit_row_is_hash_chained_and_recomputes(tmp_path):
    """The audit chain covers the append-only stream, not only decisions.

    Outcomes and causal notes are rows in the same record: excluding either lets
    an editor remove a confirmation or a branch fork without breaking the chain.
    """
    path = tmp_path / "records.jsonl"
    log = AuditLog(run_id="run", writer=JsonlWriter(path))
    log.note("run.start", {}, step=0)
    seq = log.append(_record()).seq
    log.fork("rollback", step=1)
    log.patch_outcome(seq, applied_at_step=2, confirmed="host", after_events=[])
    log.close()

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["audit_chain"]["prev"] == AUDIT_CHAIN_GENESIS
    assert [row["audit_chain"]["prev"] for row in rows[1:]] == [
        row["audit_chain"]["sha256"] for row in rows[:-1]
    ]
    assert any(row.get("kind") == "branch.fork" for row in rows)
    result = read_audit_log(path)
    assert result.chain.status == "verified"
    assert result.chain.chained_rows == result.chain.total_rows == 4
    assert result.chain.problems == ()
