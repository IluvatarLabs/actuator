"""``explain_workflow_dir`` on a workflow qualification that records no verifiable evidence.

The one test writes a qualification document, with its digest beside it, whose evidence
bundle is empty, and checks that explaining it reports "qualification records no verifiable
evidence" as an integrity problem and prints a ``MISMATCH`` line: only positive verification
earns the reassuring line.
"""

from __future__ import annotations

import json
from pathlib import Path

from actuator.audit.evidence import write_with_digest
from actuator.recipes.workflow import explain_workflow_dir


def _write_document(directory: Path, document) -> None:
    directory.mkdir(parents=True, exist_ok=True)  # as run_workflow writes it, digest beside
    write_with_digest(directory / "qualification.json", json.dumps(document).encode())


def test_a_document_recording_no_verifiable_evidence_is_a_mismatch(tmp_path):
    """Only positive verification earns the reassuring line."""
    report = tmp_path / "report"
    empty = {"claim": "workflow qualification", "run_record": None,
             "artifacts": [], "comparison": {}}
    _write_document(report, {
        "schema": "actuator.workflow-qualification.v1", "id": "x",
        "status": "indeterminate", "stages": [], "evidence": empty,
    })
    lines, result = explain_workflow_dir(report)
    assert result["integrity_problems"] == [
        "qualification records no verifiable evidence"
    ]
    assert any("MISMATCH" in line for line in lines)
