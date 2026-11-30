"""``explain``'s other renderings (``--json``, ``--plain``) keep its exit contract.

``tests/cli/test_exit_codes.py`` owns the exit-code scheme; this file owns these
surfaces.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from actuator.cli._main import EXIT_BLOCKED, EXIT_REFUSED, main

# ---------------------------------------------------------------------------
# explain --json and --plain
# ---------------------------------------------------------------------------


def test_explain_json_emits_the_brief_and_keeps_the_exit_contract(
    run_dir: Path, capsys
) -> None:
    """A pipeline that switched to --json and started reading a blocked gate as
    success would be treating the machine format as though it meant something
    different from the human one."""
    code = main(["explain", str(run_dir), "--json"])
    document = json.loads(capsys.readouterr().out)
    assert document["schema"] == "actuator.brief/v1"
    assert document["gate"]["blocks_export"] is True
    assert code == EXIT_BLOCKED
    assert main(["explain", str(run_dir)]) == EXIT_BLOCKED, "the two formats disagree"


def test_explain_json_refuses_a_broken_audit_chain(run_dir: Path, capsys) -> None:
    from actuator.contract.records import JsonlWriter

    path = run_dir / "audit.jsonl"
    source = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("", encoding="utf-8")
    writer = JsonlWriter(path)
    for row in source:
        writer.write(row)
    writer.close()

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[2]["cause"] = "edited"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert main(["explain", str(run_dir), "--json"]) == EXIT_REFUSED
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert document["audit_chain"]["status"] == "invalid"
    assert "integrity" in captured.err.lower()


def test_explain_reads_a_finished_search_by_its_own_exit_contract(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Consumer: the web app's explain for a search job. Failure: a finished
    search explained as an Actuator defect (exit 3) instead of by its status."""
    pytest.importorskip("optuna")
    import yaml

    from actuator.audit.evidence import EvidenceBundle
    from actuator.audit.receipt import RECEIPT_SCHEMA, write_receipt
    from actuator.probes import load_pack
    from actuator.search.cli import exit_code
    from actuator.search.driver import run_search
    from actuator.search.selection import FINAL_CLAIM

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "base": "recipes/examples/guard-sft.yaml",
                "space": {"budget.steps": {"choices": [3, 7]}},
                "objective": {"probe": "format-invariants"},
                "budget": {"trials": 2},
            }
        )
    )
    pack = load_pack("format-invariants")

    def runner(recipe: Path, report: Path, stop) -> int:  # stands in for `actuator run`
        final = pack.score([""] * len(pack.prompts)).as_dict()
        bundle = EvidenceBundle(claim=FINAL_CLAIM, comparison={"final": {pack.name: final}})
        write_receipt(report, {"schema": RECEIPT_SCHEMA, "evidence": [bundle.as_dict()]})
        return 0

    out = tmp_path / "search"
    expected = exit_code(run_search(spec, out, trial_runner=runner))
    capsys.readouterr()

    assert main(["explain", str(out)]) == expected
    capsys.readouterr()
    assert main(["explain", str(out), "--json"]) == expected
    document = json.loads(capsys.readouterr().out)
    assert document["schema"] == "actuator.search/v1"
    # The plain cost sentence states the document's own numbers (no run was chosen
    # here, so there is no property sentence).
    cost = [len(document["trials"]), document["budget"]["trials"]]
    cost.append(round(document["study"]["elapsed_seconds"], 1))
    assert [float(n) for n in re.findall(r"-?\d+\.?\d*", document["plain"][-1])] == cost
    assert main(["explain", str(out), "--plain"]) == expected
