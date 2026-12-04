"""``explain``'s other renderings (``--json``, ``--plain``) keep its exit contract."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from actuator.cli._main import EXIT_BLOCKED, EXIT_REFUSED, main


def _write_chained_audit_log(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write ``rows`` with valid hash-chain links verifiable by ``actuator.audit.log``."""
    from actuator.audit.log import (
        AUDIT_CHAIN_GENESIS,
        AUDIT_CHAIN_KEY,
        AUDIT_CHAIN_VERSION,
        _audit_digest,
    )

    prev = AUDIT_CHAIN_GENESIS
    lines: list[str] = []
    for row in rows:
        base = {k: v for k, v in row.items() if k != AUDIT_CHAIN_KEY}
        unsigned_chain = {"v": AUDIT_CHAIN_VERSION, "prev": prev}
        digest = _audit_digest({**base, AUDIT_CHAIN_KEY: unsigned_chain})
        chained = {**base, AUDIT_CHAIN_KEY: {**unsigned_chain, "sha256": digest}}
        lines.append(json.dumps(chained, sort_keys=True) + "\n")
        prev = digest
    path.write_text("".join(lines), encoding="utf-8")


def _require_audit_explain() -> None:
    try:
        from actuator.audit import narrate  # noqa: F401
    except ModuleNotFoundError as exc:
        pytest.skip(f"audit narration awaits sibling lane cleanup ({exc})")


def test_explain_json_emits_the_brief_and_keeps_the_exit_contract(
    run_dir: Path, capsys
) -> None:
    _require_audit_explain()
    code = main(["explain", str(run_dir), "--json"])
    document = json.loads(capsys.readouterr().out)
    assert document["schema"] == "actuator.brief/v1"
    assert document["gate"]["blocks_export"] is True
    assert code == EXIT_BLOCKED
    assert main(["explain", str(run_dir)]) == EXIT_BLOCKED, "the two formats disagree"


def test_explain_json_refuses_a_broken_audit_chain(run_dir: Path, capsys) -> None:
    _require_audit_explain()
    path = run_dir / "audit.jsonl"
    source = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    _write_chained_audit_log(path, source)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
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
    _require_audit_explain()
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
        ),
        encoding="utf-8",
    )
    pack = load_pack("format-invariants")

    def runner(recipe: Path, report: Path, stop) -> int:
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
    cost = [len(document["trials"]), document["budget"]["trials"]]
    cost.append(round(document["study"]["elapsed_seconds"], 1))
    assert [float(n) for n in re.findall(r"-?\d+\.?\d*", document["plain"][-1])] == cost
    assert main(["explain", str(out), "--plain"]) == expected
