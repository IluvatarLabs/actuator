"""A certified receipt is backed by complete, recomputable evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from actuator.audit.evidence import EvidenceBundle, bundle_for
from actuator.audit.receipt import ReceiptError, build_receipt
from actuator.audit.shipgate import ship_gate
from actuator.probes.pack import PackScore
from actuator.recipes.compile import compile_recipe
from actuator.recipes.schema import parse_recipe


def _score(hits: int) -> PackScore:
    """Eight probes: a reference of 6 hits can fall far enough to be significant (losing all 6
    has one-sided p = 0.5**6 < 0.05), so an unchanged score certifies rather than reading
    ``indeterminate``, the shipped rule for a check that could not fail (``shipgate.py``)."""
    return PackScore(
        pack="format-invariants",
        n=8,
        scored=8,
        hits=hits,
        per_probe=(1.0,) * hits + (0.0,) * (8 - hits),
        digest="sha256:test",
    )


def _compiled():
    return compile_recipe(
        parse_recipe(
            {
                "run": {"id": "evidence-completeness", "seed": 0},
                "model": "tiny",
                "transform": {"kind": "sft", "dataset": "d.jsonl"},
                "budget": {"steps": 2},
                "preserve": [
                    {"probe": "format-invariants", "setpoint": "no-regression"}
                ],
                "guardrails": ["nan_halt"],
                "report": "out/",
            },
            source="<evidence-completeness>",
        )
    )


def _complete_evidence(root: Path) -> list[EvidenceBundle]:
    paths = {
        "reference": root / "reference.json",
        "audit": root / "audit.jsonl",
        "contract": root / "contract-receipt.txt",
        "final": root / "final-completions.json",
    }
    for name, path in paths.items():
        path.write_text(name, encoding="utf-8")
    return [
        bundle_for(
            "the untouched model's measurement",
            root=root,
            artifacts=[paths["reference"]],
        ),
        bundle_for(
            "the controlled run",
            root=root,
            run_record=paths["audit"],
            artifacts=[paths["contract"]],
        ),
        bundle_for(
            "the ship-gate verdict",
            root=root,
            run_record=paths["audit"],
            artifacts=[paths["final"]],
        ),
    ]


def _receipt(*, gate, evidence: list[EvidenceBundle]):
    return build_receipt(
        compiled=_compiled(),
        outcomes=[],
        gate=gate,
        stages=[],
        contract={"status": "completed"},  # a controlled run: None means control omitted
        evidence=evidence,
        packs={},
        calibration={},
        export={"performed": False, "formats": []},
    )


@pytest.mark.parametrize(
    ("claim", "bundle"),
    [
        (
            "the untouched model's measurement",
            EvidenceBundle(claim="the untouched model's measurement"),
        ),
        (
            "the controlled run",
            EvidenceBundle(claim="the controlled run"),
        ),
        (
            "the ship-gate verdict",
            EvidenceBundle(claim="the ship-gate verdict"),
        ),
    ],
)
def test_a_certified_receipt_refuses_required_claims_without_recomputable_files(
    claim: str, bundle: EvidenceBundle, tmp_path: Path
) -> None:
    evidence = _complete_evidence(tmp_path)
    evidence = [bundle if item.claim == claim else item for item in evidence]
    with pytest.raises(ReceiptError) as exc:
        _receipt(
            gate=ship_gate({"format-invariants": (_score(6), _score(6))}),
            evidence=evidence,
        )
    assert claim in str(exc.value)
