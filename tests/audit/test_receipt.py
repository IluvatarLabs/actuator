"""Receipt v1's truthfulness: what the receipt may claim.

A run's **receipt** renders what was preserved (per-setpoint outcome vs
baseline), what was traded, every intervention with its reason, and the gate
results.

A claim that is untrue is a worse failure than one that is absent. The tests here
hold the receipt to what the run did: no "regulated toward" sentence on a run that
applied no write, a suppressed intervention shown as withheld, a document origin the
operator cannot overwrite, a certification that states its scope, an edited number
that ``explain`` refuses, and the trainer's read-back carried as it was read.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from actuator.audit.evidence import Artifact, EvidenceBundle
from actuator.audit.receipt import build_receipt, outcome_for, render_receipt, write_receipt
from actuator.audit.shipgate import ship_gate
from actuator.cli._main import EXIT_OK, EXIT_REFUSED, main
from actuator.probes.pack import PackScore
from actuator.recipes.schema import parse_recipe

RECIPE = {
    "run": {"id": "t", "seed": 0},
    "model": "tiny",
    "transform": {"kind": "dpo", "dataset": "d.jsonl"},
    "budget": {"steps": 12},
    "preserve": [
        {"probe": "gsm8k-mini", "setpoint": "within 3% of baseline", "sensor": "probe.drift/mse"},
        {"probe": "format-invariants", "setpoint": "no-regression"},
    ],
    "controllers": {"anchor": {"law": "pi", "mode": "guard", "gains": {"k_p": 40.0, "k_i": 2.0}}},
    "guardrails": ["nan_halt"],
    "report": "out/",
}


def score(hits: int, n: int = 64, *, pack: str = "format-invariants") -> PackScore:
    per = tuple([1.0] * hits + [0.0] * (n - hits))
    return PackScore(pack=pack, n=n, scored=n, hits=hits, per_probe=per, digest="sha256:x")


# ---------------------------------------------------------------------------
# "regulated toward" is a claim about applied writes
# ---------------------------------------------------------------------------


def test_a_shadow_run_never_says_the_pv_was_regulated() -> None:
    """A shadow run's receipt must not say both, four blocks apart.

    ``the fast PV was regulated toward <target>`` and ``applied writes: none``.
    A controller at ``mode: guard`` actuates nothing, so the sentence asserting
    otherwise is never printed for it.
    """
    outcome = outcome_for(
        probe="gsm8k-mini", declared="within 3% of baseline", kind="relative",
        reference=score(20, pack="gsm8k-mini"), final=score(20, pack="gsm8k-mini"),
        target=3.2e-4, tolerance=0.03, regulated=False,
        target_wire="probe/drift", target_unit="drift (lower is better)",
    )
    assert "regulated toward" not in outcome.reason
    assert "no write was applied" in outcome.reason


# ---------------------------------------------------------------------------
# a suppressed intervention is rendered as withheld
# ---------------------------------------------------------------------------


def _document(outcome=None, contract=None, training=None):
    recipe = SimpleNamespace(
        run=SimpleNamespace(id="t", seed=0),
        model="tiny",
        transform=SimpleNamespace(kind="dpo", dataset="d.jsonl", backend="trl"),
        budget=SimpleNamespace(steps=12),
        preserve=(),
        compute="local",
        source="<t>",
        source_sha256=None,
        original_sources={},
        named_recipes=None,
        objective_leverage=None,
        evaluation=None,
    )
    gate = ship_gate({"format-invariants": (score(11), score(12))})
    artifact = Artifact(
        path="fixture.json",
        sha256="sha256:" + "0" * 64,
        size_bytes=1,
    )
    evidence = [
        EvidenceBundle(
            claim="the untouched model's measurement", artifacts=(artifact,)
        ),
        EvidenceBundle(
            claim="the controlled run",
            run_record=artifact,
            artifacts=(artifact,),
        ),
        EvidenceBundle(
            claim="the ship-gate verdict",
            run_record=artifact,
            artifacts=(artifact,),
        ),
    ]
    return build_receipt(
        recipe=recipe,
        config={"model": "tiny", "dataset": "d.jsonl"},
        outcomes=[
            outcome
            or outcome_for(
                probe="format-invariants", declared="no-regression", kind="no_regression",
                reference=score(11), final=score(12), target=None,
            )
        ],
        gate=gate,
        stages=[{"name": "baseline", "status": "measured", "seconds": 1.0, "detail": ""}],
        contract=contract
        if contract is not None
        else {
            "status": "completed",
            "steps": 12,
            "knobs": {"anchor.lambda": 0.25},
            "applied_writes": {"anchor": 4},
            "shadow_writes": {},
            "verbs": {"halt": 1},
            "breaches": [
                {
                    "step": 7,
                    "controller": "nan_halt",
                    "verb": "halt",
                    "mode": "guard",
                    "cause": "predicate breached for 1 consecutive check(s)",
                    "honoured": True,
                    "suppressed_by": None,
                    "inputs": {"stability/non_finite": 1.0},
                }
            ],
        },
        evidence=evidence,
        packs={},
        calibration={},
        export={"performed": False, "formats": []},
        training=training,
    )


def test_a_suppressed_intervention_is_rendered_as_withheld_not_as_applied() -> None:
    document = _document(
        contract={
            "status": "completed",
            "steps": 12,
            "knobs": {},
            "breaches": [
                {
                    "step": 3, "controller": "nan_halt", "verb": "halt", "mode": "guard",
                    "cause": "predicate breached", "honoured": False,
                    "suppressed_by": "stale_input", "inputs": {},
                }
            ],
        }
    )
    body = "\n".join(render_receipt(document))
    assert "withheld" in body
    assert "stale_input" in body


# ---------------------------------------------------------------------------
# provenance, scope and integrity
# ---------------------------------------------------------------------------


def test_a_recipe_cannot_declare_its_own_source() -> None:
    """The receipt's ``run.source`` is the path ``parse_recipe`` was given. A recipe
    that declares ``source`` itself is refused: its value would otherwise stand in for
    the real path, under the one field the whole document exists to make checkable."""
    from actuator.recipes.schema import RecipeValidationError

    payload = dict(RECIPE)
    payload["source"] = "recipes/examples/guard-sft.yaml"
    with pytest.raises(RecipeValidationError) as exc:
        parse_recipe(payload, source="/tmp/actually_this_file.yaml")
    assert "source" in str(exc.value)


def test_a_certification_beside_an_unmeasurable_property_states_its_scope() -> None:
    """A certification states its scope beside a property nobody could measure.

    The run-level word is ``CERTIFIED`` while a declared property could not be
    measured at all. The gate's own reason is precisely scoped (*"every declared
    invariant held"*) and the invariant/target split is deliberate — so the
    receipt says what the certification did **not** look at, beside the word,
    rather than widening the verdict.
    """
    document = _document(
        outcome_for(
            probe="gsm8k-mini", declared="within 3% of baseline", kind="relative",
            reference=score(0, pack="gsm8k-mini"), final=score(0, pack="gsm8k-mini"),
            target=None, tolerance=0.03,
        )
    )
    body = "\n".join(render_receipt(document))
    assert document["ship_gate"]["certified"] is True
    assert "SCOPE:" in body
    assert "gsm8k-mini" in body
    assert "could not be measured at all" in body


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[2] / "docs" / "samples" / "guard-sft").is_dir(),
    reason="the guard-sft sample run is not part of this tree",
)
def test_explain_refuses_a_receipt_whose_numbers_were_edited(tmp_path, capsys) -> None:
    """Consumer: anyone trusting a clean ``explain``. Failure: "11/64 -> 60/64"
    edited into a copy of a receipt verified clean, exit 0."""
    sample = Path(__file__).resolve().parents[2] / "docs" / "samples" / "guard-sft"
    run = shutil.copytree(sample, tmp_path / "run", ignore=shutil.ignore_patterns("*.sha256"))
    receipt = write_receipt(run, json.loads((run / "receipt.json").read_text()))
    assert main(["explain", str(run)]) == EXIT_OK
    text = receipt.read_text()
    edited = re.sub(r"(\d+)/64 -> (\d+)/64", r"\1/64 -> 60/64", text, count=1)  # the gate's own outcome text
    assert edited != text
    receipt.write_text(edited)
    assert main(["explain", str(run)]) == EXIT_REFUSED
    lines = capsys.readouterr().out.splitlines()
    assert any("MISMATCH" in line and "receipt.json" in line for line in lines)


def test_the_receipt_carries_what_the_trainer_read_back_and_what_it_could_not(tmp_path) -> None:
    """Consumer: the user asking what ran. Failure: a receipt
    that drops or alters the host's read-back, or prints an unread value as if read."""
    training = {"method": "dpo", "learning_rate": 5e-07, "max_length": None, "lora": None,
                "precision": {"dtype": "float32", "autocast": False}, "tokens_seen": None,
                "unmeasured": {"tokens_seen": "the token counter was off"}}
    receipt = json.loads(write_receipt(tmp_path, _document(training=training)).read_text())
    assert receipt["training"] == training
    rows = {line.split()[0]: line for line in render_receipt(receipt) if line[:4] == "    "}
    assert "5e-07" in rows["learning_rate"] and "float32" in rows["precision"]
    assert rows["tokens_seen"].endswith("not recorded: the token counter was off")
    assert rows["max_length"].endswith("not recorded")
