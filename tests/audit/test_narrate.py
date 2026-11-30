"""The Narrator compiles a brief that is complete enough to narrate from alone.

It reads the run's verdicts rather than deciding them again, counts a suppressed write as
withheld (the audit-log join a schema reading would get wrong), reports evidence that does
not match its recorded digest, and states in its plain sentences only numbers the receipt
holds.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from actuator.audit.narrate import compile_brief, render_brief_md
from actuator.cli._main import EXIT_OK, main

SAMPLE = Path(__file__).resolve().parents[2] / "docs" / "samples" / "guard-sft"


def test_the_brief_reads_its_verdicts_and_never_recomputes_them(run_dir: Path) -> None:
    """Acceptance verdicts are the contract's; the brief reads them and never decides them.

    The receipt's fixture deliberately carries a verdict (``met: true`` on a
    -0.010 delta inside a 0.03 tolerance) that a naive re-derivation of
    ``delta >= 0`` would flip to MISSED. The brief must report what the run
    adjudicated, not what the Narrator would have decided.
    """
    brief = compile_brief(run_dir)
    gsm = next(p for p in brief.properties if p.probe == "gsm8k-mini")
    assert gsm.verdict == "held", "the brief re-adjudicated a verdict it must only read"
    assert gsm.delta == pytest.approx(-0.01)
    assert gsm.tolerance == pytest.approx(0.03)
    invariant = next(p for p in brief.properties if p.probe == "format-invariants")
    assert (invariant.verdict, invariant.invariant, invariant.steered) == ("MISSED", True, False)
    assert gsm.steered is True, "the held-out split has to be visible in the brief"


def test_a_suppressed_write_is_not_counted_as_one_that_reached_the_plant(
    run_dir: Path,
) -> None:
    """In the audit log, a suppressed write's ``applied`` is the knob's
    unchanged ``current``. Counting rows rather than reading ``suppressed_by``
    would report a fully shadowed loop as an actuating one — which is the single
    most consequential thing a narration could get wrong."""
    brief = compile_brief(run_dir)
    lam = next(k for k in brief.knobs if k.knob == "distill.weight")
    assert lam.applied_writes == 0
    assert lam.shadow_writes == 16
    assert lam.trajectory == (), "a shadowed loop must have an empty trajectory"

    ramp = next(k for k in brief.knobs if k.knob == "optim.max_grad_norm")
    assert ramp.trajectory == ((0, 0.25),)

    withheld = [i for i in brief.interventions if not i.honoured]
    assert all(i.suppressed_by for i in withheld)
    assert brief.counts["applied"] + brief.counts["withheld"] == brief.counts["interventions"]


def test_evidence_mismatches_are_reported_rather_than_assumed_intact(
    run_dir: Path, tmp_path: Path
) -> None:
    document = json.loads((run_dir / "receipt.json").read_text())
    document["evidence"] = [
        {
            "claim": "the controlled run",
            "run_record": {"path": "audit.jsonl", "sha256": "sha256:deadbeef", "size_bytes": 1},
            "artifacts": [],
            "comparison": {},
        }
    ]
    (run_dir / "receipt.json").write_text(json.dumps(document))
    brief = compile_brief(run_dir)
    assert brief.evidence and "audit.jsonl" in brief.evidence[0]
    assert "MISMATCH" in "\n".join(render_brief_md(brief))


def _numbers(sentence: str, *names: str) -> list[float]:
    """The numbers a sentence states, in order, with its names (``gsm8k-mini``) removed."""
    for name in names:
        sentence = sentence.replace(name, "")
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", sentence)]


@pytest.mark.skipif(not SAMPLE.is_dir(), reason="the guard-sft sample run is not part of this tree")
def test_every_number_in_a_plain_sentence_recomputes_from_the_sample_runs_receipt(capsys) -> None:
    """Consumer: the non-technical reader (the web app renders the ``plain``
    list of ``explain --json``). Failure: a sentence states a score, an interval or a
    cost the receipt does not hold, swaps the model's score with the original's, or
    the app is sent other sentences than ``--plain`` prints. The numbers are
    recomputed here from the document: counts as fraction x n, the interval and its
    confidence in points, the cost from the traded block (its wall clock and the controllers'
    writes; the step and token counts are the full report's, not the plain sentence's)."""
    assert main(["explain", str(SAMPLE), "--plain"]) == EXIT_OK
    sentences = capsys.readouterr().out.splitlines()
    assert main(["explain", str(SAMPLE), "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["plain"] == sentences
    receipt = json.loads((SAMPLE / "receipt.json").read_text())
    entries, gate, traded = receipt["preserved"], receipt["ship_gate"], receipt["traded"]
    assert len(sentences) == len(entries) + 2  # one per property, the gate, the cost
    for entry, sentence in zip(entries, sentences):
        stats = entry["statistics"]
        n = stats["n"]
        scores = [n, round(entry["final"] * n), round(entry["reference"] * n)]
        interval = [round(100 * bound, 1) for bound in stats["delta_ci"]]
        # The interval's level is the receipt's `confidence` when it records one, else
        # 1 - alpha; this sample records none.
        level = 100 * stats.get("confidence", 1 - stats["alpha"])
        assert _numbers(sentence, entry["probe"]) == [*scores, level, *interval]
    assert _numbers(sentences[-2], *(check["probe"] for check in gate["checks"])) == []
    writes = sum(knob["applied_writes"] for knob in traded["knobs"])
    cost = [round(traded["wall_clock_seconds"], 1), *([writes] if writes else [])]
    assert _numbers(sentences[-1]) == cost
