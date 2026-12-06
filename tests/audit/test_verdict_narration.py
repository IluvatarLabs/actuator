"""Honest SFT narration, advisory vs strict ship-gate, and decoupled audit receipts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from actuator.audit.log import (
    AUDIT_CHAIN_GENESIS,
    _audit_digest,
    read_audit_log,
    verify_audit_chain,
)
from actuator.audit.narrate import (
    compile_brief,
    heldout_outcome,
    plain_gate,
    plain_heldout,
    render_receipt_plain,
)
from actuator.audit.receipt import build_receipt, render_receipt, write_receipt
from actuator.audit.receipt import heldout_outcome as receipt_heldout_outcome
from actuator.audit.shipgate import ship_gate
from actuator.eval.heldout import HeldoutScore, block


def _recipe() -> SimpleNamespace:
    return SimpleNamespace(
        run=SimpleNamespace(id="honest-sft", seed=0),
        model="Qwen/Qwen3-4B",
        transform=SimpleNamespace(kind="sft", dataset="data/train.jsonl", backend="trl"),
        budget=SimpleNamespace(steps=20),
        preserve=(),
        compute="local",
        source="recipe.yaml",
        source_sha256=None,
        original_sources={},
        named_recipes=None,
        objective_leverage=None,
        evaluation=None,
    )


def test_honest_sft_narration_distinguishes_nll_from_generation_sanity() -> None:
    base_vals = tuple([2.0] * 40)
    better_vals = tuple([1.2] * 40)

    # 1. NLL improved + clean greedy replies -> states token-fit (NLL) AND clean replies,
    #    explicitly noting NLL is not open-ended answer quality.
    clean_base = HeldoutScore("nll", base_vals, ("Paris.", "Four.", "Yes."), answers_eos=(True, True, True))
    clean_trained = HeldoutScore("nll", better_vals, ("Paris.", "Four.", "Yes."), answers_eos=(True, True, True))
    gate_ok = ship_gate({"heldout": (clean_base, clean_trained)})
    blk_ok = block(clean_base, clean_trained, verdict=gate_ok.checks[0].verdict, shown=[])
    assert heldout_outcome(blk_ok) == "better"
    sentence_ok = plain_heldout(blk_ok)
    assert "token-fit (NLL)" in sentence_ok
    assert "without repetition loops" in sentence_ok
    assert "not open-ended answer quality" in sentence_ok

    # 2. NLL improved + greedy replies NOT checked -> explicitly states greedy replies not checked.
    unchecked_base = HeldoutScore("nll", base_vals)
    unchecked_trained = HeldoutScore("nll", better_vals)
    gate_un = ship_gate({"heldout": (unchecked_base, unchecked_trained)})
    blk_un = block(unchecked_base, unchecked_trained, verdict=gate_un.checks[0].verdict, shown=[])
    sentence_un = plain_heldout(blk_un)
    assert "greedy replies were not checked" in sentence_un

    # 3. NLL improved + every trained greedy reply loops -> NEVER claims improvement!
    looping = HeldoutScore(
        "nll",
        better_vals,
        ("Paris is the capital. " * 100, "Four is the answer. " * 100, "Yes, it is. " * 100),
        answers_eos=(False, False, False),
    )
    gate_warn = ship_gate({"heldout": (clean_base, looping)})
    assert gate_warn.status == "generation_warning"
    assert gate_warn.certified is False
    blk_warn = block(clean_base, looping, verdict=gate_warn.checks[0].verdict, shown=[])
    assert heldout_outcome(blk_warn) == "generation_warning"
    sentence_warn = plain_heldout(blk_warn)
    assert "failed sanity checks" in sentence_warn
    assert "do not treat this as an improvement" in sentence_warn

    # 4. NLL trap (110 tiny wins + 90 +5.0 blow-ups) -> reported as real regression!
    trap_base = HeldoutScore("nll", tuple([2.0] * 200))
    trap_trained = HeldoutScore("nll", tuple([1.999] * 110 + [7.0] * 90))
    gate_trap = ship_gate({"heldout": (trap_base, trap_trained)})
    blk_trap = block(trap_base, trap_trained, verdict=gate_trap.checks[0].verdict, shown=[])
    assert heldout_outcome(blk_trap) == "worse"
    assert "regression" in plain_heldout(blk_trap)


def test_receipt_and_brief_work_with_control_omitted_and_optional_canary_judge(tmp_path: Path) -> None:
    base = HeldoutScore(
        "nll", tuple([2.0] * 20), ("Hello.", "Hi there.", "Good day."), answers_eos=(True,) * 3
    )
    looping = HeldoutScore(
        "nll",
        tuple([1.0] * 20),
        ("repeat this phrase " * 80, "say it again " * 80, "and once more " * 80),
        answers_eos=(False,) * 3,
    )

    gate = ship_gate({"heldout": (base, looping)}, strict_gate=False)
    assert gate.status == "generation_warning"
    assert gate.blocks_export is False
    assert gate.certified is False

    blk = block(base, looping, verdict=gate.checks[0].verdict, shown=[])
    doc = build_receipt(
        recipe=_recipe(),
        config={"model": "Qwen/Qwen3-4B"},
        outcomes=[receipt_heldout_outcome(declared="no-regression", kind="no_regression", check=gate.checks[0])],
        gate=gate,
        stages=[{"name": "train", "status": "ok", "seconds": 3.2, "detail": "20 steps"}],
        contract=None,
        evidence=[],
        export={"performed": True, "formats": ["adapter"]},
        heldout=blk,
        canary={
            "original": {"n": 48, "hits": 44, "fraction": 44 / 48},
            "trained": {"n": 48, "hits": 39, "fraction": 39 / 48},
            "delta": -5 / 48,
            "summary": "Your task improved, but general instruction-following dropped -10.4% (44/48 -> 39/48).",
        },
        judge={
            "model": "gpt-4o-mini",
            "n": 10,
            "wins": 7,
            "losses": 1,
            "ties": 2,
            "inconsistent_pairs": 1,
            "consistency_rate": 0.9,
            "verdict": "improved",
        },
    )
    assert doc["control"] == "omitted"
    assert doc["contract"] is None

    rendered = "\n".join(render_receipt(doc))
    assert "GENERATION_WARNING" in rendered
    assert "GENERAL CAPABILITY CANARY" in rendered
    assert "PAIRWISE LLM JUDGE" in rendered
    assert "generation sanity" in rendered

    plain = render_receipt_plain(doc)
    assert any("failed sanity checks" in line for line in plain)
    assert any("general instruction-following dropped" in line for line in plain)
    assert any("Pairwise LLM judge" in line for line in plain)
    assert "not certified" in plain_gate(doc)
    assert "advisory mode" in plain_gate(doc)

    # Write and compile brief cleanly from receipt.json alone (no audit log required).
    write_receipt(tmp_path, doc)
    brief = compile_brief(tmp_path)
    assert brief.run.control == "omitted"
    assert brief.notes == ()
    assert brief.heldout is not None
    assert brief.heldout["outcome"] == "generation_warning"


def test_decoupled_audit_log_chain_verification(tmp_path: Path) -> None:
    row0_unsigned = {"type": "note", "seq": 0, "step": 0, "kind": "run.start", "audit_chain": {"v": 1, "prev": AUDIT_CHAIN_GENESIS}}
    h0 = _audit_digest(row0_unsigned)
    row0 = {**row0_unsigned, "audit_chain": {**row0_unsigned["audit_chain"], "sha256": h0}}

    row1_unsigned = {"type": "note", "seq": 1, "step": 1, "kind": "run.end", "audit_chain": {"v": 1, "prev": h0}}
    h1 = _audit_digest(row1_unsigned)
    row1 = {**row1_unsigned, "audit_chain": {**row1_unsigned["audit_chain"], "sha256": h1}}

    log_path = tmp_path / "audit.jsonl"
    log_path.write_text(json.dumps(row0) + "\n" + json.dumps(row1) + "\n", encoding="utf-8")

    result = read_audit_log(log_path)
    assert result.chain.status == "verified"
    assert result.chain.chained_rows == 2
    assert result.chain.problems == ()
    assert verify_audit_chain([row0, {**row1, "step": 999}]).status == "invalid"


def test_partial_eos_never_claims_all_stopped_and_render_account_shows_canary(tmp_path: Path) -> None:
    from actuator.cli._render import render_account

    base_vals = tuple([2.0] * 40)
    better_vals = tuple([1.2] * 40)

    # 3 of 5 trained replies hit EOS (sanity passes because base also had 3/5),
    # narration MUST report "3 of 5" and NEVER "all 5".
    base_3 = HeldoutScore(
        "nll",
        base_vals,
        ("a", "b", "c", "d", "e"),
        answers_eos=(True, True, True, False, False),
    )
    trained_3 = HeldoutScore(
        "nll",
        better_vals,
        ("a", "b", "c", "d", "e"),
        answers_eos=(True, True, True, False, False),
    )
    gate_3 = ship_gate({"heldout": (base_3, trained_3)})
    blk_3 = block(base_3, trained_3, verdict=gate_3.checks[0].verdict, shown=[])
    text_3 = plain_heldout(blk_3)
    assert "3 of 5 checked greedy replies stopped cleanly without repetition loops" in text_3
    assert "all 5" not in text_3

    # 1 of 5 trained replies hit EOS (base also 1/5 -> passes sanity), MUST say "1 of 5".
    base_1 = HeldoutScore(
        "nll",
        base_vals,
        ("a", "b", "c", "d", "e"),
        answers_eos=(True, False, False, False, False),
    )
    trained_1 = HeldoutScore(
        "nll",
        better_vals,
        ("a", "b", "c", "d", "e"),
        answers_eos=(True, False, False, False, False),
    )
    gate_1 = ship_gate({"heldout": (base_1, trained_1)})
    blk_1 = block(base_1, trained_1, verdict=gate_1.checks[0].verdict, shown=[])
    text_1 = plain_heldout(blk_1)
    assert "1 of 5 checked greedy replies stopped cleanly without repetition loops" in text_1
    assert "all 5" not in text_1

    # All 5 stopped with 0 loops -> says "all 5".
    base_5 = HeldoutScore("nll", base_vals, ("a",) * 5, answers_eos=(True,) * 5)
    trained_5 = HeldoutScore("nll", better_vals, ("a",) * 5, answers_eos=(True,) * 5)
    gate_5 = ship_gate({"heldout": (base_5, trained_5)})
    blk_5 = block(base_5, trained_5, verdict=gate_5.checks[0].verdict, shown=[])
    assert "all 5 checked greedy replies stopped cleanly without repetition loops" in plain_heldout(blk_5)

    # render_account surfaces the 1-line canary result at end of run.
    doc = {
        "ship_gate": {"status": "certified"},
        "preserved": [],
        "heldout": blk_5,
        "export": {"performed": True, "formats": ["adapter"], "path": str(tmp_path / "export-adapter")},
        "canary": {
            "original": {"n": 48, "hits": 44, "fraction": 44 / 48},
            "trained": {"n": 48, "hits": 43, "fraction": 43 / 48},
            "delta": -1 / 48,
            "summary": "General instruction-following canary held at 43/48 (vs 44/48 original).",
        },
    }
    account = "\n".join(render_account(doc, tmp_path, typed_flags=True))
    assert "Canary" in account
    assert "43/48" in account
