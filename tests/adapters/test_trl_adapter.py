"""The TRL adapter's own tests: what the conformance battery cannot see.

The conformance battery proves the adapter satisfies the *contract*. This file
pins what the battery cannot see:

1. a clean completion must not report as a halt;
2. the contract's step accounting must line up with ``global_step``, which
   transformers increments *before* ``on_step_end``;
3. an armed guardrail must stop the breaching update from **applying**, not only
   stop the run afterwards (without prevention an armed run ends with 27/27
   parameter tensors NaN);
4. a recipe's local dataset is read from disk or refused, never looked up.

The first three load a real (tiny) model; everything here is marked ``trl``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("trl")

from actuator.adapters.trl.conformance import (
    conformance_recipe,
    make_conformance_host,
)
from actuator.contract import build

pytestmark = pytest.mark.trl

STEPS = 40


def _run(steps=STEPS, **kw):
    host = make_conformance_host(**kw)
    assembly = build(conformance_recipe(steps), host=host)
    result = host.advance(assembly.session)
    return host, assembly, result


# ---------------------------------------------------------------------------
# The halt-status collision
# ---------------------------------------------------------------------------


def test_a_clean_completion_is_not_reported_as_a_halt():
    """A run that finishes normally must not report ``status: halted``.

    ``control.should_training_stop`` is **also** raised by transformers' own
    ``DefaultFlowCallback`` when ``global_step >= max_steps``
    (``trainer_callback.py:592-593``), so reading that flag would make every run
    that simply reached the end of its budget
    claim a guardrail had stopped it. A receipt that says a guardrail fired when
    none did is a lying record, so the status is keyed
    on ``outcome.halt`` — a verb *we* emitted.
    """
    _host, assembly, result = _run()
    assert result.status == "completed", "a run that reached its budget is not a halt"
    assert result.halted_at is None
    halts = [
        v for r in assembly.session.audit.records() for v in r.verbs if v.kind == "halt"
    ]
    assert halts == [], "nothing should have emitted a halt on a clean run"


# ---------------------------------------------------------------------------
# The one-step phase offset
# ---------------------------------------------------------------------------


def test_phase_boundaries_land_where_the_budget_says_against_a_real_trainer():
    """The regression a one-step offset causes.

    Phase boundaries are *fractions of the StepBudget*, so a host that is 1-based
    against a 0-based budget puts every phase-scoped ownership window one step late
    — and phase-scoped ownership is what decides which controller may write the
    knob. Measured against the real trainer, not asserted in the
    abstract.
    """
    host, assembly, _result = _run(steps=STEPS)
    phases = assembly.phases
    observed = {t["step"]: t["phase"] for t in host._result.trace}
    assert observed, "the trace is empty"
    for step, phase in observed.items():
        assert phase == phases.step(step), (
            f"step {step} reported phase {phase!r}, budget says {phases.step(step)!r}"
        )
    # and the handoff really happens inside this run
    assert len(set(observed.values())) > 1, "a full-budget run must change phase"


# ---------------------------------------------------------------------------
# Prevention
# ---------------------------------------------------------------------------


import tempfile

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from actuator.adapters.trl.attach import attach
from actuator.adapters.trl.conformance import CONFORMANCE_MODEL
from actuator.recipes.presets import apply_presets


def _sft_trainer(*, steps=8, fault_at=None, **config):
    """A stock SFTTrainer, optionally poisoning one step's loss with ``nan``."""
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(CONFORMANCE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(CONFORMANCE_MODEL)
    dataset = Dataset.from_dict(
        {"text": [f"sample {i} of tiny text with some words" for i in range(128)]}
    )
    args = SFTConfig(
        output_dir=tempfile.mkdtemp(prefix="actuator-adapter-"),
        per_device_train_batch_size=2,
        max_length=24,
        max_steps=steps,
        learning_rate=5e-3,
        logging_steps=1_000_000,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        **config,
    )

    class _Poisoned(SFTTrainer):
        fault_at = None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            out = super().compute_loss(
                model, inputs, return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
            loss, extras = (out[0], out[1:]) if isinstance(out, tuple) else (out, ())
            if self.fault_at is not None and int(self.state.global_step) == self.fault_at:
                loss = loss * float("nan")
            return (loss, *extras) if extras else loss

    trainer = _Poisoned(
        model=model, args=args, train_dataset=dataset, processing_class=tok
    )
    trainer.fault_at = fault_at
    return trainer


def _nan_recipe(steps, *, mode):
    base = {
        "run": {"id": f"prevention-{mode}"},
        "budget": {"total_optimizer_steps": steps},
        "signals": {},
        "knobs": {},
        "controllers": {},
    }
    merged = apply_presets(base, ["nan_halt"])
    merged["controllers"]["nan_halt"]["mode"] = mode
    return merged


def _all_finite(trainer) -> bool:
    return all(bool(torch.isfinite(p.detach()).all()) for p in trainer.model.parameters())


def test_an_armed_guardrail_prevents_the_breaching_update_from_applying(tmp_path):
    """The guard path stops the step *happening*, not just the run continuing.

    ``on_step_end`` — where the ladder decides — runs after ``optimizer.step()``,
    so the halt it emits cannot un-apply the update that just landed: without
    prevention, an armed ``nan_halt`` run on the shipped demo finishes with 27 of 27
    parameter tensors NaN. Prevention runs at ``on_pre_optimizer_step``, the last
    event before ``self.optimizer.step()`` (``trainer.py:1784`` then ``:1785``,
    unconditional and with no flag in between), and neutralises the gradients so
    the breaching update does not land.
    """
    trainer = _sft_trainer(steps=8, fault_at=4)
    run = attach(trainer, _nan_recipe(8, mode="guard"), audit_path=tmp_path / "a.jsonl")
    with run:
        result = run.train()

    assert result.status == "halted" and result.halted_at == 4
    assert _all_finite(trainer), "the breaching update reached the weights"

    interlock = run.receipt()["interlock"]
    assert interlock["armed"] is True
    assert interlock["signal"] == "stability/non_finite"
    assert interlock["breaches"] == 1 and interlock["prevented"] == 1
    assert interlock["breaching_update_applied"] is False


# ---------------------------------------------------------------------------
# A recipe's local dataset is read from disk or refused, never looked up
# ---------------------------------------------------------------------------


def test_a_local_dataset_that_is_not_on_disk_is_refused_never_looked_up(
    tmp_path, monkeypatch, capsys
):
    """Consumer: anyone running a recipe from outside the repository. Failure: a
    recipe invoked by absolute path from another directory resolving its relative
    dataset against that directory, finding nothing, and falling through to a Hub
    lookup instead of training on the declared file. Relative paths resolve from
    the working directory, so the run must be refused before the reference is
    paid for, naming the path it looked at; the
    positive path (the same recipe from the repository root trains on the file)
    is ``test_appliance_e2e.py``'s ``guard_sft_run``.
    """
    from pathlib import Path

    from actuator.cli import main

    root = Path(__file__).resolve().parents[2]
    here = tmp_path.resolve()
    monkeypatch.chdir(here)
    recipe = root / "recipes" / "examples" / "guard-sft.yaml"

    assert main(["run", str(recipe), "--out", str(here / "out")]) == 2
    said = "".join(capsys.readouterr())
    assert str(here / "examples" / "data" / "tiny-sft.jsonl") in said
    assert not (here / "out").exists(), "refused before any run directory or reference"

    missing = here / "missing.yaml"
    missing.write_text(
        recipe.read_text().replace("examples/data/tiny-sft.jsonl", "./nope.jsonl")
    )
    assert main(["run", str(missing), "--out", str(here / "out")]) == 2
    assert str(here / "nope.jsonl") in "".join(capsys.readouterr())
    assert not (here / "out").exists()
