#!/usr/bin/env python
"""Anchored DPO: lambda * L_anchor inside TRL's loss, under contract, with a receipt.

This is the **anchor tier**. Unlike ``guard_my_run.py`` it needs one class —
:class:`~actuator.adapters.trl.trainers.ActuatorDPOTrainer` — because there is no
callback event between ``compute_loss`` and ``accelerator.backward``, so an
additive *differentiated* term cannot be introduced from a callback at all. The
subclass overrides exactly one method and adds the term to the tensor TRL returns,
which is what keeps it to a **single backward**::

    trainer = ActuatorDPOTrainer(..., anchor_probes=probes, anchor_lambda=0.25)
    run = attach(trainer, RECIPE, signals={"probe/drift": anchor_drift_signal(trainer)})
    run.train()

What the run shows, in one CPU run:

  MEASURE    every step, the frozen reference's probe hidden states are compared
             with the policy's. The comparison is ``mse``, and it is the same tensor
             that becomes the loss term, so the number in the receipt and the
             number in the gradient are the same number.
  SHADOW     a PI controller on ``anchor.lambda`` runs the full pipeline and
             records what it would have written. The plant never feels it.
  PROMOTE    mid-run an operator moves the PI shadow -> guard. The move is audited
             and the rung is journaled beside the audit log so a resume cannot
             silently undo it. The controller's memory is **not** reset on this
             move, and this script prints ``memory reset  False``: ``host.py``
             resets only on promotion into ``active``, since guard still
             suppresses every write and a controller that has actuated nothing
             has nothing to unwind.
  CAP        guard is the **top rung this run can reach**, and the reason is
             structural rather than something this run demonstrates: ``probe/drift``
             is declared unqualified, and an unqualified sensor may not authorize
             steering, so an ``active`` binding would be capped at guard by
             preflight. This run never asks — it declares ``shadow`` and is
             promoted to ``guard`` — so its writes are suppressed by ``guard_mode``
             and the receipt's ``capped`` field is legitimately **empty**. Two
             different mechanisms with the same effect; the receipt names the one
             that actually fired.

Run:  python examples/anchored_dpo.py
Out:  examples/out/anchored_dpo.jsonl   (append-only audit, gitignored)
      a receipt on stdout

**This is a plumbing demonstration and nothing else.** The model is a 2.4M-parameter
test fixture and the preference pairs are generated strings. No claim is made — here,
in the output, or anywhere in this file — about what an anchor preserves, how well
the loop regulates, or how any of it compares to any alternative. The subject under
test is that the term reaches the gradient, that lambda is a contract-owned knob,
and that the audit describes both truthfully.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from actuator.adapters.trl import attach, format_receipt
from actuator.adapters.trl.trainers import (
    ActuatorDPOTrainer,
    AnchorProbes,
    anchor_drift_signal,
)
from actuator.contract import ShadowMode

OUT_DIR = Path(__file__).resolve().parent / "out"
AUDIT_PATH = OUT_DIR / "anchored_dpo.jsonl"

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
STEPS = 60
PROMOTE_AT = 30
LAMBDA0 = 0.25

PROBES = (
    "the capital of france is paris",
    "two plus two equals four",
    "water boils at one hundred degrees celsius",
    "the first month of the year is january",
)
"""A frozen probe set. **Order is part of the contract** — the reference cache is
indexed positionally, so a reordered set silently averages wrong pairings."""


def recipe(steps: int) -> dict:
    return {
        "run": {"id": "anchored-dpo"},
        "budget": {"total_optimizer_steps": steps},
        "signals": {
            "probe/drift": {
                "mode": "host",
                "reduce": "mean",
                "unit": "mse",
                "description": "hidden-state drift from the frozen reference",
                # Honest: no correlation gate has been run for this signal on this
                # model, so it stays unqualified and preflight caps any controller
                # that wants to steer on it at 'guard'. Declaring it qualified to
                # make the demo look better is the exact laundering the gate exists
                # to prevent.
                "qualified": False,
            }
        },
        "knobs": {
            "anchor.lambda": {
                "min": 0.0,
                "max": 5.0,
                "max_delta": 0.25,
                "default": LAMBDA0,
                "description": "the anchor loss weight folded into compute_loss",
                "writers": [{"controller": "anchor_pi"}],
            }
        },
        "controllers": {
            "anchor_pi": {
                "kind": "pi",
                # Starts on the bottom rung. Promoted mid-run, on the record.
                "mode": "shadow",
                "measurement": "signal:probe/drift",
                "knob": "anchor.lambda",
                "k_p": 40.0,
                "k_i": 8.0,
                "bounds": [0.0, 5.0],
                "slew": 0.25,
                # ``direct`` under this codebase's convention, which is stated at
                # ``actuator.core.setpoint.ResolvedSetpoint.error``: the direct error
                # is ``measurement - setpoint``, so a direct-acting controller raises
                # its output as the PV rises. Raising lambda is how drift is brought
                # down, so that is the sign this loop needs. (``reverse`` is for
                # positive-gain loops, e.g. spike_zscore's z-score -> clip rung.)
                "action": "direct",
                "setpoint": {"kind": "absolute", "value": 1e-4},
                "subscribe": {"cadence": "1step"},
            }
        },
    }


def build_trainer(steps: int) -> Any:
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(MODEL)
    reference = AutoModelForCausalLM.from_pretrained(MODEL)

    dataset = Dataset.from_dict(
        {
            "prompt": [f"question {i}?" for i in range(256)],
            "chosen": [f" a careful answer {i}" for i in range(256)],
            "rejected": [f" a careless one {i}" for i in range(256)],
        }
    )
    args = DPOConfig(
        output_dir=tempfile.mkdtemp(prefix="actuator-anchored-dpo-"),
        per_device_train_batch_size=2,
        max_length=32,
        max_steps=steps,
        learning_rate=5e-3,
        logging_steps=1_000_000,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        beta=0.1,
    )
    return ActuatorDPOTrainer(
        model=policy,
        ref_model=reference,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        anchor_probes=AnchorProbes.from_texts(PROBES, tokenizer, max_length=16),
        anchor_lambda=LAMBDA0,
    )


class _Promote(TrainerCallback):
    """The operator's hand on the ladder, at one scripted step.

    Added *after* the adapter's callback so the promotion lands between two control
    points rather than inside one.
    """

    def __init__(self, session: Any, at: int) -> None:
        self.session, self.at, self.record = session, at, {}

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step) - 1
        if step == self.at and not self.record:
            self.record = self.session.set_mode(
                "anchor_pi",
                ShadowMode.GUARD,
                reason=(
                    f"{self.at} steps of shadow records tracked against the plant; "
                    f"promoting one rung"
                ),
                actor="operator",
                step=step,
            )
        return control


class _Trace(TrainerCallback):
    """What the loss actually used, captured after the control point has run."""

    def __init__(self, trainer: Any) -> None:
        self.trainer, self.rows = trainer, []

    def on_step_end(self, args, state, control, **kwargs):
        anchor = self.trainer.actuator_anchor
        self.rows.append(
            {
                "step": int(state.global_step) - 1,
                "lam": anchor.lam_in_force,
                "drift": anchor.last_drift,
                "contribution": anchor.last_contribution,
            }
        )
        return control


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--promote-at", type=int, default=PROMOTE_AT)
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR,
        help="where the audit log goes (a private directory keeps concurrent runs "
        "from sharing a run-state journal)",
    )
    opts = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="[actuator] %(name)s: %(message)s")

    opts.out.mkdir(parents=True, exist_ok=True)
    audit = opts.out / AUDIT_PATH.name
    for stale in (audit, audit.with_name(audit.name + ".runstate.json")):
        if stale.exists():
            stale.unlink()

    trainer = build_trainer(opts.steps)

    # ---- the attach: the anchor's lambda becomes a contract-owned knob ----
    run = attach(
        trainer,
        recipe(opts.steps),
        signals={"probe/drift": anchor_drift_signal(trainer)},
        audit_path=audit,
    )
    # ----------------------------------------------------------------------

    promote = _Promote(run.session, opts.promote_at)
    trace = _Trace(trainer)
    trainer.add_callback(promote)
    trainer.add_callback(trace)

    started = time.perf_counter()
    result = run.train()
    elapsed = time.perf_counter() - started

    print(format_receipt(run))
    _narrate(run, result, trainer, trace, promote, elapsed)
    run.close()
    return 0


def _narrate(run, result, trainer, trace, promote, elapsed) -> None:
    rows = trace.rows
    anchor = trainer.actuator_anchor
    records = [r for r in run.session.audit.records() if r.controller_id == "anchor_pi"]
    requested = [
        (r.step_decided, w.requested, w.applied, w.suppressed_by)
        for r in records
        for w in r.writes
    ]
    # The fold, checked against the receipt rather than asserted in prose.
    worst = max(
        (abs(row["contribution"] - row["lam"] * row["drift"]) for row in rows),
        default=float("nan"),
    )

    print()
    print("  THE ANCHOR")
    print(f"    reference source         {anchor.reference_source}")
    print(
        f"    probes x layers          {trainer.anchor_reference.n_probes} x "
        f"{trainer.anchor_reference.n_layers}  (cache on "
        f"{trainer.anchor_reference.layers[0].device.type}, indexed positionally)"
    )
    print(f"    metric                   {trainer.anchor_metric.value}")
    print(f"    probe forwards w/ graph  {anchor.probe_forwards} of {len(rows)} steps")
    print(f"    drift, first -> last     {rows[0]['drift']:.3e} -> {rows[-1]['drift']:.3e}")
    print(f"    lambda in force          {rows[0]['lam']:.4f} -> {rows[-1]['lam']:.4f}")
    print(f"    max |contribution - lambda*drift|  {worst:.3e}   (the fold, measured)")
    print()

    print("  THE LADDER")
    if promote.record:
        print(
            f"    promotion                {promote.record['from']} -> "
            f"{promote.record['to']} at step {promote.at}, actor=operator"
        )
        print(f"      memory reset           {promote.record['integral_reset']}")
        print(f"      reason                 {promote.record['reason']}")
    counterfactual = [x for x in requested if x[3] is not None]
    print(f"    PI writes recorded       {len(requested)}")
    print(f"      of which counterfactual {len(counterfactual)}")
    if counterfactual:
        step, want, _applied, cause = counterfactual[-1]
        print(f"      last one               step {step}: wanted lambda={want:.4f}, held by {cause!r}")
    capped = run.receipt()["capped"]
    held_by = dict(Counter(x[3] for x in counterfactual))
    print(f"    why lambda never moved   every write above was withheld, {held_by}:")
    print("                             a shadow- or guard-mode controller computes,")
    print("                             records and does not actuate. That is the")
    print("                             mechanism this run exercises.")
    print(f"    preflight capped         {capped or 'nothing (this run never asked to steer)'}")
    print("    why it may not go higher probe/drift is unqualified, so an 'active'")
    print("                             binding would be capped at guard by preflight.")
    print("                             guard is the top rung available to this run.")
    print()
    print(f"    steps / status           {result.steps} / {result.status}")
    print(f"    wall time                {elapsed:.2f}s")
    print()
    print("  This demonstrates plumbing. No claim is made about capability")
    print("  preservation, regulation quality, or comparison with anything.")
    print()


if __name__ == "__main__":
    raise SystemExit(main())
