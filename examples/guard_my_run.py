#!/usr/bin/env python
"""Guard my run: one line of attach, and a receipt for what the guardrail did.

This is the **zero-code-change tier**. The trainer below is a stock TRL
``SFTTrainer`` — no Actuator subclass, no modified loss, no changed optimizer.
Putting it under contract is one construct::

    run = attach(trainer, RECIPE, audit_path=AUDIT_PATH)
    run.train()

Two ways to run it, and the difference between them is the whole product:

    python examples/guard_my_run.py
        Guardrails in **shadow**. A NaN fault is injected mid-run. The guardrail
        sees it, records what it would have done, and does nothing. The run
        continues — into the wreckage, because a NaN that reaches the optimizer
        makes every subsequent step NaN too. That trajectory is the counterfactual
        you are buying when you leave a guardrail in shadow, and the receipt shows
        it rather than describing it. **The weights end non-finite**, and the
        receipt says so in as many words.

    python examples/guard_my_run.py --guard
        Same run, same fault, guardrail **armed**. Two things happen, and the
        difference between them is the whole product:

        * **prevention** — at ``on_pre_optimizer_step``, the last event before
          ``optimizer.step()``, the poisoned gradients are zeroed, so the
          breaching update never reaches the weights. **The model is still
          finite when the run ends.**
        * **the halt** — ``nan_halt`` emits ``halt`` at the control point, the
          adapter raises ``control.should_training_stop`` on TRL's real
          ``TrainerControl``, transformers breaks out of the loop, and the receipt
          records the step and the cause.

        Stopping the run and saving the weights are different claims, so the
        receipt makes them separately: ``terminal status`` for the first,
        ``breaching update`` for the second.

**About the fault injector.** ``_NaNFaultInjector`` below is a three-line
``SFTTrainer`` subclass whose only job is to multiply one step's loss by ``nan``.
It is *fault injection for this demo*, not a library feature and not part of the
attach. It exists because the alternative — waiting for a real divergence — is not
a demo. It also makes a verified upstream hazard visible: transformers sets
``logging_nan_inf_filter=True`` by default and replaces a NaN loss with the running
average **before logging it** (``trainer.py:1761-1767``, 5.15.1), so the number in the log
stream at the fault step is a **fabrication rather than the truth** — at
``logging_steps=1`` it prints as exactly ``0.0``, which is conspicuous; at a
realistic logging cadence it is the running average, which is not. Either way a
guardrail reading the logged loss is reading something that was substituted for
the event it exists to catch. The receipt prints both numbers side by side. That
is why ``nan_halt`` senses the gradient domain and never a logged scalar.

Nothing here claims anything about model quality. tiny-Qwen2 is 2.4M parameters on
synthetic text; the subject under test is the control path.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from actuator.adapters.trl import attach, format_receipt
from actuator.recipes.presets import apply_presets

OUT_DIR = Path(__file__).resolve().parent / "out"

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
STEPS = 50


def audit_path(out_dir: Path, *, armed: bool) -> Path:
    """One audit log per variant, and that is not cosmetic.

    A controller's rung is **run-scoped**: the contract journals it beside the audit
    log (``<audit>.runstate.json``) and re-imposes it on the next session with the
    same run id, precisely so a rollback or a resume cannot silently demote an
    operator's promotion back to shadow. Pointing both variants at one audit log
    therefore makes the second one adopt the first one's mode — which is the
    machinery working, and confusing in a demo. Two run ids, two journals.
    """
    return out_dir / f"guard_my_run_{'armed' if armed else 'shadow'}.jsonl"


def recipe(steps: int, *, armed: bool) -> dict:
    """``nan_halt``, and nothing else. The preset is the recipe.

    Apart from the run id, ``mode`` is the only thing the two runs differ by. It
    is a one-word edit because the ladder is a property of the binding, not of the
    code path: the predicate, the debounce, the latch and the audit are identical
    in shadow.
    """
    base = {
        "run": {"id": f"guard-my-run-{'armed' if armed else 'shadow'}"},
        "budget": {"total_optimizer_steps": steps},
        "signals": {},
        "knobs": {},
        "controllers": {},
    }
    merged = apply_presets(base, ["nan_halt"])
    merged["controllers"]["nan_halt"]["mode"] = "guard" if armed else "shadow"
    return merged


class _NaNFaultInjector:
    """Mixin that poisons exactly one step's loss. Demo fault injection only."""

    fault_at: int | None = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = super().compute_loss(  # type: ignore[misc]
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        loss, extras = (out[0], out[1:]) if isinstance(out, tuple) else (out, ())
        if self.fault_at is not None and int(self.state.global_step) == self.fault_at:
            loss = loss * float("nan")
        return (loss, *extras) if extras else loss


class _LoggedLoss(TrainerCallback):
    """Keeps what transformers *logged*, so the receipt can contrast it with truth."""

    def __init__(self) -> None:
        self.by_step: dict[int, float] = {}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.by_step[int(state.global_step)] = float(logs["loss"])
        return control


def build_trainer(steps: int, fault_at: int | None, logged: _LoggedLoss) -> Any:
    """A stock ``SFTTrainer`` (plus the labelled fault injector)."""
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    dataset = Dataset.from_dict(
        {"text": [f"sample {i} of tiny text with some words" for i in range(256)]}
    )
    args = SFTConfig(
        output_dir=tempfile.mkdtemp(prefix="actuator-guard-"),
        per_device_train_batch_size=2,
        max_length=24,
        max_steps=steps,
        learning_rate=5e-3,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
    )

    class _Trainer(_NaNFaultInjector, SFTTrainer):
        pass

    trainer = _Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[logged],
    )
    trainer.fault_at = fault_at
    return trainer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--guard", action="store_true", help="arm the guardrail")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument(
        "--fault-at", type=int, default=None, help="step to inject NaN at; -1 disables"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR,
        help="where the audit log goes (a private directory keeps concurrent runs "
        "from sharing a run-state journal)",
    )
    opts = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="[actuator] %(name)s: %(message)s")

    fault_at = opts.steps // 2 if opts.fault_at is None else opts.fault_at
    fault_at = None if fault_at is not None and fault_at < 0 else fault_at

    opts.out.mkdir(parents=True, exist_ok=True)
    path = audit_path(opts.out, armed=opts.guard)
    for stale in (path, path.with_name(path.name + ".runstate.json")):
        if stale.exists():
            stale.unlink()

    logged = _LoggedLoss()
    trainer = build_trainer(opts.steps, fault_at, logged)

    # ---- the whole attach ------------------------------------------------
    run = attach(trainer, recipe(opts.steps, armed=opts.guard), audit_path=path)
    # ----------------------------------------------------------------------

    started = time.perf_counter()
    result = run.train()
    elapsed = time.perf_counter() - started

    print(format_receipt(run))
    _narrate(run, result, logged, fault_at, elapsed, armed=opts.guard)
    run.close()
    return 0


def _weights_finite(trainer) -> tuple[int, int]:
    """``(finite tensors, total tensors)`` — measured, not assumed.

    The demo's central claim is about the weights, so the demo counts them: a run
    can print a halt and still leave **every parameter tensor NaN**.
    """
    import torch

    params = list(trainer.model.parameters())
    finite = sum(1 for p in params if bool(torch.isfinite(p.detach()).all()))
    return finite, len(params)


def _narrate(run, result, logged, fault_at, elapsed, *, armed: bool) -> None:
    receipt = run.receipt()
    breaches = receipt["breaches"]
    first = breaches[0] if breaches else None
    finite, total = _weights_finite(run.trainer)
    # Measured, not asserted: how many steps the sensor actually read non-finite.
    non_finite_steps = [
        r.step_decided
        for r in run.session.audit.records()
        for i in r.inputs
        if i.name == "stability/non_finite" and i.value > 0.5
    ]

    print()
    print("  WHAT JUST HAPPENED")
    print(f"    fault injected at step   {fault_at}")
    if fault_at is not None:
        shown = logged.by_step.get(fault_at + 1)
        print(f"    loss transformers logged {shown!r}   <- a substitution, not the")
        print("                             truth: logging_nan_inf_filter replaced the")
        print("                             NaN before it was ever logged, so a")
        print("                             guardrail reading the log stream is reading")
        print("                             a number that was invented for it")
        print("    what nan_halt read       the gradient domain at on_pre_optimizer_step,")
        print("                             where the NaN is still there")
    if first is None:
        print("    guardrail verdict        no breach (nothing was injected)")
    elif armed:
        print(f"    guardrail verdict        HALT emitted at step {first['step']}")
        print(f"    cause recorded           {first['cause'] or 'predicate breach'}")
        print(f"    run stopped at step      {result.halted_at}  of {receipt['budget']}")
        print("    honoured through         control.should_training_stop on TrainerControl")
        print(f"    breaching update         {_prevention_line(receipt)}")
        print(f"    weights at the end       {finite}/{total} parameter tensors finite")
    else:
        print(f"    guardrail verdict        WOULD have halted at step {first['step']}")
        print(f"    cause recorded           {first['cause'] or 'predicate breach'}")
        print(f"    what actually happened   the run continued to step {result.steps}")
        print(
            f"    sensor read non-finite   on {len(non_finite_steps)} steps "
            f"(first {non_finite_steps[0] if non_finite_steps else '-'})"
        )
        print(f"    breaching update         {_prevention_line(receipt)}")
        print(f"    weights at the end       {finite}/{total} parameter tensors finite")
        print("    so the damage is         permanent: nothing was prevented, by design.")
        print("                             The guardrail latched and emitted once, and")
        print("                             the plant was left alone. That is what a")
        print("                             shadowed rung buys you -- the counterfactual.")
        print("    re-run with --guard      to have the same guardrail prevent it")
    print(f"    wall time                {elapsed:.2f}s")
    print()


def _prevention_line(receipt) -> str:
    """One sentence, from the record, about whether the bad step hit the weights."""
    interlock = receipt["interlock"]
    applied = interlock["breaching_update_applied"]
    if applied is None:
        return "n/a  (no non-finite gradient was observed)"
    if applied:
        return (
            f"APPLIED to the weights on {interlock['breaches']} step(s) -- halt takes "
            "effect at the next step boundary"
        )
    return (
        f"NOT applied -- gradients zeroed before optimizer.step() on "
        f"{interlock['prevented']} of {interlock['breaches']} breaching step(s)"
    )


if __name__ == "__main__":
    raise SystemExit(main())
