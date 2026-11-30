"""The anchor tier, against a real DPO run on a real (tiny) model.

What this file is here to prove:

1. ``lambda * L_anchor`` is **inside the tensor ``compute_loss`` returns**, so the
   extra term costs one *forward* and rides the trainer's single
   ``accelerator.backward`` (transformers 5.15.0 ``trainer.py:1961``): one backward
   per optimizer step, counted.
2. ``lambda`` is a **contract-staged knob write**: what the controller stages this
   step changes the anchor's contribution the next one.
3. The probe forward runs in ``eval()`` and gives the training flag back: drift at
   step zero is zero with dropout on.

Every number here comes from running the thing. The plant is 2.4M parameters of
tiny-Qwen2, so **no claim is made about capability preservation** — the anchor's
*plumbing* is what is under test, and the file says so rather than implying more.
"""

from __future__ import annotations

import tempfile

import pytest

pytest.importorskip("trl")

import torch

from actuator.adapters.trl.attach import attach
from actuator.adapters.trl.trainers import (
    ActuatorDPOTrainer,
    AnchorProbes,
    anchor_drift_signal,
    probe_last_token_hidden,
)

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
STEPS = 24
PROBE_TEXTS = (
    "the capital of france is paris",
    "two plus two equals four",
    "water boils at one hundred degrees",
)


def _tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _dpo_trainer(*, anchor_lambda=0.0, max_steps=STEPS, output_dir=None, **kw):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM
    from trl import DPOConfig

    torch.manual_seed(0)
    tok = _tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    ref = AutoModelForCausalLM.from_pretrained(MODEL)
    dataset = Dataset.from_dict(
        {
            "prompt": [f"question {i}?" for i in range(96)],
            "chosen": [f" a careful answer {i}" for i in range(96)],
            "rejected": [f" a careless one {i}" for i in range(96)],
        }
    )
    args = DPOConfig(
        output_dir=output_dir or tempfile.mkdtemp(prefix="actuator-anchor-"),
        per_device_train_batch_size=2,
        max_length=32,
        max_steps=max_steps,
        learning_rate=5e-3,
        logging_steps=1_000_000,
        report_to=[],
        use_cpu=True,
        seed=0,
        beta=0.1,
        **kw.pop("config", {}),
    )
    return ActuatorDPOTrainer(
        model=model,
        ref_model=ref,
        args=args,
        train_dataset=dataset,
        processing_class=tok,
        anchor_probes=AnchorProbes.from_texts(PROBE_TEXTS, tok, max_length=16),
        anchor_lambda=anchor_lambda,
        **kw,
    )


def _one_batch(trainer):
    """One prepared training batch, exactly as ``training_step`` would receive it."""
    batch = next(iter(trainer.get_train_dataloader()))
    return trainer._prepare_inputs(batch)


# ---------------------------------------------------------------------------
# 1 — the fold into the loss tensor
# ---------------------------------------------------------------------------


def test_the_anchor_term_is_exactly_lambda_times_the_drift_it_measured():
    """``loss(lambda) - loss(0) == lambda * L_anchor``, on the same batch.

    The strongest available statement that the term is *in* the returned tensor
    and is not being rescaled, averaged or otherwise reinterpreted on the way.
    """
    trainer = _dpo_trainer()
    trainer.model.train()
    inputs = _one_batch(trainer)

    trainer.actuator_anchor.lam = 0.0
    base = trainer.compute_loss(trainer.model, inputs)

    trainer.actuator_anchor.lam = 0.5
    withanchor = trainer.compute_loss(trainer.model, inputs)
    drift = trainer.actuator_anchor.last_drift

    assert drift == pytest.approx(0.0, abs=1e-12), (
        "at init the policy *is* the reference, so the drift must be zero; a "
        f"non-zero {drift} means the cache is not the model it claims to be"
    )
    assert float((withanchor - base).detach()) == pytest.approx(0.5 * drift, abs=1e-9)
    assert trainer.actuator_anchor.last_contribution == pytest.approx(0.5 * drift)


def test_exactly_one_backward_runs_per_optimizer_step():
    """One backward per optimizer step, **counted** rather than inferred.

    "How many backwards ran" is observable, so this counts the ``accelerator.backward``
    and ``Tensor.backward`` calls of a real run rather than reading the code.
    """
    calls = {"accelerator": 0, "tensor": 0}
    trainer = _dpo_trainer(anchor_lambda=0.7, max_steps=4)

    real_accel = trainer.accelerator.backward
    real_tensor = torch.Tensor.backward

    def counted_accel(loss, *a, **kw):
        calls["accelerator"] += 1
        return real_accel(loss, *a, **kw)

    def counted_tensor(self, *a, **kw):
        calls["tensor"] += 1
        return real_tensor(self, *a, **kw)

    trainer.accelerator.backward = counted_accel
    torch.Tensor.backward = counted_tensor
    try:
        trainer.train()
    finally:
        torch.Tensor.backward = real_tensor

    steps = int(trainer.state.global_step)
    assert steps == 4
    assert calls["accelerator"] == steps, (
        f"{calls['accelerator']} accelerator.backward calls for {steps} steps"
    )
    assert calls["tensor"] == steps, (
        f"{calls['tensor']} Tensor.backward calls for {steps} steps"
    )
    # ...and the anchor was genuinely building a graph throughout, or the count
    # above is the count of a run with no anchor in it.
    assert trainer.actuator_anchor.probe_forwards == steps


# ---------------------------------------------------------------------------
# 2 — lambda as a contract-staged knob
# ---------------------------------------------------------------------------


SYNTHETIC_GATE_EVIDENCE = {
    # Declared samples, so ``attach()`` can re-run the correlation gate
    # instead of believing a boolean. These are a **fixture**, not a measurement of
    # this model: the probe is named ``synthetic`` and the file's header already
    # says no capability claim is made here. What they are for is the *plumbing* —
    # a PI that must reach ``active`` so a staged lambda write can be observed —
    # and they are real numbers a real gate really passes, which is the difference
    # between a fixture and a fabrication.
    "probe": "synthetic",
    "samples": {
        # These co-move step to step (innovations rho = -0.940, p = 1.9e-06,
        # n = 13) and carry the plant binding the gate fails closed without.
        # Arrays that co-trend in level (rho = -1.0) while their innovations
        # correlate at only -0.42 are the vacuity case the innovations gate
        # refuses.
        "sensor": [1.0, 0.7945, 0.5834, 0.2996, 0.036, -0.0144, -0.1756,
                   -0.4382, -0.6234, -0.8287, -1.0176, -1.2434, -1.4349, -1.523],
        "target": [0.05, 0.2219, 0.4026, 0.6635, 0.9127, 0.9635, 1.1098,
                   1.3423, 1.4941, 1.6783, 1.8605, 2.051, 2.2224, 2.3055],
        "plant": {"model": "synthetic-trl-fixture-plant",
                  "run_id": "trl-trainers-fixture"},
    },
}


def _anchor_recipe(steps: int = STEPS) -> dict:
    return {
        # Declared leverage for the same reason SYNTHETIC_GATE_EVIDENCE exists:
        # active feedback fails closed to guard without it,
        # and this recipe's PI must reach `active` so a staged lambda write can
        # be observed. Synthetic fixture; no real-objective claim.
        "run": {"id": "anchored-dpo-test", "objective_leverage": "adversarial"},
        "budget": {"total_optimizer_steps": steps},
        "signals": {
            "probe/drift": {
                "mode": "host",
                "reduce": "mean",
                "unit": "mse",
                "qualified": True,
                "qualification": dict(SYNTHETIC_GATE_EVIDENCE),
            }
        },
        "knobs": {
            "anchor.lambda": {
                "min": 0.0,
                "max": 5.0,
                "max_delta": 0.5,
                "deadband": 1e-6,
                "default": 0.0,
                "writers": [{"controller": "anchor_pi"}],
            }
        },
        "controllers": {
            "anchor_pi": {
                "kind": "pi",
                "mode": "active",
                "measurement": "signal:probe/drift",
                "knob": "anchor.lambda",
                "k_p": 40.0,
                "k_i": 8.0,
                "bounds": [0.0, 5.0],
                "slew": 0.5,
                # ``direct`` per ``ResolvedSetpoint.error``: the direct error is
                # ``measurement - setpoint``, so a direct-acting controller raises its
                # output as the PV rises — which is what a drift loop needs, because
                # raising lambda is how drift comes down.
                "action": "direct",
                "setpoint": {"kind": "absolute", "value": 1e-4},
                "subscribe": {"cadence": "1step"},
            }
        },
    }


def _anchored_run(steps: int = STEPS, **kw):
    trainer = _dpo_trainer(max_steps=steps, **kw)
    run = attach(
        trainer,
        _anchor_recipe(steps),
        signals={"probe/drift": anchor_drift_signal(trainer)},
    )
    trace: list[dict] = []
    from transformers import TrainerCallback

    class _Trace(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            anchor = trainer.actuator_anchor
            trace.append(
                {
                    "step": int(state.global_step) - 1,
                    "lam_in_force": anchor.lam_in_force,
                    "drift": anchor.last_drift,
                    "contribution": anchor.last_contribution,
                }
            )
            return control

    trainer.add_callback(_Trace())  # after the adapter: reads the pre-write lambda
    run.train()
    return trainer, run, trace


def test_a_staged_lambda_write_changes_the_anchor_contribution_on_the_next_step():
    """The loop closing through the contract, observed at the loss term.

    ``lam_in_force`` is the lambda the *forward* used, captured inside
    ``compute_loss``; the control point that follows stages the next one. So a write
    at step k has to show up in the contribution at step k+1 and nowhere earlier —
    which is also the statement that the write is not being applied mid-step.
    """
    _trainer, run, trace = _anchored_run()

    applied = [
        (r.step_decided, w.applied)
        for r in run.session.audit.records()
        for w in r.writes
        if w.controller == "anchor_pi" and w.suppressed_by is None
    ]
    assert applied, "the PI never actuated lambda"

    for row in trace:
        assert row["contribution"] == pytest.approx(
            row["lam_in_force"] * row["drift"], rel=1e-6, abs=1e-12
        ), f"step {row['step']}: contribution is not lambda * drift"

    by_step = {row["step"]: row for row in trace}
    changed = 0
    for step, value in applied:
        nxt = by_step.get(step + 1)
        if nxt is None:
            continue
        assert nxt["lam_in_force"] == pytest.approx(value), (
            f"lambda applied at step {step} was {value}, but step {step + 1} "
            f"forwarded with {nxt['lam_in_force']}"
        )
        if nxt["lam_in_force"] != by_step[step]["lam_in_force"]:
            changed += 1
    assert changed, "lambda never actually changed between two steps"
    run.close()


# ---------------------------------------------------------------------------
# 3 — the probe forward's mode
# ---------------------------------------------------------------------------


def _dropout_trainer(**kw):
    """A trainer whose model has dropout genuinely on.

    tiny-Qwen2 ships ``attention_dropout: 0.0`` and zero ``Dropout`` modules,
    which is exactly why a suite run on it alone cannot see this defect. The config
    is overridden rather than a different model loaded, so everything else about
    the fixture stays identical.
    """
    from datasets import Dataset
    from transformers import AutoConfig, AutoModelForCausalLM
    from trl import DPOConfig

    torch.manual_seed(0)
    tok = _tokenizer()
    config = AutoConfig.from_pretrained(MODEL)
    config.attention_dropout = 0.5
    model = AutoModelForCausalLM.from_pretrained(MODEL, config=config)
    ref = AutoModelForCausalLM.from_pretrained(MODEL, config=config)
    dataset = Dataset.from_dict(
        {
            "prompt": [f"question {i}?" for i in range(32)],
            "chosen": [f" a careful answer {i}" for i in range(32)],
            "rejected": [f" a careless one {i}" for i in range(32)],
        }
    )
    args = DPOConfig(
        output_dir=tempfile.mkdtemp(prefix="actuator-dropout-"),
        per_device_train_batch_size=2,
        max_length=32,
        max_steps=2,
        learning_rate=5e-3,
        logging_steps=1_000_000,
        report_to=[],
        use_cpu=True,
        seed=0,
        beta=0.1,
    )
    return ActuatorDPOTrainer(
        model=model,
        ref_model=ref,
        args=args,
        train_dataset=dataset,
        processing_class=tok,
        anchor_probes=AnchorProbes.from_texts(PROBE_TEXTS, tok, max_length=16),
        **kw,
    )


def test_drift_at_step_zero_is_zero_even_with_dropout_on():
    """Drift at step zero is zero, with dropout on.

    At construction the policy **is** the reference, so the drift the anchor
    measures must be zero. Taken in train mode against an ``eval()``-snapshotted
    cache it is instead a stochastic dropout noise floor — non-zero, different
    every step, and, above a ``setpoint=1e-4`` PI's target, unreachable: the
    integrator winds up until lambda saturates at its upper bound with no amount
    of preservation able to relieve it.
    """
    trainer = _dropout_trainer(anchor_lambda=0.0)
    trainer.model.train()

    trainer._anchor_term(trainer.model)
    first = trainer.actuator_anchor.last_drift
    trainer._anchor_term(trainer.model)
    second = trainer.actuator_anchor.last_drift

    assert first == pytest.approx(0.0, abs=1e-9), (
        f"drift floor at step 0 is {first:.3e}, not zero: the measurement and the "
        f"reference were taken under different noise models"
    )
    assert second == pytest.approx(first, abs=1e-12), (
        "the measurement is stochastic; a controller cannot regulate a PV whose "
        "variance nobody declared"
    )


def test_the_probe_forward_restores_the_training_flag():
    """``eval_mode`` is a *loan*, not a mode change: a model left in eval() after a
    probe would silently disable dropout for the rest of training.

    Both directions are exercised, and the second one has to go around
    ``_anchor_term``: that method returns at its first guard when
    ``self.model.training`` is False (an anchored eval loss would give two
    quantities one name), so calling it on an eval-mode model asserts nothing about
    the probe forward at all: such a test passes without running a forward.
    """
    from actuator.adapters.trl.trainers import eval_mode

    trainer = _dropout_trainer(anchor_lambda=0.5)
    trainer.model.train()
    assert trainer.model.training is True
    before = trainer.actuator_anchor.probe_forwards
    trainer._anchor_term(trainer.model)
    assert trainer.actuator_anchor.probe_forwards > before, "no forward ran"
    assert trainer.model.training is True, "the probe forward leaked eval() mode"

    # The eval-mode direction, on the code that actually runs there.
    trainer.model.eval()
    with eval_mode(trainer.model):
        assert trainer.model.training is False
        per_layer = probe_last_token_hidden(trainer.model, trainer.anchor_probes)
    assert per_layer, "the probe forward produced nothing"
    assert trainer.model.training is False, "eval_mode leaked train() mode"

    # ...and the eval-path guard is asserted for what it is.
    stalled = trainer.actuator_anchor.probe_forwards
    assert trainer._anchor_term(trainer.model) is None
    assert trainer.actuator_anchor.probe_forwards == stalled, (
        "the anchor ran a probe forward on the evaluation path"
    )
