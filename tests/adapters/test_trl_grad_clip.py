"""Actuator owning the gradient clip, so its sensor sees raw norms, pinned against a real run.

**Why the clip has to move.** ``ActuatorCallback`` senses gradients at
``on_pre_optimizer_step``, which transformers fires at ``trainer.py:1784`` —
*after* the clip at ``:1780-1781``::

    if do_sync_step:
        grad_norm = None
        if self.args.max_grad_norm > 0:
            grad_norm = self._clip_grad_norm(model)      # clips IN PLACE
        grad_norm = self._get_grad_norm(model, grad_norm=grad_norm)
        self.control = self.callback_handler.on_pre_optimizer_step(...)

So with HuggingFace's default ``max_grad_norm=1.0`` every ``.grad`` the sensor can
reach has already been scaled down to that bound, and a spike above it is reported
as 1.0. The grad-norm z-score sensor exists to see exactly those spikes.

There is **no** callback event between backward and the clip, and the pre-clip
norm ``_clip_grad_norm`` returns is a local that reaches a callback only through
``on_log``, at *logging* cadence. So rawness cannot be recovered on the sensing
side; the clip itself has to move. The test here pins Actuator owning the clip:
raw norms observed, and the clip still applied.
"""

from __future__ import annotations

import tempfile

import pytest

pytest.importorskip("trl")

import torch
from transformers import TrainerCallback

from actuator.adapters.trl.callback import _probe_gradients

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
STEPS = 25
BOUND = 1.0
"""HuggingFace's own default for ``max_grad_norm`` — the configuration every user
who does not think about clipping is running."""


class _PostClipProbe(TrainerCallback):
    """Reads gradients at the same event the adapter does, but *after* it.

    ``CallbackHandler`` calls in insertion order, so adding this behind the
    adapter's own probe is what makes "raw before, clipped after" observable
    inside a single run instead of across two runs that have already diverged.
    """

    def __init__(self) -> None:
        self.norms: list[float] = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is not None:
            self.norms.append(_probe_gradients(model).grad_norm)
        return control


def _spiky_trainer(*, max_grad_norm: float, callbacks=()):
    """A tiny SFT run whose gradient norms genuinely cross 1.0.

    ``learning_rate=5e-3`` on a 2.4M-parameter model with varied text is meant to
    spike within the first few steps — the run has to actually spike or the
    test would pass on a plant that never gave the sensor anything to see.
    """
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    dataset = Dataset.from_dict(
        {"text": [f"sample {i} of tiny text with some words" for i in range(128)]}
    )
    args = SFTConfig(
        output_dir=tempfile.mkdtemp(prefix="actuator-clip-"),
        per_device_train_batch_size=2,
        max_length=24,
        max_steps=STEPS,
        learning_rate=5e-3,
        logging_steps=1_000_000,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        max_grad_norm=max_grad_norm,
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tok,
        callbacks=list(callbacks),
    )


# ---------------------------------------------------------------------------
# Actuator owns the clip
# ---------------------------------------------------------------------------


def test_actuator_ownership_lets_the_sensor_see_the_spike_and_still_clips_it():
    """Both halves, in one run — owning the clip is not "stop clipping".

    ``grad_clip.last_raw_norm`` is what the sensor consumed (pre-clip, because
    transformers does not clip under it); the trailing probe reads ``.grad`` after
    Actuator's own ``clip_grad_norm_``. Raw crosses the bound; applied never does.
    """
    from actuator.adapters.trl.attach import attach

    probe = _PostClipProbe()
    trainer = _spiky_trainer(max_grad_norm=BOUND)
    run = attach(trainer, _clip_recipe(), grad_clip="actuator")
    trainer.add_callback(probe)  # behind the adapter's callback, so it sees post-clip

    raw: list[float] = []

    class _Recorder(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            raw.append(run.host.grad_clip.last_raw_norm)
            return control

    trainer.add_callback(_Recorder())
    run.train()

    assert max(raw) > BOUND + 0.05, (
        f"the sensor still cannot see the spike: max raw norm was {max(raw):.4f}"
    )
    assert max(probe.norms) <= BOUND + 1e-2, (
        f"Actuator owns the clip but did not apply it: post-clip max "
        f"{max(probe.norms):.4f} > {BOUND}"
    )
    assert run.host.grad_clip.clips > 0, "no clip was ever recorded"


# ---------------------------------------------------------------------------
# The recipe: spike_zscore's shape
# ---------------------------------------------------------------------------


def _clip_recipe() -> dict:
    """``spike_zscore``'s shape, with the clip rung held at **shadow**.

    Shadow is not a dodge: it keeps the bound fixed at ``BOUND`` for the whole run
    so "raw crosses the bound, applied never does" is a statement about one
    number, while still driving the real sensor wiring, the real write pipeline
    and the real audit. No test in this tree lets the clip rung steer.
    """
    return {
        "run": {"id": "clip-regression"},
        "budget": {"total_optimizer_steps": STEPS},
        "signals": {
            "stability/grad_zscore": {
                "mode": "host",
                "reduce": "max",
                "unit": "z",
                "qualified": False,
            }
        },
        "knobs": {
            "optim.max_grad_norm": {
                "min": 0.05,
                "max": 5.0,
                "max_delta": 0.25,
                "deadband": 1e-3,
                "default": BOUND,
                "writers": [{"controller": "spike_clip"}],
            }
        },
        "controllers": {
            "spike_clip": {
                "kind": "pi",
                "mode": "shadow",
                "measurement": "signal:stability/grad_zscore",
                "knob": "optim.max_grad_norm",
                "k_p": 0.2,
                "k_i": 0.05,
                "bounds": [0.05, 5.0],
                "slew": 0.25,
                "action": "reverse",
                "setpoint": {"kind": "absolute", "value": 2.0},
                "subscribe": {"cadence": "1step"},
            }
        },
    }
