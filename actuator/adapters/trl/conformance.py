"""The TRL adapter's entry into the AHC conformance battery.

The conformance battery is parametrized over ``HOST_FACTORIES``: a host joins by
registering, and a suite with one implementation has not proven it is
host-agnostic.

This module is what "registering" means. It ships **inside the package**, not in
``tests/``, for the same reason the simulator does: someone writing
a veRL adapter outside this repo has to be able to see and run the pattern.

**Read this before believing the numbers: what is real here, and what is not.**

*Real* — everything the battery actually makes claims about:

* a live ``SFTTrainer`` on a real (tiny) model, driven by ``trainer.train()``;
* the control point is ``on_step_end`` inside that real loop;
* every knob write goes kernel -> ``KnobSpec`` pipeline -> ``setattr`` on a live
  trainer attribute, and every readback comes *back off that attribute*. The loop
  therefore closes through real TRL state, which makes this a genuine end-to-end
  test of the actuation channel;
* verbs act on the real ``TrainerControl``; checkpoint state rides the real
  ``trainer_state.json``.

*Synthetic, declared* — the **plant dynamics**. ``probe/drift`` is a first-order
response to the knob value read back off the trainer, not a measurement of the
model's capability. WHY: a 2.4M-parameter model trained for a few hundred steps on
synthetic text has no capability to preserve, so a closed-loop regulation claim
measured against it would be noise, and the one battery test that checks
regulation (``test_the_reference_run_actually_controls_something``) would be
flaky-by-construction. The contract mechanics the other six battery tests check —
event ordering, the step budget, cadence decimation, the staged-write barrier, verb
after-events, staleness — are exercised identically either way.

Real sensors on a real model are covered separately, by the ``@pytest.mark.trl``
tests that read the gradient-domain sensors (the grad norm, the non-finite check)
on a real run. Those tests make no control claims; this file makes no capability
claims. Neither pretends to be the other.
"""

from __future__ import annotations

import logging
import tempfile
import weakref
from collections.abc import Callable
from typing import Any

from actuator.adapters.trl.callback import ActuatorCallback, register_run
from actuator.adapters.trl.host import TRLHost
from actuator.contract import KnobSpec, SignalSpec

logger = logging.getLogger(__name__)

__all__ = [
    "CONFORMANCE_MODEL",
    "SCENARIOS",
    "conformance_recipe",
    "make_conformance_host",
]

CONFORMANCE_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
"""TRL's **own** test fixture: 2 layers, hidden 8, 4.9 MB.

Chosen over ``sshleifer/tiny-gpt2`` because it is the model TRL's own suite runs,
so tokenizer and chat-template compatibility with the DPO path is guaranteed
rather than hoped for. On it the sequence length, not the parameter count, sets
the step time.

``HuggingFaceTB/SmolLM-135M`` is not used: its weights are 538 MB.
"""

SCENARIOS = frozenset({"capability_cliff"})
"""The fault conditions this host can actually script.

``slow_eval`` is **not** implemented: the simulator fakes eval
latency with a pending-result queue, and this host has no equivalent, so the
battery's own registration declares ``{"capability_cliff"}``, and the battery skips,
with the reason, a scenario a host does not declare. :func:`make_conformance_host`
*enforces* this set
rather than leaving it as a comment: a module constant claiming a capability the
battery knows it does not have is the same shape as a host declaring a verb it
cannot honour.
"""

KNOB = "optim.max_grad_norm"
"""A genuinely writable live attribute (``trainer.args.max_grad_norm``).

Deliberately not a DPO-only coefficient: the battery's zero-code-change tier must
be demonstrable on the simplest stock trainer there is.
"""

SIGNAL = "probe/drift"
QUALITY = "probe/quality"

_MODEL_CACHE: dict[str, Any] = {}


class _ScriptedPlant:
    """A first-order plant driven by the knob **as read back off the trainer**.

    ``y[t+1] = a*y[t] + b*u[t]`` where ``u`` is ``trainer.args.max_grad_norm``. The
    dynamics are synthetic and declared as such in the module docstring; the *input*
    is not — it is whatever the contract actually managed to write onto the live
    trainer, so a broken write path shows up here as an open loop.
    """

    def __init__(self, *, a1: float = 0.85, b0: float = 0.10, y0: float = 1.5) -> None:
        self.a1, self.b0, self.y = a1, b0, y0
        self._last_step = -1

    def __call__(self, host: TRLHost, step: int) -> float:
        if step != self._last_step:
            u = host.knob_value(KNOB)
            self.y = self.a1 * self.y + self.b0 * u
            self._last_step = step
        return self.y


def _quality_cliff(at: int | None) -> Callable[[TRLHost, int], float]:
    """Capability *loss*, where lower is better — ``BestSeenDelta`` is a badness
    predicate, so it breaches when the value climbs above ``best + delta``."""

    def fn(host: TRLHost, step: int) -> float:
        if at is None:
            return 0.05
        return 0.05 if step < at else 1.4

    return fn


def _synthetic_qualification(signal: str) -> dict:
    """Qualification evidence for a **declared-synthetic** plant, with its samples.

    The battery needs its PI at ``active``, which the contract permits only for a
    qualified sensor. A bare ``qualified: True`` beside a summary such as
    ``{"rho": -0.70, "n": 24}`` has no data behind it, and no ``p`` at all, so it is
    not even checkable in principle — and a reference implementation is what other
    adapters copy.

    So the evidence is a real, monotone, recomputable series that
    :func:`actuator.sensors.qualify.check_gate` genuinely passes, and it is labelled
    ``synthetic-plant`` because that is exactly what it is. The plant here is
    ``_ScriptedPlant``, declared synthetic at the top of this module; **no claim is
    made that ``probe/drift`` predicts any capability of any model.** What the
    battery tests is the contract, and the contract needs a qualified signal to
    exist — not a true one.
    """
    # These co-move step to step (innovations rho = -0.940, p = 1.9e-06, n = 13)
    # and are bound to the scripted plant they were declared for. Two linear
    # ramps — constant increments — would be exactly the co-trending vacuity the
    # innovations gate refuses.
    sensor = [1.0, 0.7945, 0.5834, 0.2996, 0.036, -0.0144, -0.1756,
              -0.4382, -0.6234, -0.8287, -1.0176, -1.2434, -1.4349, -1.523]
    target = [0.05, 0.2219, 0.4026, 0.6635, 0.9127, 0.9635, 1.1098,
              1.3423, 1.4941, 1.6783, 1.8605, 2.051, 2.2224, 2.3055]
    return {
        "probe": f"synthetic-plant:{signal}",
        "samples": {
            "sensor": sensor,
            "target": target,
            "plant": {"model": "trl-conformance-scripted-plant",
                      "run_id": "trl-conformance-fixture"},
        },
    }


def conformance_recipe(steps: int) -> dict:
    """The reference recipe, in TRL's names.

    Structurally identical to the simulated host's: one graph, a phase-scoped
    handoff of one knob from an exciter (``warm``) to a PI (``ramp``/``gate``), and
    a guardrail scoped to the phases where steering happens. That structure is not
    decoration — a battery test asserts the handoff happens and that every applied
    write comes from the knob's owner in its phase.
    """
    return {
        # `objective_leverage` for the same reason `_synthetic_qualification`
        # exists: the battery drives its PI at `active`, and the contract door
        # fails closed — undeclared leverage caps feedback at guard, exactly as
        # an unqualified sensor would. The plant is declared
        # synthetic throughout; no claim is made about any real objective.
        "run": {"id": "trl-conformance", "objective_leverage": "adversarial"},
        "budget": {"total_optimizer_steps": steps},
        "phases": {
            "mode": "end_fraction",
            "spec": [["warm", 0.25], ["ramp", 0.9], ["gate", 1.0]],
        },
        "signals": {
            SIGNAL: {
                "mode": "host",
                "reduce": "mean",
                "unit": "l2",
                "qualified": True,
                "qualification": _synthetic_qualification(SIGNAL),
            },
            QUALITY: {
                "mode": "host",
                "reduce": "rank0",
                "unit": "capability loss (lower is better)",
                "qualified": True,
                "qualification": _synthetic_qualification(QUALITY),
            },
        },
        "knobs": {
            KNOB: {
                "min": 0.0,
                "max": 5.0,
                "max_delta": 0.5,
                "deadband": 1e-4,
                "default": 0.0,
                "writers": [
                    {"controller": "prbs", "phases": ["warm"]},
                    {"controller": "anchor_pi", "phases": ["ramp", "gate"]},
                ],
            }
        },
        "controllers": {
            "prbs": {
                "kind": "exciter",
                "mode": "active",
                "phases": ["warm"],
                "knob": KNOB,
                "window_phase": "warm",
                "window_frac": 1.0,
                "level_lo": 0.0,
                "level_hi": 3.0,
                "min_hold_steps": 5,
                "max_hold_steps": 12,
                "seed": 20260810,
            },
            "anchor_pi": {
                "kind": "pi",
                "mode": "active",
                "phases": ["ramp", "gate"],
                "measurement": f"signal:{SIGNAL}",
                "knob": KNOB,
                "k_p": 1.2,
                "k_i": 0.25,
                "bounds": [0.0, 5.0],
                "slew": 0.5,
                "action": "reverse",
                "setpoint": {"kind": "absolute", "value": 0.5},
                "subscribe": {"cadence": "1step"},
            },
            "probe_cliff": {
                "kind": "guardrail",
                "mode": "guard",
                "observes": f"signal:{QUALITY}",
                "predicate": {"kind": "best_seen_delta", "delta": 0.45},
                "halt_patience": 2,
                "rollback_patience": 2,
                "halt_max_checks": 4,
                "initial_state": "armed",
                "runs_after": ["anchor_pi"],
                "verbs": ["halt"],
                "subscribe": {"cadence": "1step", "patience": 1},
            },
        },
    }


def _load_model():
    """Load once per process, not once for every host the battery builds."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "tok" not in _MODEL_CACHE:
        tok = AutoTokenizer.from_pretrained(CONFORMANCE_MODEL)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _MODEL_CACHE["tok"] = tok
        _MODEL_CACHE["state"] = AutoModelForCausalLM.from_pretrained(
            CONFORMANCE_MODEL
        ).state_dict()
    model = AutoModelForCausalLM.from_pretrained(CONFORMANCE_MODEL)
    model.load_state_dict(_MODEL_CACHE["state"])
    return model, _MODEL_CACHE["tok"]


def make_conformance_host(
    *,
    scenario: str | None = None,
    at: int | None = None,
    output_dir: str | None = None,
    **unsupported: Any,
) -> TRLHost:
    """Build a live ``SFTTrainer`` presented through :class:`TRLHost`.

    Unknown keyword arguments are **refused**, not swallowed: one stored on the host
    where nothing reads it would be a knob that looks configurable and is inert. A
    battery that asks this host for something it cannot do should hear so.
    """
    if scenario is not None and scenario not in SCENARIOS:
        raise ValueError(
            f"this host cannot script scenario {scenario!r}; it declares {sorted(SCENARIOS)}"
        )
    if unsupported:
        raise TypeError(
            f"make_conformance_host does not implement {sorted(unsupported)}. The TRL "
            f"conformance host scripts {sorted(SCENARIOS)} and nothing else; silently "
            f"ignoring a scenario knob is how a battery ends up believing it exercised "
            f"a condition it never produced."
        )

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    # Without an output directory the trainer gets one that lives as long as the host.
    workdir = None if output_dir else tempfile.TemporaryDirectory(prefix="actuator-conformance-")
    model, tok = _load_model()
    dataset = Dataset.from_dict({"text": [f"sample {i} of tiny text" for i in range(256)]})

    args = SFTConfig(
        output_dir=output_dir or workdir.name,
        per_device_train_batch_size=1,
        max_length=16,
        logging_steps=1_000_000,  # the battery reads signals, not logs
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        # Actuator owns this knob; transformers' own clipping must not also write it.
        max_grad_norm=0.0,
        # transformers 5.15 made this a str|bool defaulting to "no", so
        # ``state.num_input_tokens_seen`` stays at zero unless it is turned on and a
        # token-unit cadence would be a step count wearing a unit.
        include_num_input_tokens_seen="all",
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tok)

    plant = _ScriptedPlant()
    host = TRLHost(
        host_id="trl-callback",
        signal_specs=(
            SignalSpec(SIGNAL, mode="host", reduce="mean", qualified=True),
            SignalSpec(QUALITY, mode="host", reduce="rank0", qualified=True),
        ),
        supervisor=False,
    )
    host.attach(trainer)
    host.signal_fns = {
        SIGNAL: plant,
        QUALITY: _quality_cliff(at if scenario == "capability_cliff" else None),
    }
    recipe_knob = conformance_recipe(1)["knobs"][KNOB]
    host.declare_knob(
        KnobSpec(
            name=KNOB,
            min=recipe_knob["min"],
            max=recipe_knob["max"],
            max_delta=recipe_knob["max_delta"],
            deadband=recipe_knob["deadband"],
            default=recipe_knob["default"],
        )
    )

    run_key = f"conformance-{id(host):x}"
    host.run_key = run_key
    host._pending_callback = ActuatorCallback(run_key)
    _install(host)
    if workdir is not None:
        weakref.finalize(host, workdir.cleanup)
    return host


def _install(host: TRLHost) -> None:
    """Wire the callback in, deferring session registration until ``advance``."""
    original_advance = host.advance

    def advance(session, *, steps=None, start_step=0):
        register_run(host.run_key, session, host)
        if host._pending_callback is not None:
            host.trainer.add_callback(host._pending_callback)
            host._pending_callback = None
        return original_advance(session, steps=steps, start_step=start_step)

    host.advance = advance

    original_step_once = host.step_once

    def step_once(session, step, phase):
        register_run(host.run_key, session, host)
        return original_step_once(session, step, phase)

    host.step_once = step_once
