"""The qualification-sampling producer: the key-cutting machine.

The correlation gate is *"a gate, not a hope"* — and without a producer it would
be a lock with no key-cutting machine: no flow in the product would emit
``qualification.samples``, so every controller in every real run would be
guard-capped by construction and active mode structurally unreachable.

What is pinned here (both tests need the trl extra, ``-m trl``):

1. a real tiny run of ``recipes/examples/anchored-dpo.yaml`` with
   ``qualify_every=1`` writes the samples artifact, and the gate, given that
   artifact and the pinned plant identity, refuses it on its data rather than on
   the plant — honestly, because on this fixture the slow ground truth never moves;
2. both halves of every sampled row measure the same parameters: the sampling
   callback, driven through transformers' hook order with a ground truth that
   moves, pairs each step's fast PV with the ground truth of the same parameters.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from actuator.contract.qualify import (
    QualificationError,
    validate_declared_qualification,
)
from actuator.recipes.flows import (
    QUALIFICATION_SAMPLES_FILE,
    write_qualification_samples,
)
from actuator.recipes.schema import parse_recipe

ROOT = Path(__file__).resolve().parents[2]

BASE: dict = {
    "run": {"id": "t", "seed": 0},
    "model": "tiny",
    # A real file: refuse_before_spending refuses a local dataset that is absent.
    "transform": {"kind": "dpo", "dataset": str(ROOT / "examples" / "data" / "tiny-dpo.jsonl")},
    "budget": {"steps": 12},
    "preserve": [
        {"probe": "gsm8k-mini", "setpoint": "within 3% of baseline",
         "sensor": "probe.drift/mse"},
        {"probe": "format-invariants", "setpoint": "no-regression"},
    ],
    "controllers": {
        "anchor": {"law": "pi", "mode": "guard",
                   "gains": {"k_p": 40.0, "k_i": 2.0}},
    },
    "guardrails": ["nan_halt"],
    "report": "out/",
}


def recipe(**over):
    payload = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in BASE.items()}
    payload.update(over)
    return parse_recipe(payload, source="<t>")


def artifact(tmp_path: Path, sensor, target, *, model="tiny") -> Path:
    """Written through the flow's own writer — the fixture IS the product path."""
    return write_qualification_samples(
        tmp_path,
        model=model,
        run_id="producer-run",
        backend="trl",
        cadence_steps=1,
        budget_steps=14,
        signals={
            "probe/drift": {
                "sensor_registry": "probe.drift/mse",
                "probe": "gsm8k-mini",
                "steps": list(range(len(sensor))),
                "sensor": list(sensor),
                "target": list(target),
            }
        },
    )


# ---------------------------------------------------------------------------
# the real thing: a tiny guard run emits the artifact (needs the trl extra)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sampled_run(tmp_path_factory):
    from actuator.recipes.flows import run_recipe

    out = tmp_path_factory.mktemp("qualify-producer")
    code = run_recipe(SimpleNamespace(
        recipe=str(ROOT / "recipes" / "examples" / "anchored-dpo.yaml"),
        out=str(out),
        qualify_every=1,
    ))
    return out, code


#: The pinned identity of the tiny cached fixture the example recipe names. The
#: gate matches plants by exact string equality, so this is the spelling a
#: consumer of the real artifact has to use (the unpinned form is refused
#: outright).
FIXTURE_PLANT = (
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    "@4b10ebee6e13a2669155516652960f50984399fd"
)


@pytest.mark.trl
def test_the_gate_consumes_the_real_artifact_and_judges_it_honestly(sampled_run):
    """On this fixture gsm8k-mini never scores (zero at every checkpoint), so the
    ground-truth series carries no
    innovations and the gate must refuse — a refusal is the honest verdict, and
    the artifact having produced one end-to-end is the ladder working.

    **The plant is the PINNED identity** (``FIXTURE_PLANT``), the one the
    artifact records. With the unpinned spelling this test would pass on the
    *plant mismatch* refusal instead of the gate verdict it claims to check (the
    mismatch message contains the word "gate"); with the identity right, the gate
    is actually reached and the assertion is about the data.
    """
    out, _code = sampled_run
    cfg = {"qualified": True,
           "qualification": {"samples": str(out / QUALIFICATION_SAMPLES_FILE)}}
    with pytest.raises(QualificationError) as raised:
        validate_declared_qualification(
            "probe/drift", cfg, expected_plant=FIXTURE_PLANT
        )
    message = str(raised.value)
    assert "correlation gate" in message, message
    assert "variance" in message or "innovations" in message, message
    assert "does not transfer" not in message, (
        "this must be the gate's verdict on the data, not the plant refusal"
    )


@pytest.mark.trl
def test_both_halves_of_a_row_measure_the_same_parameters(monkeypatch):
    """Both halves of a row measure the same parameters, and **this is the only
    test that can see it**.

    The fast PV is a reading the step's own forward pass
    produced (``anchor_drift_signal`` hands over the value cached in
    ``compute_loss``; gradient-domain sensors are read at
    ``on_pre_optimizer_step``), so a probe scored from
    ``trainer.model`` at ``on_step_end`` — after ``optimizer.step()`` — would
    pair ``PV(theta_k)`` with ``truth(theta_k+1)`` in every row, and a sensor that
    genuinely tracks its ground truth would be measured at lag 1 and its
    correlation attenuated toward the gate's refusal threshold.

    The real tiny fixture cannot detect this: ``gsm8k-mini`` scores zero at every
    checkpoint on it, so a shifted pairing produces byte-identical evidence. A
    ground truth that MOVES is therefore driven around the **real callback**,
    through the real hook order transformers 5.15.0 uses (``trainer.py``
    ``:1746-1747`` on_step_begin, ``:1785`` optimizer.step, ``:1797``
    global_step += 1, ``:1799`` on_step_end). ``generate_with`` is stubbed
    because it is the transport being placed, not the thing under test; the
    stub's only job is to answer with the parameters as they stand when it is
    called, which is what makes the offset visible. Against a placement at
    ``on_step_end`` every row below would be off by exactly one update.
    """
    from actuator.adapters.trl import appliance

    theta = {"value": 0}  # how many optimizer updates have been applied
    cached_pv = {"value": float("nan")}  # what this step's forward pass measured
    rows: list[dict] = []

    class _Pack:
        def score(self, completions):
            return SimpleNamespace(fraction=float(completions[0]))

    def fake_generate_with(model, tokenizer, packs, **options):
        return {name: [str(float(theta["value"]))] for name in packs}

    monkeypatch.setattr(appliance, "generate_with", fake_generate_with)
    host = SimpleNamespace(
        signal_fns={"probe/drift": lambda _host, _step: cached_pv["value"]}
    )
    callback = appliance.qualification_sampling_callback(
        host,
        SimpleNamespace(model=object()),
        object(),
        {"gsm8k-mini": _Pack()},
        [("probe/drift", "gsm8k-mini", "probe.drift/mse")],
        every=1,
        rows=rows,
    )
    state = SimpleNamespace(global_step=0)
    for step in range(4):
        state.global_step = step
        callback.on_step_begin(None, state, None)
        # training_step: the forward pass runs on the current parameters and the
        # sensor caches its reading of them (offset by 10 so the two halves are
        # distinguishable rather than accidentally equal).
        cached_pv["value"] = 10.0 + theta["value"]
        theta["value"] += 1  # optimizer.step()
        state.global_step = step + 1
        callback.on_step_end(None, state, None)

    assert [r["step"] for r in rows] == [0, 1, 2, 3]
    for row in rows:
        assert row["pv"]["probe/drift"] - 10.0 == row["truth"]["gsm8k-mini"], (
            f"row {row['step']} pairs a PV of theta_{row['pv']['probe/drift'] - 10.0:.0f} "
            f"with a ground truth of theta_{row['truth']['gsm8k-mini']:.0f}"
        )
