"""The declared backend table's verb and knob rows, driven against the live host.

``actuator.recipes.backends`` is what ``actuator validate`` matches a recipe
against, and it exists because validate has to reach a verdict on a machine with
no trainer stack — it cannot construct a ``TRLHost``, which needs a trainer, which
needs a model. That makes the table a **declaration**, and the contract's premise is
that declared capabilities are matched against declared requirements.

**Constructing an accessor proves almost nothing; calling it does.** Calling
``host._accessors(knob)`` with ``trainer=None`` and asserting only that a pair was
*constructed* checks that the ``if name == …`` chain contains the string, and
never calls the returned getter. ``optim.lr`` would pass that: its getter
reads ``trainer.optimizer.param_groups``, and ``trainer.optimizer`` is ``None``
until ``Trainer.create_optimizer`` runs **inside** ``train()`` — while the kernel
reads every knob back for ``state_dict()`` *before* that, through
``TrainerState(stateful_callbacks=…)``. Such a run would pass ``validate`` (exit 0)
and then raise ``AttributeError: 'NoneType' object has no attribute 'param_groups'``
after the reference measurement had been paid for. A one-line ``get()`` catches it.

The declared verbs are a test here too.
"""

from __future__ import annotations

import tempfile

import pytest

from actuator.recipes.backends import TRL

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def _host(**kw):
    from actuator.adapters.trl.host import TRLHost

    return TRLHost(
        trainer=None, checkpoint_dir=tempfile.mkdtemp(prefix="actuator-caps-"), **kw
    )


# ---------------------------------------------------------------------------
# verbs
# ---------------------------------------------------------------------------


def test_the_declared_verbs_are_the_ones_the_real_host_declares() -> None:
    """As the appliance runs it — no supervisor.

    ``rollback`` is the load-bearing absence: transformers has no in-place rewind,
    so the adapter declares the verb only with a supervisor attached, and
    ``actuator run`` runs none. Two of the shipped presets (``probe_cliff``,
    ``two_tier_restart``) escalate to it and are
    refused at compile on the strength of this row.
    """
    caps = _host().capabilities()
    declared = {v.value if hasattr(v, "value") else str(v) for v in caps.verbs}
    assert declared == set(TRL.verbs), (
        f"the table says {sorted(TRL.verbs)}; the host declares {sorted(declared)}"
    )


# ---------------------------------------------------------------------------
# knobs — every row, with the getter actually called
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trainers():
    """One real trainer per transform (anchored SFT, anchored DPO, distillation), pre-``train()``.

    Pre-``train()`` on purpose: that is the lifecycle point at which the kernel
    first reads every knob back, and it is the point a test passing
    ``trainer=None`` would skip.
    """
    import yaml

    from actuator.adapters.trl.appliance import build_trainer
    from actuator.recipes.compile import compile_recipe
    from actuator.recipes.schema import parse_recipe

    # Per transform: the dataset, the fast PV, the loop, and the extra transform
    # keys the schema requires. One table, so a transform added to a knob row has
    # exactly one place to grow a trainer -- a row claiming a transform with no
    # trainer here fails first, which is the table doing its job.
    SHAPES: dict[str, dict] = {
        "sft": {
            "dataset": "examples/data/tiny-sft.jsonl",
            "steps": 2,
            "sensor": "probe.loss",
            "knob": "anchor.lambda",
            "document": {"lora": {}},  # the SFT anchor's reference is the adapter disabled
        },
        "dpo": {
            "dataset": "examples/data/tiny-dpo.jsonl",
            "steps": 2,
            "sensor": "probe.drift/mse",
            "knob": "anchor.lambda",
        },
        "distill": {
            "dataset": "examples/data/tiny-sft.jsonl",
            "steps": 2,
            "sensor": "probe.kl",
            "knob": "distill.weight",
            "extra": {"teacher_model": MODEL, "temperature": 2.0},
        },
    }

    def one(kind: str):
        shape = SHAPES[kind]
        transform = {"kind": kind, "dataset": shape["dataset"], **shape.get("extra", {})}
        preserve: list[dict] = []
        controllers: dict = {}
        if shape.get("sensor"):
            preserve.append(
                {
                    "probe": "gsm8k-mini",
                    "setpoint": "within 3% of baseline",
                    "sensor": shape["sensor"],
                }
            )
            controllers = {
                "anchor": {
                    "law": "pi",
                    "mode": "guard",
                    "knob": shape["knob"],
                    "bounds": [0.5, 2.0],
                    "gains": {"k_p": 40.0, "k_i": 2.0},
                }
            }
        preserve.append({"probe": "format-invariants", "setpoint": "no-regression"})
        document = {
            "run": {"id": f"caps-{kind}", "seed": 0},
            "model": MODEL,
            "transform": transform,
            "budget": {"steps": shape["steps"]},
            "preserve": preserve,
            "controllers": controllers,
            "guardrails": ["nan_halt"],
            "report": f"out/caps-{kind}/",
            **shape.get("document", {}),
        }
        assert yaml.safe_dump(document)
        compiled = compile_recipe(parse_recipe(document, source="<caps>"))
        trainer, _tok = build_trainer(compiled.recipe, compiled, steps=shape["steps"])
        return trainer

    return {kind: one(kind) for kind in SHAPES}


@pytest.mark.parametrize("knob", sorted(TRL.knobs))
def test_every_declared_knob_row_is_exercised_on_the_transforms_it_claims(
    knob: str, trainers
) -> None:
    """The getter is **called**, on a real trainer, at the lifecycle point the
    kernel calls it at. A row that cannot be read there is declared unusable and
    refused at compile rather than crashing the run."""
    from actuator.adapters.trl.host import TRLHost

    binding = TRL.knobs[knob]
    assert binding.name == knob, "the row's own name must match its key"
    for kind in sorted(binding.transforms):
        host = TRLHost(
            trainer=trainers[kind],
            checkpoint_dir=tempfile.mkdtemp(prefix="actuator-caps-"),
        )
        get, set_ = host._accessors(knob)
        if not binding.readable_before_train:
            # The row declares it unreadable here; prove that is true rather than
            # taking the table's word for it.
            with pytest.raises(AttributeError):
                get()
            continue
        value = get()
        assert isinstance(value, float)
        set_(value)
        assert get() == pytest.approx(value)
