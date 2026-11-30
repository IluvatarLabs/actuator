"""TRL knowledge distillation: one combined backward through the student only."""

from __future__ import annotations

import tempfile

import pytest

pytest.importorskip("trl")

import torch

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def _recipe_document(*, steps: int = 2) -> dict:
    return {
        "run": {"id": "distill-build", "seed": 0},
        "model": MODEL,
        "transform": {
            "kind": "distill",
            "dataset": "examples/data/tiny-sft.jsonl",
            "teacher_model": MODEL,
            "temperature": 2.0,
        },
        "budget": {"steps": steps},
        "preserve": [
            {
                "probe": "gsm8k-mini",
                "setpoint": {"kind": "absolute", "value": 0.1},
                "sensor": "probe.kl",
            },
            {"probe": "format-invariants", "setpoint": "no-regression"},
        ],
        "controllers": {
            "teacher_fidelity": {
                "law": "pi",
                "mode": "guard",
                "knob": "distill.weight",
                "bounds": [0.25, 2.0],
                "gains": {"k_p": 1.0, "k_i": 0.1},
            }
        },
        "guardrails": ["nan_halt"],
        "report": "out/distill-build/",
    }


def _trainer(*, weight: float = 0.5, temperature: float = 2.0, max_steps: int = 2):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig

    from actuator.adapters.trl.distill import ActuatorDistillTrainer
    from actuator.adapters.trl.trainers import AnchorProbes

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    student = AutoModelForCausalLM.from_pretrained(MODEL)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL)
    dataset = Dataset.from_dict(
        {"text": [f"question {i} has answer {i + 1}" for i in range(16)]}
    )
    args = SFTConfig(
        output_dir=tempfile.mkdtemp(prefix="actuator-distill-"),
        per_device_train_batch_size=2,
        max_length=24,
        max_steps=max_steps,
        learning_rate=5e-3,
        logging_steps=1_000_000,
        disable_tqdm=True,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        use_liger_kernel=False,
        loss_type="nll",
    )
    probes = AnchorProbes.from_texts(
        ("two plus two equals four", "the capital of france is paris"),
        tokenizer,
        max_length=16,
    )
    return ActuatorDistillTrainer(
        model=student,
        teacher_model=teacher,
        teacher_source=MODEL,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        distill_probes=probes,
        probe_mask_policy="shifted_attention",
        distill_weight=weight,
        distill_temperature=temperature,
    )


def _batch(trainer):
    return trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))


def test_teacher_is_frozen_and_the_combined_loss_reaches_only_student_parameters() -> None:
    trainer = _trainer(weight=0.7)
    trainer.model.train()
    loss = trainer.compute_loss(trainer.model, _batch(trainer))
    assert loss.requires_grad
    loss.backward()
    assert any(parameter.grad is not None for parameter in trainer.model.parameters())
    assert all(not parameter.requires_grad for parameter in trainer.teacher_model.parameters())
    assert all(parameter.grad is None for parameter in trainer.teacher_model.parameters())
    assert trainer.teacher_model.training is False


def test_appliance_builds_the_explicit_teacher_distillation_path() -> None:
    from actuator.adapters.trl.appliance import build_trainer
    from actuator.adapters.trl.distill import ActuatorDistillTrainer
    from actuator.recipes.compile import compile_recipe
    from actuator.recipes.schema import parse_recipe

    document = _recipe_document()
    compiled = compile_recipe(parse_recipe(document, source="<distill-build>"))
    trainer, _tokenizer = build_trainer(compiled.recipe, compiled)
    assert isinstance(trainer, ActuatorDistillTrainer)
    assert trainer.actuator_distill.teacher_source == MODEL
    assert trainer.actuator_distill.temperature == pytest.approx(2.0)
    assert trainer.actuator_distill.weight == pytest.approx(0.25)
