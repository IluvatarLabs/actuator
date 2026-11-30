"""Functional proof for the stock local TRL GRPO host.

The tiny local fixture proves only the native plumbing that Actuator can break:

* stock generation reaches the real reward callable with the same completions,
  token IDs, and row metadata before native group normalization updates the model;
* Actuator's shipped finite-gradient guard preserves a finite native update; and
* native CPU resume restores model, AdamW, scheduler/RNG step, and Actuator state.

The output-length reward is a deterministic plumbing probe over real generated
text. It is not an extraction reward and does not qualify Qwen, SQuAD, MPS,
task quality, coverage or resources.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")

from actuator.adapters.trl.attach import attach
from examples.native_grpo import (
    build_native_grpo_trainer,
    fixed_grpo_config,
    fixed_recipe,
)

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
MODEL_REVISION = "4b10ebee6e13a2669155516652960f50984399fd"
SEED = 0


@pytest.fixture(scope="module")
def tiny_qwen_snapshot() -> str:
    """Resolve the reviewed fixture revision without a network fallback."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=MODEL,
        revision=MODEL_REVISION,
        local_files_only=True,
    )


@pytest.fixture(scope="module")
def prompt_dataset():
    """Two real prompt rows let checkpoint-1 resume onto a distinct second row."""
    from datasets import Dataset

    return Dataset.from_list(
        [
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": "Reply briefly with the name of one primary color.",
                    }
                ],
                "answer": json.dumps(["red", "blue", "yellow"]),
                "example_id": "color",
            },
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": "Reply briefly with the result of two plus two.",
                    }
                ],
                "answer": json.dumps(["4", "four"]),
                "example_id": "addition",
            },
        ]
    )


class OutputLengthReward:
    """Record native reward inputs and prefer shorter generated text."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        *,
        prompts,
        completions,
        completion_ids,
        answer,
        example_id,
        **_kwargs,
    ) -> list[float]:
        contents = [completion[0]["content"] for completion in completions]
        rewards = [-float(len(content.strip())) for content in contents]
        self.calls.append(
            {
                "prompts": prompts,
                "completions": completions,
                "completion_ids": completion_ids,
                "answer": answer,
                "example_id": example_id,
                "rewards": rewards,
            }
        )
        return rewards


def _build(
    root: Path,
    *,
    model_path: str,
    dataset,
    reward: OutputLengthReward,
    steps: int,
    save_steps: int | None = None,
):
    kwargs = fixed_grpo_config(
        steps=steps,
        device="cpu",
        max_completion_length=8,
    )
    # The tiny fixture needs a visible one-step update, while the real method
    # keeps the fixed public learning rate.
    kwargs["learning_rate"] = 5e-3
    if save_steps is not None:
        # The resume proof retains checkpoint-1 while the reference reaches
        # step 2.
        kwargs["save_steps"] = save_steps
        kwargs["save_total_limit"] = None
    return build_native_grpo_trainer(
        model_path=model_path,
        train_dataset=dataset,
        reward_func=reward,
        output_dir=root,
        device="cpu",
        grpo_config_kwargs=kwargs,
    )


def _model_state(model) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _optimizer_state_by_parameter_name(trainer) -> dict[str, dict[str, object]]:
    parameter_names = {
        id(parameter): name for name, parameter in trainer.model.named_parameters()
    }
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    return {
        parameter_names[id(parameter)]: {
            name: value.detach().cpu().clone()
            if isinstance(value, torch.Tensor)
            else value
            for name, value in state.items()
        }
        for parameter, state in optimizer.state.items()
        if id(parameter) in parameter_names
    }


def _assert_nested_state_equal(
    actual: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert actual.keys() == expected.keys()
    for name, expected_value in expected.items():
        actual_value = actual[name]
        if isinstance(expected_value, torch.Tensor):
            assert isinstance(actual_value, torch.Tensor)
            torch.testing.assert_close(
                actual_value, expected_value, rtol=0.0, atol=0.0
            )
        elif isinstance(expected_value, dict):
            assert isinstance(actual_value, dict)
            _assert_nested_state_equal(actual_value, expected_value)
        else:
            assert actual_value == expected_value


def _close_run(run) -> None:
    run.session.audit.close()
    run.close()


def test_guarded_attachment_preserves_finite_native_grpo_update(
    tmp_path: Path,
    tiny_qwen_snapshot: str,
    prompt_dataset,
) -> None:
    """Catch the standard guard changing a finite stock loss or optimizer step."""
    from transformers import set_seed

    native_reward = OutputLengthReward()
    attached_reward = OutputLengthReward()
    native, _ = _build(
        tmp_path / "bare",
        model_path=tiny_qwen_snapshot,
        dataset=prompt_dataset,
        reward=native_reward,
        steps=1,
    )
    attached, _ = _build(
        tmp_path / "attached",
        model_path=tiny_qwen_snapshot,
        dataset=prompt_dataset,
        reward=attached_reward,
        steps=1,
    )

    set_seed(SEED)
    native.train()
    set_seed(SEED)
    recipe = fixed_recipe(run_id="native-grpo-attachment", steps=1)
    assert recipe["run"]["seed"] == SEED
    assert recipe["knobs"] == {}
    assert set(recipe["controllers"]) == {"nan_halt"}
    run = attach(
        attached,
        recipe,
        audit_path=tmp_path / "attached.jsonl",
        run_key="native-grpo-attachment",
    )
    try:
        run.train(steps=1)
    finally:
        _close_run(run)

    assert native_reward.calls[0] == attached_reward.calls[0]
    _assert_nested_state_equal(_model_state(attached.model), _model_state(native.model))
    _assert_nested_state_equal(
        _optimizer_state_by_parameter_name(attached),
        _optimizer_state_by_parameter_name(native),
    )


def test_native_cpu_resume_restores_rollout_update_adam_and_actuator_state(
    tmp_path: Path,
    tiny_qwen_snapshot: str,
    prompt_dataset,
) -> None:
    """Catch resume restarting sampling, AdamW, scheduler, or callback state."""
    from actuator.adapters.trl.callback import ActuatorCallback

    run_key = "native-grpo-resume"
    reference_reward = OutputLengthReward()
    reference, _ = _build(
        tmp_path / "reference",
        model_path=tiny_qwen_snapshot,
        dataset=prompt_dataset,
        reward=reference_reward,
        steps=2,
        save_steps=1,
    )
    reference_run = attach(
        reference,
        fixed_recipe(run_id=run_key, steps=2),
        audit_path=tmp_path / "reference.jsonl",
        run_key=run_key,
    )
    try:
        reference.train()
        checkpoint = Path(reference.args.output_dir) / "checkpoint-1"
        assert (checkpoint / "model.safetensors").is_file()
        assert (checkpoint / "optimizer.pt").is_file()
        assert (checkpoint / "scheduler.pt").is_file()
        assert (checkpoint / "rng_state.pth").is_file()
        trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
        assert trainer_state["global_step"] == 1
        callback_state = trainer_state["stateful_callbacks"]["ActuatorCallback"]
        assert callback_state["args"] == {"run_key": run_key}
        checkpoint_actuator = callback_state["attributes"]["kernel_state"]
        assert {
            entry[0] for entry in checkpoint_actuator["controllers"]
        } == {"nan_halt"}
        expected_model = _model_state(reference.model)
        expected_optimizer = _optimizer_state_by_parameter_name(reference)
        expected_scheduler = reference.lr_scheduler.state_dict()
        expected_actuator = reference_run.session.state_dict()
        expected_second_rollout = reference_reward.calls[1]
    finally:
        _close_run(reference_run)

    resumed_reward = OutputLengthReward()
    resumed, _ = _build(
        tmp_path / "resumed",
        model_path=tiny_qwen_snapshot,
        dataset=prompt_dataset,
        reward=resumed_reward,
        steps=2,
    )
    resumed_run = attach(
        resumed,
        fixed_recipe(run_id=run_key, steps=2),
        audit_path=tmp_path / "resumed.jsonl",
        run_key=run_key,
    )
    try:
        resumed.train(resume_from_checkpoint=str(checkpoint))
        actual_model = _model_state(resumed.model)
        actual_optimizer = _optimizer_state_by_parameter_name(resumed)
        actual_scheduler = resumed.lr_scheduler.state_dict()
        actual_actuator = resumed_run.session.state_dict()
        resumed_callback = next(
            callback
            for callback in resumed.callback_handler.callbacks
            if isinstance(callback, ActuatorCallback)
        )
    finally:
        _close_run(resumed_run)

    assert resumed.state.global_step == 2
    assert len(resumed_reward.calls) == 1
    assert resumed_reward.calls[0] == expected_second_rollout
    _assert_nested_state_equal(actual_model, expected_model)
    _assert_nested_state_equal(actual_optimizer, expected_optimizer)
    _assert_nested_state_equal(actual_scheduler, expected_scheduler)
    assert resumed_callback.kernel_state is not None
    assert resumed_callback.kernel_state["graph"] == checkpoint_actuator["graph"]
    assert resumed_callback.kernel_state["controllers"] == (
        checkpoint_actuator["controllers"]
    )
    assert resumed_callback.kernel_state["knobs"] == checkpoint_actuator["knobs"]
    assert resumed_callback.kernel_state["signals"] == checkpoint_actuator["signals"]
    assert actual_actuator["graph"] == expected_actuator["graph"]
    assert actual_actuator["controllers"] == expected_actuator["controllers"]
    assert actual_actuator["knobs"] == expected_actuator["knobs"]
    assert actual_actuator["signals"] == expected_actuator["signals"]
    assert {
        int(state["step"].item())
        for state in actual_optimizer.values()
        if "step" in state
    } == {2}, "AdamW restarted instead of restoring checkpoint-1"
