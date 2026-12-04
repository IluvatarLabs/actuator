"""Functional proof for native TRL GRPO with ML-native control attachment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from actuator.control import ControlConfig, SafetyConfig, attach_control

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")

pytestmark = pytest.mark.trl

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
MODEL_REVISION = "4b10ebee6e13a2669155516652960f50984399fd"
SEED = 0


@pytest.fixture(scope="module")
def tiny_qwen_snapshot() -> str:
    """Resolve the cached fixture revision without network fallback."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=MODEL,
        revision=MODEL_REVISION,
        local_files_only=True,
    )


@pytest.fixture(scope="module")
def prompt_dataset():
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
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path)
    args = GRPOConfig(
        output_dir=str(root),
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=8,
        max_steps=steps,
        learning_rate=5e-3,
        logging_steps=1,
        disable_tqdm=True,
        save_strategy="steps" if save_steps else "no",
        save_steps=save_steps or 500,
        report_to=[],
        use_cpu=True,
        seed=SEED,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    return trainer, tokenizer


def _model_state(model) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def test_ml_native_safety_attachment_preserves_finite_grpo_update(
    tmp_path: Path,
    tiny_qwen_snapshot: str,
    prompt_dataset,
) -> None:
    """Finite-gradient interlock leaves finite native GRPO updates bit-identical."""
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
    session = attach_control(
        attached,
        ControlConfig(safety=SafetyConfig(interlock=True, zclip=False)),
    )
    assert session.attached is True
    attached.train()

    assert native_reward.calls[0] == attached_reward.calls[0]
    for name, expected in _model_state(native.model).items():
        torch.testing.assert_close(_model_state(attached.model)[name], expected, rtol=0.0, atol=0.0)
