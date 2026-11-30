#!/usr/bin/env python
"""Run a fixed local GRPO stage through stock TRL and Actuator attachment.

TRL owns generation, reward collection, group-relative advantage normalization,
the GRPO loss, backward, AdamW, scheduler, and checkpoints. Actuator's existing
callback observes the optimizer boundary with its shipped non-finite-gradient
guard and no adaptive coefficient.

The input is an explicit local model directory and your own local JSONL dataset
whose rows contain raw ``prompt`` messages, an ``answer`` column holding the
pack-standard answer JSON string, and any other reward metadata. The included
reward adapter only converts TRL's conversational output and accepted aliases
into ``squad_json_exact_match`` arguments.

Example::

    python examples/native_grpo.py \
      --model-path <local model directory> \
      --dataset-path <rows.jsonl> \
      --output-dir examples/out/native-grpo \
      --run-id native-grpo --device mps --steps 64 \
      --max-completion-length 128
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.adapters.trl.attach import attach, format_receipt
from actuator.probes.rubrics import squad_json_exact_match
from actuator.recipes.presets import apply_presets

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase
    from trl import GRPOTrainer


def squad_json_rewards(
    *,
    completions: Sequence[Sequence[Mapping[str, Any]]],
    answer: Sequence[str],
    **_kwargs: Any,
) -> list[float]:
    """Score TRL conversational completions with the existing SQuAD rubric."""
    if len(completions) != len(answer):
        raise ValueError("completions and answer labels must have equal length")
    rewards = []
    for completion, accepted_aliases in zip(completions, answer, strict=True):
        if (
            len(completion) != 1
            or completion[0].get("role") != "assistant"
            or not isinstance(completion[0].get("content"), str)
        ):
            raise ValueError("each GRPO completion must contain one assistant message")
        rewards.append(
            squad_json_exact_match(
                completion[0]["content"],
                accepted_aliases,
            )
        )
    return rewards


def _validate_local_config(config: Any, *, device: str) -> None:
    """Enforce the fixed method and the qualified one-device host boundary."""
    if config.per_device_train_batch_size != 4:
        raise ValueError("this GRPO stage fixes per_device_train_batch_size=4")
    if config.gradient_accumulation_steps != 1:
        raise ValueError("this GRPO stage fixes gradient_accumulation_steps=1")
    if config.generation_batch_size != 4 or config.steps_per_generation != 1:
        raise ValueError("this GRPO stage requires one four-completion group per update")
    if config.num_generations != 4:
        raise ValueError("this GRPO stage fixes num_generations=4")
    if config.loss_type != "grpo" or config.scale_rewards != "group":
        raise ValueError("this GRPO stage requires loss_type='grpo' and group reward scaling")
    if config.beta != 0.0:
        raise ValueError("this GRPO stage fixes beta=0 without a reference model")
    if config.temperature != 1.0 or config.top_p != 1.0:
        raise ValueError("this GRPO stage fixes temperature=1 and top_p=1")
    if config.use_vllm or config.use_transformers_continuous_batching:
        raise ValueError("this GRPO stage uses local model.generate without an inference server")
    if config.use_liger_kernel:
        raise ValueError("this GRPO stage uses TRL's unfused stock GRPO loss")
    if config.gradient_checkpointing:
        raise ValueError("this GRPO stage keeps the local rollout model cache enabled")
    if config.fp16 or config.bf16:
        raise ValueError("this GRPO stage requires FP32")
    if config.deepspeed or config.fsdp:
        raise ValueError("this GRPO stage is qualified only for the local Trainer")
    if config.use_cpu != (device == "cpu"):
        raise ValueError("GRPOConfig use_cpu does not match the requested device")


def build_native_grpo_trainer(
    *,
    model_path: str | Path,
    train_dataset: "Dataset",
    reward_func: Callable[..., list[float]],
    output_dir: str | Path,
    device: str,
    grpo_config_kwargs: Mapping[str, Any],
) -> tuple["GRPOTrainer", "PreTrainedTokenizerBase"]:
    """Build stock GRPO from an explicit local model, dataset, and reward."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("this GRPO stage is qualified only with WORLD_SIZE=1")
    if device not in {"cpu", "mps"}:
        raise ValueError(f"unsupported local device: {device!r}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    local_model = Path(model_path).expanduser().resolve()
    if not local_model.is_dir():
        raise ValueError("model_path must be an explicit local snapshot directory")
    required_columns = {"prompt", "answer"}
    missing_columns = required_columns - set(train_dataset.column_names)
    if missing_columns:
        raise ValueError(
            f"GRPO dataset is missing required columns: {sorted(missing_columns)}"
        )
    if len(train_dataset) == 0:
        raise ValueError("GRPO dataset contains no examples")
    if not callable(reward_func):
        raise TypeError("reward_func must be callable")

    config = GRPOConfig(
        output_dir=str(Path(output_dir).expanduser().resolve()),
        **dict(grpo_config_kwargs),
    )
    _validate_local_config(config, device=device)
    tokenizer = AutoTokenizer.from_pretrained(local_model, local_files_only=True)
    if tokenizer.chat_template is None:
        raise ValueError("native conversational GRPO requires a model chat template")
    model = AutoModelForCausalLM.from_pretrained(
        local_model,
        local_files_only=True,
        dtype=torch.float32,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    if trainer.args.world_size != 1 or trainer.args.device.type != device:
        raise ValueError(
            "this GRPO stage requires the requested single local device; Trainer selected "
            f"world_size={trainer.args.world_size}, device={trainer.args.device.type}"
        )
    if trainer.model.dtype != torch.float32:
        raise ValueError("this GRPO stage requires FP32 model weights")
    return trainer, tokenizer


def fixed_grpo_config(
    *,
    steps: int,
    device: str,
    max_completion_length: int,
) -> dict[str, Any]:
    """Return the fixed native GRPO values as ``GRPOConfig`` kwargs."""
    import torch

    if steps <= 0:
        raise ValueError("steps must be positive")
    if max_completion_length <= 0:
        raise ValueError("max_completion_length must be positive")
    if device not in {"cpu", "mps"}:
        raise ValueError(f"unsupported local device: {device!r}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return {
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "generation_batch_size": 4,
        "max_steps": steps,
        "learning_rate": 1e-6,
        "lr_scheduler_type": "linear",
        "warmup_steps": 0,
        "optim": "adamw_torch",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "num_generations": 4,
        "max_completion_length": max_completion_length,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": None,
        "repetition_penalty": 1.0,
        "generation_kwargs": None,
        "use_vllm": False,
        "use_transformers_continuous_batching": False,
        "beta": 0.0,
        "num_iterations": 1,
        "epsilon": 0.2,
        "epsilon_high": None,
        "delta": None,
        "loss_type": "grpo",
        "scale_rewards": "group",
        "importance_sampling_level": "token",
        "multi_objective_aggregation": "sum_then_normalize",
        "reward_weights": None,
        "mask_truncated_completions": False,
        "off_policy_mask_threshold": None,
        "top_entropy_quantile": 1.0,
        "entropy_coef": 0.0,
        "use_adaptive_entropy": False,
        "router_aux_loss_coef": 0.0,
        "disable_dropout": False,
        "remove_unused_columns": False,
        "shuffle_dataset": True,
        "gradient_checkpointing": False,
        "use_liger_kernel": False,
        "fp16": False,
        "bf16": False,
        "tf32": False,
        "torch_compile": False,
        "use_cpu": device == "cpu",
        "seed": 0,
        "data_seed": 0,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "log_completions": False,
        "report_to": "none",
        "push_to_hub": False,
        "eval_strategy": "no",
        "dataloader_num_workers": 0,
        "save_strategy": "steps",
        "save_steps": steps,
        "save_total_limit": 1,
        "save_only_model": False,
    }


def fixed_recipe(*, run_id: str, steps: int) -> dict[str, Any]:
    """Attach the shipped finite-gradient guard without an adaptive coefficient."""
    base = {
        "run": {"id": run_id, "seed": 0},
        "budget": {"total_optimizer_steps": steps},
        "signals": {},
        "knobs": {},
        "controllers": {},
    }
    return apply_presets(base, ["nan_halt"])


def _local_dataset(path: str | Path) -> "Dataset":
    """Load one explicit local JSON dataset with the standard datasets reader."""
    from datasets import Dataset

    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise ValueError("dataset_path must be an explicit local JSON file")
    return Dataset.from_json(str(local_path))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--max-completion-length", type=int, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    trainer, tokenizer = build_native_grpo_trainer(
        model_path=args.model_path,
        train_dataset=_local_dataset(args.dataset_path),
        reward_func=squad_json_rewards,
        output_dir=args.output_dir / "trainer",
        device=args.device,
        grpo_config_kwargs=fixed_grpo_config(
            steps=args.steps,
            device=args.device,
            max_completion_length=args.max_completion_length,
        ),
    )
    run = attach(
        trainer,
        fixed_recipe(run_id=args.run_id, steps=args.steps),
        audit_path=args.output_dir / "audit.jsonl",
        run_key=args.run_id,
    )
    try:
        run.train(steps=args.steps)
        candidate = args.output_dir / "candidate"
        trainer.save_model(candidate)
        tokenizer.save_pretrained(candidate)
        print(format_receipt(run))
    finally:
        run.session.audit.close()
        run.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
