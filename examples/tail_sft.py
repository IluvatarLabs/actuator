#!/usr/bin/env python
"""Run fixed TailSFT filtering (arXiv 2608.25756) inside TRL's ordinary local SFT trainer.

TailSFT caches each source example's initial mean assistant-token cross entropy.
On every eight-example training forward it drops the two smallest signed margins
(``current_mean_ce - initial_mean_ce``) and returns the ordinary token-mean CE
over the other six examples.  One collator wrapper ends the target labels at
Qwen's final assistant EOT while preserving TRL's rendered input IDs and
padding.  TRL still owns chat preparation, the model forward, backward, AdamW,
scheduling, and checkpoint/resume.  Actuator's existing attachment adds only
its shipped non-finite-gradient guard.

The cache is constructed before ``Trainer.train`` from the explicit initial
model and the trainer-prepared rows.  Native resume must therefore construct
this trainer from the same initial model, tokenizer, and data, then pass the
trained checkpoint only to ``trainer.train(resume_from_checkpoint=...)``.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from trl import SFTTrainer

from actuator.recipes.presets import apply_presets

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase


SELECTION_BATCH_SIZE = 8
TAIL_FILTER_FRACTION = 0.25
_EXAMPLE_IDS = "tail_example_ids"


class _TailBatchCollator:
    """Carry source IDs and end target labels at the final assistant EOT."""

    def __init__(
        self,
        native_collator: Callable[..., dict[str, Any]],
        *,
        eot_token_id: int,
        carry_example_ids: bool = True,
    ) -> None:
        self.native_collator = native_collator
        self.eot_token_id = eot_token_id
        self.carry_example_ids = carry_example_ids

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self.native_collator(examples)
        labels = batch.get("labels")
        if labels is None or labels.ndim != 2:
            raise ValueError("TailSFT requires one padded label row per example")
        for row in labels:
            eot_positions = (row == self.eot_token_id).nonzero(as_tuple=True)[0]
            if eot_positions.numel() == 0:
                raise ValueError("TailSFT final assistant labels must contain an EOT")
            row[int(eot_positions[-1]) + 1 :] = -100
        if self.carry_example_ids:
            batch[_EXAMPLE_IDS] = [example["example_id"] for example in examples]
        return batch


def _sequence_cross_entropy(
    hidden_states: Any,
    labels: Any,
    output_head: Any,
) -> tuple[Any, Any, Any]:
    """Return target-token sums, counts, and means without full-position logits."""
    import torch
    import torch.nn.functional as F

    shift_hidden = hidden_states[..., :-1, :]
    shift_labels = labels[..., 1:]
    mask = shift_labels != -100
    counts = mask.sum(dim=-1)
    if torch.any(counts == 0):
        raise ValueError("every TailSFT example must retain at least one target token")
    valid_hidden = shift_hidden[mask]
    valid_labels = shift_labels[mask]
    token_ce = F.linear_cross_entropy(
        valid_hidden,
        output_head.weight,
        valid_labels,
        linear_bias=output_head.bias,
        reduction="none",
        options=torch.nn.LinearCrossEntropyOptions(batch_chunk_size=256),
    )
    sequence_ids = (
        torch.arange(labels.size(0), device=labels.device)
        .unsqueeze(1)
        .expand_as(mask)[mask]
    )
    sums = token_ce.new_zeros(labels.size(0)).index_add_(0, sequence_ids, token_ce)
    return sums, counts, sums / counts


class TailSFTTrainer(SFTTrainer):
    """Stock ``SFTTrainer`` with only the source-faithful TailSFT loss seam."""

    def __init__(
        self,
        *trainer_args: Any,
        filter_fraction: float,
        trace: list[dict[str, Any]] | None = None,
        **trainer_kwargs: Any,
    ) -> None:
        fraction = float(filter_fraction)
        if fraction not in {0.0, TAIL_FILTER_FRACTION}:
            raise ValueError("local TailSFT supports only f=0 or static f=0.25")
        config = trainer_kwargs.get("args")
        _validate_local_config(config)
        super().__init__(*trainer_args, **trainer_kwargs)

        if len(self.train_dataset) == 0 or len(self.train_dataset) % SELECTION_BATCH_SIZE:
            raise ValueError("TailSFT data must contain a nonzero multiple of eight examples")
        if "example_id" not in self.train_dataset.column_names:
            raise ValueError("prepared TailSFT data lost its example_id column")
        eot_token_id = self.processing_class.convert_tokens_to_ids("<|im_end|>")
        if not isinstance(eot_token_id, int) or eot_token_id < 0:
            raise ValueError("TailSFT requires Qwen's <|im_end|> token")
        self.data_collator = _TailBatchCollator(
            self.data_collator,
            eot_token_id=eot_token_id,
        )
        self.filter_fraction = fraction
        self.tail_trace = trace
        self.initial_scoring_seconds = 0.0
        self.filtering_seconds: float | None = (
            0.0 if not fraction or trace is not None else None
        )
        if fraction:
            import torch

            if next(self.model.parameters()).device.type == "mps":
                torch.mps.synchronize()
            started = time.perf_counter()
            cache = self._cache_initial_mean_ce()
            self.initial_scoring_seconds = time.perf_counter() - started
        else:
            cache = {}
        self.initial_loss_cache = MappingProxyType(cache)

        # Transformers documents this switch for custom compute_loss reductions.
        # With GA=1 it prevents a pre-filter label count from rescaling the
        # survivor-only token mean.
        self.model_accepts_loss_kwargs = False

    def _cache_initial_mean_ce(self) -> dict[str, float]:
        import torch

        cache: dict[str, float] = {}
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for start in range(0, len(self.train_dataset), SELECTION_BATCH_SIZE):
                    examples = [
                        self.train_dataset[index]
                        for index in range(start, start + SELECTION_BATCH_SIZE)
                    ]
                    batch = self._prepare_inputs(self.data_collator(examples))
                    example_ids = batch.pop(_EXAMPLE_IDS)
                    outputs = self.model.base_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    )
                    _, _, means = _sequence_cross_entropy(
                        outputs.last_hidden_state,
                        batch["labels"],
                        self.model.get_output_embeddings(),
                    )
                    for example_id, value in zip(
                        example_ids, means.detach().cpu().tolist(), strict=True
                    ):
                        if example_id in cache:
                            raise ValueError(f"duplicate TailSFT example_id: {example_id!r}")
                        if not math.isfinite(value):
                            raise ValueError(f"non-finite initial CE for {example_id!r}")
                        cache[example_id] = float(value)
        finally:
            self.model.train(was_training)
        return cache

    def initial_cache_records(self) -> list[dict[str, Any]]:
        """Return the immutable initial-policy values in source order."""
        if self.filter_fraction == 0.0:
            return []
        return [
            {
                "example_id": example_id,
                "initial_mean_ce": self.initial_loss_cache[example_id],
            }
            for example_id in self.train_dataset["example_id"]
        ]

    def compute_loss(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        import torch

        model_inputs = dict(inputs)
        example_ids = model_inputs.pop(_EXAMPLE_IDS, None)
        if not model.training:
            return super().compute_loss(
                model,
                model_inputs,
                return_outputs=return_outputs,
                num_items_in_batch=None,
            )
        if self.filter_fraction == 0.0:
            return super().compute_loss(
                model,
                model_inputs,
                return_outputs=return_outputs,
                num_items_in_batch=None,
            )
        if example_ids is None:
            raise ValueError("TailSFT training batch is missing source example IDs")
        if len(example_ids) != SELECTION_BATCH_SIZE:
            raise ValueError("TailSFT requires an eight-example selection forward")

        labels = model_inputs.get("labels")
        if labels is None:
            raise ValueError("TailSFT requires trainer-prepared labels")
        outputs = model.base_model(
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs["attention_mask"],
            use_cache=False,
        )
        if self.filtering_seconds is not None:
            if next(model.parameters()).device.type == "mps":
                torch.mps.synchronize()
            filtering_started = time.perf_counter()
        else:
            filtering_started = None
        sums, counts, current_means = _sequence_cross_entropy(
            outputs.last_hidden_state,
            labels,
            model.get_output_embeddings(),
        )
        initial = current_means.new_tensor(
            [self.initial_loss_cache[example_id] for example_id in example_ids]
        )
        margins = current_means.detach() - initial
        margin_values = margins.cpu().tolist()
        order = sorted(
            range(len(example_ids)),
            key=lambda index: (margin_values[index], example_ids[index]),
        )
        drop_count = math.floor(len(example_ids) * self.filter_fraction + 0.5)
        retained = [True] * len(example_ids)
        for index in order[:drop_count]:
            retained[index] = False
        retained_mask = counts.new_tensor(retained, dtype=torch.bool)
        retained_tokens = counts[retained_mask].sum()
        loss = sums[retained_mask].sum() / retained_tokens

        if self.tail_trace is not None:
            self.tail_trace.append(
                {
                    "optimizer_step": int(self.state.global_step),
                    "example_ids": list(example_ids),
                    "initial_mean_ce": initial.detach().cpu().tolist(),
                    "current_mean_ce": current_means.detach().cpu().tolist(),
                    "margin": margin_values,
                    "retained": retained,
                    "dropped_count": drop_count,
                    "retained_count": len(example_ids) - drop_count,
                    "target_tokens": counts.detach().cpu().tolist(),
                    "retained_target_tokens": int(retained_tokens.detach().cpu()),
                    "all_target_tokens": int(counts.sum().detach().cpu()),
                    "loss": float(loss.detach().cpu()),
                }
            )
        if filtering_started is not None:
            self.filtering_seconds += time.perf_counter() - filtering_started
        return (loss, outputs) if return_outputs else loss


def _validate_local_config(config: Any) -> None:
    """Refuse native options that alter the fixed local selection/loss meaning."""
    if config is None:
        raise TypeError("TailSFT requires an explicit SFTConfig")
    if config.per_device_train_batch_size != SELECTION_BATCH_SIZE:
        raise ValueError("local TailSFT fixes per_device_train_batch_size=8")
    if config.gradient_accumulation_steps != 1:
        raise ValueError("local TailSFT fixes gradient_accumulation_steps=1")
    if not config.dataloader_drop_last:
        raise ValueError("local TailSFT requires full eight-example selection batches")
    if not config.completion_only_loss or not config.assistant_only_loss:
        raise ValueError("TailSFT requires completion-only final-assistant labels")
    if config.loss_type != "chunked_nll":
        raise ValueError("TailSFT requires stock loss_type='chunked_nll'")
    if config.packing or config.padding_free:
        raise ValueError("TailSFT source identity requires unpacked padded sequences")
    if config.use_liger_kernel or config.gradient_checkpointing:
        raise ValueError("TailSFT local proof disables Liger and gradient checkpointing")
    if config.fp16 or config.bf16:
        raise ValueError("TailSFT local proof requires FP32 training")
    if config.average_tokens_across_devices:
        raise ValueError("TailSFT uses its retained-token denominator on one local forward")
    if config.deepspeed or config.fsdp:
        raise ValueError("TailSFT is qualified only for the one-device local Trainer")
    if config.remove_unused_columns:
        raise ValueError("TailSFT must retain immutable example_id through the collator")


def _validate_dataset(train_dataset: "Dataset") -> None:
    required = {"example_id", "prompt", "completion"}
    missing = required - set(train_dataset.column_names)
    if missing:
        raise ValueError(f"TailSFT dataset is missing columns: {sorted(missing)}")
    seen: set[str] = set()
    for index, row in enumerate(train_dataset):
        example_id = row["example_id"]
        if not isinstance(example_id, str) or not example_id:
            raise ValueError(f"row {index} has no immutable string example_id")
        if example_id in seen:
            raise ValueError(f"duplicate TailSFT example_id: {example_id!r}")
        seen.add(example_id)
        completion = row["completion"]
        if (
            not isinstance(completion, (list, tuple))
            or len(completion) != 1
            or not isinstance(completion[0], Mapping)
            or completion[0].get("role") != "assistant"
            or not isinstance(completion[0].get("content"), str)
        ):
            raise ValueError(
                f"row {index} must contain exactly one final assistant completion"
            )


def build_tail_sft_trainer(
    *,
    initial_model_path: str | Path,
    train_dataset: "Dataset",
    output_dir: str | Path,
    device: str,
    filter_fraction: float,
    trace: list[dict[str, Any]] | None,
    sft_config_kwargs: Mapping[str, Any],
) -> tuple[Any, "PreTrainedTokenizerBase"]:
    """Build TailSFT from one explicit initial model and TRL-prepared dataset."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("local TailSFT supports WORLD_SIZE=1 only")
    if device not in {"cpu", "mps"}:
        raise ValueError(f"unsupported local device: {device!r}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    model_path = Path(initial_model_path).expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError("initial_model_path must be an explicit local model directory")
    _validate_dataset(train_dataset)

    config = SFTConfig(
        output_dir=str(Path(output_dir).expanduser().resolve()),
        **dict(sft_config_kwargs),
    )
    if config.use_cpu != (device == "cpu"):
        raise ValueError("SFTConfig use_cpu does not match the requested device")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.chat_template is None:
        raise ValueError("TailSFT requires the initial model's chat template")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.float32,
    )
    if model.config.model_type != "qwen2":
        raise ValueError("local TailSFT is qualified only for Qwen2 causal LMs")
    output_head = model.get_output_embeddings()
    if not isinstance(output_head, torch.nn.Linear) or output_head.bias is not None:
        raise ValueError("local TailSFT requires Qwen2's bias-free linear LM head")
    trainer = TailSFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        filter_fraction=filter_fraction,
        trace=trace,
    )
    if trainer.args.world_size != 1 or trainer.args.device.type != device:
        raise ValueError(
            "TailSFT requires the requested single local device; Trainer selected "
            f"world_size={trainer.args.world_size}, device={trainer.args.device.type}"
        )
    if trainer.model.dtype != torch.float32:
        raise ValueError("TailSFT requires FP32 model weights")
    return trainer, tokenizer


def fixed_tail_sft_config(
    *,
    steps: int,
    device: str,
    max_length: int,
    seed: int,
) -> dict[str, Any]:
    """Return the fixed local TailSFT host values as ``SFTConfig`` kwargs."""
    import torch

    if steps <= 0 or max_length <= 0:
        raise ValueError("steps and max_length must be positive")
    if device not in {"cpu", "mps"}:
        raise ValueError(f"unsupported local device: {device!r}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return {
        "per_device_train_batch_size": SELECTION_BATCH_SIZE,
        "gradient_accumulation_steps": 1,
        "dataloader_drop_last": True,
        "max_steps": steps,
        "learning_rate": 2e-5,
        "lr_scheduler_type": "linear",
        "warmup_steps": 0,
        "optim": "adamw_torch",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "max_length": max_length,
        "completion_only_loss": True,
        "assistant_only_loss": True,
        "packing": False,
        "padding_free": False,
        "shuffle_dataset": False,
        "train_sampling_strategy": "random",
        "loss_type": "chunked_nll",
        "router_aux_loss_coef": 0.0,
        "gradient_checkpointing": False,
        "use_liger_kernel": False,
        "fp16": False,
        "bf16": False,
        "tf32": False,
        "torch_compile": False,
        "average_tokens_across_devices": False,
        "remove_unused_columns": False,
        "use_cpu": device == "cpu",
        "seed": seed,
        "data_seed": seed,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "report_to": "none",
        "push_to_hub": False,
        "eval_strategy": "no",
        "dataloader_num_workers": 0,
        "save_strategy": "steps",
        "save_steps": steps,
        "save_total_limit": 1,
        "save_only_model": False,
    }


def fixed_recipe(*, run_id: str, steps: int, seed: int) -> dict[str, Any]:
    """Attach the shipped finite-gradient guard without an adaptive coefficient."""
    base = {
        "run": {"id": run_id, "seed": seed},
        "budget": {"total_optimizer_steps": steps},
        "signals": {},
        "knobs": {},
        "controllers": {},
    }
    return apply_presets(base, ["nan_halt"])
