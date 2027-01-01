"""Read the receipt's ``training`` block directly off a trained TRL trainer."""

from __future__ import annotations

import dataclasses
import enum
import importlib
import json
from importlib.metadata import version
from typing import Any

from transformers import EarlyStoppingCallback

from actuator.adapters.loading import experts_held
from actuator.adapters.trl._appliance_data import thinking_setting
from actuator.adapters.trl._appliance_runtime import expandable_segments_on
from actuator.adapters.trl._appliance_train import train_kwargs
from actuator.adapters.trl._methods_rewards import unscored
from actuator.adapters.trl.fastpath import _hub_kernels_active, checkpoint
from actuator.adapters.trl.progress import EXTRA, SpendLimitCallback, StopFileCallback
from actuator.adapters.trl.unsloth import versions
from actuator.adapters.trl.vllm_placement import resolve_readback_vllm_mode
from actuator.audit.evidence import digest_bytes

_ARGS = (
    "learning_rate",
    "gradient_accumulation_steps",
    "max_steps",
    "weight_decay",
    "seed",
    "load_best_model_at_end",
)
_OPTIONAL_ARGS = (
    "packing",
    "activation_offloading",
    "assistant_only_loss",
    "use_vllm",
    "vllm_mode",
)
_RECORDS = ("moe_chunk", "skald", "uni_mopd", "vocab_adapt", "init_adapter", "ssd")
_CHECKPOINT_CALLS = ("offloaded", "replayed", "torch_checkpoint", "skipped_replays")
_CHECKPOINT_PLAN = (
    "kept_layers",
    "total_layers",
    "budget_mib",
    "why_off",
    "mode",
    "dynamic_fallbacks",
)
_COUNTERS = {
    "fast_attention": ("actuator_attention_counts", "attention"),
    "fused_lora": ("actuator_lora_counts", "lora"),
    "fused_nf4": ("actuator_nf4_counts", "nf4"),
}


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    return value.value if isinstance(value, enum.Enum) else value


def read_back(trainer: Any, method: str) -> dict[str, Any]:
    """Read resolved training parameters, runtime metrics, and fast-path telemetry off ``trainer``."""
    args = trainer.args
    model = trainer.model
    recipe = trainer.actuator_recipe
    s = recipe.trainer_settings
    engine = s.engine or "trl"
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    custom = getattr(trainer, "actuator_custom_optim", None)
    liger = args.liger_kernel_config or getattr(trainer, "actuator_liger_kernel_config", None)
    callbacks = trainer.callback_handler.callbacks
    stopping = next((c for c in callbacks if isinstance(c, EarlyStoppingCallback)), None)
    history = trainer.state.log_history
    tokens = next((row["num_tokens"] for row in reversed(history) if "num_tokens" in row), None)
    final = next((row for row in reversed(history) if "train_runtime" in row), {})
    periodic = _plain(args.save_strategy) == "steps"
    length = getattr(args, "max_length", None) or getattr(args, "max_completion_length", None)
    batch = per_device_batch(trainer)

    told: dict[str, Any] = {
        "method": method,
        "steps": trainer.state.global_step,
        "per_device_train_batch_size": batch,
        "max_length": length,
        **{name: getattr(args, name) for name in _ARGS},
        **{name: getattr(args, name) for name in _OPTIONAL_ARGS if hasattr(args, name)},
        **_loss(trainer, method),
    }
    if batch != args.per_device_train_batch_size:
        told["batch_search_lowered_from"] = args.per_device_train_batch_size
    if hasattr(args, "padding_free"):
        told["padding_free"] = getattr(trainer, "padding_free", args.padding_free)
    served = zip(("use_vllm", "vllm_mode"), resolve_readback_vllm_mode(trainer, told), strict=True)
    told.update({name: value for name, value in served if value is not None})
    if method == "grpo":
        told.update(_rewards(trainer))
    bound = getattr(model, "max_seq_length", None) if engine == "unsloth" else None
    if bound is not None:
        told["max_seq_length"] = bound

    resolved = _resolved(trainer)
    stack = {name: version(name) for name in ("trl", "transformers", "torch", "peft")}
    if engine == "unsloth":
        stack.update(versions())
    missing = {}
    if tokens is None:
        missing["tokens_seen"] = f"TRL's {type(trainer).__name__} logs no num_tokens"
    if told["max_length"] is None and told.get("padding_free"):
        if engine == "actuator":
            missing["max_length"] = "padding-free without packing and no max_length declared"
        else:
            reach = "untruncated" if bound is None else f"Unsloth bound {bound}"
            missing["max_length"] = f"padding-free without packing ({reach})"
    told.update(
        training_engine=engine,
        versions=stack,
        warmup_ratio=args.warmup_steps,
        lr_scheduler_type=_plain(args.lr_scheduler_type),
        trainer_args={name: resolved.get(name) for name in recipe.trainer_args},
        expandable_segments=expandable_segments_on(),
        optim=custom or _plain(args.optim),
        optimizer_class=f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
        if optimizer is not None
        else None,
        use_liger_kernel=args.use_liger_kernel or liger is not None,
        attn_implementation=model.config._attn_implementation,
        quantization=_quantization(model),
        gradient_checkpointing=bool(args.gradient_checkpointing),
        precision={
            "dtype": str(model.dtype).removeprefix("torch."),
            "autocast": trainer.accelerator.mixed_precision != "no",
        },
        device=args.device.type,
        lora=_lora(model),
        tokens_seen=None if tokens is None else int(tokens),
        train_runtime_s=final.get("train_runtime"),
        trainer_args_sha256=digest_bytes(json.dumps(resolved, sort_keys=True).encode()),
        unmeasured=missing or None,
        report_to=list(args.report_to or ()),
        save_steps=args.save_steps if periodic else None,
        save_total_limit=args.save_total_limit if periodic else None,
        metric_for_best_model=args.metric_for_best_model if args.load_best_model_at_end else None,
        resume_from_checkpoint=train_kwargs(recipe).get("resume_from_checkpoint"),
        early_stopping_patience=None if stopping is None else stopping.early_stopping_patience,
        stopped=_stopped(trainer, stopping),
        lora_args={
            name: _plain(getattr(model.active_peft_config, name, None))
            for name in (recipe.lora_args if hasattr(model, "active_peft_config") else ())
        },
        model_args=dict(recipe.model_args),
        engine_args=dict(recipe.engine_args),
        qat_scheme=s.qat_scheme,
        chat_template=s.chat_template,
        enable_thinking=thinking_setting(recipe),
    )
    if liger is not None:
        told["liger_kernel_config"] = liger
    if engine == "actuator":
        told["fast_path"] = _fast_path(trainer)
        told["logging_nan_inf_filter"] = args.logging_nan_inf_filter
    for name in ("fp8_training", "experts_in_4bit"):
        if getattr(s, name) is not None:
            told[name] = getattr(s, name)
    if s.ple_cpu_offload:
        told["ple_cpu_offload"] = True
    record = trainer.actuator_record
    if "qat" in record:
        told["qat_warmup_steps"] = record["qat"]["warmup_steps"]
        told["qat_prepared"] = record["qat"]["prepared"]
    told.update({name: dict(record[name]) for name in _RECORDS if name in record})
    if "sparse_attention" in record:
        sa = record["sparse_attention"]
        told["sparse_attention"] = {**sa, **dict(sa.get("stats") or {})}
    return told


def _loss(trainer: Any, method: str) -> dict[str, Any]:
    """The weight and temperature of what is added to the loss."""
    args = trainer.args
    if hasattr(trainer, "distill_weight"):
        recipe = trainer.actuator_recipe
        own = recipe.transform.teacher_model == recipe.model
        told = {
            "temperature": trainer.distill_temperature,
            "distill_weight": trainer.distill_weight,
        }
        return {**told, "self_distill": True} if own else told
    if hasattr(args, "teacher_model_kind"):
        return {"teacher_model_kind": args.teacher_model_kind, "temperature": args.temperature}
    if not hasattr(args, "beta"):
        return {}
    told = {"beta": args.beta}
    if method in ("mopd", "distill"):
        told["temperature"] = args.temperature
    return told


def _rewards(trainer: Any) -> dict[str, Any]:
    history = trainer.state.log_history
    watch = getattr(trainer, "actuator_shortcuts", None)
    return {
        "reward": _run_mean(history, "reward"),
        "reward_std": _run_mean(history, "reward_std"),
        **unscored(trainer),
        **({} if watch is None else {"shortcuts": watch.summary()}),
    }


def _resolved(trainer: Any) -> dict[str, Any]:
    """Every argument the trainer ran with, where our trainers changed one as they ran it."""
    resolved = trainer.args.to_dict()
    resolved.pop("output_dir")
    settings = getattr(trainer, "async_config", None)
    loss = getattr(trainer, "_loss_cfg", None) or getattr(settings, "off_policy_loss", None)
    if loss is not None:
        own = getattr(loss, "loss_type", "trl")
        resolved["loss_type"] = trainer.loss_type if own == "trl" else own
    if getattr(getattr(trainer, "rollout_backend", None), "kind", None) == "vllm":
        resolved.update(use_vllm=True, vllm_mode="sequential")
    if getattr(trainer, "actuator_custom_optim", None) is not None:
        resolved["optim"] = trainer.actuator_custom_optim
    return resolved


def per_device_batch(trainer: Any) -> int:
    if not trainer.args.auto_find_batch_size:
        return trainer.args.per_device_train_batch_size
    return trainer._train_batch_size // max(1, trainer.args.n_gpu)


def _fast_path(trainer: Any) -> dict[str, dict[str, Any]]:
    """What each part of the fast path did: its calls since training began, or why it stood by."""
    reports = {part: dict(report) for part, report in trainer.actuator_fast_path.items()}
    for part, (attribute, module) in _COUNTERS.items():
        start = getattr(trainer, attribute, None)
        if start is not None and reports[part]["active"]:
            now = importlib.import_module(f"actuator.adapters.trl.fastpath.{module}").counts()
            reports[part]["calls"] = {name: now[name] - start.get(name, 0) for name in now}
    start = getattr(trainer, "actuator_checkpoint_counts", None) or {}
    for part, calls in (("checkpoint", "calls"), ("compile_layers", "checkpoint")):
        if reports.get(part, {}).get("active"):
            now = checkpoint.counts()
            plan = checkpoint.summary_for(trainer.model)
            reports[part]["checkpoint_skip"] = dict(plan)
            reports[part][calls] = {
                **{name: int(now[name]) - int(start.get(name, 0)) for name in _CHECKPOINT_CALLS},
                **{name: plan[name] for name in _CHECKPOINT_PLAN},
            }
    norm = reports.get("fused_norm", {})
    waited = str(norm.get("why_not") or "").startswith("Hub kernels are active")
    if waited and not norm.get("active") and not _hub_kernels_active(trainer.model):
        norm["why_not"] = (
            "Hub kernels were active at install, so fused_norm stood aside, but Hub kernels later "
            "fell back"
        )
    return reports


def _stopped(trainer: Any, stopping: Any) -> dict[str, Any] | None:
    """What ended the run before its last step."""
    step = int(trainer.state.global_step)
    for callback in trainer.callback_handler.callbacks:
        if isinstance(callback, StopFileCallback) and callback.stopped_at is not None:
            return {"by": "stop_request", "step": callback.stopped_at}
        if isinstance(callback, SpendLimitCallback) and callback.ledger.stopped_budget:
            if step < trainer.args.max_steps:
                return {"by": "spend_limit", "step": step, "note": EXTRA}
    note = getattr(trainer, "rollouts_ended", None)
    if note:
        return {"by": "rollouts", "step": step, "note": note}
    if stopping is None or step >= trainer.args.max_steps:
        return None
    waited = stopping.early_stopping_patience_counter >= stopping.early_stopping_patience
    return {"by": "early_stopping", "step": step} if waited else None


def _run_mean(history: list[dict[str, Any]], key: str) -> float | None:
    """The mean of ``key`` over the run's steps, a logged value standing for all since the last."""
    total = covered = 0.0
    last = 0
    for row in history:
        if any(name.startswith("eval_") for name in row):
            continue
        if key in row and row["step"] > last:
            total += row[key] * (row["step"] - last)
            covered += row["step"] - last
        last = row["step"]
    return total / covered if covered else None


def _quantization(model: Any) -> dict[str, Any] | None:
    config = getattr(model.config, "quantization_config", None)
    held, experts = experts_held(model)
    if config is None and not held:
        return None
    fields = config if isinstance(config, dict) else {} if config is None else config.to_dict()
    compute = fields.get("bnb_4bit_compute_dtype")
    named = ("load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant")
    told = {
        "quant_method": _plain(fields.get("quant_method")),
        **{name: fields.get(name) for name in named},
        "bnb_4bit_compute_dtype": None if compute is None else str(compute).removeprefix("torch."),
    }
    if experts:
        told.update(expert_parameters=experts, expert_parameters_4bit=held)
    return told


def _lora(model: Any) -> dict[str, Any] | None:
    config = getattr(model, "active_peft_config", None)
    if config is None or config.peft_type != "LORA":
        return None
    parameters = config.target_parameters
    return {
        "r": config.r,
        "alpha": config.lora_alpha,
        "dropout": config.lora_dropout,
        "targets": sorted(config.target_modules)
        if isinstance(config.target_modules, (set, list))
        else config.target_modules,
        **({"parameters": sorted(parameters)} if parameters else {}),
    }
