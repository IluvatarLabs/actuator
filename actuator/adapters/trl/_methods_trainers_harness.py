"""External-harness GRPO trainer builders (1-GPU sleep/wake and 2+ GPU async multi-LoRA)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Mapping
from typing import Any

from actuator.adapters.trl._methods_rewards import _vllm_arguments
from actuator.recipes.schema import ApplianceRecipe, hub_source


def uses_harness_sleep_wake(recipe: ApplianceRecipe) -> bool:
    from actuator.adapters.trl.environments import (
        resolve_harness_runtime_options,
        trains_on_harness,
    )

    if recipe.transform.kind != "grpo" or not trains_on_harness(recipe):
        return False
    exec_mode = resolve_harness_runtime_options(recipe)["execution_mode"]
    if exec_mode == "sleep_wake_1gpu" or os.environ.get("ACTUATOR_VLLM_SLEEP_MODE") == "1":
        return True
    if exec_mode == "shared_vllm_async":
        return False
    if recipe.trainer_args.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER"):
        return False
    import torch

    return (not torch.cuda.is_available()) or torch.cuda.device_count() <= 1


def _resolve_async_grpo_dtype(
    recipe: ApplianceRecipe,
    common: Mapping[str, Any],
    *,
    cuda_available: bool | None = None,
    bf16_supported: bool | None = None,
) -> str:
    explicit_dtype = (recipe.trainer_args or {}).get("dtype") or recipe.trainer_settings.dtype
    if explicit_dtype is not None:
        return str(explicit_dtype)
    if common.get("bf16") is True:
        return "bfloat16"
    if common.get("fp16") is True:
        return "float16"
    if common.get("bf16") is False or common.get("use_cpu") is True:
        return "float32"
    if cuda_available is None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if bf16_supported is None and cuda_available:
                bf16_supported = bool(torch.cuda.is_bf16_supported())
        except ImportError:
            cuda_available = False
    if cuda_available:
        if bf16_supported is None:
            try:
                import torch

                bf16_supported = bool(torch.cuda.is_bf16_supported())
            except ImportError:
                bf16_supported = False
        return "bfloat16" if bf16_supported else "float16"
    return "float32"


def _build_harness_sleep_wake_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    *,
    common: dict[str, Any],
    peft_config: Any,
    opts: Mapping[str, Any],
    bridge: Any,
    task_dirs: Any,
    targets: Any,
    shaper: Any,
) -> Any:
    from trl import GRPOConfig

    from actuator.adapters.trl.async_grpo import SingleGpuHarnessGRPOTrainer
    from actuator.adapters.trl.grpo_health import GrpoHealthMonitor

    settings = recipe.trainer_settings
    num_generations = max(2, int(recipe.trainer_args.get("num_generations") or 4))
    vllm_url = recipe.trainer_args.get("vllm_server_base_url") or os.environ.get(
        "ACTUATOR_VLLM_SERVER"
    )
    init_adapter_path = opts["init_adapter_path"]
    graceful = bool(getattr(recipe.transform, "graceful_abstention", False))

    raw_grpo = {
        **common,
        "max_completion_length": settings.max_length,
        **_vllm_arguments(recipe, model=model),
    }
    valid_grpo = {f.name for f in dataclasses.fields(GRPOConfig)}
    filtered_grpo = {k: v for k, v in raw_grpo.items() if k in valid_grpo}
    if "generation_batch_size" not in filtered_grpo and "steps_per_generation" not in filtered_grpo:
        per_dev = max(1, int(filtered_grpo.get("per_device_train_batch_size") or 1))
        gas = max(1, int(filtered_grpo.get("gradient_accumulation_steps") or 1))
        if (per_dev * gas) % num_generations != 0:
            filtered_grpo["generation_batch_size"] = math.lcm(per_dev, num_generations)

    init_rank = 0
    if init_adapter_path is not None and (init_adapter_path / "adapter_config.json").is_file():
        try:
            cfg_doc = json.loads(
                (init_adapter_path / "adapter_config.json").read_text(encoding="utf-8")
            )
            if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("r"), int):
                init_rank = int(cfg_doc["r"])
        except (OSError, ValueError):
            init_rank = 0
    max_lora_rank = max(
        32, init_rank, int(getattr(recipe.lora, "r", 16) or 16) if recipe.lora is not None else 32
    )
    trainer = SingleGpuHarnessGRPOTrainer(
        model=model,
        args=GRPOConfig(**filtered_grpo),
        processing_class=tokenizer,
        bridge=bridge,
        task_dirs=task_dirs,
        targets=targets,
        base_model_name=str(recipe.model),
        vllm_base_url=vllm_url,
        vllm_lora_name=opts["vllm_lora_name"],
        sleep_level=opts["vllm_sleep_level"],
        num_generations=num_generations,
        beta=float(settings.beta or 0.0),
        token_weight_mode=opts["token_weight_mode"],
        efficiency_shaper=shaper,
        family_tool_budgets=opts["family_tool_budgets"],
        guard_enabled=opts["guard"],
        guard_plugins=opts["guard_plugins"],
        health_monitor=GrpoHealthMonitor(),
        harness_patch_dir=opts["harness_patch_dir"],
        init_adapter_path=init_adapter_path,
        peft_config=peft_config,
        max_model_len=int(
            recipe.trainer_args.get("vllm_max_model_length") or settings.max_length or 16384
        ),
        max_lora_rank=max_lora_rank,
        gpu_memory_utilization=float(
            recipe.trainer_args.get("vllm_gpu_memory_utilization") or 0.85
        ),
        graceful_abstention=graceful,
    )
    trainer.actuator_graceful_abstention = graceful
    return trainer


def _build_harness_grpo_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    *,
    common: dict[str, Any],
    peft_config: Any,
) -> Any:
    """Build external-harness GRPO trainer (1-GPU sleep/wake or 2+ GPU async multi-LoRA)."""
    from actuator.adapters.trl.async_grpo import HarnessHealthCallback
    from actuator.adapters.trl.environments import (
        HarborOpenEnvRolloutWorker,
        build_harness_targets,
        resolve_harbor_task_dirs,
        resolve_harness_runtime_options,
    )
    from actuator.adapters.trl.grpo_health import GrpoHealthMonitor
    from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge
    from actuator.adapters.trl.harness_grpo import (
        EfficiencyShaperConfig,
        build_harness_async_grpo_trainer,
    )

    settings = recipe.trainer_settings
    opts = resolve_harness_runtime_options(recipe)
    targets = build_harness_targets(recipe)
    task_dirs = resolve_harbor_task_dirs(recipe)
    shaper = EfficiencyShaperConfig(
        enabled=opts["efficiency_shaping"],
        weight=opts["efficiency_weight"],
        default_tool_budget=opts["default_tool_budget"],
    )
    raw_conc = opts["max_concurrent_containers"]
    concurrency = max(1, int(raw_conc)) if raw_conc is not None else 1
    bridge = HarborOpenEnvBridge(
        run_id=opts["run_id"],
        max_output_tokens=int(settings.max_length or 8192),
        max_concurrent_containers=concurrency,
    )
    if uses_harness_sleep_wake(recipe):
        return _build_harness_sleep_wake_trainer(
            recipe,
            model,
            tokenizer,
            common=common,
            peft_config=peft_config,
            opts=opts,
            bridge=bridge,
            task_dirs=task_dirs,
            targets=targets,
            shaper=shaper,
        )

    from datasets import Dataset

    try:
        from trl.trainer import async_grpo_trainer as _trl_async_mod
        from trl.trainer.async_grpo_config import AsyncGRPOConfig
    except ImportError:
        from trl.experimental.async_grpo import AsyncGRPOConfig
        from trl.experimental.async_grpo import async_grpo_trainer as _trl_async_mod

    source, revision = hub_source(recipe.model)
    model_init_kwargs = dict(recipe.model_args or {})
    if model_init_kwargs.get("dtype") is None:
        model_init_kwargs.pop("dtype", None)
    if revision is not None:
        model_init_kwargs.setdefault("revision", revision)
    if (
        not hasattr(_trl_async_mod, "TREE_ATTENTION")
        and "attn_implementation" not in model_init_kwargs
        and settings.engine == "actuator"
    ):
        from actuator.adapters.trl.fastpath import attention_implementation

        fast_attn = attention_implementation(recipe)
        if fast_attn is not None:
            model_init_kwargs["attn_implementation"] = fast_attn
    model_ref = (
        model
        if isinstance(model, str)
        else str(getattr(getattr(model, "config", None), "_name_or_path", None) or source)
        if model is not None
        else source
    )
    num_generations = max(2, int(recipe.trainer_args.get("num_generations") or 4))
    vllm_url = recipe.trainer_args.get("vllm_server_base_url") or os.environ.get(
        "ACTUATOR_VLLM_SERVER"
    )
    stale_s = max(
        300.0,
        float(opts["agent_timeout_sec"]) * math.ceil(num_generations / max(1, concurrency)) + 120.0,
    )
    raw_async = {
        **common,
        "output_dir": output_dir,
        "max_completion_length": settings.max_length,
        "num_generations": num_generations,
        "vllm_server_base_url": vllm_url or "http://127.0.0.1:8000",
        "model_init_kwargs": model_init_kwargs or None,
        "heartbeat_stale_after_s": stale_s,
        "rollout_worker_timeout": stale_s,
        "score_centering": False,
        "dtype": _resolve_async_grpo_dtype(recipe, common),
    }
    valid_async = {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
    async_cfg = AsyncGRPOConfig(**{k: v for k, v in raw_async.items() if k in valid_async})
    if dataset is None or len(dataset) == 0:
        dataset = Dataset.from_list(
            [
                {"prompt": [{"role": "user", "content": p.name}], "task_dir": str(p)}
                for p in task_dirs
            ]
        )

    health_monitor = GrpoHealthMonitor()
    graceful = bool(getattr(recipe.transform, "graceful_abstention", False))
    worker = HarborOpenEnvRolloutWorker(
        bridge=bridge,
        task_dirs=task_dirs,
        targets=targets,
        llm_url=async_cfg.vllm_server_base_url,
        base_model_name=str(recipe.model),
        num_generations=num_generations,
        seed=int(recipe.run.seed),
        vllm_lora_name=opts["vllm_lora_name"],
        token_weight_mode=opts["token_weight_mode"],
        efficiency_shaper=shaper,
        family_tool_budgets=opts["family_tool_budgets"],
        guard_enabled=opts["guard"],
        guard_plugins=opts["guard_plugins"],
        health_monitor=health_monitor,
        harness_patch_dir=opts["harness_patch_dir"],
        max_concurrent_containers=concurrency,
        queue_maxsize=int(getattr(async_cfg, "queue_maxsize", 64)),
        fork_threshold_tokens=int(getattr(async_cfg, "fork_threshold_tokens", 8)),
        graceful_abstention=graceful,
    )
    trainer = build_harness_async_grpo_trainer(
        model=model_ref,
        args=async_cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        rollout_worker=worker,
        vllm_lora_name=opts["vllm_lora_name"],
        health_monitor=health_monitor,
        init_adapter_path=opts["init_adapter_path"],
    )
    trainer.add_callback(HarnessHealthCallback(health_monitor, rollout_worker=worker))
    trainer.guard_proxy_stats = worker.guard_stats
    trainer.actuator_graceful_abstention = graceful
    return trainer
