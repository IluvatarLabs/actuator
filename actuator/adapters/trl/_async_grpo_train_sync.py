"""Async GRPO config defaults, dynamic microbatch packing, and vLLM weight/adapter sync."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch
from accelerate.utils import is_peft_model
from transformers import TrainerCallback

from actuator.adapters.trl._async_grpo_loss import (
    OffPolicyLossConfig,
    _make_dummy_sync_microbatch,
    _slice_subbatch,
    pack_dynamic_microbatches,
    sync_microbatch_chunk_count,
)
from actuator.adapters.trl._async_grpo_orchestrator import AsyncOrchestratorConfig
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_ASYNC_LOSS_MAP: dict[str, Literal["icepop", "ipo", "ppo", "cispo", "dapo", "dr_grpo", "trl"]] = {
    "icepop": "icepop",
    "ipo": "ipo",
    "ppo": "ppo",
    "cispo": "cispo",
    "dapo": "dapo",
    "dr_grpo": "dr_grpo",
    "trl": "trl",
}


def _files_sha256(folder: Path) -> str:
    """SHA-256 of every file under ``folder``: each relative path and bytes, in path order."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


class _WeightSyncJoinCallback(TrainerCallback):
    """Join any pending non-blocking weight sync before ``optimizer.step()`` mutates weights."""

    def __init__(self, owner: Any) -> None:
        self._owner = owner

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._owner._flush_pending_weight_sync()
        return control


def _build_default_async_config(trainer: Any) -> AsyncOrchestratorConfig:
    from actuator.recipes.schema import ASYNC_DEFAULT_LOSS, async_loss_problem

    base_url = getattr(trainer.args, "vllm_server_base_url", None)
    if not base_url:
        host = getattr(trainer.args, "vllm_server_host", "127.0.0.1")
        port = getattr(trainer.args, "vllm_server_port", 8000)
        base_url = f"http://{host}:{port}"
    total_batch = (
        trainer.args.per_device_train_batch_size
        * trainer.accelerator.num_processes
        * trainer.args.steps_per_generation
    )
    group_size = max(2, int(trainer.num_generations))
    env = getattr(trainer, "_rollout_environment", None)
    env_max_turns = getattr(env, "max_turns", None)
    chat_kwargs = getattr(trainer.args, "chat_template_kwargs", None)
    enable_thinking = (
        chat_kwargs.get("enable_thinking")
        if isinstance(chat_kwargs, Mapping) and "enable_thinking" in chat_kwargs
        else None
    )
    env_cfg = getattr(env, "config", None)
    env_budget = getattr(env_cfg, "context_budget", None)
    uses_compaction = env_budget is not None or bool(getattr(env, "uses_context_reset", False))
    raw_vllm_max_len = getattr(trainer.args, "vllm_max_model_length", None)
    vllm_max_len = (
        int(raw_vllm_max_len)
        if (isinstance(raw_vllm_max_len, int) and raw_vllm_max_len > 0)
        else None
    )
    max_seg_toks = (
        (
            vllm_max_len
            if vllm_max_len is not None
            else (int(env_budget) if env_budget is not None else None)
        )
        if uses_compaction
        else None
    )
    env_max_segs = getattr(env_cfg, "max_segments", None)
    named = getattr(trainer, "_async_loss_type", None) or getattr(
        trainer.args, "loss_type", ASYNC_DEFAULT_LOSS
    )
    unrun = async_loss_problem(named, key="loss_type")
    if unrun is not None:
        raise ActuatorRefusal(unrun)
    loss_type = _ASYNC_LOSS_MAP[str(named).strip().lower()]
    eps_low = float(getattr(trainer.args, "epsilon", None) or 0.2)
    eps_high = float(getattr(trainer.args, "epsilon_high", None) or eps_low)
    raw_cap = getattr(trainer.args, "vllm_importance_sampling_cap", None) or getattr(
        trainer.args, "vllm_importance_sampling_clip_max", None
    )
    max_is = float(raw_cap) if (raw_cap is not None and float(raw_cap) > 0.0) else 10.0
    raw_scale = getattr(trainer.args, "scale_rewards", "group")
    scale_rewards: Literal["group", "none"] = (
        "none" if (loss_type == "dr_grpo" or raw_scale in (False, "none", "None")) else "group"
    )
    if loss_type == "dr_grpo":
        off_cfg = OffPolicyLossConfig(
            loss_type="dr_grpo",
            ratio_low=max(1e-6, 1.0 - eps_low),
            ratio_high=1.0 + eps_high,
            max_importance_ratio=max_is,
            beta=float(trainer.beta),
            max_completion_length=int(trainer.max_completion_length),
        )
    elif loss_type in ("dapo", "ppo", "cispo"):
        off_cfg = OffPolicyLossConfig(
            loss_type=loss_type,
            ratio_low=max(1e-6, 1.0 - eps_low),
            ratio_high=1.0 + eps_high,
            max_importance_ratio=max_is,
            beta=float(trainer.beta),
        )
    else:
        off_cfg = OffPolicyLossConfig(
            loss_type=loss_type, max_importance_ratio=max_is, beta=float(trainer.beta)
        )
    return AsyncOrchestratorConfig(
        vllm_base_url=base_url,
        group_size=group_size,
        groups_per_batch=max(1, total_batch // group_size),
        max_turns=max(1, int(env_max_turns)) if env_max_turns is not None else 6,
        max_completion_length=int(trainer.max_completion_length),
        temperature=float(trainer.temperature),
        top_p=float(trainer.top_p),
        top_k=int(trainer.top_k) if trainer.top_k is not None else -1,
        min_p=float(trainer.min_p or 0.0),
        repetition_penalty=float(trainer.repetition_penalty),
        scale_rewards=scale_rewards,
        enable_thinking=enable_thinking,
        max_segment_tokens=max_seg_toks,
        max_turn_tokens=int(trainer.max_completion_length) if uses_compaction else None,
        max_segments_per_episode=max(1, int(env_max_segs))
        if (uses_compaction and env_max_segs is not None)
        else 12,
        off_policy_loss=off_cfg,
        segment_credit_mode="episode_token_norm" if uses_compaction else "uniform",
        microbatch_tokens=getattr(trainer, "_microbatch_tokens", None),
    )


def _compute_async_subbatches(
    trainer: Any, prepared: Mapping[str, Any], loss_cfg: OffPolicyLossConfig
) -> tuple[list[dict[str, Any]], int, int, torch.Tensor | float | None]:
    row_count = int(prepared["prompt_ids"].size(0)) if "prompt_ids" in prepared else 0
    micro_bs = max(1, int(trainer.args.per_device_train_batch_size))
    dyn_max = trainer.async_config.microbatch_tokens
    mb_weight_sum: torch.Tensor | float | None = None

    def _default_weight_sum() -> torch.Tensor | float:
        if loss_cfg.loss_type == "dr_grpo" and loss_cfg.max_completion_length:
            return float(max(1, row_count * int(loss_cfg.max_completion_length)))
        cm = prepared["completion_mask"]
        tm = prepared.get("tool_mask")
        eff = cm if tm is None else (cm * tm)
        if "token_weights" in prepared:
            tw = prepared["token_weights"]
            return (tw * eff.to(tw.dtype)).sum()
        return eff.to(torch.float32).sum().clamp(min=1.0)

    if (
        dyn_max is not None
        and row_count > 0
        and "prompt_mask" in prepared
        and "completion_mask" in prepared
    ):
        row_lens = (
            prepared["prompt_mask"].bool().sum(dim=1)
            + prepared["completion_mask"].bool().sum(dim=1)
        ).tolist()
        packed = pack_dynamic_microbatches(
            [int(x) for x in row_lens], max_tokens_per_microbatch=int(dyn_max)
        )
        sub_batches = [
            _slice_subbatch(prepared, idxs, row_count=row_count, trim=True) for idxs in packed
        ]
        local_real = len(sub_batches)
        padded_toks = sum(
            int(s["prompt_ids"].numel() + s["completion_ids"].numel()) for s in sub_batches
        )
        pad_frac = max(0.0, 1.0 - (sum(int(x) for x in row_lens) / max(1, padded_toks)))
        n_chunks = sync_microbatch_chunk_count(local_real, device=prepared["prompt_ids"].device)
        while len(sub_batches) < n_chunks:
            sub_batches.append(_make_dummy_sync_microbatch(prepared, row_count=row_count))
        if prepared.get("batch_token_weight_sum") is None:
            mb_weight_sum = _default_weight_sum()
        trainer._metrics["train"]["async_grpo/pad_token_fraction"].append(float(pad_frac))
        trainer._metrics["train"]["async_grpo/dynamic_chunks"].append(float(n_chunks))
        return sub_batches, n_chunks, local_real, mb_weight_sum

    if row_count > micro_bs:
        n_chunks = math.ceil(row_count / micro_bs)
        if (
            prepared.get("batch_token_weight_sum") is None
            and "token_weights" in prepared
            and "completion_mask" in prepared
        ):
            mb_weight_sum = _default_weight_sum()
        sub_batches = [
            {
                k: (
                    v[start : min(start + micro_bs, row_count)]
                    if (
                        (isinstance(v, torch.Tensor) and v.ndim > 0 and v.size(0) == row_count)
                        or (isinstance(v, list) and len(v) == row_count)
                    )
                    else v
                )
                for k, v in prepared.items()
            }
            for start in range(0, row_count, micro_bs)
        ]
        return sub_batches, n_chunks, n_chunks, mb_weight_sum

    return [dict(prepared)], 1, 1, None


def _adapter_sync_problem_impl(trainer: Any) -> str | None:
    from trl.trainer.async_grpo_trainer import validate_lora_for_vllm_sync

    model = trainer.accelerator.unwrap_model(trainer.model)
    if not is_peft_model(model):
        return "training.vllm_sync: adapter sends the LoRA adapter, and this run trains none."
    try:
        config = validate_lora_for_vllm_sync(model)
    except ValueError as exc:
        return f"The LoRA cannot be sent to the vLLM server on its own: {exc}"
    rank = max([int(config.r), *(int(r) for r in (config.rank_pattern or {}).values())])
    base = trainer._vllm_base_url()
    req = urllib.request.Request(f"{base}/server_info?config_format=json", method="GET")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))["vllm_config"]
    except urllib.error.HTTPError as exc:
        return (
            f"The vLLM server at {base} does not say how it was started (/server_info answered "
            f"HTTP {exc.code}; vLLM serves it with VLLM_SERVER_DEV_MODE=1 in its environment)."
        )
    lora = info.get("lora_config")
    slots = trainer.async_config.max_off_policy_steps + 2
    from actuator.recipes.schema import vllm_lora_rank

    start = (
        f"--enable-lora --max-lora-rank {vllm_lora_rank(rank)} --max-loras {slots}, with "
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 and VLLM_SERVER_DEV_MODE=1 in its environment"
    )
    if lora is None:
        return (
            f"The vLLM server at {base} was started without --enable-lora: start it with {start}."
        )
    if int((info.get("parallel_config") or {}).get("data_parallel_size") or 1) > 1:
        return (
            f"The vLLM server at {base} runs more than one copy of the model "
            "(--data-parallel-size)."
        )
    if int(lora.get("max_lora_rank") or 0) < rank:
        return (
            f"The vLLM server at {base} serves LoRA ranks up to {lora.get('max_lora_rank')}, "
            f"and this LoRA has rank {rank}: start it with {start}."
        )
    if int(lora.get("max_loras") or 0) < slots:
        return (
            f"The vLLM server at {base} holds {lora.get('max_loras')} adapters at once, and "
            f"this run needs {slots}: start it with {start}."
        )
    return None


def _post_vllm_impl(
    trainer: Any, route: str, payload: Mapping[str, Any], *, timeout: float = 120.0
) -> None:
    base = trainer._vllm_base_url()
    headers = {"Content-Type": "application/json"}
    api_key = trainer._orchestrator.client.api_key if trainer._orchestrator is not None else None
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base}{route}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ActuatorRefusal(
            (
                f"The vLLM server at {base} refused {route} (HTTP {exc.code}): {detail} "
                "Nothing more was trained."
            ),
            code="refused",
        ) from exc


def _sync_adapter_impl(trainer: Any, version: int) -> None:
    from trl.trainer.async_grpo_trainer import save_lora_adapter

    assert trainer._adapter_dir is not None
    name = f"actuator-policy-v{version}"
    path = trainer._adapter_dir / name
    started = time.perf_counter()
    save_lora_adapter(
        trainer.accelerator.unwrap_model(trainer.model),
        trainer.accelerator,
        trainer._adapter_name,
        str(path),
    )
    if not trainer.accelerator.is_main_process:
        return
    written = _files_sha256(path)
    trainer._post_vllm(
        "/v1/load_lora_adapter",
        {"lora_name": name, "lora_path": str(path), "load_inplace": False},
    )
    loaded = _files_sha256(path)
    if loaded != written:
        raise ActuatorRefusal(
            f"The adapter files in {path} changed while the vLLM server loaded them "
            f"(SHA-256 {written[:12]} written, {loaded[:12]} after the load). Nothing more was trained.",
            code="refused",
        )
    if trainer._orchestrator is not None:
        trainer._orchestrator.client.set_model(name)
    if trainer._external_agent_proxy is not None:
        trainer._external_agent_proxy.set_model(name)
    trainer._published_adapters.append(name)
    for gone in trainer._unloaded_adapters:
        shutil.rmtree(trainer._adapter_dir / gone, ignore_errors=True)
    trainer._unloaded_adapters = []
    keep = trainer.async_config.max_off_policy_steps + 1
    while len(trainer._published_adapters) > keep:
        stale = trainer._published_adapters.pop(0)
        try:
            trainer._post_vllm("/v1/unload_lora_adapter", {"lora_name": stale})
        except ActuatorRefusal as exc:
            logger.warning("The vLLM server did not unload %s: %s", stale, exc)
        trainer._unloaded_adapters.append(stale)
    seconds = time.perf_counter() - started
    trainer._metrics["train"]["async/adapter_sync_s"].append(seconds)
    logger.info("Sent the LoRA to vLLM as %s in %.2f s (SHA-256 %s).", name, seconds, written[:16])


def _maybe_sync_weights_to_vllm_impl(trainer: Any) -> None:
    global_step = int(trainer.state.global_step)
    interval = max(1, int(trainer.async_config.weight_sync_interval))
    if global_step <= 0 or global_step == trainer._last_synced_step or global_step % interval != 0:
        return
    on_sync = getattr(trainer, "_on_weight_sync", None)
    generation = getattr(trainer, "vllm_generation", None)
    if on_sync is None and generation is None and trainer._vllm_sync != "adapter":
        if trainer._orchestrator is not None:
            trainer._orchestrator.notify_policy_version(global_step)
        trainer._last_synced_step = global_step
        return

    model = getattr(trainer, "model", None)
    unwrapped = (
        trainer.accelerator.unwrap_model(model)
        if (model is not None and getattr(trainer, "accelerator", None) is not None)
        else model
    )

    def _run_sync() -> None:
        if on_sync is not None:
            on_sync(global_step)
        elif trainer._vllm_sync == "adapter":
            trainer._sync_adapter(global_step)
        else:
            assert generation is not None
            generation.sync_weights()

    def _do_sync() -> None:
        if trainer._orchestrator is not None:
            with trainer._orchestrator.pause_for_weight_sync():
                _run_sync()
            trainer._orchestrator.notify_policy_version(global_step)
        else:
            _run_sync()

    if on_sync is not None:
        trainer._flush_pending_weight_sync()
        _do_sync()
        trainer._last_synced_step = global_step
        return

    is_peft = isinstance(unwrapped, torch.nn.Module) and is_peft_model(unwrapped)
    can_nb = (
        trainer.async_config.non_blocking_weight_sync
        and trainer.accelerator.num_processes == 1
        and not trainer.is_fsdp_enabled
        and not trainer.is_deepspeed_enabled
        and not is_peft
    )
    trainer._flush_pending_weight_sync()
    if can_nb:
        if trainer._sync_executor is None:
            trainer._sync_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="actuator-weight-sync"
            )
        trainer._pending_sync_future = trainer._sync_executor.submit(_do_sync)
    else:
        _do_sync()
    trainer._last_synced_step = global_step
