"""GRAFT mixed-entropy accumulation and compressed-KV rollout subbatch helpers for colocated GRPO."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from trl import GRPOTrainer

from actuator.errors import ActuatorRefusal


def _active_token_mask(batch_dict: Mapping[str, Any]) -> torch.Tensor:
    m = batch_dict["completion_mask"]
    return (m * batch_dict["tool_mask"]) if "tool_mask" in batch_dict else m


def _trl_single_turn_returns_sampling_mask() -> bool:
    code = getattr(getattr(GRPOTrainer, "_generate_single_turn", None), "__code__", None)
    return bool(code is not None and "sampling_mask" in getattr(code, "co_varnames", ()))


def _init_graft_mixed_entropy_state(
    trainer: Any,
    model: Any,
    clean: Mapping[str, Any],
    row_mask_bool: torch.Tensor,
    top_q: float,
) -> dict[str, Any]:
    state: dict[str, Any] | None = getattr(trainer, "_graft_mixed_entropy_state", None)
    if (
        state is not None
        and state["seen_mask"].shape == row_mask_bool.shape
        and not bool((state["seen_mask"] & row_mask_bool).any())
    ):
        state["seen_mask"] = state["seen_mask"] | row_mask_bool
        return state

    if getattr(trainer, "use_adaptive_entropy", False):
        apply_coef = (
            float(getattr(trainer, "entropy_coef", 0.0))
            if float(getattr(trainer, "_last_world_entropy", 0.0))
            <= float(getattr(trainer.args, "entropy_target", 0.0))
            else 0.0
        )
    else:
        apply_coef = float(getattr(trainer, "entropy_coef", 0.0))

    full_mask = _active_token_mask(clean)
    full_entropy_mask: torch.Tensor | None = None
    if top_q < 1.0:
        cm = clean["completion_mask"]
        comp_ids = clean["completion_ids"]
        full_input_ids = torch.cat([clean["prompt_ids"], comp_ids], dim=1)
        full_attn_mask = torch.cat([clean["prompt_mask"], cm], dim=1)
        with torch.no_grad():
            _, full_entropies, _ = trainer._get_per_token_logps_and_entropies(
                model,
                full_input_ids,
                full_attn_mask,
                comp_ids.size(1),
                compute_entropy=True,
                compute_aux_loss=False,
                pixel_values=clean.get("pixel_values"),
                image_grid_thw=clean.get("image_grid_thw"),
                num_images=clean.get("num_images"),
                pixel_attention_mask=clean.get("pixel_attention_mask"),
                spatial_shapes=clean.get("spatial_shapes"),
                num_tiles=clean.get("num_tiles"),
                image_sizes=clean.get("image_sizes"),
                token_type_ids=clean.get("token_type_ids"),
                mm_token_type_ids=clean.get("mm_token_type_ids"),
                image_position_ids=clean.get("image_position_ids"),
            )
            full_entropy_mask = trainer.get_high_entropy_mask(
                full_entropies, full_mask, 1.0 - top_q
            )
        full_effective_tokens = (full_mask * full_entropy_mask).sum().float().clamp(min=1.0)
    else:
        full_effective_tokens = full_mask.sum().float().clamp(min=1.0)

    state = {
        "seen_mask": row_mask_bool.clone(),
        "apply_coef": apply_coef,
        "full_effective_tokens": full_effective_tokens,
        "full_entropy_mask": full_entropy_mask,
    }
    trainer._graft_mixed_entropy_state = state
    return state


def _finalize_graft_mixed_entropy(
    trainer: Any,
    model: Any,
    masked: Mapping[str, Any],
    policy_loss: torch.Tensor,
    entropies: torch.Tensor,
    state: dict[str, Any],
    *,
    is_final_subset: bool,
) -> torch.Tensor:
    mode = "train" if model.training else "eval"
    sub_mask = _active_token_mask(masked)
    full_entropy_mask = state["full_entropy_mask"]
    effective_sub_mask = (
        sub_mask
        if full_entropy_mask is None
        else sub_mask * full_entropy_mask.to(device=sub_mask.device, dtype=sub_mask.dtype)
    )
    acc_factor = (
        float(
            getattr(trainer, "current_gradient_accumulation_steps", None)
            or getattr(trainer.args, "gradient_accumulation_steps", 1)
            or 1
        )
        if mode == "train"
        else 1.0
    )
    full_eff = state["full_effective_tokens"].to(device=entropies.device, dtype=entropies.dtype)
    sub_ent_sum = (entropies * effective_sub_mask).sum()
    total_loss = policy_loss - float(state["apply_coef"]) * (sub_ent_sum / full_eff / acc_factor)

    metrics_map = getattr(trainer, "_metrics", None)
    if isinstance(metrics_map, Mapping) and mode in metrics_map:
        metrics_map[mode]["policy_loss"].append(
            trainer.accelerator.gather(policy_loss.detach()).nanmean().item()
        )
    if getattr(trainer, "use_adaptive_entropy", False) and mode == "train":
        stats = torch.stack(
            [sub_ent_sum.detach(), effective_sub_mask.sum().detach().to(sub_ent_sum.dtype)]
        )
        prev = getattr(trainer, "_entropy_window_stats", None)
        trainer._entropy_window_stats = stats if prev is None else (prev + stats)
        if is_final_subset and trainer.accelerator.sync_gradients:
            window_stats = trainer.accelerator.reduce(
                trainer._entropy_window_stats, reduction="sum"
            )
            world_ent = (window_stats[0] / window_stats[1].clamp(min=1.0)).item()
            if world_ent <= trainer.args.entropy_target:
                trainer.entropy_coef = min(
                    trainer.entropy_coef + trainer.args.entropy_coef_delta,
                    trainer.args.entropy_coef_max,
                )
            else:
                trainer.entropy_coef = max(
                    trainer.entropy_coef - trainer.args.entropy_coef_delta,
                    trainer.args.entropy_coef_min,
                )
            trainer._last_world_entropy = world_ent
            trainer._entropy_window_stats = None

    if is_final_subset:
        trainer._graft_mixed_entropy_state = None
        if (
            mode == "train"
            and trainer.accelerator.sync_gradients
            and isinstance(metrics_map, Mapping)
            and mode in metrics_map
        ):
            metrics_map[mode]["entropy_coef"].append(trainer.entropy_coef)
    return total_loss


def _validate_rollout_kv_inputs(
    trainer: Any, images: Any, multimodal_fields: Any, has_tool_images: bool
) -> tuple[bool, bool]:
    has_mm = bool(
        images
        or has_tool_images
        or (
            isinstance(multimodal_fields, Mapping)
            and any(
                v is not None and (not isinstance(v, (list, tuple, dict)) or len(v) > 0)
                for v in multimodal_fields.values()
            )
        )
        or (multimodal_fields and not isinstance(multimodal_fields, Mapping))
    )
    mode = trainer._rollout_kv_cache
    if trainer.use_vllm:
        raise ActuatorRefusal(
            f"rollout_kv_cache={mode!r} cannot run with use_vllm=True (vLLM manages its own KV cache). "
            "Disable use_vllm or drop rollout_kv_cache.",
            code="incompatible",
        )
    if getattr(trainer, "use_transformers_continuous_batching", False):
        raise ActuatorRefusal(
            f"rollout_kv_cache={mode!r} cannot run with use_transformers_continuous_batching=True. "
            "Disable continuous batching or drop rollout_kv_cache.",
            code="incompatible",
        )
    if has_mm:
        raise ActuatorRefusal(
            f"rollout_kv_cache={mode!r} does not support multimodal rollouts "
            "(images, multimodal_fields, or tool images). Drop rollout_kv_cache for multimodal GRPO.",
            code="incompatible",
        )
    world_size = (
        torch.distributed.get_world_size()
        if (torch.distributed.is_available() and torch.distributed.is_initialized())
        else 1
    )
    need_synced = trainer._rollout_kv_needs_synced_gpus(world_size)
    if need_synced and trainer._rollout_kv_has_multiturn():
        raise ActuatorRefusal(
            f"rollout_kv_cache={mode!r} cannot run multi-turn tools/environment rollouts under "
            "FSDP / DeepSpeed ZeRO-3 (synced_gpus=True) because uneven tool turns across ranks "
            "would deadlock synchronized generation. Drop rollout_kv_cache or use vLLM.",
            code="incompatible",
        )
    return _trl_single_turn_returns_sampling_mask(), need_synced


def _decode_eos_trimmed_completions(
    comp_tensor: torch.Tensor,
    eos_tensor: torch.Tensor | None,
    idxs: Sequence[int],
    completion_ids: list[list[int]],
    device: Any,
) -> None:
    if eos_tensor is not None and comp_tensor.size(1) > 0:
        is_eos = torch.isin(comp_tensor, eos_tensor)
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        seq_idx = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        comp_cpu = comp_tensor.cpu()
        mask_cpu = (seq_idx <= eos_idx.unsqueeze(1)).cpu()
        for local_row, orig_idx in enumerate(idxs):
            completion_ids[orig_idx] = comp_cpu[local_row][mask_cpu[local_row]].tolist()
    else:
        comp_list = comp_tensor.cpu().tolist()
        for local_row, orig_idx in enumerate(idxs):
            completion_ids[orig_idx] = comp_list[local_row]


def _run_compressed_kv_subbatches(
    trainer: Any,
    unwrapped_model: Any,
    prompt_ids: Sequence[Sequence[int]],
    groups: Sequence[Sequence[int]],
    *,
    gen_cfg: Any,
    need_synced_gpus: bool,
    max_groups: int,
    eos_ids: Sequence[int],
    eos_tensor: torch.Tensor | None,
    device: Any,
) -> list[list[int]]:
    from actuator.adapters.inference.kv_cache import (
        CompressedKVCache,
        cache_generate_kwarg,
        enable_compressed_kv_attention,
        restore_attn_implementation,
    )

    completion_ids: list[list[int]] = [[] for _ in range(len(prompt_ids))]
    prev_attn = enable_compressed_kv_attention(unwrapped_model)
    cache_kw = cache_generate_kwarg(unwrapped_model)
    dummy_cfg: Any = None
    dummy_tok = (
        int(prompt_ids[0][0])
        if (prompt_ids and prompt_ids[0])
        else (int(eos_ids[0]) if eos_ids else 0)
    )
    try:
        total_steps = max_groups if need_synced_gpus else len(groups)
        for step_idx in range(total_steps):
            if step_idx >= len(groups):
                if dummy_cfg is None:
                    dummy_cfg = copy.deepcopy(gen_cfg)
                    dummy_cfg.max_new_tokens = 1
                    for attr in ("min_new_tokens", "min_length", "max_length"):
                        if hasattr(dummy_cfg, attr):
                            setattr(dummy_cfg, attr, None)
                dummy_ids = torch.tensor([[dummy_tok]], dtype=torch.long, device=device)
                dummy_kv = CompressedKVCache(mode=trainer._rollout_kv_cache, model=unwrapped_model)
                unwrapped_model.generate(
                    input_ids=dummy_ids,
                    attention_mask=torch.ones_like(dummy_ids),
                    generation_config=dummy_cfg,
                    cache_implementation=None,
                    synced_gpus=True,
                    **{cache_kw: dummy_kv},
                )
                continue

            idxs = groups[step_idx]
            group_input_ids = torch.tensor(
                [prompt_ids[i] for i in idxs], dtype=torch.long, device=device
            )
            kv_cache = CompressedKVCache(mode=trainer._rollout_kv_cache, model=unwrapped_model)
            gen_inputs: dict[str, Any] = {
                "input_ids": group_input_ids,
                "attention_mask": torch.ones_like(group_input_ids),
                "generation_config": gen_cfg,
                "cache_implementation": None,
                cache_kw: kv_cache,
            }
            if need_synced_gpus:
                gen_inputs["synced_gpus"] = True
            prompt_completion_ids = unwrapped_model.generate(**gen_inputs)
            trainer._rollout_kv_cache_stats["sub_batches"] += 1
            stats = getattr(kv_cache, "stats_counter", None)
            if isinstance(stats, Mapping):
                for stat_k in (
                    "prefill_sdpa_calls",
                    "fused_decode_calls",
                    "deq_sdpa_calls",
                    "passthrough_calls",
                ):
                    trainer._rollout_kv_cache_stats[stat_k] += int(stats.get(stat_k, 0))
            _decode_eos_trimmed_completions(
                prompt_completion_ids[:, int(group_input_ids.size(1)) :],
                eos_tensor,
                idxs,
                completion_ids,
                device,
            )
    finally:
        restore_attn_implementation(unwrapped_model, prev_attn)
    return completion_ids
