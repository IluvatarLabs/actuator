"""HarnessHealthCallback and SingleGpuHarnessGRPOTrainer execution helpers."""

from __future__ import annotations

import functools
import inspect
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from accelerate.utils import is_peft_model
from transformers import TrainerCallback
from transformers.trainer_utils import TrainOutput

from actuator.adapters.trl._async_grpo_loss import (
    _capped_importance_ratio,
    _huber_k3_loss,
    _reference_adapter_context,
)
from actuator.adapters.trl._grpo_shared import validate_init_adapter_path
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "HarnessHealthCallback",
    "_build_harness_training_sequences_with_stats",
    "_extract_harness_backbone_and_head",
    "_harness_sequence_logps",
    "_init_harness_adapter_model",
    "_run_harness_grpo_update",
    "_run_harness_train_loop",
]

_HEALTH_KEYS = (
    "zero_spread_rate",
    "verifier_error_rate",
    "guard_block_rate",
    "turn_mismatch_rate",
    "compaction_rate",
)


class HarnessHealthCallback(TrainerCallback):
    """Attach :class:`GrpoHealthMonitor` step tracking and rollout-worker teardown to a trainer."""

    def __init__(
        self,
        health_monitor: Any,
        *,
        rollout_worker: Any | None = None,
        groups_per_step_fn: Callable[[], int] | None = None,
    ) -> None:
        self.health_monitor = health_monitor
        self.rollout_worker = rollout_worker
        self._groups_per_step_fn = groups_per_step_fn

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        groups = (
            max(0, int(self._groups_per_step_fn()))
            if self._groups_per_step_fn is not None
            else max(1, int(getattr(args, "per_device_train_batch_size", 1) or 1))
            * max(1, int(getattr(args, "gradient_accumulation_steps", 1) or 1))
        )
        self.health_monitor.record_step(groups)
        return control

    def on_log(
        self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        if isinstance(logs, dict):
            s = self.health_monitor.summary()
            logs.setdefault("harness/healthy", 1.0 if s["healthy"] else 0.0)
            for k in _HEALTH_KEYS:
                logs.setdefault(f"harness/{k}", float(s[k]))
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self.rollout_worker is not None:
            try:
                self.rollout_worker.stop()
            except Exception as exc:
                logger.debug("Ignoring rollout worker stop error on train end: %s", exc)
        return control


def _extract_harness_backbone_and_head(
    unwrapped_model: torch.nn.Module,
) -> tuple[torch.nn.Module | None, torch.nn.Linear | None, float | None]:
    base = (
        unwrapped_model.get_base_model()
        if (hasattr(unwrapped_model, "get_base_model") and is_peft_model(unwrapped_model))
        else unwrapped_model
    )
    backbone = getattr(base, "model", None) or getattr(base, "transformer", None)
    lm_head = (
        unwrapped_model.get_output_embeddings()
        if hasattr(unwrapped_model, "get_output_embeddings")
        else getattr(base, "lm_head", None)
    )
    if backbone is None or not isinstance(lm_head, torch.nn.Linear):
        return None, None, None
    if hasattr(lm_head, "lora_A") or getattr(lm_head.weight, "quant_state", None) is not None:
        return None, None, None
    cfg = getattr(base, "config", None)
    raw_cap = getattr(getattr(cfg, "text_config", cfg), "final_logit_softcapping", None)
    softcap = float(raw_cap) if isinstance(raw_cap, (int, float)) and raw_cap > 0 else None
    return backbone, lm_head, softcap


def _harness_sequence_logps(
    model: torch.nn.Module,
    unwrapped_model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    chunk_size: int = 1024,
) -> torch.Tensor:
    from actuator.adapters.trl.harness_grpo import chunked_per_token_logps

    backbone, lm_head, softcap = _extract_harness_backbone_and_head(unwrapped_model)
    if lm_head is not None:
        target_bb = backbone if not is_peft_model(unwrapped_model) else None
        if target_bb is None and is_peft_model(unwrapped_model):
            inner = getattr(getattr(unwrapped_model, "base_model", None), "model", None)
            target_bb = getattr(inner, "model", None) or getattr(inner, "transformer", None)
        if target_bb is not None:
            hidden = target_bb(input_ids=input_ids, use_cache=False).last_hidden_state[:, :-1, :]
            return chunked_per_token_logps(
                hidden,
                lm_head.weight,
                target_ids,
                lm_head_bias=lm_head.bias,
                completion_mask=loss_mask,
                temperature=temperature,
                chunk_size=chunk_size,
                softcap=softcap,
            )

    logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
    out_logps = logits.new_zeros(target_ids.numel(), dtype=torch.float32)
    active = torch.nonzero(loss_mask.reshape(-1).bool(), as_tuple=False).squeeze(-1)
    if active.numel() == 0:
        return out_logps.reshape(target_ids.shape)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = target_ids.reshape(-1).long()
    temp = float(temperature)
    step = max(1, int(chunk_size))
    parts = []
    for start in range(0, active.numel(), step):
        idx = active[start : start + step]
        chunk_l = flat_logits.index_select(0, idx).float()
        if temp != 1.0:
            chunk_l = chunk_l / temp
        log_z = torch.logsumexp(chunk_l, dim=-1)
        parts.append(
            chunk_l.gather(-1, flat_targets.index_select(0, idx).unsqueeze(-1)).squeeze(-1) - log_z
        )
    out_logps.index_copy_(0, active, torch.cat(parts, dim=0))
    return out_logps.reshape(target_ids.shape)


def _init_harness_adapter_model(
    model: Any, init_adapter_path: Any | None, peft_config: Any | None, beta: float
) -> tuple[Any, Path | None]:
    resolved = (
        validate_init_adapter_path(init_adapter_path) if init_adapter_path is not None else None
    )
    if resolved is not None:
        if not is_peft_model(model):
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(resolved), is_trainable=True)
            active_name = (
                model.active_adapters[0] if getattr(model, "active_adapters", None) else "default"
            )
        else:
            from peft import load_peft_weights, set_peft_model_state_dict

            weights = load_peft_weights(str(resolved))
            if not weights:
                raise ActuatorRefusal(
                    f"Initial LoRA adapter contains no weights: {resolved}",
                    code="refused",
                    facts={"init_adapter_path": str(resolved)},
                )
            active_name = (
                model.active_adapters[0] if getattr(model, "active_adapters", None) else "default"
            )
            set_peft_model_state_dict(model, weights, adapter_name=active_name)

        if float(beta) > 0.0 and callable(getattr(model, "load_adapter", None)):
            peft_cfgs = getattr(model, "peft_config", None)
            if not (isinstance(peft_cfgs, Mapping) and "reference" in peft_cfgs):
                model.load_adapter(str(resolved), adapter_name="reference", is_trainable=False)
            if callable(getattr(model, "set_adapter", None)):
                model.set_adapter(active_name)
            from actuator.adapters.trl.methods import _freeze_named_adapter_parameters

            _freeze_named_adapter_parameters(model, "reference")
            if callable(getattr(model, "save_pretrained", None)):
                try:
                    save_sig = inspect.signature(model.save_pretrained).parameters
                except (TypeError, ValueError):
                    save_sig = {}
                if "selected_adapters" in save_sig:
                    model.save_pretrained = functools.partial(
                        model.save_pretrained, selected_adapters=[active_name]
                    )
    elif peft_config is not None and not is_peft_model(model):
        from peft import get_peft_model

        model = get_peft_model(model, peft_config)
    return model, resolved


def _build_harness_training_sequences_with_stats(
    trainer: Any,
    normalized: Sequence[Any],
    rewards: Sequence[float],
    advantages: Sequence[float],
    group_id: str,
    *,
    record_drops_in_monitor: bool = False,
) -> tuple[list[tuple[list[int], list[int], list[float], float]], int, int]:
    """Extract exact token-ID sequences using TRL 1.19's 1-Rollout ``_chain_to_sequences`` contract."""
    from actuator.adapters.trl.environments import audit_episode_logprobs
    from actuator.adapters.trl.harness_grpo import broadcast_episode_rewards_to_segments

    try:
        from trl.trainer.async_grpo_trainer import Rollout, TurnRecord, _chain_to_sequences
    except ImportError:
        Rollout = TurnRecord = _chain_to_sequences = None

    annotated, logprobs_ok, dropped_count, eligible_count = audit_episode_logprobs(normalized)
    if record_drops_in_monitor and dropped_count > 0:
        trainer.health_monitor.record_group(annotated)

    raw_segments: list[tuple[int, list[int], list[int], list[float]]] = []
    ep_advantages: dict[int, float] = {}
    for ep_idx, (res, rew, adv, lp_ok) in enumerate(
        zip(annotated, rewards, advantages, logprobs_ok, strict=True)
    ):
        if not (res.ok and res.infra_error is None and math.isfinite(rew) and lp_ok):
            continue
        ep_advantages[ep_idx] = float(adv)
        valid_turns = [t for t in res.turns if t.prompt_ids and t.output_ids]
        if not valid_turns:
            continue
        if Rollout is not None and TurnRecord is not None and _chain_to_sequences is not None:
            records = [
                TurnRecord(list(t.prompt_ids), list(t.output_ids), list(t.output_logprobs))
                for t in valid_turns
            ]
            comp_msg = [{"role": "assistant", "content": str(getattr(res, "final_text", "") or "")}]
            seqs, _ = _chain_to_sequences(
                Rollout(
                    completion=comp_msg,
                    completion_ids=[],
                    turns=records,
                    rollout_id=f"{group_id}-e{ep_idx}",
                )
            )
            for seq in seqs:
                raw_segments.append(
                    (
                        ep_idx,
                        list(seq.input_ids),
                        list(seq.completion_mask),
                        list(seq.old_log_probs),
                    )
                )
        else:
            for t in valid_turns:
                raw_segments.append(
                    (
                        ep_idx,
                        list(t.prompt_ids) + list(t.output_ids),
                        [0] * len(t.prompt_ids) + [1] * len(t.output_ids),
                        [0.0] * len(t.prompt_ids) + list(t.output_logprobs),
                    )
                )
    if not raw_segments:
        return [], dropped_count, eligible_count
    seg_advs = broadcast_episode_rewards_to_segments(
        ep_advantages, [item[0] for item in raw_segments]
    )
    return (
        [
            (ids, mask, lps, adv)
            for (_, ids, mask, lps), adv in zip(raw_segments, seg_advs, strict=True)
        ],
        dropped_count,
        eligible_count,
    )


def _run_harness_grpo_update(
    trainer: Any, group_bundles: Sequence[tuple[str, list[Any], list[float], list[float]]]
) -> tuple[float, int]:
    all_seqs: list[tuple[list[int], list[int], list[float], float]] = []
    total_dropped = total_eligible = 0
    for group_id, normalized, rewards, advantages in group_bundles:
        seqs, dropped, eligible = trainer._build_training_sequences_with_stats(
            normalized, rewards, advantages, group_id, record_drops_in_monitor=False
        )
        all_seqs.extend(seqs)
        total_dropped += dropped
        total_eligible += eligible
    if total_eligible > 0 and (total_dropped / total_eligible) > 0.5:
        raise RuntimeError(
            f"Dropped {total_dropped}/{total_eligible} ({100.0 * total_dropped / total_eligible:.1f}%) "
            "episodes in step due to missing or mismatched per-token logprobs; refusing to fabricate 0.0 logprobs."
        )
    total_active = sum(
        sum(1 for m in mask[1:] if m) for ids, mask, _, _ in all_seqs if len(ids) >= 2
    )
    if not all_seqs or total_active <= 0:
        raise RuntimeError(
            "Single-GPU harness GRPO step produced zero trainable sequences with active completion tokens; "
            "refusing to perform an empty update or publish an unchanged adapter."
        )
    device = next(trainer.model.parameters()).device
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    denom = (
        float(max(1, len(all_seqs) * trainer.max_completion_length))
        if trainer.token_weight_mode == "dr_grpo"
        else float(max(1, total_active))
    )

    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    step_tokens = 0
    use_kl = trainer.beta > 0.0 and is_peft_model(unwrapped)
    for ids, mask, old_lps, adv in all_seqs:
        if len(ids) < 2:
            continue
        step_tokens += len(ids)
        input_t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        mask_t = torch.tensor(mask[1:], dtype=torch.float32, device=device).unsqueeze(0)
        if not bool(mask_t.bool().any()):
            continue
        old_t = torch.tensor(old_lps[1:], dtype=torch.float32, device=device).unsqueeze(0)
        with trainer.compute_loss_context_manager():
            cur_logps = _harness_sequence_logps(
                trainer.model,
                unwrapped,
                input_t,
                input_t[:, 1:],
                mask_t,
                temperature=trainer.temperature,
                chunk_size=trainer.chunk_size,
            )
            ratio = _capped_importance_ratio(
                (cur_logps - old_t).clamp(min=-20.0),
                float(getattr(trainer, "max_importance_ratio", 10.0)),
            )
            adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
            pg = -torch.minimum(
                ratio * adv_t,
                torch.clamp(ratio, 1.0 - trainer.clip_eps, 1.0 + trainer.clip_eps) * adv_t,
            )
            if use_kl:
                with torch.no_grad(), _reference_adapter_context(unwrapped):
                    ref_logps = _harness_sequence_logps(
                        trainer.model,
                        unwrapped,
                        input_t,
                        input_t[:, 1:],
                        mask_t,
                        temperature=trainer.temperature,
                        chunk_size=trainer.chunk_size,
                    )
                pg = pg + float(trainer.beta) * _huber_k3_loss(ref_logps - cur_logps)
            seq_loss = (pg * mask_t).sum() / denom
        trainer.accelerator.backward(seq_loss)
        step_loss += float(seq_loss.detach().item())

    max_gn = float(getattr(trainer.args, "max_grad_norm", 1.0) or 0.0)
    if max_gn > 0.0:
        trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), max_gn)
    trainer.optimizer.step()
    if trainer.lr_scheduler is not None:
        trainer.lr_scheduler.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    return step_loss, step_tokens


def _run_harness_train_loop(trainer: Any) -> TrainOutput:
    from actuator.adapters.trl.environments import (
        audit_episode_logprobs,
        compute_harness_group_rewards_and_advantages,
    )
    from actuator.adapters.trl.harness_grpo import route_group_to_harness
    from actuator.harness.contracts import RolloutRequest

    max_steps = max(1, int(getattr(trainer.args, "max_steps", 1) or 1))
    groups_per_step = max(
        1,
        int(getattr(trainer.args, "per_device_train_batch_size", 1) or 1)
        * int(getattr(trainer.args, "gradient_accumulation_steps", 1) or 1),
    )
    seed = int(getattr(trainer.args, "seed", 0) or 0)
    trainer.create_optimizer_and_scheduler(num_training_steps=max_steps)
    if getattr(trainer.args, "gradient_checkpointing", False) and hasattr(
        trainer.model, "gradient_checkpointing_enable"
    ):
        trainer.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=getattr(
                trainer.args, "gradient_checkpointing_kwargs", None
            )
            or {}
        )
    trainer.state.max_steps, trainer.state.global_step = max_steps, 0
    trainer.state.epoch, trainer.state.num_train_epochs = 0.0, 1
    trainer.control = trainer.callback_handler.on_train_begin(
        trainer.args, trainer.state, trainer.control
    )
    coordinator = trainer._get_coordinator()
    t_start = time.perf_counter()
    loss_total = 0.0
    completed = 0
    try:
        llm_url = trainer._ensure_vllm_server(coordinator)
        if trainer.guard_enabled and trainer._guard_server is None:
            from actuator.harness.guard_proxy import GuardProxyServer, ToolCallGuard

            proxy = GuardProxyServer(llm_url, guard=ToolCallGuard(plugins=trainer.guard_plugins))
            proxy.start()
            trainer._guard_server = proxy

        init_lora = (
            trainer._save_lora_dir(coordinator.lora_dir / f"{trainer.vllm_lora_name}-v0")
            if is_peft_model(trainer.accelerator.unwrap_model(trainer.model))
            else None
        )

        def _rollout_fn(
            active_lora_name: str | None,
        ) -> tuple[list[tuple[str, list[Any], list[float], list[float]]], list[float], list[float]]:
            bundles = []
            means = []
            stds = []
            guard_url = trainer._guard_server.url if trainer._guard_server is not None else None
            model_id = active_lora_name or trainer.base_model_name
            for _ in range(groups_per_step):
                g_seq = trainer._group_seq
                trainer._group_seq += 1
                task_dir = trainer.task_dirs[g_seq % len(trainer.task_dirs)]
                group_id = f"g{g_seq}-{task_dir.name}"
                target = trainer.targets_by_name[
                    route_group_to_harness(group_id, trainer.harness_order, seed=seed)
                ]
                reqs = [
                    RolloutRequest(
                        task_id=task_dir.name,
                        task_dir=task_dir,
                        harness=target,
                        llm_url=llm_url,
                        model_name=model_id,
                        group_id=group_id,
                        attempt_idx=att,
                        harness_patch_dir=trainer.harness_patch_dir,
                        guard_url=guard_url,
                        seed=seed + g_seq * trainer.num_generations + att,
                        capture_tokens=True,
                    )
                    for att in range(trainer.num_generations)
                ]
                norm, rewards, advs, r_mean, r_std = compute_harness_group_rewards_and_advantages(
                    trainer.bridge.run_rollouts(reqs),
                    shaper_config=trainer.efficiency_shaper,
                    token_weight_mode=trainer.token_weight_mode,
                    family_tool_budget=trainer.family_tool_budgets.get(task_dir.name),
                    graceful_abstention=trainer.graceful_abstention,
                )
                ann, _, _, _ = audit_episode_logprobs(norm)
                trainer.health_monitor.record_group(ann)
                bundles.append((group_id, ann, rewards, advs))
                if math.isfinite(r_mean):
                    means.append(r_mean)
                if math.isfinite(r_std):
                    stds.append(r_std)
            return bundles, means, stds

        def _train_step_fn(payload: Any) -> tuple[float, int, list[float], list[float]]:
            bundles, means, stds = payload
            s_loss, s_toks = trainer._run_grpo_update(bundles)
            return s_loss, s_toks, means, stds

        for _ in range(max_steps):
            if trainer.control.should_training_stop:
                break
            trainer.control = trainer.callback_handler.on_step_begin(
                trainer.args, trainer.state, trainer.control
            )
            cycle = coordinator.run_cycle(
                rollout_fn=_rollout_fn,
                train_step_fn=_train_step_fn,
                save_lora_fn=trainer._save_lora_dir,
                initial_lora_path=init_lora,
            )
            s_loss, s_toks, means, stds = cycle["train_result"]
            trainer.health_monitor.record_step(groups_per_step)
            trainer._tokens_seen += int(s_toks)
            loss_total += float(s_loss)
            completed += 1
            trainer.state.global_step, trainer.state.epoch = completed, completed / float(max_steps)
            health = trainer.health_monitor.summary()
            log_row: dict[str, Any] = {
                "loss": round(float(s_loss), 6),
                "learning_rate": float(trainer._get_learning_rate()),
                "num_tokens": float(trainer._tokens_seen),
                "harness/healthy": 1.0 if health["healthy"] else 0.0,
                **{f"harness/{k}": float(health[k]) for k in _HEALTH_KEYS},
            }
            if means:
                log_row["reward"] = float(sum(means) / len(means))
            if stds:
                log_row["reward_std"] = float(sum(stds) / len(stds))
            trainer.log(log_row)
            trainer.control = trainer.callback_handler.on_step_end(
                trainer.args, trainer.state, trainer.control
            )
            save_strat = getattr(trainer.args.save_strategy, "value", trainer.args.save_strategy)
            save_steps = int(getattr(trainer.args, "save_steps", 0) or 0)
            if save_strat == "steps" and save_steps > 0 and completed % save_steps == 0:
                trainer.save_model(str(Path(trainer.args.output_dir) / f"checkpoint-{completed}"))
                trainer.control = trainer.callback_handler.on_save(
                    trainer.args, trainer.state, trainer.control
                )

        avg_loss = loss_total / max(1, completed)
        final_metrics = {
            "train_runtime": round(time.perf_counter() - t_start, 4),
            "train_loss": round(avg_loss, 6),
            "num_tokens": float(trainer._tokens_seen),
            "steps": completed,
        }
        trainer.log(final_metrics)
        trainer.control = trainer.callback_handler.on_train_end(
            trainer.args, trainer.state, trainer.control
        )
        return TrainOutput(trainer.state.global_step, avg_loss, final_metrics)
    finally:
        trainer.close()
