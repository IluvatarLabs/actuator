"""Scoring, off-policy microbatch update, and stop-and-swap round loop for ``SequentialGRPOTrainer``.

Pure stdlib at import time (lazy ``torch`` / ``transformers`` imports inside functions).
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._grpo_shared import (
    Trajectory,
    _tokenize_prompt,
    validate_lora_for_vllm,
)
from actuator.adapters.trl._seq_grpo_ckpt import (
    _cleanup_transient_lora_dirs,
    _compute_sequential_advantages,
    _should_save_sequential_checkpoint,
)
from actuator.adapters.trl._seq_grpo_gpu import (
    SequentialRolloutRequest,
    SequentialRolloutResult,
    _judge_max_model_len,
    _resolve_model_exec_device,
    _teardown_is_verified_clear,
    pause_trainer_for_rollout,
    resolve_physical_gpu_identity,
    resume_trainer_after_rollout,
)
from actuator.adapters.trl._seq_grpo_trainer_update import (
    _LOSS_TYPES as _LOSS_TYPES,
    _accumulate_mb_metrics as _accumulate_mb_metrics,
    _build_off_policy_loss_config,
    _compute_sequential_mb_loss,
    _run_microbatch_pass as _run_microbatch_pass,
    _run_off_policy_update,
    _score_rollouts,
)

logger = logging.getLogger(__name__)

__all__ = [
    "_build_off_policy_loss_config",
    "_compute_sequential_mb_loss",
    "_run_off_policy_update",
    "_run_sequential_train_impl",
    "_score_rollouts",
]


def _build_round_requests(
    trainer: Any,
    dataset: Any,
    order: list[int],
    cursor: int,
    rng: random.Random,
    *,
    prompts_per_round: int,
    num_generations: int,
    max_completion: int,
) -> tuple[list[SequentialRolloutRequest], int, bool]:
    n_rows = len(dataset)
    cfg = trainer.sequential_config
    temperature = float(getattr(trainer, "temperature", 1.0) or 1.0)
    top_p = float(getattr(trainer, "top_p", 1.0) or 1.0)
    top_k = int(getattr(trainer, "top_k", 0) or 0)
    min_p = float(getattr(trainer, "min_p", 0.0) or 0.0)
    rep_penalty = float(getattr(trainer, "repetition_penalty", 1.0) or 1.0)
    requests: list[SequentialRolloutRequest] = []
    epoch_completed = False
    for _ in range(prompts_per_round):
        if cursor >= n_rows:
            rng.shuffle(order)
            cursor = 0
        row_idx = order[cursor]
        cursor += 1
        if cursor >= n_rows:
            epoch_completed = True
        row = dict(dataset[row_idx])
        raw_prompt = row.get("prompt")
        row_ctk = row.get("chat_template_kwargs")
        enable_thinking = (
            row_ctk.get("enable_thinking")
            if isinstance(row_ctk, Mapping) and "enable_thinking" in row_ctk
            else cfg.enable_thinking
        )
        prompt_ids = _tokenize_prompt(
            trainer.processing_class, raw_prompt, enable_thinking=enable_thinking
        )
        prompt_text = (
            raw_prompt
            if isinstance(raw_prompt, str)
            else trainer.processing_class.decode(prompt_ids, skip_special_tokens=False)
        )
        requests.append(
            SequentialRolloutRequest(
                prompt_index=row_idx,
                prompt_text=prompt_text,
                prompt_token_ids=prompt_ids,
                raw_prompt=raw_prompt,
                row=row,
                num_generations=num_generations,
                max_tokens=max_completion,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=rep_penalty,
            )
        )
    return requests, cursor, epoch_completed


def _execute_stop_and_swap_phase(
    trainer: Any,
    rollout_backend: Any,
    judge_runner: Any,
    requests: Sequence[SequentialRolloutRequest],
    *,
    round_dir: Path,
    work_dir: Path,
    round_idx: int,
    gpu_ctx: tuple[Any, int, str | None],
) -> tuple[list[SequentialRolloutResult], Any, Any, dict[str, Any]]:
    device, gpu_index, gpu_uuid = gpu_ctx
    policy_path, is_lora = trainer._export_policy_for_rollout(round_dir, round_idx=round_idx)
    pause_state = pause_trainer_for_rollout(
        trainer.model,
        trainer.optimizer,
        ref_model=getattr(trainer, "ref_model", None),
        device=device,
        pause_hook=trainer._pause_hook,
        gpu_index=gpu_index,
        gpu_uuid=gpu_uuid,
    )
    rollouts: list[SequentialRolloutResult] = []
    vram_after_vllm: dict[str, Any] = {}
    judge_result: Any = None
    gpu_verified_clear = False
    try:
        try:
            rollout_backend.start(
                policy_path=policy_path,
                is_lora=is_lora,
                round_idx=round_idx,
                baseline_used_gib=pause_state.vram_after_pause_gib,
            )
            rollouts = rollout_backend.generate_batch(requests)
        finally:
            vram_after_vllm = rollout_backend.stop()
            gpu_verified_clear = _teardown_is_verified_clear(vram_after_vllm)
        if not gpu_verified_clear:
            raise RuntimeError(
                f"Sequential rollout backend teardown did not verify clean GPU VRAM/process release "
                f"({vram_after_vllm!r}); refusing to resume trainer weights onto GPU."
            )
        if judge_runner is not None:
            gpu_verified_clear = False
            try:
                judge_result = judge_runner.grade_round(
                    rollouts,
                    round_idx=round_idx,
                    baseline_used_gib=pause_state.vram_after_pause_gib,
                )
            finally:
                gpu_verified_clear = (
                    _teardown_is_verified_clear(judge_result.vram_after_stop)
                    if judge_result is not None
                    else bool(getattr(judge_runner, "_last_teardown_verified", False))
                )
            if not gpu_verified_clear:
                raise RuntimeError(
                    "Sequential judge teardown did not verify clean GPU VRAM/process release; "
                    "refusing to resume trainer weights onto GPU."
                )
    finally:
        if is_lora:
            _cleanup_transient_lora_dirs(work_dir)
        if gpu_verified_clear:
            resume_trainer_after_rollout(
                trainer.model,
                trainer.optimizer,
                pause_state,
                ref_model=getattr(trainer, "ref_model", None),
                resume_hook=trainer._resume_hook,
            )
        else:
            logger.error(
                "Refusing to resume trainer weights onto GPU after round %d: "
                "rollout/judge GPU teardown verification failed.",
                round_idx,
            )
    return rollouts, pause_state, judge_result, vram_after_vllm


def _build_default_backends(
    trainer: Any,
    *,
    work_dir: Path,
    gpu_index: int,
    gpu_uuid: str | None,
    max_model_len: int,
    effective_lora_rank: int,
    vllm_backend_cls: type[Any],
    judge_runner_cls: type[Any],
) -> tuple[Any, Any]:
    cfg = trainer.sequential_config
    rollout_backend = trainer._custom_rollout_backend or vllm_backend_cls(
        base_model=cfg.base_model,
        base_revision=cfg.base_revision,
        tokenizer=trainer.processing_class,
        work_dir=work_dir,
        gpu_index=gpu_index,
        gpu_uuid=gpu_uuid,
        max_model_len=max_model_len,
        gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
        vram_limit_gb=cfg.vram_limit_gb,
        max_num_seqs=cfg.vllm_max_num_seqs,
        max_lora_rank=effective_lora_rank,
        cudagraph_mode=cfg.cudagraph_mode,
        enforce_eager=cfg.enforce_eager,
        trust_remote_code=cfg.trust_remote_code,
        concurrency=cfg.rollout_concurrency,
        health_timeout_s=cfg.health_timeout_s,
    )
    judge_runner = trainer._custom_judge_runner
    if judge_runner is None and cfg.sequential_judge_model:
        judge_runner = judge_runner_cls(
            judge_model=cfg.sequential_judge_model,
            judge_model_id=cfg.sequential_judge_model_id or cfg.sequential_judge_model,
            policy_model=cfg.base_model,
            policy_model_id=cfg.policy_model_id or cfg.base_model,
            revision=cfg.sequential_judge_revision,
            work_dir=work_dir,
            gpu_index=gpu_index,
            gpu_uuid=gpu_uuid,
            gpu_memory_utilization=min(0.85, cfg.vllm_gpu_memory_utilization),
            vram_limit_gb=cfg.vram_limit_gb,
            max_model_len=max_model_len,
            max_tokens=cfg.sequential_judge_max_tokens,
            reasoning_effort=cfg.sequential_judge_reasoning_effort,
            cudagraph_mode=cfg.cudagraph_mode,
            enforce_eager=cfg.enforce_eager,
            trust_remote_code=cfg.trust_remote_code,
            concurrency=cfg.rollout_concurrency,
        )
    return rollout_backend, judge_runner


def _build_trajectories_from_rollouts(
    rollouts: Sequence[SequentialRolloutResult],
    grouped_rewards: Sequence[Sequence[float | None]],
    *,
    round_idx: int,
    scale_rewards: str,
) -> list[Trajectory]:
    grouped_trajs: list[list[Trajectory]] = []
    for res, g_rewards in zip(rollouts, grouped_rewards, strict=True):
        group: list[Trajectory] = []
        for gen, rew in zip(res.generations, g_rewards, strict=True):
            scored = rew is not None and math.isfinite(float(rew))
            group.append(
                Trajectory(
                    prompt_id=f"r{round_idx}_p{res.prompt_index}",
                    policy_version=round_idx - 1,
                    end_policy_version=round_idx - 1,
                    prompt_token_ids=list(gen.prompt_token_ids or res.prompt_token_ids),
                    completion_token_ids=list(gen.token_ids),
                    completion_logprobs=list(gen.logprobs),
                    loss_mask=[1] * len(gen.token_ids) if scored else [0] * len(gen.token_ids),
                    completion_text=str(gen.text),
                    reward=float(rew) if scored else float("nan"),
                    error=None if scored else "unscored",
                    finish_reason=str(gen.finish_reason or ""),
                )
            )
        grouped_trajs.append(group)
    _compute_sequential_advantages(grouped_trajs, scale_rewards=scale_rewards)
    return [t for g in grouped_trajs for t in g]


def _run_sequential_round(
    trainer: Any,
    state: dict[str, Any],
    *,
    rollout_backend: Any,
    judge_runner: Any,
    work_dir: Path,
    gpu_ctx: tuple[Any, int, str | None],
    limits: tuple[int, int, int, int],
) -> bool:
    max_steps, prompts_per_round, num_generations, max_comp = limits
    cfg = trainer.sequential_config
    round_idx = state["completed_rounds"] + 1
    prev_step = int(trainer.state.global_step)
    t_round = time.perf_counter()
    round_dir = work_dir / f"round_{round_idx:04d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    requests, state["cursor"], epoch_completed = _build_round_requests(
        trainer,
        state["dataset"],
        state["order"],
        state["cursor"],
        state["rng"],
        prompts_per_round=prompts_per_round,
        num_generations=num_generations,
        max_completion=max_comp,
    )
    rollouts, pause_state, judge_result, vram_after_vllm = _execute_stop_and_swap_phase(
        trainer,
        rollout_backend,
        judge_runner,
        requests,
        round_dir=round_dir,
        work_dir=work_dir,
        round_idx=round_idx,
        gpu_ctx=gpu_ctx,
    )
    grouped_rewards, reward_stats = trainer._score_rollouts(
        rollouts, judge_result=judge_result, round_idx=round_idx
    )
    trajectories = _build_trajectories_from_rollouts(
        rollouts, grouped_rewards, round_idx=round_idx, scale_rewards=state["scale_rewards"]
    )
    train_metrics, steps_in_round, round_loss = trainer._run_off_policy_update(
        trajectories,
        device=gpu_ctx[0],
        max_steps=max_steps,
        round_idx=round_idx,
        reward_stats=reward_stats,
    )
    if steps_in_round > 0:
        state["completed_rounds"] = round_idx
        state["steps_done_total"] += steps_in_round
        state["loss_sum"] += round_loss
    will_stop = cfg.stop_after_round is not None and state["completed_rounds"] >= int(
        cfg.stop_after_round
    )
    if will_stop:
        state["stopped_after_round"] = state["completed_rounds"]

    round_rec: dict[str, Any] = {
        "round": round_idx,
        "global_step": int(trainer.state.global_step),
        "optimizer_steps_in_round": int(steps_in_round),
        "elapsed_s": round(time.perf_counter() - t_round, 2),
        "prompts": len(requests),
        "trajectories": len(trajectories),
        "valid_trajectories": sum(1 for t in trajectories if t.ok),
        "vram_after_pause_gib": pause_state.vram_after_pause_gib,
        "vram_after_vllm_stop": vram_after_vllm,
        "vram_after_judge_stop": judge_result.vram_after_stop if judge_result is not None else None,
        "rollout_stats": (
            dict(getattr(rollout_backend, "last_round_stats", {}))
            if getattr(rollout_backend, "last_round_stats", None)
            else None
        ),
        "reward": reward_stats,
        "train": {k: round(float(v), 6) for k, v in train_metrics.items()},
    }
    state["round_history"].append(round_rec)
    if steps_in_round > 0 and _should_save_sequential_checkpoint(
        prev_step=prev_step,
        cur_step=int(trainer.state.global_step),
        max_steps=max_steps,
        save_strategy=getattr(trainer.args, "save_strategy", "steps"),
        save_steps=getattr(trainer.args, "save_steps", None),
        will_stop=will_stop,
        epoch_completed=epoch_completed,
    ):
        round_rec["checkpoint"] = str(
            Path(trainer.args.output_dir) / f"checkpoint-{trainer.state.global_step}"
        )
        try:
            ckpt_dir = trainer._save_round_checkpoint(
                completed_rounds=state["completed_rounds"],
                cursor=state["cursor"],
                order=state["order"],
                rng=state["rng"],
                round_history=state["round_history"],
                stopped_after_round=state["stopped_after_round"],
                work_dir=work_dir,
            )
        except BaseException:
            round_rec.pop("checkpoint", None)
            raise
        round_rec["checkpoint"] = str(ckpt_dir)
        trainer.control = trainer.callback_handler.on_save(
            trainer.args, trainer.state, trainer.control
        )
    if will_stop:
        logger.info(
            "Sequential GRPO stopping cleanly after round %d (--stop-after-round %d).",
            state["completed_rounds"],
            int(cfg.stop_after_round),
        )
    return will_stop


def _run_sequential_train_impl(
    trainer: Any,
    *,
    resume_from_checkpoint: str | bool | None,
    vllm_backend_cls: type[Any],
    judge_runner_cls: type[Any],
) -> Any:
    from accelerate.utils import is_peft_model
    from transformers.trainer_utils import TrainOutput

    cfg = trainer.sequential_config
    max_steps = max(1, int(getattr(trainer.args, "max_steps", 1) or 1))
    num_generations = max(2, int(getattr(trainer, "num_generations", 4) or 4))
    gen_batch = max(
        num_generations,
        int(
            getattr(trainer.args, "generation_batch_size", None)
            or (
                int(getattr(trainer.args, "per_device_train_batch_size", 1) or 1)
                * int(getattr(trainer.args, "gradient_accumulation_steps", 1) or 1)
            )
        ),
    )
    prompts_per_round = max(1, gen_batch // num_generations)
    dataset = trainer.train_dataset
    if dataset is None or len(dataset) == 0:
        raise RuntimeError("SequentialGRPOTrainer requires a non-empty train_dataset.")
    n_rows = len(dataset)

    trainer.create_optimizer_and_scheduler(num_training_steps=max_steps)
    for attr in ("model", "optimizer", "lr_scheduler"):
        setattr(trainer.callback_handler, attr, getattr(trainer, attr))
    if getattr(trainer.args, "gradient_checkpointing", False) and hasattr(
        trainer.model, "gradient_checkpointing_enable"
    ):
        gc_kwargs = dict(getattr(trainer.args, "gradient_checkpointing_kwargs", None) or {})
        gc_kwargs.setdefault("use_reentrant", False)
        trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)

    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    is_vllm = str(cfg.rollout_backend_kind or "vllm").strip().lower() == "vllm"
    eff_lora_rank = (
        validate_lora_for_vllm(unwrapped, fallback_rank=cfg.lora_r)
        if (is_vllm and is_peft_model(unwrapped))
        else int(cfg.lora_r or 32)
    )
    device = _resolve_model_exec_device(unwrapped)
    gpu_index, gpu_uuid = resolve_physical_gpu_identity(
        device.index if device.type == "cuda" and device.index is not None else 0
    )
    work_dir = Path(trainer.args.output_dir) / "_sequential_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(getattr(trainer.args, "seed", 42) or 42))
    order = list(range(n_rows))
    rng.shuffle(order)
    loop_state: dict[str, Any] = {
        "dataset": dataset,
        "order": order,
        "cursor": 0,
        "rng": rng,
        "completed_rounds": 0,
        "round_history": [],
        "steps_done_total": 0,
        "loss_sum": 0.0,
        "stopped_after_round": None,
        "scale_rewards": str(getattr(trainer.args, "scale_rewards", "group") or "group"),
    }
    trainer.state.max_steps, trainer.state.global_step = max_steps, 0
    trainer.state.epoch, trainer.state.num_train_epochs = 0.0, 1

    if isinstance(resume_from_checkpoint, (str, Path)) and str(resume_from_checkpoint).strip():
        comp_r, cur, saved_ord, restored_rng, hist = trainer._restore_from_checkpoint(
            resume_from_checkpoint, n_rows=n_rows, device=device
        )
        loop_state.update(
            {"completed_rounds": comp_r, "cursor": cur, "order": saved_ord, "round_history": hist}
        )
        if restored_rng is not None:
            loop_state["rng"] = restored_rng
        logger.info(
            "Resumed sequential GRPO from %s (completed_rounds=%d, global_step=%d, cursor=%d)",
            resume_from_checkpoint,
            comp_r,
            trainer.state.global_step,
            cur,
        )

    trainer.control = trainer.callback_handler.on_train_begin(
        trainer.args, trainer.state, trainer.control
    )
    max_comp = int(getattr(trainer, "max_completion_length", 512) or 512)
    max_prompt = int(getattr(trainer.args, "max_prompt_length", 0) or 0)
    max_model_len = int(
        cfg.vllm_max_model_len
        or max(2048, max_comp * 2 + 1024, int(cfg.max_length or 0), max_prompt + max_comp)
    )
    if is_vllm:
        max_model_len = _judge_max_model_len(cfg.base_model, max_model_len)
    rollout_backend, judge_runner = _build_default_backends(
        trainer,
        work_dir=work_dir,
        gpu_index=gpu_index,
        gpu_uuid=gpu_uuid,
        max_model_len=max_model_len,
        effective_lora_rank=eff_lora_rank,
        vllm_backend_cls=vllm_backend_cls,
        judge_runner_cls=judge_runner_cls,
    )

    t_start = time.perf_counter()
    while trainer.state.global_step < max_steps and not trainer.control.should_training_stop:
        if cfg.stop_after_round is not None and loop_state["completed_rounds"] >= int(
            cfg.stop_after_round
        ):
            loop_state["stopped_after_round"] = loop_state["completed_rounds"]
            break
        if _run_sequential_round(
            trainer,
            loop_state,
            rollout_backend=rollout_backend,
            judge_runner=judge_runner,
            work_dir=work_dir,
            gpu_ctx=(device, gpu_index, gpu_uuid),
            limits=(max_steps, prompts_per_round, num_generations, max_comp),
        ):
            break

    runtime_s = max(1e-6, time.perf_counter() - t_start)
    steps_done = loop_state["steps_done_total"]
    avg_loss = loop_state["loss_sum"] / float(max(1, steps_done))
    final_metrics = {
        "train_runtime": round(runtime_s, 4),
        "train_steps_per_second": round(steps_done / runtime_s, 4),
        "train_loss": avg_loss,
        "num_tokens": int(trainer._tokens_seen),
        "epoch": float(trainer.state.epoch or 0.0),
        "step": int(trainer.state.global_step),
    }
    trainer.state.log_history.append(dict(final_metrics))
    trainer.actuator_sequential = {
        "vllm_mode": "sequential" if is_vllm else None,
        "rollout_backend": str(cfg.rollout_backend_kind or "vllm"),
        "cudagraph_mode": (
            ("EAGER" if cfg.enforce_eager else cfg.cudagraph_mode) if is_vllm else None
        ),
        "loss_type": cfg.loss_type,
        "completed_rounds": int(loop_state["completed_rounds"]),
        "global_step": int(trainer.state.global_step),
        "stopped_after_round": loop_state["stopped_after_round"],
        "judge_model": cfg.sequential_judge_model_id or cfg.sequential_judge_model,
        "rounds": loop_state["round_history"],
    }
    trainer.control = trainer.callback_handler.on_train_end(
        trainer.args, trainer.state, trainer.control
    )
    return TrainOutput(
        global_step=int(trainer.state.global_step), training_loss=avg_loss, metrics=final_metrics
    )
