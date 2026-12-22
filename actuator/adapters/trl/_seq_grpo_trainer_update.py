"""Off-policy loss configuration, rollout scoring, and microbatch update for sequential GRPO."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace as dataclass_replace
from typing import Any, Literal

from actuator.adapters.trl._async_grpo_loss import (
    OffPolicyLossConfig,
    _collate_trajectories,
    _reference_adapter_context,
    _trim_pad_columns,
    compute_off_policy_loss,
    pack_dynamic_microbatches,
)
from actuator.adapters.trl._grpo_shared import Trajectory, _call_reward_func
from actuator.adapters.trl._seq_grpo_gpu import SequentialRolloutResult, _extract_reference_answer

_LOSS_TYPES: dict[str, Literal["icepop", "ipo", "ppo", "cispo", "dapo", "dr_grpo", "trl"]] = {
    "icepop": "icepop",
    "ipo": "ipo",
    "ppo": "ppo",
    "cispo": "cispo",
    "dapo": "dapo",
    "dr_grpo": "dr_grpo",
    "trl": "trl",
}


def _build_off_policy_loss_config(trainer: Any) -> OffPolicyLossConfig:
    cfg = trainer.sequential_config
    live_beta = float(getattr(trainer, "beta", getattr(trainer.args, "beta", 0.0)) or 0.0)
    loss_name = _LOSS_TYPES.get(str(cfg.loss_type or "icepop").strip().lower(), "icepop")
    eps_low = float(getattr(trainer.args, "epsilon", 0.2) or 0.2)
    eps_high = float(getattr(trainer.args, "epsilon_high", None) or eps_low)
    ratio_low = (
        max(1e-4, 1.0 - eps_low)
        if loss_name in ("ppo", "dapo", "dr_grpo")
        else float(cfg.ratio_low)
    )
    ratio_high = (
        (1.0 + eps_high) if loss_name in ("ppo", "dapo", "dr_grpo") else float(cfg.ratio_high)
    )
    return OffPolicyLossConfig(
        loss_type=loss_name,
        ratio_low=ratio_low,
        ratio_high=ratio_high,
        ipo_eps=float(cfg.ipo_eps),
        max_importance_ratio=float(cfg.max_importance_ratio),
        beta=live_beta,
        max_completion_length=int(getattr(trainer, "max_completion_length", 512) or 512),
        seq_veto_threshold=cfg.seq_veto_threshold,
    )


def _compute_sequential_mb_loss(
    trainer: Any, model: Any, inputs: Mapping[str, Any], *, return_outputs: bool
) -> Any:
    entropy_coef = float(inputs.get("entropy_coef", 0.0) or 0.0)
    if entropy_coef > 0.0:
        trainer._entropy_bonus_enabled = True
    per_token_logps, entropies, aux_loss = trainer._get_per_token_logps_and_entropies(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        int(inputs["logits_to_keep"]),
        compute_entropy=True,
        compute_aux_loss=getattr(trainer, "aux_loss_enabled", False),
    )
    loss, lm = compute_off_policy_loss(
        trainer_logprobs=per_token_logps,
        inference_logprobs=inputs["sampling_per_token_logps"],
        advantages=inputs["advantages"],
        loss_mask=inputs["completion_mask"],
        config=inputs["loss_cfg"],
        ref_logprobs=inputs.get("ref_per_token_logps"),
        weight_normalizer=float(inputs["weight_normalizer"]),
    )
    metrics_out = inputs.get("_metrics_out")
    mask_bool = inputs["completion_mask"].bool()
    if entropies is not None and bool(mask_bool.any()):
        if entropy_coef > 0.0:
            ent_bonus = (
                entropies * inputs["completion_mask"].to(dtype=entropies.dtype)
            ).sum() / max(float(inputs["entropy_denominator"]), 1.0)
            loss = loss - entropy_coef * ent_bonus
        if isinstance(metrics_out, dict):
            metrics_out["entropy"] = float(entropies[mask_bool].detach().mean().item())
    if getattr(trainer, "aux_loss_enabled", False) and aux_loss is not None:
        coef = float(
            getattr(trainer, "router_aux_loss_coef", getattr(trainer, "aux_loss_coef", 0.0))
        )
        loss = loss + coef * float(inputs.get("aux_weight", 1.0) or 1.0) * aux_loss
    if isinstance(metrics_out, dict):
        metrics_out.update(lm)
    return (loss, None) if return_outputs else loss


def _score_rollouts(
    trainer: Any,
    rollouts: Sequence[SequentialRolloutResult],
    *,
    judge_result: Any,
    round_idx: int = 0,
) -> tuple[list[list[float | None]], dict[str, Any]]:
    flat_prompts = []
    flat_completions = []
    flat_comp_ids = []
    flat_rows = []
    flat_finish = []
    flat_trunc = []
    flat_gids = []
    for g_idx, res in enumerate(rollouts):
        is_conv = isinstance(res.raw_prompt, list)
        for gen in res.generations:
            flat_prompts.append(res.raw_prompt)
            flat_completions.append(
                [{"role": "assistant", "content": gen.text}] if is_conv else gen.text
            )
            flat_comp_ids.append(list(gen.token_ids))
            flat_rows.append(res.row)
            f_reason = str(getattr(gen, "finish_reason", "") or "")
            flat_finish.append(f_reason)
            flat_trunc.append(f_reason.strip().lower() == "length")
            flat_gids.append(g_idx)

    n_total = len(flat_completions)
    rule_sums = [0.0] * n_total
    rule_counts = [0] * n_total
    if trainer.reward_funcs:
        raw_w = getattr(trainer, "reward_weights", None)
        weights = (
            [float(w) for w in raw_w]
            if (raw_w is not None and len(raw_w) == len(trainer.reward_funcs))
            else [1.0] * len(trainer.reward_funcs)
        )
        for fn, weight in zip(trainer.reward_funcs, weights, strict=True):
            vals = _call_reward_func(
                fn,
                prompts=flat_prompts,
                completions=flat_completions,
                completion_ids=flat_comp_ids,
                rows=flat_rows,
                finish_reasons=flat_finish,
                truncated=flat_trunc,
                group_ids=flat_gids,
                answer_judge=None,
                trainer_state=getattr(trainer, "state", None),
            )
            for idx, v in enumerate(vals):
                if v is not None:
                    rule_sums[idx] += weight * float(v)
                    rule_counts[idx] += 1

    grouped_rewards: list[list[float | None]] = []
    all_rule = []
    all_comb = []
    unscored = 0
    flat_pos = 0
    for g_idx, res in enumerate(rollouts):
        g_scores: list[float | None] = []
        has_ref = _extract_reference_answer(res.row) is not None
        for s_idx in range(len(res.generations)):
            r_rule = rule_sums[flat_pos] if rule_counts[flat_pos] > 0 else None
            if r_rule is not None:
                all_rule.append(r_rule)
            r_judge = judge_result.scores[g_idx][s_idx] if judge_result is not None else None
            if r_judge is not None:
                if r_rule is None:
                    combined: float | None = float(r_judge)
                elif has_ref and 0.0 <= r_rule <= 1.0:
                    combined = max(float(r_rule), float(r_judge))
                else:
                    combined = 0.5 * float(r_rule) + 0.5 * float(r_judge)
            else:
                combined = float(r_rule) if r_rule is not None else None
            g_scores.append(combined)
            if combined is None:
                unscored += 1
            else:
                all_comb.append(combined)
            flat_pos += 1
        grouped_rewards.append(g_scores)

    if n_total > 0 and not all_comb:
        raise RuntimeError(
            f"Sequential GRPO round {round_idx} produced zero valid scored trajectories "
            f"({unscored}/{n_total} unscored); refusing to train on unscored rollouts."
        )
    mean_c = (sum(all_comb) / len(all_comb)) if all_comb else 0.0
    var_c = (sum((v - mean_c) ** 2 for v in all_comb) / len(all_comb)) if all_comb else 0.0
    return grouped_rewards, {
        "reward_mean": round(mean_c, 6),
        "reward_std": round(math.sqrt(max(0.0, var_c)), 6),
        "scored_count": len(all_comb),
        "unscored_count": unscored,
        "rule_reward_mean": round(sum(all_rule) / len(all_rule), 6) if all_rule else None,
        "judge_reward_mean": (
            round(judge_result.mean_score, 6)
            if (judge_result is not None and judge_result.mean_score is not None)
            else None
        ),
        "judge_graded_count": judge_result.graded_count if judge_result is not None else 0,
        "judge_parse_failures": judge_result.parse_failures if judge_result is not None else 0,
    }


def _accumulate_mb_metrics(
    mb_metrics: Mapping[str, float],
    mb_w_tok: float,
    mb_w_seq: float,
    tok_sums: dict[str, float],
    tok_w: dict[str, float],
    seq_sums: dict[str, float],
    seq_w: dict[str, float],
) -> None:
    for mk, mv in mb_metrics.items():
        if mk == "veto_seq_fraction":
            seq_sums[mk] = seq_sums.get(mk, 0.0) + float(mv) * mb_w_seq
            seq_w[mk] = seq_w.get(mk, 0.0) + mb_w_seq
        elif mk in ("pre_rs_token_count", "veto_seq_count"):
            seq_sums[mk] = seq_sums.get(mk, 0.0) + float(mv)
            seq_w[mk] = 1.0
        elif mk == "mismatch_max":
            tok_sums[mk] = max(tok_sums.get(mk, float("-inf")), float(mv))
            tok_w[mk] = 1.0
        else:
            tok_sums[mk] = tok_sums.get(mk, 0.0) + float(mv) * mb_w_tok
            tok_w[mk] = tok_w.get(mk, 0.0) + mb_w_tok


def _run_microbatch_pass(
    trainer: Any,
    sub_trajs: Sequence[Trajectory],
    *,
    pad_id: int,
    device: Any,
    unwrapped: Any,
    loss_cfg: OffPolicyLossConfig,
    shared_denom: float,
    total_active_tokens: int,
    entropy_coef: float,
) -> tuple[float, int, float, dict[str, float], OffPolicyLossConfig]:
    import torch
    from accelerate.utils import is_peft_model

    collated = _collate_trajectories(sub_trajs, pad_token_id=pad_id, device=device)
    p_ids, p_mask, c_ids, c_mask, logits_to_keep, (sampling_lps,) = _trim_pad_columns(
        collated["prompt_ids"],
        collated["prompt_mask"],
        collated["completion_ids"],
        collated["completion_mask"],
        collated["sampling_per_token_logps"],
    )
    input_ids = torch.cat([p_ids, c_ids], dim=1)
    attention_mask = torch.cat([p_mask, c_mask], dim=1)
    mb_tokens = int(attention_mask.sum().item())
    mb_active = float(int(c_mask.bool().sum().item()))

    live_beta = float(getattr(trainer, "beta", loss_cfg.beta) or 0.0)
    if live_beta != loss_cfg.beta:
        loss_cfg = dataclass_replace(loss_cfg, beta=live_beta)
    ref_lps: Any = None
    if loss_cfg.beta > 0.0:
        if is_peft_model(unwrapped):
            with torch.no_grad(), _reference_adapter_context(unwrapped):
                ref_lps, _, _ = trainer._get_per_token_logps_and_entropies(
                    trainer.model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    compute_entropy=False,
                    compute_aux_loss=False,
                )
        elif getattr(trainer, "ref_model", None) is not None:
            with torch.no_grad():
                ref_lps, _, _ = trainer._get_per_token_logps_and_entropies(
                    trainer.ref_model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    compute_entropy=False,
                    compute_aux_loss=False,
                )

    mb_metrics: dict[str, float] = {}
    mb_inputs = {
        "_actuator_sequential_microbatch": True,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "logits_to_keep": logits_to_keep,
        "completion_mask": c_mask,
        "sampling_per_token_logps": sampling_lps,
        "advantages": collated["advantages"],
        "ref_per_token_logps": ref_lps,
        "loss_cfg": loss_cfg,
        "weight_normalizer": shared_denom,
        "entropy_denominator": float(max(1, total_active_tokens)),
        "entropy_coef": entropy_coef,
        "aux_weight": mb_active / float(max(1, total_active_tokens)),
        "_metrics_out": mb_metrics,
    }
    with trainer.compute_loss_context_manager():
        loss = trainer.compute_loss(trainer.model, mb_inputs)
    trainer.accelerator.backward(loss)
    return float(loss.detach().item()), mb_tokens, mb_active, mb_metrics, loss_cfg


def _run_off_policy_update(
    trainer: Any,
    trajectories: Sequence[Trajectory],
    *,
    device: Any,
    max_steps: int,
    round_idx: int,
    reward_stats: Mapping[str, Any],
) -> tuple[dict[str, float], int, float]:
    valid_trajs = [t for t in trajectories if getattr(t, "ok", True) and any(t.loss_mask)]
    if not valid_trajs:
        raise RuntimeError(
            f"Sequential GRPO round {round_idx} has zero valid scored trajectories with "
            "active completion tokens; refusing to perform an empty update."
        )
    total_active = sum(sum(1 for m in t.loss_mask if m) for t in valid_trajs)
    if total_active <= 0:
        raise RuntimeError(
            (
                f"Sequential GRPO round {round_idx} has zero active completion tokens; "
                "refusing empty update."
            )
        )
    tok = trainer.processing_class
    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
    num_iters = max(1, int(getattr(trainer.args, "num_iterations", 1) or 1))
    per_dev_bs = max(1, int(getattr(trainer.args, "per_device_train_batch_size", 1) or 1))
    loss_cfg = _build_off_policy_loss_config(trainer)
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    shared_denom = (
        max(float(len(valid_trajs) * int(loss_cfg.max_completion_length)), 1e-8)
        if (loss_cfg.loss_type == "dr_grpo" and loss_cfg.max_completion_length)
        else float(max(1, total_active))
    )
    entropy_coef = float(
        getattr(trainer, "entropy_coef", getattr(trainer.args, "entropy_coef", 0.0)) or 0.0
    )
    if trainer.sequential_config.microbatch_tokens is not None:
        mb_indices = pack_dynamic_microbatches(
            [len(t.prompt_token_ids) + len(t.completion_token_ids) for t in valid_trajs],
            max_tokens_per_microbatch=int(trainer.sequential_config.microbatch_tokens),
        )
    else:
        mb_indices = [
            list(range(i, min(i + per_dev_bs, len(valid_trajs))))
            for i in range(0, len(valid_trajs), per_dev_bs)
        ]

    trainer.model.train()
    last_metrics: dict[str, float] = {}
    round_loss_sum = 0.0
    steps_done = 0
    for _ in range(num_iters):
        if trainer.state.global_step >= max_steps or trainer.control.should_training_stop:
            break
        trainer.control = trainer.callback_handler.on_step_begin(
            trainer.args, trainer.state, trainer.control
        )
        if trainer.control.should_training_stop:
            break
        trainer.optimizer.zero_grad(set_to_none=True)
        iter_loss = 0.0
        iter_tokens = 0
        tok_s: dict[str, float] = {}
        tok_w: dict[str, float] = {}
        seq_s: dict[str, float] = {}
        seq_w: dict[str, float] = {}
        prev_ga = getattr(trainer, "current_gradient_accumulation_steps", 1)
        trainer.current_gradient_accumulation_steps = 1
        try:
            for idxs in mb_indices:
                sub = [valid_trajs[i] for i in idxs]
                mb_loss, mb_toks, mb_act, mb_m, loss_cfg = _run_microbatch_pass(
                    trainer,
                    sub,
                    pad_id=pad_id,
                    device=device,
                    unwrapped=unwrapped,
                    loss_cfg=loss_cfg,
                    shared_denom=shared_denom,
                    total_active_tokens=total_active,
                    entropy_coef=entropy_coef,
                )
                iter_loss += mb_loss
                iter_tokens += mb_toks
                _accumulate_mb_metrics(
                    mb_m, max(mb_act, 1.0), float(len(sub)), tok_s, tok_w, seq_s, seq_w
                )
        finally:
            trainer.current_gradient_accumulation_steps = prev_ga

        live_gn = float(getattr(trainer.args, "max_grad_norm", 1.0) or 0.0)
        if live_gn > 0.0:
            trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), live_gn)
        trainer.control = trainer.callback_handler.on_pre_optimizer_step(
            trainer.args, trainer.state, trainer.control
        )
        if trainer.control.should_training_stop:
            trainer.optimizer.zero_grad(set_to_none=True)
            break
        trainer.optimizer.step()
        if hasattr(trainer.callback_handler, "on_optimizer_step"):
            trainer.control = trainer.callback_handler.on_optimizer_step(
                trainer.args, trainer.state, trainer.control
            )
        if trainer.lr_scheduler is not None:
            trainer.lr_scheduler.step()
        trainer.optimizer.zero_grad(set_to_none=True)

        trainer._tokens_seen += iter_tokens
        trainer.state.global_step += 1
        trainer.state.epoch = float(trainer.state.global_step) / float(max_steps)
        steps_done += 1
        round_loss_sum += iter_loss
        step_metrics = {
            **{k: v / tok_w[k] for k, v in tok_s.items() if tok_w.get(k, 0.0) > 0.0},
            **{k: v / seq_w[k] for k, v in seq_s.items() if seq_w.get(k, 0.0) > 0.0},
            "loss": iter_loss,
            "num_tokens": float(trainer._tokens_seen),
        }
        last_metrics = step_metrics
        log_row: dict[str, Any] = {
            "loss": float(iter_loss),
            "reward": float(reward_stats["reward_mean"]),
            "reward_std": float(reward_stats["reward_std"]),
            "num_tokens": int(trainer._tokens_seen),
            "sequential/round": float(round_idx),
            "learning_rate": float(trainer._get_learning_rate()),
        }
        for key in (
            "kl",
            "entropy",
            "mismatch_kl",
            "mean_ratio",
            "is_clipped",
            "is_masked",
            "kl_sample_train",
            "mismatch_mean",
            "veto_seq_fraction",
        ):
            if key in step_metrics:
                log_row[key if key in ("kl", "entropy") else f"async/{key}"] = float(
                    step_metrics[key]
                )
        trainer.log(log_row)
        trainer.control = trainer.callback_handler.on_step_end(
            trainer.args, trainer.state, trainer.control
        )

    if steps_done > 0:
        last_metrics["loss"] = round_loss_sum / float(steps_done)
    last_metrics["num_tokens"] = float(trainer._tokens_seen)
    return last_metrics, steps_done, round_loss_sum
