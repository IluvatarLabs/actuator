"""Opt-in loop-owning external harness configuration, scoring, logprob auditing, and batch helpers."""

from __future__ import annotations

import logging
import math
import os
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import HARBOR

logger = logging.getLogger(__name__)


def harness_names(recipe: Any) -> tuple[str, ...]:
    """Return configured opt-in external harness name(s) on ``recipe``, else ``()``."""
    transform = getattr(recipe, "transform", None)
    names: list[str] = []
    for raw in (
        getattr(transform, "harnesses", None),
        getattr(transform, "harness", None),
        getattr(recipe, "harness", None),
    ):
        if isinstance(raw, str):
            cleaned = raw.strip()
            if cleaned and cleaned not in names:
                names.append(cleaned)
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                cleaned = str(item).strip()
                if cleaned and cleaned not in names:
                    names.append(cleaned)
    return tuple(names)


def _sanitize_harness_id(raw: str | None, *, default: str = "actuator-harness") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", str(raw or "").strip()).strip("-_")
    return cleaned[:64] if (cleaned and cleaned[0].isalnum()) else default


def _split_csv_or_seq(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        return tuple(p.strip() for p in raw.split(",") if p.strip())
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(p).strip() for p in raw if str(p).strip())
    return ()


def _first_attr(transform: Any, recipe: Any, *names: str, default: Any = None) -> Any:
    for obj in (transform, recipe):
        for name in names:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return default


def resolve_harness_runtime_options(recipe: Any) -> dict[str, Any]:
    """Defensively read opt-in external-harness settings from ``recipe.transform`` and ``recipe``."""
    t = getattr(recipe, "transform", None)
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    names = harness_names(recipe)
    raw_eff_flag = _first_attr(t, recipe, "efficiency_shaping")
    raw_eff_weight = _first_attr(t, recipe, "efficiency_weight")
    eff_enabled = (
        bool(raw_eff_flag)
        if raw_eff_flag is not None
        else (float(raw_eff_weight) > 0.0 if raw_eff_weight is not None else False)
    )
    raw_fam = _first_attr(t, recipe, "family_tool_budgets") or {}
    raw_tw = _first_attr(t, recipe, "token_weight_mode", "harness_token_weight_mode")
    if raw_tw is None and str(trainer_args.get("loss_type", "")).strip().lower() == "dr_grpo":
        raw_tw = "dr_grpo"
    tw_mode = str(raw_tw or "uniform").strip().lower()
    tw_mode = tw_mode if tw_mode in ("uniform", "dr_grpo") else "uniform"
    raw_exec = _first_attr(t, recipe, "execution_mode")
    raw_tids = _first_attr(t, recipe, "task_ids")
    raw_patch = _first_attr(t, recipe, "harness_patch_dir")
    raw_init = _first_attr(t, recipe, "init_adapter_path")
    return {
        "harnesses": names,
        "guard": bool(getattr(t, "guard", False) or getattr(recipe, "guard", False)),
        "guard_plugins": _split_csv_or_seq(
            _first_attr(t, recipe, "guard_plugins", "safeagents_plugins")
        ),
        "efficiency_shaping": eff_enabled,
        "efficiency_weight": float(raw_eff_weight) if raw_eff_weight is not None else 0.1,
        "default_tool_budget": float(
            _first_attr(t, recipe, "efficiency_tool_budget", "default_tool_budget") or 30.0
        ),
        "family_tool_budgets": {str(k): float(v) for k, v in raw_fam.items()}
        if isinstance(raw_fam, Mapping)
        else {},
        "token_weight_mode": tw_mode,
        "vllm_lora_name": _sanitize_harness_id(
            str(
                _first_attr(t, recipe, "vllm_lora_name")
                or (f"actuator-{names[0]}" if names else "actuator-harness")
            ),
            default="actuator-harness",
        ),
        "execution_mode": str(raw_exec).strip().lower() if raw_exec else None,
        "vllm_sleep_level": int(getattr(t, "vllm_sleep_level", None) or 1),
        "max_concurrent_containers": getattr(t, "max_concurrent_containers", None),
        "sandbox": str(getattr(t, "sandbox", None) or "docker"),
        "agent_timeout_sec": float(getattr(t, "agent_timeout_sec", None) or 600.0),
        "agent_step_limit": int(getattr(t, "agent_step_limit", None) or 30),
        "allow_task_env": _split_csv_or_seq(getattr(t, "allow_task_env", None)),
        "pids_limit": int(getattr(t, "pids_limit", None) or 256),
        "memory_mb": int(getattr(t, "memory_mb", None) or 4096),
        "harness_patch_dir": Path(str(raw_patch)) if raw_patch else None,
        "init_adapter_path": Path(str(raw_init)) if raw_init else None,
        "task_ids": tuple(str(x).strip() for x in raw_tids if str(x).strip())
        if (isinstance(raw_tids, Sequence) and not isinstance(raw_tids, (str, bytes)))
        else None,
        "acl_scope": str(_first_attr(t, recipe, "acl_scope") or "org"),
        "run_id": _sanitize_harness_id(
            os.environ.get("ACTUATOR_RUN_ID") or getattr(getattr(recipe, "run", None), "id", None),
            default="run-harness",
        ),
    }


def build_harness_targets(recipe: Any, *, model_name: str | None = None) -> tuple[Any, ...]:
    """Build frozen :class:`~actuator.harness.contracts.HarnessTarget` objects for ``recipe``."""
    from actuator.harness.contracts import HarnessTarget, harness_training_reasoning_effort

    opts = resolve_harness_runtime_options(recipe)
    dataset_spec = str(getattr(recipe.transform, "environment", None) or "")
    target_model = model_name or str(recipe.model)
    effort = harness_training_reasoning_effort(recipe)
    return tuple(
        HarnessTarget(
            name=name,
            dataset=dataset_spec,
            sandbox=opts["sandbox"],
            model=target_model,
            reasoning_effort=effort,
            agent_timeout_sec=opts["agent_timeout_sec"],
            agent_step_limit=opts["agent_step_limit"],
            allow_task_env=opts["allow_task_env"],
            pids_limit=opts["pids_limit"],
            memory_mb=opts["memory_mb"],
            acl_scope=opts["acl_scope"],
        )
        for name in opts["harnesses"]
    )


def resolve_harbor_task_dirs(recipe: Any) -> list[Path]:
    """Discover Harbor task directories for an external-harness run via ``harbor_openenv``."""
    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks
    from actuator.recipes.schema import hub_source

    opts = resolve_harness_runtime_options(recipe)
    task_dirs = list[Path]()
    dataset = getattr(recipe.transform, "dataset", None)
    if dataset:
        from actuator.data.rows import split_parts, validate

        parts = split_parts(dataset)
        if parts is not None and "train" in parts:
            read = validate(parts["train"])
            all_tasks = discover_harbor_tasks(Path(read.tasks))
            by_name = {p.name: p for p in all_tasks}
            for row in read.rows:
                tname = str(row.get("task") or "")
                idx = row.get("task_index")
                if tname and tname in by_name:
                    task_dirs.append(by_name[tname])
                elif isinstance(idx, int) and 0 <= idx < len(all_tasks):
                    task_dirs.append(all_tasks[idx])

    if not task_dirs:
        env_spec = str(getattr(recipe.transform, "environment", None) or "").strip()
        raw_target = (
            env_spec.removeprefix(HARBOR).strip() if env_spec.startswith(HARBOR) else env_spec
        )
        if not raw_target:
            raise ActuatorRefusal(
                (
                    "transform.harness requires a Harbor task set (transform.environment: "
                    "harbor:<path_or_hub_id>)."
                )
            )
        local_dir = Path(raw_target).expanduser()
        if local_dir.is_dir():
            task_dirs = discover_harbor_tasks(local_dir)
        else:
            from actuator.harness.task_sets import fetch_hub_task_set

            repo_id, revision = hub_source(raw_target)
            try:
                snapshot = fetch_hub_task_set(repo_id, revision)
            except ActuatorRefusal:
                raise
            except Exception as exc:
                raise ActuatorRefusal(
                    (
                        f"Could not download Harbor task set {raw_target!r}: "
                        f"{type(exc).__name__}: {str(exc).rstrip('.')}. Nothing was run."
                    )
                ) from None
            task_dirs = discover_harbor_tasks(snapshot)

    if opts["task_ids"]:
        wanted = set(opts["task_ids"])
        task_dirs = [p for p in task_dirs if p.name in wanted]
    if not task_dirs:
        raise ActuatorRefusal(
            f"No Harbor tasks containing task.toml were found for {recipe.transform.environment!r}."
        )
    return task_dirs


def _apply_guard_block_flags(results: Sequence[Any]) -> list[Any]:
    from actuator.harness.guard_proxy import has_guard_block_notice

    out: list[Any] = []
    for res in results:
        updated = []
        detected = 0
        for turn in getattr(res, "turns", ()):
            blocked = bool(turn.guard_blocked) or has_guard_block_notice(turn.assistant_text)
            detected += int(blocked)
            updated.append(
                replace(turn, guard_blocked=True) if blocked != bool(turn.guard_blocked) else turn
            )
        total = max(int(getattr(res, "guard_blocks", 0) or 0), detected)
        if total > 0 and (total != res.guard_blocks or res.correctness != 0.0 or res.reward != 0.0):
            out.append(
                replace(res, turns=tuple(updated), guard_blocks=total, correctness=0.0, reward=0.0)
            )
        elif updated and tuple(updated) != res.turns:
            out.append(replace(res, turns=tuple(updated)))
        else:
            out.append(res)
    return out


def compute_harness_group_rewards_and_advantages(
    results: Sequence[Any],
    *,
    shaper_config: Any | None = None,
    token_weight_mode: str = "uniform",
    family_tool_budget: float | None = None,
    graceful_abstention: bool = False,
) -> tuple[list[Any], list[float], list[float], float, float]:
    """Score one external-harness rollout group and compute group-relative advantages."""
    from actuator.adapters.trl.harness_grpo import EfficiencyShaperConfig, shape_group_rewards

    normalized = _apply_guard_block_flags(results)
    if not normalized:
        return [], [], [], math.nan, math.nan
    cfg = shaper_config if shaper_config is not None else EfficiencyShaperConfig(enabled=False)
    shaped = shape_group_rewards(normalized, config=cfg, family_tool_budget=family_tool_budget)

    valid_indices = list[int]()
    rewards = list[float]()
    for idx, (res, val) in enumerate(zip(normalized, shaped, strict=True)):
        if bool(res.ok and res.infra_error is None and math.isfinite(val)):
            valid_indices.append(idx)
            rewards.append(float(val))
        else:
            rewards.append(math.nan)

    advantages = [0.0] * len(normalized)
    if not valid_indices:
        return normalized, rewards, advantages, math.nan, math.nan

    if graceful_abstention:
        from actuator.adapters.trl.harness_grpo import _effective_correctness
        from actuator.probes.abstention import GracefulRewardWrapper

        valid_comps = [str(getattr(normalized[i], "final_text", "") or "") for i in valid_indices]
        valid_raw = [_effective_correctness(normalized[i]) for i in valid_indices]
        wrapper = GracefulRewardWrapper(lambda comps, **_: valid_raw, group_size=len(valid_indices))
        for i, raw_r, gval in zip(
            valid_indices, valid_raw, wrapper.score_group(valid_comps, valid_raw), strict=True
        ):
            rewards[i] = float(gval) + (
                (rewards[i] - raw_r) if raw_r > wrapper.correct_threshold else 0.0
            )

    valid_vals = [rewards[i] for i in valid_indices]
    mean_r = sum(valid_vals) / len(valid_vals)
    std_r = math.sqrt(sum((v - mean_r) ** 2 for v in valid_vals) / len(valid_vals))
    for i in valid_indices:
        diff = rewards[i] - mean_r
        advantages[i] = (
            diff
            if token_weight_mode == "dr_grpo"
            else (0.0 if std_r < 1e-8 else diff / (std_r + 1e-8))
        )
    return normalized, rewards, advantages, mean_r, std_r


def audit_episode_logprobs(results: Sequence[Any]) -> tuple[list[Any], list[bool], int, int]:
    """Validate aligned finite per-token logprobs; NEVER fabricates ``0.0`` logprobs."""
    annotated = list[Any]()
    logprobs_ok = list[bool]()
    dropped = 0
    eligible = 0
    for res in results:
        valid_turns = [t for t in getattr(res, "turns", ()) if t.prompt_ids and t.output_ids]
        bad_turns = sum(
            1
            for turn in valid_turns
            if len(lps := getattr(turn, "output_logprobs", ())) != len(turn.output_ids)
            or any(not math.isfinite(float(lp)) for lp in lps)
        )
        is_cand = bool(
            getattr(res, "ok", False) and getattr(res, "infra_error", None) is None and valid_turns
        )
        if bad_turns > 0:
            annotated.append(
                replace(
                    res,
                    turn_mismatch=max(0, int(getattr(res, "turn_mismatch", 0) or 0)) + bad_turns,
                )
            )
            logprobs_ok.append(False)
            if is_cand:
                eligible = eligible + 1
                dropped = dropped + 1
        else:
            annotated.append(res)
            eligible += int(is_cand)
            logprobs_ok.append(is_cand)
    return annotated, logprobs_ok, dropped, eligible


def _load_trl_rollout_types() -> tuple[bool, Any, Any, Any, Any, Any]:
    try:
        import numpy as np
        from trl.trainer.async_grpo_trainer import (
            Rollout,
            RolloutSample,
            TurnRecord,
            _chain_to_sequences,
        )

        return True, np, Rollout, RolloutSample, TurnRecord, _chain_to_sequences
    except ImportError:
        from trl.experimental.async_grpo.async_rollout_worker import (
            RolloutSample,
            TurnRecord,
            _chain_to_sequences,
        )

        return False, None, None, RolloutSample, TurnRecord, _chain_to_sequences


def _partition_batch_results(
    batch_groups: Sequence[tuple[int, Path, str, list[Any]]],
    batch_requests: Sequence[Any],
    all_results: Sequence[Any],
) -> dict[str, list[Any]]:
    by_group: dict[str, list[Any]] = {gid: [] for _, _, gid, _ in batch_groups}
    unmatched: list[Any] = []
    for res in all_results:
        bucket = by_group.get(str(getattr(res, "group_id", "")))
        if bucket is not None:
            bucket.append(res)
        else:
            unmatched.append(res)
    if (
        unmatched
        and len(unmatched) == len(all_results) == len(batch_requests)
        and all(not getattr(r, "group_id", None) for r in all_results)
    ):
        pos = 0
        for _, _, gid, reqs in batch_groups:
            by_group[gid] = list(all_results[pos : pos + len(reqs)])
            pos += len(reqs)
        unmatched = []
    if unmatched:
        raise RuntimeError(
            (
                f"Bridge returned {len(unmatched)} rollout result(s) with unrecognized "
                f"group_id(s) for batch {[gid for _, _, gid, _ in batch_groups]!r}."
            )
        )
    for _, _, gid, reqs in batch_groups:
        if len(by_group[gid]) != len(reqs):
            raise RuntimeError(
                (
                    f"Bridge returned {len(by_group[gid])}/{len(reqs)} rollout result(s) for "
                    f"group {gid!r}."
                )
            )
    return by_group


def _build_harness_samples(
    res: Any,
    *,
    group_id_str: str,
    cur_group_seq: int,
    rew: float,
    adv: float,
    reward_std: float,
    model_ver: int,
    fork_threshold_tokens: int,
    trl_types: tuple[bool, Any, Any, Any, Any, Any],
) -> list[Any]:
    trl_tree, np_mod, Rollout, RolloutSample, TurnRecord, chain_fn = trl_types
    turn_records = [
        TurnRecord(list(t.prompt_ids), list(t.output_ids), list(t.output_logprobs))
        for t in res.turns
        if t.prompt_ids and t.output_ids
    ]
    if not turn_records:
        return []
    rollout_id = f"{group_id_str}-{res.attempt_idx}-{uuid.uuid4().hex[:8]}"
    prompt_msg = [{"role": "user", "content": res.task_id}]
    comp_msg = [{"role": "assistant", "content": res.final_text}]
    sequences, _ = (
        chain_fn(
            Rollout(
                completion=comp_msg, completion_ids=[], turns=turn_records, rollout_id=rollout_id
            )
        )
        if trl_tree
        else chain_fn(turn_records, rollout_id, fork_threshold_tokens)
    )
    sample_metrics = {
        "reward": float(rew),
        "reward_std": float(reward_std) if math.isfinite(reward_std) else 0.0,
        "tools/call_frequency": float(res.n_tool_calls),
    }
    out: list[Any] = []
    for seq in sequences:
        if trl_tree:
            n_tok = len(seq.input_ids)
            out.append(
                RolloutSample(
                    prompt=prompt_msg,
                    completion=comp_msg,
                    input_ids=np_mod.asarray(seq.input_ids, dtype=np_mod.int64),
                    completion_mask=np_mod.asarray(seq.completion_mask, dtype=np_mod.int64),
                    old_log_probs=np_mod.asarray(seq.old_log_probs, dtype=np_mod.float32),
                    sampling_mask=list(
                        getattr(seq, "sampling_mask", None) or [[] for _ in range(n_tok)]
                    ),
                    sampler_ids=np_mod.empty((n_tok, 0), dtype=np_mod.int64),
                    sampler_log_probs=np_mod.empty((n_tok, 0), dtype=np_mod.float32),
                    advantage=float(adv),
                    model_version=model_ver,
                    group_id=cur_group_seq,
                    metrics=dict(sample_metrics),
                    enqueued_at=time.time(),
                )
            )
        else:
            out.append(
                RolloutSample(
                    prompt=prompt_msg,
                    completion=comp_msg,
                    input_ids=list(seq.input_ids),
                    completion_mask=list(seq.completion_mask),
                    old_log_probs=list(seq.old_log_probs),
                    advantage=float(adv),
                    model_version=model_ver,
                    group_id=cur_group_seq,
                    metrics=sample_metrics,
                    enqueued_at=time.time(),
                )
            )
    return out
