"""Trajectory stitching, AdvRangeGate, versioning, and episode/group execution for async GRPO."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from actuator.adapters.trl._async_grpo_orchestrator_state import (
    _TOKEN_ROLE_ACTION,
    _TOKEN_ROLE_COMPACTION,
    _TOKEN_ROLE_NON_TRAINABLE as _TOKEN_ROLE_NON_TRAINABLE,
    AdvRangeGate,
    AsyncOrchestratorConfig,
    OrchestratorMetrics,
    PolicyVersionTracker,
    _resolve_token_roles,
    _stitch_trajectory_with_roles,
    assign_segment_token_weights,
    compute_group_advantages,
    min_fresh_version,
)
from actuator.adapters.trl._grpo_shared import (
    RolloutBatch,
    Trajectory,
    TurnSegment,
    _episode_buckets,
    _normalize_messages,
    _tokenize_observation,
    _tokenize_prompt,
    build_reward_kwargs,
)
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.probes.envs.tool_call import parse_tool_calls

logger = logging.getLogger(__name__)

__all__ = [
    "AdvRangeGate",
    "AsyncOrchestratorConfig",
    "OrchestratorMetrics",
    "PolicyVersionTracker",
    "_collect_batch_impl",
    "_resolve_token_roles",
    "_run_agent_episode_impl",
    "_run_group_impl",
    "_run_single_episode_impl",
    "_score_group_with_rewards_impl",
    "_stitch_trajectory_with_roles",
    "assign_segment_token_weights",
    "compute_group_advantages",
    "min_fresh_version",
]


# ---------------------------------------------------------------------------
# Episode, Tool, Reward & Batch Orchestration Helpers
# ---------------------------------------------------------------------------


def _build_segment_trajectory(
    seg_list: Sequence[TurnSegment],
    seg_prompt_ids: Sequence[int],
    seg_messages: Sequence[dict[str, Any]],
    *,
    prompt_id: str,
    episode_id: str,
    row: Mapping[str, Any],
    seg_meta: tuple[str, int, int, int, int, str],
) -> Trajectory:
    seg_text, seg_turns, seg_idx, start_version, end_ver, seg_finish = seg_meta
    trimmed = list(seg_list)
    while trimmed and trimmed[-1].role in ("tool", "env") and not any(trimmed[-1].loss_mask):
        trimmed.pop()
    comp_ids, comp_lps, comp_mask, tok_roles = _stitch_trajectory_with_roles(trimmed)
    has_act = any(r == _TOKEN_ROLE_ACTION for r in tok_roles)
    has_cmp = any(r == _TOKEN_ROLE_COMPACTION for r in tok_roles)
    seg_role: Literal["action", "compaction", "mixed"] = (
        "compaction"
        if (has_cmp and not has_act)
        else ("action" if (has_act and not has_cmp) else "mixed")
    )
    return Trajectory(
        prompt_id=prompt_id,
        policy_version=start_version,
        end_policy_version=end_ver,
        prompt_token_ids=list(seg_prompt_ids),
        completion_token_ids=comp_ids,
        completion_logprobs=comp_lps,
        loss_mask=comp_mask,
        completion_text=seg_text,
        messages=list(seg_messages),
        reward=math.nan,
        num_turns=seg_turns,
        error=None,
        metadata=dict(row),
        episode_id=episode_id,
        segment_index=seg_idx,
        num_segments=1,
        segment_role=seg_role,
        token_roles=tok_roles,
        finish_reason=seg_finish,
    )


async def _run_tool_calls(tools: Mapping[str, Callable[..., Any]], calls: Sequence[Any]) -> str:
    obs_parts: list[str] = []
    for call in calls:
        fn = tools.get(call.name)
        if fn is None:
            obs_parts.append(
                f'<tool_response name="{call.name}">Error: unknown tool</tool_response>'
            )
            continue
        try:
            result = await asyncio.to_thread(fn, **call.arguments)
            obs_parts.append(f'<tool_response name="{call.name}">{result}</tool_response>')
        except Exception as exc:
            obs_parts.append(f'<tool_response name="{call.name}">Error: {exc}</tool_response>')
    return "\n".join(obs_parts)


def _append_observation_turn(
    orch: Any,
    segments: list[TurnSegment],
    running_ids: list[int],
    messages: list[dict[str, Any]],
    *,
    obs_text: str,
    obs_role: str,
    msg_role: str,
    prev_token_ids: Sequence[int],
) -> None:
    obs_ids = _tokenize_observation(
        orch.tokenizer,
        obs_text,
        role=obs_role,
        prev_token_ids=prev_token_ids,
        messages_before=messages,
        enable_thinking=orch.config.enable_thinking,
    )
    segments.append(
        TurnSegment(
            token_ids=obs_ids,
            logprobs=[0.0] * len(obs_ids),
            loss_mask=[0] * len(obs_ids),
            role="tool",
        )
    )
    running_ids.extend(obs_ids)
    messages.append({"role": msg_role, "content": obs_text})


async def _run_single_episode_impl(
    orch: Any, row: Mapping[str, Any], prompt_id: str, sem: asyncio.Semaphore
) -> list[Trajectory]:
    async with sem:
        if not orch._sync_pause_event.is_set():
            await orch._wait_sync_clear()
        episode_id = uuid.uuid4().hex[:12]
        start_version = orch.version_tracker.version
        tools_schema = orch.environment.tools_schema if orch.environment is not None else None
        cur_prompt_ids: list[int] = []
        running_ids: list[int] = []
        messages: list[dict[str, Any]] = []
        segments: list[TurnSegment] = []
        flushed: list[Trajectory] = []
        compaction_events: list[Any] = []
        last_text = ""
        last_finish = ""
        seg_turns = 0
        env_state: Any = None
        env_reward: float | None = None
        error_msg: str | None = None

        try:
            if orch.environment is not None:
                env_state = await asyncio.to_thread(orch.environment.reset, row)
            raw_prompt = (
                env_state["initial_messages"]
                if (isinstance(env_state, Mapping) and env_state.get("initial_messages"))
                else row.get("prompt", "")
            )
            cur_prompt_ids = _tokenize_prompt(
                orch.tokenizer,
                raw_prompt,
                tools_schema=tools_schema,
                enable_thinking=orch.config.enable_thinking,
            )
            running_ids = list(cur_prompt_ids)
            messages = _normalize_messages(raw_prompt)
            max_turns = max(
                1,
                min(orch.config.max_turns, orch.environment.max_turns)
                if orch.environment is not None
                else (orch.config.max_turns if orch.tools else 1),
            )
            max_segments = max(1, int(orch.config.max_segments_per_episode))

            for _ in range(max_turns):
                if orch.version_tracker.is_stale(start_version, orch.config.max_off_policy_steps):
                    error_msg = "stale_cancelled"
                    break
                remaining = (
                    (orch.config.max_segment_tokens - len(running_ids))
                    if orch.config.max_segment_tokens is not None
                    else (
                        orch.config.max_completion_length - sum(len(s.token_ids) for s in segments)
                    )
                )
                if orch.config.max_turn_tokens is not None:
                    remaining = min(remaining, orch.config.max_turn_tokens)
                if remaining <= 0:
                    last_finish = last_finish or "length"
                    break
                outputs = await orch._generate_guarded(
                    running_ids,
                    n=1,
                    max_tokens=remaining,
                    temperature=orch.config.temperature,
                    top_p=orch.config.top_p,
                    top_k=orch.config.top_k,
                    min_p=orch.config.min_p,
                    repetition_penalty=orch.config.repetition_penalty,
                    stop=orch.config.stop_strings,
                )
                if not outputs:
                    error_msg = "empty_generation"
                    break
                gen = outputs[0]
                seg_turns += 1
                last_text = gen.text
                last_finish = str(gen.finish_reason or "")
                asst_tokens = list(gen.token_ids)
                segments.append(
                    TurnSegment(
                        token_ids=asst_tokens,
                        logprobs=list(gen.logprobs),
                        loss_mask=[1] * len(asst_tokens),
                        role="assistant",
                    )
                )
                running_ids.extend(asst_tokens)
                messages.append({"role": "assistant", "content": last_text})

                if orch.environment is not None:
                    step_res = await asyncio.to_thread(
                        orch.environment.step, env_state, last_text, gen.tool_calls or None
                    )
                    step_info = step_res.info if isinstance(step_res.info, Mapping) else {}
                    if step_info.get("turn_role") == "compaction" and segments:
                        segments[-1].role = "compaction"
                    if "compaction_event" in step_info:
                        compaction_events.append(step_info["compaction_event"])
                    if step_res.done:
                        env_reward = float(step_res.reward)
                        break
                    ctx_reset = step_info.get("context_reset")
                    if ctx_reset:
                        if segments:
                            flushed.append(
                                _build_segment_trajectory(
                                    segments,
                                    cur_prompt_ids,
                                    messages,
                                    prompt_id=prompt_id,
                                    episode_id=episode_id,
                                    row=row,
                                    seg_meta=(
                                        last_text,
                                        seg_turns,
                                        len(flushed),
                                        start_version,
                                        orch.version_tracker.version,
                                        last_finish,
                                    ),
                                )
                            )
                            segments = []
                            seg_turns = 0
                            last_finish = ""
                        if len(flushed) >= max_segments:
                            break
                        cur_prompt_ids = _tokenize_prompt(
                            orch.tokenizer,
                            ctx_reset,
                            tools_schema=tools_schema,
                            enable_thinking=orch.config.enable_thinking,
                        )
                        running_ids = list(cur_prompt_ids)
                        messages = _normalize_messages(ctx_reset)
                        continue
                    obs_role = str(step_info.get("observation_role") or "tool")
                    _append_observation_turn(
                        orch,
                        segments,
                        running_ids,
                        messages,
                        obs_text=step_res.observation,
                        obs_role=obs_role,
                        msg_role=obs_role,
                        prev_token_ids=asst_tokens,
                    )
                elif orch.tools:
                    calls = gen.tool_calls or parse_tool_calls(last_text)
                    if not calls:
                        break
                    obs_text = await _run_tool_calls(orch.tools, calls)
                    _append_observation_turn(
                        orch,
                        segments,
                        running_ids,
                        messages,
                        obs_text=obs_text,
                        obs_role="user",
                        msg_role="tool",
                        prev_token_ids=asst_tokens,
                    )
                else:
                    break

            if env_reward is None and orch.environment is not None and error_msg is None:
                env_reward = float(
                    await asyncio.to_thread(orch.environment.score, env_state, last_text, row)
                )
        except ActuatorRefusal:
            raise
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            with orch.metrics._lock:
                orch.metrics.rollouts_failed += 1
                orch.metrics.failure_causes[type(exc).__name__] += 1
            logger.warning("Async rollout failed (%s): %s", prompt_id, error_msg)
        finally:
            if orch.environment is not None and env_state is not None:
                try:
                    await asyncio.to_thread(orch.environment.close_episode, env_state)
                except Exception as exc:
                    logger.debug("close_episode failed (%s): %s", prompt_id, exc)

        end_ver = orch.version_tracker.version
        if segments or not flushed:
            flushed.append(
                _build_segment_trajectory(
                    segments,
                    cur_prompt_ids,
                    messages,
                    prompt_id=prompt_id,
                    episode_id=episode_id,
                    row=row,
                    seg_meta=(
                        last_text,
                        seg_turns,
                        len(flushed),
                        start_version,
                        end_ver,
                        last_finish,
                    ),
                )
            )
        final_reward = env_reward if env_reward is not None else math.nan
        for seg_traj in flushed:
            seg_traj.num_segments = len(flushed)
            seg_traj.end_policy_version = end_ver
            seg_traj.reward = final_reward
            seg_traj.error = error_msg
            if compaction_events:
                seg_traj.metadata["compaction_events"] = list(compaction_events)
        return flushed


async def _run_agent_episode_impl(
    orch: Any, row: Mapping[str, Any], prompt_id: str, sem: asyncio.Semaphore
) -> list[Trajectory]:
    proxy = orch.agent_proxy
    env = orch.environment
    if proxy is None or env is None:
        raise ActuatorDefect("an external-agent episode ran without its environment or proxy")
    async with sem:
        if not orch._sync_pause_event.is_set():
            await orch._wait_sync_clear()
        episode_id = f"{prompt_id}-{uuid.uuid4().hex[:8]}"
        start_version = orch.version_tracker.version
        proxy.open_session(
            episode_id,
            metadata={"task": row.get("task_id"), "group_id": prompt_id, "job": orch.run_id},
        )
        reward = math.nan
        info = {}
        error_msg = None
        try:
            run_episode_fn = getattr(env, "run_episode")
            reward, info = await asyncio.to_thread(
                run_episode_fn,
                row,
                episode_id=episode_id,
                base_url=proxy.session_url(episode_id),
                api_key=proxy.access_key,
                model=proxy.model,
            )
        except ActuatorRefusal:
            raise
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            captured = proxy.close_session(episode_id, reward=reward, metadata=info)
        if error_msg is None and info.get("unscored"):
            error_msg = str(info["unscored"])
        rows = captured.training_rows() if captured is not None else []
        if not rows and error_msg is None:
            error_msg = "the agent made no model call through the proxy"
        with orch.metrics._lock:
            if captured is not None:
                orch.metrics.agent_model_calls += len(captured.turns)
                orch.metrics.prefix_breaks += captured.prefix_breaks
            if error_msg is not None:
                orch.metrics.rollouts_failed += 1
                orch.metrics.failure_causes[str(info.get("cause") or "AgentEpisode")] += 1
        if error_msg is not None:
            logger.warning("Agent episode %s left unscored: %s", episode_id, error_msg)
        if not rows:
            rows = [
                {
                    "prompt_ids": [],
                    "completion_ids": [],
                    "completion_mask": [],
                    "completion_logprobs": [],
                    "policy_version": start_version,
                }
            ]
        meta = {**dict(row), "diff_bytes": info.get("diff_bytes")}
        return [
            Trajectory(
                prompt_id=prompt_id,
                policy_version=int(seg["policy_version"]),
                end_policy_version=int(seg.get("end_policy_version", seg["policy_version"])),
                prompt_token_ids=list(seg["prompt_ids"]),
                completion_token_ids=list(seg["completion_ids"]),
                completion_logprobs=list(seg["completion_logprobs"]),
                loss_mask=list(seg["completion_mask"]),
                completion_text=str(seg.get("text") or ""),
                reward=reward if error_msg is None else math.nan,
                num_turns=len(seg.get("calls") or ()),
                error=error_msg,
                metadata=meta,
                episode_id=episode_id,
                segment_index=pos,
                num_segments=len(rows),
                segment_role="action",
                finish_reason=str(seg.get("finish_reason") or info.get("finish_reason") or ""),
            )
            for pos, seg in enumerate(rows)
        ]


async def _score_group_with_rewards_impl(
    orch: Any, row: Mapping[str, Any], group: list[Trajectory]
) -> None:
    if not orch.reward_funcs and orch.env_reward_transform is None:
        return
    valid_eps: list[tuple[list[int], int]] = [
        (indices, max(indices, key=lambda i: group[i].segment_index))
        for _, indices in _episode_buckets(group)
        if not any(group[i].error is not None for i in indices)
    ]
    if not valid_eps:
        return
    prompts = [row.get("prompt", "") for _ in valid_eps]
    is_chat = isinstance(row.get("prompt"), list)
    completions = [
        [{"role": "assistant", "content": group[rep].completion_text}]
        if is_chat
        else group[rep].completion_text
        for _, rep in valid_eps
    ]
    if orch.environment is not None and orch.env_reward_transform is not None:
        scored_pos = [
            pos for pos, (_, rep) in enumerate(valid_eps) if math.isfinite(group[rep].reward)
        ]
        if scored_pos:
            transformed = orch.env_reward_transform.score_group(
                [completions[p] for p in scored_pos],
                [float(group[valid_eps[p][1]].reward) for p in scored_pos],
            )
            for pos, gval in zip(scored_pos, transformed, strict=True):
                for idx in valid_eps[pos][0]:
                    group[idx].reward = float(gval)
    if not orch.reward_funcs:
        return

    comp_ids = [group[rep].completion_token_ids for _, rep in valid_eps]
    rt_finish = [str(group[rep].finish_reason or "") for _, rep in valid_eps]
    rt_gids = [group[rep].prompt_id for _, rep in valid_eps]
    extra_cols = {k: [row[k] for _ in valid_eps] for k in row}
    rt_ctx: dict[str, Any] = {
        "group_ids": rt_gids,
        "group_id": rt_gids,
        "finish_reasons": rt_finish,
        "finish_reason": rt_finish,
        "truncated": [r.strip().lower() == "length" for r in rt_finish],
    }
    judge = getattr(orch, "answer_judge", None)
    if judge is not None:
        rt_ctx["answer_judge"] = judge
    ts = getattr(orch, "trainer_state", None)
    if ts is not None:
        rt_ctx["trainer_state"] = ts

    totals = [0.0] * len(valid_eps)
    any_valid = [False] * len(valid_eps)
    for fn, weight in zip(orch.reward_funcs, orch.reward_weights, strict=False):
        call_kwargs = build_reward_kwargs(fn, extra_cols, rt_ctx)
        is_async = inspect.iscoroutinefunction(fn) or (
            not inspect.isfunction(fn)
            and inspect.iscoroutinefunction(getattr(fn, "__call__", None))
        )
        scores = (
            await fn(
                prompts=prompts, completions=completions, completion_ids=comp_ids, **call_kwargs
            )
            if is_async
            else await asyncio.to_thread(
                fn, prompts=prompts, completions=completions, completion_ids=comp_ids, **call_kwargs
            )
        )
        if inspect.isawaitable(scores):
            scores = await scores
        for pos, raw_val in enumerate(scores):
            if raw_val is None:
                continue
            fval = float(raw_val)
            if math.isnan(fval):
                continue
            totals[pos] += weight * fval
            any_valid[pos] = True

    for pos, (indices, _) in enumerate(valid_eps):
        if any_valid[pos]:
            for idx in indices:
                if orch.environment is None:
                    group[idx].reward = totals[pos]
                elif math.isfinite(group[idx].reward):
                    group[idx].reward += totals[pos]


async def _run_custom_rollout_group(
    orch: Any, row: Mapping[str, Any], prompt_id: str
) -> list[Trajectory]:
    start_ver = orch.version_tracker.version
    result = await asyncio.to_thread(
        orch.rollout_func, [row.get("prompt", "")] * orch.config.group_size, orch
    )
    end_ver = orch.version_tracker.version
    p_list = result["prompt_ids"]
    c_list = result["completion_ids"]
    lps_list = result.get("logprobs")
    masks_list = result.get("loss_mask")
    reasons = result.get("finish_reasons") or result.get("finish_reason")
    group: list[Trajectory] = []
    for idx in range(len(c_list)):
        c_ids = [int(t) for t in c_list[idx]]
        r_finish = (
            str(reasons[idx] or "")
            if (
                isinstance(reasons, Sequence)
                and not isinstance(reasons, (str, bytes))
                and idx < len(reasons)
            )
            else ""
        )
        group.append(
            Trajectory(
                prompt_id=prompt_id,
                policy_version=start_ver,
                end_policy_version=end_ver,
                prompt_token_ids=[int(t) for t in p_list[idx]],
                completion_token_ids=c_ids,
                completion_logprobs=[float(x) for x in lps_list[idx]]
                if lps_list is not None
                else [0.0] * len(c_ids),
                loss_mask=[1 if m else 0 for m in masks_list[idx]]
                if masks_list is not None
                else [1] * len(c_ids),
                completion_text=orch.tokenizer.decode(c_ids, skip_special_tokens=True)
                if hasattr(orch.tokenizer, "decode")
                else "",
                metadata=dict(row),
                finish_reason=r_finish,
            )
        )
    await orch._score_group_with_rewards(row, group)
    compute_group_advantages(group, scale_rewards=orch.config.scale_rewards)
    return group


async def _run_single_turn_group(
    orch: Any, row: Mapping[str, Any], prompt_id: str, sem: asyncio.Semaphore
) -> list[Trajectory]:
    async with sem:
        if not orch._sync_pause_event.is_set():
            await orch._wait_sync_clear()
        start_ver = orch.version_tracker.version
        prompt_ids = _tokenize_prompt(
            orch.tokenizer, row.get("prompt", ""), enable_thinking=orch.config.enable_thinking
        )
        try:
            outputs = await orch._generate_guarded(
                prompt_ids,
                n=orch.config.group_size,
                max_tokens=orch.config.max_completion_length,
                temperature=orch.config.temperature,
                top_p=orch.config.top_p,
                top_k=orch.config.top_k,
                min_p=orch.config.min_p,
                repetition_penalty=orch.config.repetition_penalty,
                stop=orch.config.stop_strings,
            )
        except Exception as exc:
            with orch.metrics._lock:
                orch.metrics.rollouts_failed += orch.config.group_size
                orch.metrics.failure_causes[type(exc).__name__] += orch.config.group_size
            return [
                Trajectory(
                    prompt_id=prompt_id,
                    policy_version=start_ver,
                    end_policy_version=orch.version_tracker.version,
                    prompt_token_ids=prompt_ids,
                    completion_token_ids=[],
                    completion_logprobs=[],
                    loss_mask=[],
                    completion_text="",
                    error=f"{type(exc).__name__}: {exc}",
                    metadata=dict(row),
                )
                for _ in range(orch.config.group_size)
            ]
        end_ver = orch.version_tracker.version
        group: list[Trajectory] = []
        for gen in outputs:
            c_ids = list(gen.token_ids)
            traj = Trajectory(
                prompt_id=prompt_id,
                policy_version=start_ver,
                end_policy_version=end_ver,
                prompt_token_ids=prompt_ids,
                completion_token_ids=c_ids,
                completion_logprobs=list(gen.logprobs),
                loss_mask=[1] * len(c_ids),
                completion_text=gen.text,
                metadata=dict(row),
                finish_reason=str(gen.finish_reason or ""),
            )
            if orch.environment is not None:
                state = None
                try:
                    state = await asyncio.to_thread(orch.environment.reset, row)
                    traj.reward = float(
                        await asyncio.to_thread(orch.environment.score, state, gen.text, row)
                    )
                except ActuatorRefusal:
                    raise
                except Exception as exc:
                    traj.error = f"{type(exc).__name__}: {exc}"
                    traj.reward = math.nan
                finally:
                    if state is not None:
                        try:
                            await asyncio.to_thread(orch.environment.close_episode, state)
                        except Exception as exc:
                            logger.debug("close_episode failed (%s): %s", prompt_id, exc)
            group.append(traj)
        return group


async def _run_group_impl(
    orch: Any, row: Mapping[str, Any], sem: asyncio.Semaphore
) -> list[Trajectory]:
    prompt_id = f"{row.get('task_id', 'prompt')}_{uuid.uuid4().hex[:8]}"
    with orch.metrics._lock:
        orch.metrics.groups_dispatched += 1
    if orch.rollout_func is not None:
        return await _run_custom_rollout_group(orch, row, prompt_id)
    if getattr(orch.environment, "runs_agent", False):
        episodes = await asyncio.gather(
            *(orch._run_agent_episode(row, prompt_id, sem) for _ in range(orch.config.group_size))
        )
        group = [seg for ep in episodes for seg in ep]
        if orch.env_reward_transform is not None or orch.reward_funcs:
            await orch._score_group_with_rewards(row, group)
        compute_group_advantages(group, scale_rewards=orch.config.scale_rewards)
        with orch.metrics._lock:
            orch.metrics.rollouts_completed += len(episodes)
        return group

    is_multi = bool((orch.environment is not None and orch.environment.multi_turn) or orch.tools)
    if not is_multi:
        group = await _run_single_turn_group(orch, row, prompt_id, sem)
        ep_count = len(group)
    else:
        row_g = {**dict(row)}
        row_g.setdefault("prompt_id", prompt_id)
        ep_lists = list(
            await asyncio.gather(
                *(
                    orch._run_single_episode(row_g, prompt_id, sem)
                    for _ in range(orch.config.group_size)
                )
            )
        )
        group = [seg for ep in ep_lists for seg in ep]
        ep_count = len(ep_lists)

    await orch._score_group_with_rewards(row, group)
    compute_group_advantages(group, scale_rewards=orch.config.scale_rewards)
    with orch.metrics._lock:
        orch.metrics.rollouts_completed += ep_count
    return group


async def _collect_batch_impl(orch: Any) -> RolloutBatch:
    sem = asyncio.Semaphore(max(1, orch.config.max_concurrent_rollouts))
    target = max(1, orch.config.groups_per_batch)
    max_att = max(target, target * max(1, orch.config.max_oversample_factor))
    admitted: list[list[Trajectory]] = []
    fallback: list[list[Trajectory]] = []
    attempts = rejected_zv = dropped_stale = 0

    while len(admitted) < target and attempts < max_att and not orch._stop_event.is_set():
        burst = min(
            target - len(admitted),
            max_att - attempts,
            max(1, orch.config.max_concurrent_rollouts // max(1, orch.config.group_size)),
        )
        rows = [orch._next_prompt_row() for _ in range(burst)]
        attempts += burst
        for group in await asyncio.gather(*(orch._run_group(row, sem) for row in rows)):
            min_ver = min((t.policy_version for t in group), default=orch.version_tracker.version)
            if orch.version_tracker.is_stale(min_ver, orch.config.max_off_policy_steps):
                dropped_stale += 1
                with orch.metrics._lock:
                    orch.metrics.groups_dropped_stale += 1
                continue
            if orch.adv_gate.admit(group):
                admitted.append(group)
                with orch.metrics._lock:
                    orch.metrics.groups_admitted += 1
            else:
                rejected_zv += 1
                with orch.metrics._lock:
                    orch.metrics.groups_rejected_zero_var += 1
                if any(t.ok for t in group):
                    fallback.append(group)

    if len(admitted) < target and fallback:
        shortfall = target - len(admitted)
        logger.warning(
            (
                "AdvRangeGate rejected %d/%d groups (zero reward variance); falling back to "
                "%d valid group(s)."
            ),
            rejected_zv,
            attempts,
            min(shortfall, len(fallback)),
        )
        admitted.extend(fallback[:shortfall])

    trajs = [t for grp in admitted[:target] for t in grp]
    if orch.config.segment_credit_mode != "uniform" and any(t.episode_id for t in trajs):
        assign_segment_token_weights(
            trajs,
            mode=orch.config.segment_credit_mode,
            compaction_weight=orch.config.compaction_token_weight,
            foldact_alpha=orch.config.foldact_compaction_alpha,
        )
    cur_ver = orch.version_tracker.version
    stale_vals = [t.staleness(cur_ver) for t in trajs]
    with orch.metrics._lock:
        orch.metrics.batches_emitted += 1
    return RolloutBatch(
        trajectories=trajs,
        policy_version=cur_ver,
        mean_staleness=(sum(stale_vals) / len(stale_vals)) if stale_vals else 0.0,
        max_staleness=max(stale_vals) if stale_vals else 0,
        oversample_groups=attempts,
        rejected_zero_var=rejected_zv,
        dropped_stale=dropped_stale,
    )
