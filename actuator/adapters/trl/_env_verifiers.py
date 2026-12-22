"""Prime Intellect ``verifiers`` (``vf:``) environment loader and unified RolloutEnvironment adapter."""

from __future__ import annotations

import importlib
import inspect
import logging
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.adapters.trl._env_verifiers_loader import (
    UNSCORED_SHARE,
    VERIFIERS,
    _VERIFIERS_ROOT,
    _MinimalVerifiersReward as _MinimalVerifiersReward,
    _MinimalVerifiersTrace,
    _arrow_safe_value as _arrow_safe_value,
    _bind_rubric_kwargs as _bind_rubric_kwargs,
    _build_vf_v1_runtime_config,
    _extract_vf_tasks,
    _extract_vf_v1_runtime_config,
    _import_verifiers_target,
    _instantiate_vf_class as _instantiate_vf_class,
    _looks_like_vf_class as _looks_like_vf_class,
    _looks_like_vf_env as _looks_like_vf_env,
    _messages_with_answer,
    _module_exists,
    _normalize_vf_module_name,
    _resolve_vf_config_cls as _resolve_vf_config_cls,
    _run_maybe_async,
    _score_with_vf_rubric,
    _task_needs_vf_runtime,
    _trace_dropped_reason,
    _try_load_v1_verifiers as _try_load_v1_verifiers,
    _v1_task_to_env_task as _v1_task_to_env_task,
    _validate_cfg as _validate_cfg,
)
from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    completion_text,
)

logger = logging.getLogger(__name__)


class VerifiersEnvironmentAdapter(RolloutEnvironment):
    """Native adapter bridging Prime Intellect ``verifiers`` environments into Actuator."""

    def __init__(
        self,
        vf_env: Any,
        *,
        name: str = "verifiers",
        max_tasks: int | None = None,
        max_turns: int | None = None,
        runtime_config: Any = None,
    ) -> None:
        self.vf_env = vf_env
        self.name = name
        self.description = (
            getattr(vf_env, "description", None)
            or f"Prime Intellect verifiers environment ({name})"
        )
        self._max_tasks = max_tasks
        self._runtime_config = (
            runtime_config if runtime_config is not None else _extract_vf_v1_runtime_config(vf_env)
        )
        self.multi_turn = bool(
            callable(getattr(vf_env, "env_response", None)) or getattr(vf_env, "tools", None)
        )
        env_mt = getattr(vf_env, "max_turns", None)
        self.max_turns = (
            max_turns
            if max_turns is not None
            else (
                env_mt
                if (isinstance(env_mt, int) and env_mt > 0)
                else (6 if self.multi_turn else 1)
            )
        )
        self.tools_schema = list(getattr(vf_env, "oai_tools", None) or [])
        self._cached_tasks: list[EnvironmentTask] | None = None
        self._vf_tasks_by_id: dict[str, Any] = {}
        self.task_answers = 0
        self.task_causes = Counter()

    def tasks(self) -> list[EnvironmentTask]:
        if self._cached_tasks is None:
            self._cached_tasks, self._vf_tasks_by_id = _extract_vf_tasks(
                self.vf_env, max_tasks=self._max_tasks
            )
        return list(self._cached_tasks)

    def _lookup_vf_task(self, task: EnvironmentTask | Mapping[str, Any] | None) -> Any:
        if task is None:
            return None
        tid = (
            task.task_id
            if isinstance(task, EnvironmentTask)
            else (task.get("task_id") or task.get("id") if isinstance(task, Mapping) else None)
        )
        if not tid:
            return None
        if self._cached_tasks is None:
            self.tasks()
        return self._vf_tasks_by_id.get(str(tid))

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        messages = (
            task.to_messages()
            if isinstance(task, EnvironmentTask)
            else (
                list(task["prompt"])
                if isinstance(task.get("prompt"), list)
                else [{"role": "user", "content": str(task.get("prompt", ""))}]
            )
        )
        state: dict[str, Any] = {
            "task": task,
            "messages": messages,
            "turns": 0,
            "vf_state": {},
            "failure": None,
            "dropped": None,
        }
        vf_task = self._lookup_vf_task(task)
        if vf_task is not None:
            setup_fn = getattr(vf_task, "setup", None)
            if callable(setup_fn):
                try:
                    req = [
                        p
                        for p in inspect.signature(setup_fn).parameters.values()
                        if p.default is inspect.Parameter.empty
                        and p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            inspect.Parameter.KEYWORD_ONLY,
                        )
                    ]
                    if not req:
                        _run_maybe_async(setup_fn())
                except Exception as exc:
                    self._record_failure(state, exc, stage="setup")
        return state

    def _record_failure(self, state: dict[str, Any], exc: Exception, *, stage: str) -> None:
        state["failure"] = exc
        cause = type(exc).__name__
        self.task_causes[cause] += 1
        logger.warning(
            "verifiers environment %s failed during %s (%s: %s); rollout marked unscorable (NaN).",
            self.name,
            stage,
            cause,
            str(exc).splitlines()[0] if str(exc) else "",
        )

    def _record_dropped(self, state: Any, reason: str, *, stage: str) -> None:
        clean = str(reason).strip() or "dropped"
        if isinstance(state, dict):
            state["dropped"] = clean
        self.task_causes[f"Dropped:{clean}"] += 1
        logger.warning(
            (
                "verifiers environment %s dropped rollout during %s (%s); rollout marked "
                "unscorable (NaN)."
            ),
            self.name,
            stage,
            clean,
        )

    def _score_vf_v1_task(self, vf_task: Any, trace: Any) -> Any:
        if (
            self._runtime_config is not None
            and _task_needs_vf_runtime(vf_task)
            and _module_exists(f"{_VERIFIERS_ROOT}.v1.runtimes")
        ):
            provision = getattr(
                importlib.import_module(f"{_VERIFIERS_ROOT}.v1.runtimes"),
                "provision_runtime",
                None,
            )
            if callable(provision):

                async def _run_with_runtime() -> Any:
                    env_vars = (
                        vf_task.runtime_env()
                        if callable(getattr(vf_task, "runtime_env", None))
                        else {}
                    )
                    async with provision(self._runtime_config, env=env_vars) as runtime:
                        setup_fn = getattr(vf_task, "setup", None)
                        if callable(setup_fn):
                            res = setup_fn(trace, runtime)
                            if inspect.isawaitable(res):
                                await res
                        if _trace_dropped_reason(trace) is not None:
                            return None
                        params = inspect.signature(vf_task.score).parameters
                        takes_rt = "runtime" in params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                        )
                        sres = (
                            vf_task.score(trace, runtime=runtime)
                            if takes_rt
                            else vf_task.score(trace)
                        )
                        return await sres if inspect.isawaitable(sres) else sres

                return _run_maybe_async(_run_with_runtime())
        return _run_maybe_async(vf_task.score(trace))

    def step(
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        state["turns"] += 1
        state["messages"].append({"role": "assistant", "content": response})
        if state.get("failure") is not None:
            return StepResult(observation="", reward=math.nan, done=True)
        env_resp = getattr(self.vf_env, "env_response", None)
        if not self.multi_turn or not callable(env_resp) or state["turns"] >= self.max_turns:
            return StepResult(
                observation="", reward=self.score(state, response, state.get("task")), done=True
            )
        is_comp = getattr(self.vf_env, "is_completed", None)
        if callable(is_comp):
            try:
                if _run_maybe_async(is_comp(state["messages"], state["vf_state"])):
                    return StepResult(
                        observation="",
                        reward=self.score(state, response, state.get("task")),
                        done=True,
                    )
            except Exception as exc:
                self._record_failure(state, exc, stage="is_completed")
                return StepResult(observation="", reward=math.nan, done=True)
        try:
            reply = _run_maybe_async(env_resp(state["messages"], state["vf_state"]))
        except Exception as exc:
            self._record_failure(state, exc, stage="env_response")
            return StepResult(observation="", reward=math.nan, done=True)
        obs_payload = reply[0] if (isinstance(reply, tuple) and len(reply) == 2) else reply
        if isinstance(reply, tuple) and len(reply) == 2 and isinstance(reply[1], Mapping):
            state["vf_state"] = dict(reply[1])
        if isinstance(obs_payload, list):
            state["messages"].extend(dict(m) for m in obs_payload if isinstance(m, Mapping))
            obs_text = "\n".join(
                str(m.get("content", "")) for m in obs_payload if isinstance(m, Mapping)
            )
        elif isinstance(obs_payload, Mapping):
            state["messages"].append(dict(obs_payload))
            obs_text = str(obs_payload.get("content", ""))
        else:
            obs_text = "" if obs_payload is None else str(obs_payload)
            if obs_text:
                state["messages"].append({"role": "user", "content": obs_text})
        if not obs_text:
            return StepResult(
                observation="", reward=self.score(state, response, state.get("task")), done=True
            )
        return StepResult(observation=obs_text, reward=0.0, done=False)

    def _score_v1(
        self,
        vf_task: Any,
        state: Any,
        text: str,
        messages: Sequence[Mapping[str, Any]],
        target: Any,
    ) -> float:
        trace = _MinimalVerifiersTrace(
            completion=text, messages=messages, task_data=getattr(vf_task, "data", target)
        )
        result = self._score_vf_v1_task(vf_task, trace)
        reason = _trace_dropped_reason(trace) or _trace_dropped_reason(result)
        if reason is not None:
            self._record_dropped(state, reason, stage="score")
            return math.nan
        if getattr(trace, "has_error", False):
            self.task_causes["TraceError"] += 1
            logger.warning(
                "verifiers environment %s reported trace error during score; marked NaN.", self.name
            )
            return math.nan
        if isinstance(result, (int, float)):
            return float(result)
        if isinstance(result, Mapping) and "reward" in result:
            return float(result["reward"])
        if trace.reward is not None:
            return float(trace.reward)
        self.task_causes["NoReward"] += 1
        return math.nan

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        if isinstance(state, Mapping):
            if state.get("failure") is not None or state.get("dropped") is not None:
                return math.nan
            for key in ("vf_trace", "vf_episode"):
                reason = _trace_dropped_reason(state.get(key))
                if reason is not None:
                    self._record_dropped(state, reason, stage="rollout")
                    return math.nan
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        text = completion_text(completion)
        prompt = (
            target.to_messages()
            if isinstance(target, EnvironmentTask)
            else (target.get("prompt", "") if isinstance(target, Mapping) else "")
        )
        answer = (
            target.answer
            if isinstance(target, EnvironmentTask)
            else (target.get("answer") if isinstance(target, Mapping) else None)
        )
        vf_task = self._lookup_vf_task(target)
        messages = _messages_with_answer(
            state.get("messages", []) if isinstance(state, Mapping) else [], completion, text
        )
        try:
            if vf_task is not None and callable(getattr(vf_task, "score", None)):
                return self._score_v1(vf_task, state, text, messages, target)
            rubric = getattr(self.vf_env, "rubric", None)
            if rubric is not None:
                return _score_with_vf_rubric(
                    rubric,
                    prompt=prompt,
                    completion=completion if isinstance(completion, list) else text,
                    answer=answer,
                    state=state if isinstance(state, Mapping) else {},
                    task=target,
                    on_dropped=lambda r: self._record_dropped(state, r, stage="score"),
                )
            direct_score = getattr(self.vf_env, "score", None)
            if callable(direct_score):
                res = _run_maybe_async(direct_score(prompt=prompt, completion=text, answer=answer))
                reason = _trace_dropped_reason(res)
                if reason is not None:
                    self._record_dropped(state, reason, stage="score")
                    return math.nan
                return float(res)
        except Exception as exc:
            if isinstance(state, dict):
                self._record_failure(state, exc, stage="score")
            else:
                self.task_causes[type(exc).__name__] += 1
            return math.nan
        self.task_causes["NoScorer"] += 1
        return math.nan

    def reward_func(self) -> Callable[..., list[float]]:
        adapter = self

        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **columns: Any
        ) -> list[float]:
            first_batch = adapter.task_answers == 0
            before = Counter(adapter.task_causes)
            values = []
            for idx, comp in enumerate(completions):
                row: dict[str, Any] = {
                    **(
                        {"prompt": prompts[idx]}
                        if prompts is not None and idx < len(prompts)
                        else {}
                    ),
                    **{
                        k: vals[idx]
                        for k, vals in columns.items()
                        if isinstance(vals, Sequence)
                        and not isinstance(vals, (str, bytes))
                        and idx < len(vals)
                    },
                }
                values.append(float(adapter.score(adapter.reset(row), comp, row)))
            failed = sum(1 for v in values if math.isnan(v))
            adapter.task_answers += len(values)
            setattr(reward, "task_answers", adapter.task_answers)
            log_metric = columns.get("log_metric")
            if callable(log_metric) and values:
                log_metric(UNSCORED_SHARE, failed / len(values))
            if first_batch and values and failed == len(values):
                summary = ", ".join(
                    f"{k} {c}" for k, c in sorted((adapter.task_causes - before).items())
                )
                raise ActuatorRefusal(
                    (
                        "No answer of training's first step could be scored by verifiers "
                        f"environment {adapter.name!r}; all {len(values)} failed ({summary}). "
                        "Check environment config and logs."
                    )
                )
            return values

        reward.__name__ = f"vf_{_normalize_vf_module_name(self.name)}"
        setattr(reward, "task_answers", 0)
        setattr(reward, "task_causes", adapter.task_causes)
        return reward


def load_verifiers_environment(spec: str, **kwargs: Any) -> VerifiersEnvironmentAdapter:
    """Load a ``vf:<name>`` Prime Intellect ``verifiers`` environment into a unified adapter."""
    target = spec.removeprefix(VERIFIERS).strip() if spec.startswith(VERIFIERS) else spec.strip()
    max_tasks = kwargs.pop("max_tasks", None)
    max_turns = kwargs.pop("max_turns", None)
    runtime_cfg = kwargs.get("runtime_config")
    resolved_rt = (
        runtime_cfg
        if runtime_cfg is not None
        else _build_vf_v1_runtime_config(kwargs.get("runtime"))
    )
    return VerifiersEnvironmentAdapter(
        _import_verifiers_target(target, **kwargs),
        name=target,
        max_tasks=max_tasks,
        max_turns=max_turns,
        runtime_config=resolved_rt,
    )
