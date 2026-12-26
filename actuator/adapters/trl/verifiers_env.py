"""Prime Intellect ``verifiers`` (>=0.5.0) taskset environments (``vf:``)."""

from __future__ import annotations

import functools
import importlib
import importlib.util
import inspect
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.adapters.trl._grpo_shared import run_async
from actuator.adapters.trl._methods_rewards import EnvironmentReward, TrainingEnvironment
from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.envs.base import EnvironmentTask, completion_text, task_of, task_row
from actuator.probes.reward import _file_entry, _file_problem

VERIFIERS = "vf:"
_MOST_TASKS = 1024


def _needs_runtime_param(fn: Any) -> bool:
    if not callable(fn):
        return False
    try:
        param = inspect.signature(fn).parameters.get("runtime")
    except (TypeError, ValueError):
        return False
    return param is not None and param.default is inspect.Parameter.empty


def _task_needs_runtime(task_or_cls: Any, base_task: type[Any] | None = None) -> bool:
    cls = task_or_cls if isinstance(task_or_cls, type) else type(task_or_cls)
    if getattr(cls, "NEEDS_CONTAINER", False):
        return True
    if base_task is not None and getattr(cls, "setup", None) is not getattr(
        base_task, "setup", None
    ):
        return True
    if not isinstance(task_or_cls, type) and hasattr(task_or_cls, "hooks"):
        hooks = [*task_or_cls.hooks("reward"), *task_or_cls.hooks("metric")]
        judges = task_or_cls.plugged_judges() if hasattr(task_or_cls, "plugged_judges") else ()
        return any(_needs_runtime_param(h) for h in hooks) or any(
            _needs_runtime_param(getattr(j, "score", None)) for j in judges
        )
    fns = [
        getattr(cls, name, None)
        for name in {
            n
            for owner in cls.__mro__
            for n, f in vars(owner).items()
            if callable(f) and (hasattr(f, "reward") or hasattr(f, "metric"))
        }
    ]
    if any(
        fn is not None
        and (hasattr(fn, "reward") or hasattr(fn, "metric"))
        and _needs_runtime_param(fn)
        for fn in fns
    ):
        return True
    raw_judges = getattr(cls, "judges", ()) or ()
    return any(
        _needs_runtime_param(getattr(j, "score", None))
        for j in (raw_judges.values() if isinstance(raw_judges, Mapping) else raw_judges)
    )


def _sandbox_refusal(target: str) -> ActuatorRefusal:
    return ActuatorRefusal(
        f"transform.environment: vf:{target} scores tasks in a sandbox runtime, but no "
        "agent.runtime is configured. Wrap it via vf:<file>.py:<function> returning a "
        "verifiers Env with agent.runtime set (e.g. DockerConfig() or SubprocessConfig())."
    )


def _check_sandbox_runtime(vf_env: Any, target: str) -> None:
    agent = getattr(getattr(vf_env, "config", None), "agent", None)
    if agent is not None and getattr(agent, "runtime", None) is not None:
        return
    base_task = None
    if importlib.util.find_spec("verifiers") is not None:
        from verifiers.v1.task import Task

        base_task = Task
    taskset = getattr(vf_env, "taskset", vf_env)
    task_cls = type(taskset).task_type() if hasattr(type(taskset), "task_type") else None
    if task_cls is not None and _task_needs_runtime(task_cls, base_task):
        raise _sandbox_refusal(target)


def _played(task: Any, messages: Sequence[Mapping[str, Any]], replies: int) -> Any:
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.graph import MessageNode
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    nodes = [
        MessageNode(
            parent=i - 1 if i else None,
            message=dict(msg),
            sampled=i >= len(messages) - replies and msg["role"] == "assistant",
        )
        for i, msg in enumerate(messages)
    ]
    return Trace(
        task=TraceTask.from_task(task),
        agent=AgentInfo(config=AgentConfig()),
        nodes=nodes,
        is_completed=True,
        ok=True,
    )


class TasksetEnvironment(TrainingEnvironment):
    """A verifiers 0.5+ taskset or Env. Sandbox-scored tasks use ``agent.runtime``."""

    def __init__(self, vf_env: Any, name: str) -> None:
        super().__init__()
        self.vf_env = vf_env
        self.name = name
        self.description = (
            getattr(vf_env, "description", None) or f"Prime Intellect verifiers ({name})"
        )

    def reward_func(self) -> EnvironmentReward:
        pkg = self.name.rsplit("/", 1)[-1].partition("@")[0]
        return EnvironmentReward(self, f"vf_{re.sub(r'[^a-z0-9_]', '_', pkg.lower())}")

    def _missed(self, cause: str, advice: str = "") -> float:
        self.causes[cause] += 1
        self.advice = advice
        return math.nan

    @functools.cached_property
    def _tasks(self) -> dict[str, Any]:
        taskset = getattr(self.vf_env, "taskset", self.vf_env)
        found: dict[str, Any] = {}
        for task in taskset if taskset.bounded else taskset.take(_MOST_TASKS):
            name = str(task.data.id or task.data.name or task.key)
            found[f"{name}_{task.data.idx}" if name in found else name] = task
        return found

    def tasks(self) -> list[EnvironmentTask]:
        from verifiers.v1.task import TaskData

        rows = []
        blank = TaskData().model_dump(mode="json")
        for tid, task in self._tasks.items():
            data = {k: v for k, v in task.data.model_dump(mode="json").items() if v != blank.get(k)}
            prompt = data.pop("prompt", None) or data.pop("question", "")
            system = data.pop("system_prompt", None)
            answer = data.pop("answer", None)
            if "image" in data:
                data["container_image"] = data.pop("image")
            rows.append(
                EnvironmentTask(
                    prompt, data.get("solution") if answer is None else answer, data, tid, system
                )
            )
        return rows

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        row = task_row(task_of(state, task))
        vf_task = self._tasks.get(str(row.get("task_id")))
        if vf_task is None:
            return self._missed("UnknownTask", "The rows do not come from this taskset.")
        prompt = row.get("prompt") or ""
        asked = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        said = (
            completion
            if isinstance(completion, list)
            else [{"role": "assistant", "content": completion_text(completion)}]
        )
        trace = _played(vf_task, [*asked, *said], len(said))
        try:
            run_async(self._score(vf_task, trace))
        except Exception as exc:
            return self._missed(type(exc).__name__, str(exc))
        if trace.is_dropped:
            return self._missed(f"Dropped:{trace.dropped}")
        if not any(r is not None for r in trace.rewards.values()):
            return self._missed("NoReward", str(_sandbox_refusal(self.name)))
        return float(trace.reward)

    async def _score(self, task: Any, trace: Any) -> None:
        from verifiers.v1.task import Task

        agent = getattr(getattr(self.vf_env, "config", None), "agent", None)
        if (
            agent is None
            or getattr(agent, "runtime", None) is None
            or not _task_needs_runtime(task, Task)
        ):
            await task.score(trace)
            return
        from verifiers.v1.runtimes import provision_runtime
        from verifiers.v1.utils.decorators import invoke

        async with provision_runtime(agent.runtime, env=task.runtime_env()) as runtime:
            await invoke(task.setup, {"trace": trace, "runtime": runtime})
            if not trace.is_dropped:
                await task.score(trace, runtime)


def _installed(target: str, *, load: bool = True, **kwargs: Any) -> Any:
    if importlib.util.find_spec("verifiers") is None:
        cmd = install_command("rl")
        raise ActuatorRefusal(
            f"vf:{target} requires verifiers: {cmd}.",
            code="addon_missing",
            remedies=[{"command": cmd}],
        )
    from verifiers.v1.task import Task
    from verifiers.v1.utils import loaders

    try:
        module = loaders.import_taskset(target)
    except ModuleNotFoundError as exc:
        hub_id = target if "/" in target else f"primeintellect/{target}"
        raise ActuatorRefusal(
            f"transform.environment: vf:{target} is not installed ({exc}). Install it first "
            f"(e.g. `prime env install {hub_id}` or `uv pip install -e <dir>`), or use "
            "vf:<file>.py:<function>."
        ) from None
    if hasattr(module, "load_environment"):
        return module.load_environment(**kwargs)
    if _task_needs_runtime(loaders.task_type(target), Task):
        raise _sandbox_refusal(target)
    if not load:
        return None
    return loaders.load_taskset(loaders.taskset_config_type(target)(id=target, **kwargs))


def verifiers_unavailable(spec: str) -> str | None:
    """Fast preflight check for ``vf:`` environments before model loading or vLLM startup."""
    target = spec.removeprefix(VERIFIERS).strip()
    if not target:
        return "transform.environment: vf: requires an environment name."
    try:
        if ":" not in target:
            found = _installed(target, load=False)
            if found is not None:
                _check_sandbox_runtime(found, target)
            return None
        file_hit = _file_entry(target)
        if file_hit is not None:
            problem = _file_problem(*file_hit, key="transform.environment")
            if problem:
                return problem
        load_verifiers_environment(spec)
    except (ActuatorRefusal, ImportError, OSError, ValueError, AttributeError) as exc:
        return str(exc)
    return None


def load_verifiers_environment(spec: str, **kwargs: Any) -> TasksetEnvironment:
    from actuator.adapters.trl.environments import load_file_entry

    target = spec.removeprefix(VERIFIERS).strip()
    if not target:
        raise ActuatorRefusal("transform.environment: vf: requires an environment name.")
    if ":" not in target:
        found = _installed(target, **kwargs)
    elif _file_entry(target) is None:
        module, _, name = target.rpartition(":")
        found = getattr(importlib.import_module(module), name)
    else:
        found = load_file_entry(target, "transform.environment", exc_cls=ActuatorRefusal)
    if callable(found):
        found = found(**kwargs)
    if not hasattr(getattr(found, "taskset", found), "bounded"):
        raise ActuatorRefusal(
            f"transform.environment: vf:{target} must return a verifiers>=0.5.0 Taskset or Env."
        )
    _check_sandbox_runtime(found, target)
    return TasksetEnvironment(found, target)
