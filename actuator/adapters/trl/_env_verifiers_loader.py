"""Verifiers target loading, v1 trace shims, task extraction, and rubric scoring helpers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import importlib.util
import inspect
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, get_args, get_type_hints

from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.envs.base import EnvironmentTask

logger = logging.getLogger(__name__)
VERIFIERS = "vf:"
_VERIFIERS_ROOT = "verifiers"
UNSCORED_SHARE = "frac_answers_unscored"


def _run_maybe_async(value: Any) -> Any:
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, value).result()


class _MinimalVerifiersReward:
    def __init__(self, score: float, weight: float = 1.0) -> None:
        self.score = float(score)
        self.weight = float(weight)

    @property
    def value(self) -> float:
        return self.score * self.weight


class _MinimalVerifiersTrace:
    """Lightweight trace view matching the attributes ``verifiers`` v1 task scorers read."""

    def __init__(
        self, *, completion: str, messages: Sequence[Mapping[str, Any]], task_data: Any = None
    ) -> None:
        self.last_reply = completion
        self.messages = [dict(m) for m in messages]
        self.transcript = "\n".join(
            f"{m.get('role', 'assistant')}: {m.get('content', '')}" for m in self.messages
        )
        self.task_data = task_data
        self.has_error = self.is_format_violation = False
        self._explicit_reward: float | None = None
        self.rewards: dict[str, _MinimalVerifiersReward | None] = {}
        self.metrics: dict[str, float | None] = {}
        self.info: dict[str, Any] = {}
        self.extra_usage: list[Any] = []
        self.dropped: str | None = None

    def drop(self, reason: str) -> None:
        if self.dropped is None:
            self.dropped = str(reason)

    @property
    def is_dropped(self) -> bool:
        return self.dropped is not None

    @property
    def ok(self) -> bool:
        return not self.has_error and not self.is_dropped

    @property
    def assistant_messages(self) -> list[dict[str, Any]]:
        return [m for m in self.messages if m.get("role") == "assistant"]

    @property
    def reward(self) -> float | None:
        if self._explicit_reward is not None:
            return self._explicit_reward
        recorded = [r for r in self.rewards.values() if r is not None]
        return float(sum(r.value for r in recorded)) if recorded else None

    @reward.setter
    def reward(self, value: float | None) -> None:
        self._explicit_reward = None if value is None else float(value)

    def record_reward(
        self,
        name_or_value: str | float,
        value_or_name: float | str | None = None,
        weight: float = 1.0,
    ) -> None:
        if isinstance(name_or_value, str):
            if value_or_name is None:
                self.rewards[name_or_value] = None
                return
            score = float(value_or_name)
            self.rewards[name_or_value] = _MinimalVerifiersReward(score, weight=float(weight))
            self.metrics[name_or_value] = score
        else:
            score = float(name_or_value)
            name = value_or_name if isinstance(value_or_name, str) else "reward"
            self.rewards[name] = _MinimalVerifiersReward(score, weight=float(weight))
            self._explicit_reward = self.metrics[name] = score

    def record_metric(self, name: str, value: float | None) -> None:
        self.metrics[name] = None if value is None else float(value)

    def record_metrics(self, mapping: Mapping[str, float | None]) -> None:
        for k, v in mapping.items():
            self.record_metric(str(k), v)


def _messages_with_answer(
    messages: Sequence[Mapping[str, Any]], completion: Any, text: str
) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages if isinstance(m, Mapping)]
    last_reply = next((m for m in reversed(out) if m.get("role") == "assistant"), None)
    if last_reply is not None and str(last_reply.get("content") or "") == text:
        return out
    if isinstance(completion, list):
        out.extend(dict(m) for m in completion if isinstance(m, Mapping))
    else:
        out.append({"role": "assistant", "content": text})
    return out


def _normalize_vf_module_name(spec_name: str) -> str:
    return spec_name.rsplit("/", 1)[-1].split("@", 1)[0].strip().replace("-", "_").lower()


def _module_exists(mod_path: str) -> bool:
    try:
        return importlib.util.find_spec(mod_path) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _trace_dropped_reason(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        if bool(obj.get("is_dropped", False)) or obj.get("dropped") is not None:
            return str(obj["dropped"]) if obj.get("dropped") is not None else "dropped"
    if getattr(obj, "is_dropped", False) or getattr(obj, "dropped", None) is not None:
        d = getattr(obj, "dropped", None)
        return str(d) if d is not None else "dropped"
    traces = getattr(obj, "traces", None)
    if isinstance(traces, Sequence) and not isinstance(traces, (str, bytes)):
        for trace in traces:
            reason = _trace_dropped_reason(trace)
            if reason is not None:
                return reason
    return None


def _build_vf_v1_runtime_config(runtime: Any) -> Any:
    if runtime is None or not isinstance(runtime, str):
        return runtime
    rt_mod_name = f"{_VERIFIERS_ROOT}.v1.runtimes"
    if not _module_exists(rt_mod_name):
        return None
    rt_mod = importlib.import_module(rt_mod_name)
    key = runtime.strip().lower()
    if key == "subprocess":
        return rt_mod.SubprocessConfig()
    if key == "docker":
        return rt_mod.DockerConfig()
    raise ActuatorRefusal(
        (
            f"transform.environment: unsupported verifiers runtime {runtime!r}; expected "
            "'subprocess', 'docker', or a verifiers.v1 RuntimeConfig."
        )
    )


def _extract_vf_v1_runtime_config(vf_env: Any) -> Any:
    cfg = getattr(vf_env, "config", None)
    rt = getattr(getattr(cfg, "agent", None), "runtime", None)
    if rt is not None:
        return rt
    specs = getattr(vf_env, "_agent_specs", None)
    if isinstance(specs, Mapping):
        for spec in specs.values():
            rt = getattr(spec, "runtime", None)
            if rt is not None:
                return rt
    return None


def _task_needs_vf_runtime(vf_task: Any) -> bool:
    if not _module_exists(f"{_VERIFIERS_ROOT}.v1.task"):
        return False
    base_task = getattr(importlib.import_module(f"{_VERIFIERS_ROOT}.v1.task"), "Task", None)
    if base_task is None or not isinstance(vf_task, base_task):
        return False
    if type(vf_task).setup is not base_task.setup:
        return True
    hooks_fn = getattr(vf_task, "hooks", None)
    if not callable(hooks_fn):
        return False
    for kind in ("reward", "metric"):
        try:
            hooks = hooks_fn(kind)
        except Exception as exc:
            logger.debug("verifiers task hooks(%r) probe failed: %s", kind, exc)
            continue
        for fn in hooks:
            param = inspect.signature(fn).parameters.get("runtime")
            if param is not None and param.default is inspect.Parameter.empty:
                return True
    return False


def _looks_like_vf_class(cls: type) -> bool:
    return any(
        hasattr(cls, a) for a in ("load", "run_episode", "get_dataset", "env_response", "score")
    )


def _looks_like_vf_env(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, type)
        and any(
            hasattr(obj, a)
            for a in (
                "taskset",
                "load",
                "dataset",
                "get_dataset",
                "rubric",
                "env_response",
                "run_episode",
            )
        )
    )


def _validate_cfg(cfg_cls: Any, payload: dict[str, Any]) -> Any:
    return (
        cfg_cls.model_validate(payload)
        if hasattr(cfg_cls, "model_validate")
        else cfg_cls(**payload)
    )


def _try_load_v1_verifiers(clean: str, runtime_cfg: Any, kwargs: dict[str, Any]) -> Any:
    vf_mod = importlib.import_module(_VERIFIERS_ROOT)
    loader = getattr(vf_mod, "load_environment", None)
    if callable(loader):
        try:
            return loader(clean, **kwargs)
        except Exception as exc:
            logger.debug("verifiers.load_environment(%r) fell through: %s", clean, exc)
    v1_loaders_name = f"{_VERIFIERS_ROOT}.v1.utils.loaders"
    if not _module_exists(v1_loaders_name):
        return None
    v1 = importlib.import_module(v1_loaders_name)
    v1_load_env = getattr(v1, "load_environment", None)
    resolve_cfg = getattr(v1, "resolve_env_config", None)
    env_cfg_type = getattr(v1, "env_config_type", None)
    load_ts = getattr(v1, "load_taskset", None)
    ts_cfg_type = getattr(v1, "taskset_config_type", None)

    def _build_env_cfg(payload: dict[str, Any]) -> Any:
        if callable(resolve_cfg):
            return resolve_cfg(payload)
        return _validate_cfg(env_cfg_type(clean), payload) if callable(env_cfg_type) else payload

    if runtime_cfg is not None and callable(v1_load_env):
        try:
            return v1_load_env(
                _build_env_cfg(
                    {"taskset": {"id": clean}, "agent": {"runtime": runtime_cfg}, **kwargs}
                )
            )
        except Exception as exc:
            logger.debug(
                "verifiers v1 SingleAgentEnv load_environment(%r) fell through: %s", clean, exc
            )
    if callable(load_ts):
        try:
            return (
                load_ts(_validate_cfg(ts_cfg_type(clean), {"id": clean, **kwargs}))
                if callable(ts_cfg_type)
                else load_ts(clean)
            )
        except Exception as exc:
            logger.debug("verifiers v1 load_taskset(%r) fell through: %s", clean, exc)
    if callable(v1_load_env) and (callable(resolve_cfg) or callable(env_cfg_type)):
        try:
            return v1_load_env(_build_env_cfg({"taskset": {"id": clean}, **kwargs}))
        except Exception as exc:
            logger.debug("verifiers v1 load_environment(%r) fell through: %s", clean, exc)
    return None


def _resolve_vf_config_cls(cls: type) -> type | None:
    if _module_exists(f"{_VERIFIERS_ROOT}.v1.utils.generic"):
        concrete = getattr(
            importlib.import_module(f"{_VERIFIERS_ROOT}.v1.utils.generic"), "concrete_type", None
        )
        if callable(concrete):
            for base_m, cfg_m, b_name, c_name in (
                ("env", "configs.env", "Env", "EnvConfig"),
                ("taskset", "configs.taskset", "Taskset", "TasksetConfig"),
            ):
                if _module_exists(f"{_VERIFIERS_ROOT}.v1.{base_m}"):
                    base_c = getattr(
                        importlib.import_module(f"{_VERIFIERS_ROOT}.v1.{base_m}"), b_name, None
                    )
                    cfg_c = getattr(
                        importlib.import_module(f"{_VERIFIERS_ROOT}.v1.{cfg_m}"), c_name, None
                    )
                    if base_c is not None and cfg_c is not None and issubclass(cls, base_c):
                        return concrete(cls, cfg_c, origin=base_c) or cfg_c
    try:
        hints = get_type_hints(cls.__init__)
    except Exception as exc:
        logger.debug("get_type_hints failed for %s: %s", cls.__name__, exc)
        hints = {}
    params = [p for p in inspect.signature(cls.__init__).parameters.values() if p.name != "self"]
    if params:
        ann = hints.get(params[0].name, params[0].annotation)
        if isinstance(ann, type) and hasattr(ann, "model_validate"):
            return ann
        for arg in get_args(ann):
            if isinstance(arg, type) and hasattr(arg, "model_validate"):
                return arg
    for base in cls.__mro__:
        for orig in getattr(base, "__orig_bases__", ()):
            for arg in get_args(orig):
                if isinstance(arg, type) and hasattr(arg, "model_validate"):
                    return arg
                for sub in get_args(arg):
                    if isinstance(sub, type) and hasattr(sub, "model_validate"):
                        return sub
    return None


def _instantiate_vf_class(cls: type, **kwargs: Any) -> Any:
    sig = inspect.signature(cls.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    if kwargs and (
        any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        or all(k in sig.parameters for k in kwargs)
    ):
        try:
            return cls(**kwargs)
        except TypeError:
            pass
    elif not kwargs and all(
        p.default is not inspect.Parameter.empty
        or p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params
    ):
        return cls()
    cfg_cls = _resolve_vf_config_cls(cls)
    if cfg_cls is not None:
        try:
            return cls(_validate_cfg(cfg_cls, kwargs))
        except Exception as exc:
            raise ActuatorRefusal(
                (
                    f"transform.environment: cannot construct verifiers class {cls.__name__} "
                    f"with config {cfg_cls.__name__} ({exc})."
                )
            ) from None
    raise ActuatorRefusal(
        (
            f"transform.environment: cannot instantiate verifiers class {cls.__name__} "
            f"without required arguments ({', '.join(p.name for p in params)})."
        )
    )


def _import_verifiers_target(target: str, **kwargs: Any) -> Any:
    from actuator.probes.reward import _file_entry, _file_problem, _run_file

    clean = target.strip()
    if not clean:
        raise ActuatorRefusal(
            (
                "transform.environment: vf: is followed by no environment name. Example: "
                "vf:gsm8k or vf:path/to/env.py:load_environment."
            )
        )
    runtime_opt = kwargs.pop("runtime", None)
    runtime_cfg_opt = kwargs.pop("runtime_config", None)
    runtime_cfg = (
        runtime_cfg_opt if runtime_cfg_opt is not None else _build_vf_v1_runtime_config(runtime_opt)
    )

    file_hit = _file_entry(clean)
    if file_hit is not None:
        problem = _file_problem(*file_hit, key="transform.environment")
        if problem is not None:
            raise ActuatorRefusal(f"{problem} Nothing was trained.")
        obj = getattr(_run_file(file_hit[0].resolve()), file_hit[1])
        return obj(**kwargs) if callable(obj) and not _looks_like_vf_env(obj) else obj

    if ":" in clean and not clean.startswith("http"):
        mod_name, _, attr = clean.rpartition(":")
        if mod_name and attr:
            try:
                mod = importlib.import_module(mod_name)
            except ModuleNotFoundError as exc:
                raise ActuatorRefusal(
                    f"transform.environment: cannot import verifiers module {mod_name!r} ({exc})."
                ) from None
            obj = getattr(mod, attr, None)
            if obj is None:
                raise ActuatorRefusal(
                    f"transform.environment: {mod_name!r} has no attribute {attr!r}."
                )
            return obj(**kwargs) if callable(obj) and not _looks_like_vf_env(obj) else obj

    vf_installed = _module_exists(_VERIFIERS_ROOT)
    if vf_installed:
        loaded = _try_load_v1_verifiers(clean, runtime_cfg, kwargs)
        if loaded is not None:
            return loaded

    pkg = _normalize_vf_module_name(clean)
    candidates = [f"{_VERIFIERS_ROOT}.v1.tasksets.{pkg}", pkg]
    for mod_path in candidates:
        if not _module_exists(mod_path):
            continue
        mod = importlib.import_module(mod_path)
        load_fn = getattr(mod, "load_environment", None)
        if callable(load_fn):
            return load_fn(**kwargs)
        for sym_name in getattr(mod, "__all__", ()):
            sym = getattr(mod, sym_name, None)
            if isinstance(sym, type) and _looks_like_vf_class(sym):
                return _instantiate_vf_class(sym, **kwargs)
            if _looks_like_vf_env(sym):
                return sym

    rl_cmd = install_command("rl")
    if not vf_installed:
        raise ActuatorRefusal(
            (
                f"transform.environment: vf:{clean} requires the optional verifiers package. "
                f"Install with: {rl_cmd}, or use env:math-verify."
            ),
            code="addon_missing",
            remedies=[{"command": rl_cmd}],
        )
    raise ActuatorRefusal(
        (
            f"transform.environment: verifiers environment {clean!r} could not be found "
            f"(tried loaders and {candidates})."
        )
    )


def _arrow_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _arrow_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_arrow_safe_value(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _arrow_safe_value(value.model_dump(mode="json"))
        except TypeError:
            return _arrow_safe_value(value.model_dump())
    return str(value)


def _v1_task_to_env_task(
    item: Any, idx: int, default_system: Any, tasks_by_id: dict[str, Any]
) -> EnvironmentTask:
    data = getattr(item, "data", item)
    prompt = getattr(data, "prompt", None)
    prompt = getattr(data, "question", "") if prompt is None else prompt
    answer = getattr(data, "answer", None)
    answer = getattr(data, "solution", None) if answer is None else answer
    sys_prompt = getattr(data, "system_prompt", None) or default_system
    task_id = str(
        getattr(data, "id", None)
        or getattr(data, "name", None)
        or getattr(item, "key", None)
        or f"vf_{idx}"
    )
    if task_id in tasks_by_id:
        task_id = f"{task_id}_{idx}"
    tasks_by_id[task_id] = item
    raw_items: Any = ()
    if hasattr(data, "model_dump"):
        try:
            raw_items = data.model_dump(mode="json").items()
        except TypeError:
            raw_items = data.model_dump().items()
    elif isinstance(data, Mapping):
        raw_items = data.items()
    meta: dict[str, Any] = {}
    for k, v in raw_items:
        key = str(k)
        if key in ("prompt", "answer", "system_prompt"):
            continue
        if key in ("image", "images"):
            if v is None:
                continue
            if isinstance(v, str) or (isinstance(v, list) and all(isinstance(el, str) for el in v)):
                key = f"container_{key}"
        meta[key] = _arrow_safe_value(v)
    return EnvironmentTask(
        task_id=task_id,
        prompt="" if prompt is None else prompt,
        answer=_arrow_safe_value(answer) if answer is not None else None,
        metadata=meta,
        system_prompt=str(sys_prompt) if sys_prompt else None,
    )


def _extract_vf_tasks(
    vf_obj: Any, *, max_tasks: int | None = None
) -> tuple[list[EnvironmentTask], dict[str, Any]]:
    source = getattr(vf_obj, "taskset", None)
    if source is not None and hasattr(source, "__iter__"):
        iterable: Any = source
    elif callable(getattr(vf_obj, "get_dataset", None)):
        iterable = vf_obj.get_dataset()
    elif getattr(vf_obj, "dataset", None) is not None:
        iterable = vf_obj.dataset
    elif hasattr(vf_obj, "__iter__") and not isinstance(vf_obj, (str, bytes, Mapping)):
        iterable = vf_obj
    elif callable(getattr(vf_obj, "load", None)):
        iterable = vf_obj.load()
    else:
        return [], {}
    if max_tasks is None and getattr(iterable, "INFINITE", False):
        max_tasks = 1024
        logger.debug("verifiers infinite taskset capped at %d tasks", max_tasks)
    default_sys = getattr(vf_obj, "system_prompt", None)
    tasks = list[EnvironmentTask]()
    tasks_by_id = dict[str, Any]()
    for idx, item in enumerate(iterable):
        if max_tasks is not None and idx >= max_tasks:
            break
        if isinstance(item, EnvironmentTask):
            tasks.append(item)
        elif isinstance(item, Mapping):
            prompt = (
                item.get("prompt") if item.get("prompt") is not None else item.get("question", "")
            )
            ans = item.get("answer") if item.get("answer") is not None else item.get("solution")
            sp = item.get("system_prompt") or default_sys
            meta = {
                str(k): _arrow_safe_value(v)
                for k, v in item.items()
                if k not in ("prompt", "question", "answer", "system_prompt")
            }
            tasks.append(
                EnvironmentTask(
                    task_id=str(item.get("id") or item.get("task_id") or f"vf_{idx}"),
                    prompt=prompt,
                    answer=_arrow_safe_value(ans) if ans is not None else None,
                    metadata=meta,
                    system_prompt=str(sp) if sp else None,
                )
            )
        else:
            tasks.append(_v1_task_to_env_task(item, idx, default_sys, tasks_by_id))
    return tasks, tasks_by_id


def _bind_rubric_kwargs(
    fn: Any,
    *,
    prompt: Any,
    completion: Any,
    answer: Any,
    state: Mapping[str, Any],
    task: Any,
    plural_lists: bool,
) -> dict[str, Any]:
    mapping = {
        "prompt": prompt,
        "completion": completion,
        "answer": answer,
        "state": dict(state),
        "task": task,
        "prompts": [prompt] if plural_lists else prompt,
        "completions": [completion] if plural_lists else completion,
        "answers": [answer] if plural_lists else answer,
    }
    return {p: mapping[p] for p in inspect.signature(fn).parameters if p in mapping}


def _score_with_vf_rubric(
    rubric: Any,
    *,
    prompt: Any,
    completion: Any,
    answer: Any,
    state: Mapping[str, Any],
    task: Mapping[str, Any] | EnvironmentTask | None,
    on_dropped: Callable[[str], None] | None = None,
) -> float:
    def _check_drop(obj: Any) -> bool:
        reason = _trace_dropped_reason(obj)
        if reason is not None:
            if on_dropped is not None:
                on_dropped(reason)
            return True
        return False

    if (
        callable(rubric)
        and not hasattr(rubric, "score_rollout")
        and not hasattr(rubric, "reward_funcs")
    ):
        res = _run_maybe_async(rubric(prompt=prompt, completion=completion, answer=answer))
        return math.nan if _check_drop(res) else float(res)
    score_rollout = getattr(rubric, "score_rollout", None)
    if callable(score_rollout):
        res = _run_maybe_async(
            score_rollout(
                **_bind_rubric_kwargs(
                    score_rollout,
                    prompt=prompt,
                    completion=completion,
                    answer=answer,
                    state=state,
                    task=task,
                    plural_lists=False,
                )
            )
        )
        if _check_drop(res):
            return math.nan
        if isinstance(res, Mapping) and "reward" in res:
            return float(res["reward"])
        return float(res.reward) if hasattr(res, "reward") else float(res)
    reward_funcs = getattr(rubric, "reward_funcs", None)
    if reward_funcs:
        weights = getattr(rubric, "reward_weights", None) or [1.0] * len(reward_funcs)
        total = 0.0
        for fn, weight in zip(reward_funcs, weights, strict=False):
            val = _run_maybe_async(
                fn(
                    **_bind_rubric_kwargs(
                        fn,
                        prompt=prompt,
                        completion=completion,
                        answer=answer,
                        state=state,
                        task=task,
                        plural_lists=True,
                    )
                )
            )
            if _check_drop(val):
                return math.nan
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                val = val[0] if val else None
            if val is None or not math.isfinite(float(val)):
                return math.nan
            total += float(weight) * float(val)
        return total
    raise ValueError(f"unsupported verifiers rubric object: {type(rubric).__name__}")
