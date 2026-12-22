"""Tools and environments for GRPO: TRL ``tools=`` / ``environment_factory=``, Harbor task sets,
Prime Intellect ``verifiers`` (``vf:``), OpenEnv (``openenv:``), BenchFlow external agents, and
opt-in loop-owning external harnesses.
"""

from __future__ import annotations

import functools
import gc
import importlib.util
import inspect
import logging
import math
import os
import queue as std_queue
import re
import shutil
import tempfile
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.adapters.trl._env_external_agent import (
    AGENT_TASKS_EXAMPLE,
    ExternalAgentEnvironment,
    _files,
    _scrub_planted_hooks,
    agent_tasks_folder,
    external_agent_unavailable,
)
from actuator.adapters.trl._env_harness import (
    _build_harness_samples,
    _load_trl_rollout_types,
    _partition_batch_results,
    audit_episode_logprobs,
    build_harness_targets,
    compute_harness_group_rewards_and_advantages,
    harness_names,
    resolve_harbor_task_dirs,
    resolve_harness_runtime_options,
)
from actuator.adapters.trl._env_verifiers import (
    UNSCORED_SHARE,
    VERIFIERS,
    VerifiersEnvironmentAdapter,
    load_verifiers_environment,
)
from actuator.adapters.trl.openenv import (
    OPENENV,
    OpenEnvAdapter,
    load_openenv_environment,
    openenv_unavailable,
)
from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    ToolResult,
    completion_text,
)
from actuator.recipes.schema import HARBOR, ApplianceRecipe

logger = logging.getLogger(__name__)
BUILTIN_ENV = "env:"

_PLAYED = (
    "max_completion_length",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "generation_kwargs",
    "chat_template_kwargs",
    "cache_implementation",
    "max_tool_calling_iterations",
    "use_transformers_continuous_batching",
    "transformers_continuous_batching_config",
    "use_transformers_paged",
    "pad_to_multiple_of",
    "per_device_eval_batch_size",
    "bf16",
    "fp16",
    "use_cpu",
    "seed",
)

__all__ = [
    "AGENT_TASKS_EXAMPLE",
    "BUILTIN_ENV",
    "OPENENV",
    "UNSCORED_SHARE",
    "VERIFIERS",
    "CallableEnvironmentAdapter",
    "ExternalAgentEnvironment",
    "HarborEnvironmentAdapter",
    "HarborOpenEnvRolloutWorker",
    "OpenEnvAdapter",
    "VerifiersEnvironmentAdapter",
    "_files",
    "_scrub_planted_hooks",
    "agent_tasks_folder",
    "audit_episode_logprobs",
    "build_harness_targets",
    "compute_harness_group_rewards_and_advantages",
    "external_agent_unavailable",
    "harness_names",
    "load_harbor_environment",
    "load_openenv_environment",
    "load_verifiers_environment",
    "openenv_unavailable",
    "play",
    "play_settings",
    "resolve_environment",
    "resolve_harbor_task_dirs",
    "resolve_harness_runtime_options",
    "task_set",
    "task_set_unavailable",
    "tools_unavailable",
    "train_tasks",
    "trainer_kwargs",
    "trains_on_builtin_env",
    "trains_on_harness",
    "trains_on_managed_env",
    "trains_on_openenv",
    "trains_on_tasks",
    "trains_on_verifiers",
    "unscored",
    "unscored_follows_environment",
]


def _file(entry: str, key: str) -> tuple[Path, str]:
    from actuator.probes.reward import _file_entry, _file_problem
    from actuator.recipes.pipeline import FlowError

    entry = entry.strip()
    found = _file_entry(entry)
    if found is None:
        raise FlowError(
            (
                f"{key}: {entry!r} is not a function in a Python file. Name it as "
                "path/to/file.py:function. Nothing was trained."
            )
        )
    problem = _file_problem(*found, key=key)
    if problem is not None:
        raise FlowError(f"{problem} Nothing was trained.")
    return found[0].resolve(), found[1]


def _function(entry: str, key: str, modules: dict[Any, Any]) -> Any:
    from actuator.probes.reward import _run_file

    path, name = _file(entry, key)
    if path not in modules:
        modules[path] = _run_file(path)
    return getattr(modules[path], name)


def trainer_kwargs(recipe: ApplianceRecipe, tokenizer: Any) -> dict[str, Any]:
    """``GRPOTrainer``'s ``tools`` and ``environment_factory`` for ``transform.tools`` / ``transform.environment``."""
    tools_spec = recipe.transform.tools
    environment_spec = recipe.transform.environment
    if (tools_spec is None and environment_spec is None) or (
        tools_spec is None and trains_on_managed_env(recipe)
    ):
        return {}
    from transformers.utils import (
        DocstringParsingException,
        TypeHintParsingException,
        get_json_schema,
    )
    from trl.chat_template_utils import supports_tool_calling
    from actuator.recipes.pipeline import FlowError

    key = "transform.tools" if tools_spec is not None else "transform.environment"
    if not supports_tool_calling(tokenizer):
        raise FlowError(
            (
                f"{key}: this model's chat template cannot show a tool call and its result. "
                f"Train a model whose chat template supports tools, or remove {key}. Nothing "
                "was trained."
            )
        )
    modules = dict[Any, Any]()
    out = dict[str, Any]()
    if tools_spec is not None:
        tools = [_function(entry, "transform.tools", modules) for entry in tools_spec.split(",")]
        for tool in tools:
            try:
                get_json_schema(tool)
            except (DocstringParsingException, TypeHintParsingException) as exc:
                raise FlowError(
                    (
                        f"transform.tools: {tool.__name__} cannot be described as a tool ("
                        f"{exc}). Add type hints and a docstring with an Args: section. "
                        "Nothing was trained."
                    )
                ) from None
        out["tools"] = tools
    if environment_spec is not None and not trains_on_managed_env(recipe):
        out["environment_factory"] = _function(environment_spec, "transform.environment", modules)
    return out


def trains_on_tasks(recipe: ApplianceRecipe) -> bool:
    return recipe.transform.environment is not None and recipe.transform.environment.startswith(
        HARBOR
    )


def trains_on_harness(recipe: Any) -> bool:
    return bool(harness_names(recipe))


def trains_on_verifiers(recipe: ApplianceRecipe) -> bool:
    return recipe.transform.environment is not None and recipe.transform.environment.startswith(
        VERIFIERS
    )


def trains_on_builtin_env(recipe: ApplianceRecipe) -> bool:
    return recipe.transform.environment is not None and recipe.transform.environment.startswith(
        BUILTIN_ENV
    )


def trains_on_openenv(recipe: ApplianceRecipe) -> bool:
    return recipe.transform.environment is not None and recipe.transform.environment.startswith(
        OPENENV
    )


def trains_on_managed_env(recipe: ApplianceRecipe) -> bool:
    return (
        recipe.transform.external_agent is not None
        or trains_on_tasks(recipe)
        or trains_on_verifiers(recipe)
        or trains_on_builtin_env(recipe)
        or trains_on_openenv(recipe)
    )


def task_set(
    tasks: str | Path, rows: Sequence[Mapping[str, Any]], agent: Any = "bash", spec: Any = None
) -> Any:
    """Native ``HarborSpec`` over exactly the tasks ``rows`` name (each row's ``task_index``)."""
    from actuator.adapters.trl.harbor_native import HarborSpec

    return (spec or HarborSpec)(
        str(tasks), agent=agent, indices=[int(row["task_index"]) for row in rows]
    )


def _task_name(environment: Any) -> str | None:
    task = getattr(environment, "_task", None)
    return None if task is None else Path(task.task_dir).name


def _split_tasks(recipe: ApplianceRecipe, part: str) -> Any:
    from actuator.data.rows import split_parts, validate

    read = validate(split_parts(recipe.transform.dataset)[part])
    return task_set(read.tasks, read.rows, agent=_task_env(), spec=_training_spec())


def _capital(clause: str) -> str:
    return clause[:1].upper() + clause[1:]


def _causes(causes: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in sorted(causes.items()))


def _names(names: Sequence[str]) -> str:
    return ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")


def _missing_variable(exc: BaseException) -> str | None:
    if not isinstance(exc, ValueError):
        return None
    found = re.fullmatch(
        r"Environment variable '([^']+)' not found in host environment", str(exc).strip()
    )
    return None if found is None else found.group(1)


def _from_container(exc: BaseException) -> Any:
    from actuator.adapters.trl.harbor_native import HarborEnv

    run_code = HarborEnv._run.__code__
    for frame, _ in traceback.walk_tb(exc.__traceback__):
        if frame.f_code is run_code:
            return frame.f_locals["self"]
    return None


def _failure(task: str | None, exc: BaseException, stage: str) -> tuple[str, str]:
    from harbor.models.trial.error_policy import FailureCause, policy_for

    reason = str(exc).strip()
    failed = type(exc).__name__ + (": " + reason.splitlines()[0] if reason else "")
    variable = _missing_variable(exc)
    if variable is not None:
        return (
            (
                f"task {task} takes the environment variable {variable} from this computer "
                "(its task.toml), where it is not set"
            ),
            (
                f"set {variable} where you run actuator, if you trust the task set's "
                "containers with its value, or train on a task set that does not ask for it"
            ),
        )
    if policy_for(type(exc).__name__).cause is FailureCause.VERIFIER_FAILED:
        return (
            (
                f"task {task} was played, and its verifier (the task's own tests) gave it no "
                f"reward ({failed})"
            ),
            "check that the task's tests write its reward, or leave it out of the set",
        )
    return (
        f"task {task} could not be {stage} in its container ({failed})",
        "check that Docker is running and that the task's container builds",
    )


@functools.cache
def _task_env() -> type:
    from actuator.adapters.trl.harbor_native import HarborBashEnv

    class TaskEnv(HarborBashEnv):
        failure: Exception | None = None
        failed: tuple[str, str] | None = None

        def reset(self, task_dir: str | None = None, **kwargs: Any) -> str:
            self.failure = self.failed = None
            try:
                return super().reset(task_dir, **kwargs)
            except Exception as exc:
                if _from_container(exc) is None:
                    raise
                what, _ = self._fail(exc, Path(str(task_dir)).name, "started")
                return f"{_capital(what)}. There is nothing to do."

        @property
        def reward(self) -> float:
            if self.failure is None:
                try:
                    return super().reward
                except Exception as exc:
                    if _from_container(exc) is None:
                        raise
                    self._fail(exc, _task_name(self), "scored")
            return math.nan

        def _fail(self, exc: Exception, task: str | None, stage: str) -> tuple[str, str]:
            self.failure = exc
            self.failed = _failure(task, exc, stage)
            try:
                self._run(self._stop())
            except Exception as error:
                logger.debug("Stopping task %s's container failed: %s", task, error)
            reason = str(exc).strip()
            logger.warning(
                "%s, so its answer is not scored and the run goes on; if this repeats, %s.%s",
                _capital(self.failed[0]),
                self.failed[1],
                "\n" + reason if "\n" in reason else "",
            )
            return self.failed

    return TaskEnv


def _gathered(part: Any) -> list[Any]:
    from accelerate import PartialState

    if PartialState().num_processes == 1:
        return [part]
    from accelerate.utils import gather_object

    return gather_object([part])


def _counted(reward: Any) -> Any:
    @functools.wraps(reward)
    def counted(*, environments: Any = None, **kwargs: Any) -> list[float]:
        values = reward(environments=environments, **kwargs)
        failed = [
            e
            for e, v in zip(environments or (), values, strict=False)
            if math.isnan(v) and getattr(e, "failure", None) is not None
        ]
        causes = Counter(type(e.failure).__name__ for e in failed)
        log_metric = kwargs.get("log_metric")
        if log_metric is not None and values:
            log_metric(UNSCORED_SHARE, len(failed) / len(values))
        first = counted.task_answers == 0
        counted.task_answers += len(values)
        counted.task_causes.update(causes)
        if first:
            parts = _gathered([len(values), dict(causes), failed[0].failed if failed else None])
            played = sum(p[0] for p in parts)
            together: Counter[str] = Counter()
            for p in parts:
                together.update(p[1])
            if played and sum(together.values()) == played:
                what, do = next(p[2] for p in parts if p[2] is not None)
                raise ActuatorRefusal(
                    (
                        "No answer of training's first step could be scored, so training "
                        f"stopped: {what}; all {played} failed ({_causes(together)}). "
                        f"{_capital(do)}, then run again."
                    )
                )
        return values

    setattr(counted, "task_answers", 0)
    setattr(counted, "task_causes", Counter())
    return counted


@functools.cache
def _training_spec() -> type:
    from actuator.adapters.trl.harbor_native import HarborSpec

    class TrainingTasks(HarborSpec):
        @functools.cached_property
        def reward_funcs(self) -> Any:
            return _counted(HarborSpec.reward_funcs.fget(self))

    return TrainingTasks


class _RecordsUnscored:
    def __init__(self, reward: Callable[..., list[float]]) -> None:
        self._reward = reward
        self.last_unscored = None
        self.__name__ = getattr(reward, "__name__", "environment")

    def __call__(self, *args: Any, **kwargs: Any) -> list[float]:
        values = self._reward(*args, **kwargs)
        self.last_unscored = [v is None or not math.isfinite(float(v)) for v in values]
        return values

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reward, name)


def unscored_follows_environment(
    environment_reward: Callable[..., list[float]], extra: Sequence[Callable[..., Any]]
) -> list[Callable[..., Any]]:
    """``[environment_reward, *extra]`` where each extra reward returns ``NaN`` whenever the environment failed."""
    recorder = _RecordsUnscored(environment_reward)

    def gated(fn: Callable[..., Any]) -> Callable[..., Any]:
        def mask(values: Sequence[Any]) -> list[Any]:
            u = recorder.last_unscored
            return (
                list(values)
                if (u is None or len(u) != len(values))
                else [math.nan if skip else v for skip, v in zip(u, values, strict=True)]
            )

        if inspect.iscoroutinefunction(fn):

            async def wrapper(*args: Any, **kwargs: Any) -> list[Any]:
                return mask(await fn(*args, **kwargs))
        else:

            def wrapper(*args: Any, **kwargs: Any) -> list[Any]:
                return mask(fn(*args, **kwargs))

        wrapper.__name__ = getattr(fn, "__name__", "reward")
        return wrapper

    return [recorder, *(gated(fn) for fn in extra)]


def unscored(trainer: Any) -> dict[str, Any]:
    """Return process-gathered unscored answer statistics for the run receipt."""
    counted = next(
        (f for f in getattr(trainer, "reward_funcs", ()) if hasattr(f, "task_causes")), None
    )
    if counted is None:
        return {}
    parts = _gathered([counted.task_answers, dict(counted.task_causes)])
    causes: Counter[str] = Counter()
    for _, part in parts:
        causes.update(part)
    return {
        "answers": sum(a for a, _ in parts),
        "answers_unscored": sum(causes.values()),
        "unscored_causes": dict(sorted(causes.items())),
    }


def train_tasks(recipe: ApplianceRecipe) -> tuple[Any, Any]:
    if recipe.transform.dataset is None:
        return load_harbor_environment(str(recipe.transform.environment)).spec, None
    trained = _split_tasks(recipe, "train")
    return (
        (trained, _split_tasks(recipe, "dev").train_dataset)
        if recipe.trainer_settings.select_best
        else (trained, None)
    )


def _variables_unset(
    recipe: ApplianceRecipe, parts: Mapping[str, Path], trained: Any
) -> str | None:
    from harbor.models.task.config import TaskConfig
    from harbor.models.task.paths import TaskPaths
    from harbor.utils.env import get_required_host_vars
    from actuator.data.rows import validate
    from actuator.eval.heldout import unseen

    played = list(trained.rows)
    if recipe.trainer_settings.select_best and "dev" in parts:
        played += validate(parts["dev"]).rows
    measured = unseen(recipe.transform.dataset)
    if measured is not None:
        played += measured[1]
    unset: dict[str, list[str]] = {}
    for folder in map(Path, task_set(trained.tasks, played).train_dataset["task_dir"]):
        try:
            cfg = TaskConfig.model_validate_toml(
                TaskPaths(folder).config_path.read_text(encoding="utf-8")
            )
        except ValueError as exc:
            return (
                f"transform.environment: Harbor cannot read task.toml of task {folder.name} ("
                f"{type(exc).__name__})."
            )
        for name in sorted(
            {
                n
                for tbl in (cfg.environment.env, cfg.verifier.env)
                for n, d in get_required_host_vars(tbl)
                if d is None and n not in os.environ
            }
        ):
            unset.setdefault(name, []).append(folder.name)
    if not unset:
        return None
    asked = "; ".join(f"{name} ({_names(tasks)})" for name, tasks in unset.items())
    return (
        f"transform.environment: tasks of {recipe.transform.environment} take unset host "
        f"environment variables: {asked}. Set each and run again."
    )


def task_set_unavailable(recipe: ApplianceRecipe) -> str | None:
    """Return a plain-English reason the task set / OpenEnv / external agent cannot run here, or ``None``."""
    if recipe.transform.external_agent is not None:
        return external_agent_unavailable(recipe)
    if trains_on_openenv(recipe):
        return openenv_unavailable(str(recipe.transform.environment))
    if not trains_on_tasks(recipe):
        return None
    from actuator.data.rows import split_parts, validate

    env_name = recipe.transform.environment
    dataset = recipe.transform.dataset
    parts = split_parts(dataset) if dataset else None
    read = None if parts is None else validate(parts["train"])
    if dataset is not None:
        if read is None or read.shape != "tasks":
            return (
                f"transform.environment: {env_name} plays a container task set, and "
                f"transform.dataset ({dataset}) is not a task-set split. Run actuator train "
                f"{env_name}."
            )
        source = str(read.path)
        if source != env_name:
            return (
                f"transform.environment names {env_name}, but transform.dataset was split "
                f"from {source}. Run actuator train {env_name} or set transform.environment: "
                f"{source}."
            )
    if importlib.util.find_spec("harbor") is None:
        extra = "harness" if trains_on_harness(recipe) else "harbor"
        return (
            "transform.environment: container task sets require the harbor package (Linux, "
            f"Python 3.12+): {install_command(extra)}."
        )
    if trains_on_harness(recipe) and importlib.util.find_spec("openenv") is None:
        return (
            "transform.harness: loop-owning external harness rollouts require the openenv "
            f"package (Python 3.12+): {install_command('harness')}."
        )
    if shutil.which("docker") is None:
        return (
            "transform.environment: each task runs in Docker, and docker is not on PATH. "
            "Install and start Docker, then run again."
        )
    return None if (parts is None or read is None) else _variables_unset(recipe, parts, read)


def tools_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Return a plain-English reason the model's tokenizer cannot run the recipe's tools, or ``None``."""
    tools = recipe.transform.tools
    env_spec = recipe.transform.environment
    if tools is None and env_spec is None:
        return None
    if tools is None and env_spec is not None and env_spec.startswith(BUILTIN_ENV):
        from actuator.probes.envs import load_environment

        if not load_environment(env_spec).tools_schema:
            return None
    if tools is None and (
        trains_on_verifiers(recipe)
        or trains_on_harness(recipe)
        or (trains_on_openenv(recipe) and recipe.trainer_settings.vllm_mode == "async")
    ):
        return None
    from trl.chat_template_utils import add_response_schema, supports_tool_calling
    from actuator.adapters.trl.appliance import _tokenizer
    from actuator.recipes.schema import is_gguf_source

    key = "transform.tools" if tools is not None else "transform.environment"
    model = recipe.tokenizer or recipe.model
    cloned = recipe.trainer_settings.chat_template
    judged = (
        f"{model}'s chat template"
        if cloned is None
        else f"the chat template cloned from {cloned} (training.chat_template)"
    )
    try:
        tokenizer = _tokenizer(recipe, images=False, read_hub=read_hub)
    except (FileNotFoundError, OSError):
        if not read_hub or (
            is_gguf_source(recipe.model, getattr(recipe, "gguf_file", None))
            and recipe.tokenizer is None
        ):
            return None
        raise
    if not supports_tool_calling(tokenizer):
        return (
            f"{key}: {judged} cannot show a tool call and its result. Train a model whose "
            "chat template supports tools."
        )
    if all(
        getattr(tokenizer, name, None) is None for name in ("response_template", "response_schema")
    ):
        try:
            add_response_schema(tokenizer)
        except ValueError:
            return (
                f"{key}: TRL cannot parse tool calls for {model}: {judged} is not recognized. "
                "Set training.chat_template to a supported checkpoint."
            )
    return None


def play_settings(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Serializable held-out evaluation settings and tool/library versions for a container task set."""
    from trl import GRPOConfig
    from actuator.adapters.trl.appliance import trainer_arguments
    from actuator.audit.evidence import digest_file

    arguments = {
        **trainer_arguments(recipe, "", recipe.budget.steps),
        "max_completion_length": recipe.trainer_settings.max_length,
    }
    defaults = {f.name: f.default for f in fields(GRPOConfig)}
    tools = recipe.transform.tools
    return {
        "config": {name: arguments.get(name, defaults[name]) for name in _PLAYED},
        "tools": [
            {"entry": e.strip(), "sha256": digest_file(_file(e, "transform.tools")[0])}
            for e in (tools.split(",") if tools else ())
        ],
        "versions": {name: version(name) for name in ("trl", "harbor")},
    }


def _recorded(
    reward: Any, rewards: dict[int, float], failures: dict[int, tuple[str, tuple[str, str]]]
) -> Any:
    @functools.wraps(reward)
    def recorded(
        *, task_index: Sequence[int], environments: Any = None, **kwargs: Any
    ) -> list[float]:
        values = reward(task_index=task_index, environments=environments, **kwargs)
        for index, value, env in zip(task_index, values, environments or (), strict=False):
            rewards[int(index)] = value
            if math.isnan(value) and getattr(env, "failed", None) is not None:
                failures[int(index)] = (type(env.failure).__name__, env.failed)
        return values

    return recorded


def play(plan: Mapping[str, Any], model: Any, processor: Any) -> list[float | None]:
    """Play each task of ``plan`` once through TRL's GRPO evaluation; return rewards or ``None`` per row."""
    from trl import GRPOConfig, GRPOTrainer

    rows = list(plan["rows"])
    settings = plan["settings"]
    folder = str(plan["tasks"])
    spec = task_set(folder, rows, agent=_task_env())
    rewards = dict[int, float]()
    failures = dict[int, tuple[str, tuple[str, str]]]()
    modules = dict[Any, Any]()
    tools = [_function(tool["entry"], "transform.tools", modules) for tool in settings["tools"]]
    with tempfile.TemporaryDirectory(prefix="actuator-play-") as scratch:
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=_recorded(spec.reward_funcs, rewards, failures),
            args=GRPOConfig(
                output_dir=scratch, max_steps=1, num_generations_eval=1, **settings["config"]
            ),
            eval_dataset=spec.train_dataset,
            processing_class=processor,
            tools=tools or None,
            environment_factory=spec.environment_factory,
        )
        trainer.evaluate()
    del trainer
    gc.collect()
    missing = [str(r["task"]) for r in rows if int(r["task_index"]) not in rewards]
    if missing:
        raise ActuatorRefusal(
            (
                f"TRL's evaluation ended with no reward for {len(missing)} of {len(rows)} "
                f"tasks ({_names(missing)})."
            )
        )
    played = [
        None if math.isnan(rewards[int(r["task_index"])]) else float(rewards[int(r["task_index"])])
        for r in rows
    ]
    if all(v is None for v in played) and failures:
        what, do = next(iter(failures.values()))[1]
        causes = Counter(name for name, _ in failures.values())
        raise ActuatorRefusal(
            (
                f"None of the {len(rows)} tasks could be played: {what}; all {len(rows)} "
                f"failed ({_causes(causes)}). {_capital(do)}, then run again."
            )
        )
    return played


def _dispatch_env_tool_calls(
    env: Any, calls: Sequence[ToolCall], *, block_private: bool = False
) -> list[ToolResult]:
    results: list[ToolResult] = []
    for call in calls:
        fn = getattr(env, call.name, None)
        if not callable(fn) or (
            block_private and (call.name.startswith("_") or call.name in ("reset", "get_reward"))
        ):
            results.append(
                ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    content=f"Error: unknown tool {call.name!r}",
                    is_error=True,
                )
            )
            continue
        try:
            results.append(
                ToolResult(call_id=call.call_id, name=call.name, content=str(fn(**call.arguments)))
            )
        except Exception as exc:
            logger.debug("Tool %s raised %s: %s", call.name, type(exc).__name__, exc)
            results.append(
                ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    content=f"Error: {type(exc).__name__}: {exc}",
                    is_error=True,
                )
            )
    return results


class HarborEnvironmentAdapter(RolloutEnvironment):
    """Unified :class:`RolloutEnvironment` adapter over a resilient Harbor container task set."""

    multi_turn = True
    max_turns = 8

    def __init__(self, spec: Any, *, name: str = "harbor") -> None:
        self.spec = spec
        self.name = name
        self.description = f"Harbor Docker container task set ({name})"
        self._tools_schema: list[dict[str, Any]] | None = None

    @property
    def tools_schema(self) -> list[dict[str, Any]]:
        if self._tools_schema is None:
            from transformers.utils import get_json_schema

            cls = getattr(self.spec.environment_factory, "func", self.spec.environment_factory)
            self._tools_schema = [
                get_json_schema(member)
                for name, member in inspect.getmembers(cls, predicate=inspect.isfunction)
                if name not in ("reset", "get_reward") and not name.startswith("_")
            ]
        return self._tools_schema

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=str(d.get("task") or d.get("task_index", idx)),
                prompt=d.get("prompt") or d.get("instruction") or "",
                metadata=d,
            )
            for idx, row in enumerate(self.spec.train_dataset)
            for d in (dict(row),)
        ]

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        instance = self.spec.environment_factory()
        task_dir = (
            task.metadata.get("task_dir")
            if isinstance(task, EnvironmentTask)
            else task.get("task_dir")
        )
        obs = instance.reset(task_dir=task_dir)
        messages = (
            task.to_messages()
            if isinstance(task, EnvironmentTask)
            else (list(task["prompt"]) if isinstance(task.get("prompt"), list) else [])
        )
        system = [dict(m) for m in messages if m.get("role") == "system"]
        return {
            "env": instance,
            "task": task,
            "initial_observation": obs,
            "initial_messages": [*system, {"role": "user", "content": str(obs)}],
            "turns": 0,
        }

    def step(
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        state["turns"] += 1
        env = state["env"]
        if getattr(env, "failure", None) is not None:
            return StepResult(observation="", reward=math.nan, done=True)
        if not tool_calls or state["turns"] >= self.max_turns:
            return StepResult(observation="", reward=self.score(state, response), done=True)
        results = _dispatch_env_tool_calls(env, tool_calls, block_private=False)
        return StepResult(
            observation="\n".join(r.content for r in results),
            reward=0.0,
            done=False,
            tool_results=results,
        )

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        env = state.get("env") if isinstance(state, Mapping) else None
        return math.nan if env is None else float(env.reward)

    def close_episode(self, state: Any) -> None:
        if isinstance(state, Mapping):
            env = state.get("env")
            if env is not None:
                try:
                    env._close()
                except Exception as exc:
                    logger.debug("harbor episode close ignored error: %s", exc)

    def reward_func(self) -> Callable[..., list[float]]:
        return self.spec.reward_funcs

    def trl_environment_factory(self) -> Callable[[], Any]:
        return self.spec.environment_factory


class CallableEnvironmentAdapter(RolloutEnvironment):
    """Wrap any TRL-style ``environment_factory()`` callable as a :class:`RolloutEnvironment`."""

    multi_turn = True

    def __init__(
        self, factory: Callable[[], Any], *, name: str = "custom", max_turns: int = 6
    ) -> None:
        self._factory = factory
        self.name = name
        self.max_turns = max_turns
        self.description = f"Custom environment factory ({name})"

    def tasks(self) -> list[EnvironmentTask]:
        return []

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        instance = self._factory()
        obs = ""
        reset_fn = getattr(instance, "reset", None)
        if callable(reset_fn):
            kwargs = (
                dict(task.metadata)
                if isinstance(task, EnvironmentTask)
                else {k: v for k, v in task.items() if k != "prompt"}
            )
            sig = inspect.signature(reset_fn)
            filtered = (
                kwargs
                if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                else {k: v for k, v in kwargs.items() if k in sig.parameters}
            )
            obs = str(reset_fn(**filtered) or "")
        return {"env": instance, "task": task, "initial_observation": obs, "turns": 0}

    def step(
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        from actuator.probes.envs.tool_call import parse_tool_calls

        state["turns"] += 1
        calls = list(tool_calls) if tool_calls else parse_tool_calls(response)
        if not calls or state["turns"] >= self.max_turns:
            return StepResult(observation="", reward=self.score(state, response), done=True)
        results = _dispatch_env_tool_calls(state["env"], calls, block_private=True)
        obs = "\n".join(
            f'<tool_response name="{r.name}">{r.content}</tool_response>' for r in results
        )
        return StepResult(observation=obs, reward=0.0, done=False, tool_results=results)

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        env = state.get("env") if isinstance(state, Mapping) else None
        if env is None:
            return math.nan
        getter = getattr(env, "get_reward", None)
        if callable(getter):
            val = (
                getter(completion_text(completion))
                if inspect.signature(getter).parameters
                else getter()
            )
            return math.nan if val is None else float(val)
        reward_attr = getattr(env, "reward", None)
        return float(reward_attr) if reward_attr is not None else math.nan

    def trl_environment_factory(self) -> Callable[[], Any]:
        return self._factory


def load_harbor_environment(
    spec: str, *, rows: Sequence[Mapping[str, Any]] | None = None, **kwargs: Any
) -> HarborEnvironmentAdapter:
    """Load a ``harbor:<path>`` folder into a unified :class:`HarborEnvironmentAdapter`."""
    folder = spec.removeprefix(HARBOR).strip() if spec.startswith(HARBOR) else spec.strip()
    if importlib.util.find_spec("harbor") is None:
        raise ActuatorRefusal(
            (
                "transform.environment: a Harbor task set requires the `harbor` package, "
                "which is not installed."
            )
        )
    if rows is not None:
        harbor_spec = task_set(folder, rows, agent=_task_env(), spec=_training_spec())
    else:
        from actuator.adapters.trl.harbor_native import HarborSpec

        harbor_spec = (_training_spec() or HarborSpec)(folder, agent=_task_env(), **kwargs)
    return HarborEnvironmentAdapter(harbor_spec, name=folder)


def resolve_environment(spec: str, **kwargs: Any) -> RolloutEnvironment:
    """Resolve any environment spec (``env:``, ``vf:``, ``harbor:``, ``openenv:``, or ``file.py:factory``)."""
    raw = (spec or "").strip()
    if raw.startswith(BUILTIN_ENV):
        from actuator.probes.envs import load_environment

        return load_environment(raw, **kwargs)
    if raw.startswith(VERIFIERS):
        return load_verifiers_environment(raw, **kwargs)
    if raw.startswith(HARBOR):
        return load_harbor_environment(raw, **kwargs)
    if raw.startswith(OPENENV):
        return load_openenv_environment(raw, **kwargs)
    return CallableEnvironmentAdapter(_function(raw, "transform.environment", {}), name=raw)


class HarborOpenEnvRolloutWorker:
    """In-process ``RolloutWorkerProtocol`` bridging ``HarborOpenEnvBridge`` into ``HarnessAsyncGRPOTrainer``."""

    def __init__(
        self,
        *,
        bridge: Any,
        task_dirs: Sequence[Path],
        targets: Sequence[Any],
        llm_url: str,
        base_model_name: str,
        num_generations: int = 4,
        seed: int = 0,
        vllm_lora_name: str | None = None,
        token_weight_mode: str = "uniform",
        efficiency_shaper: Any | None = None,
        family_tool_budgets: Mapping[str, float] | None = None,
        guard_enabled: bool = False,
        guard_plugins: Sequence[str] = (),
        health_monitor: Any | None = None,
        harness_patch_dir: Path | None = None,
        max_concurrent_containers: int | None = None,
        queue_maxsize: int = 64,
        fork_threshold_tokens: int = 8,
        graceful_abstention: bool = False,
    ) -> None:
        from actuator.adapters.trl.grpo_health import GrpoHealthMonitor

        if not task_dirs:
            raise ValueError("HarborOpenEnvRolloutWorker requires at least one task directory")
        if not targets:
            raise ValueError("HarborOpenEnvRolloutWorker requires at least one HarnessTarget")

        self.bridge = bridge
        self.task_dirs = [Path(p) for p in task_dirs]
        self.targets_by_name = {str(t.name): t for t in targets}
        self.harness_order = tuple(self.targets_by_name.keys())
        self.llm_url = str(llm_url).rstrip("/")
        self.base_model_name = str(base_model_name)
        self.num_generations = max(2, int(num_generations))
        self.seed = int(seed)
        self.token_weight_mode = token_weight_mode
        self.efficiency_shaper = efficiency_shaper
        self.family_tool_budgets = dict(family_tool_budgets or {})
        self.guard_enabled = bool(guard_enabled)
        self.guard_plugins = tuple(guard_plugins)
        self.health_monitor = health_monitor or GrpoHealthMonitor()
        self.harness_patch_dir = Path(harness_patch_dir) if harness_patch_dir else None
        self.max_concurrent_containers = (
            max(1, int(max_concurrent_containers))
            if max_concurrent_containers is not None
            else None
        )
        self.fork_threshold_tokens = max(1, int(fork_threshold_tokens))
        self.graceful_abstention = bool(graceful_abstention)

        if self.max_concurrent_containers is not None and hasattr(
            self.bridge, "_max_concurrent_containers"
        ):
            self.bridge._max_concurrent_containers = self.max_concurrent_containers
        if hasattr(self.bridge, "_on_rollout_complete"):
            prev_cb = getattr(self.bridge, "_on_rollout_complete", None)

            def _heartbeat_hook(res: Any, _prev: Any = prev_cb) -> None:
                self._emit_heartbeat(res)
                if callable(_prev):
                    _prev(res)

            self.bridge._on_rollout_complete = _heartbeat_hook

        self._loop_kwargs: dict[str, Any] = {
            "dataset_start_index": 0,
            **({"lora_name": str(vllm_lora_name)} if vllm_lora_name else {}),
        }
        self.token_allowance = SimpleNamespace(value=2**62)
        self.rollout_buffer: std_queue.Queue[Any] = std_queue.Queue(maxsize=max(4, queue_maxsize))
        self.metrics_queue: std_queue.Queue[dict[str, Any]] = std_queue.Queue()
        self._lock = threading.Lock()
        self._model_version = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._guard_server: Any = None
        self._last_heartbeat = 0.0
        self._fatal_error = None

    def _active_model_name(self) -> tuple[str, int]:
        with self._lock:
            ver = self._model_version
        lora_name = str(self._loop_kwargs.get("lora_name") or "").strip()
        return (
            (f"{lora_name}-v{ver}", ver) if (lora_name and ver > 0) else (self.base_model_name, ver)
        )

    def update_model_version(self, model_version: int) -> None:
        with self._lock:
            self._model_version = max(0, int(model_version))

    def guard_stats(self) -> dict[str, Any] | None:
        return self._guard_server.stats() if self._guard_server is not None else None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        reset_cancel = getattr(self.bridge, "reset_cancel", None)
        if callable(reset_cancel):
            reset_cancel()
        self._fatal_error = None
        self._last_heartbeat = time.monotonic()
        if self.guard_enabled and self._guard_server is None:
            from actuator.harness.guard_proxy import GuardProxyServer, ToolCallGuard

            server = GuardProxyServer(self.llm_url, guard=ToolCallGuard(plugins=self.guard_plugins))
            server.start()
            self._guard_server = server
        self._thread = threading.Thread(
            target=self._run_loop, name="actuator-harness-rollouts", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        for label, fn in (("request_cancel", getattr(self.bridge, "request_cancel", None)),):
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    logger.debug("Harbor bridge %s ignored error: %s", label, exc)
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=15.0)
        server = self._guard_server
        self._guard_server = None
        if server is not None:
            try:
                server.stop()
            except Exception as exc:
                logger.debug("GuardProxyServer stop ignored error: %s", exc)
        cleanup_active = getattr(self.bridge, "cleanup_active_batches", None)
        if callable(cleanup_active):
            try:
                cleanup_active()
            except Exception as exc:
                logger.debug("Harbor active batch cleanup ignored error: %s", exc)
            return
        run_id = getattr(self.bridge, "run_id", None)
        if run_id:
            try:
                from actuator.adapters.trl.harbor_openenv import cleanup_run_containers

                cleanup_run_containers(str(run_id))
            except Exception as exc:
                logger.debug("Harbor run container cleanup ignored error: %s", exc)

    def _emit_heartbeat(self, _result: Any = None) -> None:
        self._last_heartbeat = time.monotonic()

    def check_health(self, stale_after_s: float) -> None:
        if self._fatal_error is not None:
            raise RuntimeError(
                f"External harness rollout worker failed: {self._fatal_error}"
            ) from self._fatal_error
        if (
            self._thread is not None
            and not self._thread.is_alive()
            and not self._stop_event.is_set()
        ):
            raise RuntimeError("External harness rollout worker thread exited unexpectedly.")
        if (
            self._last_heartbeat > 0.0
            and stale_after_s > 0.0
            and (time.monotonic() - self._last_heartbeat) > stale_after_s
        ):
            raise TimeoutError(
                f"External harness rollout worker made no progress for >{stale_after_s:.0f}s."
            )

    def _build_batch(
        self, start_offset: int, group_seq: int
    ) -> tuple[list[tuple[int, Path, str, list[Any]]], list[Any], int]:
        from actuator.adapters.trl.harness_grpo import route_group_to_harness
        from actuator.harness.contracts import RolloutRequest

        max_groups = max(
            1, (self.max_concurrent_containers or self.num_generations) // self.num_generations
        )
        if self.rollout_buffer.maxsize > 0:
            free_slots = max(0, self.rollout_buffer.maxsize - self.rollout_buffer.qsize())
            groups_per_batch = min(max_groups, max(1, free_slots // self.num_generations))
        else:
            groups_per_batch = max_groups
        active_model, model_ver = self._active_model_name()
        guard_url = self._guard_server.url if self._guard_server is not None else None
        batch_groups = []
        batch_requests = []
        batch_harness = None
        for offset in range(groups_per_batch):
            cur_seq = group_seq + offset
            prompt_idx = start_offset + cur_seq
            task_dir = self.task_dirs[prompt_idx % len(self.task_dirs)]
            gid = f"g{prompt_idx}-{task_dir.name}"
            chosen = route_group_to_harness(gid, self.harness_order, seed=self.seed)
            if batch_harness is not None and chosen != batch_harness:
                break
            batch_harness = chosen
            target = self.targets_by_name[chosen]
            reqs = [
                RolloutRequest(
                    task_id=task_dir.name,
                    task_dir=task_dir,
                    harness=target,
                    llm_url=self.llm_url,
                    model_name=active_model,
                    group_id=gid,
                    attempt_idx=a,
                    harness_patch_dir=self.harness_patch_dir,
                    guard_url=guard_url,
                    seed=self.seed + prompt_idx * self.num_generations + a,
                    capture_tokens=True,
                )
                for a in range(self.num_generations)
            ]
            batch_groups.append((cur_seq, task_dir, gid, reqs))
            batch_requests.extend(reqs)
        return batch_groups, batch_requests, model_ver

    def _enqueue_sample(self, sample: Any) -> None:
        while not self._stop_event.is_set():
            try:
                self.rollout_buffer.put(sample, timeout=0.25)
                return
            except std_queue.Full:
                self._emit_heartbeat()

    def _process_group(
        self,
        cur_seq: int,
        task_dir: Path,
        gid: str,
        results: Sequence[Any],
        model_ver: int,
        trl_types: tuple[bool, Any, Any, Any, Any, Any],
    ) -> None:
        normalized, rewards, advantages, reward_mean, reward_std = (
            compute_harness_group_rewards_and_advantages(
                results,
                shaper_config=self.efficiency_shaper,
                token_weight_mode=self.token_weight_mode,
                family_tool_budget=self.family_tool_budgets.get(task_dir.name),
                graceful_abstention=self.graceful_abstention,
            )
        )
        annotated, logprobs_ok, dropped_lp, eligible_lp = audit_episode_logprobs(normalized)
        self.health_monitor.record_group(annotated)
        health = self.health_monitor.summary()
        metric_row: dict[str, Any] = {
            "harness/healthy": 1.0 if health["healthy"] else 0.0,
            "harness/zero_spread_rate": float(health["zero_spread_rate"]),
            "harness/verifier_error_rate": float(health["verifier_error_rate"]),
            "harness/guard_block_rate": float(health["guard_block_rate"]),
            "harness/turn_mismatch_rate": float(health["turn_mismatch_rate"]),
            "harness/compaction_rate": float(health["compaction_rate"]),
            **({"reward": float(reward_mean)} if math.isfinite(reward_mean) else {}),
            **({"reward_std": float(reward_std)} if math.isfinite(reward_std) else {}),
        }
        self.metrics_queue.put(metric_row)
        if eligible_lp > 0 and (dropped_lp / eligible_lp) > 0.5:
            raise RuntimeError(
                (
                    f"Dropped {dropped_lp}/{eligible_lp} ("
                    f"{100.0 * dropped_lp / eligible_lp:.1f}%) rollout episodes in group "
                    f"{gid!r} due to missing/mismatched per-token logprobs; refusing to "
                    "fabricate 0.0."
                )
            )
        for res, rew, adv, lp_ok in zip(annotated, rewards, advantages, logprobs_ok, strict=True):
            if self._stop_event.is_set():
                break
            if not (res.ok and res.infra_error is None and math.isfinite(rew) and lp_ok):
                continue
            for sample in _build_harness_samples(
                res,
                group_id_str=gid,
                cur_group_seq=cur_seq,
                rew=rew,
                adv=adv,
                reward_std=reward_std,
                model_ver=model_ver,
                fork_threshold_tokens=self.fork_threshold_tokens,
                trl_types=trl_types,
            ):
                self._enqueue_sample(sample)

    def _run_loop(self) -> None:
        trl_types = _load_trl_rollout_types()
        start_offset = max(0, int(self._loop_kwargs.get("dataset_start_index") or 0))
        group_seq = 0
        try:
            while not self._stop_event.is_set():
                batch_groups, batch_requests, model_ver = self._build_batch(start_offset, group_seq)
                all_results = self.bridge.run_rollouts(batch_requests)
                if self._stop_event.is_set():
                    break
                self._emit_heartbeat()
                by_group = _partition_batch_results(batch_groups, batch_requests, all_results)
                for cur_seq, task_dir, gid, _ in batch_groups:
                    if self._stop_event.is_set():
                        break
                    self._process_group(cur_seq, task_dir, gid, by_group[gid], model_ver, trl_types)
                group_seq += len(batch_groups)
        except BaseException as exc:
            if not self._stop_event.is_set():
                self._fatal_error = exc
                logger.exception("HarborOpenEnvRolloutWorker crashed")
