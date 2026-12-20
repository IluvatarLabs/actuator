"""Tools and environments for GRPO: TRL's ``tools=`` and ``environment_factory=``, from the user's
own files or from a container task set.

``transform.tools: "<file.py>:<fn>,..."`` names Python functions the model may call while it
writes an answer; ``transform.environment: "<file.py>:<factory>"`` names a callable that
returns an environment, an object whose public methods are its tools, with a ``reset`` that
starts each episode and, optionally, a ``get_reward`` that scores it. Both are handed to TRL
1.14.2's ``GRPOTrainer`` as they are (``grpo_trainer.py:255-286``, ``:322-324``), which runs
the tool-calling loop, one environment instance per answer. Nothing here runs a tool.

The files follow the rule for a reward file (:mod:`actuator.probes.reward`):
read without running before it is loaded (``reward._file_problem``), run by the ``importlib``
documentation's recipe for a source file, a relative path resolving from the directory
actuator runs in. Each refusal names the key, what is wrong and the fix.

**A container task set** (``transform.environment: harbor:<task set>``) uses Actuator's native
Harbor integration (:mod:`actuator.adapters.trl.harbor_native`): one ``HarborSpec`` over the tasks
(:func:`task_set`), whose three properties are GRPO's dataset, its environment factory and its
reward; each task is a folder with an instruction, a container and tests, played by Actuator's
built-in bash agent in Docker, and its tests are its reward. Its tasks are the data, so the data
step splits them and the verdict plays the unseen ones once each through TRL's own GRPO evaluation
(:func:`play`), with the settings training plays them with (:func:`play_settings`). Nothing here
plays a rollout, starts a container or installs anything. A task whose container cannot be
started, or which cannot be scored, fails its own answer and the run goes on (:func:`_task_env`):
in training that answer trains nothing, is counted for the receipt (:func:`unscored`), and a first
step with no answer scored refuses the run (:func:`_training_spec`); in a measurement that task
is left out of the comparison for both models, and a measurement that could play no task refuses
the run (:func:`play`). ``HarborEnv`` stops a task's container when its environment starts the
next task; every container a run's tasks were played in is removed by the process that launched
the run once the process that played them has ended, however it ended, found by Docker's own
record of the run's task folder (``cli/launch.task_folder``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import importlib
import importlib.util
import hashlib
import inspect
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl.openenv import (
    OPENENV,
    OpenEnvAdapter,
    load_openenv_environment,
    openenv_unavailable,
)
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

VERIFIERS = "vf:"
"""Prefix for Prime Intellect ``verifiers``-compatible environments (``vf:<package_or_name>``)."""

BUILTIN_ENV = "env:"
"""Prefix for Actuator's built-in zero-config RL environments (``env:<name>``)."""

_VERIFIERS_ROOT = "verifiers"
"""Optional third-party package name for Prime Intellect's ``verifiers`` ecosystem."""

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
    "audit_episode_logprobs",
    "build_harness_targets",
    "compute_harness_group_rewards_and_advantages",
    "harness_names",
    "load_harbor_environment",
    "load_openenv_environment",
    "load_verifiers_environment",
    "external_agent_unavailable",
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


def trainer_kwargs(recipe: ApplianceRecipe, tokenizer: Any) -> dict[str, Any]:
    """``GRPOTrainer``'s ``tools`` and ``environment_factory`` for the recipe's
    ``transform.tools`` and ``transform.environment``; empty when it names neither. A container
    task set's environment factory comes from its spec, with its dataset and its reward, where
    GRPO's trainer is built (``methods.build_method_trainer``); here only the tools beside it.

    Refused in a plain sentence where TRL would raise from inside the trainer: a model whose
    chat template cannot show a tool call (TRL's own ``supports_tool_calling``,
    ``chat_template_utils.py:759``, which ``grpo_trainer.py:623-636`` requires), and a tool
    transformers cannot describe to the model, since the schema it shows the model is read
    from each tool's type hints and docstring (``transformers.utils.get_json_schema``, 5.15
    ``utils/chat_template_utils.py:246``)."""
    tools_spec, environment_spec = recipe.transform.tools, recipe.transform.environment
    if tools_spec is None and environment_spec is None:
        return {}
    if tools_spec is None and trains_on_managed_env(recipe):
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
            f"{key}: this model's chat template cannot show a tool call and its result, so the "
            f"model could not use its tools. Train a model whose chat template supports tools, "
            f"or remove {key}. Nothing was trained."
        )
    modules: dict[Any, Any] = {}
    out: dict[str, Any] = {}
    if tools_spec is not None:
        tools = [_function(entry, "transform.tools", modules) for entry in tools_spec.split(",")]
        for tool in tools:
            try:
                get_json_schema(tool)
            except (DocstringParsingException, TypeHintParsingException) as exc:
                raise FlowError(
                    f"transform.tools: {tool.__name__} cannot be described to the model as a "
                    f"tool ({exc}). Give each argument a type hint and the function a docstring "
                    f"with an Args: section, then run again. Nothing was trained."
                ) from None
        out["tools"] = tools
    if environment_spec is not None and not trains_on_managed_env(recipe):
        out["environment_factory"] = _function(environment_spec, "transform.environment", modules)
    return out


def _function(entry: str, key: str, modules: dict[Any, Any]) -> Any:
    """The function ``<file.py>:<name>`` names, each file run once however many entries name
    it, as :func:`actuator.probes.reward.reward_functions` runs a reward file."""
    from actuator.probes.reward import _run_file

    path, name = _file(entry, key)
    if path not in modules:
        modules[path] = _run_file(path)
    return getattr(modules[path], name)


def _file(entry: str, key: str) -> tuple[Path, str]:
    """``(the file, the function)`` an entry ``<file.py>:<name>`` names, the file resolved,
    refused in a plain sentence where the file cannot supply the function, read without running
    it (``reward._file_problem``)."""
    from actuator.probes.reward import _file_entry, _file_problem
    from actuator.recipes.pipeline import FlowError

    entry = entry.strip()
    found = _file_entry(entry)
    if found is None:
        raise FlowError(
            f"{key}: {entry!r} is not a function in a Python file. Name it as "
            f"path/to/file.py:function. Nothing was trained."
        )
    problem = _file_problem(*found, key=key)
    if problem is not None:
        raise FlowError(f"{problem} Nothing was trained.")
    return found[0].resolve(), found[1]


def trains_on_tasks(recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's ``transform.environment`` is a container task set
    (``harbor:<task set>``, ``actuator.recipes.schema.HARBOR``)."""
    environment = recipe.transform.environment
    return environment is not None and environment.startswith(HARBOR)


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


def trains_on_harness(recipe: Any) -> bool:
    """Whether ``recipe`` opts into loop-owning external harness mode (``transform.harness``)."""
    return bool(harness_names(recipe))


def trains_on_verifiers(recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's ``transform.environment`` is a ``verifiers`` environment (``vf:<name>``)."""
    environment = recipe.transform.environment
    return environment is not None and environment.startswith(VERIFIERS)


def trains_on_builtin_env(recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's ``transform.environment`` is a built-in environment (``env:<name>``)."""
    environment = recipe.transform.environment
    return environment is not None and environment.startswith(BUILTIN_ENV)


def trains_on_openenv(recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's ``transform.environment`` is an OpenEnv environment (``openenv:...``)."""
    environment = recipe.transform.environment
    return environment is not None and environment.startswith(OPENENV)


def trains_on_managed_env(recipe: ApplianceRecipe) -> bool:
    """Whether ``transform.environment`` names a managed environment (``harbor:``, ``vf:``, ``env:``,
    or ``openenv:``) or ``transform.external_agent`` names an agent's tasks: either brings its own
    tasks and reward."""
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
    """TRL's ``HarborSpec`` over exactly the tasks ``rows`` name (each row's ``task_index``), in
    the folder of tasks ``tasks`` (the split record's ``tasks``).

    The spec is given the folder and the rows' indices (``indices``, ``_spec.py:130-133``, which
    selects those tasks from the folder's sorted list and gives each row that index as its
    ``task_index``, ``:174-175``, ``:195-196``) and nothing else, so TRL's own agent and
    environment type play it (``bash`` in ``docker``, ``:138-147``); training and :func:`play`
    give it their subclass of that agent (``agent``, the spec's hook for one, ``:122-125``;
    :func:`_task_env`), and training its subclass of the spec (``spec``,
    :func:`_training_spec`). The folder is the one the
    data step read the tasks from, a task set's Hub snapshot at the commit it resolved or the
    user's folder, so the spec downloads nothing (``:160-171``).

    **The contract of a task set**, which the data step, the recipe, the trainer and the verdict
    rely on:

    - A task's row is ``{"task_index": int, "task": str}``: ``task_index`` is the task's position
      in the task set's sorted list, the column ``HarborSpec`` itself builds; ``task`` is the task
      folder's name, for a reader.
    - The shape's name, in the split record and in the held-out plan, is ``tasks``; it is trained
      by ``grpo`` only.
    - The split record (``split.json``, ``actuator.data.rows.write_split``) of a task set holds,
      beside what it holds for rows, ``tasks`` (the absolute path of the folder this spec is
      given), ``content`` (the SHA-256 of the listed tasks' files) and ``source.path``,
      ``harbor:<Hub id>@<commit>`` or ``harbor:<absolute folder>``.
    - The held-out plan of a task set (``actuator.eval.heldout.plan``) holds ``"shape":
      "tasks"``, ``rows`` (the unseen tasks' rows), ``tasks``, ``content`` and ``settings``
      (:func:`play_settings`). Everything :func:`play` reads is in the plan, and the plan is in
      the kept measurement's key, ``content`` with it, so a kept reward is never read for other
      tasks, other bytes, other settings or other releases of the libraries that play them. The
      task set's files are not hashed again each time they are read: a Hub task set is fixed at
      its pinned commit, and a local folder edited while a run plays it is a change no
      competitor guards either (TRL's task route and Prime Intellect's environments read their
      tasks as they are).
    - The held-out check names what it measured for the shape ``tasks`` ``task_reward``.
    - ``actuator train harbor:<task set>`` hands the source to the data step's entry for a source
      that is not a file here (``actuator.data.rows.hub_validated``), which gives the task set's
      rows; there is no other entry.
    - One task set, named twice, is one: ``transform.environment`` and the split record's
      ``source.path`` are equal, character for character, or the run is refused before the
      model is loaded (:func:`task_set_unavailable`)."""
    from actuator.adapters.trl.harbor_native import HarborSpec

    indices = [int(row["task_index"]) for row in rows]
    return (spec or HarborSpec)(str(tasks), agent=agent, indices=indices)


def _task_name(environment: Any) -> str | None:
    """The name of the task folder ``environment`` (a ``HarborEnv``) last started, as each row's
    ``task`` names it (:func:`task_set`), from harbor's own ``Task.task_dir``
    (0.25.0 ``models/task/task.py:271-273``); ``None`` before its first start."""
    task = getattr(environment, "_task", None)
    return None if task is None else Path(task.task_dir).name


def _split_tasks(recipe: ApplianceRecipe, part: str) -> Any:
    """:func:`task_set` over the tasks of the split part ``part`` (``train`` or ``dev``) of the
    split the recipe trains on, as the data step reads it back (``actuator.data.rows.validate``:
    the part's rows and the record's ``tasks``), played in :func:`_task_env` and rewarded by
    :func:`_training_spec`'s reward."""
    from actuator.data.rows import split_parts, validate

    read = validate(split_parts(recipe.transform.dataset)[part])
    return task_set(read.tasks, read.rows, agent=_task_env(), spec=_training_spec())


def _failure(task: str | None, exc: BaseException, stage: str) -> tuple[str, str]:
    """``(what happened, what to do)``, each a clause, for task ``task``'s failure ``exc``, raised
    through Harbor (:func:`_from_container`) while its container was ``stage`` (``started`` or
    ``scored``). Whose failure it was is Harbor's own table's word
    (``harbor/models/trial/error_policy.py``, ``policy_for`` by the exception's class name,
    ``:137-138``): the verifier's (``VERIFIER_FAILED``, ``:123-128``: its tests wrote no reward
    file, an empty one or one that does not parse, or timed out) is said as the task's tests
    failing to give it a reward; an environment variable the task takes from this computer that
    is not set here (:func:`_missing_variable`) is named; any other is the container's, said with
    Docker and the task's build."""
    from harbor.models.trial.error_policy import FailureCause, policy_for

    reason = str(exc).strip()
    failed = type(exc).__name__ + (": " + reason.splitlines()[0] if reason else "")
    variable = _missing_variable(exc)
    if variable is not None:
        what = (
            f"task {task} takes the environment variable {variable} from this computer (its "
            f"task.toml), where it is not set"
        )
        do = (
            f"set {variable} where you run actuator, if you trust the task set's containers with "
            f"its value, or train on a task set that does not ask for it"
        )
        return what, do
    if policy_for(type(exc).__name__).cause is FailureCause.VERIFIER_FAILED:
        what = (
            f"task {task} was played, and its verifier (the task's own tests) gave it no reward "
            f"({failed})"
        )
        return what, "check that the task's tests write its reward, or leave it out of the set"
    return (
        f"task {task} could not be {stage} in its container ({failed})",
        "check that Docker is running and that the task's container builds",
    )


def _capital(clause: str) -> str:
    return clause[:1].upper() + clause[1:]


def _causes(causes: Mapping[str, int]) -> str:
    """Failures by the exception's class, as Harbor's job result counts them
    (``models/job/result.py:152-157``): ``RuntimeError 11, VerifierTimeoutError 1``."""
    return ", ".join(f"{name} {count}" for name, count in sorted(causes.items()))


@functools.cache
def _task_env() -> type:
    """The environment a task is played in, in training and in :func:`play`: Actuator's native
    :class:`~actuator.adapters.trl.harbor_native.HarborBashEnv` (the spec's ``agent="bash"``),
    but that a task whose container cannot be started, or which cannot be scored, fails its own
    answer and not the run.

    Container failures raise directly from ``reset`` and ``reward``, so one failing task
    would abort the whole run. Instead, this wrapper isolates container failures per rollout by
    returning ``NaN`` (which GRPO treats as an unscored completion, excluded from group baseline
    and advantage calculation), stops the failed container immediately, logs one warning in
    ``training.log``, and records ``failed`` for run-level counts (:func:`_training_spec`,
    :func:`unscored`) and :func:`play`.

    Only a failure raised through Harbor counts (:func:`_from_container`); anything else rises as
    it is. A tool's failure inside a running task is TRL's already: it is the tool call's result
    (``grpo_trainer.py:2056-2066``)."""
    import math

    from actuator.adapters.trl.harbor_native import HarborBashEnv

    class TaskEnv(HarborBashEnv):
        failure: Exception | None = None
        failed: tuple[str, str] | None = None  # _failure's (what happened, what to do)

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
            self.failure, self.failed = exc, _failure(task, exc, stage)
            try:
                self._run(self._stop())
            except Exception as error:  # noqa: BLE001 - as Harbor's trial (trial.py:2054-2060)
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


@functools.cache
def _training_spec() -> type:
    """Actuator's native ``HarborSpec`` with its reward (:func:`_task_env`'s NaN for a
    failed answer) counted for the receipt (:func:`unscored`), and checked once, on the first
    batch of answers the run plays: where not one of them could be scored, the run is refused
    there, naming the first failure and what to do, rather than training on nothing and finding
    it at the end. Later batches whose answers all fail continue and are counted, since a
    registry or container can fail transiently."""
    from actuator.adapters.trl.harbor_native import HarborSpec

    class TrainingTasks(HarborSpec):
        @functools.cached_property
        def reward_funcs(self) -> Any:
            return _counted(HarborSpec.reward_funcs.fget(self))

    return TrainingTasks


UNSCORED_SHARE = "frac_answers_unscored"
"""The share of a batch's answers whose task failed, logged through TRL's ``log_metric`` so
each progress row's ``extra`` carries the unscored fraction for ``cli/live.ProgressView`` to
surface as a mid-run warning whenever non-zero."""


def _counted(reward: Any) -> Any:
    """``reward`` counting the answers it is asked to score and, by the failure's class, those
    it could not (:func:`_training_spec`), on its own attributes ``task_answers`` and
    ``task_causes``, this process's share, and logging each batch's share not scored
    (:data:`UNSCORED_SHARE`)."""
    import math
    from collections import Counter

    from actuator.errors import ActuatorRefusal

    @functools.wraps(reward)
    def counted(*, environments: Any = None, **kwargs: Any) -> list[float]:
        values = reward(environments=environments, **kwargs)
        failed = [
            env
            for env, value in zip(environments or (), values, strict=False)
            if math.isnan(value) and getattr(env, "failure", None) is not None
        ]
        causes = Counter(type(env.failure).__name__ for env in failed)
        log_metric = kwargs.get("log_metric")
        if log_metric is not None and values:  # every batch, so a window's mean is its share
            log_metric(UNSCORED_SHARE, len(failed) / len(values))
        first = counted.task_answers == 0
        counted.task_answers += len(values)
        counted.task_causes.update(causes)
        if first:
            parts = _gathered([len(values), dict(causes), failed[0].failed if failed else None])
            played = sum(part[0] for part in parts)
            together: Counter[str] = Counter()
            for part in parts:
                together.update(part[1])
            if played and sum(together.values()) == played:
                what, do = next(part[2] for part in parts if part[2] is not None)
                raise ActuatorRefusal(
                    f"No answer of training's first step could be scored, so training stopped "
                    f"before it learned from nothing: {what}; all {played} of its answers "
                    f"failed ({_causes(together)}). {_capital(do)}, then run again; training's "
                    f"output names each failure (the run's training.log, or the terminal with -v)."
                )
        return values

    counted.task_answers = 0
    counted.task_causes = Counter()
    return counted


class _RecordsUnscored:
    """An environment's reward function that remembers which answers of its last call it could
    not score, for :func:`unscored_follows_environment`. Every other attribute (``__name__``,
    ``task_answers``, ``task_causes``) is the wrapped function's."""

    def __init__(self, reward: Callable[..., list[float]]) -> None:
        self._reward = reward
        self.last_unscored: list[bool] | None = None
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
    """``[environment_reward, *extra]`` where an extra reward gives NaN for every answer the
    environment could not score.

    TRL sums the reward functions that scored an answer and calls it unscorable only when none
    did (``nansum``, ``grpo_trainer.py``), so an environment that failed on an answer would leave
    that answer rewarded by the extras alone and compared in its group against answers given
    both. The environment's function is called first (TRL calls synchronous functions in order
    and gathers asynchronous ones after), so each extra reads which answers of this batch it left
    unscored."""
    recorder = _RecordsUnscored(environment_reward)

    def gated(fn: Callable[..., Any]) -> Callable[..., Any]:
        def mask(values: Sequence[Any]) -> list[Any]:
            unscored = recorder.last_unscored
            if unscored is None or len(unscored) != len(values):
                return list(values)
            return [math.nan if skip else value for skip, value in zip(unscored, values, strict=True)]

        if inspect.iscoroutinefunction(fn):

            async def gated_async(*args: Any, **kwargs: Any) -> list[Any]:
                return mask(await fn(*args, **kwargs))

            wrapper: Callable[..., Any] = gated_async
        else:

            def gated_sync(*args: Any, **kwargs: Any) -> list[Any]:
                return mask(fn(*args, **kwargs))

            wrapper = gated_sync
        wrapper.__name__ = getattr(fn, "__name__", "reward")
        return wrapper

    return [recorder, *(gated(fn) for fn in extra)]


def _gathered(part: Any) -> list[Any]:
    """``part`` from every process of the run, in rank order (accelerate's ``gather_object``);
    ``[part]`` in a run of one process. Every process must ask."""
    from accelerate import PartialState

    if PartialState().num_processes == 1:
        return [part]
    from accelerate.utils import gather_object

    return gather_object([part])


def unscored(trainer: Any) -> dict[str, Any]:
    """For the receipt's ``training`` block of a run on a container task set
    (:func:`_training_spec`'s reward among ``trainer.reward_funcs``): ``answers``, every answer
    the reward was asked to score while the run trained (``training.select_best``'s evaluations
    of the development tasks included), ``answers_unscored``, those that could not be scored
    because their task failed (:func:`_task_env`), which trained nothing, and ``unscored_causes``,
    those by the failure's class, as Harbor's job result counts its errored trials
    (``models/job/result.py:17-30``, ``:152-157``); a run with none says 0 and ``{}``. Summed over
    the run's processes, so every process asks (``read_back`` runs on each, ``flows.finish``).
    ``{}`` for any other run."""
    from collections import Counter

    counted = next(
        (func for func in getattr(trainer, "reward_funcs", ()) if hasattr(func, "task_causes")),
        None,
    )
    if counted is None:
        return {}
    parts = _gathered([counted.task_answers, dict(counted.task_causes)])
    causes: Counter[str] = Counter()
    for _answers, part in parts:
        causes.update(part)
    return {
        "answers": sum(answers for answers, _part in parts),
        "answers_unscored": sum(causes.values()),
        "unscored_causes": dict(sorted(causes.items())),
    }


def train_tasks(recipe: ApplianceRecipe) -> tuple[Any, Any]:
    """``(the spec of the tasks trained on, the dataset of the development tasks or None)`` for a
    recipe that trains on a container task set: the first is the one spec whose dataset,
    environment factory and reward GRPO's trainer is given; the second is the development
    part's dataset, which ``training.select_best`` evaluates each epoch, else ``None``."""
    if recipe.transform.dataset is None:
        return load_harbor_environment(str(recipe.transform.environment)).spec, None
    trained = _split_tasks(recipe, "train")
    if not recipe.trainer_settings.select_best:
        return trained, None
    return trained, _split_tasks(recipe, "dev").train_dataset


def task_set_unavailable(recipe: ApplianceRecipe) -> str | None:
    """Why the recipe's container task set or OpenEnv target cannot be trained here, before
    anything is spent, or ``None`` (and ``None`` for a recipe that names none): ``transform.dataset``
    is not the split of a task set the data step wrote, or that split was made from another task
    set than the one ``transform.environment`` names (the part read back names it,
    ``Validated.path``; the receipt names the environment and training plays the split, so they
    must be one); the ``harbor`` package is not installed (the installer's ``--with-harbor``);
    ``docker`` is not on the path; a task takes an environment variable from this computer that
    is not set here (:func:`_variables_unset`); or an ``openenv:`` target is invalid or missing
    its optional transport dependencies. Each is one plain sentence that names what is missing and
    the fix; the caller ends it. Nothing is installed or started. Whether the model can play a
    task's tools is :func:`tools_unavailable`'s, asked of every run that plays tools. An agent
    program's tasks (``transform.external_agent``) are :func:`external_agent_unavailable`'s."""
    if recipe.transform.external_agent is not None:
        return external_agent_unavailable(recipe)
    if trains_on_openenv(recipe):
        return openenv_unavailable(str(recipe.transform.environment))
    if not trains_on_tasks(recipe):
        return None
    import importlib.util
    import shutil

    from actuator.data.rows import split_parts, validate

    environment, dataset = recipe.transform.environment, recipe.transform.dataset
    parts = split_parts(dataset) if dataset else None
    read = None if parts is None else validate(parts["train"])
    if dataset is not None:
        if read is None or read.shape != "tasks":
            return (
                f"transform.environment: {environment} plays a container task set, and "
                f"transform.dataset ({dataset}) is not the split of a task set the data step wrote. "
                f"Run actuator train {environment}, which writes the split and the recipe together."
            )
        # A task set's part read back names the task set it was split from, its record's
        # source.path, not its file (actuator.data.rows.validate).
        source = str(read.path)
        if source != environment:
            return (
                f"transform.environment names the task set {environment}, and the split in "
                f"transform.dataset was made from {source}, so training would play one task set "
                f"and the receipt name another. Run actuator train {environment}, which writes the "
                f"split and the recipe together, or set transform.environment: {source}."
            )
    if importlib.util.find_spec("harbor") is None:
        from actuator.errors import install_command

        if trains_on_harness(recipe):
            return (
                "transform.harness: external harness task sets require the harbor and openenv "
                "packages (Python 3.12 or newer): "
                f"{install_command('harness')}."
            )
        return (
            "transform.environment: a container task set is played by the harbor package, "
            "which is not installed here. It runs on Linux, with Python 3.12 or newer: "
            f"{install_command('harbor')}."
        )
    if trains_on_harness(recipe) and importlib.util.find_spec("openenv") is None:
        from actuator.errors import install_command

        return (
            "transform.harness: loop-owning external harness rollouts require the openenv "
            f"package (Python 3.12 or newer): {install_command('harness')}."
        )
    if shutil.which("docker") is None:
        return (
            "transform.environment: each task of a container task set runs in a Docker "
            "container, and docker is not on this computer's PATH. Install Docker and start "
            "it, then run again."
        )
    if parts is None or read is None:
        return None
    return _variables_unset(recipe, parts, read)


def _variables_unset(
    recipe: ApplianceRecipe, parts: Mapping[str, Path], trained: Any
) -> str | None:
    """The sentence naming each environment variable a task of the run takes from this computer
    (``${NAME}`` in its ``task.toml``) that is not set here, or ``None``: what Harbor would raise
    for while the task is played (:func:`_missing_variable`), asked before anything is spent.
    ``parts`` are the split's files and ``trained`` its training part, read back.

    Asked as Harbor asks before it launches a job (0.25.0 ``hosted/preflight.py:55-69``): the
    task's config read by Harbor's own ``TaskConfig``, and Harbor's ``get_required_host_vars`` over
    each table of variables, one with a default (``${NAME:-default}``) required of no one. Set is
    Harbor's own test, the name being in the environment (``resolve_env_vars``,
    ``utils/env.py:186``); no value is read. The tables are the two TRL's play resolves,
    ``[environment.env]`` (``_env.py:109-117``) and ``[verifier.env]`` (``:173-179``): TRL plays a
    task as one step, so the verifiers of a task's own steps, which Harbor asks about too, take
    nothing here. The tasks are those the run plays: the ones trained on, the development tasks
    ``training.select_best`` evaluates, and the unseen ones measured
    (``actuator.eval.heldout.unseen``; none where the split holds none back)."""
    import os

    from harbor.models.task.config import TaskConfig
    from harbor.models.task.paths import TaskPaths
    from harbor.utils.env import get_required_host_vars

    from actuator.data.rows import validate
    from actuator.eval.heldout import unseen

    played = list(trained.rows)
    if recipe.trainer_settings.select_best and "dev" in parts:
        played += validate(parts["dev"]).rows
    measured = unseen(recipe.transform.dataset)  # None: the split holds no task back
    played += measured[1] if measured is not None else []
    unset: dict[str, list[str]] = {}
    for folder in map(Path, task_set(trained.tasks, played).train_dataset["task_dir"]):
        try:
            config = TaskConfig.model_validate_toml(
                TaskPaths(folder).config_path.read_text(encoding="utf-8")
            )
        except ValueError as exc:
            # Not UTF-8, not TOML, or not Harbor's schema, by its class alone: the text of the
            # last two can quote the file (a table's name, a value).
            return (
                f"transform.environment: Harbor cannot read the task.toml of task {folder.name} "
                f"({type(exc).__name__}). Correct it, or train on another task set."
            )
        taken = {
            name
            for table in (config.environment.env, config.verifier.env)
            for name, default in get_required_host_vars(table)
            if default is None and name not in os.environ
        }
        for name in sorted(taken):
            unset.setdefault(name, []).append(folder.name)
    if not unset:
        return None
    asked = "; ".join(f"{name} ({_names(tasks)})" for name, tasks in unset.items())
    return (
        f"transform.environment: tasks of {recipe.transform.environment} take environment "
        f"variables from this computer that are not set here, each named with the tasks whose "
        f"task.toml takes it: {asked}. Set each where you run actuator, if you trust the task "
        f"set's containers with its value, and run again, or train on a task set that does not "
        f"ask for it."
    )


def tools_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Why the model cannot play the run's tools, before the original is measured or any card is
    used, or ``None`` (and ``None`` for a run with no ``transform.tools`` and no
    ``transform.environment``, a container task set's included). TRL's own two checks of a run
    that plays tools, asked of TRL on the run's own tokenizer (``appliance._tokenizer``, which
    carries ``training.chat_template``'s template from the start), each one plain sentence the
    caller ends:
    - its chat template cannot show a tool call and its result, which TRL requires of tools and
      an environment (``supports_tool_calling``, ``grpo_trainer.py:623-636``);
    - TRL cannot read the model's tool calls back. Where a run plays tools, TRL's GRPO trainer
      sets the tokenizer's response template with its own ``add_response_schema`` unless the
      tokenizer has one (``grpo_trainer.py:741-747``), and that function knows a chat template
      only by equality with the ones it lists, and raises for any other
      (``chat_template_utils.py:656-740``). Asked the same way here, on a tokenizer loaded for
      the question; otherwise the raise comes while the original is measured on a task set, or
      when the trainer is built. The fixes are the ones that already exist: a checkpoint whose
      template TRL knows, cloned by ``training.chat_template`` or trained as the model.
    Actuator writes no schema and matches no template."""
    tools, environment = recipe.transform.tools, recipe.transform.environment
    if tools is None and environment is None:
        return None
    if tools is None and environment is not None and environment.startswith(BUILTIN_ENV):
        from actuator.probes.envs import load_environment

        env = load_environment(environment)
        if not env.tools_schema:
            return None
    if tools is None and environment is not None and environment.startswith(VERIFIERS):
        return None
    if tools is None and (
        trains_on_harness(recipe)
        or (
            environment is not None
            and environment.startswith(OPENENV)
            and recipe.trainer_settings.vllm_mode == "async"
        )
    ):
        return None
    from trl.chat_template_utils import add_response_schema, supports_tool_calling

    from actuator.adapters.trl.appliance import _tokenizer

    key = "transform.tools" if tools is not None else "transform.environment"
    model = recipe.tokenizer or recipe.model
    cloned = recipe.trainer_settings.chat_template
    # The template TRL is asked about: the model's own, or the one cloned onto it (_tokenizer).
    judged = (
        f"{model}'s chat template"
        if cloned is None
        else f"the chat template cloned from {cloned} (training.chat_template)"
    )
    from actuator.recipes.schema import is_gguf_source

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
            f"{key}: {judged} cannot show a tool call and its result, so the model could not use "
            f"its tools. Train a model whose chat template supports tools."
        )
    readable = ("response_template", "response_schema")  # TRL's own test of one set already
    if all(getattr(tokenizer, name, None) is None for name in readable):
        try:
            add_response_schema(tokenizer)
        except ValueError:
            return (
                f"{key}: TRL cannot read the tool calls of {model}: {judged} is not one TRL knows "
                f"how to parse. Set training.chat_template to a checkpoint whose chat "
                f"template TRL knows (often the original publisher's), or train that checkpoint "
                f"as the model."
            )
    return None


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
"""The fields of TRL 1.14.2's ``GRPOConfig`` that shape how a task is played, each read by the
trainer where it generates and calls tools (``grpo_trainer.py:762-791``): the completion's
length and how it is sampled (the sampling settings and ``generation_kwargs``), the chat
template's arguments (``:769``), how many tool-calling turns a rollout may take (``:765-767``),
transformers' generation route and its cache, the padding of the prompts (``:791``), how many
tasks are played together (``per_device_eval_batch_size``, which TRL's evaluation batches by),
the precision the trainer computes in and its device (``use_cpu``, which transformers' Trainer
places the model by, as training's arguments set it for a run on the CPU), and the seed, which
seeds the trainer and orders the tasks (``:1279-1285``). What changes no reward is left out: the learning rate, the step count,
the loss and the run's folder."""


def play_settings(recipe: ApplianceRecipe) -> dict[str, Any]:
    """What :func:`play` needs of ``recipe`` to play a task as the recipe's training plays it,
    and the installed versions of the libraries that play it: plain values only, so that it can
    be written into the held-out plan and be part of the kept measurement's key.

    ``config``: each field of :data:`_PLAYED` as GRPO's config is built for training
    (``appliance.trainer_arguments`` and the completion's length, as
    ``methods.build_method_trainer`` builds it), else TRL's own default for it, read off the
    config's dataclass fields. ``tools``: the tools the recipe offers beside the task set
    (``transform.tools``), each entry with the SHA-256 of its file, so a changed tool is a
    changed measurement. ``versions``: TRL's and Harbor's (torch and transformers are in the key
    beside the plan). The answers are generated with transformers, never vLLM, whatever training
    used: :func:`play` measures the model object it is handed, in the measuring process, where no
    vLLM server runs and colocated vLLM would reload the model by name; so vLLM's settings and
    version change no reward of the verdict and are not here."""
    from dataclasses import fields
    from importlib.metadata import version

    from trl import GRPOConfig

    from actuator.adapters.trl.appliance import trainer_arguments
    from actuator.audit.evidence import digest_file

    arguments = {
        **trainer_arguments(recipe, "", recipe.budget.steps),
        "max_completion_length": recipe.trainer_settings.max_length,
    }
    defaults = {field.name: field.default for field in fields(GRPOConfig)}
    tools = recipe.transform.tools
    return {
        "config": {name: arguments.get(name, defaults[name]) for name in _PLAYED},
        "tools": [
            {"entry": entry.strip(), "sha256": digest_file(_file(entry, "transform.tools")[0])}
            for entry in (tools.split(",") if tools else ())
        ],
        "versions": {name: version(name) for name in ("trl", "harbor")},
    }


def play(plan: Mapping[str, Any], model: Any, processor: Any) -> list[float | None]:
    """Each task of ``plan`` (the held-out plan of a task set: its ``rows``, its ``tasks`` folder
    and its ``settings``, :func:`play_settings`) played once by ``model`` in its container,
    through TRL's own GRPO evaluation: one reward per row, in the rows' order, ``None`` for a task
    that could not be played. No reward is made up for one: the held-out comparison leaves a row
    that either model has no value for out for both and counts it in its words
    (``actuator.eval.heldout.paired``), as Harbor's job goes on past a failed trial and counts it
    (``trial/queue.py:197-235``, ``models/job/result.py:152-157``).

    The trainer is TRL's ``GRPOTrainer`` built with the spec (:func:`task_set`) and no training
    dataset, which TRL takes when an environment owns the data (``grpo_trainer.py:861-880``);
    its evaluation plays the same generate-and-score loop as training (``:2387-2391``,
    ``:3365-3371``), each task ``num_generations_eval`` times, set to once (``:768``,
    ``:1279-1285``), with the plan's settings and tools. TRL reports a mean, so each task's
    reward is read through the reward function it calls, which it hands each rollout's own
    columns and live environment (``_calculate_rewards``, ``:1674-1728``): the spec's reward,
    wrapped to keep what it returns for each ``task_index`` (:func:`_recorded`), TRL's public
    contract for a reward function and nothing of the trainer's own.

    TRL hands a tool call's error to the model as its result (``:2056-2066``), which is part of
    play. A task whose container cannot be started, or which cannot be scored, is played in
    :func:`_task_env`, which fails that task alone: its reward is NaN, and the warning names the
    task, the failure and what to do. Where no task at all could be played, nothing was
    measured, and that raises :class:`~actuator.errors.ActuatorRefusal`, naming the first failure
    and what to do (:func:`_failure`), with the failures counted by class. Any other failure
    rises as it is, to the mapping every run's failures reach (the measuring process's ``main``,
    ``measure.py``, and the CLI), which gives one that ``actuator.errors.plain_error`` names (out
    of memory, a full disk) its code and remedies and leaves anything else the defect it is. An
    evaluation that ends with a task given no reward at all is refused too, naming those tasks.

    Fixed, so the original and the trained model are played alike: the settings, the seed (TRL's
    ``seed`` seeds the trainer and orders the tasks), one play per task. Not fixed: what a task's
    container does (its build, its network, its timing), and GPU kernels that are not
    deterministic.

    TRL stops a task's container when its environment starts the next task (``_env.py:107``).
    The trainer and its environments are released here while their event loops still answer, and
    TRL's finalizer then stops each environment's last container (``:191-197``; it waits for the
    environment's loop, ``measure.main``). Whatever is left, however the play ends, is removed by
    the process that launched the run once this one has ended (``cli/launch.after_playing``),
    found by Docker's own record of the run's task folder (``cli/launch.task_folder``)."""
    import gc
    import math
    import tempfile
    from collections import Counter

    from trl import GRPOConfig, GRPOTrainer

    from actuator.errors import ActuatorRefusal

    rows, settings, folder = list(plan["rows"]), plan["settings"], str(plan["tasks"])
    spec = task_set(folder, rows, agent=_task_env())  # lists nothing yet: it lists on first use
    rewards: dict[int, float] = {}
    failures: dict[int, tuple[str, tuple[str, str]]] = {}  # (the class, _failure's clauses)
    modules: dict[Any, Any] = {}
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
    gc.collect()  # the trainer and its environments go while their loops still answer
    unscored = _unscored(rows, rewards)
    if unscored:
        raise ActuatorRefusal(
            f"TRL's evaluation of the task set ended with no reward for {len(unscored)} of its "
            f"{len(rows)} tasks ({_names(unscored)}), so this model's reward on the task set was "
            f"not measured."
        )
    values = [rewards[int(row["task_index"])] for row in rows]
    played = [None if math.isnan(value) else float(value) for value in values]
    if all(value is None for value in played) and failures:
        what, do = next(iter(failures.values()))[1]
        causes = Counter(name for name, _clauses in failures.values())
        raise ActuatorRefusal(
            f"None of the {len(rows)} tasks could be played, so this model's reward on the task "
            f"set was not measured: {what}; all {len(rows)} failed ({_causes(causes)}). "
            f"{_capital(do)}, then run again."
        )
    return played


def _from_container(exc: BaseException) -> Any:
    """The environment (a ``HarborEnv``) ``exc`` was raised through, or ``None``: a failure of a
    task's container, environment or verifier is raised through
    :meth:`actuator.adapters.trl.harbor_native.HarborEnv._run`, the one call through which
    Actuator drives every Harbor operation on a task (its start, commands, verifier, and
    teardown), and which raises again what Harbor and its container backend raised
    (``concurrent.futures.Future.result``). The call, not a list of Harbor's exception classes,
    decides, since whatever Harbor or its backend raises while playing a task reaches the caller
    through it. Read from the frames the exception was raised through (the standard library's
    ``traceback.walk_tb``): the environment is that call's ``self``."""
    import traceback

    from actuator.adapters.trl.harbor_native import HarborEnv

    run = HarborEnv._run.__code__
    for frame, _line in traceback.walk_tb(exc.__traceback__):
        if frame.f_code is run:
            return frame.f_locals["self"]
    return None


def _missing_variable(exc: BaseException) -> str | None:
    """The environment variable a task takes from this computer (``${NAME}`` in its
    ``task.toml``) that is not set here, when ``exc`` is Harbor's error for one, by its own fixed
    text (Harbor 0.25.0, ``ValueError: Environment variable 'NAME' not found in host
    environment``); else ``None``."""
    import re

    text = r"Environment variable '([^']+)' not found in host environment"
    found = re.fullmatch(text, str(exc).strip()) if isinstance(exc, ValueError) else None
    return None if found is None else found.group(1)


def _recorded(
    reward: Any, rewards: dict[int, float], failures: dict[int, tuple[str, tuple[str, str]]]
) -> Any:
    """``reward`` (the spec's, TRL's reward-function contract: keyword arguments, one value per
    rollout) keeping what it returns for each rollout's ``task_index`` in ``rewards``, and for a
    task that failed (:func:`_task_env`: its value NaN) the failure's class and what it says in
    ``failures``, under its own name, which TRL logs it by."""
    import math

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


def _unscored(rows: Sequence[Mapping[str, Any]], rewards: Mapping[int, float]) -> list[str]:
    """The names (each row's ``task``) of the tasks of ``rows`` with no reward in ``rewards``."""
    return [str(row["task"]) for row in rows if int(row["task_index"]) not in rewards]


def _names(names: Sequence[str]) -> str:
    """``names`` for a sentence: the first five, and ``...`` for the rest."""
    return ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")


# ---------------------------------------------------------------------------
# Unified RolloutEnvironment adapters: Prime Intellect `verifiers` (vf:),
# Harbor container task sets (harbor:), built-in environments (env:), and
# user Python environment factories (<file.py>:<factory>).
# ---------------------------------------------------------------------------


def _run_maybe_async(value: Any) -> Any:
    """Resolve an awaitable synchronously, safe inside or outside a running event loop."""
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, value).result()


class _MinimalVerifiersReward:
    """Lightweight reward entry matching ``verifiers.v1.trace.Reward``."""

    def __init__(self, score: float, weight: float = 1.0) -> None:
        self.score = float(score)
        self.weight = float(weight)

    @property
    def value(self) -> float:
        return self.score * self.weight


class _MinimalVerifiersTrace:
    """Lightweight trace view matching the attributes ``verifiers`` v1 task scorers read."""

    def __init__(
        self,
        *,
        completion: str,
        messages: Sequence[Mapping[str, Any]],
        task_data: Any = None,
    ) -> None:
        self.last_reply = completion
        self.messages = [dict(m) for m in messages]
        self.transcript = "\n".join(
            f"{m.get('role', 'assistant')}: {m.get('content', '')}" for m in self.messages
        )
        self.task_data = task_data
        self.has_error = False
        self.is_format_violation = False
        self._explicit_reward: float | None = None
        self.rewards: dict[str, _MinimalVerifiersReward | None] = {}
        self.metrics: dict[str, float | None] = {}
        self.info: dict[str, Any] = {}
        self.extra_usage: list[Any] = []
        self.dropped: str | None = None

    def drop(self, reason: str) -> None:
        """Mark this trace as dropped (first reason wins, matching ``verifiers.v1.Trace``)."""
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
        if recorded:
            return float(sum(r.value for r in recorded))
        return None

    @reward.setter
    def reward(self, value: float | None) -> None:
        self._explicit_reward = None if value is None else float(value)

    def record_reward(
        self,
        name_or_value: str | float,
        value_or_name: float | str | None = None,
        weight: float = 1.0,
    ) -> None:
        """Record a reward under upstream ``(name, value, weight=1.0)`` or value-first ``(value, name)``."""
        if isinstance(name_or_value, str):
            name = name_or_value
            if value_or_name is None:
                self.rewards[name] = None
                return
            score = float(value_or_name)
            self.rewards[name] = _MinimalVerifiersReward(score, weight=float(weight))
            self.metrics[name] = score
        else:
            score = float(name_or_value)
            name = value_or_name if isinstance(value_or_name, str) else "reward"
            self.rewards[name] = _MinimalVerifiersReward(score, weight=float(weight))
            self._explicit_reward = score
            self.metrics[name] = score

    def record_metric(self, name: str, value: float | None) -> None:
        self.metrics[name] = None if value is None else float(value)

    def record_metrics(self, mapping: Mapping[str, float | None]) -> None:
        for k, v in mapping.items():
            self.record_metric(str(k), v)


def _messages_with_answer(
    messages: Sequence[Mapping[str, Any]], completion: Any, text: str
) -> list[dict[str, Any]]:
    """The episode's conversation with the model's answer as its last assistant turn.

    A verifiers task scores the trace's assistant messages (v1 ``Trace.assistant_messages`` and
    ``last_reply``), so the answer must be in them. A multi-turn episode already appended each
    reply as it was played (:meth:`VerifiersEnvironmentAdapter.step`); a single-turn answer scored
    straight after ``reset`` (TRL's reward call, the async trainer's one-request groups) holds
    only the prompt, and the answer is added here."""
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
    """Normalize ``owner/env-name@rev`` or ``env-name`` into a Python module name."""
    tail = spec_name.rsplit("/", 1)[-1].split("@", 1)[0].strip()
    return tail.replace("-", "_").lower()


def _module_exists(mod_path: str) -> bool:
    """Return True if ``mod_path`` can be located without importing it (handles missing parents)."""
    try:
        return importlib.util.find_spec(mod_path) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _trace_dropped_reason(obj: Any) -> str | None:
    """Return the drop reason if ``obj`` is a dropped ``verifiers`` trace or episode, else ``None``."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        is_dropped = bool(obj.get("is_dropped", False))
        dropped = obj.get("dropped")
        if is_dropped or dropped is not None:
            return str(dropped) if dropped is not None else "dropped"
    is_dropped = getattr(obj, "is_dropped", False)
    dropped = getattr(obj, "dropped", None)
    if is_dropped or dropped is not None:
        return str(dropped) if dropped is not None else "dropped"
    traces = getattr(obj, "traces", None)
    if isinstance(traces, Sequence) and not isinstance(traces, (str, bytes)):
        for trace in traces:
            reason = _trace_dropped_reason(trace)
            if reason is not None:
                return reason
    return None


def _build_vf_v1_runtime_config(runtime: Any) -> Any:
    """Coerce a ``runtime`` selector (``'subprocess'``, ``'docker'``, or config object) into a v1 RuntimeConfig."""
    if runtime is None:
        return None
    if not isinstance(runtime, str):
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
    from actuator.errors import ActuatorRefusal

    raise ActuatorRefusal(
        f"transform.environment: unsupported verifiers runtime {runtime!r}; "
        "expected 'subprocess', 'docker', or a verifiers.v1 RuntimeConfig instance."
    )


def _extract_vf_v1_runtime_config(vf_env: Any) -> Any:
    """Read an attached ``SubprocessConfig`` / ``DockerConfig`` from a ``verifiers.v1.Env``."""
    config = getattr(vf_env, "config", None)
    if config is None:
        return None
    agent_cfg = getattr(config, "agent", None)
    runtime_cfg = getattr(agent_cfg, "runtime", None) if agent_cfg is not None else None
    if runtime_cfg is not None:
        return runtime_cfg
    specs = getattr(vf_env, "_agent_specs", None)
    if isinstance(specs, Mapping):
        for spec in specs.values():
            rt = getattr(spec, "runtime", None)
            if rt is not None:
                return rt
    return None


def _task_needs_vf_runtime(vf_task: Any) -> bool:
    """Return True if a ``verifiers.v1.Task`` overrides runtime hooks or declares runtime-dependent scorers."""
    task_cls = type(vf_task)
    if _module_exists(f"{_VERIFIERS_ROOT}.v1.task"):
        v1_task_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.task")
        base_task = getattr(v1_task_mod, "Task", None)
        if base_task is not None and isinstance(vf_task, base_task):
            if task_cls.setup is not base_task.setup:
                return True
            hooks_fn = getattr(vf_task, "hooks", None)
            if callable(hooks_fn):
                for kind in ("reward", "metric"):
                    try:
                        hooks = hooks_fn(kind)
                    except Exception:  # noqa: BLE001
                        continue
                    for fn in hooks:
                        params = inspect.signature(fn).parameters
                        param = params.get("runtime")
                        if param is not None and param.default is inspect.Parameter.empty:
                            return True
    return False


def _import_verifiers_target(target: str, **kwargs: Any) -> Any:
    """Resolve a ``vf:<target>`` specification into a live ``verifiers`` env or taskset object."""
    from actuator.errors import ActuatorRefusal, install_command
    from actuator.probes.reward import _file_entry, _file_problem, _run_file

    clean = target.strip()
    if not clean:
        raise ActuatorRefusal(
            "transform.environment: vf: is followed by no environment name. "
            "Name a verifiers environment such as vf:gsm8k or vf:path/to/env.py:load_environment."
        )

    runtime_opt = kwargs.pop("runtime", None)
    runtime_cfg_opt = kwargs.pop("runtime_config", None)
    runtime_cfg = runtime_cfg_opt if runtime_cfg_opt is not None else _build_vf_v1_runtime_config(runtime_opt)

    # 1. Local file path: vf:path/to/env.py:load_environment
    file_hit = _file_entry(clean)
    if file_hit is not None:
        problem = _file_problem(*file_hit, key="transform.environment")
        if problem is not None:
            raise ActuatorRefusal(f"{problem} Nothing was trained.")
        mod = _run_file(file_hit[0].resolve())
        obj = getattr(mod, file_hit[1])
        return obj(**kwargs) if callable(obj) and not _looks_like_vf_env(obj) else obj

    # 2. Explicit Python dotted module:attr (e.g. vf:my_pkg.env:load_environment)
    if ":" in clean and not clean.startswith("http"):
        mod_name, _, attr = clean.rpartition(":")
        if mod_name and attr:
            try:
                mod = importlib.import_module(mod_name)
            except ModuleNotFoundError as exc:
                raise ActuatorRefusal(
                    f"transform.environment: cannot import verifiers module {mod_name!r} ({exc}). "
                    f"Install the package or check the module path."
                ) from None
            obj = getattr(mod, attr, None)
            if obj is None:
                raise ActuatorRefusal(
                    f"transform.environment: {mod_name!r} has no attribute {attr!r}."
                )
            return obj(**kwargs) if callable(obj) and not _looks_like_vf_env(obj) else obj

    # 3. Try the installed `verifiers` package (`verifiers.v1` on >=0.5, or v0 root loader).
    verifiers_installed = _module_exists(_VERIFIERS_ROOT)
    if verifiers_installed:
        vf_mod = importlib.import_module(_VERIFIERS_ROOT)
        loader = getattr(vf_mod, "load_environment", None)
        if callable(loader):
            try:
                return loader(clean, **kwargs)
            except Exception as exc:  # noqa: BLE001 - fall through to v1/module resolution
                logger.debug("verifiers.load_environment(%r) fell through: %s", clean, exc)

        v1_loaders_name = f"{_VERIFIERS_ROOT}.v1.utils.loaders"
        if _module_exists(v1_loaders_name):
            v1_loaders = importlib.import_module(v1_loaders_name)
            v1_load_env = getattr(v1_loaders, "load_environment", None)
            resolve_env_config = getattr(v1_loaders, "resolve_env_config", None)
            env_config_type = getattr(v1_loaders, "env_config_type", None)
            if runtime_cfg is not None and callable(v1_load_env):
                try:
                    env_payload: dict[str, Any] = {
                        "taskset": {"id": clean},
                        "agent": {"runtime": runtime_cfg},
                        **kwargs,
                    }
                    if callable(resolve_env_config):
                        env_cfg = resolve_env_config(env_payload)
                    elif callable(env_config_type):
                        env_cfg_cls = env_config_type(clean)
                        env_cfg = env_cfg_cls.model_validate(env_payload)
                    else:
                        env_cfg = env_payload
                    return v1_load_env(env_cfg)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "verifiers v1 SingleAgentEnv load_environment(%r) fell through: %s",
                        clean,
                        exc,
                    )

            load_taskset = getattr(v1_loaders, "load_taskset", None)
            taskset_config_type = getattr(v1_loaders, "taskset_config_type", None)
            if callable(load_taskset):
                try:
                    if callable(taskset_config_type):
                        cfg_cls = taskset_config_type(clean)
                        cfg = (
                            cfg_cls.model_validate({"id": clean, **kwargs})
                            if hasattr(cfg_cls, "model_validate")
                            else cfg_cls(id=clean, **kwargs)
                        )
                        return load_taskset(cfg)
                    return load_taskset(clean)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("verifiers v1 load_taskset(%r) fell through: %s", clean, exc)

            if callable(v1_load_env) and (callable(resolve_env_config) or callable(env_config_type)):
                try:
                    payload = {"taskset": {"id": clean}, **kwargs}
                    if callable(resolve_env_config):
                        env_cfg = resolve_env_config(payload)
                    else:
                        env_cfg_cls = env_config_type(clean)
                        env_cfg = (
                            env_cfg_cls.model_validate(payload)
                            if hasattr(env_cfg_cls, "model_validate")
                            else env_cfg_cls(**payload)
                        )
                    return v1_load_env(env_cfg)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("verifiers v1 load_environment(%r) fell through: %s", clean, exc)

    # 4. Try direct package import (`verifiers.v1.tasksets.<pkg>` or `<pkg>`).
    pkg = _normalize_vf_module_name(clean)
    candidates = [f"{_VERIFIERS_ROOT}.v1.tasksets.{pkg}", pkg]
    for mod_path in candidates:
        if not _module_exists(mod_path):
            continue
        mod = importlib.import_module(mod_path)
        load_fn = getattr(mod, "load_environment", None)
        if callable(load_fn):
            return load_fn(**kwargs)
        exported = getattr(mod, "__all__", ())
        for sym_name in exported:
            sym = getattr(mod, sym_name, None)
            if isinstance(sym, type) and _looks_like_vf_class(sym):
                return _instantiate_vf_class(sym, **kwargs)
            if _looks_like_vf_env(sym):
                return sym

    rl_cmd = install_command("rl")
    if not verifiers_installed:
        raise ActuatorRefusal(
            f"transform.environment: vf:{clean} requires the optional verifiers package, "
            f"which is not installed here. Install it with: {rl_cmd}, or use a built-in "
            f"environment such as env:math-verify.",
            code="addon_missing",
            remedies=[{"command": rl_cmd}],
        )
    raise ActuatorRefusal(
        f"transform.environment: verifiers environment {clean!r} could not be found "
        f"(tried verifiers.v1 loaders and modules {candidates}). Install the environment package "
        f"(or ensure RL extras are installed via {rl_cmd}), or use a built-in environment such as "
        f"env:math-verify."
    )


def _looks_like_vf_class(cls: type) -> bool:
    return any(
        hasattr(cls, attr)
        for attr in ("load", "run_episode", "get_dataset", "env_response", "score")
    )


def _looks_like_vf_env(obj: Any) -> bool:
    if obj is None or isinstance(obj, type):
        return False
    return any(
        hasattr(obj, attr)
        for attr in (
            "taskset",
            "load",
            "dataset",
            "get_dataset",
            "rubric",
            "env_response",
            "run_episode",
        )
    )


def _resolve_vf_config_cls(cls: type) -> type | None:
    """Resolve the typed Pydantic config class expected by a ``verifiers.v1`` Env or Taskset."""
    if _module_exists(f"{_VERIFIERS_ROOT}.v1.utils.generic"):
        generic_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.utils.generic")
        concrete_type = getattr(generic_mod, "concrete_type", None)
        if callable(concrete_type):
            if _module_exists(f"{_VERIFIERS_ROOT}.v1.env"):
                env_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.env")
                cfg_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.configs.env")
                base_env = getattr(env_mod, "Env", None)
                base_env_cfg = getattr(cfg_mod, "EnvConfig", None)
                if base_env is not None and issubclass(cls, base_env) and base_env_cfg is not None:
                    return concrete_type(cls, base_env_cfg, origin=base_env) or base_env_cfg
            if _module_exists(f"{_VERIFIERS_ROOT}.v1.taskset"):
                ts_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.taskset")
                ts_cfg_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.configs.taskset")
                base_ts = getattr(ts_mod, "Taskset", None)
                base_ts_cfg = getattr(ts_cfg_mod, "TasksetConfig", None)
                if base_ts is not None and issubclass(cls, base_ts) and base_ts_cfg is not None:
                    return concrete_type(cls, base_ts_cfg, origin=base_ts) or base_ts_cfg

    try:
        from typing import get_args, get_type_hints

        hints = get_type_hints(cls.__init__)
    except Exception:  # noqa: BLE001
        from typing import get_args

        hints = {}
    sig = inspect.signature(cls.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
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
    """Instantiate a ``verifiers`` class cleanly with its typed config model (never ``cls(None)``)."""
    from actuator.errors import ActuatorRefusal

    sig = inspect.signature(cls.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if kwargs and (has_var_kw or all(k in sig.parameters for k in kwargs)):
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
            cfg = (
                cfg_cls.model_validate(kwargs)
                if hasattr(cfg_cls, "model_validate")
                else cfg_cls(**kwargs)
            )
            return cls(cfg)
        except Exception as exc:  # noqa: BLE001
            raise ActuatorRefusal(
                f"transform.environment: cannot construct verifiers class {cls.__name__} "
                f"with config {cfg_cls.__name__} ({exc}). Pass the required configuration fields "
                f"or load via verifiers.v1.load_environment / load_taskset."
            ) from None

    raise ActuatorRefusal(
        f"transform.environment: cannot instantiate verifiers class {cls.__name__} without its "
        f"required constructor arguments ({', '.join(p.name for p in params)}). Expose a "
        f"load_environment() helper or construct it with an explicit config."
    )


def _arrow_safe_value(value: Any) -> Any:
    """Coerce a metadata value to Arrow/JSON-serializable primitives, lists, and dicts."""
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


def _extract_vf_tasks(
    vf_obj: Any, *, max_tasks: int | None = None
) -> tuple[list[EnvironmentTask], dict[str, Any]]:
    """Extract Arrow-safe :class:`EnvironmentTask` items and a side-table of live v1 ``Task`` objects."""
    # v1 Env exposes `.taskset`; a v1 Taskset implements `__iter__` (which sets `idx` and
    # `system_prompt` and applies views) while `load()` is its subclass hook.
    source = getattr(vf_obj, "taskset", None)
    if source is not None and hasattr(source, "__iter__"):
        iterable: Any = source
    elif hasattr(vf_obj, "get_dataset") and callable(vf_obj.get_dataset):
        iterable = vf_obj.get_dataset()
    elif getattr(vf_obj, "dataset", None) is not None:
        iterable = vf_obj.dataset
    elif hasattr(vf_obj, "__iter__") and not isinstance(vf_obj, (str, bytes, Mapping)):
        iterable = vf_obj
    elif hasattr(vf_obj, "load") and callable(vf_obj.load):
        iterable = vf_obj.load()
    else:
        return [], {}

    if max_tasks is None and getattr(iterable, "INFINITE", False):
        max_tasks = 1024
        logger.debug("verifiers infinite taskset capped at %d tasks for dataset materialization", max_tasks)

    default_system = getattr(vf_obj, "system_prompt", None)
    tasks: list[EnvironmentTask] = []
    tasks_by_id: dict[str, Any] = {}
    for idx, item in enumerate(iterable):
        if max_tasks is not None and idx >= max_tasks:
            break
        if isinstance(item, EnvironmentTask):
            tasks.append(item)
            continue
        if isinstance(item, Mapping):
            prompt = item.get("prompt")
            if prompt is None:
                prompt = item.get("question", "")
            answer = item.get("answer")
            if answer is None:
                answer = item.get("solution")
            sys_prompt = item.get("system_prompt") or default_system
            meta = {
                str(k): _arrow_safe_value(v)
                for k, v in item.items()
                if k not in ("prompt", "question", "answer", "system_prompt")
            }
            tasks.append(
                EnvironmentTask(
                    task_id=str(item.get("id") or item.get("task_id") or f"vf_{idx}"),
                    prompt=prompt,
                    answer=_arrow_safe_value(answer) if answer is not None else None,
                    metadata=meta,
                    system_prompt=str(sys_prompt) if sys_prompt else None,
                )
            )
            continue

        # verifiers v1 `Task` instance with `.data` (TaskData pydantic model or dataclass).
        # Keep live Task objects in the adapter-owned side-table (`tasks_by_id`), never inside
        # EnvironmentTask.metadata, so `Dataset.from_list(dataset_rows())` stays 100% Arrow-safe.
        data = getattr(item, "data", item)
        prompt = getattr(data, "prompt", None)
        if prompt is None:
            prompt = getattr(data, "question", "")
        answer = getattr(data, "answer", None)
        if answer is None:
            answer = getattr(data, "solution", None)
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
        meta: dict[str, Any] = {}
        raw_items: Any = ()
        if hasattr(data, "model_dump"):
            try:
                dumped = data.model_dump(mode="json")
            except TypeError:
                dumped = data.model_dump()
            raw_items = dumped.items()
        elif isinstance(data, Mapping):
            raw_items = data.items()
        for k, v in raw_items:
            key = str(k)
            if key in ("prompt", "answer", "system_prompt"):
                continue
            # verifiers v1 TaskData carries `image: str | None` for a container image, NOT a PIL
            # vision image. Leaving top-level `"image"`/`"images"` triggers TRL 1.19 GRPOTrainer's
            # multimodal message conversion (`if "image" in inputs[0]:`) and crashes text LLMs.
            if key in ("image", "images"):
                if v is None:
                    continue
                if isinstance(v, str) or (
                    isinstance(v, list) and all(isinstance(el, str) for el in v)
                ):
                    key = f"container_{key}"
            meta[key] = _arrow_safe_value(v)
        tasks.append(
            EnvironmentTask(
                task_id=task_id,
                prompt=prompt if prompt is not None else "",
                answer=_arrow_safe_value(answer) if answer is not None else None,
                metadata=meta,
                system_prompt=str(sys_prompt) if sys_prompt else None,
            )
        )
    return tasks, tasks_by_id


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
    """Invoke a ``verifiers`` Rubric (v0 ``score_rollout`` / ``reward_funcs`` or callable)."""
    if callable(rubric) and not hasattr(rubric, "score_rollout") and not hasattr(rubric, "reward_funcs"):
        res = _run_maybe_async(rubric(prompt=prompt, completion=completion, answer=answer))
        dropped_reason = _trace_dropped_reason(res)
        if dropped_reason is not None:
            if on_dropped is not None:
                on_dropped(dropped_reason)
            return math.nan
        return float(res)

    score_rollout = getattr(rubric, "score_rollout", None)
    if callable(score_rollout):
        sig = inspect.signature(score_rollout)
        kwargs: dict[str, Any] = {}
        for pname in sig.parameters:
            if pname in ("prompt", "prompts"):
                kwargs[pname] = prompt
            elif pname in ("completion", "completions"):
                kwargs[pname] = completion
            elif pname in ("answer", "answers"):
                kwargs[pname] = answer
            elif pname == "state":
                kwargs[pname] = dict(state)
            elif pname == "task":
                kwargs[pname] = task
        res = _run_maybe_async(score_rollout(**kwargs))
        dropped_reason = _trace_dropped_reason(res)
        if dropped_reason is not None:
            if on_dropped is not None:
                on_dropped(dropped_reason)
            return math.nan
        if isinstance(res, Mapping) and "reward" in res:
            return float(res["reward"])
        if hasattr(res, "reward"):
            return float(res.reward)
        return float(res)

    reward_funcs = getattr(rubric, "reward_funcs", None)
    if reward_funcs:
        weights = getattr(rubric, "reward_weights", None) or [1.0] * len(reward_funcs)
        total = 0.0
        for fn, weight in zip(reward_funcs, weights, strict=False):
            sig = inspect.signature(fn)
            call_kwargs: dict[str, Any] = {}
            for pname in sig.parameters:
                if pname == "prompt":
                    call_kwargs[pname] = prompt
                elif pname == "completion":
                    call_kwargs[pname] = completion
                elif pname == "answer":
                    call_kwargs[pname] = answer
                elif pname == "state":
                    call_kwargs[pname] = dict(state)
                elif pname == "prompts":
                    call_kwargs[pname] = [prompt]
                elif pname == "completions":
                    call_kwargs[pname] = [completion]
                elif pname == "answers":
                    call_kwargs[pname] = [answer]
            val = _run_maybe_async(fn(**call_kwargs))
            dropped_reason = _trace_dropped_reason(val)
            if dropped_reason is not None:
                if on_dropped is not None:
                    on_dropped(dropped_reason)
                return math.nan
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                val = val[0] if val else None
            if val is None or not math.isfinite(float(val)):
                return math.nan  # one reward function did not score it: the answer is unscored
            total += float(weight) * float(val)
        return total
    raise ValueError(f"unsupported verifiers rubric object: {type(rubric).__name__}")


class VerifiersEnvironmentAdapter(RolloutEnvironment):
    """Native adapter bridging Prime Intellect ``verifiers`` environments into Actuator.

    Supports both ``verifiers`` v1 (``Env`` / ``Taskset`` / ``Task``) and v0
    (``load_environment`` / ``SingleTurnEnv`` / ``MultiTurnEnv`` / ``ToolEnv``) objects,
    preserving Actuator's failure resilience ("a bad rollout is data, not a crash"):
    environment or scoring exceptions return ``math.nan``, log one clear warning, and
    track per-cause failure counts; a first training batch where every answer fails
    refuses the run immediately.
    """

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
        has_env_response = callable(getattr(vf_env, "env_response", None))
        has_tools = bool(getattr(vf_env, "tools", None))
        self.multi_turn = bool(has_env_response or has_tools)
        env_max_turns = getattr(vf_env, "max_turns", None)
        if max_turns is not None:
            self.max_turns = max_turns
        elif isinstance(env_max_turns, int) and env_max_turns > 0:
            self.max_turns = env_max_turns
        else:
            self.max_turns = 6 if self.multi_turn else 1
        self.tools_schema = list(getattr(vf_env, "oai_tools", None) or [])
        self._cached_tasks: list[EnvironmentTask] | None = None
        self._vf_tasks_by_id: dict[str, Any] = {}
        self.task_answers: int = 0
        self.task_causes: Counter[str] = Counter()

    def tasks(self) -> list[EnvironmentTask]:
        if self._cached_tasks is None:
            self._cached_tasks, self._vf_tasks_by_id = _extract_vf_tasks(
                self.vf_env, max_tasks=self._max_tasks
            )
        return list(self._cached_tasks)

    def _lookup_vf_task(self, task: EnvironmentTask | Mapping[str, Any] | None) -> Any:
        if task is None:
            return None
        task_id = (
            task.task_id
            if isinstance(task, EnvironmentTask)
            else (task.get("task_id") or task.get("id") if isinstance(task, Mapping) else None)
        )
        if not task_id:
            return None
        if self._cached_tasks is None:
            self.tasks()
        return self._vf_tasks_by_id.get(str(task_id))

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
        setup_fn = getattr(vf_task, "setup", None) if vf_task is not None else None
        if callable(setup_fn):
            try:
                required_params = [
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
                # Real upstream verifiers v1 Task.setup(self, trace, runtime) requires a container
                # Runtime; invoke zero-arg setup() hooks and skip runtime-bound no-op/container hooks.
                if not required_params:
                    _run_maybe_async(setup_fn())
            except Exception as exc:  # noqa: BLE001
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
        clean_reason = str(reason).strip() or "dropped"
        if isinstance(state, dict):
            state["dropped"] = clean_reason
        self.task_causes[f"Dropped:{clean_reason}"] += 1
        logger.warning(
            "verifiers environment %s dropped rollout during %s (%s); rollout marked unscorable (NaN).",
            self.name,
            stage,
            clean_reason,
        )

    def _score_vf_v1_task(self, vf_task: Any, trace: Any) -> Any:
        """Score a ``verifiers.v1.Task``, delegating to ``SubprocessConfig``/``DockerConfig`` if needed."""
        if (
            self._runtime_config is not None
            and _task_needs_vf_runtime(vf_task)
            and _module_exists(f"{_VERIFIERS_ROOT}.v1.runtimes")
        ):
            rt_mod = importlib.import_module(f"{_VERIFIERS_ROOT}.v1.runtimes")
            provision_runtime = getattr(rt_mod, "provision_runtime", None)
            if callable(provision_runtime):
                async def _run_with_runtime() -> Any:
                    env_vars = (
                        vf_task.runtime_env()
                        if callable(getattr(vf_task, "runtime_env", None))
                        else {}
                    )
                    async with provision_runtime(self._runtime_config, env=env_vars) as runtime:
                        setup_fn = getattr(vf_task, "setup", None)
                        if callable(setup_fn):
                            setup_res = setup_fn(trace, runtime)
                            if inspect.isawaitable(setup_res):
                                await setup_res
                        if _trace_dropped_reason(trace) is not None:
                            return None
                        score_params = inspect.signature(vf_task.score).parameters
                        accepts_runtime = "runtime" in score_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in score_params.values()
                        )
                        score_res = (
                            vf_task.score(trace, runtime=runtime)
                            if accepts_runtime
                            else vf_task.score(trace)
                        )
                        if inspect.isawaitable(score_res):
                            return await score_res
                        return score_res

                return _run_maybe_async(_run_with_runtime())
        return _run_maybe_async(vf_task.score(trace))

    def step(
        self,
        state: dict[str, Any],
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        state["turns"] += 1
        state["messages"].append({"role": "assistant", "content": response})
        if state.get("failure") is not None:
            return StepResult(observation="", reward=math.nan, done=True)

        env_response = getattr(self.vf_env, "env_response", None)
        if not self.multi_turn or not callable(env_response) or state["turns"] >= self.max_turns:
            reward = self.score(state, response, state.get("task"))
            return StepResult(observation="", reward=reward, done=True)

        is_completed = getattr(self.vf_env, "is_completed", None)
        if callable(is_completed):
            try:
                if _run_maybe_async(is_completed(state["messages"], state["vf_state"])):
                    reward = self.score(state, response, state.get("task"))
                    return StepResult(observation="", reward=reward, done=True)
            except Exception as exc:  # noqa: BLE001
                self._record_failure(state, exc, stage="is_completed")
                return StepResult(observation="", reward=math.nan, done=True)

        try:
            reply = _run_maybe_async(env_response(state["messages"], state["vf_state"]))
        except Exception as exc:  # noqa: BLE001
            self._record_failure(state, exc, stage="env_response")
            return StepResult(observation="", reward=math.nan, done=True)

        if isinstance(reply, tuple) and len(reply) == 2:
            obs_payload, new_vf_state = reply
            if isinstance(new_vf_state, Mapping):
                state["vf_state"] = dict(new_vf_state)
        else:
            obs_payload = reply

        if isinstance(obs_payload, list):
            for msg in obs_payload:
                if isinstance(msg, Mapping):
                    state["messages"].append(dict(msg))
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
            reward = self.score(state, response, state.get("task"))
            return StepResult(observation="", reward=reward, done=True)
        return StepResult(observation=obs_text, reward=0.0, done=False)

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        if isinstance(state, Mapping):
            if state.get("failure") is not None or state.get("dropped") is not None:
                return math.nan
            for key in ("vf_trace", "vf_episode"):
                dropped_reason = _trace_dropped_reason(state.get(key))
                if dropped_reason is not None:
                    self._record_dropped(state, dropped_reason, stage="rollout")
                    return math.nan

        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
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
            # 1. verifiers v1 Task.score(trace)
            if vf_task is not None and callable(getattr(vf_task, "score", None)):
                trace = _MinimalVerifiersTrace(
                    completion=text,
                    messages=messages,
                    task_data=getattr(vf_task, "data", target),
                )
                result = self._score_vf_v1_task(vf_task, trace)
                dropped_reason = _trace_dropped_reason(trace) or _trace_dropped_reason(result)
                if dropped_reason is not None:
                    self._record_dropped(state, dropped_reason, stage="score")
                    return math.nan
                if getattr(trace, "has_error", False):
                    self.task_causes["TraceError"] += 1
                    logger.warning(
                        "verifiers environment %s reported trace error during score; rollout marked unscorable (NaN).",
                        self.name,
                    )
                    return math.nan
                if isinstance(result, (int, float)):
                    return float(result)
                if isinstance(result, Mapping) and "reward" in result:
                    return float(result["reward"])
                if trace.reward is not None:
                    return float(trace.reward)
                # verifiers v1 keeps metrics apart from rewards (a metric is logged, never
                # trained on): a task that recorded no reward did not score the answer.
                self.task_causes["NoReward"] += 1
                return math.nan

            # 2. verifiers v0 Rubric on the env object
            rubric = getattr(self.vf_env, "rubric", None)
            if rubric is not None:
                return _score_with_vf_rubric(
                    rubric,
                    prompt=prompt,
                    completion=completion if isinstance(completion, list) else text,
                    answer=answer,
                    state=state if isinstance(state, Mapping) else {},
                    task=target,
                    on_dropped=lambda reason: self._record_dropped(state, reason, stage="score"),
                )

            # 3. Direct `.score(...)` method on env object
            direct_score = getattr(self.vf_env, "score", None)
            if callable(direct_score):
                direct_res = _run_maybe_async(
                    direct_score(prompt=prompt, completion=text, answer=answer)
                )
                dropped_reason = _trace_dropped_reason(direct_res)
                if dropped_reason is not None:
                    self._record_dropped(state, dropped_reason, stage="score")
                    return math.nan
                return float(direct_res)
        except Exception as exc:  # noqa: BLE001
            if isinstance(state, dict):
                self._record_failure(state, exc, stage="score")
            else:
                self.task_causes[type(exc).__name__] += 1
            return math.nan
        self.task_causes["NoScorer"] += 1
        return math.nan

    def reward_func(self) -> Callable[..., list[float]]:
        """TRL-compatible reward callable with step-1 all-failure refusal & cause accounting."""
        from actuator.errors import ActuatorRefusal

        adapter = self

        def reward(
            completions: list[Any],
            prompts: list[Any] | None = None,
            **columns: Any,
        ) -> list[float]:
            first_batch = adapter.task_answers == 0
            before_causes = Counter(adapter.task_causes)
            values: list[float] = []
            for idx in range(len(completions)):
                row: dict[str, Any] = {}
                if prompts is not None and idx < len(prompts):
                    row["prompt"] = prompts[idx]
                for key, col_vals in columns.items():
                    if (
                        isinstance(col_vals, Sequence)
                        and not isinstance(col_vals, (str, bytes))
                        and idx < len(col_vals)
                    ):
                        row[key] = col_vals[idx]
                state = adapter.reset(row)
                values.append(float(adapter.score(state, completions[idx], row)))

            failed = sum(1 for v in values if math.isnan(v))
            adapter.task_answers += len(values)
            reward.task_answers = adapter.task_answers  # type: ignore[attr-defined]
            log_metric = columns.get("log_metric")
            if callable(log_metric) and values:
                log_metric(UNSCORED_SHARE, failed / len(values))
            if first_batch and values and failed == len(values):
                delta = adapter.task_causes - before_causes
                raise ActuatorRefusal(
                    f"No answer of training's first step could be scored by verifiers environment "
                    f"{adapter.name!r}; all {len(values)} failed ({_causes(delta)}). "
                    f"Check the environment configuration and logs, then run again."
                )
            return values

        reward.__name__ = f"vf_{_normalize_vf_module_name(self.name)}"
        reward.task_answers = 0  # type: ignore[attr-defined]
        reward.task_causes = adapter.task_causes  # type: ignore[attr-defined]
        return reward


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
        """The task environment's tools as the model is shown them: the public methods of the
        environment class, read as TRL reads an ``environment_factory``'s (``reset`` and
        ``get_reward`` excluded, ``grpo_trainer.py``) and described by transformers'
        ``get_json_schema``, so the async trainer offers the same ``bash`` tool TRL does."""
        if self._tools_schema is None:
            from transformers.utils import get_json_schema

            factory = self.spec.environment_factory
            cls = getattr(factory, "func", factory)
            # get_json_schema gives the whole tool, {"type": "function", "function": {...}}.
            self._tools_schema = [
                get_json_schema(member)
                for member_name, member in inspect.getmembers(cls, predicate=inspect.isfunction)
                if member_name not in ("reset", "get_reward") and not member_name.startswith("_")
            ]
        return self._tools_schema

    def tasks(self) -> list[EnvironmentTask]:
        dataset = self.spec.train_dataset
        out: list[EnvironmentTask] = []
        for idx, row in enumerate(dataset):
            data = dict(row)
            prompt = data.get("prompt") or data.get("instruction") or ""
            out.append(
                EnvironmentTask(
                    task_id=str(data.get("task") or data.get("task_index", idx)),
                    prompt=prompt,
                    metadata=data,
                )
            )
        return out

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        """Start the task's container; its instruction (with the tool's note) is the episode's
        prompt, as TRL appends what ``reset`` returns to the row's (empty) user message."""
        env_factory = self.spec.environment_factory
        instance = env_factory()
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
        self,
        state: dict[str, Any],
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        state["turns"] += 1
        env = state["env"]
        if getattr(env, "failure", None) is not None:
            return StepResult(observation="", reward=math.nan, done=True)
        if not tool_calls or state["turns"] >= self.max_turns:
            return StepResult(observation="", reward=self.score(state, response), done=True)
        results: list[ToolResult] = []
        for call in tool_calls:
            fn = getattr(env, call.name, None)
            if not callable(fn):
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
                output = fn(**call.arguments)
                results.append(
                    ToolResult(call_id=call.call_id, name=call.name, content=str(output))
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    ToolResult(
                        call_id=call.call_id,
                        name=call.name,
                        content=f"Error: {type(exc).__name__}: {exc}",
                        is_error=True,
                    )
                )
        obs = "\n".join(r.content for r in results)
        return StepResult(observation=obs, reward=0.0, done=False, tool_results=results)

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        env = state.get("env") if isinstance(state, Mapping) else None
        if env is None:
            return math.nan
        return float(env.reward)

    def close_episode(self, state: Any) -> None:
        env = state.get("env") if isinstance(state, Mapping) else None
        if env is None:
            return
        try:
            env._close()  # HarborEnv's teardown (private: TRL would offer a public one as a tool)
        except Exception as exc:  # noqa: BLE001
            logger.debug("harbor episode close ignored error: %s", exc)

    def reward_func(self) -> Callable[..., list[float]]:
        return self.spec.reward_funcs

    def trl_environment_factory(self) -> Callable[[], Any]:
        return self.spec.environment_factory


class CallableEnvironmentAdapter(RolloutEnvironment):
    """Wrap any TRL-style ``environment_factory()`` callable as a :class:`RolloutEnvironment`."""

    multi_turn = True

    def __init__(
        self,
        factory: Callable[[], Any],
        *,
        name: str = "custom",
        max_turns: int = 6,
    ) -> None:
        self._factory = factory
        self.name = name
        self.description = f"Custom environment factory ({name})"
        self.max_turns = max_turns

    def tasks(self) -> list[EnvironmentTask]:
        return []

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        instance = self._factory()
        reset_fn = getattr(instance, "reset", None)
        obs = ""
        if callable(reset_fn):
            kwargs = (
                dict(task.metadata)
                if isinstance(task, EnvironmentTask)
                else {k: v for k, v in task.items() if k != "prompt"}
            )
            sig = inspect.signature(reset_fn)
            accepts_var = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            filtered = kwargs if accepts_var else {k: v for k, v in kwargs.items() if k in sig.parameters}
            obs = str(reset_fn(**filtered) or "")
        return {"env": instance, "task": task, "initial_observation": obs, "turns": 0}

    def step(
        self,
        state: dict[str, Any],
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        from actuator.probes.envs.tool_call import parse_tool_calls

        state["turns"] += 1
        env = state["env"]
        calls = list(tool_calls) if tool_calls else parse_tool_calls(response)
        if not calls or state["turns"] >= self.max_turns:
            return StepResult(observation="", reward=self.score(state, response), done=True)
        results: list[ToolResult] = []
        for call in calls:
            fn = getattr(env, call.name, None)
            if not callable(fn) or call.name.startswith("_") or call.name in ("reset", "get_reward"):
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
                out = fn(**call.arguments)
                results.append(ToolResult(call_id=call.call_id, name=call.name, content=str(out)))
            except Exception as exc:  # noqa: BLE001
                results.append(
                    ToolResult(
                        call_id=call.call_id,
                        name=call.name,
                        content=f"Error: {type(exc).__name__}: {exc}",
                        is_error=True,
                    )
                )
        obs = "\n".join(f"<tool_response name=\"{r.name}\">{r.content}</tool_response>" for r in results)
        return StepResult(observation=obs, reward=0.0, done=False, tool_results=results)

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        env = state.get("env") if isinstance(state, Mapping) else None
        if env is None:
            return math.nan
        getter = getattr(env, "get_reward", None)
        if callable(getter):
            sig = inspect.signature(getter)
            value = getter(completion_text(completion)) if sig.parameters else getter()
            return math.nan if value is None else float(value)  # None is TRL's "not scored"
        reward_attr = getattr(env, "reward", None)
        return float(reward_attr) if reward_attr is not None else math.nan

    def trl_environment_factory(self) -> Callable[[], Any]:
        return self._factory


# ---------------------------------------------------------------------------
# An agent program on task.md tasks (transform.external_agent)
# ---------------------------------------------------------------------------

AGENT_TASKS_EXAMPLE = "example:agent-tasks"
"""The small task folder shipped in the package (``actuator/examples/agent-tasks``)."""
_AGENT_TIMEOUT_S = 600.0
_CHECK_TIMEOUT_S = 60.0
_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
_IMAGE_SETUP = re.compile(r"^\s*(RUN|COPY|ADD)\b", re.IGNORECASE | re.MULTILINE)
_SHELL_WORDS = frozenset({"cd", "exec", "export", "set", ".", "source", "env"})


def agent_tasks_folder(tasks: str) -> Path:
    """The folder ``transform.external_agent.tasks`` names; ``example:agent-tasks`` is the
    package's own."""
    if tasks.strip() == AGENT_TASKS_EXAMPLE:
        return Path(__file__).resolve().parents[2] / "examples" / "agent-tasks"
    return Path(tasks).expanduser()


def _check_script(spec: Any) -> Path | None:
    script = spec.verifier_dir / "test.sh" if spec.verifier_dir is not None else None
    return script if script is not None and script.is_file() else None


def _interpreter(script: Path) -> list[str]:
    """The interpreter ``script``'s first line names (``#!/bin/bash``), else ``/bin/sh``."""
    first = script.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
    words = first[2:].split() if first.startswith("#!") else []
    return words or ["/bin/sh"]


def _system_binds() -> list[str]:
    """bubblewrap arguments that put this system's own folders, read-only, in an empty root."""
    args: list[str] = []
    for folder in _SYSTEM_DIRS:
        path = Path(folder)
        if path.is_symlink():
            args += ["--symlink", os.readlink(folder), folder]
        elif path.is_dir():
            args += ["--ro-bind", folder, folder]
    return args


def _host_binds() -> list[str]:
    """bubblewrap arguments that put every top-level folder of this computer, read-only, in an
    empty root, but ``/proc``, ``/dev``, ``/tmp`` and ``/app``, which the sandbox makes its own."""
    args: list[str] = []
    for entry in sorted(os.listdir("/")):
        path = f"/{entry}"
        if entry in ("proc", "dev", "tmp", "app"):
            continue
        if os.path.islink(path):
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    return args


def _files(root: Path) -> dict[str, tuple[int, str]]:
    """Every file under ``root``, by relative path: its size and SHA-256."""
    out: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            out[path.relative_to(root).as_posix()] = (len(data), hashlib.sha256(data).hexdigest())
    return out


def _changed_bytes(before: Mapping[str, tuple[int, str]], after: Mapping[str, tuple[int, str]]) -> int:
    """Bytes of the files an agent added, changed or removed (0: it changed nothing)."""
    total = 0
    for name in set(before) | set(after):
        old, new = before.get(name), after.get(name)
        if old != new:
            total += max(old[0] if old else 0, new[0] if new else 0)
    return total


_HOOK_FILENAMES = frozenset(
    {"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini"}
)


def _is_hook_path(rel_posix: str) -> bool:
    """Whether ``rel_posix`` (relative to the workspace root) is a Python, pytest, or git hook."""
    parts = rel_posix.split("/")
    name = parts[-1]
    if name in _HOOK_FILENAMES or name.endswith(".pth"):
        return True
    if not name.endswith(".sample"):
        for idx in range(len(parts) - 2):
            if parts[idx] == ".git" and parts[idx + 1] == "hooks":
                return True
    return False


def _scrub_planted_hooks(
    app: Path,
    before: Mapping[str, tuple[int, str]],
) -> list[str]:
    """Delete agent-created or agent-modified hook files under ``app`` before verification.

    Pre-existing files whose size and SHA-256 still match ``before`` stay intact; symlinks at hook
    paths are always removed. Returns the sorted workspace-relative POSIX paths that were removed.
    """
    scrubbed: list[str] = []
    for path in sorted(app.rglob("*")):
        is_link = path.is_symlink()
        if not is_link and not path.is_file():
            continue
        rel = path.relative_to(app).as_posix()
        if not _is_hook_path(rel):
            continue
        if not is_link:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            current = (len(data), hashlib.sha256(data).hexdigest())
            if before.get(rel) == current:
                continue
        try:
            path.unlink()
            scrubbed.append(rel)
        except PermissionError:
            try:
                path.parent.chmod(path.parent.stat().st_mode | 0o200)
                path.unlink()
                scrubbed.append(rel)
            except OSError:
                pass
        except OSError:
            pass
    return scrubbed


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return f": {lines[-1][:300]}" if lines else ""


def external_agent_unavailable(recipe: ApplianceRecipe) -> str | None:
    """Why ``transform.external_agent`` cannot train here, before anything is spent, or ``None``:
    its task folder has no ``task.md`` task, a task has no ``verifier/test.sh`` or sets up its
    own container image (``RUN``, ``COPY`` or ``ADD`` in ``environment/Dockerfile``: that needs
    the container it describes, ``harbor:``), the computer is not Linux, bubblewrap is missing or
    cannot start a sandbox, or the command's program is not found."""
    agent = recipe.transform.external_agent
    if agent is None:
        return None
    from actuator.adapters.trl.tito_proxy import load_task_md_dir

    folder = agent_tasks_folder(agent.tasks)
    try:
        specs = load_task_md_dir(folder)
    except (OSError, ValueError) as exc:
        return f"transform.external_agent.tasks: {exc}."
    if not specs:
        return f"transform.external_agent.tasks: there is no task.md under {folder}."
    for spec in specs:
        if _check_script(spec) is None:
            return (
                f"The task {spec.task_id!r} ({spec.task_dir}) has no verifier/test.sh, the check "
                "that scores it."
            )
        dockerfile = spec.task_dir / "environment" / "Dockerfile"
        if dockerfile.is_file() and _IMAGE_SETUP.search(dockerfile.read_text(encoding="utf-8")):
            return (
                f"The task {spec.task_id!r} sets up its own container image (RUN, COPY or ADD in "
                "environment/Dockerfile), and an agent's tasks run in a sandbox on this "
                "computer's own system; train container tasks with transform.environment: "
                "harbor:<folder>."
            )
    if not sys.platform.startswith("linux"):
        return (
            "An external agent trains on Linux: it runs in a bubblewrap sandbox beside the run's "
            "vLLM server."
        )
    if shutil.which("bwrap") is None:
        return (
            "An external agent runs in a bubblewrap sandbox, and bwrap is not installed here: "
            "install the bubblewrap package (for example: apt install bubblewrap)."
        )
    probe = subprocess.run(
        ["bwrap", *_host_binds(), "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
         "--unshare-pid", "--die-with-parent", "true"],  # fmt: skip
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if probe.returncode != 0:
        return f"bubblewrap cannot start a sandbox on this computer{_last_line(probe.stderr)}."
    try:
        words = shlex.split(agent.command)
    except ValueError as exc:
        return f"transform.external_agent.command cannot be read as a shell command ({exc})."
    program = words[0] if words else ""
    beside_python = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    if (
        program
        and "=" not in program
        and program not in _SHELL_WORDS
        and shutil.which(program, path=beside_python) is None
    ):
        return (
            f"transform.external_agent.command: {program!r} is not found on this computer (looked "
            "on PATH and beside this Python)."
        )
    return None


class ExternalAgentEnvironment(RolloutEnvironment):
    """An agent program trained on BenchFlow ``task.md`` tasks (``transform.external_agent``).

    For each episode the task's ``environment/`` files (all but a Dockerfile) are copied to a
    fresh folder the agent sees as ``/app``, and ``command`` runs there under bubblewrap with the
    rest of this computer read-only (only ``/app``, ``/tmp`` and a fresh home are writable). It
    gets ``OPENAI_BASE_URL`` (and ``OPENAI_API_BASE``) with ``OPENAI_API_KEY`` for its own address
    on the run's exact-token proxy, ``ACTUATOR_MODEL`` for the model's name and ``ACTUATOR_TASK``
    for the task's text; at its timeout it and everything it started are stopped. Then the task's
    ``verifier/test.sh`` runs in a second sandbox with no network that holds only the system's own
    folders, ``/app``, ``/logs`` and the check's folder (``/verifier``, also ``/tests``), and the
    number it writes to ``/logs/verifier/reward.txt`` is the reward (BenchFlow's and Harbor's
    convention). An agent that fails before its timeout, or a check that writes no number, leaves
    the episode unscored, never 0; an agent that runs out of time is scored on what it left."""

    name = "external-agent"
    title = "Your agent on task.md tasks"
    multi_turn = True
    runs_agent = True

    def __init__(self, tasks: str, command: str, *, timeout: float | None = None) -> None:
        from actuator.adapters.trl.tito_proxy import load_task_md_dir

        self.command = command
        self.timeout = timeout
        self.folder = agent_tasks_folder(tasks)
        self.specs = load_task_md_dir(self.folder)
        self._by_id = {spec.task_id: spec for spec in self.specs}
        self.description = f"{len(self.specs)} task.md tasks from {self.folder}, run by: {command}"

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(prompt=spec.instruction, task_id=spec.task_id) for spec in self.specs
        ]

    def dataset_rows(self) -> list[dict[str, Any]]:
        return [
            {"prompt": [{"role": "user", "content": spec.instruction}], "task_id": spec.task_id}
            for spec in self.specs
        ]

    def score(self, state: Any, completion: Any, task: Any = None) -> float:
        # An agent's episode is scored by its task's check on what the agent left in /app
        # (run_episode); a bare answer gives the check nothing to look at.
        return math.nan

    def run_episode(
        self,
        row: Mapping[str, Any],
        *,
        episode_id: str,
        base_url: str,
        api_key: str,
        model: str,
    ) -> tuple[float, dict[str, Any]]:
        """Run the agent on ``row``'s task and its check; returns the reward (NaN: unscored)
        and what happened (``agent_seconds``, ``agent_timed_out``, ``diff_bytes``, and
        ``unscored`` with ``cause`` when the episode has no reward)."""
        from actuator.adapters.trl.tito_proxy import run_agent_command

        spec = self._by_id[str(row["task_id"])]
        timeout = self.timeout or spec.timeout_sec or _AGENT_TIMEOUT_S
        root = Path(tempfile.mkdtemp(prefix=f"actuator-agent-{episode_id}-"))
        try:
            app, home = root / "app", root / "home"
            source = spec.task_dir / "environment"
            if source.is_dir():
                shutil.copytree(source, app, ignore=shutil.ignore_patterns("Dockerfile"))
            else:
                app.mkdir()
            home.mkdir()
            before = _files(app)
            env = {
                **os.environ,
                "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",
                "HOME": str(home),
                "OPENAI_BASE_URL": base_url,
                "OPENAI_API_BASE": base_url,
                "OPENAI_API_KEY": api_key,
                "ACTUATOR_MODEL": model,
                "ACTUATOR_TASK": spec.instruction,
                "PYTHONUNBUFFERED": "1",
            }
            sandbox = [
                "bwrap", *_host_binds(), "--dev", "/dev", "--proc", "/proc",
                "--tmpfs", "/tmp", "--bind", str(app), "/app", "--bind", str(home), str(home),
                "--unshare-pid", "--die-with-parent", "--chdir", "/app",
            ]  # fmt: skip
            agent = run_agent_command(
                [*sandbox, "/bin/sh", "-c", self.command],
                timeout_s=timeout,
                env=env,
                cwd=root,
                log_path=root / "agent.log",
            )
            info: dict[str, Any] = {
                "agent_seconds": round(float(agent["duration_s"]), 1),
                "agent_timed_out": bool(agent["timed_out"]),
                "diff_bytes": _changed_bytes(before, _files(app)),
            }
            if agent["timed_out"]:
                logger.warning(
                    "Agent episode %s ran past its %g s and was stopped; its task's check "
                    "scores what it left.",
                    episode_id,
                    timeout,
                )
            elif not agent["ok"]:
                why = f"the agent exited with code {agent['returncode']}"
                info.update(cause="AgentFailed", unscored=why + _last_line(agent["output_tail"]))
                info["error"] = info["unscored"]
                return math.nan, info
            scrubbed = self._scrub_planted_hooks(app, before)
            if scrubbed:
                info["scrubbed_hooks"] = scrubbed
                logger.warning(
                    "Scrubbed %d agent-planted hook file(s) before check on episode %s: %s",
                    len(scrubbed),
                    episode_id,
                    ", ".join(scrubbed),
                )
            reward, why = self._check(spec, app, root)
            if why is not None:
                info.update(cause="NoReward", unscored=why, error=why)
            return reward, info
        finally:
            shutil.rmtree(root, ignore_errors=True)

    @staticmethod
    def _scrub_planted_hooks(
        app: Path,
        before: Mapping[str, tuple[int, str]],
    ) -> list[str]:
        return _scrub_planted_hooks(app, before)

    @staticmethod
    def _check(spec: Any, app: Path, root: Path) -> tuple[float, str | None]:
        from actuator.adapters.trl.tito_proxy import run_agent_command

        script = _check_script(spec)
        if script is None:
            return math.nan, f"the task {spec.task_id!r} has no verifier/test.sh"
        raw_timeout = spec.verifier.get("timeout_sec")
        timeout = (
            float(raw_timeout)
            if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool)
            and raw_timeout > 0
            else _CHECK_TIMEOUT_S
        )
        logs = root / "logs"
        (logs / "verifier").mkdir(parents=True)
        checks = str(spec.verifier_dir)
        argv = [
            "bwrap", "--unshare-all", "--die-with-parent", "--new-session", *_system_binds(),
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", str(app), "/app", "--bind", str(logs), "/logs",
            "--ro-bind", checks, "/verifier", "--ro-bind", checks, "/tests", "--chdir", "/app",
            *_interpreter(script), f"/verifier/{script.name}",
        ]  # fmt: skip
        result = run_agent_command(
            argv,
            timeout_s=timeout,
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": "/tmp",
                "LANG": "C.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            },
            cwd=root,
            log_path=root / "check.log",
        )
        if result["timed_out"]:
            return math.nan, f"the task's check ran past its {timeout:g} s"
        try:
            value = float((logs / "verifier" / "reward.txt").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return math.nan, (
                "the task's check wrote no number to /logs/verifier/reward.txt"
                + _last_line(result["output_tail"])
            )
        if not math.isfinite(value):
            return math.nan, f"the task's check wrote {value} to /logs/verifier/reward.txt"
        return value, None


def load_verifiers_environment(spec: str, **kwargs: Any) -> VerifiersEnvironmentAdapter:
    """Load a ``vf:<name>`` Prime Intellect ``verifiers`` environment into a unified adapter."""
    target = spec.removeprefix(VERIFIERS).strip() if spec.startswith(VERIFIERS) else spec.strip()
    max_tasks = kwargs.pop("max_tasks", None)
    max_turns = kwargs.pop("max_turns", None)
    runtime_opt = kwargs.get("runtime")
    runtime_cfg = kwargs.get("runtime_config")
    resolved_runtime = (
        runtime_cfg if runtime_cfg is not None else _build_vf_v1_runtime_config(runtime_opt)
    )
    vf_obj = _import_verifiers_target(target, **kwargs)
    return VerifiersEnvironmentAdapter(
        vf_obj,
        name=target,
        max_tasks=max_tasks,
        max_turns=max_turns,
        runtime_config=resolved_runtime,
    )


def load_harbor_environment(
    spec: str,
    *,
    rows: Sequence[Mapping[str, Any]] | None = None,
    **kwargs: Any,
) -> HarborEnvironmentAdapter:
    """Load a ``harbor:<path>`` folder into a unified :class:`HarborEnvironmentAdapter`."""
    from actuator.errors import ActuatorRefusal

    folder = spec.removeprefix(HARBOR).strip() if spec.startswith(HARBOR) else spec.strip()
    if importlib.util.find_spec("harbor") is None:
        raise ActuatorRefusal(
            "transform.environment: a Harbor task set requires the `harbor` package, which is not installed."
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
    modules: dict[Any, Any] = {}
    factory = _function(raw, "transform.environment", modules)
    return CallableEnvironmentAdapter(factory, name=raw)


# ---------------------------------------------------------------------------
# Opt-in Loop-Owning External Harness Runtime (Harbor + OpenEnv + Guard)
# ---------------------------------------------------------------------------


def _sanitize_harness_id(raw: str | None, *, default: str = "actuator-harness") -> str:
    import re

    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", str(raw or "").strip()).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        return default
    return cleaned[:64]


def resolve_harness_runtime_options(recipe: Any) -> dict[str, Any]:
    """Defensively read opt-in external-harness settings from ``recipe.transform`` and ``recipe``.

    Every field is read through ``getattr`` so this module stays decoupled from schema extensions.
    """
    import os

    transform = getattr(recipe, "transform", None)
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    names = harness_names(recipe)

    raw_eff_flag = getattr(transform, "efficiency_shaping", None)
    if raw_eff_flag is None:
        raw_eff_flag = getattr(recipe, "efficiency_shaping", None)
    raw_eff_weight = getattr(transform, "efficiency_weight", None)
    if raw_eff_weight is None:
        raw_eff_weight = getattr(recipe, "efficiency_weight", None)
    if raw_eff_flag is not None:
        eff_enabled = bool(raw_eff_flag)
    elif raw_eff_weight is not None:
        eff_enabled = float(raw_eff_weight) > 0.0
    else:
        eff_enabled = False
    eff_weight = float(raw_eff_weight) if raw_eff_weight is not None else 0.1
    raw_tool_budget = (
        getattr(transform, "efficiency_tool_budget", None)
        or getattr(transform, "default_tool_budget", None)
        or getattr(recipe, "default_tool_budget", None)
        or 30.0
    )
    raw_family_budgets = (
        getattr(transform, "family_tool_budgets", None)
        or getattr(recipe, "family_tool_budgets", None)
        or {}
    )
    family_tool_budgets = (
        {str(k): float(v) for k, v in raw_family_budgets.items()}
        if isinstance(raw_family_budgets, Mapping)
        else {}
    )

    raw_tw_mode = (
        getattr(transform, "token_weight_mode", None)
        or getattr(transform, "harness_token_weight_mode", None)
        or getattr(recipe, "token_weight_mode", None)
    )
    if raw_tw_mode is None and str(trainer_args.get("loss_type", "")).strip().lower() == "dr_grpo":
        raw_tw_mode = "dr_grpo"
    token_weight_mode = str(raw_tw_mode or "uniform").strip().lower()
    if token_weight_mode not in ("uniform", "dr_grpo"):
        token_weight_mode = "uniform"

    raw_guard = bool(getattr(transform, "guard", False) or getattr(recipe, "guard", False))
    raw_plugins = (
        getattr(transform, "guard_plugins", None)
        or getattr(transform, "safeagents_plugins", None)
        or getattr(recipe, "guard_plugins", None)
        or ()
    )
    if isinstance(raw_plugins, str):
        guard_plugins = tuple(p.strip() for p in raw_plugins.split(",") if p.strip())
    elif isinstance(raw_plugins, Sequence):
        guard_plugins = tuple(str(p).strip() for p in raw_plugins if str(p).strip())
    else:
        guard_plugins = ()

    default_lora = f"actuator-{names[0]}" if names else "actuator-harness"
    raw_lora_name = (
        getattr(transform, "vllm_lora_name", None)
        or getattr(recipe, "vllm_lora_name", None)
        or default_lora
    )
    vllm_lora_name = _sanitize_harness_id(str(raw_lora_name), default="actuator-harness")

    raw_exec = (
        getattr(transform, "execution_mode", None)
        or getattr(recipe, "execution_mode", None)
        or None
    )
    execution_mode = str(raw_exec).strip().lower() if raw_exec else None

    raw_allow_env = getattr(transform, "allow_task_env", None) or ()
    if isinstance(raw_allow_env, str):
        allow_task_env = tuple(k.strip() for k in raw_allow_env.split(",") if k.strip())
    elif isinstance(raw_allow_env, Sequence):
        allow_task_env = tuple(str(k).strip() for k in raw_allow_env if str(k).strip())
    else:
        allow_task_env = ()

    raw_task_ids = getattr(transform, "task_ids", None) or getattr(recipe, "task_ids", None)
    task_ids = (
        tuple(str(t).strip() for t in raw_task_ids if str(t).strip())
        if isinstance(raw_task_ids, Sequence) and not isinstance(raw_task_ids, (str, bytes))
        else None
    )

    raw_patch_dir = (
        getattr(transform, "harness_patch_dir", None)
        or getattr(recipe, "harness_patch_dir", None)
    )
    patch_dir = Path(str(raw_patch_dir)) if raw_patch_dir else None

    raw_init_adapter = (
        getattr(transform, "init_adapter_path", None)
        or getattr(recipe, "init_adapter_path", None)
    )
    init_adapter_path = Path(str(raw_init_adapter)) if raw_init_adapter else None

    raw_run_id = os.environ.get("ACTUATOR_RUN_ID") or getattr(
        getattr(recipe, "run", None), "id", None
    )
    run_id = _sanitize_harness_id(raw_run_id, default="run-harness")

    return {
        "harnesses": names,
        "guard": raw_guard,
        "guard_plugins": guard_plugins,
        "efficiency_shaping": eff_enabled,
        "efficiency_weight": eff_weight,
        "default_tool_budget": float(raw_tool_budget),
        "family_tool_budgets": family_tool_budgets,
        "token_weight_mode": token_weight_mode,
        "vllm_lora_name": vllm_lora_name,
        "execution_mode": execution_mode,
        "vllm_sleep_level": int(getattr(transform, "vllm_sleep_level", None) or 1),
        "max_concurrent_containers": getattr(transform, "max_concurrent_containers", None),
        "sandbox": str(getattr(transform, "sandbox", None) or "docker"),
        "agent_timeout_sec": float(getattr(transform, "agent_timeout_sec", None) or 600.0),
        "agent_step_limit": int(getattr(transform, "agent_step_limit", None) or 30),
        "allow_task_env": allow_task_env,
        "pids_limit": int(getattr(transform, "pids_limit", None) or 256),
        "memory_mb": int(getattr(transform, "memory_mb", None) or 4096),
        "harness_patch_dir": patch_dir,
        "init_adapter_path": init_adapter_path,
        "task_ids": task_ids,
        "acl_scope": str(
            getattr(transform, "acl_scope", None)
            or getattr(recipe, "acl_scope", None)
            or "org"
        ),
        "run_id": run_id,
    }


def build_harness_targets(recipe: Any, *, model_name: str | None = None) -> tuple[Any, ...]:
    """Build frozen :class:`~actuator.harness.contracts.HarnessTarget` objects for ``recipe``.

    Every training rollout asks for the run's declared ``training.enable_thinking``
    (:func:`~actuator.harness.contracts.harness_training_reasoning_effort`), as TRL's own GRPO
    generation does through ``chat_template_kwargs``; the receipt, verdict and bundle record the
    same setting as the adapter's ``trained_reasoning``."""
    from actuator.harness.contracts import HarnessTarget, harness_training_reasoning_effort

    opts = resolve_harness_runtime_options(recipe)
    dataset_spec = str(getattr(recipe.transform, "environment", None) or "")
    target_model = model_name or str(recipe.model)
    reasoning_effort = harness_training_reasoning_effort(recipe)
    return tuple(
        HarnessTarget(
            name=name,
            dataset=dataset_spec,
            sandbox=opts["sandbox"],
            model=target_model,
            reasoning_effort=reasoning_effort,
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
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.schema import hub_source

    opts = resolve_harness_runtime_options(recipe)
    task_dirs: list[Path] = []

    dataset = getattr(recipe.transform, "dataset", None)
    if dataset:
        from actuator.data.rows import split_parts, validate

        parts = split_parts(dataset)
        if parts is not None and "train" in parts:
            read = validate(parts["train"])
            all_tasks = discover_harbor_tasks(Path(read.tasks))
            by_name = {p.name: p for p in all_tasks}
            for row in read.rows:
                idx = row.get("task_index")
                tname = str(row.get("task") or "")
                if tname and tname in by_name:
                    task_dirs.append(by_name[tname])
                elif isinstance(idx, int) and 0 <= idx < len(all_tasks):
                    task_dirs.append(all_tasks[idx])

    if not task_dirs:
        env_spec = str(getattr(recipe.transform, "environment", None) or "").strip()
        raw_target = env_spec.removeprefix(HARBOR).strip() if env_spec.startswith(HARBOR) else env_spec
        if not raw_target:
            raise ActuatorRefusal(
                "transform.harness requires a Harbor task set (transform.environment: harbor:<path_or_hub_id>)."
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
            except Exception as exc:  # noqa: BLE001 - every Hub failure is reported plainly
                raise ActuatorRefusal(
                    f"Could not download the Harbor task set {raw_target!r} (not reachable and "
                    f"not in the local cache): {type(exc).__name__}: {str(exc).rstrip('.')}. "
                    "Nothing was run."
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
    """Mark turns containing guard block notices and zero correctness on blocked episodes."""
    from dataclasses import replace

    from actuator.harness.guard_proxy import has_guard_block_notice

    out: list[Any] = []
    for res in results:
        updated_turns = []
        detected_blocks = 0
        for turn in getattr(res, "turns", ()):
            blocked = bool(turn.guard_blocked) or has_guard_block_notice(turn.assistant_text)
            if blocked:
                detected_blocks += 1
            if blocked != bool(turn.guard_blocked):
                updated_turns.append(replace(turn, guard_blocked=True))
            else:
                updated_turns.append(turn)
        total_blocks = max(int(getattr(res, "guard_blocks", 0) or 0), detected_blocks)
        if total_blocks > 0 and (
            total_blocks != res.guard_blocks or res.correctness != 0.0 or res.reward != 0.0
        ):
            out.append(
                replace(
                    res,
                    turns=tuple(updated_turns),
                    guard_blocks=total_blocks,
                    correctness=0.0,
                    reward=0.0,
                )
            )
        elif updated_turns and tuple(updated_turns) != res.turns:
            out.append(replace(res, turns=tuple(updated_turns)))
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
    """Score one external-harness rollout group with guard zeroing, optional efficiency shaping,
    optional GracefulRL abstention scoring, verifier-error exclusion, and ``uniform`` / ``dr_grpo``
    group-relative advantages.

    Returns ``(normalized_results, rewards, advantages, reward_mean, reward_std)``.
    """
    from actuator.adapters.trl.harness_grpo import (
        EfficiencyShaperConfig,
        shape_group_rewards,
    )

    normalized = _apply_guard_block_flags(results)
    if not normalized:
        return [], [], [], math.nan, math.nan

    cfg = shaper_config if shaper_config is not None else EfficiencyShaperConfig(enabled=False)
    shaped = shape_group_rewards(
        normalized,
        config=cfg,
        family_tool_budget=family_tool_budget,
    )

    valid_indices: list[int] = []
    rewards: list[float] = []
    for idx, (res, val) in enumerate(zip(normalized, shaped, strict=True)):
        is_valid = bool(res.ok and res.infra_error is None and math.isfinite(val))
        if is_valid:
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
        wrapper = GracefulRewardWrapper(
            lambda comps, **_: valid_raw,
            group_size=len(valid_indices),
        )
        graceful_vals = wrapper.score_group(valid_comps, valid_raw)
        for i, raw_r, gval in zip(valid_indices, valid_raw, graceful_vals, strict=True):
            # Preserve efficiency-shaping deltas on solved episodes instead of flattening them to 1.0.
            shaping_delta = (rewards[i] - raw_r) if raw_r > wrapper.correct_threshold else 0.0
            rewards[i] = float(gval) + shaping_delta

    valid_vals = [rewards[i] for i in valid_indices]
    mean_r = sum(valid_vals) / len(valid_vals)
    var_r = sum((v - mean_r) ** 2 for v in valid_vals) / len(valid_vals)
    std_r = math.sqrt(var_r)

    for i in valid_indices:
        diff = rewards[i] - mean_r
        if token_weight_mode == "dr_grpo":
            advantages[i] = diff
        else:
            advantages[i] = 0.0 if std_r < 1e-8 else diff / (std_r + 1e-8)

    return normalized, rewards, advantages, mean_r, std_r


def audit_episode_logprobs(
    results: Sequence[Any],
) -> tuple[list[Any], list[bool], int, int]:
    """Validate that every training turn carries aligned finite per-token logprobs.

    NEVER fabricates ``0.0`` logprobs. Episodes with missing, mismatched, or non-finite
    per-token logprobs on any non-empty turn have ``turn_mismatch`` incremented and are
    marked unusable (``logprobs_ok[i] = False``) so they are dropped from the training
    batch and surfaced in ``GrpoHealthMonitor``.

    Returns ``(annotated_results, logprobs_ok, dropped_count, eligible_count)``.
    """
    from dataclasses import replace

    annotated: list[Any] = []
    logprobs_ok: list[bool] = []
    dropped = 0
    eligible = 0

    for res in results:
        valid_turns = [t for t in getattr(res, "turns", ()) if t.prompt_ids and t.output_ids]
        bad_turns = 0
        for turn in valid_turns:
            lps = getattr(turn, "output_logprobs", ())
            if len(lps) != len(turn.output_ids) or any(
                not math.isfinite(float(lp)) for lp in lps
            ):
                bad_turns += 1

        is_candidate = bool(
            getattr(res, "ok", False)
            and getattr(res, "infra_error", None) is None
            and valid_turns
        )
        if bad_turns > 0:
            prev_mm = max(0, int(getattr(res, "turn_mismatch", 0) or 0))
            annotated.append(replace(res, turn_mismatch=prev_mm + bad_turns))
            logprobs_ok.append(False)
            if is_candidate:
                eligible += 1
                dropped += 1
        else:
            annotated.append(res)
            if is_candidate:
                eligible += 1
                logprobs_ok.append(True)
            else:
                logprobs_ok.append(False)

    return annotated, logprobs_ok, dropped, eligible


class HarborOpenEnvRolloutWorker:
    """In-process ``RolloutWorkerProtocol`` bridging ``HarborOpenEnvBridge`` into
    :class:`~actuator.adapters.trl.harness_grpo.HarnessAsyncGRPOTrainer`.

    Drives external loop-owning harnesses over local Docker containers, routes each prompt group
    deterministically to one harness (``route_group_to_harness``), optionally fronts vLLM with
    :class:`~actuator.harness.guard_proxy.GuardProxyServer`, applies opt-in success-gated
    ``shape_group_rewards``, records live diagnostics into ``GrpoHealthMonitor``, and emits exact
    token-ID / logprob TRL ``RolloutSample`` objects without re-tokenization drift.
    """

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
        import queue as std_queue
        import threading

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

        # Wire bounded concurrency and per-rollout heartbeat callback onto the bridge.
        if (
            self.max_concurrent_containers is not None
            and hasattr(self.bridge, "_max_concurrent_containers")
        ):
            self.bridge._max_concurrent_containers = self.max_concurrent_containers
        if hasattr(self.bridge, "_on_rollout_complete"):
            prev_cb = getattr(self.bridge, "_on_rollout_complete", None)

            def _heartbeat_hook(res: Any, _prev: Any = prev_cb) -> None:
                self._emit_heartbeat(res)
                if callable(_prev):
                    _prev(res)

            self.bridge._on_rollout_complete = _heartbeat_hook

        # Expose `_loop_kwargs` (for `lora_name` and checkpoint `dataset_start_index`) and
        # `token_allowance` (for TRL 1.19+ `RolloutQueueDataset` backpressure).
        from types import SimpleNamespace

        self._loop_kwargs: dict[str, Any] = {"dataset_start_index": 0}
        if vllm_lora_name:
            self._loop_kwargs["lora_name"] = str(vllm_lora_name)
        self.token_allowance = SimpleNamespace(value=2**62)

        self.rollout_buffer: std_queue.Queue[Any] = std_queue.Queue(maxsize=max(4, queue_maxsize))
        self.metrics_queue: std_queue.Queue[dict[str, Any]] = std_queue.Queue()

        self._lock = threading.Lock()
        self._model_version = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._guard_server: Any = None
        self._last_heartbeat = 0.0
        self._fatal_error: BaseException | None = None

    def _active_model_name(self) -> tuple[str, int]:
        with self._lock:
            ver = self._model_version
        lora_name = str(self._loop_kwargs.get("lora_name") or "").strip()
        if lora_name and ver > 0:
            return f"{lora_name}-v{ver}", ver
        return self.base_model_name, ver

    def update_model_version(self, model_version: int) -> None:
        with self._lock:
            self._model_version = max(0, int(model_version))

    def guard_stats(self) -> dict[str, Any] | None:
        server = self._guard_server
        return server.stats() if server is not None else None

    def start(self) -> None:
        import threading
        import time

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

            guard = ToolCallGuard(plugins=self.guard_plugins)
            server = GuardProxyServer(self.llm_url, guard=guard)
            server.start()
            self._guard_server = server

        self._thread = threading.Thread(
            target=self._run_loop,
            name="actuator-harness-rollouts",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        request_cancel = getattr(self.bridge, "request_cancel", None)
        if callable(request_cancel):
            try:
                request_cancel()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Harbor bridge request_cancel ignored error: %s", exc)
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=15.0)
        server = self._guard_server
        self._guard_server = None
        if server is not None:
            try:
                server.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("GuardProxyServer stop ignored error: %s", exc)
        cleanup_active = getattr(self.bridge, "cleanup_active_batches", None)
        if callable(cleanup_active):
            try:
                cleanup_active()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Harbor active batch cleanup ignored error: %s", exc)
            return
        run_id = getattr(self.bridge, "run_id", None)
        if run_id:
            try:
                from actuator.adapters.trl.harbor_openenv import cleanup_run_containers

                cleanup_run_containers(str(run_id))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Harbor run container cleanup ignored error: %s", exc)

    def _emit_heartbeat(self, _result: Any = None) -> None:
        import time

        self._last_heartbeat = time.monotonic()

    def check_health(self, stale_after_s: float) -> None:
        import time

        if self._fatal_error is not None:
            raise RuntimeError(
                f"External harness rollout worker failed: {self._fatal_error}"
            ) from self._fatal_error
        thread = self._thread
        if thread is not None and not thread.is_alive() and not self._stop_event.is_set():
            raise RuntimeError("External harness rollout worker thread exited unexpectedly.")
        if (
            self._last_heartbeat > 0.0
            and stale_after_s > 0.0
            and (time.monotonic() - self._last_heartbeat) > stale_after_s
        ):
            raise TimeoutError(
                f"External harness rollout worker made no progress for >{stale_after_s:.0f}s."
            )

    def _run_loop(self) -> None:
        import queue as std_queue
        import time
        import uuid

        trl_tree_mode = False
        try:
            import numpy as np
            from trl.trainer.async_grpo_trainer import (
                Rollout,
                RolloutSample,
                TurnRecord,
                _chain_to_sequences,
            )

            trl_tree_mode = True
        except ImportError:
            np = None  # type: ignore[assignment]
            Rollout = None  # type: ignore[assignment,misc]
            from trl.experimental.async_grpo.async_rollout_worker import (
                RolloutSample,
                TurnRecord,
                _chain_to_sequences,
            )

        from actuator.adapters.trl.harness_grpo import route_group_to_harness
        from actuator.harness.contracts import RolloutRequest

        start_offset = max(0, int(self._loop_kwargs.get("dataset_start_index") or 0))
        group_seq = 0
        try:
            while not self._stop_event.is_set():
                effective_concurrency = self.max_concurrent_containers or self.num_generations
                max_groups = max(1, effective_concurrency // self.num_generations)
                if self.rollout_buffer.maxsize > 0:
                    free_slots = max(0, self.rollout_buffer.maxsize - self.rollout_buffer.qsize())
                    buffer_groups = max(1, free_slots // self.num_generations)
                    groups_per_batch = min(max_groups, buffer_groups)
                else:
                    groups_per_batch = max_groups

                active_model, model_ver = self._active_model_name()
                guard_url = self._guard_server.url if self._guard_server is not None else None

                batch_groups: list[tuple[int, Path, str, list[Any]]] = []
                batch_requests: list[Any] = []
                batch_harness: str | None = None
                # All groups in one bridge call share one CaptureServer (max_model_calls) and run
                # concurrently under Semaphore(max_concurrent_containers), so wall time stays O(1)
                # parallel batch (avoiding extra LoRA staleness) while never mixing harnesses.
                for offset in range(groups_per_batch):
                    cur_group_seq = group_seq + offset
                    prompt_idx = start_offset + cur_group_seq
                    task_dir = self.task_dirs[prompt_idx % len(self.task_dirs)]
                    group_id_str = f"g{prompt_idx}-{task_dir.name}"
                    chosen_harness = route_group_to_harness(
                        group_id_str,
                        self.harness_order,
                        seed=self.seed,
                    )
                    if batch_harness is not None and chosen_harness != batch_harness:
                        break
                    batch_harness = chosen_harness
                    target = self.targets_by_name[chosen_harness]
                    reqs = [
                        RolloutRequest(
                            task_id=task_dir.name,
                            task_dir=task_dir,
                            harness=target,
                            llm_url=self.llm_url,
                            model_name=active_model,
                            group_id=group_id_str,
                            attempt_idx=attempt_idx,
                            harness_patch_dir=self.harness_patch_dir,
                            guard_url=guard_url,
                            seed=self.seed + prompt_idx * self.num_generations + attempt_idx,
                            capture_tokens=True,
                        )
                        for attempt_idx in range(self.num_generations)
                    ]
                    batch_groups.append((cur_group_seq, task_dir, group_id_str, reqs))
                    batch_requests.extend(reqs)

                all_results = self.bridge.run_rollouts(batch_requests)
                if self._stop_event.is_set():
                    break
                self._emit_heartbeat()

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
                    and len(unmatched) == len(all_results)
                    and len(all_results) == len(batch_requests)
                    and all(not getattr(r, "group_id", None) for r in all_results)
                ):
                    # Positional fallback only when a stub bridge omits group_id on every result.
                    pos = 0
                    for _, _, gid, reqs in batch_groups:
                        by_group[gid] = list(all_results[pos : pos + len(reqs)])
                        pos += len(reqs)
                    unmatched = []
                if unmatched:
                    raise RuntimeError(
                        f"Bridge returned {len(unmatched)} rollout result(s) with unrecognized "
                        f"group_id(s) for batch {[gid for _, _, gid, _ in batch_groups]!r}."
                    )
                for _, _, gid, reqs in batch_groups:
                    if len(by_group[gid]) != len(reqs):
                        raise RuntimeError(
                            f"Bridge returned {len(by_group[gid])}/{len(reqs)} rollout result(s) "
                            f"for group {gid!r}."
                        )

                for cur_group_seq, task_dir, group_id_str, _reqs in batch_groups:
                    if self._stop_event.is_set():
                        break
                    results = by_group[group_id_str]

                    normalized, rewards, advantages, reward_mean, reward_std = (
                        compute_harness_group_rewards_and_advantages(
                            results,
                            shaper_config=self.efficiency_shaper,
                            token_weight_mode=self.token_weight_mode,
                            family_tool_budget=self.family_tool_budgets.get(task_dir.name),
                            graceful_abstention=self.graceful_abstention,
                        )
                    )
                    annotated, logprobs_ok, dropped_lp, eligible_lp = audit_episode_logprobs(
                        normalized
                    )
                    self.health_monitor.record_group(annotated)
                    health = self.health_monitor.summary()

                    metric_row: dict[str, Any] = {
                        "harness/healthy": 1.0 if health["healthy"] else 0.0,
                        "harness/zero_spread_rate": float(health["zero_spread_rate"]),
                        "harness/verifier_error_rate": float(health["verifier_error_rate"]),
                        "harness/guard_block_rate": float(health["guard_block_rate"]),
                        "harness/turn_mismatch_rate": float(health["turn_mismatch_rate"]),
                        "harness/compaction_rate": float(health["compaction_rate"]),
                    }
                    if math.isfinite(reward_mean):
                        metric_row["reward"] = float(reward_mean)
                    if math.isfinite(reward_std):
                        metric_row["reward_std"] = float(reward_std)
                    self.metrics_queue.put(metric_row)

                    if eligible_lp > 0 and (dropped_lp / eligible_lp) > 0.5:
                        raise RuntimeError(
                            f"Dropped {dropped_lp}/{eligible_lp} "
                            f"({100.0 * dropped_lp / eligible_lp:.1f}%) rollout episodes in group "
                            f"{group_id_str!r} due to missing or mismatched per-token logprobs; "
                            "refusing to fabricate 0.0 logprobs."
                        )

                    for res, rew, adv, lp_ok in zip(
                        annotated, rewards, advantages, logprobs_ok, strict=True
                    ):
                        if self._stop_event.is_set():
                            break
                        if not (res.ok and res.infra_error is None and math.isfinite(rew) and lp_ok):
                            continue
                        turn_records = [
                            TurnRecord(
                                list(t.prompt_ids),
                                list(t.output_ids),
                                list(t.output_logprobs),
                            )
                            for t in res.turns
                            if t.prompt_ids and t.output_ids
                        ]
                        if not turn_records:
                            continue
                        rollout_id = f"{group_id_str}-{res.attempt_idx}-{uuid.uuid4().hex[:8]}"
                        prompt_msg = [{"role": "user", "content": res.task_id}]
                        comp_msg = [{"role": "assistant", "content": res.final_text}]
                        if trl_tree_mode:
                            sequences, _tally = _chain_to_sequences(
                                Rollout(
                                    completion=comp_msg,
                                    completion_ids=[],
                                    turns=turn_records,
                                    rollout_id=rollout_id,
                                )
                            )
                        else:
                            sequences, _tally = _chain_to_sequences(
                                turn_records, rollout_id, self.fork_threshold_tokens
                            )
                        sample_metrics = {
                            "reward": float(rew),
                            "reward_std": float(reward_std) if math.isfinite(reward_std) else 0.0,
                            "tools/call_frequency": float(res.n_tool_calls),
                        }
                        for seq in sequences:
                            if trl_tree_mode:
                                n_tok = len(seq.input_ids)
                                sampling_mask = list(
                                    getattr(seq, "sampling_mask", None)
                                    or [[] for _ in range(n_tok)]
                                )
                                sample = RolloutSample(
                                    prompt=prompt_msg,
                                    completion=comp_msg,
                                    input_ids=np.asarray(seq.input_ids, dtype=np.int64),
                                    completion_mask=np.asarray(seq.completion_mask, dtype=np.int64),
                                    old_log_probs=np.asarray(seq.old_log_probs, dtype=np.float32),
                                    sampling_mask=sampling_mask,
                                    sampler_ids=np.empty((n_tok, 0), dtype=np.int64),
                                    sampler_log_probs=np.empty((n_tok, 0), dtype=np.float32),
                                    advantage=float(adv),
                                    model_version=model_ver,
                                    group_id=cur_group_seq,
                                    metrics=dict(sample_metrics),
                                    enqueued_at=time.time(),
                                )
                            else:
                                sample = RolloutSample(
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
                            while not self._stop_event.is_set():
                                try:
                                    self.rollout_buffer.put(sample, timeout=0.25)
                                    break
                                except std_queue.Full:
                                    self._emit_heartbeat()
                                    continue

                group_seq += len(batch_groups)
        except BaseException as exc:
            if not self._stop_event.is_set():
                self._fatal_error = exc
                logger.exception("HarborOpenEnvRolloutWorker crashed")
