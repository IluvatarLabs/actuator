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

**A container task set** (``transform.environment: harbor:<task set>``) is TRL's own Harbor
integration, used as TRL documents it (``trl/experimental/harbor/_spec.py:15-37``): one
``HarborSpec`` over the tasks (:func:`task_set`), whose three properties are GRPO's dataset, its
environment factory and its reward; each task is a folder with an instruction, a container and
tests, played by TRL's built-in agent in Docker, the spec's own defaults
(``_spec.py:138-147``), and its tests are its reward. Its tasks are the data, so the data step
splits them and the verdict plays the unseen ones once each through TRL's own GRPO evaluation
(:func:`play`), with the settings training plays them with (:func:`play_settings`). Nothing here
plays a rollout, starts a container or installs anything. A task whose container cannot be
started, or which cannot be scored, fails its own answer and the run goes on (:func:`_task_env`):
in training that answer trains nothing, is counted for the receipt (:func:`unscored`), and a first
step with no answer scored refuses the run (:func:`_training_spec`); in a measurement that task
is left out of the comparison for both models, and a measurement that could play no task refuses
the run (:func:`play`). TRL stops a task's container when its environment starts the next task (``trl/experimental/harbor/_env.py:107``); every container a run's
tasks were played in is removed by the process that launched the run once the process that played
them has ended, however it ended, found by Docker's own record of the run's task folder
(``cli/launch.task_folder``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import importlib
import importlib.util
import inspect
import logging
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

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
    "BUILTIN_ENV",
    "UNSCORED_SHARE",
    "VERIFIERS",
    "CallableEnvironmentAdapter",
    "HarborEnvironmentAdapter",
    "VerifiersEnvironmentAdapter",
    "environment_unavailable",
    "load_harbor_environment",
    "load_verifiers_environment",
    "play",
    "play_settings",
    "resolve_environment",
    "task_set",
    "task_set_unavailable",
    "tools_unavailable",
    "train_tasks",
    "trainer_kwargs",
    "trains_on_builtin_env",
    "trains_on_managed_env",
    "trains_on_tasks",
    "trains_on_verifiers",
    "unscored",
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

    from actuator.recipes.flows import FlowError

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
    from actuator.recipes.flows import FlowError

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


def trains_on_verifiers(recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's ``transform.environment`` is a ``verifiers`` environment (``vf:<name>``)."""
    environment = recipe.transform.environment
    return environment is not None and environment.startswith(VERIFIERS)


def trains_on_builtin_env(recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's ``transform.environment`` is a built-in environment (``env:<name>``)."""
    environment = recipe.transform.environment
    return environment is not None and environment.startswith(BUILTIN_ENV)


def trains_on_managed_env(recipe: ApplianceRecipe) -> bool:
    """Whether ``transform.environment`` names a managed environment (``harbor:``, ``vf:``, or ``env:``)."""
    return (
        trains_on_tasks(recipe)
        or trains_on_verifiers(recipe)
        or trains_on_builtin_env(recipe)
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
    from trl.experimental.harbor import HarborSpec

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
    """The environment a task is played in, in training and in :func:`play`: TRL's own
    (``HarborBashEnv``, the spec's ``agent="bash"``, ``trl/experimental/harbor/_env.py:209-226``),
    but that a task whose container cannot be started, or which cannot be scored, fails its own
    answer and not the run.

    TRL raises such a failure (``reset``, ``:71-76``; ``reward``, ``:86-97``; neither catches, nor
    does GRPO's trainer around ``reset``, ``grpo_trainer.py:2451``, or the reward,
    ``:1674-1728``), so one task ends the run. Harbor's own trial runner records it on that trial,
    stops its environment and goes on with the others (0.25.0 ``trial/trial.py:601-631``,
    ``:2039-2060``), and its job counts the trials that failed by the failure's class
    (``models/job/result.py:152-157``); Prime Intellect's environments record it on that rollout
    ("A bad rollout is data, not a crash", ``verifiers/v1/errors.py:16-18``;
    ``v1/rollout.py:538-540``), and prime-rl trains on the rollouts that did not fail
    (``orchestrator/algo/base.py:11-24``) and logs one warning for each that did
    (``orchestrator/dispatcher.py:680-686``). Here the same, in TRL's own terms: the failed
    answer's reward is NaN, which GRPO's trainer takes as an answer no reward function could
    score, as it takes ``None`` (``grpo_trainer.py:1724``), left out of its group's baseline and
    given no advantage (``:2821-2876``), so it trains nothing. NaN, not ``None``, because the
    spec's reward is ``float(env.reward)`` (``_spec.py:53-62``). The task's container is stopped
    at once, as Harbor's trial stops its environment; whatever a stop leaves is removed by the
    launcher (``cli/launch.after_playing``). One warning, in the run's ``training.log``, names the
    task, the failure and what to do (:func:`_failure`), which the environment keeps as
    ``failed`` for the run's count (:func:`_training_spec`, :func:`unscored`) and :func:`play`.

    Only a failure raised through Harbor counts (:func:`_from_container`); anything else rises as
    it is. A tool's failure inside a running task is TRL's already: it is the tool call's result
    (``grpo_trainer.py:2056-2066``)."""
    import math

    from trl.experimental.harbor import HarborBashEnv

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
    """TRL's ``HarborSpec`` with its reward (``_spec.py:53-62``, :func:`_task_env`'s NaN for a
    failed answer) counted for the receipt (:func:`unscored`), and checked once, on the first
    batch of answers the run plays: where not one of them could be scored, the run is refused
    there, naming the first failure and what to do, rather than training on nothing and finding
    it at the end. Later batches whose answers all fail go on and are counted, since a registry
    or a container can fail for a while; prime-rl goes on too, and warns once for each
    batch-equivalent that gave nothing to train (``orchestrator/train_sink.py:337-347``). The
    reward keeps TRL's name, so the metrics TRL logs by it are as before."""
    from trl.experimental.harbor import HarborSpec

    class TrainingTasks(HarborSpec):
        @functools.cached_property
        def reward_funcs(self) -> Any:
            return _counted(HarborSpec.reward_funcs.fget(self))

    return TrainingTasks


UNSCORED_SHARE = "frac_answers_unscored"
"""The share of a batch's answers whose task failed, which the run's reward logs through TRL's own
``log_metric`` (``grpo_trainer.py:1660-1671``, averaged over the processes at ``:2913-2921`` and
over the steps of a logging window at ``:3373-3392``), so each progress row's ``extra`` carries the
share of that window's answers not scored, which the run's progress line shows while it is not
zero (``cli/live.ProgressView``): the mid-run warning prime-rl gives when it discards answers
(``orchestrator/orchestrator.py:612-620``), through a channel the run already has."""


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
    """Why the recipe's container task set cannot be trained here, before anything is spent, or
    ``None`` (and ``None`` for a recipe that names none): ``transform.dataset`` is not the split
    of a task set the data step wrote, or that split was made from another task set than the
    one ``transform.environment`` names (the part read back names it, ``Validated.path``; the
    receipt names the environment and training plays the split, so they must be one); the
    ``harbor`` package is not installed (the installer's
    ``--with-harbor``); ``docker`` is not on the path; a task takes an environment variable from
    this computer that is not set here (:func:`_variables_unset`). Each is one plain sentence that
    names what is missing and the fix; the caller ends it. Nothing is installed or started. Whether
    the model can play a task's tools is :func:`tools_unavailable`'s, asked of every run that plays
    tools."""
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

        return (
            "transform.environment: a container task set is played by the harbor package, "
            "which is not installed here. It runs on Linux, with Python 3.12 or newer: "
            f"{install_command('harbor')}."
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


def tools_unavailable(recipe: ApplianceRecipe) -> str | None:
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
        if not env.multi_turn and not env.tools_schema:
            return None
    if tools is None and environment is not None and environment.startswith(VERIFIERS):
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
    tokenizer = _tokenizer(recipe, images=False)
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
    ``HarborEnv._run`` (TRL 1.14.2 ``trl/experimental/harbor/_env.py:67-69``), the one call
    through which TRL drives every Harbor operation on a task, its start (``:71-74``,
    ``:101-123``), its commands (``:78-80``), its verifier (``:87-96``, ``:162-182``) and its
    teardown (``:184-193``), and which raises again what Harbor and its container backend raised
    (``concurrent.futures.Future.result``). The call, not a list of Harbor's exception classes,
    decides, since whatever Harbor or its backend raises while TRL plays a task reaches TRL
    through it. Read from the frames the exception was raised through (the standard library's
    ``traceback.walk_tb``): the environment is that call's ``self``."""
    import traceback

    from trl.experimental.harbor import HarborEnv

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
        self._explicit_reward: float | None = None
        self.rewards: dict[str, _MinimalVerifiersReward | None] = {}
        self.metrics: dict[str, float | None] = {}
        self.info: dict[str, Any] = {}
        self.extra_usage: list[Any] = []
        self.dropped: Any = None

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


def _import_verifiers_target(target: str, **kwargs: Any) -> Any:
    """Resolve a ``vf:<target>`` specification into a live ``verifiers`` env or taskset object."""
    from actuator.errors import ActuatorRefusal
    from actuator.probes.reward import _file_entry, _file_problem, _run_file

    clean = target.strip()
    if not clean:
        raise ActuatorRefusal(
            "transform.environment: vf: is followed by no environment name. "
            "Name a verifiers environment such as vf:gsm8k or vf:path/to/env.py:load_environment."
        )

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

    # 3. Try the installed `verifiers` package (`load_environment` or v1 `load_taskset`).
    if _module_exists(_VERIFIERS_ROOT):
        vf_mod = importlib.import_module(_VERIFIERS_ROOT)
        loader = getattr(vf_mod, "load_environment", None)
        if callable(loader):
            try:
                return loader(clean, **kwargs)
            except Exception as exc:  # noqa: BLE001 - fall through to plugin/module resolution
                logger.debug("verifiers.load_environment(%r) fell through: %s", clean, exc)
        v1_loaders_name = f"{_VERIFIERS_ROOT}.v1.utils.loaders"
        if _module_exists(v1_loaders_name):
            v1_loaders = importlib.import_module(v1_loaders_name)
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
            v1_load_env = getattr(v1_loaders, "load_environment", None)
            env_config_type = getattr(v1_loaders, "env_config_type", None)
            if callable(v1_load_env) and callable(env_config_type):
                try:
                    env_cfg_cls = env_config_type(clean)
                    payload = {"taskset": {"id": clean}, **kwargs}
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

    raise ActuatorRefusal(
        f"transform.environment: verifiers environment {clean!r} could not be found "
        f"(tried verifiers loader and modules {candidates}). Install the environment package "
        f"(or `pip install verifiers`), or use a built-in environment such as env:math-verify."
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


def _instantiate_vf_class(cls: type, **kwargs: Any) -> Any:
    try:
        return cls(**kwargs)
    except TypeError:
        sig = inspect.signature(cls.__init__)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        if params and params[0].annotation is not inspect.Parameter.empty:
            try:
                return cls(None)
            except Exception as exc:  # noqa: BLE001
                logger.debug("verifiers class %s(None) instantiation fell through: %s", cls.__name__, exc)
        return cls()


def _extract_vf_tasks(vf_obj: Any, *, max_tasks: int | None = None) -> list[EnvironmentTask]:
    """Extract :class:`EnvironmentTask` items from a ``verifiers`` v0 Env or v1 Taskset/Env."""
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
        return []

    if max_tasks is None and getattr(iterable, "INFINITE", False):
        max_tasks = 1024
        logger.debug("verifiers infinite taskset capped at %d tasks for dataset materialization", max_tasks)

    default_system = getattr(vf_obj, "system_prompt", None)
    tasks: list[EnvironmentTask] = []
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
                k: v
                for k, v in item.items()
                if k not in ("prompt", "question", "answer", "system_prompt")
            }
            tasks.append(
                EnvironmentTask(
                    task_id=str(item.get("id") or item.get("task_id") or f"vf_{idx}"),
                    prompt=prompt,
                    answer=answer,
                    metadata=meta,
                    system_prompt=str(sys_prompt) if sys_prompt else None,
                )
            )
            continue

        # verifiers v1 `Task` instance with `.data` (TaskData pydantic model or dataclass)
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
        meta: dict[str, Any] = {"_vf_task": item}
        if hasattr(data, "model_dump"):
            for k, v in data.model_dump().items():
                if k not in ("prompt", "answer", "system_prompt"):
                    meta[k] = v
        elif isinstance(data, Mapping):
            for k, v in data.items():
                if k not in ("prompt", "answer", "system_prompt"):
                    meta[k] = v
        tasks.append(
            EnvironmentTask(
                task_id=task_id,
                prompt=prompt if prompt is not None else "",
                answer=answer,
                metadata=meta,
                system_prompt=str(sys_prompt) if sys_prompt else None,
            )
        )
    return tasks


def _score_with_vf_rubric(
    rubric: Any,
    *,
    prompt: Any,
    completion: Any,
    answer: Any,
    state: Mapping[str, Any],
    task: Mapping[str, Any] | EnvironmentTask | None,
) -> float:
    """Invoke a ``verifiers`` Rubric (v0 ``score_rollout`` / ``reward_funcs`` or callable)."""
    if callable(rubric) and not hasattr(rubric, "score_rollout") and not hasattr(rubric, "reward_funcs"):
        return float(_run_maybe_async(rubric(prompt=prompt, completion=completion, answer=answer)))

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
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                val = val[0] if val else 0.0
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
    ) -> None:
        self.vf_env = vf_env
        self.name = name
        self.description = (
            getattr(vf_env, "description", None)
            or f"Prime Intellect verifiers environment ({name})"
        )
        self._max_tasks = max_tasks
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
        self.task_answers: int = 0
        self.task_causes: Counter[str] = Counter()

    def tasks(self) -> list[EnvironmentTask]:
        if self._cached_tasks is None:
            self._cached_tasks = _extract_vf_tasks(self.vf_env, max_tasks=self._max_tasks)
        return list(self._cached_tasks)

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
        }
        vf_task = (
            task.metadata.get("_vf_task")
            if isinstance(task, EnvironmentTask)
            else task.get("_vf_task")
        )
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
        if isinstance(state, Mapping) and state.get("failure") is not None:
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
        vf_task = (
            target.metadata.get("_vf_task")
            if isinstance(target, EnvironmentTask)
            else (target.get("_vf_task") if isinstance(target, Mapping) else None)
        )
        messages = (
            state.get("messages", [])
            if isinstance(state, Mapping) and state.get("messages")
            else [{"role": "assistant", "content": text}]
        )

        try:
            # 1. verifiers v1 Task.score(trace)
            if vf_task is not None and callable(getattr(vf_task, "score", None)):
                trace = _MinimalVerifiersTrace(
                    completion=text,
                    messages=messages,
                    task_data=getattr(vf_task, "data", target),
                )
                result = _run_maybe_async(vf_task.score(trace))
                if isinstance(result, (int, float)):
                    return float(result)
                if isinstance(result, Mapping) and "reward" in result:
                    return float(result["reward"])
                if trace.reward is not None:
                    return float(trace.reward)
                numeric_metrics = [
                    float(v) for v in trace.metrics.values() if isinstance(v, (int, float))
                ]
                if numeric_metrics:
                    return float(sum(numeric_metrics))
                return 0.0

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
                )

            # 3. Direct `.score(...)` method on env object
            direct_score = getattr(self.vf_env, "score", None)
            if callable(direct_score):
                return float(
                    _run_maybe_async(
                        direct_score(prompt=prompt, completion=text, answer=answer)
                    )
                )
        except Exception as exc:  # noqa: BLE001
            if isinstance(state, dict):
                self._record_failure(state, exc, stage="score")
            else:
                self.task_causes[type(exc).__name__] += 1
            return math.nan
        return 0.0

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

    def unscored_summary(self) -> dict[str, Any]:
        return {
            "answers": self.task_answers,
            "answers_unscored": sum(self.task_causes.values()),
            "unscored_causes": dict(sorted(self.task_causes.items())),
        }


class HarborEnvironmentAdapter(RolloutEnvironment):
    """Unified :class:`RolloutEnvironment` adapter over a resilient Harbor container task set."""

    multi_turn = True
    max_turns = 8

    def __init__(self, spec: Any, *, name: str = "harbor") -> None:
        self.spec = spec
        self.name = name
        self.description = f"Harbor Docker container task set ({name})"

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
        env_factory = self.spec.environment_factory
        instance = env_factory()
        task_dir = (
            task.metadata.get("task_dir")
            if isinstance(task, EnvironmentTask)
            else task.get("task_dir")
        )
        obs = instance.reset(task_dir=task_dir)
        return {"env": instance, "task": task, "initial_observation": obs, "turns": 0}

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
        if env is not None and hasattr(env, "_run") and hasattr(env, "_stop"):
            try:
                env._run(env._stop())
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
            return 0.0
        getter = getattr(env, "get_reward", None)
        if callable(getter):
            sig = inspect.signature(getter)
            if sig.parameters:
                return float(getter(completion_text(completion)))
            return float(getter())
        reward_attr = getattr(env, "reward", None)
        return float(reward_attr) if reward_attr is not None else 0.0

    def trl_environment_factory(self) -> Callable[[], Any]:
        return self._factory


def load_verifiers_environment(spec: str, **kwargs: Any) -> VerifiersEnvironmentAdapter:
    """Load a ``vf:<name>`` Prime Intellect ``verifiers`` environment into a unified adapter."""
    target = spec.removeprefix(VERIFIERS).strip() if spec.startswith(VERIFIERS) else spec.strip()
    max_tasks = kwargs.pop("max_tasks", None)
    max_turns = kwargs.pop("max_turns", None)
    vf_obj = _import_verifiers_target(target, **kwargs)
    return VerifiersEnvironmentAdapter(
        vf_obj,
        name=target,
        max_tasks=max_tasks,
        max_turns=max_turns,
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
        from trl.experimental.harbor import HarborSpec

        harbor_spec = (_training_spec() or HarborSpec)(folder, agent=_task_env(), **kwargs)
    return HarborEnvironmentAdapter(harbor_spec, name=folder)


def resolve_environment(spec: str, **kwargs: Any) -> RolloutEnvironment:
    """Resolve any environment spec (``env:``, ``vf:``, ``harbor:``, or ``file.py:factory``)."""
    raw = (spec or "").strip()
    if raw.startswith(BUILTIN_ENV):
        from actuator.probes.envs import load_environment

        return load_environment(raw, **kwargs)
    if raw.startswith(VERIFIERS):
        return load_verifiers_environment(raw, **kwargs)
    if raw.startswith(HARBOR):
        return load_harbor_environment(raw, **kwargs)
    modules: dict[Any, Any] = {}
    factory = _function(raw, "transform.environment", modules)
    return CallableEnvironmentAdapter(factory, name=raw)


def environment_unavailable(recipe: ApplianceRecipe) -> str | None:
    """Unified pre-flight availability check for ``harbor:``, ``vf:``, and ``env:`` environments."""
    if trains_on_tasks(recipe):
        return task_set_unavailable(recipe)
    env_spec = recipe.transform.environment
    if not env_spec:
        return None
    if trains_on_builtin_env(recipe):
        from actuator.probes.envs import BUILTIN_ENV_NAMES

        name = env_spec.removeprefix(BUILTIN_ENV).strip().lower()
        if name not in BUILTIN_ENV_NAMES:
            return (
                f"transform.environment: unknown built-in environment {name!r}. "
                f"Available environments: {', '.join(f'env:{n}' for n in BUILTIN_ENV_NAMES)}."
            )
        return None
    if trains_on_verifiers(recipe):
        target = env_spec.removeprefix(VERIFIERS).strip()
        if not target:
            return (
                "transform.environment: vf: is followed by no environment name. "
                "Name a verifiers environment such as vf:gsm8k."
            )
        return None
    return None
