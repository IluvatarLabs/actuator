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
plays a rollout, starts a container or installs anything. TRL stops a task's container when its
environment starts the next task (``trl/experimental/harbor/_env.py:107``); every container a run's
tasks were played in is removed by the process that launched the run once the process that played
them has ended, however it ended, found by Docker's own record of the run's task folder
(``cli/launch.task_folder``).
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.recipes.schema import HARBOR, ApplianceRecipe

__all__ = [
    "play",
    "play_settings",
    "task_set",
    "task_set_unavailable",
    "tools_unavailable",
    "train_tasks",
    "trainer_kwargs",
    "trains_on_tasks",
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
    if environment_spec is not None and not trains_on_tasks(recipe):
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


def task_set(tasks: str | Path, rows: Sequence[Mapping[str, Any]]) -> Any:
    """TRL's ``HarborSpec`` over exactly the tasks ``rows`` name (each row's ``task_index``), in
    the folder of tasks ``tasks`` (the split record's ``tasks``).

    The spec is given the folder and the rows' indices (``indices``, ``_spec.py:130-133``, which
    selects those tasks from the folder's sorted list and gives each row that index as its
    ``task_index``, ``:174-175``, ``:195-196``) and nothing else, so TRL's own agent and
    environment type play it (``bash`` in ``docker``, ``:138-147``). The folder is the one the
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

    return HarborSpec(str(tasks), indices=[int(row["task_index"]) for row in rows])


def _task_name(environment: Any) -> str | None:
    """The name of the task folder ``environment`` (a ``HarborEnv``) last started, as each row's
    ``task`` names it (:func:`task_set`), from harbor's own ``Task.task_dir``
    (0.25.0 ``models/task/task.py:271-273``); ``None`` before its first start."""
    task = getattr(environment, "_task", None)
    return None if task is None else Path(task.task_dir).name


def _split_tasks(recipe: ApplianceRecipe, part: str) -> Any:
    """:func:`task_set` over the tasks of the split part ``part`` (``train`` or ``dev``) of the
    split the recipe trains on, as the data step reads it back (``actuator.data.rows.validate``:
    the part's rows and the record's ``tasks``)."""
    from actuator.data.rows import split_parts, validate

    read = validate(split_parts(recipe.transform.dataset)[part])
    return task_set(read.tasks, read.rows)


def train_tasks(recipe: ApplianceRecipe) -> tuple[Any, Any]:
    """``(the spec of the tasks trained on, the dataset of the development tasks or None)`` for a
    recipe that trains on a container task set: the first is the one spec whose dataset,
    environment factory and reward GRPO's trainer is given; the second is the development
    part's dataset, which ``training.select_best`` evaluates each epoch, else ``None``."""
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
    parts = split_parts(dataset)
    read = None if parts is None else validate(parts["train"])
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
        return (
            "transform.environment: a container task set is played by the harbor package, "
            "which is not installed here. It runs on Linux: from the folder you cloned, run sh "
            "scripts/install.sh --source . --with-harbor, giving it a new folder with --dir or "
            "deleting actuator-env first."
        )
    if shutil.which("docker") is None:
        return (
            "transform.environment: each task of a container task set runs in a Docker "
            "container, and docker is not on this computer's PATH. Install Docker and start "
            "it, then run again."
        )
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
    (``actuator.eval.heldout.unseen``)."""
    import os

    from harbor.models.task.config import TaskConfig
    from harbor.models.task.paths import TaskPaths
    from harbor.utils.env import get_required_host_vars

    from actuator.data.rows import validate
    from actuator.eval.heldout import unseen

    played = list(trained.rows)
    if recipe.trainer_settings.select_best and "dev" in parts:
        played += validate(parts["dev"]).rows
    played += unseen(recipe.transform.dataset)[1]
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


def play(plan: Mapping[str, Any], model: Any, processor: Any) -> list[float]:
    """Each task of ``plan`` (the held-out plan of a task set: its ``rows``, its ``tasks`` folder
    and its ``settings``, :func:`play_settings`) played once by ``model`` in its container,
    through TRL's own GRPO evaluation: one reward per row, in the rows' order. A task that
    cannot be played raises :class:`~actuator.errors.ActuatorRefusal`, naming the task: no
    reward is made up for it.

    The trainer is TRL's ``GRPOTrainer`` built with the spec (:func:`task_set`) and no training
    dataset, which TRL takes when an environment owns the data (``grpo_trainer.py:861-880``);
    its evaluation plays the same generate-and-score loop as training (``:2387-2391``,
    ``:3365-3371``), each task ``num_generations_eval`` times, set to once (``:768``,
    ``:1279-1285``), with the plan's settings and tools. TRL reports a mean, so each task's
    reward is read through the reward function it calls, which it hands each rollout's own
    columns and live environment (``_calculate_rewards``, ``:1674-1728``): the spec's reward,
    wrapped to keep what it returns for each ``task_index``, TRL's public contract for a reward
    function and nothing of the trainer's own.

    TRL hands a tool call's error to the model as its result (``:2056-2066``), which is part of
    play. It catches nothing around a task's start (the environment's ``reset``, ``:2451``),
    Harbor's verifier or the reward, so a task that cannot be played ends the evaluation with an
    exception that names no task. A failure raised through Harbor (:func:`_from_container`) is
    the task's container, environment or verifier failing, whatever its class, so it is asked
    first and is that refusal, naming the task it came through (else the tasks with no reward
    yet, the one that failed among them) and Harbor's error. Whose failure it was is Harbor's
    own table's word (``harbor/models/trial/error_policy.py``, ``policy_for`` by the exception's
    class name, ``:137-138``): the verifier's (``VERIFIER_FAILED``, ``:123-128``: its tests wrote
    no reward file, an empty one or one that does not parse, or timed out) is said as the task's
    tests failing to give it a reward; any other is the container's, said with Docker and the
    task's build, or the environment variable a task takes from this computer that is not set
    here (:func:`_missing_variable`). Any other failure rises as it is, to the mapping every
    run's failures reach (the measuring process's ``main``, ``measure.py``, and the CLI), which
    gives one that ``actuator.errors.plain_error`` names (out of memory, a full disk) its code
    and remedies and leaves anything else the defect it is. An evaluation that ends with a task
    unscored is refused too, naming those tasks.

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
    import tempfile

    from harbor.models.trial.error_policy import FailureCause, policy_for
    from trl import GRPOConfig, GRPOTrainer

    from actuator.errors import ActuatorRefusal

    rows, settings, folder = list(plan["rows"]), plan["settings"], str(plan["tasks"])
    spec = task_set(folder, rows)  # lists nothing yet: ``HarborSpec`` lists on first use
    rewards: dict[int, float] = {}
    modules: dict[Any, Any] = {}
    tools = [_function(tool["entry"], "transform.tools", modules) for tool in settings["tools"]]
    with tempfile.TemporaryDirectory(prefix="actuator-play-") as scratch:
        try:
            trainer = GRPOTrainer(
                model=model,
                reward_funcs=_recorded(spec.reward_funcs, rewards),
                args=GRPOConfig(
                    output_dir=scratch, max_steps=1, num_generations_eval=1, **settings["config"]
                ),
                eval_dataset=spec.train_dataset,
                processing_class=processor,
                tools=tools or None,
                environment_factory=spec.environment_factory,
            )
            trainer.evaluate()
        except Exception as exc:
            environment = _from_container(exc)
            if environment is None:
                raise  # out of memory and the like get their codes downstream; a defect stays one
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            failed = f"{type(exc).__name__}{': ' + reason if reason else ''}"
            unscored = _unscored(rows, rewards)
            task = _task_name(environment)
            which = (
                f"Task {task}"
                if task is not None
                else f"Task {unscored[0]}"
                if len(unscored) == 1
                else f"One of the {len(unscored)} tasks not yet scored ({_names(unscored)})"
            )
            variable = _missing_variable(exc)
            if variable is not None:
                raise ActuatorRefusal(
                    f"{which} could not be played: its task.toml takes the environment variable "
                    f"{variable} from this computer, where it is not set, so this model's reward "
                    f"on the task set was not measured. Set {variable} where you run actuator, if "
                    f"you trust the task set's containers with its value, and run again, or train "
                    f"on a task set that does not ask for it."
                ) from exc
            if policy_for(type(exc).__name__).cause is FailureCause.VERIFIER_FAILED:
                raise ActuatorRefusal(
                    f"{which} was played, and its verifier (the task's own tests) gave it no "
                    f"reward ({failed}), so this model's reward on the task set was not measured. "
                    f"The task's tests write its reward; train on a task set whose tests do, or "
                    f"leave this task out of it."
                ) from exc
            raise ActuatorRefusal(
                f"{which} could not be played in its container ({failed}), so this model's "
                f"reward on the task set was not measured. Check that Docker is running and that "
                f"the task's container builds, then run again."
            ) from exc
    del trainer
    gc.collect()  # the trainer and its environments go while their loops still answer
    unscored = _unscored(rows, rewards)
    if unscored:
        raise ActuatorRefusal(
            f"TRL's evaluation of the task set ended with no reward for {len(unscored)} of its "
            f"{len(rows)} tasks ({_names(unscored)}), so this model's reward on the task set was "
            f"not measured."
        )
    return [float(rewards[int(row["task_index"])]) for row in rows]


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


def _recorded(reward: Any, rewards: dict[int, float]) -> Any:
    """``reward`` (the spec's, TRL's reward-function contract: keyword arguments, one value per
    rollout) keeping what it returns for each rollout's ``task_index`` in ``rewards``, under its
    own name, which TRL logs it by."""

    @functools.wraps(reward)
    def recorded(*, task_index: Sequence[int], **kwargs: Any) -> list[float]:
        values = reward(task_index=task_index, **kwargs)
        for index, value in zip(task_index, values, strict=True):
            rewards[int(index)] = value
        return values

    return recorded


def _unscored(rows: Sequence[Mapping[str, Any]], rewards: Mapping[int, float]) -> list[str]:
    """The names (each row's ``task``) of the tasks of ``rows`` with no reward in ``rewards``."""
    return [str(row["task"]) for row in rows if int(row["task_index"]) not in rewards]


def _names(names: Sequence[str]) -> str:
    """``names`` for a sentence: the first five, and ``...`` for the rest."""
    return ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")
