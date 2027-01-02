"""What a GRPO recipe's tools and environment need: loading them, and whether they can run here."""

from __future__ import annotations

import gc
import importlib.util
import math
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from typing import Any

from actuator.adapters.trl._methods_rewards import (
    leaves_out_unscored as leaves_out_unscored,
    unscored as unscored,
)
from actuator.adapters.trl.external_agent import (
    ExternalAgentEnvironment as ExternalAgentEnvironment,
    _files as _files,
    external_agent_unavailable,
)
from actuator.adapters.trl.harbor_native import (
    HarborSpec,
    load_harbor_environment as load_harbor_environment,
)
from actuator.adapters.trl.openenv import OPENENV, openenv_unavailable
from actuator.adapters.trl.verifiers_env import (
    VERIFIERS,
    load_verifiers_environment as load_verifiers_environment,
    verifiers_unavailable,
)
from actuator.data.rows import split_parts, validate
from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.reward import _file_entry, _file_problem, _run_file
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import HARBOR, MANAGED_ENV_PREFIXES, ApplianceRecipe, is_gguf_source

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


def _plays(recipe: ApplianceRecipe, *prefixes: str) -> bool:
    return str(recipe.transform.environment or "").startswith(prefixes)


def trains_on_tasks(recipe: ApplianceRecipe) -> bool:
    return _plays(recipe, HARBOR)


def trains_on_openenv(recipe: ApplianceRecipe) -> bool:
    return _plays(recipe, OPENENV)


def trains_on_scored_env(recipe: ApplianceRecipe) -> bool:
    """Whether ``probes.envs.load_environment`` plays the recipe's environment and scores it."""
    return _plays(recipe, BUILTIN_ENV, VERIFIERS, OPENENV)


def trains_on_managed_env(recipe: ApplianceRecipe) -> bool:
    return recipe.transform.external_agent is not None or _plays(recipe, *MANAGED_ENV_PREFIXES)


def trains_on_harness(recipe: Any) -> bool:
    return bool(recipe.transform.harnesses)


def _file(
    entry: str,
    key: str,
    exc_cls: type[Exception] | None = None,
    suffix: str = " Nothing was trained.",
) -> tuple[Path, str]:
    err = exc_cls or FlowError
    found = _file_entry(entry.strip())
    if found is None:
        raise err(f"{key}: {entry!r} is not path/to/file.py:function.{suffix}")
    problem = _file_problem(*found, key=key)
    if problem:
        raise err(f"{problem}{suffix}")
    return found[0].resolve(), found[1]


def load_file_entry(entry: str, key: str, *, exc_cls: type[Exception] | None = None) -> Any:
    path, name = _file(entry, key, exc_cls, "")
    return getattr(_run_file(path), name)


def _functions(entries: Sequence[str], key: str) -> list[Any]:
    modules: dict[Path, Any] = {}
    out = []
    for entry in entries:
        path, name = _file(entry, key)
        out.append(getattr(modules.setdefault(path, _run_file(path)), name))
    return out


def trainer_kwargs(recipe: ApplianceRecipe, tokenizer: Any) -> dict[str, Any]:
    """TRL's ``tools`` and ``environment_factory`` for the files a recipe names."""
    tools = recipe.transform.tools
    environment = None if trains_on_managed_env(recipe) else recipe.transform.environment
    if tools is None and environment is None:
        return {}
    from transformers.utils import (
        DocstringParsingException,
        TypeHintParsingException,
        get_json_schema,
    )
    from trl.chat_template_utils import supports_tool_calling

    if not supports_tool_calling(tokenizer):
        key = "transform.tools" if tools else "transform.environment"
        raise FlowError(f"{key}: chat template lacks tool support.")
    given: dict[str, Any] = {}
    if tools is not None:
        given["tools"] = _functions(tools.split(","), "transform.tools")
    for tool in given.get("tools", ()):
        try:
            get_json_schema(tool)
        except (DocstringParsingException, TypeHintParsingException) as exc:
            raise FlowError(
                f"transform.tools: {tool.__name__} invalid tool schema ({exc})."
            ) from None
    if environment is not None:
        given["environment_factory"] = _functions([environment], "transform.environment")[0]
    return given


def _split_tasks(recipe: ApplianceRecipe, part: str) -> HarborSpec:
    read = validate(split_parts(recipe.transform.dataset)[part])
    return HarborSpec(str(read.tasks), split=read.rows)


def train_tasks(recipe: ApplianceRecipe) -> tuple[HarborSpec, Any]:
    """The Harbor tasks to train on, and the development tasks that pick the best checkpoint."""
    if recipe.transform.dataset is None:
        return load_harbor_environment(str(recipe.transform.environment)), None
    tasks = _split_tasks(recipe, "train")
    if not recipe.trainer_settings.select_best:
        return tasks, None
    return tasks, _split_tasks(recipe, "dev").train_dataset


def _harbor_unavailable(recipe: ApplianceRecipe) -> str | None:
    named = recipe.transform.environment
    dataset = recipe.transform.dataset
    parts = split_parts(dataset) if dataset else {}
    read = validate(parts["train"]) if parts else None
    if dataset is not None and (read is None or read.shape != "tasks" or str(read.path) != named):
        return f"transform.environment: {named} does not match task-set split {dataset}."
    harness = trains_on_harness(recipe)
    if importlib.util.find_spec("harbor") is None:
        command = install_command("harness" if harness else "harbor")
        return f"transform.environment: requires harbor: {command}."
    if harness and importlib.util.find_spec("openenv") is None:
        return f"transform.harness: requires openenv: {install_command('harness')}."
    if shutil.which("docker") is None:
        return "transform.environment: docker is not on PATH."
    if read is None:
        return None
    from actuator.eval.heldout import unseen

    rows = list(read.rows)
    if recipe.trainer_settings.select_best and "dev" in parts:
        rows += validate(parts["dev"]).rows
    held_back = unseen(dataset)
    if held_back:
        rows += held_back[1]
    tasks = HarborSpec(str(read.tasks), split=rows)
    return _unset_variables(named, [Path(row["task_dir"]) for row in tasks.rows])


def _unset_variables(named: str, folders: Sequence[Path]) -> str | None:
    from harbor.models.task.config import TaskConfig
    from harbor.models.task.paths import TaskPaths
    from harbor.utils.env import get_required_host_vars

    unset: set[str] = set()
    for folder in folders:
        text = TaskPaths(folder).config_path.read_text(encoding="utf-8")
        try:
            config = TaskConfig.model_validate_toml(text)
        except ValueError as exc:
            return f"Harbor cannot read task.toml of {folder.name} ({type(exc).__name__})."
        for table in (config.environment.env, config.verifier.env):
            unset.update(
                name
                for name, default in get_required_host_vars(table)
                if default is None and name not in os.environ
            )
    if not unset:
        return None
    return f"Tasks of {named} need unset host env vars: {', '.join(sorted(unset))}."


def task_set_unavailable(recipe: ApplianceRecipe, *, runs: bool = True) -> str | None:
    if recipe.transform.external_agent is not None:
        return external_agent_unavailable(recipe, try_start=runs)
    if trains_on_openenv(recipe):
        return openenv_unavailable(str(recipe.transform.environment))
    if _plays(recipe, VERIFIERS):
        return verifiers_unavailable(str(recipe.transform.environment))
    return _harbor_unavailable(recipe) if trains_on_tasks(recipe) else None


def tools_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    environment = recipe.transform.environment
    if recipe.transform.tools is not None:
        calls = True
    elif environment is None or _plays(recipe, VERIFIERS) or trains_on_harness(recipe):
        calls = False
    elif _plays(recipe, BUILTIN_ENV):
        from actuator.probes.envs import load_environment

        calls = bool(load_environment(environment).tools_schema)
    else:
        calls = not (trains_on_openenv(recipe) and recipe.trainer_settings.vllm_mode == "async")
    if not calls:
        return None
    from trl.chat_template_utils import add_response_schema, supports_tool_calling

    from actuator.adapters.trl.appliance import _tokenizer

    try:
        tokenizer = _tokenizer(recipe, images=False, read_hub=read_hub)
    except OSError:  # no local copy of the tokenizer to check yet
        packed = is_gguf_source(recipe.model, recipe.gguf_file) and recipe.tokenizer is None
        if packed or not read_hub:
            return None
        raise
    model = recipe.tokenizer or recipe.model
    if not supports_tool_calling(tokenizer):
        return f"{model}'s chat template cannot show tool calls."
    read = ("response_template", "response_schema")
    if all(getattr(tokenizer, name, None) is None for name in read):
        try:
            add_response_schema(tokenizer)
        except ValueError:
            return f"TRL cannot parse tool calls for {model}; set training.chat_template."
    return None


def play_settings(recipe: ApplianceRecipe) -> dict[str, Any]:
    """How the held-out tasks are played: everything that can change a task's reward."""
    from trl import GRPOConfig

    from actuator.adapters.trl.appliance import trainer_arguments
    from actuator.audit.evidence import digest_file

    given = {
        **trainer_arguments(recipe, "", recipe.budget.steps),
        "max_completion_length": recipe.trainer_settings.max_length,
    }
    usual = {field.name: field.default for field in fields(GRPOConfig)}
    entries = [entry.strip() for entry in (recipe.transform.tools or "").split(",") if entry]
    return {
        "config": {name: given.get(name, usual[name]) for name in _PLAYED},
        "tools": [
            {"entry": entry, "sha256": digest_file(_file(entry, "transform.tools")[0])}
            for entry in entries
        ],
        "versions": {name: version(name) for name in ("trl", "harbor")},
    }


def play(plan: Mapping[str, Any], model: Any, processor: Any) -> list[float | None]:
    """``model``'s reward on each of the plan's Harbor tasks; ``None`` where there was none."""
    from trl import GRPOConfig, GRPOTrainer

    settings = plan["settings"]
    tasks = HarborSpec(str(plan["tasks"]), split=plan["rows"])
    order = [row["task_index"] for row in tasks.rows]
    tools = _functions([tool["entry"] for tool in settings["tools"]], "transform.tools")
    played: dict[int, float] = {}

    def reward(*, task_index: Sequence[int], **columns: Any) -> list[float]:
        values = tasks.scores(**columns)
        played.update(zip(map(int, task_index), values, strict=True))
        return values

    with tempfile.TemporaryDirectory(prefix="actuator-play-") as folder:
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=reward,
            args=GRPOConfig(
                output_dir=folder, max_steps=1, num_generations_eval=1, **settings["config"]
            ),
            eval_dataset=tasks.train_dataset,
            processing_class=processor,
            tools=tools or None,
            environment_factory=tasks.environment_factory,
        )
        trainer.evaluate()
    del trainer
    gc.collect()
    if not played.keys() >= set(order):
        raise ActuatorRefusal("TRL evaluation ended with missing task rewards.")
    if tasks.advice and all(math.isnan(value) for value in played.values()):
        raise ActuatorRefusal(f"None of the {len(order)} tasks could be played. {tasks.advice}")
    return [None if math.isnan(played[index]) else played[index] for index in order]
