"""``actuator train``: what a command asks for, the method its rows call for, and the recipe."""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from actuator.adapters.mlx import mlx_unavailable
from actuator.data import rows as tables
from actuator.data.quality import exclude_datasets_of
from actuator.eval.judge import resolve_artifact
from actuator.probes.reward import default_for
from actuator.recipes import compat, hardware, named
from actuator.recipes.catalog import catalog_root
from actuator.recipes.memory import adapter_shape
from actuator.recipes.pipeline import FlowError, local_dataset_path, looks_like_local_dataset_path
from actuator.recipes.pipeline.heldout import HeldOut
from actuator.recipes.pipeline.types import _is_local_lora_adapter_dir, pinned_base_ref
from actuator.recipes.schema import (
    HARBOR,
    HEADS,
    about,
    hub_source,
    vllm_weight_sharing_active,
)
from actuator.recipes.schema.options import option
from actuator.recipes.schema.places import PASSTHROUGHS, every_setting, former, leaves
from actuator.recipes.stages import agent_tasks_refusal
from actuator.recipes.train import draft as drafts, split
from actuator.recipes.train.draft import Draft
from actuator.recipes.train.render import GOALS, KINDS, Note, as_yaml, example, note, refusal

_PLAIN_ROWS = {
    "text": "plain text",
    "messages": "conversations",
    "prompt-completion": "prompts with answers",
    "preference": "preference pairs",
    "unpaired-preference": "answers labelled good or bad",
    "prompt-only": "prompts without answers",
    "tasks": "a container task set",
    "retrieval-pairs": "search queries with matching passages",
    "scored-pairs": "query-document pairs with relevance scores",
    "decision": "decision examples (state + expected_output)",
    "router-traces": "multi-model routing traces",
}
_PROMPTED = ("prompt-only", "prompt-completion")
_DATASET = "transform.dataset"
_TEACHER = "transform.teacher_model"


@dataclass
class Request:
    """What one ``actuator train`` command asks for, and what its data turned out to be.

    ``asked`` holds the settings given as flags. The recipe names ``out``, and what the run reads is
    written under ``folder``.
    """

    args: Any
    asked: Any
    machine: hardware.Machine
    out: Path
    folder: Path
    names: list[str]
    environment: str | None = None
    specs: list[str] = field(default_factory=list)
    files: list[Path | None] = field(default_factory=list)
    weights: list[float] | None = None
    columns: Any = None
    sources: list[tables.Validated] = field(default_factory=list)
    rows: tables.Validated | None = None
    kind: str = ""
    notes: list[Note] = field(default_factory=list)

    @property
    def train_file(self) -> Path:
        return self.folder / "data" / "train.jsonl"

    @property
    def source(self) -> str:
        """The kind of data, as a named recipe knows it."""
        if self.rows is None:
            return "environment" if self.environment else "own_examples"
        return "tasks" if self.rows.shape == "tasks" else "rows"

    def unread_columns(self) -> list[str]:
        """The data's columns this method does not train on."""
        from actuator.adapters.trl import self_distill

        read = (*self_distill.HINT_COLUMNS, *self_distill.ANSWER_COLUMNS)
        found = self.rows.unused_columns
        return [c for c in found if self.kind != "self_distill" or c not in read]


@dataclass
class Compiled:
    """The recipe a command asks for: a value and a reason for each line, and its rows.

    ``rows`` is the file of rows on this computer, which a dry run does not write under the recipe's
    own name.
    """

    document: dict[str, Any]
    why: dict[str, str]
    left_out: dict[str, str]
    notes: list[Note]
    split: dict[str, int]
    rows: Path | None
    gpus: int

    @property
    def settings(self) -> list[dict[str, Any]]:
        """Each line as the app lists it."""
        held = leaves(self.document)
        return [{"key": path, "value": value, "why": self.why.get(path)} for path, value in held]

    def text(self, head: tuple[str, ...] = ()) -> str:
        return as_yaml(self.document, self.why, self.left_out, head)


# What the command says


def _goal(args: Any) -> str:
    asked = []
    for flag, given in (("--goal", args.goal), ("--method", args.method)):
        goal = str(given or "auto").strip().lower()
        if goal not in GOALS:
            raise refusal(f"Unknown {flag} {given!r}. Valid goals: {', '.join(GOALS)}.")
        asked += [goal] if goal != "auto" else []
    if len(set(asked)) > 1:
        raise refusal(f"--goal {args.goal} conflicts with --method {args.method}: pass one.")
    return asked[0] if asked else "auto"


def _named_environment(args: Any, harness: str | None) -> str | None:
    """The RL environment the data argument names, where it is one rather than a file."""
    searches = "--coopt alternating" if args.coopt == "alternating" else ""
    searches = searches or ("--harness-opt" if args.harness_opt else "")
    if searches and not harness:
        raise refusal(f"{searches} needs an agent harness: name one with --harness (e.g. pi).")
    only = args.data[0] if len(args.data) == 1 else ""
    folder = Path(only).expanduser()
    found = only if only.startswith(("env:", "vf:", "openenv:")) else None
    if harness and only.startswith(HARBOR):
        found = only
    elif harness and only and folder.is_dir() and any(folder.rglob("task.toml")):
        found = f"{HARBOR}{folder.resolve()}"
    if harness and not (found or "").startswith(HARBOR):
        given = " and ".join(args.data) or "<none>"
        needs = "a Harbor task set: harbor:<owner/repo>, or a folder of tasks with task.toml"
        raise refusal(f"--harness {harness} needs {needs}, not {given!r}.")
    return found


# What its rows are, and what follows


def _choose_method(request: Request, goal: str) -> None:
    """Read the rows, and settle from them which method trains."""
    wanted = KINDS.get(goal)
    asked = request.asked.settings
    if request.environment is not None:
        if wanted not in (None, "grpo", "sdpo", "distill"):
            why = f"--goal {goal} trains on examples, not on {request.environment}"
            raise refusal(f"{why}. Use --goal auto for it.")
        request.kind = "sdpo" if wanted == "sdpo" else "grpo"
        return
    request.kind = wanted or ""
    if not request.args.data:
        return
    _read_rows(request, None if wanted == "circuit_breaker" else wanted)
    shape = request.rows.shape
    usual = "rerank" if shape == "scored-pairs" else tables.SHAPES[shape][0]
    kind = request.kind = wanted or usual
    on_policy = kind == "distill" and asked.get("training.distill_on_policy")
    if on_policy and shape == "messages":
        request.rows = tables.prompted(request.rows)
        shape = request.rows.shape
    trains = request.rows.methods
    needs = "Use --goal auto, or give matching data"
    if on_policy or kind == "self_distill":
        trains = (kind,) if shape in (*_PROMPTED, *(("messages",) * (not on_policy))) else ()
        needs = "Give prompts" if on_policy else "Give prompts with a hint or reference column"
    if kind not in (*trains, "circuit_breaker"):
        held = f"Your data ({' and '.join(request.specs)}) holds {_PLAIN_ROWS[shape]}"
        unread = ", ".join(request.unread_columns())
        if unread:
            how = "--columns YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion"
            needs = f"If {unread} holds the answers, name the columns to read ({how}). {needs}"
        raise refusal(f"{held}, which --goal {goal} cannot train on. {needs}.")
    if request.rows.images and not request.args.model:
        raise refusal("Your data holds pictures: name a vision-language model with --model.")


def _read_rows(request: Request, prefer: str | None) -> None:
    args = request.args
    request.specs = list(args.data)
    paths = [example(spec) for spec in args.data]
    request.files = [local_dataset_path(path) for path in paths]
    request.weights = split.mix_weights(args.mix_weights, len(paths))
    request.columns = tables.parse_columns(args.columns) if args.columns else None
    how = {"columns": request.columns, "prefer": prefer}
    sources = [
        tables.hub_validated(path, **how) if file is None else tables.validate(file, **how)
        for path, file in zip(paths, request.files, strict=True)
    ]
    excluded = [spec.strip() for spec in args.exclude_datasets_of if spec.strip()]
    if excluded:
        removed = 0
        for at, source in enumerate(sources):
            kept, report = exclude_datasets_of(source.rows, excluded)
            if not kept:
                raise refusal(f"--exclude-datasets-of removed every row of {source.path}.")
            removed += int(report.get("excluded_rows", 0))
            sources[at] = replace(source, rows=kept)
        said = f"--exclude-datasets-of removed {removed} row(s) matching {', '.join(excluded)}"
        request.notes.append(note(said))
    request.sources = sources
    request.rows = tables.joined(sources) if len(sources) > 1 else sources[0]
    prompt = request.asked.settings.get("transform.system_prompt")
    if prompt:
        request.rows = tables.with_system_prompt(request.rows, prompt)


def resolved_reward(spec: str) -> str:
    """``spec`` with the paths of local reward functions and reward models made absolute."""
    entries = []
    for item in spec.split(","):
        head, equals, weight = item.rpartition("=")
        entry = (head if equals else item).strip()
        path, _, function = entry.rpartition(":")
        if function and path.endswith(".py"):
            entry = f"{Path(path).expanduser().resolve()}:{function}"
        elif path == "rm" and function:
            local = Path(function.strip()).expanduser()
            if local.exists():
                entry = f"rm:{local.resolve()}"
        entries.append(f"{entry}={weight.strip()}" if equals else entry)
    return ",".join(entries)


def _resolved(request: Request, flag: str, spec: str) -> str:
    """The model a flag names: a folder, or what a run folder kept, by its full path; or a Hub id."""
    path = Path(spec).expanduser()
    if path.exists():
        return str(Path(resolve_artifact(str(path))).resolve())
    if looks_like_local_dataset_path(spec):
        ways = "Name a model folder, or a Hub id (owner/repo@revision)"
        raise refusal(f"--{flag} {spec}: {path.resolve()} does not exist. {ways}.")
    repo, revision = hub_source(spec)
    if revision is None:
        said = f"the {flag} {repo} is used as it is today, so a later run may get a changed one"
        request.notes.append(note(said, f": give it as {spec}@<revision>"))
    return spec


# The recipe


def _started(request: Request) -> Draft:
    """The lines that the command and its rows call for, before anything is chosen for them."""
    args = request.args
    known = {"read_hub": not args.dry_run}
    where = {"gpus": args.gpus, "offload": args.fsdp_offload, "known": known}
    draft = Draft(request.kind, request.machine, source=request.source, **where)
    draft.add("report", str(request.out), "the folder of the run")
    _add_asked(request, draft)
    known["strict"] = draft.value("eval.mode") == "strict"
    why = "an environment scores what the model tries"
    goal = args.goal if args.goal not in (None, "auto") else args.method
    if goal:
        why = f"--goal {goal}"
    elif request.rows is not None:
        why = f"your data holds {_PLAIN_ROWS[request.rows.shape]}"
    draft.add("transform.kind", request.kind, why)
    if request.environment:
        draft.add("transform.environment", request.environment, "its tasks train the model")
    elif request.source == "tasks":
        draft.add("transform.environment", str(request.rows.path), "its tasks train the model")
    if request.rows is not None:
        draft.add(_DATASET, str(request.out / "data" / "train.jsonl"), "your rows")
        _add_reward(request, draft)
    if request.kind == "circuit_breaker" and draft.value("eval.mode", "fast") == "fast":
        safe = "checks that harmful requests are refused, and others not"
        draft.add("eval.safety_audit", True, safe)
    draft.add("named_recipes.names", request.names, "each says a few of these lines")
    if request.asked.settings:
        draft.add("named_recipes.overrides", dict(request.asked.settings), "the flags you gave")
    return draft


def _add_asked(request: Request, draft: Draft) -> None:
    """The settings given as flags, each where it stands in the recipe."""
    moved = former(request.kind)
    for path, value in request.asked.settings.items():
        flag = request.asked.typed[path]
        if value is None:
            draft.leave_out(path, flag)
            continue
        if path == "transform.reward":
            value = resolved_reward(value)
        elif path == _TEACHER and str(value).strip().lower() != "self":
            value = _resolved(request, "teacher", value)
        elif about(every_setting()[path].field).file and Path(str(value)).expanduser().exists():
            value = str(Path(value).expanduser().resolve())
        opened = path in PASSTHROUGHS
        for place, said in leaves({path: value}) if opened else ((path, value),):
            place = moved.get(place, place)
            known = every_setting().get(place)
            draft.add(place, said, f"{flag}: {known.field.description}" if known else flag)
    shares = vllm_weight_sharing_active(draft.value("training.vllm_weight_sharing"))
    if shares or drafts.VLLM_MODE in draft.lines:
        draft.add(drafts.VLLM, True, "what you asked of vLLM needs it")


def _add_reward(request: Request, draft: Draft) -> None:
    """The reward that the columns of prompts without answers imply, where none is named."""
    on_policy = request.kind == "distill" and draft.value("training.distill_on_policy")
    if request.kind != "grpo" and not (on_policy and request.rows.shape == "prompt-only"):
        return
    if request.source != "tasks" and "transform.reward" not in draft.lines:
        columns = dict.fromkeys(name for row in request.rows.rows for name in row)
        found = default_for(columns)
        if found:
            draft.add("transform.reward", found[0], f"your data's column fits it ({found[1]})")


def _add_model(request: Request, draft: Draft, model: str, why: str) -> None:
    """The model; an adapter is trained on, in its own shape, on the model it was made for."""
    adapter = _is_local_lora_adapter_dir(model)
    draft.add("model", pinned_base_ref(adapter, model), why)
    if adapter is not None:
        goes_on = "--model names this adapter, and the training goes on from it"
        draft.add("transform.init_adapter_path", str(adapter), goes_on)
        for path, value in adapter_shape(adapter).items() if "lora" not in draft.left_out else ():
            draft.add(path, value, "that adapter's own")


def _drafted(request: Request, model: str, why: str) -> Draft:
    """The recipe for ``request`` on ``model``, before it is made to fit."""
    start = _started(request)
    _add_model(request, start, model, why)
    if request.rows is not None:
        _write_rows(request, start)
        start.rows = request.train_file
    return drafts.filled(start, request.names, refuses=functools.partial(_mac_refuses, request))


def _write_rows(request: Request, draft: Draft) -> None:
    """The rows as a run of this recipe divides them, for the rules that look at them."""
    recipe = draft.recipe()
    split.write(request, split.cut(request, recipe), recipe, [])


def _mac_refuses(request: Request, draft: Draft) -> str | None:
    if request.rows is not None:
        _write_rows(request, draft)
    return mlx_unavailable(draft.with_rows())


def _refuse_clashes(request: Request, draft: Draft) -> None:
    """Refuse what cannot work, before a model is chosen or fetched."""
    recipe = draft.with_rows()
    problem = agent_tasks_refusal(recipe)
    if problem is not None:
        raise problem
    known = {"machine": request.machine, "gpus": draft.gpus, "offload": draft.offload}
    known |= {"draft": True, "looks_up": False}
    compat.check(recipe, **known).raise_if_incompatible(FlowError)


def _sized(request: Request) -> Draft:
    """The recipe on the model named, or on the largest listed one that fits what it asks for."""
    listed = hardware.listed(request.machine)
    model = why = ""
    if request.args.model:
        model = _resolved(request, "model", request.args.model)
        why = "--model"
    elif request.kind in HEADS:
        model = "Qwen/Qwen3-0.6B"
        why = "a small model that reads each example"
    draft = _drafted(request, model or hardware.pinned(listed[-1]), why)
    _refuse_clashes(request, draft)
    if not model:
        how = {"gpus": draft.gpus, "strict": draft.known["strict"]}
        entry, why = hardware.default_model(request.machine, draft.recipe(), **how)
        if entry is None:
            raise refusal(f"No --model given, and {why}.")
        draft = _drafted(request, hardware.pinned(entry), why)
    drafts.fit(draft)
    return draft


def _place_rows(request: Request, draft: Draft) -> HeldOut:
    """Write the rows the recipe names, and say how many of them train, and for how long."""
    recipe = draft.recipe()
    held = split.cut(request, recipe)
    dry = request.args.dry_run
    split.write(request, held, recipe, [] if dry else split.tests_of(recipe))
    if held.parts.get("unseen") and recipe.eval.mode != "none":
        why = "both models are asked about rows they have not seen"
        draft.add("eval.checks", ["heldout"], why, "default")
    if held.advisory:
        request.notes.append(note(request.asked.words(held.advisory).removesuffix(".")))
    drafts.add_length(draft, len(held.parts["train"]), request.rows.shape)
    # A dry run writes nothing, so its recipe names what the user has, where a run can read that.
    changed = request.columns or request.args.exclude_datasets_of or len(request.specs) > 1
    named_file = request.specs[0] if dry and not changed else draft.value(_DATASET)
    draft.change(_DATASET, named_file, split.said_of_data(request, held), "typed")
    return held


def compile_train(args: Any, asked: Any, *, out: Path, folder: Path) -> Compiled:
    """The recipe a command line asks for, the reason for each line, and the rows it trains on.

    ``asked`` are the settings its flags name.
    """
    names = named.compose(args.recipes or [])
    request = Request(args, asked, hardware.detect(), out, folder, names)
    harness = asked.settings.get("transform.harness")
    request.environment = _named_environment(args, harness)
    _choose_method(request, _goal(args))
    draft = _sized(request)
    rows = request.rows and request.train_file
    counts = {}
    if rows is not None:
        held = _place_rows(request, draft)
        counts = {part: len(found) for part, found in held.parts.items()}
    else:
        drafts.add_length(draft, 0)
    notes = [*request.notes, *split.about_the_hub(request), *draft.notes]
    document = draft.document
    why = draft.reasons
    searched = args.coopt == "alternating" or args.harness_opt
    if searched or (harness and draft.value("eval.mode") != "none"):
        document, why = harness_pipeline(args, document, why, tasks=request.environment, out=out)
    return Compiled(document, why, draft.left_out, notes, counts, rows, draft.gpus)


# A harness run: a shipped `steps:` pipeline on your own model and tasks

_PIPELINE_ONLY = ("run", "report", "named_recipes", "eval", "export", "model")
_WHERE_VLLM = ("execution_mode", "vllm_sleep_level", "max_concurrent_containers")


def harness_pipeline(
    args: Any, document: Mapping[str, Any], reasons: Mapping[str, str], *, tasks: str, out: Path
) -> tuple[dict[str, Any], dict[str, str]]:
    """The catalog's pipeline for this kind of harness run, with its model, tasks and settings."""
    plays = document["transform"]
    harness = plays["harness"]
    name = f"harness-only-{args.harness_opt}" if args.harness_opt else "harness-adapter-local-1gpu"
    name = "coopt-alternating" if args.coopt == "alternating" else name
    path = catalog_root() / "harness" / f"{name}.yaml"
    shipped = yaml.safe_load(path.read_text(encoding="utf-8"))
    run = name.replace("alternating", harness).replace("local-1gpu", harness)
    settings = {
        "dataset": tasks,
        "harness": harness,
        "sandbox": "docker" if tasks.startswith(HARBOR) else "local",
        "guard": plays.get("guard", False),
        "harness_engine": args.harness_opt or "gepa",
        "efficiency_weight": plays.get("efficiency_weight"),
        "reflection_model": args.reflection_model or os.environ.get("ACTUATOR_REFLECTION_MODEL"),
    }
    api_base = args.reflection_api_base or os.environ.get("ACTUATOR_REFLECTION_BASE_URL")
    why = {"run.id": "the name of the run", "run.seed": reasons["run.seed"]}
    why |= {key: reasons[key] for key in ("model", "report")}
    why["harness"] = "--harness: the agent that plays the tasks"
    for at, step in enumerate(shipped["steps"]):
        config = step["config"]
        above = f"steps.{at}"
        if "reflection_model" in config and api_base:
            config["reflection_api_base"] = api_base
        config.update({key: value for key, value in settings.items() if key in config})
        if "recipe" in step:
            step["recipe"] = _trained(document, config)
            why |= {f"{above}.recipe.{path}": said for path, said in reasons.items()}
        step["config"] = {key: value for key, value in config.items() if value is not None}
        why |= {
            f"{above}.id": f"as in the catalog's harness/{name}",
            f"{above}.kind": "what it does",
        }
        for key in step["config"]:
            about = option(step["kind"], key) or {}
            why[f"{above}.config.{key}"] = about.get("description") or "its input"
    top = {"model": document["model"], "harness": harness}
    top |= {"run": {"id": run, "seed": document["run"]["seed"]}, "report": str(out)}
    left = {key: value for key, value in shipped.items() if key not in ("harness_versions", *top)}
    return {**top, **left}, why


def _trained(document: Mapping[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """The run's own recipe as its training step's, and where the step's vLLM runs."""
    recipe = {key: value for key, value in document.items() if key not in _PIPELINE_ONLY}
    recipe |= {"eval": {"mode": "none"}, "export": {"format": "adapter"}}
    for key in _WHERE_VLLM:
        config.pop(key, None)
    training = recipe.get("training") or {}
    if training.get("vllm_mode") == "async":
        config["execution_mode"] = "shared_vllm_async"
    elif training.get("use_vllm"):
        config.update(execution_mode="sleep_wake_1gpu", vllm_sleep_level=1)
        recipe["training"] = {**training, "vllm_mode": "server"}
    if "weight_steps_per_cycle" in config:
        steps = int((recipe.get("budget") or {}).get("steps") or 50)
        config["weight_steps_per_cycle"] = max(1, steps // 2)
    return recipe
