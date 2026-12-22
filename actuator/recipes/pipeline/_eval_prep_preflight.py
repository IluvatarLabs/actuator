"""Pre-flight environment checks, pass-rate example filtering, and split path rebinding."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.rows import split_parts
from actuator.errors import ActuatorDefect
from actuator.recipes.pipeline.types import (
    _DISTRIBUTED_ENVIRONMENT,
    _DISTRIBUTED_PREFIXES,
    FlowError,
)
from actuator.recipes.schema import MANAGED_ENV_PREFIXES, ApplianceRecipe

SPLIT_ENV = "ACTUATOR_SPLIT"
PRE_FLIGHT_FILE = "pre_flight.json"
PRE_FLIGHT_SCHEMA = "actuator.pre-flight/v1"
UNFILTERED_TRAIN = "train.unfiltered.jsonl"
_FILTER_SETTINGS = (
    "model",
    "reward",
    "env",
    "samples",
    "min_pass",
    "max_pass",
    "max_new_tokens",
    "enable_thinking",
    "seed",
)


def pre_flight_env_spec(recipe: ApplianceRecipe) -> str | None:
    if recipe.transform.environment:
        return str(recipe.transform.environment)
    for entry in str(recipe.transform.reward or "").split(","):
        head = entry.split("=", 1)[0].strip()
        if head.startswith(MANAGED_ENV_PREFIXES):
            return head
    return None


def pre_flight_notes(recipe: ApplianceRecipe, held: Any = None) -> list[str]:
    section = recipe.pre_flight
    if section is None:
        return []
    said: list[str] = []
    if section.check_env:
        said.append(
            (
                f"Before training, the environment {pre_flight_env_spec(recipe)} is checked "
                "on the training rows; if it can be gamed or is broken, the run stops there."
            )
        )
    if section.filter_pass_rate is not None:
        low, high = section.filter_pass_rate
        prompts = (held.counts() or {}).get("train") if held is not None else None
        if (prompts is None) and (recipe.transform.dataset):
            parts = split_parts(recipe.transform.dataset)
            if parts:
                from actuator.data.jsonl import iter_jsonl_lines

                prompts = sum(
                    1 for _ in iter_jsonl_lines(parts["train"].read_text(encoding="utf-8"))
                )
        which = f"each of the {prompts:,} training prompts" if prompts else "each training prompt"
        cost = f" (about {prompts * section.filter_samples:,} answers)" if prompts else ""
        said.append(
            (
                f"Before training, {which} is answered {section.filter_samples} times by "
                f"{recipe.model}{cost}, and only those it solves {low:g} to {high:g} of the "
                "time are trained on."
            )
        )
    return said


def _local_reward(spec: str | None) -> str | None:
    return (
        ",".join(
            e.strip()
            for e in str(spec or "").split(",")
            if e.strip() and not e.strip().lower().startswith(("judge:", "rubric:"))
        )
        or None
    )


def _jsonl_rows(path: Path) -> list[Any]:
    from actuator.data.jsonl import iter_jsonl_lines

    return [json.loads(ln) for ln in iter_jsonl_lines(path.read_text(encoding="utf-8"))]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kept_rows_file(train: Path) -> bool:
    from actuator.data.generate import filter_record

    try:
        kept = json.loads(filter_record(train).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(kept, dict)
        and (train.parent / UNFILTERED_TRAIN).is_file()
        and kept.get("kept_sha256") == _file_sha256(train)
    )


def pre_flight(
    recipe: ApplianceRecipe, run_dir: Path, *, processes: int | None = None, fresh: bool = False
) -> ApplianceRecipe:
    section = recipe.pre_flight
    if section is None or (not section.check_env and section.filter_pass_rate is None):
        return recipe
    run_dir = Path(run_dir)
    record = {"schema": PRE_FLIGHT_SCHEMA}
    parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    source = (
        parts["train"].parent / UNFILTERED_TRAIN
        if (
            parts
            and not fresh
            and section.filter_pass_rate is not None
            and _kept_rows_file(parts["train"])
        )
        else (parts["train"] if parts else None)
    )
    if section.check_env:
        record["env_check"] = _check_environment(
            recipe,
            train_rows=_jsonl_rows(source) if source else None,
            eval_rows=_jsonl_rows(parts["unseen"])
            if (parts and getattr(recipe, "eval_mode", None) != "none")
            else None,
            run_dir=run_dir,
            record=record,
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / PRE_FLIGHT_FILE).write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
    if section.filter_pass_rate is not None:
        if parts is None or source is None:
            raise FlowError(
                (
                    "pre_flight.filter_pass_rate chooses training prompts from the run's own "
                    "data, and this run has no rows written. Name a file in "
                    "transform.dataset. Nothing was run."
                )
            )
        recipe, record["filter"] = _filter_examples(
            recipe, parts, source, run_dir, processes=processes
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / PRE_FLIGHT_FILE).write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
    return recipe


def check_environment(
    spec: str,
    *,
    tasks: Sequence[Any] | None = None,
    train_rows: Sequence[Any] | None = None,
    eval_rows: Sequence[Any] | None = None,
    max_tasks: int = 8,
    run_cheat_probes: bool = True,
) -> Any:
    from actuator.adapters.trl.openenv import OpenEnvError
    from actuator.probes.envs import load_environment
    from actuator.probes.integrity import run_env_integrity_check

    env = None
    try:
        env = load_environment(spec)
        return run_env_integrity_check(
            env,
            tasks=tasks,
            train_rows=train_rows,
            eval_rows=eval_rows,
            max_tasks=max_tasks,
            run_cheat_probes=run_cheat_probes,
        )
    except OpenEnvError as exc:
        raise FlowError(
            (
                f"Could not reach the environment {spec}: {exc}. Check its address and that "
                "its server is running. Nothing was checked."
            )
        ) from None
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            with contextlib.suppress(OSError, RuntimeError):
                close()


def _check_environment(
    recipe: ApplianceRecipe,
    *,
    train_rows: Sequence[Any] | None,
    eval_rows: Sequence[Any] | None,
    run_dir: Path,
    record: dict[str, Any],
) -> dict[str, Any]:
    spec = pre_flight_env_spec(recipe)
    if spec is None:
        raise FlowError(
            (
                "pre_flight.check_env checks the environment that scores answers, and this "
                "recipe names none. Name one or remove pre_flight.check_env. Nothing was run."
            )
        )
    report = check_environment(
        spec,
        tasks=list(train_rows) if train_rows else None,
        train_rows=train_rows,
        eval_rows=eval_rows,
    )
    said = {"environment": spec, **report.to_dict()}
    if not report.passed:
        record["env_check"] = said
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / PRE_FLIGHT_FILE).write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
        lines = "\n".join(f"  {ln}" for ln in report.summary)
        raise FlowError(
            (
                f"pre_flight.check_env: the check of {spec} says {report.verdict}.\n{lines}"
                "\nFix the environment's scoring, or remove pre_flight.check_env. Full "
                f"report: {run_dir / PRE_FLIGHT_FILE}."
            ),
            facts={"environment": spec, "verdict": report.verdict},
        )
    return said


def _filter_examples(
    recipe: ApplianceRecipe,
    parts: Mapping[str, Path],
    source: Path,
    run_dir: Path,
    *,
    processes: int | None,
) -> tuple[ApplianceRecipe, dict[str, Any]]:
    from actuator.data.generate import FILTER_TOKENS, filter_record

    section = recipe.pre_flight
    assert section is not None and section.filter_pass_rate is not None
    low, high = section.filter_pass_rate
    settings = recipe.trainer_settings
    folder = run_dir / "data"
    folder.mkdir(parents=True, exist_ok=True)
    train = folder / "train.jsonl"
    unfiltered = folder / UNFILTERED_TRAIN
    if Path(parts["train"]).parent.resolve() != folder.resolve():
        for name, p in parts.items():
            if name != "train":
                shutil.copy2(p, folder / f"{name}.jsonl")
        shutil.copy2(Path(parts["train"]).parent / "split.json", folder / "split.json")
        shutil.copy2(source, unfiltered)
        train.unlink(missing_ok=True)
    elif source.resolve() == train.resolve():
        train.replace(unfiltered)
    wanted = {
        "model": recipe.model,
        "reward": _local_reward(recipe.transform.reward),
        "env": recipe.transform.environment,
        "samples": section.filter_samples,
        "min_pass": low,
        "max_pass": high,
        "max_new_tokens": settings.max_length or FILTER_TOKENS,
        "enable_thinking": settings.enable_thinking,
        "seed": recipe.run.seed,
    }
    kept_file = filter_record(train)
    try:
        earlier = json.loads(kept_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        earlier = None
    if (
        isinstance(earlier, dict)
        and train.is_file()
        and earlier.get("kept_sha256") == _file_sha256(train)
        and earlier.get("source_sha256") == _file_sha256(unfiltered)
        and all(earlier.get(k) == wanted[k] for k in _FILTER_SETTINGS)
    ):
        print(
            (
                f"Examples: using the {earlier.get('kept')} of {earlier.get('of')} chosen "
                "before with these settings."
            ),
            flush=True,
        )
        return with_split(recipe, train, processes=processes), {**earlier, "reused": True}
    train.unlink(missing_ok=True)
    kept_file.unlink(missing_ok=True)
    if wanted["reward"] is None and wanted["env"] is None:
        raise FlowError(
            (
                "pre_flight.filter_pass_rate scores each answer on this computer, and the "
                "recipe's only scoring calls a judge outside it. Add a local "
                "environment/reward or remove pre_flight.filter_pass_rate. Nothing was run."
            )
        )
    print(
        (
            f"Examples: answering each training prompt {section.filter_samples} times with "
            f"{recipe.model} to keep those it solves {low:g} to {high:g} of the time ..."
        ),
        flush=True,
    )
    spec_file = folder / ".filter-spec.json"
    outcome_file = folder / ".filter-outcome.json"
    outcome_file.unlink(missing_ok=True)
    spec_file.write_text(
        json.dumps(
            {
                "data": str(unfiltered),
                "outcome": str(outcome_file),
                "model": recipe.model,
                "reward": wanted["reward"],
                "env": wanted["env"],
                "samples": section.filter_samples,
                "out": str(train),
                "min_pass": low,
                "max_pass": high,
                "enable_thinking": settings.enable_thinking,
                "max_new_tokens": wanted["max_new_tokens"],
                "max_length": settings.max_length,
                "seed": recipe.run.seed,
                "quantization": recipe.quantization,
                "batch_size": recipe.evaluation.batch if recipe.evaluation else None,
            }
        ),
        encoding="utf-8",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _DISTRIBUTED_ENVIRONMENT and not k.startswith(_DISTRIBUTED_PREFIXES)
    }
    child = subprocess.run(
        [sys.executable, "-m", "actuator.data.generate", str(spec_file)],
        stdin=subprocess.DEVNULL,
        env=env,
        check=False,
    )
    try:
        outcome = json.loads(outcome_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        outcome = None
    finally:
        spec_file.unlink(missing_ok=True)
        outcome_file.unlink(missing_ok=True)
    if not isinstance(outcome, dict):
        ended = (
            f"was stopped from outside it (signal {-child.returncode})"
            if child.returncode < 0
            else f"ended with an error (exit {child.returncode})"
        )
        raise ActuatorDefect(f"Choosing the examples (pre_flight.filter_pass_rate) {ended}.")
    if "refused" in outcome:
        rec = outcome.get("refusal") or {}
        adv = (
            " Widen the band, or remove pre_flight.filter_pass_rate to train on every prompt."
            if outcome.get("data")
            else ""
        )
        raise FlowError(
            (
                f"pre_flight.filter_pass_rate: {str(outcome['refused']).rstrip('.')}.{adv} "
                "Nothing was trained."
            ),
            code=rec.get("code"),
            facts=rec.get("facts"),
            remedies=rec.get("remedies", ()),
        )
    kept = {
        **outcome["record"],
        "source_sha256": _file_sha256(unfiltered),
        "kept_sha256": _file_sha256(train),
    }
    kept_file.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
    print(
        (
            f"Examples: kept {kept['kept']:,} of {kept['of']:,} prompts (left out: never "
            f"solved {kept['dropped_all_fail']:,}, always solved {kept['dropped_all_pass']:,}"
            f", out of band {kept['dropped_out_of_band']:,}, unscored "
            f"{kept['dropped_unscored']:,})."
        ),
        flush=True,
    )
    return with_split(recipe, train, processes=processes), kept


def with_split(
    recipe: ApplianceRecipe, train: Path, *, processes: int | None = None
) -> ApplianceRecipe:
    updates: dict[str, Any] = {
        "transform": recipe.transform.model_copy(update={"dataset": str(train)})
    }
    budget = recipe.budget
    if budget is not None and budget.epochs is not None:
        from actuator.data.jsonl import iter_jsonl_lines
        from actuator.recipes.schema import steps_for_epochs

        s = recipe.trainer_settings
        lines = list(iter_jsonl_lines(train.read_text(encoding="utf-8")))
        try:
            shape = json.loads((train.parent / "split.json").read_text(encoding="utf-8"))["shape"]
        except (OSError, ValueError, KeyError, TypeError):
            shape = None
        steps, _ = steps_for_epochs(
            len(lines),
            int(budget.epochs),
            kind=recipe.transform.kind,
            batch=int(s.per_device_train_batch_size or 1),
            accumulation=int(s.gradient_accumulation_steps or 1),
            processes=processes or int(os.environ.get("WORLD_SIZE", "1")),
            shape=shape,
            trainer_args=recipe.trainer_args,
        )
        updates["budget"] = budget.model_copy(update={"steps": steps})
    return recipe.model_copy(update=updates)


def _with_handed_split(recipe: ApplianceRecipe) -> ApplianceRecipe:
    train = os.environ.get(SPLIT_ENV)
    return with_split(recipe, Path(train)) if train else recipe
