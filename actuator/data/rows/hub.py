"""Hugging Face Hub dataset loading and Harbor container task-set discovery."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.data.rows.formats import _validated
from actuator.data.rows.media import (
    _file_sha256,
    _image_sources,
    _in_table,
    _line,
    _sha256_json,
    _table_rows,
    _unfilled,
)
from actuator.data.rows.types import SHAPES, DataRefusal, Validated
from actuator.errors import ActuatorRefusal, plain_error, refusal_record

if TYPE_CHECKING:
    import datasets


def hub_parts(data: str) -> tuple[str, str | None, str, str | None]:
    """Parse ``owner/name[/config[/split]][@revision]`` into ``(repo, config, split, revision)``."""
    from actuator.recipes.schema import hub_source

    path, revision = hub_source(data)
    parts = path.split("/")
    if len(parts) > 4 or not all(parts):
        raise DataRefusal(
            f"{data}: a Hugging Face Hub dataset is named owner/name, optionally followed by "
            "/config and /split and then @revision, for example openai/gsm8k/main/train@<revision>"
        )
    return (
        "/".join(parts[:2]),
        (parts[2] if len(parts) > 2 else None),
        (parts[3] if len(parts) > 3 else "train"),
        revision,
    )


def _hub_libraries(data: str) -> Any:
    try:
        import datasets
        import datasets.config
    except ImportError:
        from actuator import engine

        raise DataRefusal(
            f"{data}: reading a Hugging Face Hub dataset needs the datasets library, which the "
            f"training engine installs: install the training engine for {engine.for_words()} "
            f"from the app, or run {engine.command()}.",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    return datasets


def _fetch_refused(
    data: str,
    exc: Exception,
    subject: str,
    unasked: Exception | None = None,
    *,
    named: str = (
        "owner/name, then /config and /split where the dataset has several, as its page's "
        "viewer shows them, for example openai/gsm8k/main/train, then @revision"
    ),
) -> DataRefusal:
    sentence = plain_error(exc, subject=subject)
    source = exc
    if sentence is None and unasked is not None:
        sentence = plain_error(unasked, subject=subject)
        source = unasked
    if sentence is not None:
        record = refusal_record(source)
        return DataRefusal(
            f"{data}: {sentence}",
            code=record["code"],
            facts={**record["facts"], "data": data},
            remedies=record["remedies"],
        )
    reason = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
    return DataRefusal(
        f"{data}: the Hugging Face Hub dataset could not be read: {reason}. Check the name "
        f"({named}), the network and the free disk, then run again"
    )


def _hub_access(
    data: str, name: str, *, subject: str | None = None, named: str | None = None
) -> Exception | None:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    subj = subject or f"the dataset {name}"
    kw = {"named": named} if named else {}
    try:
        HfApi().auth_check(name, repo_type="dataset")
    except HfHubHTTPError as exc:
        if exc.response.status_code < 500:
            raise _fetch_refused(data, exc, subj, **kw) from None
        return exc
    except Exception as exc:
        return exc
    return None


def _load_hub(data: str) -> tuple[datasets.Dataset, bool]:
    name, config, part, revision = hub_parts(data)
    ds_mod = _hub_libraries(data)
    subject = f"the dataset {name}"
    unasked = _hub_access(data, name)
    try:
        splits = ds_mod.get_dataset_split_names(name, config_name=config, revision=revision)
    except Exception as exc:
        raise _fetch_refused(data, exc, subject, unasked) from None
    if part not in splits:
        where = f"{name}/{config or 'default'}"
        raise DataRefusal(
            f"{data}: the dataset has no split {part!r}; its splits are {', '.join(splits)}. "
            f"Name one after the configuration, for example {where}/{splits[0]}"
            if splits
            else f"{data}: the Hub lists no splits for this dataset"
        )
    try:
        dataset = ds_mod.load_dataset(name, name=config, revision=revision, split=part)
    except Exception as exc:
        raise _fetch_refused(data, exc, subject, unasked) from None
    cached = unasked is not None or ds_mod.config.HF_HUB_OFFLINE
    return dataset, revision is None or not cached


def load_hub(data: str) -> datasets.Dataset:
    """Load a Hub ``datasets.Dataset`` with access checks and plain refusals."""
    return _load_hub(data)[0]


def dataset_parts(dataset: str, *, revision: str | None = None) -> list[dict[str, Any]]:
    """List each configuration and its splits for a Hub dataset."""
    data = dataset if revision is None else f"{dataset}@{revision}"
    name, config, _part, revision = hub_parts(data)
    if config is not None:
        raise DataRefusal(
            (
                f"{dataset}: name the dataset alone, owner/name; its configurations and "
                "splits are what this lists"
            )
        )
    ds_mod = _hub_libraries(data)
    unasked = _hub_access(data, name)
    try:
        return [
            {
                "name": each,
                "splits": list(
                    ds_mod.get_dataset_split_names(name, config_name=each, revision=revision)
                ),
            }
            for each in ds_mod.get_dataset_config_names(name, revision=revision)
        ]
    except Exception as exc:
        raise _fetch_refused(data, exc, f"the dataset {name}", unasked) from None


def _rows_of(
    dataset: datasets.Dataset, keys: Collection[str], spec: str
) -> tuple[str, list[dict[str, Any]]]:
    digest = hashlib.sha256()
    rows = []
    for number, row in enumerate(_table_rows(dataset), start=1):
        digest.update(_line(row))
        rows.append(_in_table(_unfilled(row), keys, spec, number))
    return "sha256:" + digest.hexdigest(), rows


def hub_rows(
    spec: str, *, columns: Mapping[str, str] | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Return ``(sha256_digest, rows)`` for a Hub dataset spec."""
    return _rows_of(load_hub(spec), _image_sources(columns), spec)


def _tasks_content(listed: Sequence[Mapping[str, Any]]) -> str:
    files: list[list[str]] = []
    for task in listed:
        task_dir = Path(task["task_dir"])
        names = sorted(
            (f.relative_to(task_dir.parent).as_posix(), f)
            for f in task_dir.rglob("*")
            if f.is_file()
        )
        files.extend([name, _file_sha256(f)] for name, f in names)
    return _sha256_json(files)


def _fetch_tasks(spec: str, name: str, revision: str | None) -> tuple[Path, bool]:
    try:
        from huggingface_hub import constants
    except ImportError:
        from actuator import engine

        raise DataRefusal(
            f"{spec}: fetching a task set from the Hugging Face Hub needs huggingface_hub, which "
            f"the training engine installs: install the training engine for {engine.for_words()} "
            f"from the app, or run {engine.command()}.",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    from actuator.harness.task_sets import fetch_hub_task_set

    subject = f"the task set {name}"
    named = "owner/name, then @revision"
    unasked = _hub_access(spec, name, subject=subject, named=named)
    try:
        folder = fetch_hub_task_set(name, revision)
    except ActuatorRefusal as exc:
        raise DataRefusal(f"{spec}: {exc}") from None
    except Exception as exc:
        raise _fetch_refused(spec, exc, subject, unasked, named=named) from None
    cached = unasked is not None or constants.HF_HUB_OFFLINE
    return folder, revision is None or revision == folder.name or not cached


def _task_set(spec: str, kind: str | None, columns: Mapping[str, str] | None) -> Validated:
    from actuator.adapters.trl.harbor_native import HarborSpec
    from actuator.recipes.pipeline import looks_like_local_dataset_path
    from actuator.recipes.schema import HARBOR, hub_source

    task_set = spec[len(HARBOR) :]
    if columns:
        raise DataRefusal(
            (
                f"{spec}: a task set's rows are its tasks, so it has no columns to name; "
                "leave out --columns"
            )
        )
    if kind is not None and kind not in SHAPES["tasks"]:
        raise DataRefusal(
            f"{spec}: its rows are tasks, which {list(SHAPES['tasks'])} train on, not {kind!r}"
        )
    local = Path(task_set).expanduser()
    if local.exists() or looks_like_local_dataset_path(task_set):
        folder = local.resolve()
        verified = True
        if not folder.is_dir():
            raise DataRefusal(
                (
                    f"{spec}: there is no folder at {folder}; a task set on this computer is "
                    "a folder of tasks, each a folder with a task.toml"
                )
            )
        source = f"{HARBOR}{folder}"
    else:
        name, revision = hub_source(task_set)
        if len(name.split("/")) != 2 or not all(name.split("/")):
            raise DataRefusal(
                (
                    f"{spec}: a task set is a Hugging Face Hub dataset named owner/name, "
                    "optionally followed by @revision, or a folder on this computer"
                )
            )
        folder, verified = _fetch_tasks(spec, name, revision)
        source = f"{HARBOR}{name}@{folder.name}"
    if not ((folder / "tasks").is_dir() or any(folder.glob("*/task.toml"))):
        raise DataRefusal(
            (
                f"{spec}: {folder} holds no tasks: a task is a folder with a task.toml, "
                "beside the others or in a folder named tasks"
            )
        )
    try:
        listed = HarborSpec(str(folder)).train_dataset.to_list()
    except ValueError as exc:
        raise DataRefusal(f"{spec}: {exc}") from None
    rows = [{"task_index": t["task_index"], "task": Path(t["task_dir"]).name} for t in listed]
    return Validated(
        Path(source),
        "sha256:" + hashlib.sha256(b"".join(map(_line, rows))).hexdigest(),
        "tasks",
        rows,
        revision_verified=verified,
        tasks=str(folder),
        content=_tasks_content(listed),
    )


def hub_validated(
    spec: str,
    kind: str | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    prefer: str | None = None,
) -> Validated:
    """Validate a Hugging Face Hub dataset or ``harbor:<task set>``."""
    from actuator.recipes.schema import HARBOR

    if spec.startswith(HARBOR):
        return _task_set(spec, kind, columns)
    dataset, verified = _load_hub(spec)
    keys = _image_sources(columns)
    digest, raw = _rows_of(dataset, keys, spec)
    rows = _validated(Path(spec), digest, raw, kind, columns, prefer)
    return replace(
        rows, revision_verified=verified, tables=((dataset, keys),) if rows.images else ()
    )
