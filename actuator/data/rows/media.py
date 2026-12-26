"""Rows as they are stored: local files, shipped examples, Hub datasets and Harbor task sets."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections.abc import Collection, Iterator, Mapping
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.data.rows.formats import parse_qa_text
from actuator.data.rows.images import json_digest, set_aside
from actuator.data.rows.types import SHAPES, SUFFIXES, DataRefusal, Validated, engine_missing
from actuator.errors import ActuatorRefusal, install_command, plain_error, refusal_record
from actuator.io.atomic import iter_jsonl_lines
from actuator.io.safe_tree import sha256_file

if TYPE_CHECKING:
    import datasets

EXAMPLE = "example:"
_HUB_NAMED = (
    "owner/name, optionally followed by /config and /split and then @revision, for example "
    "openai/gsm8k/main/train@<revision>"
)
_TASKS_NAMED = "owner/name, optionally followed by @revision"
_ROWS_AT_ONCE = 1000


def _filled(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _filled(v) for k, v in value.items() if v is not None}
    return [_filled(v) for v in value] if isinstance(value, list) else value


def table_rows(table: Path | datasets.Dataset) -> Iterator[dict[str, Any]]:
    if not isinstance(table, Path):
        for start in range(0, len(table), _ROWS_AT_ONCE):
            yield from table.select(range(start, min(start + _ROWS_AT_ONCE, len(table)))).to_list()
        return
    if importlib.util.find_spec("pyarrow") is None:
        raise DataRefusal(
            f"{table}: Parquet needs pyarrow, from the trl extra: {install_command('trl')}"
        )
    import pyarrow
    import pyarrow.parquet

    try:
        file = pyarrow.parquet.ParquetFile(table)
    except (OSError, pyarrow.ArrowException) as exc:
        raise DataRefusal(f"{table}: cannot be read as a Parquet file: {exc}") from None
    with file:
        for batch in file.iter_batches(batch_size=_ROWS_AT_ONCE, use_threads=False):
            yield from batch.to_pylist()


def table_row(row: dict[str, Any]) -> dict[str, Any]:
    return {column: _filled(value) for column, value in row.items()}


def _json_rows(path: Path) -> Iterator[Any]:
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8-sig") as file:
            opening = next(filter(str.strip, file), "")
        if opening.lstrip().startswith("["):
            try:
                yield from json.loads(path.read_text(encoding="utf-8-sig"))
            except ValueError as exc:
                raise DataRefusal(f"{path}: is not a JSON array of records: {exc}") from None
            return
    for number, line in enumerate(iter_jsonl_lines(path, encoding="utf-8-sig"), start=1):
        try:
            yield json.loads(line)
        except ValueError as exc:
            raise DataRefusal(f"{path}: row {number} is not JSON: {exc}") from None


def _text_rows(path: Path) -> Iterator[dict[str, str]]:
    text = path.read_text(encoding="utf-8-sig")
    yield from parse_qa_text(text) or (
        {"text": line.removesuffix("\r")} for line in text.split("\n") if line.strip()
    )


def _suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".partial":
        raise DataRefusal(
            f"{path}: a generation that did not finish; use the .jsonl file a finished one leaves"
        )
    if suffix not in SUFFIXES:
        raise DataRefusal(f"{path}: reads {', '.join(SUFFIXES)} files, not {suffix!r}")
    return suffix


def file_rows(path: Path, images: Collection[str] | None = None) -> Iterator[Any]:
    suffix = _suffix(path)
    try:
        if suffix == ".parquet":
            for number, row in enumerate(map(table_row, table_rows(path)), start=1):
                yield row if images is None else set_aside(row, images, f"{path}: row {number}")
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as file:
                yield from csv.DictReader(file)
        else:
            yield from (_text_rows if suffix in (".txt", ".md") else _json_rows)(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise DataRefusal(f"{path}: cannot be read as UTF-8 text: {exc}") from None


def _read(path: Path, images: Collection[str]) -> tuple[str, list[Any]]:
    kind = "a Parquet file" if _suffix(path) == ".parquet" else "UTF-8 text"
    try:
        digest = "sha256:" + sha256_file(path)
    except OSError as exc:
        raise DataRefusal(f"{path}: cannot be read as {kind}: {exc}") from None
    return digest, list(file_rows(path, images))


def example_path(spec: str) -> Path:
    shipped = resources.files("actuator.examples")
    found = shipped / f"{spec.removeprefix(EXAMPLE)}.jsonl"
    if not found.is_file():
        files = (p.name for p in shipped.iterdir() if p.name.endswith(".jsonl"))
        names = ", ".join(EXAMPLE + name.removesuffix(".jsonl") for name in sorted(files))
        raise DataRefusal(f"{spec} is not one of the datasets shipped with Actuator: {names}")
    return Path(str(found))


def iter_rows(source: str | Path, columns: Mapping[str, str] | None = None) -> Iterator[Any]:
    text = str(source)
    path = Path(text).expanduser()
    if text.startswith(EXAMPLE):
        rows = file_rows(example_path(text))
    elif (
        isinstance(source, Path)
        or path.exists()
        or text.endswith((*SUFFIXES, ".json"))
        or text.startswith(("/", "./", "../", "~"))
    ):
        rows = file_rows(path)
    else:
        rows = map(table_row, table_rows(load_hub(text)))
    for row in rows:
        yield (
            {columns.get(k, k): v for k, v in row.items()}
            if columns and isinstance(row, dict)
            else row
        )


def hub_parts(data: str) -> tuple[str, str | None, str, str | None]:
    from actuator.recipes.schema import hub_source

    path, revision = hub_source(data)
    parts = path.split("/")
    if len(parts) > 4 or not all(parts):
        raise DataRefusal(f"{data}: a Hugging Face Hub dataset is named {_HUB_NAMED}")
    config, split = (*parts[2:], None, None)[:2]
    return "/".join(parts[:2]), config, split or "train", revision


class _Hub:
    def __init__(self, spec: str, subject: str, named: str) -> None:
        self.spec = spec
        self.subject = subject
        self.named = named
        self.unasked: Exception | None = None

    def refused(self, exc: Exception) -> DataRefusal:
        for cause in (exc, self.unasked):
            said = plain_error(cause, subject=self.subject) if cause is not None else None
            if said is not None:
                record = refusal_record(cause)
                return DataRefusal(
                    f"{self.spec}: {said}",
                    code=record["code"],
                    facts={**record["facts"], "data": self.spec},
                    remedies=record["remedies"],
                )
        reason = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
        return DataRefusal(
            f"{self.spec}: the Hugging Face Hub dataset could not be read: {reason}. Check the "
            f"name ({self.named}), the network and the free disk, then run again"
        )

    def check_access(self, name: str) -> None:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError

        try:
            HfApi().auth_check(name, repo_type="dataset")
        except Exception as exc:
            if isinstance(exc, HfHubHTTPError) and exc.response.status_code < 500:
                raise self.refused(exc) from None
            self.unasked = exc

    def current(self, revision: str | None) -> bool:
        from huggingface_hub import constants

        return revision is None or not (self.unasked is not None or constants.HF_HUB_OFFLINE)


def _load_hub(data: str) -> tuple[datasets.Dataset, bool]:
    name, config, split, revision = hub_parts(data)
    try:
        import datasets
    except ImportError:
        raise engine_missing(
            f"{data}: reading a Hugging Face Hub dataset", "the datasets library"
        ) from None
    hub = _Hub(data, f"the dataset {name}", _HUB_NAMED)
    hub.check_access(name)
    try:
        splits = datasets.get_dataset_split_names(name, config_name=config, revision=revision)
        if split not in splits:
            if not splits:
                raise DataRefusal(f"{data}: the Hub lists no splits for this dataset")
            raise DataRefusal(
                f"{data}: no split {split!r} among {', '.join(splits)}; name one as "
                f"{name}/{config or 'default'}/{splits[0]}"
            )
        found = datasets.load_dataset(name, name=config, revision=revision, split=split)
    except DataRefusal:
        raise
    except Exception as exc:
        raise hub.refused(exc) from None
    return found, hub.current(revision)


def load_hub(data: str) -> datasets.Dataset:
    return _load_hub(data)[0]


def _line(row: Mapping[str, Any]) -> bytes:
    return (json.dumps(row, sort_keys=True, default=str) + "\n").encode()


def hub_rows(
    found: datasets.Dataset, images: Collection[str], spec: str
) -> tuple[str, list[dict[str, Any]]]:
    digest = hashlib.sha256()
    rows = []
    for number, row in enumerate(table_rows(found), start=1):
        digest.update(_line(row))
        rows.append(set_aside(table_row(row), images, f"{spec}: row {number}"))
    return "sha256:" + digest.hexdigest(), rows


def _fetch_tasks(spec: str, name: str, revision: str | None) -> tuple[Path, bool]:
    if importlib.util.find_spec("huggingface_hub") is None:
        raise engine_missing(f"{spec}: fetching Hub task set", "huggingface_hub")
    from actuator.harness.task_sets import fetch_hub_task_set

    hub = _Hub(spec, f"the task set {name}", _TASKS_NAMED)
    hub.check_access(name)
    try:
        folder = fetch_hub_task_set(name, revision)
    except ActuatorRefusal as exc:
        raise DataRefusal(f"{spec}: {exc}") from None
    except Exception as exc:
        raise hub.refused(exc) from None
    return folder, revision == folder.name or hub.current(revision)


def task_folder(spec: str) -> tuple[str, Path, bool]:
    from actuator.recipes.pipeline import looks_like_local_dataset_path
    from actuator.recipes.schema import HARBOR, hub_source

    named = spec.removeprefix(HARBOR)
    folder = Path(named).expanduser().resolve()
    if not folder.exists() and not looks_like_local_dataset_path(named):
        name, revision = hub_source(named)
        if len(name.split("/")) != 2 or not all(name.split("/")):
            raise DataRefusal(f"{spec}: a task set is a folder here, or named {_TASKS_NAMED}")
        folder, verified = _fetch_tasks(spec, name, revision)
        return f"{HARBOR}{name}@{folder.name}", folder, verified
    if not folder.is_dir():
        raise DataRefusal(
            f"{spec}: there is no folder at {folder}; name one that holds tasks, each a folder "
            "with a task.toml"
        )
    return f"{HARBOR}{folder}", folder, True


def task_set(spec: str, kind: str | None, columns: Mapping[str, str] | None) -> Validated:
    from actuator.adapters.trl.harbor_native import HarborSpec

    if columns:
        raise DataRefusal(f"{spec}: a task set has no columns to name; leave out --columns")
    if kind is not None and kind not in SHAPES["tasks"]:
        raise DataRefusal(f"{spec}: {list(SHAPES['tasks'])} train on tasks, not {kind!r}")
    source, folder, verified = task_folder(spec)
    if not ((folder / "tasks").is_dir() or any(folder.glob("*/task.toml"))):
        raise DataRefusal(f"{spec}: {folder} holds no tasks, each a folder with a task.toml")
    try:
        tasks = HarborSpec(str(folder)).rows
    except ActuatorRefusal as exc:
        raise DataRefusal(f"{spec}: {exc}") from None
    rows = [{"task_index": t["task_index"], "task": Path(t["task_dir"]).name} for t in tasks]
    files = []
    for task in (Path(t["task_dir"]) for t in tasks):
        held = {f.relative_to(task.parent).as_posix(): f for f in task.rglob("*") if f.is_file()}
        files += [[name, sha256_file(held[name])] for name in sorted(held)]
    return Validated(
        Path(source),
        "sha256:" + hashlib.sha256(b"".join(map(_line, rows))).hexdigest(),
        "tasks",
        rows,
        revision_verified=verified,
        tasks=str(folder),
        content=json_digest(files),
    )
