"""What the files a request names say about it: its rows, its access scope, who made it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import HEADS
from actuator.recipes.traits import _as_mapping, _read_json_dict

_IMAGES = {"image", "images"}
_READ_WHOLE = 2 * 1024 * 1024  # the largest file worth reading for its first row


def on_disk(named: Any) -> Path | None:
    """The file or folder of this name, when it is on this computer."""
    path = Path(str(named)).expanduser() if named else None
    return path if path and path.exists() else None


def first_row(dataset: Any) -> Mapping[str, Any]:
    """The first row of a dataset file on this computer as it is stored; empty when unreadable."""
    from actuator.data.rows.media import file_rows

    path = on_disk(dataset)
    if path is None or not path.is_file():
        return {}
    if path.suffix.lower() in (".json", ".md", ".txt") and path.stat().st_size > _READ_WHOLE:
        return {}
    try:
        row = next(file_rows(path), {})
    except (ActuatorRefusal, OSError):
        return {}
    return row if isinstance(row, Mapping) else {}


def has_pictures(dataset: Any) -> bool:
    row = first_row(dataset)
    said = [_as_mapping(turn).get("content") for turn in row.get("messages") or ()]
    said += [_as_mapping(turn).get("content") for turn in row.get("conversations") or ()]
    parts = [_as_mapping(part) for content in said if isinstance(content, list) for part in content]
    kinds = {str(part.get("type")).lower() for part in parts}
    return bool({str(name).lower() for name in row} & _IMAGES or kinds & {"image", "image_url"})


def scope_on_disk(named: Any) -> str | None:
    """The access scope a bundle, run or adapter was written with."""
    path = on_disk(named)
    if path is None:
        return None
    inside = ("bundle_manifest.json", "receipt.json", "adapter_config.json")
    for file in (*(path / name for name in inside), path.parent / "receipt.json"):
        record = _read_json_dict(file) or {}
        stated = record.get("acl_scope") or _as_mapping(record.get("traded")).get("acl_scope")
        if stated:
            return str(stated).strip()
    return None


def is_specialist_bundle(named: Any) -> bool:
    path = on_disk(named)
    manifest = _read_json_dict(path / "bundle_manifest.json") if path else None
    return (manifest or {}).get("kind") in HEADS


def run_dataset(model: Any) -> str:
    """The dataset recorded by the run that wrote ``model``; empty when no run did."""
    path = on_disk(model)
    folders = (path, path.absolute().parent) if path else ()
    receipt = next(filter(None, (_read_json_dict(f / "receipt.json") for f in folders)), {})
    return str(_as_mapping(receipt.get("run")).get("dataset") or "").strip()


def has_unseen_rows(model: Any) -> bool:
    """Whether the run that wrote ``model`` kept examples it never trained on."""
    from actuator.eval import heldout

    try:
        return heldout.unseen(run_dataset(model) or None) is not None
    except (ImportError, OSError, ValueError):
        return False


def filtered_by(dataset: Any) -> Mapping[str, Any]:
    """The settings that ``actuator data filter`` wrote beside the examples it picked."""
    return _read_json_dict(Path(f"{str(dataset or '').strip()}.filter.json")) or {}
