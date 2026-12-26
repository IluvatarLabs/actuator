"""JSON Lines split strictly (by ``actuator.io.atomic``), and the records of a small data file."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import (
    iter_jsonl_text as iter_jsonl_lines,
    iter_jsonl_text_numbered as iter_jsonl_lines_numbered,
)

__all__ = ["iter_jsonl_lines", "iter_jsonl_lines_numbered", "read_records"]


def read_records(
    path: Path,
    *,
    lists: Sequence[str] = (),
    single: bool = False,
    error: Callable[[str], Exception] = ActuatorRefusal,
) -> list[Any]:
    """What a JSON, JSON Lines or CSV file lists, or the lines of a text file that say something.

    A JSON object stands for the first of ``lists`` it holds, or with ``single`` for one record;
    ``error`` makes the refusal of a file that cannot be read."""
    kind = path.suffix.lower()
    at = str(path)
    found: Any = []
    try:
        text = path.read_text(encoding="utf-8-sig")
        if kind == ".csv":
            return list(csv.DictReader(StringIO(text)))
        if kind == ".json":
            found = json.loads(text.strip() or "[]")
        else:
            for number, line in iter_jsonl_lines_numbered(text):
                at = f"{path}:{number}"
                found.append(json.loads(line) if kind in (".jsonl", ".ndjson") else line)
    except (OSError, ValueError) as exc:
        raise error(f"{at} is not valid JSON: {exc}") from None
    if isinstance(found, Mapping):
        listed = (found[key] for key in lists if isinstance(found.get(key), list))
        found = next(listed, [found] if single else None)
    if not isinstance(found, list):
        raise error(f"{path} must hold a JSON list of records.")
    return found
