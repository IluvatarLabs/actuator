"""Incremental JSONL log tailing and training progress extraction."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

Rows = list[dict[str, Any]]
_LATEST = 64 * 1024


class Tail:
    def __init__(self, path: Path, offset: int = 0) -> None:
        self.path = path
        self.offset = offset

    def lines(self, *, ended: bool = False) -> list[str]:
        try:
            with self.path.open("rb") as file:
                size = file.seek(0, os.SEEK_END)
                start = max(0, size + self.offset) if self.offset < 0 else self.offset
                self.offset = file.seek(start if start <= size else 0)
                new = file.read()
        except OSError:
            return []
        whole = new if ended and not new.endswith(b"\n") else new[: new.rfind(b"\n") + 1]
        self.offset += len(whole)
        return whole.decode("utf-8", "replace").removesuffix("\n").split("\n") if whole else []

    def rows(self, *, ended: bool = False) -> Rows:
        return list(objects(self.lines(ended=ended)))


def objects(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        with contextlib.suppress(ValueError):
            if line.lstrip().startswith("{"):
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row


def latest(path: Path) -> Rows:
    return Tail(path, -_LATEST).rows(ended=True)


def run_logs(run: Path, *names: str) -> list[Rows]:
    logs = [latest(run / n) for n in names]
    if all(logs):
        return logs
    steps = {log.parent for n in names for log in (run / "steps").glob(f"[!.]*/{n}")}
    on = sorted(steps, key=lambda s: ((s / "receipt.json").is_file(), -s.stat().st_mtime))
    return [rows or latest(on[0] / n) for n, rows in zip(names, logs, strict=True)] if on else logs


def position(rows: Rows) -> tuple[int | None, int | None, float | None]:
    row = next((r for r in reversed(rows) if type(r.get("step")) is int), {})
    return (
        row.get("step"),
        row.get("max_steps") or row.get("total_steps") or None,
        row.get("eta_s") or None,
    )
