"""The live view (``actuator watch``, ``actuator run --live``) over a log that rolls over."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

from actuator.cli.live import LiveView, _read_audit_rows


class _RollingWriter:
    """Minimal rollover JSONL writer (``audit.jsonl.N`` ... ``audit.jsonl``) for tests."""

    def __init__(self, path: Path, *, max_bytes: int, backups: int) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.backups = backups
        self.evicted = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def _rotate(self) -> None:
        oldest = self.path.with_name(f"{self.path.name}.{self.backups}")
        if oldest.exists():
            self.evicted += len(oldest.read_text(encoding="utf-8").splitlines())
            oldest.unlink()
        for idx in range(self.backups - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{idx}")
            dst = self.path.with_name(f"{self.path.name}.{idx + 1}")
            if src.exists():
                src.replace(dst)
        if self.path.exists():
            self.path.replace(self.path.with_name(f"{self.path.name}.1"))
        self.path.write_text("", encoding="utf-8")

    def write(self, row: dict[str, Any]) -> None:
        encoded = json.dumps(row, sort_keys=True) + "\n"
        if self.path.stat().st_size + len(encoded.encode("utf-8")) > self.max_bytes:
            self._rotate()
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(encoded)


def _synthetic_audit_rows(count: int = 80) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "type": "note",
            "kind": "run.start",
            "seq": 0,
            "step": 0,
            "ts": 1000.0,
            "controllers": [{"id": "adaptive_kl", "mode": "active"}],
        }
    ]
    for i in range(1, count):
        rows.append(
            {
                "type": "decision",
                "seq": i,
                "step_decided": i,
                "ts": 1000.0 + i,
                "controller": {"id": "adaptive_kl"},
                "inputs": [{"name": "kl", "value": 0.05 + 0.001 * i}],
                "internal": {"setpoint": 0.05},
                "decision": {
                    "writes": [
                        {
                            "knob": "kl_coef",
                            "current": 0.05,
                            "applied": 0.06,
                            "suppressed_by": None,
                        }
                    ],
                    "verbs": [],
                    "effects": [],
                },
                "cause": "deadband adjustment " + ("x" * 120),
            }
        )
    rows.append(
        {
            "type": "note",
            "kind": "run.end",
            "seq": count,
            "step": count,
            "ts": 1000.0 + count,
            "status": "completed",
        }
    )
    return rows


def test_the_live_view_shows_each_record_once_in_seq_order_across_rollovers(
    tmp_path: Path,
) -> None:
    """``LiveView`` tracks ``seq`` monotonically across log rollovers and ignores torn lines."""
    rows = _synthetic_audit_rows(80)
    recorded = tmp_path / "recorded.jsonl"
    recorded.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
    )
    whole = io.StringIO()
    LiveView(recorded, whole, tty=False).poll()

    log = tmp_path / "live" / "audit.jsonl"
    writer = _RollingWriter(log, max_bytes=2000, backups=2)
    live = io.StringIO()
    view = LiveView(log, live, tty=False)
    for row in rows[:-1]:
        writer.write(row)
        if row["seq"] % 4 == 0:
            view.poll()

    # Torn last line (run.end split across two appends)
    last = json.dumps(rows[-1], sort_keys=True) + "\n"
    with log.open("a", encoding="utf-8") as active:
        active.write(last[:25])
    assert not view.poll(), "a torn last line was read as the run's end"
    with log.open("a", encoding="utf-8") as active:
        active.write(last[25:])
    assert view.poll()

    assert writer.evicted > 10, "the log never rolled its oldest parts away"
    assert _read_audit_rows(log)[-1]["seq"] == rows[-1]["seq"]
    assert live.getvalue() == whole.getvalue()
    shown = [int(seq) for seq in re.findall(r"^#(\d+)", live.getvalue(), re.MULTILINE)]
    assert shown == sorted(set(shown)) and shown[-1] == rows[-1]["seq"]
