"""The live view (``actuator watch``, ``actuator run --live``) over a log that rolls over."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

from actuator.cli.live import LiveView
from actuator.contract import simdemo
from actuator.contract.records import JsonlWriter, read_audit_log


def test_the_live_view_shows_each_record_once_in_seq_order_across_rollovers(
    tmp_path: Path,
) -> None:
    """Consumer: the power user following a run with ``actuator watch``
    or ``run --live``. Failure: a view that lies about what applied: a record shown
    twice or never where the log rolled over between two polls, or a torn last line
    shown before it is complete. Oracle: the same view over the recorded run's log
    read whole. The recorded run is the simdemo (applied writes, a promotion, a
    rollback, a halt); its rows are appended again by the real writer, rolling over
    and evicting its oldest parts (two kept), so a view that tracked its place by
    position in the row list rather than by ``seq`` would skip rows."""
    assert simdemo.main(["--out", str(tmp_path / "demo")]) == 0
    recorded = tmp_path / "demo" / "simdemo.jsonl"
    whole = io.StringIO()
    LiveView(recorded, whole, tty=False).poll()

    log = tmp_path / "live" / "audit.jsonl"
    writer = JsonlWriter(log, max_bytes=100_000, backups=2)
    live = io.StringIO()
    view = LiveView(log, live, tty=False)
    rows = read_audit_log(recorded).rows
    for row in rows[:-1]:
        writer.write(row)
        if row["seq"] % 97 == 0:  # at most 111 kB between polls, under the ~200 kB kept
            view.poll()
    writer.close()
    last = json.dumps(rows[-1], sort_keys=True) + "\n"  # run.end, torn mid-append
    with log.open("a") as active:
        active.write(last[:40])
    assert not view.poll(), "a torn last line was read as the run's end"
    with log.open("a") as active:
        active.write(last[40:])
    assert view.poll()

    assert writer.evicted > 10, "the log never rolled its oldest parts away"
    assert live.getvalue() == whole.getvalue()
    shown = [int(seq) for seq in re.findall(r"^#(\d+)", live.getvalue(), re.MULTILINE)]
    assert shown == sorted(set(shown)) and shown[-1] == rows[-1]["seq"]
