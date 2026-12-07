# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What every listing and stream of the Job API says about a job, beside its record: how it
ended, the run's outcome and counts from its verified record, a running job's progress, and a
finished export's file.

A record is verified as ``actuator explain`` verifies it (a run's: ``audit.receipt.verify_receipt``,
the receipt's own digest, its evidence's digests and the audit chain; a search's:
``search.document.read_search``, its own digest and its evidence's), once per state of the files
it reads: the result is kept with the size, time and inode of each of them, and read again only
when one changed, so a listing stays fast. A record that does not verify yields the outcome
``unverified`` and no counts.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

__all__ = [
    "artifact", "ended", "gate_words", "kept", "progress", "resumable", "stopped_at", "summarize",
    "training_ended", "verified",
]

METRICS = "metrics.jsonl"
"""The run's progress rows (``adapters/trl/progress.py``; the mlx engine writes the same)."""
PHASES = "phases.jsonl"
"""The phases a run starts and ends (``recipes/pipeline._phase``), every engine's."""
_TAIL = 64 * 1024
_RECORDS = ("receipt.json", "search.json", "qualification.json")

_lock = threading.Lock()
_checked: dict[str, tuple[tuple[Any, ...], tuple[str, ...], dict[str, Any] | None]] = {}
"""report -> (the stats of what was read, the evidence paths, the verified facts or None)."""


def _stat(path: Path) -> tuple[Any, ...]:
    try:
        found = path.stat()
    except OSError:
        return (str(path), None)
    return (str(path), found.st_size, found.st_mtime_ns, found.st_ino)


def _signature(report: Path, evidence: tuple[str, ...]) -> tuple[Any, ...]:
    from actuator.audit.log import audit_log_parts

    files = [report / "receipt.json", report / "receipt.json.sha256"]
    files += [report / "search.json", report / "search.json.sha256"]
    files += list(audit_log_parts(report / "audit.jsonl"))
    files += [report / relative for relative in evidence]
    return tuple(_stat(path) for path in files)


def verified(report: Path) -> dict[str, Any] | None:
    """``{"ok", "outcome", "counts"}`` for the run record in ``report``, or ``None`` when there is
    none. ``ok`` is false when the record does not verify; then ``outcome`` is ``unverified`` and
    ``counts`` is ``None``. A search's record (``search.json``, where there is no run record)
    gives its result as the outcome: ``qualified``, ``not_qualified``, ``indeterminate`` or
    ``failed`` (``search.document``). Kept until a file the check read changes."""
    if not (report / "receipt.json").is_file():
        return _search_verified(report) if (report / "search.json").is_file() else None
    key = str(report)
    with _lock:
        kept = _checked.get(key)
    if kept is not None and _signature(report, kept[1]) == kept[0]:
        return kept[2]
    evidence: tuple[str, ...] = ()
    try:
        from actuator.audit.receipt import _evidence_bundles, read_receipt, verify_receipt

        document = read_receipt(report)
        evidence = tuple(
            artifact.path
            for bundle in _evidence_bundles(document)
            if not isinstance(bundle, str)
            for artifact in (*([bundle.run_record] if bundle.run_record else []), *bundle.artifacts)
        )
        signature = _signature(report, evidence)
        problems = verify_receipt(report, document)[1]
    except Exception:  # noqa: BLE001 - an unreadable record is one that does not verify
        signature, problems, document = _signature(report, evidence), ["unreadable"], {}
    if problems:
        facts: dict[str, Any] = {"ok": False, "outcome": "unverified", "counts": None}
    else:
        facts = {"ok": True, "outcome": None, "counts": None}
        block = document.get("heldout")
        if not block and dict(document.get("ship_gate") or {}).get("status") == "generation_warning":
            # No held-back comparison, but the gate saw answers that do not end properly.
            facts["outcome"] = "generation_warning"
        if block:
            from actuator.audit.narrate import heldout_outcome
            from actuator.eval.stats import ALPHA

            gate = dict(document.get("ship_gate") or {})
            try:
                facts["outcome"] = heldout_outcome(block, alpha=gate.get("alpha", ALPHA))
            except Exception:  # noqa: BLE001 - a block the reader cannot name has no outcome
                facts["outcome"] = None
            if all(isinstance(block.get(key), int) for key in ("n", "better", "worse", "ties")):
                held_back = dict(document.get("data") or {}).get("held_back")
                facts["counts"] = {
                    "n": block["n"],
                    "better": block["better"],
                    "same": block["ties"],
                    "worse": block["worse"],
                    # how many the run held back, of which n were judged (a fixed sample of them)
                    "held_back": held_back if isinstance(held_back, int) else None,
                }
    with _lock:
        _checked[key] = (signature, evidence, facts)
    return facts


def _search_verified(report: Path) -> dict[str, Any]:
    """:func:`verified` for a search's record: ``read_search`` re-verifies it as
    ``actuator explain`` does."""
    key = str(report)
    with _lock:
        kept = _checked.get(key)
    if kept is not None and _signature(report, kept[1]) == kept[0]:
        return kept[2]
    evidence: tuple[str, ...] = ()
    try:
        # The files the check reads, stated before it reads them, as for a run's record.
        listed = json.loads((report / "search.json").read_text(encoding="utf-8"))["evidence"]
        evidence = tuple(
            str(artifact["path"]) for artifact in listed["artifacts"] if artifact.get("path")
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    signature = _signature(report, evidence)
    try:
        from actuator.search.document import read_search

        document = read_search(report)
        problems = document["integrity_problems"]
    except Exception:  # noqa: BLE001 - an unreadable record is one that does not verify
        document, problems = {}, ["unreadable"]
    status = document.get("status")
    facts: dict[str, Any] = (
        {"ok": False, "outcome": "unverified", "counts": None}
        if problems
        else {"ok": True, "outcome": status if isinstance(status, str) else None, "counts": None}
    )
    with _lock:
        _checked[key] = (signature, evidence, facts)
    return facts


_ADVICE = re.compile(
    r"Export proceeds so you can inspect the artifact; pass --strict-gate to block export[^.]*\."
)
"""The command line's advice the gate's reason ends with on an advisory verdict
(``audit/shipgate._verdict``), which names its flag."""
_FLAG = re.compile(r"(?<![\w-])--[a-z]")


def gate_words(reason: str) -> str:
    """The gate's ``reason`` as the app says it: the command line's advice on how to make the gate
    hold the model back (:data:`_ADVICE`) said without its flag, and any other sentence that names
    a command-line flag left out. The record keeps the command line's own words."""
    said = _ADVICE.sub("It can still be exported, so you can try it.", reason)
    if _FLAG.search(said):
        said = " ".join(part for part in re.split(r"(?<=\.)\s+", said) if not _FLAG.search(part))
    return said


def _rows(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of the lines of ``path`` (its last :data:`_TAIL` bytes), oldest first."""
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - _TAIL))
            lines = stream.read().decode("utf-8", "replace").split("\n")
    except OSError:
        return []
    rows = []
    for line in lines[1 if len(lines) > 1 and size > _TAIL else 0 :]:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def stopped_at(report: Path) -> dict[str, Any] | None:
    """Where a run that began stopped: ``phase``, the run's phase it was in (``phases.jsonl``'s
    newest row, where that row started it: ``download``, ``measure_original``, ``train``,
    ``measure_trained``, ``save``, ``export``; ``None`` where it stopped between phases), and
    ``step`` and ``total_steps``, its last logged training step (``metrics.jsonl``), each
    ``None`` where the run did not record it. ``None`` where the run never began: it logged no
    step and started no phase but a download that finished (the model is loaded after it, so a
    refusal there is one before the run began)."""
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    steps = [row for row in _rows(report / METRICS) if isinstance(row.get("step"), int)]
    newest = phases[-1] if phases else {}
    if not (
        steps
        or newest.get("state") == "started"
        or any(row["phase"] != "download" for row in phases)
    ):
        return None
    total = steps[-1].get("max_steps") if steps else None
    return {
        "phase": newest["phase"] if newest.get("state") == "started" else None,
        "step": steps[-1]["step"] if steps else None,
        "total_steps": total if isinstance(total, int) and total > 0 else None,
    }


def training_ended(report: Path) -> bool:
    """Whether the run in ``report`` has ended its training (``phases.jsonl``: its ``train`` phase
    done, or a later phase begun), so a stop asked now changes nothing: the training reads the
    stop only between its steps."""
    later = ("measure_trained", "save", "export")
    return any(
        (row["phase"] == "train" and row.get("state") == "done") or row["phase"] in later
        for row in _rows(report / PHASES)
        if isinstance(row.get("phase"), str)
    )


def _trained_to_end(report: Path) -> bool:
    """Whether the run's last logged training step is its last planned one (:func:`stopped_at`)."""
    at = stopped_at(report) or {}
    step, total = at.get("step"), at.get("total_steps")
    return isinstance(step, int) and isinstance(total, int) and step >= total


def ended(job: dict[str, Any], refusal_file: Path) -> str | None:
    """How a finished job ended: ``completed``, ``stopped`` (Stop and Keep), ``cancelled``,
    ``refused`` (the command wrote a refusal record before the run began: no step logged and no
    phase started but a download that finished, :func:`stopped_at`), ``failed`` (any other
    non-zero exit, a refusal after the run began among them, or a process that never started)
    or ``lost`` (its server stopped while it ran and its process ended unrecorded,
    ``JobStore._watch``); ``None`` while it is queued or running. Exit 2 or 4 with the run's
    record written and no refusal is a run that ended with its verdict (the gate blocked its
    export, or the verdict is indeterminate). A Stop and Keep that came during the last step,
    whose run then logged its last planned step, stopped nothing: ``completed``."""
    if job.get("status") != "finished":
        return None
    if job.get("lost"):
        return "lost"
    if job.get("cancelled"):
        return "cancelled"
    code = job.get("exit_code")
    report = Path(job["report"])
    if code not in (None, 0) and refusal_file.is_file():
        return "failed" if stopped_at(report) is not None else "refused"
    if code == 0 or (code in (2, 4) and any((report / name).is_file() for name in _RECORDS)):
        stopped = job.get("stop_requested") and not _trained_to_end(report)
        return "stopped" if stopped else "completed"
    return "failed"


def _downloading(report: Path) -> dict[str, int] | None:
    """The model's download while it is the newest phase the run started (its last
    ``phases.jsonl`` row is ``download`` in state ``started``): ``{"bytes_done", "bytes_total"}``
    as that row counted them, each 0 where it counted none (all of it already on this computer,
    or before the first count); ``None`` otherwise."""
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    if not phases or (phases[-1]["phase"], phases[-1].get("state")) != ("download", "started"):
        return None
    counted = {key: phases[-1].get(key) for key in ("bytes_done", "bytes_total")}
    return {
        key: value if isinstance(value, int) and not isinstance(value, bool) else 0
        for key, value in counted.items()
    }


def _active_phase(report: Path) -> str | None:
    """The phase currently running (the newest ``phases.jsonl`` row in state ``started``), else
    ``None``."""
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    if not phases or phases[-1].get("state") != "started":
        return None
    return phases[-1]["phase"]


def progress(report: Path) -> dict[str, Any]:
    """A running job's progress from its last logged rows: ``step``, ``total_steps``,
    ``fraction``, ``loss`` (the latest logged), ``eta_seconds`` (the run's own estimate from
    its measured step rate, ``eta_s``; ``None`` once training has ended or all planned steps
    completed, so final scoring never shows a stale countdown), ``phase`` (the newest active
    phase name, e.g. ``download``, ``measure_original``, ``train``, ``measure_trained``, ``save``,
    ``export``; ``None`` between phases), and ``download`` (:func:`_downloading`), ``None`` but
    while the run is getting its model."""
    shown: dict[str, Any] = dict.fromkeys(
        ("step", "total_steps", "fraction", "loss", "eta_seconds", "phase")
    )
    shown["download"] = _downloading(report)
    shown["phase"] = _active_phase(report)
    for row in reversed(_rows(report / METRICS)):
        if shown["step"] is None and isinstance(row.get("step"), int):
            shown["step"] = row["step"]
            total = row.get("max_steps")
            shown["total_steps"] = total if isinstance(total, int) and total > 0 else None
            eta = row.get("eta_s")
            shown["eta_seconds"] = eta if isinstance(eta, (int, float)) and eta > 0 else None
        if shown["loss"] is None and isinstance(row.get("loss"), (int, float)):
            shown["loss"] = row["loss"]
    if shown["step"] is not None and shown["total_steps"]:
        shown["fraction"] = min(1.0, max(0.0, shown["step"] / shown["total_steps"]))
        if shown["step"] >= shown["total_steps"]:
            shown["eta_seconds"] = None
    if training_ended(report):
        shown["eta_seconds"] = None
    return shown


def artifact(report: Path) -> dict[str, Any] | None:
    """A finished export's file: its one GGUF file, or else the folder it wrote (several GGUF
    types, or a checkpoint folder), with its size in bytes; ``None`` where nothing is there."""
    if not report.is_dir():
        return None
    ggufs = sorted(report.glob("*.gguf"))
    if len(ggufs) == 1:
        return {"path": str(ggufs[0]), "size_bytes": ggufs[0].stat().st_size}
    files = [path for path in report.rglob("*") if path.is_file()]
    if not files:
        return None
    return {"path": str(report), "size_bytes": sum(path.stat().st_size for path in files)}


def kept(job: dict[str, Any]) -> tuple[Path, bool] | None:
    """The model a finished job kept, ``(folder, held)``, or ``None``: the one rule chat, export,
    the export's options and judging find it by (``JobStore.run_model``) and the listing's
    ``model`` says. A run's is the one its record names (``quantize.kept_model``: its export, or
    what its gate held back, ``held`` true); a search's, its chosen try's export (its
    ``search.json``'s ``chosen.artifact``, which the search records only for a try whose gate let
    it be exported); a merge's or a refusal removal's, the ``model`` it wrote."""
    if job.get("status") != "finished":
        return None
    from actuator.actuators.quantize import kept_model

    report = Path(job["report"])
    if job.get("kind") != "search":
        return kept_model(report)
    try:
        document = json.loads((report / "search.json").read_text(encoding="utf-8"))
        chosen = ((document.get("chosen") or {}).get("artifact") or {}).get("path")
    except (OSError, ValueError, AttributeError):
        return None
    folder = report / chosen if isinstance(chosen, str) and chosen else None
    found = kept_model(folder.parent) if folder is not None and folder.is_dir() else None
    return found if found is not None and found[0].name == folder.name else None


def resumable(job: dict[str, Any]) -> bool:
    """Whether ``actuator resume`` would resume the ended run of ``job`` now: a training run's
    job that has ended, whose run passes the resume command's own rule
    (``cli._main.resume_point``: its recipe written, no receipt, a checkpoint written in full)."""
    if job.get("status") != "finished" or job.get("kind") not in ("train", "recipe", "resume"):
        return False
    from actuator.cli._main import resume_point
    from actuator.errors import ActuatorRefusal

    try:
        resume_point(Path(job["report"]))
    except (ActuatorRefusal, OSError):
        return False
    return True


def summarize(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    """``job``'s record with ``outcome``, ``ended``, ``counts``, ``progress``, ``resumable``,
    ``stopped_at`` (a job that ``failed`` after its run began, or was ``stopped`` and kept,
    :func:`stopped_at`; else ``None``),
    ``model`` (it ended keeping a model, :func:`kept`) and, for a finished export, ``artifact``."""
    report = Path(job["report"])
    how = ended(job, refusal_file)
    facts = verified(report) if job.get("status") == "finished" else None
    shown = {
        **job,
        "outcome": facts["outcome"] if facts else None,
        "ended": how,
        "counts": facts["counts"] if facts else None,
        "progress": progress(report) if job.get("status") == "running" else None,
        "resumable": resumable(job),
        "stopped_at": stopped_at(report) if how in ("failed", "stopped") else None,
        "model": how in ("completed", "stopped") and kept(job) is not None,
    }
    if job.get("kind") == "export" and how == "completed":
        found = artifact(report)
        if found is not None:
            shown["artifact"] = found
    return shown
