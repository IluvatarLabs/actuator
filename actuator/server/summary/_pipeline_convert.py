# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Conversion (RADLADS) progress, gate checks, resumability, and job summary helpers."""

from __future__ import annotations

import functools
from datetime import datetime
from pathlib import Path
from typing import Any

from actuator.server.summary._verdict import (
    _has_diff_file,
    _lock,
    _read_json_file,
    _regressed,
    _rows,
    _stat,
    ended,
    verified,
)

CONVERT_PROGRESS = "progress.jsonl"
GATES = "gates.json"
CONVERT_CHECKPOINTS = ("checkpoint", "checkpoint.tmp", "checkpoint.old")
CHECKS = {"chat check": "chat", "long-context check": "long_context", "paired verdict": "verdict"}
OPTIONAL_KERNELS = {"convolution": "causal_conv1d", "attention": "fla"}
CONVERT_CHECKS = (
    ("chat", "chat_check.json", "skip_chat_check", "chat_check"),
    ("long_context", "niah_report.json", "skip_niah", "niah"),
    ("verdict", "against-1/receipt.json", "skip_judge", "judge"),
)
OWN_REPORTS = tuple((name, where) for name, where, _, _ in CONVERT_CHECKS)
_json_cache: dict[str, tuple[tuple[Any, ...], Any]] = {}


@functools.lru_cache(maxsize=64)
def _convert_args(command: tuple[str, ...]) -> Any:
    from actuator.errors import ActuatorRefusal
    from actuator.server.jobs import parse_argv

    try:
        return parse_argv(list(command[3:]))
    except (ActuatorRefusal, ValueError, IndexError):
        return None


def _convert_plan(job: dict[str, Any]) -> list[dict[str, Any]]:
    from actuator.doors.convert import PRESETS, parse_tokens
    from actuator.errors import ActuatorRefusal

    args = _convert_args(tuple(job.get("command") or ()))
    if args is None or getattr(args, "preset", None) not in PRESETS:
        return []
    preset = PRESETS[args.preset]
    plan = []
    for stage in ("stage1", "stage2", "chat"):
        raw = getattr(args, f"{stage}_tokens", None)
        try:
            tokens = preset[f"{stage}_tokens"] if raw is None else parse_tokens(raw, stage)
        except (ActuatorRefusal, ValueError, TypeError):
            return []
        if tokens > 0:
            plan.append({"stage": stage, "tokens": int(tokens)})
    return plan


def convert_gates(report: Path) -> dict[str, Any] | None:
    gates = _read_json_file(report / GATES)
    if not isinstance(gates, dict) or not isinstance(gates.get("blocked"), list):
        return None
    gates["blocked"] = [str(b) for b in gates["blocked"]]
    return gates


def convert_place(report: Path) -> dict[str, Any] | None:
    from actuator.doors.convert import read_checkpoint_state

    for name in CONVERT_CHECKPOINTS:
        state = read_checkpoint_state(report / name)
        if state is not None:
            return state
    return None


def _convert_saved(report: Path) -> bool:
    return convert_place(report) is not None


@functools.cache
def _kernels_here() -> dict[str, bool | None]:
    import importlib.util

    def installed(package: str) -> bool | None:
        try:
            return importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            return None

    return {name: installed(package) for name, package in OPTIONAL_KERNELS.items()}


def convert_resumable(job: dict[str, Any]) -> bool:
    if job.get("status") != "finished" or job.get("kind") != "convert":
        return False
    report = Path(job["report"])
    return not (report / GATES).is_file() and _convert_saved(report)


def _convert_ended(job: dict[str, Any], code: Any, report: Path, refusal_file: Path) -> str:
    if code == 0 or (code == 2 and (report / GATES).is_file()):
        return "completed"
    signalled = isinstance(code, int) and (code < 0 or code >= 128)
    if job.get("stop_requested") and signalled and _convert_saved(report):
        return "paused"
    if code not in (None, 0) and refusal_file.is_file():
        return (
            "failed"
            if ((report / CONVERT_PROGRESS).is_file() or _convert_saved(report))
            else "refused"
        )
    return "failed"


def _read_json(path: Path) -> Any:
    signature = _stat(path)
    key = str(path)
    with _lock:
        kept_cached = _json_cache.get(key)
    if kept_cached is not None and kept_cached[0] == signature:
        return kept_cached[1]
    found = _read_json_file(path)
    with _lock:
        if len(_json_cache) > 512:
            _json_cache.clear()
        _json_cache[key] = (signature, found)
    return found


def _blocks(name: str, document: Any) -> bool:
    if name == "verdict":
        gate = document.get("ship_gate") if isinstance(document, dict) else None
        return isinstance(gate, dict) and (gate.get("blocks_export") is True or _regressed(gate))
    return isinstance(document, dict) and document.get("blocks_export") is True


def _check_passed(report: Path, name: str, document: Any) -> bool:
    if not isinstance(document, dict):
        return False
    if name == "verdict":
        gate = document.get("ship_gate")
        if not isinstance(gate, dict) or gate.get("blocks_export") is not False or _regressed(gate):
            return False
        against = verified(report / "against-1")
        return against is not None and bool(against.get("ok"))
    return document.get("blocks_export") is False


def _convert_blocked(
    report: Path, gates: dict[str, Any], job: dict[str, Any] | None = None
) -> list[str]:
    held: list[str] = []
    for raw in gates["blocked"]:
        mapped = CHECKS.get(raw, raw)
        if mapped not in held:
            held.append(mapped)
    req = (
        job.get("request") if isinstance(job, dict) and isinstance(job.get("request"), dict) else {}
    )
    args = _convert_args(tuple(job.get("command") or ())) if isinstance(job, dict) else None
    for name, where, skip_flag, gates_key in CONVERT_CHECKS:
        if name in held:
            continue
        path = report / where
        gate_entry = gates.get(gates_key)
        has_gate_entry = gate_entry is not None
        has_file = path.is_file()
        if job is not None:
            skipped = (req.get(skip_flag) is True) or (
                args is not None and bool(getattr(args, skip_flag, False))
            )
            expected = (not skipped) or has_gate_entry or has_file
        else:
            expected = has_gate_entry or has_file
        gate_blocks = isinstance(gate_entry, dict) and gate_entry.get("blocks_export") is True
        doc = _read_json(path) if has_file else None
        if gate_blocks or _blocks(name, doc) or (expected and not _check_passed(report, name, doc)):
            held.append(name)
    return held


def convert_outcome(
    report: Path, *, job: dict[str, Any] | None = None
) -> tuple[str | None, list[str] | None, dict[str, Any] | None]:
    receipt = report / "against-1" / "receipt.json"
    against = verified(report / "against-1") if receipt.is_file() else None
    if against is not None and not against["ok"]:
        return ("unverified", None, against)
    gates = convert_gates(report)
    if gates is None:
        return (None, None, against)
    blocked_by = _convert_blocked(report, gates, job=job)
    return ("blocked" if blocked_by else "passed", blocked_by, against)


def _epoch(stamp: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(stamp)).timestamp()
    except (TypeError, ValueError):
        return None


def _convert_where(job: dict[str, Any]) -> dict[str, Any]:
    report = Path(job["report"])
    plan = _convert_plan(job)
    rows = [row for row in _rows(report / CONVERT_PROGRESS) if isinstance(row.get("step"), int)]
    last = rows[-1] if rows else {}

    def number(key: str) -> int | float | None:
        val = last.get(key)
        return val if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    where: dict[str, Any] = {
        "plan": plan,
        "stage": last.get("stage") if isinstance(last.get("stage"), str) else None,
        "stage_index": number("stage_index"),
        "stages": number("stages") or (len(plan) or None),
        "step": number("step"),
        "steps": number("steps"),
        "tokens": number("tokens"),
        "stage_tokens": number("stage_tokens"),
        "tokens_per_second": number("tokens_per_second"),
        "memory_gib": number("memory_gib"),
        "stage_eta_seconds": number("eta_s"),
        "run_eta_seconds": number("run_eta_s"),
        "loss": number("loss"),
        "fraction": None,
        "fresh": False,
        "checking": None,
        "kernels": _kernels_here(),
    }
    started = _epoch(job.get("started_at"))
    written = number("time")
    where["fresh"] = bool(rows) and (
        started is None or (written is not None and written >= started)
    )
    names = [p["stage"] for p in plan]
    if where["stage"] in names and where["tokens"] is not None:
        at = names.index(where["stage"])
        sizes = [p["tokens"] for p in plan]
        if where["stage_tokens"]:
            sizes[at] = where["stage_tokens"]
        total = sum(sizes)
        if total > 0:
            where["fraction"] = min(1.0, max(0.0, (sum(sizes[:at]) + where["tokens"]) / total))
    args = _convert_args(tuple(job.get("command") or ()))
    if (report / "convert_manifest.json").is_file():
        skip = {
            name: bool(getattr(args, name, False))
            for name in ("skip_chat_check", "skip_niah", "skip_judge")
        }
        if not skip["skip_chat_check"] and not (report / "chat_check.json").is_file():
            where["checking"] = "chat"
        elif not skip["skip_niah"] and not (report / "niah_report.json").is_file():
            where["checking"] = "long_context"
        elif not skip["skip_judge"] and not (report / "against-1" / "receipt.json").is_file():
            where["checking"] = "verdict"
        else:
            where["checking"] = "finishing"
    elif (
        names
        and where["stage"] == names[-1]
        and where["step"] is not None
        and where["steps"] is not None
        and where["step"] >= where["steps"]
    ):
        where["checking"] = "saving"
    return where


def _summarize_convert(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    from actuator.actuators.quantize import kept_model

    report = Path(job["report"])
    how = ended(job, refusal_file)
    outcome, blocked_by, against = (
        convert_outcome(report, job=job) if job.get("status") == "finished" else (None, None, None)
    )
    counts = (
        against["counts"]
        if outcome in ("passed", "blocked") and against is not None and against["ok"]
        else None
    )
    progress_block = None
    if job.get("status") == "running":
        where = _convert_where(job)
        progress_block = {
            "step": where["step"],
            "total_steps": where["steps"],
            "fraction": None
            if where["checking"] in ("chat", "long_context", "verdict", "finishing")
            else where["fraction"],
            "loss": where["loss"],
            "eta_seconds": where["run_eta_seconds"] if where["fresh"] else None,
            "phase": None,
            "download": None,
            "convert": where,
        }
    position = None
    if how in ("failed", "paused", "cancelled", "lost"):
        where = _convert_where(job)
        position = {
            "phase": where["checking"] or where["stage"],
            "step": where["step"],
            "total_steps": where["steps"],
            "convert": where,
        }
    return {
        **job,
        "outcome": outcome,
        "ended": how,
        "counts": counts,
        "progress": progress_block,
        "resumable": convert_resumable(job),
        "resume_step": None,
        "stopped_at": position,
        "model": how == "completed"
        and job.get("status") == "finished"
        and kept_model(report) is not None,
        "model_adapter": False,
        "has_diff": _has_diff_file(report),
        "blocked_by": blocked_by,
    }
