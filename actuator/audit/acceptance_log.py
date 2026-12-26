"""Append-only local log of what the ship-gate decided and who exported past it (JSONL)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_bytes, digest_file, json_bytes, submap
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import file_lock

ACCEPTANCE_LOG_SCHEMA = "actuator.acceptance_log/v1"
ACCEPTANCE_LOG_ENV = "ACTUATOR_ACCEPTANCE_LOG"
DEFAULT_ACCEPTANCE_LOG_FILENAME = "shipgate-acceptance.jsonl"
_DISABLED = frozenset({"0", "off", "false", "no", "none", "disable", "disabled"})


def default_acceptance_log_path() -> Path | None:
    named = (os.environ.get(ACCEPTANCE_LOG_ENV) or "").strip()
    if named:
        return None if named.lower() in _DISABLED else Path(named).expanduser()
    home = os.path.expanduser("~")
    return (
        None
        if not home or home == "~"
        else Path(home) / ".cache" / "actuator" / DEFAULT_ACCEPTANCE_LOG_FILENAME
    )


def acceptance_entry(
    run_dir: str | Path,
    receipt: Mapping[str, Any],
    *,
    override_reason: str = "",
    artifact_path: str | Path | None = None,
    ship_gate_decision: str = "",
) -> dict[str, Any]:
    root = Path(run_dir)
    run = submap(receipt, "run")
    gate = submap(receipt, "ship_gate")
    exp = submap(receipt, "export")
    st = str(gate.get("status") or "")
    cert = bool(gate.get("certified"))
    strict = bool(gate.get("strict_gate"))
    blk = bool(gate.get("blocks_export") or exp.get("blocked"))
    fallback = (
        "blocked"
        if blk
        else ("certified" if cert else (st or "unknown") if strict else "advisory_allowed")
    )
    sealed = root / "receipt.json"
    sha = digest_file(sealed) if sealed.is_file() else digest_bytes(json_bytes(receipt))
    return {
        "schema_version": ACCEPTANCE_LOG_SCHEMA,
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "run_id": str(run.get("id") or root.name or "unnamed"),
        "artifact_path": str(
            artifact_path or exp.get("path") or submap(exp, "kept").get("path") or root
        ),
        "verdict": str(gate.get("verdict") or st or "unknown"),
        "certified": cert,
        "strict_gate": strict,
        "ship_gate_decision": ship_gate_decision or fallback,
        "override_reason": str(override_reason or gate.get("override_reason") or "").strip(),
        "receipt_sha256": sha,
        "model": str(run.get("model") or ""),
        "method": str(run.get("transform") or ""),
    }


def record_shipgate_acceptance(
    run_dir: str | Path, receipt: Mapping[str, Any], **chosen: Any
) -> Path | None:
    log = default_acceptance_log_path()
    if log is None:
        return None
    entry = acceptance_entry(run_dir, receipt, **chosen)
    text = json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    line = text.encode(errors="backslashreplace")
    try:
        with file_lock(log) as held:
            held.seek(0, os.SEEK_END)
            held.write(line)
    except ActuatorRefusal as exc:
        if not exc.facts.get("unsupported"):
            return None
        with log.open("ab") as unlocked:
            unlocked.write(line)
    except OSError:
        return None
    return log
