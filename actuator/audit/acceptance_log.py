"""Append-only ship-gate acceptance log (pure Python standard library).

Records one JSONL line per ship-gate verdict or ``--export-anyway`` override so operators
can audit certification rates, advisory acceptances, and manual overrides over time
without adding heavy dependencies or slowing down runs.

Design invariants:
- Pure stdlib (zero PyTorch, MLX, or third-party imports).
- Append-only JSONL writes guarded by ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on
  Windows (with a safe fallback when neither OS locking module is present).
- Strict ``"\\n"`` JSONL line splitting (never ``str.splitlines()``), so embedded Unicode
  line separators (U+2028, U+2029, U+0085) inside string fields round-trip intact, with
  surrogate-safe JSON fallback for POSIX filenames carrying surrogate-escaped bytes.
- Best-effort fail-safe when writing to the default cache path (a read-only cache
  directory or encoding/validation error never fails a run), and fail-loud when a caller
  supplies an explicit ``log_path``.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from actuator.audit.evidence import digest_bytes, digest_file

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None

_msvcrt: Any
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None

__all__ = [
    "ACCEPTANCE_LOG_ENV",
    "ACCEPTANCE_LOG_SCHEMA",
    "DEFAULT_ACCEPTANCE_LOG_FILENAME",
    "AcceptanceEntry",
    "append_acceptance_entry",
    "default_acceptance_log_path",
    "entry_from_receipt",
    "entry_from_verdict",
    "read_acceptance_log",
    "record_shipgate_acceptance",
    "summarize_acceptance_log",
]

ACCEPTANCE_LOG_SCHEMA = "actuator.acceptance_log/v1"
ACCEPTANCE_LOG_ENV = "ACTUATOR_ACCEPTANCE_LOG"
DEFAULT_ACCEPTANCE_LOG_FILENAME = "shipgate-acceptance.jsonl"

_DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none", "disable", "disabled"})


@dataclass(frozen=True)
class AcceptanceEntry:
    """One append-only record of a ship-gate decision or export override."""

    timestamp_utc: str
    run_id: str
    artifact_path: str
    verdict: str
    certified: bool
    strict_gate: bool
    ship_gate_decision: str
    override_reason: str = ""
    receipt_sha256: str = ""
    model: str = ""
    method: str = ""
    schema_version: str = ACCEPTANCE_LOG_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != ACCEPTANCE_LOG_SCHEMA:
            raise ValueError(
                f"unsupported acceptance log schema_version {self.schema_version!r}; "
                f"expected {ACCEPTANCE_LOG_SCHEMA!r}"
            )
        if not isinstance(self.certified, bool):
            raise TypeError(f"certified must be bool, got {type(self.certified).__name__}")
        if not isinstance(self.strict_gate, bool):
            raise TypeError(f"strict_gate must be bool, got {type(self.strict_gate).__name__}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "run_id": self.run_id,
            "artifact_path": self.artifact_path,
            "verdict": self.verdict,
            "certified": self.certified,
            "strict_gate": self.strict_gate,
            "ship_gate_decision": self.ship_gate_decision,
            "override_reason": self.override_reason,
            "receipt_sha256": self.receipt_sha256,
            "model": self.model,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AcceptanceEntry:
        if not isinstance(data, Mapping):
            raise TypeError(f"expected JSON object, got {type(data).__name__}")
        schema = data.get("schema_version", ACCEPTANCE_LOG_SCHEMA)
        if schema != ACCEPTANCE_LOG_SCHEMA:
            raise ValueError(
                f"unsupported acceptance log schema_version {schema!r}; "
                f"expected {ACCEPTANCE_LOG_SCHEMA!r}"
            )
        for required_key in (
            "timestamp_utc",
            "run_id",
            "artifact_path",
            "verdict",
            "certified",
            "strict_gate",
            "ship_gate_decision",
        ):
            if required_key not in data:
                raise ValueError(f"missing required field {required_key!r}")
        certified = data["certified"]
        strict_gate = data["strict_gate"]
        if not isinstance(certified, bool):
            raise TypeError(f"certified must be a JSON boolean, got {certified!r}")
        if not isinstance(strict_gate, bool):
            raise TypeError(f"strict_gate must be a JSON boolean, got {strict_gate!r}")
        return cls(
            timestamp_utc=str(data["timestamp_utc"]),
            run_id=str(data["run_id"]),
            artifact_path=str(data["artifact_path"]),
            verdict=str(data["verdict"]),
            certified=certified,
            strict_gate=strict_gate,
            ship_gate_decision=str(data["ship_gate_decision"]),
            override_reason=str(data.get("override_reason") or ""),
            receipt_sha256=str(data.get("receipt_sha256") or ""),
            model=str(data.get("model") or ""),
            method=str(data.get("method") or ""),
            schema_version=str(schema),
        )


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@contextlib.contextmanager
def _exclusive_file_lock(handle: BinaryIO) -> Iterator[None]:
    """Acquire an exclusive interprocess file lock on POSIX (``fcntl.flock``) or Windows
    (``msvcrt.locking`` on byte 0), with a safe fallback when neither is available."""
    if _fcntl is not None:
        _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)
        return
    if _msvcrt is not None:
        handle.seek(0, os.SEEK_SET)
        _msvcrt.locking(handle.fileno(), _msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            try:
                handle.flush()
            finally:
                handle.seek(0, os.SEEK_SET)
                _msvcrt.locking(handle.fileno(), _msvcrt.LK_UNLCK, 1)
        return
    yield


def default_acceptance_log_path() -> Path | None:
    """Resolve the default ship-gate acceptance log path.

    Precedence:
    1. ``ACTUATOR_ACCEPTANCE_LOG`` environment variable:
       - ``"off"``, ``"0"``, ``"false"``, ``"no"``, ``"none"``, or ``"disabled"``
         (case-insensitive) disables logging cleanly and returns ``None``.
       - Any other non-empty value is expanded and returned as a :class:`Path`.
    2. Default cache path: ``~/.cache/actuator/shipgate-acceptance.jsonl``.
    """
    raw = os.environ.get(ACCEPTANCE_LOG_ENV)
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            if stripped.lower() in _DISABLED_VALUES:
                return None
            return Path(stripped).expanduser()
    home = os.path.expanduser("~")
    if not home or home == "~":
        return None
    return Path(home) / ".cache" / "actuator" / DEFAULT_ACCEPTANCE_LOG_FILENAME


def _encode_entry_line(entry: AcceptanceEntry) -> bytes:
    """Serialize ``entry`` to a single newline-terminated UTF-8 JSONL record.

    Preserves normal Unicode directly in UTF-8; falls back to ``ensure_ascii=True`` when
    any string contains lone surrogate code points (for example, POSIX filenames decoded
    via ``surrogateescape``), so writing never fails with ``UnicodeEncodeError``.
    """
    data = entry.as_dict()
    serialized = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    try:
        return (serialized + "\n").encode("utf-8")
    except UnicodeEncodeError:
        ascii_serialized = json.dumps(
            data,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return (ascii_serialized + "\n").encode("ascii")


def append_acceptance_entry(log_path: str | Path, entry: AcceptanceEntry) -> Path:
    """Atomically append one :class:`AcceptanceEntry` line to ``log_path``.

    Creates missing parent directories, takes an exclusive interprocess file lock before
    seeking to end-of-file, writes the complete JSONL line in one write call, and flushes.
    """
    if not isinstance(entry, AcceptanceEntry):
        raise TypeError(f"expected AcceptanceEntry, got {type(entry).__name__}")
    dest = Path(log_path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = _encode_entry_line(entry)
    with dest.open("ab") as handle, _exclusive_file_lock(handle):
        handle.seek(0, os.SEEK_END)
        handle.write(payload)
        handle.flush()
    return dest


def read_acceptance_log(
    log_path: str | Path,
    *,
    skip_corrupt: bool = False,
) -> list[AcceptanceEntry]:
    """Read all entries from an append-only acceptance log JSONL file.

    Splits strictly on ``"\\n"`` (never :meth:`str.splitlines`) so embedded Unicode line
    separators (``\\u2028``, ``\\u2029``, ``\\u0085``) inside string values never split
    valid records. Returns an empty list when ``log_path`` does not exist yet.
    """
    path = Path(log_path).expanduser()
    if not path.exists():
        return []
    raw_text = path.read_text(encoding="utf-8")
    entries: list[AcceptanceEntry] = []
    for line_no, raw_line in enumerate(raw_text.split("\n"), start=1):
        line = raw_line.removesuffix("\r")
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            entries.append(AcceptanceEntry.from_dict(obj))
        except (ValueError, TypeError, KeyError) as exc:
            if skip_corrupt:
                continue
            raise ValueError(f"{path}:{line_no}: malformed acceptance log entry: {exc}") from exc
    return entries


def summarize_acceptance_log(
    entries_or_path: Sequence[AcceptanceEntry] | str | Path,
) -> dict[str, Any]:
    """Compute summary statistics over acceptance log entries or a log path."""
    entries: Sequence[AcceptanceEntry] = (
        read_acceptance_log(entries_or_path)
        if isinstance(entries_or_path, (str, Path))
        else entries_or_path
    )
    total = len(entries)
    certified = sum(1 for item in entries if item.certified)
    strict_gate_runs = sum(1 for item in entries if item.strict_gate)
    overridden = sum(1 for item in entries if bool(item.override_reason.strip()))
    verdict_counts = Counter(item.verdict for item in entries)
    decision_counts = Counter(item.ship_gate_decision for item in entries)
    method_counts = Counter(item.method for item in entries if item.method)
    return {
        "total": total,
        "certified": certified,
        "uncertified": total - certified,
        "strict_gate_runs": strict_gate_runs,
        "advisory_runs": total - strict_gate_runs,
        "overridden": overridden,
        "override_rate": round(overridden / total, 6) if total else 0.0,
        "by_verdict": dict(sorted(verdict_counts.items())),
        "by_decision": dict(sorted(decision_counts.items())),
        "by_method": dict(sorted(method_counts.items())),
        "first_timestamp_utc": entries[0].timestamp_utc if entries else None,
        "last_timestamp_utc": entries[-1].timestamp_utc if entries else None,
    }


def _resolve_receipt_sha256(run_dir: Path, receipt: Mapping[str, Any]) -> str:
    digest_path = run_dir / "receipt.json.sha256"
    if digest_path.is_file():
        try:
            first_token = digest_path.read_text(encoding="utf-8").strip().partition(" ")[0]
            if len(first_token) == 64 and all(c in "0123456789abcdefABCDEF" for c in first_token):
                return f"sha256:{first_token.lower()}"
        except OSError:
            pass
    receipt_file = run_dir / "receipt.json"
    if receipt_file.is_file():
        try:
            return digest_file(receipt_file)
        except OSError:
            pass
    canonical = (json.dumps(dict(receipt), indent=2, sort_keys=True) + "\n").encode("utf-8")
    return digest_bytes(canonical)


def _derive_decision(
    *,
    status: str,
    certified: bool,
    strict_gate: bool,
    blocks_export: bool,
    override_reason: str,
    explicit_override: bool,
) -> str:
    if explicit_override and blocks_export:
        return "export_anyway_override"
    if blocks_export:
        return "blocked"
    if certified:
        return "certified"
    if not strict_gate:
        return "advisory_allowed"
    return status or "unknown"


def entry_from_receipt(
    run_dir: str | Path,
    receipt: Mapping[str, Any],
    *,
    override_reason: str | None = None,
    artifact_path: str | Path | None = None,
    ship_gate_decision: str | None = None,
    timestamp_utc: str | None = None,
) -> AcceptanceEntry:
    """Build an :class:`AcceptanceEntry` from a run directory and receipt document."""
    run_path = Path(run_dir)
    run_meta = receipt.get("run") if isinstance(receipt.get("run"), Mapping) else {}
    gate_meta = receipt.get("ship_gate") if isinstance(receipt.get("ship_gate"), Mapping) else {}
    export_meta = receipt.get("export") if isinstance(receipt.get("export"), Mapping) else {}

    run_id = str(run_meta.get("id") or run_path.name or "unnamed")
    model = str(run_meta.get("model") or "")
    method = str(run_meta.get("transform") or "")

    status = str(gate_meta.get("status") or "")
    verdict = str(gate_meta.get("verdict") or status or "unknown")
    certified = bool(gate_meta.get("certified", False))
    strict_gate = bool(gate_meta.get("strict_gate", False))
    blocks_export = bool(gate_meta.get("blocks_export", False)) or bool(
        export_meta.get("blocked", False)
    )

    explicit_override = override_reason is not None and bool(str(override_reason).strip())
    eff_override = (
        str(override_reason).strip()
        if explicit_override
        else str(gate_meta.get("override_reason") or "").strip()
    )

    if artifact_path is not None:
        resolved_artifact = str(artifact_path)
    else:
        kept_meta = export_meta.get("kept") if isinstance(export_meta.get("kept"), Mapping) else {}
        resolved_artifact = str(export_meta.get("path") or kept_meta.get("path") or run_path)

    decision = (
        str(ship_gate_decision).strip()
        if ship_gate_decision is not None and str(ship_gate_decision).strip()
        else _derive_decision(
            status=status,
            certified=certified,
            strict_gate=strict_gate,
            blocks_export=blocks_export,
            override_reason=eff_override,
            explicit_override=explicit_override,
        )
    )

    return AcceptanceEntry(
        timestamp_utc=timestamp_utc or _utc_now_iso(),
        run_id=run_id,
        artifact_path=resolved_artifact,
        verdict=verdict,
        certified=certified,
        strict_gate=strict_gate,
        ship_gate_decision=decision,
        override_reason=eff_override,
        receipt_sha256=_resolve_receipt_sha256(run_path, receipt),
        model=model,
        method=method,
    )


def entry_from_verdict(
    verdict: Any,
    *,
    run_id: str = "",
    artifact_path: str | Path = "",
    model: str = "",
    method: str = "",
    override_reason: str | None = None,
    receipt_sha256: str = "",
    ship_gate_decision: str | None = None,
    timestamp_utc: str | None = None,
) -> AcceptanceEntry:
    """Build an :class:`AcceptanceEntry` directly from a :class:`GateVerdict`."""
    status = str(getattr(verdict, "status", "") or "")
    summary_verdict = str(getattr(verdict, "verdict", "") or status or "unknown")
    certified = bool(getattr(verdict, "certified", False))
    strict_gate = bool(getattr(verdict, "strict_gate", False))
    blocks_export = bool(getattr(verdict, "blocks_export", False))
    explicit_override = override_reason is not None and bool(str(override_reason).strip())
    eff_override = (
        str(override_reason).strip()
        if explicit_override
        else str(getattr(verdict, "override_reason", "") or "").strip()
    )
    decision = (
        str(ship_gate_decision).strip()
        if ship_gate_decision is not None and str(ship_gate_decision).strip()
        else _derive_decision(
            status=status,
            certified=certified,
            strict_gate=strict_gate,
            blocks_export=blocks_export,
            override_reason=eff_override,
            explicit_override=explicit_override,
        )
    )
    return AcceptanceEntry(
        timestamp_utc=timestamp_utc or _utc_now_iso(),
        run_id=run_id or "unnamed",
        artifact_path=str(artifact_path) if artifact_path else "",
        verdict=summary_verdict,
        certified=certified,
        strict_gate=strict_gate,
        ship_gate_decision=decision,
        override_reason=eff_override,
        receipt_sha256=str(receipt_sha256 or ""),
        model=str(model or ""),
        method=str(method or ""),
    )


def record_shipgate_acceptance(
    run_dir: str | Path,
    receipt: Mapping[str, Any],
    *,
    log_path: str | Path | None = None,
    override_reason: str | None = None,
    artifact_path: str | Path | None = None,
    ship_gate_decision: str | None = None,
    timestamp_utc: str | None = None,
) -> Path | None:
    """Record a receipt's ship-gate acceptance or override to the append-only log.

    Failure semantics:
    - When ``log_path`` is supplied explicitly, write failures raise loudly (``OSError``).
    - When ``log_path`` is ``None``, writes best-effort to :func:`default_acceptance_log_path`:
      returns ``None`` cleanly when disabled via ``ACTUATOR_ACCEPTANCE_LOG=off`` / ``0`` or
      when the default cache location is read-only, unwritable, or fails serialization.
    """
    if log_path is not None:
        entry = entry_from_receipt(
            run_dir,
            receipt,
            override_reason=override_reason,
            artifact_path=artifact_path,
            ship_gate_decision=ship_gate_decision,
            timestamp_utc=timestamp_utc,
        )
        return append_acceptance_entry(log_path, entry)
    dest = default_acceptance_log_path()
    if dest is None:
        return None
    try:
        entry = entry_from_receipt(
            run_dir,
            receipt,
            override_reason=override_reason,
            artifact_path=artifact_path,
            ship_gate_decision=ship_gate_decision,
            timestamp_utc=timestamp_utc,
        )
        return append_acceptance_entry(dest, entry)
    except (OSError, ValueError, TypeError):
        return None
