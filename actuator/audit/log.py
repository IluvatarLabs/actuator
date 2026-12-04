"""Stdlib-only reader and hash-chain verifier for append-only JSONL audit logs.

Decoupled from training and control stacks so ``actuator.audit`` (receipt
verification and narration) never depends on deleted or optional runtime modules.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "AUDIT_CHAIN_GENESIS",
    "AUDIT_CHAIN_KEY",
    "AUDIT_CHAIN_VERSION",
    "AuditChainVerification",
    "AuditReadResult",
    "audit_log_parts",
    "read_audit_log",
    "verify_audit_chain",
]

AUDIT_CHAIN_VERSION = 1
AUDIT_CHAIN_GENESIS = "sha256:" + "0" * 64
AUDIT_CHAIN_KEY = "audit_chain"


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("sha256:"):
        return False
    digest = value.removeprefix("sha256:")
    return len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def _audit_digest(payload: Mapping[str, Any]) -> str:
    """Digest one canonical JSON object, independent of file formatting."""
    canonical = json.dumps(
        payload,
        default=str,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class AuditChainVerification:
    """Recomputed integrity of the parseable rows in one audit JSONL file."""

    status: str
    """``verified`` | ``partial`` | ``unchained`` | ``invalid`` | ``empty``."""

    total_rows: int
    chained_rows: int
    problems: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "rows": self.total_rows,
            "chained_rows": self.chained_rows,
            "problems": list(self.problems),
        }


@dataclass(frozen=True)
class AuditReadResult:
    """Parseable rows, torn/non-object lines, and the independently checked chain."""

    rows: tuple[dict[str, Any], ...]
    malformed_lines: tuple[int, ...]
    chain: AuditChainVerification


def verify_audit_chain(rows: Sequence[Mapping[str, Any]]) -> AuditChainVerification:
    """Re-derive every present audit-row link without rejecting unchained rows."""
    total = len(rows)
    if not total:
        return AuditChainVerification("empty", 0, 0)

    chained = sum(isinstance(row.get(AUDIT_CHAIN_KEY), Mapping) for row in rows)
    if not chained:
        return AuditChainVerification("unchained", total, 0)

    problems: list[str] = []
    previous: str | None = None
    first_chained = next(
        index
        for index, row in enumerate(rows)
        if isinstance(row.get(AUDIT_CHAIN_KEY), Mapping)
    )
    external_prev = False

    for index, row in enumerate(rows):
        raw_chain = row.get(AUDIT_CHAIN_KEY)
        if not isinstance(raw_chain, Mapping):
            if index >= first_chained:
                problems.append(
                    f"audit row {index} (seq={row.get('seq')}): chain metadata is missing"
                )
            continue

        chain = dict(raw_chain)
        if chain.get("v") != AUDIT_CHAIN_VERSION:
            problems.append(
                f"audit row {index} (seq={row.get('seq')}): chain version is "
                f"{chain.get('v')!r}, expected {AUDIT_CHAIN_VERSION}"
            )
        recorded = chain.get("sha256")
        if not isinstance(recorded, str):
            problems.append(
                f"audit row {index} (seq={row.get('seq')}): chain digest is missing"
            )
            recorded = ""

        unsigned_chain = {key: value for key, value in chain.items() if key != "sha256"}
        unsigned = {
            **{key: value for key, value in row.items() if key != AUDIT_CHAIN_KEY},
            AUDIT_CHAIN_KEY: unsigned_chain,
        }
        if recorded != _audit_digest(unsigned):
            problems.append(
                f"audit row {index} (seq={row.get('seq')}): digest does not match its content"
            )

        linked = chain.get("prev")
        if previous is None:
            if first_chained > 0:
                if linked != AUDIT_CHAIN_GENESIS:
                    problems.append(
                        f"audit row {index} (seq={row.get('seq')}): the first chained "
                        "row after the unchained prefix does not start a declared segment"
                    )
            elif linked != AUDIT_CHAIN_GENESIS:
                if _is_sha256(linked):
                    external_prev = True
                else:
                    problems.append(
                        f"audit row {index} (seq={row.get('seq')}): prev is not "
                        "the genesis link or a SHA-256 row digest"
                    )
        elif linked != previous:
            problems.append(
                f"audit row {index} (seq={row.get('seq')}): prev does not link to "
                "the preceding chained row"
            )
        previous = recorded

    if problems:
        status = "invalid"
    elif first_chained > 0 or external_prev:
        status = "partial"
    else:
        status = "verified"
    return AuditChainVerification(status, total, chained, tuple(problems))


def audit_log_parts(path: str | Path) -> tuple[Path, ...]:
    """Retained rollover parts in causal order, oldest through active."""
    target = Path(path)
    if not target.parent.exists():
        return ()
    numbered: list[tuple[int, Path]] = []
    prefix = f"{target.name}."
    for candidate in target.parent.glob(f"{target.name}.*"):
        suffix = candidate.name.removeprefix(prefix)
        if candidate.is_file() and suffix.isdigit() and int(suffix) >= 1:
            numbered.append((int(suffix), candidate))
    parts = [candidate for _number, candidate in sorted(numbered, reverse=True)]
    if target.is_file():
        parts.append(target)
    return tuple(parts)


def _part_identities(target: Path) -> tuple[tuple[str, int], ...]:
    return tuple((part.name, part.stat().st_ino) for part in audit_log_parts(target))


def _read_parts(target: Path) -> AuditReadResult:
    parts = audit_log_parts(target)
    if not parts:
        return AuditReadResult((), (), verify_audit_chain(()))
    rows: list[dict[str, Any]] = []
    malformed: list[int] = []
    malformed_locations: list[str] = []
    line_offset = 0
    for part in parts:
        lines_in_part = 0
        with part.open("r", encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, 1):
                lines_in_part = line_number
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    malformed.append(line_offset + line_number)
                    malformed_locations.append(f"{part.name}:{line_number}")
                    continue
                if not isinstance(row, Mapping):
                    malformed.append(line_offset + line_number)
                    malformed_locations.append(f"{part.name}:{line_number}")
                    continue
                rows.append(dict(row))
        line_offset += lines_in_part

    chain = verify_audit_chain(rows)
    integrity_problems = list(chain.problems)
    integrity_problems.extend(
        f"audit log {location}: malformed or non-object JSONL line"
        for location in malformed_locations
    )
    if not target.is_file() and parts:
        integrity_problems.append(
            f"audit log {target.name}: active file is missing while retained rollover "
            "parts remain"
        )
    if integrity_problems:
        chain = AuditChainVerification(
            "invalid", chain.total_rows, chain.chained_rows, tuple(integrity_problems)
        )
    return AuditReadResult(
        rows=tuple(rows),
        malformed_lines=tuple(malformed),
        chain=chain,
    )


def read_audit_log(path: str | Path) -> AuditReadResult:
    """Read all retained audit JSONL parts without hiding torn appends."""
    target = Path(path)
    while True:
        try:
            before = _part_identities(target)
            result = _read_parts(target)
            if _part_identities(target) == before:
                return result
        except FileNotFoundError:
            continue
