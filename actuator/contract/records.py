"""AHC v1 — the DecisionRecord and the append-only audit tree.

Interactive Training 2's ``_round_actions`` (``yuntian-group/interactive-training``,
tag ``v2.0.2``, ``session.py:559-561``) gives the skeleton and Composer's ``Trace``
gives ran/didn't-run visibility
(``engine.py:142-158``); both lack the two things that make a receipt a receipt:
**what the controller saw** (with staleness) and **what happened to its request on
the way to the plant** (requested -> slewed -> clamped -> applied). Those are the
Actuator additions, and they are the substance of "a receipt for every decision".

Three invariants the rest of the system leans on:

* **Append-only.** An outcome that lands later is a *patch row* referencing the
  decision's ``seq``, never a mutation of the original line.
* **Monotone seq, forever.** Across rollbacks, across branches, across a resume.
* **History is a tree, never a rewritten timeline.** A rollback forks
  ``branch_id`` (Interactive Training 2's ``BranchTree.fork``, ``state.py:47-63``)
  and the
  ``AFTER_ROLLBACK`` record links ``{from_step, to_step, ckpt, branch_id}``, so
  the receipt shows the loop instead of pretending it did not happen.
* **Every persisted row is hash-linked.** Decisions, outcome patches and causal
  notes share one audit-specific chain, so removing a confirmation or fork event
  is as visible as editing a decision. Whole-file receipt evidence remains the
  external anchor; it is a separate integrity layer, not this chain under a
  second name.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.contract.knobs import WriteProvenance
from actuator.contract.verbs import Verb

__all__ = [
    "AUDIT_CHAIN_GENESIS",
    "AuditChainVerification",
    "AuditLog",
    "AuditReadResult",
    "BranchTree",
    "DecisionRecord",
    "JsonlWriter",
    "RecordInput",
    "audit_log_parts",
    "read_audit_log",
    "tree_violations",
    "verify_audit_chain",
]

RECORD_VERSION = 1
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


def _chained_row(row: Mapping[str, Any], previous: str) -> dict[str, Any]:
    """Return a copy with an audit-specific record-chain envelope.

    Caller-supplied chain metadata is discarded. The writer, not a controller or
    host payload, owns the integrity fields.
    """
    body = {key: value for key, value in row.items() if key != AUDIT_CHAIN_KEY}
    unsigned = {
        **body,
        AUDIT_CHAIN_KEY: {"v": AUDIT_CHAIN_VERSION, "prev": previous},
    }
    return {
        **body,
        AUDIT_CHAIN_KEY: {
            **unsigned[AUDIT_CHAIN_KEY],
            "sha256": _audit_digest(unsigned),
        },
    }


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
    """Re-derive every present audit-row link without rejecting rows that carry none.

    A file with no chain metadata is reported as ``unchained`` rather than
    damaged. An unchained prefix followed by newly appended,
    chained rows is ``partial``: the new segment is verified, while no claim is
    made about record-to-record integrity before that boundary. Likewise, a
    retained rollover segment whose first ``prev`` points outside this file is
    partial rather than falsely called complete.
    """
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
    external_predecessor = False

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
                # A bounded rollover can retain a suffix whose preceding row has
                # moved out of this file. That suffix is checkable internally but
                # cannot honestly be called a complete chain.
                if _is_sha256(linked):
                    external_predecessor = True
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
    elif first_chained > 0 or external_predecessor:
        status = "partial"
    else:
        status = "verified"
    return AuditChainVerification(status, total, chained, tuple(problems))


def audit_log_parts(path: str | Path) -> tuple[Path, ...]:
    """Retained rollover parts in causal order, oldest through active.

    ``JsonlWriter`` names the active file ``path`` and retained predecessors
    ``path.1``, ``path.2`` ... where the largest suffix is oldest. Discover the
    files from disk rather than from a caller's current ``backups`` setting: the
    artifacts that exist are the record a reader must verify.
    """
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


def read_audit_log(path: str | Path) -> AuditReadResult:
    """Read all retained audit JSONL parts without hiding a torn append.

    Invalid JSON and JSON values that are not objects are excluded from ``rows``
    and reported by one-based line number. The rest of the file remains readable:
    a process killed during its last write is the run most worth explaining. A
    malformed line is nevertheless an integrity failure: excluding it from the
    readable view must not let the remaining parseable subset claim verification.

    A log being written can roll over during the read: ``JsonlWriter`` renames the
    active file and shifts the parts, so a read that overlaps a rollover could see a
    row in two parts, or in none, or open a part that was just renamed. The read is
    therefore repeated until no part was renamed while it ran (the parts' names and
    inodes are the same before and after); appends do not repeat it.
    """
    target = Path(path)
    while True:
        try:
            before = _part_identities(target)
            result = _read_parts(target)
            if _part_identities(target) == before:
                return result
        except FileNotFoundError:  # a part renamed between listing and opening it
            continue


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


@dataclass(frozen=True)
class RecordInput:
    """One input the controller actually saw, with its age at decision time."""

    name: str
    value: float
    as_of_step: int
    staleness: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "as_of_step": self.as_of_step,
            "staleness": self.staleness,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RecordInput:
        return cls(
            name=d["name"],
            value=d["value"],
            as_of_step=int(d["as_of_step"]),
            staleness=int(d.get("staleness", 0)),
        )


@dataclass
class DecisionRecord:
    """One sense->decide->actuate cycle for one controller."""

    run_id: str
    branch_id: str
    step_decided: int
    controller_id: str
    controller_version: str
    mode: str
    inputs: tuple[RecordInput, ...] = ()
    internal: Mapping[str, Any] = field(default_factory=dict)
    writes: tuple[WriteProvenance, ...] = ()
    verbs: tuple[Verb, ...] = ()
    effects: tuple[Mapping[str, Any], ...] = ()
    """Cross-stage effects this controller emitted — derate, retarget, retune —
    each stamped ``applied`` with the values it would have written when it was
    withheld. The third actuation channel, in the same receipt as the other two."""

    suppressed_by: str | None = None
    cause: str = ""
    state_digest: str = ""
    controller_state: str | None = None
    """``reinitialized`` after a load with ``force_detached=True`` (``CheckpointStore.load``);
    else None."""

    seq: int = -1
    round: int = 0
    ts: float = field(default_factory=time.time)
    outcome: dict[str, Any] = field(
        default_factory=lambda: {
            "applied_at_step": None,
            "confirmed": None,
            "after_events": [],
            "ok": None,
            "error": None,
        }
    )
    verb_outcomes: list[dict[str, Any]] = field(default_factory=list)
    """Host confirmations keyed to the verb's stable ordinal in ``verbs``.

    A decision may stage more than one verb and each can succeed or fail
    independently. The record-wide ``outcome`` remains for non-verb audit
    patches; verb confirmation must never overwrite another verb's evidence.
    """
    v: int = RECORD_VERSION

    @property
    def counterfactual(self) -> str | None:
        """A shadowed *feedback* controller never experiences its own actuation,
        so the plant follows the un-actuated trajectory. Downstream analysis must
        never read a shadow record as "what would have happened"."""
        return "open_loop" if self.mode == "shadow" else None

    @staticmethod
    def digest(state: Mapping[str, Any]) -> str:
        payload = json.dumps(state, sort_keys=True, default=repr)
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": "decision",
            "v": self.v,
            "seq": self.seq,
            "run_id": self.run_id,
            "branch_id": self.branch_id,
            "round": self.round,
            "step_decided": self.step_decided,
            "ts": self.ts,
            "controller": {
                "id": self.controller_id,
                "version": self.controller_version,
                "state_digest": self.state_digest,
            },
            "mode": self.mode,
            "counterfactual": self.counterfactual,
            "controller_state": self.controller_state,
            "inputs": [i.as_dict() for i in self.inputs],
            "internal": dict(self.internal),
            "decision": {
                "writes": [w.as_dict() for w in self.writes],
                "verbs": [v.as_dict() for v in self.verbs],
                "effects": [dict(e) for e in self.effects],
            },
            "suppressed_by": self.suppressed_by,
            "outcome": dict(self.outcome),
            "verb_outcomes": [dict(item) for item in self.verb_outcomes],
            "cause": self.cause,
        }

    def outcome_for_verb(self, index: int) -> dict[str, Any]:
        """Return one verb's confirmation, or an empty mapping if none arrived."""
        for item in reversed(self.verb_outcomes):
            if item.get("verb_index") == index:
                return dict(item)
        return {}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DecisionRecord:
        controller = d.get("controller", {})
        decision = d.get("decision", {})
        record = cls(
            run_id=d["run_id"],
            branch_id=d["branch_id"],
            step_decided=int(d["step_decided"]),
            controller_id=controller.get("id", ""),
            controller_version=controller.get("version", ""),
            mode=d.get("mode", "active"),
            inputs=tuple(RecordInput.from_dict(i) for i in d.get("inputs", [])),
            internal=dict(d.get("internal", {})),
            writes=tuple(WriteProvenance.from_dict(w) for w in decision.get("writes", [])),
            verbs=tuple(Verb.from_dict(v) for v in decision.get("verbs", [])),
            effects=tuple(dict(e) for e in decision.get("effects", [])),
            suppressed_by=d.get("suppressed_by"),
            cause=d.get("cause", ""),
            state_digest=controller.get("state_digest", ""),
            controller_state=d.get("controller_state"),
            seq=int(d.get("seq", -1)),
            round=int(d.get("round", 0)),
            ts=float(d.get("ts", 0.0)),
            outcome=dict(d.get("outcome", {})),
            verb_outcomes=[dict(item) for item in d.get("verb_outcomes", ())],
            v=int(d.get("v", RECORD_VERSION)),
        )
        return record


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------


class BranchTree:
    """``parent/8hex`` branch ids, Interactive Training 2's ``BranchTree.fork`` shape.

    The suffix is a digest of ``(parent, seed)`` rather than a random hex, so a
    replayed history produces the same branch ids — a receipt that cannot be
    reproduced is not evidence.
    """

    def __init__(self, root: str = "main") -> None:
        self.root = root
        self._parent: dict[str, str] = {}

    def fork(self, parent: str, *, seed: str) -> str:
        suffix = hashlib.sha1(f"{parent}:{seed}".encode()).hexdigest()[:8]
        child = f"{parent}/{suffix}"
        n = 1
        while child in self._parent:
            suffix = hashlib.sha1(f"{parent}:{seed}:{n}".encode()).hexdigest()[:8]
            child = f"{parent}/{suffix}"
            n += 1
        self._parent[child] = parent
        return child

    def parent_of(self, branch: str) -> str | None:
        return self._parent.get(branch)

    def knows(self, branch: str) -> bool:
        return branch == self.root or branch in self._parent

    def ancestry(self, branch: str) -> list[str]:
        chain = [branch]
        while chain[0] in self._parent:
            chain.insert(0, self._parent[chain[0]])
        return chain

    def branches(self) -> tuple[str, ...]:
        return (self.root, *sorted(self._parent))

    def as_dict(self) -> dict[str, Any]:
        return {"root": self.root, "parents": dict(self._parent)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BranchTree:
        tree = cls(d.get("root", "main"))
        tree._parent = dict(d.get("parents", {}))
        return tree


# ---------------------------------------------------------------------------
# The log
# ---------------------------------------------------------------------------


class JsonlWriter:
    """Append-only JSONL with a declared size policy.

    Opened in ``a``: a resumed run extends its own history. Two properties beyond
    "open a file":

    * **Rollover, and what it costs.** ``max_bytes`` caps the *active* file; when a
      write would cross it the file is renamed ``<name>.1`` (older parts shifting
      up to ``backups``) and a fresh one is opened. Nothing is ever rewritten.

      **Retention is therefore bounded at ``max_bytes x (backups + 1)``, and past
      that the oldest audit is deleted.** That is a real trade against "the log is
      append-only forever" and against the receipts, which are only as good as the
      evidence still on disk. It is the operator's call and it is stated
      here rather than left as an inference: bounded disk and a rolling window, or
      unbounded history. ``archive_dir`` is the second option — the part that would
      be unlinked is *moved* there instead, so retention is unbounded and the
      operator owns the lifecycle (object store, tape, ``find -mtime``). With
      ``max_bytes=None`` — the default — none of this engages and a run writes one
      file, which is right for short runs and wrong for a month-long one: the file
      grows with every row the run appends and never shrinks.
    * **High-water seq.** The file knows how far it got. A resume that rewinds
      ``seq`` to a checkpoint older than the last row on disk would write two
      different decisions under one identifier; :class:`AuditLog` asks for this
      number so it can refuse to.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int | None = None,
        backups: int = 8,
        archive_dir: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if max_bytes is not None and max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1 or None, got {max_bytes}")
        self.max_bytes = max_bytes
        self.backups = int(backups)
        self.archive_dir = None if archive_dir is None else Path(archive_dir)
        self.evicted = 0
        self.archived = 0
        self.high_water_seq, self._previous_hash = self._scan_state()
        self._fh = self.path.open("a", encoding="utf-8")
        self._size = self.path.stat().st_size
        self._needs_separator = self._size > 0 and not self._ends_with_newline()

    def _parts(self) -> list[Path]:
        parts = [self.path]
        parts += [
            self.path.with_name(f"{self.path.name}.{i}") for i in range(1, self.backups + 1)
        ]
        return [p for p in parts if p.exists()]

    @property
    def retention(self) -> str:
        """``"unbounded"`` when nothing is ever deleted, else the bounded window."""
        if self.max_bytes is None or self.archive_dir is not None:
            return "unbounded"
        return f"bounded at {self.max_bytes * (self.backups + 1)} bytes"

    def _scan_state(self) -> tuple[int, str]:
        """Largest seq and the tail link, across retained parts in file order."""
        high = -1
        tail: Mapping[str, Any] | None = None
        try:
            result = read_audit_log(self.path)
        except OSError:  # pragma: no cover - unreadable retained part
            result = AuditReadResult((), (), verify_audit_chain(()))
        for row in result.rows:
            try:
                high = max(high, int(row.get("seq", -1)))
            except (TypeError, ValueError):
                pass
            tail = row
        chain = tail.get(AUDIT_CHAIN_KEY) if tail is not None else None
        previous = (
            str(chain["sha256"])
            if isinstance(chain, Mapping) and isinstance(chain.get("sha256"), str)
            else AUDIT_CHAIN_GENESIS
        )
        return high, previous

    def _ends_with_newline(self) -> bool:
        """Read one byte, not a month-long audit, to classify the active tail."""
        with self.path.open("rb") as fh:
            fh.seek(-1, 2)
            return fh.read(1) == b"\n"

    def _rollover(self) -> None:
        self._fh.close()
        oldest = self.path.with_name(f"{self.path.name}.{self.backups}")
        if oldest.exists():
            if self.archive_dir is not None:
                # Moved, never deleted: retention is unbounded and its lifecycle is
                # the operator's, which is the only honest way to keep "append-only
                # forever" true while bounding the run directory.
                self.archive_dir.mkdir(parents=True, exist_ok=True)
                # A monotone counter, not a timestamp: several rollovers can land
                # inside one millisecond and `replace` would silently overwrite the
                # earlier archive — deleting history through the mechanism that
                # exists to preserve it.
                self.archived += 1
                oldest.replace(
                    self.archive_dir / f"{self.path.name}.{self.archived:06d}"
                )
            else:
                oldest.unlink()
                self.evicted += 1
        for i in range(self.backups - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{i}")
            if src.exists():
                src.replace(self.path.with_name(f"{self.path.name}.{i + 1}"))
        self.path.replace(self.path.with_name(f"{self.path.name}.1"))
        self._fh = self.path.open("a", encoding="utf-8")
        self._size = 0
        self._needs_separator = False

    def write(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Append one chained row and return the chain-bearing serialized shape."""
        chained = _chained_row(row, self._previous_hash)
        line = json.dumps(chained, default=str, sort_keys=True) + "\n"
        payload = len(line.encode("utf-8"))
        separator = 1 if self._needs_separator else 0
        if (
            self.max_bytes is not None
            and self._size
            and self._size + separator + payload > self.max_bytes
        ):
            self._rollover()
            separator = 0
        if separator:
            # Preserve the fragment as its own reported line. Appending directly
            # after it would corrupt both the fragment and this valid row.
            self._fh.write("\n")
            self._size += separator
            self._needs_separator = False
        self._fh.write(line)
        self._fh.flush()
        self._size += payload
        try:
            self.high_water_seq = max(self.high_water_seq, int(chained.get("seq", -1)))
        except (TypeError, ValueError):
            pass
        self._previous_hash = chained[AUDIT_CHAIN_KEY]["sha256"]
        return chained

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class AuditLog:
    """Monotone-seq, append-only decision log over a branch tree."""

    def __init__(
        self,
        run_id: str,
        *,
        writer: JsonlWriter | None = None,
        seq: int = 0,
        tree: BranchTree | None = None,
        branch_id: str = "main",
        round: int = 0,
    ) -> None:
        self.run_id = run_id
        self.writer = writer
        self.tree = tree or BranchTree(root=branch_id)
        self.branch_id = branch_id
        self.round = round
        # Start past whatever the file already holds. ``build()`` writes its
        # ``preflight`` note *before* ``CheckpointStore.load`` restores the audit
        # position, so without this a resumed process would emit a second seq-0
        # note on `main` — one duplicate row, but "monotone seq, forever, across a
        # resume" is an invariant or it is not.
        high = writer.high_water_seq if writer is not None else -1
        self._seq = max(seq, high + 1)
        self._records: list[DecisionRecord] = []
        self._rows: list[dict[str, Any]] = []
        self._by_seq: dict[int, DecisionRecord] = {}

    @property
    def seq(self) -> int:
        return self._seq

    # -- writing ------------------------------------------------------------

    def append(self, record: DecisionRecord) -> DecisionRecord:
        record.seq = self._seq
        record.round = self.round
        self._seq += 1
        self._records.append(record)
        self._by_seq[record.seq] = record
        row = record.as_dict()
        if self.writer is not None:
            row = self.writer.write(row)
        self._rows.append(row)
        return record

    def patch_outcome(
        self,
        ref_seq: int,
        *,
        applied_at_step: int | None,
        confirmed: str,
        after_events: Sequence[str],
        verb_index: int | None = None,
        ok: bool = True,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Outcomes arrive after the after-event lands. The log stays append-only:
        this is a new row referencing ``ref_seq``, not an edit."""
        if ref_seq not in self._by_seq:
            raise KeyError(f"no decision record with seq={ref_seq} to patch")
        live = self._by_seq[ref_seq]
        verb_payload: dict[str, Any] = {}
        if verb_index is not None:
            if isinstance(verb_index, bool) or not isinstance(verb_index, int):
                raise TypeError("verb_index must be an integer")
            if verb_index < 0 or verb_index >= len(live.verbs):
                raise IndexError(
                    f"decision seq={ref_seq} has {len(live.verbs)} verb(s); "
                    f"verb_index {verb_index} is out of range"
                )
            verb_payload = {
                "verb_index": verb_index,
                "verb": live.verbs[verb_index].as_dict(),
            }
        row = {
            "type": "outcome",
            "seq": self._seq,
            "ref_seq": ref_seq,
            "run_id": self.run_id,
            "branch_id": self.branch_id,
            "ts": time.time(),
            "applied_at_step": applied_at_step,
            "confirmed": confirmed,
            "after_events": list(after_events),
            "ok": ok,
            "error": error,
            **verb_payload,
        }
        self._seq += 1
        if self.writer is not None:
            row = self.writer.write(row)
        self._rows.append(row)
        # The in-memory view of the record carries the resolved outcome for
        # convenience; the persisted first row is never rewritten.
        resolved = {
            "applied_at_step": applied_at_step,
            "confirmed": confirmed,
            "after_events": list(after_events),
            "ok": ok,
            "error": error,
        }
        if verb_index is None:
            live.outcome = resolved
        else:
            live.verb_outcomes.append({**verb_payload, **resolved})
        return row

    def note(self, kind: str, payload: Mapping[str, Any], *, step: int) -> dict[str, Any]:
        row = {
            "type": "note",
            "kind": kind,
            "seq": self._seq,
            "run_id": self.run_id,
            "branch_id": self.branch_id,
            "step": step,
            "ts": time.time(),
            **dict(payload),
        }
        self._seq += 1
        if self.writer is not None:
            row = self.writer.write(row)
        self._rows.append(row)
        return row

    # -- branching ----------------------------------------------------------

    def fork(self, reason: str, *, step: int) -> str:
        child = self.tree.fork(self.branch_id, seed=f"{reason}:{step}:{self._seq}")
        self.note(
            "branch.fork",
            {"from": self.branch_id, "to": child, "reason": reason},
            step=step,
        )
        self.branch_id = child
        return child

    def set_branch(self, branch_id: str) -> None:
        if not self.tree.knows(branch_id):
            raise KeyError(f"branch {branch_id!r} is not in this run's tree")
        self.branch_id = branch_id

    # -- reading ------------------------------------------------------------

    def records(self) -> list[DecisionRecord]:
        return list(self._records)

    def rows(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "seq": self._seq,
            "branch_id": self.branch_id,
            "round": self.round,
            "tree": self.tree.as_dict(),
        }

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        """Restore the log's position, never below what is already on disk.

        Without this guard "monotone seq, forever" would hold across rollbacks and
        fail across a resume: if process 1 writes through seq 65 and checkpoints at
        43, process 2 resuming at 43 would write 23 duplicated seq values into the
        same append-only file, and ``tree_violations`` would not see it, because it
        is handed the fresh process's empty in-memory list. A resume that lands behind
        the file's high-water mark forks a branch and continues past it, which is the
        same answer a rollback gets: history is a tree, never a rewrite.
        """
        checkpointed = int(d["seq"])
        self.branch_id = d["branch_id"]
        self.round = int(d.get("round", 0))
        self.tree = BranchTree.from_dict(d["tree"])
        high = self.writer.high_water_seq if self.writer is not None else -1
        self._seq = max(checkpointed, self._seq)
        if high >= self._seq:
            self._seq = high + 1
            child = self.tree.fork(self.branch_id, seed=f"resume:{checkpointed}:{high}")
            previous, self.branch_id = self.branch_id, child
            self.note(
                "resume.fork",
                {
                    "from": previous,
                    "to": child,
                    "checkpoint_seq": checkpointed,
                    "high_water_seq": high,
                    "reason": (
                        "the audit file already contains rows past this checkpoint; "
                        "resuming on the same branch would write two decisions under "
                        "one seq"
                    ),
                },
                step=0,
            )


def tree_violations(
    records: Iterable[DecisionRecord], tree: BranchTree
) -> list[str]:
    """Conformance predicate for the audit tree."""
    problems: list[str] = []
    last = -1
    for r in records:
        if r.seq <= last:
            problems.append(f"seq {r.seq} did not advance past {last}")
        last = r.seq
        if not tree.knows(r.branch_id):
            problems.append(f"record seq={r.seq} sits on unknown branch {r.branch_id!r}")
    return problems
