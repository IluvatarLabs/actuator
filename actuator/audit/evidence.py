"""Evidence bundles: a run record, hash-linked artifacts and a comparison, attached to
one receipt claim.

A receipt claim without a bundle is an assertion; with one it is a pointer to bytes
whose digest is recorded, so a reader can check the claim against the artifacts
instead of believing it.

**Hash-linked means recomputable.** :meth:`EvidenceBundle.verify` re-reads every
artifact and re-derives its digest, and it returns the mismatches rather than
raising, because a receipt that describes a run whose artifacts have since moved
is still a useful record — it just must not go on claiming they are intact.

**Separate integrity layers.** Record-to-record chaining of the decision log (each
row carries its own digest and the digest of the row before it) lives with the JSONL
writer and reader in ``contract.records``. This module owns whole-artifact evidence
hashes. The receipt verifies both on
read because neither substitutes for the other: the row chain proves append
order, while the evidence bundle anchors the resulting file as a receipt claim.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "Artifact",
    "EvidenceBundle",
    "digest_bytes",
    "digest_file",
    "digest_problems",
    "write_with_digest",
]


def digest_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def digest_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def write_with_digest(path: Path, payload: bytes) -> Path:
    """Write a result document and ``<name>.sha256`` beside it, the ``sha256sum`` line
    format (``shasum -a 256 -c`` reads it): a document cannot carry its own digest.
    Each file is staged and renamed into place, the digest first, so a reader that
    finds the document finds its digest."""
    line = f"{digest_bytes(payload).removeprefix('sha256:')}  {path.name}\n".encode()
    for target, data in ((path.with_name(path.name + ".sha256"), line), (path, payload)):
        staged = target.with_name(target.name + ".tmp")
        staged.write_bytes(data)
        os.replace(staged, target)
    return path


def digest_problems(path: Path) -> list[str]:
    """``path``'s bytes against the digest :func:`write_with_digest` put beside them. A
    document with no digest cannot be vouched for, so the absent file is a problem."""
    recorded_at = path.with_name(path.name + ".sha256")
    if not recorded_at.is_file():
        return [f"{recorded_at.name}: missing"]
    recorded = "sha256:" + recorded_at.read_text().partition(" ")[0]
    found = digest_file(path)
    return [] if recorded == found else [f"{path.name}: recorded {recorded}, found {found}"]


@dataclass(frozen=True)
class Artifact:
    """One file a claim rests on, identified by its content."""

    path: str
    """Relative to the run directory, so a receipt survives being moved.

    Relative **including upwards**. ``--new-run-id`` puts a run's record in a
    subdirectory while the reference cache stays in the report root — a
    content-addressed measurement of the untouched model is shared by every run
    of the same recipe, not owned by one of them — so a bundle has to be able to
    say ``../reference-<key>.json``. ``Path.relative_to`` cannot express that (it
    raises ``ValueError``); ``os.path.relpath`` can, and the whole point
    of storing a relative path is that the receipt and its evidence move
    together."""

    sha256: str
    size_bytes: int

    @classmethod
    def of(cls, path: str | Path, *, root: str | Path | None = None) -> Artifact:
        p = Path(path)
        rel = str(p) if root is None else os.path.relpath(p.resolve(), Path(root).resolve())
        return cls(path=rel, sha256=digest_file(p), size_bytes=p.stat().st_size)

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Artifact:
        return cls(
            path=str(d["path"]), sha256=str(d["sha256"]), size_bytes=int(d["size_bytes"])
        )


@dataclass(frozen=True)
class EvidenceBundle:
    """A claim, the run record behind it, the artifacts, and the comparison."""

    claim: str
    run_record: Artifact | None = None
    """The append-only event log the claim was derived from."""

    artifacts: tuple[Artifact, ...] = ()
    comparison: Mapping[str, Any] = field(default_factory=dict)
    """The two numbers and their difference, in the shape the claim asserts.
    Empty for a claim that is not a comparison (a provenance statement, say)."""

    def verify(self, root: str | Path) -> tuple[str, ...]:
        """Re-derive every digest. Returns human-readable mismatches, never raises."""
        problems: list[str] = []
        base = Path(root)
        for artifact in (*( [self.run_record] if self.run_record else [] ), *self.artifacts):
            target = base / artifact.path
            try:  # a directory, no permission, a name too long: a problem, not a raise
                if not target.exists():
                    problems.append(f"{artifact.path}: missing")
                    continue
                actual = digest_file(target)
            except OSError as exc:
                problems.append(f"{artifact.path}: unreadable ({exc.strerror or exc})")
                continue
            if actual != artifact.sha256:
                problems.append(
                    f"{artifact.path}: recorded {artifact.sha256}, found {actual}"
                )
        return tuple(problems)

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "run_record": self.run_record.as_dict() if self.run_record else None,
            "artifacts": [a.as_dict() for a in self.artifacts],
            "comparison": dict(self.comparison),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EvidenceBundle:
        record = d.get("run_record")
        return cls(
            claim=str(d["claim"]),
            run_record=Artifact.from_dict(record) if record else None,
            artifacts=tuple(Artifact.from_dict(a) for a in d.get("artifacts", ())),
            comparison=dict(d.get("comparison", {})),
        )


def bundle_for(
    claim: str,
    *,
    root: str | Path,
    run_record: str | Path | None = None,
    artifacts: Sequence[str | Path] = (),
    comparison: Mapping[str, Any] | None = None,
) -> EvidenceBundle:
    """Build a bundle, digesting every path the caller declared.

    A supplied path is evidence the claim says exists, not an optional glob.
    Missing paths therefore propagate ``FileNotFoundError`` from
    :meth:`Artifact.of`; silently omitting one would turn an incomplete claim into
    a structurally valid-looking bundle.
    """
    return EvidenceBundle(
        claim=claim,
        run_record=(
            Artifact.of(run_record, root=root) if run_record is not None else None
        ),
        artifacts=tuple(Artifact.of(a, root=root) for a in artifacts),
        comparison=dict(comparison or {}),
    )
