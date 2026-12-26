"""Evidence bundles: run record, hash-linked artifacts, and comparisons (pure stdlib)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_bytes

_FIELD_RE = re.compile(r"\{([\w.@]+)(?::([^}]*))?\}")
_OPTIONAL_RE = re.compile(r"<((?:->|[^<>])*\{(?:->|[^<>])*)>")


def finite(value: Any) -> float | None:
    ok = not isinstance(value, bool) and isinstance(value, (int, float))
    return float(value) if ok and math.isfinite(value) else None


def whole(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def submap(data: Any, key: str) -> Mapping[str, Any]:
    val = data.get(key) if isinstance(data, Mapping) else None
    return val if isinstance(val, Mapping) else {}


def maps(rows: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in rows or () if isinstance(r, Mapping)]


def lookup(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, Mapping):
            data = data.get(part)
        elif isinstance(data, (list, tuple)) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        else:
            return None
    return data


def fill(template: str, data: Mapping[str, Any]) -> str:
    def put(m: re.Match[str]) -> str:
        val = lookup(data, m[1])
        if val is None or (m[2] and finite(val) is None):
            raise LookupError(m[1])
        return format(val, m[2] or "")

    out = []
    for i, part in enumerate(_OPTIONAL_RE.split(template)):
        try:
            out.append(_FIELD_RE.sub(put, part))
        except LookupError:
            if i % 2 == 0:
                return ""
    return "".join(out)


def rows(templates: Mapping[str, str], data: Mapping[str, Any]) -> dict[str, str]:
    pairs = ((label, fill(tpl, data)) for label, tpl in templates.items())
    return {label: text for label, text in pairs if text}


def digest_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def digest_file(path: str | Path) -> str:
    with Path(path).open("rb") as fh:
        return "sha256:" + hashlib.file_digest(fh, "sha256").hexdigest()


def write_with_digest(path: Path, payload: bytes) -> Path:
    line = f"{digest_bytes(payload).removeprefix('sha256:')}  {path.name}\n".encode()
    atomic_write_bytes(path.with_name(path.name + ".sha256"), line, mode=0o644)
    return atomic_write_bytes(path, payload, mode=0o644)


def json_bytes(document: Mapping[str, Any]) -> bytes:
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def read_schema_json(
    path: Path,
    schema: str,
    *,
    error_cls: type[Exception] = ActuatorRefusal,
    missing: str = "",
) -> dict[str, Any]:
    if not path.is_file():
        raise error_cls(missing or f"no document found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise error_cls(f"unreadable document: {path}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != schema:
        got = doc.get("schema") if isinstance(doc, dict) else type(doc).__name__
        raise error_cls(f"{path} declares schema {got!r}; this build reads {schema!r}.")
    return doc


def digest_problems(path: Path) -> list[str]:
    rec = path.with_name(path.name + ".sha256")
    if not rec.is_file():
        return [f"{rec.name}: missing"]
    want = "sha256:" + rec.read_text().partition(" ")[0]
    got = digest_file(path)
    return [] if want == got else [f"{path.name}: recorded {want}, found {got}"]


@dataclass(frozen=True)
class Artifact:
    path: str
    sha256: str
    size_bytes: int

    @classmethod
    def of(cls, path: str | Path, *, root: str | Path | None = None) -> Artifact:
        p = Path(path)
        rel = str(p) if root is None else os.path.relpath(p.resolve(), Path(root).resolve())
        return cls(rel, digest_file(p), p.stat().st_size)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Artifact:
        return cls(str(d["path"]), str(d["sha256"]), int(d["size_bytes"]))


@dataclass(frozen=True)
class EvidenceBundle:
    claim: str
    run_record: Artifact | None = None
    artifacts: tuple[Artifact, ...] = ()
    comparison: Mapping[str, Any] = field(default_factory=dict)

    def verify(self, root: str | Path) -> tuple[str, ...]:
        problems: list[str] = []
        base = Path(root)
        for art in filter(None, (self.run_record, *self.artifacts)):
            target = base / art.path
            try:
                if not target.exists():
                    problems.append(f"{art.path}: missing")
                else:
                    got = digest_file(target)
                    if got != art.sha256:
                        problems.append(f"{art.path}: recorded {art.sha256}, found {got}")
            except OSError as exc:
                problems.append(f"{art.path}: unreadable ({exc.strerror or exc})")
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
        rec = d.get("run_record")
        arts = tuple(map(Artifact.from_dict, d.get("artifacts", ())))
        run_rec = Artifact.from_dict(rec) if rec else None
        return cls(str(d["claim"]), run_rec, arts, dict(d.get("comparison", {})))


def bundle_for(
    claim: str,
    *,
    root: str | Path,
    artifacts: Sequence[str | Path] = (),
    comparison: Mapping[str, Any] | None = None,
) -> EvidenceBundle:
    arts = tuple(Artifact.of(a, root=root) for a in artifacts)
    return EvidenceBundle(claim, artifacts=arts, comparison=dict(comparison or {}))
