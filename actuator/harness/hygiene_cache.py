"""Content-addressed cache of verifier-hygiene control results.

One entry per (task content, resolved task image, Harbor version, control, isolation policy).
A key never rests on an image tag or a task name alone: a changed task file, an image whose
content changed under the same tag, a different Harbor release, a changed wrong-canary script,
or changed conditions the controls run under (the network policy and container hardening,
named by ``harbor_openenv.ISOLATION_POLICY``) each give a new key, so that control runs again.
Only controls whose verifier returned a numeric score are stored; errors (Docker not running,
timeouts, crashes) and scores a busy computer can cause (``ControlResult.transient``) always run
again. A recheck (``run_verifier_hygiene(use_cache=False)``) runs every control and overwrites
its entry.

Entries live under ``$XDG_CACHE_HOME/actuator/hygiene`` (``~/.cache/actuator/hygiene``).
Seed files shipped in ``actuator/harness/hygiene_seeds/`` hold the results of a full real
run over a preset recipe's pinned task set; they are read after the user's own cache, so a
first run of the preset does not pay for hygiene again. :func:`pack_seed` builds one from a
cache directory filled by such a run.

Pure stdlib.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "SCORE_TOLERANCE",
    "ControlResult",
    "cache_dir",
    "control_failed",
    "control_key",
    "lookup",
    "pack_seed",
    "store",
    "task_digest",
]

SCORE_TOLERANCE: float = 1e-6
OUTPUT_TAIL_CHARS = 1200

_ENTRY_SCHEMA = "actuator.hygiene-control/v2"
_SEED_SCHEMA = "actuator.hygiene-seed/v2"
_SEED_DIR = Path(__file__).with_name("hygiene_seeds")


@dataclass(frozen=True)
class ControlResult:
    """One control's outcome: a verifier score or an error, plus the verifier output tail.

    ``infra`` marks an error of this computer (Docker, its networks, an image pull, a container
    that could not start), not of the task: such a control says nothing about the task.
    ``transient`` marks a score a busy computer can cause (the reference script timed out or was
    killed): it counts for this run but is never cached.
    """

    score: float | None
    error: str | None = None
    output_tail: str = ""
    cached: bool = False
    infra: bool = False
    transient: bool = False


def control_failed(control: str, score: float) -> bool:
    """Whether ``score`` fails ``control``: reference and alt_valid must score 1.0, noop/wrong 0.0."""
    if control in ("reference", "alt_valid"):
        return score < 1.0 - SCORE_TOLERANCE
    return score > SCORE_TOLERANCE


def cache_dir() -> Path:
    """``$XDG_CACHE_HOME/actuator/hygiene``, else ``~/.cache/actuator/hygiene``."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "actuator" / "hygiene"


def task_digest(task_dir: Path) -> str:
    """SHA-256 over every file in the task directory (relative path and bytes).

    File modes are left out on purpose: the Hugging Face Hub keeps no executable bits (every
    file of a downloaded task set is ``0644``, linked or copied), while a git clone of the same
    commit keeps them, so a key with modes would differ between two copies of one task. Harbor
    makes a task's ``solve.sh`` and ``test.sh`` executable itself (``chmod +x``) before it runs
    them, so the mode does not change what a control does."""
    root = Path(task_dir)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def control_key(
    *,
    task_digest: str,
    image_id: str,
    harbor_version: str,
    control: str,
    control_impl: str = "",
    policy: str,
) -> str:
    """Cache key for one control on one task in one resolved image under one Harbor release,
    run under the isolation ``policy`` (``harbor_openenv.ISOLATION_POLICY``)."""
    payload = json.dumps(
        {
            "schema": _ENTRY_SCHEMA,
            "task": task_digest,
            "image": image_id,
            "harbor": harbor_version,
            "control": control,
            "impl": control_impl,
            "policy": policy,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _entry_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.json"


def _valid_score(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


@functools.lru_cache(maxsize=1)
def _seed_entries() -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    if not _SEED_DIR.is_dir():
        return entries
    for path in sorted(_SEED_DIR.glob("*.json.gz")):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                doc = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, Mapping) or doc.get("schema") != _SEED_SCHEMA:
            continue
        raw = doc.get("entries")
        if isinstance(raw, Mapping):
            entries.update({str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)})
    return entries


def lookup(key: str) -> ControlResult | None:
    """The stored result for ``key`` (the user's cache first, then shipped seeds), else None."""
    path = _entry_path(cache_dir(), key)
    record: Mapping[str, Any] | None = None
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, Mapping) and loaded.get("schema") == _ENTRY_SCHEMA:
            record = loaded
    if record is None:
        record = _seed_entries().get(key)
    if record is None:
        return None
    score = _valid_score(record.get("score"))
    if score is None:
        return None
    return ControlResult(
        score=score, output_tail=str(record.get("output_tail") or ""), cached=True
    )


def store(
    key: str,
    result: ControlResult,
    *,
    task_id: str,
    control: str,
    image_id: str,
    harbor_version: str,
) -> bool:
    """Persist a scored result under ``key``; errors and transient scores are never stored.
    Returns True if written."""
    score = _valid_score(result.score)
    if result.error is not None or result.transient or score is None:
        return False
    from actuator.adapters.trl.harbor_openenv import write_secure_json

    write_secure_json(
        _entry_path(cache_dir(), key),
        {
            "schema": _ENTRY_SCHEMA,
            "score": score,
            "output_tail": result.output_tail[-OUTPUT_TAIL_CHARS:],
            "task_id": task_id,
            "control": control,
            "image_id": image_id,
            "harbor_version": harbor_version,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    return True


def pack_seed(entries_dir: Path, out_path: Path, *, meta: Mapping[str, Any]) -> int:
    """Pack every entry under ``entries_dir`` into a gzip seed file; returns the entry count.

    Output tails are kept only where the control failed (the evidence a person reads in a
    quarantine reason), which keeps the shipped file small.
    """
    entries: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(entries_dir).glob("*/*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, Mapping) or record.get("schema") != _ENTRY_SCHEMA:
            continue
        score = _valid_score(record.get("score"))
        if score is None:
            continue
        control = str(record.get("control") or "")
        entry: dict[str, Any] = {
            "score": score,
            "task_id": str(record.get("task_id") or ""),
            "control": control,
        }
        if control_failed(control, score) and record.get("output_tail"):
            entry["output_tail"] = str(record["output_tail"])
        entries[path.stem] = entry
    doc = {"schema": _SEED_SCHEMA, "meta": dict(meta), "entries": entries}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(out, "wb", mtime=0) as handle:
        handle.write(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return len(entries)
