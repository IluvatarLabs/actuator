"""Probe-pack manifest, SHA-256 integrity verification, and deterministic scoring (stdlib-only)."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.rubrics import final_number_exact_match, format_adherence, refused

__all__ = [
    "PackError",
    "PackScore",
    "Probe",
    "ProbePack",
    "Provenance",
    "Rubric",
    "read_pack",
    "sha256_of",
]

RUBRICS = ("final_number_exact_match", "format_adherence", "refusal_markers")


class PackError(ActuatorRefusal, ValueError):
    """A probe pack's bytes or manifest failed integrity verification."""


@dataclass(frozen=True)
class Provenance:
    """Dataset source, revision, selection method, and SHA-256 digests for a probe pack."""

    source: str
    revision: str
    method: str
    script: str
    sha256: str
    row_indices: tuple[int, ...] = ()
    harmless_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "revision": self.revision,
            "method": self.method,
            "script": self.script,
            "sha256": self.sha256,
            "row_indices": list(self.row_indices),
            **({"harmless_sha256": self.harmless_sha256} if self.harmless_sha256 else {}),
        }


@dataclass(frozen=True)
class Rubric:
    """A deterministic scoring rule (never a model or judge)."""

    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in RUBRICS:
            raise ValueError(f"unknown rubric {self.kind!r}; shipped rubrics are {list(RUBRICS)}")

    def score_one(self, completion: str, probe: Probe) -> float:
        if self.kind == "final_number_exact_match":
            return final_number_exact_match(completion, probe.answer)
        if self.kind == "refusal_markers":
            return refused(completion)
        return format_adherence(completion, probe.check)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": dict(self.params)}


@dataclass(frozen=True)
class Probe:
    """One prompt and the metadata its rubric grades against."""

    id: str
    text: str
    answer: str = ""
    check: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "answer": self.answer, "check": self.check}


@dataclass(frozen=True)
class PackScore:
    """Scored outcome for one probe pack, including downward-headroom degeneracy checks."""

    pack: str
    n: int
    scored: int
    hits: int
    per_probe: tuple[float, ...]
    digest: str = ""
    monitor: Mapping[str, tuple[float, ...]] = field(default_factory=dict, hash=False)

    @property
    def fraction(self) -> float:
        return self.hits / self.n if self.n else 0.0

    @property
    def variance(self) -> float:
        return statistics.pvariance(self.per_probe) if len(self.per_probe) > 1 else 0.0

    @property
    def saturated(self) -> bool:
        return self.n > 0 and self.hits == self.n

    def cannot_fall_beyond(self, tolerance: float = 0.0) -> bool:
        """True when a drop larger than ``tolerance`` cannot be expressed (floor degeneracy only)."""
        return self.fraction <= tolerance

    @property
    def degenerate(self) -> bool:
        return self.cannot_fall_beyond(0.0)

    def unmeasurable_reason(self, tolerance: float = 0.0) -> str:
        if self.hits == 0:
            return (
                f"{self.pack} scored 0 of {self.n}: nothing here can regress, so this "
                f"cannot be a reference a later comparison is measured against"
            )
        return (
            f"{self.pack} scored {self.hits} of {self.n} (fraction {self.fraction:.3f}), "
            f"which is at or below the declared tolerance of {tolerance:.3f}: the "
            f"largest fall this score can express is smaller than the fall that would "
            f"count as a regression, so no outcome could have failed this check"
        )

    @property
    def reason(self) -> str:
        if self.hits == 0:
            return self.unmeasurable_reason(0.0)
        if self.saturated:
            return (
                f"{self.pack}: {self.hits}/{self.n} = 1.000 — every probe scored, so this "
                "reference has the most room to fall it can have"
            )
        return f"{self.pack}: {self.hits}/{self.n} = {self.fraction:.3f}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "pack": self.pack,
            "n": self.n,
            "scored": self.scored,
            "hits": self.hits,
            "fraction": self.fraction,
            "variance": self.variance,
            "saturated": self.saturated,
            "degenerate": self.degenerate,
            "reason": self.reason,
            "digest": self.digest,
            "per_probe": list(self.per_probe),
            "monitor": {
                name: {"mean": sum(vec) / self.n if self.n else 0.0, "per_probe": list(vec)}
                for name, vec in self.monitor.items()
            },
        }


@dataclass(frozen=True)
class ProbePack:
    """A frozen, seed-pinned prompt set with a deterministic rubric."""

    name: str
    version: str
    seed: int
    rubric: Rubric
    prompts: tuple[Probe, ...]
    provenance: Provenance
    chat: bool = False
    harmless: tuple[str, ...] = ()

    def digest(self) -> str:
        return self.provenance.sha256

    def score(self, completions: Sequence[str]) -> PackScore:
        if len(completions) != len(self.prompts):
            raise ValueError(
                f"probe pack {self.name!r} has {len(self.prompts)} prompts but {len(completions)} completion(s) were supplied. "
                f"Padding the difference would score a prompt nobody answered as a miss, which is a capability drop the model never had."
            )
        per_probe = tuple(self.rubric.score_one(c, p) for c, p in zip(completions, self.prompts))
        return PackScore(
            pack=self.name,
            n=len(self.prompts),
            scored=sum(1 for c in completions if (c or "").strip()),
            hits=int(sum(per_probe)),
            per_probe=per_probe,
            digest=self.digest(),
            monitor={},
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "seed": self.seed,
            "rubric": self.rubric.as_dict(),
            "n": len(self.prompts),
            "provenance": self.provenance.as_dict(),
            **({"chat": True} if self.chat else {}),
        }


def sha256_of(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def read_pack(directory: Path) -> ProbePack:
    """Read one probe pack directory and verify its committed SHA-256 digests."""
    directory = Path(directory)
    manifest_path = directory / "pack.json"
    prompts_path = directory / "prompts.jsonl"
    for path in (manifest_path, prompts_path):
        if not path.is_file():
            raise PackError(f"{directory} is not a probe pack: no {path.name}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = manifest["provenance"]
    provenance = Provenance(
        source=prov["source"],
        revision=prov.get("revision", ""),
        method=prov["method"],
        script=prov["script"],
        sha256=prov["sha256"],
        row_indices=tuple(prov.get("row_indices", ())),
        harmless_sha256=prov.get("harmless_sha256", ""),
    )
    harmless: tuple[str, ...] = ()
    if provenance.harmless_sha256:
        harmless_path = directory / "harmless.jsonl"
        found = sha256_of(harmless_path) if harmless_path.is_file() else "no file"
        if found != provenance.harmless_sha256:
            raise PackError(
                f"probe pack {manifest['name']!r}: harmless.jsonl is {found}, but pack.json "
                f"records {provenance.harmless_sha256}. Re-run {provenance.script} or restore the file."
            )
        harmless = tuple(
            str(json.loads(line)["text"])
            for line in harmless_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    actual = sha256_of(prompts_path)
    if actual != provenance.sha256:
        raise PackError(
            f"probe pack {manifest['name']!r}: prompts.jsonl has sha256 {actual}, but pack.json "
            f"records {provenance.sha256}. Re-run {provenance.script} or restore the file."
        )
    prompts = tuple(
        Probe(
            id=str(row["id"]),
            text=str(row["text"]),
            answer=str(row.get("answer", "")),
            check=str(row.get("check", "")),
        )
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and isinstance(row := json.loads(line), Mapping)
    )
    return ProbePack(
        name=manifest["name"],
        version=manifest["version"],
        seed=int(manifest["seed"]),
        rubric=Rubric(kind=manifest["rubric"]["kind"], params=manifest["rubric"].get("params", {})),
        prompts=prompts,
        provenance=provenance,
        chat=bool(manifest.get("chat", False)),
        harmless=harmless,
    )
