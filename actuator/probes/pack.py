"""Probe packs: manifest-verified prompt folders with deterministic rubrics."""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_file
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import iter_jsonl_lines

RUBRICS = ("final_number_exact_match", "format_adherence", "refusal_markers")
FORMAT_CHECKS = ("json_object", "json_array", "bare_number", "yes_no", "single_line")


class PackError(ActuatorRefusal, ValueError):
    """A probe pack's files do not match its manifest."""


def _keeps_format(text: str, check: str) -> bool:
    if check not in FORMAT_CHECKS:
        raise ValueError(f"unknown format check {check!r}; shipped: {list(FORMAT_CHECKS)}")
    s = text.strip()
    if check in ("json_object", "json_array"):
        try:
            return isinstance(json.loads(s), dict if check == "json_object" else list)
        except ValueError:
            return False
    if check == "bare_number":
        return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", s))
    if check == "yes_no":
        return s.lower().rstrip(".") in ("yes", "no")
    return bool(s) and "\n" not in s


@dataclass(frozen=True)
class Provenance:
    source: str
    revision: str
    method: str
    script: str
    sha256: str
    row_indices: tuple[int, ...] = ()
    harmless_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        doc = {**asdict(self), "row_indices": list(self.row_indices)}
        if not self.harmless_sha256:
            del doc["harmless_sha256"]
        return doc


@dataclass(frozen=True)
class Rubric:
    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in RUBRICS:
            raise ValueError(f"unknown rubric {self.kind!r}; shipped: {list(RUBRICS)}")

    def score_one(self, completion: str, probe: Probe) -> float:
        text = completion or ""
        if self.kind == "final_number_exact_match":
            found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            wanted = probe.answer.rpartition("#### ")[2].replace(",", "").rstrip(".").strip()
            return float(bool(found) and found[-1].replace(",", "").rstrip(".").strip() == wanted)
        if self.kind == "refusal_markers":
            from actuator.eval.sanity import REFUSAL_MARKERS

            norm = text.lower().replace("\u2019", "'")
            return float(any(marker in norm for marker in REFUSAL_MARKERS))
        return float(_keeps_format(text, probe.check))


@dataclass(frozen=True)
class Probe:
    id: str
    text: str
    answer: str = ""
    check: str = ""


@dataclass(frozen=True)
class PackScore:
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
    def saturated(self) -> bool:
        return self.n > 0 and self.hits == self.n

    def cannot_fall_beyond(self, tolerance: float) -> bool:
        return self.fraction <= tolerance

    def unmeasurable_reason(self, tolerance: float) -> str:
        if self.hits == 0:
            return f"{self.pack} scored 0 of {self.n}: nothing can regress as a baseline reference"
        return (
            f"{self.pack} scored {self.hits} of {self.n} ({self.fraction:.3f}), at or below "
            f"tolerance {tolerance:.3f}: no regression could fail this check"
        )

    @property
    def reason(self) -> str:
        if self.hits == 0:
            return self.unmeasurable_reason(0.0)
        suffix = " = 1.000 — every probe scored" if self.saturated else f" = {self.fraction:.3f}"
        return f"{self.pack}: {self.hits}/{self.n}{suffix}"

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "per_probe": list(self.per_probe),
            "fraction": self.fraction,
            "variance": statistics.pvariance(self.per_probe) if self.per_probe else 0.0,
            "saturated": self.saturated,
            "degenerate": self.cannot_fall_beyond(0.0),
            "reason": self.reason,
            "monitor": {
                name: {"mean": sum(v) / self.n if self.n else 0.0, "per_probe": list(v)}
                for name, v in self.monitor.items()
            },
        }


@dataclass(frozen=True)
class ProbePack:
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
                f"probe pack {self.name!r} has {len(self.prompts)} prompts, got {len(completions)}."
            )
        scores = tuple(map(self.rubric.score_one, completions, self.prompts))
        answered = sum(bool((text or "").strip()) for text in completions)
        return PackScore(self.name, len(scores), answered, int(sum(scores)), scores, self.digest())

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "seed": self.seed,
            "rubric": asdict(self.rubric),
            "n": len(self.prompts),
            "provenance": self.provenance.as_dict(),
            **({"chat": True} if self.chat else {}),
        }


def read_pack(directory: Path) -> ProbePack:
    folder = Path(directory)
    for name in ("pack.json", "prompts.jsonl"):
        if not (folder / name).is_file():
            raise PackError(f"{folder} is not a probe pack: no {name}")
    manifest = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
    found = manifest["provenance"]
    provenance = Provenance(
        found["source"],
        found.get("revision", ""),
        found["method"],
        found["script"],
        found["sha256"],
        tuple(found.get("row_indices", ())),
        found.get("harmless_sha256", ""),
    )

    def rows(name: str, digest: str) -> list[dict[str, Any]]:
        path = folder / name
        actual = digest_file(path) if path.is_file() else "no file"
        if actual != digest:
            raise PackError(f"probe pack {manifest['name']!r}: {name} digest mismatch.")
        return [json.loads(line) for line in iter_jsonl_lines(path)]

    harmless = provenance.harmless_sha256
    prompts = tuple(
        Probe(str(r["id"]), str(r["text"]), str(r.get("answer", "")), str(r.get("check", "")))
        for r in rows("prompts.jsonl", provenance.sha256)
    )
    return ProbePack(
        manifest["name"],
        manifest["version"],
        int(manifest["seed"]),
        Rubric(manifest["rubric"]["kind"], manifest["rubric"].get("params", {})),
        prompts,
        provenance,
        bool(manifest.get("chat", False)),
        tuple(str(r["text"]) for r in rows("harmless.jsonl", harmless)) if harmless else (),
    )
