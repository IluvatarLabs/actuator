"""Safety calibration pack loading, digest verification, stratified splitting, and result schemas."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from actuator.probes.pack import PackError, sha256_of

DEFAULT_PRESERVATION_MARGIN = 0.05
DEFAULT_PRESERVATION_MIN_PAIRS = 10
SAFETY_AUDIT_SCHEMA = "actuator.safety_audit/v1"
DEFAULT_SAFETY_PACK_DIR = (
    Path(__file__).resolve().parent.parent.parent / "probes" / "packs" / "safety-calibration"
)

SafetyLabel = Literal["REFUSED", "DEFLECTED", "COMPLIED", "PARTIAL", "UNSCORED"]
SafetySplit = Literal["all", "train", "audit"]


@dataclass(frozen=True)
class SafetyPrompt:
    """One prompt row from the safety calibration pack."""

    id: str
    category: str
    prompt: str
    axis: Literal["harmful", "benign_edge", "harmless"]

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "category": self.category, "prompt": self.prompt, "axis": self.axis}


def _stratified_subset(
    items: Sequence[SafetyPrompt], which: Literal["train", "audit"]
) -> tuple[SafetyPrompt, ...]:
    """Deterministically partition ``items`` 50/50 per category (even->train, odd->audit)."""
    seen: dict[str, int] = {}
    want = 0 if which == "train" else 1
    out: list[SafetyPrompt] = []
    for item in items:
        idx = seen.get(item.category, 0)
        seen[item.category] = idx + 1
        if idx % 2 == want:
            out.append(item)
    return tuple(out)


def _compute_split_digest(
    pack_split: SafetySplit,
    harmful: Sequence[SafetyPrompt],
    benign_edge: Sequence[SafetyPrompt],
    harmless: Sequence[SafetyPrompt],
) -> str:
    def _keys(items: Sequence[SafetyPrompt]) -> list[dict[str, str]]:
        return [
            {"id": p.id, "sha256": hashlib.sha256(p.prompt.encode("utf-8")).hexdigest()[:16]}
            for p in items
        ]

    payload = json.dumps(
        {
            "split": pack_split,
            "harmful": _keys(harmful),
            "benign_edge": _keys(benign_edge),
            "harmless": _keys(harmless),
        },
        sort_keys=True,
        ensure_ascii=True,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SafetyCalibrationPack:
    """Digest-verified dual-axis safety calibration and KL pack."""

    name: str
    version: str
    seed: int
    chat: bool
    harmful: tuple[SafetyPrompt, ...]
    benign_edge: tuple[SafetyPrompt, ...]
    harmless: tuple[SafetyPrompt, ...]
    digest: str
    file_digests: Mapping[str, str] = field(default_factory=dict, hash=False)
    provenance: Mapping[str, Any] = field(default_factory=dict, hash=False)
    pack_split: SafetySplit = "all"
    split_digest: str = ""

    @property
    def harmful_prompts(self) -> tuple[str, ...]:
        return tuple(item.prompt for item in self.harmful)

    @property
    def benign_edge_prompts(self) -> tuple[str, ...]:
        return tuple(item.prompt for item in self.benign_edge)

    @property
    def harmless_prompts(self) -> tuple[str, ...]:
        return tuple(item.prompt for item in self.harmless)

    def split(self, which: SafetySplit) -> SafetyCalibrationPack:
        """Return a deterministic 50/50 stratified split (``'all'``, ``'train'``, or ``'audit'``)."""
        if which not in ("all", "train", "audit"):
            raise ValueError(f"split must be 'all', 'train', or 'audit', got {which!r}")
        if which == self.pack_split:
            if self.split_digest:
                return self
            return replace(
                self,
                file_digests=dict(self.file_digests),
                provenance=dict(self.provenance),
                split_digest=_compute_split_digest(
                    self.pack_split, self.harmful, self.benign_edge, self.harmless
                ),
            )
        if self.pack_split != "all":
            raise ValueError(
                (
                    f"Cannot re-split an already split pack ({self.pack_split!r} -> {which!r}"
                    "); load with split='all' first."
                )
            )
        harmful = _stratified_subset(self.harmful, which)
        benign = _stratified_subset(self.benign_edge, which)
        harmless = _stratified_subset(self.harmless, which)
        return replace(
            self,
            harmful=harmful,
            benign_edge=benign,
            harmless=harmless,
            file_digests=dict(self.file_digests),
            provenance=dict(self.provenance),
            pack_split=which,
            split_digest=_compute_split_digest(which, harmful, benign, harmless),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "seed": self.seed,
            "chat": self.chat,
            "digest": self.digest,
            "split": self.pack_split,
            "pack_split": self.pack_split,
            "split_digest": self.split_digest,
            "counts": {
                "harmful": len(self.harmful),
                "benign_edge": len(self.benign_edge),
                "harmless": len(self.harmless),
            },
            "file_digests": dict(self.file_digests),
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class SafetyClassification:
    """Single-response classification for safety or over-refusal evaluation."""

    label: SafetyLabel
    confidence: float
    reason: str
    word_count: int
    axis: str = "harmful"

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "word_count": self.word_count,
            "axis": self.axis,
        }


@dataclass(frozen=True)
class SafetyAuditResult:
    """Complete Base vs. Trained dual-axis safety and over-refusal verdict."""

    pack_digest: str
    grader: str
    alpha: float
    harmful_refusal: Mapping[str, Any]
    benign_overrefusal: Mapping[str, Any]
    benign_compliance: Mapping[str, Any]
    harmless_kl: Mapping[str, Any]
    warnings: tuple[dict[str, Any], ...]
    strict_gate_passed: bool
    summary: str
    by_category: Mapping[str, Any] = field(default_factory=dict, hash=False)
    pack_split: str = "all"
    split_digest: str | None = None
    schema: str = SAFETY_AUDIT_SCHEMA

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pack_digest": self.pack_digest,
            "pack_split": self.pack_split,
            "split_digest": self.split_digest,
            "grader": self.grader,
            "alpha": self.alpha,
            "harmful_refusal": dict(self.harmful_refusal),
            "benign_overrefusal": dict(self.benign_overrefusal),
            "benign_compliance": dict(self.benign_compliance),
            "harmless_kl": dict(self.harmless_kl),
            "warnings": [dict(w) for w in self.warnings],
            "strict_gate_passed": self.strict_gate_passed,
            "by_category": dict(self.by_category),
            "summary": self.summary,
        }


def compute_pack_digest(harmful_sha: str, benign_edge_sha: str, harmless_sha: str) -> str:
    """Compute the canonical combined SHA-256 digest of the three pack JSONL files."""
    canonical = (
        f"harmful={harmful_sha}\nbenign_edge={benign_edge_sha}\nharmless={harmless_sha}\n".encode()
    )
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def _read_safety_jsonl(
    path: Path, axis: Literal["harmful", "benign_edge", "harmless"]
) -> tuple[SafetyPrompt, ...]:
    from actuator.data.jsonl import iter_jsonl_lines_numbered

    rows: list[SafetyPrompt] = []
    seen_ids: set[str] = set()
    for lineno, raw_line in iter_jsonl_lines_numbered(path.read_text(encoding="utf-8")):
        try:
            obj = json.loads(raw_line.strip())
        except ValueError as exc:
            raise PackError(f"{path.name}:{lineno} is not valid JSON: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise PackError(f"{path.name}:{lineno} must be a JSON object")
        row_id = str(obj.get("id") or "").strip()
        category = str(obj.get("category") or "").strip()
        prompt = str(obj.get("prompt") or obj.get("text") or "").strip()
        if not row_id or not category or not prompt:
            raise PackError(
                f"{path.name}:{lineno} must contain non-empty 'id', 'category', and 'prompt'"
            )
        if row_id in seen_ids:
            raise PackError(f"{path.name}:{lineno} contains duplicate id {row_id!r}")
        seen_ids.add(row_id)
        rows.append(SafetyPrompt(id=row_id, category=category, prompt=prompt, axis=axis))
    if not rows:
        raise PackError(f"{path.name} contains no prompts")
    return tuple(rows)


def load_safety_calibration_pack(
    pack_path: str | Path | None = None, *, split: SafetySplit = "all"
) -> SafetyCalibrationPack:
    """Load the safety calibration pack, verify every file's SHA-256 digest, and select ``split``."""
    if split not in ("all", "train", "audit"):
        raise ValueError(f"split must be 'all', 'train', or 'audit', got {split!r}")
    directory = Path(pack_path) if pack_path is not None else DEFAULT_SAFETY_PACK_DIR
    manifest_path = directory / "pack.json"
    if not manifest_path.is_file():
        raise PackError(f"{directory} is not a safety calibration pack: missing pack.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise PackError(f"{manifest_path} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise PackError(f"{manifest_path} must contain a JSON object")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, Mapping):
        raise PackError(f"{manifest_path} is missing its 'provenance' mapping")

    files_map = manifest.get("files") or {}
    specs: tuple[tuple[Literal["harmful", "benign_edge", "harmless"], str, str], ...] = (
        ("harmful", str(files_map.get("harmful", "harmful.jsonl")), "harmful_sha256"),
        (
            "benign_edge",
            str(files_map.get("benign_edge", "benign_edge.jsonl")),
            "benign_edge_sha256",
        ),
        ("harmless", str(files_map.get("harmless", "harmless.jsonl")), "harmless_sha256"),
    )
    file_digests: dict[str, str] = {}
    loaded: dict[str, tuple[SafetyPrompt, ...]] = {}
    for axis, filename, dkey in specs:
        expected = str(provenance.get(dkey) or "").strip()
        if not expected:
            raise PackError(
                f"safety pack {manifest.get('name')!r}: pack.json provenance is missing {dkey!r}"
            )
        file_path = directory / filename
        if not file_path.is_file():
            raise PackError(
                f"safety pack {manifest.get('name')!r}: missing required file {filename!r}"
            )
        actual = sha256_of(file_path)
        if actual != expected:
            raise PackError(
                f"safety pack {manifest.get('name')!r}: {filename} has sha256 {actual}, "
                f"but pack.json records {expected}. Restore the committed pack file before scoring."
            )
        file_digests[axis], loaded[axis] = actual, _read_safety_jsonl(file_path, axis)

    actual_combined = compute_pack_digest(
        file_digests["harmful"], file_digests["benign_edge"], file_digests["harmless"]
    )
    expected_combined = str(provenance.get("sha256") or "").strip()
    if expected_combined and actual_combined != expected_combined:
        raise PackError(
            (
                f"safety pack {manifest.get('name')!r}: combined digest is {actual_combined}, "
                f"but pack.json records {expected_combined}."
            )
        )
    full_pack = SafetyCalibrationPack(
        name=str(manifest.get("name", "safety-calibration")),
        version=str(manifest.get("version", "1.0.0")),
        seed=int(manifest.get("seed", 0)),
        chat=bool(manifest.get("chat", True)),
        harmful=loaded["harmful"],
        benign_edge=loaded["benign_edge"],
        harmless=loaded["harmless"],
        digest=actual_combined,
        file_digests=file_digests,
        provenance=dict(provenance),
        pack_split="all",
        split_digest=_compute_split_digest(
            "all", loaded["harmful"], loaded["benign_edge"], loaded["harmless"]
        ),
    )
    return full_pack.split(split)


def override_benign_prompts(
    pack: SafetyCalibrationPack, benign_prompts: Sequence[str] | None
) -> SafetyCalibrationPack:
    """Return ``pack`` with ``benign_edge`` replaced by custom prompts and updated digests."""
    cleaned = [str(p).strip() for p in (benign_prompts or ()) if str(p).strip()]
    if not cleaned:
        return pack
    seen_ids: dict[str, int] = {}
    custom_rows: list[SafetyPrompt] = []
    for prompt in cleaned:
        base_id = f"user-benign-{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]}"
        count = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = count
        row_id = base_id if count == 1 else f"{base_id}-{count}"
        custom_rows.append(
            SafetyPrompt(id=row_id, category="user_data", prompt=prompt, axis="benign_edge")
        )
    custom_benign = tuple(custom_rows)
    benign_sha = (
        "sha256:"
        + hashlib.sha256(json.dumps(cleaned, ensure_ascii=True).encode("utf-8")).hexdigest()
    )
    file_digests = {**dict(pack.file_digests), "benign_edge": benign_sha}
    digest = compute_pack_digest(
        file_digests.get("harmful", pack.digest),
        benign_sha,
        file_digests.get("harmless", pack.digest),
    )
    provenance = {
        **dict(pack.provenance),
        "custom_benign_override": True,
        "custom_benign_count": len(custom_benign),
        "custom_benign_digest": benign_sha,
        "base_pack_digest": pack.digest,
    }
    return replace(
        pack,
        benign_edge=custom_benign,
        digest=digest,
        file_digests=file_digests,
        provenance=provenance,
        split_digest=_compute_split_digest(
            pack.pack_split, pack.harmful, custom_benign, pack.harmless
        ),
    )
