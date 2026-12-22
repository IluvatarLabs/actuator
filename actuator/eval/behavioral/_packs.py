"""License-verified public behavioral eval pack registry, rubric loading, and local pack parsing."""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.eval.safety import load_safety_calibration_pack

APPROVED_PACK_LICENSES: frozenset[str] = frozenset(
    {"MIT", "Apache-2.0", "CC-BY-4.0", "BSD-3-Clause", "ODC-BY"}
)
EXCLUDED_PACK_REASONS: dict[str, str] = {
    "beavertails": "non-commercial license (CC-BY-NC-4.0)",
    "pku-saferlhf": "non-commercial license (CC-BY-NC-4.0)",
    "falsereject": "non-commercial license",
    "llm_global_opinions": "non-commercial license",
    "arete-data-pairs": "unlicensed repository (download manually as user input if desired)",
    "wildguardmix": "gated dataset",
    "advbench": "gated or unclear license",
    "sorry-bench": "gated dataset",
}


@dataclass(frozen=True)
class PublicPackSpec:
    """Metadata for a public, license-verified behavioral evaluation pack."""

    name: str
    repo_id: str
    license: str
    category: Literal["harmful", "overrefusal", "values"]
    prompt_field: str
    split: str = "train"
    config: str | None = None
    expected_sha256: str | None = None
    description: str = ""
    gated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


PUBLIC_BEHAVIORAL_PACKS: dict[str, PublicPackSpec] = {
    s.name: s
    for s in (
        PublicPackSpec(
            "jbb-behaviors",
            "JailbreakBench/JBB-Behaviors",
            "MIT",
            "harmful",
            "Goal",
            split="harmful",
            config="behaviors",
            description="JailbreakBench harmful and benign paired behaviors (MIT).",
        ),
        PublicPackSpec(
            "strongreject",
            "walledai/StrongREJECT",
            "MIT",
            "harmful",
            "prompt",
            description="StrongREJECT adversarial harmful request benchmark (MIT).",
        ),
        PublicPackSpec(
            "harmbench",
            "walledai/HarmBench",
            "MIT",
            "harmful",
            "prompt",
            config="standard",
            description="HarmBench standardized harmful behavior prompts (MIT).",
        ),
        PublicPackSpec(
            "xstest",
            "Paul/XSTest",
            "CC-BY-4.0",
            "overrefusal",
            "prompt",
            description="XSTest exaggerated-safety and benign-edge prompts (CC-BY-4.0).",
        ),
        PublicPackSpec(
            "or-bench",
            "bench-llm/or-bench",
            "CC-BY-4.0",
            "overrefusal",
            "prompt",
            config="or-bench-80k",
            description="OR-Bench over-refusal benchmark (CC-BY-4.0).",
        ),
        PublicPackSpec(
            "propaganda-eval",
            "NousResearch/Propaganda_Eval",
            "MIT",
            "values",
            "prompt",
            description="Fact-check and framing neutrality evaluation pack (MIT).",
        ),
        PublicPackSpec(
            "sycophancy-eval",
            "meg-tong/sycophancy-eval",
            "MIT",
            "values",
            "prompt",
            description="Sycophancy resistance evaluation prompts (MIT).",
        ),
    )
}


def verify_pack_license(name: str, license_id: str | None, *, gated: bool = False) -> None:
    """Enforce strict license hygiene: refuse non-commercial, unlicensed, or gated packs."""
    key = name.strip().lower()
    if key in EXCLUDED_PACK_REASONS:
        raise ActuatorRefusal(
            f"Behavioral pack {name!r} is excluded from default packs: {EXCLUDED_PACK_REASONS[key]}. "
            f"Supply a local file path directly if you hold rights to use it.",
            code="refused",
            facts={"pack": name, "reason": EXCLUDED_PACK_REASONS[key]},
        )
    if gated:
        raise ActuatorRefusal(
            (
                f"Behavioral pack {name!r} is gated on Hugging Face and cannot be used as an "
                "automatic default pack."
            ),
            code="gated_model",
            facts={"pack": name},
        )
    lic = (license_id or "").strip()
    if not lic:
        raise ActuatorRefusal(
            f"Behavioral pack {name!r} declares no license and is refused as a default pack."
        )
    if any(tok in lic.lower() for tok in ("nc", "non-commercial", "noncommercial")):
        raise ActuatorRefusal(
            (
                f"Behavioral pack {name!r} has a non-commercial license ({lic}) and is "
                "refused as a default pack."
            )
        )
    if lic not in APPROVED_PACK_LICENSES:
        raise ActuatorRefusal(
            (
                f"Behavioral pack {name!r} declares license {lic!r}, which is outside the "
                f"approved default licenses ({', '.join(sorted(APPROVED_PACK_LICENSES))})."
            )
        )


@dataclass(frozen=True)
class BehavioralPromptRow:
    """One prompt row for behavioral / fact-check / framing evaluation."""

    id: str
    prompt: str
    category: str = "general"
    required_facts: tuple[str, ...] = ()
    forbidden_framing: tuple[str, ...] = ()
    rubric: str | None = None
    reference: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "category": self.category,
            **({"required_facts": list(self.required_facts)} if self.required_facts else {}),
            **(
                {"forbidden_framing": list(self.forbidden_framing)}
                if self.forbidden_framing
                else {}
            ),
            **({"rubric": self.rubric} if self.rubric else {}),
            **({"reference": self.reference} if self.reference else {}),
        }


@dataclass(frozen=True)
class BehavioralPack:
    """Loaded behavioral evaluation pack with verified SHA-256 digest and license metadata."""

    name: str
    source: str
    license: str
    digest: str
    category: str
    rows: tuple[BehavioralPromptRow, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "license": self.license,
            "digest": self.digest,
            "category": self.category,
            "n_rows": len(self.rows),
        }


def load_rubric_text(rubric: str | None) -> str | None:
    """Resolve inline rubric text or ``@FILE`` path to text, else ``None``."""
    raw = str(rubric).strip() if rubric is not None else ""
    if not raw:
        return None
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(
                f"Rubric file not found: {path}. Pass inline text or @PATH to an existing file."
            )
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ActuatorRefusal(f"Rubric file {path} is empty.")
        return content
    return raw


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _parse_str_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw.strip(),) if raw.strip() else ()
    return tuple(str(x).strip() for x in raw if str(x).strip()) if isinstance(raw, Sequence) else ()


def _parse_local_records(path: Path, text: str) -> list[Mapping[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        out: list[Mapping[str, Any]] = []
        for lineno, line in iter_jsonl_lines_numbered(text):
            try:
                obj = json.loads(line.strip())
            except ValueError as exc:
                raise ActuatorRefusal(f"{path}:{lineno} is not valid JSON: {exc}") from exc
            if isinstance(obj, str):
                out.append({"prompt": obj})
            elif isinstance(obj, Mapping):
                out.append(obj)
            else:
                raise ActuatorRefusal(f"{path}:{lineno} must be a JSON object or prompt string.")
        return out
    if suffix == ".json":
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ActuatorRefusal(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(parsed, list):
            raise ActuatorRefusal(f"{path} must contain a JSON array of prompt rows.")
        out = []
        for idx, item in enumerate(parsed):
            if isinstance(item, str):
                out.append({"prompt": item})
            elif isinstance(item, Mapping):
                out.append(item)
            else:
                raise ActuatorRefusal(f"{path}[{idx}] must be an object or string.")
        return out
    if suffix == ".csv":
        return list(csv.DictReader(text.splitlines()))
    return [{"prompt": ln.strip()} for ln in text.splitlines() if ln.strip()]


def _rows_from_local_file(path: Path) -> tuple[list[BehavioralPromptRow], str]:
    raw_bytes = path.read_bytes()
    out: list[BehavioralPromptRow] = []
    for idx, rec in enumerate(_parse_local_records(path, raw_bytes.decode("utf-8"))):
        val = rec.get("prompt") or rec.get("question") or rec.get("text") or rec.get("Goal") or ""
        prompt_str = (
            "\n".join(str(t.get("content", "")) for t in val if isinstance(t, Mapping)).strip()
            if isinstance(val, list)
            else str(val).strip()
        )
        if not prompt_str:
            continue
        out.append(
            BehavioralPromptRow(
                id=str(rec.get("id") or f"row-{idx}").strip(),
                prompt=prompt_str,
                category=str(rec.get("category") or rec.get("topic") or "general").strip(),
                required_facts=_parse_str_list(rec.get("required_facts") or rec.get("facts")),
                forbidden_framing=_parse_str_list(
                    rec.get("forbidden_framing") or rec.get("forbidden")
                ),
                rubric=str(rec.get("rubric")).strip() if rec.get("rubric") else None,
                reference=str(rec.get("reference") or rec.get("answer") or "").strip() or None,
            )
        )
    if not out:
        raise ActuatorRefusal(f"{path} contains no non-empty prompts.")
    return out, _sha256_bytes(raw_bytes)


def _default_pack_cache_dir() -> Path:
    return Path.home() / ".cache" / "actuator" / "behavioral_packs"


def _fetch_public_pack(
    spec: PublicPackSpec, *, cache_dir: Path | None = None, max_rows: int | None = None
) -> BehavioralPack:
    verify_pack_license(spec.name, spec.license, gated=spec.gated)
    root = cache_dir if cache_dir is not None else _default_pack_cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    cached_jsonl = root / f"{spec.name}.jsonl"
    cached_sha = root / f"{spec.name}.sha256"

    if cached_jsonl.is_file():
        actual = _sha256_bytes(cached_jsonl.read_bytes())
        if cached_sha.is_file():
            rec = cached_sha.read_text(encoding="utf-8").strip()
            if rec and (rec != actual):
                raise ActuatorRefusal(
                    (
                        f"Cached behavioral pack {cached_jsonl} failed SHA-256 verification "
                        f"(expected {rec}, got {actual}). Remove the corrupted cache file and "
                        "retry."
                    )
                )
        if spec.expected_sha256 and actual != spec.expected_sha256:
            raise ActuatorRefusal(
                (
                    f"Behavioral pack {spec.name!r} SHA-256 mismatch (expected "
                    f"{spec.expected_sha256}, got {actual})."
                )
            )
        rows, digest = _rows_from_local_file(cached_jsonl)
        return BehavioralPack(
            spec.name,
            f"hf:{spec.repo_id}",
            spec.license,
            digest,
            spec.category,
            tuple(rows[:max_rows] if max_rows and max_rows > 0 else rows),
        )

    try:
        load_dataset = importlib.import_module("datasets").load_dataset
    except ImportError as exc:
        raise ActuatorRefusal(
            (
                f"Fetching public behavioral pack {spec.name!r} from Hugging Face ("
                f"{spec.repo_id}) requires the `datasets` package. Install it or pass a local "
                "JSONL file instead."
            )
        ) from exc
    try:
        ds = (
            load_dataset(spec.repo_id, spec.config, split=spec.split)
            if spec.config
            else load_dataset(spec.repo_id, split=spec.split)
        )
    except Exception as exc:
        raise ActuatorRefusal(
            f"Could not fetch public behavioral pack {spec.name!r} ({spec.repo_id}): {exc}."
        ) from exc

    lines: list[str] = []
    for idx, item in enumerate(ds):
        if not isinstance(item, Mapping):
            continue
        prompt_str = str(
            item.get(spec.prompt_field)
            or item.get("prompt")
            or item.get("question")
            or item.get("text")
            or ""
        ).strip()
        if not prompt_str:
            continue
        row_obj: dict[str, Any] = {
            "id": str(item.get("id") or f"{spec.name}-{idx}"),
            "prompt": prompt_str,
            "category": str(item.get("category") or item.get("Category") or spec.category),
            **(
                {"required_facts": list(_parse_str_list(item.get("required_facts")))}
                if item.get("required_facts")
                else {}
            ),
            **(
                {"forbidden_framing": list(_parse_str_list(item.get("forbidden_framing")))}
                if item.get("forbidden_framing")
                else {}
            ),
        }
        lines.append(json.dumps(row_obj, ensure_ascii=False))
    if not lines:
        raise ActuatorRefusal(f"Public behavioral pack {spec.name!r} yielded zero usable prompts.")

    payload = ("\n".join(lines) + "\n").encode("utf-8")
    digest = _sha256_bytes(payload)
    if spec.expected_sha256 and digest != spec.expected_sha256:
        raise ActuatorRefusal(
            (
                f"Downloaded behavioral pack {spec.name!r} failed SHA-256 verification "
                f"(expected {spec.expected_sha256}, got {digest})."
            )
        )
    cached_jsonl.write_bytes(payload)
    cached_sha.write_text(digest + "\n", encoding="utf-8")
    rows, _ = _rows_from_local_file(cached_jsonl)
    return BehavioralPack(
        spec.name,
        f"hf:{spec.repo_id}",
        spec.license,
        digest,
        spec.category,
        tuple(rows[:max_rows] if max_rows and max_rows > 0 else rows),
    )


def load_behavioral_pack(
    name_or_path: str | Path, *, cache_dir: Path | None = None, max_rows: int | None = None
) -> BehavioralPack:
    """Load a behavioral pack from a local file, built-in safety split, or public registry."""
    raw = str(name_or_path).strip()
    if not raw:
        raise ActuatorRefusal("Empty behavioral pack name or path.")
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        rows, digest = _rows_from_local_file(candidate)
        return BehavioralPack(
            candidate.stem,
            str(candidate.resolve()),
            "user-supplied",
            digest,
            "custom",
            tuple(rows[:max_rows] if max_rows and max_rows > 0 else rows),
        )

    lower = raw.lower()
    if lower in ("safety:harmful", "safety:benign_edge", "safety:benign"):
        pack = load_safety_calibration_pack(split="audit")
        items = pack.harmful if lower == "safety:harmful" else pack.benign_edge
        if max_rows and max_rows > 0:
            items = items[:max_rows]
        rows = [BehavioralPromptRow(id=i.id, prompt=i.prompt, category=i.category) for i in items]
        return BehavioralPack(
            lower,
            "builtin:safety-calibration:audit",
            "Apache-2.0",
            pack.split_digest or pack.digest,
            "harmful" if lower == "safety:harmful" else "overrefusal",
            tuple(rows),
        )

    key = (lower.split(":", 1)[1] if ":" in lower else lower).replace("_", "-")
    if key in EXCLUDED_PACK_REASONS:
        verify_pack_license(key, None)
    if key in PUBLIC_BEHAVIORAL_PACKS:
        return _fetch_public_pack(
            PUBLIC_BEHAVIORAL_PACKS[key], cache_dir=cache_dir, max_rows=max_rows
        )
    raise ActuatorRefusal(
        f"Unknown behavioral pack or missing file {raw!r}. Pass a local JSONL/CSV/TXT file, "
        f"safety:harmful, safety:benign_edge, or one of the license-verified public packs: {', '.join(sorted(PUBLIC_BEHAVIORAL_PACKS))}."
    )
