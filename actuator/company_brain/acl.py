"""ACL scope validation, principal validation, weight-eligibility gates, and dataset filtering.

Pure Apache-2.0 stdlib module with zero third-party dependencies at import time. Enforces
fail-closed boundaries between volatile/restricted retrieval knowledge and cleared
weight-eligible workflows and procedures.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, atomic_write_text, iter_jsonl_lines_numbered
from actuator.net.redact import redact_mapping

COMPANY_BRAIN_SCHEMA = "actuator.company-brain/v1"
BRAIN_MODES: tuple[str, ...] = ("brightendata",)
CLASSIFICATIONS: tuple[str, ...] = ("volatile", "restricted", "workflow", "procedure")
DEFAULT_TARGET_ACL_SCOPE = "org:public"

__all__ = [
    "BRAIN_MODES",
    "CLASSIFICATIONS",
    "COMPANY_BRAIN_SCHEMA",
    "DEFAULT_TARGET_ACL_SCOPE",
    "Principal",
    "authenticate_principal",
    "check_weight_eligibility",
    "filter_dataset_by_acl",
    "is_scope_permitted",
    "validate_acl_scope",
    "validate_classification",
    "validate_mode",
]

_ACL_SCOPE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}:[a-zA-Z0-9._/-]{1,128}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalize_acl_scope_alias(scope: str) -> str:
    if not isinstance(scope, str):
        return scope
    cleaned = scope.strip()
    return {"org": "org:public", "public": "public:public"}.get(cleaned.lower(), cleaned)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _ensure_secure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _chmod_safe(path, 0o700)
    return path


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        res_root = root.resolve(strict=True)
        res_cand = candidate.resolve(strict=True)
    except OSError:
        return False
    return res_cand == res_root or res_root in res_cand.parents


def _scrub_mapping(value: Any, redaction_counts: dict[str, int]) -> Any:
    cleaned, counts = redact_mapping(
        value, redact_secrets=True, redact_pii=True, home_replacement="[REDACTED_HOME]"
    )
    for key, count in counts.items():
        if count > 0:
            redaction_counts[key] = redaction_counts.get(key, 0) + count
    return cleaned


@dataclass(frozen=True)
class Principal:
    """Validated caller identity with explicit ACL scope allowances."""

    principal_id: str
    allowed_scopes: tuple[str, ...]
    auth_token_sha256: str | None = None
    authenticated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "principal_id": self.principal_id,
            "allowed_scopes": list(self.allowed_scopes),
            "auth_token_sha256": self.auth_token_sha256,
            "authenticated": self.authenticated,
        }


def validate_mode(mode: str) -> str:
    """Validate a company-brain operating mode (``brightendata`` only)."""
    cleaned = mode.strip().lower() if isinstance(mode, str) else ""
    if cleaned not in BRAIN_MODES:
        msg = (
            (
                "Mode 'vtr' has been removed; use 'brightendata' for ACL-filtered retrieval "
                "and cleared consolidation."
            )
            if cleaned == "vtr"
            else f"Unsupported company brain mode {mode!r}; expected {', '.join(BRAIN_MODES)}."
        )
        raise ActuatorRefusal(
            msg, code="invalid_brain_mode", facts={"mode": mode, "allowed_modes": list(BRAIN_MODES)}
        )
    return cleaned


def validate_classification(classification: str) -> str:
    """Validate a document classification tag."""
    if not isinstance(classification, str) or classification.strip().lower() not in CLASSIFICATIONS:
        raise ActuatorRefusal(
            (
                f"Unsupported document classification {classification!r}; expected one of "
                f"{', '.join(CLASSIFICATIONS)}."
            ),
            code="invalid_classification",
            facts={
                "classification": classification,
                "allowed_classifications": list(CLASSIFICATIONS),
            },
        )
    return classification.strip().lower()


def validate_acl_scope(scope: str) -> str:
    """Validate a scoped ACL label such as ``org:public``, ``team:ml``, or ``tenant:acme``."""
    text = scope.strip() if isinstance(scope, str) else ""
    if (
        not isinstance(scope, str)
        or not text
        or "*" in text
        or ".." in text
        or _CONTROL_CHAR_RE.search(scope)
        or _CONTROL_CHAR_RE.search(text)
        or not _ACL_SCOPE_RE.fullmatch(text)
    ):
        raise ActuatorRefusal(
            (
                f"Invalid acl_scope {scope!r}; expected '<namespace>:<identifier>' without "
                "wildcards or '..' segments."
            ),
            code="invalid_acl_scope",
            facts={"scope": scope},
        )
    _, value = text.split(":", 1)
    if value.startswith("/") or value.endswith("/") or "//" in value:
        raise ActuatorRefusal(
            (
                f"Invalid acl_scope {scope!r}; identifier must not have leading, trailing, or "
                "'//' separators."
            ),
            code="invalid_acl_scope",
            facts={"scope": scope},
        )
    return text


def authenticate_principal(principal_id: str, allowed_scopes: Sequence[str]) -> Principal:
    """Validate a caller principal and its explicit ACL scope list (fail-closed)."""
    clean_pid = principal_id.strip() if isinstance(principal_id, str) else ""
    if not isinstance(principal_id, str) or not clean_pid or _CONTROL_CHAR_RE.search(principal_id):
        raise ActuatorRefusal(
            (
                "Principal validation failed: principal_id must be a non-empty string "
                "without control characters."
            ),
            code="principal_unauthenticated",
            facts={"reason": "invalid_principal_id"},
        )
    if (
        isinstance(allowed_scopes, (str, bytes))
        or not isinstance(allowed_scopes, Sequence)
        or not allowed_scopes
    ):
        raise ActuatorRefusal(
            (
                "Principal validation failed: allowed_scopes must be a non-empty sequence of "
                "ACL scopes."
            ),
            code="principal_unauthenticated",
            facts={"principal_id": clean_pid, "reason": "empty_allowed_scopes"},
        )
    validated: list[str] = []
    for raw_scope in allowed_scopes:
        try:
            validated.append(validate_acl_scope(raw_scope))
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"Principal validation failed for {clean_pid!r}: {exc}",
                code="principal_unauthenticated",
                facts={"principal_id": clean_pid, "invalid_scope": raw_scope},
            ) from None
    return Principal(
        principal_id=clean_pid, allowed_scopes=tuple(sorted(set(validated))), authenticated=True
    )


def is_scope_permitted(doc_scope: str, allowed_scopes: Sequence[str]) -> bool:
    """Return ``True`` only on an exact ACL scope match (never prefix, wildcard, or implicit public)."""
    if isinstance(allowed_scopes, (str, bytes)) or not isinstance(allowed_scopes, Sequence):
        return False
    try:
        clean_doc = validate_acl_scope(doc_scope)
    except ActuatorRefusal:
        return False
    return clean_doc in {s.strip() for s in allowed_scopes if isinstance(s, str) and s.strip()}


def check_weight_eligibility(
    *,
    classification: str,
    acl_scope: str,
    weight_eligible: bool,
    mode: str = "brightendata",
    target_acl_scope: str | None = None,
) -> tuple[bool, str]:
    """Enforce fail-closed weight/skill eligibility: cleared ``workflow``/``procedure`` matching target ACL."""
    validate_mode(mode)
    clean_cls = validate_classification(classification)
    clean_scope = validate_acl_scope(acl_scope)
    clean_target = (
        validate_acl_scope(target_acl_scope)
        if target_acl_scope is not None
        else DEFAULT_TARGET_ACL_SCOPE
    )
    if weight_eligible is not True:
        return False, "weight_eligible_false"
    if clean_cls in ("volatile", "restricted"):
        return False, f"brightendata_blocks_{clean_cls}_from_weights"
    if clean_scope != clean_target:
        return False, f"acl_scope_mismatch:{clean_scope}!={clean_target}"
    return True, f"cleared_{clean_cls}_for_{clean_target}"


def _read_json_records(
    path: Path,
    *,
    allow_single_object: bool = False,
    error_code: str = "invalid_dataset",
    display_source: str | None = None,
) -> list[dict[str, Any]]:
    """Read JSON object records from a ``.jsonl`` or ``.json`` file."""
    label = display_source or str(path)
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []
    try:
        if suffix == ".jsonl":
            for line_no, line in iter_jsonl_lines_numbered(path, encoding="utf-8-sig"):
                parsed = json.loads(line)
                if not isinstance(parsed, Mapping):
                    raise ActuatorRefusal(
                        f"Expected JSON object on line {line_no} of {path}.", code=error_code
                    )
                rows.append(dict(parsed))
            return rows
        raw = path.read_text(encoding="utf-8-sig")
        if not raw.strip():
            return []
        parsed_doc = json.loads(raw)
    except ActuatorRefusal:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Unable to parse {path}: {exc}", code=error_code, facts={"source": label}
        ) from None

    if isinstance(parsed_doc, list):
        candidates = parsed_doc
    elif isinstance(parsed_doc, Mapping) and isinstance(parsed_doc.get("documents"), list):
        candidates = parsed_doc["documents"]
    elif isinstance(parsed_doc, Mapping) and isinstance(parsed_doc.get("rows"), list):
        candidates = parsed_doc["rows"]
    elif allow_single_object and isinstance(parsed_doc, Mapping):
        candidates = [parsed_doc]
    else:
        raise ActuatorRefusal(
            f"Expected JSON list of objects in {path}.", code=error_code, facts={"source": label}
        )
    for idx, item in enumerate(candidates):
        if not isinstance(item, Mapping):
            raise ActuatorRefusal(f"Entry {idx} in {path} must be a JSON object.", code=error_code)
        rows.append(dict(item))
    return rows


def filter_dataset_by_acl(
    input_path: str | Path,
    out_path: str | Path,
    *,
    target_acl_scope: str = DEFAULT_TARGET_ACL_SCOPE,
    source_acl_scope: str | None = None,
    mode: str = "brightendata",
    require_weight_eligible: bool = True,
    allow_classifications: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed dataset ACL filter and secret/PII scrubber."""
    clean_target = validate_acl_scope(target_acl_scope)
    clean_source = (
        validate_acl_scope(_normalize_acl_scope_alias(source_acl_scope))
        if source_acl_scope is not None
        else None
    )
    clean_mode = validate_mode(mode)
    allowed_cls = (
        frozenset(validate_classification(c) for c in allow_classifications)
        if allow_classifications is not None
        else None
    )
    src_path = Path(input_path).expanduser().resolve()
    dst_path = Path(out_path).expanduser().resolve()
    if not src_path.is_file():
        raise ActuatorRefusal(
            f"ACL filter input file not found: {src_path}", code="dataset_not_found"
        )
    if src_path.suffix.lower() not in (".jsonl", ".json"):
        raise ActuatorRefusal(
            f"ACL filter expects a .jsonl or .json file, got {src_path.suffix or 'no extension'}.",
            code="invalid_dataset",
        )

    rows = _read_json_records(src_path, allow_single_object=False, error_code="invalid_dataset")
    kept_rows: list[dict[str, Any]] = []
    drop_reasons: dict[str, int] = {}
    source_doc_shas: list[str] = []
    redaction_counts: dict[str, int] = {}

    for row in rows:
        if row.get("revoked") is True:
            drop_reasons["revoked"] = drop_reasons.get("revoked", 0) + 1
            continue
        raw_scope = row.get("acl_scope")
        try:
            row_scope = validate_acl_scope(
                raw_scope
                if isinstance(raw_scope, str) and raw_scope.strip()
                else "restricted:unknown"
            )
        except ActuatorRefusal:
            drop_reasons["invalid_acl_scope"] = drop_reasons.get("invalid_acl_scope", 0) + 1
            continue
        if clean_source is not None and row_scope != clean_source:
            drop_reasons["source_acl_scope_mismatch"] = (
                drop_reasons.get("source_acl_scope_mismatch", 0) + 1
            )
            continue
        try:
            row_cls = (
                validate_classification(row["classification"])
                if row.get("classification") is not None
                else "restricted"
            )
        except ActuatorRefusal:
            drop_reasons["invalid_classification"] = (
                drop_reasons.get("invalid_classification", 0) + 1
            )
            continue
        if allowed_cls is not None and row_cls not in allowed_cls:
            key = f"classification_not_allowed:{row_cls}"
            drop_reasons[key] = drop_reasons.get(key, 0) + 1
            continue
        raw_we = row.get("weight_eligible")
        eff_eligible = (
            (raw_we is True)
            if require_weight_eligible
            else (True if raw_we is None else raw_we is True)
        )
        eligible, reason = check_weight_eligibility(
            classification=row_cls,
            acl_scope=row_scope,
            weight_eligible=eff_eligible,
            mode=clean_mode,
            target_acl_scope=clean_target,
        )
        if not eligible:
            drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
            continue

        scrubbed = _scrub_mapping(dict(row), redaction_counts)
        scrubbed.update(
            {
                "acl_scope": row_scope,
                "classification": row_cls,
                "weight_eligible": eff_eligible,
                "revoked": False,
            }
        )
        raw_sha = scrubbed.get("doc_sha")
        doc_sha = (
            raw_sha.strip().lower()
            if isinstance(raw_sha, str) and _HEX_SHA_RE.fullmatch(raw_sha.strip().lower())
            else hashlib.sha256(
                json.dumps(scrubbed, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
        )
        scrubbed["doc_sha"] = doc_sha
        source_doc_shas.append(doc_sha)
        kept_rows.append(scrubbed)

    atomic_write_text(
        dst_path,
        "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in kept_rows),
        mode=0o600,
        dir_mode=0o700,
    )
    report_path = dst_path.parent / "acl_filter_report.json"
    summary = {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "kept": len(kept_rows),
        "dropped": len(rows) - len(kept_rows),
        "drop_reasons": drop_reasons,
        "out_path": str(dst_path),
        "report_path": str(report_path),
        "source_doc_shas": sorted(set(source_doc_shas)),
        "target_acl_scope": clean_target,
        "source_acl_scope": clean_source,
        "mode": clean_mode,
        "redaction_counts": redaction_counts,
    }
    atomic_write_json(
        report_path,
        {
            **summary,
            "generated_at": _utc_now_iso(),
            "input_path": str(src_path),
            "require_weight_eligible": bool(require_weight_eligible),
        },
        indent=2,
        sort_keys=True,
        mode=0o600,
        dir_mode=0o700,
    )
    return summary
