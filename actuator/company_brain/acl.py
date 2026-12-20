"""ACL scope validation, principal authentication, weight-eligibility gates, and dataset filtering.

Pure Apache-2.0 Python standard-library implementation with zero PyTorch or third-party
dependencies at import time. Enforces fail-closed access control boundaries between
volatile/restricted retrieval knowledge and cleared weight-eligible workflows.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.providers import mask_pii_and_secrets

COMPANY_BRAIN_SCHEMA = "actuator.company-brain/v1"
BRAIN_MODES: tuple[str, ...] = ("brightendata", "vtr")
CLASSIFICATIONS: tuple[str, ...] = ("volatile", "restricted", "workflow", "procedure")
VTR_DEFAULT_WRITE_COST_TOKENS = 100_000_000
DEFAULT_TARGET_ACL_SCOPE = "org:public"

__all__ = [
    "BRAIN_MODES",
    "CLASSIFICATIONS",
    "COMPANY_BRAIN_SCHEMA",
    "DEFAULT_TARGET_ACL_SCOPE",
    "VTR_DEFAULT_WRITE_COST_TOKENS",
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
    """Normalize shorthand bare scope aliases (``org`` -> ``org:public``, ``public`` -> ``public:public``)."""
    if not isinstance(scope, str):
        return scope
    cleaned = scope.strip()
    lowered = cleaned.lower()
    if lowered == "org":
        return "org:public"
    if lowered == "public":
        return "public:public"
    return cleaned

_DEV_HOME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/[U]sers/[^/\s\"'`,;:\]\)]+"),
    re.compile(r"/[h]ome/[^/\s\"'`,;:\]\)]+"),
    re.compile(r"[A-Za-z]:\\{1,2}[U]sers\\{1,2}[^\\\s\"'`,;:\]\)]+"),
)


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


def _atomic_write_text(path: Path, text: str, *, mode: int = 0o600) -> Path:
    parent = _ensure_secure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        _chmod_safe(tmp_path, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _chmod_safe(tmp_path, mode)
        os.replace(str(tmp_path), str(path))
        _chmod_safe(path, mode)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _atomic_write_json(path: Path, payload: Any, *, mode: int = 0o600) -> Path:
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return _atomic_write_text(path, serialized, mode=mode)


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        resolved_root = root.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
    except OSError:
        return False
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def _scrub_text(text: str) -> tuple[str, dict[str, int]]:
    """Redact secrets, PII, and local home-directory paths using pure stdlib regexes."""
    if not text:
        return text, {}
    cleaned, counts = mask_pii_and_secrets(text)
    home_hits = 0
    for pattern in _DEV_HOME_PATTERNS:
        cleaned, n = pattern.subn("[REDACTED_HOME]", cleaned)
        home_hits += n
    if home_hits:
        counts["home_path"] = counts.get("home_path", 0) + home_hits
    return cleaned, counts


def _scrub_value(value: Any, redaction_counts: dict[str, int]) -> Any:
    if isinstance(value, str):
        cleaned, counts = _scrub_text(value)
        for key, count in counts.items():
            redaction_counts[key] = redaction_counts.get(key, 0) + count
        return cleaned
    if isinstance(value, list):
        return [_scrub_value(item, redaction_counts) for item in value]
    if isinstance(value, tuple):
        return [_scrub_value(item, redaction_counts) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _scrub_value(v, redaction_counts) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity with explicit ACL scope allowances."""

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
    """Validate a company-brain operating mode (``brightendata`` or ``vtr``)."""
    if not isinstance(mode, str):
        raise ActuatorRefusal(
            f"Company brain mode must be one of {', '.join(BRAIN_MODES)}, got {mode!r}.",
            code="invalid_brain_mode",
            facts={"mode": mode, "allowed_modes": list(BRAIN_MODES)},
        )
    cleaned = mode.strip().lower()
    if cleaned not in BRAIN_MODES:
        raise ActuatorRefusal(
            f"Unsupported company brain mode {mode!r}; expected one of {', '.join(BRAIN_MODES)}.",
            code="invalid_brain_mode",
            facts={"mode": mode, "allowed_modes": list(BRAIN_MODES)},
        )
    return cleaned


def validate_classification(classification: str) -> str:
    """Validate a document classification tag."""
    if not isinstance(classification, str):
        raise ActuatorRefusal(
            f"Document classification must be one of {', '.join(CLASSIFICATIONS)}, "
            f"got {classification!r}.",
            code="invalid_classification",
            facts={"classification": classification, "allowed_classifications": list(CLASSIFICATIONS)},
        )
    cleaned = classification.strip().lower()
    if cleaned not in CLASSIFICATIONS:
        raise ActuatorRefusal(
            f"Unsupported document classification {classification!r}; "
            f"expected one of {', '.join(CLASSIFICATIONS)}.",
            code="invalid_classification",
            facts={"classification": classification, "allowed_classifications": list(CLASSIFICATIONS)},
        )
    return cleaned


def validate_acl_scope(scope: str) -> str:
    """Validate a scoped ACL label such as ``org:public``, ``team:ml``, or ``tenant:acme``.

    Enforces ``^[a-z0-9][a-z0-9._-]{0,31}:[a-zA-Z0-9._/-]{1,128}$``, rejects ``..``
    traversal segments and wildcards (``*``), and raises :class:`ActuatorRefusal` with
    ``code="invalid_acl_scope"`` on failure.
    """
    if not isinstance(scope, str):
        raise ActuatorRefusal(
            f"Invalid acl_scope {scope!r}; expected a scoped string like 'org:public' or 'tenant:acme'.",
            code="invalid_acl_scope",
            facts={"scope": scope},
        )
    text = scope.strip()
    if (
        not text
        or "*" in text
        or ".." in text
        or _CONTROL_CHAR_RE.search(scope)
        or _CONTROL_CHAR_RE.search(text)
        or not _ACL_SCOPE_RE.fullmatch(text)
    ):
        raise ActuatorRefusal(
            f"Invalid acl_scope {scope!r}; expected '<namespace>:<identifier>' "
            "(for example 'org:public', 'team:ml', 'tenant:acme', or 'user:alice') "
            "without wildcards or '..' path segments.",
            code="invalid_acl_scope",
            facts={"scope": scope},
        )
    _, value = text.split(":", 1)
    if value.startswith("/") or value.endswith("/") or "//" in value:
        raise ActuatorRefusal(
            f"Invalid acl_scope {scope!r}; scope identifier must not have leading, trailing, "
            "or repeated '/' separators.",
            code="invalid_acl_scope",
            facts={"scope": scope},
        )
    return text


def _canonical_auth_payload(principal_id: str, scopes: Sequence[str]) -> bytes:
    return f"{principal_id}\n{','.join(scopes)}".encode()


def authenticate_principal(
    principal_id: str,
    allowed_scopes: Sequence[str],
    *,
    secret_key: str | None = None,
    signature: str | None = None,
    require_signature: bool = False,
) -> Principal:
    """Authenticate a caller principal and validate its explicit ACL scope list.

    When ``require_signature=True`` or ``secret_key`` is provided, verifies an HMAC-SHA256
    hex signature over canonical ``principal_id\\nscope1,scope2,...`` using constant-time
    :func:`hmac.compare_digest`. Refuses empty/control-char ``principal_id``, empty or
    invalid scopes, and missing/invalid signatures with
    ``ActuatorRefusal(..., code="principal_unauthenticated")``.
    """
    if not isinstance(principal_id, str):
        raise ActuatorRefusal(
            "Principal authentication failed: principal_id must be a non-empty string.",
            code="principal_unauthenticated",
            facts={"reason": "invalid_principal_id"},
        )
    clean_pid = principal_id.strip()
    if not clean_pid or _CONTROL_CHAR_RE.search(principal_id) or _CONTROL_CHAR_RE.search(clean_pid):
        raise ActuatorRefusal(
            "Principal authentication failed: principal_id must be non-empty without control characters.",
            code="principal_unauthenticated",
            facts={"reason": "empty_or_malformed_principal_id"},
        )

    if (
        isinstance(allowed_scopes, (str, bytes))
        or not isinstance(allowed_scopes, Sequence)
        or len(allowed_scopes) == 0
    ):
        raise ActuatorRefusal(
            "Principal authentication failed: allowed_scopes must be a non-empty sequence of ACL scopes.",
            code="principal_unauthenticated",
            facts={"principal_id": clean_pid, "reason": "empty_allowed_scopes"},
        )

    validated_given: list[str] = []
    for raw_scope in allowed_scopes:
        try:
            validated_given.append(validate_acl_scope(raw_scope))
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"Principal authentication failed for {clean_pid!r}: {exc}",
                code="principal_unauthenticated",
                facts={"principal_id": clean_pid, "invalid_scope": raw_scope},
            ) from None

    canonical_scopes = tuple(sorted(set(validated_given)))
    token_hash: str | None = None

    if require_signature or secret_key is not None:
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise ActuatorRefusal(
                f"Principal authentication failed for {clean_pid!r}: secret_key is required for signature verification.",
                code="principal_unauthenticated",
                facts={"principal_id": clean_pid, "reason": "missing_secret_key"},
            )
        if not isinstance(signature, str) or not signature.strip():
            raise ActuatorRefusal(
                f"Principal authentication failed for {clean_pid!r}: missing HMAC signature.",
                code="principal_unauthenticated",
                facts={"principal_id": clean_pid, "reason": "missing_signature"},
            )
        provided_sig = signature.strip().lower()
        key_bytes = secret_key.encode("utf-8")
        expected_canonical = hmac.new(
            key_bytes,
            _canonical_auth_payload(clean_pid, canonical_scopes),
            hashlib.sha256,
        ).hexdigest()
        expected_given = hmac.new(
            key_bytes,
            _canonical_auth_payload(clean_pid, validated_given),
            hashlib.sha256,
        ).hexdigest()
        ok_canonical = hmac.compare_digest(provided_sig, expected_canonical)
        ok_given = hmac.compare_digest(provided_sig, expected_given)
        if not (ok_canonical or ok_given):
            raise ActuatorRefusal(
                f"Principal authentication failed for {clean_pid!r}: invalid HMAC signature.",
                code="principal_unauthenticated",
                facts={"principal_id": clean_pid, "reason": "signature_mismatch"},
            )
        token_hash = hashlib.sha256(provided_sig.encode("utf-8")).hexdigest()

    return Principal(
        principal_id=clean_pid,
        allowed_scopes=canonical_scopes,
        auth_token_sha256=token_hash,
        authenticated=True,
    )


def is_scope_permitted(doc_scope: str, allowed_scopes: Sequence[str]) -> bool:
    """Return ``True`` only on an exact ACL scope match (never prefix, wildcard, or implicit public)."""
    if isinstance(allowed_scopes, (str, bytes)) or not isinstance(allowed_scopes, Sequence):
        return False
    try:
        clean_doc_scope = validate_acl_scope(doc_scope)
    except ActuatorRefusal:
        return False
    allowed_set = {
        scope.strip()
        for scope in allowed_scopes
        if isinstance(scope, str) and scope.strip()
    }
    return clean_doc_scope in allowed_set


def check_weight_eligibility(
    *,
    classification: str,
    acl_scope: str,
    weight_eligible: bool,
    mode: str = "brightendata",
    target_acl_scope: str | None = None,
) -> tuple[bool, str]:
    """Check whether a document is permitted to enter model weights or skill consolidation.

    Returns ``(eligible, reason)`` enforcing fail-closed invariants:
    - ``weight_eligible`` must be strictly ``True``.
    - In ``brightendata`` mode, ``volatile`` and ``restricted`` documents are never weight-eligible
      even when ``weight_eligible=True``; only ``workflow`` and ``procedure`` documents whose
      ``acl_scope`` matches ``target_acl_scope`` (default ``org:public``) qualify.
    - In ``vtr`` mode, documents whose ``acl_scope`` does not match ``target_acl_scope`` are
      refused so restricted or tenant-scoped facts never leak into a shared org adapter.
    """
    clean_mode = validate_mode(mode)
    clean_cls = validate_classification(classification)
    clean_scope = validate_acl_scope(acl_scope)
    clean_target = (
        validate_acl_scope(target_acl_scope)
        if target_acl_scope is not None
        else DEFAULT_TARGET_ACL_SCOPE
    )

    if weight_eligible is not True:
        return False, "weight_eligible_false"

    if clean_mode == "brightendata":
        if clean_cls in ("volatile", "restricted"):
            return (
                False,
                f"brightendata_blocks_{clean_cls}_from_weights",
            )
        if clean_scope != clean_target:
            return (
                False,
                f"acl_scope_mismatch:{clean_scope}!={clean_target}",
            )
        return True, f"cleared_{clean_cls}_for_{clean_target}"

    # Opt-in Route-to-Remember (vtr) mode
    if clean_scope != clean_target:
        if clean_cls == "restricted":
            return (
                False,
                f"restricted_scope_mismatch:{clean_scope}!={clean_target}",
            )
        return (
            False,
            f"acl_scope_mismatch:{clean_scope}!={clean_target}",
        )
    return True, f"vtr_cleared_{clean_cls}_for_{clean_target}"


def _load_rows_from_file(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        raise ActuatorRefusal(
            f"ACL filter input file not found: {path}",
            code="dataset_not_found",
            facts={"input_path": str(path)},
        )
    suffix = path.suffix.lower()
    if suffix not in (".jsonl", ".json"):
        raise ActuatorRefusal(
            f"ACL filter expects a .jsonl or .json dataset file, got {suffix or 'no extension'}.",
            code="invalid_dataset",
            facts={"input_path": str(path)},
        )
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(
            f"Unable to read ACL filter dataset {path}: {exc}",
            code="invalid_dataset",
            facts={"input_path": str(path)},
        ) from None

    rows: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        for line_no, line in iter_jsonl_lines_numbered(raw_text):
            stripped = line.strip()
            try:
                parsed = json.loads(stripped)
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Malformed JSON on line {line_no} of {path}: {exc}",
                    code="invalid_dataset",
                    facts={"input_path": str(path), "line": line_no},
                ) from None
            if not isinstance(parsed, Mapping):
                raise ActuatorRefusal(
                    f"Expected JSON object on line {line_no} of {path}.",
                    code="invalid_dataset",
                    facts={"input_path": str(path), "line": line_no},
                )
            rows.append(dict(parsed))
        return rows

    try:
        parsed_doc = json.loads(raw_text)
    except ValueError as exc:
        raise ActuatorRefusal(
            f"Malformed JSON in {path}: {exc}",
            code="invalid_dataset",
            facts={"input_path": str(path)},
        ) from None
    if isinstance(parsed_doc, list):
        candidates = parsed_doc
    elif isinstance(parsed_doc, Mapping) and isinstance(
        parsed_doc.get("rows", parsed_doc.get("documents")), list
    ):
        candidates = parsed_doc.get("rows", parsed_doc.get("documents"))
    else:
        raise ActuatorRefusal(
            f"Expected a JSON list of row objects in {path}.",
            code="invalid_dataset",
            facts={"input_path": str(path)},
        )
    for idx, item in enumerate(candidates):
        if not isinstance(item, Mapping):
            raise ActuatorRefusal(
                f"Row {idx} in {path} is not a JSON object.",
                code="invalid_dataset",
                facts={"input_path": str(path), "row_index": idx},
            )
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
    """Fail-closed dataset ACL filter and PII/secret scrubber.

    Reads JSONL or JSON rows from ``input_path``, rejects revoked rows, missing or
    mismatched ``acl_scope`` (missing defaults to ``restricted:unknown``), rows not
    matching ``source_acl_scope`` when provided, missing ``weight_eligible``
    (defaults to ``False``), and disallowed classifications, scrubs secrets/PII and
    local home-directory paths via :func:`actuator.eval.providers.mask_pii_and_secrets`,
    and atomically writes ``0600`` JSONL output to ``out_path`` plus
    ``acl_filter_report.json`` alongside it.
    """
    clean_target = validate_acl_scope(target_acl_scope)
    clean_source = (
        validate_acl_scope(_normalize_acl_scope_alias(source_acl_scope))
        if source_acl_scope is not None
        else None
    )
    clean_mode = validate_mode(mode)
    allowed_cls_set: frozenset[str] | None = None
    if allow_classifications is not None:
        allowed_cls_set = frozenset(validate_classification(c) for c in allow_classifications)

    src_path = Path(input_path).expanduser().resolve()
    dst_path = Path(out_path).expanduser().resolve()
    rows = _load_rows_from_file(src_path)

    kept_rows: list[dict[str, Any]] = []
    drop_reasons: dict[str, int] = {}
    source_doc_shas: list[str] = []
    redaction_counts: dict[str, int] = {}

    def _drop(reason: str) -> None:
        drop_reasons[reason] = drop_reasons.get(reason, 0) + 1

    for row in rows:
        if row.get("revoked") is True:
            _drop("revoked")
            continue

        raw_scope = row.get("acl_scope")
        if not isinstance(raw_scope, str) or not raw_scope.strip():
            raw_scope = "restricted:unknown"
        try:
            row_scope = validate_acl_scope(raw_scope)
        except ActuatorRefusal:
            _drop("invalid_acl_scope")
            continue

        if clean_source is not None and row_scope != clean_source:
            _drop("source_acl_scope_mismatch")
            continue

        raw_cls = row.get("classification")
        if raw_cls is None:
            row_cls = "restricted"
        else:
            try:
                row_cls = validate_classification(raw_cls)
            except ActuatorRefusal:
                _drop("invalid_classification")
                continue

        if allowed_cls_set is not None and row_cls not in allowed_cls_set:
            _drop(f"classification_not_allowed:{row_cls}")
            continue

        raw_eligible = row.get("weight_eligible")
        if require_weight_eligible:
            effective_eligible = raw_eligible is True
        else:
            effective_eligible = True if raw_eligible is None else (raw_eligible is True)

        eligible, reason = check_weight_eligibility(
            classification=row_cls,
            acl_scope=row_scope,
            weight_eligible=effective_eligible,
            mode=clean_mode,
            target_acl_scope=clean_target,
        )
        if not eligible:
            _drop(reason)
            continue

        scrubbed_row = _scrub_value(dict(row), redaction_counts)
        scrubbed_row["acl_scope"] = row_scope
        scrubbed_row["classification"] = row_cls
        scrubbed_row["weight_eligible"] = effective_eligible
        scrubbed_row["revoked"] = False

        raw_sha = scrubbed_row.get("doc_sha")
        if isinstance(raw_sha, str) and _HEX_SHA_RE.fullmatch(raw_sha.strip().lower()):
            doc_sha = raw_sha.strip().lower()
        else:
            canonical = json.dumps(scrubbed_row, sort_keys=True, ensure_ascii=False)
            doc_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        scrubbed_row["doc_sha"] = doc_sha
        source_doc_shas.append(doc_sha)
        kept_rows.append(scrubbed_row)

    jsonl_body = "".join(
        json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in kept_rows
    )
    _atomic_write_text(dst_path, jsonl_body, mode=0o600)

    unique_shas = sorted(set(source_doc_shas))
    report = {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "generated_at": _utc_now_iso(),
        "input_path": str(src_path),
        "out_path": str(dst_path),
        "target_acl_scope": clean_target,
        "source_acl_scope": clean_source,
        "mode": clean_mode,
        "require_weight_eligible": bool(require_weight_eligible),
        "kept": len(kept_rows),
        "dropped": len(rows) - len(kept_rows),
        "drop_reasons": drop_reasons,
        "source_doc_shas": unique_shas,
        "redaction_counts": redaction_counts,
    }
    report_path = dst_path.parent / "acl_filter_report.json"
    _atomic_write_json(report_path, report, mode=0o600)
    return {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "kept": len(kept_rows),
        "dropped": len(rows) - len(kept_rows),
        "drop_reasons": drop_reasons,
        "out_path": str(dst_path),
        "report_path": str(report_path),
        "source_doc_shas": unique_shas,
        "target_acl_scope": clean_target,
        "source_acl_scope": clean_source,
        "mode": clean_mode,
        "redaction_counts": redaction_counts,
    }
