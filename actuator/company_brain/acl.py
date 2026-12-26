"""Who may read a company document, and which documents may train a model."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from actuator.data import jsonl
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import JsonRecord
from actuator.io.atomic import atomic_write_json, atomic_write_jsonl
from actuator.net.redact import redact_mapping

COMPANY_BRAIN_SCHEMA = "actuator.company-brain/v1"
BRAIN_MODES = ("brightendata",)
CLASSIFICATIONS = ("volatile", "restricted", "workflow", "procedure")
DEFAULT_TARGET_ACL_SCOPE = "org:public"

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SCOPE_ALIASES = {"org": "org:public", "public": "public:public"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def write_private_json(path: Path, value: Any) -> None:
    atomic_write_json(path, value, sort_keys=True, mode=0o600, dir_mode=0o700)


def write_private_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_jsonl(path, rows, sort_keys=True, mode=0o600, dir_mode=0o700)


def scrub(value: Any, counts: Counter[str]) -> Any:
    cleaned, found = redact_mapping(
        value, redact_secrets=True, redact_pii=True, home_replacement="[REDACTED_HOME]"
    )
    counts.update(found)
    return cleaned


@dataclass(frozen=True)
class Principal(JsonRecord):
    principal_id: str
    allowed_scopes: tuple[str, ...]
    authenticated: bool = True


def refused(code: str, message: str) -> ActuatorRefusal:
    return ActuatorRefusal(message, code=code)


def _one_of(known: Sequence[str], value: Any, *, code: str, problem: str) -> str:
    cleaned = value.strip().lower() if isinstance(value, str) else ""
    if cleaned not in known:
        raise refused(code, problem)
    return cleaned


def validate_mode(mode: str) -> str:
    problem = f"Unsupported company brain mode {mode!r}; expected {', '.join(BRAIN_MODES)}."
    if str(mode).strip().lower() == "vtr":
        problem = (
            "Mode 'vtr' has been removed; use 'brightendata' for ACL-filtered retrieval and "
            "cleared consolidation."
        )
    return _one_of(BRAIN_MODES, mode, code="invalid_brain_mode", problem=problem)


def validate_classification(classification: str) -> str:
    known = ", ".join(CLASSIFICATIONS)
    problem = f"Unsupported document classification {classification!r}; expected one of {known}."
    return _one_of(CLASSIFICATIONS, classification, code="invalid_classification", problem=problem)


def validate_acl_scope(scope: str) -> str:
    """One exact ``<namespace>:<identifier>`` scope, by the rule recipes use."""
    from actuator.recipes.stages import validate_acl_scope as check_recipe_scope

    message = (
        f"Invalid acl_scope {scope!r}; expected '<namespace>:<identifier>' without wildcards or "
        "'..' segments."
    )
    if isinstance(scope, str) and ":" in scope and not _CONTROL_CHARS.search(scope):
        try:
            return check_recipe_scope(scope)
        except ValueError as exc:
            message = str(exc)
    raise refused("invalid_acl_scope", message)


def expand_scope_alias(scope: str) -> str:
    return _SCOPE_ALIASES.get(str(scope).strip().lower(), scope)


def _check_scopes(scopes: Sequence[str], problem: str) -> tuple[str, ...]:
    try:
        return tuple(sorted({validate_acl_scope(scope) for scope in scopes}))
    except ActuatorRefusal as exc:
        raise refused("principal_unauthenticated", f"{problem}: {exc}") from None


def authenticate_principal(principal_id: str, allowed_scopes: Sequence[str]) -> Principal:
    caller = principal_id.strip() if isinstance(principal_id, str) else ""
    problem = ""
    if not caller or _CONTROL_CHARS.search(principal_id):
        problem = "principal_id must be a non-empty string without control characters."
    elif isinstance(allowed_scopes, (str, bytes)) or not (
        isinstance(allowed_scopes, Sequence) and allowed_scopes
    ):
        problem = "allowed_scopes must be a non-empty sequence of ACL scopes."
    if problem:
        raise refused("principal_unauthenticated", f"Principal validation failed: {problem}")
    checked = _check_scopes(allowed_scopes, f"Principal validation failed for {caller!r}")
    return Principal(caller, checked)


def require_authenticated_principal(principal: Principal, *, label: str) -> tuple[str, ...]:
    known = isinstance(principal, Principal) and principal.authenticated
    if not known or not str(principal.principal_id).strip() or not principal.allowed_scopes:
        raise refused(
            "principal_unauthenticated",
            f"{label} refused: validated Principal with non-empty allowed_scopes required.",
        )
    return _check_scopes(principal.allowed_scopes, f"{label} refused: invalid principal scope")


def is_scope_permitted(doc_scope: str, allowed_scopes: Sequence[str]) -> bool:
    try:
        return validate_acl_scope(doc_scope) in tuple(allowed_scopes)
    except ActuatorRefusal:
        return False


def check_weight_eligibility(
    *, classification: str, acl_scope: str, weight_eligible: bool, target_acl_scope: str
) -> tuple[bool, str]:
    label = validate_classification(classification)
    scope = validate_acl_scope(acl_scope)
    if weight_eligible is not True:
        return False, "weight_eligible_false"
    if label in ("volatile", "restricted"):
        return False, f"brightendata_blocks_{label}_from_weights"
    if scope != target_acl_scope:
        return False, f"acl_scope_mismatch:{scope}!={target_acl_scope}"
    return True, f"cleared_{label}_for_{target_acl_scope}"


def read_records(path: Path, *, code: str, single: bool = False) -> list[dict[str, Any]]:
    rows = jsonl.read_records(
        path, lists=("documents", "rows"), single=single, error=partial(refused, code)
    )
    for number, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise refused(code, f"Record {number} in {path} must be a JSON object.")
    return [dict(row) for row in rows]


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
    """Write cleared training rows without secrets next to an ACL filter report."""
    target = validate_acl_scope(target_acl_scope)
    source = (
        validate_acl_scope(expand_scope_alias(source_acl_scope))
        if source_acl_scope is not None
        else None
    )
    checked_mode = validate_mode(mode)
    given = CLASSIFICATIONS if allow_classifications is None else allow_classifications
    allowed = {validate_classification(label) for label in given}
    src = Path(input_path).expanduser().resolve()
    dst = Path(out_path).expanduser().resolve()
    if not src.is_file():
        raise refused("dataset_not_found", f"ACL filter input file not found: {src}")
    if src.suffix.lower() not in (".jsonl", ".json"):
        got = src.suffix or "no extension"
        raise refused("invalid_dataset", f"ACL filter expects a .jsonl or .json file, got {got}.")
    kept = []
    dropped = Counter()
    redactions = Counter()
    for row in read_records(src, code="invalid_dataset"):
        if row.get("revoked") is True:
            dropped["revoked"] += 1
            continue
        scope = row.get("acl_scope")
        label = row.get("classification")
        try:
            is_named = isinstance(scope, str) and scope.strip()
            scope = validate_acl_scope(scope if is_named else "restricted:unknown")
            if source is not None and scope != source:
                dropped["source_acl_scope_mismatch"] += 1
                continue
            label = "restricted" if label is None else validate_classification(label)
        except ActuatorRefusal as exc:
            dropped[str(exc.code)] += 1
            continue
        if label not in allowed:
            dropped[f"classification_not_allowed:{label}"] += 1
            continue
        elig = row.get("weight_eligible")
        elig = elig is True or (elig is None and not require_weight_eligible)
        labels = {"acl_scope": scope, "classification": label, "weight_eligible": elig}
        ok, reason = check_weight_eligibility(**labels, target_acl_scope=target)
        if not ok:
            dropped[reason] += 1
            continue
        clean = {**scrub(row, redactions), **labels, "revoked": False}
        sha = str(clean.get("doc_sha") or "").strip().lower()
        if not _SHA256.fullmatch(sha):
            text = json.dumps(clean, sort_keys=True, ensure_ascii=False)
            sha = hashlib.sha256(text.encode()).hexdigest()
        kept.append({**clean, "doc_sha": sha})
    write_private_rows(dst, kept)
    report_path = dst.parent / "acl_filter_report.json"
    summary = {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "kept": len(kept),
        "dropped": dropped.total(),
        "drop_reasons": dict(dropped),
        "out_path": str(dst),
        "report_path": str(report_path),
        "source_doc_shas": sorted({row["doc_sha"] for row in kept}),
        "target_acl_scope": target,
        "source_acl_scope": source,
        "mode": checked_mode,
        "redaction_counts": dict(redactions),
    }
    write_private_json(
        report_path,
        {
            **summary,
            "generated_at": utc_now(),
            "input_path": str(src),
            "require_weight_eligible": bool(require_weight_eligible),
        },
    )
    return summary
