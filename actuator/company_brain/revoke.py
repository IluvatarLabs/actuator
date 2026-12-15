"""Document revocation, artifact invalidation, and clean rebuild scheduling.

Pure Apache-2.0 stdlib module implementing ``revoke_document(store_dir, doc_sha)``:
marks the document revoked in SQLite, bumps ``corpus_epoch`` (invalidating all cached
KV prefix keys and excluding the document from future retrieval and consolidation),
atomically invalidates every ``consolidation_manifest.json`` and ``receipt.json`` that
cites ``doc_sha`` (while refusing symlinks escaping the scan root), and writes
``0600`` revocation and rebuild schedule records under ``<store_dir>/revocations/``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.company_brain.acl import (
    COMPANY_BRAIN_SCHEMA,
    DEFAULT_TARGET_ACL_SCOPE,
    _atomic_write_json,
    _ensure_secure_dir,
    _is_within_root,
    _normalize_acl_scope_alias,
    _utc_now_iso,
    check_weight_eligibility,
    validate_acl_scope,
    validate_mode,
)
from actuator.company_brain.store import CompanyBrainStore
from actuator.errors import ActuatorRefusal

__all__ = [
    "revoke_document",
]

_SHA_INPUT_RE = re.compile(r"^[0-9a-f]{12,64}$")
_ARTIFACT_NAMES = frozenset(
    {"consolidation_manifest.json", "receipt.json", "acl_filter_report.json"}
)


def _extract_source_shas(payload: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    containers: list[Mapping[str, Any]] = [payload]
    for nested_key in ("company_brain", "provenance", "consolidation"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            containers.append(nested)
    pipeline_steps = payload.get("pipeline_steps")
    if isinstance(pipeline_steps, list):
        for step in pipeline_steps:
            if isinstance(step, Mapping):
                containers.append(step)
                metrics = step.get("metrics")
                if isinstance(metrics, Mapping):
                    containers.append(metrics)
    for container in containers:
        raw = container.get("source_doc_shas")
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, str) and entry.strip():
                    found.add(entry.strip().lower())
    return found


def _extract_rebuild_params(
    artifact_path: Path,
    payload: Mapping[str, Any],
) -> tuple[str, str, str]:
    cb_raw = payload.get("company_brain")
    cb: Mapping[str, Any] = cb_raw if isinstance(cb_raw, Mapping) else {}

    step_metrics: Mapping[str, Any] = {}
    pipeline_steps = payload.get("pipeline_steps")
    if isinstance(pipeline_steps, list):
        for step in pipeline_steps:
            if isinstance(step, Mapping) and step.get("kind") in ("company_brain", "acl_filter"):
                metrics = step.get("metrics")
                if isinstance(metrics, Mapping):
                    step_metrics = metrics
                    break

    raw_mode = cb.get("mode") or step_metrics.get("mode") or payload.get("mode") or "brightendata"
    try:
        clean_mode = validate_mode(str(raw_mode))
    except ActuatorRefusal:
        clean_mode = "brightendata"

    raw_scope = (
        cb.get("target_acl_scope")
        or cb.get("acl_scope")
        or step_metrics.get("target_acl_scope")
        or step_metrics.get("acl_scope")
        or payload.get("target_acl_scope")
        or payload.get("acl_scope")
        or DEFAULT_TARGET_ACL_SCOPE
    )
    normalized_scope = _normalize_acl_scope_alias(str(raw_scope))
    try:
        clean_scope = validate_acl_scope(normalized_scope)
    except ActuatorRefusal:
        clean_scope = DEFAULT_TARGET_ACL_SCOPE

    raw_out = (
        cb.get("out_dir")
        or step_metrics.get("out_dir")
        or payload.get("out_dir")
        or str(artifact_path.parent)
    )
    out_dir = str(raw_out).strip() or str(artifact_path.parent)
    return clean_mode, clean_scope, out_dir


def _build_rebuild_command(
    store_root: Path,
    artifact_path: Path,
    payload: Mapping[str, Any],
) -> str:
    mode, scope, out_dir = _extract_rebuild_params(artifact_path, payload)
    return (
        "actuator company-brain consolidate "
        f"--store {shlex.quote(str(store_root))} "
        f"--out {shlex.quote(out_dir)} "
        f"--mode {shlex.quote(mode)} "
        f"--acl-scope {shlex.quote(scope)}"
    )


def _resolve_manifest_card_candidate(
    raw_ref: str,
    manifest_dir: Path,
    skill_cards_dir: Path,
) -> Path:
    ref = Path(raw_ref)
    if ref.is_absolute():
        return ref
    normalized = raw_ref.replace("\\", "/")
    if normalized.startswith("skill_cards/"):
        return manifest_dir / ref
    return skill_cards_dir / ref


def _has_symlink_within_root(candidate: Path, resolved_root: Path) -> bool:
    """Return True if ``candidate`` or any component beneath ``resolved_root`` is a symlink."""
    if candidate.is_symlink():
        return True
    try:
        rel_lexical = candidate.relative_to(resolved_root)
    except ValueError:
        rel_lexical = None
    if rel_lexical is not None:
        walk = resolved_root
        for part in rel_lexical.parts:
            if part in ("", "."):
                continue
            if part == "..":
                return True
            walk = walk / part
            if walk.is_symlink():
                return True
    return False


def _remove_revoked_skill_cards(
    manifest_path: Path,
    payload: dict[str, Any],
    revoked_shas: set[str],
    skipped_symlinks: list[str],
) -> list[str]:
    """Delete revoked skill card ``.md`` files strictly within ``<manifest_dir>/skill_cards/``."""
    manifest_dir = manifest_path.parent
    skill_cards_dir = manifest_dir / "skill_cards"
    if not skill_cards_dir.exists() and not skill_cards_dir.is_symlink():
        return []
    if skill_cards_dir.is_symlink():
        if not _is_within_root(skill_cards_dir, manifest_dir):
            skipped_symlinks.append(str(skill_cards_dir))
        return []
    if not skill_cards_dir.is_dir() or not _is_within_root(skill_cards_dir, manifest_dir):
        return []

    resolved_cards_dir = skill_cards_dir.resolve(strict=True)
    short_suffixes = tuple(f"-{sha[:8]}.md" for sha in revoked_shas)
    candidates: list[Path] = []

    raw_card_paths = payload.get("skill_card_paths")
    if isinstance(raw_card_paths, Mapping):
        for rsha in revoked_shas:
            entry = raw_card_paths.get(rsha)
            if isinstance(entry, str) and entry.strip():
                candidates.append(
                    _resolve_manifest_card_candidate(entry.strip(), manifest_dir, skill_cards_dir)
                )
            elif isinstance(entry, list):
                for item in entry:
                    if isinstance(item, str) and item.strip():
                        candidates.append(
                            _resolve_manifest_card_candidate(
                                item.strip(), manifest_dir, skill_cards_dir
                            )
                        )
    elif isinstance(raw_card_paths, list):
        for item in raw_card_paths:
            if isinstance(item, str) and item.strip():
                item_name = Path(item.strip()).name
                if any(item_name.endswith(sfx) for sfx in short_suffixes):
                    candidates.append(
                        _resolve_manifest_card_candidate(
                            item.strip(), manifest_dir, skill_cards_dir
                        )
                    )

    raw_cards_list = payload.get("skill_cards")
    if isinstance(raw_cards_list, list):
        for item in raw_cards_list:
            if isinstance(item, str) and item.strip():
                item_name = Path(item.strip()).name
                if any(item_name.endswith(sfx) for sfx in short_suffixes):
                    candidates.append(
                        _resolve_manifest_card_candidate(
                            item.strip(), manifest_dir, skill_cards_dir
                        )
                    )

    for existing in sorted(skill_cards_dir.iterdir()):
        if any(existing.name.endswith(sfx) for sfx in short_suffixes):
            candidates.append(existing)

    removed: list[str] = []
    seen_resolved: set[Path] = set()
    for cand in candidates:
        if _has_symlink_within_root(cand, resolved_cards_dir):
            if not _is_within_root(cand, resolved_cards_dir):
                skipped_symlinks.append(str(cand))
            continue
        if not cand.exists() or not cand.is_file() or cand.suffix.lower() != ".md":
            continue
        try:
            resolved_cand = cand.resolve(strict=True)
        except OSError:
            continue
        if resolved_cand == resolved_cards_dir or resolved_cards_dir not in resolved_cand.parents:
            continue
        if _has_symlink_within_root(resolved_cand, resolved_cards_dir):
            continue
        if resolved_cand in seen_resolved:
            continue
        seen_resolved.add(resolved_cand)
        try:
            resolved_cand.unlink()
        except OSError:
            continue
        removed.append(str(resolved_cand))

    if removed:
        removed_set = set(removed)
        if isinstance(raw_cards_list, list):
            payload["skill_cards"] = [
                item
                for item in raw_cards_list
                if not (
                    isinstance(item, str)
                    and str(
                        _resolve_manifest_card_candidate(
                            item, manifest_dir, skill_cards_dir
                        ).resolve()
                    )
                    in removed_set
                )
            ]
        if isinstance(raw_card_paths, Mapping):
            payload["skill_card_paths"] = {
                str(k): v
                for k, v in raw_card_paths.items()
                if str(k).strip().lower() not in revoked_shas
            }
        elif isinstance(raw_card_paths, list):
            payload["skill_card_paths"] = [
                item
                for item in raw_card_paths
                if not (
                    isinstance(item, str)
                    and str(
                        _resolve_manifest_card_candidate(
                            item, manifest_dir, skill_cards_dir
                        ).resolve()
                    )
                    in removed_set
                )
            ]
        existing_removed = payload.get("removed_skill_cards")
        merged_removed: list[str] = (
            [str(p) for p in existing_removed if isinstance(p, str)]
            if isinstance(existing_removed, list)
            else []
        )
        for rem in removed:
            if rem not in merged_removed:
                merged_removed.append(rem)
        payload["removed_skill_cards"] = merged_removed

    return removed


def revoke_document(
    store_dir: str | Path,
    doc_sha: str,
    *,
    runs_dir: str | Path | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Revoke a document by full SHA-256 or unambiguous >=12-char hex prefix.

    Marks the document ``revoked = 1`` in SQLite, increments ``corpus_epoch``, scans
    ``runs_dir`` (and ``<store_dir>/runs`` if present) for ``consolidation_manifest.json``
    and ``receipt.json`` files citing ``doc_sha`` (skipping symlinks escaping the scan
    root), marks each affected file ``status = "revoked_pending_rebuild"`` atomically with
    ``0600`` permissions, and emits ``<store_dir>/revocations/<doc_sha>.json`` plus
    ``<store_dir>/revocations/rebuild_plan.json``.
    """
    if not isinstance(doc_sha, str):
        raise ActuatorRefusal(
            f"Invalid doc_sha {doc_sha!r}; expected a 64-character hex SHA-256 or >=12-character hex prefix.",
            code="doc_not_found",
            facts={"doc_sha": doc_sha},
        )
    clean_sha = doc_sha.strip().lower()
    if not _SHA_INPUT_RE.fullmatch(clean_sha):
        raise ActuatorRefusal(
            f"Invalid doc_sha {doc_sha!r}; expected 12 to 64 lowercase hexadecimal characters.",
            code="doc_not_found",
            facts={"doc_sha": doc_sha},
        )

    store_root = Path(store_dir).expanduser().resolve()
    db_file = store_root / "brain.sqlite3"
    if not db_file.is_file():
        raise ActuatorRefusal(
            f"Company brain store not found at {store_root}.",
            code="doc_not_found",
            facts={"store_dir": str(store_root), "doc_sha": doc_sha},
        )

    revoked_at = _utc_now_iso()
    with CompanyBrainStore(store_root) as store:
        if len(clean_sha) == 64:
            target = store.get_document(clean_sha)
            if target is None:
                raise ActuatorRefusal(
                    f"Document {clean_sha!r} not found in company brain store.",
                    code="doc_not_found",
                    facts={"doc_sha": clean_sha},
                )
        else:
            matches = store.find_by_sha_prefix(clean_sha)
            if not matches:
                raise ActuatorRefusal(
                    f"No document matching SHA prefix {clean_sha!r} found in company brain store.",
                    code="doc_not_found",
                    facts={"doc_sha": clean_sha},
                )
            if len(matches) > 1:
                raise ActuatorRefusal(
                    f"Ambiguous SHA prefix {clean_sha!r} matched {len(matches)} documents; "
                    "provide a longer prefix or full 64-character SHA-256.",
                    code="doc_not_found",
                    facts={
                        "doc_sha": clean_sha,
                        "ambiguous_matches": [doc.doc_sha for doc in matches],
                    },
                )
            target = matches[0]

        full_sha = target.doc_sha
        related_shas = set(store.find_related_doc_shas(full_sha)) | {full_sha}
        new_epoch = store.mark_revoked(full_sha, revoked_at=revoked_at)
        remaining_active_docs = store.list_documents(include_revoked=False)

    # Determine unique scan roots
    scan_roots: list[Path] = []
    if runs_dir is not None:
        resolved_runs = Path(runs_dir).expanduser().resolve()
        if resolved_runs.is_dir():
            scan_roots.append(resolved_runs)
    default_runs = store_root / "runs"
    if default_runs.is_dir():
        resolved_default = default_runs.resolve()
        if resolved_default not in scan_roots:
            scan_roots.append(resolved_default)

    invalidated_manifests: list[str] = []
    invalidated_receipts: list[str] = []
    removed_skill_cards: list[str] = []
    skipped_symlinks: list[str] = []
    rebuild_entries: list[dict[str, Any]] = []
    visited_files: set[Path] = set()

    for root in scan_roots:
        for dirpath, dirnames, filenames in os.walk(str(root), followlinks=False):
            current_dir = Path(dirpath)
            safe_dirs: list[str] = []
            for dname in sorted(dirnames):
                sub = current_dir / dname
                if sub.is_symlink():
                    if not _is_within_root(sub, root):
                        skipped_symlinks.append(str(sub))
                    continue
                safe_dirs.append(dname)
            dirnames[:] = safe_dirs

            for fname in sorted(filenames):
                if fname not in _ARTIFACT_NAMES:
                    continue
                candidate = current_dir / fname
                if candidate.is_symlink():
                    if not _is_within_root(candidate, root):
                        skipped_symlinks.append(str(candidate))
                        continue
                elif not _is_within_root(candidate, root):
                    skipped_symlinks.append(str(candidate))
                    continue

                resolved_file = candidate.resolve()
                if resolved_file in visited_files:
                    continue
                visited_files.add(resolved_file)

                try:
                    raw_text = resolved_file.read_text(encoding="utf-8")
                    payload = json.loads(raw_text)
                except (OSError, ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(payload, dict):
                    continue

                cited_shas = _extract_source_shas(payload)
                matched_shas = cited_shas & related_shas
                if not matched_shas:
                    continue

                existing_revoked = payload.get("revoked_doc_shas")
                revoked_list: list[str] = (
                    [str(s) for s in existing_revoked if isinstance(s, str)]
                    if isinstance(existing_revoked, list)
                    else []
                )
                for msha in sorted(matched_shas):
                    if msha not in revoked_list:
                        revoked_list.append(msha)

                if fname == "consolidation_manifest.json":
                    card_removals = _remove_revoked_skill_cards(
                        resolved_file, payload, matched_shas, skipped_symlinks
                    )
                    for removed_card in card_removals:
                        if removed_card not in removed_skill_cards:
                            removed_skill_cards.append(removed_card)

                payload["status"] = "revoked_pending_rebuild"
                payload["revoked_doc_shas"] = revoked_list
                payload["revoked_at"] = revoked_at
                if reason:
                    payload["revocation_reason"] = reason

                _atomic_write_json(resolved_file, payload, mode=0o600)

                if fname == "consolidation_manifest.json":
                    invalidated_manifests.append(str(resolved_file))
                    artifact_kind = "consolidation_manifest"
                elif fname == "acl_filter_report.json":
                    invalidated_receipts.append(str(resolved_file))
                    artifact_kind = "acl_filter_report"
                else:
                    invalidated_receipts.append(str(resolved_file))
                    artifact_kind = "receipt"

                mode_for_entry, scope_for_entry, _ = _extract_rebuild_params(
                    resolved_file, payload
                )
                eligible_remaining = 0
                for doc in remaining_active_docs:
                    try:
                        ok, _ = check_weight_eligibility(
                            classification=doc.classification,
                            acl_scope=doc.acl_scope,
                            weight_eligible=doc.weight_eligible,
                            mode=mode_for_entry,
                            target_acl_scope=scope_for_entry,
                        )
                    except ActuatorRefusal:
                        ok = False
                    if ok:
                        eligible_remaining += 1

                rebuild_entries.append(
                    {
                        "artifact_path": str(resolved_file),
                        "artifact_kind": artifact_kind,
                        "mode": mode_for_entry,
                        "target_acl_scope": scope_for_entry,
                        "remaining_eligible_docs": eligible_remaining,
                        "rebuild_command": _build_rebuild_command(
                            store_root, resolved_file, payload
                        ),
                    }
                )

    remaining_eligible_default = sum(
        1
        for doc in remaining_active_docs
        if check_weight_eligibility(
            classification=doc.classification,
            acl_scope=doc.acl_scope,
            weight_eligible=doc.weight_eligible,
            mode="brightendata",
            target_acl_scope=DEFAULT_TARGET_ACL_SCOPE,
        )[0]
    )

    revocations_dir = _ensure_secure_dir(store_root / "revocations")
    revocation_record_path = revocations_dir / f"{full_sha}.json"
    rebuild_plan_path = revocations_dir / "rebuild_plan.json"

    revocation_record = {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "doc_sha": full_sha,
        "doc_id": target.doc_id,
        "acl_scope": target.acl_scope,
        "classification": target.classification,
        "reason": reason,
        "revoked_at": revoked_at,
        "corpus_epoch": new_epoch,
        "invalidated_manifests": invalidated_manifests,
        "invalidated_receipts": invalidated_receipts,
        "removed_skill_cards": removed_skill_cards,
        "skipped_symlinks": skipped_symlinks,
    }
    _atomic_write_json(revocation_record_path, revocation_record, mode=0o600)

    # Merge any prior pending rebuild entries with newly invalidated ones
    merged_entries: dict[str, dict[str, Any]] = {}
    if rebuild_plan_path.is_file():
        try:
            prior = json.loads(rebuild_plan_path.read_text(encoding="utf-8"))
            if isinstance(prior, Mapping) and isinstance(prior.get("invalidated_artifacts"), list):
                for entry in prior["invalidated_artifacts"]:
                    if isinstance(entry, Mapping) and isinstance(entry.get("artifact_path"), str):
                        merged_entries[entry["artifact_path"]] = dict(entry)
        except (OSError, ValueError, UnicodeDecodeError):
            pass
    for entry in rebuild_entries:
        merged_entries[entry["artifact_path"]] = entry

    default_rebuild_cmd = (
        "actuator company-brain consolidate "
        f"--store {shlex.quote(str(store_root))} "
        f"--out {shlex.quote(str(store_root / 'rebuild'))} "
        "--mode brightendata "
        f"--acl-scope {DEFAULT_TARGET_ACL_SCOPE}"
    )

    rebuild_plan = {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "updated_at": revoked_at,
        "store_dir": str(store_root),
        "latest_revoked_doc_sha": full_sha,
        "corpus_epoch": new_epoch,
        "remaining_active_docs": len(remaining_active_docs),
        "remaining_eligible_docs": remaining_eligible_default,
        "invalidated_artifacts": list(merged_entries.values()),
        "rebuild_command": (
            rebuild_entries[0]["rebuild_command"] if rebuild_entries else default_rebuild_cmd
        ),
    }
    _atomic_write_json(rebuild_plan_path, rebuild_plan, mode=0o600)

    return {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "doc_sha": full_sha,
        "doc_id": target.doc_id,
        "acl_scope": target.acl_scope,
        "classification": target.classification,
        "reason": reason,
        "revoked_at": revoked_at,
        "corpus_epoch": new_epoch,
        "invalidated_manifests": invalidated_manifests,
        "invalidated_receipts": invalidated_receipts,
        "removed_skill_cards": removed_skill_cards,
        "skipped_symlinks": skipped_symlinks,
        "remaining_active_docs": len(remaining_active_docs),
        "remaining_eligible_docs": remaining_eligible_default,
        "revocation_record_path": str(revocation_record_path),
        "rebuild_plan_path": str(rebuild_plan_path),
    }
