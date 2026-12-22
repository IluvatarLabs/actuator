"""Document revocation, artifact invalidation, row purging, and rebuild scheduling.

Pure Apache-2.0 stdlib module implementing ``revoke_document(store_dir, doc_sha)``: marks
the document revoked in SQLite (with tombstones), bumps ``corpus_epoch``, purges revoked rows
from ``consolidation_rows.jsonl`` and ACL-filtered JSONL files atomically, deletes revoked
skill cards, marks manifests/receipts ``"revoked_pending_rebuild"`` so downstream SKALD
refuses stale cards, and writes ``0600`` revocation and rebuild schedule records.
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
    _ensure_secure_dir,
    _is_within_root,
    _normalize_acl_scope_alias,
    _utc_now_iso,
    check_weight_eligibility,
    validate_acl_scope,
    validate_mode,
)
from actuator.company_brain.store import BrainDocument, CompanyBrainStore
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, atomic_write_text, iter_jsonl_lines

__all__ = ["revoke_document"]

_SHA_INPUT_RE = re.compile(r"^[0-9a-f]{12,64}$")
_ARTIFACT_NAMES = frozenset(
    {"consolidation_manifest.json", "receipt.json", "acl_filter_report.json"}
)


def _extract_source_shas(payload: Mapping[str, Any]) -> set[str]:
    boxes: list[Mapping[str, Any]] = [payload]
    boxes.extend(
        v
        for k in ("company_brain", "provenance", "consolidation")
        if isinstance((v := payload.get(k)), Mapping)
    )
    for step in (
        payload.get("pipeline_steps") if isinstance(payload.get("pipeline_steps"), list) else ()
    ):
        if isinstance(step, Mapping):
            boxes.append(step)
            m = step.get("metrics")
            if isinstance(m, Mapping):
                boxes.append(m)
    return {
        e.strip().lower()
        for b in boxes
        if isinstance((r := b.get("source_doc_shas")), list)
        for e in r
        if isinstance(e, str) and e.strip()
    }


def _extract_rebuild_params(
    artifact_path: Path, payload: Mapping[str, Any]
) -> tuple[str, str, str]:
    cb = payload.get("company_brain") if isinstance(payload.get("company_brain"), Mapping) else {}
    step_m: Mapping[str, Any] = next(
        (
            s["metrics"]
            for s in (payload.get("pipeline_steps") or ())
            if isinstance(s, Mapping)
            and s.get("kind") in ("company_brain", "acl_filter")
            and isinstance(s.get("metrics"), Mapping)
        ),
        {},
    )
    try:
        mode = validate_mode(
            str(cb.get("mode") or step_m.get("mode") or payload.get("mode") or "brightendata")
        )
    except ActuatorRefusal:
        mode = "brightendata"
    raw_scope = (
        cb.get("target_acl_scope")
        or cb.get("acl_scope")
        or step_m.get("target_acl_scope")
        or step_m.get("acl_scope")
        or payload.get("target_acl_scope")
        or payload.get("acl_scope")
        or DEFAULT_TARGET_ACL_SCOPE
    )
    try:
        scope = validate_acl_scope(_normalize_acl_scope_alias(str(raw_scope)))
    except ActuatorRefusal:
        scope = DEFAULT_TARGET_ACL_SCOPE
    out_dir = str(
        cb.get("out_dir") or step_m.get("out_dir") or payload.get("out_dir") or artifact_path.parent
    ).strip()
    return mode, scope, out_dir or str(artifact_path.parent)


def _rebuild_cmd(store_root: Path, mode: str, scope: str, out_dir: str) -> str:
    return (
        f"actuator company-brain consolidate --store {shlex.quote(str(store_root))} --out "
        f"{shlex.quote(out_dir)} --mode {shlex.quote(mode)} --acl-scope {shlex.quote(scope)}"
    )


def _resolve_card_ref(raw_ref: str, manifest_dir: Path, cards_dir: Path) -> Path:
    ref = Path(raw_ref)
    if ref.is_absolute():
        return ref
    return (
        (manifest_dir / ref)
        if raw_ref.replace("\\", "/").startswith("skill_cards/")
        else (cards_dir / ref)
    )


def _has_symlink_within_root(candidate: Path, resolved_root: Path) -> bool:
    if candidate.is_symlink():
        return True
    try:
        rel = candidate.relative_to(resolved_root)
    except ValueError:
        return False
    walk = resolved_root
    for part in rel.parts:
        if part in ("", "."):
            continue
        if part == "..":
            return True
        walk = walk / part
        if walk.is_symlink():
            return True
    return False


def _remove_revoked_skill_cards(
    manifest_path: Path, payload: dict[str, Any], revoked_shas: set[str], skipped: list[str]
) -> list[str]:
    manifest_dir = manifest_path.parent
    cards_dir = manifest_path.parent / "skill_cards"
    if cards_dir.is_symlink():
        if not _is_within_root(cards_dir, manifest_dir):
            skipped.append(str(cards_dir))
        return []
    if not cards_dir.is_dir() or not _is_within_root(cards_dir, manifest_dir):
        return []

    resolved_cards = cards_dir.resolve(strict=True)
    suffixes = tuple(f"-{sha[:8]}.md" for sha in revoked_shas)
    candidates = [p for p in sorted(cards_dir.iterdir()) if p.name.endswith(suffixes)]
    raw_cp = payload.get("skill_card_paths")
    if isinstance(raw_cp, Mapping):
        for rsha in revoked_shas:
            val = raw_cp.get(rsha)
            refs = [val] if isinstance(val, str) else (val if isinstance(val, list) else [])
            candidates.extend(
                _resolve_card_ref(r.strip(), manifest_dir, cards_dir)
                for r in refs
                if isinstance(r, str) and r.strip()
            )
    for key in ("skill_card_paths", "skill_cards"):
        lst = payload.get(key)
        if isinstance(lst, list):
            candidates.extend(
                _resolve_card_ref(it.strip(), manifest_dir, cards_dir)
                for it in lst
                if isinstance(it, str) and it.strip() and Path(it.strip()).name.endswith(suffixes)
            )

    removed = []
    seen = set()
    for cand in candidates:
        if _has_symlink_within_root(cand, resolved_cards):
            if not _is_within_root(cand, resolved_cards):
                skipped.append(str(cand))
            continue
        if not cand.is_file() or cand.suffix.lower() != ".md":
            continue
        try:
            res = cand.resolve(strict=True)
            if res != resolved_cards and resolved_cards in res.parents and res not in seen:
                seen.add(res)
                res.unlink()
                removed.append(str(res))
        except OSError:
            continue

    if removed:
        rem_set = set(removed)
        for key in ("skill_cards", "skill_card_paths"):
            lst = payload.get(key)
            if isinstance(lst, list):
                payload[key] = [
                    it
                    for it in lst
                    if not (
                        isinstance(it, str)
                        and str(_resolve_card_ref(it, manifest_dir, cards_dir).resolve()) in rem_set
                    )
                ]
        if isinstance(raw_cp, Mapping):
            payload["skill_card_paths"] = {
                str(k): v for k, v in raw_cp.items() if str(k).strip().lower() not in revoked_shas
            }
        prev = (
            [str(p) for p in payload.get("removed_skill_cards", ()) if isinstance(p, str)]
            if isinstance(payload.get("removed_skill_cards"), list)
            else []
        )
        payload["removed_skill_cards"] = prev + [r for r in removed if r not in prev]
    return removed


def _purge_revoked_jsonl_rows(
    artifact_file: Path,
    payload: dict[str, Any],
    revoked_shas: set[str],
    revoked_ids: set[str],
    skipped: list[str],
) -> tuple[int, list[str]]:
    parent = artifact_file.parent
    res_parent = parent.resolve(strict=True)
    candidates: list[Path] = []
    if artifact_file.name == "consolidation_manifest.json":
        candidates.append(parent / "consolidation_rows.jsonl")
        rp = payload.get("rows_path")
        if isinstance(rp, str) and rp.strip():
            candidates.append(Path(rp.strip()))
    else:
        if artifact_file.name == "acl_filter_report.json":
            op = payload.get("out_path")
            if (isinstance(op, str)) and (op.strip()):
                candidates.append(Path(op.strip()))

    purged_total = 0
    purged_files = []
    seen = set()
    for cand in candidates:
        if not cand.exists() and not cand.is_symlink():
            continue
        if _has_symlink_within_root(cand, res_parent) or not _is_within_root(cand, res_parent):
            if cand.is_symlink() or not _is_within_root(cand, res_parent):
                skipped.append(str(cand))
            continue
        if not cand.is_file() or cand.suffix.lower() != ".jsonl":
            continue
        try:
            res_jsonl = cand.resolve(strict=True)
        except OSError:
            continue
        if res_jsonl in seen or not _is_within_root(res_jsonl, res_parent):
            continue
        seen.add(res_jsonl)
        kept = []
        removed_here = 0
        try:
            for line in iter_jsonl_lines(res_jsonl):
                try:
                    row = json.loads(line)
                except ValueError:
                    removed_here += 1
                    continue
                if not isinstance(row, Mapping):
                    removed_here += 1
                elif (str(row.get("doc_sha") or "").strip().lower() in revoked_shas) or (
                    str(row.get("doc_id") or "").strip() in revoked_ids
                ):
                    removed_here += 1
                else:
                    kept.append(line)
        except (OSError, UnicodeDecodeError):
            continue
        if removed_here > 0:
            atomic_write_text(
                res_jsonl, ("\n".join(kept) + "\n") if kept else "", mode=0o600, dir_mode=0o700
            )
            purged_total += removed_here
            purged_files.append(str(res_jsonl))

    if purged_total > 0:
        payload["purged_rows_count"] = int(payload.get("purged_rows_count") or 0) + purged_total
        prev = (
            [str(p) for p in payload.get("purged_rows_files", ()) if isinstance(p, str)]
            if isinstance(payload.get("purged_rows_files"), list)
            else []
        )
        payload["purged_rows_files"] = prev + [pf for pf in purged_files if pf not in prev]
    return purged_total, purged_files


def _resolve_target_doc(store: CompanyBrainStore, clean_sha: str) -> BrainDocument:
    if len(clean_sha) == 64:
        target = store.get_document(clean_sha)
        if target is None:
            raise ActuatorRefusal(
                f"Document {clean_sha!r} not found in company brain store.", code="doc_not_found"
            )
        return target
    matches = store.find_by_sha_prefix(clean_sha)
    if not matches:
        raise ActuatorRefusal(
            f"No document matching SHA prefix {clean_sha!r} found.", code="doc_not_found"
        )
    if len(matches) > 1:
        raise ActuatorRefusal(
            f"Ambiguous SHA prefix {clean_sha!r} matched {len(matches)} documents.",
            code="doc_not_found",
        )
    return matches[0]


def _scan_and_invalidate(
    scan_roots: list[Path],
    store_root: Path,
    related_shas: set[str],
    revoked_ids: set[str],
    remaining_active: list[BrainDocument],
    revoked_at: str,
    reason: str,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "invalidated_manifests": [],
        "invalidated_receipts": [],
        "removed_skill_cards": [],
        "purged_rows_files": [],
        "purged_rows_count": 0,
        "skipped_symlinks": [],
        "rebuild_entries": [],
    }
    visited: set[Path] = set()
    for root in scan_roots:
        for dirpath, dirnames, filenames in os.walk(str(root), followlinks=False):
            cur = Path(dirpath)
            safe_dirs = []
            for dname in sorted(dirnames):
                sub = cur / dname
                if sub.is_symlink():
                    if not _is_within_root(sub, root):
                        state["skipped_symlinks"].append(str(sub))
                else:
                    safe_dirs.append(dname)
            dirnames[:] = safe_dirs
            for fname in sorted(filenames):
                if fname not in _ARTIFACT_NAMES:
                    continue
                cand = cur / fname
                if not _is_within_root(cand, root):
                    state["skipped_symlinks"].append(str(cand))
                    continue
                res = cand.resolve()
                if res in visited:
                    continue
                visited.add(res)
                try:
                    payload = json.loads(res.read_text(encoding="utf-8"))
                except (OSError, ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(payload, dict):
                    continue
                matched = _extract_source_shas(payload) & related_shas
                if not (matched):
                    continue

                prev_rev = (
                    [str(s) for s in payload.get("revoked_doc_shas", ()) if isinstance(s, str)]
                    if isinstance(payload.get("revoked_doc_shas"), list)
                    else []
                )
                payload["revoked_doc_shas"] = prev_rev + [
                    s for s in sorted(matched) if s not in prev_rev
                ]
                if fname == "consolidation_manifest.json":
                    state["removed_skill_cards"].extend(
                        r
                        for r in _remove_revoked_skill_cards(
                            res, payload, matched, state["skipped_symlinks"]
                        )
                        if r not in state["removed_skill_cards"]
                    )
                cnt, pfiles = _purge_revoked_jsonl_rows(
                    res, payload, matched, revoked_ids, state["skipped_symlinks"]
                )
                state["purged_rows_count"] += cnt
                state["purged_rows_files"].extend(
                    pf for pf in pfiles if pf not in state["purged_rows_files"]
                )
                payload.update({"status": "revoked_pending_rebuild", "revoked_at": revoked_at})
                if reason:
                    payload["revocation_reason"] = reason
                atomic_write_json(
                    res, payload, indent=2, sort_keys=True, mode=0o600, dir_mode=0o700
                )

                if fname == "consolidation_manifest.json":
                    state["invalidated_manifests"].append(str(res))
                    kind = "consolidation_manifest"
                else:
                    state["invalidated_receipts"].append(str(res))
                    kind = "acl_filter_report" if fname == "acl_filter_report.json" else "receipt"
                mode_e, scope_e, out_e = _extract_rebuild_params(res, payload)
                elig = sum(
                    1
                    for d in remaining_active
                    if check_weight_eligibility(
                        classification=d.classification,
                        acl_scope=d.acl_scope,
                        weight_eligible=d.weight_eligible,
                        mode=mode_e,
                        target_acl_scope=scope_e,
                    )[0]
                )
                state["rebuild_entries"].append(
                    {
                        "artifact_path": str(res),
                        "artifact_kind": kind,
                        "mode": mode_e,
                        "target_acl_scope": scope_e,
                        "remaining_eligible_docs": elig,
                        "rebuild_command": _rebuild_cmd(store_root, mode_e, scope_e, out_e),
                    }
                )
    return state


def revoke_document(
    store_dir: str | Path, doc_sha: str, *, runs_dir: str | Path | None = None, reason: str = ""
) -> dict[str, Any]:
    """Revoke a document by SHA-256 (or unique >=12-char hex prefix) and invalidate derivatives."""
    if not isinstance(doc_sha, str) or not _SHA_INPUT_RE.fullmatch(doc_sha.strip().lower()):
        raise ActuatorRefusal(
            f"Invalid doc_sha {doc_sha!r}; expected 12 to 64 lowercase hex characters.",
            code="doc_not_found",
        )
    store_root = Path(store_dir).expanduser().resolve()
    if not (store_root / "brain.sqlite3").is_file():
        raise ActuatorRefusal(
            f"Company brain store not found at {store_root}.", code="doc_not_found"
        )

    revoked_at = _utc_now_iso()
    with CompanyBrainStore(store_root) as store:
        target = _resolve_target_doc(store, doc_sha.strip().lower())
        full_sha = target.doc_sha
        related_shas = set(store.find_related_doc_shas(full_sha)) | {full_sha}
        new_epoch = store.mark_revoked(full_sha, revoked_at=revoked_at)
        remaining_active = store.list_documents(include_revoked=False)

    scan_roots: list[Path] = []
    for cand_dir in (runs_dir, store_root / "runs"):
        if cand_dir is not None:
            res = Path(cand_dir).expanduser().resolve()
            if (res.is_dir()) and (res not in scan_roots):
                scan_roots.append(res)
    stats = _scan_and_invalidate(
        scan_roots,
        store_root,
        related_shas,
        {target.doc_id} if target.doc_id else set(),
        remaining_active,
        revoked_at,
        reason,
    )
    rem_elig = sum(
        1
        for d in remaining_active
        if check_weight_eligibility(
            classification=d.classification,
            acl_scope=d.acl_scope,
            weight_eligible=d.weight_eligible,
            mode="brightendata",
            target_acl_scope=DEFAULT_TARGET_ACL_SCOPE,
        )[0]
    )

    rev_dir = _ensure_secure_dir(store_root / "revocations")
    rev_path = rev_dir / f"{full_sha}.json"
    plan_path = rev_dir / "rebuild_plan.json"
    record = {
        "schema_version": COMPANY_BRAIN_SCHEMA,
        "doc_sha": full_sha,
        "doc_id": target.doc_id,
        "acl_scope": target.acl_scope,
        "classification": target.classification,
        "reason": reason,
        "revoked_at": revoked_at,
        "corpus_epoch": new_epoch,
        "invalidated_manifests": stats["invalidated_manifests"],
        "invalidated_receipts": stats["invalidated_receipts"],
        "removed_skill_cards": stats["removed_skill_cards"],
        "purged_rows_count": stats["purged_rows_count"],
        "purged_rows_files": stats["purged_rows_files"],
        "skipped_symlinks": stats["skipped_symlinks"],
    }
    atomic_write_json(rev_path, record, indent=2, sort_keys=True, mode=0o600, dir_mode=0o700)

    merged: dict[str, dict[str, Any]] = {}
    if plan_path.is_file():
        try:
            prior = json.loads(plan_path.read_text(encoding="utf-8"))
            if isinstance(prior, Mapping) and isinstance(prior.get("invalidated_artifacts"), list):
                merged = {
                    e["artifact_path"]: dict(e)
                    for e in prior["invalidated_artifacts"]
                    if isinstance(e, Mapping) and isinstance(e.get("artifact_path"), str)
                }
        except (OSError, ValueError, UnicodeDecodeError):
            pass
    for entry in stats["rebuild_entries"]:
        merged[entry["artifact_path"]] = entry
    default_cmd = _rebuild_cmd(
        store_root, "brightendata", DEFAULT_TARGET_ACL_SCOPE, str(store_root / "rebuild")
    )
    atomic_write_json(
        plan_path,
        {
            "schema_version": COMPANY_BRAIN_SCHEMA,
            "updated_at": revoked_at,
            "store_dir": str(store_root),
            "latest_revoked_doc_sha": full_sha,
            "corpus_epoch": new_epoch,
            "remaining_active_docs": len(remaining_active),
            "remaining_eligible_docs": rem_elig,
            "invalidated_artifacts": list(merged.values()),
            "rebuild_command": stats["rebuild_entries"][0]["rebuild_command"]
            if stats["rebuild_entries"]
            else default_cmd,
        },
        indent=2,
        sort_keys=True,
        mode=0o600,
        dir_mode=0o700,
    )
    return {
        **record,
        "remaining_active_docs": len(remaining_active),
        "remaining_eligible_docs": rem_elig,
        "revocation_record_path": str(rev_path),
        "rebuild_plan_path": str(plan_path),
    }
