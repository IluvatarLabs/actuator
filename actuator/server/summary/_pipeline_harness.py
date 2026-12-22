# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Harness patch and bundle integrity verification, digest sealing, and artifact inspection."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

from actuator.server.summary._verdict import _MAX_DIFF_BYTES, _read_json_file

_LINK_REPARSE_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)
_UNSEALED_PATCH_REASON = (
    "This harness patch was created without per-file SHA-256 digests and cannot be "
    "downloaded as a verified archive."
)


def _is_symlink_stat(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS


def _sha256_regular_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _scan_harness_patch_files(
    patch_dir: Path, resolved_patch: Path, problems: list[str]
) -> dict[str, dict[str, Any]]:
    from actuator.eval.harness_verdict import validate_artifact_relpath

    files_by_rel: dict[str, dict[str, Any]] = {}
    pending: list[tuple[Path, str]] = [(patch_dir, "")]
    while pending:
        folder, prefix = pending.pop()
        try:
            with os.scandir(folder) as entries:
                names = sorted(entry.name for entry in entries)
        except OSError as exc:
            problems.append(f"Could not scan harness_patch/{prefix}: {exc.strerror or exc}")
            continue
        for entry_name in names:
            entry_path = folder / entry_name
            rel_posix = f"{prefix}{entry_name}"
            posix, path_err = validate_artifact_relpath(rel_posix, label="harness_patch")
            if path_err is not None or posix is None:
                problems.append(path_err or f"Invalid harness_patch path: {rel_posix!r}")
                continue
            try:
                entry_st = os.lstat(entry_path)
            except OSError as exc:
                problems.append(f"Could not stat harness_patch/{rel_posix}: {exc.strerror or exc}")
                continue
            if _is_symlink_stat(entry_st):
                problems.append(f"Symlink not allowed inside harness_patch: {rel_posix}")
            elif stat.S_ISDIR(entry_st.st_mode):
                pending.append((entry_path, f"{rel_posix}/"))
            elif stat.S_ISREG(entry_st.st_mode):
                try:
                    resolved_entry = entry_path.resolve(strict=True)
                except OSError as exc:
                    problems.append(
                        f"Could not resolve harness_patch/{rel_posix}: {exc.strerror or exc}"
                    )
                    continue
                if not resolved_entry.is_relative_to(resolved_patch):
                    problems.append(f"harness_patch file escapes patch directory: {rel_posix}")
                    continue
                try:
                    sha_hex = _sha256_regular_file(entry_path)
                except OSError as exc:
                    problems.append(
                        f"Could not read harness_patch/{rel_posix}: {exc.strerror or exc}"
                    )
                    continue
                files_by_rel[rel_posix] = {
                    "path": rel_posix,
                    "size_bytes": int(entry_st.st_size),
                    "sha256": sha_hex,
                }
            else:
                problems.append(f"Non-regular file not allowed inside harness_patch: {rel_posix}")
    return files_by_rel


def _check_patch_receipt_evidence(
    report: Path, resolved_patch: Path, files_by_rel: dict[str, dict[str, Any]], problems: list[str]
) -> tuple[bool, set[str]]:
    receipt_doc = _read_json_file(report / "receipt.json")
    if not isinstance(receipt_doc, dict):
        return False, set()
    receipt_covered: set[str] = set()
    try:
        from actuator.audit.receipt import _evidence_bundles

        for bundle in _evidence_bundles(receipt_doc):
            if isinstance(bundle, str):
                problems.append(f"Malformed receipt evidence: {bundle}")
                continue
            for art in (*([bundle.run_record] if bundle.run_record else []), *bundle.artifacts):
                art_target = (report / art.path).resolve(strict=False)
                if not art_target.is_relative_to(resolved_patch):
                    continue
                rel_in_patch = art_target.relative_to(resolved_patch).as_posix()
                expected_sha = str(art.sha256).removeprefix("sha256:")
                found_entry = files_by_rel.get(rel_in_patch)
                if found_entry is None:
                    problems.append(f"Missing harness_patch evidence file: {rel_in_patch}")
                elif found_entry["sha256"] != expected_sha:
                    problems.append(
                        (
                            f"SHA256 mismatch for harness_patch/{rel_in_patch}: expected "
                            f"{expected_sha}, got {found_entry['sha256']}"
                        )
                    )
                else:
                    receipt_covered.add(rel_in_patch)
    except Exception as exc:
        problems.append(f"Could not verify harness_patch receipt evidence: {exc}")
    return True, receipt_covered


def _check_patch_manifests(
    patch_dir: Path, files_by_rel: dict[str, dict[str, Any]], problems: list[str]
) -> tuple[list[str], set[str]]:
    from actuator.eval.harness_verdict import validate_artifact_relpath

    meta_names = ("manifest.json", "patch_metadata.json")
    manifest_meta_names: list[str] = []
    meta_files_covered: set[str] = set()
    for meta_name in meta_names:
        if meta_name not in files_by_rel:
            continue
        meta_doc = _read_json_file(patch_dir / meta_name)
        if not isinstance(meta_doc, dict) or "files" not in meta_doc:
            continue
        raw_files = meta_doc.get("files")
        if not isinstance(raw_files, dict):
            problems.append(f"{meta_name} 'files' entry must be a JSON object.")
            continue
        manifest_meta_names.append(meta_name)
        for rel_key, spec in sorted(raw_files.items()):
            posix, path_err = validate_artifact_relpath(
                rel_key, forbidden_names=meta_names, label=f"harness_patch {meta_name}"
            )
            if path_err is not None or posix is None:
                problems.append(path_err or f"Invalid harness_patch {meta_name} path: {rel_key!r}")
                continue
            expected_sha = (
                spec.get("sha256")
                if isinstance(spec, dict)
                else (spec if isinstance(spec, str) else None)
            )
            if not isinstance(expected_sha, str) or not expected_sha.strip():
                problems.append(f"Missing SHA256 digest in {meta_name} for {rel_key}")
                continue
            found_entry = files_by_rel.get(rel_key)
            if found_entry is None:
                problems.append(f"Missing harness_patch file listed in {meta_name}: {rel_key}")
                continue
            expected_clean = expected_sha.strip().removeprefix("sha256:")
            if found_entry["sha256"] != expected_clean:
                problems.append(
                    (
                        f"SHA256 mismatch for harness_patch/{rel_key}: expected "
                        f"{expected_clean}, got {found_entry['sha256']}"
                    )
                )
            expected_bytes = spec.get("bytes") if isinstance(spec, dict) else None
            if (
                isinstance(expected_bytes, int)
                and not isinstance(expected_bytes, bool)
                and found_entry["size_bytes"] != expected_bytes
            ):
                problems.append(
                    (
                        f"Size mismatch for harness_patch/{rel_key}: expected {expected_bytes}"
                        f" bytes, got {found_entry['size_bytes']}"
                    )
                )
            meta_files_covered.add(rel_key)
    return manifest_meta_names, meta_files_covered


def _inspect_harness_patch_dir(
    report: Path, patch_dir: Path
) -> tuple[bool, bool, list[str], list[dict[str, Any]], set[str]]:
    """Inspect a standalone ``harness_patch`` directory for tamper/escape and SHA-256 sealing."""
    try:
        patch_st = os.lstat(patch_dir)
    except OSError:
        return False, False, [f"Missing harness_patch directory: {patch_dir}."], [], set()
    if _is_symlink_stat(patch_st):
        return (
            False,
            False,
            [f"harness_patch directory cannot be a symlink: {patch_dir}."],
            [],
            set(),
        )
    if not stat.S_ISDIR(patch_st.st_mode):
        return False, False, [f"harness_patch path is not a directory: {patch_dir}."], [], set()
    resolved_report = report.resolve()
    resolved_patch = patch_dir.resolve()
    if not resolved_patch.is_relative_to(resolved_report):
        return False, False, [f"harness_patch directory escapes run folder {report}."], [], set()

    problems: list[str] = []
    files_by_rel = _scan_harness_patch_files(patch_dir, resolved_patch, problems)
    if not files_by_rel and not problems:
        problems.append("harness_patch directory holds no files.")

    has_receipt, receipt_covered = _check_patch_receipt_evidence(
        report, resolved_patch, files_by_rel, problems
    )
    manifest_meta_names, meta_files_covered = _check_patch_manifests(
        patch_dir, files_by_rel, problems
    )
    meta_names = ("manifest.json", "patch_metadata.json")

    if has_receipt:
        sealed_meta = {m for m in meta_names if m in files_by_rel and m in receipt_covered}
    elif len(manifest_meta_names) == 1:
        sealed_meta = {manifest_meta_names[0]}
    else:
        sealed_meta = set()

    content_files = set(files_by_rel) - sealed_meta
    archive_sealed = False
    if manifest_meta_names:
        problems.extend(
            f"Unmanifested extra file in harness_patch: {extra}"
            for extra in sorted(content_files - meta_files_covered)
        )
        if (
            has_receipt
            and not any(m in receipt_covered for m in manifest_meta_names)
            and not (content_files <= receipt_covered)
        ):
            problems.append(
                (
                    "This harness patch manifest is not sealed in receipt.json evidence and "
                    "cannot be verified."
                )
            )
        archive_sealed = not problems
    elif files_by_rel:
        if has_receipt:
            problems.extend(
                f"Unmanifested extra file in harness_patch: {m}"
                for m in sorted(m for m in meta_names if m in files_by_rel and m not in sealed_meta)
            )
        if content_files and not (content_files & receipt_covered):
            archive_sealed = False
        else:
            problems.extend(
                f"Unmanifested extra file in harness_patch: {extra}"
                for extra in sorted(set(files_by_rel) - receipt_covered)
            )
            archive_sealed = not problems

    verified_ok = not problems
    if not verified_ok:
        sorted_files: list[dict[str, Any]] = []
    elif archive_sealed:
        sorted_files = [files_by_rel[k] for k in sorted(files_by_rel)]
    else:
        sorted_files = [
            {"path": k, "size_bytes": files_by_rel[k]["size_bytes"], "sha256": ""}
            for k in sorted(files_by_rel)
        ]
    return verified_ok, archive_sealed, problems, sorted_files, sealed_meta


def verify_harness_patch_dir(
    report: Path, patch_dir: Path
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Verify a standalone ``harness_patch`` directory for sealed archive download."""
    verified_ok, archive_sealed, problems, sorted_files, _ = _inspect_harness_patch_dir(
        report, patch_dir
    )
    if not verified_ok:
        return False, problems, []
    if not archive_sealed:
        return False, [_UNSEALED_PATCH_REASON], []
    return True, [], sorted_files


def _dir_size_bytes(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        if not path.is_symlink() and path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return total


def _read_bounded_text(path: Path, max_bytes: int = _MAX_DIFF_BYTES) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", "replace")
    return raw[:max_bytes].decode("utf-8", "replace") + "\n... (diff truncated)\n"


def _reasoning_pair(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "effort": raw.get("effort") if isinstance(raw.get("effort"), str) else None,
        "thinking": raw.get("thinking") if isinstance(raw.get("thinking"), bool) else None,
    }


def _trained_reasoning(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    raw = manifest.get("trained_reasoning") if isinstance(manifest, dict) else None
    if not isinstance(raw, dict):
        return None
    out = _reasoning_pair(raw)
    mixed = raw.get("mixed")
    if isinstance(mixed, list) and len(mixed) > 1:
        out["mixed"] = [_reasoning_pair(m) for m in mixed if isinstance(m, dict)]
    return out


def _reasoning_warning(manifest: dict[str, Any] | None) -> str | None:
    summary = manifest.get("verdict_summary") if isinstance(manifest, dict) else None
    warning = summary.get("reasoning_warning") if isinstance(summary, dict) else None
    return warning if isinstance(warning, str) and warning.strip() else None


def _collect_bundle_files(
    bundle_dir: Path, bundle_manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    raw_files = bundle_manifest.get("files")
    if not isinstance(raw_files, dict):
        return []
    out: list[dict[str, Any]] = []
    for rel_path, meta in sorted(raw_files.items()):
        if not isinstance(rel_path, str):
            continue
        sha_val = meta.get("sha256") if isinstance(meta, dict) else None
        bytes_val = meta.get("bytes") if isinstance(meta, dict) else None
        if not isinstance(bytes_val, int) or isinstance(bytes_val, bool):
            target = bundle_dir / rel_path
            try:
                bytes_val = target.stat().st_size if target.is_file() else 0
            except OSError:
                bytes_val = 0
        out.append(
            {
                "path": rel_path,
                "size_bytes": int(bytes_val),
                "sha256": str(sha_val) if isinstance(sha_val, str) else "",
            }
        )
    return out


def _resolve_patch_meta_diff(
    patch_dir: Path | None, has_bundle_dir: bool, sealed_meta: set[str]
) -> tuple[dict[str, Any], str, list[str]]:
    patch_meta: dict[str, Any] = {}
    if patch_dir is not None and not patch_dir.is_symlink():
        meta_order = (
            ("patch_metadata.json", "manifest.json")
            if has_bundle_dir
            else ("manifest.json", "patch_metadata.json")
        )
        for meta_name in meta_order:
            if not has_bundle_dir and sealed_meta and meta_name not in sealed_meta:
                continue
            candidate = _read_json_file(patch_dir / meta_name)
            if isinstance(candidate, dict):
                patch_meta = candidate
                break

    if (
        patch_dir is not None
        and not patch_dir.is_symlink()
        and (patch_dir / "patch.diff").is_file()
    ):
        diff_text = _read_bounded_text(patch_dir / "patch.diff")
    elif isinstance(patch_meta.get("diff_text"), str):
        diff_text = patch_meta["diff_text"][:_MAX_DIFF_BYTES]
    else:
        diff_text = ""

    raw_changed = patch_meta.get("changed_files")
    if isinstance(raw_changed, list):
        changed_files = [str(item) for item in raw_changed if isinstance(item, str)]
    elif patch_dir is not None and not patch_dir.is_symlink():
        changed_files = sorted(
            p.relative_to(patch_dir).as_posix()
            for p in patch_dir.rglob("*")
            if not p.is_symlink()
            and p.is_file()
            and p.name not in ("patch.diff", "patch_metadata.json", "manifest.json")
        )
    else:
        changed_files = []
    return patch_meta, diff_text, changed_files


def harness_artifact_info(
    report: Path,
    *,
    verified_ok: bool | None = None,
    has_model: bool = False,
    receipt_artifact_kind: str | None = None,
) -> dict[str, Any] | None:
    """Inspect ``<report>/bundle`` or ``<report>/harness_patch`` for harness/co-opt delivery."""
    if verified_ok is False:
        return None
    bundle_dir = report / "bundle"
    direct_patch_dir = report / "harness_patch"
    manifest_path = bundle_dir / "bundle_manifest.json"
    has_bundle_dir = bundle_dir.is_symlink() or bundle_dir.exists()
    has_direct_patch = direct_patch_dir.is_symlink() or direct_patch_dir.exists()

    bundle_manifest: dict[str, Any] | None = None
    bundle_verified = True
    integrity_problems = []
    if has_bundle_dir:
        if (
            not bundle_dir.is_symlink()
            and manifest_path.is_file()
            and not manifest_path.is_symlink()
        ):
            raw_m = _read_json_file(manifest_path)
            if isinstance(raw_m, dict):
                bundle_manifest = raw_m
        try:
            from actuator.eval.harness_verdict import verify_harness_bundle

            bundle_verified, integrity_problems = verify_harness_bundle(bundle_dir)
        except Exception as exc:
            bundle_verified = False
            integrity_problems = [f"bundle verification failed: {exc}"]

    patch_dir: Path | None = (
        (bundle_dir / "harness_patch")
        if (not bundle_dir.is_symlink() and (bundle_dir / "harness_patch").is_dir())
        else (direct_patch_dir if has_direct_patch else None)
    )
    has_patch = (
        patch_dir is not None
        and not patch_dir.is_symlink()
        and any(
            (patch_dir / name).is_file()
            for name in ("patch.diff", "patch_metadata.json", "manifest.json")
        )
    )
    has_adapter = bool(
        has_model
        or (bundle_manifest is not None and bundle_manifest.get("has_adapter"))
        or (
            not bundle_dir.is_symlink()
            and (bundle_dir / "adapter" / "adapter_config.json").is_file()
        )
    )
    if (
        not has_bundle_dir
        and not has_patch
        and not has_direct_patch
        and receipt_artifact_kind not in ("harness_patch", "bundle")
    ):
        return None

    if bundle_manifest is not None and bundle_manifest.get("artifact_kind") in (
        "harness_patch",
        "bundle",
    ):
        kind = str(bundle_manifest["artifact_kind"])
    elif receipt_artifact_kind in ("harness_patch", "bundle"):
        kind = receipt_artifact_kind
    elif has_adapter and has_patch:
        kind = "bundle"
    elif has_patch or (has_direct_patch and not has_bundle_dir):
        kind = "harness_patch"
    else:
        kind = "bundle"

    archive_sealed = bundle_verified
    sealed_meta = set()
    artifact_files = []
    if has_bundle_dir:
        if bundle_verified and isinstance(bundle_manifest, dict):
            artifact_files = _collect_bundle_files(bundle_dir, bundle_manifest)
    elif patch_dir is not None:
        patch_verified, archive_sealed, patch_problems, patch_files, sealed_meta = (
            _inspect_harness_patch_dir(report, patch_dir)
        )
        if not patch_verified:
            bundle_verified = False
            integrity_problems.extend(patch_problems)
        else:
            artifact_files = patch_files

    patch_meta, diff_text, changed_files = _resolve_patch_meta_diff(
        patch_dir, has_bundle_dir, sealed_meta
    )
    artifact_dir = (
        bundle_dir if has_bundle_dir else (patch_dir if patch_dir is not None else report)
    )
    size_bytes = (
        _dir_size_bytes(artifact_dir)
        if not artifact_dir.is_symlink() and artifact_dir.is_dir()
        else None
    )
    return {
        "kind": kind,
        "path": str(artifact_dir),
        "size_bytes": size_bytes,
        "has_adapter": has_adapter,
        "has_harness_patch": has_patch,
        "has_verdict": bool(
            (bundle_manifest is not None and bundle_manifest.get("has_verdict"))
            or (bundle_dir / "verdict.json").is_file()
        ),
        "acl_scope": bundle_manifest.get("acl_scope") if bundle_manifest is not None else None,
        "bundle_sha256": bundle_manifest.get("bundle_sha256")
        if bundle_manifest is not None
        else None,
        "changed_files": changed_files,
        "files": artifact_files,
        "diff_text": diff_text,
        "engine": patch_meta.get("engine") if isinstance(patch_meta.get("engine"), str) else None,
        "dev_score_before": patch_meta.get("dev_score_before")
        if isinstance(patch_meta.get("dev_score_before"), (int, float))
        else None,
        "dev_score_after": patch_meta.get("dev_score_after")
        if isinstance(patch_meta.get("dev_score_after"), (int, float))
        else None,
        "trained_reasoning": _trained_reasoning(bundle_manifest),
        "reasoning_warning": _reasoning_warning(bundle_manifest),
        "verified": bundle_verified,
        "archive_sealed": archive_sealed,
        "integrity_problems": integrity_problems,
    }
