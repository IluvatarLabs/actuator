# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Job artifact download naming, integrity verification, and archive planning helpers."""

from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.server import download
from actuator.server.exports import ship_gate_blocks_export
from actuator.server.jobs import (
    KEEPS,
    NotFinished,
    _doc_requests_vocab_trim,
    _is_trim_vocab_enabled,
    _yaml_file_requests_vocab_trim,
    export_form,
)
from actuator.server.routes import ServerContext, _NotFound, shown_job
from actuator.server.routes.data import sanitize_filename
from actuator.server.summary import verified, verify_harness_patch_dir

_GONE = "This export's files are no longer in its folder, so there is nothing to download."
_SPECIALIST_MANIFEST_KINDS = {
    "cartridge_bundle": "cartridge",
    "decision_bundle": "decision",
    "router_bundle": "router",
    "reward_head_bundle": "reward_head",
}


def _download_name(job: dict[str, Any], run: dict[str, Any] | None) -> str:
    if job.get("kind") != "export":
        raw_k = str(job.get("artifact_kind") or "bundle").strip().lower().replace("_", "-")
        suffix = "harness-patch" if raw_k == "harness-patch" else (raw_k or "artifact")
        return sanitize_filename(
            f"{str(job.get('id') or 'actuator').replace('/', '_').replace(chr(92), '_')}-{suffix}"
        )
    req = job.get("request") or {}
    try:
        form = export_form(req)
    except ActuatorRefusal:
        form = "export"
    if form == "gguf":
        from actuator.actuators.quantize import GGUF_DEFAULT

        if any(req.get(k) is not None for k in ("target_vram", "max_kld", "allocation")):
            form = "dynamic"
            mp = (Path(job["report"]) / "allocation-mask.json") if job.get("report") else None
            if mp is not None and mp.is_file() and not mp.is_symlink():
                with suppress(OSError, ValueError):
                    md = json.loads(mp.read_text(encoding="utf-8"))
                    bq = (
                        (md.get("base_quant") or md.get("base_type"))
                        if isinstance(md, dict)
                        else None
                    )
                    if isinstance(bq, str) and bq.strip():
                        form = f"dynamic-{bq.strip().upper()}"
            if (
                form == "dynamic"
                and isinstance(req.get("target_vram"), str)
                and req["target_vram"].strip()
            ):
                form = f"dynamic-{req['target_vram'].strip()}"
        else:
            asked = req.get("quant") if isinstance(req.get("quant"), str) else GGUF_DEFAULT
            types = [k.strip() for k in asked.split(",") if k.strip()]
            form = types[0].upper() if len(types) == 1 else form
    num = (run or {}).get("run_number")
    joined = (
        "-".join(
            p
            for p in (str(job.get("project") or "actuator"), f"run-{num}" if num else "", form)
            if p
        )
        .replace("/", "_")
        .replace("\\", "_")
    )
    return sanitize_filename(joined)


def _resume_download_root(store: Any, job: dict[str, Any], target: Path, report: Path) -> Path:
    if job.get("kind") != "resume":
        return report
    with suppress(OSError):
        resolved = target.resolve(strict=False)
        if resolved.is_relative_to(report.resolve(strict=False)):
            return report
        cur: dict[str, Any] | None = job
        seen = {str(job.get("id") or "")}
        while (
            cur
            and cur.get("kind") == "resume"
            and isinstance(pid := (cur.get("request") or {}).get("job"), str)
            and pid not in seen
        ):
            seen.add(pid)
            cur = store.get(pid)
            if (
                cur
                and isinstance(cur.get("report"), str)
                and resolved.is_relative_to(Path(cur["report"]).resolve(strict=False))
            ):
                return Path(cur["report"])
    return report


def _pipeline_v1_digest(
    report: Path, rec: dict[str, Any], target_res: Path
) -> tuple[str | None, Path]:
    expected = rec.get("final_artifact_digest") or rec.get("artifact_digest")
    if isinstance(expected, str) and expected.startswith("sha256:"):
        return expected, report
    root_res = report.resolve()
    for st in reversed(rec.get("stages") or ()):
        if not isinstance(st, dict):
            continue
        st_rec = st
        st_dir = report
        rel = st.get("receipt_path")
        if (isinstance(rel, str)) and (rel):
            sp = (report / rel).resolve()
            if (sp.is_relative_to(root_res)) and (sp.is_file()):
                st_dir = sp.parent
                with suppress(OSError, ValueError):
                    parsed = json.loads(sp.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        st_rec = {**st, **parsed}
        out_art = st_rec.get("output_artifact")
        if isinstance(out_art, str) and out_art:
            cand = Path(out_art).expanduser()
            cand = (
                cand
                if cand.is_absolute()
                else (st_dir / cand if (st_dir / cand).exists() else report / cand)
            )
            if cand.resolve(strict=False) == target_res:
                d = st_rec.get("artifact_digest")
                if (isinstance(d, str)) and (d.startswith("sha256:")):
                    return d, st_dir
    return None, report


def _verify_manifest_bundle(target_res: Path, art_kind: str, fail: Any) -> bool:
    mf = target_res / "bundle_manifest.json"
    if not (target_res.is_dir() and mf.is_file() and not mf.is_symlink()):
        return False
    if art_kind in _SPECIALIST_MANIFEST_KINDS:
        from actuator.adapters.specialist.policy import SpecialistError, verify_bundle_manifest
        from actuator.eval.harness_verdict import _scan_bundle_disk

        try:
            manifest = verify_bundle_manifest(
                target_res, expected_kind=_SPECIALIST_MANIFEST_KINDS[art_kind]
            )
        except (SpecialistError, OSError, ValueError) as exc:
            fail(str(exc))
            return True
        disk_files, probs = _scan_bundle_disk(target_res, target_res.resolve())
        probs.extend(
            f"unlisted file in bundle: {e}"
            for e in sorted(disk_files - set(manifest.get("files") or ()))
        )
        if probs:
            fail("; ".join(probs[:3]))
        return True
    if art_kind in ("bundle", "harness_patch"):
        from actuator.eval.harness_verdict import verify_harness_bundle

        ok, probs = verify_harness_bundle(target_res)
        if not ok:
            fail("; ".join(probs[:3]) or "harness bundle verification failed")
        return True
    return False


def _verify_pipeline_artifact(report: Path, target: Path) -> None:
    from actuator.actuators.export import ExportRefused, inspect_artifact
    from actuator.audit.evidence import digest_file
    from actuator.recipes.pipeline.types import _compute_artifact_digest

    def _fail(why: str) -> None:
        raise ActuatorRefusal(
            (
                f"This pipeline's delivered files failed integrity verification ({why}), so "
                "they are not sent. Nothing was sent."
            ),
            code="bundle_unverified",
        )

    try:
        rec = json.loads((report / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _fail("receipt.json unreadable")
    if not isinstance(rec, dict):
        _fail("receipt.json malformed")
    target_res = target.resolve()
    if rec.get("schema") == "actuator.pipeline/v1":
        expected, stage_dir = _pipeline_v1_digest(report, rec, target_res)
        if not expected:
            _fail("missing recorded artifact digest")
        actual = _compute_artifact_digest(str(target_res), stage_dir)
        if actual != expected and not (
            target_res.is_file() and inspect_artifact(target_res).digest == expected
        ):
            _fail("artifact digest mismatch")
        return
    exp = rec.get("export") if isinstance(rec.get("export"), dict) else {}
    if not exp.get("performed") or exp.get("blocked"):
        _fail("export was not performed")
    exp_path = exp.get("path")
    if isinstance(exp_path, str) and exp_path:
        ep = Path(exp_path).expanduser()
        if (ep if ep.is_absolute() else report / ep).resolve(strict=False) != target_res:
            _fail("artifact path mismatch")
    expected = exp.get("digest") or exp.get("artifact_digest")
    if not isinstance(expected, str) or not expected.startswith("sha256:"):
        art_kind = (
            str(
                rec.get("artifact_kind")
                or exp.get("artifact_kind")
                or exp.get("kind")
                or exp.get("mode")
                or ""
            )
            .strip()
            .lower()
        )
        if _verify_manifest_bundle(target_res, art_kind, _fail):
            return
        _fail("missing recorded export digest")
    try:
        live = inspect_artifact(target_res)
    except (ExportRefused, OSError) as exc:
        _fail(str(exc))
    rec_files = exp.get("files")
    if isinstance(rec_files, list) and sorted(live.files) != sorted(str(f) for f in rec_files):
        _fail("file list mismatch")
    if live.digest != expected and not (
        target_res.is_file() and digest_file(target_res) == expected
    ):
        _fail("artifact digest mismatch")


def _plan_download(target: Path, root: Path, name: str, what: str) -> download.Download:
    try:
        return download.plan(target, root, name)
    except FileNotFoundError:
        raise _NotFound(_GONE) from None
    except OSError as exc:
        raise ActuatorRefusal(
            f"{what} in {root} could not be read ({exc.strerror or exc}). Nothing was sent."
        ) from None


def _download_of(ctx: ServerContext, job_id: str) -> download.Download:
    job = shown_job(ctx.store, ctx.store.get(job_id), job_id)
    how = {"failed": "failed", "cancelled": "was cancelled", "lost": "was interrupted"}
    origin = ctx.store.origin(job_id)
    report = Path(job["report"])
    if job.get("kind") == "export":
        if job.get("status") != "finished":
            raise NotFinished(
                "This export has not finished: its files can be downloaded once it has."
            )
        if job.get("ended") != "completed":
            raise ActuatorRefusal(
                (
                    f"This export {how.get(job.get('ended') or '', 'did not finish')}, so it "
                    "has no files to download. Nothing was sent."
                )
            )
        found = job.get("artifact")
        if not found:
            raise _NotFound(_GONE)
        return _plan_download(
            Path(found["path"]), report, _download_name(job, origin), "This export's files"
        )

    b_dir = report / "bundle"
    p_dir = report / "harness_patch"
    has_b = b_dir.exists() or b_dir.is_symlink()
    has_p = p_dir.exists() or p_dir.is_symlink()
    art_kind = job.get("artifact_kind")
    has_harness = art_kind in ("bundle", "harness_patch") or has_b or has_p
    if not has_harness and job.get("kind") not in ("pipeline", "resume"):
        raise ActuatorRefusal(
            (
                "This job is not an export, verified bundle, or harness patch, so it has no "
                "files to download. Nothing was sent."
            )
        )
    if job.get("status") != "finished":
        raise NotFinished(
            "This run has not finished: its delivery archive can be downloaded once it has."
        )
    if job.get("ended") not in ("completed", "stopped"):
        raise ActuatorRefusal(
            (
                f"This run {how.get(job.get('ended') or '', 'did not finish')}, so it has no "
                "delivery archive to download. Nothing was sent."
            )
        )
    facts = verified(report)
    if facts is None or facts.get("ok") is not True:
        raise ActuatorRefusal(
            (
                "This run's receipt does not verify: files it rests on changed or are "
                "missing, so the delivery archive is not sent. Nothing was sent."
            ),
            code="unverified",
        )
    if ship_gate_blocks_export(report):
        raise ActuatorRefusal(
            (
                "This run's ship-gate held its delivery artifact back, so the archive is not "
                "sent. Nothing was sent."
            ),
            code="ship_gate_blocked",
        )

    if not has_harness:
        from actuator.server.summary import pipeline_artifact

        found = pipeline_artifact(report) or job.get("artifact")
        if not found or not found.get("path"):
            raise _NotFound(_GONE)
        target = Path(found["path"])
        root = _resume_download_root(ctx.store, job, target, report)
        eff_kind = str(found.get("kind") or art_kind or "artifact")
        planned = _plan_download(
            target,
            root,
            _download_name({**job, "artifact_kind": eff_kind}, origin),
            "This pipeline's files",
        )
        _verify_pipeline_artifact(report, target)
        return planned

    use_bundle = has_b and (
        art_kind == "bundle" or (b_dir / "bundle_manifest.json").exists() or not has_p
    )
    if use_bundle:
        from actuator.eval.harness_verdict import verify_harness_bundle

        ok, probs = verify_harness_bundle(b_dir)
        if not ok:
            raise ActuatorRefusal(
                (
                    "This delivery bundle failed integrity verification ("
                    f"{'; '.join(probs[:3])}), so it is not sent. Nothing was sent."
                ),
                code="bundle_unverified",
            )
        target_dir = b_dir
        eff_kind = art_kind if art_kind in ("bundle", "harness_patch") else "bundle"
        if eff_kind == "bundle":
            with suppress(OSError, ValueError):
                md = json.loads((b_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
                if isinstance(md, dict) and md.get("artifact_kind") == "harness_patch":
                    eff_kind = "harness_patch"
    else:
        ok, probs, _ = verify_harness_patch_dir(report, p_dir)
        if not ok:
            raise ActuatorRefusal(
                (
                    f"This harness patch failed integrity verification ({'; '.join(probs[:3])}"
                    "), so it is not sent. Nothing was sent."
                ),
                code="bundle_unverified",
            )
        target_dir = p_dir
        eff_kind = "harness_patch"
    return _plan_download(
        target_dir,
        report,
        _download_name({**job, "artifact_kind": eff_kind}, origin),
        "This delivery archive",
    )


def _job_vocab_trimmed(job: dict[str, Any], report: Path) -> bool:
    req = job.get("request")
    if isinstance(req, dict) and _is_trim_vocab_enabled(req.get("trim_vocab")):
        return True
    if any(
        w == "--trim-vocab" or w.startswith("--trim-vocab=")
        for w in (job.get("command") or ())
        if isinstance(w, str)
    ):
        return True
    if job.get("kind") in KEEPS:
        for cand in (report / "recipe.yaml", report / "recipe.toml"):
            if cand.is_file() and _yaml_file_requests_vocab_trim(cand):
                return True
        if isinstance(job.get("source"), str) and job["source"]:
            sp = Path(job["source"]).expanduser()
            if sp.is_file() and _yaml_file_requests_vocab_trim(sp):
                return True
        rp = report / "receipt.json"
        if rp.is_file():
            with suppress(OSError, ValueError):
                rd = json.loads(rp.read_text(encoding="utf-8"))
                if isinstance(rd, dict) and _doc_requests_vocab_trim(rd.get("recipe")):
                    return True
    return False
