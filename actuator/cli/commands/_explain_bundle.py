"""Exported bundle verification, document collection, and rendering for ``actuator explain``."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.cli.commands.parser import EXIT_BLOCKED, EXIT_OK


def _resolve_explain_bundle_dir(path: Path) -> Path | None:
    if path.is_file() and path.name == "bundle_manifest.json":
        return path.parent
    if (path / "bundle_manifest.json").is_file():
        return path
    if (
        not (path / "receipt.json").is_file()
        and (path / "bundle" / "bundle_manifest.json").is_file()
    ):
        return path / "bundle"
    return None


def _render_bundle_plain(
    document: Mapping[str, Any], receipt_doc: Mapping[str, Any] | None = None
) -> list[str]:
    from actuator.audit import narrate

    kind = str(document.get("artifact_kind") or "bundle").replace("_", " ")
    acl = document.get("acl_scope") or "unspecified"
    sha_clause = (
        f", SHA-256 {str(document['bundle_sha256'])[:16]}..."
        if document.get("bundle_sha256")
        else ""
    )
    parts = [
        lbl
        for key, lbl in (
            ("has_adapter", "model adapter"),
            ("has_harness_patch", "harness patch"),
            ("has_verdict", "paired verdict"),
            ("has_receipt", "bundled receipt"),
        )
        if document.get(key)
    ]
    total = int(document.get("file_count") or 0)
    verified = int(document.get("verified_file_count") or 0)
    problems = list(document.get("integrity_problems") or ())
    prob_note = f" ({len(problems)} integrity problem(s))" if problems else ""
    out = [
        (
            f"Exported {kind} bundle (access scope '{acl}'{sha_clause}): contains "
            f"{', '.join(parts) if parts else 'manifest files'}; {verified} of {total} "
            f"file(s) verified against bundle_manifest.json{prob_note}."
        )
    ]
    model = document.get("model")
    run_id = document.get("run_id")
    if model or run_id:
        out.append(
            (
                "Bundled provenance records "
                f"{f'run {run_id!r} on model {model!r}' if (run_id and model) else (f'model {model!r}' if model else f'run {run_id!r}')}"
                "."
            )
        )
    hv = document.get("harness_verdict")
    receipt_has_hv = isinstance(receipt_doc, Mapping) and isinstance(
        receipt_doc.get("harness_verdict"), Mapping
    )
    reasoning_said = False
    if isinstance(receipt_doc, Mapping):
        try:
            out.extend(narrate.render_receipt_plain(receipt_doc))
            reasoning_said = "trained_reasoning" in receipt_doc or (
                receipt_has_hv and "trained_reasoning" in receipt_doc["harness_verdict"]
            )
        except (KeyError, TypeError, ValueError):
            gate = document.get("ship_gate")
            if isinstance(gate, Mapping):
                reason = str(gate.get("reason") or "").strip()
                out.append(
                    f"Bundled ship-gate verdict: {str(gate.get('status') or 'unknown').upper()}"
                    + (f" ({reason})." if reason else ".")
                )
    if isinstance(hv, Mapping) and not receipt_has_hv:
        out.extend(narrate.plain_harness_verdict(hv))
        reasoning_said = reasoning_said or "trained_reasoning" in hv
    else:
        if not isinstance(hv, Mapping):
            vs = document.get("verdict_summary")
            if isinstance(vs, Mapping):
                if all(
                    isinstance(vs.get(k), (int, float))
                    for k in ("base_avg_at_k", "candidate_avg_at_k", "delta_avg_at_k")
                ):
                    out.append(
                        (
                            f"Bundled harness verdict ({vs.get('primary_metric') or 'avg@k'}): "
                            f"{float(vs['base_avg_at_k']):.3f} -> "
                            f"{float(vs['candidate_avg_at_k']):.3f} (delta "
                            f"{float(vs['delta_avg_at_k']):+.3f}, verdict: "
                            f"{vs.get('verdict') or 'indeterminate'})."
                        )
                    )
    if not reasoning_said:
        if document.get("reasoning_warning"):
            out.append(f"Warning: {document['reasoning_warning']}")
        elif document.get("has_adapter"):
            from actuator.harness.contracts import reasoning_advice

            advice = reasoning_advice(document.get("trained_reasoning"))
            if advice:
                out.append(advice)
    return out


def _collect_bundle_doc(
    bundle_dir: Path,
) -> tuple[dict[str, Any], Mapping[str, Any] | None, dict[str, Any]]:
    from actuator.audit.receipt import ReceiptError, read_receipt
    from actuator.eval.harness_verdict import verify_harness_bundle
    from actuator.harness.contracts import normalize_reasoning

    verified_ok, problems = verify_harness_bundle(bundle_dir)
    manifest: dict[str, Any] = {}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        loaded = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            manifest = loaded
    files_map = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    file_count = len(files_map)
    if verified_ok:
        verified_count = file_count
    else:
        failed = {
            rel
            for rel in files_map
            if any(
                p == f"Missing bundle file: {rel}" or p.startswith(f"SHA256 mismatch for {rel}:")
                for p in problems
            )
        }
        verified_count = max(0, file_count - len(failed))

    verdict_doc: dict[str, Any] | None = None
    if (bundle_dir / "verdict.json").is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            lv = json.loads((bundle_dir / "verdict.json").read_text(encoding="utf-8"))
            if isinstance(lv, dict):
                verdict_doc = lv
    receipt_doc: dict[str, Any] | None = None
    if (bundle_dir / "receipt.json").is_file():
        with contextlib.suppress(ReceiptError, OSError, json.JSONDecodeError, ValueError):
            receipt_doc = read_receipt(bundle_dir)

    run_info = (
        dict(receipt_doc.get("run") or {})
        if isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("run"), Mapping)
        else {}
    )
    model = str(run_info["model"]).strip() if run_info.get("model") else None
    if model is None and (bundle_dir / "adapter" / "adapter_config.json").is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            cfg = json.loads(
                (bundle_dir / "adapter" / "adapter_config.json").read_text(encoding="utf-8")
            )
            if (
                isinstance(cfg, dict)
                and isinstance(cfg.get("base_model_name_or_path"), str)
                and cfg["base_model_name_or_path"].strip()
            ):
                model = cfg["base_model_name_or_path"].strip()
    ship_gate = (
        dict(receipt_doc["ship_gate"])
        if isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("ship_gate"), Mapping)
        else None
    )
    heldout = (
        dict(receipt_doc["heldout"])
        if isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("heldout"), Mapping)
        else None
    )
    hv = verdict_doc or (
        dict(receipt_doc["harness_verdict"])
        if isinstance(receipt_doc, Mapping)
        and isinstance(receipt_doc.get("harness_verdict"), Mapping)
        else None
    )
    vs = (
        dict(manifest["verdict_summary"])
        if isinstance(manifest.get("verdict_summary"), Mapping)
        else None
    )
    sources = (manifest, hv or {}, receipt_doc if isinstance(receipt_doc, Mapping) else {})
    trained_r = next(
        (
            normalize_reasoning(s["trained_reasoning"])
            for s in sources
            if isinstance(s.get("trained_reasoning"), Mapping)
        ),
        None,
    )
    eval_r = (
        normalize_reasoning(hv["evaluated_reasoning"])
        if isinstance(hv, Mapping) and isinstance(hv.get("evaluated_reasoning"), Mapping)
        else None
    )
    r_warn = next(
        (str(s["reasoning_warning"]) for s in (hv or {}, vs or {}) if s.get("reasoning_warning")),
        None,
    )
    document: dict[str, Any] = {
        "schema": "actuator.bundle_explain/v1",
        "bundle_dir": str(bundle_dir),
        "manifest_schema": manifest.get("schema"),
        "artifact_kind": str(manifest.get("artifact_kind") or "bundle"),
        "acl_scope": str(manifest["acl_scope"]).strip()
        if isinstance(manifest.get("acl_scope"), str) and manifest["acl_scope"].strip()
        else None,
        "bundle_sha256": str(manifest["bundle_sha256"]).strip()
        if isinstance(manifest.get("bundle_sha256"), str) and manifest["bundle_sha256"].strip()
        else None,
        "has_adapter": bool(manifest.get("has_adapter")),
        "has_harness_patch": bool(manifest.get("has_harness_patch")),
        "has_verdict": bool(manifest.get("has_verdict")),
        "has_receipt": bool(manifest.get("has_receipt")),
        "verified": verified_ok,
        "file_count": file_count,
        "verified_file_count": verified_count,
        "integrity_problems": list(problems),
        "model": model,
        "run_id": str(run_info["id"]).strip() if run_info.get("id") else None,
        "transform": str(run_info["transform"]).strip() if run_info.get("transform") else None,
        "ship_gate": ship_gate,
        "heldout": heldout,
        "harness_verdict": hv,
        "verdict_summary": vs,
        "trained_reasoning": trained_r,
        "evaluated_reasoning": eval_r,
        "reasoning_warning": r_warn,
    }
    return document, receipt_doc, files_map


def _render_bundle_md(doc: Mapping[str, Any]) -> list[str]:
    from actuator.audit.receipt import EVIDENCE_NOT_VERIFIED
    from actuator.harness.contracts import describe_reasoning, reasoning_known

    rtxt = lambda s: describe_reasoning(s) if reasoning_known(s) else "not recorded"
    yn = lambda b: "yes" if b else "no"
    lines = [
        f"# Exported bundle, explained — `{doc['artifact_kind']}`",
        "",
        (
            "*Compiled from `bundle_manifest.json` by `actuator explain --md`. "
            "Deterministic: every digest is re-computed from the bundled files.*"
        ),
        "",
        "| | |",
        "|---|---|",
        f"| bundle dir | `{doc['bundle_dir']}` |",
        f"| artifact kind | `{doc['artifact_kind']}` |",
        f"| acl scope | `{doc['acl_scope'] or 'unspecified'}` |",
        f"| bundle sha256 | `{doc['bundle_sha256'] or 'unrecorded'}` |",
        f"| has adapter | {yn(doc['has_adapter'])} |",
        f"| has harness patch | {yn(doc['has_harness_patch'])} |",
        f"| has verdict | {yn(doc['has_verdict'])} |",
        f"| has receipt | {yn(doc['has_receipt'])} |",
        f"| verified files | {doc['verified_file_count']} / {doc['file_count']} |",
    ]
    for label, key in (("run id", "run_id"), ("model", "model"), ("transform", "transform")):
        if doc.get(key):
            lines.append(f"| {label} | `{doc[key]}` |")
    lines.append("")
    sg = doc.get("ship_gate")
    if sg is not None:
        lines += [
            "## Ship-gate",
            "",
            (
                f"* verdict: **{str(sg.get('status', '')).upper()}**, certified `"
                f"{sg.get('certified')}`, blocks export `{sg.get('blocks_export')}`"
            ),
        ]
        lines += ["", f"> {sg['reason']}", ""] if sg.get("reason") else [""]
    hv = doc.get("harness_verdict") or doc.get("verdict_summary")
    if isinstance(hv, Mapping):
        lines += [
            "## Harness verdict",
            "",
            f"* verdict: **{str(hv.get('verdict', 'indeterminate')).upper()}**",
        ]
        if "base_avg_at_k" in hv and "candidate_avg_at_k" in hv:
            b = float(hv["base_avg_at_k"])
            c = float(hv["candidate_avg_at_k"])
            lines.append(
                (
                    f"* avg@{hv.get('k_attempts', 1)}: `{b:.4f}` -> `{c:.4f}` (delta `"
                    f"{float(hv.get('delta_avg_at_k', c - b)):+.4f}`)"
                )
            )
        lines.append("")
    if doc.get("trained_reasoning") is not None or doc.get("reasoning_warning"):
        lines += [
            "## Reasoning setting",
            "",
            f"* trained with: {rtxt(doc.get('trained_reasoning'))}",
        ]
        if doc.get("evaluated_reasoning") is not None:
            lines.append(f"* judged with: {rtxt(doc.get('evaluated_reasoning'))}")
        if doc.get("reasoning_warning"):
            lines += ["", f"> **WARNING:** {doc['reasoning_warning']}"]
        lines.append("")
    lines += ["## Evidence integrity", ""]
    problems = doc.get("integrity_problems")
    if problems:
        lines += [f"**MISMATCH.** {EVIDENCE_NOT_VERIFIED}:", "", *(f"* {p}" for p in problems)]
    else:
        lines.append(
            (
                f"All {doc['verified_file_count']} bundled file(s) and `bundle_sha256` match "
                "`bundle_manifest.json`."
            )
        )
    return [*lines, ""]


def _render_bundle_text(
    doc: Mapping[str, Any], files_map: Mapping[str, Any], *, verbose: bool
) -> list[str]:
    from actuator.audit.receipt import EVIDENCE_NOT_VERIFIED, WIDTH
    from actuator.harness.contracts import describe_reasoning, reasoning_known

    kv = lambda lbl, val: f"  {lbl:<30} {val}"
    rtxt = lambda s: describe_reasoning(s) if reasoning_known(s) else "not recorded"
    yn = lambda b: "yes" if b else "no"
    lines = [
        "=" * WIDTH,
        "  Actuator — exported bundle",
        "=" * WIDTH,
        kv("bundle dir", doc["bundle_dir"]),
        kv("artifact kind", doc["artifact_kind"]),
        kv("acl scope", doc["acl_scope"] or "unspecified"),
        kv("bundle sha256", doc["bundle_sha256"] or "unrecorded"),
        kv(
            "contents",
            (
                f"adapter={yn(doc['has_adapter'])}  ·  harness_patch="
                f"{yn(doc['has_harness_patch'])}  ·  verdict={yn(doc['has_verdict'])}  ·  "
                f"receipt={yn(doc['has_receipt'])}"
            ),
        ),
        kv("verified files", f"{doc['verified_file_count']} / {doc['file_count']}"),
    ]
    if doc.get("run_id") or doc.get("model"):
        lines.append(
            kv(
                "run / model",
                f"{doc['run_id']}  on  {doc['model']}"
                if (doc.get("run_id") and doc.get("model"))
                else (doc.get("model") or doc.get("run_id")),
            )
        )
    if doc.get("transform"):
        lines.append(kv("transform", doc["transform"]))
    sg = doc.get("ship_gate")
    if sg is not None:
        lines += [
            "\n  SHIP-GATE  (from bundled receipt.json)",
            kv("verdict", str(sg.get("status", "")).upper()),
            kv("certified", sg.get("certified")),
            kv("blocks export", sg.get("blocks_export")),
        ]
        if sg.get("reason"):
            lines.append(kv("reason", sg["reason"]))
    ho = doc.get("heldout")
    if isinstance(ho, Mapping) and ho.get("n"):
        lines += [
            "\n  HELDOUT  (from bundled receipt.json)",
            kv(
                "counts",
                (
                    f"better {ho.get('better', 0)} · worse {ho.get('worse', 0)} · ties "
                    f"{ho.get('ties', 0)} of {ho.get('n')}"
                ),
            ),
        ]
    hv = doc.get("harness_verdict") or doc.get("verdict_summary")
    if isinstance(hv, Mapping):
        lines += [
            "\n  HARNESS VERDICT",
            kv("verdict", str(hv.get("verdict", "indeterminate")).upper()),
        ]
        if "base_avg_at_k" in hv and "candidate_avg_at_k" in hv:
            b = float(hv["base_avg_at_k"])
            c = float(hv["candidate_avg_at_k"])
            lines.append(
                kv(
                    f"avg@{hv.get('k_attempts', 1)}",
                    f"{b:.4f} -> {c:.4f}  (delta {float(hv.get('delta_avg_at_k', c - b)):+.4f})",
                )
            )
        if "n_test" in hv:
            lines.append(
                kv(
                    "tasks / infra errors",
                    f"{hv.get('n_test')} task(s)  ·  infra_errors={hv.get('infra_errors', 0)}",
                )
            )
    if doc.get("trained_reasoning") is not None or doc.get("reasoning_warning"):
        lines += ["\n  REASONING SETTING", kv("trained with", rtxt(doc.get("trained_reasoning")))]
        if doc.get("evaluated_reasoning") is not None:
            lines.append(kv("judged with", rtxt(doc.get("evaluated_reasoning"))))
        if doc.get("reasoning_warning"):
            lines.append(kv("WARNING", doc["reasoning_warning"]))
    if verbose and files_map:
        lines.append("\n  BUNDLED FILES")
        for rel, info in sorted(files_map.items()):
            lines.append(
                kv(
                    f"  {rel}",
                    f"{str(info.get('sha256', '') if isinstance(info, Mapping) else '')[:23]}…",
                )
            )
    lines.append("\n  EVIDENCE INTEGRITY")
    problems = doc.get("integrity_problems")
    if problems:
        lines.extend(kv("  MISMATCH", p) for p in problems)
        lines.append(
            (
                f"  {EVIDENCE_NOT_VERIFIED}. Its numbers and verdict are not established by "
                "these files."
            )
        )
    else:
        lines.append(
            kv(
                "status",
                f"verified ({doc['verified_file_count']} file(s) match bundle_manifest.json)",
            )
        )
    return [*lines, "=" * WIDTH]


def _explain_bundle_dir(
    bundle_dir: Path, *, as_md: bool = False, verbose: bool = False
) -> tuple[list[str], dict[str, Any], Mapping[str, Any] | None, int]:
    document, receipt_doc, files_map = _collect_bundle_doc(bundle_dir)
    sg = document.get("ship_gate")
    code = EXIT_BLOCKED if isinstance(sg, Mapping) and sg.get("blocks_export") else EXIT_OK
    lines = (
        _render_bundle_md(document)
        if as_md
        else _render_bundle_text(document, files_map, verbose=verbose)
    )
    return lines, document, receipt_doc, code
