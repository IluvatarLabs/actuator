"""``actuator explain`` — deterministic Verdict, pipeline receipt, and bundle integrity checks."""

from __future__ import annotations

import contextlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.cli.commands._explain_bundle import (
    _collect_bundle_doc as _collect_bundle_doc,
    _explain_bundle_dir,
    _render_bundle_md as _render_bundle_md,
    _render_bundle_plain,
    _render_bundle_text as _render_bundle_text,
    _resolve_explain_bundle_dir,
)
from actuator.cli.commands.parser import (
    EXIT_BLOCKED,
    EXIT_OK,
    EXIT_REFUSED,
    record_refusal,
    search_cli_mod,
)
from actuator.errors import ActuatorRefusal


def _read_pipeline_receipt(run_dir: Path) -> dict[str, Any] | None:
    receipt_file = run_dir / "receipt.json"
    if not receipt_file.is_file():
        return None
    try:
        raw = json.loads(receipt_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if (isinstance(raw, dict) and raw.get("schema") == "actuator.pipeline/v1") else None


def verify_pipeline_receipt(run_dir: Path, document: Mapping[str, Any]) -> list[str]:
    """Verify an ``actuator.pipeline/v1`` receipt, stage receipts, and eval ``quantized.json`` digests."""
    from actuator.audit.evidence import digest_file, digest_problems
    from actuator.recipes.pipeline import _compute_artifact_digest

    problems = list(digest_problems(run_dir / "receipt.json"))
    root = run_dir.resolve()
    for stage in document.get("stages") or ():
        if not isinstance(stage, Mapping):
            continue
        stage_id = str(stage.get("stage_id") or "")
        rel = stage.get("receipt_path")
        expected = stage.get("receipt_sha256")
        stage_doc: Mapping[str, Any] | None = None
        stage_path: Path | None = None
        if isinstance(rel, str) and rel:
            stage_path = (run_dir / rel).resolve()
            if not stage_path.is_relative_to(root) or not stage_path.is_file():
                problems.append(f"{rel}: missing stage receipt")
                stage_path = None
            else:
                problems.extend(digest_problems(stage_path))
                if (isinstance(expected, str)) and (expected):
                    actual = digest_file(stage_path)
                    if actual != expected:
                        problems.append(
                            f"{rel}: digest mismatch (expected {expected}, got {actual})"
                        )
                try:
                    parsed = json.loads(stage_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    parsed = None
                if isinstance(parsed, Mapping):
                    stage_doc = parsed
                else:
                    problems.append(f"{rel}: malformed stage receipt JSON")

        if stage.get("kind") == "eval":
            q_path = run_dir / stage_id / "quantized.json"
            if not q_path.is_file():
                made = stage.get("output_artifact")
                if (isinstance(made, str)) and (made):
                    q_path = Path(made) / "quantized.json"
            expected_q_sha = stage.get("quantized_sha256") or (
                stage_doc.get("quantized_sha256") if stage_doc is not None else None
            )
            stage_meta = stage_doc.get("metadata") if isinstance(stage_doc, Mapping) else None
            expects_q = bool(expected_q_sha) or (
                isinstance(stage_meta, Mapping) and bool(stage_meta.get("quantized_file"))
            )
            if q_path.is_file() or expects_q:
                if not q_path.is_file():
                    problems.append(f"{stage_id}/quantized.json: missing quantized verdict")
                else:
                    problems.extend(f"{stage_id}/{p}" for p in digest_problems(q_path))
                    if (isinstance(expected_q_sha, str)) and (expected_q_sha):
                        actual_q = digest_file(q_path)
                        if actual_q != expected_q_sha:
                            problems.append(
                                (
                                    f"{stage_id}/quantized.json: digest mismatch (expected "
                                    f"{expected_q_sha}, got {actual_q})"
                                )
                            )
                    try:
                        q_doc = json.loads(q_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        q_doc = None
                    if not isinstance(q_doc, Mapping) or not isinstance(q_doc.get("files"), list):
                        problems.append(
                            f"{stage_id}/quantized.json: malformed quantized verdict JSON"
                        )
            if stage_doc is not None and stage_path is not None:
                rec_art = stage_doc.get("artifact_digest")
                out_art = stage_doc.get("output_artifact")
                if isinstance(rec_art, str) and rec_art and isinstance(out_art, str) and out_art:
                    cur_art = _compute_artifact_digest(out_art, stage_path.parent)
                    if cur_art != rec_art:
                        problems.append(
                            (
                                f"{stage_id}: stage artifact digest mismatch (expected "
                                f"{rec_art}, got {cur_art})"
                            )
                        )
    return problems


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_p_value(block: Mapping[str, Any]) -> float:
    for key in ("p_one_sided", "p_value"):
        val = block.get(key)
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ):
            return float(val)
    return 1.0


def _summarize_long_context(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    lc = doc.get("long_context_recall")
    if not isinstance(lc, Mapping):
        return None
    raw_lengths = lc.get("lengths")
    rows: list[Mapping[str, Any]] = []
    if isinstance(raw_lengths, Sequence) and not isinstance(raw_lengths, (str, bytes)):
        rows = [r for r in raw_lengths if isinstance(r, Mapping)]
    elif isinstance(raw_lengths, Mapping):
        rows = [{"context": k, **v} for k, v in raw_lengths.items() if isinstance(v, Mapping)]
    max_len = sum_p = sum_t = 0
    for r in rows:
        with contextlib.suppress(TypeError, ValueError):
            max_len = max(max_len, int(r.get("context")))
        if _is_strict_int(r.get("passed")) and _is_strict_int(r.get("total")):
            sum_p += r["passed"]
            sum_t += r["total"]
    final_p = int(lc["overall_passed"]) if _is_strict_int(lc.get("overall_passed")) else sum_p
    final_t = int(lc["overall_total"]) if _is_strict_int(lc.get("overall_total")) else sum_t
    if final_t <= 0 and not rows:
        return None
    out: dict[str, Any] = {
        "passed": final_p,
        "total": final_t,
        "max_length": max_len or None,
        "kv_quant": lc.get("kv_quant"),
        "lengths": [dict(r) for r in rows],
    }
    if _is_strict_int(lc.get("reference_overall_passed")):
        out["reference_passed"] = int(lc["reference_overall_passed"])
    return out


def _summarize_agent_verdict(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    av = doc.get("agent_verdict")
    if not isinstance(av, Mapping):
        return None
    envs = av.get("envs") if isinstance(av.get("envs"), Mapping) else {}
    overall = av.get("overall") if isinstance(av.get("overall"), Mapping) else None
    regressed: list[str] = []
    sum_q = sum_r = sum_t = 0
    items: list[tuple[str, Any]] = list(envs.items())
    if isinstance(av.get("tool_call_json"), Mapping):
        tc = av["tool_call_json"].get("schema_adherence")
        if isinstance(tc, Mapping):
            items.insert(0, ("tool_call_json", tc))
    for name, stats in items:
        if not isinstance(stats, Mapping):
            continue
        qp = stats.get("quant_passed")
        rp = stats.get("ref_passed")
        tot = stats.get("total")
        if _is_strict_int(qp) and _is_strict_int(rp) and _is_strict_int(tot):
            sum_q = sum_q + qp
            sum_r = sum_r + rp
            sum_t = sum_t + tot
            if qp < rp and _extract_p_value(stats) <= 0.05:
                regressed.append(str(name))
    q_pass = (
        int(overall["quant_passed"])
        if overall and _is_strict_int(overall.get("quant_passed"))
        else sum_q
    )
    r_pass = (
        int(overall["ref_passed"])
        if overall and _is_strict_int(overall.get("ref_passed"))
        else sum_r
    )
    total = int(overall["total"]) if overall and _is_strict_int(overall.get("total")) else sum_t
    if total <= 0 and not envs and not regressed:
        return None
    return {
        "quant_passed": q_pass,
        "ref_passed": r_pass,
        "total": total,
        "regressed_envs": regressed,
        "envs": dict(envs),
    }


def verdict_item(
    document: Mapping[str, Any], entry: Mapping[str, Any], *, include_document_verdicts: bool = True
) -> dict[str, Any]:
    div = entry.get("divergence_at_32") or {}
    sanity = entry.get("sanity") or {}
    measured = entry.get("measured_on") or {}
    lc = _summarize_long_context(entry) or (
        _summarize_long_context(document) if include_document_verdicts else None
    )
    av = _summarize_agent_verdict(entry) or (
        _summarize_agent_verdict(document) if include_document_verdicts else None
    )
    return {
        "file": entry.get("file"),
        "type": entry.get("type"),
        "kld_mean": entry.get("kld_mean"),
        "kld_stderr": entry.get("kld_stderr"),
        "top_token_agreement": entry.get("top_token_agreement"),
        "exact_match_rate": div.get("exact_match_rate"),
        "token_match_rate": div.get("token_match_rate_32"),
        "n_prompts": div.get("n_prompts"),
        "rollout_tokens": div.get("rollout_tokens"),
        "sanity_passed": sanity.get("passed") if sanity else None,
        "generated_tokens_per_second": entry.get("generated_tokens_per_second"),
        "measured_on": measured.get("backends"),
        "context": document.get("context"),
        "requested_context": document.get("requested_context"),
        "long_context_recall": lc,
        "agent_verdict": av,
    }


def pipeline_verdicts(run_dir: Path, stages: Sequence[Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for stage in stages:
        if not isinstance(stage, Mapping) or stage.get("kind") != "eval":
            continue
        stage_id = str(stage.get("stage_id"))
        path = run_dir / stage_id / "quantized.json"
        if not path.is_file():
            made = stage.get("output_artifact")
            if (isinstance(made, str)) and (made):
                path = Path(made) / "quantized.json"
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = None
        if not isinstance(doc, Mapping) or not isinstance(doc.get("files"), list):
            found.append({"stage_id": stage_id, "missing": str(path)})
            continue
        entries = [e for e in (doc.get("files") or ()) if isinstance(e, Mapping)]
        if entries:
            for idx, entry in enumerate(entries):
                found.append(
                    {
                        "stage_id": stage_id,
                        **verdict_item(doc, entry, include_document_verdicts=(idx == 0)),
                    }
                )
        elif _summarize_long_context(doc) is not None or _summarize_agent_verdict(doc) is not None:
            found.append(
                {
                    "stage_id": stage_id,
                    **verdict_item(
                        doc, {"file": doc.get("runtime") or "eval"}, include_document_verdicts=True
                    ),
                }
            )
    return found


def comparison_line(item: Mapping[str, Any]) -> str:
    parts: list[str] = []
    kld = item.get("kld_mean")
    if isinstance(kld, (int, float)):
        text = f"KLD {kld:.4f}"
        spread = item.get("kld_stderr")
        if isinstance(spread, (int, float)):
            fmt = f"{spread:.4f}"
            text += f" ± {fmt if float(fmt) > 0 else f'{spread:.1g}'}"
        window = item.get("context")
        asked = item.get("requested_context")
        if isinstance(window, int):
            extra = (
                f"; {asked:,} was asked for, {window:,} is the most the comparison reads"
                if isinstance(asked, int) and asked != window
                else ""
            )
            text += f" ({window:,}-token windows{extra})"
        parts.append(text)
    top = item.get("top_token_agreement")
    if isinstance(top, (int, float)):
        parts.append(f"same top token {top:.1%}")
    rate = item.get("exact_match_rate")
    count = item.get("n_prompts")
    if isinstance(rate, (int, float)) and isinstance(count, int) and count:
        length = item.get("rollout_tokens")
        parts.append(
            (
                f"{f'first {length} tokens' if isinstance(length, int) and length > 0 else 'replies'}"
                f" identical to the 16-bit model's on {round(rate * count)} of {count} prompts"
            )
        )
    match = item.get("token_match_rate")
    if isinstance(match, (int, float)):
        parts.append(f"{match:.0%} of those tokens the same")
    if item.get("sanity_passed") is not None:
        length = item.get("rollout_tokens")
        replies = f"{length}-token replies" if isinstance(length, int) and length > 0 else "replies"
        parts.append(
            f"{replies} sane" if item["sanity_passed"] else "reply warnings (see quantized.json)"
        )
    speed = item.get("generated_tokens_per_second")
    if isinstance(speed, (int, float)):
        parts.append(
            f"{speed:.1f} tok/s generated"
            + (f" on {item['measured_on']}" if item.get("measured_on") else "")
        )
    lc = item.get("long_context_recall")
    if isinstance(lc, Mapping) and isinstance(lc.get("total"), int) and lc["total"] > 0:
        mx = (
            f" (up to {lc['max_length']:,} tokens)"
            if isinstance(lc.get("max_length"), int) and lc["max_length"] > 0
            else ""
        )
        parts.append(f"long-context recall {lc['passed']}/{lc['total']}{mx}")
    av = item.get("agent_verdict")
    if isinstance(av, Mapping) and isinstance(av.get("total"), int) and av["total"] > 0:
        reg = (
            f" [regressed: {', '.join(str(e) for e in av['regressed_envs'])}]"
            if av.get("regressed_envs")
            else ""
        )
        parts.append(
            (
                f"agent verdict {av['quant_passed']}/{av['total']} (ref {av['ref_passed']}/"
                f"{av['total']}){reg}"
            )
        )
    return ", ".join(parts)


def _verdict_line(item: Mapping[str, Any]) -> str:
    if item.get("missing"):
        return f"verdict {item['stage_id']}: no comparison could be read ({item['missing']})"
    return ", ".join(
        p for p in (f"verdict {item['stage_id']}: {item.get('file')}", comparison_line(item)) if p
    )


def _render_pipeline_plain(document: Mapping[str, Any]) -> list[str]:
    stages = [s for s in (document.get("stages") or ()) if isinstance(s, Mapping)]
    lines = [
        f"Pipeline: {document.get('name') or 'pipeline'}",
        f"Model: {document.get('model')}",
        f"Stages: {len(stages)}",
        f"Final artifact: {document.get('final_artifact')}",
    ]
    lines.extend(
        (
            f"Stage {s.get('stage_id')} ({s.get('kind')}): {s.get('status')} -> "
            f"{s.get('output_artifact')}"
        )
        for s in stages
    )
    lines.extend(_verdict_line(item) for item in document.get("verdicts") or ())
    return lines


def _render_pipeline_lines(document: Mapping[str, Any], *, markdown: bool = False) -> list[str]:
    name = document.get("name") or "pipeline"
    stages = [s for s in (document.get("stages") or ()) if isinstance(s, Mapping)]
    if markdown:
        lines = [
            f"# Pipeline: {name}",
            "",
            f"- **Model:** `{document.get('model')}`",
            f"- **Stages:** {len(stages)}",
            (
                f"- **Final artifact:** `{document.get('final_artifact')}` ("
                f"{document.get('final_artifact_kind')})"
            ),
        ]
        if document.get("reference_16bit"):
            lines.append(f"- **16-bit reference:** `{document.get('reference_16bit')}`")
        if stages:
            lines += [
                "",
                "## Stages",
                *(
                    (
                        f"- `{s.get('stage_id')}` ({s.get('kind')}): {s.get('status')} -> `"
                        f"{s.get('output_artifact')}` ({s.get('artifact_kind')})"
                    )
                    for s in stages
                ),
            ]
        verdicts = document.get("verdicts") or []
        if verdicts:
            lines += ["", "## Verdict", *(f"- {_verdict_line(item)}" for item in verdicts)]
        problems = document.get("integrity_problems") or []
        if problems:
            lines += ["", "## Evidence integrity", *(f"- MISMATCH: {p}" for p in problems)]
        return lines
    lines = [f"Pipeline: {name}", f"Model: {document.get('model')}", f"Stages: {len(stages)}"]
    lines.extend(
        (
            f"  - {s.get('stage_id')} ({s.get('kind')}): {s.get('status')} -> "
            f"{s.get('output_artifact')} ({s.get('artifact_kind')})"
        )
        for s in stages
    )
    lines.append(
        f"Final artifact: {document.get('final_artifact')} ({document.get('final_artifact_kind')})"
    )
    if document.get("reference_16bit"):
        lines.append(f"16-bit reference: {document.get('reference_16bit')}")
    lines.extend(_verdict_line(item) for item in document.get("verdicts") or ())
    lines.extend(f"  MISMATCH: {p}" for p in document.get("integrity_problems") or ())
    return lines


def _integrity_refusal(subject: str, where: str) -> str:
    return (
        f"error: {subject}'s integrity check failed (see {where}): the record, or a file it "
        "points at, does not match the digest recorded for it or has none to check, so its "
        "verdict is not evidence of anything: do not treat its verdict as true or consume "
        "its artifact; restore the original files if they were changed, or run again into a "
        "new directory."
    )


def cmd_explain(args: Any) -> int:
    as_json, as_md, as_plain = (
        bool(getattr(args, f, False)) for f in ("as_json", "as_md", "as_plain")
    )
    if as_json + as_md + as_plain > 1:
        one = "--json, --md and --plain are renderings of one explanation; pick one."
        print(f"error: {one}", file=sys.stderr)
        record_refusal(ActuatorRefusal(one))
        return EXIT_REFUSED
    from actuator.audit import narrate

    run_dir = Path(args.run_dir)
    bundle_dir = _resolve_explain_bundle_dir(run_dir)
    has_receipt = (run_dir / "receipt.json").is_file()
    where_json = "integrity_problems in the emitted document"
    pipeline_doc = _read_pipeline_receipt(run_dir) if has_receipt else None
    if pipeline_doc is not None:
        problems = verify_pipeline_receipt(run_dir, pipeline_doc)
        document = {
            **pipeline_doc,
            "integrity_problems": problems,
            "verdicts": pipeline_verdicts(run_dir, pipeline_doc.get("stages") or ()),
        }
        subject = "the pipeline"
        code = EXIT_OK
        payload = document
        plainly = _render_pipeline_plain
        lines = _render_pipeline_lines(document, markdown=as_md)
    elif bundle_dir is not None:
        lines, document, bundled_receipt, code = _explain_bundle_dir(
            bundle_dir, as_md=as_md, verbose=getattr(args, "verbose", False)
        )
        subject = "the bundle"
        payload = document
        plainly = lambda doc: _render_bundle_plain(doc, bundled_receipt)
    elif not has_receipt and (run_dir / "search.json").is_file():
        from actuator.search.document import explain_search_dir, render_search_plain

        lines, document = explain_search_dir(run_dir)
        subject = "the search"
        code = search_cli_mod().exit_code(document)
        payload = document
        plainly = render_search_plain
    else:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        subject = "the run"
        if not has_receipt:
            from actuator.recipes.pipeline import REFUSED_FILE

            refused = run_dir / REFUSED_FILE
            if refused.is_file():
                raise ActuatorRefusal(
                    (
                        f"The run was refused and ended with no receipt ({refused}): "
                        f"{refused.read_text(encoding='utf-8').strip()}"
                    )
                )
        if as_json or as_md:
            brief = narrate.compile_brief(args.run_dir)
            document = read_receipt(args.run_dir)
            problems = list(brief.evidence)
            payload = brief.as_dict()
            lines = narrate.render_brief_md(brief)
            where_json = "'evidence' in the emitted document"
        else:
            document = read_receipt(args.run_dir)
            checked, problems = verify_receipt(args.run_dir, document)
            lines = render_receipt(document, verbose=getattr(args, "verbose", False)) + checked
        document["integrity_problems"] = problems
        code = (
            EXIT_BLOCKED if dict(document.get("ship_gate") or {}).get("blocks_export") else EXIT_OK
        )
        plainly = narrate.render_receipt_plain

    plain = (
        [
            *([narrate.PLAIN_UNVERIFIED] if document.get("integrity_problems") else []),
            *plainly(document),
        ]
        if (as_plain or as_json)
        else []
    )
    if as_plain:
        print("\n".join(plain))
        where = "the warning above"
    elif as_json:
        print(json.dumps({**payload, "plain": plain}, indent=2, sort_keys=True))
        where = where_json
    else:
        print("\n".join(lines))
        where = (
            "the Evidence integrity section above"
            if as_md and subject in ("the run", "the pipeline", "the bundle")
            else "the MISMATCH lines above"
        )
    if document.get("integrity_problems"):
        refusal = _integrity_refusal(subject, where)
        print(refusal, file=sys.stderr)
        record_refusal(ActuatorRefusal(refusal))
        return EXIT_REFUSED
    return code
