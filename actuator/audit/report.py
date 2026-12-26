"""Unified reader and renderer for ``actuator explain``: run, pipeline, bundle, or search."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from actuator.audit import evidence as _ev, narrate as _nar, receipt as _rec, summary as _sum
from actuator.audit.evidence import submap
from actuator.audit.summary import ReceiptSummary, SummarySection, gate_section
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import read_json

WIDTH = 78
NO_CONTROL = (
    "no control system was attached: this run trained the native recipe as declared "
    "and was evaluated against the original"
)
EVIDENCE_NOT_VERIFIED = (
    "This receipt or a file it points at did not verify (a file that is not the bytes "
    "recorded for it, a digest that is missing, or evidence that cannot be read)"
)
PIPELINE_SCHEMA = "actuator.pipeline/v1"
BUNDLE_MANIFEST = "bundle_manifest.json"
_HEADER = {
    "run / model": "{id}  on  {model}",
    "judged": "{judged}",
    "transform": "{transform}< on {dataset}>< via {backend}>",
    "budget / seed": "{budget_steps} steps · seed {seed}",
    "recipe": "{source}",
    "teacher model": "{teacher_model}",
    "distill temperature": "{distill_temperature}",
    "reward": "{reward}",
    "tools": "{tools}",
    "environment": "{environment}",
    "control": "{control}",
    "artifact kind": "{artifact_kind}",
    "access scope": "{acl_scope}",
    "config": "{provenance.config_sha256}",
    "code": "{code}",
}
_BUNDLE_PARTS = {
    "has_adapter": "model adapter",
    "has_harness_patch": "harness patch",
    "has_verdict": "paired verdict",
    "has_receipt": "bundled receipt",
}
_STAGE_LINE = "({kind}): {status}< -> {output_artifact}>< ({artifact_kind})>"
_BUNDLE_HEAD = (
    "Exported {kind_words} bundle (access scope '{scope}'<, SHA-256 {bundle_sha256}>): "
    "contains {parts}; {verified_file_count} of {file_count} file(s) verified against "
    f"{BUNDLE_MANIFEST}< ({{broken}} integrity problem(s))>."
)
_COMPARISON = (
    "KLD {kld_mean:.4f}< ± {spread}>< ({context:,}-token windows{asked})>",
    "same top token {top_token_agreement:.1%}",
    "{compared} identical to the 16-bit model's on {exact} of {n_prompts} prompts",
    "{token_match_rate:.0%} of those tokens the same",
    "{replies}",
    "{generated_tokens_per_second:.1f} tok/s generated< on {measured_on}>",
    "long-context recall {long_context_recall.passed}/{long_context_recall.total}"
    "< (up to {long_context_recall.max_length:,} tokens)>",
    "agent verdict {agent_verdict.text}",
)


def _row(label: str, value: object) -> str:
    return f"  {label:<30} {value}"


def _spell(value: Any) -> Any:
    return json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value


def _mapped(items: Any, key: str, tpl: str) -> dict[str, str]:
    return {str(m.get(key)): _ev.fill(tpl, m) for m in _ev.maps(items)}


def _ev_rows(doc: Mapping[str, Any], verbose: bool) -> dict[str, str]:
    ev: dict[str, str] = {}
    for i, b in enumerate(_sum._evidence_bundles(doc)):
        if isinstance(b, str):
            ev[f"unreadable entry {i + 1}"] = b
            continue
        files = filter(None, (b.run_record, *b.artifacts))
        txt = "\n".join(f"{a.path}  {a.sha256[:23]}…" for a in files)
        ev[b.claim] = f"{txt}\n{_spell(b.comparison)}" if verbose and b.comparison else txt
    return ev


def _run_sections(
    summary: ReceiptSummary, *, verbose: bool, with_evidence: bool
) -> list[SummarySection]:
    doc = summary.document
    ctl = doc.get("control")
    prov = submap(doc, "provenance")
    dirty = " (dirty)" if _ev.lookup(prov, "code.dirty") else ""
    head = {
        **submap(doc, "run"),
        "control": None if ctl is None else (NO_CONTROL if ctl == "omitted" else str(ctl)),
        "artifact_kind": summary.artifact_kind,
        "acl_scope": doc.get("acl_scope"),
        "provenance": prov,
        "code": f"{_ev.fill('{code.sha}', prov) or 'unavailable'}{dirty}" if prov else None,
    }
    traded = submap(doc, "traded")
    acts = {
        _ev.fill("step {step} {controller}", a): _ev.fill(
            "[{tag}] {verb}< — {reason}>",
            {"tag": "applied" if a.get("honoured") else "withheld", **a},
        )
        for a in _ev.maps(doc.get("interventions"))
    }
    steps_row = _ev.rows(
        {"steps / wall": "{steps_run}/{budget_steps} · {wall_clock_seconds:.1f}s"}, traded
    )
    knobs = _mapped(traded.get("knobs"), "knob", "{default} -> {final} ({applied_writes} writes)")
    ctrl = {**steps_row, **knobs, **acts, **submap(doc, "control_summary")}
    flow = _mapped(doc.get("flow"), "name", "{status}< ({seconds:.1f}s)><  {detail}>")
    kept = {
        str(
            p.get("probe")
        ): f"{_sum._met_verdict(p.get('met'))}  ({_ev.fill('{declared}) {reason}', p)}"
        for p in _ev.maps(doc.get("preserved"))
    }
    out = [
        SummarySection("run", "Run", _ev.rows(_HEADER, head)),
        SummarySection("flow", "Flow", flow),
        SummarySection("training", "Training", dict(sorted(submap(doc, "training").items()))),
        SummarySection("preserved", "What was preserved", kept),
        *summary.sections,
        SummarySection("control", "Control", ctrl),
        gate_section(submap(doc, "ship_gate")),
        SummarySection("export", "Export", dict(sorted(submap(doc, "export").items()))),
    ]
    if verbose:
        tpl = "v{version} n={n}< seed={seed}><  {provenance.sha256}>"
        packs = {n: _ev.fill(tpl, m) for n, m in sorted(submap(doc, "probe_packs").items())}
        out.append(SummarySection("probe_packs", "Probe pack provenance", packs))
    if with_evidence:
        out.append(SummarySection("evidence", "Evidence", _ev_rows(doc, verbose)))
    return out


def integrity_lines(problems: Sequence[str]) -> list[str]:
    if not problems:
        return []
    return [
        "\n  EVIDENCE INTEGRITY",
        *(_row("MISMATCH", p) for p in problems),
        f"  {EVIDENCE_NOT_VERIFIED}. Its numbers and verdict are not established by these files.",
    ]


def text_report(
    title: str, sections: Sequence[SummarySection], problems: Sequence[str]
) -> list[str]:
    out = ["=" * WIDTH, f"  Actuator — {title}", "=" * WIDTH]
    for sec in sections:
        lines: list[str] = []
        for label, value in sec.rows.items():
            first, *more = str(_spell(value)).split("\n")
            lines += [_row(label, first), *(_row("", line) for line in more)]
        lines += [_row("WARNING", w) for w in sec.warnings]
        if not lines and sec.headline:
            lines = [f"  {sec.headline}"]
        if lines:
            out += [f"\n  {sec.title.upper()}", *lines]
    return [*out, *integrity_lines(problems), "=" * WIDTH]


def _cell(value: Any) -> str:
    flat = " ".join(str(_spell(value)).split()).replace("|", "\\|")
    return flat if isinstance(value, str) or len(flat) <= 240 else flat[:237] + "..."


def markdown_report(
    title: str, sections: Sequence[SummarySection], problems: Sequence[str], verified: str
) -> list[str]:
    out = [f"# {title}", "", "*Compiled by `actuator explain --md`. Deterministic.*", ""]
    for sec in sections:
        base = list(sec.bullets or filter(None, [sec.headline]))
        joined = " ".join(base)
        said = [*(f"WARNING: {w}" for w in sec.warnings if w not in joined), *base]
        lines = [
            f"> **WARNING:** {s[9:]}\n" if s.upper().startswith("WARNING: ") else f"* {s}"
            for s in said
        ]
        all_said = " ".join(said)
        rows = {
            k: v for k, v in sec.rows.items() if not (str(v).endswith(".") and str(v) in all_said)
        }
        if rows:
            hdr = ("", "| | |", "|---|---|")
            lines += [*hdr, *(f"| {_cell(k)} | {_cell(v)} |" for k, v in rows.items())]
        if lines:
            out += [f"## {sec.title}", "", *lines, ""]
    bad = [f"**MISMATCH.** {EVIDENCE_NOT_VERIFIED}:", "", *(f"* {p}" for p in problems)]
    return [*out, "## Evidence integrity", "", *(bad if problems else [verified]), ""]


@dataclass(frozen=True)
class Report:
    kind: str
    folder: Path
    document: dict[str, Any]
    problems: tuple[str, ...]
    receipt: dict[str, Any] | None = None
    files: Mapping[str, Any] = field(default_factory=dict)
    lines: Sequence[str] = ()

    @property
    def blocks_export(self) -> bool:
        return self.kind != "pipeline" and bool(
            submap(self.document, "ship_gate").get("blocks_export")
        )

    def brief(self) -> dict[str, Any]:
        return _nar.brief_document(self.document, self.problems)

    def _sections(
        self, *, verbose: bool = False, with_evidence: bool = False
    ) -> list[SummarySection]:
        doc = self.document
        if self.kind == "run":
            s = _sum.summarize_receipt(doc, evidence_problems=self.problems)
            return _run_sections(s, verbose=verbose, with_evidence=with_evidence)
        if self.kind == "pipeline":
            name = str(doc.get("name") or "Pipeline")
            vs = {f"{v['stage_id']} {v.get('file', '')}": _verdict_line(v) for v in doc["verdicts"]}
            hdr = _ev.rows(
                {
                    "model": "{model}",
                    "final artifact": "{final_artifact}< ({final_artifact_kind})>",
                    "16-bit reference": "{reference_16bit}",
                },
                doc,
            )
            st = _mapped(doc.get("stages"), "stage_id", _STAGE_LINE)
            return [
                SummarySection("pipeline", name, hdr),
                SummarySection("stages", "Stages", st),
                SummarySection("verdicts", "Verdict", vs),
            ]
        bkeys = (
            "bundle_dir",
            "artifact_kind",
            "acl_scope",
            "bundle_sha256",
            "run_id",
            "model",
            "transform",
        )
        rows = {
            **{k.replace("_", " "): doc[k] for k in bkeys if doc.get(k)},
            "contents": ", ".join(v for k, v in _BUNDLE_PARTS.items() if doc[k]),
            "verified files": f"{doc['verified_file_count']} / {doc['file_count']}",
        }
        hv = doc["harness_verdict"] or doc["verdict_summary"]
        inner = {**doc, "acl_scope": None, "harness_verdict": hv}
        out = [SummarySection("bundle", "Bundle", rows), *_sum.summarize_receipt(inner).sections]
        for step, v in submap(hv, "verdicts").items():
            sec = _sum.harness_section(v)
            if sec:
                out.append(replace(sec, title=f"Harness verdict of {step}"))
        if doc["ship_gate"]:
            out.append(gate_section(doc["ship_gate"]))
        if verbose:
            digs = {r: str(submap(self.files, r).get("sha256")) for r in sorted(self.files)}
            out.append(SummarySection("files", "Bundled files", digs))
        return out

    def text(self, *, verbose: bool = False) -> list[str]:
        if self.kind == "search":
            return list(self.lines)
        titles = {"run": "run receipt", "bundle": "exported bundle", "pipeline": "pipeline receipt"}
        secs = self._sections(verbose=verbose, with_evidence=self.kind == "run")
        return text_report(titles[self.kind], secs, self.problems)

    def markdown(self) -> list[str]:
        if self.kind == "search":
            return list(self.lines)
        doc = self.document
        if self.kind == "run":
            title = f"Receipt, explained — `{submap(doc, 'run').get('id', '')}`"
            ok = "Every artifact this receipt points at re-derives the digest it recorded."
        else:
            lbl = "Exported bundle" if self.kind == "bundle" else "Pipeline"
            title = f"{lbl}: {doc.get('artifact_kind' if self.kind == 'bundle' else 'name')}"
            ok = "Every recorded digest matches the file it was recorded for."
        return markdown_report(title, self._sections(), self.problems, ok)

    def plain(self) -> list[str]:
        if self.kind == "search":
            from actuator.search.document import render_search_plain

            return render_search_plain(self.document)
        if self.kind == "pipeline":
            return _render_pipeline_plain(self.document)
        if self.kind == "bundle":
            return _render_bundle_plain(self.document, self.receipt)
        return _nar.render_receipt_plain(self.document)


def explained(folder: str | Path) -> tuple[Report, int]:
    from actuator.recipes.pipeline.types import EXIT_BLOCKED, EXIT_OK, REFUSED_FILE
    from actuator.search import cli, document

    root = Path(folder)
    if not (root / _sum.RECEIPT_FILENAME).is_file() and find_bundle(root) is None:
        if (root / "search.json").is_file():
            lines, doc = document.explain_search_dir(root)
            rep = Report("search", root, doc, tuple(doc["integrity_problems"]), lines=lines)
            return rep, cli.exit_code(doc)
        refused = root / REFUSED_FILE
        if refused.is_file():
            body = refused.read_text(encoding="utf-8").strip()
            raise ActuatorRefusal(
                f"The run was refused and ended with no receipt ({refused}): {body}"
            )
    rep = read_report(root)
    return rep, EXIT_BLOCKED if rep.blocks_export else EXIT_OK


def read_report(folder: str | Path) -> Report:
    root = Path(folder)
    pipe = read_pipeline_receipt(root)
    if pipe is not None:
        probs = verify_pipeline_receipt(root, pipe)
        vs = pipeline_verdicts(root, pipe.get("stages") or ())
        return Report(
            "pipeline", root, {**pipe, "integrity_problems": probs, "verdicts": vs}, tuple(probs)
        )
    bundle = find_bundle(root)
    if bundle is not None:
        return read_bundle(bundle)
    rec = _rec.read_receipt(root)
    return Report("run", root, rec, tuple(_rec.verify_receipt(root, rec)[1]), receipt=rec)


def read_pipeline_receipt(folder: Path) -> dict[str, Any] | None:
    raw = read_json(folder / _sum.RECEIPT_FILENAME)
    return raw if raw and raw.get("schema") == PIPELINE_SCHEMA else None


def _check_digest(path: Path, expected: Any, label: str, prefix: str = "") -> list[str]:
    out = [f"{prefix}{p}" for p in _ev.digest_problems(path)]
    actual = _ev.digest_file(path)
    if expected and actual != expected:
        out.append(f"{label}: digest mismatch (expected {expected}, got {actual})")
    return out


def _quantized_path(folder: Path, stage: Mapping[str, Any]) -> Path:
    path = folder / str(stage.get("stage_id")) / "quantized.json"
    made = stage.get("output_artifact")
    return Path(made) / "quantized.json" if made and not path.is_file() else path


def verify_pipeline_receipt(folder: Path, document: Mapping[str, Any]) -> list[str]:
    from actuator.recipes.pipeline import _compute_artifact_digest

    probs = _ev.digest_problems(folder / _sum.RECEIPT_FILENAME)
    root = folder.resolve()
    for stage in _ev.maps(document.get("stages")):
        sid = str(stage.get("stage_id"))
        rel = stage.get("receipt_path")
        path = (folder / rel).resolve() if rel else None
        rec: dict[str, Any] = {}
        if path and not (path.is_relative_to(root) and path.is_file()):
            probs.append(f"{rel}: missing stage receipt")
        elif path:
            probs += _check_digest(path, stage.get("receipt_sha256"), str(rel))
            parsed = read_json(path)
            if parsed is None:
                probs.append(f"{rel}: malformed stage receipt JSON")
            rec = parsed or {}
        if stage.get("kind") != "eval":
            continue
        verdict = _quantized_path(folder, stage)
        want = stage.get("quantized_sha256") or rec.get("quantized_sha256")
        if verdict.is_file():
            probs += _check_digest(verdict, want, f"{sid}/quantized.json", f"{sid}/")
            if not isinstance((read_json(verdict) or {}).get("files"), list):
                probs.append(f"{sid}/quantized.json: malformed quantized verdict JSON")
        elif want:
            probs.append(f"{sid}/quantized.json: missing quantized verdict")
        made = rec.get("output_artifact")
        want_dig = rec.get("artifact_digest")
        if made and path and want_dig:
            cur = _compute_artifact_digest(made, path.parent)
            if cur != want_dig:
                probs.append(
                    f"{sid}: stage artifact digest mismatch (expected {want_dig}, got {cur})"
                )
    return probs


def _long_context(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    rc = submap(doc, "long_context_recall")
    rows = _ev.maps(rc.get("lengths"))
    if not rows and not rc.get("overall_total"):
        return None
    ref = rc.get("reference_overall_passed")
    extra = {} if ref is None else {"reference_passed": ref}
    return {
        "passed": rc.get("overall_passed", 0),
        "total": rc.get("overall_total", 0),
        "max_length": max((_ev.whole(r.get("context")) or 0 for r in rows), default=0) or None,
        "kv_quant": rc.get("kv_quant"),
        "lengths": rows,
        **extra,
    }


def _agent_verdict(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    v = submap(doc, "agent_verdict")
    envs = dict(submap(v, "envs"))
    sch = submap(submap(v, "tool_call_json"), "schema_adherence")
    scored = {"tool_call_json": sch, **envs} if sch else envs
    if not scored:
        return None
    ov = submap(v, "overall")
    keys = ("quant_passed", "ref_passed", "total")
    tots = {k: ov.get(k, sum(int(s.get(k) or 0) for s in scored.values())) for k in keys}
    worse = [
        n
        for n, s in scored.items()
        if (s.get("quant_passed") or 0) < (s.get("ref_passed") or 0)
        and s.get("p_one_sided", s.get("p_value", 1.0)) <= 0.05
    ]
    tpl = "{quant_passed}/{total} (ref {ref_passed}/{total})< [regressed: {worse}]>"
    text = _ev.fill(tpl, {**tots, "worse": ", ".join(worse) or None})
    return {**tots, "regressed_envs": worse, "envs": envs, "text": text}


def verdict_item(
    doc: Mapping[str, Any], entry: Mapping[str, Any], *, include_document_verdicts: bool = True
) -> dict[str, Any]:
    div = submap(entry, "divergence_at_32")
    srcs = (entry, doc) if include_document_verdicts else (entry,)
    vkeys = (
        "file",
        "type",
        "kld_mean",
        "kld_stderr",
        "top_token_agreement",
        "generated_tokens_per_second",
    )
    return {
        **{k: entry.get(k) for k in vkeys},
        **{k: div.get(k) for k in ("exact_match_rate", "n_prompts", "rollout_tokens")},
        "token_match_rate": div.get("token_match_rate_32"),
        "sanity_passed": submap(entry, "sanity").get("passed"),
        "measured_on": submap(entry, "measured_on").get("backends"),
        "context": doc.get("context"),
        "requested_context": doc.get("requested_context"),
        "long_context_recall": next(filter(None, map(_long_context, srcs)), None),
        "agent_verdict": next(filter(None, map(_agent_verdict, srcs)), None),
    }


def _read_quantized(path: Path) -> list[dict[str, Any]] | None:
    doc = read_json(path)
    if not isinstance(doc, Mapping) or not isinstance(doc.get("files"), list):
        return None
    fb = (
        [{"file": doc.get("runtime") or "eval"}]
        if _long_context(doc) or _agent_verdict(doc)
        else []
    )
    entries = _ev.maps(doc["files"]) or fb
    return [verdict_item(doc, e, include_document_verdicts=i == 0) for i, e in enumerate(entries)]


def step_quantized_lines(
    steps: Sequence[Mapping[str, Any]], run_dir: str | Path | None
) -> list[str]:
    root = Path(run_dir) if run_dir is not None else None
    out: list[str] = []
    for s in steps:
        if s.get("kind") != "eval_quantized":
            continue
        mf = submap(submap(s, "metrics"), "measurement_files").get("quantized")
        fb = root / "steps" / str(s.get("step_id") or "") / "quantized.json" if root else None
        for cand in (mf, s.get("artifact_path"), fb):
            if cand and Path(str(cand)).is_file():
                out.extend(
                    filter(None, map(comparison_line, _read_quantized(Path(str(cand))) or ()))
                )
                break
    return out


def pipeline_verdicts(folder: Path, stages: Sequence[Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for stage in _ev.maps(stages):
        if stage.get("kind") != "eval":
            continue
        named = {"stage_id": str(stage.get("stage_id"))}
        path = _quantized_path(folder, stage)
        items = _read_quantized(path)
        found.extend(
            [{**named, "missing": str(path)}]
            if items is None
            else [{**named, **it} for it in items]
        )
    return found


def comparison_line(item: Mapping[str, Any]) -> str:
    n_tok = _ev.whole(item.get("rollout_tokens"))
    sp = _ev.finite(item.get("kld_stderr"))
    n_p = _ev.whole(item.get("n_prompts"))
    rate = _ev.finite(item.get("exact_match_rate")) if n_p else None
    asked = _ev.whole(item.get("requested_context"))
    read = _ev.whole(item.get("context"))
    ask_s = (
        f"; {asked:,} was asked for, {read:,} is the most the comparison reads"
        if asked and read and asked != read
        else ""
    )
    facts: dict[str, Any] = {
        **item,
        "spread": None if sp is None else (f"{sp:.4f}" if sp >= 5e-5 else f"{sp:.1g}"),
        "exact": None if rate is None else round(rate * (n_p or 0)),
        "asked": ask_s,
        "compared": f"first {n_tok} tokens" if n_tok else "replies",
        "replies": {
            True: f"{n_tok}-token replies sane" if n_tok else "replies sane",
            False: "reply warnings (see quantized.json)",
        }.get(item.get("sanity_passed")),
    }
    return ", ".join(filter(None, (_ev.fill(part, facts) for part in _COMPARISON)))


def _verdict_line(item: Mapping[str, Any]) -> str:
    if item.get("missing"):
        return f"no comparison could be read ({item['missing']})"
    return ", ".join(filter(None, (str(item.get("file")), comparison_line(item))))


def _render_pipeline_plain(doc: Mapping[str, Any]) -> list[str]:
    stages = _ev.maps(doc.get("stages"))
    return [
        f"Pipeline: {doc.get('name') or 'pipeline'}",
        f"Model: {doc.get('model')}",
        f"Stages: {len(stages)}",
        f"Final artifact: {doc.get('final_artifact')}",
        *(f"Stage {s.get('stage_id')} {_ev.fill(_STAGE_LINE, s)}" for s in stages),
        *(f"Verdict {v['stage_id']}: {_verdict_line(v)}" for v in doc.get("verdicts") or ()),
    ]


def find_bundle(path: Path) -> Path | None:
    if path.is_file() and path.name == BUNDLE_MANIFEST:
        return path.parent
    if (path / BUNDLE_MANIFEST).is_file():
        return path
    nested = path / "bundle"
    if not (path / _sum.RECEIPT_FILENAME).is_file() and (nested / BUNDLE_MANIFEST).is_file():
        return nested
    return None


def read_bundle(bundle_dir: Path) -> Report:
    from actuator.eval.harness_verdict import verify_harness_bundle
    from actuator.harness.contracts import normalize_reasoning

    verified, probs = verify_harness_bundle(bundle_dir)
    man = read_json(bundle_dir / BUNDLE_MANIFEST) or {}
    files = submap(man, "files")
    rec = read_json(bundle_dir / _sum.RECEIPT_FILENAME)
    rec = rec if rec and rec.get("schema") == _sum.RECEIPT_SCHEMA else None
    run = submap(rec, "run")
    hv = read_json(bundle_dir / "verdict.json") or submap(rec, "harness_verdict")
    sm = submap(man, "verdict_summary")
    adp = read_json(bundle_dir / "adapter" / "adapter_config.json") or {}
    tr = (
        submap(man, "trained_reasoning")
        or submap(hv, "trained_reasoning")
        or submap(rec, "trained_reasoning")
    )
    ju = submap(hv, "evaluated_reasoning")
    broken = 0 if verified else sum(any(rel in p for p in probs) for rel in files)
    doc: dict[str, Any] = {
        "schema": "actuator.bundle_explain/v1",
        "bundle_dir": str(bundle_dir),
        "manifest_schema": man.get("schema"),
        "artifact_kind": str(man.get("artifact_kind") or "bundle"),
        **{k: str(man.get(k) or "").strip() or None for k in ("acl_scope", "bundle_sha256")},
        **{part: bool(man.get(part)) for part in _BUNDLE_PARTS},
        "verified": verified,
        "file_count": len(files),
        "verified_file_count": len(files) - broken,
        "integrity_problems": list(probs),
        "model": run.get("model") or adp.get("base_model_name_or_path"),
        "run_id": run.get("id"),
        "transform": run.get("transform"),
        **{k: dict(submap(rec, k)) or None for k in ("ship_gate", "heldout")},
        "harness_verdict": dict(hv) or None,
        "verdict_summary": dict(sm) or None,
        "trained_reasoning": normalize_reasoning(tr) if tr else None,
        "evaluated_reasoning": normalize_reasoning(ju) if ju else None,
        "reasoning_warning": hv.get("reasoning_warning") or sm.get("reasoning_warning"),
    }
    return Report("bundle", bundle_dir, doc, tuple(probs), receipt=rec, files=files)


def _render_bundle_plain(
    doc: Mapping[str, Any], receipt: Mapping[str, Any] | None = None
) -> list[str]:
    ctx = {
        **doc,
        "kind_words": str(doc["artifact_kind"]).replace("_", " "),
        "scope": doc["acl_scope"] or "unspecified",
        "parts": ", ".join(v for k, v in _BUNDLE_PARTS.items() if doc.get(k)) or "manifest files",
        "broken": len(doc["integrity_problems"]) or None,
    }
    out = [_ev.fill(_BUNDLE_HEAD, ctx)]
    held = _ev.fill("<run {run_id}><, model {model}>", doc).removeprefix(", ")
    if held:
        out.append(f"Bundled provenance records {held}.")
    hv = doc["harness_verdict"] or doc["verdict_summary"]
    if receipt:
        try:
            out += _nar.render_receipt_plain(receipt)
        except (KeyError, TypeError, ValueError):
            out.append(
                _ev.fill("Bundled ship-gate verdict: {status}< ({reason})>.", doc["ship_gate"])
            )
    if hv and not submap(receipt, "harness_verdict"):
        for v in (submap(hv, "verdicts") or {"": hv}).values():
            out += _nar.plain_harness_verdict(v)
    elif doc["reasoning_warning"] and not hv:
        out.append(f"Warning: {doc['reasoning_warning']}")
    if doc["has_adapter"] and not hv and not submap(receipt, "trained_reasoning"):
        from actuator.harness.contracts import reasoning_advice

        out.append(reasoning_advice(doc["trained_reasoning"]) or "")
    return [line for line in out if line]
