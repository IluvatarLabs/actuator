"""Deterministic fixed-width receipt rendering and canonical receipt constants/helpers (pure stdlib)."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.audit._receipt_render_sections import (
    _HEAL_SIGNAL_KEYS as _HEAL_SIGNAL_KEYS,
    NO_CONTROL as NO_CONTROL,
    WIDTH,
    _behavioral_audit_block,
    _canary_block,
    _epistemic_block,
    _finite_number as _finite_number,
    _harness_verdict_block,
    _interventions_block,
    _judge_block,
    _kl_block,
    _listed,
    _reasoning_rows as _reasoning_rows,
    _redteam_block,
    _refusals_block,
    _render_canary as _render_canary,
    _row,
    _safety_audit_block,
    _science_canary_block,
    _surgery_block,
    _traded_block,
    _trained_reasoning_block,
    normalize_surgery_heal as normalize_surgery_heal,
)
from actuator.audit.evidence import EvidenceBundle

RECEIPT_SCHEMA = "actuator.receipt/v1"
RECEIPT_FILENAME = "receipt.json"
EVIDENCE_NOT_VERIFIED = (
    "This receipt or a file it points at did not verify (a file that is not the bytes "
    "recorded for it, a digest that is missing, or evidence that cannot be read)"
)
_INTEGRITY_AUDIT_VERDICTS = {
    "Checked": "No shortcuts found",
    "VectorExposed": "Some answers look suspicious",
    "AgentViolation": "Broke the rules",
    "NotApplicable": "Nothing to check",
}

_HELDOUT_MEASURES = {
    "nll": "mean loss per answer token (lower is better)",
    "bits_per_byte": "bits per UTF-8 byte on unseen answers (lower is better; tokenizer-invariant)",
    "margin": "chosen minus rejected log-likelihood (higher is better)",
    "reward": (
        "the recipe's reward on a greedy answer, or its mean over sampled answers (higher is "
        "better)"
    ),
    "pairwise_accuracy": "chosen answer scored above the rejected one (higher is better)",
    "task_reward": (
        "each task's reward from its own tests, after the model played it once in its "
        "container (higher is better)"
    ),
    "mrr@10": "mean reciprocal rank of the relevant document in top-10 retrieval (higher is better)",
    "ndcg@10": "normalized discounted cumulative gain of top-10 reranked results (higher is better)",
    "similarity": "cosine similarity alignment with gold relevance labels (higher is better)",
}


def _evidence_bundles(document: Mapping[str, Any]) -> list[EvidenceBundle | str]:
    if "evidence" not in document:
        return ["evidence unreadable: the receipt records no verifiable evidence"]
    evidence = document["evidence"]
    if not isinstance(evidence, list):
        return [f"evidence unreadable: a list of bundles, not {type(evidence).__name__}"]
    bundles: list[EvidenceBundle | str] = []
    for raw in evidence:
        try:
            bundles.append(EvidenceBundle.from_dict(raw))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            bundles.append(f"evidence bundle unreadable: {exc}")
    return bundles


def _clip(text: Any, width: int = WIDTH - 34) -> str:
    flat = " ".join(str("" if text is None else text).split()) or "(none)"
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _wrap(indent: str, text: str, width: int = WIDTH) -> list[str]:
    return textwrap.wrap(text, width=width, initial_indent=indent, subsequent_indent=indent + "  ")


def _training_block(document: Mapping[str, Any]) -> list[str]:
    if "training" not in document:
        return []
    training = document["training"]
    out = [
        (
            "\n  TRAINING  (read back from the trainer after it ran; method is the recipe's "
            "kind it was built from)"
        )
    ]
    if training is None:
        return [*out, _row("  ", "not recorded: this host read nothing back from its trainer")]
    unmeasured = dict(training.get("unmeasured") or {})
    for key in sorted(set(training) - {"unmeasured"}):
        value = training[key]
        if value is None:
            value = (
                "none"
                if key in ("lora", "quantization")
                else "not recorded" + (f": {unmeasured[key]}" if key in unmeasured else "")
            )
        elif isinstance(value, (dict, list)):
            value = json.dumps(value, sort_keys=True)
        out.append(_row(f"  {key}", value))
    return out


def _heldout_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("heldout")
    if not block:
        return []
    low, high = block["interval"]
    level = 100 * block.get("confidence", 0.95)
    unscored = block.get("unscored") or 0
    tasks = block["metric"] == "task_reward"
    out = [
        "\n  HELD-OUT TASKS  (the task set's unseen tasks; the gate's heldout check)"
        if tasks
        else "\n  HELD-OUT EXAMPLES  (the user's own unseen rows; the gate's heldout check)",
        _row("  measure", f"{block['metric']}: {_HELDOUT_MEASURES.get(block['metric'], '')}"),
        _row(
            "  per task" if tasks else "  per row",
            (
                f"better on {block['better']} · worse on {block['worse']} · same on "
                f"{block['ties']} of {block['n']}   p(one-sided)={block['p_value']:.3g}"
            )
            + (f"   ({unscored} that could not be scored, left out)" if unscored else ""),
        ),
        _row(
            "  net share better",
            (
                f"{block['delta']:+.3f}  {level:g}% interval [{low:+.3f}, {high:+.3f}]   "
                f"verdict {block['verdict']}"
            ),
        ),
    ]
    wilc = block.get("wilcoxon")
    if wilc:
        ci = block.get("bootstrap_ci")
        md = block.get("mean_delta")
        ci_text = f"  bootstrap CI [{ci[0]:+.4g}, {ci[1]:+.4g}]" if ci else ""
        out.append(
            _row(
                "  continuous delta",
                (
                    f"mean improvement {f'{md:+.4g}' if md is not None else 'non-finite'}"
                    f"{ci_text}   Wilcoxon p(reg)={wilc['p_regression']:.3g} p(imp)="
                    f"{wilc['p_improvement']:.3g}"
                ),
            )
        )
    sanity = block.get("generation_sanity")
    if sanity and sanity.get("n_examples"):
        eos_b = sanity.get("eos_rate_base")
        eos_t = sanity.get("eos_rate_trained")
        eos_text = (
            f"EOS {100.0 * eos_b:.0f}% -> {100.0 * eos_t:.0f}%"
            if eos_b is not None and eos_t is not None
            else (f"EOS {100.0 * eos_t:.0f}%" if eos_t is not None else "EOS n/a")
        )
        out.append(
            _row(
                "  generation sanity",
                (
                    f"{'passed' if sanity.get('passed') else 'WARNING'} ("
                    f"{sanity['n_examples']} examples; {eos_text}; loops "
                    f"{sanity.get('loop_count_trained', 0)}; empty "
                    f"{sanity.get('empty_count_trained', 0)})"
                ),
            )
        )
        out.extend(_row("    warning", w, indent=2) for w in sanity.get("warnings") or ())
    judged_prec = block.get("judged_precision") or document.get("judged_precision")
    if judged_prec:
        export_prec = block.get("export_precision") or document.get("export_precision")
        out.append(
            _row(
                "  judged precision",
                f"{judged_prec} (export: {export_prec})" if export_prec else str(judged_prec),
            )
        )
    judged_note = block.get("judged_model_note") or document.get("judged_model_note")
    if judged_note:
        out.extend(_wrap("    ", f"note: {judged_note}"))
    for model, passes in sorted(dict(block.get("pass_at_k") or {}).items()):
        if passes:
            out.append(
                _row(f"  pass@k, {model}", "  ".join(f"{k} {v:.3f}" for k, v in passes.items()))
            )
    for num, ex in enumerate(block.get("examples") or (), start=1):
        out.append(_row(f"  example {num}", _clip(ex.get("prompt"))))
        for label, key in (
            ("its answer", "reference"),
            ("original", "original"),
            ("trained", "trained"),
        ):
            out.append(_row(f"    {label}", _clip(ex.get(key)), indent=2))
    return out


def _bits_per_byte_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("bits_per_byte")
    if block is None:
        return []
    out = ["\n  COMPRESSION  (tokenizer-invariant bits per byte; lower is better)"]
    if isinstance(block, (int, float)) and not isinstance(block, bool):
        return [*out, _row("  bits per byte", f"{float(block):.4f}")]
    if not isinstance(block, Mapping) or not block:
        return []
    base = block.get("base", block.get("original"))
    trained = block.get("trained")
    delta = block.get("delta")
    if isinstance(base, (int, float)) and isinstance(trained, (int, float)):
        diff = float(delta) if isinstance(delta, (int, float)) else float(trained) - float(base)
        out.append(
            _row(
                "  bits per byte",
                f"original {float(base):.4f} -> trained {float(trained):.4f} ({diff:+.4f})",
            )
        )
    elif isinstance(trained, (int, float)):
        out.append(_row("  bits per byte", f"trained {float(trained):.4f}"))
    else:
        pairs = ", ".join(
            f"{k}={float(v):.4f}"
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            else f"{k}={v}"
            for k, v in sorted(block.items())
        )
        out.append(_row("  bits per byte", pairs))
    trunc = document.get("truncated_rows_excluded_from_bpb")
    if isinstance(trunc, int) and trunc > 0:
        out.append(_row("  truncated excluded", f"{trunc} row(s) excluded from paired BPB"))
    return out


def _vocab_adapt_block(document: Mapping[str, Any]) -> list[str]:
    va = document.get("vocab_adapt")
    if not isinstance(va, Mapping) or not va:
        return []
    out = ["\n  VOCABULARY ADAPTATION"]
    if va.get("original_vocab_size") is not None and va.get("adapted_vocab_size") is not None:
        out.append(
            _row(
                "  vocabulary",
                (
                    f"{va['original_vocab_size']} -> {va['adapted_vocab_size']} (+"
                    f"{va.get('added_count') or 0} tokens)"
                ),
            )
        )
    saved = va.get("tokens_saved_pct")
    if isinstance(saved, (int, float)):
        out.append(_row("  tokens saved", f"{float(saved):.2f}%"))
    if va.get("init_method"):
        out.append(_row("  embedding init", str(va["init_method"])))
    if document.get("primary_metric"):
        out.append(_row("  primary metric", str(document["primary_metric"])))
    return out


def _pre_flight_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("pre_flight")
    if not isinstance(block, Mapping) or not block:
        return []
    out = ["\n  BEFORE TRAINING  (the environment check and the examples kept)"]
    check = block.get("env_check")
    if isinstance(check, Mapping):
        out.append(_row("  environment", f"{check.get('environment')}: {check.get('verdict')}"))
        summary = check.get("summary")
        if isinstance(summary, Sequence) and not isinstance(summary, (str, bytes)):
            out.extend(f"    {line}" for line in summary[:6])
    kept = block.get("filter")
    if isinstance(kept, Mapping):
        lo = kept.get("min_pass")
        hi = kept.get("max_pass")
        band = (
            f"solved {lo:g} to {hi:g} of the time"
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float))
            else "solved sometimes but not always"
        )
        again = ", chosen before with the same settings" if kept.get("reused") else ""
        out.append(
            _row(
                "  examples kept",
                (
                    f"{kept.get('kept')} of {kept.get('of')} prompts, {band} ("
                    f"{kept.get('samples')} answers each by {kept.get('model')}{again})"
                ),
            )
        )
        out.append(
            _row(
                "  left out",
                (
                    f"never solved {kept.get('dropped_all_fail')}, always solved "
                    f"{kept.get('dropped_all_pass')}, solved at another rate "
                    f"{kept.get('dropped_out_of_band')}, not scored "
                    f"{kept.get('dropped_unscored')}"
                ),
            )
        )
    return out


def _integrity_audit_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("integrity_audit")
    if not isinstance(block, Mapping) or not block:
        return []
    verdict = block.get("verdict") or _INTEGRITY_AUDIT_VERDICTS.get(
        str(block.get("status")), "not recorded"
    )
    checked = block.get("checked_episodes")
    source = str(block.get("source") or "answers")
    if checked == 1 and source.endswith("s"):
        source = source[:-1]
    out = [
        "\n  SHORTCUT CHECK  (did the trained model's answers game their checker?)",
        _row(
            "  result",
            f"{verdict}{f' ({checked} {source} read)' if isinstance(checked, int) else ''}",
        ),
    ]
    summary = block.get("summary")
    if isinstance(summary, Sequence) and not isinstance(summary, (str, bytes)):
        out.extend(f"    {line}" for line in summary[:6])
    return out


def _pipeline_steps_block(document: Mapping[str, Any]) -> list[str]:
    steps = document.get("pipeline_steps")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)) or not steps:
        return []
    out = ["\n  PIPELINE STEPS  (multi-step run summary)"]
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        elapsed = (
            f"  ({float(step['elapsed_s']):.1f}s)"
            if isinstance(step.get("elapsed_s"), (int, float))
            else ""
        )
        art = f"  -> {step['artifact_kind']}" if step.get("artifact_kind") else ""
        out.append(
            _row(
                f"  {step.get('step_id') or step.get('id') or 'step'}",
                f"{step.get('kind') or ''}  {step.get('status') or ''}{elapsed}{art}".strip(),
            )
        )
        if step.get("artifact_path"):
            out.append(_row("    artifact", str(step["artifact_path"]), indent=2))
        if step.get("error"):
            out.append(_row("    error", str(step["error"]), indent=2))
    return out


_SECTION_RENDERERS = (
    _heldout_block,
    _bits_per_byte_block,
    _vocab_adapt_block,
    _pipeline_steps_block,
    _harness_verdict_block,
    _trained_reasoning_block,
    _canary_block,
    _science_canary_block,
    _safety_audit_block,
    _behavioral_audit_block,
    _epistemic_block,
    _redteam_block,
    _surgery_block,
    _judge_block,
    _pre_flight_block,
    _integrity_audit_block,
    _refusals_block,
    _kl_block,
    _traded_block,
    _interventions_block,
)


def _render_header_and_flow(document: Mapping[str, Any]) -> list[str]:
    run = document["run"]
    out: list[str] = [
        "=" * WIDTH,
        "  Actuator — run receipt",
        "=" * WIDTH,
        _row("run / model", f"{run['id']}  on  {run['model']}"),
        *([_row("judged", run["judged"])] if run.get("judged") else []),
        _row("transform", f"{run['transform']} on {run['dataset']} via {run['backend']}"),
        _row("objective leverage", run.get("objective_leverage", "unrecorded")),
        _row("budget / seed", f"{run['budget_steps']} steps  ·  seed {run['seed']}"),
        _row("recipe", run["source"]),
    ]
    composed = run.get("named_recipes")
    if composed:
        typed = (
            f"not recorded ({composed.get('reason')}: a typed key changed after train wrote it)"
            if composed["overrides"] is None
            else ", ".join(f"{k}={json.dumps(v)}" for k, v in composed["overrides"].items())
            or "none"
        )
        out.append(_row("named recipes", f"{', '.join(composed['names'])}  ·  overrides: {typed}"))
        for key, value in dict(composed.get("chosen") or {}).items():
            pick, _, why = value.partition(": ")
            out.append(
                _row("chosen", f"actuator train chose {key} {pick} from your data, because {why}")
            )
    if "control" in document:
        out.append(_row("control", document["control"]))
    if run.get("transform") == "distill":
        out.extend(
            [
                _row("teacher", run.get("teacher_model") or "unrecorded"),
                _row("temperature", run.get("distill_temperature", "unrecorded")),
            ]
        )
    out.extend(_row(key, run[key]) for key in ("reward", "tools", "environment") if run.get(key))
    for label, key in (("acl scope", "acl_scope"), ("artifact kind", "artifact_kind")):
        if document.get(key):
            out.append(_row(label, document[key]))
    if document.get("test_reads") is not None:
        out.append(_row("test reads", document["test_reads"]))
    sd = document.get("split_digests")
    if isinstance(sd, Mapping) and sd:
        out.append(
            _row(
                "split digests",
                "  ".join(f"{name}={str(val)[:12]}" for name, val in sorted(sd.items())),
            )
        )
    if run.get("evaluation_vllm"):
        out.append(_row("measured with", "vLLM (evaluation.vllm), on the lm-eval: checks"))
    data = dict(document.get("data") or {})
    unused = data.get("unused_columns")
    if unused:
        out.append(
            _row("not trained on", f"{', '.join(unused)}  (columns; a reward may still read them)")
        )
    if data.get("revision_verified") is False:
        out.append(
            _row(
                "data revision",
                (
                    "not verified: the copy already on this computer was read (the Hub could "
                    "not be asked, or the datasets library was offline)"
                ),
            )
        )
    provenance = dict(document.get("provenance") or {})
    if provenance:
        code = dict(provenance.get("code") or {})
        sha = (code.get("sha") or "unavailable") + (
            " (dirty worktree)" if code.get("dirty") is True else ""
        )
        out.extend(
            [_row("config", provenance.get("config_sha256", "unavailable")), _row("code", sha)]
        )
        if "recipe_sha256" in provenance:
            out.append(_row("recipe digest", provenance["recipe_sha256"] or "not recorded"))
    out.append("\n  FLOW")
    for stage in document["flow"]:
        detail = str(stage["status"])
        if stage.get("seconds") is not None:
            detail += f"   ({stage['seconds']:.1f}s)"
        if stage.get("detail"):
            detail += f"   {stage['detail']}"
        out.append(_row(f"  {stage['name']}", detail))
    return out


def _render_preserved(document: Mapping[str, Any]) -> list[str]:
    out = ["\n  WHAT WAS PRESERVED  (per-setpoint outcome vs reference)"]
    for o in document["preserved"]:
        verdict = "UNMEASURABLE" if o["met"] is None else ("held" if o["met"] else "MISSED")
        out.extend(
            [
                _row(f"  {o['probe']}", f"{o['declared']:<26} {verdict}"),
                _row("    outcome", o["reason"], indent=2),
            ]
        )
        stats = o.get("statistics") or {}
        if stats:
            lo, hi = stats["delta_ci"]
            det = stats["minimal_detectable_items"]
            lvl = 100 * stats.get("confidence", 1 - stats["alpha"])
            out.append(
                _row(
                    "    paired outcome",
                    (
                        f"{stats['gains']} gained · {stats['losses']} regressed of "
                        f"{stats['n']}   p(one-sided)={stats['p_one_sided']:.3g}   "
                        f"p(two-sided)={stats['p_two_sided']:.3g}"
                    ),
                    indent=2,
                )
            )
            out.append(
                _row(
                    "    delta CI / resolution",
                    (
                        f"[{lo:+.3f}, {hi:+.3f}] {lvl:g}% interval   bound "
                        f"{stats['bound_items']:g} items   smallest resolvable regression: "
                        f"{'none at this churn' if det is None else f'{det} items'}"
                    ),
                    indent=2,
                )
            )
        if o["target"] is not None:
            domain = ", ".join(x for x in (o.get("target_wire"), o.get("target_unit")) if x)
            out.append(
                _row(
                    "    resolved target",
                    f"{o['target']:.6g}" + (f"   ({domain})" if domain else ""),
                    indent=2,
                )
            )
    return out


def _render_gate_section(document: Mapping[str, Any]) -> list[str]:
    gate = document["ship_gate"]
    out = ["\n  SHIP-GATE", _row("verdict", gate["status"].upper())]
    if gate.get("verdict"):
        out.append(_row("summary", gate["verdict"]))
    out.append(_row("certified", gate["certified"]))
    if gate.get("canary_regressed"):
        out.append(_row("canary regressed", "YES (general skills dropped significantly)"))
    out.append(_row("blocks export", gate["blocks_export"]))
    if "strict_gate" in gate:
        out.append(_row("mode", "strict (--strict-gate)" if gate["strict_gate"] else "advisory"))
    out.append(
        _row(
            "tolerance",
            f"{gate['tolerance']:.3f}"
            + (" (no-regression means no regression)" if gate["tolerance"] == 0.0 else ""),
        )
    )
    if "alpha" in gate:
        out.append(_row("blocks on", f"a drop significant at alpha {gate['alpha']}, one-sided"))
    out.extend(_row(f"  {c['probe']}", f"{c['verdict']}: {c['reason']}") for c in gate["checks"])
    out.extend(_wrap("  ", gate["reason"]))

    unmeasured = [o["probe"] for o in document["preserved"] if o["met"] is None]
    checked = {c["probe"] for c in gate["checks"]}
    outside = [p for p in unmeasured if p not in checked]
    inside = [p for p in unmeasured if p in checked]
    if gate["certified"] and outside:
        out.extend(
            _wrap(
                "  ",
                (
                    "SCOPE: this certification is about the declared invariants above and "
                    f"nothing else. {outside} could not be measured at all, and "
                    f"{'they are' if len(outside) > 1 else 'it is'} not among them — a "
                    "tolerance band is a target, and only 'no-regression' declares an "
                    "invariant this gate blocks an export on."
                ),
            )
        )
    if gate["certified"] and inside:
        out.extend(
            _wrap(
                "  ",
                (
                    f"SCOPE: {inside} {'are' if len(inside) > 1 else 'is'} among the "
                    "invariants this gate checked, and the check held (no significant drop) "
                    "while the paired statistics above could not establish that nothing was "
                    "lost. The gate blocks a drop it can tell apart from chance; the "
                    "preserved block says what the measurement can and cannot establish."
                ),
            )
        )
    return out


def _render_tail_sections(document: Mapping[str, Any], *, verbose: bool) -> list[str]:
    out: list[str] = []
    gains = document.get("gains") or {}
    if gains:
        out.append("\n  GAINS IN FORCE  (never transferred, always attributed)")
        for cid in sorted(gains):
            g = gains[cid]
            out.append(
                _row(
                    f"  {cid}",
                    (
                        f"law={g.get('law')}  k_p={g.get('k_p')}  k_i={g.get('k_i')}   <- "
                        f"{g.get('source')}"
                    ),
                )
            )
    if document.get("steered"):
        out.append(
            _row(
                "\n  steered probe packs",
                (
                    f"{document['steered']}   (disjoint from the ship-gate's invariants, "
                    "which must be held out)"
                ),
            )
        )
    if document["sensors"]:
        out.append("\n  SENSORS  (registry name -> wire name)")
        for s in document["sensors"]:
            variant = f"  variant={s['variant']}" if s["variant"] else ""
            out.append(_row(f"  {s['registry']}", f"-> {s['wire']}{variant}   <- {s['origin']}"))
    calibration = document.get("calibration") or {}
    if calibration:
        out.append("\n  CALIBRATION  (SETPOINT_CAL — setpoints resolve exactly once)")
        out.extend(_row(f"  {k}", v) for k, v in sorted(calibration.items()))
    out.extend(_render_gate_section(document))
    export = document.get("export") or {}
    if export:
        out.append("\n  EXPORT")
        out.extend(_row(f"  {k}", export[k]) for k in sorted(export))
    out.append("\n  EVIDENCE  (every claim points at hashed bytes)")
    for bundle in _evidence_bundles(document):
        if isinstance(bundle, str):
            out.append(_row("  unreadable entry", bundle))
            continue
        out.append(_row(f"  {bundle.claim}", ""))
        if bundle.run_record:
            out.append(
                _row(
                    "    run record", f"{bundle.run_record.path}  {bundle.run_record.sha256[:23]}…"
                )
            )
        out.extend(_row("    artifact", f"{a.path}  {a.sha256[:23]}…") for a in bundle.artifacts)
        if bundle.comparison and verbose:
            out.append(_row("    comparison", json.dumps(bundle.comparison, sort_keys=True)))
    packs = document.get("probe_packs") or {}
    if packs and verbose:
        out.append("\n  PROBE PACK PROVENANCE")
        for name in sorted(packs):
            meta = packs[name]
            prov = packs[name].get("provenance", {})
            rubric = packs[name].get("rubric", {})
            out.extend(
                [
                    _row(
                        f"  {name}",
                        f"v{meta.get('version')}  n={meta.get('n')}  seed={meta.get('seed')}",
                    ),
                    _row("    rubric", f"{rubric.get('kind')}  {rubric.get('params') or ''}"),
                    _row("    source", prov.get("source", "")),
                ]
            )
            if prov.get("revision"):
                out.append(_row("    revision", prov["revision"]))
            rows = prov.get("row_indices") or []
            if rows:
                out.append(_row("    source rows", f"{len(rows)} indices, first {rows[:5]}"))
            out.extend(
                [
                    _row("    extracted by", prov.get("script", "")),
                    _row("    digest", prov.get("sha256", "")),
                    *_wrap("    ", "method: " + prov.get("method", "")),
                ]
            )
    contract = document.get("contract")
    if contract:
        out.extend(
            [
                "\n  CONTROL SYSTEM  (from the audit log, never the run's own account)",
                _row("preflight", contract.get("preflight")),
                _row("terminal status", contract.get("status")),
                _row("steps run / budget", f"{contract.get('steps')} / {contract.get('budget')}"),
                _row("actions decided", _listed(contract.get("verbs"))),
                _row("actions taken on the training", _listed(contract.get("verbs_applied"))),
                _row("knob changes applied", _listed(contract.get("applied_writes"))),
                _row("knob changes held, not applied", _listed(contract.get("shadow_writes"))),
                _row("decision records", contract.get("decision_records")),
                *(
                    [_row("capped by preflight", _listed(contract["capped"]))]
                    if contract.get("capped")
                    else []
                ),
            ]
        )
    out.append("=" * WIDTH)
    return out


def render_receipt(document: Mapping[str, Any], *, verbose: bool = False) -> list[str]:
    """The receipt as text. A pure function of ``document``."""
    out = _render_header_and_flow(document)
    out.extend(_training_block(document))
    out.extend(_render_preserved(document))
    for renderer in _SECTION_RENDERERS:
        out.extend(renderer(document))
    out.extend(_render_tail_sections(document, verbose=verbose))
    return out
