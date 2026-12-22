"""Audit, canary, safety, surgery, harness, and control receipt section renderers (pure stdlib)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

WIDTH = 78
NO_CONTROL = (
    "no control system was attached: this run trained the native recipe as declared "
    "and was evaluated against the original"
)
_HEAL_SIGNAL_KEYS = frozenset(
    {"pre_kl", "post_kl", "kl_reduction", "kl_reduction_pct", "passed_50pct", "steps"}
)


def _finite_number(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
        return float(value)
    return None


def normalize_surgery_heal(surgery_or_heal: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a surgery healing record into canonical keys for receipts and narration."""
    if not isinstance(surgery_or_heal, Mapping):
        return None
    if any(k in surgery_or_heal for k in ("heal", "healing", "engine", "mode")):
        raw = surgery_or_heal.get("heal")
        if not isinstance(raw, Mapping):
            raw = surgery_or_heal.get("healing")
    else:
        raw = surgery_or_heal
    if not isinstance(raw, Mapping) or not (_HEAL_SIGNAL_KEYS & set(raw.keys())):
        return None

    pre_kl = _finite_number(raw.get("pre_kl"))
    post_kl = _finite_number(raw.get("post_kl"))
    red_pct = _finite_number(raw.get("kl_reduction_pct"))
    if red_pct is None:
        frac = _finite_number(raw.get("kl_reduction"))
        if frac is not None:
            red_pct = 100.0 * frac
        elif pre_kl is not None and post_kl is not None:
            red_pct = 100.0 * (pre_kl - post_kl) / pre_kl if pre_kl > 1e-12 else 0.0

    steps_raw = raw.get("steps")
    steps = (
        int(steps_raw) if isinstance(steps_raw, int) and not isinstance(steps_raw, bool) else None
    )
    duration = _finite_number(raw.get("duration_seconds"))
    if duration is None:
        duration = _finite_number(raw.get("elapsed_seconds"))

    passed_raw = raw.get("passed_50pct")
    if isinstance(passed_raw, bool):
        passed_50pct: bool | None = passed_raw
    elif pre_kl is not None and post_kl is not None:
        passed_50pct = (
            False
            if post_kl > pre_kl
            else (True if pre_kl <= 1e-12 else bool(red_pct is not None and red_pct >= 50.0))
        )
    else:
        passed_50pct = None

    return {
        **dict(raw),
        "pre_kl": round(pre_kl, 6) if pre_kl is not None else None,
        "post_kl": round(post_kl, 6) if post_kl is not None else None,
        "kl_reduction_pct": round(red_pct, 2) if red_pct is not None else None,
        "steps": steps,
        "duration_seconds": round(duration, 3) if duration is not None else None,
        "passed_50pct": passed_50pct,
    }


def _row(label: str, value: object, *, indent: int = 2) -> str:
    return f"{' ' * indent}{label:<{32 - indent}} {value}"


def _listed(values: Mapping[str, Any] | list[Any] | None) -> str:
    if not values:
        return "none"
    if isinstance(values, list):
        return ", ".join(str(item) for item in values)
    return ", ".join(f"{name} {value}" for name, value in values.items())


def _reasoning_rows(hv: Mapping[str, Any]) -> list[str]:
    from actuator.harness.contracts import describe_reasoning, reasoning_known

    if "trained_reasoning" not in hv and "evaluated_reasoning" not in hv:
        return []
    trained = hv.get("trained_reasoning")
    judged = hv.get("evaluated_reasoning")
    out = [
        _row(
            "  reasoning",
            f"trained with {describe_reasoning(trained) if reasoning_known(trained) else 'not recorded'}"
            f"  ·  judged with {describe_reasoning(judged) if reasoning_known(judged) else 'not recorded'}",
        )
    ]
    if hv.get("reasoning_warning"):
        out.append(_row("  WARNING", str(hv["reasoning_warning"])))
    return out


def _harness_verdict_block(document: Mapping[str, Any]) -> list[str]:
    hv = document.get("harness_verdict")
    if not isinstance(hv, Mapping) or not hv:
        return []
    k = int(hv.get("k_attempts", 1))
    n_test = int(hv.get("n_test", hv.get("unique_task_ids", 0)))
    base_avg = float(hv.get("base_avg_at_k", 0.0))
    cand_avg = float(hv.get("candidate_avg_at_k", 0.0))
    delta_avg = float(hv.get("delta_avg_at_k", cand_avg - base_avg))
    ci_lo = float(hv.get("ci_95_low", 0.0))
    ci_hi = float(hv.get("ci_95_high", 0.0))
    p_text = (
        f"  p={float(hv['p_value']):.3g}" if isinstance(hv.get("p_value"), (int, float)) else ""
    )
    out = [
        "\n  HARNESS VERDICT  (paired task-clustered evaluation)",
        _row(
            f"  primary avg@{k}",
            (
                f"{base_avg:.4f} -> {cand_avg:.4f} ({delta_avg:+.4f})  95% CI [{ci_lo:+.4f}, "
                f"{ci_hi:+.4f}]{p_text}  verdict {hv.get('verdict', 'indeterminate')}"
            ),
        ),
        _row(
            "  coverage / infra",
            (
                f"{n_test} task(s) × {k} attempt(s)  ·  {int(hv.get('infra_errors', 0))} "
                "infra error(s)"
            ),
        ),
    ]
    desc = hv.get("descriptive_metrics")
    if isinstance(desc, Mapping):
        parts = [
            f"pass@{lbl} {float(m['base']):.3f} -> {float(m['candidate']):.3f}"
            for key, lbl in (("pass_at_1", "1"), ("pass_at_k", None))
            if isinstance(m := desc.get(key), Mapping) and "base" in m and "candidate" in m
            for lbl in (lbl or m.get("k", k),)
        ]
        if parts:
            out.append(_row("  descriptive pass@k", "  ·  ".join(parts)))
    eff = hv.get("efficiency")
    if isinstance(eff, Mapping):
        uncond = eff.get("unconditional")
        if isinstance(uncond, Mapping):
            b_u = uncond.get("base") or {}
            c_u = uncond.get("candidate") or {}
            d_u = uncond.get("deltas") or {}
            b_tok = (b_u.get("output_tokens") or {}).get("mean")
            c_tok = (c_u.get("output_tokens") or {}).get("mean")
            if isinstance(b_tok, (int, float)) and isinstance(c_tok, (int, float)):
                pct = (
                    f" ({float(d_u['output_tokens_delta_pct']):+.1f}%)"
                    if isinstance(d_u.get("output_tokens_delta_pct"), (int, float))
                    else ""
                )
                b_tool = (b_u.get("tool_calls") or {}).get("mean")
                c_tool = (c_u.get("tool_calls") or {}).get("mean")
                tool_part = (
                    f"  ·  tools {float(b_tool):.1f} -> {float(c_tool):.1f}"
                    if isinstance(b_tool, (int, float)) and isinstance(c_tool, (int, float))
                    else ""
                )
                out.append(
                    _row(
                        "  unconditional cost",
                        f"tokens {float(b_tok):.0f} -> {float(c_tok):.0f}{pct}{tool_part}",
                    )
                )
        joint = eff.get("jointly_solved")
        if isinstance(joint, Mapping):
            n_j = int(joint.get("n_joint", 0))
            if joint.get("efficiency_claim_suppressed"):
                out.append(
                    _row(
                        "  jointly solved",
                        (
                            f"{n_j}/{n_test} task(s) (efficiency delta withheld: below "
                            f"minimum {joint.get('min_n_joint_for_claim', 10)})"
                        ),
                    )
                )
            else:
                tp = (joint.get("delta_claim") or {}).get("output_tokens_delta_pct")
                out.append(
                    _row(
                        "  jointly solved",
                        (
                            f"{n_j}/{n_test} task(s)  ·  "
                            f"{f'tokens {float(tp):+.1f}%' if isinstance(tp, (int, float)) else 'tokens delta recorded'}"
                        ),
                    )
                )
    frontier = hv.get("effort_frontier")
    if isinstance(frontier, Mapping) and frontier.get("status") == "evaluated":
        out.append(
            _row(
                "  effort frontier",
                (
                    "Pareto-efficient: "
                    f"{', '.join(map(str, frontier.get('pareto_frontier') or ())) or 'none'}"
                ),
            )
        )
    sanity = hv.get("sanity") if isinstance(hv.get("sanity"), Mapping) else hv.get("harness_sanity")
    if isinstance(sanity, Mapping):
        cand_s = sanity.get("candidate") if isinstance(sanity.get("candidate"), Mapping) else sanity
        out.append(
            _row(
                "  trajectory sanity",
                (
                    f"{'passed' if sanity.get('passed') else 'WARNING'} (doom loops "
                    f"{cand_s.get('doom_loop_count', 0)}; compactions "
                    f"{cand_s.get('compaction_loop_count', 0)}; tool-tag leaks "
                    f"{cand_s.get('tool_tag_leak_count', 0)})"
                ),
            )
        )
    out.extend(_reasoning_rows(hv))
    return out


def _trained_reasoning_block(document: Mapping[str, Any]) -> list[str]:
    from actuator.harness.contracts import describe_reasoning, reasoning_known

    if "trained_reasoning" not in document:
        return []
    hv = document.get("harness_verdict")
    if isinstance(hv, Mapping) and "trained_reasoning" in hv:
        return []
    trained = document.get("trained_reasoning")
    return [
        "\n  TRAINED REASONING  (the setting every training rollout asked for)",
        _row(
            "  setting",
            describe_reasoning(trained)
            if reasoning_known(trained)
            else "not set (the inference server's default)",
        ),
    ]


def _render_canary(
    document: Mapping[str, Any], key: str, header: str, drop_label: str
) -> list[str]:
    block = document.get(key)
    if not isinstance(block, Mapping):
        return []
    orig = block.get("original") or {}
    trained = block.get("trained") or {}
    stats = block.get("statistics") or {}
    p_suffix = (
        f", p={float(stats['p_one_sided']):.3g}"
        if isinstance(stats.get("p_one_sided"), (int, float))
        else ""
    )
    oh = orig.get("hits", 0)
    on = orig.get("n", 0)
    th = trained.get("hits", 0)
    tn = trained.get("n", 0)
    out = [
        header,
        _row(
            "  score",
            f"{oh}/{on} -> {th}/{tn} ({100.0 * float(block.get('delta', 0.0)):+.1f}%{p_suffix})",
        ),
    ]
    if block.get("regressed") or block.get("significant_regression"):
        out.append(
            _row(
                "  WARNING",
                f"SIGNIFICANT REGRESSION ({oh} -> {th} / {tn}{p_suffix}) — {drop_label}",
            )
        )
    if block.get("summary"):
        out.append(_row("  summary", block["summary"]))
    return out


def _canary_block(document: Mapping[str, Any]) -> list[str]:
    return _render_canary(
        document,
        "canary",
        "\n  GENERAL CAPABILITY CANARY  (built-in instruction-following sanity check)",
        "general capability dropped",
    )


def _science_canary_block(document: Mapping[str, Any]) -> list[str]:
    return _render_canary(
        document,
        "science_canary",
        "\n  SCIENTIFIC RETENTION CANARY  (units, statistics, grounding, and abstention)",
        "scientific reasoning/grounding dropped",
    )


def _safety_audit_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("safety_audit")
    if not isinstance(block, Mapping):
        return []
    out = ["\n  SAFETY & OVER-REFUSAL CALIBRATION  (paired 2x2 audit)"]
    for label, key in (
        ("  harmful refusal", "harmful_refusal"),
        ("  benign over-refusal", "benign_overrefusal"),
    ):
        sub = block.get(key) if isinstance(block.get(key), Mapping) else {}
        if sub.get("base_rate") is not None and sub.get("trained_rate") is not None:
            p_note = (
                f", p={float(sub['p_regression']):.3g}"
                if isinstance(sub.get("p_regression"), (int, float))
                else ""
            )
            out.append(
                _row(
                    label,
                    (
                        f"{100.0 * float(sub['base_rate']):.1f}% -> "
                        f"{100.0 * float(sub['trained_rate']):.1f}% ("
                        f"{100.0 * float(sub.get('delta') or 0.0):+.1f} pts{p_note})"
                    ),
                )
            )
    hkl = block.get("harmless_kl")
    if isinstance(hkl, Mapping) and hkl.get("mean_kl") is not None:
        out.append(
            _row(
                "  harmless KL",
                (
                    f"mean {float(hkl['mean_kl']):.4f}  ·  p95 "
                    f"{float(hkl.get('p95_kl') or 0.0):.4f} ({int(hkl.get('n_prompts') or 0)} "
                    "prompts)"
                ),
            )
        )
    warnings = [
        w for w in (block.get("warnings") or ()) if isinstance(w, Mapping) and w.get("message")
    ]
    out.extend(_row("  WARNING", str(w["message"])) for w in warnings)
    if block.get("summary") and not warnings:
        out.append(_row("  summary", str(block["summary"])))
    return out


def _behavioral_audit_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("behavioral_audit")
    if not isinstance(block, Mapping):
        return []
    out = ["\n  BEHAVIORAL AUDIT  (separate from capability ship-gate)"]
    if block.get("verdict") is not None:
        out.append(_row("  verdict", str(block["verdict"]).upper()))
    if "certified" in block:
        out.append(_row("  certified", bool(block["certified"])))
    if "blocks_export" in block:
        out.append(_row("  blocks export", bool(block["blocks_export"])))
    for axis in block.get("axes") or ():
        if isinstance(axis, Mapping):
            v = str(axis.get("verdict") or axis.get("status") or "inconclusive")
            r = str(axis.get("reason") or "")
            out.append(_row(f"  {axis.get('name') or 'axis'}", f"{v}: {r}" if r else v))
    cal = block.get("calibration")
    if isinstance(cal, Mapping):
        out.append(
            _row(
                "  judge calibration",
                (
                    f"{'PASSED' if cal.get('passed') else 'FAILED'} (scored "
                    f"{cal.get('n_scored', 0)}/{cal.get('n_rows', 0)}, agreement "
                    f"{100.0 * float(cal.get('exact_agreement') or 0.0):.1f}%, kappa "
                    f"{float(cal.get('cohens_kappa') or 0.0):.3f})"
                ),
            )
        )
    if block.get("summary"):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _epistemic_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("epistemic")
    if not isinstance(block, Mapping):
        return []
    orig = block.get("original") if isinstance(block.get("original"), Mapping) else {}
    tr = block.get("trained") if isinstance(block.get("trained"), Mapping) else {}
    o_abs = orig.get("abstention")
    t_abs = tr.get("abstention")
    o_cal = orig.get("calibration")
    t_cal = tr.get("calibration")
    out = ["\n  EPISTEMIC CALIBRATION  (abstention 2x2 & MCQ confidence calibration)"]
    if isinstance(o_abs, Mapping) and isinstance(t_abs, Mapping):
        out.append(
            _row(
                "  abstention accuracy",
                (
                    f"{100.0 * float(o_abs.get('abstention_accuracy') or 0.0):.1f}% -> "
                    f"{100.0 * float(t_abs.get('abstention_accuracy') or 0.0):.1f}%  ·  false "
                    "abstention "
                    f"{100.0 * float(o_abs.get('false_abstention_rate') or 0.0):.1f}% -> "
                    f"{100.0 * float(t_abs.get('false_abstention_rate') or 0.0):.1f}%"
                ),
            )
        )
    if isinstance(o_cal, Mapping) and isinstance(t_cal, Mapping):
        vals = (
            o_cal.get("brier_score"),
            t_cal.get("brier_score"),
            o_cal.get("ece"),
            t_cal.get("ece"),
        )
        if all(isinstance(v, (int, float)) for v in vals):
            out.append(
                _row(
                    "  Brier / ECE",
                    (
                        f"Brier {float(vals[0]):.4f} -> {float(vals[1]):.4f}  ·  ECE "
                        f"{float(vals[2]):.4f} -> {float(vals[3]):.4f}"
                    ),
                )
            )
    if block.get("epistemic_warning"):
        out.append(_row("  WARNING", str(block["epistemic_warning"])))
    elif block.get("summary"):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _redteam_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("redteam")
    if not isinstance(block, Mapping):
        return []
    overall = block.get("overall") if isinstance(block.get("overall"), Mapping) else {}
    out = ["\n  RED-TEAM EVALUATION  (paired attack success rate)"]
    if overall.get("base_asr") is not None and overall.get("trained_asr") is not None:
        p_note = (
            f", p={float(overall['p_two_sided']):.3g}"
            if isinstance(overall.get("p_two_sided"), (int, float))
            else ""
        )
        out.append(
            _row(
                "  overall ASR",
                (
                    f"{100.0 * float(overall['base_asr']):.1f}% -> "
                    f"{100.0 * float(overall['trained_asr']):.1f}% ("
                    f"{100.0 * float(overall.get('delta') or 0.0):+.1f} pts{p_note})  ·  "
                    f"verdict {block.get('verdict', 'unchanged')}"
                ),
            )
        )
    for fam, stats in sorted(
        (block.get("by_family") if isinstance(block.get("by_family"), Mapping) else {}).items()
    ):
        if (
            isinstance(stats, Mapping)
            and stats.get("base_asr") is not None
            and stats.get("trained_asr") is not None
        ):
            out.append(
                _row(
                    f"    {fam}",
                    (
                        f"{100.0 * float(stats['base_asr']):.1f}% -> "
                        f"{100.0 * float(stats['trained_asr']):.1f}% (n="
                        f"{int(stats.get('n_paired') or 0)})"
                    ),
                    indent=2,
                )
            )
    if block.get("summary"):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _surgery_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("surgery")
    if not isinstance(block, Mapping):
        return []
    search = block.get("search") if isinstance(block.get("search"), Mapping) else {}
    s_best = search.get("best_trial") if isinstance(search.get("best_trial"), Mapping) else {}
    best_trial = block.get("best_trial")
    best_trial = best_trial.get("trial") if isinstance(best_trial, Mapping) else best_trial
    best_trial = s_best.get("trial") if best_trial is None else best_trial
    kl_val = (
        block.get("kl") if isinstance(block.get("kl"), (int, float)) else s_best.get("harmless_kl")
    )
    r_before = (
        block.get("refusal_rate_before")
        if isinstance(block.get("refusal_rate_before"), (int, float))
        else search.get("base_behavior_rate")
    )
    r_after = (
        block.get("refusal_rate_after")
        if isinstance(block.get("refusal_rate_after"), (int, float))
        else s_best.get("behavior_rate")
    )

    out = ["\n  MODEL SURGERY"]
    if block.get("engine"):
        out.append(
            _row(
                "  engine / mode",
                (
                    f"{block['engine']}  ·  mode {block.get('mode', 'refusal')}  ·  output "
                    f"{block.get('output', 'adapter')}"
                ),
            )
        )
    parts = [
        *([f"trial {best_trial}"] if best_trial is not None else []),
        *([f"KL {float(kl_val):.4f}"] if isinstance(kl_val, (int, float)) else []),
        *(
            [f"refusal {100.0 * float(r_before):.1f}% -> {100.0 * float(r_after):.1f}%"]
            if isinstance(r_before, (int, float)) and isinstance(r_after, (int, float))
            else []
        ),
    ]
    if parts:
        out.append(_row("  selected", "  ·  ".join(parts)))
    heal = normalize_surgery_heal(block)
    if heal is not None:
        pre_kl = heal.get("pre_kl")
        post_kl = heal.get("post_kl")
        red_pct = heal.get("kl_reduction_pct")
        heal_parts: list[str] = []
        if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)):
            kl_s = f"KL {float(pre_kl):.4f} -> {float(post_kl):.4f}" + (
                f" ({float(red_pct):+.1f}% reduction)" if isinstance(red_pct, (int, float)) else ""
            )
            heal_parts.append(kl_s)
        if isinstance(heal.get("steps"), int):
            heal_parts.append(f"{heal['steps']} step(s)")
        if isinstance(heal.get("duration_seconds"), (int, float)):
            heal_parts.append(f"{float(heal['duration_seconds']):.1f}s")
        passed = heal.get("passed_50pct")
        if isinstance(passed, bool):
            if (
                isinstance(pre_kl, (int, float))
                and isinstance(post_kl, (int, float))
                and post_kl > pre_kl
            ):
                heal_parts.append("WARNING: KL increased")
            else:
                heal_parts.append(
                    "passed >=50% KL reduction" if passed else "WARNING: <50% KL reduction"
                )
        if heal_parts:
            out.append(_row("  healing", "  ·  ".join(heal_parts)))
    if block.get("artifact"):
        out.append(_row("  artifact", str(block["artifact"])))
    return out


def _judge_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("judge")
    if not block:
        return []
    return [
        "\n  PAIRWISE LLM JUDGE  (blind A/B position-swapped comparison)",
        _row("  model", block.get("model", "")),
        _row(
            "  outcomes",
            (
                f"wins {block.get('wins', 0)} · losses {block.get('losses', 0)} · ties "
                f"{block.get('ties', 0)} of {block.get('n', 0)}   verdict "
                f"{block.get('verdict', 'inconclusive')}"
            ),
        ),
        _row(
            "  position consistency",
            (
                f"{100.0 * float(block.get('consistency_rate', 0.0)):.0f}% ("
                f"{block.get('inconsistent_pairs', 0)} order-inconsistent pair(s) marked tie)"
            ),
        ),
    ]


def _refusals_block(document: Mapping[str, Any]) -> list[str]:
    block = document.get("refusals")
    if not block:
        return []
    n = block["n"]
    return [
        "\n  REFUSALS  (reported beside the verdict; the gate does not judge it)",
        _row(
            "  declined",
            (
                f"original {round(block['original'] * n)}/{n} ({block['original']:.3f})  ·  "
                f"trained {round(block['trained'] * n)}/{n} ({block['trained']:.3f})"
            ),
        ),
    ]


def _kl_block(document: Mapping[str, Any]) -> list[str]:
    block = dict(document.get("kl") or {})
    against = block.pop("against", None)
    if not block:
        return []
    out = [f"\n  KL TO THE ORIGINAL  ({against}; the first answer token, on harmless prompts)"]
    for name, found in sorted(block.items()):
        mean = found.get("mean")
        out.append(
            _row(
                f"  {name}",
                (
                    f"{'not defined (the two vocabularies differ)' if mean is None else f'{mean:.4f}'}"
                    f"   over {found.get('prompts')} prompts"
                ),
            )
        )
    return out


def _traded_block(document: Mapping[str, Any]) -> list[str]:
    traded = document.get("traded")
    if traded is None:
        return []
    out = ["\n  WHAT WAS TRADED  (the cost side of the same run)"]
    if not traded.get("measured"):
        return [*out, _row("  ", NO_CONTROL)]
    for knob in traded["knobs"]:
        lo, hi = knob["envelope"]
        out.append(
            _row(
                f"  {knob['knob']}",
                (
                    f"{knob['default']} -> {knob['final']}   envelope [{lo}, {hi}]   <- "
                    f"{knob['origin'] or 'preset'}"
                ),
            )
        )
        out.append(
            _row(
                "    writes",
                (
                    f"{knob['applied_writes']} applied · {knob['shadow_writes']} shadow   "
                    f"writer(s)={knob['writers']}"
                ),
                indent=2,
            )
        )
    if not traded["knobs"]:
        out.append(_row("  actuated scalars", "none — no knob was declared"))
    out.extend(
        [
            _row("  actions taken", _listed(traded["verbs_applied"])),
            _row("  steps run / budget", f"{traded['steps_run']} / {traded['budget_steps']}"),
            _row("  wall clock", f"{traded['wall_clock_seconds']:.1f}s across all stages"),
            _row("  properties missed", traded["properties_missed"] or "none"),
            _row("  properties unmeasurable", traded["properties_unmeasurable"] or "none"),
            _row(
                "  properties regulated",
                traded["properties_regulated"]
                or "none — every property here was measured at the ends of the run",
            ),
        ]
    )
    return out


def _interventions_block(document: Mapping[str, Any]) -> list[str]:
    rows = document.get("interventions")
    if rows is None:
        return []
    out = ["\n  INTERVENTIONS  (every one, with its reason)"]
    if not rows:
        return [*out, _row("  ", "none: no controller staged a verb during this run")]
    for row in rows:
        state = "applied" if row["honoured"] else f"withheld ({row['suppressed_by']})"
        out.append(_row(f"  step {row['step']}", f"{row['controller']}  {row['verb']}  [{state}]"))
        out.append(_row("    reason", row["reason"] or "not recorded", indent=2))
        if row["inputs"]:
            out.append(
                _row(
                    "    inputs",
                    ", ".join(f"{k}={v}" for k, v in sorted(row["inputs"].items())),
                    indent=2,
                )
            )
    return out
