"""Plain-English narration helpers for harness verdicts, split hygiene, and delivery artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _frontier_left_out(frontier: Mapping[str, Any], arms: Mapping[str, Any]) -> str | None:
    attempts = sum(
        int(info.get("n_unscored") or 0) for info in arms.values() if isinstance(info, Mapping)
    )
    excluded = frontier.get("excluded_task_ids")
    tasks = len(excluded) if isinstance(excluded, (list, tuple)) else 0
    if not attempts and not tasks:
        return None
    parts = [
        *(
            [
                (
                    f"{attempts} attempt(s) that failed on this computer (Docker, a task "
                    "container or the model server) were left out of it, never counted as "
                    "failures"
                )
            ]
            if attempts
            else []
        ),
        *(
            [
                (
                    f"{tasks} task(s) without a scored attempt in every effort arm were left "
                    "out, so every arm is compared on the same tasks"
                )
            ]
            if tasks
            else []
        ),
    ]
    return f"In the effort-frontier comparison, {'; '.join(parts)}."


def _harness_tasks_compared(hv: Mapping[str, Any]) -> int | None:
    desc = hv.get("descriptive_metrics")
    audit = desc.get("audit") if isinstance(desc, Mapping) else None
    n = audit.get("n_tasks_compared") if isinstance(audit, Mapping) else None
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def _plain_harness_efficiency(eff: Mapping[str, Any], n_test: int, k_attempts: int) -> list[str]:
    out: list[str] = []
    uncond = eff.get("unconditional")
    if isinstance(uncond, Mapping):
        b_u = uncond.get("base") or {}
        c_u = uncond.get("candidate") or {}
        d_u = uncond.get("deltas") or {}
        b_tok = (b_u.get("output_tokens") or {}).get("mean")
        c_tok = (c_u.get("output_tokens") or {}).get("mean")
        b_tool = (b_u.get("tool_calls") or {}).get("mean")
        c_tool = (c_u.get("tool_calls") or {}).get("mean")
        b_wall = (b_u.get("wall_s") or {}).get("mean")
        c_wall = (c_u.get("wall_s") or {}).get("mean")
        eff_parts: list[str] = []
        if isinstance(b_tok, (int, float)) and isinstance(c_tok, (int, float)):
            pct = (
                f" ({float(d_u['output_tokens_delta_pct']):+.1f}%)"
                if isinstance(d_u.get("output_tokens_delta_pct"), (int, float))
                else ""
            )
            eff_parts.append(f"mean output tokens {float(b_tok):.0f} -> {float(c_tok):.0f}{pct}")
        if isinstance(b_tool, (int, float)) and isinstance(c_tool, (int, float)):
            eff_parts.append(f"mean tool calls {float(b_tool):.1f} -> {float(c_tool):.1f}")
        if isinstance(b_wall, (int, float)) and isinstance(c_wall, (int, float)):
            eff_parts.append(f"mean wall time {float(b_wall):.1f}s -> {float(c_wall):.1f}s")
        if eff_parts:
            out.append("Across all attempts unconditionally, " + ", ".join(eff_parts) + ".")
    joint = eff.get("jointly_solved")
    if isinstance(joint, Mapping):
        n_j = int(joint.get("n_joint", 0))
        if joint.get("efficiency_claim_suppressed"):
            out.append(
                f"Jointly-solved efficiency comparison was withheld because only {n_j} of {n_test} task(s) "
                f"passed all {k_attempts} attempt(s) in both arms (minimum {int(joint.get('min_n_joint_for_claim', 10))} required to guard against survivorship bias)."
            )
        else:
            dc = joint.get("delta_claim")
            if isinstance(dc, Mapping):
                j_parts: list[str] = []
                tp = dc.get("output_tokens_delta_pct")
                if isinstance(tp, (int, float)):
                    j_parts.append(
                        (
                            f"output tokens {float(tp):+.1f}%"
                            f"{' (statistically significant)' if dc.get('tokens_significantly_lower') else ''}"
                        )
                    )
                tl = dc.get("tool_calls_delta_pct")
                if isinstance(tl, (int, float)):
                    j_parts.append(f"tool calls {float(tl):+.1f}%")
                wp = dc.get("wall_s_delta_pct")
                if isinstance(wp, (int, float)):
                    j_parts.append(f"wall time {float(wp):+.1f}%")
                if j_parts:
                    out.append(
                        (
                            f"On the {n_j} task(s) solved in all {k_attempts} attempt(s) by both "
                            f"arms, the candidate changed {', '.join(j_parts)}."
                        )
                    )
    return out


def _plain_harness_frontier_and_sanity(hv: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    frontier = hv.get("effort_frontier")
    if isinstance(frontier, Mapping):
        f_status = str(frontier.get("status") or "")
        if f_status == "evaluated":
            arms = frontier.get("arms") if isinstance(frontier.get("arms"), Mapping) else {}
            arm_bits = [
                (
                    f"{name} (avg@k={float(info.get('avg_at_k', 0.0)):.3f}, mean tokens="
                    f"{float(info.get('mean_output_tokens', 0.0)):.0f})"
                )
                for name, info in sorted(arms.items())
                if isinstance(info, Mapping) and int(info.get("n_rollouts", 0)) > 0
            ]
            pareto_text = (
                ", ".join(str(x) for x in (frontier.get("pareto_frontier") or ())) or "none"
            )
            out.append(
                (
                    f"Effort-frontier comparison evaluated {len(arm_bits)} arm(s): "
                    f"{'; '.join(arm_bits)}; Pareto-efficient arm(s): {pareto_text}."
                )
                if arm_bits
                else (
                    f"Effort-frontier comparison completed; Pareto-efficient arm(s): {pareto_text}."
                )
            )
            left_out = _frontier_left_out(frontier, arms)
            if left_out:
                out.append(left_out)
        elif f_status == "unscored":
            out.append(
                (
                    "The effort-frontier comparison could not be scored: no task had an "
                    "attempt scored in every effort arm (attempts that failed on this "
                    "computer are left out, never counted as failures)."
                )
            )
        elif f_status == "skipped":
            out.append("Effort-frontier comparison was not run for this evaluation.")

    sanity = hv.get("sanity") if isinstance(hv.get("sanity"), Mapping) else hv.get("harness_sanity")
    if isinstance(sanity, Mapping):
        if sanity.get("passed"):
            out.append(
                (
                    "Trajectory sanity checks passed with no repeated tool-call loops, "
                    "runaway compactions, or leaked tool-call tags."
                )
            )
        else:
            cand_s = (
                sanity.get("candidate") if isinstance(sanity.get("candidate"), Mapping) else sanity
            )
            issues = [
                f"{int(cand_s.get(k) or 0)} {label}"
                for k, label in (
                    ("doom_loop_count", "repeated tool-call loop(s)"),
                    ("compaction_loop_count", "runaway compaction loop(s)"),
                    ("tool_tag_leak_count", "leaked tool-call tag(s)"),
                )
                if int(cand_s.get(k) or 0)
            ]
            out.append(
                (
                    "Warning: trajectory sanity checks failed ("
                    f"{', '.join(issues) if issues else 'sanity check reported a failure'}), "
                    "so this candidate is not certified."
                )
            )
    return out


def plain_reasoning(hv: Mapping[str, Any]) -> list[str]:
    """The reasoning setting a harness verdict's adapter was trained at and judged at."""
    from actuator.harness.contracts import describe_reasoning, reasoning_advice, reasoning_known

    trained = hv.get("trained_reasoning")
    judged = hv.get("evaluated_reasoning")
    warning = hv.get("reasoning_warning")
    if warning:
        return [f"Warning: {warning}"]
    if reasoning_known(trained) and reasoning_known(judged):
        return [
            (
                f"Both models were judged with {describe_reasoning(judged)}, the setting the "
                "adapter was trained with."
            )
        ]
    if reasoning_known(trained):
        return (
            [f"{advice} This evaluation did not record the reasoning setting it was judged at."]
            if (advice := reasoning_advice(trained))
            else []
        )
    if reasoning_known(judged):
        return [
            (
                f"Both models were judged with {describe_reasoning(judged)}; the reasoning "
                "setting the adapter was trained at is not recorded."
            )
        ]
    return []


def plain_trained_reasoning(document: Mapping[str, Any]) -> str | None:
    from actuator.harness.contracts import reasoning_advice

    hv = document.get("harness_verdict")
    if isinstance(hv, Mapping) and "trained_reasoning" in hv:
        return None
    return reasoning_advice(document.get("trained_reasoning"))


def plain_harness_verdict(verdict_or_doc: Mapping[str, Any]) -> list[str]:
    """Explain a paired harness evaluation verdict in plain English."""
    if hasattr(verdict_or_doc, "to_dict") and callable(verdict_or_doc.to_dict):
        hv: Mapping[str, Any] = verdict_or_doc.to_dict()
    elif isinstance(verdict_or_doc.get("harness_verdict"), Mapping):
        hv = verdict_or_doc["harness_verdict"]
    elif "base_avg_at_k" in verdict_or_doc or "candidate_avg_at_k" in verdict_or_doc:
        hv = verdict_or_doc
    else:
        return []
    if not hv:
        return []

    k_attempts = int(hv.get("k_attempts", 1))
    n_test = int(hv.get("n_test", hv.get("unique_task_ids", 0)))
    base_avg = float(hv.get("base_avg_at_k", 0.0))
    cand_avg = float(hv.get("candidate_avg_at_k", 0.0))
    delta_avg = float(hv.get("delta_avg_at_k", cand_avg - base_avg))
    ci_low = float(hv.get("ci_95_low", 0.0))
    ci_high = float(hv.get("ci_95_high", 0.0))
    verdict_raw = str(hv.get("verdict") or "indeterminate").strip().lower()
    verdict_phrase = {
        "improved": "a statistically supported improvement over the baseline",
        "regressed": "a statistically supported regression below the baseline",
        "tied": "matched the baseline with no change",
        "indeterminate": "inconclusive (the change cannot be told apart from chance)",
    }.get(verdict_raw, verdict_raw)
    p_clause = (
        f", p={float(hv['p_value']):.3g}" if isinstance(hv.get("p_value"), (int, float)) else ""
    )
    compared = _harness_tasks_compared(hv)
    on_tasks = (
        (
            f"{compared} of {n_test} paired harness test task(s), {k_attempts} attempt(s) "
            "each (the rest had no attempt scored in both arms)"
        )
        if compared is not None and compared < n_test
        else f"{n_test} paired harness test task(s) ({k_attempts} attempt(s) each)"
    )
    sentences = [
        f"On {on_tasks}, the candidate achieved avg@{k_attempts} = {cand_avg:.3f} vs {base_avg:.3f} for the "
        f"baseline (delta {delta_avg:+.3f}, 95% confidence interval [{ci_low:+.3f}, {ci_high:+.3f}]{p_clause}): {verdict_phrase}."
    ]
    desc = hv.get("descriptive_metrics")
    if isinstance(desc, Mapping):
        desc_parts = [
            f"unbiased pass@{lbl} {float(m['base']):.3f} -> {float(m['candidate']):.3f}"
            for key, default_lbl in (("pass_at_1", "1"), ("pass_at_k", None))
            if isinstance(m := desc.get(key), Mapping) and "base" in m and "candidate" in m
            for lbl in (default_lbl or m.get("k", k_attempts),)
        ]
        if desc_parts:
            sentences.append(f"Descriptive solve rates: {', '.join(desc_parts)}.")
    infra_errors = int(hv.get("infra_errors", 0))
    if infra_errors > 0:
        sentences.append(
            f"Warning: {infra_errors} container or verifier infrastructure error(s) occurred during evaluation; "
            "those attempts are left out of the scores (never counted as failures), and this result cannot be certified as an improvement."
        )
    eff = hv.get("efficiency")
    if isinstance(eff, Mapping):
        sentences.extend(_plain_harness_efficiency(eff, n_test, k_attempts))
    sentences.extend(_plain_harness_frontier_and_sanity(hv))
    sentences.extend(plain_reasoning(hv))
    return sentences


def plain_split_hygiene(document: Mapping[str, Any]) -> str | None:
    """Explain task split digests and held-out test read count in plain English."""
    hv = (
        document.get("harness_verdict")
        if isinstance(document.get("harness_verdict"), Mapping)
        else {}
    )
    raw_digests = document.get("split_digests")
    if not isinstance(raw_digests, Mapping) or not raw_digests:
        raw_digests = hv.get("split_digests") if isinstance(hv, Mapping) else None
    digests = (
        {str(k): str(v) for k, v in raw_digests.items() if str(v).strip()}
        if isinstance(raw_digests, Mapping)
        else {}
    )
    raw_reads = (
        document.get("test_reads")
        if document.get("test_reads") is not None
        else (hv.get("test_reads") if isinstance(hv, Mapping) else None)
    )
    test_reads = (
        int(raw_reads) if isinstance(raw_reads, int) and not isinstance(raw_reads, bool) else None
    )
    if not digests and test_reads is None:
        return None
    clauses: list[str] = []
    if digests:
        clauses.append(
            (
                "split SHA-256 digests recorded ("
                f"{', '.join(f'{k}={v[:12]}' for k, v in sorted(digests.items()))})"
            )
        )
    if test_reads is not None:
        if test_reads == 0:
            clauses.append("the held-out test split has not been read yet (0 reads)")
        elif test_reads == 1:
            clauses.append("the held-out test split was evaluated once (1 read)")
        else:
            clauses.append(
                (
                    f"warning: the held-out test split was read {test_reads} times (repeated "
                    "test reads can bias selection)"
                )
            )
    return "Split hygiene: " + "; ".join(clauses) + "."


def plain_artifact_delivery(document: Mapping[str, Any]) -> str | None:
    """Explain coupled bundle or harness patch delivery artifacts and ACL scope."""
    export = document.get("export") if isinstance(document.get("export"), Mapping) else {}
    kind = document.get("artifact_kind") or export.get("artifact_kind") or export.get("format")
    kind_str = str(kind).strip() if isinstance(kind, str) and kind.strip() else None
    acl = document.get("acl_scope")
    acl_str = str(acl).strip() if isinstance(acl, str) and acl.strip() else None
    scope = f" with access scope '{acl_str}'" if acl_str else ""
    if kind_str == "bundle":
        return (
            "Delivery artifact: a coupled delivery bundle packaging the model adapter, "
            "harness patch diffs, verifier manifest, verdict, and SHA-256 file manifest"
            f"{scope}."
        )
    if kind_str == "harness_patch":
        return (
            "Delivery artifact: a harness patch packaging editable prompt and skill diffs, "
            "verifier manifest, verdict, and SHA-256 file manifest without modifying model "
            f"weights{scope}."
        )
    if kind_str and acl_str:
        return f"Delivery artifact: {kind_str.replace('_', ' ')}{scope}."
    return f"Access scope recorded for this artifact: '{acl_str}'." if acl_str else None


def _plain_harness_check(check: Mapping[str, Any], *, compared: int | None = None) -> str:
    probe = check.get("probe")
    verdict = check.get("verdict")
    if probe == "harness:avg@k":
        stats = check.get("statistics") if isinstance(check.get("statistics"), Mapping) else {}
        n = stats.get("n_test")
        k = stats.get("k_attempts")
        if isinstance(n, int) and isinstance(k, int) and n > 0 and k > 0:
            on = (
                (
                    f"{compared} of {n} held-back tasks (the rest had no try scored in both), "
                    f"{k} tries each"
                )
                if isinstance(compared, int) and 0 <= compared < n
                else f"{n} held-back tasks, {k} tries each"
            )
        else:
            on = "its held-back tasks"
        ref = check.get("reference")
        fin = check.get("final")
        found = (
            (
                f": the improved agent succeeded on {round(100 * fin)}% of tries, against "
                f"{round(100 * ref)}% for the original"
            )
            if isinstance(ref, (int, float)) and isinstance(fin, (int, float))
            else ""
        )
        if verdict == "regressed":
            meant = ", which is more than chance explains, so it did worse than the original"
        elif verdict == "held" and check.get("improved"):
            meant = ", which is more than chance explains, so it did better than the original"
        elif verdict == "held":
            meant = ", so it did not do worse than the original"
        else:
            meant = ", a difference chance could explain, so this check could not tell either way"
        return f"Actuator scored the improved agent and the original on {on}{found}{meant}."
    if probe == "harness:infra":
        failed = check.get("final")
        if verdict == "held" or not isinstance(failed, (int, float)) or failed <= 0:
            return ""
        tries = "1 try" if failed == 1 else f"{int(failed)} tries"
        return (
            f"{tries[0].upper()}{tries[1:]} failed on this computer (a task container, Docker "
            "or the model server) rather than in the task; they were left out of the scores, "
            "and a run with any cannot be certified."
        )
    if probe == "harness:sanity":
        if verdict == "held":
            return ""
        sanity = check.get("generation_sanity")
        if not isinstance(sanity, Mapping):
            return "The record holds no check of how the agent worked, so it cannot be certified."
        cand = sanity.get("candidate") if isinstance(sanity.get("candidate"), Mapping) else sanity
        parts = [
            words
            for key, words in (
                ("doom_loop_count", "the same tool call repeated in a loop"),
                ("compaction_loop_count", "its context summarized over and over"),
                ("tool_tag_leak_count", "tool-call text left in its answers"),
            )
            if int(cand.get(key) or 0) > 0
        ]
        if parts:
            joined = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
            return f"The improved agent's work showed {joined}, so it cannot be certified."
        return "The check of how the agent worked did not pass, so it cannot be certified."
    reason_text = str(check.get("reason") or "").strip()
    return reason_text[0].upper() + reason_text[1:].rstrip(".") + "." if reason_text else ""
