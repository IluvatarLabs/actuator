"""Quantized rollout drift, tool-call/environment grading, and strict quantized verdict."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.packs._loader import load_eval_pack
from actuator.eval.quantized._metrics_needles import (
    _NEEDLE_MAX_TOKENS as _NEEDLE_MAX_TOKENS,
    recall_problems,
)
from actuator.eval.sanity import check_generation_sanity
from actuator.eval.stats import ALPHA, paired_axis
from actuator.probes.envs import load_environment
from actuator.probes.envs._core_envs import extract_json_payload, validate_json_schema
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment, play_task
from actuator.text.thinking import strip_thinking

Outcomes = tuple[list[dict[str, Any]], dict[str, tuple[list[bool], list[float]]]]
DEFAULT_AGENT_ENVS = ("json-schema", "format-follow")
AGENT_MAX_TOKENS = 512
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_SYSTEM = (
    "You are a tool-calling assistant. Reply with ONLY a single valid JSON object of the form "
    '{"name": "<tool_name>", "arguments": { ... }} matching the declared argument schema. '
    "Do not add prose outside the JSON."
)
TOOL_CALL_JSON_PROBES: tuple[dict[str, Any], ...] = tuple(
    {
        "probe_id": pid,
        "tool_name": tool,
        "prompt": f"Tool: {tool}. Arguments schema: {json.dumps(schema, separators=(',', ':'))}.\nRequest: {req}",
        "arguments_schema": schema,
    }
    for pid, tool, req, schema in load_eval_pack("quantized_tool_probes")
)
_ISSUES = ("empty", "loop", "garbage", "failed")


def compute_rollout_divergence(
    ref_seqs: Sequence[Sequence[int]],
    quant_seqs: Sequence[Sequence[int]],
    *,
    rollout_tokens: int = 32,
) -> dict[str, Any]:
    limit = max(1, int(rollout_tokens))
    shared: list[int] = []
    parted: list[int] = []
    rates: list[float] = []
    for reference, quantized in zip(ref_seqs, quant_seqs):
        ours = [int(t) for t in reference[:limit]]
        theirs = [int(t) for t in quantized[:limit]]
        same = next(
            (i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs))
        )
        shared.append(same)
        if ours != theirs:
            parted.append(same)
        rates.append(1.0 if ours == theirs else same / max(len(ours), len(theirs)))
    n = len(shared)
    return {
        "n_prompts": n,
        "rollout_tokens": limit,
        "exact_match_rate": (n - len(parted)) / n if n else None,
        "token_match_rate_32": math.fsum(rates) / len(rates) if rates else None,
        "mean_first_divergent_token": math.fsum(parted) / len(parted) if parted else None,
        "mean_prefix_tokens": math.fsum(shared) / n if n else None,
        "divergent_prompts": len(parted),
    }


def evaluate_rollout_sanity(
    ref_texts: Sequence[str],
    quant_texts: Sequence[str],
    *,
    eos_ref: Sequence[bool] | None = None,
    eos_quant: Sequence[bool] | None = None,
    rollout_tokens: int = 32,
) -> dict[str, Any]:
    n = min(len(ref_texts), len(quant_texts))
    ref_ends = list(eos_ref[:n]) if eos_ref is not None and len(eos_ref) >= n else None
    quant_ends = list(eos_quant[:n]) if eos_quant is not None and len(eos_quant) >= n else None
    room = int(rollout_tokens) >= 128 or (ref_ends is not None and all(ref_ends))
    found = check_generation_sanity(
        ref_texts[:n],
        quant_texts[:n],
        eos_base=ref_ends if room else None,
        eos_trained=quant_ends if room else None,
    )
    warnings = list(found.warnings)
    if not room and ref_ends and quant_ends:
        ended = sum(ref_ends)
        lost = sum(b and not a for b, a in zip(ref_ends, quant_ends))
        if ended >= 3 and lost >= max(2, math.ceil(ended / 2)):
            warnings.append(
                f"quantized model failed to emit EOS on {lost} of {ended} prompts where the 16-bit "
                "reference stopped cleanly"
            )
    counts = vars(found)
    return {
        "passed": not warnings,
        "warnings": warnings,
        "n_examples": n,
        "eos_rate_ref": sum(ref_ends) / n if n and ref_ends else found.eos_rate_base,
        "eos_rate_quant": sum(quant_ends) / n if n and quant_ends else found.eos_rate_trained,
        "ref_issues": {k: counts[f"{k}_count_base"] for k in _ISSUES},
        "quant_issues": {k: counts[f"{k}_count_trained"] for k in _ISSUES},
        "p_value": found.p_value,
    }


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        found = json.loads(text)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def grade_tool_call_json_response(reply: str, probe: Mapping[str, Any]) -> dict[str, Any]:
    said = strip_thinking(str(reply or "")).strip()
    tagged = _TOOL_CALL_RE.search(said)
    call = _json_object(tagged[1]) if tagged else None
    if call is None and said:
        ok, found = extract_json_payload(said, allow_fence=True)
        call = found if ok and isinstance(found, dict) else None
    if call is None:
        return {"valid_json": False, "schema_valid": False, "errors": ["invalid JSON object"]}
    args = call.get("arguments")
    problems: list[str] = []
    if call.get("name") != probe["tool_name"]:
        problems = [f"expected tool name {probe['tool_name']!r}, got {call.get('name')!r}"]
    elif isinstance(args, str):
        args = _json_object(args)
        if args is None:
            problems = ["arguments string is not valid JSON"]
    if not problems and not isinstance(args, dict):
        problems = ["arguments must be a JSON object"]
    if not problems:
        _, problems = validate_json_schema(args, probe["arguments_schema"])
    return {"valid_json": True, "schema_valid": not problems, "errors": problems}


def resolve_agent_envs(agent_envs: Sequence[str] | None = None) -> tuple[str, ...]:
    asked = DEFAULT_AGENT_ENVS if agent_envs is None else agent_envs
    known = tuple(
        dict.fromkeys(
            str(n).strip().removeprefix("env:").strip().lower() for n in asked if str(n).strip()
        )
    )
    if not known:
        raise ActuatorRefusal("Pass at least one built-in environment for --agent-envs.")
    for name in known:
        load_environment(name)
    return known


def check_max_tasks(limit: Any) -> None:
    if limit is not None and not (
        isinstance(limit, int) and not isinstance(limit, bool) and limit >= 1
    ):
        raise ActuatorRefusal(f"max_tasks_per_env must be a positive integer, got {limit!r}.")


def _run_agent_pass_via_chat_fn(
    chat_fn: Callable[[Sequence[Mapping[str, Any]]], str],
    *,
    probes: Sequence[Mapping[str, Any]],
    loaded_envs: Sequence[tuple[str, RolloutEnvironment, Sequence[EnvironmentTask]]],
) -> Outcomes:
    calls = [
        grade_tool_call_json_response(
            chat_fn(
                [
                    {"role": "system", "content": _TOOL_SYSTEM},
                    {"role": "user", "content": str(p["prompt"])},
                ]
            ),
            p,
        )
        for p in probes
    ]
    played = {}
    for name, env, tasks in loaded_envs:
        rewards = [
            r if math.isfinite(r) else 0.0 for r in (play_task(env, t, chat_fn)[0] for t in tasks)
        ]
        played[name] = ([r >= 1.0 - 1e-6 for r in rewards], rewards)
    return calls, played


def _paired(reference: Sequence[bool], quantized: Sequence[bool]) -> dict[str, Any]:
    axis = paired_axis(reference, quantized)
    both = axis.base_hits - axis.losses
    return {
        "ref_passed": axis.base_hits,
        "quant_passed": axis.trained_hits,
        "total": axis.n_paired,
        "ref_pass_rate": round(axis.base_rate, 6),
        "quant_pass_rate": round(axis.trained_rate, 6),
        "delta": round(axis.delta, 6),
        "p_value": axis.p_two_sided,
        "p_one_sided": axis.p_regression,
        "delta_ci": [round(b, 6) for b in axis.delta_ci],
        "both_pass": both,
        "ref_only": axis.losses,
        "quant_only": axis.gains,
        "both_fail": axis.n_paired - both - axis.losses - axis.gains,
    }


def agent_verdict(reference: Outcomes, quantized: Outcomes) -> dict[str, Any]:
    valid = _paired(
        [c["valid_json"] for c in reference[0]], [c["valid_json"] for c in quantized[0]]
    )
    schema = _paired(
        [c["schema_valid"] for c in reference[0]], [c["schema_valid"] for c in quantized[0]]
    )
    solved = ([c["schema_valid"] for c in reference[0]], [c["schema_valid"] for c in quantized[0]])
    envs = {}
    for name, ref_played in reference[1].items():
        q_played = quantized[1][name]
        envs[name] = {
            **_paired(ref_played[0], q_played[0]),
            "ref_mean_score": round(math.fsum(ref_played[1]) / len(ref_played[1]), 6),
            "quant_mean_score": round(math.fsum(q_played[1]) / len(q_played[1]), 6),
        }
        solved[0].extend(ref_played[0])
        solved[1].extend(q_played[0])
    return {
        "tool_call_json": {
            "total": valid["total"],
            "valid_json": valid,
            "schema_adherence": schema,
            "ref_valid_json_rate": valid["ref_pass_rate"],
            "quant_valid_json_rate": valid["quant_pass_rate"],
            "ref_schema_adherence_rate": schema["ref_pass_rate"],
            "quant_schema_adherence_rate": schema["quant_pass_rate"],
            "valid_json_p_value": valid["p_value"],
            "schema_adherence_p_value": schema["p_value"],
        },
        "envs": envs,
        "overall": _paired(*solved),
    }


def _blocks(document: Mapping[str, Any], key: str, label: str) -> Iterator[tuple[str, Any]]:
    files = document.get("files") or ()
    if len(files) > 1 and (any(f.get(key) for f in files) or not document.get(key)):
        for f in files:
            yield f"{f.get('file') or label}: ", f.get(key)
    else:
        yield "", document.get(key) or (files[0].get(key) if files else None)


def evaluate_quantized_strict_verdict(
    doc: Mapping[str, Any],
    *,
    artifact_label: str = "<artifact>",
    run_kld: bool = False,
    require_long_context: bool = False,
    require_agent_eval: bool = False,
) -> dict[str, Any]:
    files = doc.get("files") or ()
    broken = [
        (
            str(f.get("file") or artifact_label),
            [str(w) for w in (f.get("sanity") or {}).get("warnings") or ()],
        )
        for f in files
        if (f.get("sanity") or {}).get("passed") is False
    ]
    agent: list[str] = []
    for tag, verdict in _blocks(doc, "agent_verdict", artifact_label):
        if verdict:
            calls = (verdict.get("tool_call_json") or {}).get("schema_adherence")
            axes = {
                "tool-call schema adherence": calls,
                **{f"env:{k}": v for k, v in (verdict.get("envs") or {}).items()},
            }
            for name, p in axes.items():
                if p and p["quant_passed"] < p["ref_passed"] and p["p_one_sided"] <= ALPHA:
                    agent.append(
                        f"{tag}{name} regressed "
                        f"({p['ref_passed']}->{p['quant_passed']}/{p['total']}, p={p['p_value']:.4g})"
                    )
        elif require_agent_eval:
            agent.append(f"{tag}agent verdict was requested but missing")
    failed: list[str] = []
    unjudged: list[str] = []
    recalls = list(_blocks(doc, "long_context_recall", artifact_label))
    for tag, recall in recalls:
        probs, unknown = recall_problems(recall, required=require_long_context)
        failed.extend(tag + p for p in probs)
        unjudged.extend(tag + p for p in unknown)
    details = "; ".join(
        f"{n}: {', '.join(ws) or 'generation sanity check failed'}" for n, ws in broken
    )
    reasons = [
        r
        for r, on in (
            ("quantized evaluation produced no judged file entries", run_kld and not files),
            (f"quantized rollout sanity check failed ({details})", broken),
            (f"paired agent-env regression ({'; '.join(agent)})", agent),
            (f"long-context recall failed ({'; '.join(failed)})", failed),
            (f"long-context recall inconclusive ({'; '.join(unjudged)})", unjudged),
        )
        if on
    ]
    lc_ok = all(r for _, r in recalls) and not (failed or unjudged)
    names = ", ".join(n for n, _ in broken)
    fell = [*([f"sanity failed on {names}"] if names else ()), *agent, *failed]
    unsure = list(unjudged) or (
        []
        if files or lc_ok
        else [f"quantized evaluation {artifact_label!r} produced no judged file entries"]
    )
    status = "regressed" if fell else "unclear" if unsure else "passed"
    return {
        "passed": not reasons,
        "status": status,
        "summary": "; ".join(fell or unsure) or f"quantized evaluation {artifact_label!r} passed",
        "reasons": reasons,
        "failed_sanity": broken,
        "agent_regressions": agent,
        "long_context_failures": failed,
        "long_context_indeterminate": unjudged,
        "long_context_paired_passed": lc_ok,
    }


def raise_on_quantized_strict_failure(
    doc: Mapping[str, Any],
    *,
    artifact_label: str,
    require_long_context: bool = False,
    require_agent_eval: bool = False,
) -> None:
    verdict = evaluate_quantized_strict_verdict(
        doc,
        artifact_label=artifact_label,
        require_long_context=require_long_context,
        require_agent_eval=require_agent_eval,
    )
    if not verdict["passed"]:
        kept = ("agent_regressions", "long_context_failures", "long_context_indeterminate")
        raise ActuatorRefusal(
            f"Strict gate blocked export: {'; '.join(verdict['reasons'])}.",
            code="refused",
            facts={
                "strict_gate": True,
                "failed_files": [name for name, _ in verdict["failed_sanity"]],
                "warnings": [w for _, ws in verdict["failed_sanity"] for w in ws],
                **{name: verdict[name] for name in kept},
            },
        )
