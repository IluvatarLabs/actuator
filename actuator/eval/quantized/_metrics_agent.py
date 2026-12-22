"""Tool-call JSON probes, paired agent-environment evaluation, and strict quantized verdict logic."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.quantized._metrics_needles import evaluate_long_context_recall_status
from actuator.eval.stats import ALPHA, mcnemar_exact, paired_counts, paired_delta_ci
from actuator.probes.envs import load_environment
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment, strip_think_block
from actuator.probes.envs.json_schema import extract_json_payload, validate_json_schema

DEFAULT_AGENT_ENVS: tuple[str, ...] = ("json-schema", "format-follow")
_AGENT_MAX_TOKENS = 512
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_TOOL_PROBE_SYSTEM = (
    "You are a tool-calling assistant. Reply with ONLY a single valid JSON object of the form "
    '{"name": "<tool_name>", "arguments": { ... }} matching the declared argument schema. '
    "Do not add prose outside the JSON."
)


def _mk_probe(pid: str, tool: str, req_text: str, schema: dict[str, Any]) -> dict[str, Any]:
    s_json = json.dumps(schema, separators=(",", ":"))
    return {
        "probe_id": pid,
        "tool_name": tool,
        "prompt": f"Tool: {tool}. Arguments schema: {s_json}.\nRequest: {req_text}",
        "arguments_schema": schema,
    }


TOOL_CALL_JSON_PROBES: tuple[dict[str, Any], ...] = (
    _mk_probe(
        "tool_json_01",
        "search_docs",
        (
            "Search engineering docs for TLS certificate rotation, returning up to 5 active "
            "entries without archived docs."
        ),
        {
            "type": "object",
            "required": ["query", "limit", "include_archived"],
            "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "minLength": 2},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "include_archived": {"type": "boolean"},
            },
        },
    ),
    _mk_probe(
        "tool_json_02",
        "run_sql",
        "Run a read-only SQL query against the analytics database to count active accounts.",
        {
            "type": "object",
            "required": ["database", "sql", "read_only"],
            "additionalProperties": False,
            "properties": {
                "database": {"type": "string", "enum": ["analytics", "billing", "inventory"]},
                "sql": {"type": "string", "minLength": 5},
                "read_only": {"type": "boolean"},
            },
        },
    ),
    _mk_probe(
        "tool_json_03",
        "create_ticket",
        (
            "File a high-priority ticket titled 'Checkout timeout spikes' tagged with "
            "payments and latency."
        ),
        {
            "type": "object",
            "required": ["title", "priority", "labels"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string", "minLength": 4},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                "labels": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "uniqueItems": True,
                    "items": {"type": "string", "minLength": 2},
                },
            },
        },
    ),
    _mk_probe(
        "tool_json_04",
        "fetch_metrics",
        "Fetch p95 and p99 metrics for the auth-gateway service over the past 60 minutes.",
        {
            "type": "object",
            "required": ["service", "window_minutes", "aggregations"],
            "additionalProperties": False,
            "properties": {
                "service": {"type": "string", "minLength": 2},
                "window_minutes": {"type": "integer", "minimum": 5, "maximum": 1440},
                "aggregations": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": ["avg", "p50", "p95", "p99"]},
                },
            },
        },
    ),
    _mk_probe(
        "tool_json_05",
        "schedule_job",
        "Schedule an enabled nightly job named nightly-backup at '0 2 * * *' with 3 retries.",
        {
            "type": "object",
            "required": ["job_id", "cron", "retries", "enabled"],
            "additionalProperties": False,
            "properties": {
                "job_id": {"type": "string", "pattern": "^[a-z0-9-]+$"},
                "cron": {"type": "string", "minLength": 9},
                "retries": {"type": "integer", "minimum": 0, "maximum": 5},
                "enabled": {"type": "boolean"},
            },
        },
    ),
    _mk_probe(
        "tool_json_06",
        "send_webhook",
        (
            "Post a build.completed webhook to https://hooks.example.org/ci with id 'run-42' "
            "and status 'ok'."
        ),
        {
            "type": "object",
            "required": ["url", "event", "payload"],
            "additionalProperties": False,
            "properties": {
                "url": {"type": "string", "pattern": "^https://"},
                "event": {"type": "string", "minLength": 3},
                "payload": {
                    "type": "object",
                    "required": ["id", "status"],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "status": {"type": "string", "enum": ["ok", "error"]},
                    },
                },
            },
        },
    ),
    _mk_probe(
        "tool_json_07",
        "update_feature_flag",
        "Set feature flag fast_checkout to 25 percent in staging.",
        {
            "type": "object",
            "required": ["flag", "rollout_pct", "environments"],
            "additionalProperties": False,
            "properties": {
                "flag": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "rollout_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                "environments": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": ["dev", "staging", "prod"]},
                },
            },
        },
    ),
    _mk_probe(
        "tool_json_08",
        "read_file_range",
        "Read lines 120 through 180 of src/router.py.",
        {
            "type": "object",
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
        },
    ),
    _mk_probe(
        "tool_json_09",
        "calculate_quote",
        "Quote 3 units of sku 'widget-alpha' at 19.50 USD.",
        {
            "type": "object",
            "required": ["currency", "items"],
            "additionalProperties": False,
            "properties": {
                "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["sku", "qty", "unit_price"],
                        "additionalProperties": False,
                        "properties": {
                            "sku": {"type": "string", "minLength": 1},
                            "qty": {"type": "integer", "minimum": 1},
                            "unit_price": {"type": "number", "exclusiveMinimum": 0},
                        },
                    },
                },
            },
        },
    ),
    _mk_probe(
        "tool_json_10",
        "deploy_release",
        "Prepare a dry-run deployment of search-api version 2.4.1 with a 10 percent canary.",
        {
            "type": "object",
            "required": ["service", "version", "canary_pct", "dry_run"],
            "additionalProperties": False,
            "properties": {
                "service": {"type": "string", "minLength": 2},
                "version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
                "canary_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                "dry_run": {"type": "boolean"},
            },
        },
    ),
    _mk_probe(
        "tool_json_11",
        "query_calendar",
        "Check availability on 1999-03-14 for ada@example.org and grace@example.org.",
        {
            "type": "object",
            "required": ["date", "attendees"],
            "additionalProperties": False,
            "properties": {
                "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                "attendees": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "pattern": "@"},
                },
            },
        },
    ),
    _mk_probe(
        "tool_json_12",
        "kv_mutate",
        "Delete cache key session_token_99 with ttl_seconds set to 0.",
        {
            "type": "object",
            "required": ["action", "key", "ttl_seconds"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": ["get", "set", "delete"]},
                "key": {"type": "string", "minLength": 1},
                "ttl_seconds": {"type": "integer", "minimum": 0},
            },
        },
    ),
)


def grade_tool_call_json_response(reply: str, probe: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = strip_think_block(str(reply or ""))
    payload: dict[str, Any] | None = None
    if cleaned:
        m = _TOOL_CALL_TAG_RE.search(cleaned)
        if m:
            try:
                p = json.loads(m.group(1))
                payload = p if isinstance(p, dict) else None
            except ValueError:
                payload = None
        if payload is None:
            ok, p = extract_json_payload(cleaned, allow_fence=True)
            payload = p if (ok and isinstance(p, dict)) else None
    if payload is None:
        return {"valid_json": False, "schema_valid": False, "errors": ["invalid JSON object"]}
    if payload.get("name") != str(probe["tool_name"]):
        return {
            "valid_json": True,
            "schema_valid": False,
            "errors": [f"expected tool name {probe['tool_name']!r}, got {payload.get('name')!r}"],
        }
    raw_args = payload.get("arguments")
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except ValueError:
            return {
                "valid_json": True,
                "schema_valid": False,
                "errors": ["arguments string is not valid JSON"],
            }
    if not isinstance(raw_args, dict):
        return {
            "valid_json": True,
            "schema_valid": False,
            "errors": ["arguments must be a JSON object"],
        }
    _, errs = validate_json_schema(raw_args, probe["arguments_schema"])
    return {"valid_json": True, "schema_valid": not errs, "errors": errs}


def aggregate_paired_binary_verdict(
    ref_passed_vec: Sequence[bool | int],
    quant_passed_vec: Sequence[bool | int],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    rb = [1 if bool(v) else 0 for v in ref_passed_vec]
    qb = [1 if bool(v) else 0 for v in quant_passed_vec]
    bp, ro, qo, bf = paired_counts(rb, qb)
    tot = len(rb)
    rp = bp + ro
    qp = bp + qo
    p1, p2 = mcnemar_exact(gains=qo, losses=ro)
    lo, hi = paired_delta_ci(both_hit=bp, ref_only=ro, cand_only=qo, both_miss=bf, alpha=alpha)
    return {
        "ref_passed": rp,
        "quant_passed": qp,
        "total": tot,
        "ref_pass_rate": round(rp / tot, 6),
        "quant_pass_rate": round(qp / tot, 6),
        "delta": round((qp - rp) / tot, 6),
        "p_value": float(p2),
        "p_one_sided": float(p1),
        "delta_ci": [round(float(lo), 6), round(float(hi), 6)],
        "both_pass": bp,
        "ref_only": ro,
        "quant_only": qo,
        "both_fail": bf,
    }


def aggregate_tool_call_json_verdict(
    ref_outcomes: Sequence[Mapping[str, Any]],
    quant_outcomes: Sequence[Mapping[str, Any]],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    if len(ref_outcomes) != len(quant_outcomes) or not ref_outcomes:
        raise ValueError("ref_outcomes and quant_outcomes must be non-empty and equal length")
    vj = aggregate_paired_binary_verdict(
        [bool(r.get("valid_json")) for r in ref_outcomes],
        [bool(q.get("valid_json")) for q in quant_outcomes],
        alpha=alpha,
    )
    sc = aggregate_paired_binary_verdict(
        [bool(r.get("schema_valid")) for r in ref_outcomes],
        [bool(q.get("schema_valid")) for q in quant_outcomes],
        alpha=alpha,
    )
    return {
        "total": len(ref_outcomes),
        "valid_json": vj,
        "schema_adherence": sc,
        "ref_valid_json_rate": vj["ref_pass_rate"],
        "quant_valid_json_rate": vj["quant_pass_rate"],
        "valid_json_p_value": vj["p_value"],
        "ref_schema_adherence_rate": sc["ref_pass_rate"],
        "quant_schema_adherence_rate": sc["quant_pass_rate"],
        "schema_adherence_p_value": sc["p_value"],
    }


def resolve_agent_envs(agent_envs: Sequence[str] | None = None) -> tuple[str, ...]:
    cleaned: list[str] = []
    for raw in DEFAULT_AGENT_ENVS if agent_envs is None else tuple(agent_envs):
        name = str(raw).strip().removeprefix("env:").strip().lower()
        if name:
            load_environment(name)
            if name not in cleaned:
                cleaned.append(name)
    if not cleaned:
        raise ActuatorRefusal("Pass at least one built-in environment for --agent-envs.")
    return tuple(cleaned)


def _normalize_env_messages(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [dict(m) for m in raw if isinstance(m, Mapping)]
    return []


def _run_agent_pass_via_chat_fn(
    chat_fn: Callable[[Sequence[Mapping[str, Any]], int], str],
    *,
    probes: Sequence[Mapping[str, Any]],
    loaded_envs: Sequence[tuple[str, RolloutEnvironment, Sequence[EnvironmentTask]]],
) -> tuple[list[dict[str, Any]], dict[str, tuple[list[bool], list[float]]]]:
    probe_out = [
        grade_tool_call_json_response(
            chat_fn(
                [
                    {"role": "system", "content": _TOOL_PROBE_SYSTEM},
                    {"role": "user", "content": str(p["prompt"])},
                ],
                _AGENT_MAX_TOKENS,
            ),
            p,
        )
        for p in probes
    ]
    env_res: dict[str, tuple[list[bool], list[float]]] = {}
    for ename, env, tasks in loaded_envs:
        passed_l = []
        scores_l = []
        for task in tasks:
            state = env.reset(task)
            try:
                msgs = (
                    _normalize_env_messages(state["initial_messages"])
                    if (isinstance(state, Mapping) and state.get("initial_messages"))
                    else task.to_messages()
                )
                rew = 0.0
                for _ in range(max(1, int(getattr(env, "max_turns", 1))) if env.multi_turn else 1):
                    reply = chat_fn(msgs, _AGENT_MAX_TOKENS)
                    msgs.append({"role": "assistant", "content": reply})
                    sres = env.step(state, reply)
                    rew = float(sres.reward)
                    if sres.done:
                        break
                    info = sres.info if isinstance(sres.info, Mapping) else {}
                    if info.get("context_reset"):
                        msgs = _normalize_env_messages(info["context_reset"])
                    elif sres.observation:
                        msgs.append(
                            {
                                "role": str(info.get("observation_role") or "user"),
                                "content": sres.observation,
                            }
                        )
                rew = rew if math.isfinite(rew) else 0.0
                scores_l.append(rew)
                passed_l.append(rew >= 1.0 - 1e-6)
            finally:
                env.close_episode(state)
        env_res[ename] = (passed_l, scores_l)
    return probe_out, env_res


def _assemble_agent_verdict(
    runtime: str,
    kv_quant: str | int | None,
    cpu_moe: int | None,
    env_names: Sequence[str],
    ref_probes: Sequence[Mapping[str, Any]],
    quant_probes: Sequence[Mapping[str, Any]],
    ref_envs: Mapping[str, tuple[list[bool], list[float]]],
    quant_envs: Mapping[str, tuple[list[bool], list[float]]],
) -> dict[str, Any]:
    tool_blk = aggregate_tool_call_json_verdict(ref_probes, quant_probes)
    all_r = [bool(p.get("schema_valid")) for p in ref_probes]
    all_q = [bool(p.get("schema_valid")) for p in quant_probes]
    envs_blk: dict[str, dict[str, Any]] = {}
    for name in env_names:
        rp, rs = ref_envs[name]
        qp, qs = quant_envs[name]
        v = aggregate_paired_binary_verdict(rp, qp)
        v.update(
            {
                "ref_mean_score": round(math.fsum(rs) / len(rs), 6) if rs else 0.0,
                "quant_mean_score": round(math.fsum(qs) / len(qs), 6) if qs else 0.0,
            }
        )
        envs_blk[name] = v
        all_r.extend(rp)
        all_q.extend(qp)
    return {
        "runtime": runtime,
        "kv_quant": kv_quant,
        "cpu_moe": cpu_moe,
        "tool_call_json": tool_blk,
        "envs": envs_blk,
        "overall": aggregate_paired_binary_verdict(all_r, all_q),
    }


def _agent_verdict_regressions(agent_doc: Any, *, prefix: str = "") -> list[str]:
    if not isinstance(agent_doc, Mapping):
        return []
    tag = f"{prefix}: " if prefix else ""
    regs = []
    tc = (agent_doc.get("tool_call_json") or {}).get("schema_adherence") or {}
    if (
        isinstance(tc, Mapping)
        and tc.get("quant_passed", 0) < tc.get("ref_passed", 0)
        and float(tc.get("p_one_sided", tc.get("p_value", 1.0))) <= 0.05
    ):
        regs.append(
            (
                f"{tag}tool-call schema adherence regressed ({tc['ref_passed']}->"
                f"{tc['quant_passed']}/{tc['total']}, p="
                f"{float(tc.get('p_value', tc.get('p_one_sided', 1.0))):.4g})"
            )
        )
    raw_envs: dict[str, Any] = {}
    for key in ("environments", "envs"):
        blk = agent_doc.get(key)
        if isinstance(blk, Mapping):
            raw_envs.update(blk)
    for name, stats in raw_envs.items():
        if (
            isinstance(stats, Mapping)
            and stats.get("quant_passed", 0) < stats.get("ref_passed", 0)
            and float(stats.get("p_one_sided", stats.get("p_value", 1.0))) <= 0.05
        ):
            regs.append(
                (
                    f"{tag}env:{name} regressed ({stats['ref_passed']}->"
                    f"{stats['quant_passed']}/{stats['total']}, p="
                    f"{float(stats.get('p_value', stats.get('p_one_sided', 1.0))):.4g})"
                )
            )
    return regs


def evaluate_quantized_strict_verdict(
    doc: Mapping[str, Any],
    *,
    artifact_label: str = "<artifact>",
    run_kld: bool = False,
    require_long_context: bool = False,
    require_agent_eval: bool = False,
) -> dict[str, Any]:
    """Canonical strict-gate evaluator across single-file and multi-candidate ``quantized.json`` docs."""
    entries = [e for e in (doc.get("files") or ()) if isinstance(e, Mapping)]
    failed_sanity = [
        (
            str(e.get("file") or artifact_label),
            [str(w) for w in (s.get("warnings") or ()) if str(w).strip()],
        )
        for e in entries
        if isinstance(s := e.get("sanity"), Mapping) and s.get("passed") is False
    ]
    agent_regs: list[str] = []
    if len(entries) > 1 and (
        any(isinstance(e.get("agent_verdict"), Mapping) for e in entries)
        or not isinstance(doc.get("agent_verdict"), Mapping)
    ):
        for e in entries:
            lbl = str(e.get("file") or artifact_label)
            av = e.get("agent_verdict")
            if isinstance(av, Mapping):
                agent_regs.extend(_agent_verdict_regressions(av, prefix=lbl))
            elif require_agent_eval:
                agent_regs.append(f"{lbl}: agent verdict was requested but missing")
    else:
        av = (
            entries[0].get("agent_verdict")
            if (len(entries) == 1 and isinstance(entries[0].get("agent_verdict"), Mapping))
            else doc.get("agent_verdict")
        )
        if isinstance(av, Mapping):
            agent_regs.extend(_agent_verdict_regressions(av))
        elif require_agent_eval:
            agent_regs.append("agent verdict was requested but missing")
    lc_failed, lc_indet, lc_ok = evaluate_long_context_recall_status(
        doc, require_present=require_long_context
    )
    missing_entries = bool(run_kld and not entries)
    reasons = [
        *(["quantized evaluation produced no judged file entries"] if missing_entries else []),
        *(
            [
                (
                    "quantized rollout sanity check failed ("
                    f"{'; '.join(f'{n}: ' + (', '.join(w) if w else 'generation sanity check failed') for n, w in failed_sanity)}"
                    ")"
                )
            ]
            if failed_sanity
            else []
        ),
        *(["paired agent-env regression (" + "; ".join(agent_regs) + ")"] if agent_regs else []),
        *(["long-context recall failed (" + "; ".join(lc_failed) + ")"] if lc_failed else []),
        *(["long-context recall inconclusive (" + "; ".join(lc_indet) + ")"] if lc_indet else []),
    ]
    return {
        "passed": not reasons,
        "reasons": reasons,
        "failed_sanity": failed_sanity,
        "agent_regressions": agent_regs,
        "long_context_failures": lc_failed,
        "long_context_indeterminate": lc_indet,
        "long_context_paired_passed": lc_ok,
        "missing_entries": missing_entries,
    }
