"""Localized single-turn trace repair (Salesforce ``arXiv:2609.09134``).

Pure stdlib plus Actuator's reflection LM helper, redactor, reasoning stripper,
and ACL contract (zero heavy ML imports). Emits conversational ``prompt`` +
``completion`` rows strictly for completion-only loss on the rewritten turn.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.harness._refine_runtime import _extract_json_fallback
from actuator.harness.refine import (
    BudgetExhaustedError,
    BudgetLedger,
    ReflectionLMConfig,
    make_openai_reflection_lm,
    validate_reflection_credentials,
)
from actuator.harness.traces import (
    CapturedTrace,
    _write_hashed_jsonl,
    is_tool_error_turn,
    sanitize_trace,
)
from actuator.proxy.redact import RedactionStats, redact_object
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope
from actuator.text.thinking import strip_thinking

__all__ = [
    "DEFAULT_CONTINUATIONS",
    "DEFAULT_MIN_PASSES",
    "MAX_PASSING_CAP",
    "MAX_REPAIRED_CAP",
    "ContinuationVerifier",
    "LocalizedFailure",
    "RepairedTurnRecord",
    "RewriterFn",
    "TraceRepairConfig",
    "TraceRepairSummary",
    "build_trace_repair_dataset",
    "localize_failure_turn",
    "resolve_assistant_turn_index",
]

MAX_REPAIRED_CAP = 400
MAX_PASSING_CAP = 50
DEFAULT_CONTINUATIONS = 3
DEFAULT_MIN_PASSES = 1

VerificationMode = Literal["verified", "unverified_offline"]
ContinuationVerifier = Callable[[CapturedTrace, int, dict[str, Any], int], Sequence[bool]]
RewriterFn = Callable[
    [CapturedTrace, int, list[dict[str, Any]], str], Mapping[str, Any] | str | None
]
LocatorFn = Callable[[CapturedTrace, list[dict[str, Any]]], int | None]

_ENVELOPE_TURN_KEYS: tuple[str, ...] = (
    "rewritten_turn",
    "repaired_turn",
    "fixed_turn",
    "corrected_turn",
    "assistant_turn",
    "flawed_assistant_turn",
    "turn",
    "message",
)


@dataclass(frozen=True)
class LocalizedFailure:
    """Result of localizing the failure-causing assistant turn inside a trajectory."""

    train_turn_index: int
    assistant_turn_index: int
    trigger_turn_index: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_turn_index": self.train_turn_index,
            "assistant_turn_index": self.assistant_turn_index,
            "trigger_turn_index": self.trigger_turn_index,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TraceRepairConfig:
    """Configuration for localized single-turn trace repair."""

    max_repaired: int = MAX_REPAIRED_CAP
    max_passing: int = MAX_PASSING_CAP
    n_continuations: int = DEFAULT_CONTINUATIONS
    min_passes: int = DEFAULT_MIN_PASSES
    verification_mode: VerificationMode = "verified"
    require_weight_eligible: bool = True
    allow_public_without_flag: bool = True
    passing_turn_strategy: Literal["last", "random"] = "last"
    seed: int = 42
    reflection_lm: ReflectionLMConfig | None = None
    max_reflection_calls: int | None = None
    max_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_repaired < 0:
            raise ValueError("max_repaired must be non-negative")
        if self.max_repaired > MAX_REPAIRED_CAP:
            raise ActuatorRefusal(
                (
                    f"max_repaired={self.max_repaired} exceeds the arXiv:2609.09134 cap of "
                    f"{MAX_REPAIRED_CAP} repaired turns."
                ),
                code="refused",
                facts={"max_repaired": self.max_repaired, "cap": MAX_REPAIRED_CAP},
            )
        if self.max_passing < 0:
            raise ValueError("max_passing must be non-negative")
        if self.max_passing > MAX_PASSING_CAP:
            raise ActuatorRefusal(
                (
                    f"max_passing={self.max_passing} exceeds the arXiv:2609.09134 cap of "
                    f"{MAX_PASSING_CAP} passing student examples."
                ),
                code="refused",
                facts={"max_passing": self.max_passing, "cap": MAX_PASSING_CAP},
            )
        if self.n_continuations < 1 or not (1 <= self.min_passes <= self.n_continuations):
            raise ValueError(
                "n_continuations must be >= 1 and min_passes must be in [1, n_continuations]"
            )
        if self.verification_mode not in ("verified", "unverified_offline"):
            raise ValueError(
                (
                    "verification_mode must be 'verified' or 'unverified_offline', got "
                    f"{self.verification_mode!r}"
                )
            )
        if self.passing_turn_strategy not in ("last", "random"):
            raise ValueError(
                (
                    "passing_turn_strategy must be 'last' or 'random', got "
                    f"{self.passing_turn_strategy!r}"
                )
            )


@dataclass(frozen=True)
class RepairedTurnRecord:
    """Single conversational ``prompt`` + ``completion`` row for localized SFT."""

    prompt: tuple[dict[str, Any], ...]
    completion: tuple[dict[str, Any], ...]
    train_turn_index: int
    assistant_turn_index: int
    repair_verified: bool
    continuation_pass_rate: float | None
    source_trace_id: str
    acl_scope: str
    weight_eligible: bool
    example_kind: Literal["repaired", "passing"] = "repaired"

    def to_jsonl_row(self) -> dict[str, Any]:
        return {
            "prompt": [dict(m) for m in self.prompt],
            "completion": [dict(m) for m in self.completion],
            "train_turn_index": self.train_turn_index,
            "assistant_turn_index": self.assistant_turn_index,
            "repair_verified": self.repair_verified,
            "continuation_pass_rate": None
            if self.continuation_pass_rate is None
            else round(float(self.continuation_pass_rate), 4),
            "source_trace_id": self.source_trace_id,
            "acl_scope": self.acl_scope,
            "weight_eligible": self.weight_eligible,
            "example_kind": self.example_kind,
        }


@dataclass(frozen=True)
class TraceRepairSummary:
    """Audit summary returned by :func:`build_trace_repair_dataset`."""

    out_path: Path
    repaired_count: int
    passing_count: int
    total_exported: int
    rejected_unverified_count: int
    rejected_noop_count: int
    skipped_unlocalizable_count: int
    effective_acl_scope: str
    verification_mode: VerificationMode
    sha256: str
    records: tuple[RepairedTurnRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_path": str(self.out_path),
            "repaired_count": self.repaired_count,
            "passing_count": self.passing_count,
            "total_exported": self.total_exported,
            "rejected_unverified_count": self.rejected_unverified_count,
            "rejected_noop_count": self.rejected_noop_count,
            "skipped_unlocalizable_count": self.skipped_unlocalizable_count,
            "effective_acl_scope": self.effective_acl_scope,
            "verification_mode": self.verification_mode,
            "sha256": self.sha256,
        }


def resolve_assistant_turn_index(
    messages: Sequence[Mapping[str, Any]], raw_index: int
) -> tuple[int, int]:
    """Resolve ``raw_index`` in full ``messages`` to ``(train_turn_index, assistant_turn_index)``."""
    if not messages:
        raise ValueError("messages must be non-empty")
    if not (0 <= raw_index < len(messages)):
        raise ValueError(
            f"raw_index={raw_index} out of bounds for messages of length {len(messages)}"
        )
    idx = raw_index
    while idx >= 1 and str(messages[idx].get("role") or "") != "assistant":
        idx -= 1
    if idx < 1 or str(messages[idx].get("role") or "") != "assistant":
        raise ValueError(
            (
                "no preceding assistant turn with non-empty prefix found at or before index "
                f"{raw_index}"
            )
        )
    asst_idx = sum(1 for pos in range(idx) if str(messages[pos].get("role") or "") == "assistant")
    return idx, asst_idx


def localize_failure_turn(
    trace: CapturedTrace,
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    locator_fn: LocatorFn | None = None,
) -> LocalizedFailure | None:
    """Locate the single assistant turn ``t*`` responsible for a failed trajectory."""
    msg_list = [dict(m) for m in messages] if messages is not None else trace.to_messages()
    if len(msg_list) < 2:
        return None
    if locator_fn is not None:
        raw_idx = locator_fn(trace, msg_list)
        if raw_idx is None:
            return None
        try:
            train_idx, asst_idx = resolve_assistant_turn_index(msg_list, int(raw_idx))
        except ValueError:
            return None
        return LocalizedFailure(
            train_idx,
            asst_idx,
            int(raw_idx),
            f"localized via locator_fn (trigger={raw_idx}, resolved_assistant={train_idx})",
        )
    if len(trace.turns) == len(msg_list):
        for idx, turn in enumerate(trace.turns):
            if is_tool_error_turn(turn):
                try:
                    train_idx, asst_idx = resolve_assistant_turn_index(msg_list, idx)
                except ValueError:
                    continue
                reason = (
                    (
                        f"backtracked from failing tool turn {idx} to preceding assistant "
                        f"turn {train_idx}"
                    )
                    if turn.role == "tool"
                    else f"assistant turn {train_idx} emitted failing tool call"
                )
                return LocalizedFailure(train_idx, asst_idx, idx, reason)
    for idx in range(len(msg_list) - 1, 0, -1):
        if str(msg_list[idx].get("role") or "") == "assistant":
            train_idx, asst_idx = resolve_assistant_turn_index(msg_list, idx)
            return LocalizedFailure(
                train_idx,
                asst_idx,
                idx,
                f"no explicit tool error found; selected final assistant turn {train_idx}",
            )
    return None


def _build_rewrite_prompt(
    *, prefix: Sequence[Mapping[str, Any]], flawed_turn: Mapping[str, Any], failure_context: str
) -> list[dict[str, Any]]:
    sys_prompt = (
        "You repair ONE failing assistant turn in an agent trajectory. Keep every earlier student prefix "
        "turn unchanged. Rewrite ONLY the single target assistant turn so the agent takes the right next "
        "action. Preserve existing entity names, symbol names, file paths, and tool names exactly as given "
        'in the conversation. Return ONLY a flat JSON object with keys {"content": "<assistant text>", '
        '"tool_calls": [<optional OpenAI tool_call dicts>]} without wrapping it in outer keys.'
    )
    user_body = (
        "Rewrite ONLY the single flawed assistant turn below so the trajectory recovers.\n\n"
        f"### Student Prefix (context only, keep unchanged)\n{json.dumps(list(prefix), ensure_ascii=False, indent=2)}\n\n"
        f"### Flawed Assistant Turn (replace this turn only)\n{json.dumps(dict(flawed_turn), ensure_ascii=False, indent=2)}\n\n"
        f"### Observed Failure\n{failure_context}\n\n"
        '### Required Output\nReturn ONLY a flat JSON object: {"content": "...", "tool_calls": [...]}'
    )
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_body}]


def _unwrap_turn_envelope(obj: Mapping[str, Any]) -> Mapping[str, Any]:
    cur = obj
    for _ in range(3):
        if "content" in cur or "tool_calls" in cur:
            return cur
        nxt = next((cur[k] for k in _ENVELOPE_TURN_KEYS if isinstance(cur.get(k), Mapping)), None)
        if nxt is None:
            return cur
        cur = nxt
    return cur


def _try_recover_missing_brace_json(text: str) -> dict[str, Any] | None:
    cands = (
        ([text.replace("]}", "}]}", 1)] if "]}" in text else [])
        + ([text.rstrip() + "}"] if text.rstrip().endswith("]") else [])
        + [text.rstrip() + "}"]
    )
    return next((p for c in cands if (p := _extract_json_fallback(c)) is not None), None)


def _normalize_rewritten_turn(raw: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = strip_thinking(raw).strip()
        parsed = _extract_json_fallback(cleaned)
        if parsed is None and (
            cleaned.lstrip().startswith(("{", "```json"))
            or '"tool_calls"' in cleaned
            or '"content"' in cleaned
        ):
            parsed = _try_recover_missing_brace_json(cleaned)
            if parsed is None:
                return None
        if parsed is not None:
            raw = parsed
        elif not cleaned:
            return None
        else:
            raw = {"role": "assistant", "content": cleaned}
    if not isinstance(raw, Mapping):
        return None
    clean_raw = redact_object(dict(raw), RedactionStats())
    if not isinstance(clean_raw, Mapping):
        return None
    clean_raw = _unwrap_turn_envelope(clean_raw)
    r = clean_raw.get("role")
    if r is not None and str(r).strip().lower() != "assistant":
        return None
    out: dict[str, Any] = {"role": "assistant", "content": str(clean_raw.get("content") or "")}
    raw_calls = clean_raw.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        norm_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    p = json.loads(args)
                    args = p if isinstance(p, dict) else {"raw": p}
                except ValueError:
                    args = {"raw": args}
            else:
                args = dict(args) if isinstance(args, Mapping) else {"raw": args}
            norm_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        if norm_calls:
            out["tool_calls"] = norm_calls
    return out if (out["content"].strip() or out.get("tool_calls")) else None


def _failure_context_summary(
    messages: Sequence[Mapping[str, Any]], localized: LocalizedFailure
) -> str:
    parts = [localized.reason]
    trig = localized.trigger_turn_index
    if trig != localized.train_turn_index and 0 <= trig < len(messages):
        snippet = str(messages[trig].get("content") or "").strip()[:800]
        if snippet:
            parts.append(f"trigger_turn_{trig}: {snippet}")
    elif (
        localized.train_turn_index + 1 < len(messages)
        and messages[localized.train_turn_index + 1].get("role") == "tool"
    ):
        snippet = str(messages[localized.train_turn_index + 1].get("content") or "").strip()[:800]
        if snippet:
            parts.append(f"next_tool_turn: {snippet}")
    return "\n".join(parts)


def _format_passing_trace_record(
    trace: CapturedTrace,
    *,
    effective_acl_scope: str,
    strategy: Literal["last", "random"],
    rng: random.Random,
) -> RepairedTurnRecord | None:
    messages = trace.to_messages()
    asst_indices = [
        i for i in range(1, len(messages)) if str(messages[i].get("role") or "") == "assistant"
    ]
    if not asst_indices:
        return None
    train_idx, asst_idx = resolve_assistant_turn_index(
        messages, asst_indices[-1] if strategy == "last" else rng.choice(asst_indices)
    )
    return RepairedTurnRecord(
        prompt=tuple(messages[:train_idx]),
        completion=(messages[train_idx],),
        train_turn_index=train_idx,
        assistant_turn_index=asst_idx,
        repair_verified=True,
        continuation_pass_rate=1.0,
        source_trace_id=trace.trace_id,
        acl_scope=effective_acl_scope,
        weight_eligible=trace.weight_eligible,
        example_kind="passing",
    )


def _validate_repair_inputs(
    traces: Sequence[CapturedTrace], cfg: TraceRepairConfig
) -> tuple[list[CapturedTrace], str]:
    if not traces:
        raise ActuatorRefusal("No traces were provided for trace_repair.", code="refused")
    if cfg.verification_mode == "verified" and cfg.max_repaired > 0:
        pass
    sanitized: list[CapturedTrace] = []
    for trace in traces:
        try:
            validate_acl_scope(trace.acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
        sanitized.append(sanitize_trace(trace)[0])
    if cfg.require_weight_eligible:
        from actuator.recipes.stages import is_public_acl_scope

        ineligible = [
            t.trace_id
            for t in sanitized
            if not t.weight_eligible
            and not (cfg.allow_public_without_flag and is_public_acl_scope(t.acl_scope))
        ]
        if ineligible:
            raise ActuatorRefusal(
                (
                    f"Refusing trace_repair on {len(ineligible)} non-public trace(s) with "
                    f"weight_eligible=False ({', '.join(ineligible[:5])})."
                ),
                code="refused",
                facts={"ineligible_count": len(ineligible), "ineligible_ids": ineligible[:10]},
            )
    shared_acl = intersect_acl_scopes([t.acl_scope for t in sanitized])
    if shared_acl is None:
        distinct = sorted({t.acl_scope for t in sanitized})
        raise ActuatorRefusal(
            (
                f"Refusing to mix traces across incompatible ACL scopes ({', '.join(distinct)}"
                ") in trace_repair."
            ),
            code="refused",
            facts={"acl_scopes": distinct},
        )
    return sanitized, shared_acl


def _repair_failed_traces(
    failed_traces: Sequence[CapturedTrace],
    cfg: TraceRepairConfig,
    *,
    shared_acl: str,
    ledger: BudgetLedger,
    continuation_verifier: ContinuationVerifier | None,
    rewriter_fn: RewriterFn | None,
    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None,
    locator_fn: LocatorFn | None,
) -> tuple[list[RepairedTurnRecord], int, int, int]:
    repaired: list[RepairedTurnRecord] = []
    rej_unverified = rej_noop = skipped_unloc = 0
    for trace in failed_traces:
        if len(repaired) >= cfg.max_repaired or ledger.exhausted():
            break
        messages = trace.to_messages()
        localized = localize_failure_turn(trace, messages=messages, locator_fn=locator_fn)
        if localized is None:
            skipped_unloc += 1
            continue
        t_idx = localized.train_turn_index
        prefix = messages[:t_idx]
        flawed_turn = messages[t_idx]
        failure_ctx = _failure_context_summary(messages, localized)
        try:
            if rewriter_fn is not None:
                ledger.consume_reflection(1)
                raw_rewrite = rewriter_fn(trace, t_idx, messages, failure_ctx)
            else:
                assert lm_callable is not None
                raw_rewrite = lm_callable(
                    _build_rewrite_prompt(
                        prefix=prefix, flawed_turn=flawed_turn, failure_context=failure_ctx
                    )
                )
        except BudgetExhaustedError:
            break
        rewritten = _normalize_rewritten_turn(raw_rewrite)
        if rewritten is None or rewritten == flawed_turn:
            rej_noop += 1
            continue
        if cfg.verification_mode == "verified":
            assert continuation_verifier is not None
            outcomes = list(
                continuation_verifier(trace, t_idx, dict(rewritten), cfg.n_continuations)
            )
            passes = sum(1 for ok in outcomes if bool(ok))
            if not outcomes or passes < cfg.min_passes:
                rej_unverified += 1
                continue
            verified_flag = True
            pass_rate = passes / len(outcomes)
        else:
            verified_flag = False
            pass_rate = None
        repaired.append(
            RepairedTurnRecord(
                prompt=tuple(prefix),
                completion=(rewritten,),
                train_turn_index=t_idx,
                assistant_turn_index=localized.assistant_turn_index,
                repair_verified=verified_flag,
                continuation_pass_rate=pass_rate,
                source_trace_id=trace.trace_id,
                acl_scope=shared_acl,
                weight_eligible=trace.weight_eligible,
                example_kind="repaired",
            )
        )
    return repaired, rej_unverified, rej_noop, skipped_unloc


def build_trace_repair_dataset(
    traces: Sequence[CapturedTrace],
    out_path: Path | str,
    *,
    config: TraceRepairConfig | None = None,
    continuation_verifier: ContinuationVerifier | None = None,
    rewriter_fn: RewriterFn | None = None,
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None,
    locator_fn: LocatorFn | None = None,
) -> TraceRepairSummary:
    """Build a localized single-turn ``trace_repair`` JSONL dataset in ``prompt`` + ``completion`` shape."""
    cfg = config or TraceRepairConfig()
    if cfg.verification_mode == "verified" and continuation_verifier is None:
        raise ActuatorRefusal(
            "trace_repair requires a continuation_verifier in default verification_mode='verified'. "
            "Supply continuation_verifier or pass TraceRepairConfig(verification_mode='unverified_offline').",
            code="refused",
            facts={"verification_mode": cfg.verification_mode},
        )
    sanitized, shared_acl = _validate_repair_inputs(traces, cfg)
    failed = [
        t
        for t in sanitized
        if t.passed is False or (t.passed is None and t.reward is not None and t.reward <= 0.0)
    ]
    passing = [
        t
        for t in sanitized
        if t.passed is True or (t.passed is None and t.reward is not None and t.reward > 0.0)
    ]

    ledger = BudgetLedger(
        max_reflection_calls=cfg.max_reflection_calls, max_wall_seconds=cfg.max_wall_seconds
    )
    if cfg.reflection_lm is not None and rewriter_fn is None and reflection_lm_fn is None:
        validate_reflection_credentials(cfg.reflection_lm)
    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None
    if failed and cfg.max_repaired > 0 and rewriter_fn is None:
        if reflection_lm_fn is not None:

            def _wrapped_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
                ledger.consume_reflection(1)
                return str(reflection_lm_fn(prompt))

            lm_callable = _wrapped_lm
        elif cfg.reflection_lm is not None:
            lm_callable = make_openai_reflection_lm(cfg.reflection_lm, ledger=ledger)
        else:
            raise ActuatorRefusal(
                (
                    "trace_repair requires rewriter_fn, reflection_lm_fn, or "
                    "TraceRepairConfig.reflection_lm when failed traces are present."
                ),
                code="refused",
            )

    repaired, rej_unv, rej_noop, skip_unloc = _repair_failed_traces(
        failed,
        cfg,
        shared_acl=shared_acl,
        ledger=ledger,
        continuation_verifier=continuation_verifier,
        rewriter_fn=rewriter_fn,
        lm_callable=lm_callable,
        locator_fn=locator_fn,
    )
    rng = random.Random(cfg.seed)
    passing_pool = list(passing)
    if len(passing_pool) > cfg.max_passing:
        rng.shuffle(passing_pool)
    passing_recs: list[RepairedTurnRecord] = []
    for trace in passing_pool:
        if len(passing_recs) >= cfg.max_passing:
            break
        rec = _format_passing_trace_record(
            trace, effective_acl_scope=shared_acl, strategy=cfg.passing_turn_strategy, rng=rng
        )
        if (rec) is not None:
            passing_recs.append(rec)

    all_records = tuple(repaired + passing_recs)
    if not all_records:
        raise ActuatorRefusal(
            (
                f"trace_repair produced zero training examples (rejected_unverified={rej_unv}"
                f", rejected_noop={rej_noop}, skipped_unlocalizable={skip_unloc})."
            ),
            code="refused",
            facts={
                "rejected_unverified": rej_unv,
                "rejected_noop": rej_noop,
                "skipped_unlocalizable": skip_unloc,
            },
        )
    dest = Path(out_path)
    return TraceRepairSummary(
        out_path=dest,
        repaired_count=len(repaired),
        passing_count=len(passing_recs),
        total_exported=len(all_records),
        rejected_unverified_count=rej_unv,
        rejected_noop_count=rej_noop,
        skipped_unlocalizable_count=skip_unloc,
        effective_acl_scope=shared_acl,
        verification_mode=cfg.verification_mode,
        sha256=_write_hashed_jsonl(dest, [r.to_jsonl_row() for r in all_records]),
        records=all_records,
    )
