"""Localized single-turn trace repair (Salesforce ``arXiv:2609.09134``).

Pure Python standard library plus Actuator's reflection LM helper, redactor,
and ACL contract (zero heavy ML imports).

Key ML-rigor invariants:
- **Exact completion-only loss on the rewritten turn ONLY:** every emitted row
  (both repaired turns and optional passing student examples) uses TRL/MLX's
  native conversational ``prompt`` + ``completion`` shape (NEVER ``messages``),
  so ``SFTTrainer`` (``completion_only_loss=True``) and ``mlx_lm``
  (``mask_prompt=True``) apply exact ``0.0`` loss to every student prefix turn
  (including earlier student assistant turns ``0..t*-1``) and ``1.0`` loss
  strictly to the expert-rewritten turn ``t*``.
- **Strict turn-index coordinate discipline:** ``train_turn_index`` (index in
  full ``messages``) is tracked separately from ``assistant_turn_index``
  (0-based index among assistant turns). When a ``role="tool"`` turn carries an
  error or non-zero exit code, localization backtracks to the immediately
  preceding ``role="assistant"`` turn that issued the failing action.
- **Continuation verification:** default ``verification_mode="verified"``
  requires a ``continuation_verifier`` and accepts only repairs passing at
  least ``min_passes`` out of ``n_continuations`` (default ``1`` of ``3``).
  Explicit ``verification_mode="unverified_offline"`` stamps
  ``repair_verified=False`` honestly.
- **Strict data caps & ACL boundary:** enforces ``max_repaired <= 400`` and
  ``max_passing <= 50``, requires ``weight_eligible=True`` for non-public
  traces by default, refuses cross-tenant mixes via
  :func:`intersect_acl_scopes`, and validates reflection credentials pre-spend.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.harness.refine import (
    BudgetExhaustedError,
    BudgetLedger,
    ReflectionLMConfig,
    make_openai_reflection_lm,
    validate_reflection_credentials,
)
from actuator.harness.traces import (
    CapturedTrace,
    _atomic_write_jsonl,
    is_tool_error_turn,
    sanitize_trace,
)
from actuator.proxy.redact import RedactionStats, redact_object
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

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

ContinuationVerifier = Callable[
    [CapturedTrace, int, dict[str, Any], int],
    Sequence[bool],
]
RewriterFn = Callable[
    [CapturedTrace, int, list[dict[str, Any]], str],
    Mapping[str, Any] | str | None,
]
LocatorFn = Callable[
    [CapturedTrace, list[dict[str, Any]]],
    int | None,
]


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
                f"max_repaired={self.max_repaired} exceeds the arXiv:2609.09134 cap of "
                f"{MAX_REPAIRED_CAP} repaired turns; keep max_repaired <= {MAX_REPAIRED_CAP} "
                "to prevent overfitting.",
                code="refused",
                facts={"max_repaired": self.max_repaired, "cap": MAX_REPAIRED_CAP},
            )
        if self.max_passing < 0:
            raise ValueError("max_passing must be non-negative")
        if self.max_passing > MAX_PASSING_CAP:
            raise ActuatorRefusal(
                f"max_passing={self.max_passing} exceeds the arXiv:2609.09134 cap of "
                f"{MAX_PASSING_CAP} passing student examples; keep max_passing <= {MAX_PASSING_CAP}.",
                code="refused",
                facts={"max_passing": self.max_passing, "cap": MAX_PASSING_CAP},
            )
        if self.n_continuations < 1:
            raise ValueError("n_continuations must be >= 1")
        if self.min_passes < 1 or self.min_passes > self.n_continuations:
            raise ValueError("min_passes must be between 1 and n_continuations")
        if self.verification_mode not in ("verified", "unverified_offline"):
            raise ValueError(
                f"verification_mode must be 'verified' or 'unverified_offline', got {self.verification_mode!r}"
            )
        if self.passing_turn_strategy not in ("last", "random"):
            raise ValueError(
                f"passing_turn_strategy must be 'last' or 'random', got {self.passing_turn_strategy!r}"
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
        """Emit TRL/MLX native conversational ``prompt`` + ``completion`` row (never ``messages``)."""
        return {
            "prompt": [dict(m) for m in self.prompt],
            "completion": [dict(m) for m in self.completion],
            "train_turn_index": self.train_turn_index,
            "assistant_turn_index": self.assistant_turn_index,
            "repair_verified": self.repair_verified,
            "continuation_pass_rate": (
                None
                if self.continuation_pass_rate is None
                else round(float(self.continuation_pass_rate), 4)
            ),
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


# ---------------------------------------------------------------------------
# Turn-Index Coordinate Discipline & Failure Localization
# ---------------------------------------------------------------------------


def resolve_assistant_turn_index(
    messages: Sequence[Mapping[str, Any]],
    raw_index: int,
) -> tuple[int, int]:
    """Resolve ``raw_index`` in full ``messages`` to ``(train_turn_index, assistant_turn_index)``.

    If ``messages[raw_index]`` is not an assistant turn (for instance, a
    ``role="tool"`` turn carrying an error or non-zero exit code), walks
    backwards to the immediately preceding ``role="assistant"`` turn with a
    non-empty prefix (``train_turn_index >= 1``). Raises ``ValueError`` when no
    valid assistant turn with a non-empty prefix precedes ``raw_index``.
    """
    if not messages:
        raise ValueError("messages must be non-empty")
    if raw_index < 0 or raw_index >= len(messages):
        raise ValueError(
            f"raw_index={raw_index} out of bounds for messages of length {len(messages)}"
        )

    idx = raw_index
    while idx >= 1 and str(messages[idx].get("role") or "") != "assistant":
        idx -= 1

    if idx < 1 or str(messages[idx].get("role") or "") != "assistant":
        raise ValueError(
            f"no preceding assistant turn with non-empty prefix found at or before index {raw_index}"
        )

    assert str(messages[idx].get("role") or "") == "assistant"
    assistant_turn_index = sum(
        1 for pos in range(idx) if str(messages[pos].get("role") or "") == "assistant"
    )
    return idx, assistant_turn_index


def localize_failure_turn(
    trace: CapturedTrace,
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    locator_fn: LocatorFn | None = None,
) -> LocalizedFailure | None:
    """Locate the single assistant turn ``t*`` responsible for a failed trajectory.

    Returns ``None`` when the trajectory has no assistant turn with a non-empty
    prompt prefix. When a ``role="tool"`` turn reports an error or non-zero exit
    code, backtracks to the immediately preceding ``role="assistant"`` turn.
    """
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
        assert msg_list[train_idx]["role"] == "assistant"
        return LocalizedFailure(
            train_turn_index=train_idx,
            assistant_turn_index=asst_idx,
            trigger_turn_index=int(raw_idx),
            reason=(
                f"localized via locator_fn (trigger={raw_idx}, resolved_assistant={train_idx})"
            ),
        )

    # Scan turns for the earliest tool failure and backtrack to the causing assistant turn.
    if len(trace.turns) == len(msg_list):
        for idx, turn in enumerate(trace.turns):
            if is_tool_error_turn(turn):
                try:
                    train_idx, asst_idx = resolve_assistant_turn_index(msg_list, idx)
                except ValueError:
                    continue
                assert msg_list[train_idx]["role"] == "assistant"
                reason = (
                    f"backtracked from failing tool turn {idx} to preceding assistant turn "
                    f"{train_idx}"
                    if turn.role == "tool"
                    else f"assistant turn {train_idx} emitted failing tool call"
                )
                return LocalizedFailure(
                    train_turn_index=train_idx,
                    assistant_turn_index=asst_idx,
                    trigger_turn_index=idx,
                    reason=reason,
                )

    # Fallback: final assistant turn with a non-empty prefix.
    for idx in range(len(msg_list) - 1, 0, -1):
        if str(msg_list[idx].get("role") or "") == "assistant":
            train_idx, asst_idx = resolve_assistant_turn_index(msg_list, idx)
            assert msg_list[train_idx]["role"] == "assistant"
            return LocalizedFailure(
                train_turn_index=train_idx,
                assistant_turn_index=asst_idx,
                trigger_turn_index=idx,
                reason=f"no explicit tool error found; selected final assistant turn {train_idx}",
            )
    return None


# ---------------------------------------------------------------------------
# Expert Single-Turn Rewrite Helpers
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any] | None:
    fenced = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    bare = re.search(r"\{.*\}", text, re.DOTALL)
    if bare:
        try:
            parsed = json.loads(bare.group(0))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return None


def _build_rewrite_prompt(
    *,
    prefix: Sequence[Mapping[str, Any]],
    flawed_turn: Mapping[str, Any],
    failure_context: str,
) -> list[dict[str, Any]]:
    system_prompt = (
        "You repair ONE failing assistant turn in an agent trajectory. "
        "Keep every earlier student prefix turn unchanged. Rewrite ONLY the single target "
        "assistant turn so the agent takes the right next action. Preserve existing entity "
        "names, symbol names, file paths, and tool names exactly as given in the conversation; "
        "never invent or rename entities. Return ONLY a flat JSON object with keys "
        '{"content": "<assistant text>", "tool_calls": [<optional OpenAI tool_call dicts>]} '
        "— do not wrap it inside outer keys like student_prefix or flawed_assistant_turn."
    )
    user_sections = [
        "Rewrite ONLY the single flawed assistant turn below so the trajectory recovers.",
        "",
        "### Student Prefix (context only, keep unchanged)",
        json.dumps(list(prefix), ensure_ascii=False, indent=2),
        "",
        "### Flawed Assistant Turn (replace this turn only)",
        json.dumps(dict(flawed_turn), ensure_ascii=False, indent=2),
        "",
        "### Observed Failure",
        str(failure_context),
        "",
        "### Required Output",
        'Return ONLY a flat JSON object: {"content": "...", "tool_calls": [...]}',
    ]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(user_sections)},
    ]


_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)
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


def _unwrap_turn_envelope(obj: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap nested turn dicts when a model mirrors prompt envelope keys."""
    cur: Mapping[str, Any] = obj
    for _ in range(3):
        if "content" in cur or "tool_calls" in cur:
            return cur
        unwrapped = None
        for key in _ENVELOPE_TURN_KEYS:
            candidate = cur.get(key)
            if isinstance(candidate, Mapping):
                unwrapped = candidate
                break
        if unwrapped is None:
            return cur
        cur = unwrapped
    return cur


def _looks_like_json_turn(text: str) -> bool:
    stripped = text.lstrip()
    if stripped.startswith(("{", "```json")):
        return True
    return '"tool_calls"' in text or '"content"' in text


def _try_recover_missing_brace_json(text: str) -> dict[str, Any] | None:
    """Narrow recovery when a small model drops a single closing brace before ``]}``."""
    candidate_texts: list[str] = []
    if "]}" in text:
        candidate_texts.append(text.replace("]}", "}]}", 1))
    if text.rstrip().endswith("]"):
        candidate_texts.append(text.rstrip() + "}")
    candidate_texts.append(text.rstrip() + "}")
    for cand in candidate_texts:
        parsed = _extract_json_object(cand)
        if parsed is not None:
            return parsed
    return None


def _normalize_rewritten_turn(raw: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
        parsed = _extract_json_object(cleaned)
        if parsed is None and _looks_like_json_turn(cleaned):
            parsed = _try_recover_missing_brace_json(cleaned)
            if parsed is None:
                return None
        if parsed is not None:
            raw = parsed
        else:
            if not cleaned:
                return None
            raw = {"role": "assistant", "content": cleaned}

    if not isinstance(raw, Mapping):
        return None

    stats = RedactionStats()
    clean_raw = redact_object(dict(raw), stats)
    if not isinstance(clean_raw, Mapping):
        return None
    clean_raw = _unwrap_turn_envelope(clean_raw)

    raw_role = clean_raw.get("role")
    if raw_role is not None and str(raw_role).strip().lower() != "assistant":
        return None

    content = str(clean_raw.get("content") or "")
    out: dict[str, Any] = {"role": "assistant", "content": content}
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
                    parsed_args = json.loads(args)
                    args = parsed_args if isinstance(parsed_args, dict) else {"raw": parsed_args}
                except ValueError:
                    args = {"raw": args}
            elif not isinstance(args, Mapping):
                args = {"raw": args}
            else:
                args = dict(args)
            norm_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        if norm_calls:
            out["tool_calls"] = norm_calls

    if not out["content"].strip() and not out.get("tool_calls"):
        return None
    return out


def _failure_context_summary(
    messages: Sequence[Mapping[str, Any]],
    localized: LocalizedFailure,
) -> str:
    parts = [localized.reason]
    trigger = localized.trigger_turn_index
    if trigger != localized.train_turn_index and 0 <= trigger < len(messages):
        snippet = str(messages[trigger].get("content") or "").strip()[:800]
        if snippet:
            parts.append(f"trigger_turn_{trigger}: {snippet}")
    elif localized.train_turn_index + 1 < len(messages):
        nxt = messages[localized.train_turn_index + 1]
        if nxt.get("role") == "tool":
            snippet = str(nxt.get("content") or "").strip()[:800]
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
    """Format a passing student trajectory in the exact ``prompt`` + ``completion`` shape."""
    messages = trace.to_messages()
    assistant_indices = [
        idx for idx in range(1, len(messages)) if str(messages[idx].get("role") or "") == "assistant"
    ]
    if not assistant_indices:
        return None
    chosen_idx = (
        assistant_indices[-1]
        if strategy == "last"
        else rng.choice(assistant_indices)
    )
    train_idx, asst_idx = resolve_assistant_turn_index(messages, chosen_idx)
    assert messages[train_idx]["role"] == "assistant"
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


def _is_failed_for_repair(trace: CapturedTrace) -> bool:
    if trace.passed is False:
        return True
    return trace.passed is None and trace.reward is not None and trace.reward <= 0.0


def _is_passing_for_repair(trace: CapturedTrace) -> bool:
    if trace.passed is True:
        return True
    return trace.passed is None and trace.reward is not None and trace.reward > 0.0


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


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
    """Build a localized single-turn ``trace_repair`` JSONL dataset in ``prompt`` + ``completion`` shape.

    Pre-spend checks run in strict order before any reflection LM or verifier call:
    1. Config caps (``max_repaired <= 400``, ``max_passing <= 50``).
    2. Verification mode (``"verified"`` refuses if ``continuation_verifier is None``).
    3. Weight-eligibility and ACL boundary (``require_weight_eligible=True`` and
       :func:`intersect_acl_scopes`).
    4. Reflection LM credentials (:func:`validate_reflection_credentials`) when
       using an OpenAI-compatible reflection model.
    """
    cfg = config or TraceRepairConfig()

    if not traces:
        raise ActuatorRefusal("No traces were provided for trace_repair.", code="refused")

    if cfg.verification_mode == "verified" and continuation_verifier is None:
        raise ActuatorRefusal(
            "trace_repair requires a continuation_verifier in default verification_mode='verified'. "
            "Supply continuation_verifier or explicitly pass "
            "TraceRepairConfig(verification_mode='unverified_offline') to emit honestly "
            "stamped repair_verified=False rows.",
            code="refused",
            facts={"verification_mode": cfg.verification_mode},
        )

    # 1. Pre-spend ACL and weight-eligibility validation across all supplied traces.
    sanitized_traces: list[CapturedTrace] = []
    for trace in traces:
        try:
            validate_acl_scope(trace.acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
        clean, _ = sanitize_trace(trace)
        sanitized_traces.append(clean)

    if cfg.require_weight_eligible:
        from actuator.recipes.stages import is_public_acl_scope

        ineligible = [
            t.trace_id
            for t in sanitized_traces
            if not t.weight_eligible
            and not (cfg.allow_public_without_flag and is_public_acl_scope(t.acl_scope))
        ]
        if ineligible:
            preview = ", ".join(ineligible[:5])
            raise ActuatorRefusal(
                f"Refusing trace_repair on {len(ineligible)} non-public trace(s) with "
                f"weight_eligible=False ({preview}). Only traces explicitly tagged "
                "weight_eligible=True (or public traces when allowed) may train weights.",
                code="refused",
                facts={"ineligible_count": len(ineligible), "ineligible_ids": ineligible[:10]},
            )

    shared_acl = intersect_acl_scopes([t.acl_scope for t in sanitized_traces])
    if shared_acl is None:
        distinct = sorted({t.acl_scope for t in sanitized_traces})
        raise ActuatorRefusal(
            f"Refusing to mix traces across incompatible ACL scopes ({', '.join(distinct)}) "
            "in trace_repair. Keep tenant or group scopes separated.",
            code="refused",
            facts={"acl_scopes": distinct},
        )

    failed_traces = [t for t in sanitized_traces if _is_failed_for_repair(t)]
    passing_traces = [t for t in sanitized_traces if _is_passing_for_repair(t)]

    # 2. Pre-spend reflection credential check before making any LM call.
    ledger = BudgetLedger(
        max_reflection_calls=cfg.max_reflection_calls,
        max_wall_seconds=cfg.max_wall_seconds,
    )
    if cfg.reflection_lm is not None and rewriter_fn is None and reflection_lm_fn is None:
        validate_reflection_credentials(cfg.reflection_lm)
    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None
    if failed_traces and cfg.max_repaired > 0 and rewriter_fn is None:
        if reflection_lm_fn is not None:
            def _wrapped_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
                ledger.consume_reflection(1)
                return str(reflection_lm_fn(prompt))

            lm_callable = _wrapped_lm
        elif cfg.reflection_lm is not None:
            lm_callable = make_openai_reflection_lm(cfg.reflection_lm, ledger=ledger)
        else:
            raise ActuatorRefusal(
                "trace_repair requires either rewriter_fn, reflection_lm_fn, or "
                "TraceRepairConfig.reflection_lm when failed traces are present.",
                code="refused",
            )

    repaired_records: list[RepairedTurnRecord] = []
    rejected_unverified = 0
    rejected_noop = 0
    skipped_unlocalizable = 0

    for trace in failed_traces:
        if len(repaired_records) >= cfg.max_repaired:
            break
        if ledger.exhausted():
            break

        messages = trace.to_messages()
        localized = localize_failure_turn(trace, messages=messages, locator_fn=locator_fn)
        if localized is None:
            skipped_unlocalizable += 1
            continue

        t_idx = localized.train_turn_index
        assert 1 <= t_idx < len(messages)
        assert messages[t_idx]["role"] == "assistant"

        prefix = messages[:t_idx]
        flawed_turn = messages[t_idx]
        failure_ctx = _failure_context_summary(messages, localized)

        try:
            if rewriter_fn is not None:
                ledger.consume_reflection(1)
                raw_rewrite = rewriter_fn(trace, t_idx, messages, failure_ctx)
            else:
                assert lm_callable is not None
                prompt_msgs = _build_rewrite_prompt(
                    prefix=prefix,
                    flawed_turn=flawed_turn,
                    failure_context=failure_ctx,
                )
                raw_rewrite = lm_callable(prompt_msgs)
        except BudgetExhaustedError:
            break

        rewritten = _normalize_rewritten_turn(raw_rewrite)
        if rewritten is None or rewritten == flawed_turn:
            rejected_noop += 1
            continue

        assert rewritten["role"] == "assistant"

        if cfg.verification_mode == "verified":
            assert continuation_verifier is not None
            raw_outcomes = list(
                continuation_verifier(trace, t_idx, dict(rewritten), cfg.n_continuations)
            )
            if not raw_outcomes:
                rejected_unverified += 1
                continue
            passes = sum(1 for ok in raw_outcomes if bool(ok))
            if passes < cfg.min_passes:
                rejected_unverified += 1
                continue
            repair_verified = True
            pass_rate: float | None = passes / len(raw_outcomes)
        else:
            repair_verified = False
            pass_rate = None

        repaired_records.append(
            RepairedTurnRecord(
                prompt=tuple(prefix),
                completion=(rewritten,),
                train_turn_index=t_idx,
                assistant_turn_index=localized.assistant_turn_index,
                repair_verified=repair_verified,
                continuation_pass_rate=pass_rate,
                source_trace_id=trace.trace_id,
                acl_scope=shared_acl,
                weight_eligible=trace.weight_eligible,
                example_kind="repaired",
            )
        )

    # 3. Format up to max_passing passing student traces in the exact same prompt+completion shape.
    rng = random.Random(cfg.seed)
    passing_pool = list(passing_traces)
    if len(passing_pool) > cfg.max_passing:
        rng.shuffle(passing_pool)
    passing_records: list[RepairedTurnRecord] = []
    for trace in passing_pool:
        if len(passing_records) >= cfg.max_passing:
            break
        rec = _format_passing_trace_record(
            trace,
            effective_acl_scope=shared_acl,
            strategy=cfg.passing_turn_strategy,
            rng=rng,
        )
        if rec is not None:
            passing_records.append(rec)

    all_records = tuple(repaired_records + passing_records)
    if not all_records:
        raise ActuatorRefusal(
            "trace_repair produced zero training examples "
            f"(rejected_unverified={rejected_unverified}, rejected_noop={rejected_noop}, "
            f"skipped_unlocalizable={skipped_unlocalizable}).",
            code="refused",
            facts={
                "rejected_unverified": rejected_unverified,
                "rejected_noop": rejected_noop,
                "skipped_unlocalizable": skipped_unlocalizable,
            },
        )

    rows = [rec.to_jsonl_row() for rec in all_records]
    for row in rows:
        assert "messages" not in row
        assert "prompt" in row and "completion" in row
        assert len(row["completion"]) == 1 and row["completion"][0]["role"] == "assistant"

    dest = Path(out_path)
    digest = _atomic_write_jsonl(dest, rows)
    return TraceRepairSummary(
        out_path=dest,
        repaired_count=len(repaired_records),
        passing_count=len(passing_records),
        total_exported=len(all_records),
        rejected_unverified_count=rejected_unverified,
        rejected_noop_count=rejected_noop,
        skipped_unlocalizable_count=skipped_unlocalizable,
        effective_acl_scope=shared_acl,
        verification_mode=cfg.verification_mode,
        sha256=digest,
        records=all_records,
    )
