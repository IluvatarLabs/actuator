"""Rewrite the one turn that made a run fail, as SFT rows (Salesforce ``arXiv:2609.09134``).

Each row's ``prompt`` is the untouched conversation up to that turn and its ``completion`` is the
rewritten turn alone, so completion-only loss trains on nothing else.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import NonNegativeInt
from pydantic.dataclasses import dataclass as checked

from actuator.errors import ActuatorRefusal
from actuator.harness import _refine_runtime as runtime, _traces_records, traces as trace_files
from actuator.harness._traces_records import CapturedTrace
from actuator.harness.contracts import Count, JsonRecord, rounded, unsaved
from actuator.proxy.dialects import as_map, json_object
from actuator.proxy.redact import RedactionStats, redact_object
from actuator.recipes.schema.fields import option
from actuator.text.thinking import strip_thinking

MAX_REPAIRED_CAP = 400
MAX_PASSING_CAP = 50
DEFAULT_CONTINUATIONS = 3
DEFAULT_MIN_PASSES = 1
_MOST_CONTEXT = 800

Messages = list[dict[str, Any]]
ContinuationVerifier = Callable[[CapturedTrace, int, dict[str, Any], int], Sequence[bool]]
RewriterFn = Callable[[CapturedTrace, int, Messages, str], Mapping[str, Any] | str | None]
LocatorFn = Callable[[CapturedTrace, Messages], int | None]


@checked(frozen=True)
class TraceRepairConfig:
    max_repaired: Annotated[NonNegativeInt, option("Repaired turns at most.")] = MAX_REPAIRED_CAP
    max_passing: Annotated[NonNegativeInt, option("Turns of runs that passed, at most.")] = (
        MAX_PASSING_CAP
    )
    n_continuations: Annotated[Count, option("Times a repair is played on.")] = (
        DEFAULT_CONTINUATIONS
    )
    min_passes: Annotated[Count, option("Of those, how many must pass.")] = DEFAULT_MIN_PASSES
    verification_mode: Annotated[
        Literal["verified", "unverified_offline"], option("Whether repairs are played on.")
    ] = "verified"
    require_weight_eligible: Annotated[bool, option("Use only runs that may be trained on.")] = True
    allow_public_without_flag: Annotated[bool, option("Use public runs that do not say so.")] = True
    passing_turn_strategy: Annotated[
        Literal["last", "random"], option("Which turn of a passed run is kept.")
    ] = "last"
    seed: Annotated[int, option("Seed of that choice.")] = 42
    reflection_lm: runtime.ReflectionLMConfig | None = None
    max_reflection_calls: Annotated[int | None, option("Times it may ask the stronger model.")] = (
        None
    )
    max_wall_seconds: Annotated[float | None, option("Seconds it may take.")] = None

    def __post_init__(self) -> None:
        for name, cap, unit in (
            ("max_repaired", MAX_REPAIRED_CAP, "repaired turns"),
            ("max_passing", MAX_PASSING_CAP, "passing student examples"),
        ):
            value = getattr(self, name)
            if value > cap:
                raise ActuatorRefusal(
                    f"{name}={value} exceeds the arXiv:2609.09134 cap of {cap} {unit}."
                )
        if self.min_passes > self.n_continuations:
            raise ValueError("min_passes must be in [1, n_continuations]")


@dataclass(frozen=True)
class RepairedTurnRecord(JsonRecord):
    prompt: tuple[dict[str, Any], ...]
    completion: tuple[dict[str, Any], ...]
    train_turn_index: int
    assistant_turn_index: int
    repair_verified: bool
    continuation_pass_rate: float | None = rounded(4)
    source_trace_id: str
    acl_scope: str
    weight_eligible: bool
    example_kind: Literal["repaired", "passing"] = "repaired"


@dataclass(frozen=True)
class TraceRepairSummary(JsonRecord):
    out_path: Path
    repaired_count: int
    passing_count: int
    total_exported: int
    rejected_unverified_count: int
    rejected_noop_count: int
    skipped_unlocalizable_count: int
    effective_acl_scope: str
    verification_mode: Literal["verified", "unverified_offline"]
    sha256: str
    records: tuple[RepairedTurnRecord, ...] = unsaved(default=())
    skipped_unknown_outcome_count: int = 0


def _assistant_turns(messages: Messages, last: int) -> list[int]:
    return [n for n in range(1, last + 1) if messages[n]["role"] == "assistant"]


def _find_flaw(
    trace: CapturedTrace, messages: Messages, locate: LocatorFn | None
) -> tuple[int, str] | None:
    failing = [n for n, t in enumerate(trace.turns) if _traces_records.is_tool_error_turn(t)]
    if locate is not None:
        found = locate(trace, messages)
        failing = [int(found)] if found is not None and 0 <= int(found) < len(messages) else []
    spots = []
    for n in failing:
        ts = _assistant_turns(messages, n)
        if ts:
            spots.append((ts[-1], n))
    if spots:
        turn, trigger = spots[0]
        why = (
            f"assistant turn {turn} emitted failing tool call"
            if trigger == turn
            else f"backtracked from failing tool turn {trigger} to preceding assistant turn {turn}"
        )
    else:
        turns = _assistant_turns(messages, len(messages) - 1) if locate is None else []
        if not turns:
            return None
        turn = trigger = turns[-1]
        why = f"no explicit tool error found; selected final assistant turn {turn}"
    if locate is not None:
        why = f"localized via locator_fn (trigger={trigger}, resolved_assistant={turn})"
    label = f"trigger_turn_{trigger}"
    if trigger == turn:
        label = "next_tool_turn"
        trigger += 1
        if trigger >= len(messages) or messages[trigger]["role"] != "tool":
            return turn, why
    said = messages[trigger]["content"].strip()[:_MOST_CONTEXT]
    return turn, f"{why}\n{label}: {said}" if said else why


def _rewrite_prompt(messages: Messages, turn: int, why: str) -> Messages:
    prefix = json.dumps(messages[:turn], ensure_ascii=False, indent=2)
    flawed = json.dumps(messages[turn], ensure_ascii=False, indent=2)
    system = (
        "You repair ONE failing assistant turn in an agent trajectory. Keep every earlier student "
        "prefix turn unchanged. Rewrite ONLY the single target assistant turn so the agent takes "
        "the right next action. Preserve existing entity names, symbol names, file paths, and tool "
        "names exactly as given in the conversation. Return ONLY a flat JSON object with keys "
        '{"content": "<assistant text>", "tool_calls": [<optional OpenAI tool_call dicts>]} '
        "without wrapping it in outer keys."
    )
    user = (
        "Rewrite ONLY the single flawed assistant turn below so the trajectory recovers.\n\n"
        f"### Student Prefix (context only, keep unchanged)\n{prefix}\n\n"
        f"### Flawed Assistant Turn (replace this turn only)\n{flawed}\n\n"
        f"### Observed Failure\n{why}\n\n"
        '### Required Output\nReturn ONLY a flat JSON object: {"content": "...", '
        '"tool_calls": [...]}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _read_rewrite(reply: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
    if isinstance(reply, str):
        text = strip_thinking(reply).strip()
        tail = text[text.find("{") :]
        whole = tail[: tail.rfind("}") + 1]
        attempts = (whole, whole.replace("]}", "}]}", 1), tail.rstrip("`\n ") + "}")
        found = next(filter(None, map(json_object, attempts)), None)
        meant_json = text.startswith(("{", "```json")) or any(
            k in text for k in ('"tool_calls"', '"content"')
        )
        reply = found if found or meant_json else {"content": text}
    turn: Mapping[str, Any] | None = as_map(redact_object(as_map(reply), RedactionStats()))
    while turn is not None and not turn.keys() & {"content", "tool_calls"}:
        turn = next((v for v in turn.values() if isinstance(v, Mapping)), None)
    if turn is None or str(turn.get("role") or "assistant").strip().lower() != "assistant":
        return None
    calls = tuple(_traces_records.read_calls(turn.get("tool_calls")))
    said = str(turn.get("content") or "")
    if not said.strip() and not calls:
        return None
    return _traces_records.TraceTurn("assistant", said, calls).to_chat_message()


def _row(
    trace: CapturedTrace, messages: Messages, turn: int, scope: str, **result: Any
) -> RepairedTurnRecord:
    return RepairedTurnRecord(
        **{"completion": (messages[turn],), **result},
        prompt=tuple(messages[:turn]),
        train_turn_index=turn,
        assistant_turn_index=sum(m["role"] == "assistant" for m in messages[:turn]),
        source_trace_id=trace.trace_id,
        acl_scope=scope,
        weight_eligible=trace.weight_eligible,
    )


def _passing_rows(
    traces: Sequence[CapturedTrace], cfg: TraceRepairConfig, scope: str
) -> list[RepairedTurnRecord]:
    rng = random.Random(cfg.seed)
    pool = [trace for trace in traces if trace.passed]
    if len(pool) > cfg.max_passing:
        rng.shuffle(pool)
    rows: list[RepairedTurnRecord] = []
    for trace in pool:
        if len(rows) >= cfg.max_passing:
            break
        messages = trace.to_messages()
        turns = _assistant_turns(messages, len(messages) - 1)
        if turns:
            turn = turns[-1] if cfg.passing_turn_strategy == "last" else rng.choice(turns)
            kept = {"repair_verified": True, "continuation_pass_rate": 1.0}
            rows.append(_row(trace, messages, turn, scope, example_kind="passing", **kept))
    return rows


def build_trace_repair_dataset(
    traces: Sequence[CapturedTrace],
    out_path: Path | str,
    *,
    config: TraceRepairConfig | None = None,
    continuation_verifier: ContinuationVerifier | None = None,
    rewriter_fn: RewriterFn | None = None,
    reflection_lm_fn: runtime.ReflectionLM | None = None,
    locator_fn: LocatorFn | None = None,
) -> TraceRepairSummary:
    """Rewrite each failed trace's faulty turn, check it, and write ``prompt``/``completion`` rows."""
    cfg = config or TraceRepairConfig()
    verified = cfg.verification_mode == "verified"
    if verified and continuation_verifier is None:
        raise ActuatorRefusal(
            "trace_repair requires a continuation_verifier in default verification_mode="
            "'verified'. Supply continuation_verifier or pass "
            "TraceRepairConfig(verification_mode='unverified_offline')."
        )
    if not traces:
        raise ActuatorRefusal("No traces were provided for trace_repair.")
    traces = [trace_files.sanitize_trace(trace)[0] for trace in traces]
    need_flag = cfg.require_weight_eligible
    scope = trace_files.shared_trace_scope(
        traces, "trace_repair", need_flag, cfg.allow_public_without_flag
    )
    ledger = runtime.BudgetLedger(
        max_reflection_calls=cfg.max_reflection_calls, max_wall_seconds=cfg.max_wall_seconds
    )
    unknown_outcome = sum(trace.passed is None for trace in traces)
    failed = [trace for trace in traces if trace.passed is False] if cfg.max_repaired else []
    if failed and rewriter_fn is None:
        ask = runtime.reflection_model(
            "Repairing failed traces", cfg.reflection_lm, reflection_lm_fn, ledger
        )

    def rewrite(trace: CapturedTrace, messages: Messages, turn: int, why: str) -> Any:
        if rewriter_fn is None:
            return ask(_rewrite_prompt(messages, turn, why))
        ledger.consume_reflection()
        return rewriter_fn(trace, turn, messages, why)

    rows: list[RepairedTurnRecord] = []
    dropped: Counter[str] = Counter()
    for trace in failed:
        if len(rows) >= cfg.max_repaired or not ledger.can_spend():
            break
        messages = trace.to_messages()
        flaw = _find_flaw(trace, messages, locator_fn)
        if flaw is None:
            dropped["skipped_unlocalizable"] += 1
            continue
        turn, why = flaw
        try:
            fixed = _read_rewrite(rewrite(trace, messages, turn, why))
        except runtime.BudgetExhaustedError:
            break
        if fixed is None or fixed == messages[turn]:
            dropped["rejected_noop"] += 1
            continue
        rate = None
        if verified:
            ran = continuation_verifier(trace, turn, dict(fixed), cfg.n_continuations)
            passed = sum(map(bool, ran))
            if passed < cfg.min_passes:
                dropped["rejected_unverified"] += 1
                continue
            rate = passed / len(ran)
        checked = {"repair_verified": verified, "continuation_pass_rate": rate}
        rows.append(_row(trace, messages, turn, scope, completion=(fixed,), **checked))
    repaired = len(rows)
    rows += _passing_rows(traces, cfg, scope)
    names = ("rejected_unverified", "rejected_noop", "skipped_unlocalizable")
    counts = {name: dropped[name] for name in names}
    if not rows:
        details = {**counts, "skipped_unknown_outcome": unknown_outcome}
        why = ", ".join(f"{name}={count}" for name, count in details.items())
        advice = ""
        if unknown_outcome:
            advice = (
                f" Found {unknown_outcome} of {len(traces)} captured trace(s) with unknown "
                "outcome (neither passed nor failed); label or grade them with passed/reward "
                "before running trace_repair."
            )
        raise ActuatorRefusal(
            f"trace_repair produced zero training examples ({why}).{advice}",
            facts={"total_traces": len(traces), **details},
        )
    return TraceRepairSummary(
        out_path=Path(out_path),
        repaired_count=repaired,
        passing_count=len(rows) - repaired,
        total_exported=len(rows),
        **{f"{name}_count": count for name, count in counts.items()},
        effective_acl_scope=scope,
        verification_mode=cfg.verification_mode,
        sha256=trace_files.write_hashed_jsonl(Path(out_path), [row.to_dict() for row in rows]),
        records=tuple(rows),
        skipped_unknown_outcome_count=unknown_outcome,
    )
