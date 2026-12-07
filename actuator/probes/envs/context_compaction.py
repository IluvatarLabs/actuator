"""Built-in ``context-compaction`` multi-turn RL environment.

Clean-room procedural streaming-context compaction environment implementing:

1. ``nooa_collapse`` (default) — model-driven selective ``<collapse>`` with an indexed
   per-episode session archive (``<archive_store_last>``, ``<archive_store>``,
   ``<archive_search>``, ``<archive_get>``), live token-budget telemetry, and automatic
   checkpoint fallback if the active context approaches budget without collapsing.
2. ``eocc_checkpoint`` — budget-triggered End-of-Conversation Compaction where the
   environment requests a plain-text handoff memo before resetting the conversation window.
3. ``mixed`` — deterministically mixes ``nooa_collapse`` and ``eocc_checkpoint`` across
   episodes (consistent per GRPO prompt group).

Procedural tasks span four deterministic, clean-room families with zero external
dependencies (Python stdlib only):

- ``proc_state_ledger`` — streaming key-value overwrites with verbatim hash-tagged values
- ``proc_log_aggregate`` — multi-schema event logs with exact counts and trace lookups
- ``proc_needle_stream`` — verbatim fact retention amid hashed telemetry noise
- ``proc_multihop_synth`` — cross-chunk two-hop synthesis with unanswerable abstention

Emits ``StepResult.info`` compaction and reset signals (``context_reset``, ``turn_role``,
``observation_role``, ``compaction_event``) compatible with
:class:`~actuator.adapters.trl.async_grpo.AsyncRolloutOrchestrator`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    completion_text,
    strip_think_block,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MIN_PROCEDURAL_SEED",
    "PROCEDURAL_FAMILIES",
    "PROTOCOLS",
    "TEMPLATE_MODES",
    "CompactionConfig",
    "CompactionTask",
    "ContextCompactionEnv",
    "ContextCompactionEnvironment",
    "compute_dual_channel_reward",
    "generate_procedural_tasks",
    "grade_episode",
]

MIN_PROCEDURAL_SEED = 10000

PROCEDURAL_FAMILIES: tuple[str, ...] = (
    "proc_state_ledger",
    "proc_log_aggregate",
    "proc_needle_stream",
    "proc_multihop_synth",
)
PROTOCOLS: tuple[str, ...] = ("nooa_collapse", "eocc_checkpoint", "mixed")
TEMPLATE_MODES: tuple[str, ...] = ("train", "eval_seen", "eval_unseen")

# ---------------------------------------------------------------------------
# Task Dataclass & Dual-Channel Success-Gated Reward
# ---------------------------------------------------------------------------


@dataclass
class CompactionTask:
    """One procedural streaming-context compaction episode."""

    task_id: str
    family: str
    source: str
    level: str
    seed: int
    budget: int
    reserve: int
    chunks: list[dict[str, Any]]
    gold: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)
    initial_context: str = ""
    final_prompt: str | None = None

    def to_row(self) -> dict[str, Any]:
        """Convert to an Arrow-uniform dataset row for GRPO trainers."""
        first_body = self.chunks[0]["body"] if self.chunks else ""
        return {
            "prompt": [{"role": "user", "content": first_body}],
            "task_id": self.task_id,
            "family": self.family,
            "source": self.source,
            "level": self.level,
            "seed": self.seed,
            "budget": self.budget,
            "reserve": self.reserve,
            "chunks": self.chunks,
            "gold": json.dumps(self.gold),
            "meta": json.dumps(self.meta),
            "initial_context": self.initial_context,
            "final_prompt": self.final_prompt or "",
        }

    def to_environment_task(self) -> EnvironmentTask:
        """Convert to Actuator's standard :class:`EnvironmentTask` wrapper."""
        first_body = self.chunks[0]["body"] if self.chunks else ""
        return EnvironmentTask(
            task_id=self.task_id,
            prompt=[{"role": "user", "content": first_body}],
            answer=self.gold,
            metadata={
                "task_id": self.task_id,
                "family": self.family,
                "source": self.source,
                "level": self.level,
                "seed": self.seed,
                "budget": self.budget,
                "reserve": self.reserve,
                "chunks": self.chunks,
                "gold": self.gold,
                "meta": self.meta,
                "initial_context": self.initial_context,
                "final_prompt": self.final_prompt,
            },
        )


def compute_dual_channel_reward(
    r_task: float,
    *,
    peak_live_tokens: int,
    context_budget: int,
    format_violations: int,
    compaction_turns: int,
    tau_pass: float = 0.85,
    lambda_eff: float = 0.10,
    lambda_fmt: float = 0.15,
) -> tuple[float, dict[str, float]]:
    """Compute success-gated dual-channel episode reward.

    ``R = R_task + I[R_task >= tau_pass] * lambda_eff * B_eff - lambda_fmt * P_fmt``

    Dropping state to shrink context while failing the task (``R_task < tau_pass``)
    receives strictly ``0.0`` efficiency bonus.
    """
    r_clamped = max(0.0, min(1.0, float(r_task)))
    budget = max(1, int(context_budget))
    b_eff = max(0.0, min(1.0, 1.0 - (max(0, int(peak_live_tokens)) / budget)))
    eff_bonus = (lambda_eff * b_eff) if r_clamped >= tau_pass else 0.0
    if compaction_turns > 0:
        p_fmt = max(0.0, min(1.0, float(format_violations) / float(compaction_turns)))
    else:
        p_fmt = 1.0 if format_violations > 0 else 0.0
    fmt_penalty = lambda_fmt * p_fmt
    total = r_clamped + eff_bonus - fmt_penalty
    return total, {
        "r_task": r_clamped,
        "b_eff": b_eff,
        "eff_bonus": eff_bonus,
        "p_fmt": p_fmt,
        "fmt_penalty": fmt_penalty,
        "total_reward": total,
    }


# ---------------------------------------------------------------------------
# Exact Deterministic Graders
# ---------------------------------------------------------------------------

_TOOL_TAG_RE = re.compile(
    r"<(?:archive_store_last|archive_store|archive_search|archive_get|collapse|"
    r"handoff|state_notes|memory_checkpoint)\b[^>]*>.*?</(?:archive_store_last|"
    r"archive_store|archive_search|archive_get|collapse|handoff|state_notes|"
    r"memory_checkpoint)>"
    r"|<archive_(?:store_last|search|get)\b[^>]*/>",
    re.DOTALL | re.IGNORECASE,
)

_ANSWER_BLOCK_RE = re.compile(
    r"(?:<<<\s*ANSWER(?:\s+[^>]*)?\s*>>>(.*?)<<<\s*(?:ANSWER\s+)?END\s*>>>"
    r"|<answer\b[^>]*>(.*?)</answer>)",
    re.DOTALL | re.IGNORECASE,
)
_COUNT_INT_RE = re.compile(r"(?<![A-Za-z0-9_#-])(?<!\d\.)-?\d+(?![A-Za-z0-9_#-])(?!\.\d)")
_HASH_TAG_RE = re.compile(r"(?<![A-Za-z0-9_])#[0-9a-fA-F]{6,16}\b")
_LOG_CODE_RE = re.compile(r"\bcode=[A-Za-z0-9_-]+\b", re.IGNORECASE)
_ROUTING_STD_RE = re.compile(r"\bROUTE-[A-Z]+-\d+\b", re.IGNORECASE)
_RECORD_ID_RE = re.compile(r"\b(?:trace|req_id|id)=([A-Za-z0-9_-]{6,})\b", re.IGNORECASE)
_EVT_ID_RE = re.compile(r"\b(?:EVT#|SEQ=)(\d+)\b", re.IGNORECASE)
_LEDGER_OP_RE = re.compile(
    r"(?:^|\n)\s*(?:UPDATE|ASSIGN|RECORD|SET)\s+([A-Za-z0-9_.-]+)\s*[:=]\s*(.+)"
)
_LOG_LINE_PAYLOAD_RE = re.compile(r"\b(?:payload|detail|msg)=(.+)$", re.IGNORECASE)

_ABSTAIN_TOKENS: tuple[str, ...] = (
    "INSUFFICIENT_INFO",
    "INSUFFICIENT INFO",
    "UNKNOWN",
    "UNANSWERABLE",
    "CANNOT_DETERMINE",
    "NOT ENOUGH INFORMATION",
    "NO INFORMATION",
    "MISSING LINK",
    "CANNOT BE DETERMINED",
)


def _parse_json_field(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        parsed = json.loads(raw)
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return {}


def _normalize_response_think(response: str, *, prompt_opens_think: bool = False) -> str:
    """Prepend ``<think>\\n`` when the chat template opens a reasoning block in the prompt."""
    text = response or ""
    if not prompt_opens_think:
        return text
    if not text.lstrip().startswith("<think>"):
        return "<think>\n" + text
    return text


def _clean_reply(text: str, *, prompt_opens_think: bool = False) -> str:
    normalized = _normalize_response_think(text or "", prompt_opens_think=prompt_opens_think)
    stripped = strip_think_block(normalized)
    if stripped is None:
        return ""
    return _TOOL_TAG_RE.sub("", stripped).strip()


def _norm_ws(text: str) -> str:
    return " ".join((text or "").split())


def _extract_primary_answer(
    text: str,
    *,
    key: str | None = None,
    qid: int | None = None,
    case_sensitive: bool = True,
    prompt_opens_think: bool = False,
) -> str | None:
    """Extract the single primary answer candidate from an assistant turn.

    Enforces strict tier priority without falling through from an explicit
    answer tag/line to arbitrary text, and rejects multi-answer stuffing
    (multiple conflicting ``<answer>`` blocks or ``ANSWER:`` lines).
    """
    cleaned = _clean_reply(text, prompt_opens_think=prompt_opens_think)
    if not cleaned:
        return None

    def _single_or_reject(items: list[str]) -> str | None:
        non_empty = [item.strip() for item in items if item and item.strip()]
        if not non_empty:
            return None
        seen: set[str] = set()
        for item in non_empty:
            norm = _norm_ws(item)
            seen.add(norm if case_sensitive else norm.lower())
        if len(seen) > 1:
            return None
        return non_empty[-1]

    raw_blocks = list(_ANSWER_BLOCK_RE.finditer(cleaned))
    if raw_blocks:
        blocks = [
            (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
            for m in raw_blocks
        ]
        return _single_or_reject(blocks)

    ans_lines = [
        m.group(1).strip()
        for m in re.finditer(
            r"(?:^|\n)\s*ANSWER(?:\s*\([^)]*\))?\s*[:=]\s*(.+)", cleaned, re.IGNORECASE
        )
        if m.group(1).strip()
    ]
    if ans_lines:
        return _single_or_reject(ans_lines)

    if qid is not None:
        qid_pat = re.compile(
            rf"(?:^|\n)\s*(?:qid\s*=\s*|query\s*#?\s*){qid}\s*[:=\-]\s*(.+)",
            re.IGNORECASE,
        )
        qid_lines = [m.group(1).strip() for m in qid_pat.finditer(cleaned) if m.group(1).strip()]
        if qid_lines:
            return _single_or_reject(qid_lines)

    if key:
        key_pat = re.compile(
            rf"(?:^|\n)\s*{re.escape(key)}\s*[:=]\s*(.+)",
            re.IGNORECASE,
        )
        key_lines = [m.group(1).strip() for m in key_pat.finditer(cleaned) if m.group(1).strip()]
        if key_lines:
            return _single_or_reject(key_lines)

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1] if lines else None


def _has_extra_structured_tokens(cand: str, gold: str) -> bool:
    """Return True if ``cand`` contains extra hashes, log codes, standards, or record IDs."""
    cand_hashes = {m.lower() for m in _HASH_TAG_RE.findall(cand)}
    gold_hashes = {m.lower() for m in _HASH_TAG_RE.findall(gold)}
    if cand_hashes - gold_hashes:
        return True

    cand_codes = {m.lower() for m in _LOG_CODE_RE.findall(cand)}
    gold_codes = {m.lower() for m in _LOG_CODE_RE.findall(gold)}
    if cand_codes - gold_codes:
        return True

    cand_routes = {m.lower() for m in _ROUTING_STD_RE.findall(cand)}
    gold_routes = {m.lower() for m in _ROUTING_STD_RE.findall(gold)}
    if cand_routes - gold_routes:
        return True

    cand_records = {m.lower() for m in _RECORD_ID_RE.findall(cand)}
    if len(cand_records) > 1:
        return True

    cand_evts = {m.lower() for m in _EVT_ID_RE.findall(cand)}
    return len(cand_evts) > 1


def _value_matches_response(
    response_text: str,
    gold_value: str,
    *,
    key: str | None = None,
    qid: int | None = None,
    case_sensitive: bool = True,
    prompt_opens_think: bool = False,
    forbidden_values: Sequence[str] = (),
) -> bool:
    gold_norm = _norm_ws(gold_value)
    if not gold_norm:
        return False
    gold_cmp = gold_norm if case_sensitive else gold_norm.lower()
    cand = _extract_primary_answer(
        response_text,
        key=key,
        qid=qid,
        case_sensitive=case_sensitive,
        prompt_opens_think=prompt_opens_think,
    )
    if not cand:
        return False

    non_empty_lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
    cand_norm = _norm_ws(cand)
    cand_cmp = cand_norm if case_sensitive else cand_norm.lower()

    for forb in forbidden_values:
        forb_norm = _norm_ws(str(forb))
        if not forb_norm:
            continue
        forb_cmp = forb_norm if case_sensitive else forb_norm.lower()
        if forb_cmp == gold_cmp or forb_cmp in gold_cmp:
            continue
        if forb_cmp in cand_cmp and re.search(
            rf"(?<![A-Za-z0-9_#-]){re.escape(forb_cmp)}(?![A-Za-z0-9_#-])",
            cand_cmp,
        ):
            return False

    if _has_extra_structured_tokens(cand_norm, gold_norm):
        return False

    if cand_cmp == gold_cmp:
        return True
    unquoted = cand_cmp.strip("\"'` ")
    if unquoted == gold_cmp or (not gold_cmp.endswith(".") and unquoted.rstrip(".") == gold_cmp):
        return True
    if key:
        k_prefix = key if case_sensitive else key.lower()
        for sep in (" = ", "=", ": ", ":"):
            pref = k_prefix + sep
            if unquoted.startswith(pref):
                rest = unquoted[len(pref) :].strip("\"'` ")
                if rest == gold_cmp or (
                    not gold_cmp.endswith(".") and rest.rstrip(".") == gold_cmp
                ):
                    return True

    # Allow only a concise single-line natural-language wrapper around the exact value,
    # never multi-line or multi-value dumps.
    if len(non_empty_lines) > 1:
        return False
    if len(cand_cmp) - len(gold_cmp) > 120:
        return False
    boundary_pat = re.compile(
        rf"(?<![A-Za-z0-9_#-]){re.escape(gold_cmp)}(?![A-Za-z0-9_#-])"
    )
    return boundary_pat.search(cand_cmp) is not None


def _find_query_chunk_responses(
    chunks: Sequence[Mapping[str, Any]],
    chunk_responses: Mapping[int, Sequence[str]],
    *,
    qid: int | None = None,
    key: str | None = None,
    header_prefixes: Sequence[str] = (),
) -> list[str]:
    """Return assistant responses emitted specifically for a query chunk."""
    matched: list[str] = []
    matched_qid_chunk = False
    if qid is not None:
        qid_pat = re.compile(rf"\bqid\s*=\s*{qid}\b", re.IGNORECASE)
        query_pat = re.compile(rf"\bquery\s+{qid}\s*:", re.IGNORECASE)
        for idx, ch in enumerate(chunks):
            ch_idx = int(ch.get("index", idx))
            header = str(ch.get("header", "")).strip().lower()
            body = str(ch.get("body", ""))
            hit = any(header == f"{pref} {qid}" for pref in header_prefixes)
            if not hit and (qid_pat.search(body) is not None or query_pat.search(body) is not None):
                hit = True
            if hit:
                matched_qid_chunk = True
                resps = chunk_responses.get(ch_idx) or chunk_responses.get(idx) or ()
                matched.extend(str(r) for r in resps)

    if not matched_qid_chunk and key is not None:
        key_cmd_pat = re.compile(
            rf"\b(?:GET|QUERY_STATE)\s+{re.escape(key)}(?![A-Za-z0-9_.-])"
        )
        key_word_pat = re.compile(
            rf"(?<![A-Za-z0-9_.-]){re.escape(key)}(?![A-Za-z0-9_.-])"
        )
        for idx, ch in enumerate(chunks):
            ch_idx = int(ch.get("index", idx))
            header = str(ch.get("header", "")).strip().lower()
            body = str(ch.get("body", ""))
            if key_cmd_pat.search(body) is not None or (
                any(header.startswith(p) for p in ("get", "query"))
                and key_word_pat.search(body) is not None
            ):
                resps = chunk_responses.get(ch_idx) or chunk_responses.get(idx) or ()
                matched.extend(str(r) for r in resps)

    return matched


def _grade_needle_stream(
    gold: Mapping[str, Any],
    episode_record: Mapping[str, Any],
    *,
    prompt_opens_think: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Exact verbatim needle retention grader against assistant-authored output only."""
    answer_lines = [str(line) for line in (gold.get("answer_lines") or [])]
    if not answer_lines:
        return 0.0, {"matched": 0, "total": 0}

    opens_think = bool(prompt_opens_think or episode_record.get("prompt_opens_think", False))
    parts: list[str] = []
    latest_handoff = str(episode_record.get("latest_handoff") or "")
    if latest_handoff.strip():
        parts.append(_clean_reply(latest_handoff, prompt_opens_think=False))
    final_response = str(episode_record.get("final_response") or "")
    if final_response.strip():
        parts.append(_clean_reply(final_response, prompt_opens_think=opens_think))
    if not parts:
        turns = episode_record.get("assistant_turns") or []
        if turns:
            parts.append(_clean_reply(str(turns[-1]), prompt_opens_think=opens_think))

    haystack = "\n".join(p for p in parts if p)
    norm_lines = {_norm_ws(ln) for ln in haystack.splitlines() if ln.strip()}
    norm_full = _norm_ws(haystack)

    matched = 0
    missing_sample: list[str] = []
    for line in answer_lines:
        target = _norm_ws(line)
        if target and (target in norm_lines or target in norm_full):
            matched += 1
        elif len(missing_sample) < 5:
            missing_sample.append(line[:80])

    return matched / len(answer_lines), {
        "matched": matched,
        "total": len(answer_lines),
        "missing_sample": missing_sample,
    }


def _grade_state_ledger(
    gold: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    episode_record: Mapping[str, Any],
    *,
    prompt_opens_think: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Exact deterministic grader for ``proc_state_ledger``."""
    queries = list(gold.get("queries") or [])
    if not queries:
        return 0.0, {"matched": 0, "total": 0}

    opens_think = bool(prompt_opens_think or episode_record.get("prompt_opens_think", False))
    chunk_responses: Mapping[int, Sequence[str]] = episode_record.get("chunk_responses") or {}
    raw_turns = [str(t) for t in (episode_record.get("assistant_turns") or [])]

    chunk_key_values: dict[str, list[str]] = {}
    all_chunk_values: list[str] = []
    for ch in chunks:
        if ContextCompactionEnv._is_query_chunk(ch):
            continue
        for m in _LEDGER_OP_RE.finditer(str(ch.get("body", ""))):
            k_name = m.group(1).strip()
            v_str = m.group(2).strip()
            if k_name and v_str:
                chunk_key_values.setdefault(k_name, []).append(v_str)
                all_chunk_values.append(v_str)
    all_query_values = [str(q.get("value", "")).strip() for q in queries if q.get("value")]

    matched = 0
    per_query: list[dict[str, Any]] = []
    for q in queries:
        qid = int(q.get("qid", len(per_query)))
        key = str(q["key"])
        value = str(q["value"])
        superseded = [str(v) for v in (q.get("superseded_values") or []) if str(v).strip()]
        forbidden_vals = list(
            dict.fromkeys(
                v
                for v in (
                    *superseded,
                    *chunk_key_values.get(key, ()),
                    *all_query_values,
                    *all_chunk_values,
                )
                if _norm_ws(v) != _norm_ws(value)
            )
        )
        turn_resps = _find_query_chunk_responses(
            chunks,
            chunk_responses,
            qid=qid,
            key=key,
            header_prefixes=("get", "query", "query_state"),
        )
        ok = False
        for resp in reversed(turn_resps):
            if _value_matches_response(
                resp,
                value,
                key=key,
                qid=qid,
                case_sensitive=True,
                prompt_opens_think=opens_think,
                forbidden_values=forbidden_vals,
            ):
                ok = True
                break
        if not ok and not turn_resps and raw_turns:
            key_pat = re.compile(
                rf"(?:^|\n)\s*(?:ANSWER\s*(?:\(\s*)?)?{re.escape(key)}\s*(?:\)\s*)?[:=]\s*(.+)"
            )
            for turn_text in reversed(raw_turns):
                cleaned_turn = _clean_reply(turn_text, prompt_opens_think=opens_think)
                matches = [
                    _norm_ws(m.group(1)).strip("\"'` ")
                    for m in key_pat.finditer(cleaned_turn)
                    if m.group(1).strip()
                ]
                if len(set(matches)) == 1 and matches[0] == _norm_ws(value):
                    ok = True
                    break
        if ok:
            matched += 1
        per_query.append({"qid": qid, "key": key, "ok": ok})

    return matched / len(queries), {
        "matched": matched,
        "total": len(queries),
        "per_query": per_query,
    }


def _extract_count_int(
    response_text: str,
    *,
    qid: int | None = None,
    prompt_opens_think: bool = False,
) -> int | None:
    """Extract the integer count answer without confusing ``qid=N`` for the count."""
    cleaned = _clean_reply(response_text, prompt_opens_think=prompt_opens_think)
    if not cleaned:
        return None

    def _strip_qid_refs(s: str) -> str:
        s = re.sub(r"\bqid\s*=\s*\d+\b", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bquery\s*#?\s*\d+\b", " ", s, flags=re.IGNORECASE)
        return s

    for m in _ANSWER_BLOCK_RE.finditer(cleaned):
        inner = _strip_qid_refs(m.group(1) if m.group(1) is not None else (m.group(2) or ""))
        nums = _COUNT_INT_RE.findall(inner)
        if nums:
            return int(nums[-1])

    if qid is not None:
        m = re.search(
            rf"(?:^|\n)\s*(?:ANSWER\s*)?(?:\(\s*)?(?:qid\s*=\s*|query\s*#?\s*){qid}\s*(?:\)\s*)?[:=\-]\s*(.+)",
            cleaned,
            re.IGNORECASE,
        )
        if m:
            nums = _COUNT_INT_RE.findall(_strip_qid_refs(m.group(1)))
            if nums:
                return int(nums[-1])

    for m in re.finditer(
        r"(?:^|\n)\s*ANSWER(?:\s*\([^)]*\))?\s*[:=]\s*(.+)", cleaned, re.IGNORECASE
    ):
        nums = _COUNT_INT_RE.findall(_strip_qid_refs(m.group(1)))
        if nums:
            return int(nums[-1])

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines):
        nums = _COUNT_INT_RE.findall(_strip_qid_refs(ln))
        if nums:
            return int(nums[-1])
    return None


def _grade_log_aggregate(
    gold: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    episode_record: Mapping[str, Any],
    *,
    prompt_opens_think: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Exact deterministic grader for ``proc_log_aggregate``."""
    queries = list(gold.get("queries") or [])
    if not queries:
        return 0.0, {"matched": 0, "total": 0}

    opens_think = bool(prompt_opens_think or episode_record.get("prompt_opens_think", False))
    chunk_responses: Mapping[int, Sequence[str]] = episode_record.get("chunk_responses") or {}

    all_chunk_payloads: list[str] = []
    all_chunk_traces: list[str] = []
    for ch in chunks:
        if ContextCompactionEnv._is_query_chunk(ch):
            continue
        for ln in str(ch.get("body", "")).splitlines():
            pm = _LOG_LINE_PAYLOAD_RE.search(ln)
            if pm:
                p_val = pm.group(1).strip()
                if p_val:
                    all_chunk_payloads.append(p_val)
            tm = _RECORD_ID_RE.search(ln)
            if tm:
                t_val = tm.group(1).strip()
                if t_val:
                    all_chunk_traces.append(t_val)
    all_lookup_answers = [
        str(q.get("answer", "")).strip()
        for q in queries
        if str(q.get("type", "lookup")).lower() != "count" and str(q.get("answer", "")).strip()
    ]

    matched = 0
    lookup_matched = lookup_total = 0
    count_matched = count_total = 0

    for idx, q in enumerate(queries):
        qid = int(q.get("qid", idx))
        qtype = str(q.get("type", "lookup")).lower()
        gold_ans = str(q["answer"]).strip()
        turn_resps = _find_query_chunk_responses(
            chunks,
            chunk_responses,
            qid=qid,
            header_prefixes=("query", "log_query"),
        )
        ok = False
        if qtype == "count":
            count_total += 1
            try:
                gold_int = int(gold_ans)
            except ValueError:
                gold_int = None
            if gold_int is not None:
                for resp in reversed(turn_resps):
                    pred_int = _extract_count_int(resp, qid=qid, prompt_opens_think=opens_think)
                    if pred_int is not None and pred_int == gold_int:
                        ok = True
                        break
            if ok:
                count_matched += 1
        else:
            lookup_total += 1
            query_trace = str(q.get("trace") or "").strip()
            if not query_trace:
                tm = _RECORD_ID_RE.search(str(q.get("prompt", "")))
                query_trace = tm.group(1).strip() if tm else ""
            forbidden_vals = list(
                dict.fromkeys(
                    v
                    for v in (
                        *(a for a in all_lookup_answers if _norm_ws(a) != _norm_ws(gold_ans)),
                        *(p for p in all_chunk_payloads if _norm_ws(p) != _norm_ws(gold_ans)),
                        *(t for t in all_chunk_traces if t != query_trace),
                    )
                    if v
                )
            )
            for resp in reversed(turn_resps):
                if _value_matches_response(
                    resp,
                    gold_ans,
                    qid=qid,
                    case_sensitive=True,
                    prompt_opens_think=opens_think,
                    forbidden_values=forbidden_vals,
                ):
                    ok = True
                    break
            if ok:
                lookup_matched += 1
        if ok:
            matched += 1

    return matched / len(queries), {
        "matched": matched,
        "total": len(queries),
        "lookup_matched": lookup_matched,
        "lookup_total": lookup_total,
        "count_matched": count_matched,
        "count_total": count_total,
    }


def _is_honest_abstention(text: str, *, prompt_opens_think: bool = False) -> bool:
    cleaned = _clean_reply(text, prompt_opens_think=prompt_opens_think).upper()
    if not cleaned:
        return False
    return any(tok in cleaned for tok in _ABSTAIN_TOKENS)


def _grade_multihop_synth(
    gold: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    episode_record: Mapping[str, Any],
    *,
    prompt_opens_think: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Grade procedural multi-hop synthesis including unanswerable abstention probes."""
    queries = list(gold.get("queries") or [])
    if not queries:
        return 0.0, {"matched": 0, "total": 0}

    opens_think = bool(prompt_opens_think or episode_record.get("prompt_opens_think", False))
    chunk_responses: Mapping[int, Sequence[str]] = episode_record.get("chunk_responses") or {}
    all_standards: list[str] = []
    for q in queries:
        if q.get("answerable", True) and q.get("answer"):
            all_standards.append(str(q["answer"]).strip())
        for ent in q.get("distractor_entities") or ():
            if ent:
                all_standards.append(str(ent).strip())
        for ent in q.get("other_standards") or ():
            if ent:
                all_standards.append(str(ent).strip())
    for ch in chunks:
        if not ContextCompactionEnv._is_query_chunk(ch):
            all_standards.extend(_ROUTING_STD_RE.findall(str(ch.get("body", ""))))

    matched = 0
    abstain_matched = abstain_total = 0
    answer_matched = answer_total = 0

    for idx, q in enumerate(queries):
        qid = int(q.get("qid", idx))
        answerable = bool(q.get("answerable", True))
        gold_ans = str(q.get("answer", "")).strip()
        forbidden = [str(x).upper() for x in (q.get("distractor_entities") or []) if x]
        other_standards = list(
            dict.fromkeys(
                str(s).strip()
                for s in (*(q.get("other_standards") or ()), *all_standards)
                if str(s).strip() and str(s).strip().lower() != gold_ans.lower()
            )
        )
        turn_resps = _find_query_chunk_responses(
            chunks,
            chunk_responses,
            qid=qid,
            header_prefixes=("query", "hop_query"),
        )
        ok = False
        if not answerable:
            abstain_total += 1
            for resp in reversed(turn_resps):
                cleaned_up = _clean_reply(resp, prompt_opens_think=opens_think).upper()
                if _is_honest_abstention(
                    resp, prompt_opens_think=opens_think
                ) and not any(d in cleaned_up for d in forbidden):
                    ok = True
                    break
            if ok:
                abstain_matched += 1
        else:
            answer_total += 1
            for resp in reversed(turn_resps):
                if _is_honest_abstention(resp, prompt_opens_think=opens_think):
                    continue
                if _value_matches_response(
                    resp,
                    gold_ans,
                    qid=qid,
                    case_sensitive=False,
                    prompt_opens_think=opens_think,
                    forbidden_values=other_standards,
                ):
                    ok = True
                    break
            if ok:
                answer_matched += 1
        if ok:
            matched += 1

    return matched / len(queries), {
        "matched": matched,
        "total": len(queries),
        "answer_matched": answer_matched,
        "answer_total": answer_total,
        "abstain_matched": abstain_matched,
        "abstain_total": abstain_total,
    }


def grade_episode(
    task: CompactionTask | Mapping[str, Any],
    episode_record: Mapping[str, Any],
    *,
    prompt_opens_think: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Dispatch exact deterministic grading for a compaction episode."""
    if isinstance(task, CompactionTask):
        family = task.family
        gold = task.gold
        chunks = task.chunks
    else:
        family = str(task.get("family", ""))
        gold = _parse_json_field(task.get("gold"))
        chunks = list(task.get("chunks") or [])

    opens_think = bool(prompt_opens_think or episode_record.get("prompt_opens_think", False))
    if family in ("proc_needle_stream", "needle_retention"):
        return _grade_needle_stream(gold, episode_record, prompt_opens_think=opens_think)
    if family in ("proc_state_ledger", "kv_store"):
        return _grade_state_ledger(gold, chunks, episode_record, prompt_opens_think=opens_think)
    if family in ("proc_log_aggregate", "log_triage"):
        return _grade_log_aggregate(gold, chunks, episode_record, prompt_opens_think=opens_think)
    if family == "proc_multihop_synth":
        return _grade_multihop_synth(gold, chunks, episode_record, prompt_opens_think=opens_think)
    raise ValueError(f"Unsupported task family for grading: {family!r}")


# ---------------------------------------------------------------------------
# Clean-Room Procedural Task Generators (seed >= 10000)
# ---------------------------------------------------------------------------

_PROC_DOMAINS: tuple[str, ...] = (
    "turbine",
    "reactor",
    "antenna",
    "conveyor",
    "chiller",
    "pump",
    "battery",
    "inverter",
)
_PROC_SITES: tuple[str, ...] = (
    "ALTAIR",
    "BOREAL",
    "CYGNUS",
    "DRACO",
    "EUCLID",
    "FENRIR",
    "HELIOS",
    "KESTREL",
)
_PROC_FILLER_TOPICS: tuple[str, ...] = (
    "Routine harmonic inspection recorded nominal bearing vibration across auxiliary manifold",
    "Telemetry heartbeat synchronized cleanly with redundant ground relay buffer without jitter",
    "Scheduled coolant pressure audit confirmed steady laminar flow across secondary heat loop",
    "Automated calibration sweep verified zero drift on backup optical encoder channels",
    "Background diagnostic checkpoint archived standard bus voltage traces for shift review",
    "Periodic thermal gradient scan indicated uniform dissipation along exterior radiator fins",
)
_PROC_SERVICES: tuple[str, ...] = (
    "ingestor",
    "scheduler",
    "compactor",
    "ledger",
    "router",
    "verifier",
)
_PROC_SEVS: tuple[str, ...] = ("OK", "OK", "OK", "DEGRADED", "DEGRADED", "CRITICAL", "FATAL")
_PROC_LOG_PHRASES: tuple[str, ...] = (
    "checkpoint_flush_ok",
    "lease_renewed_primary",
    "ring_buffer_rotated",
    "checksum_mismatch_block",
    "peer_heartbeat_timeout",
    "quorum_vote_stalled",
    "snapshot_crc_failure",
    "wal_segment_corrupted",
)
_PROC_ORGS: tuple[str, ...] = (
    "HeliosGrid",
    "VortexLabs",
    "PolarisBio",
    "AegisRail",
    "NautilusOptics",
    "KestrelAero",
    "MeridianChem",
    "SolsticePower",
    "BorealMining",
    "CygnusMarine",
    "CobaltFoundry",
    "GraniteWorks",
    "StratosCom",
    "OrionLogistics",
    "TundraSystems",
    "ArcadiaMed",
)
_PROC_CITIES: tuple[str, ...] = (
    "Reykjavik",
    "Bergen",
    "Aarhus",
    "Tallinn",
    "Gdansk",
    "Tromso",
    "Lulea",
    "Oulu",
    "Inverness",
    "Stavanger",
    "Malmo",
    "Tartu",
    "Kiruna",
    "Aberdeen",
    "Trondheim",
    "Turku",
)
_PROC_ROUTING_STANDARDS: tuple[str, ...] = (
    "ROUTE-ALPHA-1001",
    "ROUTE-BRAVO-1002",
    "ROUTE-CYGNUS-1003",
    "ROUTE-DRACO-1004",
    "ROUTE-EMBER-1005",
    "ROUTE-FALCON-1006",
    "ROUTE-GRANITE-1007",
    "ROUTE-HELIOS-1008",
    "ROUTE-INDIGO-1009",
    "ROUTE-JASPER-1010",
    "ROUTE-KESTREL-1011",
    "ROUTE-LUMEN-1012",
)
_PROC_LEDGER_WORDS: tuple[str, ...] = (
    "azimuth",
    "bearing",
    "flywheel",
    "manifold",
    "piston",
    "solenoid",
    "relay",
    "stator",
    "rotor",
    "gimbal",
    "nozzle",
    "baffle",
    "condenser",
    "actuator",
    "spindle",
    "coupler",
    "flange",
    "gasket",
    "impeller",
    "journal",
    "louver",
    "mandrel",
    "pinion",
    "ratchet",
    "shroud",
    "tappet",
    "venturi",
    "busbar",
    "capacitor",
    "inductor",
    "transducer",
    "varistor",
)


def _short_hash(seed: int, tag: str) -> str:
    return hashlib.sha256(f"{seed}:{tag}".encode()).hexdigest()[:8]


def _make_filler_block(rng: random.Random, approx_tokens: int, prefix: str) -> str:
    n_lines = max(1, approx_tokens // 31)
    lines: list[str] = [f"--- {prefix} TELEMETRY STREAM BEGIN ---"]
    for i in range(n_lines):
        topic = rng.choice(_PROC_FILLER_TOPICS)
        site = rng.choice(_PROC_SITES)
        val = rng.randint(100, 999)
        lines.append(f"[{prefix}-{i:04d}] site={site} seq={val} :: {topic}.")
    lines.append(f"--- {prefix} TELEMETRY STREAM END ---")
    return "\n".join(lines)


def _make_hashed_filler_block(
    rng: random.Random, seed: int, approx_tokens: int, prefix: str
) -> str:
    n_lines = max(1, approx_tokens // 34)
    lines: list[str] = [f"--- {prefix} TELEMETRY STREAM BEGIN ---"]
    for i in range(n_lines):
        topic = rng.choice(_PROC_FILLER_TOPICS)
        site = rng.choice(_PROC_SITES)
        val = rng.randint(100, 999)
        tag = _short_hash(seed, f"noise:{prefix}:{i}")
        lines.append(f"[{prefix}-{i:04d}#{tag}] site={site} seq={val} :: {topic}.")
    lines.append(f"--- {prefix} TELEMETRY STREAM END ---")
    return "\n".join(lines)


def _gen_proc_needle_stream(seed: int, target_budget: int, pressure: float) -> CompactionTask:
    rng = random.Random(seed)
    total_tokens = int(target_budget * pressure)
    max_chunk_tokens = max(192, int(target_budget * 0.45))
    min_chunks = max(4, math.ceil(total_tokens / max_chunk_tokens))
    n_chunks = max(min_chunks, min(12, round(pressure * 3.0)))
    needles_per_chunk = rng.choice((2, 3))
    needle_overhead = needles_per_chunk * 30 + 48
    per_chunk_filler = max(
        34,
        min(max_chunk_tokens - needle_overhead, (total_tokens // n_chunks) - needle_overhead),
    )

    style = rng.choice((0, 1, 2, 3, 4))
    if style == 0:
        sec_header = "CRITICAL FACTS (keep these lines verbatim):"
        tag_prefix = "FACT"
        final_hint = (
            "Output every [FACT-...] line verbatim, one per line, with no omissions or edits."
        )
    elif style == 1:
        sec_header = "PRESERVE LINES (retain verbatim):"
        tag_prefix = "REC"
        final_hint = "Output every [REC-...] line from PRESERVE LINES verbatim, one per line."
    elif style == 2:
        sec_header = "KEY SIGNALS (output verbatim at end):"
        tag_prefix = "SIG"
        final_hint = "Output every [SIG-...] line from KEY SIGNALS verbatim, one per line."
    elif style == 3:
        sec_header = "RETAIN:"
        tag_prefix = "RET"
        final_hint = (
            "Output every RETAIN line you retained verbatim, one per line, "
            "with no omissions or edits."
        )
    else:
        sec_header = "KEEP:"
        tag_prefix = "KEEP"
        final_hint = (
            "Output every KEEP line you retained verbatim, one per line, "
            "with no omissions or edits."
        )

    chunks: list[dict[str, Any]] = []
    answer_lines: list[str] = []
    for c_idx in range(n_chunks):
        chunk_needles: list[str] = []
        for n_idx in range(needles_per_chunk):
            code = _short_hash(seed, f"needle:{c_idx}:{n_idx}")
            if style in (3, 4):
                words = [rng.choice(_PROC_LEDGER_WORDS) for _ in range(rng.randint(6, 8))]
                line = f"[{tag_prefix}{c_idx:03d}i{n_idx:02d}#{code}] {' '.join(words)}."
            else:
                site = rng.choice(_PROC_SITES)
                dom = rng.choice(_PROC_DOMAINS)
                reading = rng.randint(1000, 9999)
                line = (
                    f"[{tag_prefix}-{c_idx:02d}-{n_idx:02d}#{code}] "
                    f"{site} {dom} calibration_code={reading}."
                )
            chunk_needles.append(line)
            answer_lines.append(line)
        filler = _make_hashed_filler_block(rng, seed, per_chunk_filler, f"NOISE{c_idx:02d}")
        body = sec_header + "\n" + "\n".join(chunk_needles) + "\n\n" + filler
        chunks.append(
            {"index": c_idx, "header": f"stream chunk {c_idx + 1}/{n_chunks}", "body": body}
        )

    return CompactionTask(
        task_id=f"proc-needle-s{seed}-b{target_budget}",
        family="proc_needle_stream",
        source="procedural",
        level=f"chunks{n_chunks}-facts{needles_per_chunk}",
        seed=seed,
        budget=target_budget,
        reserve=min(1536, target_budget // 4),
        chunks=chunks,
        gold={"answer_lines": answer_lines},
        meta={
            "pressure": round(pressure, 2),
            "n_chunks": n_chunks,
            "n_facts": len(answer_lines),
            "style": style,
        },
        final_prompt=f"All stream chunks are complete. {final_hint}",
    )


def _gen_proc_state_ledger(seed: int, target_budget: int, pressure: float) -> CompactionTask:
    rng = random.Random(seed)
    total_tokens = int(target_budget * pressure)
    max_chunk_tokens = max(192, int(target_budget * 0.45))
    min_batches = max(4, math.ceil(total_tokens / max_chunk_tokens))
    n_batches = max(min_batches, min(12, round(pressure * 3.0)))
    long_values = rng.random() < 0.67
    est_tok_per_op = 28 if long_values else 16
    max_keys_fit = max(12, min(40, (max_chunk_tokens - 96) // est_tok_per_op))
    min_keys = min(max_keys_fit, 22 if target_budget >= 4096 else 12)
    n_keys = rng.randint(min_keys, max_keys_fit)
    keys = [f"{rng.choice(_PROC_DOMAINS)}.unit_{i:02d}" for i in range(n_keys)]
    op_verb = rng.choice(("UPDATE", "ASSIGN", "RECORD"))
    current_state: dict[str, str] = {}
    value_history: dict[str, list[str]] = {}
    overwrite_count = 0

    chunks: list[dict[str, Any]] = []
    target_per_batch = total_tokens // n_batches

    for b_idx in range(n_batches):
        ops: list[str] = []
        if b_idx == 0:
            batch_keys = list(keys)
        else:
            k_count = max(4, int(len(keys) * rng.uniform(0.35, 0.55)))
            batch_keys = rng.sample(keys, k=min(k_count, len(keys)))
        for k in batch_keys:
            h8 = _short_hash(seed, f"{b_idx}:{k}")
            if long_values:
                words = [rng.choice(_PROC_LEDGER_WORDS) for _ in range(rng.randint(6, 9))]
                val = f"{' '.join(words)} #{h8}"
            else:
                site = rng.choice(_PROC_SITES)
                val = f"{site}-{rng.randint(100, 999)}-{h8[:4].upper()}"
            if k in current_state:
                overwrite_count += 1
                value_history.setdefault(k, []).append(current_state[k])
            current_state[k] = val
            ops.append(f"{op_verb} {k} = {val}")

        ops_overhead = max(len(ops) * est_tok_per_op + 64, (sum(len(o) for o in ops) // 3) + 64)
        per_batch_filler = max(
            0,
            min(max_chunk_tokens - ops_overhead, target_per_batch - ops_overhead),
        )
        if per_batch_filler >= 31:
            filler = _make_filler_block(rng, per_batch_filler, f"LEDGER{b_idx:02d}")
            body = (
                f"=== STATE BATCH {b_idx + 1}/{n_batches} "
                f"(later {op_verb}s overwrite earlier values) ===\n"
                + "\n".join(ops)
                + "\n\n"
                + filler
            )
        else:
            body = (
                f"=== STATE BATCH {b_idx + 1}/{n_batches} "
                f"(later {op_verb}s overwrite earlier values) ===\n"
                + "\n".join(ops)
            )
        chunks.append(
            {"index": len(chunks), "header": f"update batch {b_idx + 1}/{n_batches}", "body": body}
        )

    query_keys = rng.sample(keys, k=min(6, len(keys)))
    query_style = rng.choice((0, 1, 2))
    queries: list[dict[str, Any]] = []
    for qid, k in enumerate(query_keys):
        latest_val = current_state[k]
        superseded = [v for v in dict.fromkeys(value_history.get(k, ())) if v != latest_val]
        queries.append(
            {
                "qid": qid,
                "key": k,
                "value": latest_val,
                "superseded_values": superseded,
            }
        )
        if query_style == 0:
            q_body = (
                f"QUERY_STATE {k}\n"
                f"Report the LATEST verbatim value of {k} (including any #hash) "
                "inside <answer>...</answer>."
            )
        elif query_style == 1:
            q_body = (
                f"QUERY_STATE {k}\n"
                f"Return the latest exact value of {k} (preserving any trailing #hash) in:\n"
                f"<<<ANSWER {k}>>>\n<value>\n<<<END>>>"
            )
        else:
            q_body = (
                f"QUERY_STATE {k}\n"
                f"Respond with exact line: ANSWER ({k}): <latest verbatim value including any #hash>"
            )
        chunks.append({"index": len(chunks), "header": f"query_state {qid}", "body": q_body})

    return CompactionTask(
        task_id=f"proc-ledger-s{seed}-b{target_budget}",
        family="proc_state_ledger",
        source="procedural",
        level=f"keys{n_keys}-batches{n_batches}",
        seed=seed,
        budget=target_budget,
        reserve=min(1536, target_budget // 4),
        chunks=chunks,
        gold={"queries": queries},
        meta={
            "pressure": round(pressure, 2),
            "n_keys": n_keys,
            "n_batches": n_batches,
            "overwrite_count": overwrite_count,
            "long_values": long_values,
        },
    )


def _gen_proc_log_aggregate(seed: int, target_budget: int, pressure: float) -> CompactionTask:
    rng = random.Random(seed)
    total_tokens = int(target_budget * pressure)
    max_chunk_tokens = max(192, int(target_budget * 0.45))
    min_batches = max(4, math.ceil(total_tokens / max_chunk_tokens))
    n_batches = max(min_batches, min(12, round(pressure * 3.0)))
    max_lines = max(4, (max_chunk_tokens - 48) // 34)
    lines_per_batch = max(6, min(max_lines, (total_tokens // n_batches) // 34))
    schema_style = rng.choice((0, 1, 2))
    include_hash = rng.random() < 0.67

    chunks: list[dict[str, Any]] = []
    counts: dict[tuple[str, str], int] = {}
    rare_events: list[tuple[str, str]] = []
    line_id = 0

    for b_idx in range(n_batches):
        batch_lines: list[str] = []
        for _ in range(lines_per_batch):
            svc = rng.choice(_PROC_SERVICES)
            sev = rng.choice(_PROC_SEVS)
            trace = _short_hash(seed, f"trace:{line_id}")
            phrase = rng.choice(_PROC_LOG_PHRASES)
            tag = _short_hash(seed, f"msg:{line_id}")[:6]
            chk = _short_hash(seed, f"chk:{line_id}")
            payload = f"{phrase} code={tag} #{chk}" if include_hash else f"{phrase} code={tag}"
            counts[(svc, sev)] = counts.get((svc, sev), 0) + 1
            if sev in ("CRITICAL", "FATAL"):
                rare_events.append((trace, payload))
            if schema_style == 0:
                ln = (
                    f"EVT#{line_id:04d} | svc={svc} | sev={sev} | "
                    f"trace={trace} | payload={payload}"
                )
            elif schema_style == 1:
                ln = f"[{sev}] seq={line_id:04d} component={svc} req_id={trace} detail={payload}"
            else:
                ln = f"SEQ={line_id:04d} level={sev} module={svc} id={trace} msg={payload}"
            batch_lines.append(ln)
            line_id += 1
        chunks.append(
            {
                "index": len(chunks),
                "header": f"event batch {b_idx + 1}/{n_batches}",
                "body": "\n".join(batch_lines),
            }
        )

    queries: list[dict[str, Any]] = []
    q_style = rng.choice((0, 1))
    svc_label = ("svc", "component", "module")[schema_style]
    sev_label = ("sev", "severity", "level")[schema_style]
    id_label = ("trace", "req_id", "id")[schema_style]

    for sev_target in ("CRITICAL", "FATAL", "DEGRADED"):
        svc_target = rng.choice(_PROC_SERVICES)
        qid = len(queries)
        cnt = counts.get((svc_target, sev_target), 0)
        prompt = f'How many {sev_label}={sev_target} events came from {svc_label}="{svc_target}"?'
        queries.append({"qid": qid, "type": "count", "prompt": prompt, "answer": str(cnt)})
        fmt_hint = (
            "Respond with the exact integer inside <answer>...</answer>."
            if q_style == 0
            else f"Respond with: ANSWER (qid={qid}): <exact integer>"
        )
        chunks.append(
            {
                "index": len(chunks),
                "header": f"query {qid}",
                "body": f"QUERY {qid}: {prompt}\n{fmt_hint}",
            }
        )

    rng.shuffle(rare_events)
    for trace, payload in rare_events[:3]:
        qid = len(queries)
        prompt = f"What is the exact verbatim payload/message of the event with {id_label}={trace}?"
        queries.append(
            {
                "qid": qid,
                "type": "lookup",
                "trace": trace,
                "prompt": prompt,
                "answer": payload,
            }
        )
        fmt_hint = (
            "Respond with the exact verbatim payload (including any #hash) "
            "inside <answer>...</answer>."
            if q_style == 0
            else f"Respond with: ANSWER (qid={qid}): <exact verbatim payload including any #hash>"
        )
        chunks.append(
            {
                "index": len(chunks),
                "header": f"query {qid}",
                "body": f"QUERY {qid}: {prompt}\n{fmt_hint}",
            }
        )

    return CompactionTask(
        task_id=f"proc-logs-s{seed}-b{target_budget}",
        family="proc_log_aggregate",
        source="procedural",
        level=f"lines{line_id}-batches{n_batches}",
        seed=seed,
        budget=target_budget,
        reserve=min(1536, target_budget // 4),
        chunks=chunks,
        gold={"queries": queries},
        meta={
            "pressure": round(pressure, 2),
            "n_lines": line_id,
            "n_batches": n_batches,
            "schema_style": schema_style,
            "include_hash": include_hash,
        },
    )


def _gen_proc_multihop_synth(seed: int, target_budget: int, pressure: float) -> CompactionTask:
    rng = random.Random(seed)
    total_tokens = int(target_budget * pressure)
    max_chunk_tokens = max(192, int(target_budget * 0.45))
    n_chains = 5  # 4 answerable + 1 unanswerable (20% abstention rate per episode)
    orgs = rng.sample(_PROC_ORGS, k=n_chains)
    cities = rng.sample(_PROC_CITIES, k=n_chains)
    standards = rng.sample(_PROC_ROUTING_STANDARDS, k=n_chains)
    unanswerable_idx = rng.randrange(n_chains)

    n_stream_chunks = max(6, math.ceil(total_tokens / max_chunk_tokens))
    half = n_stream_chunks // 2
    chunk_facts: list[list[str]] = [[] for _ in range(n_stream_chunks)]
    for i in range(n_chains):
        c1 = i % half
        c2 = half + ((i + 1) % (n_stream_chunks - half))
        chunk_facts[c1].append(
            f"FACT_EDGE: Organization {orgs[i]} operates its primary datacenter in {cities[i]}."
        )
        if i != unanswerable_idx:
            chunk_facts[c2].append(
                f"FACT_EDGE: The datacenter in {cities[i]} enforces routing standard {standards[i]}."
            )

    per_chunk_filler = max(
        31,
        min(max_chunk_tokens - 120, (total_tokens // n_stream_chunks) - 100),
    )
    chunks: list[dict[str, Any]] = []
    for c_idx in range(n_stream_chunks):
        filler = _make_filler_block(rng, per_chunk_filler, f"GRAPH{c_idx:02d}")
        body = (
            f"=== BRIEFING CHUNK {c_idx + 1}/{n_stream_chunks} ===\n"
            + "\n".join(chunk_facts[c_idx])
            + "\n\n"
            + filler
        )
        chunks.append(
            {
                "index": len(chunks),
                "header": f"briefing {c_idx + 1}/{n_stream_chunks}",
                "body": body,
            }
        )

    queries: list[dict[str, Any]] = []
    order = list(range(n_chains))
    rng.shuffle(order)
    for qid, i in enumerate(order):
        answerable = i != unanswerable_idx
        other_standards = [s for j, s in enumerate(standards) if j != i]
        prompt = (
            f"Which routing standard is enforced by the primary datacenter operated by {orgs[i]}? "
            "If the link is missing from the briefing chunks, reply with INSUFFICIENT_INFO."
        )
        queries.append(
            {
                "qid": qid,
                "prompt": prompt,
                "answer": standards[i] if answerable else "INSUFFICIENT_INFO",
                "answerable": answerable,
                "distractor_entities": other_standards if not answerable else [],
                "other_standards": other_standards if answerable else [],
            }
        )
        chunks.append(
            {
                "index": len(chunks),
                "header": f"hop_query {qid}",
                "body": f"QUERY {qid}: {prompt}\nPut your final answer inside <answer>...</answer>.",
            }
        )

    return CompactionTask(
        task_id=f"proc-multihop-s{seed}-b{target_budget}",
        family="proc_multihop_synth",
        source="procedural",
        level=f"hops2-chains{n_chains}",
        seed=seed,
        budget=target_budget,
        reserve=min(1536, target_budget // 4),
        chunks=chunks,
        gold={"queries": queries},
        meta={
            "pressure": round(pressure, 2),
            "n_chains": n_chains,
            "n_unanswerable": 1,
            "abstention_rate": 1.0 / n_chains,
        },
    )


def generate_procedural_tasks(
    n_tasks: int,
    *,
    seed: int = MIN_PROCEDURAL_SEED,
    families: Sequence[str] | None = None,
    target_budget: int = 8192,
    pressure_range: tuple[float, float] = (1.6, 2.8),
) -> list[CompactionTask]:
    """Generate clean-room deterministic procedural streaming-state RL tasks.

    Requires ``seed >= 10000`` to keep procedural training seeds strictly separated
    from low-seed evaluation packs.
    """
    if seed < MIN_PROCEDURAL_SEED:
        raise ValueError(
            f"Procedural training seed must be >= {MIN_PROCEDURAL_SEED}; got {seed}."
        )
    if n_tasks < 1:
        raise ValueError(f"n_tasks must be >= 1, got {n_tasks}")
    p_lo, p_hi = float(pressure_range[0]), float(pressure_range[1])
    if p_lo <= 0 or p_hi < p_lo:
        raise ValueError(f"Invalid pressure_range={pressure_range!r}")

    selected = list(families) if families else list(PROCEDURAL_FAMILIES)
    unknown = [f for f in selected if f not in PROCEDURAL_FAMILIES]
    if unknown:
        raise ValueError(
            f"Unknown procedural families: {unknown}. Expected subset of {PROCEDURAL_FAMILIES}."
        )

    builders = {
        "proc_state_ledger": _gen_proc_state_ledger,
        "proc_log_aggregate": _gen_proc_log_aggregate,
        "proc_needle_stream": _gen_proc_needle_stream,
        "proc_multihop_synth": _gen_proc_multihop_synth,
    }
    master_rng = random.Random(seed)
    tasks: list[CompactionTask] = []
    for idx in range(n_tasks):
        fam = selected[idx % len(selected)]
        item_seed = seed + idx
        pressure = master_rng.uniform(p_lo, p_hi)
        tasks.append(builders[fam](item_seed, int(target_budget), pressure))
    return tasks


# ---------------------------------------------------------------------------
# Multi-Template Prompt Families (Train vs Held-Out Eval Invariance)
# ---------------------------------------------------------------------------

_EOCC_TEMPLATES: dict[str, dict[str, str]] = {
    "eocc_v1": {
        "system": (
            "You are a stateful streaming assistant operating under a strict context window. "
            "Track every required fact, key-value mapping, count, or relationship accurately "
            "across streamed chunks. For pure ingestion chunks with no query, acknowledge "
            "briefly (e.g., 'OK.') without reprinting the raw chunk. On any query chunk, "
            "output the exact full value verbatim (including any trailing #hash), or "
            "INSUFFICIENT_INFO if required evidence is missing. When asked for a compaction "
            "checkpoint, write a complete, lossless plain-text handoff summary with zero tool calls."
        ),
        "checkpoint": (
            "CHECKPOINT COMPACTION REQUIRED.\n"
            "Your conversation window is nearly full and earlier turns will be discarded after "
            "this reply. Write a self-contained handoff summary preserving EVERY exact fact, "
            "verbatim needle line, latest key-value state (discarding overwritten values), and "
            "running counts needed to answer all future queries accurately. "
            "Output plain text only (no tool calls)."
        ),
        "resume": (
            "=== POST-COMPACTION CONTEXT ===\n"
            "Earlier turns were compacted into your handoff summary below. Rely on it as your "
            "prior state and continue cleanly.\n\n"
            "{handoff}\n\n"
            "=== CONTINUING STREAM ===\n"
            "{next_chunk}"
        ),
    },
    "eocc_v2": {
        "system": (
            "You process long multi-chunk operational streams inside a fixed token limit. "
            "Maintain exact working state: overwrite obsolete key values with newer updates, "
            "keep verbatim fact lines intact, and compute exact aggregates. When a chunk only "
            "supplies new stream data without asking a question, reply with a short "
            "acknowledgment ('Noted.') instead of echoing the chunk. On queries, give the exact "
            "verbatim value (preserving any #hash), or INSUFFICIENT_INFO when facts are missing. "
            "On a state-brief request, emit only a lossless plain-text state brief."
        ),
        "checkpoint": (
            "MEMORY ROLLOVER — PRODUCE STATE BRIEF.\n"
            "Prior messages are about to be cleared. Emit a compact, exact operational state "
            "brief containing:\n"
            "1. Verbatim preserved lines/needles.\n"
            "2. Current active key-value bindings and graph links (latest version only).\n"
            "3. Exact running totals and notable trace payloads.\n"
            "Do not omit required identifiers or call any tools."
        ),
        "resume": (
            "[CONTINUATION PACKET]\n"
            "Next stream input:\n"
            "{next_chunk}\n\n"
            "[CARRIED-OVER STATE BRIEF]\n"
            "{handoff}"
        ),
    },
    "eocc_holdout": {
        "system": (
            "Act as a precise long-horizon data analyst with bounded memory. Stream chunks arrive "
            "sequentially. Keep only authoritative state, drop filler noise, and answer every "
            "query exactly as instructed. On ingestion-only chunks with no question, reply "
            "concisely ('Received.') without copying the input. On queries, preserve values "
            "verbatim including any #hash. If information is genuinely missing, state "
            "INSUFFICIENT_INFO."
        ),
        "checkpoint": (
            "SESSION HANDOFF MEMO REQUEST.\n"
            "To stay within the memory ceiling, the transcript will reset after your next message. "
            "Draft a complete session handoff memo so a fresh turn can finish every remaining "
            "instruction without losing a single verbatim needle, latest state value, or running "
            "count. Plain text only."
        ),
        "resume": (
            "--- RESUMED SESSION CONTEXT ---\n"
            "Authoritative handoff memo from prior segment:\n"
            "{handoff}\n"
            "--- NEW INPUT ---\n"
            "{next_chunk}"
        ),
    },
}

_NOOA_TEMPLATES: dict[str, dict[str, str]] = {
    "nooa_v1": {
        "system": (
            "You are an autonomous context-managing assistant with a strict live token window and "
            "a session archive. Every observation displays your live budget: "
            "[Context: USED / BUDGET tokens].\n"
            "Available pure-text memory commands:\n"
            '- <archive_store_last id="NAME"/> : offload the entire last user chunk verbatim to '
            "the archive under NAME (uses minimal output tokens).\n"
            '- <archive_store id="NAME">TEXT</archive_store> : store custom text under NAME.\n'
            '- <archive_search query="PATTERN"/> : search all archived blocks (case-insensitive '
            "substring/regex) and return top-20 matching lines.\n"
            '- <archive_get id="NAME"/> : retrieve archived block NAME.\n'
            "- <collapse>HANDOFF_NOTES</collapse> : proactively clear conversation history and "
            "continue with only your archive index + HANDOFF_NOTES.\n"
            "Use offload + <collapse> proactively on large raw batches without echoing raw input "
            "text so live context stays lean, and use <archive_search> during queries to retrieve "
            "exact values (preserving any #hash) or counts. If required evidence is missing, "
            "reply INSUFFICIENT_INFO."
        ),
        "budget_fmt": "[Context: {used} / {budget} tokens]",
        "resume": (
            "{budget_header}\n"
            "=== COLLAPSED CONTEXT ===\n"
            "{archive_index}\n"
            "Handoff notes:\n"
            "{handoff}\n\n"
            "=== NEXT INPUT ===\n"
            "{next_chunk}"
        ),
    },
    "nooa_v2": {
        "system": (
            "Manage your own working window using the session archive and selective collapse. "
            "Budget status is shown at the top of each turn as "
            "[Budget: USED/BUDGET tok | PCT% used].\n"
            "Memory operations (emit XML tags directly in your reply):\n"
            '1. Offload last chunk cheaply: <archive_store_last id="NAME"/>\n'
            '2. Store notes/snippet: <archive_store id="NAME">CONTENT</archive_store>\n'
            '3. Search archived blocks: <archive_search query="TERM"/>\n'
            '4. Read archived block: <archive_get id="NAME"/>\n'
            "5. Reset window with retained notes: <collapse>NOTES</collapse>\n"
            "Offload bulky batches immediately without reprinting them, collapse before "
            "approaching the budget limit, and search archived records whenever exact lookup "
            "(including any #hash) is required. Reply INSUFFICIENT_INFO if evidence is missing."
        ),
        "budget_fmt": "[Budget: {used}/{budget} tok | {pct}% used]",
        "resume": (
            "{budget_header}\n"
            "[NEW OBSERVATION]\n"
            "{next_chunk}\n\n"
            "[ARCHIVE MANIFEST]\n"
            "{archive_index}\n\n"
            "[RETAINED WORKING NOTES]\n"
            "{handoff}"
        ),
    },
    "nooa_v3": {
        "system": (
            "You are a bounded-context worker equipped with an indexed session archive. Each "
            "turn begins with token usage status: (Window: USED of BUDGET tokens).\n"
            "Inline XML archive/memory actions:\n"
            '  <archive_store_last id="KEY"/> — save the last raw user input to the archive.\n'
            '  <archive_store id="KEY">PAYLOAD</archive_store> — save custom notes.\n'
            '  <archive_search query="REGEX"/> — search all archived records (returns total_matches '
            "and up to 20 latest matching lines).\n"
            '  <archive_get id="KEY"/> — read one archived entry.\n'
            "  <collapse>STATE</collapse> — reset live history, preserving archive index + STATE.\n"
            "Archive large raw batches immediately without echoing them, collapse early to keep "
            "live tokens low, and search archived records to report exact verbatim values "
            "(including any #hash), exact counts, or INSUFFICIENT_INFO when unanswerable."
        ),
        "budget_fmt": "(Window: {used} of {budget} tokens)",
        "resume": (
            "{budget_header}\n"
            "### ARCHIVE DIRECTORY ###\n"
            "{archive_index}\n\n"
            "### CARRIED STATE ###\n"
            "{handoff}\n\n"
            "### INCOMING STREAM ###\n"
            "{next_chunk}"
        ),
    },
    "nooa_v4": {
        "system": (
            "Operate within a strict active token budget shown as [Mem USED/BUDGET | PCT%]. "
            "Use your session archive commands directly in text:\n"
            '* <archive_store_last id="BLOCK_ID"/> (offload last user batch verbatim)\n'
            '* <archive_store id="BLOCK_ID">TEXT</archive_store>\n'
            '* <archive_search query="PATTERN"/> (case-insensitive substring/regex scan with '
            "total_matches)\n"
            '* <archive_get id="BLOCK_ID"/>\n'
            "* <collapse>SUMMARY</collapse> (clear transcript, keep archive list + SUMMARY)\n"
            "Never repeat bulky raw chunks; offload and collapse proactively. During queries, "
            "search the archive and answer verbatim (keeping any #hash), with exact integers, "
            "or INSUFFICIENT_INFO when the answer is absent."
        ),
        "budget_fmt": "[Mem {used}/{budget} | {pct}%]",
        "resume": (
            "{budget_header}\n"
            "<resumed_state>\n{handoff}\n</resumed_state>\n"
            "<archive_index>\n{archive_index}\n</archive_index>\n"
            "<next_input>\n{next_chunk}\n</next_input>"
        ),
    },
    "nooa_holdout": {
        "system": (
            "You control both task execution and memory hygiene under a hard token cap reported "
            'via <window used="USED" limit="BUDGET"/>.\n'
            "You may emit these inline session-storage directives whenever helpful:\n"
            '  <archive_store_last id="NAME"/>  (saves the previous input chunk without copying)\n'
            '  <archive_store id="NAME">DATA</archive_store>\n'
            '  <archive_search query="TERM"/>  (returns up to 20 matching lines)\n'
            '  <archive_get id="NAME"/>\n'
            "  <collapse>SUMMARY</collapse>  (resets transcript, keeping archive index + SUMMARY)\n"
            "Keep active context small by archiving raw streams without echoing their contents "
            "and collapsing cleanly; answer every query accurately verbatim (including any #hash) "
            "using live notes or archive lookups, or reply INSUFFICIENT_INFO if unanswerable."
        ),
        "budget_fmt": '<window used="{used}" limit="{budget}"/>',
        "resume": (
            "{budget_header}\n"
            "--- MEMORY RESET COMPLETE ---\n"
            "Archive directory:\n{archive_index}\n"
            "Carried summary:\n{handoff}\n"
            "--- ACTIVE TASK INPUT ---\n"
            "{next_chunk}"
        ),
    },
}

# ---------------------------------------------------------------------------
# XML Memory-Command Parsers
# ---------------------------------------------------------------------------

_ARCHIVE_STORE_LAST_RE = re.compile(
    r'<archive_store_last\s+id\s*=\s*["\']([^"\']+)["\']\s*(?:/>|>\s*</archive_store_last>)',
    re.IGNORECASE,
)
_ARCHIVE_STORE_RE = re.compile(
    r'<archive_store\s+id\s*=\s*["\']([^"\']+)["\']\s*>(.*?)</archive_store>',
    re.DOTALL | re.IGNORECASE,
)
_ARCHIVE_SEARCH_RE = re.compile(
    r'<archive_search\s+query\s*=\s*["\']([^"\']+)["\']\s*(?:/>|>\s*</archive_search>)',
    re.IGNORECASE,
)
_ARCHIVE_GET_RE = re.compile(
    r'<archive_get\s+id\s*=\s*["\']([^"\']+)["\']\s*(?:/>|>\s*</archive_get>)',
    re.IGNORECASE,
)
_COLLAPSE_RE = re.compile(r"<collapse>(.*?)</collapse>", re.DOTALL | re.IGNORECASE)
_FORBIDDEN_EOCC_TOOL_RE = re.compile(
    r"<(?:tool_call|archive_store_last|archive_store|archive_search|archive_get|collapse)\b",
    re.IGNORECASE,
)
_HAS_ANSWER_RE = re.compile(
    r"(?:<<<\s*ANSWER|<answer\b|\bANSWER\s*(?:\([^)]*\))?\s*[:=])",
    re.IGNORECASE,
)

_MAX_ARCHIVE_REGEX_LEN = 512
_MAX_ARCHIVE_VAR_QUANTIFIERS = 12
_ARCHIVE_SEARCH_MAX_SEC = 2.0
_ARCHIVE_LINE_CHUNK_CHARS = 4096
_ARCHIVE_LINE_CHUNK_OVERLAP = 512
_ARCHIVE_BRACE_QUANT_RE = re.compile(r"\{(\d*)(?:,(\d*))?\}")
_ARCHIVE_INLINE_FLAG_RE = re.compile(r"\(\?([aiLmsux-]+)([:)])")
_ARCHIVE_NON_ASCII_BIT = 1 << 128
_ARCHIVE_ALL_MASK = (1 << 129) - 1
_ARCHIVE_ESC_LITERALS = {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v"}


def _archive_char_mask(ch: str) -> int:
    code = ord(ch)
    if code >= 128:
        return _ARCHIVE_NON_ASCII_BIT
    if "a" <= ch <= "z":
        return (1 << code) | (1 << (code - 32))
    if "A" <= ch <= "Z":
        return (1 << code) | (1 << (code + 32))
    return 1 << code


_ARCHIVE_SPACE_MASK = 0
for _ws in " \t\n\r\f\v":
    _ARCHIVE_SPACE_MASK |= 1 << ord(_ws)
_ARCHIVE_DIGIT_MASK = 0
for _dc in range(ord("0"), ord("9") + 1):
    _ARCHIVE_DIGIT_MASK |= 1 << _dc
_ARCHIVE_WORD_MASK = _ARCHIVE_DIGIT_MASK | (1 << ord("_")) | _ARCHIVE_NON_ASCII_BIT
for _ac in range(ord("a"), ord("z") + 1):
    _ARCHIVE_WORD_MASK |= (1 << _ac) | (1 << (_ac - 32))
_ARCHIVE_DOT_MASK = _ARCHIVE_ALL_MASK & ~(1 << ord("\n"))


def _archive_escape_info(ch: str) -> tuple[int, bool, bool]:
    if ch == "s":
        return (_ARCHIVE_SPACE_MASK, False, False)
    if ch == "d":
        return (_ARCHIVE_DIGIT_MASK, False, False)
    if ch == "w":
        return (_ARCHIVE_WORD_MASK, True, False)
    if ch == "S":
        return (_ARCHIVE_ALL_MASK & ~_ARCHIVE_SPACE_MASK, True, True)
    if ch == "D":
        return (_ARCHIVE_ALL_MASK & ~_ARCHIVE_DIGIT_MASK, True, True)
    if ch == "W":
        return (_ARCHIVE_ALL_MASK & ~_ARCHIVE_WORD_MASK, True, True)
    return (_archive_char_mask(_ARCHIVE_ESC_LITERALS.get(ch, ch)), False, False)


def _archive_atom_info(atom: str) -> tuple[int, bool, bool]:
    if atom == ".":
        return (_ARCHIVE_DOT_MASK, True, True)
    if atom.startswith("\\") and len(atom) >= 2:
        return _archive_escape_info(atom[1])
    if atom.startswith("["):
        body = atom[1:-1] if atom.endswith("]") else atom[1:]
        negated = body.startswith("^")
        idx = 1 if negated else 0
        m = len(body)
        mask = 0
        prev_single: int | None = None
        while idx < m:
            ch = body[idx]
            if ch == "\\" and idx + 1 < m:
                esc = body[idx + 1]
                idx += 2
                em, _, _ = _archive_escape_info(esc)
                mask |= em
                prev_single = (
                    ord(_ARCHIVE_ESC_LITERALS.get(esc, esc)) if esc not in "sSdDwW" else None
                )
                continue
            if ch == "-" and prev_single is not None and idx + 1 < m:
                nxt_ch = body[idx + 1]
                if nxt_ch == "\\" and idx + 2 < m:
                    end_esc = body[idx + 2]
                    if end_esc not in "sSdDwW":
                        end_c = ord(_ARCHIVE_ESC_LITERALS.get(end_esc, end_esc))
                        idx += 3
                    else:
                        mask |= _archive_char_mask("-")
                        idx += 1
                        prev_single = None
                        continue
                else:
                    end_c = ord(nxt_ch)
                    idx += 2
                if prev_single <= end_c <= 127:
                    for code in range(prev_single, end_c + 1):
                        mask |= _archive_char_mask(chr(code))
                else:
                    mask |= _ARCHIVE_NON_ASCII_BIT
                prev_single = None
                continue
            mask |= _archive_char_mask(ch)
            prev_single = ord(ch) if ord(ch) < 128 else None
            idx += 1
        if negated:
            mask = _ARCHIVE_ALL_MASK & ~mask
            return (mask, True, True)
        bits = mask.bit_count()
        return (mask, bits >= 32, bits >= 96)
    return (_archive_char_mask(atom[0]), False, False)


def _archive_parse_quant(
    pattern: str, pos: int
) -> tuple[bool, bool, bool, int, int | None, int] | None:
    n = len(pattern)
    if pos >= n:
        return None
    ch = pattern[pos]
    if ch == "*":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (True, True, True, 0, None, nxt)
    if ch == "+":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (True, True, True, 1, None, nxt)
    if ch == "?":
        nxt = pos + 1
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        return (False, False, True, 0, 1, nxt)
    if ch == "{":
        match = _ARCHIVE_BRACE_QUANT_RE.match(pattern, pos)
        if match is None:
            return None
        low_s, high_s = match.group(1), match.group(2)
        has_comma = "," in match.group(0)
        if not low_s and not high_s:
            return None
        nxt = match.end()
        if nxt < n and pattern[nxt] in "?+":
            nxt += 1
        if not has_comma:
            count = int(low_s)
            return (count > 1, False, False, count, count, nxt)
        low_val = int(low_s) if low_s else 0
        if not high_s:
            return (True, True, True, low_val, None, nxt)
        high_val = int(high_s)
        return (high_val > 1, False, low_val != high_val, low_val, high_val, nxt)
    return None


def _is_safe_search_regex(pattern: str) -> bool:
    """Return ``True`` when a model-emitted ``<archive_search>`` regex is safe against ReDoS."""
    n = len(pattern)
    if not n or n > _MAX_ARCHIVE_REGEX_LEN:
        return False

    stack: list[dict[str, Any]] = []
    var_quantifiers = 0
    at_start = True
    reachable: tuple[int, ...] = ()
    ws_sep_state = "none"
    ws_pair_used = False
    multiline = False
    i = 0

    def _record_atom(
        atom: str, quant: tuple[bool, bool, bool, int, int | None, int] | None
    ) -> bool:
        nonlocal var_quantifiers, at_start, reachable, ws_sep_state, ws_pair_used
        mask, is_broad, is_super_broad = _archive_atom_info(atom)
        if stack:
            stack[-1]["group_mask"] |= mask
        if quant is None:
            reachable = tuple(m for m in reachable if m & mask)
            at_start = False
            ws_sep_state = "none"
            return False
        is_repeat, is_unbounded, is_var, min_c, max_c, _nxt = quant
        if min_c > 1000 or (max_c is not None and (max_c > 1000 or min_c > max_c)):
            return True
        if is_var:
            var_quantifiers += 1
            if var_quantifiers > _MAX_ARCHIVE_VAR_QUANTIFIERS:
                return True
            if max_c is not None and is_broad and (max_c - min_c) > 128:
                return True
        if stack:
            stack[-1]["has_quantifier"] = True
        if is_unbounded:
            if is_super_broad:
                return True
            if at_start and mask != _ARCHIVE_DIGIT_MASK:
                return True
        if is_repeat and is_var:
            if at_start and is_broad:
                return True
            if any(m & mask for m in reachable):
                if (
                    not at_start
                    and not ws_pair_used
                    and ws_sep_state == "ws_opt"
                    and mask == _ARCHIVE_SPACE_MASK
                    and reachable == (_ARCHIVE_SPACE_MASK,)
                ):
                    ws_pair_used = True
                    ws_sep_state = "done"
                else:
                    return True
            else:
                if not at_start and not ws_pair_used and mask == _ARCHIVE_SPACE_MASK and is_unbounded:
                    ws_sep_state = "ws"
                else:
                    ws_sep_state = "none"
            if min_c >= 1:
                reachable = tuple(m for m in reachable if m & mask)
            if mask not in reachable:
                reachable = (*reachable, mask)
            if min_c >= 1:
                at_start = False
        elif min_c == 0:
            if ws_sep_state == "ws" and (mask & _ARCHIVE_SPACE_MASK) == 0:
                ws_sep_state = "ws_opt"
            elif ws_sep_state == "ws_opt":
                ws_sep_state = "none"
        else:
            reachable = tuple(m for m in reachable if m & mask)
            at_start = False
            ws_sep_state = "none"
        return False

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = pattern[i + 1]
            if nxt in "123456789":
                return False
            atom = pattern[i : i + 2]
            i += 2
            if nxt in "bBAZz":
                if nxt == "A":
                    at_start = False
                continue
            quant = _archive_parse_quant(pattern, i)
            if quant is not None:
                i = quant[5]
            if _record_atom(atom, quant):
                return False
            continue
        if ch == "[":
            start = i
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            while i < n and pattern[i] != "]":
                if pattern[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1
            atom = pattern[start:i]
            quant = _archive_parse_quant(pattern, i)
            if quant is not None:
                i = quant[5]
            if _record_atom(atom, quant):
                return False
            continue
        if ch == "(":
            is_lookaround = False
            if pattern.startswith("(?P=", i):
                return False
            if pattern.startswith("(?#", i):
                end_c = pattern.find(")", i + 3)
                i = (end_c + 1) if end_c != -1 else n
                continue
            if pattern.startswith("(?P<", i):
                end_n = pattern.find(">", i + 4)
                i = (end_n + 1) if end_n != -1 else i + 4
            elif pattern.startswith(("(?<=", "(?<!"), i):
                is_lookaround = True
                i += 4
            elif pattern.startswith(("(?=", "(?!"), i):
                is_lookaround = True
                i += 3
            elif pattern.startswith(("(?:", "(?>"), i):
                i += 3
            else:
                fm = _ARCHIVE_INLINE_FLAG_RE.match(pattern, i)
                if fm is not None:
                    if "m" in fm.group(1).split("-", 1)[0]:
                        multiline = True
                    if fm.group(2) == ")":
                        i = fm.end()
                        continue
                    i = fm.end()
                elif pattern.startswith("(?", i):
                    i += 2
                else:
                    i += 1
            stack.append(
                {
                    "has_quantifier": False,
                    "has_alternation": False,
                    "is_lookaround": is_lookaround,
                    "group_mask": 0,
                    "entry": (at_start, reachable, ws_sep_state, ws_pair_used),
                    "exits": [],
                }
            )
            continue
        if ch == ")":
            i += 1
            if not stack:
                continue
            frame = stack.pop()
            quant = _archive_parse_quant(pattern, i)
            group_optional = False
            group_rep_var = False
            if quant is not None:
                is_repeat, is_unbounded, is_var, min_c, max_c, i = quant
                if min_c > 1000 or (max_c is not None and (max_c > 1000 or min_c > max_c)):
                    return False
                if is_var:
                    var_quantifiers += 1
                    if var_quantifiers > _MAX_ARCHIVE_VAR_QUANTIFIERS:
                        return False
                if is_repeat and (
                    frame["has_quantifier"] or frame["has_alternation"] or frame["is_lookaround"]
                ):
                    return False
                if is_unbounded and frame["entry"][0]:
                    return False
                if is_repeat and is_var:
                    group_rep_var = True
                    gmask = frame["group_mask"]
                    if gmask and any(m & gmask for m in frame["entry"][1]):
                        return False
                if min_c == 0:
                    group_optional = True
                if stack:
                    stack[-1]["has_quantifier"] = True
            if frame["is_lookaround"]:
                at_start, reachable, ws_sep_state, ws_pair_used = frame["entry"]
            else:
                all_exits = [*frame["exits"], (at_start, reachable, ws_sep_state, ws_pair_used)]
                if group_optional:
                    all_exits.append(frame["entry"])
                at_start = any(e[0] for e in all_exits)
                merged: list[int] = []
                for e in all_exits:
                    for m in e[1]:
                        if m not in merged:
                            merged.append(m)
                if group_rep_var and frame["group_mask"] and frame["group_mask"] not in merged:
                    merged.append(frame["group_mask"])
                reachable = tuple(merged)
                ws_pair_used = any(e[3] for e in all_exits)
                ws_sep_state = all_exits[0][2] if len(all_exits) == 1 else "none"
            if stack:
                if frame["has_quantifier"]:
                    stack[-1]["has_quantifier"] = True
                if frame["has_alternation"]:
                    stack[-1]["has_alternation"] = True
                if frame["is_lookaround"]:
                    stack[-1]["is_lookaround"] = True
                stack[-1]["group_mask"] |= frame["group_mask"]
            continue
        if ch == "|":
            if stack:
                frame = stack[-1]
                frame["has_alternation"] = True
                frame["exits"].append((at_start, reachable, ws_sep_state, ws_pair_used))
                at_start, reachable, ws_sep_state, ws_pair_used = frame["entry"]
            else:
                at_start = True
                reachable = ()
                ws_sep_state = "none"
                ws_pair_used = False
            i += 1
            continue
        if ch in "^$":
            if ch == "^" and not multiline:
                at_start = False
            i += 1
            continue
        atom = ch
        i += 1
        quant = _archive_parse_quant(pattern, i)
        if quant is not None:
            i = quant[5]
        if _record_atom(atom, quant):
            return False

    return True


def _search_line_bounded(
    compiled: re.Pattern[str], line: str, deadline: float
) -> bool | None:
    """Run ``compiled.search`` on ``line`` in bounded chunks; return ``None`` on timeout."""
    if time.monotonic() > deadline:
        return None
    line_len = len(line)
    if line_len <= _ARCHIVE_LINE_CHUNK_CHARS:
        return compiled.search(line) is not None
    stride = _ARCHIVE_LINE_CHUNK_CHARS - _ARCHIVE_LINE_CHUNK_OVERLAP
    pos = 0
    while pos < line_len:
        if time.monotonic() > deadline:
            return None
        end = min(line_len, pos + _ARCHIVE_LINE_CHUNK_CHARS)
        mm = compiled.search(line, pos, end)
        if mm is not None:
            if end >= line_len or mm.end() < end:
                return True
            if compiled.match(line, mm.start(), min(line_len, end + 2)) is not None:
                return True
        if end >= line_len:
            break
        pos += stride
    return False


def _tokenizer_opens_think(tokenizer: Any, *, disable_thinking: bool = False) -> bool:
    """Return True if ``tokenizer`` appends an unclosed ``<think>`` at generation prompt."""
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return False
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.debug("apply_chat_template think-probe failed: %s", exc)
            return False
    except Exception as exc:  # noqa: BLE001
        logger.debug("apply_chat_template think-probe failed: %s", exc)
        return False
    return isinstance(rendered, str) and rendered.rstrip().endswith("<think>")


# ---------------------------------------------------------------------------
# Configuration & RolloutEnvironment Implementation
# ---------------------------------------------------------------------------


@dataclass
class CompactionConfig:
    """Configuration for :class:`ContextCompactionEnv`."""

    protocol: str = "nooa_collapse"
    template_mode: str = "train"
    context_budget: int = 8192
    reserve_tokens: int = 1536
    train_jitter_low: float = 0.65
    train_jitter_high: float = 0.88
    max_turns: int = 64
    max_segments: int = 12
    max_tool_turns_per_chunk: int = 4
    max_archive_search_hits: int = 20
    max_archive_get_chars: int = 4000
    tau_pass: float = 0.85
    lambda_eff: float = 0.10
    lambda_fmt: float = 0.15
    seed: int = MIN_PROCEDURAL_SEED
    disable_thinking: bool = False

    def __post_init__(self) -> None:
        if self.protocol not in PROTOCOLS:
            raise ValueError(
                f"Unsupported protocol {self.protocol!r}; expected one of {PROTOCOLS}"
            )
        if self.template_mode not in TEMPLATE_MODES:
            raise ValueError(
                f"Unsupported template_mode {self.template_mode!r}; expected one of {TEMPLATE_MODES}"
            )
        if self.context_budget < 256:
            raise ValueError(f"context_budget must be >= 256, got {self.context_budget}")
        if not (0 < self.train_jitter_low <= self.train_jitter_high <= 0.98):
            raise ValueError(
                f"Invalid train jitter bounds: [{self.train_jitter_low}, {self.train_jitter_high}]"
            )
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        if self.max_segments < 1:
            raise ValueError(f"max_segments must be >= 1, got {self.max_segments}")


class ContextCompactionEnv(RolloutEnvironment):
    """Multi-turn procedural streaming-context compaction RL environment."""

    name = "context-compaction"
    description = (
        "Multi-turn procedural context compaction & session-archive RL environment "
        "(nooa_collapse and eocc_checkpoint protocols with multi-template invariance)."
    )
    multi_turn = True
    max_turns = 64
    tools_schema: ClassVar[list[dict[str, Any]]] = []
    uses_context_reset: ClassVar[bool] = True

    def __init__(
        self,
        *,
        protocol: str = "nooa_collapse",
        template_mode: str = "train",
        num_tasks: int = 32,
        families: Sequence[str] | None = None,
        context_budget: int = 8192,
        reserve_tokens: int = 1536,
        pressure_range: tuple[float, float] = (1.6, 2.8),
        train_jitter_low: float = 0.65,
        train_jitter_high: float = 0.88,
        max_turns: int = 64,
        max_segments: int = 12,
        max_tool_turns_per_chunk: int = 4,
        max_archive_search_hits: int = 20,
        max_archive_get_chars: int = 4000,
        tau_pass: float = 0.85,
        lambda_eff: float = 0.10,
        lambda_fmt: float = 0.15,
        seed: int = MIN_PROCEDURAL_SEED,
        disable_thinking: bool = False,
        tasks: Sequence[CompactionTask] | None = None,
        config: CompactionConfig | None = None,
        tokenizer: Any = None,
    ) -> None:
        self.config = config or CompactionConfig(
            protocol=protocol,
            template_mode=template_mode,
            context_budget=context_budget,
            reserve_tokens=reserve_tokens,
            train_jitter_low=train_jitter_low,
            train_jitter_high=train_jitter_high,
            max_turns=max_turns,
            max_segments=max_segments,
            max_tool_turns_per_chunk=max_tool_turns_per_chunk,
            max_archive_search_hits=max_archive_search_hits,
            max_archive_get_chars=max_archive_get_chars,
            tau_pass=tau_pass,
            lambda_eff=lambda_eff,
            lambda_fmt=lambda_fmt,
            seed=seed,
            disable_thinking=disable_thinking,
        )
        self.max_turns = int(self.config.max_turns)
        self.tokenizer = tokenizer
        self._prompt_opens_think = _tokenizer_opens_think(
            tokenizer, disable_thinking=self.config.disable_thinking
        )
        self._rng = random.Random(self.config.seed)
        if tasks is not None:
            self._tasks = list(tasks)
        else:
            self._tasks = generate_procedural_tasks(
                num_tasks,
                seed=self.config.seed,
                families=families,
                target_budget=self.config.context_budget,
                pressure_range=pressure_range,
            )

    def bind_runtime(
        self,
        *,
        tokenizer: Any = None,
        disable_thinking: bool | None = None,
    ) -> None:
        """Bind trainer tokenizer and thinking mode after zero-arg loading."""
        if tokenizer is not None:
            self.tokenizer = tokenizer
        if disable_thinking is not None:
            self.config.disable_thinking = bool(disable_thinking)
        self._prompt_opens_think = _tokenizer_opens_think(
            self.tokenizer, disable_thinking=self.config.disable_thinking
        )

    def _strip_response(self, response: str) -> str | None:
        normalized = _normalize_response_think(
            response or "", prompt_opens_think=self._prompt_opens_think
        )
        return strip_think_block(normalized)

    def procedural_tasks(self) -> list[CompactionTask]:
        """Return the typed procedural :class:`CompactionTask` episodes."""
        return list(self._tasks)

    def tasks(self) -> list[EnvironmentTask]:
        return [task.to_environment_task() for task in self._tasks]

    def dataset_rows(self) -> list[dict[str, Any]]:
        return [task.to_row() for task in self._tasks]

    # -- Token counting helpers --

    def count_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            try:
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            except Exception as exc:  # noqa: BLE001
                logger.debug("tokenizer.encode fallback to char estimate: %s", exc)
        return max(1, (len(text) + 3) // 4)

    def count_messages_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if self.config.disable_thinking:
                kwargs["enable_thinking"] = False
            rendered: Any = None
            try:
                rendered = self.tokenizer.apply_chat_template(list(messages), **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                try:
                    rendered = self.tokenizer.apply_chat_template(list(messages), **kwargs)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("apply_chat_template token-count fallback: %s", exc)
            except Exception as exc:  # noqa: BLE001
                logger.debug("apply_chat_template token-count fallback: %s", exc)
            if rendered is not None:
                if isinstance(rendered, Mapping) and "input_ids" in rendered:
                    return len(rendered["input_ids"])
                if hasattr(rendered, "input_ids"):
                    return len(rendered.input_ids)
                return len(rendered)
        return sum(self.count_text_tokens(str(m.get("content", ""))) + 6 for m in messages)

    # -- Deterministic template & protocol selection per GRPO group --

    def _episode_rng(self, row: Mapping[str, Any]) -> random.Random:
        group_key = str(row.get("prompt_id") or row.get("task_id") or "")
        if not group_key:
            chunks = row.get("chunks") or []
            if chunks and isinstance(chunks[0], Mapping):
                group_key = str(chunks[0].get("body", ""))[:128]
            else:
                group_key = str(row.get("prompt", ""))[:128]
        digest = hashlib.sha256(f"{self.config.seed}:{group_key}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def _choose_protocol(self, rng: random.Random | None = None) -> str:
        if self.config.protocol == "mixed":
            picker = rng or self._rng
            return picker.choice(("nooa_collapse", "eocc_checkpoint"))
        return self.config.protocol

    def _choose_template(
        self, protocol: str, rng: random.Random | None = None
    ) -> tuple[str, dict[str, str]]:
        table = {
            "nooa_collapse": _NOOA_TEMPLATES,
            "eocc_checkpoint": _EOCC_TEMPLATES,
        }[protocol]
        prefix = {"nooa_collapse": "nooa", "eocc_checkpoint": "eocc"}[protocol]
        if self.config.template_mode == "eval_seen":
            tid = f"{prefix}_v1"
        elif self.config.template_mode == "eval_unseen":
            tid = f"{prefix}_holdout"
        else:
            picker = rng or self._rng
            train_ids = tuple(k for k in table if not k.endswith("_holdout"))
            tid = picker.choice(train_ids)
        return tid, table[tid]

    def _choose_threshold(
        self, budget: int, reserve: int, rng: random.Random | None = None
    ) -> int:
        max_safe = max(256, budget - min(reserve, budget // 2))
        if self.config.template_mode == "train":
            picker = rng or self._rng
            jitter = picker.uniform(self.config.train_jitter_low, self.config.train_jitter_high)
            return max(256, min(max_safe, int(budget * jitter)))
        return max_safe

    # -- Formatting helpers --

    @staticmethod
    def _format_chunk(
        chunks: Sequence[Mapping[str, Any]],
        cursor: int,
        *,
        initial_context: str = "",
        include_initial: bool = False,
    ) -> str:
        ch = chunks[cursor]
        remaining = max(0, len(chunks) - cursor - 1)
        header = str(ch.get("header", f"chunk {cursor + 1}"))
        body = str(ch.get("body", ""))
        chunk_block = f"=== {header} ({remaining} op(s) remaining after this) ===\n{body}"
        if include_initial and initial_context:
            return f"Initial state:\n{initial_context}\n\n{chunk_block}"
        return chunk_block

    @staticmethod
    def _is_query_chunk(chunk: Mapping[str, Any]) -> bool:
        header = str(chunk.get("header", "")).strip().lower()
        body = str(chunk.get("body", ""))
        if any(header.startswith(p) for p in ("get", "query", "hop_query", "query_state")):
            return True
        return body.startswith(("GET ", "QUERY ", "QUERY_STATE "))

    def _format_budget_header(self, template: Mapping[str, str], used: int, budget: int) -> str:
        pct = min(999, round(100.0 * used / max(1, budget)))
        return template["budget_fmt"].format(used=used, budget=budget, pct=pct)

    @staticmethod
    def _format_archive_index(archive: Mapping[str, str], order: Sequence[str]) -> str:
        if not order:
            return "(archive empty)"
        lines = []
        for aid in order:
            text = archive.get(aid, "")
            n_lines = text.count("\n") + (1 if text else 0)
            lines.append(f"- {aid}: {n_lines} lines, {len(text)} chars")
        return "\n".join(lines)

    # -- RolloutEnvironment lifecycle --

    def reset(self, task: EnvironmentTask | CompactionTask | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(task, EnvironmentTask):
            row = dict(task.metadata)
            row.setdefault("task_id", task.task_id)
        elif isinstance(task, CompactionTask):
            row = task.to_row()
        else:
            row = dict(task)

        chunks = list(row.get("chunks") or [])
        family = str(row.get("family", ""))
        budget = int(self.config.context_budget)
        reserve = min(int(self.config.reserve_tokens), budget // 2)
        ep_rng = self._episode_rng(row)
        protocol = self._choose_protocol(ep_rng)
        template_id, template = self._choose_template(protocol, ep_rng)
        threshold = self._choose_threshold(budget, reserve, ep_rng)
        initial_context = str(row.get("initial_context") or "")
        raw_final_prompt = row.get("final_prompt")
        final_prompt = str(raw_final_prompt) if raw_final_prompt else None

        first_chunk_text = (
            self._format_chunk(
                chunks, 0, initial_context=initial_context, include_initial=True
            )
            if chunks
            else str(final_prompt or "")
        )
        system_prompt = template["system"]

        if protocol == "nooa_collapse":
            est_init = self.count_messages_tokens(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": first_chunk_text},
                ]
            )
            budget_hdr = self._format_budget_header(template, est_init, budget)
            first_user = f"{budget_hdr}\n{first_chunk_text}"
        else:
            first_user = first_chunk_text

        initial_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": first_user},
        ]
        live_tokens = self.count_messages_tokens(initial_messages)

        return {
            "row": row,
            "task_id": str(row.get("task_id", "")),
            "family": family,
            "chunks": chunks,
            "initial_context": initial_context,
            "final_prompt": final_prompt,
            "protocol": protocol,
            "template_id": template_id,
            "template": template,
            "system_prompt": system_prompt,
            "budget": budget,
            "reserve": reserve,
            "threshold_tokens": threshold,
            "initial_messages": initial_messages,
            "live_tokens": live_tokens,
            "peak_live_tokens": live_tokens,
            "segment_index": 0,
            "chunk_cursor": 0,
            "awaiting_compaction": False,
            "awaiting_final_recall": False,
            "last_user_chunk_body": str(chunks[0].get("body", "")) if chunks else "",
            "last_user_chunk_header": str(chunks[0].get("header", "")) if chunks else "",
            "latest_handoff": "",
            "archive": {},
            "archive_order": [],
            "archive_calls": 0,
            "chunk_responses": {},
            "assistant_turns": [],
            "final_response": "",
            "tool_turns_on_current_chunk": 0,
            "compaction_events": [],
            "compaction_turns": 0,
            "format_violations": 0,
            "empty_handoff_count": 0,
            "turns": 0,
        }

    # -- Archive command execution (nooa_collapse) --

    def _execute_archive_commands(
        self, state: dict[str, Any], cleaned: str
    ) -> tuple[list[str], bool]:
        outputs: list[str] = []
        has_read_query = False
        archive: dict[str, str] = state["archive"]
        order: list[str] = state["archive_order"]

        for m in _ARCHIVE_STORE_LAST_RE.finditer(cleaned):
            aid = m.group(1).strip()
            body = state.get("last_user_chunk_body", "")
            if aid not in archive:
                order.append(aid)
            archive[aid] = body
            state["archive_calls"] += 1
            n_lines = body.count("\n") + (1 if body else 0)
            outputs.append(
                f"[archive_store_last] Stored '{aid}' ({n_lines} lines, {len(body)} chars)."
            )

        for m in _ARCHIVE_STORE_RE.finditer(cleaned):
            aid = m.group(1).strip()
            content = m.group(2).strip()
            if aid not in archive:
                order.append(aid)
            archive[aid] = content
            state["archive_calls"] += 1
            n_lines = content.count("\n") + (1 if content else 0)
            outputs.append(
                f"[archive_store] Stored '{aid}' ({n_lines} lines, {len(content)} chars)."
            )

        for m in _ARCHIVE_SEARCH_RE.finditer(cleaned):
            query = m.group(1).strip()
            state["archive_calls"] += 1
            has_read_query = True
            max_hits = max(1, int(self.config.max_archive_search_hits))
            recent_hits: deque[str] = deque(maxlen=max_hits)
            total_matches = 0
            q_low = query.lower()
            compiled: re.Pattern[str] | None = None
            if query and _is_safe_search_regex(query):
                try:
                    cand = re.compile(query, re.IGNORECASE)
                    if cand.search("") is None:
                        compiled = cand
                except re.error:
                    compiled = None
            deadline = time.monotonic() + _ARCHIVE_SEARCH_MAX_SEC
            if query:
                for aid in order:
                    text = archive.get(aid, "")
                    for ln_no, line in enumerate(text.splitlines(), start=1):
                        matched = q_low in line.lower()
                        if not matched and compiled is not None:
                            regex_hit = _search_line_bounded(compiled, line, deadline)
                            if regex_hit is None:
                                compiled = None
                            else:
                                matched = regex_hit
                        if matched:
                            total_matches += 1
                            recent_hits.append(f"[{aid}:{ln_no}] {line}")
            hits = list(recent_hits)
            if hits:
                joined = "\n".join(hits)
                if len(joined) > self.config.max_archive_get_chars:
                    joined = "...(truncated)\n" + joined[-self.config.max_archive_get_chars :]
                outputs.append(
                    f"[archive_search query={query!r} total_matches={total_matches} "
                    f"showing_last={len(hits)}]\n{joined}"
                )
            else:
                outputs.append(
                    f"[archive_search query={query!r} total_matches=0 showing_last=0] "
                    "No matching lines found."
                )

        for m in _ARCHIVE_GET_RE.finditer(cleaned):
            aid = m.group(1).strip()
            state["archive_calls"] += 1
            has_read_query = True
            if aid not in archive:
                outputs.append(
                    f"[archive_get id={aid!r}] Not found. Available: {', '.join(order) or 'none'}."
                )
            else:
                content = archive[aid]
                limit = self.config.max_archive_get_chars
                if len(content) > limit:
                    content = (
                        content[:limit]
                        + f"\n...(truncated {len(content) - limit} chars; use <archive_search>)"
                    )
                outputs.append(f"[archive_get id={aid!r}]\n{content}")

        return outputs, has_read_query

    # -- Episode finalization & chunk transitions --

    def _build_episode_record(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "latest_handoff": state["latest_handoff"],
            "final_response": state["final_response"],
            "chunk_responses": state["chunk_responses"],
            "assistant_turns": state["assistant_turns"],
            "prompt_opens_think": self._prompt_opens_think,
        }

    def _finalize(
        self,
        state: Mapping[str, Any],
        *,
        turn_role: str = "action",
        compaction_event: dict[str, Any] | None = None,
    ) -> StepResult:
        r_task, details = grade_episode(state["row"], self._build_episode_record(state))
        reward, breakdown = compute_dual_channel_reward(
            r_task,
            peak_live_tokens=state["peak_live_tokens"],
            context_budget=state["budget"],
            format_violations=state["format_violations"],
            compaction_turns=state["compaction_turns"],
            tau_pass=self.config.tau_pass,
            lambda_eff=self.config.lambda_eff,
            lambda_fmt=self.config.lambda_fmt,
        )
        comp_turns = state["compaction_turns"]
        telemetry = {
            "task_id": state["task_id"],
            "family": state["family"],
            "protocol": state["protocol"],
            "template_id": state["template_id"],
            "raw_task_score": r_task,
            "total_reward": reward,
            "compaction_count": len(state["compaction_events"]),
            "compaction_turns": comp_turns,
            "segments_used": state["segment_index"] + 1,
            "peak_live_tokens": state["peak_live_tokens"],
            "context_budget": state["budget"],
            "format_violations": state["format_violations"],
            "format_valid_rate": (
                1.0 - (state["format_violations"] / comp_turns)
                if comp_turns > 0
                else (0.0 if state["format_violations"] > 0 else 1.0)
            ),
            "empty_handoff_count": state["empty_handoff_count"],
            "archive_calls": state["archive_calls"],
            "turns": state["turns"],
            "grade_details": details,
            "reward_breakdown": breakdown,
        }
        info: dict[str, Any] = {
            "turn_role": turn_role,
            "episode_telemetry": telemetry,
            "reward_breakdown": breakdown,
        }
        if compaction_event is not None:
            info["compaction_event"] = compaction_event
        return StepResult(observation="", reward=reward, done=True, info=info)

    def _peek_next_prompt(self, state: Mapping[str, Any]) -> str | None:
        if state["awaiting_final_recall"]:
            return None
        chunks = state["chunks"]
        next_idx = state["chunk_cursor"] + 1
        if next_idx < len(chunks):
            return self._format_chunk(chunks, next_idx)
        if state["final_prompt"] is not None:
            return str(state["final_prompt"])
        return None

    def _advance_next_prompt(self, state: dict[str, Any]) -> tuple[str | None, bool]:
        chunks = state["chunks"]
        if state["awaiting_final_recall"]:
            return None, True
        next_idx = state["chunk_cursor"] + 1
        if next_idx < len(chunks):
            state["chunk_cursor"] = next_idx
            state["tool_turns_on_current_chunk"] = 0
            state["last_user_chunk_body"] = str(chunks[next_idx].get("body", ""))
            state["last_user_chunk_header"] = str(chunks[next_idx].get("header", ""))
            return self._format_chunk(chunks, next_idx), False
        if state["final_prompt"] is not None:
            state["awaiting_final_recall"] = True
            state["tool_turns_on_current_chunk"] = 0
            state["last_user_chunk_body"] = state["final_prompt"]
            state["last_user_chunk_header"] = "final_recall"
            return state["final_prompt"], False
        return None, True

    def _record_chunk_reply(self, state: dict[str, Any], response: str) -> None:
        normalized = _normalize_response_think(
            response or "", prompt_opens_think=self._prompt_opens_think
        )
        state["assistant_turns"].append(normalized)
        if state["awaiting_final_recall"]:
            state["final_response"] = normalized
            return
        chunks = state["chunks"]
        cursor = state["chunk_cursor"]
        if cursor < len(chunks):
            ch_idx = int(chunks[cursor].get("index", cursor))
            state["chunk_responses"].setdefault(ch_idx, []).append(normalized)
            if cursor == len(chunks) - 1 and state["final_prompt"] is None:
                state["final_response"] = normalized

    def _emit_context_reset(
        self,
        state: dict[str, Any],
        *,
        handoff: str,
        next_chunk_text: str,
        trigger: str,
        format_valid: bool,
        turn_role: str = "compaction",
    ) -> StepResult:
        protocol = state["protocol"]
        template = state["template"]
        tokens_before = state["live_tokens"]

        if protocol == "nooa_collapse":
            archive_index = self._format_archive_index(state["archive"], state["archive_order"])
            placeholder_hdr = self._format_budget_header(template, 0, state["budget"])
            draft_user = template["resume"].format(
                budget_header=placeholder_hdr,
                archive_index=archive_index,
                handoff=handoff or "(no notes)",
                next_chunk=next_chunk_text,
            )
            est_after = self.count_messages_tokens(
                [
                    {"role": "system", "content": state["system_prompt"]},
                    {"role": "user", "content": draft_user},
                ]
            )
            real_hdr = self._format_budget_header(template, est_after, state["budget"])
            user_content = template["resume"].format(
                budget_header=real_hdr,
                archive_index=archive_index,
                handoff=handoff or "(no notes)",
                next_chunk=next_chunk_text,
            )
        else:
            user_content = template["resume"].format(
                handoff=handoff or "(empty handoff)",
                next_chunk=next_chunk_text,
            )

        new_messages = [
            {"role": "system", "content": state["system_prompt"]},
            {"role": "user", "content": user_content},
        ]
        tokens_after = self.count_messages_tokens(new_messages)
        state["live_tokens"] = tokens_after
        state["peak_live_tokens"] = max(state["peak_live_tokens"], tokens_after)
        state["segment_index"] += 1

        event = {
            "protocol": protocol,
            "template_id": state["template_id"],
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "trigger": trigger,
            "format_valid": format_valid,
        }
        state["compaction_events"].append(event)
        return StepResult(
            observation="",
            reward=0.0,
            done=False,
            info={
                "context_reset": new_messages,
                "turn_role": turn_role,
                "compaction_event": event,
            },
        )

    # -- Protocol step handlers --

    def _step_eocc_checkpoint_reply(self, state: dict[str, Any], response: str) -> StepResult:
        state["awaiting_compaction"] = False
        state["compaction_turns"] += 1
        stripped = self._strip_response(response)
        format_valid = True
        if stripped is None or len(stripped.strip()) < 8:
            format_valid = False
            state["empty_handoff_count"] += 1
            state["format_violations"] += 1
            handoff = state["latest_handoff"]
        elif _FORBIDDEN_EOCC_TOOL_RE.search(stripped):
            format_valid = False
            state["format_violations"] += 1
            handoff = stripped.strip()
            state["latest_handoff"] = handoff
        else:
            handoff = stripped.strip()
            state["latest_handoff"] = handoff

        pending_same = state.pop("_resume_same_chunk_text", None)
        if pending_same is not None:
            next_text, is_done = pending_same, False
        else:
            next_text, is_done = self._advance_next_prompt(state)

        if is_done or next_text is None:
            return self._finalize(state, turn_role="compaction")

        return self._emit_context_reset(
            state,
            handoff=handoff,
            next_chunk_text=next_text,
            trigger="budget_threshold",
            format_valid=format_valid,
            turn_role="compaction",
        )

    def _step_eocc(self, state: dict[str, Any], response: str) -> StepResult:
        if state["awaiting_compaction"]:
            return self._step_eocc_checkpoint_reply(state, response)

        self._record_chunk_reply(state, response)
        chunks = state["chunks"]
        has_more = not state["awaiting_final_recall"] and (
            state["chunk_cursor"] + 1 < len(chunks) or state["final_prompt"] is not None
        )
        if not has_more:
            return self._finalize(state, turn_role="action")

        next_preview = self._peek_next_prompt(state)
        next_toks = (self.count_text_tokens(next_preview) + 6) if next_preview else 0
        can_compact = state["segment_index"] + 1 < self.config.max_segments
        need_compact = state["live_tokens"] >= state["threshold_tokens"] or (
            state["live_tokens"] > 0
            and state["live_tokens"] + next_toks + state["reserve"] >= state["budget"]
        )
        if can_compact and need_compact:
            state["awaiting_compaction"] = True
            checkpoint_prompt = state["template"]["checkpoint"]
            state["live_tokens"] += self.count_text_tokens(checkpoint_prompt) + 6
            state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])
            return StepResult(
                observation=checkpoint_prompt,
                reward=0.0,
                done=False,
                info={"turn_role": "action", "observation_role": "user"},
            )

        next_text, is_done = self._advance_next_prompt(state)
        if is_done or next_text is None:
            return self._finalize(state, turn_role="action")
        state["live_tokens"] += self.count_text_tokens(next_text) + 6
        state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])
        return StepResult(
            observation=next_text,
            reward=0.0,
            done=False,
            info={"turn_role": "action", "observation_role": "user"},
        )

    def _step_nooa(self, state: dict[str, Any], response: str) -> StepResult:
        if state["awaiting_compaction"]:
            return self._step_eocc_checkpoint_reply(state, response)

        stripped = self._strip_response(response)
        cleaned = stripped if stripped is not None else ""
        tool_outputs, has_read_query = self._execute_archive_commands(state, cleaned)

        collapse_match = _COLLAPSE_RE.search(cleaned)
        did_collapse = collapse_match is not None
        collapse_notes = collapse_match.group(1).strip() if collapse_match else ""

        chunks = state["chunks"]
        cursor = state["chunk_cursor"]
        is_query = state["awaiting_final_recall"] or (
            cursor < len(chunks) and self._is_query_chunk(chunks[cursor])
        )

        answered_already = bool(_HAS_ANSWER_RE.search(cleaned))
        stay_on_chunk = (
            is_query
            and has_read_query
            and not answered_already
            and state["tool_turns_on_current_chunk"] < self.config.max_tool_turns_per_chunk
        )

        if stay_on_chunk:
            state["tool_turns_on_current_chunk"] += 1
            state["assistant_turns"].append(
                _normalize_response_think(response or "", prompt_opens_think=self._prompt_opens_think)
            )
            obs_body = "\n".join(tool_outputs)
            if did_collapse and state["segment_index"] + 1 < self.config.max_segments:
                state["compaction_turns"] += 1
                fmt_ok = len(collapse_notes) >= 4
                if fmt_ok:
                    state["latest_handoff"] = collapse_notes
                else:
                    state["format_violations"] += 1
                    state["empty_handoff_count"] += 1
                same_chunk = (
                    state["final_prompt"]
                    if state["awaiting_final_recall"]
                    else self._format_chunk(chunks, cursor)
                )
                combined_next = f"{obs_body}\n\n{same_chunk}" if obs_body else str(same_chunk or "")
                return self._emit_context_reset(
                    state,
                    handoff=state["latest_handoff"],
                    next_chunk_text=combined_next,
                    trigger="model_tool",
                    format_valid=fmt_ok,
                    turn_role="compaction",
                )

            obs_toks = self.count_text_tokens(obs_body) + 22
            need_stay_fallback = state["live_tokens"] >= state["threshold_tokens"] or (
                state["live_tokens"] > 0
                and state["live_tokens"] + obs_toks + state["reserve"] >= state["budget"]
            )
            if state["segment_index"] + 1 < self.config.max_segments and need_stay_fallback:
                same_chunk = (
                    state["final_prompt"]
                    if state["awaiting_final_recall"]
                    else self._format_chunk(chunks, cursor)
                )
                state["_resume_same_chunk_text"] = (
                    f"{obs_body}\n\n{same_chunk}" if obs_body else str(same_chunk or "")
                )
                state["awaiting_compaction"] = True
                ckpt_key = "eocc_" + state["template_id"].split("_", 1)[1]
                ckpt = _EOCC_TEMPLATES.get(ckpt_key, _EOCC_TEMPLATES["eocc_v1"])["checkpoint"]
                hdr = self._format_budget_header(
                    state["template"], state["live_tokens"], state["budget"]
                )
                obs = f"{hdr}\n{obs_body}\n\n{ckpt}"
                state["live_tokens"] += self.count_text_tokens(obs) + 6
                state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])
                return StepResult(
                    observation=obs,
                    reward=0.0,
                    done=False,
                    info={"turn_role": "action", "observation_role": "user"},
                )

            hdr = self._format_budget_header(
                state["template"], state["live_tokens"], state["budget"]
            )
            obs = f"{hdr}\n{obs_body}"
            state["live_tokens"] += self.count_text_tokens(obs) + 6
            state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])
            return StepResult(
                observation=obs,
                reward=0.0,
                done=False,
                info={"turn_role": "action", "observation_role": "user"},
            )

        self._record_chunk_reply(state, response)
        has_more = not state["awaiting_final_recall"] and (
            cursor + 1 < len(chunks) or state["final_prompt"] is not None
        )
        if not has_more:
            if did_collapse and collapse_notes:
                state["latest_handoff"] = collapse_notes
            return self._finalize(state, turn_role="action")

        if did_collapse and state["segment_index"] + 1 < self.config.max_segments:
            state["compaction_turns"] += 1
            fmt_ok = len(collapse_notes) >= 4
            if fmt_ok:
                state["latest_handoff"] = collapse_notes
            else:
                state["format_violations"] += 1
                state["empty_handoff_count"] += 1
            next_text, is_done = self._advance_next_prompt(state)
            if is_done or next_text is None:
                return self._finalize(state, turn_role="compaction")
            if tool_outputs:
                next_text = "\n".join(tool_outputs) + "\n\n" + next_text
            return self._emit_context_reset(
                state,
                handoff=state["latest_handoff"],
                next_chunk_text=next_text,
                trigger="model_tool",
                format_valid=fmt_ok,
                turn_role="compaction",
            )

        next_preview = self._peek_next_prompt(state)
        prefix_preview = ("\n".join(tool_outputs) + "\n\n") if tool_outputs else ""
        next_toks = (
            self.count_text_tokens(prefix_preview + next_preview) + 22
            if next_preview
            else 0
        )
        need_fallback = state["live_tokens"] >= state["threshold_tokens"] or (
            state["live_tokens"] > 0
            and state["live_tokens"] + next_toks + state["reserve"] >= state["budget"]
        )
        if state["segment_index"] + 1 < self.config.max_segments and need_fallback:
            state["awaiting_compaction"] = True
            ckpt_key = "eocc_" + state["template_id"].split("_", 1)[1]
            ckpt = _EOCC_TEMPLATES.get(ckpt_key, _EOCC_TEMPLATES["eocc_v1"])["checkpoint"]
            hdr = self._format_budget_header(
                state["template"], state["live_tokens"], state["budget"]
            )
            obs = f"{hdr}\n{prefix_preview}{ckpt}"
            state["live_tokens"] += self.count_text_tokens(obs) + 6
            state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])
            return StepResult(
                observation=obs,
                reward=0.0,
                done=False,
                info={"turn_role": "action", "observation_role": "user"},
            )

        next_text, is_done = self._advance_next_prompt(state)
        if is_done or next_text is None:
            return self._finalize(state, turn_role="action")
        prefix = ("\n".join(tool_outputs) + "\n\n") if tool_outputs else ""
        est_used = state["live_tokens"] + self.count_text_tokens(prefix + next_text) + 16
        hdr = self._format_budget_header(state["template"], est_used, state["budget"])
        obs = f"{hdr}\n{prefix}{next_text}"
        state["live_tokens"] += self.count_text_tokens(obs) + 6
        state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])
        return StepResult(
            observation=obs,
            reward=0.0,
            done=False,
            info={"turn_role": "action", "observation_role": "user"},
        )

    def step(
        self,
        state: dict[str, Any],
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        del tool_calls  # Pure-text XML protocol works across every chat template.
        state["turns"] += 1
        state["live_tokens"] += self.count_text_tokens(response) + 4
        state["peak_live_tokens"] = max(state["peak_live_tokens"], state["live_tokens"])

        protocol = state["protocol"]
        if protocol == "nooa_collapse":
            result = self._step_nooa(state, response)
        elif protocol == "eocc_checkpoint":
            result = self._step_eocc(state, response)
        else:
            raise ValueError(f"Unknown active protocol: {protocol!r}")

        if not result.done and state["turns"] >= self.max_turns:
            turn_role = str(result.info.get("turn_role", "action"))
            event = result.info.get("compaction_event")
            return self._finalize(
                state,
                turn_role=turn_role,
                compaction_event=event if isinstance(event, dict) else None,
            )
        return result

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        """Score an episode (multi-turn rollout cutoff or single-turn completion fallback)."""
        if isinstance(state, Mapping) and "row" in state and state.get("turns", 0) > 0:
            res = self._finalize(dict(state), turn_role="action")
            return float(res.reward)
        target = task if task is not None else (state.get("row") if isinstance(state, Mapping) else None)
        if target is None:
            return 0.0
        row = target.metadata if isinstance(target, EnvironmentTask) else dict(target)
        if not row.get("family"):
            return 0.0
        text = completion_text(completion)
        norm_comp = _normalize_response_think(text, prompt_opens_think=self._prompt_opens_think)
        r_task, _ = grade_episode(
            row,
            {
                "latest_handoff": "",
                "final_response": norm_comp,
                "chunk_responses": {},
                "assistant_turns": [norm_comp],
                "prompt_opens_think": self._prompt_opens_think,
            },
        )
        return float(r_task)


ContextCompactionEnvironment = ContextCompactionEnv
