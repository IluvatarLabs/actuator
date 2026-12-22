"""Reusable calibration dataset preparation for quantization backends.

Shared by GGUF (``llama-imatrix``), ``llm-compressor``, and ``mlx-lm``. Apache-2.0, zero
top-level ``torch`` or ``transformers`` imports.

Three modes:

* ``full``: renders conversation, prompt-completion, preference, or text rows intact.
* ``assistant-dense``: preserves the complete multi-turn conversation structure (system, user,
  assistant, and tool calls) so attention and positional activations stay in-distribution, while
  compacting oversized ``tool``/``function`` outputs above ``tool_max_chars`` and optionally
  blending with general-domain anchors (``mix``).
* ``assistant-masked``: runs lazy PyTorch forward pre-hooks on mapped linear layers, accumulating
  activation energy strictly over assistant response tokens (``loss_mask == 1``), and writes a
  standard ``imatrix.gguf`` readable by ``llama-quantize``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import struct
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "BUILTIN_GENERAL_ANCHORS",
    "CALIBRATION_MODES",
    "DEFAULT_CALIBRATION_LIMIT",
    "DEFAULT_CALIBRATION_MIX",
    "DEFAULT_GENERAL_CALIBRATION_TEXTS",
    "DEFAULT_TOOL_MAX_CHARS",
    "CalibrationBundle",
    "assert_disjoint_files",
    "assistant_token_mask",
    "compact_row_for_assistant_dense",
    "compact_tool_text",
    "extract_row_text",
    "load_calibration_rows",
    "map_hf_linear_to_gguf_name",
    "prepare_calibration_rows",
    "prepare_calibration_texts",
    "read_corpus_texts",
    "render_row_text",
    "row_content_hash",
    "write_imatrix_gguf",
    "write_masked_imatrix",
]

CALIBRATION_MODES: tuple[str, ...] = ("full", "assistant-dense", "assistant-masked")
DEFAULT_CALIBRATION_LIMIT = 512
DEFAULT_TOOL_MAX_CHARS = 600
DEFAULT_CALIBRATION_MIX = 0.3

_TOOL_ROLES = frozenset({"tool", "function", "observation"})
_ANSWER_FIELDS = {
    "prompt-completion": "completion",
    "unpaired-preference": "completion",
    "preference": "chosen",
}
_CONTENT_KEYS = ("text", "messages", "prompt", "completion", "chosen", "rejected")

# Diverse general-domain prompts and passages embedded in stdlib so calibration anchor mixing works
# deterministically with zero network access.
BUILTIN_GENERAL_ANCHORS: tuple[str, ...] = (
    (
        "Explain the difference between a process and a thread in an operating system, "
        "focusing on memory isolation, context-switch cost, and failure modes."
    ),
    (
        "Write a Python function that merges overlapping half-open integer intervals [start, "
        "end) in O(n log n) time and returns them in sorted order."
    ),
    (
        "Given a PostgreSQL table orders(id, customer_id, created_at, total_cents), write a "
        "query returning the top 5 customers by spend over the last 30 days."
    ),
    (
        "Summarize why floating-point addition is not associative in IEEE 754 arithmetic, "
        "and give a concrete three-number example where (a + b) + c != a + (b + c)."
    ),
    (
        "Convert the following informal specification into a strict JSON Schema draft "
        "2020-12 object with required fields id (string), tags (array of unique strings), "
        "and priority (1 to 5)."
    ),
    (
        "Describe how TCP congestion control transitions between slow start, congestion "
        "avoidance, and fast recovery when a duplicate acknowledgment threshold is reached."
    ),
    (
        "Solve the system of linear equations: 3x + 2y = 16 and 5x - 4y = 12. Show each "
        "algebraic elimination step clearly and verify the solution by substitution."
    ),
    (
        "Compare B-trees and log-structured merge-trees for write-heavy workloads, covering "
        "write amplification, read amplification, and compaction overhead."
    ),
    (
        "Write a shell one-liner using standard POSIX tools to count the frequency of each "
        "HTTP status code in column 9 of an access log and print the 10 most common codes."
    ),
    (
        "Explain how hash tables handle collisions with open addressing versus separate "
        "chaining, including how load factor affects probe length and cache locality."
    ),
    (
        "A bakery sells loaves for $4 and rolls for $1.50. A customer buys 14 items for "
        "$33.50. How many loaves and how many rolls did the customer buy?"
    ),
    (
        "Outline the key differences between symmetric authenticated encryption (AES-GCM) "
        "and asymmetric key exchange (X25519) during a TLS handshake."
    ),
    (
        "Refactor a recursive Fibonacci implementation into an iterative constant-space loop "
        "and explain why memoization changes the time complexity from exponential to linear."
    ),
    (
        "Explain what causes deadlocks in concurrent programs using the four Coffman "
        "conditions, and describe how lock ordering breaks circular wait."
    ),
    (
        "Describe the role of attention masks and positional encodings in decoder-only "
        "transformers during both prefill and autoregressive token generation."
    ),
    (
        "Write a concise incident postmortem template with sections for timeline, root "
        "cause, customer impact, contributing factors, and concrete follow-up actions."
    ),
    (
        "Explain why database indexes speed up selective range scans yet can slow down bulk "
        "inserts and updates on wide tables."
    ),
    (
        "Given an array of daily temperatures, return an array where each element states how "
        "many days until a warmer temperature occurs, using a monotonic stack in linear time."
    ),
    (
        "Compare REST and gRPC for internal microservice communication across payload "
        "serialization, streaming semantics, schema evolution, and browser compatibility."
    ),
    (
        "Explain Bayes' theorem with a medical screening example where disease prevalence is "
        "1%, sensitivity is 95%, and the false-positive rate is 5%."
    ),
    (
        "Write a small state machine in Python for parsing quoted CSV fields that may "
        "contain embedded commas and escaped double quotes."
    ),
    (
        "Describe how garbage collection distinguishes generational copying collectors from "
        "concurrent mark-and-sweep collectors and their pause-time trade-offs."
    ),
    (
        "Explain the CAP theorem and why network partitions force distributed databases to "
        "trade linearizability against availability during a split."
    ),
    (
        "Draft a clear commit message and changelog note for a bug fix that prevents "
        "duplicate webhook deliveries when an upstream retry races with an in-flight worker."
    ),
)

DEFAULT_GENERAL_CALIBRATION_TEXTS: tuple[str, ...] = BUILTIN_GENERAL_ANCHORS

_ASSISTANT_TAG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"<\|im_start\|>\s*assistant\b[^\n]*\n(.*?)(?=<\|im_end\|>|<\|im_start\|>|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>\s*(.*?)(?=<\|eot_id\|>|<\|start_header_id\|>|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<start_of_turn>\s*model\b[^\n]*\n(.*?)(?=<end_of_turn>|<start_of_turn>|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\n)(?:###\s*)?Assistant:\s*(.*?)(?=\n(?:###\s*)?(?:User|Human|System|Tool):|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
)
_TOOL_RESPONSE_STRIP_RE = re.compile(
    r"<tool_response>.*?</tool_response>|<\|im_start\|>\s*tool\b.*?(?=<\|im_end\|>|\Z)",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class CalibrationBundle:
    """Prepared calibration texts and compaction accounting."""

    mode: str
    texts: tuple[str, ...]
    source_rows: int
    anchor_rows: int
    truncated_tool_messages: int
    truncated_tool_chars: int


def load_calibration_rows(
    rows_file: str | Path,
    *,
    limit: int = DEFAULT_CALIBRATION_LIMIT,
) -> tuple[str, list[dict[str, Any]]]:
    """Load and validate up to ``limit`` rows from JSONL, JSON, CSV, Parquet, or TXT."""
    if limit < 1:
        raise ActuatorRefusal(
            f"calibration limit must be at least 1, got {limit}.",
            code="refused",
            facts={"limit": limit},
        )
    path = Path(rows_file).expanduser()
    if not path.is_file():
        raise ActuatorRefusal(
            f"calibration data file does not exist: {path}. Provide a readable JSONL, JSON, CSV, "
            f"Parquet, or TXT file.",
            code="refused",
            facts={"path": str(path)},
        )
    from actuator.data.rows import validate

    validated = validate(path)
    rows = list(validated.rows[:limit])
    if not rows:
        raise ActuatorRefusal(
            f"calibration data file {path} contains no usable rows.",
            code="refused",
            facts={"path": str(path)},
        )
    return validated.shape, rows


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, Mapping):
        return {str(k): _normalize_value(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    return value


def row_content_hash(row: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over a row's model-visible content fields."""
    payload = {key: _normalize_value(row[key]) for key in _CONTENT_KEYS if key in row}
    if not payload:
        payload = _normalize_value(dict(row))
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _file_row_hashes(path: Path) -> set[str]:
    from actuator.data.rows import DataRefusal, validate

    try:
        validated = validate(path)
        return {row_content_hash(row) for row in validated.rows}
    except (DataRefusal, ActuatorRefusal, ValueError, OSError):
        hashes: set[str] = set()
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = " ".join(raw.split())
            if cleaned:
                hashes.add(hashlib.sha256(cleaned.encode("utf-8")).hexdigest())
        return hashes


def assert_disjoint_files(
    calibration_file: str | Path | None, eval_file: str | Path | None
) -> None:
    """Refuse when calibration and evaluation data resolve to the same file or share exact rows."""
    if calibration_file is None or eval_file is None:
        return
    cal_path = Path(calibration_file).expanduser().resolve()
    eval_path = Path(eval_file).expanduser().resolve()
    if cal_path == eval_path:
        raise ActuatorRefusal(
            f"calibration data and evaluation data point to the same file ({cal_path}). "
            "Using the same examples to calibrate and judge quantization leaks the verdict; "
            "pass a separate --calibration-data or --eval-data file.",
            code="calibration_eval_overlap",
            facts={
                "calibration_file": str(cal_path),
                "eval_file": str(eval_path),
                "reason": "same_file",
            },
            remedies=({"choose": "data"},),
        )
    if not (cal_path.is_file() and eval_path.is_file()):
        return
    cal_hashes = _file_row_hashes(cal_path)
    eval_hashes = _file_row_hashes(eval_path)
    overlap = cal_hashes & eval_hashes
    if overlap:
        raise ActuatorRefusal(
            f"calibration data ({cal_path}) and evaluation data ({eval_path}) share "
            f"{len(overlap)} identical row(s). Keep calibration and evaluation strictly disjoint "
            "so the quantized verdict stays honest.",
            code="calibration_eval_overlap",
            facts={
                "calibration_file": str(cal_path),
                "eval_file": str(eval_path),
                "reason": "shared_rows",
                "overlap_rows": len(overlap),
                "calibration_rows": len(cal_hashes),
                "eval_rows": len(eval_hashes),
            },
            remedies=({"choose": "data"},),
        )


def _trunc_marker(n: int, limit: int) -> str:
    m = f"\n[... truncated {n} chars ...]\n"
    return f"[... -{n}c ...]" if len(m) + 4 > limit else m


def _plan_compaction(total_len: int, tool_max_chars: int) -> tuple[int, str, int, int]:
    """Compute ``(head_len, marker, tail_len, removed)`` fitting strictly within ``tool_max_chars``."""
    est = total_len
    head_len = 1
    tail_len = 1
    removed = total_len
    for _ in range(3):
        avail = max(2, tool_max_chars - len(_trunc_marker(est, tool_max_chars)))
        head_len = max(1, int(avail * 0.7))
        tail_len = max(1, avail - head_len)
        if head_len + tail_len > avail:
            head_len = max(1, avail - 1)
            tail_len = max(1, avail - head_len)
        removed = total_len - (head_len + tail_len)
        if removed <= 0:
            return total_len, "", 0, 0
        if removed == est:
            break
        est = removed
    marker = _trunc_marker(removed, tool_max_chars)
    while head_len + len(marker) + tail_len > tool_max_chars and (head_len > 1 or tail_len > 1):
        if head_len >= tail_len and head_len > 1:
            head_len -= 1
        elif tail_len > 1:
            tail_len -= 1
        removed = total_len - (head_len + tail_len)
        marker = _trunc_marker(removed, tool_max_chars)
    return head_len, marker, tail_len, removed


def compact_tool_text(
    text: str, *, tool_max_chars: int = DEFAULT_TOOL_MAX_CHARS
) -> tuple[str, int]:
    """Compact an oversized tool output preserving head + tail within ``tool_max_chars``."""
    if tool_max_chars < 32:
        raise ActuatorRefusal(
            f"tool_max_chars must be at least 32, got {tool_max_chars}.",
            code="refused",
            facts={"tool_max_chars": tool_max_chars},
        )
    if len(text) <= tool_max_chars:
        return text, 0
    head_len, marker, tail_len, removed = _plan_compaction(len(text), tool_max_chars)
    return (text, 0) if removed <= 0 else (f"{text[:head_len]}{marker}{text[-tail_len:]}", removed)


def _compact_multipart_content(
    content: Sequence[Any], *, tool_max_chars: int
) -> tuple[list[Any], int]:
    """Enforce a single turn-level ``tool_max_chars`` budget across multipart text segments."""
    if tool_max_chars < 32:
        raise ActuatorRefusal(
            f"tool_max_chars must be at least 32, got {tool_max_chars}.",
            code="refused",
            facts={"tool_max_chars": tool_max_chars},
        )
    entries = [
        (i, p["text"])
        for i, p in enumerate(content)
        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
    ]
    total_len = sum(len(t) for _, t in entries)
    if total_len <= tool_max_chars:
        return list(content), 0
    head_rem, marker, tail_rem, removed = _plan_compaction(total_len, tool_max_chars)
    if removed <= 0:
        return list(content), 0
    head_pieces: dict[int, str] = {}
    last_head: int | None = None
    for idx, text in entries:
        if head_rem <= 0:
            break
        take = min(len(text), head_rem)
        if take:
            head_pieces[idx], last_head, head_rem = text[:take], idx, head_rem - take
    tail_pieces: dict[int, str] = {}
    first_tail: int | None = None
    for idx, text in reversed(entries):
        if tail_rem <= 0:
            break
        take = min(len(text), tail_rem)
        if take:
            tail_pieces[idx], first_tail, tail_rem = text[-take:], idx, tail_rem - take
    text_indices = {i for i, _ in entries}
    new_parts = []
    for idx, part in enumerate(content):
        if idx not in text_indices:
            new_parts.append(part)
            continue
        in_h = idx in head_pieces
        in_t = idx in tail_pieces
        if not in_h and not in_t:
            continue
        updated = dict(part)
        if in_h and in_t:
            updated["text"] = f"{head_pieces[idx]}{marker}{tail_pieces[idx]}"
        elif in_h:
            updated["text"] = f"{head_pieces[idx]}{marker if idx == last_head else ''}"
        else:
            updated["text"] = (
                f"{marker if (last_head is None and idx == first_tail) else ''}{tail_pieces[idx]}"
            )
        new_parts.append(updated)
    return new_parts, removed


def _compact_turns(
    turns: Sequence[Mapping[str, Any]], *, tool_max_chars: int
) -> tuple[list[dict[str, Any]], int, int]:
    compacted = []
    count = 0
    removed_total = 0
    for turn in turns:
        copied = dict(turn)
        if str(copied.get("role") or "").strip().lower() in _TOOL_ROLES:
            content = copied.get("content")
            if isinstance(content, str):
                short, removed = compact_tool_text(content, tool_max_chars=tool_max_chars)
            elif isinstance(content, list):
                short, removed = _compact_multipart_content(content, tool_max_chars=tool_max_chars)
            else:
                short = content
                removed = 0
            if removed > 0:
                copied["content"], count, removed_total = short, count + 1, removed_total + removed
        compacted.append(copied)
    return compacted, count, removed_total


def compact_row_for_assistant_dense(
    row: Mapping[str, Any], shape: str, *, tool_max_chars: int = DEFAULT_TOOL_MAX_CHARS
) -> tuple[dict[str, Any], int, int]:
    """Compact bloated tool turns inside a row while keeping system, user, and assistant intact."""
    updated = dict(row)
    total_count = 0
    total_removed = 0
    keys = ("messages",) if shape == "messages" else ("prompt", "completion", "chosen", "rejected")
    for key in keys:
        val = updated.get(key)
        if isinstance(val, list) and (shape == "messages" or (val and isinstance(val[0], Mapping))):
            turns, count, removed = _compact_turns(val, tool_max_chars=tool_max_chars)
            updated[key], total_count, total_removed = (
                turns,
                total_count + count,
                total_removed + removed,
            )
    return updated, total_count, total_removed


def _load_tokenizer(model_dir: str | Path) -> Any | None:
    """Lazily load a model's tokenizer when transformers is installed; return None if unavailable."""
    try:
        from actuator.adapters.inference.transformers import adapter_base, model_config
        from actuator.adapters.loading import loaders
    except ImportError:
        return None
    folder = Path(model_dir)
    try:
        config, _ = model_config(str(folder))
        _, tokenizer_class = loaders(None, config)
    except (OSError, ValueError, RuntimeError, ActuatorRefusal):
        return None
    if (folder / "tokenizer_config.json").is_file():
        return tokenizer_class.from_pretrained(folder)
    base_info = adapter_base(str(folder))
    return (
        tokenizer_class.from_pretrained(base_info[0], revision=base_info[1])
        if base_info is not None
        else tokenizer_class.from_pretrained(folder)
    )


def _format_turn_plain(turn: Mapping[str, Any]) -> str:
    content = turn.get("content", "")
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping) and part.get("text")
        ]
        text = "\n".join(parts)
    else:
        text = str(content or "")
    tool_calls = turn.get("tool_calls")
    if tool_calls:
        rendered_calls = json.dumps(tool_calls, ensure_ascii=False)
        text = f"{text}\n{rendered_calls}".strip()
    role = str(turn.get("role") or "").strip()
    return f"{role}: {text}" if role else text


def _infer_chat_framing(
    rows: Sequence[Mapping[str, Any]],
    shape: str,
    tokenizer: Any | None,
) -> bool:
    """Infer whether text prompt/answer rows should be framed as chat turns with the tokenizer's
    chat template (matching Actuator's training contract when prompts are not already templated)."""
    if shape not in _ANSWER_FIELDS:
        return False
    if tokenizer is None or not getattr(tokenizer, "chat_template", None):
        return False
    prompts = [row["prompt"] for row in rows if isinstance(row.get("prompt"), str)]
    if not prompts:
        return False
    probe = "__ACTUATOR_CHAT_PROBE__"
    try:
        rendered = str(
            tokenizer.apply_chat_template([{"role": "user", "content": probe}], tokenize=False)
        )
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False
    prefix = rendered.split(probe, 1)[0] if probe in rendered else ""
    bos = getattr(tokenizer, "bos_token", None) or ""
    marker = prefix[len(bos) :] if bos and prefix.startswith(bos) else prefix
    marker = marker.strip()
    if not marker:
        return True
    templated = sum(1 for prompt in prompts if marker in prompt)
    return not (2 * templated > len(prompts))


def render_row_text(
    row: Mapping[str, Any],
    shape: str,
    *,
    tokenizer: Any | None = None,
    chat: bool | None = None,
) -> str:
    """Render one validated row to text, matching Actuator's training/calibration contract."""
    eos = (getattr(tokenizer, "eos_token", None) or "") if tokenizer is not None else ""

    def ended(text: str) -> str:
        return text if (not eos or text.endswith(eos)) else text + eos

    if shape == "text":
        return ended(str(row["text"]))
    effective_chat = _infer_chat_framing((row,), shape, tokenizer) if chat is None else bool(chat)
    working: Mapping[str, Any] = row
    if effective_chat:
        from actuator.data.rows import conversational

        working = conversational(dict(row), shape)
    if shape == "messages":
        turns = list(working["messages"])
    else:
        prompt = working.get("prompt")
        answer_key = _ANSWER_FIELDS.get(shape)
        reply = working.get(answer_key) if answer_key else None
        if isinstance(prompt, str):
            return prompt + (ended(reply) if isinstance(reply, str) else "")
        turns = [*(prompt or []), *(reply or [])]
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(turns, tokenize=False))
    return "\n".join(_format_turn_plain(turn) for turn in turns)


def _interleave(primary: Sequence[str], secondary: Sequence[str]) -> list[str]:
    """Deterministically weave secondary anchor texts across primary task texts."""
    if not secondary:
        return list(primary)
    if not primary:
        return list(secondary)
    out: list[str] = []
    n_p = len(primary)
    n_s = len(secondary)
    p_idx = 0
    s_idx = 0
    total = n_p + n_s
    for step in range(total):
        want_s = ((step + 1) * n_s) // total
        if s_idx < want_s and s_idx < n_s:
            out.append(secondary[s_idx])
            s_idx += 1
        elif p_idx < n_p:
            out.append(primary[p_idx])
            p_idx += 1
        elif s_idx < n_s:
            out.append(secondary[s_idx])
            s_idx += 1
    return out


def _load_general_pool(
    general_file: str | Path | None,
    *,
    tokenizer: Any | None,
    chat: bool | None,
    limit: int,
) -> list[str]:
    if general_file is None:
        return list(BUILTIN_GENERAL_ANCHORS)
    shape, rows = load_calibration_rows(general_file, limit=limit)
    effective_chat = _infer_chat_framing(rows, shape, tokenizer) if chat is None else bool(chat)
    return [render_row_text(row, shape, tokenizer=tokenizer, chat=effective_chat) for row in rows]


def prepare_calibration_texts(
    rows_file: str | Path,
    *,
    model_dir: str | Path | None = None,
    mode: str = "full",
    limit: int = DEFAULT_CALIBRATION_LIMIT,
    tool_max_chars: int = DEFAULT_TOOL_MAX_CHARS,
    mix: float = DEFAULT_CALIBRATION_MIX,
    general_file: str | Path | None = None,
    chat: bool | None = None,
    tokenizer: Any | None = None,
) -> CalibrationBundle:
    """Prepare calibration texts in ``full``, ``assistant-dense``, or ``assistant-masked`` mode."""
    if mode not in CALIBRATION_MODES:
        raise ActuatorRefusal(
            f"unknown calibration mode {mode!r}; choose one of {', '.join(CALIBRATION_MODES)}.",
            code="refused",
            facts={"mode": mode, "allowed": list(CALIBRATION_MODES)},
        )
    if not (0.0 <= mix <= 1.0):
        raise ActuatorRefusal(
            f"calibration mix must be between 0.0 and 1.0, got {mix}.",
            code="refused",
            facts={"mix": mix},
        )
    shape, rows = load_calibration_rows(rows_file, limit=limit)
    if tokenizer is None and model_dir is not None:
        tokenizer = _load_tokenizer(model_dir)
    effective_chat = _infer_chat_framing(rows, shape, tokenizer) if chat is None else bool(chat)

    compacted_messages = 0
    compacted_chars = 0
    processed_rows: list[dict[str, Any]] = []
    for row in rows:
        if mode in ("assistant-dense", "assistant-masked"):
            new_row, count, removed = compact_row_for_assistant_dense(
                row, shape, tool_max_chars=tool_max_chars
            )
            compacted_messages += count
            compacted_chars += removed
            processed_rows.append(new_row)
        else:
            processed_rows.append(row)

    task_texts = [
        render_row_text(row, shape, tokenizer=tokenizer, chat=effective_chat)
        for row in processed_rows
    ]
    if mode != "assistant-dense" or mix == 0.0:
        return CalibrationBundle(
            mode=mode,
            texts=tuple(task_texts),
            source_rows=len(task_texts),
            anchor_rows=0,
            truncated_tool_messages=compacted_messages,
            truncated_tool_chars=compacted_chars,
        )

    general_pool = _load_general_pool(
        general_file, tokenizer=tokenizer, chat=effective_chat, limit=limit
    )
    if mix >= 1.0:
        selected_anchors = general_pool[:limit]
        return CalibrationBundle(
            mode=mode,
            texts=tuple(selected_anchors),
            source_rows=0,
            anchor_rows=len(selected_anchors),
            truncated_tool_messages=compacted_messages,
            truncated_tool_chars=compacted_chars,
        )

    desired_anchors = max(1, round(len(task_texts) * mix / (1.0 - mix)))
    if len(task_texts) + desired_anchors > limit:
        n_anchors = max(1, round(limit * mix)) if general_pool else 0
        task_texts = task_texts[: max(1, limit - n_anchors)]
    else:
        n_anchors = desired_anchors if general_pool else 0
    selected_anchors = [general_pool[i % len(general_pool)] for i in range(n_anchors)]
    combined = _interleave(task_texts, selected_anchors)
    return CalibrationBundle(
        mode=mode,
        texts=tuple(combined),
        source_rows=len(task_texts),
        anchor_rows=len(selected_anchors),
        truncated_tool_messages=compacted_messages,
        truncated_tool_chars=compacted_chars,
    )


# ---------------------------------------------------------------------------
# Assistant-masked imatrix.gguf support (lazy PyTorch + bundled gguf-py)
# ---------------------------------------------------------------------------

_BLK = r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\."
_HF_LAYER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_BLK + r"self_attn\.q_proj$"), "blk.{0}.attn_q.weight"),
    (re.compile(_BLK + r"self_attn\.k_proj$"), "blk.{0}.attn_k.weight"),
    (re.compile(_BLK + r"self_attn\.v_proj$"), "blk.{0}.attn_v.weight"),
    (re.compile(_BLK + r"self_attn\.o_proj$"), "blk.{0}.attn_output.weight"),
    (re.compile(_BLK + r"self_attn\.qkv_proj$"), "blk.{0}.attn_qkv.weight"),
    (re.compile(_BLK + r"mlp\.gate_proj$"), "blk.{0}.ffn_gate.weight"),
    (re.compile(_BLK + r"mlp\.up_proj$"), "blk.{0}.ffn_up.weight"),
    (re.compile(_BLK + r"mlp\.down_proj$"), "blk.{0}.ffn_down.weight"),
    (re.compile(_BLK + r"mlp\.gate_up_proj$"), "blk.{0}.ffn_gate_up.weight"),
    (re.compile(_BLK + r"(?:mlp|block_sparse_moe)\.gate$"), "blk.{0}.ffn_gate_inp.weight"),
    (re.compile(_BLK + r"mlp\.shared_expert\.gate_proj$"), "blk.{0}.ffn_gate_shexp.weight"),
    (re.compile(_BLK + r"mlp\.shared_expert\.up_proj$"), "blk.{0}.ffn_up_shexp.weight"),
    (re.compile(_BLK + r"mlp\.shared_expert\.down_proj$"), "blk.{0}.ffn_down_shexp.weight"),
    (
        re.compile(_BLK + r"(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:gate_proj|w1)$"),
        "blk.{0}.ffn_gate.{1}.weight",
    ),
    (
        re.compile(_BLK + r"(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:up_proj|w3)$"),
        "blk.{0}.ffn_up.{1}.weight",
    ),
    (
        re.compile(_BLK + r"(?:mlp|block_sparse_moe)\.experts\.(\d+)\.gate_up_proj$"),
        "blk.{0}.ffn_gate_up.{1}.weight",
    ),
    (
        re.compile(_BLK + r"(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:down_proj|w2)$"),
        "blk.{0}.ffn_down.{1}.weight",
    ),
    (re.compile(r"^(?:lm_head|embed_out)$"), "output.weight"),
)


def _msg_plain_text(msg: Mapping[str, Any]) -> str:
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    elif isinstance(content, list):
        bits = [
            str(b.get("text", "")).strip()
            for b in content
            if isinstance(b, Mapping) and b.get("text")
        ]
        if bits:
            parts.append("\n".join(bits))
    for key in ("tool_calls", "function_call"):
        if msg.get(key):
            try:
                encoded = json.dumps(msg[key], sort_keys=True, ensure_ascii=False)
            except (TypeError, ValueError):
                encoded = str(msg[key])
            parts.append(f"<tool_call>{encoded}</tool_call>")
    return "\n".join(parts).strip()


def extract_row_text(row: Any, *, assistant_only: bool = False) -> str:
    """Extract calibration text from a raw row (string, messages, prompt/completion, or dict)."""
    if isinstance(row, str):
        cleaned = _TOOL_RESPONSE_STRIP_RE.sub("", row) if assistant_only else row
        if not assistant_only:
            return cleaned.strip()
        for pat in _ASSISTANT_TAG_PATTERNS:
            found = [m.group(1).strip() for m in pat.finditer(cleaned) if m.group(1).strip()]
            if found:
                return "\n\n".join(found)
        return cleaned.strip()
    if not isinstance(row, Mapping):
        return str(row).strip()
    if isinstance(row.get("messages"), Sequence) and not isinstance(
        row.get("messages"), (str, bytes)
    ):
        msgs = [m for m in row["messages"] if isinstance(m, Mapping)]
        if assistant_only:
            return "\n\n".join(
                b
                for m in msgs
                if str(m.get("role", "")).strip().lower() in ("assistant", "model")
                and (b := _msg_plain_text(m))
            )
        return "\n".join(
            f"{r}: {b}" if (r := str(m.get("role", "")).strip()) else b
            for m in msgs
            if (b := _msg_plain_text(m))
        ).strip()
    if "prompt" in row and ("completion" in row or "chosen" in row):
        reply = row["completion"] if "completion" in row else row["chosen"]
        if isinstance(reply, Sequence) and not isinstance(reply, str):
            r_msgs = [m for m in reply if isinstance(m, Mapping)]
            reply_text = "\n\n".join(
                _msg_plain_text(m)
                for m in r_msgs
                if not assistant_only
                or str(m.get("role", "")).strip().lower() in ("assistant", "model")
            )
        else:
            reply_text = str(reply or "").strip()
        if assistant_only:
            return reply_text.strip()
        prompt = row["prompt"]
        prompt_text = (
            "\n".join(
                f"{m.get('role', '')}: {b}".strip(": ")
                for m in prompt
                if isinstance(m, Mapping) and (b := _msg_plain_text(m))
            )
            if isinstance(prompt, Sequence) and not isinstance(prompt, str)
            else str(prompt or "").strip()
        )
        return "\n".join(bit for bit in (prompt_text, reply_text) if bit).strip()
    if "text" in row:
        return extract_row_text(str(row["text"]), assistant_only=assistant_only)
    if "output" in row:
        out_t = str(row["output"] or "").strip()
        return (
            out_t
            if assistant_only
            else "\n".join(
                b
                for b in (
                    str(row.get("instruction", "")).strip(),
                    str(row.get("input", "")).strip(),
                    out_t,
                )
                if b
            ).strip()
        )
    pieces = [
        str(row[k]).strip()
        for k in (
            "system",
            "instruction",
            "prompt",
            "input",
            "question",
            "completion",
            "output",
            "response",
            "answer",
        )
        if isinstance(row.get(k), str) and str(row[k]).strip()
    ]
    return (
        "\n".join(pieces) if pieces else json.dumps(dict(row), sort_keys=True, ensure_ascii=False)
    )


def prepare_calibration_rows(
    rows: Sequence[Any],
    *,
    mode: str = "full",
    mix_ratio: float = 0.3,
    general_texts: Sequence[str] | None = None,
    max_rows: int = DEFAULT_CALIBRATION_LIMIT,
) -> list[str]:
    """Prepare plain-text calibration strings from in-memory rows (``full`` or ``assistant-only``)."""
    mode_norm = mode.strip().lower()
    if mode_norm not in ("full", "assistant-only"):
        raise ActuatorRefusal(
            f"Unsupported --calibration-mode {mode!r}; choose 'full' or 'assistant-only'.",
            facts={"calibration_mode": mode},
        )
    if not (0.0 <= mix_ratio <= 1.0):
        raise ActuatorRefusal(
            f"--calibration-mix must be between 0.0 and 1.0, got {mix_ratio}.",
            facts={"mix_ratio": mix_ratio},
        )
    if max_rows <= 0:
        raise ActuatorRefusal(
            f"max_rows must be positive, got {max_rows}.", facts={"max_rows": max_rows}
        )
    asst_only = mode_norm == "assistant-only"
    task_texts = [t for row in rows if (t := extract_row_text(row, assistant_only=asst_only))][
        :max_rows
    ]
    if not (mix_ratio > 0.0 and (asst_only or general_texts is not None)):
        return task_texts
    pool = [
        str(t).strip()
        for t in (general_texts if general_texts is not None else BUILTIN_GENERAL_ANCHORS)
        if str(t).strip()
    ]
    if not pool:
        return task_texts
    if not task_texts or mix_ratio >= 1.0:
        return pool[:max_rows]
    desired = min(
        max_rows,
        max(
            min(max_rows, len(task_texts) + 1), round(len(task_texts) / max(1.0 - mix_ratio, 1e-6))
        ),
    )
    n_gen = min(max(1, round(desired * mix_ratio)), max(1, desired - 1) if desired > 1 else desired)
    n_task = min(len(task_texts), desired - n_gen)
    return _interleave(task_texts[:n_task], [pool[i % len(pool)] for i in range(n_gen)])[:max_rows]


def _collect_turn_texts(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        if value.strip():
            out.append(value)
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if k != "role":
                _collect_turn_texts(v, out)
    elif isinstance(value, list):
        for item in value:
            _collect_turn_texts(item, out)


def read_corpus_texts(
    data_path: str | Path | None,
    *,
    include_turns: bool = False,
    max_rows: int = 4096,
    fallback_to_anchors: bool = True,
) -> list[str]:
    """Read raw calibration/corpus texts from JSONL, JSON, or plain text."""
    if data_path is None:
        return list(BUILTIN_GENERAL_ANCHORS) if fallback_to_anchors else []
    path = Path(data_path).expanduser()
    if not path.is_file():
        raise ActuatorRefusal(f"--data file not found: {path}.")
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines

        rows: list[Any] = [json.loads(line.strip()) for line in iter_jsonl_lines(raw)]
    elif suffix == ".json":
        parsed = json.loads(raw)
        rows = parsed if isinstance(parsed, list) else [parsed]
    else:
        rows = [line for line in raw.splitlines() if line.strip()]
    sliced = rows[:max_rows]
    texts = [t for row in sliced if (t := extract_row_text(row, assistant_only=False))]
    if not texts:
        return list(BUILTIN_GENERAL_ANCHORS) if fallback_to_anchors else []
    if not include_turns:
        return texts
    turns: list[str] = []
    for row in sliced:
        _collect_turn_texts(row, turns)
    return texts + turns


def _import_gguf_py(tools_dir: str | Path | None = None) -> Any | None:
    """Import bundled gguf-py from llama.cpp tools for tensor-name mapping when available."""
    candidates: list[Path] = []
    if tools_dir is not None:
        candidates.append(Path(tools_dir) / "convert" / "gguf-py")
    else:
        try:
            from actuator.actuators._gguf_tools import locate_tools

            candidates.append(locate_tools() / "convert" / "gguf-py")
        except (OSError, ActuatorRefusal):
            return None
    for path in candidates:
        if path.is_dir():
            text = str(path)
            if text not in sys.path:
                sys.path.insert(0, text)
            break
    try:
        import gguf  # noqa: PLC0415

        return gguf
    except ImportError:
        return None


def map_hf_linear_to_gguf_name(
    hf_name: str,
    *,
    arch: str | None = None,
    gguf_tensor_names: Collection[str] | None = None,
    tools_dir: str | Path | None = None,
) -> str | None:
    """Map a Hugging Face ``nn.Linear`` module name to its GGUF weight tensor name."""
    mapped: str | None = None
    gguf_mod = _import_gguf_py(tools_dir)
    if gguf_mod is not None and arch:
        try:
            arch_enum = gguf_mod.MODEL_ARCH[arch.upper()]
            base = gguf_mod.get_tensor_name_map(arch_enum, 1024).get_name(hf_name)
            if base:
                mapped = base if base.endswith(".weight") else f"{base}.weight"
        except (KeyError, AttributeError, ValueError, TypeError):
            mapped = None
    if mapped is None:
        for pattern, template in _HF_LAYER_PATTERNS:
            match = pattern.match(hf_name)
            if match:
                mapped = template.format(*match.groups())
                break
    return (
        None
        if (
            mapped is not None and gguf_tensor_names is not None and mapped not in gguf_tensor_names
        )
        else mapped
    )


def write_imatrix_gguf(
    out_path: str | Path,
    stats: Mapping[
        str, tuple[Sequence[float], float] | tuple[Sequence[float], float, Sequence[float]]
    ],
    *,
    chunk_count: int,
    chunk_size: int,
    datasets: Sequence[str] = ("assistant-masked",),
    tools_dir: str | Path | None = None,
) -> Path:
    """Write a ``llama.cpp``-compatible ``imatrix.gguf`` atomically via ``actuator.compress._gguf_io``."""
    from actuator.compress._gguf_io import (
        GGML_TYPE_BY_NAME,
        GGUF_VALUE_ARRAY,
        GGUF_VALUE_STRING,
        GGUF_VALUE_UNSIGNED_32,
        GGUFKVEntry,
        encode_kv_value,
        write_gguf_atomic,
    )

    if not stats:
        raise ActuatorRefusal(
            "cannot write an empty importance matrix: no mapped layer statistics were collected.",
            code="refused",
        )
    f32_type = GGML_TYPE_BY_NAME["f32"].type_id
    tensors: list[tuple[str, Sequence[int], int, bytes]] = []
    for name in sorted(stats):
        entry = stats[name]
        if len(entry) == 2:
            sum2_seq = entry[0]
            count_val = entry[1]
            in_sum_seq = None
        elif len(entry) == 3:
            sum2_seq, count_val, in_sum_seq = entry
        else:
            raise ActuatorRefusal(
                f"invalid imatrix entry for {name}: expected (in_sum2, count[, in_sum]).",
                code="refused",
            )
        sum2_list = [float(v) for v in sum2_seq]
        if not sum2_list:
            raise ActuatorRefusal(f"imatrix entry for {name} has zero elements.", code="refused")
        if in_sum_seq is not None and len(in_sum_seq) != len(sum2_list):
            raise ActuatorRefusal(
                (
                    f"imatrix in_sum length ({len(in_sum_seq)}) does not match in_sum2 ("
                    f"{len(sum2_list)}) for {name}."
                ),
                code="refused",
            )
        tensors.append(
            (
                f"{name}.in_sum2",
                (len(sum2_list),),
                f32_type,
                struct.pack(f"<{len(sum2_list)}f", *sum2_list),
            )
        )
        tensors.append((f"{name}.counts", (1,), f32_type, struct.pack("<f", float(count_val))))
        if in_sum_seq is not None:
            in_sum_list = [float(v) for v in in_sum_seq]
            tensors.append(
                (
                    f"{name}.in_sum",
                    (len(in_sum_list),),
                    f32_type,
                    struct.pack(f"<{len(in_sum_list)}f", *in_sum_list),
                )
            )
    kv_entries = (
        GGUFKVEntry(
            "imatrix.datasets",
            GGUF_VALUE_ARRAY,
            encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_STRING, [str(d) for d in datasets])),
        ),
        GGUFKVEntry(
            "imatrix.chunk_count",
            GGUF_VALUE_UNSIGNED_32,
            encode_kv_value(GGUF_VALUE_UNSIGNED_32, max(1, int(chunk_count))),
        ),
        GGUFKVEntry(
            "imatrix.chunk_size",
            GGUF_VALUE_UNSIGNED_32,
            encode_kv_value(GGUF_VALUE_UNSIGNED_32, max(1, int(chunk_size))),
        ),
    )
    return write_gguf_atomic(out_path, version=3, kv_entries=kv_entries, tensors=tensors)


def assistant_token_mask(
    tokenizer: Any,
    row: Mapping[str, Any],
    shape: str,
    *,
    max_length: int = 2048,
    chat: bool | None = None,
) -> tuple[list[int], list[int]]:
    """Return ``(input_ids, loss_mask)`` with ``1`` strictly on assistant response token spans."""
    if shape == "text":
        ids = list(tokenizer.encode(str(row["text"]), add_special_tokens=True))[:max_length]
        return ids, [1] * len(ids)

    working: Mapping[str, Any] = row
    effective_chat = _infer_chat_framing((row,), shape, tokenizer) if chat is None else bool(chat)
    if effective_chat and shape in _ANSWER_FIELDS:
        from actuator.data.rows import conversational

        working = conversational(dict(row), shape)

    if shape in ("prompt-completion", "preference", "unpaired-preference"):
        prompt = working.get("prompt")
        answer_key = _ANSWER_FIELDS[shape]
        reply = working.get(answer_key)
        if isinstance(prompt, str) and isinstance(reply, str):
            p_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
            full_ids = list(tokenizer.encode(prompt + reply, add_special_tokens=True))
            split_at = min(len(p_ids), len(full_ids))
            ids = full_ids[:max_length]
            mask = [0 if idx < split_at else 1 for idx in range(len(ids))]
            return ids, mask
        turns = [*(prompt or []), *(reply or [])]
    elif shape == "messages":
        turns = list(working["messages"])
    else:
        return [], []

    if not turns:
        return [], []

    # Incremental prefix tokenization marks exact token spans contributed by assistant turns across
    # any chat template (without requiring {% generation %} markers inside the template).
    has_template = bool(getattr(tokenizer, "chat_template", None))

    def _encode_prefix(prefix: Sequence[Mapping[str, Any]]) -> list[int]:
        if has_template:
            text = str(tokenizer.apply_chat_template(list(prefix), tokenize=False))
        else:
            text = "\n".join(_format_turn_plain(t) for t in prefix)
        return list(tokenizer.encode(text, add_special_tokens=not has_template))

    full_ids = _encode_prefix(turns)[:max_length]
    mask = [0] * len(full_ids)
    prev_len = 0
    for idx, turn in enumerate(turns):
        cur_ids = _encode_prefix(turns[: idx + 1])
        cur_len = min(len(cur_ids), len(full_ids))
        role = str(turn.get("role") or "").strip().lower()
        if role == "assistant" and cur_len > prev_len:
            for pos in range(prev_len, cur_len):
                mask[pos] = 1
        prev_len = cur_len
        if prev_len >= len(full_ids):
            break
    return full_ids, mask


_MOE_EXPERT_RE = re.compile(r"^(.+\.(?:mlp|block_sparse_moe))\.experts\.(\d+)\.[^.]+$")


def _resolve_routed_mask(
    flat_x: Any,
    flat_m: Any,
    hf_name: str,
    moe_inputs: dict[str, Any],
    expert_masks: dict[str, Any],
) -> Any | None:
    """Resolve the boolean assistant mask for a routed MoE expert's subset of tokens."""
    match = _MOE_EXPERT_RE.match(hf_name)
    if not match:
        return None
    block_name = match.group(1)
    expert_key = f"{match.group(1)}.experts.{match.group(2)}"
    cached = expert_masks.get(expert_key)
    if cached is not None and cached.shape[0] == flat_x.shape[0]:
        return cached
    parent_x = moe_inputs.get(block_name)
    if (
        parent_x is None
        or parent_x.shape[-1] != flat_x.shape[-1]
        or parent_x.shape[0] != flat_m.shape[0]
    ):
        return None
    ref = parent_x.to(device=flat_x.device, dtype=flat_x.dtype)
    k = min(16, flat_x.shape[-1])
    cand = (flat_x[:, None, :k] == ref[None, :, :k]).all(dim=-1)
    exact = cand & (flat_x[:, None, :] == ref[None, :, :]).all(dim=-1)
    if not exact.any(dim=-1).all():
        return None
    token_idx = exact.long().argmax(dim=-1)
    mask = flat_m[token_idx]
    expert_masks[expert_key] = mask
    return mask


def _make_moe_block_hook(
    block_name: str, moe_inputs: dict[str, Any], expert_masks: dict[str, Any], torch_mod: Any
) -> Any:
    prefix = f"{block_name}.experts."

    def _moe_pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch_mod.Tensor) and inputs[0].ndim >= 2:
            moe_inputs[block_name] = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            for key in [k for k in expert_masks if k.startswith(prefix)]:
                del expert_masks[key]

    return _moe_pre_hook


def write_masked_imatrix(
    model_dir: str | Path,
    rows: Sequence[Mapping[str, Any]] | str | Path,
    out_path: str | Path,
    *,
    max_length: int = 2048,
    max_rows: int = 256,
    shape: str | None = None,
    gguf_tensor_names: Collection[str] | None = None,
    tools_dir: str | Path | None = None,
    dataset_name: str = "assistant-masked",
    chat: bool | None = None,
) -> dict[str, Any]:
    """Accumulate activation energy strictly on assistant tokens and write ``imatrix.gguf``.

    Lazily imports ``torch`` and ``transformers``. Refuses loudly when linear module names cannot
    be mapped to valid GGUF tensor names or when zero assistant tokens are present.
    """
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ActuatorRefusal(
            "assistant-masked calibration requires PyTorch and transformers ([trl] extra). "
            "Use --calibration-mode assistant-dense for zero-torch llama-imatrix calibration.",
            code="engine_missing",
            facts={"error": str(exc)},
        ) from exc

    if isinstance(rows, (str, Path)):
        loaded_shape, row_list = load_calibration_rows(rows, limit=max_rows)
        resolved_shape = shape or loaded_shape
    else:
        row_list = [dict(r) for r in list(rows)[:max_rows]]
        resolved_shape = shape or ("messages" if row_list and "messages" in row_list[0] else "text")
    if not row_list:
        raise ActuatorRefusal("no calibration rows supplied for assistant-masked imatrix.")

    model_path = Path(model_dir)
    config = AutoConfig.from_pretrained(model_path)
    arch = getattr(config, "model_type", None)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model: Any = None
    mapped_layers: list[tuple[str, str, Any]] = []
    unmapped_layers: list[str] = []
    sum2_acc: dict[str, Any] = {}
    sum_acc: dict[str, Any] = {}
    counts_acc: dict[str, int] = {}
    active_mask: list[Any] = [None]
    moe_inputs: dict[str, Any] = {}
    expert_masks: dict[str, Any] = {}
    handles: list[Any] = []
    rows_used = 0
    total_asst_tokens = 0

    def _make_hook(hf_name: str, gguf_name: str) -> Any:
        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            mask_tensor = active_mask[0]
            if not inputs or mask_tensor is None:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.ndim < 2:
                return
            flat_x = x.detach().reshape(-1, x.shape[-1])
            flat_m = mask_tensor.to(device=flat_x.device).reshape(-1)
            if flat_m.shape[0] != flat_x.shape[0]:
                flat_m = _resolve_routed_mask(flat_x, flat_m, hf_name, moe_inputs, expert_masks)
                if flat_m is None:
                    return
            selected = flat_x[flat_m].float()
            if selected.shape[0] == 0:
                return
            s2 = (selected * selected).sum(dim=0).cpu()
            s1 = selected.sum(dim=0).cpu()
            if gguf_name not in sum2_acc:
                sum2_acc[gguf_name], sum_acc[gguf_name], counts_acc[gguf_name] = (
                    s2,
                    s1,
                    int(selected.shape[0]),
                )
            else:
                sum2_acc[gguf_name] = sum2_acc[gguf_name] + s2
                sum_acc[gguf_name] = sum_acc[gguf_name] + s1
                counts_acc[gguf_name] += int(selected.shape[0])

        return _pre_hook

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model.eval()

        for hf_name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            gguf_name = map_hf_linear_to_gguf_name(
                hf_name,
                arch=arch,
                gguf_tensor_names=gguf_tensor_names,
                tools_dir=tools_dir,
            )
            if gguf_name is None:
                unmapped_layers.append(hf_name)
            else:
                mapped_layers.append((hf_name, gguf_name, module))

        total_linear = len(mapped_layers) + len(unmapped_layers)
        if total_linear == 0 or not mapped_layers or (len(unmapped_layers) / total_linear) > 0.25:
            raise ActuatorRefusal(
                f"cannot map {len(unmapped_layers)}/{total_linear} linear layers in {model_path} "
                f"(model_type={arch!r}) to verified GGUF tensor names for assistant-masked imatrix. "
                f"Refusing rather than writing an imatrix that llama-quantize would silently ignore; "
                f"use --calibration-mode assistant-dense with llama-imatrix instead.",
                code="imatrix_mapping_unsupported",
                facts={
                    "model_type": arch,
                    "mapped_layers": len(mapped_layers),
                    "unmapped_layers": len(unmapped_layers),
                    "sample_unmapped": unmapped_layers[:8],
                },
            )

        moe_blocks = {
            m.group(1) for hf_name, _, _ in mapped_layers if (m := _MOE_EXPERT_RE.match(hf_name))
        }
        if moe_blocks:
            for mod_name, mod in model.named_modules():
                if mod_name in moe_blocks:
                    handles.append(
                        mod.register_forward_pre_hook(
                            _make_moe_block_hook(mod_name, moe_inputs, expert_masks, torch)
                        )
                    )
        for hf_name, gguf_name, module in mapped_layers:
            handles.append(module.register_forward_pre_hook(_make_hook(hf_name, gguf_name)))

        effective_chat = (
            _infer_chat_framing(row_list, resolved_shape, tokenizer) if chat is None else bool(chat)
        )
        device = next(model.parameters()).device
        with torch.no_grad():
            for row in row_list:
                ids, mask_list = assistant_token_mask(
                    tokenizer, row, resolved_shape, max_length=max_length, chat=effective_chat
                )
                asst_count = sum(mask_list)
                if not ids or asst_count == 0:
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                active_mask[0] = torch.tensor([mask_list], dtype=torch.bool, device=device)
                model(input_ids=input_ids, use_cache=False)
                rows_used += 1
                total_asst_tokens += asst_count
    finally:
        active_mask[0] = None
        for handle in handles:
            try:
                handle.remove()
            except (RuntimeError, AttributeError):
                continue
        handles.clear()
        mapped_layers.clear()
        if model is not None:
            del model
            model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if total_asst_tokens == 0 or not sum2_acc:
        raise ActuatorRefusal(
            "assistant-masked calibration observed zero assistant tokens across the supplied "
            "rows. Check that the dataset contains assistant responses or use "
            "--calibration-mode assistant-dense.",
            code="refused",
            facts={"rows_inspected": len(row_list), "rows_used": rows_used},
        )

    stats = {
        name: (
            sum2_acc[name].tolist(),
            float(counts_acc[name]),
            sum_acc[name].tolist(),
        )
        for name in sum2_acc
    }
    written = write_imatrix_gguf(
        out_path,
        stats,
        chunk_count=max(1, rows_used),
        chunk_size=max(1, max_length),
        datasets=(dataset_name,),
        tools_dir=tools_dir,
    )
    return {
        "path": str(written),
        "tensors": len(stats),
        "rows_used": rows_used,
        "assistant_tokens": total_asst_tokens,
        "skipped_layers": unmapped_layers,
    }
