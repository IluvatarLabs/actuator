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
    "DEFAULT_TOOL_MAX_CHARS",
    "CalibrationBundle",
    "assert_disjoint_files",
    "assistant_token_mask",
    "compact_row_for_assistant_dense",
    "compact_tool_text",
    "load_calibration_rows",
    "map_hf_linear_to_gguf_name",
    "prepare_calibration_texts",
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
    "Explain the difference between a process and a thread in an operating system, focusing on "
    "memory isolation, context-switch cost, and failure modes.",
    "Write a Python function that merges overlapping half-open integer intervals [start, end) "
    "in O(n log n) time and returns them in sorted order.",
    "Given a PostgreSQL table orders(id, customer_id, created_at, total_cents), write a query "
    "returning the top 5 customers by spend over the last 30 days.",
    "Summarize why floating-point addition is not associative in IEEE 754 arithmetic, and give "
    "a concrete three-number example where (a + b) + c != a + (b + c).",
    "Convert the following informal specification into a strict JSON Schema draft 2020-12 object "
    "with required fields id (string), tags (array of unique strings), and priority (1 to 5).",
    "Describe how TCP congestion control transitions between slow start, congestion avoidance, "
    "and fast recovery when a duplicate acknowledgment threshold is reached.",
    "Solve the system of linear equations: 3x + 2y = 16 and 5x - 4y = 12. Show each algebraic "
    "elimination step clearly and verify the solution by substitution.",
    "Compare B-trees and log-structured merge-trees for write-heavy workloads, covering write "
    "amplification, read amplification, and compaction overhead.",
    "Write a shell one-liner using standard POSIX tools to count the frequency of each HTTP "
    "status code in column 9 of an access log and print the 10 most common codes.",
    "Explain how hash tables handle collisions with open addressing versus separate chaining, "
    "including how load factor affects probe length and cache locality.",
    "A bakery sells loaves for $4 and rolls for $1.50. A customer buys 14 items for $33.50. "
    "How many loaves and how many rolls did the customer buy?",
    "Outline the key differences between symmetric authenticated encryption (AES-GCM) and "
    "asymmetric key exchange (X25519) during a TLS handshake.",
    "Refactor a recursive Fibonacci implementation into an iterative constant-space loop and "
    "explain why memoization changes the time complexity from exponential to linear.",
    "Explain what causes deadlocks in concurrent programs using the four Coffman conditions, "
    "and describe how lock ordering breaks circular wait.",
    "Describe the role of attention masks and positional encodings in decoder-only transformers "
    "during both prefill and autoregressive token generation.",
    "Write a concise incident postmortem template with sections for timeline, root cause, "
    "customer impact, contributing factors, and concrete follow-up actions.",
    "Explain why database indexes speed up selective range scans yet can slow down bulk inserts "
    "and updates on wide tables.",
    "Given an array of daily temperatures, return an array where each element states how many "
    "days until a warmer temperature occurs, using a monotonic stack in linear time.",
    "Compare REST and gRPC for internal microservice communication across payload serialization, "
    "streaming semantics, schema evolution, and browser compatibility.",
    "Explain Bayes' theorem with a medical screening example where disease prevalence is 1%, "
    "sensitivity is 95%, and the false-positive rate is 5%.",
    "Write a small state machine in Python for parsing quoted CSV fields that may contain "
    "embedded commas and escaped double quotes.",
    "Describe how garbage collection distinguishes generational copying collectors from "
    "concurrent mark-and-sweep collectors and their pause-time trade-offs.",
    "Explain the CAP theorem and why network partitions force distributed databases to trade "
    "linearizability against availability during a split.",
    "Draft a clear commit message and changelog note for a bug fix that prevents duplicate "
    "webhook deliveries when an upstream retry races with an in-flight worker.",
)

# GGUF v3 binary writer constants (exact values from gguf-py/gguf/constants.py).
_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_DEFAULT_ALIGNMENT = 32
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGML_TYPE_FLOAT32 = 0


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
    calibration_file: str | Path | None,
    eval_file: str | Path | None,
) -> None:
    """Refuse when calibration and evaluation data resolve to the same file or share exact rows."""
    if calibration_file is None or eval_file is None:
        return
    cal_path = Path(calibration_file).expanduser().resolve()
    eval_path = Path(eval_file).expanduser().resolve()
    if cal_path == eval_path:
        raise ActuatorRefusal(
            f"calibration data and evaluation data point to the same file ({cal_path}). "
            f"Using the same examples to calibrate and judge quantization leaks the verdict; "
            f"pass a separate --calibration-data or --eval-data file.",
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
            f"so the quantized verdict stays honest.",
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


def _plan_compaction(total_len: int, tool_max_chars: int) -> tuple[int, str, int, int]:
    """Compute ``(head_len, marker, tail_len, removed)`` fitting strictly within ``tool_max_chars``."""
    est_removed = total_len
    head_len = 1
    tail_len = 1
    removed = total_len
    for _ in range(3):
        marker = f"\n[... truncated {est_removed} chars ...]\n"
        if len(marker) + 4 > tool_max_chars:
            marker = f"[... -{est_removed}c ...]"
        avail = max(2, tool_max_chars - len(marker))
        head_len = max(1, int(avail * 0.7))
        tail_len = max(1, avail - head_len)
        if head_len + tail_len > avail:
            head_len = max(1, avail - 1)
            tail_len = max(1, avail - head_len)
        removed = total_len - (head_len + tail_len)
        if removed <= 0:
            return total_len, "", 0, 0
        if removed == est_removed:
            break
        est_removed = removed

    marker = f"\n[... truncated {removed} chars ...]\n"
    if len(marker) + 4 > tool_max_chars:
        marker = f"[... -{removed}c ...]"
    while head_len + len(marker) + tail_len > tool_max_chars and (head_len > 1 or tail_len > 1):
        if head_len >= tail_len and head_len > 1:
            head_len -= 1
        elif tail_len > 1:
            tail_len -= 1
        removed = total_len - (head_len + tail_len)
        marker = f"\n[... truncated {removed} chars ...]\n"
        if len(marker) + 4 > tool_max_chars:
            marker = f"[... -{removed}c ...]"
    return head_len, marker, tail_len, removed


def compact_tool_text(
    text: str,
    *,
    tool_max_chars: int = DEFAULT_TOOL_MAX_CHARS,
) -> tuple[str, int]:
    """Compact an oversized tool output while preserving both leading and trailing context.

    The returned string length (including the compaction marker) never exceeds ``tool_max_chars``.
    """
    if tool_max_chars < 32:
        raise ActuatorRefusal(
            f"tool_max_chars must be at least 32, got {tool_max_chars}.",
            code="refused",
            facts={"tool_max_chars": tool_max_chars},
        )
    if len(text) <= tool_max_chars:
        return text, 0
    head_len, marker, tail_len, removed = _plan_compaction(len(text), tool_max_chars)
    if removed <= 0:
        return text, 0
    return f"{text[:head_len]}{marker}{text[-tail_len:]}", removed


def _compact_multipart_content(
    content: Sequence[Any],
    *,
    tool_max_chars: int,
) -> tuple[list[Any], int]:
    """Enforce a single turn-level ``tool_max_chars`` budget across all multipart text segments."""
    if tool_max_chars < 32:
        raise ActuatorRefusal(
            f"tool_max_chars must be at least 32, got {tool_max_chars}.",
            code="refused",
            facts={"tool_max_chars": tool_max_chars},
        )
    text_entries: list[tuple[int, str]] = [
        (idx, part["text"])
        for idx, part in enumerate(content)
        if isinstance(part, Mapping) and isinstance(part.get("text"), str)
    ]
    total_len = sum(len(text) for _, text in text_entries)
    if total_len <= tool_max_chars:
        return list(content), 0

    head_rem, marker, tail_rem, removed = _plan_compaction(total_len, tool_max_chars)
    if removed <= 0:
        return list(content), 0

    head_pieces: dict[int, str] = {}
    last_head_idx: int | None = None
    for idx, text in text_entries:
        if head_rem <= 0:
            break
        take = min(len(text), head_rem)
        if take > 0:
            head_pieces[idx] = text[:take]
            last_head_idx = idx
            head_rem -= take

    tail_pieces: dict[int, str] = {}
    first_tail_idx: int | None = None
    for idx, text in reversed(text_entries):
        if tail_rem <= 0:
            break
        take = min(len(text), tail_rem)
        if take > 0:
            tail_pieces[idx] = text[-take:]
            first_tail_idx = idx
            tail_rem -= take

    text_indices = {idx for idx, _ in text_entries}
    new_parts: list[Any] = []
    for idx, part in enumerate(content):
        if idx not in text_indices:
            new_parts.append(part)
            continue
        in_head = idx in head_pieces
        in_tail = idx in tail_pieces
        if not in_head and not in_tail:
            continue
        updated = dict(part)
        if in_head and in_tail:
            updated["text"] = f"{head_pieces[idx]}{marker}{tail_pieces[idx]}"
        elif in_head:
            suffix = marker if idx == last_head_idx else ""
            updated["text"] = f"{head_pieces[idx]}{suffix}"
        else:
            prefix = marker if (last_head_idx is None and idx == first_tail_idx) else ""
            updated["text"] = f"{prefix}{tail_pieces[idx]}"
        new_parts.append(updated)
    return new_parts, removed


def _compact_turns(
    turns: Sequence[Mapping[str, Any]],
    *,
    tool_max_chars: int,
) -> tuple[list[dict[str, Any]], int, int]:
    compacted: list[dict[str, Any]] = []
    count = 0
    removed_total = 0
    for turn in turns:
        copied = dict(turn)
        role = str(copied.get("role") or "").strip().lower()
        if role in _TOOL_ROLES:
            content = copied.get("content")
            if isinstance(content, str):
                short, removed = compact_tool_text(content, tool_max_chars=tool_max_chars)
                if removed > 0:
                    copied["content"] = short
                    count += 1
                    removed_total += removed
            elif isinstance(content, list):
                new_parts, removed = _compact_multipart_content(
                    content, tool_max_chars=tool_max_chars
                )
                if removed > 0:
                    copied["content"] = new_parts
                    count += 1
                    removed_total += removed
        compacted.append(copied)
    return compacted, count, removed_total


def compact_row_for_assistant_dense(
    row: Mapping[str, Any],
    shape: str,
    *,
    tool_max_chars: int = DEFAULT_TOOL_MAX_CHARS,
) -> tuple[dict[str, Any], int, int]:
    """Compact bloated tool turns inside a row while keeping system, user, and assistant intact."""
    updated = dict(row)
    total_count = 0
    total_removed = 0
    if shape == "messages" and isinstance(updated.get("messages"), list):
        turns, count, removed = _compact_turns(updated["messages"], tool_max_chars=tool_max_chars)
        updated["messages"] = turns
        total_count += count
        total_removed += removed
        return updated, total_count, total_removed
    for key in ("prompt", "completion", "chosen", "rejected"):
        val = updated.get(key)
        if isinstance(val, list) and val and isinstance(val[0], Mapping):
            turns, count, removed = _compact_turns(val, tool_max_chars=tool_max_chars)
            updated[key] = turns
            total_count += count
            total_removed += removed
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
    except Exception:
        return None
    if (folder / "tokenizer_config.json").is_file():
        return tokenizer_class.from_pretrained(folder)
    base_info = adapter_base(str(folder))
    if base_info is not None:
        return tokenizer_class.from_pretrained(base_info[0], revision=base_info[1])
    return tokenizer_class.from_pretrained(folder)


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
    marker = prefix[len(bos):] if bos and prefix.startswith(bos) else prefix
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
    n_p, n_s = len(primary), len(secondary)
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
        max_anchors = max(1, round(limit * mix))
        n_anchors = min(max_anchors, len(general_pool))
        n_task = max(1, limit - n_anchors)
        task_texts = task_texts[:n_task]
    else:
        n_anchors = min(desired_anchors, len(general_pool))
    selected_anchors = general_pool[:n_anchors]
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

_HF_LAYER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Standard decoder architectures (Llama, Qwen, Mistral, Gemma, DeepSeek dense, etc.)
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.self_attn\.q_proj$"),
     "blk.{0}.attn_q.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.self_attn\.k_proj$"),
     "blk.{0}.attn_k.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.self_attn\.v_proj$"),
     "blk.{0}.attn_v.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.self_attn\.o_proj$"),
     "blk.{0}.attn_output.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.self_attn\.qkv_proj$"),
     "blk.{0}.attn_qkv.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.gate_proj$"),
     "blk.{0}.ffn_gate.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.up_proj$"),
     "blk.{0}.ffn_up.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.down_proj$"),
     "blk.{0}.ffn_down.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.gate_up_proj$"),
     "blk.{0}.ffn_up.weight"),
    # MoE routers and shared experts
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.(?:mlp|block_sparse_moe)\.gate$"),
     "blk.{0}.ffn_gate_inp.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.shared_expert\.gate_proj$"),
     "blk.{0}.ffn_gate_shexp.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.shared_expert\.up_proj$"),
     "blk.{0}.ffn_up_shexp.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.mlp\.shared_expert\.down_proj$"),
     "blk.{0}.ffn_down_shexp.weight"),
    # Per-expert unfused projections
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:gate_proj|w1)$"),
     "blk.{0}.ffn_gate.{1}.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:up_proj|w3)$"),
     "blk.{0}.ffn_up.{1}.weight"),
    (re.compile(r"^(?:model|transformer)\.(?:layers|h|blocks)\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:down_proj|w2)$"),
     "blk.{0}.ffn_down.{1}.weight"),
    # Output head
    (re.compile(r"^(?:lm_head|embed_out)$"), "output.weight"),
)


def _import_gguf_py(tools_dir: str | Path | None = None) -> Any | None:
    """Import bundled gguf-py from llama.cpp tools without requiring a separate pip install."""
    candidates: list[Path] = []
    if tools_dir is not None:
        candidates.append(Path(tools_dir) / "convert" / "gguf-py")
    else:
        try:
            from actuator.actuators._gguf_tools import locate_tools

            candidates.append(locate_tools() / "convert" / "gguf-py")
        except Exception:
            pass
    for path in candidates:
        if path.is_dir():
            text = str(path)
            if text not in sys.path:
                sys.path.insert(0, text)
            break
    try:
        import gguf  # type: ignore[import-not-found]

        return gguf
    except Exception:
        return None


def map_hf_linear_to_gguf_name(
    hf_name: str,
    *,
    arch: str | None = None,
    gguf_tensor_names: Collection[str] | None = None,
    tools_dir: str | Path | None = None,
) -> str | None:
    """Map a Hugging Face ``nn.Linear`` module name to its GGUF weight tensor name.

    Consults bundled ``gguf-py``'s official ``get_tensor_name_map`` first when available, then
    standard decoder patterns. Returns ``None`` when no verified mapping exists so callers refuse
    loudly rather than writing an imatrix with ignored tensor names.
    """
    mapped: str | None = None
    gguf_mod = _import_gguf_py(tools_dir)
    if gguf_mod is not None and arch:
        try:
            arch_enum = gguf_mod.MODEL_ARCH[arch.upper()]
            name_map = gguf_mod.get_tensor_name_map(arch_enum, 1024)
            base = name_map.get_name(hf_name)
            if base:
                mapped = f"{base}.weight" if not base.endswith(".weight") else base
        except Exception:
            mapped = None
    if mapped is None:
        for pattern, template in _HF_LAYER_PATTERNS:
            match = pattern.match(hf_name)
            if match:
                mapped = template.format(*match.groups())
                break
    if mapped is not None and gguf_tensor_names is not None and mapped not in gguf_tensor_names:
        return None
    return mapped


def _pack_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pad_to(offset: int, alignment: int = _GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return 0 if rem == 0 else alignment - rem


def _write_imatrix_gguf_stdlib(
    out_path: Path,
    entries: list[tuple[str, list[float], float, list[float] | None]],
    *,
    chunk_count: int,
    chunk_size: int,
    datasets: Sequence[str],
) -> None:
    """Pure-stdlib GGUF v3 writer matching llama.cpp's ``common/imatrix-loader.cpp`` schema."""
    kv_buf = bytearray()
    # 1. imatrix.datasets (array of strings)
    kv_buf += _pack_gguf_string("imatrix.datasets")
    kv_buf += struct.pack("<IIQ", _GGUF_TYPE_ARRAY, _GGUF_TYPE_STRING, len(datasets))
    for ds in datasets:
        kv_buf += _pack_gguf_string(str(ds))
    # 2. imatrix.chunk_count (uint32)
    kv_buf += _pack_gguf_string("imatrix.chunk_count")
    kv_buf += struct.pack("<II", _GGUF_TYPE_UINT32, max(1, int(chunk_count)))
    # 3. imatrix.chunk_size (uint32)
    kv_buf += _pack_gguf_string("imatrix.chunk_size")
    kv_buf += struct.pack("<II", _GGUF_TYPE_UINT32, max(1, int(chunk_size)))
    kv_count = 3

    tensors: list[tuple[str, list[float]]] = []
    for name, sum2, count, in_sum in entries:
        tensors.append((f"{name}.in_sum2", list(sum2)))
        tensors.append((f"{name}.counts", [float(count)]))
        if in_sum is not None:
            tensors.append((f"{name}.in_sum", list(in_sum)))

    tensor_info_buf = bytearray()
    payload_chunks: list[bytes] = []
    rel_offset = 0
    for tensor_name, values in tensors:
        raw = struct.pack(f"<{len(values)}f", *values)
        tensor_info_buf += _pack_gguf_string(tensor_name)
        tensor_info_buf += struct.pack("<IQ", 1, len(values))
        tensor_info_buf += struct.pack("<IQ", _GGML_TYPE_FLOAT32, rel_offset)
        pad = _pad_to(len(raw))
        payload_chunks.append(raw + (b"\x00" * pad))
        rel_offset += len(raw) + pad

    header = struct.pack("<4sIQQ", _GGUF_MAGIC, _GGUF_VERSION, len(tensors), kv_count)
    prefix = header + bytes(kv_buf) + bytes(tensor_info_buf)
    header_pad = b"\x00" * _pad_to(len(prefix))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as stream:
        stream.write(prefix)
        stream.write(header_pad)
        for chunk in payload_chunks:
            stream.write(chunk)


def write_imatrix_gguf(
    out_path: str | Path,
    stats: Mapping[
        str,
        tuple[Sequence[float], float] | tuple[Sequence[float], float, Sequence[float]],
    ],
    *,
    chunk_count: int,
    chunk_size: int,
    datasets: Sequence[str] = ("assistant-masked",),
    tools_dir: str | Path | None = None,
) -> Path:
    """Write a ``llama.cpp``-compatible ``imatrix.gguf`` file.

    Matches ``common/imatrix-loader.cpp`` in pinned ``llama.cpp``:
    required metadata keys ``imatrix.datasets`` (string array), ``imatrix.chunk_count`` (uint32),
    ``imatrix.chunk_size`` (uint32), plus per-tensor float32 tensors ``<name>.in_sum2``,
    ``<name>.counts``, and optional ``<name>.in_sum``.
    """
    if not stats:
        raise ActuatorRefusal(
            "cannot write an empty importance matrix: no mapped layer statistics were collected.",
            code="refused",
        )
    target = Path(out_path)
    normalized: list[tuple[str, list[float], float, list[float] | None]] = []
    for name in sorted(stats):
        entry = stats[name]
        if len(entry) == 2:
            sum2_seq, count_val = entry
            in_sum_seq: Sequence[float] | None = None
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
                f"imatrix in_sum length ({len(in_sum_seq)}) does not match in_sum2 "
                f"({len(sum2_list)}) for {name}.",
                code="refused",
            )
        normalized.append(
            (
                name,
                sum2_list,
                float(count_val),
                [float(v) for v in in_sum_seq] if in_sum_seq is not None else None,
            )
        )

    gguf_mod = _import_gguf_py(tools_dir)
    if gguf_mod is not None:
        try:
            import numpy as np  # type: ignore[import-not-found]

            target.parent.mkdir(parents=True, exist_ok=True)
            writer = gguf_mod.GGUFWriter(str(target), arch="imatrix")
            writer.kv_data[0].pop("general.architecture", None)
            writer.add_array("imatrix.datasets", [str(d) for d in datasets])
            writer.add_uint32("imatrix.chunk_count", max(1, int(chunk_count)))
            writer.add_uint32("imatrix.chunk_size", max(1, int(chunk_size)))
            for name, sum2, count, in_sum in normalized:
                writer.add_tensor(f"{name}.in_sum2", np.asarray(sum2, dtype=np.float32))
                writer.add_tensor(f"{name}.counts", np.asarray([count], dtype=np.float32))
                if in_sum is not None:
                    writer.add_tensor(f"{name}.in_sum", np.asarray(in_sum, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            return target
        except Exception:
            # Fall back to the pure-stdlib GGUF v3 writer if gguf-py requires numpy or rejects
            # arch=None in a future bump.
            pass

    _write_imatrix_gguf_stdlib(
        target,
        normalized,
        chunk_count=chunk_count,
        chunk_size=chunk_size,
        datasets=datasets,
    )
    return target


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
    handles: list[Any] = []
    rows_used = 0
    total_asst_tokens = 0

    def _make_hook(gguf_name: str) -> Any:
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
                return
            selected = flat_x[flat_m].float()
            if selected.shape[0] == 0:
                return
            s2 = (selected * selected).sum(dim=0).cpu()
            s1 = selected.sum(dim=0).cpu()
            if gguf_name not in sum2_acc:
                sum2_acc[gguf_name] = s2
                sum_acc[gguf_name] = s1
                counts_acc[gguf_name] = int(selected.shape[0])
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

        for _, gguf_name, module in mapped_layers:
            handles.append(module.register_forward_pre_hook(_make_hook(gguf_name)))

        effective_chat = (
            _infer_chat_framing(row_list, resolved_shape, tokenizer)
            if chat is None
            else bool(chat)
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
            except Exception:
                pass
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
