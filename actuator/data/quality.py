"""Dataset quality engine: structural checks, PII/secrets scanning, near-dedup, and split overlap.

Pure standard library with optional ``datasketch`` acceleration (falling back cleanly to a
deterministic stdlib MinHash + LSH implementation when ``datasketch`` is not installed). Zero
PyTorch imports at top level.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.eval.providers import mask_pii_and_secrets

__all__ = [
    "DEFAULT_MAX_CHARS",
    "DEFAULT_NEAR_DUP_THRESHOLD",
    "ENCRYPTED_REASONING_BLOCK_TYPES",
    "ENCRYPTED_REASONING_KEYS",
    "PII_CATEGORIES",
    "apply_long_trace_policy",
    "augment_entity_renaming",
    "check_cross_split_overlap",
    "check_structure",
    "curate_dataset",
    "deduplicate_near_duplicates",
    "detect_encrypted_reasoning_blocks",
    "exclude_datasets_of",
    "quality_report",
    "scan_dataset_pii",
    "scrub_dataset_pii",
    "strip_encrypted_reasoning_blocks",
]

DEFAULT_MAX_CHARS = 32_000
DEFAULT_NEAR_DUP_THRESHOLD = 0.85
PII_CATEGORIES = (
    "email",
    "ssn",
    "credit_card",
    "phone",
    "api_key",
    "private_key",
    "bearer_token",
)

_PROVIDER_KEY_MAP = {
    "email": "email",
    "ssn": "ssn",
    "credit_card": "credit_card",
    "phone": "phone",
    "api_secret": "api_key",
    "api_key": "api_key",
    "private_key": "private_key",
    "bearer_token": "bearer_token",
}

_SKIP_TEXT_KEYS = frozenset({"role", "type", "provenance"})
_MERSENNE_61 = (1 << 61) - 1
_WORD_RE = re.compile(r"\w+")

# Encrypted reasoning block keys and block types observed across OpenAI, Anthropic,
# Google Gemini, and agent trace logs (arXiv:2608.09867).
ENCRYPTED_REASONING_KEYS: frozenset[str] = frozenset(
    {
        "encrypted_content",
        "thoughtSignature",
        "thought_signature",
        "redacted_thinking",
        "encrypted_reasoning",
        "reasoning_signature",
    }
)
ENCRYPTED_REASONING_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "redacted_thinking",
        "encrypted_reasoning",
    }
)
_REASONING_CONTEXT_TYPES: frozenset[str] = frozenset(
    {
        "thinking",
        "redacted_thinking",
        "reasoning",
        "thought",
        "encrypted_reasoning",
    }
)
_REASONING_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "thinking",
        "reasoning",
        "reasoning_content",
        "thought",
        "encrypted_content",
        "redacted_thinking",
    }
)
_OPAQUE_TOKEN_RE = re.compile(r"^[A-Za-z0-9+/=_\-]{24,}$")
_INLINE_REDACTED_TAG_RE = re.compile(
    r"<redacted_thinking\b[^>]*>[\s\S]*?</redacted_thinking>", re.IGNORECASE
)


def _is_signature_encrypted_blob(parent: Mapping[str, Any], value: Any) -> bool:
    """Return True when a ``signature`` field belongs to a thinking/reasoning block or
    looks like an opaque provider reasoning signature token."""
    if not isinstance(value, str) or not value.strip():
        return False
    block_type = str(parent.get("type") or "").strip().lower()
    if block_type in _REASONING_CONTEXT_TYPES:
        return True
    if any(k in parent for k in _REASONING_CONTEXT_KEYS):
        return True
    cleaned = value.strip()
    return len(cleaned) >= 32 and bool(_OPAQUE_TOKEN_RE.match(cleaned))


def _is_encrypted_reasoning_block_dict(obj: Mapping[str, Any]) -> bool:
    """Return True when a content block dict itself is an opaque encrypted reasoning block."""
    block_type = str(obj.get("type") or "").strip().lower()
    if block_type in ENCRYPTED_REASONING_BLOCK_TYPES:
        return True
    return block_type == "reasoning" and obj.get("encrypted_content") not in (None, "", [], {})


def detect_encrypted_reasoning_blocks(obj: Any, *, _path: str = "$") -> list[dict[str, Any]]:
    """Recursively find opaque encrypted reasoning blobs inside a JSON-like record.

    Returns a list of findings ``{"path", "key", "block_type", "length"}`` without
    including the raw secret or opaque blob content.
    """
    findings: list[dict[str, Any]] = []
    if isinstance(obj, str):
        for idx, match in enumerate(_INLINE_REDACTED_TAG_RE.finditer(obj)):
            findings.append(
                {
                    "path": f"{_path}[inline:{idx}]",
                    "key": "redacted_thinking",
                    "block_type": "inline_tag",
                    "length": len(match.group(0)),
                }
            )
        return findings
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            findings.extend(detect_encrypted_reasoning_blocks(item, _path=f"{_path}[{idx}]"))
        return findings
    if isinstance(obj, Mapping):
        if _is_encrypted_reasoning_block_dict(obj):
            block_type = str(obj.get("type") or "encrypted_reasoning")
            raw_len = sum(
                len(str(v))
                for k, v in obj.items()
                if k in ENCRYPTED_REASONING_KEYS or k in ("data", "signature", "content")
            )
            findings.append(
                {
                    "path": _path,
                    "key": block_type,
                    "block_type": block_type,
                    "length": raw_len,
                }
            )
            return findings
        for key, value in obj.items():
            key_str = str(key)
            child_path = f"{_path}.{key_str}"
            if isinstance(key, str):
                findings.extend(
                    detect_encrypted_reasoning_blocks(key, _path=f"{_path}[key:{key_str}]")
                )
            if key_str in ENCRYPTED_REASONING_KEYS and value not in (None, "", [], {}):
                findings.append(
                    {
                        "path": child_path,
                        "key": key_str,
                        "block_type": str(obj.get("type") or "field"),
                        "length": len(str(value)),
                    }
                )
                continue
            if key_str == "signature" and _is_signature_encrypted_blob(obj, value):
                findings.append(
                    {
                        "path": child_path,
                        "key": "signature",
                        "block_type": str(obj.get("type") or "signature"),
                        "length": len(str(value)),
                    }
                )
                continue
            findings.extend(detect_encrypted_reasoning_blocks(value, _path=child_path))
    return findings


def strip_encrypted_reasoning_blocks(obj: Any) -> tuple[Any, int]:
    """Return a deep-cleaned copy of ``obj`` with opaque encrypted reasoning blocks and
    fields stripped, plus the exact count of stripped blocks/fields. Never mutates input."""
    if isinstance(obj, str):
        cleaned, count = _INLINE_REDACTED_TAG_RE.subn("", obj)
        return (cleaned.strip() if count else obj), count
    if isinstance(obj, (list, tuple)):
        out_items: list[Any] = []
        total = 0
        for item in obj:
            if isinstance(item, Mapping) and _is_encrypted_reasoning_block_dict(item):
                total += 1
                continue
            cleaned_item, item_count = strip_encrypted_reasoning_blocks(item)
            total += item_count
            out_items.append(cleaned_item)
        return (tuple(out_items) if isinstance(obj, tuple) else out_items), total
    if isinstance(obj, Mapping):
        if _is_encrypted_reasoning_block_dict(obj):
            return {}, 1
        out_dict: dict[str, Any] = {}
        total = 0
        for key, value in obj.items():
            key_str = str(key)
            if key_str in ENCRYPTED_REASONING_KEYS and value not in (None, "", [], {}):
                total += 1
                continue
            if key_str == "signature" and _is_signature_encrypted_blob(obj, value):
                total += 1
                continue
            cleaned_key = key
            if isinstance(key, str):
                cleaned_key, key_count = strip_encrypted_reasoning_blocks(key)
                total += key_count
            cleaned_val, val_count = strip_encrypted_reasoning_blocks(value)
            total += val_count
            out_dict[cleaned_key] = cleaned_val
        return out_dict, total
    return copy.deepcopy(obj), 0


def _extract_strings(value: Any, *, skip_keys: frozenset[str] = _SKIP_TEXT_KEYS) -> list[str]:
    """Collect every text string inside a row structure, skipping structural metadata keys."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        out: list[str] = []
        for k, v in value.items():
            if k in skip_keys:
                continue
            out.extend(_extract_strings(v, skip_keys=skip_keys))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_extract_strings(item, skip_keys=skip_keys))
        return out
    return []


def _normalized_row_text(row: Mapping[str, Any]) -> str:
    """Normalized lowercase single-spaced text representing the training content of ``row``."""
    parts = _extract_strings(row)
    return " ".join(" ".join(parts).lower().split())


def _turn_text(content: Any) -> str:
    """Extract readable text from a message turn's ``content`` (string or multimodal list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping):
                for key in ("text", "content", "input_text"):
                    val = part.get(key)
                    if isinstance(val, str):
                        pieces.append(val)
        return " ".join(pieces)
    return ""


def _turn_is_empty(turn: Mapping[str, Any]) -> bool:
    """Return True if a turn has empty/whitespace content and no tool_calls."""
    if turn.get("tool_calls"):
        return False
    content = turn.get("content")
    if isinstance(content, list):
        has_media = any(
            isinstance(p, Mapping) and p.get("type") in ("image", "image_url", "audio", "video")
            for p in content
        )
        if has_media:
            return False
    return not _turn_text(content).strip()


def _check_turn_sequence(turns: Sequence[Any]) -> tuple[bool, bool, bool, bool]:
    """Check one turn sequence for (empty_turn, non_alternating, missing_user, misplaced_system)."""
    empty_turn = False
    non_alternating = False
    misplaced_system = False
    has_user = False
    last_role: str | None = None

    for idx, turn in enumerate(turns):
        if not isinstance(turn, Mapping):
            empty_turn = True
            continue
        role = str(turn.get("role") or "").strip().lower()
        if role == "system":
            if idx > 0:
                misplaced_system = True
            if _turn_is_empty(turn):
                empty_turn = True
            continue
        if role == "user":
            has_user = True
        if _turn_is_empty(turn):
            empty_turn = True
        if role in ("user", "assistant"):
            if last_role == role:
                non_alternating = True
            last_role = role
        elif role == "tool":
            # Tool results sit between an assistant tool call and the next assistant reply.
            last_role = "tool"

    missing_user = not has_user
    return empty_turn, non_alternating, missing_user, misplaced_system


def check_structure(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    sample_limit: int = 10,
) -> dict[str, Any]:
    """Run structural quality checks across dataset rows.

    Checks for:
    - ``empty_turns``: empty or whitespace-only turns or required text fields
    - ``non_alternating_turns``: consecutive ``user`` or consecutive ``assistant`` turns
    - ``missing_user_turn``: conversational rows containing no ``user`` turn
    - ``misplaced_system_message``: ``system`` turn appearing after index 0
    - ``over_length_rows``: rows whose total text exceeds ``max_chars``
    """
    counts = {
        "empty_turns": 0,
        "non_alternating_turns": 0,
        "missing_user_turn": 0,
        "misplaced_system_message": 0,
        "over_length_rows": 0,
    }
    samples: dict[str, list[int]] = {key: [] for key in counts}
    issue_rows = 0

    def _record(key: str, idx: int) -> None:
        counts[key] += 1
        if len(samples[key]) < sample_limit:
            samples[key].append(idx)

    for idx, row in enumerate(rows):
        row_has_issue = False
        if not isinstance(row, Mapping):
            _record("empty_turns", idx)
            issue_rows += 1
            continue

        row_empty = False
        row_non_alt = False
        row_missing_user = False
        row_misplaced_sys = False

        if isinstance(row.get("messages"), list):
            e, na, mu, ms = _check_turn_sequence(row["messages"])
            row_empty = row_empty or e
            row_non_alt = row_non_alt or na
            row_missing_user = row_missing_user or mu
            row_misplaced_sys = row_misplaced_sys or ms
        elif "prompt" in row:
            prompt = row.get("prompt")
            if isinstance(prompt, list):
                combined = list(prompt)
                for ans_key in ("completion", "chosen"):
                    ans = row.get(ans_key)
                    if isinstance(ans, list):
                        if not ans:
                            row_empty = True
                        combined.extend(ans)
                        break
                e, na, mu, ms = _check_turn_sequence(combined)
                row_empty = row_empty or e
                row_non_alt = row_non_alt or na
                row_missing_user = row_missing_user or mu
                row_misplaced_sys = row_misplaced_sys or ms
                if isinstance(row.get("rejected"), list):
                    if not row["rejected"]:
                        row_empty = True
                    e2, na2, mu2, ms2 = _check_turn_sequence(list(prompt) + list(row["rejected"]))
                    row_empty = row_empty or e2
                    row_non_alt = row_non_alt or na2
                    row_missing_user = row_missing_user or mu2
                    row_misplaced_sys = row_misplaced_sys or ms2
            else:
                if not str(prompt or "").strip():
                    row_empty = True
                for ans_key in ("completion", "chosen", "rejected"):
                    if ans_key in row:
                        ans_val = row.get(ans_key)
                        if isinstance(ans_val, list):
                            e2, na2, mu2, ms2 = _check_turn_sequence(ans_val)
                            row_empty = row_empty or e2 or (not ans_val)
                            row_non_alt = row_non_alt or na2
                            row_misplaced_sys = row_misplaced_sys or ms2
                        elif not str(ans_val or "").strip():
                            row_empty = True
        elif "chosen" in row or "rejected" in row:
            for pref_key in ("chosen", "rejected"):
                if pref_key not in row:
                    continue
                pref_val = row.get(pref_key)
                if isinstance(pref_val, list):
                    if not pref_val:
                        row_empty = True
                    e, na, mu, ms = _check_turn_sequence(pref_val)
                    row_empty = row_empty or e
                    row_non_alt = row_non_alt or na
                    row_missing_user = row_missing_user or mu
                    row_misplaced_sys = row_misplaced_sys or ms
                elif not str(pref_val or "").strip():
                    row_empty = True
        elif "text" in row:
            if not str(row.get("text") or "").strip():
                row_empty = True
        else:
            if not _normalized_row_text(row):
                row_empty = True

        total_chars = sum(len(s) for s in _extract_strings(row))
        over_len = total_chars > max_chars

        if row_empty:
            _record("empty_turns", idx)
            row_has_issue = True
        if row_non_alt:
            _record("non_alternating_turns", idx)
            row_has_issue = True
        if row_missing_user:
            _record("missing_user_turn", idx)
            row_has_issue = True
        if row_misplaced_sys:
            _record("misplaced_system_message", idx)
            row_has_issue = True
        if over_len:
            _record("over_length_rows", idx)
            row_has_issue = True

        if row_has_issue:
            issue_rows += 1

    return {
        "total_rows": len(rows),
        "issue_rows": issue_rows,
        "max_chars": max_chars,
        "counts": counts,
        "samples": samples,
    }


def _scrub_value(value: Any, row_counts: dict[str, int]) -> Any:
    """Recursively mask PII/secrets in strings, tallying canonical category counts."""
    if isinstance(value, str):
        masked, found = mask_pii_and_secrets(value)
        for raw_key, n in found.items():
            canonical = _PROVIDER_KEY_MAP.get(raw_key, raw_key)
            row_counts[canonical] = row_counts.get(canonical, 0) + n
        return masked
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in ("role", "type"):
                out[k] = v
            else:
                out[k] = _scrub_value(v, row_counts)
        return out
    if isinstance(value, list):
        return [_scrub_value(item, row_counts) for item in value]
    if isinstance(value, tuple):
        return [_scrub_value(item, row_counts) for item in value]
    return value


def scan_dataset_pii(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_limit: int = 10,
) -> dict[str, Any]:
    """Scan every row for PII and secrets without exposing or returning raw secret values.

    Returns exact per-category counts for ``email``, ``ssn``, ``credit_card``, ``phone``,
    ``api_key``, ``private_key``, and ``bearer_token``, along with ``affected_rows`` and sample
    row indices.
    """
    totals = {cat: 0 for cat in PII_CATEGORIES}
    affected_rows = 0
    affected_indices: list[int] = []

    for idx, row in enumerate(rows):
        row_counts: dict[str, int] = {}
        for text in _extract_strings(row, skip_keys=frozenset({"role", "type"})):
            if not text:
                continue
            _, found = mask_pii_and_secrets(text)
            for raw_key, n in found.items():
                canonical = _PROVIDER_KEY_MAP.get(raw_key, raw_key)
                row_counts[canonical] = row_counts.get(canonical, 0) + n
        if row_counts:
            affected_rows += 1
            if len(affected_indices) < sample_limit:
                affected_indices.append(idx)
            for cat, n in row_counts.items():
                totals[cat] = totals.get(cat, 0) + n

    return {
        "total_rows": len(rows),
        "affected_rows": affected_rows,
        "total_findings": sum(totals.values()),
        "counts": totals,
        "affected_row_indices": affected_indices,
    }


def scrub_dataset_pii(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_limit: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return ``(scrubbed_rows, pii_report)`` with all detected PII/secrets masked."""
    totals = {cat: 0 for cat in PII_CATEGORIES}
    affected_rows = 0
    affected_indices: list[int] = []
    scrubbed: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        row_counts: dict[str, int] = {}
        cleaned = _scrub_value(row, row_counts)
        scrubbed.append(cleaned if isinstance(cleaned, dict) else {"value": cleaned})
        if row_counts:
            affected_rows += 1
            if len(affected_indices) < sample_limit:
                affected_indices.append(idx)
            for cat, n in row_counts.items():
                totals[cat] = totals.get(cat, 0) + n

    report = {
        "total_rows": len(rows),
        "affected_rows": affected_rows,
        "total_findings": sum(totals.values()),
        "counts": totals,
        "affected_row_indices": affected_indices,
        "scrubbed": True,
    }
    return scrubbed, report


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def _exact_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def _stdlib_minhash_params(num_perm: int) -> tuple[list[int], list[int]]:
    rng = random.Random(42)
    a_vals = [rng.randrange(1, _MERSENNE_61) for _ in range(num_perm)]
    b_vals = [rng.randrange(0, _MERSENNE_61) for _ in range(num_perm)]
    return a_vals, b_vals


def _stdlib_minhash_signature(
    shingles: set[str], a_vals: Sequence[int], b_vals: Sequence[int]
) -> tuple[int, ...]:
    if not shingles:
        return (0,) * len(a_vals)
    hashed = [
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
        % _MERSENNE_61
        for s in shingles
    ]
    sig: list[int] = []
    for a, b in zip(a_vals, b_vals, strict=True):
        best = _MERSENNE_61
        for h in hashed:
            val = (a * h + b) % _MERSENNE_61
            best = min(best, val)
        sig.append(best)
    return tuple(sig)


def _choose_lsh_bands(num_perm: int, threshold: float) -> tuple[int, int]:
    """Choose ``(bands, rows_per_band)`` maximizing collision recall at ``threshold``."""
    best_b, best_r = num_perm, 1
    for r in range(1, num_perm + 1):
        if num_perm % r != 0:
            continue
        b = num_perm // r
        # Probability of colliding in at least one band at exact similarity == threshold.
        p_hit = 1.0 - (1.0 - (threshold**r)) ** b
        if p_hit >= 0.97:
            best_b, best_r = b, r
    return best_b, best_r


def deduplicate_near_duplicates(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    ngram_size: int = 5,
    num_perm: int = 128,
) -> tuple[list[dict[str, Any]], int, list[tuple[int, int, float]]]:
    """Detect and remove near-duplicate rows using character 5-gram Jaccard / MinHash LSH.

    Uses ``datasketch`` when installed and falls back cleanly to a deterministic pure-stdlib
    MinHash + LSH banding index when absent. Exact candidate verification guarantees zero
    false-positive removals.

    Returns ``(kept_rows, removed_count, duplicate_pairs)`` where each entry in
    ``duplicate_pairs`` is ``(dropped_index, kept_original_index, jaccard_similarity)``.
    """
    if not 0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
    if not rows:
        return [], 0, []

    use_datasketch = False
    try:
        from datasketch import MinHash, MinHashLSH

        use_datasketch = True
    except ImportError:
        MinHash = None  # type: ignore[assignment]
        MinHashLSH = None  # type: ignore[assignment]

    kept_rows: list[dict[str, Any]] = []
    duplicate_pairs: list[tuple[int, int, float]] = []
    exact_seen: dict[str, int] = {}
    kept_shingles: dict[int, set[str]] = {}

    if use_datasketch:
        lsh_threshold = max(0.1, min(threshold, threshold - 0.05))
        lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
    else:
        a_vals, b_vals = _stdlib_minhash_params(num_perm)
        bands, rows_per_band = _choose_lsh_bands(num_perm, threshold)
        buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(bands)]

    for idx, row in enumerate(rows):
        norm = _normalized_row_text(row)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in exact_seen:
            duplicate_pairs.append((idx, exact_seen[digest], 1.0))
            continue

        shingles = _char_ngrams(norm, ngram_size)
        matched_idx: int | None = None
        matched_sim = 0.0

        if use_datasketch:
            sketch = MinHash(num_perm=num_perm)
            for s in sorted(shingles):
                sketch.update(s.encode("utf-8"))
            candidates = set(lsh.query(sketch))
        else:
            sig = _stdlib_minhash_signature(shingles, a_vals, b_vals)
            candidates = set()
            for band_idx in range(bands):
                start = band_idx * rows_per_band
                band_key = sig[start : start + rows_per_band]
                for cand in buckets[band_idx].get(band_key, ()):
                    candidates.add(cand)

        # For small/medium sets, also include size-compatible kept rows so MinHash variance
        # never misses a true near-duplicate above threshold.
        if len(kept_shingles) <= 500:
            n_cur = len(shingles)
            for kept_idx, prev_shingles in kept_shingles.items():
                n_prev = len(prev_shingles)
                hi = max(n_cur, n_prev)
                lo = min(n_cur, n_prev)
                if hi > 0 and (lo / hi) >= threshold:
                    candidates.add(kept_idx)

        for cand in sorted(candidates):
            sim = _exact_jaccard(shingles, kept_shingles[cand])
            if sim >= threshold and sim > matched_sim:
                matched_idx = cand
                matched_sim = sim

        if matched_idx is not None:
            duplicate_pairs.append((idx, matched_idx, round(matched_sim, 4)))
            continue

        exact_seen[digest] = idx
        kept_shingles[idx] = shingles
        kept_rows.append(dict(row))
        if use_datasketch:
            lsh.insert(idx, sketch)
        else:
            for band_idx in range(bands):
                start = band_idx * rows_per_band
                band_key = sig[start : start + rows_per_band]
                buckets[band_idx].setdefault(band_key, []).append(idx)

    return kept_rows, len(duplicate_pairs), duplicate_pairs


def check_cross_split_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    ngram_size: int = 8,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Measure exact normalized copies and word n-gram overlap between train and held-out splits."""
    train_norms = {_normalized_row_text(row) for row in train_rows}
    train_norms.discard("")

    train_ngram_to_rows: dict[tuple[str, ...], set[int]] = {}
    for t_idx, row in enumerate(train_rows):
        words = _WORD_RE.findall(_normalized_row_text(row))
        for i in range(len(words) - ngram_size + 1):
            gram = tuple(words[i : i + ngram_size])
            train_ngram_to_rows.setdefault(gram, set()).add(t_idx)

    exact_indices: list[int] = []
    ngram_indices: list[int] = []
    high_overlap_count = 0

    for e_idx, row in enumerate(eval_rows):
        norm = _normalized_row_text(row)
        if norm and norm in train_norms:
            exact_indices.append(e_idx)
        words = _WORD_RE.findall(norm)
        if len(words) < ngram_size:
            continue
        covered_by_train: dict[int, set[int]] = {}
        shared_any = False
        for i in range(len(words) - ngram_size + 1):
            gram = tuple(words[i : i + ngram_size])
            hits = train_ngram_to_rows.get(gram)
            if not hits:
                continue
            shared_any = True
            for t_idx in hits:
                covered_by_train.setdefault(t_idx, set()).update(range(i, i + ngram_size))
        if shared_any:
            ngram_indices.append(e_idx)
            max_cov = max(
                (len(positions) / len(words) for positions in covered_by_train.values()),
                default=0.0,
            )
            if max_cov > 0.5:
                high_overlap_count += 1

    return {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "exact_matches": len(exact_indices),
        "exact_match_eval_indices": exact_indices[:sample_limit],
        "ngram_size": ngram_size,
        "ngram_overlap_count": len(ngram_indices),
        "ngram_overlap_eval_indices": ngram_indices[:sample_limit],
        "high_overlap_count": high_overlap_count,
        "clean": len(exact_indices) == 0 and len(ngram_indices) == 0,
    }


def _scan_encrypted_reasoning(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_limit: int = 10,
) -> dict[str, Any]:
    """Scan every row for opaque encrypted reasoning blocks."""
    total_blocks = 0
    affected_rows = 0
    affected_indices: list[int] = []
    for idx, row in enumerate(rows):
        findings = detect_encrypted_reasoning_blocks(row)
        if findings:
            affected_rows += 1
            total_blocks += len(findings)
            if len(affected_indices) < sample_limit:
                affected_indices.append(idx)
    return {
        "total_rows": len(rows),
        "affected_rows": affected_rows,
        "total_blocks": total_blocks,
        "affected_row_indices": affected_indices,
        "stripped": False,
    }


def _compute_group_stats(
    rows: Sequence[Mapping[str, Any]],
    group_by: str,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Compute normalized group counts and distribution stats; refuse if column is missing."""
    from actuator.data.rows import DataRefusal

    all_cols = list(dict.fromkeys(k for r in rows for k in r))
    if group_by not in all_cols:
        raise DataRefusal(
            f"--group-by {group_by!r}: column not found in dataset "
            f"(available columns: {', '.join(all_cols)})"
        )
    counts_by_group: Counter[str] = Counter()
    missing_rows = 0
    for r in rows:
        val = r.get(group_by)
        if (
            val is None
            or (isinstance(val, str) and not val.strip())
            or (isinstance(val, float) and math.isnan(val))
        ):
            missing_rows += 1
        else:
            gkey = val.strip() if isinstance(val, str) else str(val)
            counts_by_group[gkey] += 1
    sizes = sorted(counts_by_group.values())
    dist = {
        "column": group_by,
        "unique_groups": len(counts_by_group),
        "missing_rows": missing_rows,
        "min_rows_per_group": sizes[0] if sizes else 0,
        "median_rows_per_group": round(statistics.median(sizes)) if sizes else 0,
        "max_rows_per_group": sizes[-1] if sizes else 0,
        "top_groups": [{"group": g, "rows": c} for g, c in counts_by_group.most_common(10)],
    }
    return dict(counts_by_group), dist


def curate_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
    dedupe: bool = False,
    scrub_pii: bool = False,
    strip_reasoning_blobs: bool = False,
    group_by: str | None = None,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    max_chars: int = DEFAULT_MAX_CHARS,
    check_near_duplicates: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all quality checks and optionally apply PII scrubbing, encrypted-reasoning stripping,
    and near-duplicate removal.

    Returns ``(curated_rows, report)`` where ``report`` is fully JSON-serializable and never
    contains raw secret values.
    """
    working: list[dict[str, Any]] = [dict(r) for r in rows]

    group_counts: dict[str, int] | None = None
    group_dist: dict[str, Any] | None = None
    if group_by is not None:
        group_counts, group_dist = _compute_group_stats(working, group_by)

    if strip_reasoning_blobs:
        stripped_rows: list[dict[str, Any]] = []
        affected_rows = 0
        affected_indices: list[int] = []
        total_blocks = 0
        for idx, row in enumerate(working):
            cleaned, n_stripped = strip_encrypted_reasoning_blocks(row)
            stripped_rows.append(cleaned if isinstance(cleaned, dict) else {"value": cleaned})
            if n_stripped:
                affected_rows += 1
                total_blocks += n_stripped
                if len(affected_indices) < 10:
                    affected_indices.append(idx)
        working = stripped_rows
        encrypted_reasoning: dict[str, Any] = {
            "total_rows": len(rows),
            "affected_rows": affected_rows,
            "total_blocks": total_blocks,
            "affected_row_indices": affected_indices,
            "stripped": True,
        }
    else:
        encrypted_reasoning = _scan_encrypted_reasoning(working)

    structure = check_structure(working, max_chars=max_chars)

    if scrub_pii:
        working, pii = scrub_dataset_pii(working)
    else:
        pii = scan_dataset_pii(working)
        pii["scrubbed"] = False
    pii["rows_with_encrypted_reasoning"] = encrypted_reasoning["affected_rows"]
    pii["encrypted_reasoning_blocks"] = encrypted_reasoning["total_blocks"]

    if dedupe or check_near_duplicates:
        kept, removed_count, pairs = deduplicate_near_duplicates(
            working, threshold=near_dup_threshold
        )
        near_dup_info: dict[str, Any] = {
            "checked": True,
            "threshold": near_dup_threshold,
            "duplicate_count": removed_count,
            "applied": bool(dedupe),
            "sample_pairs": [
                {"dropped": d, "kept": k, "similarity": s} for d, k, s in pairs[:10]
            ],
        }
        if dedupe:
            working = kept
    else:
        near_dup_info = {
            "checked": False,
            "threshold": near_dup_threshold,
            "duplicate_count": 0,
            "applied": False,
            "sample_pairs": [],
        }

    overlap = (
        check_cross_split_overlap(working, eval_rows) if eval_rows is not None else None
    )

    pii_clean = pii["total_findings"] == 0 or bool(scrub_pii)
    reasoning_clean = encrypted_reasoning["total_blocks"] == 0 or bool(strip_reasoning_blobs)
    overlap_clean = True if overlap is None else bool(overlap["clean"])
    group_clean = True if group_dist is None else (group_dist["missing_rows"] == 0)
    report: dict[str, Any] = {
        "total_rows": len(rows),
        "final_rows": len(working),
        "structure": structure,
        "pii": pii,
        "encrypted_reasoning": encrypted_reasoning,
        "near_duplicates": near_dup_info,
        "cross_split_overlap": overlap,
        **(
            {
                "group_by": group_by,
                "group_counts": group_counts,
                "group_distribution": group_dist,
            }
            if group_by is not None
            else {}
        ),
        "ok": (
            structure["issue_rows"] == 0
            and pii_clean
            and reasoning_clean
            and overlap_clean
            and group_clean
        ),
    }
    return working, report


def quality_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    eval_rows: Sequence[Mapping[str, Any]] | None = None,
    dedupe: bool = False,
    scrub_pii: bool = False,
    strip_reasoning_blobs: bool = False,
    group_by: str | None = None,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    max_chars: int = DEFAULT_MAX_CHARS,
    check_near_duplicates: bool = True,
) -> dict[str, Any]:
    """Compute a unified JSON-serializable dataset quality report."""
    _, report = curate_dataset(
        rows,
        eval_rows=eval_rows,
        dedupe=dedupe,
        scrub_pii=scrub_pii,
        strip_reasoning_blobs=strip_reasoning_blobs,
        group_by=group_by,
        near_dup_threshold=near_dup_threshold,
        max_chars=max_chars,
        check_near_duplicates=check_near_duplicates,
    )
    return report


# ---------------------------------------------------------------------------
# RSI Trace Decontamination, Long-Trace Policy & Entity-Renaming Augmentation
# ---------------------------------------------------------------------------

_DEFAULT_ID_KEYS: tuple[str, ...] = (
    "task_id",
    "instance_id",
    "problem_id",
    "benchmark_id",
    "sample_id",
    "case_id",
    "id",
)
_DEFAULT_REPO_KEYS: tuple[str, ...] = (
    "repo",
    "repository",
    "repo_name",
    "dataset",
    "source_dataset",
    "benchmark",
    "suite",
    "project",
)
_DEFAULT_FILE_KEYS: tuple[str, ...] = (
    "file",
    "file_path",
    "path",
    "files",
    "file_paths",
    "modified_files",
    "patch_files",
    "source_file",
)
_METADATA_CONTAINERS: tuple[str, ...] = ("metadata", "meta", "provenance", "task")
_REPO_URL_PREFIX_RE = re.compile(r"^https?://(?:www\.)?(?:github|gitlab)\.com/", re.IGNORECASE)
_REPO_SLUG_RE = re.compile(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", re.IGNORECASE)
_TRUNCATION_MARKER = "...[truncated]"

_DEFAULT_FQDN_RE = re.compile(
    r"\b[a-z][a-z0-9-]*(?:\.[a-z0-9-]+)+\.(?:svc\.cluster\.local|cluster\.local|internal|local|corp)\b"
)
_DEFAULT_SERVICE_ID_RE = re.compile(
    r"\b(?:"
    r"(?:svc|pod|ns|dep|node|cluster|app|worker|job|cron)[-_][a-z0-9][a-z0-9_-]{1,48}"
    r"|[a-z][a-z0-9_-]{1,36}[-_](?:service|svc|api|worker|db|database|cache|queue|broker|gateway|proxy|pod|node|cluster|backend|frontend|ingress)(?:[-_][a-z0-9]{1,12})?"
    r")\b"
)
_ENTITY_ADJECTIVES: tuple[str, ...] = (
    "amber",
    "cedar",
    "cobalt",
    "coral",
    "flint",
    "granite",
    "hazel",
    "indigo",
    "jasper",
    "linden",
    "maple",
    "nickel",
    "ochre",
    "quartz",
    "saffron",
    "slate",
    "spruce",
    "topaz",
    "umber",
    "verdigris",
)
_ENTITY_NOUNS: tuple[str, ...] = (
    "atlas",
    "beacon",
    "bridge",
    "conduit",
    "delta",
    "engine",
    "forge",
    "harbor",
    "horizon",
    "lantern",
    "ledger",
    "matrix",
    "nexus",
    "orbit",
    "pillar",
    "prism",
    "relay",
    "router",
    "signal",
    "vector",
)


def _norm_repo(value: str) -> str:
    cleaned = _REPO_URL_PREFIX_RE.sub("", value.strip()).strip().strip("/")
    if cleaned.lower().endswith(".git"):
        cleaned = cleaned[:-4]
    return cleaned.lower()


def _norm_file_path(value: str) -> str:
    cleaned = value.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    return cleaned.lower()


def _norm_task_id(value: Any) -> str:
    return str(value).strip().lower()


def _iter_str_values(raw: Any) -> list[str]:
    if isinstance(raw, bool) or raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if isinstance(raw, int):
        return [str(raw)]
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, bool) or item is None:
                continue
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, int):
                out.append(str(item))
        return out
    return []


_DECONTAM_FILE_EXTS: tuple[str, ...] = (".jsonl", ".json", ".parquet", ".csv")


def _looks_like_missing_path(spec: Any, spec_str: str) -> bool:
    """Return True when ``spec`` looks like a local dataset file or explicit filesystem path
    (rather than a repo slug like ``owner/repo``, a git URL, a repo-relative source file path
    like ``src/foo/bar.py``, or a bare task/dataset ID)."""
    if isinstance(spec, Path):
        return True
    low = spec_str.lower()
    if low.endswith(_DECONTAM_FILE_EXTS):
        return True
    if (
        spec_str.startswith(("/", "./", "../", "~/"))
        or spec_str == "~"
        or "\\" in spec_str
        or spec_str.endswith("/")
    ):
        return True
    return False


def _extract_row_decontam_keys(
    row: Mapping[str, Any],
    *,
    id_keys: Sequence[str],
    repo_keys: Sequence[str],
    file_keys: Sequence[str],
) -> tuple[set[str], set[str], set[str]]:
    """Extract normalized ``(task_ids, repos, file_paths)`` from ``row`` and its metadata sub-dicts."""
    containers: list[Mapping[str, Any]] = [row]
    for container_key in _METADATA_CONTAINERS:
        sub = row.get(container_key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    task_ids: set[str] = set()
    repos: set[str] = set()
    file_paths: set[str] = set()
    for mapping in containers:
        for k in id_keys:
            if k in mapping:
                for val in _iter_str_values(mapping.get(k)):
                    task_ids.add(_norm_task_id(val))
        for k in repo_keys:
            if k in mapping:
                for val in _iter_str_values(mapping.get(k)):
                    repos.add(_norm_repo(val))
        for k in file_keys:
            if k in mapping:
                for val in _iter_str_values(mapping.get(k)):
                    file_paths.add(_norm_file_path(val))
    return task_ids, repos, file_paths


def _row_text_digest(row: Mapping[str, Any]) -> str | None:
    norm = _normalized_row_text(row)
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _load_eval_rows_from_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines

        out: list[dict[str, Any]] = []
        for line in iter_jsonl_lines(text):
            obj = json.loads(line.strip())
            if isinstance(obj, Mapping):
                out.append(dict(obj))
        return out
    loaded = json.loads(text)
    if isinstance(loaded, list):
        return [dict(item) for item in loaded if isinstance(item, Mapping)]
    if isinstance(loaded, Mapping):
        for list_key in ("rows", "data", "tasks", "examples", "instances"):
            nested = loaded.get(list_key)
            if isinstance(nested, list):
                return [dict(item) for item in nested if isinstance(item, Mapping)]
        return [dict(loaded)]
    return []


def exclude_datasets_of(
    rows: Sequence[Mapping[str, Any]],
    eval_paths_or_repos: str | Path | Mapping[str, Any] | Sequence[str | Path | Mapping[str, Any]],
    *,
    id_keys: Sequence[str] = _DEFAULT_ID_KEYS,
    repo_keys: Sequence[str] = _DEFAULT_REPO_KEYS,
    file_keys: Sequence[str] = _DEFAULT_FILE_KEYS,
    text_exact_match: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decontaminate training traces against evaluation datasets, repositories, files, and task IDs.

    Inspired by file/repo/task-ID level trace decontamination (``--exclude-datasets-of``): removes
    any training row whose task/instance ID, repository/dataset name, touched file path, or exact
    normalized content matches any item in ``eval_paths_or_repos``.

    ``eval_paths_or_repos`` accepts a single entry or sequence of:
    - Local ``.jsonl`` / ``.json`` eval dataset files (extracts task IDs, repos, files, and texts)
    - Local task directories (extracts child task directory names and nested ``.jsonl``/``.json``)
    - Inline eval row mappings (``dict``)
    - Raw strings naming a repo slug (``owner/repo``), file path (``src/foo/bar.py``), dataset,
      or task/instance ID.

    Never mutates ``rows``. Returns ``(kept_rows, report)``.
    """
    if isinstance(eval_paths_or_repos, (str, Path, Mapping)):
        raw_specs: list[Any] = [eval_paths_or_repos]
    else:
        raw_specs = list(eval_paths_or_repos)

    banned_ids: set[str] = set()
    banned_repos: set[str] = set()
    banned_files: set[str] = set()
    banned_digests: set[str] = set()
    eval_sources: list[str] = []

    def _ingest_eval_row(erow: Mapping[str, Any]) -> None:
        e_ids, e_repos, e_files = _extract_row_decontam_keys(
            erow, id_keys=id_keys, repo_keys=repo_keys, file_keys=file_keys
        )
        banned_ids.update(e_ids)
        banned_repos.update(e_repos)
        banned_files.update(e_files)
        if text_exact_match:
            dig = _row_text_digest(erow)
            if dig is not None:
                banned_digests.add(dig)

    for spec in raw_specs:
        if isinstance(spec, Mapping):
            eval_sources.append("<inline_row>")
            _ingest_eval_row(spec)
            continue
        spec_str = str(spec).strip()
        if not spec_str:
            continue
        eval_sources.append(spec_str)
        candidate = Path(spec_str).expanduser()
        if candidate.is_file():
            if candidate.suffix.lower() in (".jsonl", ".json"):
                for erow in _load_eval_rows_from_file(candidate):
                    _ingest_eval_row(erow)
            else:
                banned_files.add(_norm_file_path(spec_str))
                banned_files.add(_norm_file_path(candidate.name))
            continue
        if candidate.is_dir():
            for child in sorted(candidate.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    banned_ids.add(_norm_task_id(child.name))
                elif child.is_file() and child.suffix.lower() in (".jsonl", ".json"):
                    for erow in _load_eval_rows_from_file(child):
                        _ingest_eval_row(erow)
            continue

        if _looks_like_missing_path(spec, spec_str):
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(
                f"--exclude-datasets-of path does not exist: {spec_str!r}. Pass an existing "
                "eval file or directory, a repo slug (owner/repo), or a task ID.",
                code="refused",
                facts={"exclude_spec": spec_str},
            )

        # Raw identifier string: classify as repo slug, repo-relative file path, or task/dataset ID.
        norm_repo = _norm_repo(spec_str)
        norm_id = _norm_task_id(spec_str)
        is_repo_url = bool(_REPO_URL_PREFIX_RE.match(spec_str))
        is_multi_seg_file = not is_repo_url and spec_str.count("/") >= 2
        if is_multi_seg_file:
            banned_files.add(_norm_file_path(spec_str))
            banned_ids.add(norm_id)
        elif is_repo_url or _REPO_SLUG_RE.match(norm_repo):
            banned_repos.add(norm_repo)
            # A 2-segment identifier with a dot (e.g. "chartjs/Chart.js" or "src/app.py")
            # can match either a dotted owner/repo slug or a 2-segment relative file path.
            if not is_repo_url and "/" in spec_str and "." in spec_str.rsplit("/", 1)[-1]:
                banned_files.add(_norm_file_path(spec_str))
        else:
            banned_ids.add(norm_id)
            banned_repos.add(norm_repo)

    kept: list[dict[str, Any]] = []
    excluded_by_reason: dict[str, int] = {
        "task_id": 0,
        "repo": 0,
        "file_path": 0,
        "exact_text": 0,
    }
    sample_excluded: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            kept.append({"value": copy.deepcopy(row)})
            continue
        r_ids, r_repos, r_files = _extract_row_decontam_keys(
            row, id_keys=id_keys, repo_keys=repo_keys, file_keys=file_keys
        )
        reason: str | None = None
        matched: str | None = None

        hit_ids = r_ids & banned_ids
        if hit_ids:
            reason, matched = "task_id", sorted(hit_ids)[0]
        else:
            hit_repos = r_repos & banned_repos
            if hit_repos:
                reason, matched = "repo", sorted(hit_repos)[0]
            else:
                hit_files = r_files & banned_files
                if not hit_files and r_files and banned_files:
                    for rf in sorted(r_files):
                        for bf in banned_files:
                            if rf.endswith(f"/{bf}") or bf.endswith(f"/{rf}"):
                                hit_files.add(rf)
                                break
                        if hit_files:
                            break
                if hit_files:
                    reason, matched = "file_path", sorted(hit_files)[0]
                elif text_exact_match and banned_digests:
                    dig = _row_text_digest(row)
                    if dig is not None and dig in banned_digests:
                        reason, matched = "exact_text", dig[:16]

        if reason is not None:
            excluded_by_reason[reason] += 1
            if len(sample_excluded) < 20:
                sample_excluded.append({"index": idx, "reason": reason, "matched": matched})
        else:
            kept.append(copy.deepcopy(dict(row)))

    excluded_total = len(rows) - len(kept)
    report: dict[str, Any] = {
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "excluded_rows": excluded_total,
        "excluded_by_reason": excluded_by_reason,
        "eval_sources": eval_sources,
        "sample_excluded": sample_excluded,
    }
    return kept, report


def _measure_text_length(
    text: str,
    *,
    unit: Literal["chars", "tokens"],
    token_estimator: Callable[[str], int] | None,
) -> int:
    if not text:
        return 0
    if unit == "chars":
        return len(text)
    if token_estimator is not None:
        return max(0, int(token_estimator(text)))
    return max(1, math.ceil(len(text) / 4))


def _measure_row_length(
    row: Mapping[str, Any],
    *,
    unit: Literal["chars", "tokens"],
    token_estimator: Callable[[str], int] | None,
) -> int:
    return sum(
        _measure_text_length(s, unit=unit, token_estimator=token_estimator)
        for s in _extract_strings(row)
    )


def _trim_string_to_budget(
    text: str,
    max_units: int,
    *,
    unit: Literal["chars", "tokens"],
    token_estimator: Callable[[str], int] | None,
) -> str:
    if max_units <= 0:
        return ""
    if _measure_text_length(text, unit=unit, token_estimator=token_estimator) <= max_units:
        return text
    if unit == "chars":
        if max_units <= len(_TRUNCATION_MARKER):
            return text[:max_units]
        return text[: max_units - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
    # Token unit: binary search largest prefix whose measured length (with marker) fits max_units.
    marker_len = _measure_text_length(
        _TRUNCATION_MARKER, unit=unit, token_estimator=token_estimator
    )
    use_marker = max_units > marker_len
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = (text[:mid] + _TRUNCATION_MARKER) if use_marker else text[:mid]
        if _measure_text_length(candidate, unit=unit, token_estimator=token_estimator) <= max_units:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _truncate_row(
    row: dict[str, Any],
    limit: int,
    *,
    unit: Literal["chars", "tokens"],
    token_estimator: Callable[[str], int] | None,
) -> dict[str, Any]:
    """Explicit opt-in truncation preserving system/first-user/final-assistant turns when possible."""
    out = copy.deepcopy(row)
    if isinstance(out.get("messages"), list) and out["messages"]:
        msgs = out["messages"]
        # Drop middle turns first so the final assistant answer stays intact whenever possible.
        if len(msgs) > 3:
            head_end = 2 if str(msgs[0].get("role", "")).lower() == "system" else 1
            head = msgs[:head_end]
            middle = list(msgs[head_end:-1])
            tail = [msgs[-1]]
            while middle:
                cand_msgs = [*head, *middle, *tail]
                out["messages"] = cand_msgs
                if _measure_row_length(out, unit=unit, token_estimator=token_estimator) <= limit:
                    return out
                middle.pop(0)
            out["messages"] = [*head, *tail]
            if _measure_row_length(out, unit=unit, token_estimator=token_estimator) <= limit:
                return out
        # Still over budget: trim longest message text(s) cleanly with marker.
        for msg in out["messages"]:
            if _measure_row_length(out, unit=unit, token_estimator=token_estimator) <= limit:
                break
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                over = _measure_row_length(out, unit=unit, token_estimator=token_estimator) - limit
                cur_len = _measure_text_length(
                    msg["content"], unit=unit, token_estimator=token_estimator
                )
                target = max(0, cur_len - over)
                msg["content"] = _trim_string_to_budget(
                    msg["content"], target, unit=unit, token_estimator=token_estimator
                )
        return out

    for key in ("completion", "chosen", "rejected", "text", "prompt"):
        if _measure_row_length(out, unit=unit, token_estimator=token_estimator) <= limit:
            break
        val = out.get(key)
        if isinstance(val, str):
            over = _measure_row_length(out, unit=unit, token_estimator=token_estimator) - limit
            cur_len = _measure_text_length(val, unit=unit, token_estimator=token_estimator)
            target = max(0, cur_len - over)
            out[key] = _trim_string_to_budget(
                val, target, unit=unit, token_estimator=token_estimator
            )
    return out


def apply_long_trace_policy(
    rows: Sequence[Mapping[str, Any]],
    max_chars_or_tokens: int,
    policy: Literal["drop", "truncate"] = "drop",
    *,
    unit: Literal["chars", "tokens"] = "chars",
    token_estimator: Callable[[str], int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce a length cap on training traces, defaulting to ``policy="drop"``.

    Never silently truncates final answers: ``policy="drop"`` (default) discards over-length
    traces cleanly, while explicit ``policy="truncate"`` shortens traces with an explicit
    ``...[truncated]`` marker and records every affected index in the returned report.
    Never mutates ``rows``.
    """
    if isinstance(max_chars_or_tokens, bool) or not isinstance(max_chars_or_tokens, int) or max_chars_or_tokens <= 0:
        raise ValueError(
            f"max_chars_or_tokens must be a positive integer, got {max_chars_or_tokens!r}"
        )
    if policy not in ("drop", "truncate"):
        raise ValueError(f"policy must be 'drop' or 'truncate', got {policy!r}")
    if unit not in ("chars", "tokens"):
        raise ValueError(f"unit must be 'chars' or 'tokens', got {unit!r}")

    result: list[dict[str, Any]] = []
    dropped_rows = 0
    truncated_rows = 0
    affected_indices: list[int] = []

    for idx, row in enumerate(rows):
        row_dict = dict(row) if isinstance(row, Mapping) else {"value": row}
        measured = _measure_row_length(row_dict, unit=unit, token_estimator=token_estimator)
        if measured <= max_chars_or_tokens:
            result.append(copy.deepcopy(row_dict))
            continue
        affected_indices.append(idx)
        if policy == "drop":
            dropped_rows += 1
        else:
            truncated_rows += 1
            result.append(
                _truncate_row(
                    row_dict,
                    max_chars_or_tokens,
                    unit=unit,
                    token_estimator=token_estimator,
                )
            )

    report: dict[str, Any] = {
        "policy": policy,
        "unit": unit,
        "limit": int(max_chars_or_tokens),
        "total_rows": len(rows),
        "kept_rows": len(result),
        "dropped_rows": dropped_rows,
        "truncated_rows": truncated_rows,
        "affected_indices": affected_indices[:20],
    }
    return result, report


def _discover_entities(
    row: Mapping[str, Any],
    compiled_patterns: Sequence[re.Pattern[str]],
) -> list[str]:
    """Deterministically discover unique service/host/identifier entities in ``row``."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(ent: str) -> None:
        cleaned = ent.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    for meta_key in ("entities", "services", "service_name"):
        if meta_key in row:
            for item in _iter_str_values(row.get(meta_key)):
                _add(item)

    for text in _extract_strings(row):
        claimed_spans: list[tuple[int, int]] = []
        for pat in compiled_patterns:
            for match in pat.finditer(text):
                start, end = match.span()
                if any(s <= start and end <= e for s, e in claimed_spans):
                    continue
                claimed_spans.append((start, end))
                _add(match.group(0))
    return found


def _synthetic_alias_for(entity: str, rng: random.Random, used: set[str]) -> str:
    """Generate a deterministic, non-colliding synthetic alias matching ``entity``'s shape."""
    is_fqdn = "." in entity
    sep = "_" if ("_" in entity and "-" not in entity) else "-"
    for _ in range(1024):
        adj = _ENTITY_ADJECTIVES[rng.randrange(len(_ENTITY_ADJECTIVES))]
        noun = _ENTITY_NOUNS[rng.randrange(len(_ENTITY_NOUNS))]
        num = rng.randrange(10, 99)
        if is_fqdn:
            domain = "svc.cluster.local" if "svc.cluster.local" in entity else "internal"
            cand = f"{adj}-{noun}-{num}.{domain}"
        else:
            cand = f"svc{sep}{adj}{sep}{noun}{sep}{num}"
        if cand not in used and cand != entity:
            used.add(cand)
            return cand
    # Deterministic fallback if alias space exhausted
    suffix = len(used) + 1
    cand = f"svc{sep}entity{sep}{suffix}.internal" if is_fqdn else f"svc{sep}entity{sep}{suffix}"
    used.add(cand)
    return cand


def _apply_entity_map(obj: Any, pattern: re.Pattern[str], mapping: Mapping[str, str]) -> Any:
    """Recursively apply single-pass entity replacement across all non-structural text fields."""
    if isinstance(obj, str):
        return pattern.sub(lambda m: mapping[m.group(0)], obj)
    if isinstance(obj, list):
        return [_apply_entity_map(item, pattern, mapping) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_apply_entity_map(item, pattern, mapping) for item in obj)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _SKIP_TEXT_KEYS:
                out[k] = copy.deepcopy(v)
            else:
                out[k] = _apply_entity_map(v, pattern, mapping)
        return out
    return copy.deepcopy(obj)


def _call_verify_fn(
    verify_fn: Callable[..., Any],
    renamed_row: dict[str, Any],
    mapping: dict[str, str],
) -> bool:
    sig = inspect.signature(verify_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 2:
        return bool(verify_fn(renamed_row, mapping))
    return bool(verify_fn(renamed_row))


def augment_entity_renaming(
    rows: Sequence[Mapping[str, Any]],
    seed: int = 0,
    verify_fn: Callable[..., bool] | None = None,
    *,
    entity_patterns: Sequence[str | re.Pattern[str]] | None = None,
    include_originals: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically rename services, hostnames, and identifiers across traces.

    Komodor-style trace augmentation: builds a per-row 1-to-1 bijection from discovered service
    names, pod/namespace identifiers, and internal FQDNs (plus any custom ``entity_patterns``)
    to synthetic aliases using a seed-deterministic PRNG, applies all substitutions in a single
    boundary-safe pass, and optionally runs ``verify_fn(renamed_row, mapping)`` (or 1-arg
    ``verify_fn(renamed_row)``) to gate augmented rows.

    Never mutates ``rows``. Returns ``(augmented_rows, report)``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if entity_patterns is not None:
        compiled: list[re.Pattern[str]] = [
            p if isinstance(p, re.Pattern) else re.compile(p) for p in entity_patterns
        ]
    else:
        compiled = [_DEFAULT_FQDN_RE, _DEFAULT_SERVICE_ID_RE]

    augmented: list[dict[str, Any]] = []
    renamed_rows = 0
    unchanged_rows = 0
    verified_passed = 0
    verified_rejected = 0
    total_entities = 0
    sample_mappings: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        row_copy = copy.deepcopy(dict(row)) if isinstance(row, Mapping) else {"value": copy.deepcopy(row)}
        if include_originals:
            augmented.append(copy.deepcopy(row_copy))

        entities = _discover_entities(row_copy, compiled)
        if not entities:
            unchanged_rows += 1
            if not include_originals:
                augmented.append(row_copy)
            continue

        digest = hashlib.sha256(f"{seed}:{idx}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        used: set[str] = set(entities)
        mapping: dict[str, str] = {
            ent: _synthetic_alias_for(ent, rng, used) for ent in entities
        }
        ordered = sorted(mapping.keys(), key=len, reverse=True)
        alternation = "|".join(re.escape(k) for k in ordered)
        replace_re = re.compile(rf"(?<![A-Za-z0-9_-])(?:{alternation})(?![A-Za-z0-9_-])")
        renamed = _apply_entity_map(row_copy, replace_re, mapping)

        if verify_fn is not None:
            if not _call_verify_fn(verify_fn, renamed, dict(mapping)):
                verified_rejected += 1
                continue
            verified_passed += 1

        renamed_rows += 1
        total_entities += len(mapping)
        if len(sample_mappings) < 10:
            sample_mappings.append({"index": idx, "mapping": dict(mapping)})
        augmented.append(renamed)

    report: dict[str, Any] = {
        "seed": int(seed),
        "total_rows": len(rows),
        "augmented_rows": len(augmented),
        "renamed_rows": renamed_rows,
        "unchanged_rows": unchanged_rows,
        "verified_passed": verified_passed,
        "verified_rejected": verified_rejected,
        "total_entities_renamed": total_entities,
        "sample_mappings": sample_mappings,
    }
    return augmented, report
