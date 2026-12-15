"""Dataset quality engine: structural checks, PII/secrets scanning, near-dedup, and split overlap.

Pure standard library with optional ``datasketch`` acceleration (falling back cleanly to a
deterministic stdlib MinHash + LSH implementation when ``datasketch`` is not installed). Zero
PyTorch imports at top level.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.eval.providers import mask_pii_and_secrets

__all__ = [
    "DEFAULT_MAX_CHARS",
    "DEFAULT_NEAR_DUP_THRESHOLD",
    "ENCRYPTED_REASONING_BLOCK_TYPES",
    "ENCRYPTED_REASONING_KEYS",
    "PII_CATEGORIES",
    "check_cross_split_overlap",
    "check_structure",
    "curate_dataset",
    "deduplicate_near_duplicates",
    "detect_encrypted_reasoning_blocks",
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
