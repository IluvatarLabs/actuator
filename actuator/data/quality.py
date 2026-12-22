"""Dataset quality engine: structural checks, PII/secrets scanning, near-dedup, and decontamination.

Pure standard library with optional ``datasketch`` acceleration. Zero PyTorch imports at top level.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.net.redact import mask_pii_and_secrets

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
    "home_path",
    "api_key",
    "private_key",
    "bearer_token",
    "github_token",
    "aws_access_key",
    "google_api_key",
    "jwt",
    "url_credentials",
    "query_secret",
)
_PROVIDER_KEY_MAP = {
    **{c: c for c in PII_CATEGORIES},
    "api_secret": "api_key",
}
_SKIP_TEXT_KEYS = frozenset({"role", "type", "provenance"})
_MERSENNE_61 = (1 << 61) - 1
_WORD_RE = re.compile(r"\w+")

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
    {"redacted_thinking", "encrypted_reasoning"}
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
    if not isinstance(value, str) or not value.strip():
        return False
    if str(parent.get("type") or "").strip().lower() in _REASONING_CONTEXT_TYPES:
        return True
    if any(k in parent for k in _REASONING_CONTEXT_KEYS):
        return True
    cleaned = value.strip()
    return len(cleaned) >= 32 and bool(_OPAQUE_TOKEN_RE.match(cleaned))


def _is_encrypted_reasoning_block_dict(obj: Mapping[str, Any]) -> bool:
    btype = str(obj.get("type") or "").strip().lower()
    if btype in ENCRYPTED_REASONING_BLOCK_TYPES:
        return True
    return btype == "reasoning" and obj.get("encrypted_content") not in (None, "", [], {})


def detect_encrypted_reasoning_blocks(obj: Any, *, _path: str = "$") -> list[dict[str, Any]]:
    """Recursively find opaque encrypted reasoning blobs without returning raw blob content."""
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
            btype = str(obj.get("type") or "encrypted_reasoning")
            raw_len = sum(
                len(str(v))
                for k, v in obj.items()
                if k in ENCRYPTED_REASONING_KEYS or k in ("data", "signature", "content")
            )
            return [{"path": _path, "key": btype, "block_type": btype, "length": raw_len}]
        for key, value in obj.items():
            key_str = str(key)
            child_path = f"{_path}.{key}"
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
            elif key_str == "signature" and _is_signature_encrypted_blob(obj, value):
                findings.append(
                    {
                        "path": child_path,
                        "key": "signature",
                        "block_type": str(obj.get("type") or "signature"),
                        "length": len(str(value)),
                    }
                )
            else:
                findings.extend(detect_encrypted_reasoning_blocks(value, _path=child_path))
    return findings


def strip_encrypted_reasoning_blocks(obj: Any) -> tuple[Any, int]:
    """Return a deep-cleaned copy with opaque encrypted reasoning blocks stripped, plus count."""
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
            c_item, n = strip_encrypted_reasoning_blocks(item)
            total += n
            out_items.append(c_item)
        return (tuple(out_items) if isinstance(obj, tuple) else out_items), total
    if isinstance(obj, Mapping):
        if _is_encrypted_reasoning_block_dict(obj):
            return {}, 1
        out_dict: dict[str, Any] = {}
        total = 0
        for key, value in obj.items():
            key_str = str(key)
            if (key_str in ENCRYPTED_REASONING_KEYS and value not in (None, "", [], {})) or (
                key_str == "signature" and _is_signature_encrypted_blob(obj, value)
            ):
                total += 1
                continue
            c_key = key
            if isinstance(key, str):
                c_key, kn = strip_encrypted_reasoning_blocks(key)
                total += kn
            c_val, vn = strip_encrypted_reasoning_blocks(value)
            total += vn
            out_dict[c_key] = c_val
        return out_dict, total
    return copy.deepcopy(obj), 0


def _extract_strings(value: Any, *, skip_keys: frozenset[str] = _SKIP_TEXT_KEYS) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [
            s
            for k, v in value.items()
            if k not in skip_keys
            for s in _extract_strings(v, skip_keys=skip_keys)
        ]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _extract_strings(item, skip_keys=skip_keys)]
    return []


def _normalized_row_text(row: Mapping[str, Any]) -> str:
    return " ".join(" ".join(_extract_strings(row)).lower().split())


def _turn_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping):
                pieces.extend(
                    v
                    for k in ("text", "content", "input_text")
                    if isinstance(v := part.get(k), str)
                )
        return " ".join(pieces)
    return ""


def _turn_is_empty(turn: Mapping[str, Any]) -> bool:
    if turn.get("tool_calls"):
        return False
    content = turn.get("content")
    if isinstance(content, list) and any(
        isinstance(p, Mapping) and p.get("type") in ("image", "image_url", "audio", "video")
        for p in content
    ):
        return False
    return not _turn_text(content).strip()


def _check_turn_sequence(turns: Sequence[Any]) -> tuple[bool, bool, bool, bool]:
    empty_turn = non_alt = misplaced_sys = has_user = False
    last_role: str | None = None
    for idx, turn in enumerate(turns):
        if not isinstance(turn, Mapping):
            empty_turn = True
            continue
        role = str(turn.get("role") or "").strip().lower()
        if role == "system":
            misplaced_sys = misplaced_sys or idx > 0
            empty_turn = empty_turn or _turn_is_empty(turn)
            continue
        if role == "user":
            has_user = True
        empty_turn = empty_turn or _turn_is_empty(turn)
        if role in ("user", "assistant"):
            if last_role == role:
                non_alt = True
            last_role = role
        elif role == "tool":
            last_role = "tool"
    return empty_turn, non_alt, not has_user, misplaced_sys


def _check_row_structure(row: Mapping[str, Any]) -> tuple[bool, bool, bool, bool]:
    empty = non_alt = miss_user = mis_sys = False

    def _merge(turns: Sequence[Any], *, check_user: bool = True) -> None:
        nonlocal empty, non_alt, miss_user, mis_sys
        e, na, mu, ms = _check_turn_sequence(turns)
        empty = empty or e
        non_alt = non_alt or na
        mis_sys = mis_sys or ms
        if check_user:
            miss_user = miss_user or mu

    if isinstance(row.get("messages"), list):
        _merge(row["messages"])
    elif "prompt" in row:
        prompt = row.get("prompt")
        if isinstance(prompt, list):
            combined = list(prompt)
            for key in ("completion", "chosen"):
                ans = row.get(key)
                if isinstance(ans, list):
                    empty = empty or not ans
                    combined.extend(ans)
                    break
            _merge(combined)
            rej = row.get("rejected")
            if isinstance(rej, list):
                empty = empty or not rej
                _merge(list(prompt) + list(rej))
        else:
            empty = empty or not str(prompt or "").strip()
            for key in ("completion", "chosen", "rejected"):
                if key in row:
                    val = row.get(key)
                    if isinstance(val, list):
                        empty = empty or not val
                        _merge(val, check_user=False)
                    elif not str(val or "").strip():
                        empty = True
    elif "chosen" in row or "rejected" in row:
        for key in ("chosen", "rejected"):
            if key not in row:
                continue
            val = row.get(key)
            if isinstance(val, list):
                empty = empty or not val
                _merge(val)
            elif not str(val or "").strip():
                empty = True
    elif "text" in row:
        empty = not str(row.get("text") or "").strip()
    else:
        empty = not _normalized_row_text(row)
    return empty, non_alt, miss_user, mis_sys


def check_structure(
    rows: Sequence[Mapping[str, Any]], *, max_chars: int = DEFAULT_MAX_CHARS, sample_limit: int = 10
) -> dict[str, Any]:
    """Run structural quality checks across dataset rows."""
    counts = {
        "empty_turns": 0,
        "non_alternating_turns": 0,
        "missing_user_turn": 0,
        "misplaced_system_message": 0,
        "over_length_rows": 0,
    }
    samples: dict[str, list[int]] = {k: [] for k in counts}
    issue_rows = 0

    def _rec(key: str, idx: int) -> None:
        counts[key] += 1
        if len(samples[key]) < sample_limit:
            samples[key].append(idx)

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            _rec("empty_turns", idx)
            issue_rows += 1
            continue
        empty, non_alt, miss_user, mis_sys = _check_row_structure(row)
        over_len = sum(len(s) for s in _extract_strings(row)) > max_chars
        flags = (
            ("empty_turns", empty),
            ("non_alternating_turns", non_alt),
            ("missing_user_turn", miss_user),
            ("misplaced_system_message", mis_sys),
            ("over_length_rows", over_len),
        )
        had = False
        for k, flag in flags:
            if flag:
                _rec(k, idx)
                had = True
        if had:
            issue_rows += 1

    return {
        "total_rows": len(rows),
        "issue_rows": issue_rows,
        "max_chars": max_chars,
        "counts": counts,
        "samples": samples,
    }


def _tally_pii(found: Mapping[str, int], target: dict[str, int]) -> None:
    for raw_key, n in found.items():
        canonical = _PROVIDER_KEY_MAP.get(raw_key, raw_key)
        target[canonical] = target.get(canonical, 0) + n


def _scrub_value(value: Any, row_counts: dict[str, int]) -> Any:
    if isinstance(value, str):
        masked, found = mask_pii_and_secrets(value)
        _tally_pii(found, row_counts)
        return masked
    if isinstance(value, Mapping):
        return {
            k: (v if k in ("role", "type") else _scrub_value(v, row_counts))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_scrub_value(item, row_counts) for item in value]
    return value


def scan_dataset_pii(
    rows: Sequence[Mapping[str, Any]], *, sample_limit: int = 10
) -> dict[str, Any]:
    """Scan every row for PII and secrets without exposing raw secret values."""
    totals = {cat: 0 for cat in PII_CATEGORIES}
    affected_rows = 0
    affected_indices: list[int] = []
    for idx, row in enumerate(rows):
        row_counts: dict[str, int] = {}
        for text in _extract_strings(row, skip_keys=frozenset({"role", "type"})):
            if text:
                _, found = mask_pii_and_secrets(text)
                _tally_pii(found, row_counts)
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
    rows: Sequence[Mapping[str, Any]], *, sample_limit: int = 10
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
    return scrubbed, {
        "total_rows": len(rows),
        "affected_rows": affected_rows,
        "total_findings": sum(totals.values()),
        "counts": totals,
        "affected_row_indices": affected_indices,
        "scrubbed": True,
    }


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    if not text:
        return set()
    return {text} if len(text) < n else {text[i : i + n] for i in range(len(text) - n + 1)}


def _exact_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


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
    return tuple(
        min((a * h + b) % _MERSENNE_61 for h in hashed) for a, b in zip(a_vals, b_vals, strict=True)
    )


def _choose_lsh_bands(num_perm: int, threshold: float) -> tuple[int, int]:
    best_b = num_perm
    best_r = 1
    for r in range(1, num_perm + 1):
        if num_perm % r == 0:
            b = num_perm // r
            if 1.0 - (1.0 - (threshold**r)) ** b >= 0.97:
                best_b = b
                best_r = r
    return best_b, best_r


def _load_datasketch() -> tuple[Any, Any] | None:
    try:
        mod = importlib.import_module("datasketch")
        return mod.MinHash, mod.MinHashLSH
    except ImportError:
        return None


def deduplicate_near_duplicates(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    ngram_size: int = 5,
    num_perm: int = 128,
) -> tuple[list[dict[str, Any]], int, list[tuple[int, int, float]]]:
    """Detect and remove near-duplicate rows using character 5-gram Jaccard / MinHash LSH."""
    if not 0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
    if not rows:
        return [], 0, []

    ds = _load_datasketch()
    kept_rows: list[dict[str, Any]] = []
    duplicate_pairs: list[tuple[int, int, float]] = []
    exact_seen: dict[str, int] = {}
    kept_shingles: dict[int, set[str]] = {}

    if ds is not None:
        minhash_cls, lsh_cls = ds
        lsh = lsh_cls(threshold=max(0.1, min(threshold, threshold - 0.05)), num_perm=num_perm)
        a_vals = b_vals = []
        bands = rows_per_band = 0
        buckets: list[dict[tuple[int, ...], list[int]]] = []
    else:
        minhash_cls = lsh = None
        rng = random.Random(42)
        a_vals = [rng.randrange(1, _MERSENNE_61) for _ in range(num_perm)]
        b_vals = [rng.randrange(0, _MERSENNE_61) for _ in range(num_perm)]
        bands, rows_per_band = _choose_lsh_bands(num_perm, threshold)
        buckets = [{} for _ in range(bands)]

    for idx, row in enumerate(rows):
        norm = _normalized_row_text(row)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in exact_seen:
            duplicate_pairs.append((idx, exact_seen[digest], 1.0))
            continue

        shingles = _char_ngrams(norm, ngram_size)
        if minhash_cls is not None and lsh is not None:
            sketch = minhash_cls(num_perm=num_perm)
            for s in sorted(shingles):
                sketch.update(s.encode("utf-8"))
            candidates = set(lsh.query(sketch))
            sig: tuple[int, ...] = ()
        else:
            sketch = None
            sig = _stdlib_minhash_signature(shingles, a_vals, b_vals)
            candidates = {
                cand
                for b_idx in range(bands)
                for cand in buckets[b_idx].get(
                    sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band], ()
                )
            }

        if len(kept_shingles) <= 500:
            n_cur = len(shingles)
            for kept_idx, prev in kept_shingles.items():
                hi = max(n_cur, len(prev))
                lo = min(n_cur, len(prev))
                if hi > 0 and (lo / hi) >= threshold:
                    candidates.add(kept_idx)

        matched_idx = None
        matched_sim = 0.0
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
        if lsh is not None and sketch is not None:
            lsh.insert(idx, sketch)
        else:
            for b_idx in range(bands):
                key = sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
                buckets[b_idx].setdefault(key, []).append(idx)

    return kept_rows, len(duplicate_pairs), duplicate_pairs


def check_cross_split_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    ngram_size: int = 8,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Measure exact normalized copies and word n-gram overlap between train and held-out splits."""
    train_norms = {_normalized_row_text(r) for r in train_rows} - {""}
    train_ngram_to_rows: dict[tuple[str, ...], set[int]] = {}
    for t_idx, row in enumerate(train_rows):
        words = _WORD_RE.findall(_normalized_row_text(row))
        for i in range(len(words) - ngram_size + 1):
            train_ngram_to_rows.setdefault(tuple(words[i : i + ngram_size]), set()).add(t_idx)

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
        covered: dict[int, set[int]] = {}
        for i in range(len(words) - ngram_size + 1):
            for t_idx in train_ngram_to_rows.get(tuple(words[i : i + ngram_size]), ()):
                covered.setdefault(t_idx, set()).update(range(i, i + ngram_size))
        if covered:
            ngram_indices.append(e_idx)
            if max(len(pos) / len(words) for pos in covered.values()) > 0.5:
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
        "clean": not exact_indices and not ngram_indices,
    }


def _handle_encrypted_reasoning(
    rows: list[dict[str, Any]], *, strip: bool, total_rows: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    affected = total_blocks = 0
    indices: list[int] = []
    for idx, row in enumerate(rows):
        if strip:
            cleaned, n = strip_encrypted_reasoning_blocks(row)
            out_rows.append(cleaned if isinstance(cleaned, dict) else {"value": cleaned})
        else:
            n = len(detect_encrypted_reasoning_blocks(row))
            out_rows.append(row)
        if n:
            affected += 1
            total_blocks += n
            if len(indices) < 10:
                indices.append(idx)
    return out_rows, {
        "total_rows": total_rows,
        "affected_rows": affected,
        "total_blocks": total_blocks,
        "affected_row_indices": indices,
        "stripped": bool(strip),
    }


def _compute_group_stats(
    rows: Sequence[Mapping[str, Any]], group_by: str
) -> tuple[dict[str, int], dict[str, Any]]:
    from actuator.data.rows import DataRefusal

    all_cols = list(dict.fromkeys(k for r in rows for k in r))
    if group_by not in all_cols:
        raise DataRefusal(
            (
                f"--group-by {group_by!r}: column not found in dataset (available columns: "
                f"{', '.join(all_cols)})"
            )
        )
    counts: Counter[str] = Counter()
    missing = 0
    for r in rows:
        val = r.get(group_by)
        if (
            val is None
            or (isinstance(val, str) and not val.strip())
            or (isinstance(val, float) and math.isnan(val))
        ):
            missing += 1
        else:
            counts[val.strip() if isinstance(val, str) else str(val)] += 1
    sizes = sorted(counts.values())
    return dict(counts), {
        "column": group_by,
        "unique_groups": len(counts),
        "missing_rows": missing,
        "min_rows_per_group": sizes[0] if sizes else 0,
        "median_rows_per_group": round(statistics.median(sizes)) if sizes else 0,
        "max_rows_per_group": sizes[-1] if sizes else 0,
        "top_groups": [{"group": g, "rows": c} for g, c in counts.most_common(10)],
    }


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
    """Run all quality checks and optionally apply PII scrubbing, blob stripping, and deduplication."""
    working = [dict(r) for r in rows]
    group_counts, group_dist = (
        _compute_group_stats(working, group_by) if group_by is not None else (None, None)
    )
    working, encrypted = _handle_encrypted_reasoning(
        working, strip=strip_reasoning_blobs, total_rows=len(rows)
    )
    structure = check_structure(working, max_chars=max_chars)

    if scrub_pii:
        working, pii = scrub_dataset_pii(working)
    else:
        pii = {**scan_dataset_pii(working), "scrubbed": False}
    pii["rows_with_encrypted_reasoning"] = encrypted["affected_rows"]
    pii["encrypted_reasoning_blocks"] = encrypted["total_blocks"]

    if dedupe or check_near_duplicates:
        kept, removed, pairs = deduplicate_near_duplicates(working, threshold=near_dup_threshold)
        near_dup_info: dict[str, Any] = {
            "checked": True,
            "threshold": near_dup_threshold,
            "duplicate_count": removed,
            "applied": bool(dedupe),
            "sample_pairs": [{"dropped": d, "kept": k, "similarity": s} for d, k, s in pairs[:10]],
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

    overlap = check_cross_split_overlap(working, eval_rows) if eval_rows is not None else None
    report: dict[str, Any] = {
        "total_rows": len(rows),
        "final_rows": len(working),
        "structure": structure,
        "pii": pii,
        "encrypted_reasoning": encrypted,
        "near_duplicates": near_dup_info,
        "cross_split_overlap": overlap,
        **(
            {"group_by": group_by, "group_counts": group_counts, "group_distribution": group_dist}
            if group_by is not None
            else {}
        ),
        "ok": (
            structure["issue_rows"] == 0
            and (pii["total_findings"] == 0 or bool(scrub_pii))
            and (encrypted["total_blocks"] == 0 or bool(strip_reasoning_blobs))
            and (overlap is None or bool(overlap["clean"]))
            and (group_dist is None or group_dist["missing_rows"] == 0)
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
# Trace Decontamination (--exclude-datasets-of)
# ---------------------------------------------------------------------------

_DEFAULT_ID_KEYS = (
    "task_id",
    "instance_id",
    "problem_id",
    "benchmark_id",
    "sample_id",
    "case_id",
    "id",
)
_DEFAULT_REPO_KEYS = (
    "repo",
    "repository",
    "repo_name",
    "dataset",
    "source_dataset",
    "benchmark",
    "suite",
    "project",
)
_DEFAULT_FILE_KEYS = (
    "file",
    "file_path",
    "path",
    "files",
    "file_paths",
    "modified_files",
    "patch_files",
    "source_file",
)
_METADATA_CONTAINERS = ("metadata", "meta", "provenance", "task")
_REPO_URL_PREFIX_RE = re.compile(r"^https?://(?:www\.)?(?:github|gitlab)\.com/", re.IGNORECASE)
_REPO_SLUG_RE = re.compile(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", re.IGNORECASE)
_DECONTAM_FILE_EXTS = (".jsonl", ".json", ".parquet", ".csv")


def _norm_repo(value: str) -> str:
    cleaned = _REPO_URL_PREFIX_RE.sub("", value.strip()).strip().strip("/")
    return (cleaned[:-4] if cleaned.lower().endswith(".git") else cleaned).lower()


def _norm_file_path(value: str) -> str:
    cleaned = value.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/").lower()


def _iter_str_values(raw: Any) -> list[str]:
    if isinstance(raw, bool) or raw is None:
        return []
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, int):
        return [str(raw)]
    if isinstance(raw, (list, tuple, set)):
        return [
            (it.strip() if isinstance(it, str) else str(it))
            for it in raw
            if not isinstance(it, bool)
            and it is not None
            and (isinstance(it, int) or (isinstance(it, str) and it.strip()))
        ]
    return []


def _looks_like_missing_path(spec: Any, spec_str: str) -> bool:
    return (
        isinstance(spec, Path)
        or spec_str.lower().endswith(_DECONTAM_FILE_EXTS)
        or spec_str.startswith(("/", "./", "../", "~/"))
        or spec_str == "~"
        or "\\" in spec_str
        or spec_str.endswith("/")
    )


def _extract_row_decontam_keys(
    row: Mapping[str, Any],
    *,
    id_keys: Sequence[str],
    repo_keys: Sequence[str],
    file_keys: Sequence[str],
) -> tuple[set[str], set[str], set[str]]:
    containers = [
        row,
        *(sub for ck in _METADATA_CONTAINERS if isinstance(sub := row.get(ck), Mapping)),
    ]
    task_ids = {
        str(v).strip().lower()
        for m in containers
        for k in id_keys
        if k in m
        for v in _iter_str_values(m.get(k))
    }
    repos = {
        _norm_repo(v)
        for m in containers
        for k in repo_keys
        if k in m
        for v in _iter_str_values(m.get(k))
    }
    files = {
        _norm_file_path(v)
        for m in containers
        for k in file_keys
        if k in m
        for v in _iter_str_values(m.get(k))
    }
    return task_ids, repos, files


def _row_text_digest(row: Mapping[str, Any]) -> str | None:
    norm = _normalized_row_text(row)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else None


def _load_eval_rows_from_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines

        return [
            dict(obj)
            for line in iter_jsonl_lines(text)
            if isinstance(obj := json.loads(line.strip()), Mapping)
        ]
    loaded = json.loads(text)
    if isinstance(loaded, list):
        return [dict(it) for it in loaded if isinstance(it, Mapping)]
    if isinstance(loaded, Mapping):
        for k in ("rows", "data", "tasks", "examples", "instances"):
            nested = loaded.get(k)
            if isinstance(nested, list):
                return [dict(it) for it in nested if isinstance(it, Mapping)]
        return [dict(loaded)]
    return []


def _collect_decontam_bans(
    raw_specs: Sequence[Any],
    *,
    id_keys: Sequence[str],
    repo_keys: Sequence[str],
    file_keys: Sequence[str],
    text_exact_match: bool,
) -> tuple[set[str], set[str], set[str], set[str], list[str]]:
    banned_ids: set[str] = set()
    banned_repos: set[str] = set()
    banned_files: set[str] = set()
    banned_digests: set[str] = set()
    eval_sources: list[str] = []

    def _ingest(erow: Mapping[str, Any]) -> None:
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
            _ingest(spec)
            continue
        spec_str = str(spec).strip()
        if not spec_str:
            continue
        eval_sources.append(spec_str)
        cand = Path(spec_str).expanduser()
        if cand.is_file():
            if cand.suffix.lower() in (".jsonl", ".json"):
                for erow in _load_eval_rows_from_file(cand):
                    _ingest(erow)
            else:
                banned_files.update((_norm_file_path(spec_str), _norm_file_path(cand.name)))
            continue
        if cand.is_dir():
            for child in sorted(cand.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    banned_ids.add(child.name.strip().lower())
                elif child.is_file() and child.suffix.lower() in (".jsonl", ".json"):
                    for erow in _load_eval_rows_from_file(child):
                        _ingest(erow)
            continue
        if _looks_like_missing_path(spec, spec_str):
            from actuator.errors import ActuatorRefusal

            raise ActuatorRefusal(
                f"--exclude-datasets-of path does not exist: {spec_str!r}. Pass an existing "
                "eval file or directory, a repo slug (owner/repo), or a task ID.",
                code="refused",
                facts={"exclude_spec": spec_str},
            )
        norm_repo = _norm_repo(spec_str)
        norm_id = spec_str.lower()
        is_repo_url = bool(_REPO_URL_PREFIX_RE.match(spec_str))
        if not is_repo_url and spec_str.count("/") >= 2:
            banned_files.add(_norm_file_path(spec_str))
            banned_ids.add(norm_id)
        elif is_repo_url or _REPO_SLUG_RE.match(norm_repo):
            banned_repos.add(norm_repo)
            if not is_repo_url and "/" in spec_str and "." in spec_str.rsplit("/", 1)[-1]:
                banned_files.add(_norm_file_path(spec_str))
        else:
            banned_ids.add(norm_id)
            banned_repos.add(norm_repo)
    return banned_ids, banned_repos, banned_files, banned_digests, eval_sources


def _match_decontam_file(r_files: set[str], banned_files: set[str]) -> str | None:
    hit = r_files & banned_files
    if hit:
        return sorted(hit)[0]
    for rf in sorted(r_files):
        if any(rf.endswith(f"/{bf}") or bf.endswith(f"/{rf}") for bf in banned_files):
            return rf
    return None


def exclude_datasets_of(
    rows: Sequence[Mapping[str, Any]],
    eval_paths_or_repos: str | Path | Mapping[str, Any] | Sequence[str | Path | Mapping[str, Any]],
    *,
    id_keys: Sequence[str] = _DEFAULT_ID_KEYS,
    repo_keys: Sequence[str] = _DEFAULT_REPO_KEYS,
    file_keys: Sequence[str] = _DEFAULT_FILE_KEYS,
    text_exact_match: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decontaminate training traces against evaluation datasets, repositories, files, and task IDs."""
    raw_specs = (
        [eval_paths_or_repos]
        if isinstance(eval_paths_or_repos, (str, Path, Mapping))
        else list(eval_paths_or_repos)
    )
    banned_ids, banned_repos, banned_files, banned_digests, eval_sources = _collect_decontam_bans(
        raw_specs,
        id_keys=id_keys,
        repo_keys=repo_keys,
        file_keys=file_keys,
        text_exact_match=text_exact_match,
    )

    kept: list[dict[str, Any]] = []
    excluded_by_reason = {"task_id": 0, "repo": 0, "file_path": 0, "exact_text": 0}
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
            reason = "task_id"
            matched = sorted(hit_ids)[0]
        else:
            hit_repos = r_repos & banned_repos
            if hit_repos:
                reason = "repo"
                matched = sorted(hit_repos)[0]
            else:
                if (
                    r_files
                    and banned_files
                    and (hit_file := _match_decontam_file(r_files, banned_files))
                ):
                    reason = "file_path"
                    matched = hit_file
                else:
                    if (text_exact_match) and (banned_digests):
                        dig = _row_text_digest(row)
                        if dig in banned_digests:
                            reason = "exact_text"
                            matched = dig[:16]

        if reason is not None:
            excluded_by_reason[reason] += 1
            if len(sample_excluded) < 20:
                sample_excluded.append({"index": idx, "reason": reason, "matched": matched})
        else:
            kept.append(copy.deepcopy(dict(row)))

    return kept, {
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "excluded_rows": len(rows) - len(kept),
        "excluded_by_reason": excluded_by_reason,
        "eval_sources": eval_sources,
        "sample_excluded": sample_excluded,
    }
