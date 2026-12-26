"""Checks and repairs on dataset rows: structure, secrets/PII, opaque reasoning, near-duplicates,
n-gram contamination, and eval-source exclusion."""

from __future__ import annotations

import copy
import hashlib
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

from actuator.data.jsonl import read_records
from actuator.errors import ActuatorRefusal
from actuator.net.redact import redact_mapping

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
_SAMPLED = 10
_MISSING = (None, "", [], {})
_OPAQUE_FIELDS = frozenset(
    {
        "encrypted_content",
        "thoughtSignature",
        "thought_signature",
        "redacted_thinking",
        "encrypted_reasoning",
        "reasoning_signature",
    }
)
_REASONING = frozenset({"thinking", "thought", "reasoning", "reasoning_content", *_OPAQUE_FIELDS})
_OPAQUE_TEXT = re.compile(r"[A-Za-z0-9+/=_\-]{32,}")
_OPAQUE_TAG = re.compile(r"<redacted_thinking\b[^>]*>[\s\S]*?</redacted_thinking>", re.IGNORECASE)
_ISSUES = (
    "empty_turns",
    "non_alternating_turns",
    "missing_user_turn",
    "misplaced_system_message",
    "over_length_rows",
)


def _is_opaque_block(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    kind = str(value.get("type") or "").strip().lower()
    return kind in ("redacted_thinking", "encrypted_reasoning") or (
        kind == "reasoning" and value.get("encrypted_content") not in _MISSING
    )


def _without_opaque(value: Any, at: str, found: list[str]) -> Any:
    if isinstance(value, str):
        tags = len(_OPAQUE_TAG.findall(value))
        found += [f"{at}[inline:{i}]" for i in range(tags)]
        return _OPAQUE_TAG.sub("", value).strip() if tags else value
    if _is_opaque_block(value):
        found.append(at)
        return {}
    if isinstance(value, Mapping):
        kept = {}
        is_reason = str(value.get("type") or "").strip().lower() in _REASONING or bool(
            _REASONING & value.keys()
        )
        for key, held in value.items():
            kstr = str(key)
            text = held.strip() if isinstance(held, str) else ""
            if (kstr in _OPAQUE_FIELDS and held not in _MISSING) or (
                kstr == "signature"
                and bool(text)
                and (is_reason or bool(_OPAQUE_TEXT.fullmatch(text)))
            ):
                found.append(f"{at}.{key}")
            else:
                kept[_without_opaque(key, f"{at}[key:{key}]", found)] = _without_opaque(
                    held, f"{at}.{key}", found
                )
        return kept
    if isinstance(value, (list, tuple)):
        items = []
        for i, item in enumerate(value):
            if _is_opaque_block(item):
                found.append(f"{at}[{i}]")
            else:
                items.append(_without_opaque(item, f"{at}[{i}]", found))
        return type(value)(items)
    return copy.deepcopy(value)


def detect_encrypted_reasoning_blocks(obj: Any) -> list[str]:
    found: list[str] = []
    _without_opaque(obj, "$", found)
    return found


def strip_encrypted_reasoning_blocks(obj: Any) -> tuple[Any, int]:
    found: list[str] = []
    return _without_opaque(obj, "$", found), len(found)


def strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        value = [v for k, v in value.items() if k not in ("role", "type", "provenance")]
    return [s for v in value for s in strings(v)] if isinstance(value, (list, tuple)) else []


def _norm_text(row: Mapping[str, Any]) -> str:
    return " ".join(" ".join(strings(row)).lower().split())


def _turn_issues(turns: Sequence[Any], *, needs_user: bool) -> set[str]:
    issues = set()
    speakers = []
    for at, turn in enumerate(turns):
        if not isinstance(turn, Mapping):
            issues.add("empty_turns")
            continue
        role = str(turn.get("role") or "").strip().lower()
        content = turn.get("content")
        shows = {
            p.get("type")
            for p in (content if isinstance(content, list) else ())
            if isinstance(p, Mapping)
        }
        if not (
            turn.get("tool_calls")
            or shows & {"image", "image_url", "audio", "video"}
            or " ".join(strings(content)).strip()
        ):
            issues.add("empty_turns")
        if role == "system" and at:
            issues.add("misplaced_system_message")
        if role in ("user", "assistant", "tool"):
            speakers.append(role)
    if any(a == b != "tool" for a, b in pairwise(speakers)):
        issues.add("non_alternating_turns")
    if needs_user and "user" not in speakers:
        issues.add("missing_user_turn")
    return issues


def _row_issues(row: Any, max_chars: int) -> set[str]:
    if not isinstance(row, Mapping):
        return {"empty_turns"}
    prompt = row.get("prompt")
    parts = [row[k] for k in ("prompt", "completion", "chosen", "rejected") if k in row]
    if isinstance(row.get("messages"), list):
        talks = [row["messages"]]
        blank = False
    elif isinstance(prompt, list):
        talks = [[*prompt, *p] for p in parts[1:] if isinstance(p, list)] or [prompt]
        blank = any(not p for p in parts[1:])
    elif parts:
        talks = [p for p in parts if isinstance(p, list)]
        blank = any(not (p if isinstance(p, list) else str(p or "").strip()) for p in parts)
    else:
        talks = []
        blank = not (str(row["text"] or "").strip() if "text" in row else _norm_text(row))
    issues = set().union(
        *(
            _turn_issues(t, needs_user=isinstance(prompt, list) or "prompt" not in row)
            for t in talks
        )
    )
    if blank:
        issues.add("empty_turns")
    if sum(map(len, strings(row))) > max_chars:
        issues.add("over_length_rows")
    return issues


def redact_row(row: Any) -> tuple[Any, dict[str, int]]:
    clean, found = redact_mapping(row, redact_sensitive_fields=False)
    counts: Counter[str] = Counter()
    for kind, n in found.items():
        counts["api_key" if kind == "api_secret" else kind] += n
    return clean, dict(counts)


def _pii_report(found: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    counts = dict.fromkeys(PII_CATEGORIES, 0)
    for row in found:
        for kind, n in row.items():
            counts[kind] = counts.get(kind, 0) + n
    where = [i for i, row in enumerate(found) if row]
    return {
        "total_rows": len(found),
        "affected_rows": len(where),
        "total_findings": sum(counts.values()),
        "counts": counts,
        "affected_row_indices": where[:_SAMPLED],
    }


def scan_dataset_pii(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return _pii_report([redact_row(row)[1] for row in rows])


def scrub_dataset_pii(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    clean = [redact_row(row) for row in rows]
    return [row for row, _ in clean], {**_pii_report([f for _, f in clean]), "scrubbed": True}


_PERMUTATIONS = 128
_PRIME = (1 << 61) - 1


def _minhash_index(
    threshold: float,
) -> tuple[Callable[[set[str]], Any], Callable[[Any], set[int]], Callable[[int, Any], None]]:
    """MinHash LSH via optional ``datasketch``, or stdlib fallback."""
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        pass
    else:
        lsh = MinHashLSH(threshold=max(0.1, threshold - 0.05), num_perm=_PERMUTATIONS)

        def hashed(shingles: set[str]) -> Any:
            sketch = MinHash(num_perm=_PERMUTATIONS)
            sketch.update_batch([s.encode() for s in shingles])
            return sketch

        return hashed, lambda sketch: set(lsh.query(sketch)), lsh.insert

    rng = random.Random(42)
    lines = [(rng.randrange(1, _PRIME), rng.randrange(_PRIME)) for _ in range(_PERMUTATIONS)]
    widths = [w for w in range(1, _PERMUTATIONS + 1) if _PERMUTATIONS % w == 0]
    width = max(
        (w for w in widths if 1 - (1 - threshold**w) ** (_PERMUTATIONS // w) >= 0.97), default=1
    )
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}

    def banded(shingles: set[str]) -> list[tuple[int, tuple[int, ...]]]:
        keys = [
            int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % _PRIME
            for s in shingles
        ] or [0]
        lows = [min((a * k + b) % _PRIME for k in keys) for a, b in lines]
        return [(i, tuple(lows[i : i + width])) for i in range(0, _PERMUTATIONS, width)]

    def remember(row: int, bands: list[tuple[int, tuple[int, ...]]]) -> None:
        for band in bands:
            buckets.setdefault(band, []).append(row)

    return banded, lambda bands: {r for band in bands for r in buckets.get(band, ())}, remember


def near_duplicate_pairs(
    shingles: Sequence[set[str]], *, threshold: float, keys: Sequence[Any] | None = None
) -> list[tuple[int, int, float]]:
    if not 0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
    sketch, look_up, remember = _minhash_index(threshold)
    kept: dict[int, set[str]] = {}
    pairs = []
    for row, current in enumerate(shingles):
        bands = sketch(current) if len(shingles) > 500 else None
        best = (0.0, 0)
        for other in kept if len(kept) <= 500 else look_up(bands):
            held = kept[other]
            sizes = sorted((len(current), len(held)))
            if sizes[0] < threshold * sizes[1] or (keys is not None and keys[other] != keys[row]):
                continue
            shared = len(current & held)
            alike = shared / (sum(sizes) - shared) if sizes[1] else 1.0
            if alike >= threshold:
                best = max(best, (alike, -other))
        if best[0]:
            pairs.append((row, -best[1], round(best[0], 4)))
            continue
        kept[row] = current
        if bands is not None:
            remember(row, bands)
    return pairs


def deduplicate_near_duplicates(
    rows: Sequence[Mapping[str, Any]], *, threshold: float = DEFAULT_NEAR_DUP_THRESHOLD
) -> tuple[list[dict[str, Any]], int, list[tuple[int, int, float]]]:
    shingles = []
    for row in rows:
        text = _norm_text({k: v for k, v in row.items() if k not in ("image", "images")})
        shingles.append({text[i : i + 5] for i in range(max(len(text) - 4, 1))} if text else set())
    shown = [str([row.get("image"), row.get("images") or None]) for row in rows]
    pairs = near_duplicate_pairs(shingles, threshold=threshold, keys=shown)
    dropped = {row for row, _, _ in pairs}
    return [dict(row) for i, row in enumerate(rows) if i not in dropped], len(pairs), pairs


def ngram_overlap(
    eval_texts: Sequence[str], train_docs: Iterable[tuple[int, str]], *, n: int
) -> dict[int, dict[int, float]]:
    words = [re.findall(r"\w+", text.lower()) for text in eval_texts]
    where: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for item, tokens in enumerate(words):
        for first in range(len(tokens) - n + 1):
            where.setdefault(tuple(tokens[first : first + n]), []).append((item, first))
    shares: dict[int, dict[int, float]] = {}
    for row, document in train_docs:
        tokens = re.findall(r"\w+", document.lower())
        covered: dict[int, set[int]] = {}
        for gram in {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)} & where.keys():
            for item, first in where[gram]:
                covered.setdefault(item, set()).update(range(first, first + n))
        for item, positions in covered.items():
            per_row = shares.setdefault(item, {})
            per_row[row] = max(per_row.get(row, 0.0), len(positions) / len(words[item]))
    return shares


def group_names(rows: Sequence[Mapping[str, Any]], column: str) -> list[str | None]:
    from actuator.data.rows.types import DataRefusal

    columns = dict.fromkeys(k for row in rows for k in row)
    if rows and column not in columns:
        raise DataRefusal(f"--group-by {column!r}: no such column (columns: {', '.join(columns)})")
    return [
        None if v is None or v != v else str(v).strip() or None
        for v in (r.get(column) for r in rows)
    ]


def curate_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    dedupe: bool = False,
    scrub_pii: bool = False,
    strip_reasoning_blobs: bool = False,
    group_by: str | None = None,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    check_near_duplicates: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    working = [dict(row) for row in rows]
    groups: dict[str, Any] = {}
    if group_by is not None:
        counts_g = Counter(filter(None, group_names(working, group_by)))
        sizes = list(counts_g.values())
        groups = {
            "group_by": group_by,
            "group_counts": dict(counts_g),
            "group_distribution": {
                "column": group_by,
                "unique_groups": len(counts_g),
                "missing_rows": len(working) - sum(sizes),
                "min_rows_per_group": min(sizes, default=0),
                "median_rows_per_group": round(statistics.median(sizes)) if sizes else 0,
                "max_rows_per_group": max(sizes, default=0),
                "top_groups": [{"group": g, "rows": c} for g, c in counts_g.most_common(10)],
            },
        }
    stripped = [strip_encrypted_reasoning_blocks(row) for row in working]
    blobs = sum(n for _, n in stripped)
    where_blob = [i for i, (_, n) in enumerate(stripped) if n]
    if strip_reasoning_blobs:
        working = [row for row, _ in stripped]
    issue_where: dict[str, list[int]] = {issue: [] for issue in _ISSUES}
    hit = set()
    for i, row in enumerate(working):
        for issue in _row_issues(row, DEFAULT_MAX_CHARS):
            issue_where[issue].append(i)
            hit.add(i)
    structure = {
        "total_rows": len(working),
        "issue_rows": len(hit),
        "max_chars": DEFAULT_MAX_CHARS,
        "counts": {issue: len(found) for issue, found in issue_where.items()},
        "samples": {issue: found[:_SAMPLED] for issue, found in issue_where.items()},
    }
    clean, pii = scrub_dataset_pii(working)
    if scrub_pii:
        working = clean
    checked = dedupe or check_near_duplicates
    kept, removed, pairs = (
        deduplicate_near_duplicates(working, threshold=near_dup_threshold)
        if checked
        else (working, 0, [])
    )
    if dedupe:
        working = kept
    return working, {
        "total_rows": len(rows),
        "final_rows": len(working),
        "structure": structure,
        "pii": {
            **pii,
            "scrubbed": scrub_pii,
            "rows_with_encrypted_reasoning": len(where_blob),
            "encrypted_reasoning_blocks": blobs,
        },
        "encrypted_reasoning": {
            "total_rows": len(rows),
            "affected_rows": len(where_blob),
            "total_blocks": blobs,
            "affected_row_indices": where_blob[:_SAMPLED],
            "stripped": strip_reasoning_blobs,
        },
        "near_duplicates": {
            "checked": checked,
            "threshold": near_dup_threshold,
            "duplicate_count": removed,
            "applied": dedupe,
            "sample_pairs": [
                {"dropped": d, "kept": k, "similarity": s} for d, k, s in pairs[:_SAMPLED]
            ],
        },
        **groups,
        "ok": not structure["issue_rows"]
        and (scrub_pii or not pii["total_findings"])
        and (strip_reasoning_blobs or not blobs)
        and not (groups and groups["group_distribution"]["missing_rows"]),
    }


def quality_facts(report: Mapping[str, Any]) -> dict[str, str]:
    pii = report["pii"]
    sealed = report["encrypted_reasoning"]
    near = report["near_duplicates"]
    return {
        "structural issues": f"{report['structure']['issue_rows']} row(s)",
        "PII/secrets": (
            f"{pii['total_findings']} in {pii['affected_rows']} row(s)"
            + (" (scrubbed)" if pii["scrubbed"] else "")
        ),
        "encrypted reasoning": (
            f"{sealed['total_blocks']} in {sealed['affected_rows']} row(s)"
            + (" (stripped)" if sealed["stripped"] else "")
        ),
        "near-duplicates": f"{near['duplicate_count']}" + (" (removed)" if near["applied"] else ""),
    }


_ID_FIELDS = ("task_id", "instance_id", "problem_id", "benchmark_id", "sample_id", "case_id", "id")
_REPO_FIELDS = (
    "repo",
    "repository",
    "repo_name",
    "dataset",
    "source_dataset",
    "benchmark",
    "suite",
    "project",
)
_FILE_FIELDS = (
    "file",
    "file_path",
    "path",
    "files",
    "file_paths",
    "modified_files",
    "patch_files",
    "source_file",
)
_REPO_URL = re.compile(r"^https?://(?:www\.)?(?:github|gitlab)\.com/", re.IGNORECASE)


def _repo_name(value: str) -> str:
    return _REPO_URL.sub("", value.strip()).strip("/").lower().removesuffix(".git")


def _file_name(value: str) -> str:
    return re.sub(r"^(?:\./)+", "", value.strip().replace("\\", "/")).lstrip("/").lower()


def _field_texts(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _field_texts(item)]
    if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
        return [str(value).strip()]
    return []


def _marks(row: Mapping[str, Any]) -> dict[str, set[str]]:
    maps = [
        row,
        *(
            row[k]
            for k in ("metadata", "meta", "provenance", "task")
            if isinstance(row.get(k), Mapping)
        ),
    ]
    text = _norm_text(row)
    return {
        "task_id": {t.lower() for m in maps for f in _ID_FIELDS for t in _field_texts(m.get(f))},
        "repo": {_repo_name(t) for m in maps for f in _REPO_FIELDS for t in _field_texts(m.get(f))},
        "file_path": {
            _file_name(t) for m in maps for f in _FILE_FIELDS for t in _field_texts(m.get(f))
        },
        "exact_text": {hashlib.sha256(text.encode()).hexdigest()} if text else set(),
    }


def _named_marks(spec: str) -> list[dict[str, set[str]]]:
    path = Path(spec).expanduser()
    rows_files = (".jsonl", ".json")
    list_keys = ("rows", "data", "tasks", "examples", "instances")
    if path.is_file():
        if path.suffix.lower() in rows_files:
            return [
                _marks(r)
                for r in read_records(path, lists=list_keys, single=True)
                if isinstance(r, Mapping)
            ]
        return [{"file_path": {_file_name(spec), _file_name(path.name)}}]
    if path.is_dir():
        held = sorted(path.iterdir())
        ids = {p.name.strip().lower() for p in held if p.is_dir() and p.name[0] != "."}
        files = [p for p in held if p.is_file() and p.suffix.lower() in rows_files]
        return [
            {"task_id": ids},
            *(
                _marks(r)
                for p in files
                for r in read_records(p, lists=list_keys, single=True)
                if isinstance(r, Mapping)
            ),
        ]
    if (
        spec.lower().endswith((*rows_files, ".parquet", ".csv"))
        or spec.startswith(("/", "./", "../", "~"))
        or spec.endswith("/")
        or "\\" in spec
    ):
        raise ActuatorRefusal(
            f"--exclude-datasets-of path does not exist: {spec!r}. Pass an existing "
            "eval file or directory, a repo slug (owner/repo), or a task ID.",
            code="refused",
            facts={"exclude_spec": spec},
        )
    if _REPO_URL.match(spec):
        return [{"repo": {_repo_name(spec)}}]
    if spec.count("/") >= 2:
        return [{"file_path": {_file_name(spec)}, "task_id": {spec.lower()}}]
    if re.fullmatch(r"[\w.-]+/[\w.-]+", spec):
        return [
            {
                "repo": {_repo_name(spec)},
                "file_path": {_file_name(spec)} if "." in spec.rsplit("/", 1)[-1] else set(),
            }
        ]
    return [{"task_id": {spec.lower()}, "repo": {_repo_name(spec)}}]


def exclude_datasets_of(
    rows: Sequence[Mapping[str, Any]], evals: Sequence[str | Path] | str | Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    named = [evals] if isinstance(evals, (str, Path)) else list(evals)
    sources = [text for text in (str(spec).strip() for spec in named) if text]
    barred: dict[str, set[str]] = {r: set() for r in ("task_id", "repo", "file_path", "exact_text")}
    for source in sources:
        for marks in _named_marks(source):
            for reason, values in marks.items():
                barred[reason] |= values
    ends = tuple(f"/{path}" for path in barred["file_path"])
    kept = []
    left_out = []
    for i, row in enumerate(rows):
        hit = None
        for reason, values in _marks(row).items():
            hits = values & barred[reason]
            if reason == "file_path" and not hits:
                hits = {
                    f for f in values if f.endswith(ends) or any(e.endswith(f"/{f}") for e in ends)
                }
            if hits:
                hit = (reason, min(hits)[: 16 if reason == "exact_text" else None])
                break
        if hit is None:
            kept.append(copy.deepcopy(dict(row)))
        else:
            left_out.append({"index": i, "reason": hit[0], "matched": hit[1]})
    reasons = Counter(row["reason"] for row in left_out)
    return kept, {
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "excluded_rows": len(left_out),
        "excluded_by_reason": {reason: reasons[reason] for reason in barred},
        "eval_sources": sources,
        "sample_excluded": left_out[:20],
    }
