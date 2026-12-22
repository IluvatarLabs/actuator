"""Two-stage trace filtering (provider pushdown + exact local verification).

Pure Python standard library; zero PyTorch imports.

Common filter keys accepted across all connectors:
- ``tags`` (list or str): trace must carry every tag
- ``environment``, ``model``, ``version``, ``release``, ``name``, ``user_id``, ``session_id``
- ``metadata`` (dict): every ``key: value`` pair must match
- ``from`` (or ``since``) / ``to`` (or ``until``): ISO 8601 or epoch timestamps; ``[from, to)``
- ``has_feedback`` (bool): keep only traces with at least one numeric score or ``expected_output``
- ``min_score`` (float or ``{name: float}``): keep only traces whose scores meet the threshold(s)
- SITREP history pass-through keys: ``p`` (project), ``h`` (harness/provider), ``tool``, ``end``,
  ``fb`` (feedback tag), ``q`` (search phrase), ``day`` (YYYY-MM-DD)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "COMMON_FILTER_KEYS",
    "LIST_FILTER_KEYS",
    "SCORE_FILTER_KEYS",
    "SITREP_QUERY_KEYS",
    "TraceFilters",
    "iso_or_none",
    "iso_utc",
    "parse_time",
]

LIST_FILTER_KEYS = ("environment", "model", "version", "release", "name", "user_id")
SCORE_FILTER_KEYS = ("has_feedback", "min_score")
SITREP_QUERY_KEYS = ("p", "h", "model", "tool", "end", "fb", "q", "day", "to")
COMMON_FILTER_KEYS = frozenset(
    {
        "tags",
        *LIST_FILTER_KEYS,
        "session_id",
        "metadata",
        "from",
        "since",
        "to",
        "until",
        *SCORE_FILTER_KEYS,
        *SITREP_QUERY_KEYS,
        "filter",
    }
)


def parse_time(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp or Unix epoch (seconds or milliseconds) to UTC ``datetime``."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            return None
        try:
            return datetime.fromtimestamp(f / 1000.0 if abs(f) > 1e11 else f, UTC)
        except (OverflowError, OSError, ValueError):
            return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00").replace(" ", "T", 1))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def iso_utc(value: datetime) -> str:
    """Format an aware/naive datetime as UTC RFC 3339 ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    dt = value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def iso_or_none(value: Any) -> str | None:
    parsed = parse_time(value)
    return iso_utc(parsed) if parsed is not None else None


def _as_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _as_values(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        stripped = value.strip()
        return (stripped,) if stripped else ()
    if isinstance(value, (list, tuple, set)):
        out = tuple(_as_text(v).strip() for v in value if v is not None and _as_text(v).strip())
        return out
    return (_as_text(value),)


@dataclass(frozen=True)
class TraceFilters:
    """Normalized filter specification applied both as API pushdown and locally after mapping."""

    raw: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw", dict(self.raw or {}))

    def get(self, key: str) -> tuple[str, ...]:
        return _as_values(self.raw.get(key))

    def one(self, key: str) -> str | None:
        vals = self.get(key)
        return vals[0] if len(vals) == 1 else None

    @property
    def metadata(self) -> dict[str, str]:
        meta = self.raw.get("metadata")
        if not isinstance(meta, Mapping):
            return {}
        return {str(k): _as_text(v) for k, v in meta.items() if v is not None}

    @property
    def start(self) -> datetime | None:
        return parse_time(self.raw.get("from") or self.raw.get("since"))

    @property
    def end(self) -> datetime | None:
        return parse_time(self.raw.get("to") or self.raw.get("until"))

    @property
    def has_feedback(self) -> bool:
        return bool(self.raw.get("has_feedback"))

    @property
    def min_score(self) -> float | dict[str, float] | None:
        val = self.raw.get("min_score")
        if val is None or val is False:
            return None
        if isinstance(val, Mapping):
            out: dict[str, float] = {}
            for k, v in val.items():
                if (
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                ):
                    out[str(k)] = float(v)
            return out or None
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ):
            return float(val)
        try:
            parsed = float(val)
            return parsed if math.isfinite(parsed) else None
        except (TypeError, ValueError):
            return None

    def matches(self, record: Mapping[str, Any]) -> bool:
        """Return True if ``record`` passes all non-score filters."""
        meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}

        wanted_tags = set(self.get("tags"))
        if wanted_tags:
            rec_tags = set(_as_values(meta.get("tags") or record.get("tags")))
            if not wanted_tags <= rec_tags:
                return False

        for key in LIST_FILTER_KEYS:
            wanted = self.get(key)
            if wanted:
                actual = meta.get(key)
                if actual is None:
                    actual = record.get(key)
                if actual is None or _as_text(actual) not in wanted:
                    return False

        sessions = self.get("session_id")
        if sessions:
            actual_session = record.get("session_id") or meta.get("session_id")
            if actual_session is None or _as_text(actual_session) not in sessions:
                return False

        for k, expected in self.metadata.items():
            if k not in meta or _as_text(meta[k]) != expected:
                return False

        if self.start is not None or self.end is not None:
            at = parse_time(record.get("timestamp") or meta.get("timestamp"))
            if at is None:
                return False
            if self.start is not None and at < self.start:
                return False
            if self.end is not None and at >= self.end:
                return False

        return True

    def matches_scores(self, record: Mapping[str, Any]) -> bool:
        """Return True if ``record`` passes ``has_feedback`` and ``min_score`` filters."""
        raw_scores = record.get("scores")
        numeric_scores: dict[str, float] = {}
        if isinstance(raw_scores, Mapping):
            for k, v in raw_scores.items():
                if isinstance(v, bool):
                    numeric_scores[str(k)] = 1.0 if v else 0.0
                elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                    numeric_scores[str(k)] = float(v)

        expected = record.get("expected_output")
        has_expected = expected is not None and expected != {} and expected != ""

        if self.has_feedback and not numeric_scores and not has_expected:
            return False

        threshold = self.min_score
        if threshold is None:
            return True
        if isinstance(threshold, dict):
            for name, floor in threshold.items():
                if name not in numeric_scores or numeric_scores[name] < floor:
                    return False
            return True
        if not numeric_scores:
            return False
        return all(val >= threshold for val in numeric_scores.values())

    def matches_all(self, record: Mapping[str, Any]) -> bool:
        """Return True if ``record`` satisfies both metadata/time filters and score filters."""
        return self.matches(record) and self.matches_scores(record)
