"""SITREP trace connector (Actuator-native export formats + raw NDJSON stream fallback).

Pulls from ``GET <base>/api/fleet/admin/export?format=actuator-{sft|decision|router}`` using the
``X-Sitrep-Token`` header and passes SITREP History query filters (``p``, ``h``, ``model``,
``tool``, ``end``, ``fb``, ``q``, ``day``, ``to``). Automatically falls back to parsing raw
SITREP NDJSON (``type: session|row|feedback|issue``) when pointed at a local file or an older
SITREP server.

Pure Python standard library; zero PyTorch imports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.data.connectors.base import ConnectorResult, TraceConnector
from actuator.data.connectors.filters import TraceFilters
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.rows import DataRefusal
from actuator.data.traces import is_sitrep_stream, reconstruct_sitrep_sessions

__all__ = ["SitrepConnector", "normalize_sitrep_host"]

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_ACTUATOR_FORMAT_MAP = {
    "sft": "actuator-sft",
    "decision": "actuator-decision",
    "router": "actuator-router",
}


def normalize_sitrep_host(host: str | None) -> str:
    """Normalize ``sitrep://``, ``sitrep+http://``, ``sitrep+https://``, or HTTP(S) host strings."""
    if not host or not host.strip():
        return "http://127.0.0.1:7487"
    raw = host.strip().rstrip("/")
    lower = raw.lower()
    if lower.startswith("sitrep+http://"):
        return "http://" + raw[len("sitrep+http://") :]
    if lower.startswith("sitrep+https://"):
        return "https://" + raw[len("sitrep+https://") :]
    if lower.startswith("sitrep://"):
        rest = raw[len("sitrep://") :]
        host_part = rest.split("/", 1)[0]
        bare = host_part.split(":", 1)[0].strip("[]").lower()
        scheme = "http" if bare in _LOOPBACK_HOSTS else "https"
        return f"{scheme}://{rest}"
    if lower.startswith(("http://", "https://")):
        return raw
    bare = raw.split("/", 1)[0].split(":", 1)[0].strip("[]").lower()
    scheme = "http" if bare in _LOOPBACK_HOSTS else "https"
    return f"{scheme}://{raw}"


def _parse_ndjson(text: str, *, source_label: str) -> list[dict[str, Any]]:
    from actuator.data.jsonl import iter_jsonl_lines_numbered

    records: list[dict[str, Any]] = []
    for lineno, raw_line in iter_jsonl_lines_numbered(text):
        line = raw_line.strip()
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise DataRefusal(f"{source_label}:{lineno}: invalid NDJSON line: {exc}") from None
        if not isinstance(obj, Mapping):
            raise DataRefusal(f"{source_label}:{lineno}: NDJSON line must be a JSON object")
        records.append(dict(obj))
    return records


def _extract_sitrep_query_params(
    filters: TraceFilters,
    *,
    project: str | None,
    fmt: str | None,
    limit: int | None = None,
) -> dict[str, str]:
    params: dict[str, str] = {}
    if fmt:
        params["format"] = fmt

    proj = filters.one("p") or project
    if proj:
        params["p"] = proj

    for key in ("h", "model", "tool", "end", "fb", "q"):
        val = filters.one(key)
        if val:
            params[key] = val

    day = filters.one("day")
    if not day and filters.start is not None:
        day = filters.start.strftime("%Y-%m-%d")

    to_raw = filters.one("to")
    to_day: str | None = None
    if to_raw and _DAY_RE.match(to_raw):
        to_day = to_raw
    elif filters.end is not None:
        to_day = filters.end.strftime("%Y-%m-%d")

    if to_day and not day:
        raise DataRefusal(
            "SITREP requires --from (start day YYYY-MM-DD) when --to is specified.",
            code="refused",
        )
    if day:
        params["day"] = day
    if to_day:
        params["to"] = to_day

    if limit is not None:
        params["limit"] = str(int(limit))

    return params


class SitrepConnector(TraceConnector):
    """Connector for SITREP ``/api/fleet/admin/export`` and local SITREP NDJSON files."""

    name = "sitrep"
    default_host = "http://127.0.0.1:7487"

    def _client(self) -> PinnedHTTPClient:
        base_url = normalize_sitrep_host(self.host)
        token = self.credentials.get("sitrep_token") or self.credentials.get("token") or ""
        headers: dict[str, str] = {}
        if token:
            headers["X-Sitrep-Token"] = token
        return PinnedHTTPClient(
            base_url,
            headers=headers,
            timeout=self.timeout,
            allow_loopback=self.allow_loopback,
            allow_private_lan=self.allow_private_lan,
            allow_insecure_http=self.allow_insecure_http,
            has_credentials=bool(token),
        )

    def _process_lines(
        self,
        raw_lines: list[dict[str, Any]],
        *,
        filters: TraceFilters,
        limit: int | None,
        source_label: str,
        notes: list[str],
    ) -> ConnectorResult:
        if is_sitrep_stream(raw_lines):
            records = reconstruct_sitrep_sessions(raw_lines)
            notes.append("Reconstructed conversations from raw SITREP NDJSON stream.")
        else:
            records = raw_lines
            for rec in records:
                meta = rec.get("metadata")
                if not isinstance(meta, dict):
                    meta = {}
                    rec["metadata"] = meta
                meta.setdefault("provider", "sitrep")

        total_fetched = len(records)
        kept: list[dict[str, Any]] = []
        filtered_out = 0
        # When SITREP already applied day/to server-side, rows without an explicit timestamp
        # field (e.g. canonical actuator-sft/decision/router exports) should not be dropped
        # for lacking a timestamp while rows that carry one are still locally verified.
        timeless_filters = TraceFilters(
            {k: v for k, v in filters.raw.items() if k not in ("from", "since", "to", "until")}
        )
        for rec in records:
            has_ts = bool(
                rec.get("timestamp")
                or (isinstance(rec.get("metadata"), Mapping) and rec["metadata"].get("timestamp"))
            )
            active_filter = filters if has_ts else timeless_filters
            if not active_filter.matches_all(rec):
                filtered_out += 1
                continue
            kept.append(rec)
            if limit is not None and len(kept) >= limit:
                break

        return ConnectorResult(
            source=source_label,
            records=kept,
            total_fetched=total_fetched,
            filtered_out=filtered_out,
            notes=notes,
        )

    def pull(
        self,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        client = self._client()
        notes: list[str] = []
        requested_fmt = _ACTUATOR_FORMAT_MAP.get(shape)
        params = _extract_sitrep_query_params(
            filters,
            project=self.project,
            fmt=requested_fmt,
            limit=limit,
        )

        resp = client.get("/api/fleet/admin/export", params=params, raise_for_status=False)
        if resp.status == 400 and requested_fmt is not None and "format" in resp.text().lower():
            # Older SITREP servers do not recognize format=actuator-*; fall back cleanly to raw export.
            fallback_params = {k: v for k, v in params.items() if k != "format"}
            notes.append(
                f"SITREP server rejected format={requested_fmt}; fell back to raw NDJSON export."
            )
            resp = client.get("/api/fleet/admin/export", params=fallback_params, raise_for_status=True)
        elif not (200 <= resp.status < 300):
            from actuator.eval.providers import mask_pii_and_secrets

            snippet = resp.text()[:240].strip()
            if snippet:
                snippet, _ = mask_pii_and_secrets(snippet)
            snippet_note = f" ({snippet})" if snippet else ""
            raise DataRefusal(
                f"{resp.safe_url}: HTTP {resp.status} {resp.reason}{snippet_note}".strip()
            )

        raw_lines = _parse_ndjson(resp.text(), source_label=resp.safe_url)
        return self._process_lines(
            raw_lines,
            filters=filters,
            limit=limit,
            source_label=f"sitrep:{client.safe_base_url}",
            notes=notes,
        )

    def load_file(
        self,
        path: Path,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{path}: cannot read SITREP export file: {exc}") from None
        raw_lines = _parse_ndjson(text, source_label=str(path))
        return self._process_lines(
            raw_lines,
            filters=filters,
            limit=limit,
            source_label=f"sitrep:{path.name}",
            notes=[],
        )
