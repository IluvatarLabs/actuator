"""Pure-stdlib observability trace connectors for Actuator's unified corpus builder.

Supported connectors:
- ``sitrep`` (``GET /api/fleet/admin/export?format=actuator-{sft|decision|router}`` + raw NDJSON fallback)
- ``langfuse`` (``GET /api/public/v2/observations`` + ``GET /api/public/v3/scores``)
- ``langsmith`` (``POST /api/v2/runs/query`` + ``GET /api/v1/feedback``)
- ``braintrust`` (``POST /btql`` + ``x-bt-cursor``)
- ``posthog`` (``POST /api/projects/{project}/query/`` HogQL ``posthog.ai_events`` + ``events`` + surveys)

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping

from actuator.data.connectors.base import (
    CANONICAL_SHAPES,
    ConnectorResult,
    TraceConnector,
    coerce_messages,
    coerce_scores,
    redact_and_strip_record,
    shape_records,
)
from actuator.data.connectors.braintrust import BraintrustConnector
from actuator.data.connectors.filters import TraceFilters
from actuator.data.connectors.http_pinned import (
    PinnedHTTPClient,
    PinnedResponse,
    PinnedTarget,
    load_connector_credentials,
    resolve_pinned_url,
    sanitize_url_for_error,
)
from actuator.data.connectors.langfuse import LangfuseConnector
from actuator.data.connectors.langsmith import LangSmithConnector
from actuator.data.connectors.posthog import PostHogConnector
from actuator.data.connectors.sitrep import SitrepConnector, normalize_sitrep_host
from actuator.data.rows import DataRefusal

__all__ = [
    "CANONICAL_SHAPES",
    "CONNECTORS",
    "BraintrustConnector",
    "ConnectorResult",
    "LangSmithConnector",
    "LangfuseConnector",
    "PinnedHTTPClient",
    "PinnedResponse",
    "PinnedTarget",
    "PostHogConnector",
    "SitrepConnector",
    "TraceConnector",
    "TraceFilters",
    "coerce_messages",
    "coerce_scores",
    "create_connector",
    "list_connectors",
    "load_connector_credentials",
    "normalize_sitrep_host",
    "parse_connector_source",
    "redact_and_strip_record",
    "resolve_pinned_url",
    "sanitize_url_for_error",
    "shape_records",
]

CONNECTORS: dict[str, type[TraceConnector]] = {
    "sitrep": SitrepConnector,
    "langfuse": LangfuseConnector,
    "langsmith": LangSmithConnector,
    "braintrust": BraintrustConnector,
    "posthog": PostHogConnector,
}


def list_connectors() -> tuple[str, ...]:
    """Return sorted names of built-in trace connectors."""
    return tuple(sorted(CONNECTORS))


def parse_connector_source(source: str) -> tuple[str, str | None]:
    """Parse ``source`` into ``(connector_name, inline_host_or_none)``.

    Examples:
    - ``"sitrep"`` -> ``("sitrep", None)``
    - ``"sitrep://127.0.0.1:7487"`` -> ``("sitrep", "http://127.0.0.1:7487")``
    - ``"sitrep+https://sitrep.example.com"`` -> ``("sitrep", "https://sitrep.example.com")``
    - ``"langfuse"`` -> ``("langfuse", None)``
    - ``"langfuse://https://lf.internal:3000"`` -> ``("langfuse", "https://lf.internal:3000")``
    """
    cleaned = source.strip()
    lower = cleaned.lower()
    if lower in CONNECTORS:
        return lower, None
    for name in CONNECTORS:
        if lower.startswith(f"{name}+http://"):
            return name, "http://" + cleaned[len(name) + len("+http://") :]
        if lower.startswith(f"{name}+https://"):
            return name, "https://" + cleaned[len(name) + len("+https://") :]
        if lower.startswith(f"{name}://"):
            rest = cleaned[len(name) + len("://") :]
            if rest.lower().startswith(("http://", "https://")):
                return name, rest
            if name == "sitrep":
                return name, normalize_sitrep_host(cleaned)
            return name, f"https://{rest}"
    raise DataRefusal(
        f"Unknown trace connector {source!r}; expected one of {', '.join(list_connectors())} "
        "(or a local trace file path)."
    )


def _url_origin(url: str | None) -> tuple[str, str, int] | None:
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if scheme not in ("http", "https") or not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, port)


def _is_official_default_origin(name: str, host: str) -> bool:
    candidate_url = normalize_sitrep_host(host) if name == "sitrep" else host
    origin = _url_origin(candidate_url)
    if origin is None:
        return False
    if name == "sitrep":
        return origin in {
            ("http", "127.0.0.1", 7487),
            ("http", "localhost", 7487),
            ("http", "::1", 7487),
        }
    cls = CONNECTORS[name]
    default_origin = _url_origin(cls.default_host)
    return default_origin is not None and origin == default_origin


def create_connector(
    source: str,
    *,
    host: str | None = None,
    project: str | None = None,
    credentials: Mapping[str, str] | None = None,
    allow_loopback: bool = True,
    allow_private_lan: bool = False,
    allow_insecure_http: bool = False,
    allow_env_credentials_on_custom_host: bool = False,
    timeout: float = 30.0,
    env: Mapping[str, str] | None = None,
) -> TraceConnector:
    """Instantiate a trace connector with credentials resolved from env / credential file / explicit dict.

    When an explicit custom ``host`` is supplied whose ``(scheme, host, port)`` origin differs
    from the connector's official default origin, ambient environment credentials are NOT
    loaded unless ``allow_env_credentials_on_custom_host=True`` (explicit ``credentials`` and
    ``ACTUATOR_CREDENTIAL_FILE`` remain honored).
    """
    name, inline_host = parse_connector_source(source)
    cls = CONNECTORS[name]
    explicit_host = host or inline_host
    is_custom_host = bool(explicit_host) and not _is_official_default_origin(name, explicit_host)
    include_env = (not is_custom_host) or bool(allow_env_credentials_on_custom_host)
    resolved_creds = load_connector_credentials(
        name,
        explicit=credentials,
        env=env,
        include_env=include_env,
    )
    effective_host = explicit_host or resolved_creds.get("host")
    effective_project = project or resolved_creds.get("project")
    return cls(
        host=effective_host,
        project=effective_project,
        credentials=resolved_creds,
        allow_loopback=allow_loopback,
        allow_private_lan=allow_private_lan,
        allow_insecure_http=allow_insecure_http,
        timeout=timeout,
    )
