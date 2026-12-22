"""Connection-bound SSRF-safe HTTP(S) client and credential loader for trace connectors.

Delegates all IP/CIDR classification, DNS pinning, redirect checking, and pinned socket
connections to canonical :mod:`actuator.net.ssrf`. Pure stdlib; zero PyTorch imports.
"""

from __future__ import annotations

import http.client
import json
import os
import ssl
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.data.rows import DataRefusal
from actuator.net.redact import mask_pii_and_secrets
from actuator.net.ssrf import (
    REDIRECT_STATUSES,
    PinnedHTTPConnection,
    PinnedHTTPSConnection,
    PinnedTarget,
    SSRFError,
    is_loopback_host,
    open_pinned_connection,
    sanitize_url_for_error,
    validate_url_target,
)

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "PinnedHTTPClient",
    "PinnedResponse",
    "PinnedTarget",
    "_PinnedHTTPConnection",
    "_PinnedHTTPSConnection",
    "load_connector_credentials",
    "raise_http_refusal",
    "read_bounded_body",
    "resolve_pinned_url",
    "sanitize_url_for_error",
]

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RESPONSE_BYTES = 100 * 1024 * 1024  # 100 MiB

_PinnedHTTPConnection = PinnedHTTPConnection
_PinnedHTTPSConnection = PinnedHTTPSConnection

_CREDENTIAL_HEADER_NAMES = frozenset(
    {"authorization", "x-api-key", "x-sitrep-token", "cookie", "proxy-authorization"}
)
_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


def resolve_pinned_url(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_private_lan: bool = False,
    has_credentials: bool = False,
    allow_insecure_http: bool = False,
) -> PinnedTarget:
    """Validate ``url`` via :mod:`actuator.net.ssrf`, enforce HTTPS for credentials, and pin DNS."""
    try:
        target = validate_url_target(
            url,
            allow_loopback=allow_loopback,
            allow_private=allow_private_lan,
            allowed_schemes=("http", "https"),
            resolve_dns=True,
            allow_credentials=False,
        )
    except SSRFError as exc:
        raise DataRefusal(str(exc), code=exc.code, facts=exc.facts) from None
    target_ips = target.pinned_ips or ((target.pinned_ip,) if target.pinned_ip else ())
    target_is_local = bool(target_ips) and all(is_loopback_host(ip) for ip in target_ips)
    if (
        has_credentials
        and target.scheme != "https"
        and not target_is_local
        and not allow_insecure_http
    ):
        raise DataRefusal(
            f"{target.safe_url}: refused sending credentials over plaintext http:// to a "
            "non-loopback host; use https:// or pass allow_insecure_http=True for a trusted LAN server.",
            code="refused",
        )
    return target


def read_bounded_body(resp: http.client.HTTPResponse, *, max_bytes: int, safe_url: str) -> bytes:
    """Stream an HTTP response body while enforcing ``max_bytes``."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise DataRefusal(
                f"{safe_url}: response exceeded the {max_bytes}-byte size limit.",
                code="refused",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def raise_http_refusal(resp: PinnedResponse) -> None:
    """Raise :class:`DataRefusal` with a PII-redacted snippet for non-2xx responses."""
    snippet = resp.body[:240].decode("utf-8", errors="replace").strip()
    if snippet:
        snippet, _ = mask_pii_and_secrets(snippet)
    snippet_note = f" ({snippet})" if snippet else ""
    raise DataRefusal(f"{resp.safe_url}: HTTP {resp.status} {resp.reason}{snippet_note}".strip())


def _headers_carry_credentials(headers: Mapping[str, str]) -> bool:
    return any(k.lower() in _CREDENTIAL_HEADER_NAMES and str(v).strip() for k, v in headers.items())


@dataclass(frozen=True)
class PinnedResponse:
    """HTTP response returned by :class:`PinnedHTTPClient`."""

    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    safe_url: str

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise DataRefusal(f"{self.safe_url}: invalid JSON response: {exc}") from None


class PinnedHTTPClient:
    """Origin-bound, DNS-pinned, redirect-blocking HTTP(S) client for trace connectors."""

    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        allow_loopback: bool = True,
        allow_private_lan: bool = False,
        allow_insecure_http: bool = False,
        has_credentials: bool | None = None,
        max_retries: int = 2,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self._base_headers = {str(k): str(v) for k, v in (headers or {}).items() if v is not None}
        self._has_credentials = (
            bool(has_credentials)
            if has_credentials is not None
            else _headers_carry_credentials(self._base_headers)
        )
        self._timeout = float(timeout)
        self._max_bytes = int(max_bytes)
        self._allow_loopback = bool(allow_loopback)
        self._allow_private_lan = bool(allow_private_lan)
        self._allow_insecure_http = bool(allow_insecure_http)
        self._max_retries = max(0, int(max_retries))
        self._ssl_context = ssl_context

        cleaned_base = base_url.strip().rstrip("/")
        if "?" in cleaned_base or "#" in cleaned_base:
            raise DataRefusal(
                "Connector base_url must not contain query strings or fragments.", code="refused"
            )
        self._base_target = resolve_pinned_url(
            cleaned_base,
            allow_loopback=self._allow_loopback,
            allow_private_lan=self._allow_private_lan,
            has_credentials=self._has_credentials,
            allow_insecure_http=self._allow_insecure_http,
        )
        self._base_url = cleaned_base
        self._origin = self._base_target.origin

    @property
    def origin(self) -> tuple[str, str, int]:
        return self._origin

    @property
    def safe_base_url(self) -> str:
        return self._base_target.safe_url

    def _build_url(
        self,
        path_or_url: str,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    ) -> str:
        raw = path_or_url.strip()
        full = (
            raw
            if raw.lower().startswith(("http://", "https://"))
            else (self._base_url + (raw if raw.startswith("/") else "/" + raw))
        )
        if not params:
            return full
        items = params.items() if isinstance(params, Mapping) else params
        pairs: list[tuple[str, str]] = []
        for k, v in items:
            if v is None:
                continue
            for sub in v if isinstance(v, (list, tuple)) else (v,):
                if sub is not None:
                    pairs.append((str(k), str(sub)))
        return (
            f"{full}{'&' if '?' in full else '?'}{urllib.parse.urlencode(pairs, doseq=True)}"
            if pairs
            else full
        )

    def _send_once(
        self,
        target: PinnedTarget,
        ip_index: int,
        method: str,
        headers: Mapping[str, str],
        body_bytes: bytes | None,
    ) -> PinnedResponse:
        conn = open_pinned_connection(
            target, timeout=self._timeout, ssl_context=self._ssl_context, ip_index=ip_index
        )
        try:
            conn.request(
                method.upper(), target.path_and_query, body=body_bytes, headers=dict(headers)
            )
            resp = conn.getresponse()
            if resp.status in REDIRECT_STATUSES:
                raise DataRefusal(
                    f"{target.safe_url}: refused HTTP {resp.status} redirect "
                    "(redirects are disabled for trace connectors).",
                    code="refused",
                )
            raw_body = read_bounded_body(resp, max_bytes=self._max_bytes, safe_url=target.safe_url)
            return PinnedResponse(
                status=resp.status,
                reason=resp.reason or "",
                headers={k.lower(): v for k, v in resp.getheaders()},
                body=raw_body,
                safe_url=target.safe_url,
            )
        finally:
            conn.close()

    def request(
        self,
        method: str,
        path_or_url: str,
        *,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
        raise_for_status: bool = True,
    ) -> PinnedResponse:
        full_url = self._build_url(path_or_url, params=params)
        merged = {
            **self._base_headers,
            **{str(k): str(v) for k, v in (headers or {}).items() if v is not None},
        }
        target = resolve_pinned_url(
            full_url,
            allow_loopback=self._allow_loopback,
            allow_private_lan=self._allow_private_lan,
            has_credentials=self._has_credentials or _headers_carry_credentials(merged),
            allow_insecure_http=self._allow_insecure_http,
        )
        if target.origin != self._origin:
            raise DataRefusal(
                f"{target.safe_url}: refused cross-origin request outside pinned connector origin "
                f"{self._base_target.safe_url}.",
                code="refused",
            )

        body_bytes = (
            json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            if json_body is not None
            else None
        )
        if body_bytes is not None:
            merged.setdefault("Content-Type", "application/json")
            merged["Content-Length"] = str(len(body_bytes))
        merged["Host"] = target.host_header
        merged.setdefault("User-Agent", "ActuatorTraceConnector/1.0")
        merged.setdefault("Accept", "application/json, application/x-ndjson, */*")
        merged["Connection"] = "close"

        n_ips = len(target.pinned_ips or (target.pinned_ip,))
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            retry_delay: float | None = None
            for ip_idx in range(n_ips):
                try:
                    pinned_resp = self._send_once(target, ip_idx, method, merged, body_bytes)
                except DataRefusal:
                    raise
                except (http.client.HTTPException, ssl.SSLError, OSError) as exc:
                    last_exc = exc
                    continue
                if pinned_resp.status in _RETRYABLE_STATUSES and attempt < self._max_retries:
                    retry_after = pinned_resp.headers.get("retry-after")
                    delay = 0.25 * (2**attempt)
                    if retry_after:
                        try:
                            delay = min(5.0, max(0.05, float(retry_after)))
                        except ValueError:
                            pass
                    retry_delay = delay
                    break
                if raise_for_status and not (200 <= pinned_resp.status < 300):
                    raise_http_refusal(pinned_resp)
                return pinned_resp
            if retry_delay is not None:
                time.sleep(retry_delay)
                continue
            if attempt < self._max_retries:
                time.sleep(0.25 * (2**attempt))
                continue
            raise DataRefusal(f"{target.safe_url}: network error: {last_exc}") from None
        raise DataRefusal(f"{target.safe_url}: request failed: {last_exc}")

    def get(
        self,
        path_or_url: str,
        *,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
        raise_for_status: bool = True,
    ) -> PinnedResponse:
        return self.request(
            "GET", path_or_url, params=params, headers=headers, raise_for_status=raise_for_status
        )

    def post(
        self,
        path_or_url: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
        raise_for_status: bool = True,
    ) -> PinnedResponse:
        return self.request(
            "POST",
            path_or_url,
            params=params,
            json_body=json_body,
            headers=headers,
            raise_for_status=raise_for_status,
        )


_ENV_CREDENTIAL_KEYS: dict[str, tuple[tuple[str, str], ...]] = {
    "sitrep": (("sitrep_token", "SITREP_TOKEN"), ("host", "SITREP_URL")),
    "langfuse": (
        ("public_key", "LANGFUSE_PUBLIC_KEY"),
        ("secret_key", "LANGFUSE_SECRET_KEY"),
        ("host", "LANGFUSE_HOST"),
    ),
    "langsmith": (
        ("api_key", "LANGSMITH_API_KEY"),
        ("api_key", "LANGCHAIN_API_KEY"),
        ("host", "LANGSMITH_ENDPOINT"),
        ("project", "LANGSMITH_PROJECT"),
    ),
    "braintrust": (
        ("api_key", "BRAINTRUST_API_KEY"),
        ("host", "BRAINTRUST_API_URL"),
        ("project", "BRAINTRUST_PROJECT"),
    ),
    "posthog": (
        ("personal_api_key", "POSTHOG_PERSONAL_API_KEY"),
        ("api_key", "POSTHOG_API_KEY"),
        ("host", "POSTHOG_HOST"),
        ("project", "POSTHOG_PROJECT_ID"),
    ),
}


def load_connector_credentials(
    source: str,
    explicit: Mapping[str, str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    include_env: bool = True,
) -> dict[str, str]:
    """Load connector credentials from env vars, optional ``ACTUATOR_CREDENTIAL_FILE``, and ``explicit``."""
    source_env = env if env is not None else os.environ
    resolved: dict[str, str] = {}
    key_name = source.strip().lower()

    if include_env:
        for canonical, env_var in _ENV_CREDENTIAL_KEYS.get(key_name, ()):
            if canonical not in resolved:
                val = source_env.get(env_var)
                if (isinstance(val, str)) and (val.strip()):
                    resolved[canonical] = val.strip()

    cred_file_raw = source_env.get("ACTUATOR_CREDENTIAL_FILE")
    if isinstance(cred_file_raw, str) and cred_file_raw.strip():
        cred_path = Path(cred_file_raw.strip()).expanduser()
        ephemeral = str(source_env.get("ACTUATOR_CREDENTIAL_EPHEMERAL") or "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        try:
            if not cred_path.exists():
                raise DataRefusal(
                    "ACTUATOR_CREDENTIAL_FILE points to a file that does not exist.", code="refused"
                )
            try:
                parsed = json.loads(cred_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                raise DataRefusal(
                    f"ACTUATOR_CREDENTIAL_FILE could not be parsed as JSON: {type(exc).__name__}",
                    code="refused",
                ) from None
            if not isinstance(parsed, Mapping):
                raise DataRefusal(
                    "ACTUATOR_CREDENTIAL_FILE must contain a JSON object of credentials.",
                    code="refused",
                )
            nested = parsed.get(key_name)
            source_map = nested if isinstance(nested, Mapping) else parsed
            for k, v in source_map.items():
                if isinstance(v, str) and v.strip():
                    resolved[str(k)] = v.strip()
        finally:
            if ephemeral:
                try:
                    cred_path.unlink(missing_ok=True)
                except OSError:
                    pass

    for k, v in (explicit or {}).items():
        if isinstance(v, str) and v.strip():
            resolved[str(k)] = v.strip()
    return resolved
