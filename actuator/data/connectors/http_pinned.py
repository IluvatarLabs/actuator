"""Connection-bound SSRF-safe HTTP(S) client and credential loader for trace connectors.

Pure Python standard library; zero PyTorch or third-party HTTP library imports.

Security invariants:
1. Resolve DNS once via :func:`socket.getaddrinfo`, validate every returned IP address, and connect
   directly to the validated IP via :class:`_PinnedHTTPConnection` / :class:`_PinnedHTTPSConnection`
   with explicit ``Host`` header and TLS SNI — defeating DNS rebinding and bypassing env proxies.
2. Block cloud metadata hostnames/IPs, link-local, unspecified, multicast, CGNAT, and (by default)
   private LAN ranges. Loopback (``127.0.0.1``, ``::1``, ``localhost``) is permitted only when
   explicitly allowed (for local SITREP / self-hosted instances).
3. Reject embedded URL credentials (``user:pass@host``).
4. Require ``https://`` whenever credentials are sent to any non-loopback host unless the caller
   explicitly opts in with ``allow_insecure_http=True`` (for trusted LAN self-hosted SITREP).
5. Disable HTTP redirects (301/302/303/307/308 raise :class:`DataRefusal`).
6. Bind credentials strictly to the initial ``(scheme, host, port)`` origin across pagination.
7. Never echo raw URLs with query strings, fragments, or credentials in error messages.
8. Load credentials from environment variables or an ephemeral ``ACTUATOR_CREDENTIAL_FILE`` JSON
   file (unlinked immediately after reading when ``ACTUATOR_CREDENTIAL_EPHEMERAL=1``).
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import socket
import ssl
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.data.rows import DataRefusal

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "PinnedHTTPClient",
    "PinnedResponse",
    "PinnedTarget",
    "_PinnedHTTPConnection",
    "_PinnedHTTPSConnection",
    "load_connector_credentials",
    "resolve_pinned_url",
    "sanitize_url_for_error",
]

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RESPONSE_BYTES = 100 * 1024 * 1024  # 100 MiB

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
    }
)
_ALWAYS_FORBIDDEN_NETS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)
_PRIVATE_LAN_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.IPv4Network((0xC0A80000, 16)),
    ipaddress.ip_network("fc00::/7"),
)
_LOOPBACK_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
)
_WELL_KNOWN_TRANSLATION_NET = ipaddress.ip_network("64:ff9b::/96")
_CREDENTIAL_HEADER_NAMES = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-sitrep-token",
        "cookie",
        "proxy-authorization",
    }
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


def sanitize_url_for_error(url: str) -> str:
    """Return ``scheme://host[:port]/path`` with all credentials, queries, and fragments stripped."""
    if not isinstance(url, str) or not url.strip():
        return "<empty-url>"
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return "<invalid-url>"
    scheme = (parsed.scheme or "").lower()
    host = parsed.hostname
    if not scheme or not host:
        return "<invalid-url>"
    try:
        port = parsed.port
    except ValueError:
        port = None
    host_display = f"[{host}]" if ":" in host and not host.startswith("[") else host
    default_port = 443 if scheme == "https" else 80
    authority = host_display if (port is None or port == default_port) else f"{host_display}:{port}"
    path = parsed.path or "/"
    return f"{scheme}://{authority}{path}"


def _unwrap_ip(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(
            address.split("%", 1)[0]
        )
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        if ip.sixtofour is not None:
            return ip.sixtofour
        if ip.teredo is not None:
            return ip.teredo[1]
        if ip in _WELL_KNOWN_TRANSLATION_NET:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def _is_loopback_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return ip.is_loopback or any(ip in net for net in _LOOPBACK_NETS)


def _is_always_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        return True
    return any(ip in net for net in _ALWAYS_FORBIDDEN_NETS)


def _is_private_lan_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return any(ip in net for net in _PRIVATE_LAN_NETS)


def _validate_ip(
    addr: str,
    *,
    safe_label: str,
    allow_loopback: bool,
    allow_private_lan: bool,
) -> bool:
    """Validate one resolved IP. Returns ``True`` if loopback, raises :class:`DataRefusal` if blocked."""
    ip = _unwrap_ip(addr)
    if ip is None:
        raise DataRefusal(f"{safe_label}: refused unparseable IP address", code="refused")
    if _is_loopback_ip(ip):
        if not allow_loopback:
            raise DataRefusal(
                f"{safe_label}: refused URL targeting loopback address (loopback is disabled)",
                code="refused",
            )
        return True
    if _is_always_forbidden_ip(ip):
        raise DataRefusal(
            f"{safe_label}: refused URL targeting link-local, metadata, or reserved IP address",
            code="refused",
        )
    if _is_private_lan_ip(ip):
        if not allow_private_lan:
            raise DataRefusal(
                f"{safe_label}: refused URL targeting private LAN IP address "
                "(pass --allow-private-lan to opt in for a trusted LAN server)",
                code="refused",
            )
        return False
    if ip.is_private or not ip.is_global:
        raise DataRefusal(
            f"{safe_label}: refused URL targeting private or non-public IP address",
            code="refused",
        )
    return False


@dataclass(frozen=True)
class PinnedTarget:
    """Validated, DNS-pinned HTTP(S) target."""

    scheme: str
    hostname: str
    port: int
    pinned_ip: str
    path_and_query: str
    is_loopback: bool
    safe_url: str
    pinned_ips: tuple[str, ...] = ()

    @property
    def origin(self) -> tuple[str, str, int]:
        return (self.scheme, self.hostname.lower(), self.port)


def resolve_pinned_url(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_private_lan: bool = False,
    has_credentials: bool = False,
    allow_insecure_http: bool = False,
) -> PinnedTarget:
    """Validate ``url``, check embedded-credential / SSRF / HTTPS rules, and pin one IP address."""
    if not isinstance(url, str) or not url.strip():
        raise DataRefusal("Connector URL must be a non-empty http:// or https:// URL.", code="refused")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise DataRefusal("Connector URL contains forbidden control characters.", code="refused")
    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except ValueError:
        raise DataRefusal("Connector URL is malformed.", code="refused") from None

    # Reject embedded credentials (user:pass@host) before anything else; never echo them.
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise DataRefusal(
            "Connector URL must not contain embedded credentials (user:pass@host); "
            "pass credentials via environment variables or ACTUATOR_CREDENTIAL_FILE.",
            code="refused",
        )

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise DataRefusal(
            f"Unsupported connector URL scheme {scheme or '<missing>'!r}; only http and https are allowed.",
            code="refused",
        )
    hostname = (parsed.hostname or "").strip()
    if not hostname:
        raise DataRefusal("Connector URL is missing a hostname.", code="refused")
    try:
        explicit_port = parsed.port
    except ValueError:
        raise DataRefusal("Connector URL has an invalid port.", code="refused") from None
    if explicit_port is not None and not (1 <= explicit_port <= 65535):
        raise DataRefusal(
            f"Connector URL port {explicit_port} is out of range (1-65535).",
            code="refused",
        )
    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    path_and_query = f"{path}?{parsed.query}" if parsed.query else path
    safe_label = sanitize_url_for_error(cleaned)

    bare_host = hostname.lower().rstrip(".")
    if bare_host in _BLOCKED_METADATA_HOSTS:
        raise DataRefusal(
            f"{safe_label}: refused blocked cloud metadata hostname.",
            code="refused",
        )
    if bare_host == "localhost" and not allow_loopback:
        raise DataRefusal(
            f"{safe_label}: refused loopback host 'localhost' (loopback is disabled).",
            code="refused",
        )

    pinned_ip: str | None = None
    validated_ips: list[str] = []
    is_loopback = False

    try:
        raw_literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(
            hostname.split("%", 1)[0]
        )
    except ValueError:
        raw_literal = None

    if raw_literal is not None:
        is_loopback = _validate_ip(
            hostname,
            safe_label=safe_label,
            allow_loopback=allow_loopback,
            allow_private_lan=allow_private_lan,
        )
        if isinstance(raw_literal, ipaddress.IPv6Address) and raw_literal.ipv4_mapped is not None:
            pinned_ip = str(raw_literal.ipv4_mapped)
        else:
            pinned_ip = str(raw_literal)
        validated_ips.append(pinned_ip)
    else:
        try:
            infos = socket.getaddrinfo(bare_host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise DataRefusal(
                f"{safe_label}: could not resolve hostname: {exc}",
                code="refused",
            ) from None
        if not infos:
            raise DataRefusal(f"{safe_label}: hostname resolved to no IP addresses.", code="refused")
        loopback_flags: list[bool] = []
        seen_ips: set[str] = set()
        for info in infos:
            addr = str(info[4][0])
            lb = _validate_ip(
                addr,
                safe_label=safe_label,
                allow_loopback=allow_loopback,
                allow_private_lan=allow_private_lan,
            )
            loopback_flags.append(lb)
            if addr not in seen_ips:
                seen_ips.add(addr)
                validated_ips.append(addr)
        pinned_ip = validated_ips[0]
        is_loopback = all(loopback_flags)

    if has_credentials and scheme != "https" and not is_loopback and not allow_insecure_http:
        raise DataRefusal(
            f"{safe_label}: refused sending credentials over plaintext http:// to a non-loopback host; "
            "use https:// or explicitly opt in with allow_insecure_http=True for a trusted LAN server.",
            code="refused",
        )

    return PinnedTarget(
        scheme=scheme,
        hostname=hostname,
        port=port,
        pinned_ip=pinned_ip,
        path_and_query=path_and_query,
        is_loopback=is_loopback,
        safe_url=safe_label,
        pinned_ips=tuple(validated_ips),
    )


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection pinned directly to a validated IP address (bypasses DNS rebinding & proxies)."""

    def __init__(self, pinned_ip: str, port: int, *, timeout: float) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned directly to a validated IP with TLS SNI & hostname verification."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        *,
        server_hostname: str,
        timeout: float,
        context: ssl.SSLContext | None = None,
    ) -> None:
        ctx = context if context is not None else ssl.create_default_context()
        super().__init__(host=pinned_ip, port=port, timeout=timeout, context=ctx)
        self._pinned_ip = pinned_ip
        self._server_hostname = server_hostname

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(
                raw_sock, server_hostname=self._server_hostname
            )
        except Exception:
            raw_sock.close()
            raise


def _format_host_header(hostname: str, scheme: str, port: int) -> str:
    host_part = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    default_port = 443 if scheme == "https" else 80
    return host_part if port == default_port else f"{host_part}:{port}"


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
        self._base_headers: dict[str, str] = {
            str(k): str(v) for k, v in (headers or {}).items() if v is not None
        }
        creds = (
            bool(has_credentials)
            if has_credentials is not None
            else _headers_carry_credentials(self._base_headers)
        )
        self._has_credentials = creds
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
                "Connector base_url must not contain query strings or fragments.",
                code="refused",
            )
        try:
            parsed_base = urllib.parse.urlsplit(cleaned_base)
        except ValueError:
            raise DataRefusal("Connector base_url is malformed.", code="refused") from None
        if parsed_base.query or parsed_base.fragment:
            raise DataRefusal(
                "Connector base_url must not contain query strings or fragments.",
                code="refused",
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
        if raw.lower().startswith(("http://", "https://")):
            full = raw
        else:
            suffix = raw if raw.startswith("/") else "/" + raw
            full = self._base_url + suffix
        if params:
            pairs: list[tuple[str, str]] = []
            items = params.items() if isinstance(params, Mapping) else params
            for k, v in items:
                if v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    for sub in v:
                        if sub is not None:
                            pairs.append((str(k), str(sub)))
                else:
                    pairs.append((str(k), str(v)))
            if pairs:
                sep = "&" if "?" in full else "?"
                full = full + sep + urllib.parse.urlencode(pairs, doseq=True)
        return full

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
        merged_headers: dict[str, str] = {**self._base_headers}
        if headers:
            merged_headers.update({str(k): str(v) for k, v in headers.items() if v is not None})
        req_has_creds = self._has_credentials or _headers_carry_credentials(merged_headers)

        target = resolve_pinned_url(
            full_url,
            allow_loopback=self._allow_loopback,
            allow_private_lan=self._allow_private_lan,
            has_credentials=req_has_creds,
            allow_insecure_http=self._allow_insecure_http,
        )
        if target.origin != self._origin:
            raise DataRefusal(
                f"{target.safe_url}: refused cross-origin request outside pinned connector origin "
                f"{self._base_target.safe_url}.",
                code="refused",
            )

        body_bytes: bytes | None = None
        if json_body is not None:
            body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            merged_headers.setdefault("Content-Type", "application/json")

        merged_headers["Host"] = _format_host_header(target.hostname, target.scheme, target.port)
        merged_headers.setdefault("User-Agent", "ActuatorTraceConnector/1.0")
        merged_headers.setdefault("Accept", "application/json, application/x-ndjson, */*")
        merged_headers["Connection"] = "close"
        if body_bytes is not None:
            merged_headers["Content-Length"] = str(len(body_bytes))

        candidate_ips = target.pinned_ips or (target.pinned_ip,)
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            retry_delay: float | None = None
            for candidate_ip in candidate_ips:
                conn: http.client.HTTPConnection
                if target.scheme == "https":
                    conn = _PinnedHTTPSConnection(
                        candidate_ip,
                        target.port,
                        server_hostname=target.hostname,
                        timeout=self._timeout,
                        context=self._ssl_context,
                    )
                else:
                    conn = _PinnedHTTPConnection(
                        candidate_ip,
                        target.port,
                        timeout=self._timeout,
                    )
                try:
                    conn.request(
                        method.upper(),
                        target.path_and_query,
                        body=body_bytes,
                        headers=merged_headers,
                    )
                    resp = conn.getresponse()
                    status = resp.status
                    reason = resp.reason or ""
                    resp_headers = {k.lower(): v for k, v in resp.getheaders()}

                    if status in _REDIRECT_STATUSES:
                        raise DataRefusal(
                            f"{target.safe_url}: refused HTTP {status} redirect "
                            "(redirects are disabled for trace connectors).",
                            code="refused",
                        )

                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self._max_bytes:
                            raise DataRefusal(
                                f"{target.safe_url}: response exceeded the {self._max_bytes}-byte size limit.",
                                code="refused",
                            )
                        chunks.append(chunk)
                    raw_body = b"".join(chunks)

                    if status in _RETRYABLE_STATUSES and attempt < self._max_retries:
                        retry_after = resp_headers.get("retry-after")
                        delay = 0.25 * (2**attempt)
                        if retry_after:
                            try:
                                delay = min(5.0, max(0.05, float(retry_after)))
                            except ValueError:
                                pass
                        retry_delay = delay
                        break

                    pinned_resp = PinnedResponse(
                        status=status,
                        reason=reason,
                        headers=resp_headers,
                        body=raw_body,
                        safe_url=target.safe_url,
                    )
                    if raise_for_status and not (200 <= status < 300):
                        from actuator.eval.providers import mask_pii_and_secrets

                        snippet = raw_body[:240].decode("utf-8", errors="replace").strip()
                        if snippet:
                            snippet, _ = mask_pii_and_secrets(snippet)
                        snippet_note = f" ({snippet})" if snippet else ""
                        raise DataRefusal(
                            f"{target.safe_url}: HTTP {status} {reason}{snippet_note}".strip()
                        )
                    return pinned_resp
                except DataRefusal:
                    raise
                except (http.client.HTTPException, ssl.SSLError, OSError) as exc:
                    last_exc = exc
                    continue
                finally:
                    conn.close()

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
            "GET",
            path_or_url,
            params=params,
            headers=headers,
            raise_for_status=raise_for_status,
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
    "sitrep": (
        ("sitrep_token", "SITREP_TOKEN"),
        ("host", "SITREP_URL"),
    ),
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
    """Load credentials for ``source`` from env vars, optional ``ACTUATOR_CREDENTIAL_FILE``, and ``explicit``.

    When ``include_env=False`` (used when a caller supplies a custom non-default ``host``),
    ambient connector environment variables are skipped to prevent exfiltrating server-side
    keys to an untrusted host while still honoring ``ACTUATOR_CREDENTIAL_FILE`` and
    ``explicit`` credentials.

    If ``ACTUATOR_CREDENTIAL_EPHEMERAL=1`` is set alongside ``ACTUATOR_CREDENTIAL_FILE``, the
    credential JSON file is unlinked immediately in a ``finally`` block after reading.
    """
    source_env = env if env is not None else os.environ
    resolved: dict[str, str] = {}

    # 1. Environment variables (lowest precedence; skipped when include_env=False)
    key_name = source.strip().lower()
    if include_env:
        for canonical, env_var in _ENV_CREDENTIAL_KEYS.get(key_name, ()):
            if canonical in resolved:
                continue
            val = source_env.get(env_var)
            if isinstance(val, str) and val.strip():
                resolved[canonical] = val.strip()

    # 2. Ephemeral or configured credential file (ACTUATOR_CREDENTIAL_FILE)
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
                    "ACTUATOR_CREDENTIAL_FILE points to a file that does not exist.",
                    code="refused",
                )
            try:
                raw_text = cred_path.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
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
            # Accept flat dict or per-connector nested dict (e.g. {"sitrep": {"token": "..."}}).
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

    # 3. Explicit programmatic credentials (highest precedence, in-memory only)
    if explicit:
        for k, v in explicit.items():
            if isinstance(v, str) and v.strip():
                resolved[str(k)] = v.strip()

    return resolved
