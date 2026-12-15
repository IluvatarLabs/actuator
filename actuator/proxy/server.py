"""Standalone BYO-agent 4-dialect capture proxy over Starlette + uvicorn + httpx.

Security and dependency boundaries
----------------------------------
- Pure stdlib at module import time; ``starlette``, ``uvicorn``, and ``httpx`` are imported
  lazily inside :meth:`CaptureProxyServer.build_app` / :meth:`CaptureProxyServer.start`.
  Zero ``fastapi`` dependency.
- Strict loopback default (``127.0.0.1:8787``). Non-loopback hosts (including ``0.0.0.0``
  and ``::``) are refused unless ``allow_lan=True`` AND a non-empty bearer or HMAC token is
  configured.
- Default-deny ASGI raw-path + canonical path allowlist checked before routing. Every
  non-allowlisted route (including vLLM control routes and traversal variants) returns 403.
- Startup and per-request SSRF validation resolving host IPs via :func:`socket.getaddrinfo`,
  normalizing IPv4-mapped IPv6 addresses, pinning outbound connections to validated IPs
  (with explicit ``Host`` header and TLS ``sni_hostname``), rejecting link-local,
  unspecified, multicast, reserved, and cloud metadata destinations, and always running
  ``httpx.AsyncClient(follow_redirects=False, trust_env=False)``.
- Optional fail-closed tool-call guard (``guard_enabled=True``) integrating
  :class:`actuator.harness.guard_proxy.ToolCallGuard` on ``/v1/chat/completions`` and
  ``/v1/messages``, refusing unguarded dialects (``/v1/responses``, ``/v1/completions``,
  ``/v1beta/...``) with HTTP 403.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import posixpath
import re
import secrets
import socket
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from actuator.errors import ActuatorRefusal
from actuator.proxy.dialects import (
    MAX_CAPTURE_BYTES,
    apply_vllm_token_id_injection,
    create_stream_assembler,
    detect_dialect,
    parse_request,
    parse_response,
)
from actuator.proxy.redact import (
    SENSITIVE_HEADERS,
    SENSITIVE_QUERY_KEYS,
    RedactionStats,
    redact_object,
    redact_text,
    redact_url,
)
from actuator.proxy.store import DEFAULT_ACL_SCOPE, ProxyStore, TurnRecord
from actuator.recipes.stages import validate_acl_scope

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "EXACT_ALLOWED_PROXY_PATHS",
    "CaptureProxyServer",
    "ProxyAuthManager",
    "VerifiedAuth",
    "is_allowed_proxy_path",
    "is_strict_loopback_host",
    "validate_upstream_url",
]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_MAX_REQUEST_BYTES = 32 * 1024 * 1024

EXACT_ALLOWED_PROXY_PATHS: frozenset[str] = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/models",
        "/healthz",
    }
)

_GOOGLE_ALLOWED_PATH_RE = re.compile(
    r"^/v1beta/models/[a-zA-Z0-9._-]+:(?:generateContent|streamGenerateContent)$"
)
_SAFE_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
_SAFE_HMAC_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_HEX_RE = re.compile(r"^[0-9a-f]{32,128}$")
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c|00|3b)", re.IGNORECASE)

_STRICT_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})

_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_STRIP_RESPONSE_HEADERS: frozenset[str] = _HOP_BY_HOP_HEADERS | frozenset({"content-encoding"})

_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "169.254.169.254",
        "169.254.170.2",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)

_BLOCKED_METADATA_IPS: frozenset[ipaddress.IPv4Address | ipaddress.IPv6Address] = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("169.254.170.2"),
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)


# ---------------------------------------------------------------------------
# Strict Loopback, Route Allowlist, SSRF Validation, and Auth
# ---------------------------------------------------------------------------


def is_strict_loopback_host(host: str) -> bool:
    """Return ``True`` strictly for ``127.0.0.1``, ``::1``, or ``localhost`` (never ``0.0.0.0``)."""
    cleaned = str(host or "").strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned in _STRICT_LOOPBACK_HOSTS


def _validate_bind_host(host: str, *, allow_lan: bool, has_auth_token: bool) -> str:
    raw = str(host or "").strip()
    if not raw:
        raise ActuatorRefusal(
            "Capture proxy host must not be empty.",
            code="refused",
            facts={"host": host},
        )
    cleaned = raw[1:-1] if (raw.startswith("[") and raw.endswith("]")) else raw
    if is_strict_loopback_host(cleaned):
        return "127.0.0.1" if cleaned.lower() == "localhost" else cleaned

    if not allow_lan:
        raise ActuatorRefusal(
            f"Refusing to bind capture proxy to non-loopback host {host!r}. "
            "Use 127.0.0.1/::1/localhost, or pass allow_lan=True (--allow-lan) with an auth token.",
            code="refused",
            facts={"host": host, "allow_lan": False},
        )
    if not has_auth_token:
        raise ActuatorRefusal(
            f"Refusing to bind capture proxy to non-loopback host {host!r} without authentication. "
            "Configure a non-empty bearer or HMAC token alongside allow_lan=True.",
            code="refused",
            facts={"host": host, "allow_lan": True, "auth_configured": False},
        )
    return cleaned


def _check_single_path_candidate(candidate: str) -> bool:
    if not isinstance(candidate, str) or not candidate or not candidate.startswith("/"):
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() or ch in "?#\\% ;" for ch in candidate):
        return False
    if _ENCODED_TRAVERSAL_RE.search(candidate):
        return False
    if ".." in candidate or "//" in candidate or "/./" in candidate or candidate.endswith("/."):
        return False
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        return False
    if posixpath.normpath(candidate) != candidate:
        return False
    if candidate in EXACT_ALLOWED_PROXY_PATHS:
        return True
    return bool(_GOOGLE_ALLOWED_PATH_RE.fullmatch(candidate))


def is_allowed_proxy_path(path: str, raw_path: bytes | str | None = None) -> bool:
    """Default-deny allowlist validating both ASGI ``raw_path`` and canonical ``path``."""
    if not _check_single_path_candidate(path):
        return False
    if raw_path is not None:
        if isinstance(raw_path, (bytes, bytearray)):
            raw_str = raw_path.decode("latin-1")
        else:
            raw_str = str(raw_path)
        if raw_str:
            if not _check_single_path_candidate(raw_str):
                return False
            if raw_str != path:
                return False
    return True


def _normalize_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return addr.ipv4_mapped
        if addr.sixtofour is not None:
            return addr.sixtofour
        if addr.teredo is not None:
            return addr.teredo[1]
    return addr


def _check_resolved_ip(
    raw_addr: str,
    *,
    upstream_label: str,
    allow_loopback: bool,
    allow_private: bool,
) -> None:
    cleaned = raw_addr.split("%", 1)[0].strip("[]")
    try:
        parsed = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolved to invalid IP address {raw_addr!r}.",
            code="refused",
            facts={"upstream": upstream_label},
        ) from exc

    ip = _normalize_ip(parsed)
    if ip in _BLOCKED_METADATA_IPS:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolves to blocked cloud metadata IP {ip}.",
            code="refused",
            facts={"upstream": upstream_label, "ip": str(ip)},
        )
    if ip.is_link_local:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolves to blocked link-local IP {ip}.",
            code="refused",
            facts={"upstream": upstream_label, "ip": str(ip)},
        )
    if ip.is_unspecified:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolves to blocked unspecified IP {ip}.",
            code="refused",
            facts={"upstream": upstream_label, "ip": str(ip)},
        )
    if ip.is_multicast:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolves to blocked multicast IP {ip}.",
            code="refused",
            facts={"upstream": upstream_label, "ip": str(ip)},
        )
    if ip.is_reserved:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolves to blocked reserved IP {ip}.",
            code="refused",
            facts={"upstream": upstream_label, "ip": str(ip)},
        )
    if ip.is_loopback:
        if not allow_loopback:
            raise ActuatorRefusal(
                f"Upstream {upstream_label!r} resolves to loopback IP {ip}, which is disallowed.",
                code="refused",
                facts={"upstream": upstream_label, "ip": str(ip)},
            )
        return
    if ip.is_private and not allow_private:
        raise ActuatorRefusal(
            f"Upstream {upstream_label!r} resolves to private IP {ip}, which is disallowed.",
            code="refused",
            facts={"upstream": upstream_label, "ip": str(ip)},
        )


def _resolve_and_validate_host_ips(
    stripped_host: str,
    port: int,
    *,
    upstream_label: str,
    allow_loopback: bool,
    allow_private: bool,
) -> list[str]:
    """Resolve ``stripped_host`` via fresh ``socket.getaddrinfo`` and validate every returned IP."""
    try:
        infos = socket.getaddrinfo(stripped_host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ActuatorRefusal(
            f"Failed to resolve upstream host {stripped_host!r}: {redact_text(str(exc))}",
            code="refused",
            facts={"upstream": upstream_label, "host": stripped_host},
        ) from exc
    if not infos:
        raise ActuatorRefusal(
            f"Upstream host {stripped_host!r} resolved to no IP addresses.",
            code="refused",
            facts={"upstream": upstream_label, "host": stripped_host},
        )
    seen_raw: set[str] = set()
    validated_connect_ips: list[str] = []
    seen_connect: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        if not sockaddr or not isinstance(sockaddr[0], str):
            continue
        ip_str = sockaddr[0]
        if ip_str not in seen_raw:
            seen_raw.add(ip_str)
            _check_resolved_ip(
                ip_str,
                upstream_label=upstream_label,
                allow_loopback=allow_loopback,
                allow_private=allow_private,
            )
            cleaned = ip_str.split("%", 1)[0].strip("[]")
            parsed_ip = ipaddress.ip_address(cleaned)
            if isinstance(parsed_ip, ipaddress.IPv6Address) and parsed_ip.ipv4_mapped is not None:
                connect_ip = str(parsed_ip.ipv4_mapped)
            else:
                connect_ip = cleaned
            if connect_ip not in seen_connect:
                seen_connect.add(connect_ip)
                validated_connect_ips.append(connect_ip)
    if not validated_connect_ips:
        raise ActuatorRefusal(
            f"Upstream host {stripped_host!r} resolved to no usable IP addresses.",
            code="refused",
            facts={"upstream": upstream_label, "host": stripped_host},
        )
    return validated_connect_ips


def _resolve_upstream_target(
    base_url: str,
    *,
    allow_loopback: bool = True,
    allow_private: bool = True,
    resolve_dns: bool = True,
) -> tuple[list[str], str | None, str | None]:
    """Re-validate ``base_url`` right before forwarding and pin hostnames to validated IPs.

    Returns ``(candidate_base_urls, host_header_override, sni_hostname)`` so outbound
    connections never perform a second unvalidated DNS lookup (preventing DNS rebinding).
    """
    redacted_label = redact_url(base_url)
    parsed = urllib.parse.urlsplit(base_url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    if not host or scheme not in ("http", "https"):
        raise ActuatorRefusal(
            f"Invalid upstream URL {redacted_label!r}.",
            code="refused",
            facts={"upstream": redacted_label},
        )
    port = parsed.port or (443 if scheme == "https" else 80)
    stripped_host = host.rstrip(".")
    if stripped_host in _BLOCKED_METADATA_HOSTS or stripped_host.endswith(".metadata.google.internal"):
        raise ActuatorRefusal(
            f"Upstream host {stripped_host!r} is a blocked cloud metadata host.",
            code="refused",
            facts={"upstream": redacted_label, "host": stripped_host},
        )

    is_ip_literal = False
    try:
        ipaddress.ip_address(stripped_host.split("%", 1)[0])
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        _check_resolved_ip(
            stripped_host,
            upstream_label=redacted_label,
            allow_loopback=allow_loopback,
            allow_private=allow_private,
        )
        return [base_url], None, None

    if not resolve_dns:
        return [base_url], None, None

    connect_ips = _resolve_and_validate_host_ips(
        stripped_host,
        port,
        upstream_label=redacted_label,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
    )
    pinned_bases: list[str] = []
    for connect_ip in connect_ips:
        pinned_host = f"[{connect_ip}]" if ":" in connect_ip else connect_ip
        pinned_netloc = f"{pinned_host}:{parsed.port}" if parsed.port is not None else pinned_host
        pinned_base = urllib.parse.urlunsplit((scheme, pinned_netloc, parsed.path, "", "")).rstrip("/")
        pinned_bases.append(pinned_base)
    sni_hostname = stripped_host if scheme == "https" else None
    return pinned_bases, parsed.netloc, sni_hostname


def validate_upstream_url(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_private: bool = True,
    resolve_dns: bool = True,
) -> str:
    """Validate an upstream inference base URL against SSRF and cloud metadata targets.

    Normalizes trailing slashes and trailing ``/v1`` or ``/v1beta`` suffixes so canonical
    inference paths append cleanly without duplicating path prefixes.
    """
    raw = str(url or "").strip()
    redacted_label = redact_url(raw)
    if not raw or any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace() for c in raw):
        raise ActuatorRefusal(
            f"Invalid upstream URL {redacted_label!r}.",
            code="refused",
            facts={"upstream": redacted_label},
        )
    parsed = urllib.parse.urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ActuatorRefusal(
            f"Upstream URL {redacted_label!r} must use http:// or https://.",
            code="refused",
            facts={"upstream": redacted_label, "scheme": scheme},
        )
    if parsed.username is not None or parsed.password is not None:
        raise ActuatorRefusal(
            f"Upstream URL {redacted_label!r} must not embed credentials in the URL; "
            "configure upstream_api_key instead.",
            code="refused",
            facts={"upstream": redacted_label},
        )
    if parsed.query or parsed.fragment:
        raise ActuatorRefusal(
            f"Upstream base URL {redacted_label!r} must not contain query parameters or fragments.",
            code="refused",
            facts={"upstream": redacted_label},
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ActuatorRefusal(
            f"Upstream URL {redacted_label!r} is missing a hostname.",
            code="refused",
            facts={"upstream": redacted_label},
        )
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ActuatorRefusal(
            f"Upstream URL {redacted_label!r} has an invalid port.",
            code="refused",
            facts={"upstream": redacted_label},
        ) from exc

    stripped_host = host.rstrip(".")
    if stripped_host in _BLOCKED_METADATA_HOSTS or stripped_host.endswith(".metadata.google.internal"):
        raise ActuatorRefusal(
            f"Upstream host {stripped_host!r} is a blocked cloud metadata host.",
            code="refused",
            facts={"upstream": redacted_label, "host": stripped_host},
        )

    # Check IP literals immediately without DNS; otherwise resolve via socket.getaddrinfo.
    is_ip_literal = False
    try:
        ipaddress.ip_address(stripped_host.split("%", 1)[0])
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        _check_resolved_ip(
            stripped_host,
            upstream_label=redacted_label,
            allow_loopback=allow_loopback,
            allow_private=allow_private,
        )
    elif resolve_dns:
        _resolve_and_validate_host_ips(
            stripped_host,
            port,
            upstream_label=redacted_label,
            allow_loopback=allow_loopback,
            allow_private=allow_private,
        )

    clean_path = parsed.path.rstrip("/")
    for suffix in ("/v1", "/v1beta"):
        if clean_path.endswith(suffix):
            clean_path = clean_path[: -len(suffix)].rstrip("/")
            break
    netloc = parsed.netloc
    return urllib.parse.urlunsplit((scheme, netloc, clean_path, "", "")).rstrip("/")


@dataclass(frozen=True)
class VerifiedAuth:
    """Identity extracted from a verified proxy bearer or HMAC session token."""

    session_id: str | None
    method: Literal["bearer", "hmac"]


class ProxyAuthManager:
    """Constant-time bearer and HMAC-SHA256 session token verifier."""

    def __init__(
        self,
        *,
        bearer_token: str | None = None,
        hmac_secret: str | None = None,
    ) -> None:
        if bearer_token is None:
            resolved_bearer = f"sk-act-{secrets.token_urlsafe(32)}"
        else:
            resolved_bearer = str(bearer_token).strip()
        if not resolved_bearer:
            raise ValueError("bearer_token must be a non-empty string")
        resolved_hmac = (
            str(hmac_secret).strip() if hmac_secret is not None else resolved_bearer
        )
        if not resolved_hmac:
            raise ValueError("hmac_secret must be a non-empty string")

        self._bearer_token = resolved_bearer
        self._hmac_secret = resolved_hmac
        self._hmac_bytes = resolved_hmac.encode("utf-8")

    @property
    def bearer_token(self) -> str:
        return self._bearer_token

    def __repr__(self) -> str:
        return "ProxyAuthManager(bearer_token='<redacted>', hmac_secret='<redacted>')"

    def _sign_session(self, session_id: str) -> str:
        payload = f"sk-act:{session_id}".encode()
        return hmac.new(self._hmac_bytes, payload, hashlib.sha256).hexdigest()

    def issue_session_token(self, session_id: str) -> str:
        """Mint ``sk-act-<session>.<mac>`` signed with HMAC-SHA256."""
        cleaned = str(session_id or "").strip()
        if not _SAFE_HMAC_SESSION_RE.fullmatch(cleaned):
            raise ValueError(
                f"invalid session_id {session_id!r}; expected 1-64 [a-zA-Z0-9_-] characters"
            )
        sig = self._sign_session(cleaned)
        return f"sk-act-{cleaned}.{sig}"

    def verify(self, token: str | None) -> VerifiedAuth | None:
        """Verify ``token`` in constant time as an HMAC session token or bearer token."""
        if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
            return None

        if token.startswith("sk-act-") and "." in token:
            head, mac = token.rsplit(".", 1)
            session_id = head[len("sk-act-") :]
            if _SAFE_HMAC_SESSION_RE.fullmatch(session_id) and _HEX_RE.fullmatch(mac):
                expected = self._sign_session(session_id)
                if hmac.compare_digest(mac, expected):
                    return VerifiedAuth(session_id=session_id, method="hmac")

        if hmac.compare_digest(token, self._bearer_token):
            return VerifiedAuth(session_id=None, method="bearer")
        return None


def _extract_client_token(
    headers: Mapping[str, str],
    query_pairs: Sequence[tuple[str, str]],
) -> str | None:
    auth_header = headers.get("authorization", "").strip()
    if auth_header:
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    for hname in ("x-api-key", "x-goog-api-key", "x-actuator-token"):
        val = headers.get(hname, "").strip()
        if val:
            return val
    for k, v in query_pairs:
        if k.strip().lower() in ("key", "api_key", "apikey") and v.strip():
            return v.strip()
    return None


def _strip_sensitive_query(query_string: str) -> str:
    if not query_string:
        return ""
    pairs = urllib.parse.parse_qsl(query_string, keep_blank_values=True)
    safe = [(k, v) for k, v in pairs if k.strip().lower() not in SENSITIVE_QUERY_KEYS]
    return urllib.parse.urlencode(safe)


def _select_session_id(
    verified: VerifiedAuth,
    headers: Mapping[str, str],
    default_session_id: str,
) -> str:
    if verified.session_id:
        return verified.session_id
    for hname in ("x-actuator-session", "x-session-id"):
        candidate = headers.get(hname, "").strip()
        if candidate and _SAFE_SESSION_ID_RE.fullmatch(candidate):
            return candidate
    return default_session_id


def _build_guard_context(path: str, req_body: Mapping[str, Any]) -> Any:
    from actuator.harness.guard_proxy import GuardContext

    msgs: list[dict[str, Any]] = []
    declared_tools: frozenset[str] | None = None
    tools = req_body.get("tools")
    if isinstance(tools, list):
        names: set[str] = set()
        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            fn = tool.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
                names.add(fn["name"])
            elif isinstance(tool.get("name"), str) and tool["name"]:
                names.add(tool["name"])
        declared_tools = frozenset(names)

    if path == "/v1/messages":
        system = req_body.get("system")
        if (isinstance(system, str) and system) or isinstance(system, list):
            msgs.append({"role": "system", "content": system})
    raw_msgs = req_body.get("messages")
    if isinstance(raw_msgs, list):
        msgs.extend(m for m in raw_msgs if isinstance(m, dict))

    return GuardContext(
        messages=tuple(msgs),
        declared_tools=declared_tools,
        model_name=str(req_body.get("model") or ""),
    )


class _UnboundedUtf8LineDecoder:
    """Byte-boundary-safe UTF-8 line decoder for fail-closed stream guard rewriting."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""

    def feed(self, chunk: bytes) -> list[str]:
        if not chunk:
            return []
        self._buf += self._decoder.decode(chunk, final=False)
        lines: list[str] = []
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            lines.append(raw_line.rstrip("\r"))
        return lines

    def finish(self) -> list[str]:
        self._buf += self._decoder.decode(b"", final=True)
        lines: list[str] = []
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            lines.append(raw_line.rstrip("\r"))
        if self._buf:
            lines.append(self._buf.rstrip("\r"))
            self._buf = ""
        return lines


# ---------------------------------------------------------------------------
# Capture Proxy Server
# ---------------------------------------------------------------------------


class CaptureProxyServer:
    """Standalone BYO-agent 4-dialect capture proxy over Starlette + uvicorn + httpx."""

    def __init__(
        self,
        upstream_url: str,
        *,
        store: ProxyStore | None = None,
        db_path: str | Path | None = None,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        allow_lan: bool = False,
        auth_token: str | None = None,
        hmac_secret: str | None = None,
        auth_manager: ProxyAuthManager | None = None,
        upstream_api_key: str | None = None,
        dialect_upstreams: Mapping[str, str] | None = None,
        dialect_api_keys: Mapping[str, str] | None = None,
        acl_scope: str = DEFAULT_ACL_SCOPE,
        weight_eligible: bool = False,
        default_session_id: str = "default",
        inject_token_ids: bool = False,
        use_raw_content: bool = False,
        guard_enabled: bool = False,
        guard: Any | None = None,
        guard_plugins: Sequence[Any] = (),
        allow_loopback_upstream: bool = True,
        allow_private_upstream: bool = True,
        resolve_upstream_dns: bool = True,
        upstream_timeout_s: float = 600.0,
        max_capture_bytes: int = MAX_CAPTURE_BYTES,
        max_request_bytes: int | None = None,
    ) -> None:
        self.acl_scope = validate_acl_scope(acl_scope)
        self.weight_eligible = bool(weight_eligible)
        self.default_session_id = str(default_session_id or "default").strip() or "default"
        self.inject_token_ids = bool(inject_token_ids)
        self.use_raw_content = bool(use_raw_content)
        self.guard_enabled = bool(guard_enabled or guard is not None)
        self.upstream_timeout_s = float(upstream_timeout_s)
        self.max_capture_bytes = max(1, int(max_capture_bytes))
        if max_request_bytes is None:
            self.max_request_bytes = max(self.max_capture_bytes * 4, DEFAULT_MAX_REQUEST_BYTES)
        else:
            parsed_max_req = int(max_request_bytes)
            if parsed_max_req < 1:
                raise ValueError("max_request_bytes must be >= 1")
            self.max_request_bytes = parsed_max_req
        self._allow_loopback_upstream = bool(allow_loopback_upstream)
        self._allow_private_upstream = bool(allow_private_upstream)
        self._resolve_upstream_dns = bool(resolve_upstream_dns)

        # Auth setup: non-loopback binds strictly require explicit auth token alongside allow_lan.
        has_explicit_auth = bool(
            auth_manager is not None
            or (auth_token is not None and str(auth_token).strip())
            or (hmac_secret is not None and str(hmac_secret).strip())
        )
        self._bind_host = _validate_bind_host(
            host,
            allow_lan=bool(allow_lan),
            has_auth_token=has_explicit_auth,
        )
        self._requested_port = int(port)
        if self._requested_port < 0 or self._requested_port > 65535:
            raise ValueError(f"Invalid port {port!r}")

        self.auth = auth_manager or ProxyAuthManager(
            bearer_token=auth_token,
            hmac_secret=hmac_secret,
        )

        # Startup SSRF validation for default and per-dialect upstreams.
        self.upstream_url = validate_upstream_url(
            upstream_url,
            allow_loopback=allow_loopback_upstream,
            allow_private=allow_private_upstream,
            resolve_dns=resolve_upstream_dns,
        )
        self._dialect_upstreams: dict[str, str] = {}
        for key, url_val in (dialect_upstreams or {}).items():
            if url_val:
                norm_key = str(key).strip().lower()
                self._dialect_upstreams[norm_key] = validate_upstream_url(
                    url_val,
                    allow_loopback=allow_loopback_upstream,
                    allow_private=allow_private_upstream,
                    resolve_dns=resolve_upstream_dns,
                )

        self._upstream_api_key = str(upstream_api_key).strip() if upstream_api_key else None
        self._dialect_api_keys: dict[str, str] = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (dialect_api_keys or {}).items()
            if v and str(v).strip()
        }

        self._owns_store = store is None
        if store is not None:
            self.store = store
        else:
            resolved_db = (
                Path(db_path).expanduser()
                if db_path is not None
                else Path.home() / ".actuator" / "proxy" / "captures.sqlite"
            )
            self.store = ProxyStore(
                resolved_db,
                default_acl_scope=self.acl_scope,
                default_weight_eligible=self.weight_eligible,
            )

        self.guard: Any | None = guard
        if self.guard_enabled and self.guard is None:
            try:
                from actuator.harness.guard_proxy import ToolCallGuard

                parsed_up = urllib.parse.urlsplit(self.upstream_url)
                self.guard = ToolCallGuard(
                    plugins=list(guard_plugins),
                    use_atif_scan=True,
                    upstream_port=parsed_up.port,
                )
            except BaseException:
                if self._owns_store:
                    self.store.close()
                raise

        # Concurrency, pause/drain/resume, and stats state
        self._state_lock = threading.Lock()
        self._drained_cond = threading.Condition(self._state_lock)
        self._paused = False
        self._in_flight = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._unpaused_event: asyncio.Event | None = None

        self._stats: dict[str, int] = {
            "requests_total": 0,
            "routes_denied": 0,
            "auth_denied": 0,
            "guard_unsupported_denied": 0,
            "redirects_rejected": 0,
            "ssrf_blocked": 0,
            "turns_enqueued": 0,
            "turns_dropped": 0,
            "guard_blocks": 0,
        }

        self._bound_port: int | None = None
        self._socket: socket.socket | None = None
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._bind_host

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("CaptureProxyServer is not started")
        return self._bound_port

    @property
    def url(self) -> str:
        if ":" in self._bind_host:
            return f"http://[{self._bind_host}]:{self.port}"
        return f"http://{self._bind_host}:{self.port}"

    @property
    def paused(self) -> bool:
        with self._state_lock:
            return self._paused

    @property
    def in_flight(self) -> int:
        with self._state_lock:
            return self._in_flight

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of proxy and store metrics (zero secrets)."""
        with self._state_lock:
            snap: dict[str, Any] = dict(self._stats)
            snap["paused"] = self._paused
            snap["in_flight"] = self._in_flight
        snap["store"] = self.store.stats()
        return snap

    # -- Pause / Drain / Resume Weight-Sync Barrier -------------------------

    def pause_sync(self) -> None:
        """Hold new inference requests at the gate while in-flight streams finish."""
        with self._state_lock:
            self._paused = True
            loop = self._loop
            ev = self._unpaused_event
        if loop is not None and ev is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.clear)

    def resume_sync(self) -> None:
        """Release parked requests and resume normal upstream forwarding."""
        with self._state_lock:
            self._paused = False
            loop = self._loop
            ev = self._unpaused_event
        if loop is not None and ev is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)

    def drain_sync(self, timeout_s: float = 30.0) -> bool:
        """Wait until all currently in-flight requests finish and persist."""
        deadline = time.monotonic() + float(timeout_s)
        with self._drained_cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._drained_cond.wait(timeout=remaining)
            return True

    async def pause(self) -> None:
        """Async pause gate for weight-sync barriers."""
        self.pause_sync()

    async def resume(self) -> None:
        """Async resume releasing parked requests after weight sync."""
        self.resume_sync()

    async def drain(self, timeout_s: float = 30.0) -> bool:
        """Async drain waiting until in-flight requests reach zero."""
        return await asyncio.to_thread(self.drain_sync, timeout_s)

    def _enter_in_flight(self) -> None:
        with self._drained_cond:
            self._in_flight += 1

    def _exit_in_flight(self) -> None:
        with self._drained_cond:
            self._in_flight = max(0, self._in_flight - 1)
            if self._in_flight == 0:
                self._drained_cond.notify_all()

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        with self._state_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def _select_upstream(self, dialect: str) -> tuple[str, str | None]:
        if dialect == "anthropic":
            base = self._dialect_upstreams.get("anthropic", self.upstream_url)
            api_key = self._dialect_api_keys.get("anthropic", self._upstream_api_key)
            return base, api_key
        if dialect == "google":
            base = self._dialect_upstreams.get("google", self.upstream_url)
            api_key = self._dialect_api_keys.get("google", self._upstream_api_key)
            return base, api_key
        base = self._dialect_upstreams.get("openai", self.upstream_url)
        api_key = self._dialect_api_keys.get("openai", self._upstream_api_key)
        return base, api_key

    def _scrub_error_text(self, raw: str) -> str:
        cleaned = redact_text(redact_url(str(raw or "")))
        secrets_to_scrub = [self.auth.bearer_token]
        if self._upstream_api_key:
            secrets_to_scrub.append(self._upstream_api_key)
        secrets_to_scrub.extend(self._dialect_api_keys.values())
        for secret_val in secrets_to_scrub:
            if secret_val and len(secret_val) >= 6 and secret_val in cleaned:
                cleaned = cleaned.replace(secret_val, "[REDACTED:configured_secret]")
        return cleaned

    def _persist_turn(self, turn: TurnRecord) -> None:
        accepted = self.store.enqueue_turn(turn)
        if accepted:
            self._inc_stat("turns_enqueued")
        else:
            self._inc_stat("turns_dropped")

    # -- ASGI Application (Lazy Starlette + httpx, zero FastAPI) ------------

    def build_app(self) -> Any:
        """Construct the Starlette ASGI application wrapped with raw-path protection."""
        try:
            import httpx
            from starlette.applications import Starlette
            from starlette.requests import ClientDisconnect, Request
            from starlette.responses import JSONResponse, Response, StreamingResponse
            from starlette.routing import Route
        except ImportError as exc:
            raise ActuatorRefusal(
                "CaptureProxyServer requires the optional 'proxy' extra "
                "(starlette, uvicorn, httpx). Install with: "
                'pip install "actuator-train[proxy]"',
                code="addon_missing",
                facts={"addon": "proxy"},
                remedies=({"addon": "proxy"},),
            ) from exc

        proxy = self
        shared_clients: dict[str, Any] = {}
        lifespan_state: dict[str, bool] = {"active": False}

        async def _ensure_async_gate() -> asyncio.Event:
            loop = asyncio.get_running_loop()
            with proxy._state_lock:
                if proxy._loop is not loop or proxy._unpaused_event is None:
                    ev = asyncio.Event()
                    if not proxy._paused:
                        ev.set()
                    proxy._loop = loop
                    proxy._unpaused_event = ev
                return proxy._unpaused_event

        async def _wait_if_paused(request: Request) -> bool:
            ev = await _ensure_async_gate()
            while not ev.is_set():
                if await request.is_disconnected():
                    return False
                try:
                    await asyncio.wait_for(ev.wait(), timeout=0.1)
                except TimeoutError:
                    continue
            return True

        @contextlib.asynccontextmanager
        async def lifespan(_app: Any) -> AsyncIterator[None]:
            await _ensure_async_gate()
            lifespan_state["active"] = True
            shared_clients[""] = httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                timeout=proxy.upstream_timeout_s,
            )
            try:
                yield
            finally:
                lifespan_state["active"] = False
                to_close = list(shared_clients.values())
                shared_clients.clear()
                for c in to_close:
                    with contextlib.suppress(BaseException):
                        await c.aclose()

        async def _acquire_client(sni_hostname: str | None) -> tuple[Any, bool]:
            pool_key = sni_hostname or ""
            if lifespan_state["active"]:
                existing = shared_clients.get(pool_key)
                if existing is None:
                    existing = httpx.AsyncClient(
                        follow_redirects=False,
                        trust_env=False,
                        timeout=proxy.upstream_timeout_s,
                    )
                    shared_clients[pool_key] = existing
                return existing, False
            return (
                httpx.AsyncClient(
                    follow_redirects=False,
                    trust_env=False,
                    timeout=proxy.upstream_timeout_s,
                ),
                True,
            )

        async def _read_bounded_response(resp: Any, max_bytes: int) -> tuple[bytes, bool]:
            buf = bytearray()
            truncated = False
            async for chunk in resp.aiter_bytes():
                if not chunk:
                    continue
                remaining = max_bytes - len(buf)
                if remaining <= 0:
                    truncated = True
                    break
                if len(chunk) > remaining:
                    buf.extend(chunk[:remaining])
                    truncated = True
                    break
                buf.extend(chunk)
            return bytes(buf), truncated

        async def _open_upstream_stream(
            client: Any,
            method: str,
            candidate_urls: Sequence[str],
            *,
            content: bytes,
            headers: Mapping[str, str],
            extensions: Mapping[str, Any] | None,
        ) -> tuple[Any, Any]:
            last_exc: Exception | None = None
            for idx, candidate_url in enumerate(candidate_urls):
                cm = client.stream(
                    method,
                    candidate_url,
                    content=content,
                    headers=headers,
                    extensions=extensions,
                )
                try:
                    resp = await cm.__aenter__()
                    return cm, resp
                except httpx.ConnectError as exc:
                    last_exc = exc
                    if idx + 1 < len(candidate_urls):
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("No candidate upstream URLs resolved")

        async def handle_healthz(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "ok": True,
                    "paused": proxy.paused,
                    "in_flight": proxy.in_flight,
                }
            )

        async def handle_proxy(request: Request) -> Response:
            proxy._inc_stat("requests_total")
            path = request.url.path
            raw_path = request.scope.get("raw_path")
            if not is_allowed_proxy_path(path, raw_path):
                proxy._inc_stat("routes_denied")
                return JSONResponse({"error": "route_not_allowed"}, status_code=403)

            if path == "/healthz":
                if request.method not in ("GET", "HEAD"):
                    return JSONResponse({"error": "method_not_allowed"}, status_code=405)
                return await handle_healthz(request)

            if path == "/v1/models" and request.method != "GET":
                return JSONResponse({"error": "method_not_allowed"}, status_code=405)
            if path != "/v1/models" and request.method != "POST":
                return JSONResponse({"error": "method_not_allowed"}, status_code=405)

            lower_headers = {k.lower(): v for k, v in request.headers.items()}
            raw_query = request.url.query or ""
            query_pairs = urllib.parse.parse_qsl(raw_query, keep_blank_values=True)

            offered_token = _extract_client_token(lower_headers, query_pairs)
            verified = proxy.auth.verify(offered_token)
            if verified is None:
                proxy._inc_stat("auth_denied")
                return JSONResponse({"error": "unauthorized"}, status_code=401)

            dialect = detect_dialect(path)

            # Fail-closed guard policy: inspect OpenAI chat & Anthropic messages;
            # refuse unguarded inference dialects with 403 rather than silently bypassing.
            if proxy.guard_enabled and path not in (
                "/v1/models",
                "/v1/chat/completions",
                "/v1/messages",
            ):
                proxy._inc_stat("guard_unsupported_denied")
                return JSONResponse(
                    {
                        "error": "guard_unsupported_dialect",
                        "message": (
                            "Tool-call guard is enabled and only inspects /v1/chat/completions "
                            "and /v1/messages; refusing unguarded dialect."
                        ),
                    },
                    status_code=403,
                )

            # Pre-check Content-Length and stream-read bounded request chunks BEFORE
            # checking request.is_disconnected() inside the pause gate (Starlette's
            # is_disconnected() consumes unread http.request body messages).
            raw_content_length = lower_headers.get("content-length")
            if raw_content_length is not None and raw_content_length.strip():
                try:
                    declared_len = int(raw_content_length.strip())
                except ValueError:
                    return JSONResponse({"error": "invalid_content_length"}, status_code=400)
                if declared_len < 0:
                    return JSONResponse({"error": "invalid_content_length"}, status_code=400)
                if declared_len > proxy.max_request_bytes:
                    return JSONResponse(
                        {
                            "error": "payload_too_large",
                            "max_request_bytes": proxy.max_request_bytes,
                        },
                        status_code=413,
                    )

            req_buf = bytearray()
            try:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    if len(req_buf) + len(chunk) > proxy.max_request_bytes:
                        return JSONResponse(
                            {
                                "error": "payload_too_large",
                                "max_request_bytes": proxy.max_request_bytes,
                            },
                            status_code=413,
                        )
                    req_buf.extend(chunk)
            except ClientDisconnect:
                return JSONResponse({"error": "client_disconnected"}, status_code=499)
            raw_req_bytes = bytes(req_buf)

            if not await _wait_if_paused(request):
                return JSONResponse({"error": "client_disconnected"}, status_code=499)
            req_truncated = len(raw_req_bytes) > proxy.max_capture_bytes
            req_json: dict[str, Any] = {}
            if raw_req_bytes:
                try:
                    decoded_req = json.loads(raw_req_bytes.decode("utf-8"))
                    if isinstance(decoded_req, dict):
                        req_json = decoded_req
                except (UnicodeDecodeError, ValueError):
                    req_json = {}

            forward_body_bytes = raw_req_bytes
            if proxy.inject_token_ids and req_json and path in (
                "/v1/chat/completions",
                "/v1/completions",
            ):
                patched_req, changed = apply_vllm_token_id_injection(path, req_json)
                if changed:
                    req_json = patched_req
                    forward_body_bytes = json.dumps(
                        patched_req, ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8")

            parsed_req = parse_request(path, req_json)
            session_id = _select_session_id(verified, lower_headers, proxy.default_session_id)

            # Pre-redact request fields immediately so raw secrets do not linger in memory.
            req_redact_stats = RedactionStats()
            clean_req_messages = redact_object(parsed_req.messages, req_redact_stats)
            if req_truncated:
                clean_req_body: dict[str, Any] = {
                    "_truncated": True,
                    "bytes": len(raw_req_bytes),
                }
            else:
                clean_req_body = redact_object(req_json, req_redact_stats)

            safe_query = _strip_sensitive_query(raw_query)
            stored_endpoint = redact_url(
                f"{path}?{safe_query}" if safe_query else path,
                req_redact_stats,
            )

            upstream_base, upstream_key = proxy._select_upstream(dialect)

            forward_headers: dict[str, str] = {
                k: v
                for k, v in request.headers.items()
                if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() not in SENSITIVE_HEADERS
            }
            if upstream_key:
                if dialect == "anthropic":
                    forward_headers["x-api-key"] = upstream_key
                elif dialect == "google":
                    forward_headers["x-goog-api-key"] = upstream_key
                else:
                    forward_headers["authorization"] = f"Bearer {upstream_key}"

            is_model_list = path == "/v1/models"
            is_streaming = bool(parsed_req.stream) and not is_model_list
            is_google_sse_hint: bool | None = None
            if dialect == "google" and is_streaming:
                alt_vals = [v.lower() for k, v in query_pairs if k.lower() == "alt"]
                if "sse" in alt_vals:
                    is_google_sse_hint = True

            guard_ctx = (
                _build_guard_context(path, req_json)
                if (proxy.guard_enabled and path in ("/v1/chat/completions", "/v1/messages"))
                else None
            )

            t0 = time.monotonic()

            # Re-validate upstream DNS on EVERY outbound request and pin to the validated IP
            # to prevent DNS-rebinding TOCTOU between server startup and request connect.
            try:
                resolved_bases, pinned_host_header, sni_hostname = await asyncio.to_thread(
                    _resolve_upstream_target,
                    upstream_base,
                    allow_loopback=proxy._allow_loopback_upstream,
                    allow_private=proxy._allow_private_upstream,
                    resolve_dns=proxy._resolve_upstream_dns,
                )
            except ActuatorRefusal as exc:
                proxy._inc_stat("ssrf_blocked")
                err_text = proxy._scrub_error_text(str(exc))
                logger.warning("Capture proxy blocked upstream target: %s", err_text)
                if not is_model_list:
                    proxy._persist_turn(
                        TurnRecord(
                            session_id=session_id,
                            dialect=dialect,
                            endpoint=stored_endpoint,
                            method=request.method,
                            model=parsed_req.model,
                            status_code=502,
                            streamed=is_streaming,
                            truncated=req_truncated,
                            latency_ms=(time.monotonic() - t0) * 1000.0,
                            acl_scope=proxy.acl_scope,
                            weight_eligible=proxy.weight_eligible,
                            messages=clean_req_messages,
                            request_body=clean_req_body,
                            error=f"upstream_ssrf_blocked:{err_text}",
                            raw_redacted_count=req_redact_stats.total,
                            redacted_kinds=dict(req_redact_stats.by_kind),
                        )
                    )
                return JSONResponse({"error": "upstream_ssrf_blocked"}, status_code=502)

            if pinned_host_header:
                forward_headers["host"] = pinned_host_header
            req_extensions: dict[str, Any] | None = (
                {"sni_hostname": sni_hostname} if sni_hostname else None
            )
            candidate_urls = [
                f"{base}{path}?{safe_query}" if safe_query else f"{base}{path}"
                for base in resolved_bases
            ]

            proxy._enter_in_flight()
            released = False

            def _release_once() -> None:
                nonlocal released
                if not released:
                    released = True
                    proxy._exit_in_flight()

            client, owns_client = await _acquire_client(sni_hostname)

            if is_streaming:
                try:
                    stream_cm, upstream_resp = await _open_upstream_stream(
                        client,
                        request.method,
                        candidate_urls,
                        content=forward_body_bytes,
                        headers=forward_headers,
                        extensions=req_extensions,
                    )
                except Exception as exc:  # noqa: BLE001
                    if owns_client:
                        await client.aclose()
                    err_text = proxy._scrub_error_text(str(exc))
                    logger.warning("Capture proxy upstream stream error: %s", err_text)
                    proxy._persist_turn(
                        TurnRecord(
                            session_id=session_id,
                            dialect=dialect,
                            endpoint=stored_endpoint,
                            method=request.method,
                            model=parsed_req.model,
                            status_code=502,
                            streamed=True,
                            truncated=req_truncated,
                            latency_ms=(time.monotonic() - t0) * 1000.0,
                            acl_scope=proxy.acl_scope,
                            weight_eligible=proxy.weight_eligible,
                            messages=clean_req_messages,
                            request_body=clean_req_body,
                            error=err_text,
                            raw_redacted_count=req_redact_stats.total,
                            redacted_kinds=dict(req_redact_stats.by_kind),
                        )
                    )
                    _release_once()
                    return JSONResponse({"error": "upstream_unavailable"}, status_code=502)

                if 300 <= upstream_resp.status_code < 400:
                    status_code = upstream_resp.status_code
                    try:
                        await stream_cm.__aexit__(None, None, None)
                    finally:
                        if owns_client:
                            await client.aclose()
                        proxy._inc_stat("redirects_rejected")
                        proxy._persist_turn(
                            TurnRecord(
                                session_id=session_id,
                                dialect=dialect,
                                endpoint=stored_endpoint,
                                method=request.method,
                                model=parsed_req.model,
                                status_code=502,
                                streamed=True,
                                truncated=req_truncated,
                                latency_ms=(time.monotonic() - t0) * 1000.0,
                                acl_scope=proxy.acl_scope,
                                weight_eligible=proxy.weight_eligible,
                                messages=clean_req_messages,
                                request_body=clean_req_body,
                                error=f"upstream_redirect_rejected:{status_code}",
                                raw_redacted_count=req_redact_stats.total,
                                redacted_kinds=dict(req_redact_stats.by_kind),
                            )
                        )
                        _release_once()
                    return JSONResponse(
                        {"error": "upstream_redirect_rejected", "upstream_status": status_code},
                        status_code=502,
                    )

                resp_headers = {
                    k: v
                    for k, v in upstream_resp.headers.items()
                    if k.lower() not in _STRIP_RESPONSE_HEADERS
                }
                media_type = upstream_resp.headers.get("content-type")

                if upstream_resp.status_code != 200:
                    err_status = upstream_resp.status_code
                    try:
                        err_bytes, err_truncated = await _read_bounded_response(
                            upstream_resp, proxy.max_capture_bytes
                        )
                    finally:
                        await stream_cm.__aexit__(None, None, None)
                        if owns_client:
                            await client.aclose()
                    err_preview = proxy._scrub_error_text(
                        err_bytes.decode("utf-8", errors="replace")
                    )
                    proxy._persist_turn(
                        TurnRecord(
                            session_id=session_id,
                            dialect=dialect,
                            endpoint=stored_endpoint,
                            method=request.method,
                            model=parsed_req.model,
                            status_code=err_status,
                            streamed=True,
                            truncated=req_truncated or err_truncated,
                            latency_ms=(time.monotonic() - t0) * 1000.0,
                            acl_scope=proxy.acl_scope,
                            weight_eligible=proxy.weight_eligible,
                            messages=clean_req_messages,
                            request_body=clean_req_body,
                            error=err_preview,
                            raw_redacted_count=req_redact_stats.total,
                            redacted_kinds=dict(req_redact_stats.by_kind),
                        )
                    )
                    _release_once()
                    return Response(
                        content=err_bytes,
                        status_code=err_status,
                        headers=resp_headers,
                        media_type=media_type,
                    )

                assembler = create_stream_assembler(
                    dialect,
                    model=parsed_req.model,
                    use_raw_content=proxy.use_raw_content,
                    max_capture_bytes=proxy.max_capture_bytes,
                    content_type=media_type or "",
                    is_sse_hint=is_google_sse_hint,
                )

                guard_rewriter: Any = None
                if proxy.guard_enabled and proxy.guard is not None and path in (
                    "/v1/chat/completions",
                    "/v1/messages",
                ):
                    from actuator.harness.guard_proxy import (
                        AnthropicStreamRewriter,
                        OpenAIStreamRewriter,
                    )

                    guard_rewriter = (
                        OpenAIStreamRewriter(proxy.guard, guard_ctx)
                        if path == "/v1/chat/completions"
                        else AnthropicStreamRewriter(proxy.guard, guard_ctx)
                    )

                async def _stream_passthrough() -> AsyncIterator[bytes]:
                    stream_error = ""
                    try:
                        if guard_rewriter is not None:
                            line_decoder = _UnboundedUtf8LineDecoder()
                            async for chunk in upstream_resp.aiter_bytes():
                                if not chunk:
                                    continue
                                for line in line_decoder.feed(chunk):
                                    for out_block in guard_rewriter.feed_line(line):
                                        out_bytes = out_block.encode("utf-8")
                                        assembler.feed(out_bytes)
                                        yield out_bytes
                            for line in line_decoder.finish():
                                for out_block in guard_rewriter.feed_line(line):
                                    out_bytes = out_block.encode("utf-8")
                                    assembler.feed(out_bytes)
                                    yield out_bytes
                            for out_block in guard_rewriter.flush():
                                out_bytes = out_block.encode("utf-8")
                                assembler.feed(out_bytes)
                                yield out_bytes
                        else:
                            async for chunk in upstream_resp.aiter_bytes():
                                if chunk:
                                    assembler.feed(chunk)
                                    yield chunk
                    except asyncio.CancelledError:
                        stream_error = "client_disconnected"
                        raise
                    except BaseException as exc:
                        stream_error = proxy._scrub_error_text(str(exc))
                        raise
                    finally:
                        with contextlib.suppress(BaseException):
                            await stream_cm.__aexit__(None, None, None)
                        if owns_client:
                            with contextlib.suppress(BaseException):
                                await client.aclose()
                        if guard_rewriter is not None:
                            blocked_cnt = sum(
                                1 for d in getattr(guard_rewriter, "decisions", []) if not d.allowed
                            )
                            if blocked_cnt:
                                proxy._inc_stat("guard_blocks", blocked_cnt)

                        assembled = assembler.finish()
                        proxy._persist_turn(
                            TurnRecord(
                                session_id=session_id,
                                dialect=dialect,
                                endpoint=stored_endpoint,
                                method=request.method,
                                model=assembled.model or parsed_req.model,
                                status_code=200,
                                streamed=True,
                                truncated=req_truncated or assembled.truncated,
                                latency_ms=(time.monotonic() - t0) * 1000.0,
                                acl_scope=proxy.acl_scope,
                                weight_eligible=proxy.weight_eligible,
                                messages=clean_req_messages,
                                assistant_text=assembled.assistant_text,
                                reasoning_text=assembled.reasoning_text,
                                tool_calls=assembled.tool_calls,
                                finish_reason=assembled.finish_reason,
                                usage=assembled.usage,
                                prompt_token_ids=assembled.prompt_token_ids,
                                completion_token_ids=assembled.completion_token_ids,
                                logprobs=assembled.logprobs,
                                request_body=clean_req_body,
                                response_body=assembled.body,
                                error=stream_error,
                                raw_redacted_count=req_redact_stats.total,
                                redacted_kinds=dict(req_redact_stats.by_kind),
                            )
                        )
                        _release_once()

                return StreamingResponse(
                    _stream_passthrough(),
                    status_code=200,
                    headers=resp_headers,
                    media_type=media_type or "text/event-stream",
                )

            # Non-streaming request path (opened as stream so redirects & non-200 error
            # bodies are strictly bounded without unbounded in-memory buffering).
            stream_cm = None
            try:
                try:
                    stream_cm, upstream_resp = await _open_upstream_stream(
                        client,
                        request.method,
                        candidate_urls,
                        content=forward_body_bytes,
                        headers=forward_headers,
                        extensions=req_extensions,
                    )
                except Exception as exc:  # noqa: BLE001
                    err_text = proxy._scrub_error_text(str(exc))
                    logger.warning("Capture proxy upstream request error: %s", err_text)
                    if not is_model_list:
                        proxy._persist_turn(
                            TurnRecord(
                                session_id=session_id,
                                dialect=dialect,
                                endpoint=stored_endpoint,
                                method=request.method,
                                model=parsed_req.model,
                                status_code=502,
                                streamed=False,
                                truncated=req_truncated,
                                latency_ms=(time.monotonic() - t0) * 1000.0,
                                acl_scope=proxy.acl_scope,
                                weight_eligible=proxy.weight_eligible,
                                messages=clean_req_messages,
                                request_body=clean_req_body,
                                error=err_text,
                                raw_redacted_count=req_redact_stats.total,
                                redacted_kinds=dict(req_redact_stats.by_kind),
                            )
                        )
                    return JSONResponse({"error": "upstream_unavailable"}, status_code=502)

                if 300 <= upstream_resp.status_code < 400:
                    proxy._inc_stat("redirects_rejected")
                    if not is_model_list:
                        proxy._persist_turn(
                            TurnRecord(
                                session_id=session_id,
                                dialect=dialect,
                                endpoint=stored_endpoint,
                                method=request.method,
                                model=parsed_req.model,
                                status_code=502,
                                streamed=False,
                                truncated=req_truncated,
                                latency_ms=(time.monotonic() - t0) * 1000.0,
                                acl_scope=proxy.acl_scope,
                                weight_eligible=proxy.weight_eligible,
                                messages=clean_req_messages,
                                request_body=clean_req_body,
                                error=f"upstream_redirect_rejected:{upstream_resp.status_code}",
                                raw_redacted_count=req_redact_stats.total,
                                redacted_kinds=dict(req_redact_stats.by_kind),
                            )
                        )
                    return JSONResponse(
                        {
                            "error": "upstream_redirect_rejected",
                            "upstream_status": upstream_resp.status_code,
                        },
                        status_code=502,
                    )

                resp_headers = {
                    k: v
                    for k, v in upstream_resp.headers.items()
                    if k.lower() not in _STRIP_RESPONSE_HEADERS
                }
                if upstream_resp.status_code != 200:
                    raw_resp_bytes, resp_truncated = await _read_bounded_response(
                        upstream_resp, proxy.max_capture_bytes
                    )
                else:
                    raw_resp_bytes = await upstream_resp.aread()
                    resp_truncated = len(raw_resp_bytes) > proxy.max_capture_bytes

                if is_model_list:
                    return Response(
                        content=raw_resp_bytes,
                        status_code=upstream_resp.status_code,
                        headers=resp_headers,
                        media_type=upstream_resp.headers.get("content-type"),
                    )

                resp_json: dict[str, Any] | None = None
                if upstream_resp.status_code == 200 and raw_resp_bytes:
                    try:
                        decoded_resp = json.loads(raw_resp_bytes.decode("utf-8"))
                        if isinstance(decoded_resp, dict):
                            resp_json = decoded_resp
                    except (UnicodeDecodeError, ValueError):
                        resp_json = None

                if (
                    upstream_resp.status_code == 200
                    and resp_json is not None
                    and proxy.guard_enabled
                    and proxy.guard is not None
                    and path in ("/v1/chat/completions", "/v1/messages")
                ):
                    from actuator.harness.guard_proxy import (
                        inspect_anthropic_response,
                        inspect_openai_response,
                    )

                    if path == "/v1/chat/completions":
                        resp_json, decisions = inspect_openai_response(
                            resp_json, guard=proxy.guard, context=guard_ctx
                        )
                    else:
                        resp_json, decisions = inspect_anthropic_response(
                            resp_json, guard=proxy.guard, context=guard_ctx
                        )
                    blocked_cnt = sum(1 for d in decisions if not d.allowed)
                    if blocked_cnt:
                        proxy._inc_stat("guard_blocks", blocked_cnt)
                    raw_resp_bytes = json.dumps(resp_json, ensure_ascii=False).encode("utf-8")

                if upstream_resp.status_code == 200 and resp_json is not None:
                    parsed_resp = parse_response(
                        dialect,
                        resp_json,
                        model=parsed_req.model,
                        use_raw_content=proxy.use_raw_content,
                    )
                    captured_resp_body = (
                        {"_truncated": True, "bytes": len(raw_resp_bytes)}
                        if resp_truncated
                        else parsed_resp.body
                    )
                    proxy._persist_turn(
                        TurnRecord(
                            session_id=session_id,
                            dialect=dialect,
                            endpoint=stored_endpoint,
                            method=request.method,
                            model=parsed_resp.model or parsed_req.model,
                            status_code=200,
                            streamed=False,
                            truncated=req_truncated or resp_truncated,
                            latency_ms=(time.monotonic() - t0) * 1000.0,
                            acl_scope=proxy.acl_scope,
                            weight_eligible=proxy.weight_eligible,
                            messages=clean_req_messages,
                            assistant_text=parsed_resp.assistant_text,
                            reasoning_text=parsed_resp.reasoning_text,
                            tool_calls=parsed_resp.tool_calls,
                            finish_reason=parsed_resp.finish_reason,
                            usage=parsed_resp.usage,
                            prompt_token_ids=parsed_resp.prompt_token_ids,
                            completion_token_ids=parsed_resp.completion_token_ids,
                            logprobs=parsed_resp.logprobs,
                            request_body=clean_req_body,
                            response_body=captured_resp_body,
                            raw_redacted_count=req_redact_stats.total,
                            redacted_kinds=dict(req_redact_stats.by_kind),
                        )
                    )
                    return JSONResponse(resp_json, status_code=200, headers=resp_headers)

                err_preview = proxy._scrub_error_text(
                    raw_resp_bytes[: proxy.max_capture_bytes].decode("utf-8", errors="replace")
                )
                proxy._persist_turn(
                    TurnRecord(
                        session_id=session_id,
                        dialect=dialect,
                        endpoint=stored_endpoint,
                        method=request.method,
                        model=parsed_req.model,
                        status_code=upstream_resp.status_code,
                        streamed=False,
                        truncated=req_truncated or resp_truncated,
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        acl_scope=proxy.acl_scope,
                        weight_eligible=proxy.weight_eligible,
                        messages=clean_req_messages,
                        request_body=clean_req_body,
                        error=err_preview,
                        raw_redacted_count=req_redact_stats.total,
                        redacted_kinds=dict(req_redact_stats.by_kind),
                    )
                )
                return Response(
                    content=raw_resp_bytes,
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                    media_type=upstream_resp.headers.get("content-type"),
                )
            finally:
                if stream_cm is not None:
                    with contextlib.suppress(BaseException):
                        await stream_cm.__aexit__(None, None, None)
                if owns_client:
                    await client.aclose()
                _release_once()

        starlette_app = Starlette(
            routes=[
                Route("/healthz", handle_healthz, methods=["GET", "HEAD"]),
                Route(
                    "/{path:path}",
                    handle_proxy,
                    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
                ),
            ],
            lifespan=lifespan,
        )

        # Outer ASGI guard inspecting scope["raw_path"] and scope["path"] BEFORE Starlette routing.
        async def raw_path_guarded_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") == "http":
                scope_path = str(scope.get("path") or "")
                scope_raw_path = scope.get("raw_path")
                if not is_allowed_proxy_path(scope_path, scope_raw_path):
                    proxy._inc_stat("requests_total")
                    proxy._inc_stat("routes_denied")
                    body = b'{"error":"route_not_allowed"}'
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 403,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii")),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body, "more_body": False})
                    return
            await starlette_app(scope, receive, send)

        return raw_path_guarded_app

    # -- Server Lifecycle (Background Thread or Foreground CLI) -------------

    def _bind_listen_socket(self) -> socket.socket:
        sock = socket.socket(
            socket.AF_INET6 if ":" in self._bind_host else socket.AF_INET,
            socket.SOCK_STREAM,
        )
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self._bind_host, self._requested_port))
            sock.listen(128)
        except BaseException:
            with contextlib.suppress(OSError):
                sock.close()
            raise
        return sock

    def start(self, ready_timeout_s: float = 10.0) -> str:
        """Bind and start the capture proxy in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self.url

        sock: socket.socket | None = None
        started_thread = False
        try:
            try:
                import uvicorn
            except ImportError as exc:
                raise ActuatorRefusal(
                    "CaptureProxyServer requires the optional 'proxy' extra "
                    "(starlette, uvicorn, httpx). Install with: "
                    'pip install "actuator-train[proxy]"',
                    code="addon_missing",
                    facts={"addon": "proxy"},
                    remedies=({"addon": "proxy"},),
                ) from exc

            app = self.build_app()
            sock = self._bind_listen_socket()
            self._bound_port = int(sock.getsockname()[1])
            self._socket = sock

            if self.guard is not None:
                self.guard.proxy_port = self._bound_port
                self.guard.proxy_pid = os.getpid()
                self.guard.proxy_url = self.url

            config = uvicorn.Config(
                app,
                host=self._bind_host,
                port=self._bound_port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            self._server = server

            def _serve() -> None:
                try:
                    server.run(sockets=[sock])
                finally:
                    with contextlib.suppress(OSError):
                        sock.close()

            thread = threading.Thread(target=_serve, name="actuator-capture-proxy", daemon=True)
            self._thread = thread
            thread.start()
            started_thread = True

            deadline = time.monotonic() + float(ready_timeout_s)
            while time.monotonic() < deadline:
                if server.started:
                    return self.url
                if not thread.is_alive():
                    raise RuntimeError("CaptureProxyServer thread exited before becoming ready")
                time.sleep(0.02)

            raise TimeoutError(
                f"CaptureProxyServer failed to start on {self._bind_host}:{self._bound_port} "
                f"within {ready_timeout_s:.1f}s"
            )
        except BaseException:
            if started_thread:
                self.stop()
            else:
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
                self._socket = None
                self._server = None
                self._bound_port = None
                if self._owns_store:
                    self.store.close()
            raise

    def serve_forever(
        self,
        *,
        on_listening: Callable[[str], None] | None = None,
    ) -> None:
        """Run the capture proxy in the foreground (used by ``actuator proxy start``)."""
        sock: socket.socket | None = None
        try:
            try:
                import uvicorn
            except ImportError as exc:
                raise ActuatorRefusal(
                    "CaptureProxyServer requires the optional 'proxy' extra "
                    "(starlette, uvicorn, httpx). Install with: "
                    'pip install "actuator-train[proxy]"',
                    code="addon_missing",
                    facts={"addon": "proxy"},
                    remedies=({"addon": "proxy"},),
                ) from exc

            app = self.build_app()
            sock = self._bind_listen_socket()
            self._bound_port = int(sock.getsockname()[1])
            self._socket = sock
            if self.guard is not None and self._bound_port > 0:
                self.guard.proxy_port = self._bound_port
                self.guard.proxy_pid = os.getpid()
                self.guard.proxy_url = self.url

            config = uvicorn.Config(
                app,
                host=self._bind_host,
                port=self._bound_port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            self._server = server

            if on_listening is not None:
                on_listening(self.url)

            server.run(sockets=[sock])
        finally:
            self._server = None
            self._socket = None
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()
            if self._owns_store:
                self.store.close()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop the background capture proxy cleanly and flush/close owned store."""
        self.resume_sync()
        server = self._server
        thread = self._thread
        sock = self._socket
        self._server = None
        self._thread = None
        self._socket = None
        if server is not None:
            server.should_exit = True
        if thread is not None and thread.is_alive():
            thread.join(timeout=float(timeout_s))
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        self.store.flush(timeout_s=float(timeout_s))
        if self._owns_store:
            self.store.close(timeout_s=float(timeout_s))

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
