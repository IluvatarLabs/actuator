"""SSRF URL/IP validation and DNS-pinned HTTP/HTTPS connection factories."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
REDIRECT_STATUSES: frozenset[int] = frozenset((301, 302, 303, 307, 308))
_STRICT_LOOPBACK = frozenset(("127.0.0.1", "::1", "localhost"))
_METADATA_IPS = frozenset(("169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254"))
_METADATA_HOSTS = _METADATA_IPS | {
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
}
_RESERVED = tuple(
    ipaddress.ip_network(b)
    for b in (
        "100.64.0.0/10",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "240.0.0.0/4",
        "2001:db8::/32",
    )
)
_THIS_NETWORK = ipaddress.ip_network("0.0.0.0/8")
_PRIVATE = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.IPv4Network((0xC0A80000, 16)),
    ipaddress.ip_network("fc00::/7"),
)
_TRANSLATED = ipaddress.ip_network("64:ff9b::/96")


class SSRFError(ActuatorRefusal, ValueError):
    def __init__(self, message: str, *, code: str = "refused", **details: Any) -> None:
        super().__init__(message, code=code, **details)


def _bare(host: str) -> str:
    return str(host or "").strip().strip("[]").lower().rstrip(".")


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def format_host_header(hostname: str, scheme: str, port: int) -> str:
    name = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    return name if port == _default_port(scheme) else f"{name}:{port}"


def sanitize_url_for_error(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        return "<empty-url>"
    try:
        parts = urllib.parse.urlsplit(url.strip())
        port = parts.port or _default_port(parts.scheme)
    except ValueError:
        return "<invalid-url>"
    if not parts.scheme or not parts.hostname:
        return "<invalid-url>"
    return f"{parts.scheme}://{format_host_header(parts.hostname, parts.scheme, port)}{parts.path or '/'}"


def unwrap_ip(address: str | IPAddress) -> IPAddress | None:
    try:
        text = address.strip().strip("[]").split("%", 1)[0] if isinstance(address, str) else address
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and ip in _TRANSLATED:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        return inner or ip
    return ip


def classify_ip(address: str | IPAddress) -> str:
    ip = unwrap_ip(address)
    if ip is None:
        return "invalid"
    kinds = (
        ("metadata", str(ip) in _METADATA_IPS),
        ("loopback", ip.is_loopback),
        ("link_local", ip.is_link_local),
        ("unspecified", ip.is_unspecified or ip in _THIS_NETWORK),
        ("multicast", ip.is_multicast),
        ("reserved", ip.is_reserved or any(ip in block for block in _RESERVED)),
        ("private", any(ip in block for block in _PRIVATE)),
        ("non_public", ip.is_private or not ip.is_global),
    )
    return next((kind for kind, fits in kinds if fits), "public")


def is_ip_allowed(
    address: str | IPAddress, *, allow_loopback: bool = False, allow_private: bool = False
) -> bool:
    return {"public": True, "loopback": allow_loopback, "private": allow_private}.get(
        classify_ip(address), False
    )


def is_loopback_host(host: str, *, strict: bool = False) -> bool:
    bare = _bare(host)
    return bare in _STRICT_LOOPBACK or (not strict and classify_ip(bare) == "loopback")


def is_blocked_metadata_host(host: str) -> bool:
    bare = _bare(host)
    return bare in _METADATA_HOSTS or bare.endswith(".metadata.google.internal")


def check_ip_allowed(address: str | IPAddress, *, label: str = "", **allowed: bool) -> str:
    if not is_ip_allowed(address, **allowed):
        kind = classify_ip(address)
        raise SSRFError(
            f"{f'{label}: ' if label else ''}refused target IP address ({kind}).",
            facts={"target": label, "classification": kind},
        )
    return str(unwrap_ip(address))


@dataclass(frozen=True)
class PinnedTarget:
    scheme: str
    hostname: str
    port: int
    pinned_ips: tuple[str, ...]
    path_and_query: str
    is_loopback: bool
    safe_url: str

    @property
    def origin(self) -> tuple[str, str, int]:
        return (self.scheme, self.hostname.lower(), self.port)

    @property
    def host_header(self) -> str:
        return format_host_header(self.hostname, self.scheme, self.port)


def _resolve(host: str, port: int, *, label: str, **allowed: bool) -> tuple[str, ...]:
    if unwrap_ip(host) is not None:
        return (check_ip_allowed(host, label=label, **allowed),)
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SSRFError(
            f"{label}: could not resolve hostname {host!r}: {exc}", facts={"host": host}
        ) from None
    if not found:
        raise SSRFError(
            f"{label}: hostname {host!r} resolved to no usable IPs.", facts={"host": host}
        )
    return tuple(
        dict.fromkeys(check_ip_allowed(str(e[4][0]), label=label, **allowed) for e in found)
    )


def validate_url_target(
    url: str,
    *,
    allow_loopback: bool = False,
    allow_private: bool = False,
    allowed_schemes: Sequence[str] = ("http", "https"),
    resolve_dns: bool = True,
    allow_credentials: bool = False,
    allow_query: bool = True,
    allow_fragment: bool = True,
    loopback_only: bool = False,
) -> PinnedTarget:
    """Validate URL scheme/host/port/IPs and return a DNS-pinned :class:`PinnedTarget`."""
    if not isinstance(url, str) or not url.strip():
        raise SSRFError("URL must be a non-empty string.")
    stripped = url.strip()
    if any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace() for c in stripped):
        raise SSRFError("URL contains forbidden whitespace or control characters.")
    try:
        parts = urllib.parse.urlsplit(stripped)
        port = parts.port
    except ValueError:
        raise SSRFError("URL or port is malformed.") from None
    if "@" in parts.netloc and not allow_credentials:
        raise SSRFError("URL must not contain embedded credentials (user:pass@host).")
    if parts.scheme not in allowed_schemes:
        raise SSRFError(
            f"Unsupported URL scheme {parts.scheme or '<missing>'!r}; allowed: {', '.join(allowed_schemes)}."
        )
    if not _bare(parts.hostname or "") or port == 0:
        raise SSRFError("URL is missing a valid hostname or port.")
    if (parts.query and not allow_query) or (parts.fragment and not allow_fragment):
        raise SSRFError("URL must not contain a query string or fragment.")
    hostname = str(parts.hostname)
    host = _bare(hostname)
    facts = {"host": host}
    safe = sanitize_url_for_error(url)
    here = allow_loopback or loopback_only
    if is_blocked_metadata_host(host):
        raise SSRFError(f"{safe}: refused blocked cloud metadata host.", facts=facts)
    if loopback_only and host not in _STRICT_LOOPBACK:
        raise SSRFError(
            f"{safe}: refused a host that is not this computer (loopback only: 127.0.0.1, ::1, localhost).",
            facts=facts,
        )
    if host == "localhost" and not here:
        raise SSRFError(f"{safe}: refused loopback host 'localhost'.", facts=facts)
    eff_port = port or _default_port(parts.scheme)
    ips: tuple[str, ...] = ()
    if resolve_dns or unwrap_ip(host) is not None:
        ips = _resolve(
            host,
            eff_port,
            label=safe,
            allow_loopback=here,
            allow_private=allow_private and not loopback_only,
        )
    local = all(classify_ip(ip) == "loopback" for ip in ips) if ips else is_loopback_host(host)
    if loopback_only and not local:
        raise SSRFError(
            f"{safe}: {host} resolves to non-loopback address.", facts={**facts, "ips": list(ips)}
        )
    path = f"{parts.path or '/'}{f'?{parts.query}' if parts.query else ''}"
    return PinnedTarget(parts.scheme, hostname, eff_port, ips, path, local, safe)


def validate_redirect_target(
    current_url: str, location: str, *, same_origin_only: bool = False, **allowed: Any
) -> PinnedTarget:
    if not isinstance(location, str) or not location.strip():
        raise SSRFError("Redirect Location header is empty.")
    target = validate_url_target(urllib.parse.urljoin(current_url, location.strip()), **allowed)
    if same_origin_only:
        now = urllib.parse.urlsplit(current_url)
        if target.origin != (
            now.scheme,
            (now.hostname or "").lower(),
            now.port or _default_port(now.scheme),
        ):
            raise SSRFError(f"{target.safe_url}: refused cross-origin redirect.")
    return target


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, target: PinnedTarget, ip: str, timeout: float) -> None:
        super().__init__(
            target.hostname, target.port, timeout=timeout, context=ssl.create_default_context()
        )
        self._ip = ip

    def connect(self) -> None:
        raw = socket.create_connection((self._ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


def connect_pinned(target: PinnedTarget, *, timeout: float) -> http.client.HTTPConnection:
    failed: OSError | None = None
    for ip in target.pinned_ips:
        conn = (
            _PinnedHTTPSConnection(target, ip, timeout)
            if target.scheme == "https"
            else http.client.HTTPConnection(ip, target.port, timeout=timeout)
        )
        try:
            conn.connect()
            return conn
        except OSError as exc:
            conn.close()
            failed = exc
    raise failed or SSRFError(f"{target.safe_url}: target has no pinned IP address.")
