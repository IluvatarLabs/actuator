"""Pure-stdlib SSRF protection, IP/CIDR classification, and DNS-pinned HTTP(S) helpers."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "ALWAYS_FORBIDDEN_NETWORKS",
    "BLOCKED_METADATA_HOSTS",
    "BLOCKED_METADATA_IPS",
    "LOOPBACK_NETWORKS",
    "PRIVATE_LAN_NETWORKS",
    "REDIRECT_STATUSES",
    "PinnedHTTPConnection",
    "PinnedHTTPSConnection",
    "PinnedTarget",
    "SSRFError",
    "check_ip_allowed",
    "classify_ip",
    "format_host_header",
    "is_blocked_metadata_host",
    "is_ip_allowed",
    "is_loopback_host",
    "open_pinned_connection",
    "resolve_and_pin_host",
    "sanitize_url_for_error",
    "unwrap_ip",
    "validate_redirect_target",
    "validate_url_target",
]

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
_STRICT_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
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
BLOCKED_METADATA_IPS: frozenset[IPAddress] = frozenset(
    ipaddress.ip_address(a)
    for a in ("169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254")
)
ALWAYS_FORBIDDEN_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = tuple(
    ipaddress.ip_network(c)
    for c in (
        "0.0.0.0/8",
        "100.64.0.0/10",
        "169.254.0.0/16",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "::/128",
        "fe80::/10",
        "ff00::/8",
        "fd00:ec2::254/128",
        "2001:db8::/32",
    )
)
PRIVATE_LAN_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.IPv4Network((0xC0A80000, 16)),
    ipaddress.ip_network("fc00::/7"),
)
LOOPBACK_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
)
_WELL_KNOWN_TRANSLATION_NET = ipaddress.ip_network("64:ff9b::/96")


class SSRFError(ActuatorRefusal, ValueError):
    """Refusal raised when a host, IP, URL, or redirect violates SSRF policy."""

    def __init__(
        self, message: str, *, code: str = "refused", facts: Mapping[str, Any] | None = None
    ) -> None:
        ActuatorRefusal.__init__(self, message, code=code, facts=facts)


def format_host_header(hostname: str, scheme: str, port: int) -> str:
    """Format an HTTP ``Host`` header, bracketing IPv6 and omitting default ports."""
    host_part = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    return host_part if port == (443 if scheme == "https" else 80) else f"{host_part}:{port}"


def sanitize_url_for_error(url: str) -> str:
    """Return ``scheme://host[:port]/path`` without credentials, queries, or fragments."""
    if not isinstance(url, str):
        return "<empty-url>"
    cleaned = url.strip()
    if not cleaned:
        return "<empty-url>"
    try:
        parsed = urllib.parse.urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        return "<invalid-url>"
    scheme = (parsed.scheme or "").lower()
    host = parsed.hostname
    if not scheme or not host:
        return "<invalid-url>"
    return (
        f"{scheme}://"
        f"{format_host_header(host, scheme, port or (443 if scheme == 'https' else 80))}"
        f"{parsed.path or '/'}"
    )


def unwrap_ip(address: str | IPAddress) -> IPAddress | None:
    """Parse an IP string/object and unwrap IPv4-mapped, 6to4, Teredo, and translation IPv6 forms."""
    if isinstance(address, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        ip: IPAddress = address
    else:
        if isinstance(address, str) and (cleaned := address.strip().strip("[]").split("%", 1)[0]):
            try:
                ip = ipaddress.ip_address(cleaned)
            except ValueError:
                return None
        else:
            return None
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if (inner) is not None:
            return inner
        if ip in _WELL_KNOWN_TRANSLATION_NET:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def classify_ip(address: str | IPAddress) -> str:
    """Classify an IP into metadata/loopback/link_local/unspecified/multicast/reserved/private/public."""
    ip = unwrap_ip(address)
    if ip is None:
        return "invalid"
    if ip in BLOCKED_METADATA_IPS:
        return "metadata"
    if ip.is_loopback or any(ip in net for net in LOOPBACK_NETWORKS):
        return "loopback"
    if ip.is_link_local:
        return "link_local"
    if ip.is_unspecified or ip in ALWAYS_FORBIDDEN_NETWORKS[0]:
        return "unspecified"
    if ip.is_multicast:
        return "multicast"
    if ip.is_reserved or any(ip in net for net in ALWAYS_FORBIDDEN_NETWORKS):
        return "reserved"
    return (
        "private"
        if any(ip in net for net in PRIVATE_LAN_NETWORKS)
        else ("non_public" if (ip.is_private or not ip.is_global) else "public")
    )


def is_ip_allowed(
    address: str | IPAddress, *, allow_loopback: bool = False, allow_private: bool = False
) -> bool:
    """Return True iff ``address`` is allowed under the loopback and private-LAN policy."""
    kind = classify_ip(address)
    return (
        kind == "public"
        or (kind == "loopback" and allow_loopback)
        or (kind == "private" and allow_private)
    )


def is_loopback_host(host: str, *, strict: bool = False) -> bool:
    """Return True for loopback hostnames/IPs (never ``0.0.0.0`` or ``::``)."""
    cleaned = str(host or "").strip().lower()
    bare = (cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned).rstrip(
        "."
    )
    return (
        (bare in _STRICT_LOOPBACK_HOSTS)
        if strict
        else (bare == "localhost" or classify_ip(bare) == "loopback")
    )


def is_blocked_metadata_host(host: str) -> bool:
    """Return True if ``host`` names a cloud instance metadata endpoint."""
    bare = str(host or "").strip().strip("[]").lower().rstrip(".")
    return bool(bare) and (
        bare in BLOCKED_METADATA_HOSTS or bare.endswith(".metadata.google.internal")
    )


def check_ip_allowed(
    address: str | IPAddress,
    *,
    label: str = "",
    allow_loopback: bool = False,
    allow_private: bool = False,
) -> str:
    """Validate ``address`` against SSRF policy and return the normalized connect IP string."""
    prefix = f"{label}: " if label else ""
    ip = unwrap_ip(address)
    kind = classify_ip(ip) if ip is not None else "invalid"
    if ip is None or not is_ip_allowed(
        ip, allow_loopback=allow_loopback, allow_private=allow_private
    ):
        raise SSRFError(
            f"{prefix}refused target IP address ({kind}).",
            facts={"target": label, "classification": kind},
        )
    return str(ip)


@dataclass(frozen=True)
class PinnedTarget:
    """Validated, DNS-pinned outbound network target."""

    scheme: str
    hostname: str
    port: int
    pinned_ip: str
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


def resolve_and_pin_host(
    host: str,
    port: int,
    *,
    allow_loopback: bool = False,
    allow_private: bool = False,
    label: str = "",
) -> tuple[str, ...]:
    """Resolve ``host`` once via DNS, validate every returned IP, and return pinned IP(s)."""
    bare = str(host or "").strip().strip("[]").lower().rstrip(".")
    prefix = f"{label}: " if label else ""
    if not bare:
        raise SSRFError(f"{prefix}missing hostname.", facts={"host": host})
    if is_blocked_metadata_host(bare):
        raise SSRFError(f"{prefix}refused blocked cloud metadata host.", facts={"host": bare})
    if bare == "localhost" and not allow_loopback:
        raise SSRFError(f"{prefix}refused loopback host 'localhost'.", facts={"host": bare})
    if unwrap_ip(bare) is not None:
        return (
            check_ip_allowed(
                bare, label=label, allow_loopback=allow_loopback, allow_private=allow_private
            ),
        )
    try:
        infos = socket.getaddrinfo(bare, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SSRFError(
            f"{prefix}could not resolve hostname {bare!r}: {exc}", facts={"host": bare}
        ) from None
    pinned = list(
        dict.fromkeys(
            check_ip_allowed(
                info[4][0], label=label, allow_loopback=allow_loopback, allow_private=allow_private
            )
            for info in infos
            if info[4] and isinstance(info[4][0], str)
        )
    )
    if not pinned:
        raise SSRFError(
            f"{prefix}hostname {bare!r} resolved to no usable IPs.", facts={"host": bare}
        )
    return tuple(pinned)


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
) -> PinnedTarget:
    """Validate URL syntax, scheme, credentials, and SSRF policy; optionally pin DNS IPs."""
    if not isinstance(url, str) or not (cleaned := url.strip()):
        raise SSRFError("URL must be a non-empty string.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in cleaned):
        raise SSRFError("URL contains forbidden whitespace or control characters.")
    try:
        parsed = urllib.parse.urlsplit(cleaned)
        explicit_port = parsed.port
    except ValueError:
        raise SSRFError("URL or port is malformed.") from None
    if not allow_credentials and (
        parsed.username is not None or parsed.password is not None or "@" in parsed.netloc
    ):
        raise SSRFError("URL must not contain embedded credentials (user:pass@host).")
    scheme = (parsed.scheme or "").lower()
    allowed = tuple(s.lower() for s in allowed_schemes)
    if scheme not in allowed:
        raise SSRFError(
            f"Unsupported URL scheme {scheme or '<missing>'!r}; allowed: {', '.join(allowed)}."
        )
    if (not allow_query and parsed.query) or (not allow_fragment and parsed.fragment):
        raise SSRFError("URL must not contain a query string or fragment.")
    hostname = (parsed.hostname or "").strip()
    if not hostname or (explicit_port is not None and not (1 <= explicit_port <= 65535)):
        raise SSRFError("URL is missing a valid hostname or port.")
    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    pq = (
        f"{path if path.startswith('/') else '/' + path}"
        f"{'?' + parsed.query if parsed.query else ''}"
    )
    safe_url = sanitize_url_for_error(cleaned)
    bare = hostname.lower().rstrip(".")
    if is_blocked_metadata_host(bare):
        raise SSRFError(f"{safe_url}: refused blocked cloud metadata host.", facts={"host": bare})
    if resolve_dns or unwrap_ip(bare) is not None:
        ips = resolve_and_pin_host(
            hostname,
            port,
            allow_loopback=allow_loopback,
            allow_private=allow_private,
            label=safe_url,
        )
        return PinnedTarget(
            scheme,
            hostname,
            port,
            ips[0],
            ips,
            pq,
            all(classify_ip(i) == "loopback" for i in ips),
            safe_url,
        )
    if bare == "localhost" and not allow_loopback:
        raise SSRFError(f"{safe_url}: refused loopback host 'localhost'.", facts={"host": bare})
    return PinnedTarget(scheme, hostname, port, "", (), pq, is_loopback_host(bare), safe_url)


def validate_redirect_target(
    current_url: str,
    location: str,
    *,
    allow_loopback: bool = False,
    allow_private: bool = False,
    allowed_schemes: Sequence[str] = ("http", "https"),
    same_origin_only: bool = False,
) -> PinnedTarget:
    """Resolve a redirect ``Location`` against ``current_url`` and re-validate + pin DNS."""
    if not isinstance(location, str) or not location.strip():
        raise SSRFError("Redirect Location header is empty.")
    target = validate_url_target(
        urllib.parse.urljoin(current_url, location.strip()),
        allow_loopback=allow_loopback,
        allow_private=allow_private,
        allowed_schemes=allowed_schemes,
        resolve_dns=True,
    )
    if same_origin_only:
        cur = urllib.parse.urlsplit(current_url)
        cur_scheme = (cur.scheme or "").lower()
        if target.origin != (
            cur_scheme,
            (cur.hostname or "").lower(),
            cur.port or (443 if cur_scheme == "https" else 80),
        ):
            raise SSRFError(f"{target.safe_url}: refused cross-origin redirect.")
    return target


class PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection pinned directly to a validated IP (defeats DNS rebinding)."""

    def __init__(self, pinned_ip: str, port: int, *, timeout: float = 30.0) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned directly to a validated IP with TLS SNI verification."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        *,
        server_hostname: str,
        timeout: float = 30.0,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(
            host=pinned_ip,
            port=port,
            timeout=timeout,
            context=context or ssl.create_default_context(),
        )
        self._pinned_ip = pinned_ip
        self._server_hostname = server_hostname

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self._server_hostname)
        except Exception:
            raw_sock.close()
            raise


def open_pinned_connection(
    target: PinnedTarget,
    *,
    timeout: float = 30.0,
    ssl_context: ssl.SSLContext | None = None,
    ip_index: int = 0,
) -> http.client.HTTPConnection:
    """Create a DNS-pinned HTTP or HTTPS connection for a validated :class:`PinnedTarget`."""
    candidates = target.pinned_ips or ((target.pinned_ip,) if target.pinned_ip else ())
    if not candidates:
        raise SSRFError(f"{target.safe_url}: target has no pinned IP address.")
    ip = candidates[ip_index]
    return (
        PinnedHTTPSConnection(
            ip, target.port, server_hostname=target.hostname, timeout=timeout, context=ssl_context
        )
        if target.scheme == "https"
        else PinnedHTTPConnection(ip, target.port, timeout=timeout)
    )
