"""SSRF-pinned HTTP client and streaming reader for local and remote services."""

from __future__ import annotations

import contextlib
import http.client
import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NoReturn

from actuator.errors import ActuatorRefusal
from actuator.net.redact import mask_pii_and_secrets
from actuator.net.ssrf import (
    REDIRECT_STATUSES,
    PinnedTarget,
    SSRFError,
    connect_pinned,
    is_loopback_host,
    validate_redirect_target,
    validate_url_target,
)

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RESPONSE_BYTES = 100 * 1024 * 1024
_RETRYABLE = frozenset((429, 502, 503, 504))
_CRED_HEADERS = frozenset(
    ("authorization", "x-api-key", "x-sitrep-token", "cookie", "proxy-authorization")
)
Refusal = type[ActuatorRefusal]


class PostSendHTTPError(RuntimeError):
    """Raised when a transport error occurs after the request may have reached the server."""

    request_sent = True


@contextlib.contextmanager
def _after_send(failed: str) -> Iterator[None]:
    try:
        yield
    except (OSError, http.client.HTTPException) as exc:
        raise PostSendHTTPError(f"{failed}: {exc}") from exc


@contextlib.contextmanager
def _refusing_as(error_cls: Refusal) -> Iterator[None]:
    try:
        yield
    except SSRFError as exc:
        if isinstance(exc, error_cls):
            raise
        raise error_cls(str(exc), code=exc.code, facts=exc.facts) from None


def _headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    return {str(k): str(v) for k, v in (headers or {}).items() if v is not None}


def _on_this_computer(target: PinnedTarget) -> bool:
    return all(is_loopback_host(ip) for ip in target.pinned_ips)


def resolve_pinned_url(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_private_lan: bool = False,
    has_credentials: bool = False,
    allow_insecure_http: bool = False,
    loopback_only: bool = False,
) -> PinnedTarget:
    """Validate URL once and pin its resolved IPs against DNS rebinding."""
    target = validate_url_target(
        url,
        allow_loopback=allow_loopback,
        allow_private=allow_private_lan,
        loopback_only=loopback_only,
    )
    if (
        has_credentials
        and target.scheme != "https"
        and not _on_this_computer(target)
        and not allow_insecure_http
    ):
        raise ActuatorRefusal(
            f"{target.safe_url}: refused sending credentials over plaintext http:// to a "
            "non-loopback host; use https:// or pass allow_insecure_http=True for a trusted LAN server.",
            code="refused",
        )
    return target


@dataclass(frozen=True)
class PinnedResponse:
    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    safe_url: str
    final_url: str = ""

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError as exc:
            raise ActuatorRefusal(f"{self.safe_url}: invalid JSON response: {exc}") from None


def raise_http_refusal(resp: PinnedResponse, *, error_cls: Refusal = ActuatorRefusal) -> NoReturn:
    said = mask_pii_and_secrets(resp.text()[:240].strip())[0]
    raise error_cls(
        f"{resp.safe_url}: HTTP {resp.status} {resp.reason}{f' ({said})' if said else ''}".strip()
    )


@dataclass(frozen=True)
class SSEEvent:
    event: str
    data: str
    at: float


class PinnedStream:
    """Bounded streaming HTTP response on a pinned connection."""

    def __init__(
        self,
        target: PinnedTarget,
        method: str,
        *,
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        allow_redirects: bool = False,
        error_cls: Refusal = ActuatorRefusal,
    ) -> None:
        sent = {"Connection": "close", **_headers(headers), "Host": target.host_header}
        if body is not None:
            sent["Content-Length"] = str(len(body))
        self.safe_url = target.safe_url
        self.started = time.perf_counter()
        self._error_cls = error_cls
        self._max_bytes = max_bytes
        self._left = max_bytes
        self._conn = connect_pinned(target, timeout=timeout)
        try:
            with _after_send(f"Request to {self.safe_url} failed after send"):
                self._conn.request(method.upper(), target.path_and_query, body=body, headers=sent)
                self._resp = self._conn.getresponse()
        except PostSendHTTPError:
            self.close()
            raise
        self.status = self._resp.status
        self.reason = self._resp.reason or ""
        self.headers = {k.lower(): v for k, v in self._resp.getheaders()}
        if self.status in REDIRECT_STATUSES and not allow_redirects:
            self.close()
            raise error_cls(
                f"Refusing HTTP {self.status} redirect from {self.safe_url!r}.",
                code="refused",
                facts={
                    "url": self.safe_url,
                    "status_code": self.status,
                    "location": self.headers.get("location", ""),
                },
            )

    def __enter__(self) -> PinnedStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _take(self, read: Callable[[int], bytes], most: int) -> bytes:
        with _after_send(f"Reading {self.safe_url} failed"):
            got = read(min(most, self._left + 1))
        self._left -= len(got)
        if self._left < 0:
            raise self._error_cls(
                f"{self.safe_url}: response exceeded the {self._max_bytes}-byte size limit.",
                code="refused",
            )
        return got

    def read(self) -> bytes:
        return b"".join(iter(lambda: self._take(self._resp.read, 65536), b""))

    def lines(self) -> Iterator[tuple[float, bytes]]:
        while True:
            raw = self._take(self._resp.readline, self._left + 1)
            if not raw:
                break
            yield time.perf_counter(), raw.rstrip(b"\r\n")

    def events(self) -> Iterator[SSEEvent]:
        name = ""
        data: list[str] = []
        began = 0.0
        for at, raw in self.lines():
            key, _, value = raw.decode("utf-8", errors="replace").partition(":")
            value = value.removeprefix(" ")
            if not raw and data:
                yield SSEEvent(name, "\n".join(data), began)
                name = ""
                data = []
            elif key == "event":
                name = value
            elif key == "data":
                began = began if data else at
                data.append(value)
        if data:
            yield SSEEvent(name, "\n".join(data), began)


def send_pinned_once(target: PinnedTarget, method: str, **request: Any) -> PinnedResponse:
    with PinnedStream(target, method, **request) as reply:
        body = b"" if reply.status in REDIRECT_STATUSES else reply.read()
        return PinnedResponse(reply.status, reply.reason, reply.headers, body, reply.safe_url)


def pinned_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    allow_loopback: bool = False,
    allow_private: bool = False,
    max_redirects: int = 0,
    error_cls: Refusal = ActuatorRefusal,
) -> PinnedResponse:
    """Single pinned request following at most ``max_redirects`` validated hops."""
    allowed = {"allow_loopback": allow_loopback, "allow_private": allow_private}
    limits = {"timeout": timeout, "max_bytes": max_bytes, "allow_redirects": max_redirects > 0}
    at = url.strip()
    with _refusing_as(error_cls):
        target = validate_url_target(at, **allowed)
    sent = _headers(headers)
    for hop in range(max_redirects + 1):
        resp = send_pinned_once(target, method, headers=sent, error_cls=error_cls, **limits)
        if resp.status not in REDIRECT_STATUSES:
            return replace(resp, final_url=at)
        location = resp.headers.get("location", "").strip()
        if not location:
            raise error_cls(
                f"{target.safe_url}: HTTP {resp.status} redirect without Location header",
                code="refused",
            )
        if hop == max_redirects:
            break
        left = target.origin
        with _refusing_as(error_cls):
            target = validate_redirect_target(at, location, **allowed)
        at = urllib.parse.urljoin(at, location)
        if target.origin != left:
            sent = {k: v for k, v in sent.items() if k.lower() not in _CRED_HEADERS}
    raise error_cls(f"{url}: exceeded maximum redirect hops ({max_redirects})", code="refused")


class PinnedHTTPClient:
    """Origin-pinned HTTP client with size limits, credential safety, and safe retries."""

    loopback_only: bool = False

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
        has_credentials: bool = False,
        max_retries: int = 2,
    ) -> None:
        self._sent = _headers(headers)
        self._credentials = has_credentials
        self._limits = {"timeout": float(timeout), "max_bytes": max_bytes}
        self._retries = max(0, max_retries)
        self._allowed: dict[str, Any] = {
            "allow_loopback": allow_loopback,
            "allow_private_lan": allow_private_lan,
            "allow_insecure_http": allow_insecure_http,
            "loopback_only": self.loopback_only,
        }
        self._base_url = base_url.strip().rstrip("/")
        if "?" in self._base_url or "#" in self._base_url:
            raise ActuatorRefusal(
                "Connector base_url must not contain query strings or fragments.", code="refused"
            )
        self._base = self._resolve(self._base_url, self._sent)

    def _resolve(self, url: str, headers: Mapping[str, str]) -> PinnedTarget:
        carried = self._credentials or any(
            k.lower() in _CRED_HEADERS and v.strip() for k, v in headers.items()
        )
        return resolve_pinned_url(url, has_credentials=carried, **self._allowed)

    @property
    def origin(self) -> tuple[str, str, int]:
        return self._base.origin

    @property
    def safe_base_url(self) -> str:
        return self._base.safe_url

    def _prepare(
        self,
        path_or_url: str,
        *,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        json_body: Any = None,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[PinnedTarget, dict[str, Any]]:
        url = path_or_url.strip()
        if not url.lower().startswith(("http://", "https://")):
            url = f"{self._base_url}/{url.lstrip('/')}"
        given = params.items() if isinstance(params, Mapping) else params or ()
        asked = [(k, v) for k, v in given if v is not None]
        if asked:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(asked, doseq=True)
        sent = {
            "User-Agent": "ActuatorHTTPClient/1.0",
            "Accept": "application/json, application/x-ndjson, */*",
            **self._sent,
            **_headers(headers),
        }
        target = self._resolve(url, sent)
        if target.origin != self.origin:
            raise ActuatorRefusal(
                f"{target.safe_url}: refused cross-origin request outside pinned connector "
                f"origin {self.safe_base_url}.",
                code="refused",
            )
        if body is None and json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        if body is not None:
            sent = {"Content-Type": "application/json", **sent}
        return target, {"headers": sent, "body": body, **self._limits}

    def stream(self, method: str, path_or_url: str, **request: Any) -> PinnedStream:
        target, sent = self._prepare(path_or_url, **request)
        return PinnedStream(target, method, **sent)

    def request(
        self, method: str, path_or_url: str, *, raise_for_status: bool = True, **request: Any
    ) -> PinnedResponse:
        target, sent = self._prepare(path_or_url, **request)
        once = _on_this_computer(target) and method.upper() not in ("GET", "HEAD")
        left = 0 if once else self._retries
        wait = 0.25
        while True:
            pause = wait
            try:
                resp = send_pinned_once(target, method, **sent)
            except (PostSendHTTPError, OSError, http.client.HTTPException) as exc:
                if not left:
                    raise ActuatorRefusal(f"{target.safe_url}: network error: {exc}") from None
            else:
                if resp.status not in _RETRYABLE or not left:
                    break
                with contextlib.suppress(ValueError, KeyError):
                    pause = min(5.0, max(0.05, float(resp.headers["retry-after"])))
            left -= 1
            time.sleep(pause)
            wait *= 2
        if raise_for_status and not 200 <= resp.status < 300:
            raise_http_refusal(resp)
        return resp

    def get(self, path_or_url: str, **request: Any) -> PinnedResponse:
        return self.request("GET", path_or_url, **request)

    def post(self, path_or_url: str, **request: Any) -> PinnedResponse:
        return self.request("POST", path_or_url, **request)


class LoopbackHTTPClient(PinnedHTTPClient):
    """Pinned HTTP client restricted strictly to loopback addresses."""

    loopback_only = True


def head_content_length(url: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> int | None:
    """Return the integer ``Content-Length`` from an HTTP HEAD request, or ``None``."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "actuator"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as answer:
            length = answer.headers.get("Content-Length")
    except (OSError, ValueError, EOFError, http.client.HTTPException):
        return None
    return int(length) if length is not None and str(length).isdigit() else None
