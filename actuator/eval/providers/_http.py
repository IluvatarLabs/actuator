"""DNS-pinned, SSRF-hardened stdlib JSON HTTP client for Actuator providers & judges."""

from __future__ import annotations

import http.client
import json
import logging
import random
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.ssrf import (
    REDIRECT_STATUSES,
    PinnedTarget,
    SSRFError,
    is_loopback_host,
    open_pinned_connection,
    validate_url_target,
)

logger = logging.getLogger(__name__)
__all__ = [
    "ProviderAmbiguousError",
    "ProviderHTTPError",
    "_NoRedirectHandler",
    "_RETRYABLE_HTTP_CODES",
    "discover_openai_model",
    "http_get_json",
    "http_post_json",
    "validate_provider_url",
]
_RETRYABLE_HTTP_CODES = frozenset({429, 502, 503})
_AMBIGUOUS_HTTP_CODES = frozenset({408, 500, 504})


def _valid_nonneg_int(val: Any) -> int | None:
    return val if (isinstance(val, int) and not isinstance(val, bool) and val >= 0) else None


def extract_reported_usage_bounds(
    raw_usage: Any, *, in_key: str = "prompt_tokens", out_key: str = "completion_tokens"
) -> tuple[int, int]:
    if not isinstance(raw_usage, Mapping):
        return 0, 0
    in_vals = [
        v
        for k in dict.fromkeys((in_key, "prompt_tokens", "input_tokens"))
        if (v := _valid_nonneg_int(raw_usage.get(k))) is not None
    ]
    out_vals = [
        v
        for k in dict.fromkeys((out_key, "completion_tokens", "output_tokens"))
        if (v := _valid_nonneg_int(raw_usage.get(k))) is not None
    ]
    in_b = max(in_vals) if in_vals else 0
    out_b = max(out_vals) if out_vals else 0
    tot = _valid_nonneg_int(raw_usage.get("total_tokens"))
    if tot is not None and in_b + out_b < tot:
        in_b, out_b = (
            (tot - out_b, out_b)
            if (not in_vals and len(set(out_vals)) == 1)
            else (in_b, max(out_b, tot - in_b))
        )
    return in_b, out_b


class ProviderHTTPError(RuntimeError):
    """HTTP error from a provider endpoint carrying its numeric status code."""

    def __init__(self, status: int, message: str, *, ambiguous: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.ambiguous = ambiguous


class ProviderAmbiguousError(RuntimeError):
    """Post-send transport/parse failure where a paid request may have been billed."""

    request_sent = True


class _PostSpendScope:
    """Per-attempt SpendLedger coordinator for paid HTTP POST requests."""

    def __init__(
        self,
        ledger: Any,
        model: str,
        *,
        est_in: int,
        est_out: int,
        is_local: bool,
        base_url: str | None,
        input_per_1m_usd: float | None = None,
        output_per_1m_usd: float | None = None,
    ) -> None:
        self.ledger = ledger
        self.model = model
        self.est_in = est_in
        self.est_out = est_out
        self.is_local = is_local
        self.base_url = base_url
        self.reservation = None
        self.response_received = False
        self.input_per_1m_usd = input_per_1m_usd
        self.output_per_1m_usd = output_per_1m_usd
        self.reported_in = self.reported_out = 0

    def reserve(self) -> None:
        self.response_received = False
        self.reported_in = self.reported_out = 0
        if self.ledger is not None:
            kw = (
                {
                    "input_per_1m_usd": self.input_per_1m_usd,
                    "output_per_1m_usd": self.output_per_1m_usd,
                }
                if (self.input_per_1m_usd is not None or self.output_per_1m_usd is not None)
                else {}
            )
            self.reservation = self.ledger.reserve(
                self.model,
                max_input_tokens=self.est_in,
                max_output_tokens=self.est_out,
                is_local=self.is_local,
                base_url=self.base_url,
                **kw,
            )

    def mark_received(self) -> None:
        self.response_received = True

    def record_reported_usage(self, in_tok: int, out_tok: int) -> None:
        self.reported_in = max(self.reported_in, max(0, int(in_tok or 0)))
        self.reported_out = max(self.reported_out, max(0, int(out_tok or 0)))

    def release(self) -> None:
        if self.ledger is not None and self.reservation is not None:
            res = self.reservation
            self.reservation = None
            self.ledger.release(res)

    def retain(
        self, *, reported_in: int = 0, reported_out: int = 0, raise_on_budget: bool = False
    ) -> None:
        if self.ledger is not None and self.reservation is not None:
            res = self.reservation
            self.reservation = None
            from actuator.audit.spend import SpendLimitExceededError

            in_tok = max(self.est_in, self.reported_in, max(0, int(reported_in or 0)))
            out_tok = max(self.est_out, self.reported_out, max(0, int(reported_out or 0)))
            try:
                self.ledger.settle(
                    res, actual_input_tokens=in_tok, actual_output_tokens=out_tok, failed=True
                )
            except SpendLimitExceededError as exc:
                if raise_on_budget:
                    raise
                logger.warning(
                    "Ambiguous paid POST exceeded spend cap during conservative settlement: %s", exc
                )

    def fail(self, exc: BaseException) -> None:
        if (
            self.response_received
            or isinstance(exc, ProviderAmbiguousError)
            or getattr(exc, "ambiguous", False)
            or getattr(exc, "request_sent", False)
        ):
            self.retain(
                raise_on_budget=(
                    self.reported_in > self.est_in
                    or self.reported_out > self.est_out
                    or isinstance(exc, ProviderAmbiguousError)
                )
            )
        else:
            self.release()

    def settle(self, in_tok: int, out_tok: int, fallback_text_len: int = 0) -> None:
        if self.ledger is not None and self.reservation is not None:
            res = self.reservation
            self.reservation = None
            priced = (
                not self.is_local
                or self.input_per_1m_usd is not None
                or self.output_per_1m_usd is not None
            )
            if priced and in_tok == 0 and out_tok == 0:
                in_tok = self.est_in
                out_tok = max(1, fallback_text_len // 4) if fallback_text_len > 0 else self.est_out
            in_tok = max(max(0, int(in_tok or 0)), self.reported_in)
            out_tok = max(max(0, int(out_tok or 0)), self.reported_out)
            self.ledger.settle(res, actual_input_tokens=in_tok, actual_output_tokens=out_tok)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects on outbound provider requests."""

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        raise ActuatorRefusal(
            f"Refusing HTTP {code} redirect from provider endpoint {req.full_url!r}.",
            code="refused",
            facts={"url": req.full_url, "status_code": code, "location": newurl},
        )


def _is_loopback_url(url: str) -> bool:
    try:
        return is_loopback_host((urllib.parse.urlparse(url).hostname or "").strip())
    except ValueError:
        return False


def validate_provider_url(
    url: str, *, allow_loopback: bool = True, require_dns: bool = False, allow_private: bool = False
) -> str:
    """Validate an outbound HTTP(S) provider URL via :mod:`actuator.net.ssrf`."""
    cleaned = url.strip() if isinstance(url, str) else ""
    try:
        validate_url_target(
            cleaned, allow_loopback=allow_loopback, allow_private=allow_private, resolve_dns=True
        )
    except SSRFError as exc:
        if not require_dns and "could not resolve hostname" in str(exc):
            validate_url_target(
                cleaned,
                allow_loopback=allow_loopback,
                allow_private=allow_private,
                resolve_dns=False,
            )
            return cleaned
        raise
    return cleaned


def _backoff_sleep(retry_backoff: float, attempt: int) -> None:
    time.sleep(min(retry_backoff * (2**attempt) * (0.75 + 0.5 * random.random()), 30.0))


def _send_pinned_once(
    target: PinnedTarget,
    method: str,
    body: bytes | None,
    headers: Mapping[str, str],
    timeout: float,
) -> tuple[int, str]:
    req_headers = {"Host": target.host_header, "Accept": "application/json", **headers}
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers["Content-Length"] = str(len(body))
    n_ips = max(1, len(target.pinned_ips))
    last_os_err: OSError | None = None
    for ip_idx in range(n_ips):
        conn = open_pinned_connection(target, timeout=timeout, ip_index=ip_idx)
        try:
            try:
                conn.connect()
            except OSError as exc:
                last_os_err = exc
                if ip_idx + 1 < n_ips:
                    continue
                raise
            try:
                conn.request(method, target.path_and_query, body=body, headers=req_headers)
                resp = conn.getresponse()
                status = int(resp.status)
                raw = resp.read().decode("utf-8", errors="replace")
            except (OSError, TimeoutError, http.client.HTTPException) as exc:
                raise ProviderAmbiguousError(
                    f"Request to {target.safe_url} failed after send: {exc}"
                ) from exc
            if status in REDIRECT_STATUSES:
                raise SSRFError(
                    f"Refusing HTTP {status} redirect from provider endpoint {target.safe_url!r}.",
                    facts={
                        "url": target.safe_url,
                        "status_code": status,
                        "location": resp.getheader("Location") or "",
                    },
                )
            return status, raw
        finally:
            conn.close()
    assert last_os_err is not None
    raise last_os_err


def _record_error_usage(spend: _PostSpendScope, raw: str) -> bool:
    try:
        doc = json.loads(raw)
    except ValueError:
        return spend.reported_in > 0 or spend.reported_out > 0
    if isinstance(doc, Mapping):
        raw_u = doc.get("usage")
        if not isinstance(raw_u, Mapping) and isinstance(doc.get("error"), Mapping):
            raw_u = doc["error"].get("usage")
        if isinstance(raw_u, Mapping):
            spend.record_reported_usage(*extract_reported_usage_bounds(raw_u))
    return spend.reported_in > 0 or spend.reported_out > 0


def _http_request_json(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
    allow_loopback: bool = False,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
    spend: _PostSpendScope | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute a DNS-pinned JSON HTTP request with safe retries and per-attempt spend accounting."""
    target = validate_url_target(url, allow_loopback=allow_loopback, resolve_dns=True)
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers) if headers else {}
    attempts = max(0, int(max_retries)) + 1
    is_post = method.upper() != "GET"
    last_exc: Exception | None = None
    for attempt in range(attempts):
        if spend is not None:
            spend.reserve()
        try:
            status, raw = _send_pinned_once(target, method, body, hdrs, float(timeout))
        except ActuatorRefusal:
            if spend is not None:
                spend.release()
            raise
        except ProviderAmbiguousError:
            if spend is not None:
                spend.retain()
            raise
        except OSError as exc:
            if spend is not None:
                spend.release()
            last_exc = exc
            if attempt + 1 < attempts:
                _backoff_sleep(retry_backoff, attempt)
                continue
            raise RuntimeError(f"Request to {target.safe_url} failed: {exc}") from exc

        if 200 <= status < 300:
            if spend is not None:
                spend.mark_received()
            try:
                parsed = json.loads(raw)
            except ValueError as exc:
                if spend is not None:
                    spend.retain()
                raise ProviderAmbiguousError(
                    f"Invalid JSON response from {target.safe_url}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                if spend is not None:
                    spend.retain()
                raise ProviderAmbiguousError(
                    f"Expected JSON object from {target.safe_url}, got {type(parsed).__name__}"
                )
            if spend is not None and isinstance(parsed.get("usage"), Mapping):
                spend.record_reported_usage(*extract_reported_usage_bounds(parsed["usage"]))
            return parsed, attempt

        reported_billed = _record_error_usage(spend, raw) if spend is not None else False
        ambiguous = is_post and status in _AMBIGUOUS_HTTP_CODES
        err = ProviderHTTPError(
            status, f"HTTP {status} from {target.safe_url}: {raw[:300]}", ambiguous=ambiguous
        )
        last_exc = err
        if ambiguous:
            if spend is not None:
                spend.retain(raise_on_budget=reported_billed)
            raise err
        if spend is not None:
            spend.retain(raise_on_budget=True) if reported_billed else spend.release()
        if status in _RETRYABLE_HTTP_CODES and attempt + 1 < attempts:
            _backoff_sleep(retry_backoff, attempt)
            continue
        raise err
    raise RuntimeError(f"Request to {target.safe_url} failed: {last_exc}")


def http_post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
    allow_loopback: bool = False,
    max_retries: int = 3,
    _spend: _PostSpendScope | None = None,
) -> dict[str, Any]:
    """POST JSON ``payload`` to ``url`` over a DNS-pinned, SSRF-checked connection with safe retries."""
    return _http_request_json(
        "POST",
        url,
        payload,
        headers=headers,
        timeout=timeout,
        allow_loopback=allow_loopback,
        max_retries=max_retries,
        spend=_spend,
    )[0]


def http_get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 15.0,
    allow_loopback: bool = False,
) -> dict[str, Any]:
    """GET JSON from ``url`` over a DNS-pinned, SSRF-checked connection."""
    return _http_request_json(
        "GET",
        url,
        None,
        headers=headers,
        timeout=timeout,
        allow_loopback=allow_loopback,
        max_retries=0,
    )[0]


def discover_openai_model(
    base_url: str, *, api_key: str = "", timeout: float = 15.0, allow_loopback: bool = True
) -> str:
    """Query ``GET <base_url>/models`` on an OpenAI-compatible server and return the first model ID."""
    url = f"{base_url.rstrip('/')}/models"
    headers = {
        "Accept": "application/json",
        **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
    }
    try:
        payload = http_get_json(
            url, headers=headers, timeout=timeout, allow_loopback=allow_loopback
        )
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"Could not discover a model from {url}: {exc}. Specify an explicit model name."
        ) from exc
    data = payload.get("data") or []
    if not data or not isinstance(data[0], Mapping) or not data[0].get("id"):
        raise ActuatorRefusal(f"Endpoint {url} returned no models. Specify an explicit model name.")
    return str(data[0]["id"])
