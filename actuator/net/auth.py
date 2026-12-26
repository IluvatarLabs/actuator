"""Constant-time bearer token and HMAC-SHA256 helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Mapping, Sequence

API_KEY_HEADERS: tuple[str, ...] = ("x-api-key", "x-goog-api-key", "x-actuator-token")
Secret = str | bytes


def _bytes(value: Secret | None) -> bytes:
    return value.encode("utf-8") if isinstance(value, str) else bytes(value or b"")


def constant_time_equal(a: Secret | None, b: Secret | None) -> bool:
    return a is not None and b is not None and hmac.compare_digest(_bytes(a), _bytes(b))


def generate_token(nbytes: int = 32, *, prefix: str = "") -> str:
    if nbytes < 16:
        raise ValueError(f"nbytes must be >= 16, got {nbytes}")
    return f"{prefix}{secrets.token_urlsafe(nbytes)}"


def _token(text: str) -> str | None:
    text = text.strip()
    return (
        text
        if text and not any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in text)
        else None
    )


def extract_bearer_token(
    headers: Mapping[str, str], *, extra_headers: Sequence[str] = ()
) -> str | None:
    given = {str(k).strip().lower(): str(v) for k, v in headers.items()}
    said = given.get("authorization", "").split(None, 1)
    if len(said) == 2 and said[0].lower() == "bearer":
        return _token(said[1])
    for name in extra_headers:
        tok = _token(given.get(name.strip().lower(), ""))
        if tok:
            return tok
    return None


def verify_bearer_token(headers: Mapping[str, str], expected: Secret | None) -> bool:
    return bool(_bytes(expected).strip()) and constant_time_equal(
        extract_bearer_token(headers), expected
    )


def sign_hmac_sha256(secret: Secret, payload: Secret) -> str:
    if not secret:
        raise ValueError("secret must be non-empty bytes or str")
    return hmac.new(_bytes(secret), _bytes(payload), hashlib.sha256).hexdigest()


def verify_hmac_sha256(secret: Secret | None, payload: Secret, sig: Secret | None) -> bool:
    return bool(secret and sig) and constant_time_equal(sign_hmac_sha256(secret, payload), sig)
