"""Pure-stdlib constant-time bearer and HMAC-SHA256 authentication primitives."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Mapping, Sequence

__all__ = [
    "API_KEY_HEADERS",
    "constant_time_equal",
    "extract_bearer_token",
    "generate_token",
    "sign_hmac_sha256",
    "verify_bearer_token",
    "verify_hmac_sha256",
]

API_KEY_HEADERS: tuple[str, ...] = ("x-api-key", "x-goog-api-key", "x-actuator-token")
BytesLike = str | bytes | bytearray | memoryview


def _to_bytes(value: BytesLike | None) -> bytes | None:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return None


def _is_clean_token(token: str) -> bool:
    return bool(token) and not any(
        ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token
    )


def constant_time_equal(a: BytesLike | None, b: BytesLike | None) -> bool:
    """Compare two secrets in constant time using :func:`hmac.compare_digest`."""
    ab = _to_bytes(a)
    bb = _to_bytes(b)
    return False if (ab is None or bb is None) else hmac.compare_digest(ab, bb)


def generate_token(nbytes: int = 32, *, prefix: str = "") -> str:
    """Generate a CSPRNG URL-safe bearer token or signing secret."""
    if nbytes < 16:
        raise ValueError(f"nbytes must be >= 16, got {nbytes}")
    return f"{prefix}{secrets.token_urlsafe(nbytes)}"


def extract_bearer_token(
    headers: Mapping[str, str], *, extra_headers: Sequence[str] = ()
) -> str | None:
    """Extract a bearer token from ``Authorization: Bearer <token>`` (or optional API-key headers)."""
    if not isinstance(headers, Mapping):
        return None
    lowered = {str(k).strip().lower(): str(v) for k, v in headers.items() if v is not None}
    auth = lowered.get("authorization", "").strip()
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate = parts[1].strip()
            return candidate if _is_clean_token(candidate) else None
    for header_name in extra_headers:
        raw = lowered.get(str(header_name).strip().lower(), "").strip()
        if raw and _is_clean_token(raw):
            return raw
    return None


def verify_bearer_token(
    headers: Mapping[str, str], expected: BytesLike | None, *, extra_headers: Sequence[str] = ()
) -> bool:
    """Verify the request bearer token in constant time (fail-closed on empty expected token)."""
    expected_bytes = _to_bytes(expected)
    if not expected_bytes or not expected_bytes.strip():
        return False
    token = extract_bearer_token(headers, extra_headers=extra_headers)
    return False if token is None else constant_time_equal(token, expected_bytes)


def sign_hmac_sha256(secret: BytesLike, payload: BytesLike) -> str:
    """Return the lowercase hex HMAC-SHA256 signature of ``payload`` under ``secret``."""
    key_bytes = _to_bytes(secret)
    if not key_bytes:
        raise ValueError("secret must be non-empty bytes or str")
    msg_bytes = _to_bytes(payload)
    if msg_bytes is None:
        raise TypeError("payload must be bytes-like or str")
    return hmac.new(key_bytes, msg_bytes, hashlib.sha256).hexdigest()


def verify_hmac_sha256(
    secret: BytesLike | None, payload: BytesLike, sig: str | bytes | None
) -> bool:
    """Verify a lowercase hex HMAC-SHA256 signature in constant time (fail-closed)."""
    key_bytes = _to_bytes(secret)
    msg_bytes = _to_bytes(payload)
    if not key_bytes or msg_bytes is None or sig is None:
        return False
    if isinstance(sig, bytes):
        try:
            sig_str = sig.decode("ascii")
        except UnicodeDecodeError:
            return False
    elif isinstance(sig, str):
        sig_str = sig
    else:
        return False
    if len(sig_str) != 64 or any(ch not in "0123456789abcdef" for ch in sig_str):
        return False
    return hmac.compare_digest(sig_str, hmac.new(key_bytes, msg_bytes, hashlib.sha256).hexdigest())
