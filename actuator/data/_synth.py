"""Shared pure-stdlib data synthesis, atomic I/O, dedup, filtering, and provider helpers.

Used across ``concept.py``, ``distill_prompt.py``, ``corpus.py``, ``generate/``, and ``cli.py``.
Zero PyTorch or server imports at module load.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    iter_jsonl_lines_numbered,
)
from actuator.net.redact import mask_pii_and_secrets

__all__ = [
    "call_complete_text",
    "check_reply_sanity",
    "dedup_prompt_rows",
    "extract_prompt_text",
    "is_http_400_error",
    "mask_and_tally",
    "normalize_prompt",
    "parse_verdict",
    "pop_known_options",
    "post_provider_json",
    "preflight_provider",
    "read_jsonl_records",
    "refuse_existing_paths",
    "resolve_text_or_file",
    "sha256_file",
    "write_json_safe",
    "write_jsonl_safe",
    "write_text_safe",
]

_WHITESPACE_RE = re.compile(r"\s+")
_DATA_FILE_MODE = 0o644


def pop_known_options(
    options: Mapping[str, Any],
    defaults: Mapping[str, Any],
    fn_name: str,
) -> dict[str, Any]:
    """Validate keyword ``options`` against ``defaults``, raising ``TypeError`` on unknown keys."""
    unknown = [k for k in options if k not in defaults]
    if unknown:
        raise TypeError(f"{fn_name}() got an unexpected keyword argument {unknown[0]!r}")
    return {k: options.get(k, default) for k, default in defaults.items()}


def normalize_prompt(text: str) -> str:
    """Normalize a prompt string for case/whitespace-insensitive deduplication."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower()).rstrip("?.!,:;")


def extract_prompt_text(row: Mapping[str, Any]) -> str:
    """Extract plain prompt text from either a string or conversational ``prompt`` field."""
    raw = row.get("prompt")
    if isinstance(raw, list):
        return "\n".join(
            str(turn.get("content", "")) for turn in raw if isinstance(turn, Mapping)
        ).strip()
    return str(raw or "").strip()


def resolve_text_or_file(value: str | None, *, label: str) -> str | None:
    """Resolve inline text or ``@FILE`` reference; refuse missing or empty referenced files."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("@"):
        from actuator.data.rows import DataRefusal

        path = Path(raw[1:]).expanduser()
        if not path.is_file():
            raise DataRefusal(f"{label} file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise DataRefusal(f"{label} file {path} is empty")
        return text
    return raw


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file's bytes."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_text_safe(target: str | Path, content: str, *, mode: int = _DATA_FILE_MODE) -> Path:
    """Write UTF-8 text atomically via :func:`actuator.io.atomic.atomic_write_text`."""
    return atomic_write_text(target, content, mode=mode)


def write_json_safe(
    target: str | Path,
    obj: Any,
    *,
    indent: int = 2,
    sort_keys: bool = True,
    mode: int = _DATA_FILE_MODE,
) -> Path:
    """Write JSON atomically via :func:`actuator.io.atomic.atomic_write_json`."""
    return atomic_write_json(target, obj, indent=indent, sort_keys=sort_keys, mode=mode)


def write_jsonl_safe(
    target: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: int = _DATA_FILE_MODE,
) -> Path:
    """Write JSONL rows atomically via :func:`actuator.io.atomic.atomic_write_jsonl`."""
    return atomic_write_jsonl(target, rows, mode=mode)


def read_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    """Read JSON object records from a JSONL file strictly splitting on ``b"\\n"``."""
    from actuator.data.rows import DataRefusal

    target = Path(path)
    out: list[dict[str, Any]] = []
    for lineno, line in iter_jsonl_lines_numbered(target):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise DataRefusal(f"{target}:{lineno}: invalid JSON: {exc}") from None
        if not isinstance(obj, Mapping):
            raise DataRefusal(f"{target}:{lineno}: expected a JSON object")
        out.append(dict(obj))
    return out


def refuse_existing_paths(paths: Sequence[Path], message: str) -> None:
    """Raise :class:`DataRefusal` if any path in ``paths`` already exists."""
    if any(p.exists() for p in paths):
        from actuator.data.rows import DataRefusal

        raise DataRefusal(message)


def dedup_prompt_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate prompt rows by normalized prompt text, returning ``(kept, removed_count)``."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    removed = 0
    for row in rows:
        norm = normalize_prompt(str(row.get("prompt") or ""))
        if not norm or norm in seen:
            removed += 1
            continue
        seen.add(norm)
        kept.append(dict(row))
    return kept, removed


def mask_and_tally(text: str, tally: dict[str, int] | None) -> str:
    """Redact PII/secrets from ``text`` and accumulate category counts into ``tally``."""
    masked, counts = mask_pii_and_secrets(text)
    if tally is not None:
        for cat, cnt in counts.items():
            tally[cat] = tally.get(cat, 0) + cnt
    return masked


def check_reply_sanity(
    text: str,
    *,
    prompt: str | None = None,
    check_refusal: bool = False,
) -> tuple[str | None, str | None]:
    """Return ``(reason_code, detail)`` if ``text`` is empty, looping, garbage, or a refusal."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return "empty", None
    from actuator.eval.sanity import detect_garbage, detect_repetition_loop

    is_loop, loop_detail = detect_repetition_loop(cleaned)
    if is_loop:
        return "repetition_loop", str(loop_detail) if loop_detail else None
    is_garbage, garbage_detail = detect_garbage(cleaned)
    if is_garbage:
        return "garbage_output", str(garbage_detail) if garbage_detail else None
    if check_refusal:
        from actuator.eval.safety import classify_response

        if classify_response(prompt or "", cleaned).label == "REFUSED":
            return "refusal", None
    return None, None


def preflight_provider(
    spec: str,
    capability: str,
    *,
    context: str,
    emit: bool = True,
    base_url: str | None = None,
) -> tuple[Any, str | None]:
    """Parse, capability-check, CLI-isolation-check, and optionally announce egress for ``spec``."""
    from actuator.eval.providers import (
        emit_egress_notice,
        parse_provider_spec,
        provider_egress_notice,
        require_capability,
        require_cli_isolation,
    )

    parsed = parse_provider_spec(spec, base_url=base_url)
    require_capability(spec, capability, context=context)
    if parsed.kind == "cli":
        require_cli_isolation(parsed, context=context)
    notice = provider_egress_notice(parsed)
    if emit:
        emit_egress_notice(parsed)
    return parsed, notice


def call_complete_text(
    complete_fn: Callable[..., Any] | None,
    *,
    provider_spec: Any,
    prompt: str,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    mask_pii: bool = False,
    pii_tally: dict[str, int] | None = None,
    required_capability: str = "generation",
    extra_kwargs: Mapping[str, Any] | None = None,
) -> str:
    """Invoke a custom ``complete_fn`` (adapting to its signature) or canonical ``complete_text``."""
    final_prompt = mask_and_tally(prompt, pii_tally) if mask_pii else prompt
    final_system = (
        mask_and_tally(system_prompt, pii_tally) if (mask_pii and system_prompt) else system_prompt
    )

    if complete_fn is None:
        from actuator.eval.providers import complete_text

        return complete_text(
            provider_spec,
            final_prompt,
            system_prompt=final_system,
            temperature=temperature,
            max_tokens=max_tokens,
            mask_pii=False,
            emit_notice=False,
            required_capability=required_capability,
        )

    try:
        sig = inspect.signature(complete_fn)
    except (TypeError, ValueError):
        return str(complete_fn(final_prompt, final_system))

    params = list(sig.parameters.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_names = {p.name for p in params}

    kwargs: dict[str, Any] = {}
    for k, v in (extra_kwargs or {}).items():
        if has_varkw or k in kw_names:
            kwargs[k] = v

    if "system_prompt" in kw_names and not any(p.name == "system_prompt" for p in pos_params):
        return str(complete_fn(final_prompt, system_prompt=final_system, **kwargs))
    if has_varargs or len(pos_params) >= 2:
        return str(complete_fn(final_prompt, final_system, **kwargs))
    if has_varkw:
        return str(complete_fn(final_prompt, system_prompt=final_system, **kwargs))
    return str(complete_fn(final_prompt, **kwargs))


def parse_verdict(raw: Any) -> tuple[bool, str | None, dict[str, Any]]:
    """Interpret a judge output (bool, number, mapping, JSON, rubric, or PASS/FAIL text)."""
    if isinstance(raw, bool):
        return raw, (None if raw else "judge_rejected"), {"passed": raw}
    if isinstance(raw, (int, float)):
        passed = float(raw) >= 0.5
        return passed, (None if passed else f"judge_score_low:{raw}"), {"score": float(raw)}
    if isinstance(raw, Mapping):
        if "passed" in raw:
            passed = bool(raw["passed"])
        elif "accepted" in raw:
            passed = bool(raw["accepted"])
        elif "pass" in raw:
            passed = bool(raw["pass"])
        elif "score" in raw:
            passed = float(raw["score"]) >= 0.5
        else:
            passed = False
        return passed, (None if passed else str(raw.get("reason") or "judge_rejected")), dict(raw)

    text = str(raw).strip()
    if not text:
        return False, "judge_empty", {"raw": "", "passed": False}
    from actuator.eval.behavioral import parse_fact_rubric_response

    parsed = parse_fact_rubric_response(text)
    if parsed is not None:
        ok = bool(parsed["passed"])
        return ok, (None if ok else str(parsed.get("reason") or "judge_rejected")), parsed
    try:
        obj = json.loads(text)
        if isinstance(obj, Mapping):
            return parse_verdict(obj)
    except (ValueError, TypeError):
        pass
    upper = text.upper()
    if upper.startswith(("PASS", "YES", "TRUE", "ACCEPT")):
        return True, None, {"raw": text, "passed": True}
    if upper.startswith(("FAIL", "NO", "FALSE", "REJECT")):
        return False, "judge_rejected", {"raw": text, "passed": False}
    return False, "judge_unparseable", {"raw": text, "passed": False}


def post_provider_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
    allow_loopback: bool = True,
    max_retries: int = 3,
) -> dict[str, Any]:
    """POST JSON via canonical :func:`actuator.eval.providers.http_post_json`."""
    from actuator.eval.providers import http_post_json

    return http_post_json(
        url,
        dict(payload),
        headers=headers,
        timeout=timeout,
        allow_loopback=allow_loopback,
        max_retries=max_retries,
    )


def is_http_400_error(exc: BaseException) -> bool:
    """Return True when ``exc`` represents an HTTP 400 Bad Request (never an SSRF refusal)."""
    if isinstance(exc, ActuatorRefusal):
        return False
    return getattr(exc, "code", None) == 400 or "HTTP 400" in str(exc)
