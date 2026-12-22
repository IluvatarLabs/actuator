# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Studio Vibe-Corpus drafting, preview, validation, and ephemeral credential handoff.

Turns a plain-English topic, optional multi-turn refinement chat, and seed examples into a
validated :class:`~actuator.recipes.data.ConceptDataSpec` YAML and zero-token deterministic
plan (via :func:`~actuator.data.concept.plan_concept_dataset`), previews sample rows via
:func:`~actuator.data.concept.preview_concept_dataset`, and handles credential stripping and
ephemeral ``0600`` credential-file handoff for ``corpus-pull`` jobs so secrets NEVER enter
``job.json``, SSE events, or worker CLI ``argv``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import ValidationError

from actuator.errors import ActuatorRefusal
from actuator.recipes.data import ColumnSpec, ConceptDataSpec, VarietyAxis

__all__ = [
    "ALLOWED_CORPUS_PULL_FIELDS",
    "CREDENTIAL_KEYS",
    "MAX_CORPUS_SPEC_BYTES",
    "VALID_CORPUS_METHODS",
    "VALID_PULL_SHAPES",
    "VALID_PULL_SOURCES",
    "cleanup_ephemeral_credentials",
    "collect_secret_values",
    "draft_vibe_corpus",
    "normalize_corpus_pull_request",
    "preview_vibe_corpus",
    "sanitize_secret_text",
    "strip_pull_credentials",
    "validate_concept_spec_yaml",
    "write_ephemeral_credentials_file",
]

CREDENTIAL_KEYS: frozenset[str] = frozenset(
    {
        "token",
        "sitrep_token",
        "api_key",
        "secret_key",
        "public_key",
        "personal_api_key",
        "credentials",
        "auth_headers",
    }
)
"""Keys stripped unconditionally before ``JobStore.create()`` persists ``job.json``."""

ALLOWED_CORPUS_PULL_FIELDS: frozenset[str] = frozenset(
    {
        "kind",
        "source",
        "source_path",
        "shape",
        "host",
        "project",
        "provider_project",
        "name",
        "model",
        "environment",
        "session_id",
        "tag",
        "tags",
        "feedback",
        "fb",
        "since",
        "until",
        "from_time",
        "to_time",
        "has_feedback",
        "min_score",
        "tool",
        "end",
        "q",
        "limit",
        "no_redact_pii",
        "keep_reasoning_blobs",
        "allow_insecure_http",
        "allow_private_lan",
    }
)
"""Strict allowlist of non-credential fields accepted on ``corpus-pull`` requests."""

VALID_CORPUS_METHODS: frozenset[str] = frozenset({"sft", "dpo", "grpo", "kto"})
VALID_PULL_SHAPES: frozenset[str] = frozenset({"sft", "decision", "router", "tasks"})
VALID_PULL_SOURCES: frozenset[str] = frozenset(
    {"sitrep", "langfuse", "langsmith", "braintrust", "posthog", "jsonl", "file"}
)
MAX_CORPUS_SPEC_BYTES = 256 * 1024  # 256 KiB YAML cap

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_YAML_FENCE_RE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BEARER_RE = re.compile(r"(?i)\b(bearer|token|api[_-]?key|secret[_-]?key)\s*[:=]\s*[^\s,;\"']+")


def _slugify(text: str, *, fallback: str = "custom-corpus") -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")[:48].strip("-")
    return slug or fallback


def _extract_yaml_block(text: str) -> str:
    match = _YAML_FENCE_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


def _format_pydantic_error(exc: ValidationError, *, label: str = "Invalid corpus spec") -> str:
    parts: list[str] = []
    for item in exc.errors():
        loc = ".".join(str(piece) for piece in item.get("loc", ())) or "<root>"
        msg = str(item.get("msg") or "invalid value")
        parts.append(f"{loc}: {msg}")
    return f"{label}: {'; '.join(parts) if parts else str(exc)}"


# ---------------------------------------------------------------------------
# Ephemeral credential stripping, sanitization, and 0600 temp file handoff
# ---------------------------------------------------------------------------


def _extract_credential_entries(
    source: Mapping[str, Any],
    creds: dict[str, Any],
) -> dict[str, Any]:
    """Return a copy of ``source`` with every credential key stripped recursively."""
    cleaned: dict[str, Any] = {}
    for raw_key, value in source.items():
        key_str = str(raw_key)
        key_low = key_str.lower()
        if key_low in CREDENTIAL_KEYS:
            if key_low == "credentials" and isinstance(value, Mapping):
                for sub_k, sub_v in value.items():
                    if sub_v is not None and sub_v != "":
                        creds[str(sub_k)] = sub_v
            elif key_low == "auth_headers" and isinstance(value, Mapping):
                headers_out = dict(creds.get("auth_headers") or {})
                for hk, hv in value.items():
                    if isinstance(hk, str) and isinstance(hv, str) and hv.strip():
                        headers_out[hk.strip()] = hv.strip()
                if headers_out:
                    creds["auth_headers"] = headers_out
            elif value is not None and value != "":
                creds[key_low] = value
            continue
        if isinstance(value, Mapping):
            cleaned[key_str] = _extract_credential_entries(value, creds)
        elif isinstance(value, list):
            cleaned[key_str] = [
                _extract_credential_entries(item, creds) if isinstance(item, Mapping) else item
                for item in value
            ]
        else:
            cleaned[key_str] = value
    return cleaned


def strip_pull_credentials(
    body: Mapping[str, Any],
    *,
    header_credentials: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strip ALL credential keys from ``body`` BEFORE ``JobStore.create()``.

    Returns ``(sanitized_body, extracted_credentials)`` so secrets never enter
    ``job.json``, SSE frames, or worker CLI ``argv``.
    """
    creds: dict[str, Any] = {}
    sanitized = _extract_credential_entries(body, creds)
    if header_credentials:
        for hkey, hval in header_credentials.items():
            if not isinstance(hval, str) or not hval.strip():
                continue
            low = hkey.strip().lower()
            if low == "x-sitrep-token" and "sitrep_token" not in creds:
                creds["sitrep_token"] = hval.strip()
            elif low == "x-provider-token" and "token" not in creds:
                creds["token"] = hval.strip()
    return sanitized, creds


def collect_secret_values(creds: Mapping[str, Any] | None) -> list[str]:
    """Collect all non-empty secret strings from a credentials mapping for scrubbing."""
    if not isinstance(creds, Mapping):
        return []
    found: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            val = obj.strip()
            if len(val) >= 4:
                found.append(val)
        elif isinstance(obj, Mapping):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(creds)
    # Longest first so partial overlaps don't leave fragments.
    return sorted(set(found), key=len, reverse=True)


def sanitize_secret_text(text: str, secret_values: Iterable[str] = ()) -> str:
    """Scrub exact secret values and common bearer/key patterns from an error string."""
    cleaned = str(text)
    for secret in secret_values:
        if secret and len(secret) >= 4 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _BEARER_RE.sub(r"\1=[REDACTED]", cleaned)
    return cleaned


def write_ephemeral_credentials_file(creds: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write ``creds`` to a ``0600`` JSON file inside a ``0700`` private temp directory.

    Returns ``(cred_dir, cred_file)``. Caller MUST invoke
    :func:`cleanup_ephemeral_credentials` in a ``finally`` block.
    """
    cred_dir = Path(tempfile.mkdtemp(prefix="actuator-cred-"))
    if os.name == "posix":
        with suppress(OSError):
            os.chmod(cred_dir, 0o700)
    cred_file = cred_dir / "credentials.json"
    payload = (json.dumps(dict(creds), ensure_ascii=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(cred_file), flags, 0o600)
    try:
        if os.name == "posix":
            with suppress(OSError):
                os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
    except BaseException:
        cleanup_ephemeral_credentials(cred_dir, cred_file)
        raise
    return cred_dir, cred_file


def cleanup_ephemeral_credentials(cred_dir: Path | None, cred_file: Path | None) -> None:
    """Best-effort overwrite + unlink of the ephemeral credential file and private directory."""
    if cred_file is not None:
        with suppress(OSError):
            if cred_file.exists() and not cred_file.is_symlink():
                size = cred_file.stat().st_size
                if size > 0:
                    with open(cred_file, "r+b") as handle:
                        handle.write(b"\x00" * size)
                        handle.flush()
            cred_file.unlink(missing_ok=True)
    if cred_dir is not None:
        shutil.rmtree(cred_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# ConceptDataSpec validation & Vibe-Corpus drafting
# ---------------------------------------------------------------------------


def validate_concept_spec_yaml(spec_yaml: str) -> tuple[ConceptDataSpec, str]:
    """Parse and validate a ``ConceptDataSpec`` YAML string, returning ``(spec, canonical_yaml)``."""
    if not isinstance(spec_yaml, str) or not spec_yaml.strip():
        raise ActuatorRefusal("spec_yaml must be a non-empty YAML string.")
    if len(spec_yaml.encode("utf-8")) > MAX_CORPUS_SPEC_BYTES:
        raise ActuatorRefusal(
            f"spec_yaml exceeds the {MAX_CORPUS_SPEC_BYTES // 1024} KiB size limit.",
            code="payload_too_large",
        )
    try:
        parsed = yaml.safe_load(spec_yaml)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(f"Invalid YAML syntax in corpus spec: {exc}") from None
    if not isinstance(parsed, Mapping):
        raise ActuatorRefusal("Corpus spec YAML must be a top-level mapping.")
    payload: Mapping[str, Any] = parsed
    if set(parsed.keys()) == {"data"} and isinstance(parsed["data"], Mapping):
        payload = parsed["data"]
    try:
        spec = ConceptDataSpec(**payload)
    except ValidationError as exc:
        raise ActuatorRefusal(_format_pydantic_error(exc)) from None
    canonical = yaml.safe_dump(spec.model_dump(mode="json", exclude_none=True), sort_keys=False)
    return spec, canonical


def _normalize_examples(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ActuatorRefusal("examples must be a list of {input, output} objects.")
    cleaned: list[dict[str, str]] = []
    for item in raw[:20]:
        if not isinstance(item, Mapping):
            continue
        inp = str(item.get("input") or item.get("prompt") or item.get("question") or "").strip()
        out = str(
            item.get("output")
            or item.get("expected")
            or item.get("completion")
            or item.get("answer")
            or ""
        ).strip()
        if inp or out:
            cleaned.append({"input": inp, "output": out})
    return cleaned


def _normalize_chat_history(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ActuatorRefusal("chat_history must be a list of {role, content} messages.")
    cleaned: list[dict[str, str]] = []
    for item in raw[-20:]:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def _format_seed_block(examples: list[dict[str, str]]) -> str:
    if not examples:
        return ""
    lines = ["Reference style examples:"]
    for idx, ex in enumerate(examples[:5], start=1):
        lines.append(f"{idx}. Input: {ex['input']}")
        if ex["output"]:
            lines.append(f"   Expected: {ex['output']}")
    return "\n".join(lines) + "\n\n"


def _build_deterministic_corpus_spec(
    *,
    topic: str,
    chat_history: list[dict[str, str]],
    examples: list[dict[str, str]],
    good_criteria: str,
    target_method: str,
    target_rows: int,
    heldout_rows: int,
    provider: str,
    mask_pii: bool,
    seed: int,
) -> tuple[ConceptDataSpec, list[str], str]:
    """Deterministically build a validated ``ConceptDataSpec`` honoring chat refinements."""
    user_turns = [m["content"] for m in chat_history if m["role"] == "user"]
    combined_lower = "\n".join([topic, good_criteria, *user_turns]).lower()

    warnings: list[str] = []
    refinements_applied: list[str] = []

    spec_method: str = target_method

    axes: list[VarietyAxis] = [
        VarietyAxis(name="difficulty", values=("easy", "medium", "hard")),
        VarietyAxis(name="scenario", values=("typical", "ambiguous", "boundary")),
    ]

    wants_edge = any(
        kw in combined_lower
        for kw in ("edge case", "edge-case", "corner case", "adversarial", "malformed", "tricky")
    )
    if wants_edge:
        axes.append(
            VarietyAxis(
                name="edge_case",
                values=("standard", "adversarial", "malformed_input", "boundary_condition"),
            )
        )
        refinements_applied.append(
            "added an edge_case variety axis (adversarial/malformed/boundary)"
        )

    wants_abstain = any(
        kw in combined_lower
        for kw in (
            "abstain",
            "abstention",
            "refuse",
            "missing info",
            "missing context",
            "unanswerable",
        )
    )
    if wants_abstain:
        axes.append(
            VarietyAxis(
                name="answerability",
                values=("answerable", "missing_context_abstain", "out_of_scope_abstain"),
            )
        )
        refinements_applied.append("added an answerability axis with abstention cases")

    wants_json = any(kw in combined_lower for kw in ("json", "structured", "schema"))
    wants_concise = any(kw in combined_lower for kw in ("concise", "brief", "short", "terse"))
    wants_tools = any(kw in combined_lower for kw in ("tool call", "function call", "tools"))
    if wants_tools:
        axes.append(
            VarietyAxis(
                name="tool_usage",
                values=("no_tool_needed", "single_tool_call", "tool_error_recovery"),
            )
        )
        refinements_applied.append("added a tool_usage variety axis")

    extra_notes = "; ".join(user_turns[-3:])
    concept_text = topic.strip()
    if extra_notes and extra_notes.lower() not in concept_text.lower():
        concept_text = f"{concept_text} — Refinements: {extra_notes}"

    system_parts = [f"Generate high-quality training examples for: {topic.strip()}."]
    if good_criteria:
        system_parts.append(f"Quality criteria: {good_criteria}")
    if wants_abstain:
        system_parts.append(
            "When target answerability asks for abstention, clearly abstain instead of guessing."
        )
    if wants_concise:
        system_parts.append("Keep assistant responses concise, direct, and free of filler.")
    if extra_notes:
        system_parts.append(f"User guidance: {extra_notes}")
    system_prompt = " ".join(system_parts)

    seed_block = _format_seed_block(examples)
    criteria_line = f"Criteria: {good_criteria}\n" if good_criteria else ""

    columns: list[ColumnSpec] = []
    if spec_method == "dpo":
        columns = [
            ColumnSpec(
                name="prompt",
                kind="prompt",
                template=(
                    "Write one realistic, self-contained user request.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    f"{seed_block}"
                    "Return only the user prompt text."
                ),
            ),
            ColumnSpec(
                name="chosen",
                kind="completion",
                template=(
                    "Write an accurate, helpful assistant response meeting all criteria.\n"
                    "Concept: {concept}\n"
                    f"{criteria_line}"
                    "{variety_block}"
                    "User request:\n{prompt}"
                ),
            ),
            ColumnSpec(
                name="rejected",
                kind="completion",
                template=(
                    "Write a plausible but flawed or suboptimal assistant response for preference "
                    "contrast.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    "User request:\n{prompt}"
                ),
            ),
        ]
    elif spec_method == "grpo":
        columns = [
            ColumnSpec(
                name="prompt",
                kind="prompt",
                template=(
                    "Write one self-contained, objectively verifiable task.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    f"{seed_block}"
                    "Return only the task prompt."
                ),
            ),
            ColumnSpec(
                name="answer",
                kind="completion",
                template=(
                    "Provide the exact, verified reference answer for the task.\n"
                    "Concept: {concept}\n"
                    f"{criteria_line}"
                    "Task:\n{prompt}\n"
                    "Return only the concise reference answer."
                ),
            ),
        ]
    else:
        columns = [
            ColumnSpec(
                name="prompt",
                kind="prompt",
                template=(
                    "Write one realistic, self-contained user request.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    f"{seed_block}"
                    "Return only the user prompt text, without preamble."
                ),
            ),
            ColumnSpec(
                name="completion",
                kind="completion",
                template=(
                    "Write an accurate, clear assistant response to the user request.\n"
                    "Concept: {concept}\n"
                    f"{criteria_line}"
                    "{variety_block}"
                    "User request:\n{prompt}"
                ),
            ),
        ]
        if wants_json:
            columns.append(
                ColumnSpec(
                    name="json_valid",
                    kind="code_check",
                    template="json",
                    required=True,
                )
            )
            refinements_applied.append("added a JSON syntax code_check column")

    spec = ConceptDataSpec(
        name=_slugify(topic),
        concept=concept_text,
        method=spec_method,  # type: ignore[arg-type]
        provider=provider,
        count=target_rows,
        heldout_count=heldout_rows,
        seed=seed,
        system_prompt=system_prompt,
        axes=tuple(axes),
        columns=tuple(columns),
        mask_pii=mask_pii,
    )

    if refinements_applied:
        assistant_reply = (
            f"Updated the corpus spec ({target_rows} train + {heldout_rows} held-out rows): "
            + ", ".join(refinements_applied)
            + "."
        )
    elif user_turns:
        assistant_reply = (
            f"Incorporated your refinement into the {target_method} corpus spec "
            f"({target_rows} train + {heldout_rows} held-out rows across {len(axes)} variety axes)."
        )
    else:
        assistant_reply = (
            f"Drafted a {target_method} corpus spec for {target_rows} training rows and "
            f"{heldout_rows} disjoint held-out rows across {len(axes)} variety axes. "
            "Ask for refinements in chat or preview 5 rows before building."
        )
    return spec, warnings, assistant_reply


def _refine_corpus_via_assistant(
    *,
    assistant_provider: str,
    topic: str,
    chat_history: list[dict[str, str]],
    examples: list[dict[str, str]],
    good_criteria: str,
    base_spec: ConceptDataSpec,
    allow_unisolated_cli: bool,
    complete_fn: Callable[..., str] | None,
) -> tuple[ConceptDataSpec | None, str | None, str | None]:
    """Optionally ask an assistant provider to refine ``ConceptDataSpec`` YAML."""
    base_yaml = yaml.safe_dump(
        base_spec.model_dump(mode="json", exclude_none=True), sort_keys=False
    )
    chat_text = "\n".join(f"{m['role']}: {m['content']}" for m in chat_history[-8:])
    example_text = "\n".join(
        f"- Input: {ex['input']}\n  Expected: {ex['output']}" for ex in examples[:5]
    )
    prompt = (
        "You are drafting an Actuator ConceptDataSpec YAML for synthetic dataset generation.\n"
        "Return ONLY valid YAML (no prose) matching ConceptDataSpec fields: "
        "name, concept, method (sft|dpo|grpo|kto), provider, count, heldout_count, seed, "
        "system_prompt, axes ([{name, values}]), columns ([{name, kind, template, required}]), "
        "verifier, mask_pii.\n\n"
        f"Topic: {topic}\n"
        f"Quality criteria: {good_criteria or '(not specified)'}\n"
        f"Seed examples:\n{example_text or '(none)'}\n"
        f"Refinement chat:\n{chat_text or '(none)'}\n\n"
        f"Start from this valid baseline YAML and refine axes, columns, or system_prompt:\n"
        f"```yaml\n{base_yaml}```\n"
    )
    try:
        from actuator.eval.providers import parse_provider_spec, validate_provider_url

        if assistant_provider and (complete_fn is None or assistant_provider != "assistant"):
            parsed_provider = parse_provider_spec(assistant_provider)
            if parsed_provider.kind in ("ollama", "vllm", "anthropic", "openai_compat"):
                validate_provider_url(parsed_provider.base_url, allow_loopback=True)

        if complete_fn is not None:
            raw = complete_fn(
                assistant_provider,
                prompt,
                system_prompt="Output valid Actuator ConceptDataSpec YAML only.",
                temperature=0.0,
                max_tokens=1536,
            )
        else:
            from actuator.eval.providers import complete_text

            raw = complete_text(
                assistant_provider,
                prompt,
                system_prompt="Output valid Actuator ConceptDataSpec YAML only.",
                temperature=0.0,
                max_tokens=1536,
                emit_notice=False,
                required_capability="generation",
                allow_unisolated_cli=allow_unisolated_cli,
            )
    except ActuatorRefusal:
        raise
    except Exception as exc:  # noqa: BLE001
        return (
            None,
            f"Assistant provider unavailable ({exc}); drafted deterministically instead.",
            None,
        )

    cleaned = _extract_yaml_block(raw)
    try:
        spec, _ = validate_concept_spec_yaml(cleaned)
    except ActuatorRefusal as exc:
        return (
            None,
            (
                f"Assistant output did not validate as ConceptDataSpec ({exc}); kept "
                "deterministic draft."
            ),
            None,
        )
    return (
        spec,
        None,
        (
            f"Refined the corpus spec via {assistant_provider} ({spec.count} train + "
            f"{spec.heldout_count} held-out rows)."
        ),
    )


def draft_vibe_corpus(
    body: Mapping[str, Any],
    *,
    complete_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Build a validated ``ConceptDataSpec`` YAML and zero-token deterministic plan.

    Supports offline deterministic drafting (with multi-turn chat refinement) as well as
    optional refinement via ``assistant_provider`` (Ollama, ``cli:*``, or API).
    """
    from actuator.data.concept import plan_concept_dataset

    if not isinstance(body, Mapping):
        raise ActuatorRefusal("Corpus draft request must be a JSON object.")

    chat_history = _normalize_chat_history(body.get("chat_history"))
    topic = str(body.get("topic") or "").strip()
    if not topic:
        first_user = next((m["content"] for m in chat_history if m["role"] == "user"), "")
        topic = first_user.strip()
    if not topic:
        raise ActuatorRefusal("Describe the topic or goal for this corpus (topic is required).")

    examples = _normalize_examples(body.get("examples"))
    good_criteria = str(body.get("good_criteria") or "").strip()

    raw_method = str(body.get("method") or "sft").strip().lower()
    if raw_method in ("decision", "router"):
        raise ActuatorRefusal(
            f"Vibe-Corpus synthetic drafting builds {sorted(VALID_CORPUS_METHODS)} natively; "
            f"build {raw_method!r} corpora from production traces via POST /v0/corpus/pull "
            "(Production Traces tab)."
        )
    if raw_method not in VALID_CORPUS_METHODS:
        raise ActuatorRefusal(
            f"method {raw_method!r} is not one of {sorted(VALID_CORPUS_METHODS)}."
        )

    raw_target = body.get("target_rows", 100)
    raw_heldout = body.get("heldout_rows", 20)
    if (
        isinstance(raw_target, bool)
        or not isinstance(raw_target, int)
        or raw_target < 1
        or raw_target > 50_000
    ):
        raise ActuatorRefusal("target_rows must be an integer between 1 and 50000.")
    if (
        isinstance(raw_heldout, bool)
        or not isinstance(raw_heldout, int)
        or raw_heldout < 0
        or raw_heldout > 10_000
    ):
        raise ActuatorRefusal("heldout_rows must be an integer between 0 and 10000.")

    provider = str(body.get("provider") or "ollama/qwen3:8b").strip()
    assistant_provider = str(body.get("assistant_provider") or "").strip() or None
    allow_unisolated_cli = bool(body.get("allow_unisolated_cli", False))
    mask_pii = bool(body.get("mask_pii", True))
    raw_seed = body.get("seed", 42)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ActuatorRefusal("seed must be an integer.")

    spec, warnings, assistant_reply = _build_deterministic_corpus_spec(
        topic=topic,
        chat_history=chat_history,
        examples=examples,
        good_criteria=good_criteria,
        target_method=raw_method,
        target_rows=raw_target,
        heldout_rows=raw_heldout,
        provider=provider,
        mask_pii=mask_pii,
        seed=raw_seed,
    )
    draft_source = "deterministic"

    if assistant_provider or complete_fn is not None:
        provider_label = assistant_provider or "assistant"
        refined, warn, reply = _refine_corpus_via_assistant(
            assistant_provider=provider_label,
            topic=topic,
            chat_history=chat_history,
            examples=examples,
            good_criteria=good_criteria,
            base_spec=spec,
            allow_unisolated_cli=allow_unisolated_cli,
            complete_fn=complete_fn,
        )
        if refined is not None:
            spec = refined
            draft_source = "assistant"
            if reply:
                assistant_reply = reply
        elif warn:
            warnings.append(warn)

    plan = plan_concept_dataset(spec)
    spec_yaml = yaml.safe_dump(spec.model_dump(mode="json", exclude_none=True), sort_keys=False)

    return {
        "spec_yaml": spec_yaml,
        "spec": spec.model_dump(mode="json", exclude_none=True),
        "target_method": raw_method,
        "plan": plan,
        "warnings": warnings,
        "assistant_reply": assistant_reply,
        "draft_source": draft_source,
    }


def preview_vibe_corpus(
    body: Mapping[str, Any],
    *,
    complete_fn: Callable[..., Any] | None = None,
    verify_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Validate ``spec_yaml`` and generate 1..10 preview rows without writing any files."""
    from actuator.data.concept import preview_concept_dataset

    if not isinstance(body, Mapping):
        raise ActuatorRefusal("Corpus preview request must be a JSON object.")

    spec_yaml = body.get("spec_yaml")
    spec, _canonical = validate_concept_spec_yaml(str(spec_yaml or ""))

    raw_count = body.get("count", 5)
    if (
        isinstance(raw_count, bool)
        or not isinstance(raw_count, int)
        or raw_count < 1
        or raw_count > 10
    ):
        raise ActuatorRefusal("count must be an integer between 1 and 10.")

    return preview_concept_dataset(
        spec,
        preview_count=raw_count,
        complete_fn=complete_fn,
        verify_fn=verify_fn,
    )


def normalize_corpus_pull_request(
    body: Mapping[str, Any],
    *,
    header_credentials: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strip credentials BEFORE job creation and validate ``corpus-pull`` request fields."""
    if not isinstance(body, Mapping):
        raise ActuatorRefusal("Corpus pull request must be a JSON object.")

    sanitized, creds = strip_pull_credentials(body, header_credentials=header_credentials)
    secret_values = collect_secret_values(creds)

    try:
        unknown_fields = sorted(k for k in sanitized if k not in ALLOWED_CORPUS_PULL_FIELDS)
        if unknown_fields:
            raise ActuatorRefusal(
                f"Unsupported corpus-pull field(s): {', '.join(unknown_fields)}.",
                code="setting_unknown",
                facts={"kind": "corpus-pull", "settings": unknown_fields},
            )

        raw_source = str(sanitized.get("source") or "").strip()
        if not raw_source:
            raise ActuatorRefusal(
                f"source is required (one of {sorted(VALID_PULL_SOURCES)} or a local JSONL path)."
            )
        source_low = raw_source.lower()
        if source_low in ("jsonl", "file"):
            src_path = str(sanitized.get("source_path") or "").strip()
            if not src_path:
                raise ActuatorRefusal("Uploaded JSONL source requires source_path.")
            cand = Path(src_path).expanduser()
            if not cand.is_file():
                raise ActuatorRefusal(
                    f"source_path {src_path!r} is not a file this server can read."
                )
            sanitized["source"] = str(cand.resolve())
            sanitized.pop("source_path", None)
        elif source_low not in VALID_PULL_SOURCES and not Path(raw_source).expanduser().is_file():
            # Allow connector/HTTP URLs only if they have no embedded credentials, query, or fragment.
            try:
                parsed_src = urlsplit(raw_source)
            except ValueError:
                raise ActuatorRefusal("source URL is malformed.") from None
            if (
                parsed_src.username is not None
                or parsed_src.password is not None
                or "@" in parsed_src.netloc
            ):
                raise ActuatorRefusal(
                    "Embedded credentials in source URL are not allowed; send tokens separately."
                )
            if parsed_src.query or parsed_src.fragment or "?" in raw_source or "#" in raw_source:
                raise ActuatorRefusal("Query strings and fragments are not allowed in source URL.")
            if parsed_src.scheme.lower() not in (
                "sitrep",
                "sitrep+http",
                "sitrep+https",
                "http",
                "https",
            ):
                raise ActuatorRefusal(
                    (
                        f"Unknown trace source {raw_source!r}; choose one of "
                        f"{sorted(VALID_PULL_SOURCES)}."
                    )
                )

        host = sanitized.get("host")
        if host is not None:
            if not isinstance(host, str) or not host.strip():
                sanitized.pop("host", None)
            else:
                host_str = host.strip()
                try:
                    parsed_host = urlsplit(host_str)
                except ValueError:
                    raise ActuatorRefusal("host URL is malformed.") from None
                if (
                    parsed_host.username is not None
                    or parsed_host.password is not None
                    or "@" in parsed_host.netloc
                ):
                    raise ActuatorRefusal(
                        (
                            "Embedded credentials in host URL are not allowed; pass tokens "
                            "in credential fields."
                        )
                    )
                if parsed_host.query or parsed_host.fragment or "?" in host_str or "#" in host_str:
                    raise ActuatorRefusal(
                        "Query strings and fragments are not allowed in host URL."
                    )
                if parsed_host.scheme.lower() not in ("http", "https") or not parsed_host.hostname:
                    raise ActuatorRefusal("host must be a valid http:// or https:// URL.")
                sanitized["host"] = host_str

        for bool_field in (
            "allow_insecure_http",
            "allow_private_lan",
            "no_redact_pii",
            "keep_reasoning_blobs",
            "has_feedback",
        ):
            if bool_field in sanitized and sanitized[bool_field] is not None:
                if not isinstance(sanitized[bool_field], bool):
                    raise ActuatorRefusal(f"{bool_field} must be a boolean.")

        raw_shape = str(sanitized.get("shape") or "sft").strip().lower()
        if raw_shape not in VALID_PULL_SHAPES:
            raise ActuatorRefusal(f"shape {raw_shape!r} is not one of {sorted(VALID_PULL_SHAPES)}.")
        sanitized["shape"] = raw_shape

        limit = sanitized.get("limit")
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ActuatorRefusal("limit must be a positive integer.")

        tags = sanitized.get("tag")
        if isinstance(tags, str):
            split_tags = [t.strip() for t in tags.split(",") if t.strip()]
            if split_tags:
                sanitized["tag"] = split_tags
            else:
                sanitized.pop("tag", None)
        elif isinstance(tags, list):
            clean_tags = [str(t).strip() for t in tags if str(t).strip()]
            if clean_tags:
                sanitized["tag"] = clean_tags
            else:
                sanitized.pop("tag", None)

        sanitized["kind"] = "corpus-pull"
    except ActuatorRefusal as exc:
        raise ActuatorRefusal(
            sanitize_secret_text(str(exc), secret_values),
            code=exc.code,
            facts=exc.facts,
            remedies=exc.remedies,
        ) from None

    return sanitized, creds
