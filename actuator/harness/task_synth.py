"""Local operational trace synthesizer for 4-control verified Harbor tasks.

Clean-room Apache-2.0 stdlib implementation inspired by the local-Docker
``trajectory_to_env`` session-adapter/virtual-FS-replay and TaskSmith anti-cheat
mutant-kill mechanics documented in ``huggingface/Repo2RLEnv@6073217`` — with zero
dependency on ``repo2rlenv``, zero cloud sandbox lock-in, and zero top-level
``torch``, ``harbor``, ``openenv``, or ``atif_scan`` imports.

Emits Harbor task bundles compatible with Actuator's hardened single-container
verifier contract (:func:`actuator.harness.hygiene.audit_task_static` and
:func:`actuator.adapters.trl.harbor_openenv.sanitize_compose_and_task`):

- ``network_mode = "no-network"`` across ``[environment]``, ``[agent]``, and
  ``[verifier]`` (never ``allow_internet = true``, never ``[verifier.environment]``).
- Pre-write secret/PII and developer home-path scrubbing, plus optional
  ``atif-scan`` quarantine gating before any task files are emitted.
- 4-control verifier hygiene (``reference``, ``noop``, ``wrong``, ``alt_valid``)
  combined with AST anti-cheat auditing and Python AST mutant kill-rate checks.
"""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from actuator.adapters.trl.harbor_openenv import _refuse_container_runs, write_secure_json
from actuator.errors import ActuatorRefusal
from actuator.eval.providers import mask_pii_and_secrets
from actuator.harness.hygiene import (
    SCORE_TOLERANCE,
    ControlRunner,
    _run_native_batch,
    audit_task_static,
    evaluate_control_scores,
    run_verifier_hygiene,
    task_has_alt_valid,
    task_has_reference,
)
from actuator.harness.hygiene_cache import ControlResult
from actuator.harness.qualify import (
    DEFAULT_FRONTIER_TARGET_PASS_RATE,
    FrontierTaskScore,
    compute_task_novelty,
    frontier_difficulty_score,
    score_frontier_task,
)

TASK_SYNTH_SCHEMA = "actuator.task-synth/v1"
SUPPORTED_FAMILIES: tuple[str, ...] = ("repair", "build", "extend")
VERIFY_MODES: tuple[str, ...] = ("static", "local_python", "docker")

__all__ = [
    "DEFAULT_FRONTIER_TARGET_PASS_RATE",
    "SUPPORTED_FAMILIES",
    "TASK_SYNTH_SCHEMA",
    "VERIFY_MODES",
    "FrontierTaskScore",
    "TaskSynthConfig",
    "TaskSynthReport",
    "TaskVerificationResult",
    "audit_synthesized_verifier",
    "compute_task_novelty",
    "frontier_difficulty_score",
    "generate_python_mutants",
    "parse_operational_traces",
    "score_frontier_task",
    "score_synthesized_tasks",
    "synthesize_tasks",
    "verify_synthesized_task",
]

# ---------------------------------------------------------------------------
# Public Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSynthConfig:
    """Configuration for operational-trace-to-Harbor task synthesis."""

    traces_path: Path
    out_dir: Path
    families: tuple[str, ...] = ("repair", "build", "extend")
    verify_mode: str = "static"
    min_mutant_kill_rate: float = 0.5
    base_image: str = "python:3.12-slim"
    max_tasks: int | None = None
    require_atif_scan: bool = False
    enable_atif_scan: bool = True
    allow_task_env: tuple[str, ...] = ()
    verifier_timeout_sec: float = 60.0
    agent_timeout_sec: float = 300.0
    cpus: int = 1
    memory_mb: int = 2048
    max_mutants: int = 12


@dataclass(frozen=True)
class TaskVerificationResult:
    """Verification verdict for one synthesized Harbor task bundle."""

    task_id: str
    task_dir: Path
    family: str
    source_trace: str
    passed: bool
    verify_mode: str
    static_issues: tuple[str, ...] = ()
    verifier_audit_issues: tuple[str, ...] = ()
    reference_score: float | None = None
    noop_score: float | None = None
    wrong_score: float | None = None
    alt_valid_score: float | None = None
    mutants_total: int = 0
    mutants_killed: int = 0
    mutant_kill_rate: float | None = None
    reason: str = ""
    frontier_score: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_dir": str(self.task_dir),
            "family": self.family,
            "source_trace": self.source_trace,
            "passed": self.passed,
            "verify_mode": self.verify_mode,
            "static_issues": list(self.static_issues),
            "verifier_audit_issues": list(self.verifier_audit_issues),
            "reference_score": self.reference_score,
            "noop_score": self.noop_score,
            "wrong_score": self.wrong_score,
            "alt_valid_score": self.alt_valid_score,
            "mutants_total": self.mutants_total,
            "mutants_killed": self.mutants_killed,
            "mutant_kill_rate": (
                round(self.mutant_kill_rate, 4) if self.mutant_kill_rate is not None else None
            ),
            "reason": self.reason,
            **({"frontier_score": dict(self.frontier_score)} if self.frontier_score is not None else {}),
        }


@dataclass(frozen=True)
class TaskSynthReport:
    """Summary manifest produced by :func:`synthesize_tasks`."""

    schema_version: str
    traces_path: str
    out_dir: str
    verify_mode: str
    traces_read: int
    traces_quarantined: int
    candidates_built: int
    passed_task_ids: tuple[str, ...]
    quarantined_tasks: tuple[TaskVerificationResult, ...]
    results: tuple[TaskVerificationResult, ...]
    manifest_path: str
    tasks_dir: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "traces_path": self.traces_path,
            "out_dir": self.out_dir,
            "verify_mode": self.verify_mode,
            "traces_read": self.traces_read,
            "traces_quarantined": self.traces_quarantined,
            "candidates_built": self.candidates_built,
            "passed_count": len(self.passed_task_ids),
            "quarantined_count": len(self.quarantined_tasks),
            "passed_task_ids": list(self.passed_task_ids),
            "quarantined_tasks": [q.to_dict() for q in self.quarantined_tasks],
            "results": [r.to_dict() for r in self.results],
            "manifest_path": self.manifest_path,
            "tasks_dir": self.tasks_dir,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# Pre-Write Scrubbing & Optional atif-scan Gate
# ---------------------------------------------------------------------------

_DEV_HOME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/[U]sers/[^/\s\"'`,;:\]\)]+"),
    re.compile(r"/[h]ome/[^/\s\"'`,;:\]\)]+"),
    re.compile(r"[A-Za-z]:\\{1,2}[U]sers\\{1,2}[^\\\s\"'`,;:\]\)]+"),
)
_WINDOWS_DRIVE_RE = re.compile(r"[A-Za-z]:\\{1,2}")
_HOMEBREW_RE = re.compile(r"/opt/homebrew/")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_BASE_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@:-]*$")
_PAYLOAD_BASE64_LINE_RE = re.compile(
    r"""^PAYLOAD_BASE64=(?:"([A-Za-z0-9+/=]+)"|'([A-Za-z0-9+/=]+)')$""",
    re.MULTILINE,
)
_EXIT_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:exit\s+code|returncode|exit_code)\s*[:=]\s*(-?\d+)", re.IGNORECASE),
    re.compile(r"process\s+exited\s+with\s+code\s+(-?\d+)", re.IGNORECASE),
)
_TEST_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:pytest|py\.test|python3?\s+-m\s+(?:pytest|unittest)|unittest|nosetests|tox)\b"
    r"|python3?\s+(?:[^\s;&|]*/)?(?:test_[^\s;&|]+\.py|[^\s;&|]+_test\.py)\b",
    re.IGNORECASE,
)
_PYTEST_FAIL_RE = re.compile(
    r"\b\d+\s+failed\b|\bFAILED\b|ERROR collecting|AssertionError|Traceback \(most recent call last\)"
)
_PYTEST_PASS_RE = re.compile(r"\b(\d+)\s+passed\b")
_PYTEST_NO_TESTS_RE = re.compile(r"\bno tests ran\b|\bcollected 0 items\b", re.IGNORECASE)
_UNITTEST_OK_RE = re.compile(r"Ran\s+(\d+)\s+tests?\b.*\bOK\b", re.DOTALL)
_UNITTEST_FAIL_RE = re.compile(r"\bFAILED\s*\(")
_ATIF_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _scrub_text(text: str, *, scrub_homebrew: bool = False) -> str:
    """Redact secrets, PII, and developer home-directory prefixes."""
    if not text:
        return text
    cleaned, _ = mask_pii_and_secrets(text)
    for pat in _DEV_HOME_PATTERNS:
        cleaned = pat.sub("/workspace", cleaned)
    if scrub_homebrew:
        cleaned = _HOMEBREW_RE.sub("/usr/local/", cleaned)
        cleaned = _WINDOWS_DRIVE_RE.sub("/workspace/", cleaned)
    return cleaned


def _slugify(raw: str, *, max_len: int = 36) -> str:
    slug = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    if not slug:
        slug = "trace"
    return slug[:max_len].rstrip("-") or "trace"


def _stable_source_trace(file_name: str, session_key: str) -> str:
    raw = f"{file_name}::{session_key}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    stem = _slugify(Path(file_name).stem, max_len=24)
    if session_key and session_key != Path(file_name).stem:
        sess = _slugify(session_key, max_len=16)
        return f"{stem}-{sess}-{digest}"
    return f"{stem}-{digest}"


def _validate_base_image(base_image: Any) -> str:
    """Validate an OCI image reference to prevent Dockerfile instruction injection."""
    if not isinstance(base_image, str):
        raise ActuatorRefusal(
            f"Invalid base_image {base_image!r}: must be a non-empty OCI image reference.",
            code="invalid_config",
        )
    if (
        not base_image
        or len(base_image) > 255
        or ".." in base_image
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in base_image)
        or not _BASE_IMAGE_RE.fullmatch(base_image)
    ):
        raise ActuatorRefusal(
            f"Invalid base_image {base_image!r}: must match ^[A-Za-z0-9][A-Za-z0-9._/@:-]*$, "
            "be at most 255 characters, and contain no whitespace, control characters, or '..'.",
            code="invalid_config",
        )
    return base_image


def _synthesize_atif_from_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Build a clean synthesized ATIF-v1.7 document from normalized prompt and events."""
    steps: list[dict[str, Any]] = []
    step_id = 1
    prompt = str(trace.get("user_prompt") or "")
    if prompt:
        steps.append({"step_id": step_id, "source": "user", "message": prompt})
        step_id += 1

    for idx, ev in enumerate(trace.get("events") or (), start=1):
        if not isinstance(ev, Mapping):
            continue
        kind = str(ev.get("kind") or "")
        call_id = f"call-{idx}"
        if kind == "bash":
            fn_name = "bash"
            args: dict[str, Any] = {"command": str(ev.get("command") or "")}
            obs_text = str(ev.get("output") or "")
        elif kind == "write":
            fn_name = "write_file"
            args = {"path": str(ev.get("path") or ""), "content": str(ev.get("content") or "")}
            obs_text = "ok"
        elif kind == "edit":
            fn_name = "edit_file"
            args = {
                "path": str(ev.get("path") or ""),
                "old_str": str(ev.get("old_str") or ""),
                "new_str": str(ev.get("new_str") or ""),
            }
            obs_text = "ok"
        elif kind == "delete":
            fn_name = "delete_file"
            args = {"path": str(ev.get("path") or "")}
            obs_text = "ok"
        else:
            continue
        steps.append(
            {
                "step_id": step_id,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "tool_call_id": call_id,
                        "function_name": fn_name,
                        "arguments": args,
                    }
                ],
                "observation": {"results": [{"source_call_id": call_id, "content": obs_text}]},
            }
        )
        step_id += 1

    session_id = str(trace.get("source_trace") or "synth-session")
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": session_id,
        "agent": {"name": str(trace.get("format") or "agent"), "version": "0.0.0"},
        "steps": steps,
    }


def _build_atif_from_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Build an ATIF document for optional ``atif-scan`` auditing, preferring ``raw_atif``."""
    raw_atif = trace.get("raw_atif")
    if isinstance(raw_atif, Mapping) and str(raw_atif.get("schema_version", "")).upper().startswith(
        "ATIF"
    ):
        return dict(raw_atif)
    return _synthesize_atif_from_trace(trace)


def _scan_trace_with_atif_scan(
    trace: Mapping[str, Any], *, require_atif_scan: bool, enable_atif_scan: bool
) -> tuple[bool, str]:
    """Run optional ``atif-scan`` on ``trace``. Returns ``(safe, reason)``."""
    if not enable_atif_scan and not require_atif_scan:
        return True, ""
    if importlib.util.find_spec("atif_scan") is None:
        if require_atif_scan:
            raise ActuatorRefusal(
                "Task synthesis requires atif-scan (require_atif_scan=True), but the atif_scan "
                "package is not installed. Install it or set require_atif_scan=False.",
                code="atif_scan_unavailable",
            )
        return True, ""

    try:
        import atif_scan
    except ImportError:
        if require_atif_scan:
            raise ActuatorRefusal(
                "Task synthesis requires atif-scan (require_atif_scan=True), but importing "
                "atif_scan failed.",
                code="atif_scan_unavailable",
            ) from None
        return True, ""

    raw_atif = trace.get("raw_atif")
    has_raw_atif = isinstance(raw_atif, Mapping) and str(
        raw_atif.get("schema_version", "")
    ).upper().startswith("ATIF")
    record = _build_atif_from_trace(trace)
    try:
        engine = atif_scan.Engine(atif_scan.builtin_detectors())
        try:
            parsed = atif_scan.parse_trace(record)
        except Exception:
            if not has_raw_atif:
                raise
            parsed = atif_scan.parse_trace(_synthesize_atif_from_trace(trace))
        source_trace = str(trace.get("source_trace") or "")
        task_label = source_trace if _ATIF_ID_RE.fullmatch(source_trace) else None
        assessments = engine.evaluate(parsed, atif_scan.Context(task=task_label))
        threshold = atif_scan.Severity.HIGH
    except Exception as exc:  # noqa: BLE001
        return False, f"atif-scan error: {exc}"

    flagged: list[str] = []
    for assessment in assessments:
        if not getattr(assessment, "counts", False):
            continue
        spec = getattr(assessment, "spec", None)
        if spec is None:
            continue
        if spec.severity >= threshold:
            flagged.append(str(spec.id))
    if flagged:
        return False, "atif-scan flagged trace: " + ", ".join(sorted(set(flagged)))
    return True, ""


# ---------------------------------------------------------------------------
# Multi-Format Operational Trace Parser
# ---------------------------------------------------------------------------


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                btype = str(item.get("type") or "").lower()
                if btype in ("", "text", "input_text", "output_text"):
                    val = item.get("text")
                    if isinstance(val, str):
                        parts.append(val)
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        for key in ("text", "output", "stdout", "content"):
            val = content.get(key)
            if isinstance(val, str):
                return val
    return ""


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{"):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, Mapping):
                    return dict(loaded)
            except ValueError:
                pass
    return {}


def _extract_exit_code(
    raw_output: Any,
    *,
    explicit_exit_code: int | None = None,
    is_error: bool | None = None,
) -> tuple[str, int | None]:
    exit_code = explicit_exit_code
    text = ""
    if isinstance(raw_output, Mapping):
        meta = raw_output.get("metadata")
        if exit_code is None and isinstance(meta, Mapping):
            val = meta.get("exit_code", meta.get("exitCode", meta.get("returncode")))
            if isinstance(val, int) and not isinstance(val, bool):
                exit_code = val
        if exit_code is None:
            val = raw_output.get("exit_code", raw_output.get("exitCode", raw_output.get("returncode")))
            if isinstance(val, int) and not isinstance(val, bool):
                exit_code = val
        text = _extract_text(raw_output)
    elif isinstance(raw_output, str):
        stripped = raw_output.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            parsed = _parse_json_obj(stripped)
            if parsed and any(k in parsed for k in ("output", "stdout", "metadata", "exit_code")):
                return _extract_exit_code(
                    parsed, explicit_exit_code=exit_code, is_error=is_error
                )
        text = raw_output
    elif raw_output is not None:
        text = _extract_text(raw_output)

    if exit_code is None and text:
        for pat in _EXIT_CODE_PATTERNS:
            m = pat.search(text)
            if m:
                try:
                    exit_code = int(m.group(1))
                    break
                except ValueError:
                    pass
    if exit_code is None and is_error is True:
        exit_code = 1
    return text, exit_code


def _infer_test_signals(
    command: str, output: str, exit_code: int | None
) -> tuple[bool, int | None, bool | None]:
    is_test = bool(_TEST_CMD_RE.search(command))
    if not is_test:
        return False, exit_code, None

    if _PYTEST_NO_TESTS_RE.search(output):
        return True, exit_code if exit_code is not None else 5, False

    if exit_code is not None:
        return True, exit_code, exit_code == 0

    if _PYTEST_FAIL_RE.search(output) or _UNITTEST_FAIL_RE.search(output):
        return True, 1, False
    if _PYTEST_PASS_RE.search(output) or _UNITTEST_OK_RE.search(output):
        return True, 0, True
    return True, None, None


def _normalize_bash_command(raw_cmd: Any) -> str:
    if isinstance(raw_cmd, str):
        return raw_cmd.strip()
    if isinstance(raw_cmd, Sequence) and not isinstance(raw_cmd, (bytes, bytearray)):
        parts = [str(p) for p in raw_cmd]
        if len(parts) >= 3 and parts[0] in ("bash", "/bin/bash", "sh", "/bin/sh", "zsh") and parts[1] in ("-c", "-lc"):
            return parts[2].strip()
        return " ".join(parts).strip()
    return ""


def _parse_apply_patch(patch_text: str) -> list[dict[str, Any]]:
    """Parse Codex ``apply_patch`` blocks into ordered write/edit/delete events."""
    events: list[dict[str, Any]] = []
    lines = patch_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("*** Add File:"):
            path = line.split(":", 1)[1].strip()
            i += 1
            body: list[str] = []
            while i < len(lines) and not lines[i].startswith("*** "):
                body.append(lines[i].removeprefix("+"))
                i += 1
            events.append(
                _make_event(kind="write", path=path, content="\n".join(body) + ("\n" if body else ""))
            )
        elif line.startswith("*** Delete File:"):
            path = line.split(":", 1)[1].strip()
            events.append(_make_event(kind="delete", path=path))
            i += 1
        elif line.startswith("*** Update File:"):
            path = line.split(":", 1)[1].strip()
            i += 1
            old_lines: list[str] = []
            new_lines: list[str] = []

            def _flush_hunk(
                target_path: str = path,
                old_buf: list[str] = old_lines,
                new_buf: list[str] = new_lines,
            ) -> None:
                if old_buf or new_buf:
                    events.append(
                        _make_event(
                            kind="edit",
                            path=target_path,
                            old_str="\n".join(old_buf),
                            new_str="\n".join(new_buf),
                        )
                    )
                    old_buf.clear()
                    new_buf.clear()

            while i < len(lines) and not lines[i].startswith("*** "):
                cur = lines[i]
                if cur.startswith("@@"):
                    _flush_hunk()
                elif cur.startswith("-"):
                    old_lines.append(cur[1:])
                elif cur.startswith("+"):
                    new_lines.append(cur[1:])
                elif cur.startswith(" "):
                    old_lines.append(cur[1:])
                    new_lines.append(cur[1:])
                i += 1
            _flush_hunk()
        else:
            i += 1
    return events


def _make_event(
    *,
    kind: str,
    path: str | None = None,
    content: str | None = None,
    old_str: str | None = None,
    new_str: str | None = None,
    command: str | None = None,
    output: str | None = None,
    exit_code: int | None = None,
    is_test: bool = False,
    test_passed: bool | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": path,
        "content": content,
        "old_str": old_str,
        "new_str": new_str,
        "command": command,
        "output": output,
        "exit_code": exit_code,
        "is_test": is_test,
        "test_passed": test_passed,
    }


def _tool_call_to_events(
    tool_name: str,
    raw_args: Any,
    raw_result: Any,
    *,
    explicit_exit_code: int | None = None,
    is_error: bool | None = None,
    initial_files: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Normalize a single tool call + result across Claude Code / Codex / pi / ATIF / OpenAI."""
    lname = tool_name.strip().lower()
    args = _parse_json_obj(raw_args)
    if not args and isinstance(raw_args, str) and lname in ("apply_patch", "patch"):
        return _parse_apply_patch(raw_args)

    # Read-only file reads can seed initial workspace files before edits occur.
    if lname in ("read", "read_file", "view_file", "cat", "file_read"):
        path = str(args.get("file_path") or args.get("path") or "").strip()
        if path and initial_files is not None and not is_error:
            norm = _normalize_workspace_path(path)
            content_text = _extract_text(raw_result)
            if norm and content_text and norm not in initial_files:
                initial_files[norm] = content_text
        return []

    if lname in ("apply_patch", "patch"):
        patch_text = str(args.get("patch") or args.get("input") or args.get("diff") or "")
        if not patch_text and isinstance(raw_args, str):
            patch_text = raw_args
        return _parse_apply_patch(patch_text)

    if lname in ("write", "write_file", "create_file", "file_write", "write_to_file", "save_file"):
        path = str(args.get("file_path") or args.get("path") or args.get("target_file") or "").strip()
        content = args.get("content")
        if content is None:
            content = args.get("file_text", args.get("text"))
        if path and isinstance(content, str):
            return [_make_event(kind="write", path=path, content=content)]
        return []

    if lname in ("multiedit", "multi_edit"):
        path = str(args.get("file_path") or args.get("path") or "").strip()
        edits = args.get("edits")
        out: list[dict[str, Any]] = []
        if path and isinstance(edits, list):
            for ed in edits:
                if not isinstance(ed, Mapping):
                    continue
                old_s = ed.get("old_string", ed.get("old_str", ed.get("oldText")))
                new_s = ed.get("new_string", ed.get("new_str", ed.get("newText")))
                if isinstance(old_s, str) and isinstance(new_s, str):
                    out.append(_make_event(kind="edit", path=path, old_str=old_s, new_str=new_s))
        return out

    if lname in (
        "edit",
        "edit_file",
        "str_replace",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "file_edit",
        "replace_file_content",
    ):
        path = str(args.get("file_path") or args.get("path") or args.get("target_file") or "").strip()
        subcmd = str(args.get("command") or "").strip().lower()
        if subcmd == "create":
            file_text = args.get("file_text", args.get("content"))
            if path and isinstance(file_text, str):
                return [_make_event(kind="write", path=path, content=file_text)]
            return []
        old_s = args.get(
            "old_string",
            args.get("old_str", args.get("oldText", args.get("target_content"))),
        )
        new_s = args.get(
            "new_string",
            args.get("new_str", args.get("newText", args.get("replacement_content"))),
        )
        if path and isinstance(old_s, str) and isinstance(new_s, str):
            return [_make_event(kind="edit", path=path, old_str=old_s, new_str=new_s)]
        return []

    if lname in ("delete", "delete_file", "remove_file", "rm"):
        path = str(args.get("file_path") or args.get("path") or "").strip()
        if path:
            return [_make_event(kind="delete", path=path)]
        return []

    if lname in (
        "bash",
        "shell",
        "shell_command",
        "exec_command",
        "run_command",
        "execute_command",
        "terminal",
        "run_shell_command",
        "local_shell_call",
    ):
        raw_cmd = args.get("command", args.get("cmd", args.get("script")))
        cmd = _normalize_bash_command(raw_cmd)
        if not cmd:
            return []
        output_text, exit_code = _extract_exit_code(
            raw_result, explicit_exit_code=explicit_exit_code, is_error=is_error
        )
        is_test, inferred_code, test_passed = _infer_test_signals(cmd, output_text, exit_code)
        return [
            _make_event(
                kind="bash",
                command=cmd,
                output=output_text,
                exit_code=inferred_code,
                is_test=is_test,
                test_passed=test_passed,
            )
        ]

    return []


def _parse_atif_doc(doc: Mapping[str, Any], file_name: str, idx: int = 0) -> dict[str, Any]:
    session_id = str(doc.get("session_id") or f"{Path(file_name).stem}-{idx}")
    steps = doc.get("steps")
    user_prompt = ""
    events: list[dict[str, Any]] = []
    initial_files: dict[str, str] = {}

    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            source = str(step.get("source") or "").strip().lower()
            if source in ("user", "human") and not user_prompt:
                user_prompt = _extract_text(step.get("message")).strip()
            tcalls = step.get("tool_calls")
            obs = step.get("observation")
            obs_results = obs.get("results") if isinstance(obs, Mapping) else []
            by_id: dict[str, Any] = {}
            pos_results: list[Any] = []
            if isinstance(obs_results, list):
                for r in obs_results:
                    if isinstance(r, Mapping):
                        cid = r.get("source_call_id") or r.get("tool_call_id")
                        if cid:
                            by_id[str(cid)] = r.get("content", r)
                        pos_results.append(r.get("content", r))
            if isinstance(tcalls, list):
                for c_idx, tc in enumerate(tcalls):
                    if not isinstance(tc, Mapping):
                        continue
                    fname = str(tc.get("function_name") or tc.get("name") or "")
                    cid = str(tc.get("tool_call_id") or tc.get("id") or "")
                    result = by_id.get(cid)
                    if result is None and c_idx < len(pos_results):
                        result = pos_results[c_idx]
                    events.extend(
                        _tool_call_to_events(
                            fname,
                            tc.get("arguments", tc.get("input", {})),
                            result,
                            initial_files=initial_files,
                        )
                    )

    return {
        "source_trace": _stable_source_trace(file_name, session_id),
        "format": "atif",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": initial_files,
        "raw_atif": dict(doc),
    }


def _parse_generic_messages_doc(
    doc: Mapping[str, Any], file_name: str, idx: int = 0
) -> dict[str, Any]:
    session_id = str(
        doc.get("session_id")
        or doc.get("sessionId")
        or doc.get("id")
        or doc.get("trace_id")
        or f"{Path(file_name).stem}-{idx}"
    )
    messages = doc.get("messages")
    if not isinstance(messages, list):
        messages = doc.get("conversation") or doc.get("turns") or []

    user_prompt = ""
    pending_calls: list[tuple[str, str, Any]] = []  # (call_id, name, args)
    call_results: dict[str, tuple[Any, bool | None, int | None]] = {}
    initial_files: dict[str, str] = {}

    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = msg.get("content")
        if role in ("user", "human"):
            if isinstance(content, list):
                text_bits: list[str] = []
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") == "tool_result":
                        cid = str(blk.get("tool_use_id") or blk.get("id") or "")
                        if cid:
                            call_results[cid] = (
                                blk.get("content"),
                                bool(blk.get("is_error")) if "is_error" in blk else None,
                                None,
                            )
                    else:
                        t = _extract_text(blk).strip()
                        if t:
                            text_bits.append(t)
                if not user_prompt and text_bits:
                    user_prompt = "\n".join(text_bits)
            elif not user_prompt:
                t = _extract_text(content).strip()
                if t:
                    user_prompt = t
        elif role in ("assistant", "model"):
            # OpenAI style tool_calls
            for tc in msg.get("tool_calls") or ():
                if not isinstance(tc, Mapping):
                    continue
                cid = str(tc.get("id") or f"call-{len(pending_calls)}")
                fn = tc.get("function")
                if isinstance(fn, Mapping):
                    pending_calls.append((cid, str(fn.get("name") or ""), fn.get("arguments", {})))
                elif tc.get("name"):
                    pending_calls.append((cid, str(tc.get("name") or ""), tc.get("arguments", {})))
            # Anthropic style tool_use blocks
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") in ("tool_use", "toolCall"):
                        cid = str(blk.get("id") or f"call-{len(pending_calls)}")
                        pending_calls.append(
                            (
                                cid,
                                str(blk.get("name") or ""),
                                blk.get("input", blk.get("arguments", {})),
                            )
                        )
        elif role in ("tool", "function", "toolresult"):
            cid = str(msg.get("tool_call_id") or msg.get("toolCallId") or msg.get("id") or "")
            exit_c = msg.get("exit_code")
            if exit_c is None and isinstance(msg.get("details"), Mapping):
                exit_c = msg["details"].get("exitCode", msg["details"].get("exit_code"))
            is_err = bool(msg["isError"]) if "isError" in msg else (bool(msg["is_error"]) if "is_error" in msg else None)
            if cid:
                call_results[cid] = (
                    content,
                    is_err,
                    exit_c if isinstance(exit_c, int) and not isinstance(exit_c, bool) else None,
                )

    events: list[dict[str, Any]] = []
    for cid, name, raw_args in pending_calls:
        res_val, is_err, exit_c = call_results.get(cid, (None, None, None))
        events.extend(
            _tool_call_to_events(
                name,
                raw_args,
                res_val,
                explicit_exit_code=exit_c,
                is_error=is_err,
                initial_files=initial_files,
            )
        )

    return {
        "source_trace": _stable_source_trace(file_name, session_id),
        "format": "generic",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": initial_files,
        "raw_atif": None,
    }


def _detect_jsonl_stream_format(records: Sequence[Mapping[str, Any]]) -> str:
    for rec in records:
        rtype = str(rec.get("type") or "")
        if rtype == "response_item" or "payload" in rec or rtype in (
            "function_call",
            "function_call_output",
            "custom_tool_call",
            "custom_tool_call_output",
        ):
            return "codex"
        if rtype == "session":
            return "pi"
        msg = rec.get("message")
        if isinstance(msg, Mapping):
            if "toolCalls" in msg or msg.get("role") == "toolResult":
                return "pi"
            if rtype in ("user", "assistant"):
                return "claude_code"
    return "claude_code"


def _parse_claude_code_session(
    records: Sequence[Mapping[str, Any]], file_name: str, session_key: str
) -> dict[str, Any]:
    user_prompt = ""
    pending_calls: list[tuple[str, str, Any]] = []
    call_results: dict[str, tuple[Any, bool | None]] = {}
    initial_files: dict[str, str] = {}

    for rec in records:
        rtype = str(rec.get("type") or "").strip().lower()
        msg = rec.get("message")
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or rtype).strip().lower()
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str) and not user_prompt and content.strip():
                user_prompt = content.strip()
            elif isinstance(content, list):
                text_parts: list[str] = []
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") == "tool_result":
                        cid = str(blk.get("tool_use_id") or "")
                        if cid:
                            call_results[cid] = (
                                blk.get("content"),
                                bool(blk.get("is_error")) if "is_error" in blk else None,
                            )
                    else:
                        t = _extract_text(blk).strip()
                        if t:
                            text_parts.append(t)
                if not user_prompt and text_parts:
                    user_prompt = "\n".join(text_parts)
        elif role == "assistant" and isinstance(content, list):
            for blk in content:
                if isinstance(blk, Mapping) and str(blk.get("type") or "") == "tool_use":
                    cid = str(blk.get("id") or f"call-{len(pending_calls)}")
                    pending_calls.append((cid, str(blk.get("name") or ""), blk.get("input", {})))

    events: list[dict[str, Any]] = []
    for cid, name, raw_args in pending_calls:
        res_val, is_err = call_results.get(cid, (None, None))
        events.extend(
            _tool_call_to_events(
                name,
                raw_args,
                res_val,
                is_error=is_err,
                initial_files=initial_files,
            )
        )

    return {
        "source_trace": _stable_source_trace(file_name, session_key),
        "format": "claude_code",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": initial_files,
        "raw_atif": None,
    }


def _parse_codex_session(
    records: Sequence[Mapping[str, Any]], file_name: str, session_key: str
) -> dict[str, Any]:
    user_prompt = ""
    pending_calls: list[tuple[str, str, Any]] = []
    call_results: dict[str, Any] = {}
    initial_files: dict[str, str] = {}

    for rec in records:
        payload = rec.get("payload") if rec.get("type") == "response_item" and isinstance(rec.get("payload"), Mapping) else rec
        ptype = str(payload.get("type") or "").strip().lower()
        if ptype == "message" and str(payload.get("role") or "").strip().lower() == "user":
            if not user_prompt:
                t = _extract_text(payload.get("content")).strip()
                if t:
                    user_prompt = t
        elif ptype in ("function_call", "custom_tool_call", "local_shell_call"):
            cid = str(payload.get("call_id") or payload.get("id") or f"call-{len(pending_calls)}")
            name = str(payload.get("name") or ("local_shell_call" if ptype == "local_shell_call" else ""))
            raw_args = payload.get("arguments", payload.get("input", payload.get("action", {})))
            pending_calls.append((cid, name, raw_args))
        elif ptype in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            cid = str(payload.get("call_id") or payload.get("id") or "")
            if cid:
                call_results[cid] = payload.get("output", payload)

    events: list[dict[str, Any]] = []
    for cid, name, raw_args in pending_calls:
        res_val = call_results.get(cid)
        events.extend(
            _tool_call_to_events(
                name,
                raw_args,
                res_val,
                initial_files=initial_files,
            )
        )

    return {
        "source_trace": _stable_source_trace(file_name, session_key),
        "format": "codex",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": initial_files,
        "raw_atif": None,
    }


def _parse_pi_session(
    records: Sequence[Mapping[str, Any]], file_name: str, session_key: str
) -> dict[str, Any]:
    user_prompt = ""
    pending_calls: list[tuple[str, str, Any]] = []
    call_results: dict[str, tuple[Any, bool | None, int | None]] = {}
    initial_files: dict[str, str] = {}

    for rec in records:
        msg = rec.get("message") if isinstance(rec.get("message"), Mapping) else rec
        role = str(msg.get("role") or "").strip()
        if role == "user":
            if not user_prompt:
                t = _extract_text(msg.get("content")).strip()
                if t:
                    user_prompt = t
        elif role == "assistant":
            tcalls = msg.get("toolCalls")
            if isinstance(tcalls, list):
                for tc in tcalls:
                    if not isinstance(tc, Mapping):
                        continue
                    cid = str(tc.get("id") or f"call-{len(pending_calls)}")
                    pending_calls.append(
                        (cid, str(tc.get("name") or ""), tc.get("arguments", tc.get("input", {})))
                    )
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") in ("toolCall", "tool_use"):
                        cid = str(blk.get("id") or f"call-{len(pending_calls)}")
                        pending_calls.append(
                            (
                                cid,
                                str(blk.get("name") or ""),
                                blk.get("arguments", blk.get("input", {})),
                            )
                        )
        elif role in ("toolResult", "tool"):
            cid = str(msg.get("toolCallId") or msg.get("tool_call_id") or "")
            is_err = bool(msg["isError"]) if "isError" in msg else (bool(msg["is_error"]) if "is_error" in msg else None)
            details = msg.get("details")
            exit_c = None
            if isinstance(details, Mapping):
                val = details.get("exitCode", details.get("exit_code"))
                if isinstance(val, int) and not isinstance(val, bool):
                    exit_c = val
            if cid:
                call_results[cid] = (msg.get("content"), is_err, exit_c)

    events: list[dict[str, Any]] = []
    for cid, name, raw_args in pending_calls:
        res_val, is_err, exit_c = call_results.get(cid, (None, None, None))
        events.extend(
            _tool_call_to_events(
                name,
                raw_args,
                res_val,
                explicit_exit_code=exit_c,
                is_error=is_err,
                initial_files=initial_files,
            )
        )

    return {
        "source_trace": _stable_source_trace(file_name, session_key),
        "format": "pi",
        "user_prompt": user_prompt,
        "events": events,
        "initial_files": initial_files,
        "raw_atif": None,
    }


def _parse_single_trace_file(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return []
    if not text.strip():
        return []

    if path.suffix.lower() == ".json":
        try:
            doc = json.loads(text)
        except ValueError:
            return []
        if isinstance(doc, Mapping):
            if str(doc.get("schema_version") or "").upper().startswith("ATIF"):
                return [_parse_atif_doc(doc, path.name)]
            if any(k in doc for k in ("messages", "conversation", "turns")):
                return [_parse_generic_messages_doc(doc, path.name)]
            for key in ("traces", "sessions", "episodes", "items", "records"):
                wrapped = doc.get(key)
                if isinstance(wrapped, list):
                    out: list[dict[str, Any]] = []
                    for idx, item in enumerate(wrapped):
                        if not isinstance(item, Mapping):
                            continue
                        if str(item.get("schema_version") or "").upper().startswith("ATIF"):
                            out.append(_parse_atif_doc(item, path.name, idx))
                        elif any(k in item for k in ("messages", "conversation", "turns")):
                            out.append(_parse_generic_messages_doc(item, path.name, idx))
                    return out
            return []
        if isinstance(doc, list):
            out = []
            for idx, item in enumerate(doc):
                if not isinstance(item, Mapping):
                    continue
                if str(item.get("schema_version") or "").upper().startswith("ATIF"):
                    out.append(_parse_atif_doc(item, path.name, idx))
                elif any(k in item for k in ("messages", "conversation", "turns")):
                    out.append(_parse_generic_messages_doc(item, path.name, idx))
            return out
        return []

    # .jsonl file
    from actuator.data.jsonl import iter_jsonl_lines

    parsed_lines: list[dict[str, Any]] = []
    for raw_line in iter_jsonl_lines(text):
        line = raw_line.strip()
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, Mapping):
            parsed_lines.append(dict(obj))
    if not parsed_lines:
        return []

    # Per-line complete traces (ATIF or generic messages[] per line).
    if all(
        str(rec.get("schema_version") or "").upper().startswith("ATIF")
        or any(k in rec for k in ("messages", "conversation", "turns"))
        for rec in parsed_lines
    ):
        traces: list[dict[str, Any]] = []
        for idx, rec in enumerate(parsed_lines):
            if str(rec.get("schema_version") or "").upper().startswith("ATIF"):
                traces.append(_parse_atif_doc(rec, path.name, idx))
            else:
                traces.append(_parse_generic_messages_doc(rec, path.name, idx))
        return traces

    # Event-stream JSONL (Claude Code, Codex, or pi): group by session id if present.
    fmt = _detect_jsonl_stream_format(parsed_lines)
    default_sess = path.stem
    for rec in parsed_lines:
        if rec.get("type") == "session_meta" and isinstance(rec.get("payload"), Mapping):
            meta_id = rec["payload"].get("id")
            if meta_id:
                default_sess = str(meta_id)
                break
        if rec.get("type") == "session" and rec.get("id"):
            default_sess = str(rec["id"])
            break
        cand = rec.get("sessionId") or rec.get("session_id") or rec.get("conversation_id")
        if cand:
            default_sess = str(cand)
            break

    sessions: dict[str, list[dict[str, Any]]] = {}
    current_sess = default_sess
    for rec in parsed_lines:
        if rec.get("type") == "session" and rec.get("id"):
            current_sess = str(rec["id"])
        elif rec.get("type") == "session_meta" and isinstance(rec.get("payload"), Mapping) and rec["payload"].get("id"):
            current_sess = str(rec["payload"]["id"])
        sess_key = str(
            rec.get("sessionId")
            or rec.get("session_id")
            or rec.get("conversation_id")
            or current_sess
        )
        sessions.setdefault(sess_key, []).append(rec)

    out_traces: list[dict[str, Any]] = []
    for sess_key, recs in sessions.items():
        if fmt == "codex":
            out_traces.append(_parse_codex_session(recs, path.name, sess_key))
        elif fmt == "pi":
            out_traces.append(_parse_pi_session(recs, path.name, sess_key))
        else:
            out_traces.append(_parse_claude_code_session(recs, path.name, sess_key))
    return out_traces


def _collect_safe_trace_files(root: Path) -> list[Path]:
    """Collect ``.jsonl``/``.json`` files inside ``root``, rejecting symlinks and escapes."""
    root_resolved = root.resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname.startswith("."):
                continue
            dpath = cur_dir / dname
            if dpath.is_symlink():
                continue
            try:
                if not dpath.resolve(strict=True).is_relative_to(root_resolved):
                    continue
            except OSError:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = cur_dir / fname
            if fpath.is_symlink():
                continue
            if fpath.suffix.lower() not in (".jsonl", ".json"):
                continue
            if not fpath.is_file():
                continue
            try:
                resolved = fpath.resolve(strict=True)
            except OSError:
                continue
            if not resolved.is_relative_to(root_resolved):
                continue
            files.append(fpath)
    files.sort()
    return files


def parse_operational_traces(traces_path: str | Path) -> list[dict[str, Any]]:
    """Parse operational agent traces from a ``.jsonl``/``.json`` file or directory.

    Auto-detects Claude Code, Codex, ``pi``, ATIF-v1.7, and generic/OpenCode/Hermes
    message-log formats without fabricating missing fields. Unparseable files or
    corrupted lines are skipped gracefully.
    """
    root = Path(traces_path).expanduser()
    if not root.exists():
        raise ActuatorRefusal(
            f"Traces path does not exist: {root}. Provide a .jsonl/.json file or directory.",
            code="refused",
        )
    if root.is_file():
        if root.suffix.lower() not in (".jsonl", ".json"):
            raise ActuatorRefusal(
                f"Expected a .jsonl or .json trace file, got {root.suffix or 'no extension'}: {root}",
                code="refused",
            )
        files = [root]
    elif root.is_dir():
        files = _collect_safe_trace_files(root)
    else:
        raise ActuatorRefusal(f"Traces path is not a readable file or directory: {root}", code="refused")

    traces: list[dict[str, Any]] = []
    for file_path in files:
        traces.extend(_parse_single_trace_file(file_path))
    return traces


# ---------------------------------------------------------------------------
# Safe Virtual-FS Replay & Episode Extraction
# ---------------------------------------------------------------------------


def _normalize_workspace_path(raw_path: str) -> str | None:
    """Validate and normalize a relative workspace file path; return ``None`` if unsafe."""
    if not isinstance(raw_path, str) or not raw_path:
        return None
    if "\x00" in raw_path or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        return None
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    if re.match(r"^[A-Za-z]:", cleaned):
        return None
    cleaned = cleaned.replace("\\", "/")
    if cleaned.startswith("/"):
        if cleaned.startswith("/workspace/"):
            cleaned = cleaned[len("/workspace/") :]
        else:
            return None
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.endswith("/"):
        return None
    parts = [p for p in cleaned.split("/") if p != ""]
    if not parts:
        return None
    for part in parts:
        if (
            part in (".", "..", ".git")
            or part.startswith("-")
            or not _SAFE_PATH_SEGMENT_RE.fullmatch(part)
        ):
            return None
    posix = PurePosixPath(*parts)
    if posix.is_absolute() or ".." in posix.parts:
        return None
    return posix.as_posix()


def _is_test_file(rel_path: str) -> bool:
    posix = PurePosixPath(rel_path)
    name = posix.name
    if not name.endswith(".py"):
        return False
    if name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py"):
        return True
    return "tests" in posix.parts[:-1]


def _is_test_entrypoint_name(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _replay_trace_vfs(
    trace: Mapping[str, Any],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Replay file operations into a safe virtual filesystem and snapshot at every event."""
    initial_raw = trace.get("initial_files")
    vfs: dict[str, str] = {}
    if isinstance(initial_raw, Mapping):
        for raw_p, content in initial_raw.items():
            norm = _normalize_workspace_path(str(raw_p))
            if norm and isinstance(content, str):
                vfs[norm] = content

    initial_snapshot = dict(vfs)
    timeline: list[dict[str, Any]] = []
    for idx, ev in enumerate(trace.get("events") or ()):
        if not isinstance(ev, Mapping):
            continue
        kind = str(ev.get("kind") or "")
        changed_path: str | None = None
        if kind == "write":
            norm = _normalize_workspace_path(str(ev.get("path") or ""))
            content = ev.get("content")
            if norm and isinstance(content, str):
                vfs[norm] = content
                changed_path = norm
        elif kind == "edit":
            norm = _normalize_workspace_path(str(ev.get("path") or ""))
            old_s = ev.get("old_str")
            new_s = ev.get("new_str")
            if norm and isinstance(old_s, str) and isinstance(new_s, str) and norm in vfs:
                if old_s and old_s in vfs[norm]:
                    vfs[norm] = vfs[norm].replace(old_s, new_s, 1)
                    changed_path = norm
                elif not old_s:
                    vfs[norm] = new_s
                    changed_path = norm
        elif kind == "delete":
            norm = _normalize_workspace_path(str(ev.get("path") or ""))
            if norm and norm in vfs:
                del vfs[norm]
                changed_path = norm

        timeline.append(
            {
                "index": idx,
                "event": dict(ev),
                "changed_path": changed_path,
                "vfs": dict(vfs),
            }
        )
    return initial_snapshot, timeline


def _split_impl_and_tests(vfs: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    impl: dict[str, str] = {}
    tests: dict[str, str] = {}
    for rel, content in sorted(vfs.items()):
        if _is_test_file(rel):
            tests[rel] = content
        else:
            impl[rel] = content
    return impl, tests


def _count_python_defs(source: str) -> int:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def _synthesize_inline_verifier(command: str) -> dict[str, str]:
    """Convert an inline ``python -c '...'`` assertion command into ``test_verifier.py``."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return {}
    code: str | None = None
    for idx, tok in enumerate(tokens):
        if tok == "-c" and idx + 1 < len(tokens):
            code = tokens[idx + 1]
            break
    if not code or "assert" not in code:
        return {}
    try:
        ast.parse(code)
    except SyntaxError:
        return {}
    indented = "\n".join(f"    {line}" if line.strip() else "" for line in code.splitlines())
    test_src = f"def test_inline_check():\n{indented}\n"
    return {"test_verifier.py": test_src}


@dataclass(frozen=True)
class _CandidateEpisode:
    source_trace: str
    family: str
    user_prompt: str
    before_impl: dict[str, str]
    after_impl: dict[str, str]
    test_files: dict[str, str]


def _extract_episodes(
    trace: Mapping[str, Any], families: Sequence[str]
) -> list[_CandidateEpisode]:
    initial_vfs, timeline = _replay_trace_vfs(trace)
    if not timeline:
        return []

    source_trace = str(trace.get("source_trace") or "trace")
    user_prompt = str(trace.get("user_prompt") or "").strip()
    requested = set(families)
    episodes: list[_CandidateEpisode] = []

    pass_indices = [
        i
        for i, step in enumerate(timeline)
        if step["event"].get("kind") == "bash"
        and step["event"].get("is_test")
        and step["event"].get("test_passed") is True
    ]
    fail_indices = [
        i
        for i, step in enumerate(timeline)
        if step["event"].get("kind") == "bash"
        and step["event"].get("is_test")
        and step["event"].get("test_passed") is False
    ]

    if not pass_indices:
        return []

    last_pass = pass_indices[-1]
    pass_vfs = timeline[last_pass]["vfs"]
    after_impl, pass_tests = _split_impl_and_tests(pass_vfs)
    if not pass_tests:
        pass_tests = _synthesize_inline_verifier(str(timeline[last_pass]["event"].get("command") or ""))
    if not after_impl or not pass_tests:
        return []

    claimed_repair = False

    # 1. repair: earlier failing test -> implementation edit -> passing test
    if "repair" in requested and fail_indices:
        earlier_fails = [fi for fi in fail_indices if fi < last_pass]
        for fi in reversed(earlier_fails):
            before_impl, _ = _split_impl_and_tests(timeline[fi]["vfs"])
            if before_impl and before_impl != after_impl:
                episodes.append(
                    _CandidateEpisode(
                        source_trace=source_trace,
                        family="repair",
                        user_prompt=user_prompt,
                        before_impl=before_impl,
                        after_impl=after_impl,
                        test_files=pass_tests,
                    )
                )
                claimed_repair = True
                break

    # 2. extend: earlier working implementation extended with new capabilities -> later pass
    claimed_extend = False
    if "extend" in requested:
        # Case A: two passing test runs where implementation & tests grew between them.
        if len(pass_indices) >= 2:
            first_pass = pass_indices[0]
            before_impl, first_tests = _split_impl_and_tests(timeline[first_pass]["vfs"])
            if before_impl and before_impl != after_impl and pass_tests != first_tests:
                episodes.append(
                    _CandidateEpisode(
                        source_trace=source_trace,
                        family="extend",
                        user_prompt=user_prompt,
                        before_impl=before_impl,
                        after_impl=after_impl,
                        test_files=pass_tests,
                    )
                )
                claimed_extend = True
        # Case B: initial_vfs already had an existing module and trace added new defs/methods.
        if not claimed_extend and not claimed_repair:
            init_impl, _ = _split_impl_and_tests(initial_vfs)
            if init_impl and init_impl != after_impl:
                shared_py = [
                    p
                    for p in init_impl
                    if p.endswith(".py") and p in after_impl and init_impl[p] != after_impl[p]
                ]
                grew_defs = any(
                    _count_python_defs(after_impl[p]) > _count_python_defs(init_impl[p])
                    for p in shared_py
                ) or len(after_impl) > len(init_impl)
                if grew_defs:
                    episodes.append(
                        _CandidateEpisode(
                            source_trace=source_trace,
                            family="extend",
                            user_prompt=user_prompt,
                            before_impl=init_impl,
                            after_impl=after_impl,
                            test_files=pass_tests,
                        )
                    )
                    claimed_extend = True

    # 3. build: newly created implementation module(s) from scratch + passing tests
    if "build" in requested and not claimed_repair and not claimed_extend:
        init_impl, _ = _split_impl_and_tests(initial_vfs)
        created_impl = {p: c for p, c in after_impl.items() if p not in init_impl}
        if created_impl:
            episodes.append(
                _CandidateEpisode(
                    source_trace=source_trace,
                    family="build",
                    user_prompt=user_prompt,
                    before_impl=init_impl,
                    after_impl=after_impl,
                    test_files=pass_tests,
                )
            )

    return episodes


# ---------------------------------------------------------------------------
# AST-Preserving Alternative Valid Solution Generator
# ---------------------------------------------------------------------------


def _function_has_yield(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    stack: list[ast.AST] = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _collect_used_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    used: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            used.add(node.name)
        elif isinstance(node, ast.alias):
            used.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            used.update(node.names)
    return used


def _pick_unused_alt_name(used: set[str]) -> str:
    base = "_actuator_alt_result"
    if base not in used:
        return base
    idx = 1
    while f"{base}_{idx}" in used:
        idx += 1
    return f"{base}_{idx}"


class _AltReturnTransformer(ast.NodeTransformer):
    """Rewrite one ``return <expr>`` inside a non-generator sync/async function to bind a local variable."""

    def __init__(self) -> None:
        self.changed = False

    def _rewrite_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.FunctionDef | ast.AsyncFunctionDef:
        if self.changed or _function_has_yield(node):
            return node
        used_names = _collect_used_names(node)
        new_body: list[ast.stmt] = []
        for stmt in node.body:
            if (
                not self.changed
                and isinstance(stmt, ast.Return)
                and stmt.value is not None
            ):
                local_name = _pick_unused_alt_name(used_names)
                used_names.add(local_name)
                assign = ast.Assign(
                    targets=[ast.Name(id=local_name, ctx=ast.Store())],
                    value=stmt.value,
                )
                ret = ast.Return(value=ast.Name(id=local_name, ctx=ast.Load()))
                new_body.extend([assign, ret])
                self.changed = True
            else:
                new_body.append(stmt)
        node.body = new_body
        if not self.changed:
            self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._rewrite_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._rewrite_function(node)


def _build_alt_valid_file(rel_path: str, content: str) -> str:
    """Produce a semantically equivalent but textually distinct version of ``content``."""
    if rel_path.endswith(".py"):
        try:
            tree = ast.parse(content)
            transformer = _AltReturnTransformer()
            alt_tree = transformer.visit(tree)
            ast.fix_missing_locations(alt_tree)
            unparsed = ast.unparse(alt_tree)
            candidate = "# Semantically equivalent alternative implementation.\n" + unparsed + "\n"
            ast.parse(candidate)
            if candidate != content:
                return candidate
        except SyntaxError:
            pass
        return "# Semantically equivalent alternative implementation.\n" + content
    if rel_path.endswith(".json"):
        try:
            parsed = json.loads(content)
            alt_json = json.dumps(parsed, indent=4, sort_keys=True) + "\n"
            if alt_json != content:
                return alt_json
        except ValueError:
            pass
    return content


# ---------------------------------------------------------------------------
# Hardened Single-Container Harbor Task Bundle Emission
# ---------------------------------------------------------------------------


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _render_task_toml(
    *,
    source_trace: str,
    family: str,
    base_image: str,
    cpus: int,
    memory_mb: int,
    agent_timeout_sec: float,
    verifier_timeout_sec: float,
) -> str:
    # Set [metadata] family = source_trace so qualify.py groups by source trace without
    # cross-split leakage, while preserving synth_family & category for repair/build/extend.
    content = (
        "[metadata]\n"
        f"source_trace = {_toml_str(source_trace)}\n"
        f"family = {_toml_str(source_trace)}\n"
        f"synth_family = {_toml_str(family)}\n"
        f"category = {_toml_str(family)}\n"
        'synthesized_by = "actuator.task_synth"\n'
        'license = "proprietary-derived"\n'
        f"base_image = {_toml_str(base_image)}\n"
        "\n"
        "[environment]\n"
        "# Intentionally omit docker_image so Harbor builds environment/Dockerfile\n"
        "# and copies environment/workspace/ into /workspace/ instead of booting a\n"
        "# bare prebuilt image without the task's initial files.\n"
        'network_mode = "no-network"\n'
        f"cpus = {int(cpus)}\n"
        f"memory_mb = {int(memory_mb)}\n"
        "\n"
        "[agent]\n"
        f"timeout_sec = {float(agent_timeout_sec):.1f}\n"
        'network_mode = "no-network"\n'
        "\n"
        "[verifier]\n"
        f"timeout_sec = {float(verifier_timeout_sec):.1f}\n"
        'network_mode = "no-network"\n'
    )
    # Fail fast if generated TOML is ever malformed.
    tomllib.loads(content)
    return content


def _render_solution_script(
    after_impl: Mapping[str, str],
    before_impl: Mapping[str, str],
) -> str:
    """Emit a portable, shell-injection-safe bash solution script with an embedded JSON payload."""
    writes: list[dict[str, str]] = []
    for rel in sorted(after_impl):
        norm = _normalize_workspace_path(rel)
        if norm != rel:
            raise ActuatorRefusal(
                f"Unsafe workspace path in synthesized solution: {rel!r}.",
                code="invalid_config",
            )
        writes.append(
            {
                "path": rel,
                "b64": base64.b64encode(after_impl[rel].encode("utf-8")).decode("ascii"),
            }
        )
    deletes: list[str] = []
    for rel in sorted(set(before_impl) - set(after_impl)):
        norm = _normalize_workspace_path(rel)
        if norm != rel:
            raise ActuatorRefusal(
                f"Unsafe workspace delete path in synthesized solution: {rel!r}.",
                code="invalid_config",
            )
        deletes.append(rel)

    payload_json = json.dumps(
        {"writes": writes, "deletes": deletes},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    payload_b64 = base64.b64encode(payload_json).decode("ascii")

    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"\n'
        'PYTHON_BIN="${PYTHON_BIN:-python3}"\n'
        'mkdir -p "${WORKSPACE_DIR}"\n'
        f'PAYLOAD_BASE64="{payload_b64}"\n'
        "export PAYLOAD_BASE64\n"
        '"${PYTHON_BIN}" - "${WORKSPACE_DIR}" <<\'PY\'\n'
        "import base64, json, os, pathlib, re, sys\n"
        "ws = pathlib.Path(sys.argv[1]).resolve()\n"
        "ws.mkdir(parents=True, exist_ok=True)\n"
        "seg_re = re.compile(r'^[A-Za-z0-9._-]+$')\n"
        "payload = json.loads(base64.b64decode(os.environ['PAYLOAD_BASE64']).decode('utf-8'))\n"
        "def safe_target(rel: str) -> pathlib.Path:\n"
        "    if not isinstance(rel, str) or not rel or rel.startswith('/') or '\\\\' in rel:\n"
        "        raise ValueError(f'unsafe relative path: {rel!r}')\n"
        "    parts = rel.split('/')\n"
        "    for part in parts:\n"
        "        if part in ('', '.', '..', '.git') or part.startswith('-') or not seg_re.fullmatch(part):\n"
        "            raise ValueError(f'unsafe path segment: {rel!r}')\n"
        "    target = (ws / pathlib.PurePosixPath(*parts)).resolve()\n"
        "    if os.path.commonpath([str(ws), str(target)]) != str(ws) or target == ws:\n"
        "        raise ValueError(f'path escapes workspace: {rel!r}')\n"
        "    return target\n"
        "for item in payload.get('writes', []):\n"
        "    dest = safe_target(item['path'])\n"
        "    dest.parent.mkdir(parents=True, exist_ok=True)\n"
        "    dest.write_bytes(base64.b64decode(item['b64']))\n"
        "for rel in payload.get('deletes', []):\n"
        "    dest = safe_target(rel)\n"
        "    if dest.exists() and not dest.is_dir():\n"
        "        dest.unlink()\n"
        "PY\n"
    )


def _render_test_sh() -> str:
    """Emit an offline Harbor verifier script supporting both Docker and local isolated runs."""
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'REWARD_PATH="${REWARD_PATH:-/logs/verifier/reward.txt}"\n'
        'WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"\n'
        'TEST_DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'PYTHON_BIN="${PYTHON_BIN:-python3}"\n'
        'mkdir -p "$(dirname "${REWARD_PATH}")"\n'
        'export PYTHONDONTWRITEBYTECODE=1\n'
        'export PYTHONPATH="${WORKSPACE_DIR}:${TEST_DIR}${PYTHONPATH:+:${PYTHONPATH}}"\n'
        'if "${PYTHON_BIN}" -m pytest --version >/dev/null 2>&1; then\n'
        '  if "${PYTHON_BIN}" -m pytest -q -p no:cacheprovider "${TEST_DIR}"; then\n'
        "    printf '1\\n' > \"${REWARD_PATH}\"\n"
        "    exit 0\n"
        "  else\n"
        "    printf '0\\n' > \"${REWARD_PATH}\"\n"
        "    exit 0\n"
        "  fi\n"
        "fi\n"
        'if "${PYTHON_BIN}" - "${TEST_DIR}" <<\'PYEOF\'\n'
        "import importlib.util, inspect, pathlib, sys, traceback, unittest\n"
        "test_dir = pathlib.Path(sys.argv[1]).resolve()\n"
        "if str(test_dir) not in sys.path:\n"
        "    sys.path.append(str(test_dir))\n"
        "failed = False\n"
        "ran = 0\n"
        "test_paths = sorted(\n"
        "    p for p in test_dir.rglob('*.py')\n"
        "    if p.is_file() and (p.name.startswith('test_') or p.name.endswith('_test.py'))\n"
        ")\n"
        "for idx, path in enumerate(test_paths):\n"
        "    parent_str = str(path.parent)\n"
        "    if parent_str not in sys.path:\n"
        "        sys.path.append(parent_str)\n"
        "    mod_name = f'_actuator_test_{idx}_{path.stem}'\n"
        "    spec = importlib.util.spec_from_file_location(mod_name, path)\n"
        "    if spec is None or spec.loader is None:\n"
        "        continue\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    suite = unittest.defaultTestLoader.loadTestsFromModule(mod)\n"
        "    if suite.countTestCases():\n"
        "        res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
        "        ran += res.testsRun\n"
        "        if not res.wasSuccessful():\n"
        "            failed = True\n"
        "    for name, obj in sorted(inspect.getmembers(mod, inspect.isfunction)):\n"
        "        if name.startswith('test_') and getattr(obj, '__module__', None) == mod.__name__:\n"
        "            ran += 1\n"
        "            try:\n"
        "                obj()\n"
        "            except Exception:\n"
        "                traceback.print_exc()\n"
        "                failed = True\n"
        "sys.exit(0 if (ran > 0 and not failed) else 1)\n"
        "PYEOF\n"
        "then\n"
        "  printf '1\\n' > \"${REWARD_PATH}\"\n"
        "else\n"
        "  printf '0\\n' > \"${REWARD_PATH}\"\n"
        "fi\n"
        "exit 0\n"
    )


def _render_instruction(
    episode: _CandidateEpisode,
    *,
    llm_fn: Callable[[str], str] | None = None,
) -> str:
    scrubbed_prompt = _scrub_text(episode.user_prompt, scrub_homebrew=True).strip()
    target_files = sorted(episode.after_impl)
    files_list = "\n".join(f"- `{p}`" for p in target_files)

    family_verb = {
        "repair": "Fix the bug in the workspace implementation",
        "build": "Implement the required functionality in the workspace",
        "extend": "Extend the existing workspace implementation with the requested behavior",
    }.get(episode.family, "Complete the software engineering task in the workspace")

    default_text = (
        f"# Task ({episode.family})\n\n"
        f"{family_verb} under `/workspace` so that all behavior checks pass offline.\n\n"
    )
    if scrubbed_prompt:
        default_text += f"## Request\n\n{scrubbed_prompt}\n\n"
    default_text += f"## Workspace Files\n\n{files_list}\n"

    if llm_fn is not None:
        prompt_for_llm = (
            "Rewrite the following engineering task instruction concisely and clearly without "
            "revealing implementation solutions or benchmark metadata.\n\n"
            + default_text
        )
        try:
            enriched = llm_fn(prompt_for_llm)
        except Exception:
            enriched = ""
        if isinstance(enriched, str) and enriched.strip():
            return _scrub_text(enriched.strip(), scrub_homebrew=True) + "\n"

    return default_text


def _emit_task_bundle(
    task_dir: Path,
    episode: _CandidateEpisode,
    *,
    base_image: str,
    cpus: int,
    memory_mb: int,
    agent_timeout_sec: float,
    verifier_timeout_sec: float,
    llm_fn: Callable[[str], str] | None = None,
) -> None:
    validated_image = _validate_base_image(base_image)
    if task_dir.exists():
        shutil.rmtree(task_dir)
    env_dir = task_dir / "environment"
    ws_dir = env_dir / "workspace"
    sol_dir = task_dir / "solution"
    tests_dir = task_dir / "tests"
    ws_dir.mkdir(parents=True, exist_ok=True)
    sol_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    # Scrub all file contents before writing to disk.
    scrubbed_before = {p: _scrub_text(c) for p, c in episode.before_impl.items()}
    scrubbed_after = {p: _scrub_text(c) for p, c in episode.after_impl.items()}
    scrubbed_tests = {p: _scrub_text(c) for p, c in episode.test_files.items()}
    alt_after = {p: _build_alt_valid_file(p, c) for p, c in scrubbed_after.items()}

    # environment/Dockerfile + environment/workspace/
    dockerfile = (
        f"FROM {validated_image}\n"
        "WORKDIR /workspace\n"
        "COPY workspace/ /workspace/\n"
    )
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    if scrubbed_before:
        for rel, content in sorted(scrubbed_before.items()):
            dest = ws_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
    else:
        (ws_dir / ".gitkeep").write_text("", encoding="utf-8")

    # task.toml & instruction.md
    (task_dir / "task.toml").write_text(
        _render_task_toml(
            source_trace=episode.source_trace,
            family=episode.family,
            base_image=validated_image,
            cpus=cpus,
            memory_mb=memory_mb,
            agent_timeout_sec=agent_timeout_sec,
            verifier_timeout_sec=verifier_timeout_sec,
        ),
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        _render_instruction(episode, llm_fn=llm_fn),
        encoding="utf-8",
    )

    # solution/solve.sh & solution/alt_solve.sh
    solve_path = sol_dir / "solve.sh"
    solve_path.write_text(_render_solution_script(scrubbed_after, scrubbed_before), encoding="utf-8")
    os.chmod(solve_path, 0o755)

    alt_solve_path = sol_dir / "alt_solve.sh"
    alt_solve_path.write_text(_render_solution_script(alt_after, scrubbed_before), encoding="utf-8")
    os.chmod(alt_solve_path, 0o755)

    # tests/test.sh + verifier test files (preserving relative subdirectories and helper modules)
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(_render_test_sh(), encoding="utf-8")
    os.chmod(test_sh, 0o755)

    mapped_tests: list[tuple[PurePosixPath, str]] = []
    for rel, content in sorted(scrubbed_tests.items()):
        posix = PurePosixPath(rel)
        if posix.parts and posix.parts[0] == "tests" and len(posix.parts) > 1:
            target_rel = PurePosixPath(*posix.parts[1:])
        else:
            target_rel = posix
        mapped_tests.append((target_rel, content))

    has_entrypoint = any(_is_test_entrypoint_name(p.name) for p, _ in mapped_tests)
    if not has_entrypoint and mapped_tests:
        promote_idx: int | None = None
        for idx, (target_rel, content) in enumerate(mapped_tests):
            if target_rel.name in ("conftest.py", "__init__.py"):
                continue
            if "def test_" in content or "assert " in content:
                promote_idx = idx
                break
        if promote_idx is None:
            for idx, (target_rel, _content) in enumerate(mapped_tests):
                if target_rel.name not in ("conftest.py", "__init__.py"):
                    promote_idx = idx
                    break
        if promote_idx is not None:
            old_rel, old_content = mapped_tests[promote_idx]
            mapped_tests[promote_idx] = (old_rel.with_name(f"test_{old_rel.name}"), old_content)

    used_rels: set[str] = set()
    for target_rel, content in mapped_tests:
        rel_str = target_rel.as_posix()
        if rel_str in used_rels:
            stem = target_rel.stem
            idx = 2
            while target_rel.with_name(f"{stem}_{idx}.py").as_posix() in used_rels:
                idx += 1
            target_rel = target_rel.with_name(f"{stem}_{idx}.py")
            rel_str = target_rel.as_posix()
        used_rels.add(rel_str)
        dest = tests_dir / target_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Verifier Anti-Cheat AST Audit
# ---------------------------------------------------------------------------


def _strip_docstring(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    stmts = list(body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    return stmts


def _is_noop_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _is_pure_expr(node: ast.AST) -> bool:
    return isinstance(node, (ast.Name, ast.Constant, ast.Attribute, ast.Subscript))


def _try_eval_const(node: ast.AST) -> tuple[bool, Any]:
    """Safely evaluate pure constant Python expressions without side effects."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Tuple):
        vals: list[Any] = []
        for elt in node.elts:
            ok, v = _try_eval_const(elt)
            if not ok:
                return False, None
            vals.append(v)
        return True, tuple(vals)
    if isinstance(node, ast.List):
        vals = []
        for elt in node.elts:
            ok, v = _try_eval_const(elt)
            if not ok:
                return False, None
            vals.append(v)
        return True, vals
    if isinstance(node, ast.Set):
        vals = []
        for elt in node.elts:
            ok, v = _try_eval_const(elt)
            if not ok:
                return False, None
            vals.append(v)
        try:
            return True, set(vals)
        except TypeError:
            return False, None
    if isinstance(node, ast.Dict):
        out_dict: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                return False, None
            ok_k, kv = _try_eval_const(k_node)
            ok_v, vv = _try_eval_const(v_node)
            if not (ok_k and ok_v):
                return False, None
            try:
                out_dict[kv] = vv
            except TypeError:
                return False, None
        return True, out_dict
    if isinstance(node, ast.UnaryOp):
        ok, val = _try_eval_const(node.operand)
        if not ok:
            return False, None
        try:
            if isinstance(node.op, ast.Not):
                return True, not val
            if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)):
                return True, +val
            if isinstance(node.op, ast.USub) and isinstance(val, (int, float)):
                return True, -val
            if isinstance(node.op, ast.Invert) and isinstance(val, int):
                return True, ~val
        except (TypeError, ValueError, OverflowError):
            return False, None
        return False, None
    if isinstance(node, ast.BinOp):
        ok_l, left = _try_eval_const(node.left)
        ok_r, right = _try_eval_const(node.right)
        if not (ok_l and ok_r):
            return False, None
        try:
            if isinstance(node.op, ast.Add):
                return True, left + right
            if isinstance(node.op, ast.Sub):
                return True, left - right
            if isinstance(node.op, ast.Mult):
                if isinstance(left, (str, bytes, list, tuple)) and isinstance(right, int) and abs(right) > 1000:
                    return False, None
                if isinstance(right, (str, bytes, list, tuple)) and isinstance(left, int) and abs(left) > 1000:
                    return False, None
                return True, left * right
            if isinstance(node.op, ast.Div):
                return True, left / right
            if isinstance(node.op, ast.FloorDiv):
                return True, left // right
            if isinstance(node.op, ast.Mod):
                return True, left % right
            if isinstance(node.op, ast.Pow):
                if (
                    isinstance(left, (int, float))
                    and isinstance(right, (int, float))
                    and abs(left) <= 1000
                    and abs(right) <= 20
                ):
                    return True, left**right
                return False, None
            if isinstance(node.op, ast.BitOr):
                return True, left | right
            if isinstance(node.op, ast.BitAnd):
                return True, left & right
            if isinstance(node.op, ast.BitXor):
                return True, left ^ right
            if isinstance(node.op, ast.LShift) and isinstance(right, int) and 0 <= right <= 64:
                return True, left << right
            if isinstance(node.op, ast.RShift) and isinstance(right, int) and 0 <= right <= 64:
                return True, left >> right
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False, None
        return False, None
    if isinstance(node, ast.BoolOp):
        evaluated: list[Any] = []
        for v_node in node.values:
            ok, v = _try_eval_const(v_node)
            if not ok:
                return False, None
            evaluated.append(v)
        if not evaluated:
            return False, None
        if isinstance(node.op, ast.And):
            res = evaluated[0]
            for v in evaluated[1:]:
                if not res:
                    break
                res = v
            return True, res
        if isinstance(node.op, ast.Or):
            res = evaluated[0]
            for v in evaluated[1:]:
                if res:
                    break
                res = v
            return True, res
        return False, None
    if isinstance(node, ast.Compare):
        ok_l, left = _try_eval_const(node.left)
        if not ok_l:
            return False, None
        cur = left
        for op, comp in zip(node.ops, node.comparators, strict=True):
            ok_r, right = _try_eval_const(comp)
            if not ok_r:
                return False, None
            try:
                if isinstance(op, ast.Eq):
                    passed = cur == right
                elif isinstance(op, ast.NotEq):
                    passed = cur != right
                elif isinstance(op, ast.Lt):
                    passed = cur < right
                elif isinstance(op, ast.LtE):
                    passed = cur <= right
                elif isinstance(op, ast.Gt):
                    passed = cur > right
                elif isinstance(op, ast.GtE):
                    passed = cur >= right
                elif isinstance(op, ast.Is):
                    passed = cur is right
                elif isinstance(op, ast.IsNot):
                    passed = cur is not right
                elif isinstance(op, ast.In):
                    passed = cur in right
                elif isinstance(op, ast.NotIn):
                    passed = cur not in right
                else:
                    return False, None
            except TypeError:
                return False, None
            if not passed:
                return True, False
            cur = right
        return True, True
    return False, None


def _is_tautological_assert(test: ast.expr) -> str | None:
    ok_const, const_val = _try_eval_const(test)
    if ok_const and bool(const_val):
        return f"tautological constant assertion ({ast.unparse(test)})"
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        for operand in test.values:
            ok_op, op_val = _try_eval_const(operand)
            if ok_op and bool(op_val):
                return f"tautological constant-or assertion ({ast.unparse(test)})"
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left = test.left
        right = test.comparators[0]
        if (
            isinstance(op, (ast.Eq, ast.Is, ast.LtE, ast.GtE))
            and _is_pure_expr(left)
            and ast.dump(left) == ast.dump(right)
        ):
            return f"tautological self-comparison assertion ({ast.unparse(test)})"
    return None


def _function_has_validation(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    validating_helpers: frozenset[str],
) -> bool:
    """Return True if ``fn`` contains an assert, pytest/unittest check, or validating helper call."""
    stack: list[ast.AST] = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                name = func.id
                if (
                    name in validating_helpers
                    or name in ("raises", "warns", "fail")
                    or name.startswith(("assert_", "check_", "verify_", "expect_", "validate_"))
                ):
                    return True
            elif isinstance(func, ast.Attribute):
                attr = func.attr
                if (
                    attr in validating_helpers
                    or attr in ("raises", "warns", "fail")
                    or attr.startswith(
                        ("assert", "check_", "verify_", "expect_", "validate_", "failIf", "failUnless")
                    )
                ):
                    return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _collect_validating_helpers(trees: Sequence[ast.Module]) -> frozenset[str]:
    """Identify non-test helper functions defined in ``tests/`` that perform assertions."""
    helpers: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("test_"):
                helpers.append((node.name, node))

    validating: set[str] = set()
    changed = True
    while changed:
        changed = False
        frozen = frozenset(validating)
        for name, fn in helpers:
            if name not in validating and _function_has_validation(fn, frozen):
                validating.add(name)
                changed = True
    return frozenset(validating)


def _is_literal_node(node: ast.AST) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, (type(node.value).__name__, node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = -node.operand.value if isinstance(node.op, ast.USub) else +node.operand.value
        return True, (type(val).__name__, val)
    return False, None


def _names_in_expr(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _assigned_names(stmt: ast.stmt) -> set[str]:
    names: set[str] = set()
    if isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            for n in ast.walk(target):
                if isinstance(n, ast.Name):
                    names.add(n.id)
    elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        for n in ast.walk(stmt.target):
            if isinstance(n, ast.Name):
                names.add(n.id)
    return names


def _check_block_contradictions(
    stmts: Sequence[ast.stmt], rel: str, issues: list[str]
) -> None:
    eq_facts: dict[str, tuple[Any, int, set[str]]] = {}
    neq_facts: dict[str, list[tuple[Any, int, set[str]]]] = {}

    for stmt in stmts:
        reassigned = _assigned_names(stmt)
        if reassigned:
            for k in list(eq_facts):
                if eq_facts[k][2] & reassigned:
                    del eq_facts[k]
            for k in list(neq_facts):
                neq_facts[k] = [e for e in neq_facts[k] if not (e[2] & reassigned)]

        expr_node: ast.expr | None = None
        lit_val: Any = None
        is_eq: bool | None = None

        if isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.Compare):
            cmp = stmt.test
            if len(cmp.ops) == 1 and len(cmp.comparators) == 1:
                op = cmp.ops[0]
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    ok_r, val_r = _is_literal_node(cmp.comparators[0])
                    ok_l, val_l = _is_literal_node(cmp.left)
                    if ok_r and not ok_l:
                        expr_node, lit_val, is_eq = cmp.left, val_r, isinstance(op, ast.Eq)
                    elif ok_l and not ok_r:
                        expr_node, lit_val, is_eq = cmp.comparators[0], val_l, isinstance(op, ast.Eq)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Attribute) and call.func.attr in ("assertEqual", "assertNotEqual") and len(call.args) >= 2:
                ok_r, val_r = _is_literal_node(call.args[1])
                ok_l, val_l = _is_literal_node(call.args[0])
                if ok_r and not ok_l:
                    expr_node, lit_val = call.args[0], val_r
                    is_eq = call.func.attr == "assertEqual"
                elif ok_l and not ok_r:
                    expr_node, lit_val = call.args[1], val_l
                    is_eq = call.func.attr == "assertEqual"

        if expr_node is None or is_eq is None:
            continue

        key = ast.dump(expr_node)
        deps = _names_in_expr(expr_node)
        lineno = getattr(stmt, "lineno", 0)
        if is_eq:
            prev = eq_facts.get(key)
            if prev is not None and prev[0] != lit_val:
                issues.append(
                    f"{rel}:{lineno}: contradictory duplicate literal assertions on "
                    f"{ast.unparse(expr_node)!r} (previous at line {prev[1]})"
                )
            for prev_neq, prev_line, _ in neq_facts.get(key, ()):
                if prev_neq == lit_val:
                    issues.append(
                        f"{rel}:{lineno}: contradictory equality/inequality assertions on "
                        f"{ast.unparse(expr_node)!r} (previous at line {prev_line})"
                    )
            eq_facts[key] = (lit_val, lineno, deps)
        else:
            prev = eq_facts.get(key)
            if prev is not None and prev[0] == lit_val:
                issues.append(
                    f"{rel}:{lineno}: contradictory equality/inequality assertions on "
                    f"{ast.unparse(expr_node)!r} (previous at line {prev[1]})"
                )
            neq_facts.setdefault(key, []).append((lit_val, lineno, deps))


def _check_source_text_inspection(tree: ast.AST, rel: str, source: str, issues: list[str]) -> None:
    if "/solution/" in source or "solve.sh" in source:
        issues.append(f"{rel}: verifier references oracle solution path")

    # Track variables assigned from reading .py files (e.g., Path("foo.py").read_text()).
    py_path_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            val_src = ast.unparse(node.value)
            if ".py" in val_src and any(tok in val_src for tok in ("Path(", "open(", "read_text", "read_bytes")):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        py_path_vars.add(target.id)

        if isinstance(node, ast.Call):
            fn = node.func
            lineno = getattr(node, "lineno", 0)
            # inspect.getsource / inspect.getsourcelines
            if isinstance(fn, ast.Attribute) and fn.attr in ("getsource", "getsourcelines"):
                issues.append(f"{rel}:{lineno}: verifier inspects Python source code via {fn.attr}()")
            elif isinstance(fn, ast.Name) and fn.id in ("getsource", "getsourcelines"):
                issues.append(f"{rel}:{lineno}: verifier inspects Python source code via {fn.id}()")

            # git diff / git show / git log subprocess checks
            call_str = ast.unparse(node)
            if re.search(r"['\"]git['\"].*['\"](?:diff|show|log)['\"]|['\"]git\s+(?:diff|show|log)\b", call_str):
                issues.append(f"{rel}:{lineno}: verifier checks exact git diff/history")

            # Direct reading of .py source files: Path("x.py").read_text() / open("x.py").read()
            if isinstance(fn, ast.Attribute) and fn.attr in ("read_text", "read_bytes", "read"):
                recv = ast.unparse(fn.value)
                if ".py" in recv or (isinstance(fn.value, ast.Name) and fn.value.id in py_path_vars):
                    issues.append(
                        f"{rel}:{lineno}: verifier directly reads Python source file text ({recv}.{fn.attr}())"
                    )
            if isinstance(fn, ast.Name) and fn.id == "open" and node.args:
                arg0 = ast.unparse(node.args[0])
                if ".py" in arg0 or (isinstance(node.args[0], ast.Name) and node.args[0].id in py_path_vars):
                    issues.append(
                        f"{rel}:{lineno}: verifier directly opens Python source file ({arg0})"
                    )


def audit_synthesized_verifier(task_dir: str | Path) -> list[str]:
    """Static AST anti-cheat audit for synthesized verifier Python files under ``tests/``."""
    root = Path(task_dir)
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return ["missing tests/ directory"]

    py_files = sorted(
        p for p in tests_dir.rglob("*.py") if p.is_file() and not p.name.startswith(".")
    )
    if not py_files:
        return ["tests/ contains no Python verifier files"]

    issues: list[str] = []
    total_test_fns = 0
    total_top_asserts = 0

    parsed_files: list[tuple[str, str, ast.Module]] = []
    for py_path in py_files:
        rel = py_path.relative_to(root).as_posix()
        try:
            source = py_path.read_text(encoding="utf-8")
        except OSError as exc:
            issues.append(f"{rel}: unreadable verifier file ({exc})")
            continue
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            issues.append(f"{rel}:{exc.lineno or 0}: syntax error in verifier ({exc.msg})")
            continue
        parsed_files.append((rel, source, tree))

    validating_helpers = _collect_validating_helpers([tree for _, _, tree in parsed_files])

    for rel, source, tree in parsed_files:
        _check_source_text_inspection(tree, rel, source, issues)
        _check_block_contradictions(tree.body, rel, issues)
        for stmt in tree.body:
            if isinstance(stmt, ast.Assert):
                total_top_asserts += 1

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test_"):
                    total_test_fns += 1
                    meaningful = _strip_docstring(node.body)
                    if not meaningful or all(_is_noop_stmt(s) for s in meaningful):
                        issues.append(f"{rel}:{node.lineno}: empty test function {node.name!r}")
                    elif not _function_has_validation(node, validating_helpers):
                        issues.append(
                            f"{rel}:{node.lineno}: test function {node.name!r} contains no assertions or validation checks"
                        )
                _check_block_contradictions(node.body, rel, issues)

            elif isinstance(node, ast.Assert):
                taut = _is_tautological_assert(node.test)
                if taut:
                    issues.append(f"{rel}:{node.lineno}: {taut}")

            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "assertTrue" and node.args:
                    if _is_tautological_assert(node.args[0]) is not None:
                        issues.append(
                            f"{rel}:{node.lineno}: tautological unittest assertion ({ast.unparse(node)})"
                        )
                elif attr == "assertFalse" and node.args:
                    ok_f, val_f = _try_eval_const(node.args[0])
                    if ok_f and not bool(val_f):
                        issues.append(
                            f"{rel}:{node.lineno}: tautological unittest assertion ({ast.unparse(node)})"
                        )
                elif attr in ("assertEqual", "assertIs") and len(node.args) >= 2:
                    if _is_pure_expr(node.args[0]) and ast.dump(node.args[0]) == ast.dump(node.args[1]):
                        issues.append(
                            f"{rel}:{node.lineno}: tautological unittest self-comparison ({ast.unparse(node)})"
                        )
                    else:
                        ok_a, val_a = _try_eval_const(node.args[0])
                        ok_b, val_b = _try_eval_const(node.args[1])
                        if ok_a and ok_b and (
                            (val_a == val_b) if attr == "assertEqual" else (val_a is val_b)
                        ):
                            issues.append(
                                f"{rel}:{node.lineno}: tautological constant unittest assertion ({ast.unparse(node)})"
                            )
                elif attr in ("assertNotEqual", "assertIsNot") and len(node.args) >= 2:
                    ok_a, val_a = _try_eval_const(node.args[0])
                    ok_b, val_b = _try_eval_const(node.args[1])
                    if ok_a and ok_b and (
                        (val_a != val_b) if attr == "assertNotEqual" else (val_a is not val_b)
                    ):
                        issues.append(
                            f"{rel}:{node.lineno}: tautological constant unittest assertion ({ast.unparse(node)})"
                        )

            elif isinstance(node, ast.ExceptHandler):
                broad = False
                if node.type is None or (
                    isinstance(node.type, ast.Name)
                    and node.type.id in ("Exception", "BaseException", "AssertionError")
                ):
                    broad = True
                elif isinstance(node.type, ast.Tuple):
                    broad = any(
                        isinstance(e, ast.Name)
                        and e.id in ("Exception", "BaseException", "AssertionError")
                        for e in node.type.elts
                    )
                if broad:
                    meaningful = _strip_docstring(node.body)
                    swallowed = not meaningful or all(
                        _is_noop_stmt(s)
                        or isinstance(s, ast.Continue)
                        or (
                            isinstance(s, ast.Return)
                            and isinstance(s.value, ast.Constant)
                            and s.value.value is True
                        )
                        for s in meaningful
                    )
                    if swallowed:
                        issues.append(
                            f"{rel}:{node.lineno}: swallowed exception handler in verifier"
                        )

    if total_test_fns == 0 and total_top_asserts == 0:
        issues.append("tests/ contains no test functions or assertions")

    return issues


# ---------------------------------------------------------------------------
# Deterministic Pure-Stdlib Python AST Mutant Generator
# ---------------------------------------------------------------------------

_CMP_FLIPS: dict[type[ast.cmpop], tuple[type[ast.cmpop], str]] = {
    ast.Eq: (ast.NotEq, "== -> !="),
    ast.NotEq: (ast.Eq, "!= -> =="),
    ast.Lt: (ast.GtE, "< -> >="),
    ast.GtE: (ast.Lt, ">= -> <"),
    ast.LtE: (ast.Gt, "<= -> >"),
    ast.Gt: (ast.LtE, "> -> <="),
    ast.Is: (ast.IsNot, "is -> is not"),
    ast.IsNot: (ast.Is, "is not -> is"),
    ast.In: (ast.NotIn, "in -> not in"),
    ast.NotIn: (ast.In, "not in -> in"),
}

_ARITH_FLIPS: dict[type[ast.operator], tuple[type[ast.operator], str]] = {
    ast.Add: (ast.Sub, "+ -> -"),
    ast.Sub: (ast.Add, "- -> +"),
    ast.Mult: (ast.FloorDiv, "* -> //"),
    ast.FloorDiv: (ast.Mult, "// -> *"),
    ast.Div: (ast.Mult, "/ -> *"),
    ast.Mod: (ast.Add, "% -> +"),
}

_BOOL_FLIPS: dict[type[ast.boolop], tuple[type[ast.boolop], str]] = {
    ast.And: (ast.Or, "and -> or"),
    ast.Or: (ast.And, "or -> and"),
}


def _collect_nodes_preorder(tree: ast.AST) -> list[ast.AST]:
    nodes: list[ast.AST] = []

    def _walk(node: ast.AST) -> None:
        nodes.append(node)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    _walk(tree)
    return nodes


def generate_python_mutants(source: str, *, max_mutants: int = 12) -> list[tuple[str, str]]:
    """Generate deterministic single-site Python AST behavioral mutants.

    Returns up to ``max_mutants`` ``(description, mutated_source)`` pairs,
    deduplicated and syntax-verified via :func:`ast.parse`.
    """
    if max_mutants <= 0 or not source.strip():
        return []
    try:
        base_tree = ast.parse(source)
        base_unparsed = ast.unparse(base_tree)
    except SyntaxError:
        return []

    nodes = _collect_nodes_preorder(base_tree)
    # Candidate tuple: (priority, lineno, node_idx, kind, extra, label)
    candidates: list[tuple[int, int, int, str, Any, str]] = []

    for idx, node in enumerate(nodes):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Compare):
            for op_i, op in enumerate(node.ops):
                flip = _CMP_FLIPS.get(type(op))
                if flip is not None:
                    candidates.append((0, lineno, idx, "cmp", (op_i, flip[0]), f"line {lineno}: {flip[1]}"))
        elif isinstance(node, ast.BinOp):
            flip_a = _ARITH_FLIPS.get(type(node.op))
            if flip_a is not None:
                candidates.append((1, lineno, idx, "arith", flip_a[0], f"line {lineno}: {flip_a[1]}"))
        elif isinstance(node, ast.BoolOp):
            flip_b = _BOOL_FLIPS.get(type(node.op))
            if flip_b is not None:
                candidates.append((2, lineno, idx, "boolop", flip_b[0], f"line {lineno}: {flip_b[1]}"))
        elif isinstance(node, (ast.If, ast.While)):
            candidates.append((3, lineno, idx, "negate_cond", None, f"line {lineno}: negate condition"))
        elif isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Constant) and node.value.value is None:
                candidates.append((4, lineno, idx, "ret_const", 0, f"line {lineno}: return 0"))
            elif isinstance(node.value, ast.Constant) and node.value.value is False:
                candidates.append((4, lineno, idx, "ret_const", True, f"line {lineno}: return True"))
            else:
                candidates.append((4, lineno, idx, "ret_const", None, f"line {lineno}: return None"))
        elif isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                candidates.append(
                    (5, lineno, idx, "const", not val, f"line {lineno}: {val!r} -> {not val!r}")
                )
            elif isinstance(val, int):
                new_val = val + 1
                candidates.append(
                    (5, lineno, idx, "const", new_val, f"line {lineno}: {val} -> {new_val}")
                )
            elif isinstance(val, float) and math.isfinite(val):
                new_val = val + 1.0
                candidates.append(
                    (5, lineno, idx, "const", new_val, f"line {lineno}: {val} -> {new_val}")
                )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    mutants: list[tuple[str, str]] = []
    seen: set[str] = {source, base_unparsed}

    for _prio, _lineno, node_idx, kind, extra, label in candidates:
        if len(mutants) >= max_mutants:
            break
        mut_tree = copy.deepcopy(base_tree)
        mut_nodes = _collect_nodes_preorder(mut_tree)
        target = mut_nodes[node_idx]

        if kind == "cmp" and isinstance(target, ast.Compare):
            op_i, new_op_cls = extra
            target.ops[op_i] = new_op_cls()
        elif (kind == "arith" and isinstance(target, ast.BinOp)) or (
            kind == "boolop" and isinstance(target, ast.BoolOp)
        ):
            target.op = extra()
        elif kind == "negate_cond" and isinstance(target, (ast.If, ast.While)):
            if isinstance(target.test, ast.UnaryOp) and isinstance(target.test.op, ast.Not):
                target.test = target.test.operand
            else:
                target.test = ast.UnaryOp(op=ast.Not(), operand=target.test)
        elif kind == "ret_const" and isinstance(target, ast.Return):
            target.value = ast.Constant(value=extra)
        elif kind == "const" and isinstance(target, ast.Constant):
            target.value = extra
        else:
            continue

        ast.fix_missing_locations(mut_tree)
        try:
            mut_src = ast.unparse(mut_tree) + "\n"
            ast.parse(mut_src)
        except (SyntaxError, ValueError):
            continue
        if mut_src in seen or mut_src.strip() == base_unparsed.strip():
            continue
        seen.add(mut_src)
        mutants.append((label, mut_src))

    return mutants


# ---------------------------------------------------------------------------
# Local Isolated Python Verification & Mutant Battery
# ---------------------------------------------------------------------------


def _sanitized_local_env(
    *,
    tmp_dir: Path,
    workspace_dir: Path,
    reward_path: Path,
) -> dict[str, str]:
    sub_tmp = tmp_dir / "tmp"
    sub_home = tmp_dir / "home"
    sub_tmp.mkdir(parents=True, exist_ok=True)
    sub_home.mkdir(parents=True, exist_ok=True)
    py_bin_dir = str(Path(sys.executable).resolve().parent)
    safe_path = f"{py_bin_dir}:/usr/local/bin:/usr/bin:/bin"
    return {
        "PATH": safe_path,
        "TMPDIR": str(sub_tmp),
        "HOME": str(sub_home),
        "REWARD_PATH": str(reward_path),
        "WORKSPACE_DIR": str(workspace_dir),
        "PYTHON_BIN": sys.executable,
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
    }


def _read_reward_file(reward_path: Path) -> tuple[float | None, str | None]:
    if not reward_path.is_file():
        return None, "verifier did not write reward file"
    raw = reward_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None, "verifier wrote empty reward file"
    try:
        val = float(raw.splitlines()[-1].strip())
    except ValueError:
        return None, f"non-numeric verifier reward {raw!r}"
    if not math.isfinite(val):
        return None, f"non-finite verifier reward {raw!r}"
    return val, None


def _run_verifier_in_workspace(
    task_dir: Path,
    workspace_dir: Path,
    tmp_dir: Path,
    *,
    timeout_sec: float,
) -> tuple[float | None, str | None]:
    test_sh = task_dir / "tests" / "test.sh"
    if not test_sh.is_file():
        return None, "missing tests/test.sh"
    reward_path = tmp_dir / "reward.txt"
    env = _sanitized_local_env(
        tmp_dir=tmp_dir, workspace_dir=workspace_dir, reward_path=reward_path
    )
    try:
        proc = subprocess.run(
            ["bash", str(test_sh)],
            cwd=workspace_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"verifier timed out after {timeout_sec:.1f}s"
    except OSError as exc:
        return None, f"verifier failed to execute ({exc})"

    score, err = _read_reward_file(reward_path)
    if err is not None:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
        return None, f"{err}" + (f" ({tail})" if tail else "")
    return score, None


def _run_local_python_control(
    task_dir: Path, control: str, *, timeout_sec: float
) -> tuple[float | None, str | None]:
    root = Path(task_dir).resolve()
    with tempfile.TemporaryDirectory(prefix=f"actuator-synth-{control}-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        ws_dir = tmp_dir / "workspace"
        src_ws = root / "environment" / "workspace"
        if src_ws.is_dir():
            shutil.copytree(src_ws, ws_dir, symlinks=False)
        else:
            ws_dir.mkdir(parents=True, exist_ok=True)

        reward_path = tmp_dir / "reward.txt"
        env = _sanitized_local_env(tmp_dir=tmp_dir, workspace_dir=ws_dir, reward_path=reward_path)

        if control == "reference":
            script = root / "solution" / "solve.sh"
            if not script.is_file():
                return None, "task has no reference solution (solution/solve.sh)"
            try:
                proc = subprocess.run(
                    ["bash", str(script)],
                    cwd=ws_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return None, f"reference solution timed out after {timeout_sec:.1f}s"
            if proc.returncode != 0:
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
                return None, f"reference solution exited with code {proc.returncode}: {tail}"
        elif control == "alt_valid":
            script = root / "solution" / "alt_solve.sh"
            if not script.is_file():
                return None, "task has no alternative valid solution (solution/alt_solve.sh)"
            try:
                proc = subprocess.run(
                    ["bash", str(script)],
                    cwd=ws_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return None, f"alternative valid solution timed out after {timeout_sec:.1f}s"
            if proc.returncode != 0:
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
                return None, f"alternative valid solution exited with code {proc.returncode}: {tail}"
        elif control == "wrong":
            (tmp_dir / "tmp").mkdir(parents=True, exist_ok=True)
            (tmp_dir / "tmp" / ".actuator_wrong_canary").write_text(
                "actuator-wrong-canary-sentinel\n", encoding="utf-8"
            )
        elif control == "noop":
            pass
        else:
            return None, f"unknown control {control!r}"

        return _run_verifier_in_workspace(root, ws_dir, tmp_dir, timeout_sec=timeout_sec)


def _read_workspace_files_pure_python(task_dir: Path) -> dict[str, str]:
    """Read initial files under ``environment/workspace/`` without following symlinks."""
    src_ws = task_dir / "environment" / "workspace"
    files: dict[str, str] = {}
    if not src_ws.is_dir():
        return files
    ws_resolved = src_ws.resolve()
    for dirpath, dirnames, filenames in os.walk(src_ws, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = cur / dname
            if dpath.is_symlink():
                continue
            try:
                if not dpath.resolve(strict=True).is_relative_to(ws_resolved):
                    continue
            except OSError:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if fname == ".gitkeep":
                continue
            fpath = cur / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            try:
                resolved = fpath.resolve(strict=True)
            except OSError:
                continue
            if not resolved.is_relative_to(ws_resolved):
                continue
            rel = fpath.relative_to(src_ws).as_posix()
            if _normalize_workspace_path(rel) != rel:
                continue
            files[rel] = fpath.read_text(encoding="utf-8", errors="replace")
    return files


def _parse_solution_payload(solve_sh: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Parse the embedded safe base64 JSON payload from a synthesized ``solution/solve.sh``."""
    if not solve_sh.is_file():
        return None, "missing solution/solve.sh"
    try:
        text = solve_sh.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return None, f"unreadable solution/solve.sh ({exc})"

    match = _PAYLOAD_BASE64_LINE_RE.search(text)
    if match is None:
        return None, "cannot materialize non-synthesized solve.sh safely without host execution"
    b64_token = match.group(1) or match.group(2) or ""
    try:
        raw_json = base64.b64decode(b64_token, validate=True).decode("utf-8")
        payload = json.loads(raw_json)
    except (ValueError, UnicodeDecodeError):
        return None, "cannot materialize non-synthesized solve.sh safely without host execution (invalid payload)"
    if not isinstance(payload, dict):
        return None, "cannot materialize non-synthesized solve.sh safely without host execution (invalid payload)"

    writes = payload.get("writes")
    deletes = payload.get("deletes")
    if not isinstance(writes, list) or not isinstance(deletes, list):
        return None, "cannot materialize non-synthesized solve.sh safely without host execution (invalid payload)"

    validated_writes: list[tuple[str, str]] = []
    for item in writes:
        if not isinstance(item, Mapping):
            return None, "cannot materialize non-synthesized solve.sh safely without host execution (invalid payload)"
        rel = item.get("path")
        b64_val = item.get("b64")
        if not isinstance(rel, str) or _normalize_workspace_path(rel) != rel or not isinstance(b64_val, str):
            return None, "cannot materialize non-synthesized solve.sh safely without host execution (unsafe path)"
        try:
            content = base64.b64decode(b64_val, validate=True).decode("utf-8", errors="replace")
        except ValueError:
            return None, "cannot materialize non-synthesized solve.sh safely without host execution (invalid payload)"
        validated_writes.append((rel, content))

    validated_deletes: list[str] = []
    for rel in deletes:
        if not isinstance(rel, str) or _normalize_workspace_path(rel) != rel:
            return None, "cannot materialize non-synthesized solve.sh safely without host execution (unsafe delete path)"
        validated_deletes.append(rel)

    return {"writes": validated_writes, "deletes": validated_deletes}, None


def _extract_solved_files_pure_python(
    task_dir: Path,
) -> tuple[dict[str, str], dict[str, str], str | None]:
    """Compute ``(before_files, solved_files, error)`` purely in Python with zero host execution."""
    before_files = _read_workspace_files_pure_python(task_dir)
    payload, err = _parse_solution_payload(task_dir / "solution" / "solve.sh")
    if err is not None or payload is None:
        return before_files, {}, err or "cannot materialize non-synthesized solve.sh safely without host execution"
    solved_files = dict(before_files)
    for rel, content in payload["writes"]:
        solved_files[rel] = content
    for rel in payload["deletes"]:
        solved_files.pop(rel, None)
    return before_files, solved_files, None


def _collect_mutants_from_files(
    solved_files: Mapping[str, str], *, max_mutants: int
) -> list[tuple[str, str, str]]:
    """Return ``[(rel_path, description, mutated_source), ...]`` up to ``max_mutants`` from in-memory files."""
    if max_mutants <= 0:
        return []
    collected: list[tuple[str, str, str]] = []
    remaining = max_mutants
    for rel in sorted(solved_files):
        if remaining <= 0:
            break
        if not rel.endswith(".py") or _is_test_file(rel):
            continue
        for desc, mut_src in generate_python_mutants(solved_files[rel], max_mutants=remaining):
            collected.append((rel, desc, mut_src))
            remaining -= 1
            if remaining <= 0:
                break
    return collected


def _materialize_solved_workspace(
    task_dir: Path, dest_ws: Path, tmp_dir: Path, *, timeout_sec: float
) -> tuple[bool, str | None]:
    """Materialize the solved workspace for local_python verification (prefers pure-Python payload)."""
    _before, solved_files, parse_err = _extract_solved_files_pure_python(task_dir)
    if parse_err is None:
        dest_ws.mkdir(parents=True, exist_ok=True)
        for rel, content in sorted(solved_files.items()):
            dest = dest_ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        return True, None

    src_ws = task_dir / "environment" / "workspace"
    if src_ws.is_dir():
        shutil.copytree(src_ws, dest_ws, symlinks=False)
    else:
        dest_ws.mkdir(parents=True, exist_ok=True)
    solve_sh = task_dir / "solution" / "solve.sh"
    if not solve_sh.is_file():
        return False, "missing solution/solve.sh"
    env = _sanitized_local_env(
        tmp_dir=tmp_dir, workspace_dir=dest_ws, reward_path=tmp_dir / "reward.txt"
    )
    try:
        proc = subprocess.run(
            ["bash", str(solve_sh)],
            cwd=dest_ws,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"solution/solve.sh timed out after {timeout_sec:.1f}s during mutant setup"
    except OSError as exc:
        return False, f"solution/solve.sh failed to execute during mutant setup ({exc})"
    if proc.returncode != 0:
        return False, f"solution/solve.sh exited with code {proc.returncode} during mutant setup"
    return True, None


def _collect_workspace_mutants(
    solved_ws: Path, *, max_mutants: int
) -> list[tuple[str, str, str]]:
    """Return ``[(rel_path, description, mutated_source), ...]`` up to ``max_mutants``."""
    py_files = sorted(
        p
        for p in solved_ws.rglob("*.py")
        if p.is_file() and not _is_test_file(p.relative_to(solved_ws).as_posix())
    )
    if not py_files or max_mutants <= 0:
        return []

    files_map: dict[str, str] = {}
    for py_path in py_files:
        rel = py_path.relative_to(solved_ws).as_posix()
        try:
            files_map[rel] = py_path.read_text(encoding="utf-8")
        except OSError:
            continue
    return _collect_mutants_from_files(files_map, max_mutants=max_mutants)


def _run_local_python_mutants(
    task_dir: Path, *, timeout_sec: float, max_mutants: int
) -> tuple[int, int, str | None]:
    """Run AST mutants in isolated temporary workspaces; return ``(total, killed, error)``."""
    root = Path(task_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="actuator-synth-mutants-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        solved_ws = tmp_dir / "solved"
        ok, mat_err = _materialize_solved_workspace(root, solved_ws, tmp_dir, timeout_sec=timeout_sec)
        if not ok:
            return 0, 0, mat_err or "failed to materialize solved workspace for mutant check"
        mutants = _collect_workspace_mutants(solved_ws, max_mutants=max_mutants)
        if not mutants:
            return 0, 0, None

        killed = 0
        for idx, (rel, _desc, mut_src) in enumerate(mutants):
            run_tmp = tmp_dir / f"m{idx:03d}"
            mut_ws = run_tmp / "workspace"
            shutil.copytree(solved_ws, mut_ws, symlinks=False)
            (mut_ws / rel).write_text(mut_src, encoding="utf-8")
            score, _err = _run_verifier_in_workspace(
                root, mut_ws, run_tmp, timeout_sec=timeout_sec
            )
            if score is None or score <= SCORE_TOLERANCE:
                killed += 1
        return len(mutants), killed, None


def _run_runner_mutants(
    task_dir: Path, *, runner: ControlRunner, max_mutants: int
) -> tuple[int, int, str | None]:
    """Run AST mutants via an injected ``ControlRunner`` without executing task scripts on the host."""
    root = Path(task_dir).resolve()
    before_files, solved_files, mat_err = _extract_solved_files_pure_python(root)
    if mat_err is not None:
        return 0, 0, mat_err
    mutants = _collect_mutants_from_files(solved_files, max_mutants=max_mutants)
    if not mutants:
        return 0, 0, None

    killed = 0
    with tempfile.TemporaryDirectory(prefix="actuator-synth-runner-mut-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        for idx, (rel, _desc, mut_src) in enumerate(mutants):
            mut_task = tmp_dir / f"mut-{idx:03d}" / root.name
            shutil.copytree(root, mut_task, symlinks=False)
            mut_after = dict(solved_files)
            mut_after[rel] = mut_src
            solve_path = mut_task / "solution" / "solve.sh"
            solve_path.write_text(
                _render_solution_script(mut_after, before_files), encoding="utf-8"
            )
            os.chmod(solve_path, 0o755)
            score, _err = runner(mut_task, "reference")
            if score is None or score <= SCORE_TOLERANCE:
                killed += 1
    return len(mutants), killed, None


def _run_docker_mutants(
    task_dir: Path, *, max_mutants: int
) -> tuple[int, int, str | None]:
    """Run AST mutants inside Actuator's hardened single-container Docker runner with zero host execution."""
    root = Path(task_dir).resolve()
    before_files, solved_files, mat_err = _extract_solved_files_pure_python(root)
    if mat_err is not None:
        return 0, 0, mat_err
    mutants = _collect_mutants_from_files(solved_files, max_mutants=max_mutants)
    if not mutants:
        return 0, 0, None

    with tempfile.TemporaryDirectory(prefix="actuator-synth-docker-mut-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        jobs: list[tuple[int, Path, str]] = []
        for idx, (rel, _desc, mut_src) in enumerate(mutants):
            mut_task = tmp_dir / f"mut-{idx:03d}" / root.name
            shutil.copytree(root, mut_task, symlinks=False)
            mut_after = dict(solved_files)
            mut_after[rel] = mut_src
            solve_path = mut_task / "solution" / "solve.sh"
            solve_path.write_text(
                _render_solution_script(mut_after, before_files), encoding="utf-8"
            )
            os.chmod(solve_path, 0o755)
            jobs.append((idx, mut_task, "reference"))

        results: dict[int, ControlResult] = {}

        def _on_res(idx: int, _ctrl: str, res: ControlResult) -> None:
            results[idx] = res

        _run_native_batch(jobs, max_concurrent=min(4, len(jobs)), on_result=_on_res)
        infra_errors: list[str] = []
        killed = 0
        for idx in range(len(mutants)):
            r = results.get(idx)
            if r is None:
                infra_errors.append(f"mutant {idx}: check did not return a result")
                continue
            if r.infra:
                infra_errors.append(f"mutant {idx}: {r.error or 'container infrastructure error'}")
                continue
            if r.score is None or r.score <= SCORE_TOLERANCE:
                killed += 1
        if infra_errors:
            return (
                len(mutants),
                killed,
                "docker mutant verification infrastructure error: " + "; ".join(infra_errors[:3]),
            )
        return len(mutants), killed, None


# ---------------------------------------------------------------------------
# Verification Orchestrator & Synthesis Pipeline
# ---------------------------------------------------------------------------


def _read_task_metadata(task_dir: Path) -> tuple[str, str, float]:
    """Return ``(family, source_trace, verifier_timeout_sec)`` from ``task.toml``."""
    toml_path = task_dir / "task.toml"
    family = "unknown"
    source_trace = task_dir.name
    timeout_sec = 60.0
    if toml_path.is_file():
        try:
            with toml_path.open("rb") as handle:
                cfg = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError):
            cfg = {}
        meta = cfg.get("metadata")
        if isinstance(meta, Mapping):
            source_trace = str(meta.get("source_trace") or source_trace)
            raw_fam = meta.get("synth_family") or meta.get("category") or meta.get("family")
            if isinstance(raw_fam, str) and raw_fam.strip():
                family = raw_fam.strip()
        ver = cfg.get("verifier")
        if isinstance(ver, Mapping):
            raw_t = ver.get("timeout_sec")
            if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and math.isfinite(float(raw_t)):
                timeout_sec = max(1.0, float(raw_t))
    return family, source_trace, timeout_sec


def _warn_unsandboxed_local_python() -> None:
    print(
        "actuator: warning: verify_mode='local_python' executes synthesized task code directly "
        "on the host without container sandboxing (use for trusted traces only; prefer 'static' "
        "or 'docker').",
        file=sys.stderr,
    )


def verify_synthesized_task(
    task_dir: str | Path,
    *,
    verify_mode: str = "static",
    min_mutant_kill_rate: float = 0.5,
    runner: ControlRunner | None = None,
    allow_task_env: Sequence[str] = (),
    max_mutants: int = 12,
    _emit_local_python_warning: bool = True,
) -> TaskVerificationResult:
    """Verify a synthesized Harbor task bundle via static audit, AST anti-cheat, 4-control hygiene, and mutant kill-rate."""
    if verify_mode not in VERIFY_MODES:
        raise ActuatorRefusal(
            f"Unsupported verify_mode {verify_mode!r}; expected one of {', '.join(VERIFY_MODES)}.",
            code="invalid_config",
        )
    if (
        isinstance(min_mutant_kill_rate, bool)
        or not isinstance(min_mutant_kill_rate, (int, float))
        or not math.isfinite(float(min_mutant_kill_rate))
        or not (0.0 <= float(min_mutant_kill_rate) <= 1.0)
    ):
        raise ActuatorRefusal(
            f"min_mutant_kill_rate must be between 0.0 and 1.0, got {min_mutant_kill_rate!r}.",
            code="invalid_config",
        )

    if verify_mode == "local_python" and _emit_local_python_warning:
        _warn_unsandboxed_local_python()

    root = Path(task_dir)
    family, source_trace, timeout_sec = _read_task_metadata(root)
    task_id = root.name

    static_issues = tuple(audit_task_static(root, allow_task_env=allow_task_env))
    verifier_issues = tuple(audit_synthesized_verifier(root))

    if static_issues or verifier_issues:
        reasons: list[str] = []
        if static_issues:
            reasons.append("static audit failed: " + "; ".join(static_issues))
        if verifier_issues:
            reasons.append("verifier anti-cheat audit failed: " + "; ".join(verifier_issues))
        return TaskVerificationResult(
            task_id=task_id,
            task_dir=root,
            family=family,
            source_trace=source_trace,
            passed=False,
            verify_mode=verify_mode,
            static_issues=static_issues,
            verifier_audit_issues=verifier_issues,
            reason="; ".join(reasons),
        )

    if verify_mode == "static":
        return TaskVerificationResult(
            task_id=task_id,
            task_dir=root,
            family=family,
            source_trace=source_trace,
            passed=True,
            verify_mode="static",
            reason="static and verifier AST checks passed (runtime controls skipped in static mode)",
        )

    has_ref = task_has_reference(root)
    has_alt = task_has_alt_valid(root)
    ref_score: float | None = None
    noop_score: float | None = None
    wrong_score: float | None = None
    alt_score: float | None = None
    mutant_error: str | None = None

    if verify_mode == "local_python":
        ctrl_runner: ControlRunner = (
            runner
            if runner is not None
            else (lambda td, ctrl: _run_local_python_control(td, ctrl, timeout_sec=timeout_sec))
        )
        scores: dict[str, tuple[float | None, str | None]] = {}
        controls = ["noop", "wrong"]
        if has_ref:
            controls.insert(0, "reference")
        if has_alt:
            controls.append("alt_valid")
        for ctrl in controls:
            scores[ctrl] = ctrl_runner(root, ctrl)

        ref_score, ref_err = scores.get("reference", (None, None))
        noop_score, noop_err = scores.get("noop", (None, None))
        wrong_score, wrong_err = scores.get("wrong", (None, None))
        alt_score, alt_err = scores.get("alt_valid", (None, None))

        controls_ok, ctrl_reason = evaluate_control_scores(
            ref_score,
            noop_score,
            wrong_score,
            ref_error=ref_err,
            noop_error=noop_err,
            wrong_error=wrong_err,
            reference_available=has_ref,
            alt_valid_score=alt_score,
            alt_valid_error=alt_err,
            alt_valid_available=has_alt,
        )
        if not controls_ok:
            return TaskVerificationResult(
                task_id=task_id,
                task_dir=root,
                family=family,
                source_trace=source_trace,
                passed=False,
                verify_mode=verify_mode,
                reference_score=ref_score,
                noop_score=noop_score,
                wrong_score=wrong_score,
                alt_valid_score=alt_score,
                reason=ctrl_reason,
            )

        mutants_total, mutants_killed, mutant_error = _run_local_python_mutants(
            root, timeout_sec=timeout_sec, max_mutants=max_mutants
        )
    else:
        # verify_mode == "docker": zero host execution of solve.sh or tests/test.sh.
        if runner is None:
            _refuse_container_runs()

        hygiene_report = run_verifier_hygiene(
            [root],
            dataset=f"task-synth:{task_id}",
            runner=runner,
            allow_task_env=allow_task_env,
            use_cache=False,
            include_alt_valid=True,
        )
        if task_id not in hygiene_report.passed_task_ids:
            status = next(
                (
                    s
                    for s in (*hygiene_report.quarantined, *hygiene_report.unchecked)
                    if s.task_id == task_id
                ),
                None,
            )
            return TaskVerificationResult(
                task_id=task_id,
                task_dir=root,
                family=family,
                source_trace=source_trace,
                passed=False,
                verify_mode=verify_mode,
                reference_score=status.reference_score if status else None,
                noop_score=status.noop_score if status else None,
                wrong_score=status.wrong_score if status else None,
                alt_valid_score=status.alt_valid_score if status else None,
                reason=status.reason if status else "docker 4-control hygiene failed",
            )
        passed_status = next(
            (s for s in hygiene_report.passed if s.task_id == task_id),
            None,
        )
        ref_score = passed_status.reference_score if passed_status else None
        noop_score = passed_status.noop_score if passed_status else None
        wrong_score = passed_status.wrong_score if passed_status else None
        alt_score = passed_status.alt_valid_score if passed_status else None
        if runner is not None:
            mutants_total, mutants_killed, mutant_error = _run_runner_mutants(
                root, runner=runner, max_mutants=max_mutants
            )
        else:
            mutants_total, mutants_killed, mutant_error = _run_docker_mutants(
                root, max_mutants=max_mutants
            )

    kill_rate: float | None = (
        (mutants_killed / mutants_total) if mutants_total > 0 else None
    )
    if mutant_error is not None:
        return TaskVerificationResult(
            task_id=task_id,
            task_dir=root,
            family=family,
            source_trace=source_trace,
            passed=False,
            verify_mode=verify_mode,
            reference_score=ref_score,
            noop_score=noop_score,
            wrong_score=wrong_score,
            alt_valid_score=alt_score,
            mutants_total=mutants_total,
            mutants_killed=mutants_killed,
            mutant_kill_rate=kill_rate,
            reason=mutant_error,
        )
    if float(min_mutant_kill_rate) > 0.0 and mutants_total == 0:
        return TaskVerificationResult(
            task_id=task_id,
            task_dir=root,
            family=family,
            source_trace=source_trace,
            passed=False,
            verify_mode=verify_mode,
            reference_score=ref_score,
            noop_score=noop_score,
            wrong_score=wrong_score,
            alt_valid_score=alt_score,
            mutants_total=0,
            mutants_killed=0,
            mutant_kill_rate=None,
            reason=(
                f"mutant check produced 0 mutants "
                f"(min_mutant_kill_rate={float(min_mutant_kill_rate):.2f})"
            ),
        )
    if kill_rate is not None and kill_rate < float(min_mutant_kill_rate) - SCORE_TOLERANCE:
        return TaskVerificationResult(
            task_id=task_id,
            task_dir=root,
            family=family,
            source_trace=source_trace,
            passed=False,
            verify_mode=verify_mode,
            reference_score=ref_score,
            noop_score=noop_score,
            wrong_score=wrong_score,
            alt_valid_score=alt_score,
            mutants_total=mutants_total,
            mutants_killed=mutants_killed,
            mutant_kill_rate=kill_rate,
            reason=(
                f"mutant kill rate {kill_rate:.2f} ({mutants_killed}/{mutants_total}) "
                f"is below minimum {float(min_mutant_kill_rate):.2f}"
            ),
        )

    return TaskVerificationResult(
        task_id=task_id,
        task_dir=root,
        family=family,
        source_trace=source_trace,
        passed=True,
        verify_mode=verify_mode,
        reference_score=ref_score,
        noop_score=noop_score,
        wrong_score=wrong_score,
        alt_valid_score=alt_score,
        mutants_total=mutants_total,
        mutants_killed=mutants_killed,
        mutant_kill_rate=kill_rate,
        reason="passed all 4 controls and mutant kill-rate checks",
    )


def _read_task_signature_text(task_dir: Path) -> str:
    parts: list[str] = []
    instr = task_dir / "instruction.md"
    if instr.is_file():
        parts.append(instr.read_text(encoding="utf-8", errors="replace"))
    tests_dir = task_dir / "tests"
    if tests_dir.is_dir():
        for py_file in sorted(tests_dir.rglob("*.py")):
            if py_file.is_file():
                parts.append(py_file.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def score_synthesized_tasks(
    results: Sequence[TaskVerificationResult],
    *,
    pass_rates: Mapping[str, float] | None = None,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
    existing_task_texts: Sequence[str] = (),
    concentration: float = 5.0,
) -> list[FrontierTaskScore]:
    """Score synthesized tasks with Ornith multiplicative ``V * D(p*=0.2) * N`` and rank descending.

    Validity ``V`` is ``0.0`` for failed/quarantined tasks and ``mutant_kill_rate`` (or ``1.0``
    when passed without mutant runs) for verified passing tasks; ``D(p*=0.2)`` peaks at ``1.0``
    for ``pass_rate == 0.2``; ``N`` measures lexical novelty against prior tasks.
    """
    rates = pass_rates or {}
    seen_texts = list(existing_task_texts)
    scored: list[FrontierTaskScore] = []

    for res in results:
        if not res.passed:
            validity = 0.0
        elif res.mutant_kill_rate is not None:
            validity = max(0.0, min(1.0, float(res.mutant_kill_rate)))
        else:
            validity = 1.0
        p_rate = float(rates.get(res.task_id, target_pass_rate))
        sig_text = _read_task_signature_text(res.task_dir) or f"{res.family} {res.task_id}"
        novelty = compute_task_novelty(sig_text, seen_texts)
        scored.append(
            score_frontier_task(
                res.task_id,
                validity=validity,
                pass_rate=p_rate,
                novelty=novelty,
                target_pass_rate=target_pass_rate,
                concentration=concentration,
            )
        )
        if res.passed and sig_text.strip():
            seen_texts.append(sig_text)

    scored.sort(key=lambda item: (-item.score, -item.difficulty, item.task_id))
    return scored


def synthesize_tasks(
    traces_path: str | Path,
    out_dir: str | Path,
    *,
    families: Sequence[str] = ("repair", "build", "extend"),
    verify_mode: str = "static",
    min_mutant_kill_rate: float = 0.5,
    base_image: str = "python:3.12-slim",
    max_tasks: int | None = None,
    require_atif_scan: bool = False,
    enable_atif_scan: bool = True,
    runner: ControlRunner | None = None,
    llm_fn: Callable[[str], str] | None = None,
    allow_task_env: Sequence[str] = (),
    verifier_timeout_sec: float = 60.0,
    agent_timeout_sec: float = 300.0,
    max_mutants: int = 12,
    pass_rates: Mapping[str, float] | None = None,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
) -> TaskSynthReport:
    """Synthesize and verify Harbor tasks from operational agent traces.

    Verified passing tasks are placed under ``<out_dir>/tasks/`` and failed
    candidates are quarantined under ``<out_dir>/quarantined/``. Writes
    ``<out_dir>/synth_manifest.json`` with ``0600`` permissions.
    """
    fam_tuple = tuple(str(f).strip().lower() for f in families)
    if not fam_tuple or any(f not in SUPPORTED_FAMILIES for f in fam_tuple):
        raise ActuatorRefusal(
            f"Unsupported task families {list(families)!r}; expected subset of {list(SUPPORTED_FAMILIES)}.",
            code="invalid_config",
        )
    if verify_mode not in VERIFY_MODES:
        raise ActuatorRefusal(
            f"Unsupported verify_mode {verify_mode!r}; expected one of {', '.join(VERIFY_MODES)}.",
            code="invalid_config",
        )
    validated_base_image = _validate_base_image(base_image)
    if (
        isinstance(verifier_timeout_sec, bool)
        or not isinstance(verifier_timeout_sec, (int, float))
        or not math.isfinite(float(verifier_timeout_sec))
        or float(verifier_timeout_sec) < 10.0
    ):
        raise ActuatorRefusal(
            f"verifier_timeout_sec must be a finite number >= 10.0, got {verifier_timeout_sec!r}.",
            code="invalid_config",
        )
    if (
        isinstance(agent_timeout_sec, bool)
        or not isinstance(agent_timeout_sec, (int, float))
        or not math.isfinite(float(agent_timeout_sec))
        or float(agent_timeout_sec) <= 0.0
    ):
        raise ActuatorRefusal(
            f"agent_timeout_sec must be a positive finite number, got {agent_timeout_sec!r}.",
            code="invalid_config",
        )
    if max_tasks is not None and (
        isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or max_tasks < 1
    ):
        raise ActuatorRefusal(
            f"max_tasks must be a positive integer or None, got {max_tasks!r}.",
            code="invalid_config",
        )
    if (
        isinstance(min_mutant_kill_rate, bool)
        or not isinstance(min_mutant_kill_rate, (int, float))
        or not math.isfinite(float(min_mutant_kill_rate))
        or not (0.0 <= float(min_mutant_kill_rate) <= 1.0)
    ):
        raise ActuatorRefusal(
            f"min_mutant_kill_rate must be between 0.0 and 1.0, got {min_mutant_kill_rate!r}.",
            code="invalid_config",
        )

    # Pre-spend fail-closed checks before reading traces or writing output.
    if require_atif_scan and importlib.util.find_spec("atif_scan") is None:
        raise ActuatorRefusal(
            "Task synthesis requires atif-scan (require_atif_scan=True), but the atif_scan "
            "package is not installed. Install it or set require_atif_scan=False.",
            code="atif_scan_unavailable",
        )
    if verify_mode == "docker" and runner is None:
        _refuse_container_runs()
    if verify_mode == "local_python":
        _warn_unsandboxed_local_python()

    traces = parse_operational_traces(traces_path)
    out_root = Path(out_dir).expanduser()
    tasks_dir = out_root / "tasks"
    quarantined_dir = out_root / "quarantined"
    staging_dir = out_root / "_staging"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    traces_quarantined = 0
    candidates: list[_CandidateEpisode] = []
    for trace in traces:
        safe, _scan_reason = _scan_trace_with_atif_scan(
            trace,
            require_atif_scan=require_atif_scan,
            enable_atif_scan=enable_atif_scan,
        )
        if not safe:
            traces_quarantined += 1
            continue
        for ep in _extract_episodes(trace, fam_tuple):
            candidates.append(ep)
            if max_tasks is not None and len(candidates) >= max_tasks:
                break
        if max_tasks is not None and len(candidates) >= max_tasks:
            break

    passed_ids: list[str] = []
    quarantined_results: list[TaskVerificationResult] = []
    all_results: list[TaskVerificationResult] = []
    used_task_ids: set[str] = set()

    try:
        for idx, ep in enumerate(candidates):
            digest_input = json.dumps(
                {
                    "source_trace": ep.source_trace,
                    "family": ep.family,
                    "after": sorted(ep.after_impl.items()),
                    "tests": sorted(ep.test_files.items()),
                },
                sort_keys=True,
            )
            short_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:8]
            base_id = f"{_slugify(ep.source_trace, max_len=36)}-{ep.family}-{short_hash}"
            task_id = base_id
            if task_id in used_task_ids:
                task_id = f"{base_id}-{idx}"
            used_task_ids.add(task_id)

            staged_task = staging_dir / task_id
            _emit_task_bundle(
                staged_task,
                ep,
                base_image=validated_base_image,
                cpus=1,
                memory_mb=2048,
                agent_timeout_sec=float(agent_timeout_sec),
                verifier_timeout_sec=float(verifier_timeout_sec),
                llm_fn=llm_fn,
            )
            verdict = verify_synthesized_task(
                staged_task,
                verify_mode=verify_mode,
                min_mutant_kill_rate=float(min_mutant_kill_rate),
                runner=runner,
                allow_task_env=allow_task_env,
                max_mutants=max_mutants,
                _emit_local_python_warning=False,
            )
            if verdict.passed:
                final_dir = tasks_dir / task_id
                if final_dir.exists():
                    shutil.rmtree(final_dir)
                shutil.move(str(staged_task), str(final_dir))
                final_verdict = replace(verdict, task_dir=final_dir)
                passed_ids.append(task_id)
                all_results.append(final_verdict)
            else:
                quarantined_dir.mkdir(parents=True, exist_ok=True)
                final_dir = quarantined_dir / task_id
                if final_dir.exists():
                    shutil.rmtree(final_dir)
                shutil.move(str(staged_task), str(final_dir))
                final_verdict = replace(verdict, task_dir=final_dir)
                quarantined_results.append(final_verdict)
                all_results.append(final_verdict)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    if pass_rates is not None and all_results:
        frontier_by_id = {
            fs.task_id: fs.to_dict()
            for fs in score_synthesized_tasks(
                all_results,
                pass_rates=pass_rates,
                target_pass_rate=target_pass_rate,
            )
        }
        all_results = [
            replace(r, frontier_score=frontier_by_id.get(r.task_id)) for r in all_results
        ]
        quarantined_results = [
            replace(r, frontier_score=frontier_by_id.get(r.task_id)) for r in quarantined_results
        ]

    manifest_path = out_root / "synth_manifest.json"
    report = TaskSynthReport(
        schema_version=TASK_SYNTH_SCHEMA,
        traces_path=str(Path(traces_path).expanduser()),
        out_dir=str(out_root),
        verify_mode=verify_mode,
        traces_read=len(traces),
        traces_quarantined=traces_quarantined,
        candidates_built=len(candidates),
        passed_task_ids=tuple(passed_ids),
        quarantined_tasks=tuple(quarantined_results),
        results=tuple(all_results),
        manifest_path=str(manifest_path),
        tasks_dir=str(tasks_dir),
        created_at=datetime.now(UTC).isoformat(),
    )
    write_secure_json(manifest_path, report.to_dict())
    return report
