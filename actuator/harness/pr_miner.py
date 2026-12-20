"""Git history, pull-request diff, and compiler-error session recovery miner.

Pure Python standard library plus Actuator's PII/secret redactor, trace
importers, and provenance digest helpers (zero ``torch`` or heavy ML imports).

Supports two complementary recovery-data mining modes:

1. **Git / PR Mining** (:func:`mine_git_history`, :func:`mine_pr_export`):
   Extracts real bug-fix, revert, and test-fix commits from local Git
   repositories (or exported pull-request JSON/JSONL) into TRL/MLX-compatible
   SFT recovery rows (``prompt`` + ``completion``) and DPO preference pairs
   (``prompt``, ``chosen``, ``rejected``) with exact repository provenance.
2. **Agent Session Compiler-Error Recovery Mining** (:func:`mine_session_traces`):
   Scans normalized agent trajectories (from :mod:`actuator.harness.traces` or
   JSONL session logs) for ``(failed attempt -> compiler/test error -> verified
   fixing attempt)`` recovery trajectories, emitting both SFT recovery rows and
   ``(chosen=verified_fix, rejected=failing_attempt)`` DPO pairs.

Every emitted row is scrubbed through :func:`actuator.data.quality.scrub_dataset_pii`
and stamped with deterministic SHA-256 provenance compatible with
:mod:`actuator.audit.receipt`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.audit.provenance import capture_run_provenance, config_digest
from actuator.data.quality import (
    scrub_dataset_pii,
    strip_encrypted_reasoning_blocks,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.providers import mask_pii_and_secrets
from actuator.harness.traces import (
    CapturedTrace,
    ToolCallRecord,
    TraceFormat,
    TraceTurn,
    is_tool_error_turn,
    load_traces,
)

__all__ = [
    "DEFAULT_GIT_TIMEOUT_SEC",
    "DEFAULT_MAX_DIFF_CHARS",
    "MineArtifactPaths",
    "MineResult",
    "mine_git_history",
    "mine_pr_export",
    "mine_session_traces",
    "write_mine_artifacts",
]

DEFAULT_GIT_TIMEOUT_SEC = 15.0
DEFAULT_MAX_DIFF_CHARS = 16_000
ROW_PROVENANCE_SCHEMA = "actuator.pr_miner.row/v1"
MANIFEST_SCHEMA = "actuator.pr_miner.manifest/v1"

# Strict ref validator: never allow leading '-' (blocks git option injection)
# or whitespace/control characters.
_SAFE_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@^~:+-]*$")
_SAFE_SINCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .:_/@+-]*$")

_FIX_COMMIT_RE = re.compile(
    r"\b(?:fix(?:es|ed|ing)?|bug(?:fix)?|patch(?:ed)?|revert(?:s|ed)?|"
    r"hotfix|repair(?:s|ed)?|resolv(?:e|es|ed)|broken|compil(?:e|er|ation)|"
    r"build|lint|typecheck|mypy|ruff|pytest|test(?:s|ing)?|ci|regression|"
    r"crash(?:es|ed)?|error|fail(?:s|ed|ure|ing)?)\b",
    re.IGNORECASE,
)

_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|specs?|__tests__)/|(?:^|/)test_[^/]+\.|_test\.[^/]+$|\.spec\.[^/]+$",
    re.IGNORECASE,
)

_COMPILER_OR_TEST_ERROR_RE = re.compile(
    r"(?:error:|fatal error:|compilation failed|build failed|undefined reference|"
    r"syntaxerror|typeerror|nameerror|valueerror|importerror|modulenotfounderror|"
    r"attributeerror|assertionerror|runtimeerror|segmentation fault|"
    r"cuda error|triton\.compiler|nvcc fatal|error\[E\d+\]|"
    r"traceback \(most recent call last\):|\bFAILED\b|pytest.*failed|"
    r"mypy.*error|non-zero exit|exit[_\s-]*code\s*[:=]\s*[1-9]\d*)",
    re.IGNORECASE,
)

_VERIFY_PASS_RE = re.compile(
    r"(?:\b\d+\s+passed\b|\ball\s+\d*\s*(?:tests?|checks?)\s+passed\b|"
    r"\btest(?:s|\s+suite)?\s+passed\b|\bRan\s+\d+\s+tests?\b[\s\S]*\bOK\b|"
    r"\btest result:\s*ok\b|\bbuild succeeded\b|\bcompiled successfully\b|"
    r"\bcompilation succeeded\b|\bAll checks passed\b|\bSuccess:\s+no issues found\b|"
    r"\bPASS:\s+\S|\bPASSED\b)",
    re.IGNORECASE,
)

_VERIFY_TOOL_NAMES = frozenset(
    {
        "pytest",
        "unittest",
        "nosetests",
        "tox",
        "nox",
        "mypy",
        "pyright",
        "ruff",
        "flake8",
        "pylint",
        "eslint",
        "tsc",
        "nvcc",
        "gcc",
        "g++",
        "clang",
        "clang++",
        "rustc",
        "javac",
        "cmake",
        "ctest",
        "ninja",
        "make",
        "cargo",
        "jest",
        "vitest",
        "mocha",
        "test",
        "tests",
        "run_tests",
        "run_test",
        "run_checks",
        "check",
        "verify",
        "compile",
        "build",
        "lint",
        "typecheck",
    }
)

_NON_VERIFY_TOOL_NAMES = frozenset(
    {
        "cat",
        "ls",
        "ll",
        "dir",
        "head",
        "tail",
        "read_file",
        "view_file",
        "open_file",
        "grep",
        "rg",
        "find",
        "fd",
        "pwd",
        "echo",
        "printf",
        "stat",
        "tree",
        "wc",
        "which",
        "whoami",
        "env",
        "printenv",
        "write_file",
        "edit_file",
        "apply_patch",
        "create_file",
        "mkdir",
        "touch",
        "cp",
        "mv",
        "rm",
    }
)

_VERIFY_SHELL_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*|&&\s*|\|\|\s*)"
    r"(?:(?:env\s+(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*)?"
    r"(?:python3?|uv\s+run(?:\s+python3?)?)\s+-m\s+(?:pytest|unittest|py_compile|compileall|mypy|ruff|flake8|pylint|tox|nox)"
    r"|(?:uv\s+run\s+|poetry\s+run\s+|npx\s+)?"
    r"(?:pytest|unittest|nosetests|tox|nox|mypy|pyright|ruff|flake8|pylint|eslint|tsc|vitest|jest|mocha|"
    r"nvcc|gcc|g\+\+|clang(?:\+\+)?|rustc|javac|ctest|cmake|ninja|py_compile)"
    r"|cargo\s+(?:test|check|build|clippy|nextest)\b"
    r"|go\s+(?:test|build|vet)\b"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:test|run\s+(?:test|build|lint|typecheck|check))\b"
    r"|make\s+(?:test|check|build|all|lint)\b"
    r"|(?:mvn|gradle|\./gradlew)\s+(?:test|check|build|compile|verify)\b)",
    re.IGNORECASE,
)

_SENSITIVE_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx"})
_SENSITIVE_SUBSTRINGS = ("id_rsa", "id_ed25519", "credentials")

_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Za-z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Za-z0-9 ]*PRIVATE KEY-----|$)"
)
_URL_CRED_RE = re.compile(
    r"\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|http|https|ftp|sftp)://[^/\s:@'\"`]+:)([^/\s'\"`]+)(@[A-Za-z0-9._\-\[\]:]+)",
    re.IGNORECASE,
)
_SECRET_KEY_STEM = (
    r"[A-Za-z0-9_-]*(?:"
    r"PASSWORD|PASSWD|DB[-_]?PASS(?:WORD)?|SECRET[-_]?KEY|CLIENT[-_]?SECRET|SECRET|"
    r"X[-_]?API[-_]?KEY|API[-_]?KEY|ACCESS[-_]?KEY|PRIVATE[-_]?KEY|"
    r"AUTH[-_]?TOKEN|ACCESS[-_]?TOKEN|REFRESH[-_]?TOKEN|BEARER[-_]?TOKEN|TOKEN"
    r")"
)
_AWS_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(AWS_SECRET_ACCESS_KEY['\"]?\]?\s*[:=]\s*)(['\"]?)([A-Za-z0-9/+=_-]{8,})\2"
)
_SECRET_ASSIGN_QUOTED_RE = re.compile(
    rf"(?i)\b({_SECRET_KEY_STEM}['\"]?\]?\s*[:=]\s*)"
    r"(['\"])([^'\"\n\r]{4,})\2"
)
_SECRET_ASSIGN_UNQUOTED_RE = re.compile(
    rf"(?i)\b({_SECRET_KEY_STEM}['\"]?\]?\s*[:=]\s*)"
    r"([^\s'\"#,;}{)\]]{6,})"
)
_HIGH_ENTROPY_ASSIGN_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_-]{1,63}['\"]?\]?\s*[:=]\s*)(['\"]?)([A-Za-z0-9+/=_\-]{20,})\2"
)
_NON_SECRET_LITERALS = frozenset(
    {
        "none",
        "null",
        "true",
        "false",
        "str",
        "int",
        "float",
        "bool",
        "any",
        "optional",
        "bytes",
        "dict",
        "list",
        "required",
        "changeme",
        "example",
        "placeholder",
        "redacted",
    }
)
_HEX_ONLY_RE = re.compile(r"^[0-9a-f]{32,64}$")
_SENSITIVE_DIFF_HEADER_RE = re.compile(r"^(?:diff --git a/|--- a/|\+\+\+ b/)(.+)$", re.MULTILINE)

_PR_PASS_STATUSES = frozenset({"merged", "approved", "passed", "success", "green", "accepted"})
_PR_FAIL_STATUSES = frozenset(
    {"changes_requested", "failed", "failure", "rejected", "error", "red", "ci_failed"}
)


@dataclass(frozen=True)
class MineResult:
    """Structured result emitted by Git, PR, or session recovery miners."""

    source_mode: Literal["git_history", "pr_export", "session_trace"]
    source_path: str
    sft_rows: tuple[dict[str, Any], ...]
    dpo_rows: tuple[dict[str, Any], ...]
    pii_report: dict[str, Any]
    encrypted_blocks_stripped: int = 0
    commits_or_records_scanned: int = 0
    matched_records: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source_mode": self.source_mode,
            "source_path": self.source_path,
            "sft_count": len(self.sft_rows),
            "dpo_count": len(self.dpo_rows),
            "commits_or_records_scanned": self.commits_or_records_scanned,
            "matched_records": self.matched_records,
            "encrypted_blocks_stripped": self.encrypted_blocks_stripped,
            "pii_report": dict(self.pii_report),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MineArtifactPaths:
    """Paths and cryptographic digests of written mining artifacts."""

    out_dir: Path
    sft_path: Path
    dpo_path: Path
    manifest_path: Path
    sft_sha256: str
    dpo_sha256: str
    manifest_sha256: str
    sft_count: int
    dpo_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "sft_path": str(self.sft_path),
            "dpo_path": str(self.dpo_path),
            "manifest_path": str(self.manifest_path),
            "sft_sha256": self.sft_sha256,
            "dpo_sha256": self.dpo_sha256,
            "manifest_sha256": self.manifest_sha256,
            "sft_count": self.sft_count,
            "dpo_count": self.dpo_count,
        }


def _validate_git_ref(ref: str, *, label: str = "git ref") -> str:
    cleaned = ref.strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith("-"):
        raise ActuatorRefusal(f"Invalid {label}: {ref!r}")
    if ".." in cleaned and cleaned.startswith(".."):
        raise ActuatorRefusal(f"Invalid {label}: {ref!r}")
    if "@{" in cleaned or "\\" in cleaned or not _SAFE_GIT_REF_RE.fullmatch(cleaned):
        raise ActuatorRefusal(f"Unsafe or malformed {label}: {ref!r}")
    return cleaned


def _validate_since(since: str) -> str:
    cleaned = since.strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith("-"):
        raise ActuatorRefusal(f"Invalid --since value: {since!r}")
    if not _SAFE_SINCE_RE.fullmatch(cleaned):
        raise ActuatorRefusal(f"Unsafe or malformed --since value: {since!r}")
    return cleaned


def _validate_repo_dir(repo_path: str | Path) -> Path:
    raw = str(repo_path)
    if not raw or "\x00" in raw:
        raise ActuatorRefusal("Repository path must be a non-empty valid filesystem path.")
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise ActuatorRefusal(f"Git repository directory does not exist: {path}")
    return path


def _run_git(
    repo: Path,
    args: Sequence[str],
    *,
    timeout_sec: float = DEFAULT_GIT_TIMEOUT_SEC,
) -> subprocess.CompletedProcess[str]:
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")
    cmd = ["git", "--no-optional-locks", "-c", "core.quotepath=false", "-C", str(repo), *args]
    try:
        return subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ActuatorRefusal(
            f"Git command timed out after {timeout_sec:.1f}s in {repo}: git {' '.join(args[:3])}"
        ) from exc
    except OSError as exc:
        raise ActuatorRefusal(f"Failed to invoke git in {repo}: {exc}") from exc


def _is_sensitive_path(rel_path: str) -> bool:
    """Return True for credential/key/env files that must never be mined."""
    normalized = rel_path.replace("\\", "/").strip()
    if not normalized:
        return False
    lower_full = normalized.lower()
    if any(token in lower_full for token in _SENSITIVE_SUBSTRINGS):
        return True
    parts = [part.lower() for part in normalized.split("/") if part]
    for part in parts:
        if part == ".env" or part.startswith(".env."):
            return True
    basename = parts[-1] if parts else lower_full
    return any(basename.endswith(suffix) for suffix in _SENSITIVE_SUFFIXES)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_high_entropy_secret(value: str) -> bool:
    if len(value) < 20:
        return False
    if value.startswith("[REDACTED_") or value.startswith("sha256:"):
        return False
    if _HEX_ONLY_RE.fullmatch(value):
        return False
    if "/" in value and value.count("/") >= 2 and not value.endswith("="):
        return False
    classes = sum(
        (
            any(ch.islower() for ch in value),
            any(ch.isupper() for ch in value),
            any(ch.isdigit() for ch in value),
            any(ch in "+/=_-." for ch in value),
        )
    )
    if classes < 3:
        return False
    return _shannon_entropy(value) >= 3.8


def _is_code_expression_not_secret(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return True
    if stripped.startswith("[REDACTED_") or stripped.startswith("$"):
        return True
    if stripped.lower() in _NON_SECRET_LITERALS:
        return True
    if "(" in stripped or ")" in stripped:
        return True
    if re.fullmatch(r"[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)+", stripped):
        return True
    if re.fullmatch(r"-?\d+(?:\.\d+)?", stripped):
        return True
    return False


def _scrub_pr_miner_text(text: str) -> tuple[str, dict[str, int]]:
    """Redact private keys, URL credentials, assignment secrets, and high-entropy tokens."""
    if not text:
        return text, {}
    counts: dict[str, int] = {}

    def _bump(label: str, n: int = 1) -> None:
        if n > 0:
            counts[label] = counts.get(label, 0) + n

    out, n_pk = _PRIVATE_KEY_BLOCK_RE.subn("[REDACTED_PRIVATE_KEY]", text)
    _bump("private_key", n_pk)

    def _url_repl(match: re.Match[str]) -> str:
        secret = match.group(2)
        if secret.startswith("[REDACTED_"):
            return match.group(0)
        _bump("url_credential")
        return f"{match.group(1)}[REDACTED_SECRET]{match.group(3)}"

    out = _URL_CRED_RE.sub(_url_repl, out)

    def _aws_repl(match: re.Match[str]) -> str:
        val = match.group(3)
        if val.startswith("[REDACTED_"):
            return match.group(0)
        _bump("aws_secret")
        return f"{match.group(1)}{match.group(2)}[REDACTED_SECRET]{match.group(2)}"

    out = _AWS_SECRET_ASSIGN_RE.sub(_aws_repl, out)

    def _quoted_assign_repl(match: re.Match[str]) -> str:
        val = match.group(3)
        if val.startswith("[REDACTED_") or val.strip().startswith("$") or val.strip().lower() in _NON_SECRET_LITERALS:
            return match.group(0)
        _bump("secret_assignment")
        return f"{match.group(1)}{match.group(2)}[REDACTED_SECRET]{match.group(2)}"

    out = _SECRET_ASSIGN_QUOTED_RE.sub(_quoted_assign_repl, out)

    def _unquoted_assign_repl(match: re.Match[str]) -> str:
        val = match.group(2)
        if _is_code_expression_not_secret(val):
            return match.group(0)
        _bump("secret_assignment")
        return f"{match.group(1)}[REDACTED_SECRET]"

    out = _SECRET_ASSIGN_UNQUOTED_RE.sub(_unquoted_assign_repl, out)

    def _high_entropy_repl(match: re.Match[str]) -> str:
        val = match.group(3)
        if not _is_high_entropy_secret(val):
            return match.group(0)
        _bump("high_entropy_secret")
        return f"{match.group(1)}{match.group(2)}[REDACTED_SECRET]{match.group(2)}"

    out = _HIGH_ENTROPY_ASSIGN_RE.sub(_high_entropy_repl, out)
    return out, counts


_PROVENANCE_SKIP_SCRUB_KEYS = frozenset({"commit_sha", "parent_sha", "row_sha256", "schema"})


def _scrub_pr_miner_value(
    value: Any,
    counts: dict[str, int],
    *,
    in_provenance: bool = False,
) -> Any:
    if isinstance(value, str):
        # Scrub with both core mask_pii_and_secrets (so provenance text fields aren't skipped)
        # and pr_miner's assignment/URL/high-entropy redactor.
        cleaned = value
        if in_provenance:
            cleaned, base_counts = mask_pii_and_secrets(cleaned)
            for k, v in base_counts.items():
                counts[k] = counts.get(k, 0) + v
        cleaned, extra_counts = _scrub_pr_miner_text(cleaned)
        for k, v in extra_counts.items():
            counts[k] = counts.get(k, 0) + v
        return cleaned
    if isinstance(value, list):
        return [_scrub_pr_miner_value(item, counts, in_provenance=in_provenance) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_pr_miner_value(item, counts, in_provenance=in_provenance) for item in value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if in_provenance and key_str in _PROVENANCE_SKIP_SCRUB_KEYS:
                out[k] = v
                continue
            if not in_provenance and key_str in ("role", "type"):
                out[k] = v
                continue
            out[k] = _scrub_pr_miner_value(
                v,
                counts,
                in_provenance=in_provenance or key_str == "provenance",
            )
        return out
    return value


def _find_residual_secrets(value: Any, *, in_provenance: bool = False) -> list[str]:
    """Return any residual secret categories still present in ``value`` after scrubbing."""
    hits: list[str] = []
    if isinstance(value, str):
        _, base_counts = mask_pii_and_secrets(value)
        for cat in ("private_key", "api_secret", "bearer_token"):
            if base_counts.get(cat, 0) > 0:
                hits.append(cat)
        _, extra_counts = _scrub_pr_miner_text(value)
        for cat, cnt in extra_counts.items():
            if cnt > 0:
                hits.append(cat)
        return hits
    if isinstance(value, (list, tuple)):
        for item in value:
            hits.extend(_find_residual_secrets(item, in_provenance=in_provenance))
        return hits
    if isinstance(value, Mapping):
        for k, v in value.items():
            key_str = str(k)
            if in_provenance and key_str in _PROVENANCE_SKIP_SCRUB_KEYS:
                continue
            if not in_provenance and key_str in ("role", "type"):
                continue
            hits.extend(
                _find_residual_secrets(
                    v,
                    in_provenance=in_provenance or key_str == "provenance",
                )
            )
        return hits
    return hits


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n... [truncated]\n"
    keep = max(0, max_chars - len(marker))
    return text[:keep] + marker


def _is_fix_commit(subject: str, body: str, files_changed: Sequence[str]) -> bool:
    if _FIX_COMMIT_RE.search(subject) or _FIX_COMMIT_RE.search(body):
        return True
    has_test = any(_TEST_PATH_RE.search(path) for path in files_changed)
    has_src = any(not _TEST_PATH_RE.search(path) for path in files_changed)
    return has_test and has_src


def _read_files_at_commit(
    repo: Path,
    sha: str,
    files: Sequence[str],
    *,
    max_chars: int,
    timeout_sec: float,
) -> str:
    blocks: list[str] = []
    remaining = max_chars
    for rel_path in files:
        if remaining <= 0:
            break
        if "\x00" in rel_path or rel_path.startswith("-") or _is_sensitive_path(rel_path):
            continue
        proc = _run_git(
            repo,
            ["show", "--no-ext-diff", "--no-textconv", f"{sha}:{rel_path}"],
            timeout_sec=timeout_sec,
        )
        if proc.returncode != 0 or not proc.stdout:
            continue
        block = f"### {rel_path}\n{proc.stdout.rstrip()}\n"
        blocks.append(block)
        remaining -= len(block)
    return _truncate_text("\n".join(blocks).strip(), max_chars)


def _stamp_and_scrub_rows(
    sft_rows: Sequence[Mapping[str, Any]],
    dpo_rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], dict[str, Any], int]:
    """Strip encrypted reasoning blocks, scrub PII/secrets, and stamp SHA-256 digests."""
    combined: list[dict[str, Any]] = []
    stripped_total = 0

    for row in sft_rows:
        cleaned, stripped = strip_encrypted_reasoning_blocks(dict(row))
        stripped_total += stripped
        combined.append(cleaned)
    n_sft = len(combined)

    for row in dpo_rows:
        cleaned, stripped = strip_encrypted_reasoning_blocks(dict(row))
        stripped_total += stripped
        combined.append(cleaned)

    pre_scrubbed: list[dict[str, Any]] = []
    pre_counts: dict[str, int] = {}
    for row in combined:
        row_extra: dict[str, int] = {}
        cleaned_row = _scrub_pr_miner_value(row, row_extra)
        for cat, cnt in row_extra.items():
            pre_counts[cat] = pre_counts.get(cat, 0) + cnt
        pre_scrubbed.append(cleaned_row)

    scrubbed_all, raw_pii_report = scrub_dataset_pii(pre_scrubbed)
    pii_report = dict(raw_pii_report)
    merged_counts = dict(pii_report.get("counts") or {})
    for cat, cnt in pre_counts.items():
        merged_counts[cat] = merged_counts.get(cat, 0) + cnt
    pii_report["total_findings"] = int(pii_report.get("total_findings", 0)) + sum(
        pre_counts.values()
    )
    base_scrubbed = bool(pii_report.get("scrubbed", False))

    final_sft: list[dict[str, Any]] = []
    final_dpo: list[dict[str, Any]] = []
    dropped_residual = 0

    for idx, row in enumerate(scrubbed_all):
        residual = _find_residual_secrets(row)
        if not base_scrubbed or residual:
            dropped_residual += 1
            continue

        prov = dict(row.get("provenance") or {})
        prov["schema"] = ROW_PROVENANCE_SCHEMA
        prov["pii_scrubbed"] = base_scrubbed
        row_without_hash = {k: v for k, v in row.items() if k != "provenance"}
        prov_for_hash = {k: v for k, v in prov.items() if k != "row_sha256"}
        prov["row_sha256"] = config_digest(
            {"row": row_without_hash, "provenance": prov_for_hash}
        )
        row["provenance"] = prov
        if idx < n_sft:
            final_sft.append(row)
        else:
            final_dpo.append(row)

    pii_report["counts"] = merged_counts
    pii_report["residual_secret_rows_dropped"] = dropped_residual
    return tuple(final_sft), tuple(final_dpo), pii_report, stripped_total


def mine_git_history(
    repo_path: str | Path,
    *,
    max_commits: int = 200,
    branch: str | None = None,
    since: str | None = None,
    include_all_commits: bool = False,
    max_diff_chars: int = DEFAULT_MAX_DIFF_CHARS,
    timeout_sec: float = DEFAULT_GIT_TIMEOUT_SEC,
) -> MineResult:
    """Mine fix/revert/test-passing commits from a local Git repository.

    Emits both conversational SFT recovery rows (``prompt`` + ``completion``)
    and DPO preference pairs (``prompt``, ``chosen``, ``rejected``) paired
    against preceding broken commits or pre-fix file states, scrubbed for
    PII/secrets and stamped with cryptographic provenance.
    """
    if max_commits < 1:
        raise ValueError("max_commits must be >= 1")
    repo = _validate_repo_dir(repo_path)

    check = _run_git(repo, ["rev-parse", "--is-inside-work-tree"], timeout_sec=timeout_sec)
    if check.returncode != 0 or check.stdout.strip().lower() != "true":
        raise ActuatorRefusal(f"Path is not a Git working tree: {repo}")

    log_args = [
        "log",
        "--no-merges",
        f"--max-count={max_commits}",
        "--format=%H%x00%P%x00%s%x00%b%x00%aI%x1e",
    ]
    if since is not None:
        log_args.append(f"--since={_validate_since(since)}")
    if branch is not None:
        log_args.append(_validate_git_ref(branch, label="branch"))

    log_proc = _run_git(repo, log_args, timeout_sec=timeout_sec)
    if log_proc.returncode != 0:
        err = (log_proc.stderr or "").strip()[:300]
        raise ActuatorRefusal(f"Failed to read git log in {repo}: {err}")

    repo_name = repo.name
    raw_records = [rec for rec in log_proc.stdout.split("\x1e") if rec.strip()]
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    matched = 0
    sensitive_files_skipped = 0

    for raw in raw_records:
        parts = raw.lstrip("\n").split("\x00")
        if len(parts) < 5:
            continue
        commit_sha, parents_raw, subject, body, committed_at = parts[:5]
        commit_sha = commit_sha.strip()
        parents = [p.strip() for p in parents_raw.strip().split() if p.strip()]
        if not commit_sha or not parents:
            continue
        parent_sha = parents[0]

        files_proc = _run_git(
            repo,
            ["diff-tree", "--no-commit-id", "--name-only", "-r", "-z", parent_sha, commit_sha],
            timeout_sec=timeout_sec,
        )
        if files_proc.returncode != 0:
            continue
        raw_files = [p for p in files_proc.stdout.split("\x00") if p]
        files_changed = [p for p in raw_files if not _is_sensitive_path(p)]
        sensitive_files_skipped += len(raw_files) - len(files_changed)
        if not files_changed:
            continue

        if not include_all_commits and not _is_fix_commit(subject, body, files_changed):
            continue

        diff_proc = _run_git(
            repo,
            [
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--unified=3",
                parent_sha,
                commit_sha,
                "--",
                *files_changed,
            ],
            timeout_sec=timeout_sec,
        )
        if diff_proc.returncode != 0 or not diff_proc.stdout.strip():
            continue

        fix_diff = _truncate_text(diff_proc.stdout.strip(), max_diff_chars)
        matched += 1

        context_lines = [
            f"Repository: {repo_name}",
            f"Files changed: {', '.join(files_changed[:20])}",
            f"Issue / Fix Summary: {subject.strip()}",
        ]
        if body.strip():
            context_lines.append(f"Details:\n{_truncate_text(body.strip(), 1500)}")
        pre_fix_snapshot = _read_files_at_commit(
            repo,
            parent_sha,
            files_changed[:5],
            max_chars=min(max_diff_chars // 2, 6000),
            timeout_sec=timeout_sec,
        )
        if pre_fix_snapshot:
            context_lines.append(f"Pre-fix file context:\n{pre_fix_snapshot}")
        context_lines.append("Produce a clean, verified unified diff that resolves the issue.")
        prompt_text = "\n\n".join(context_lines)

        base_provenance = {
            "source_mode": "git_history",
            "repo": repo_name,
            "commit_sha": commit_sha,
            "parent_sha": parent_sha,
            "files_changed": files_changed,
            "commit_subject": subject.strip(),
            "committed_at": committed_at.strip(),
        }

        sft_rows.append(
            {
                "prompt": [{"role": "user", "content": prompt_text}],
                "completion": [{"role": "assistant", "content": fix_diff}],
                "provenance": dict(base_provenance),
            }
        )

        # Build an apples-to-apples DPO pair:
        # 1) Prefer pairing against parent's own diff on overlapping files (both unified diffs).
        # 2) Otherwise pair post-fix vs pre-fix file contents (identical file-block format).
        grandparent_proc = _run_git(
            repo,
            ["rev-list", "--parents", "-n", "1", parent_sha],
            timeout_sec=timeout_sec,
        )
        gp_parts = grandparent_proc.stdout.strip().split() if grandparent_proc.returncode == 0 else []
        chosen_content = ""
        rejected_content = ""
        pair_kind = ""

        if len(gp_parts) >= 2:
            grandparent_sha = gp_parts[1]
            parent_diff_proc = _run_git(
                repo,
                [
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--unified=3",
                    grandparent_sha,
                    parent_sha,
                    "--",
                    *files_changed,
                ],
                timeout_sec=timeout_sec,
            )
            parent_diff = (
                _truncate_text(parent_diff_proc.stdout.strip(), max_diff_chars)
                if parent_diff_proc.returncode == 0
                else ""
            )
            if parent_diff and parent_diff != fix_diff:
                chosen_content = fix_diff
                rejected_content = parent_diff
                pair_kind = "commit_diff_pair"

        if not chosen_content:
            post_fix_snapshot = _read_files_at_commit(
                repo,
                commit_sha,
                files_changed[:5],
                max_chars=min(max_diff_chars // 2, 6000),
                timeout_sec=timeout_sec,
            )
            if pre_fix_snapshot and post_fix_snapshot and pre_fix_snapshot != post_fix_snapshot:
                chosen_content = post_fix_snapshot
                rejected_content = pre_fix_snapshot
                pair_kind = "pre_vs_post_file_pair"

        if chosen_content and rejected_content and chosen_content != rejected_content:
            dpo_prompt = (
                f"Repository: {repo_name}\n"
                f"Files: {', '.join(files_changed[:20])}\n"
                f"Task: {subject.strip()}\n"
                "Provide the corrected implementation that passes checks."
            )
            dpo_prov = {**base_provenance, "pair_kind": pair_kind}
            dpo_rows.append(
                {
                    "prompt": [{"role": "user", "content": dpo_prompt}],
                    "chosen": [{"role": "assistant", "content": chosen_content}],
                    "rejected": [{"role": "assistant", "content": rejected_content}],
                    "provenance": dpo_prov,
                }
            )

    clean_sft, clean_dpo, pii_report, stripped = _stamp_and_scrub_rows(sft_rows, dpo_rows)
    return MineResult(
        source_mode="git_history",
        source_path=str(repo),
        sft_rows=clean_sft,
        dpo_rows=clean_dpo,
        pii_report=pii_report,
        encrypted_blocks_stripped=stripped,
        commits_or_records_scanned=len(raw_records),
        matched_records=matched,
        metadata={
            "repo": repo_name,
            "branch": branch,
            "since": since,
            "sensitive_files_skipped": sensitive_files_skipped,
        },
    )


def _load_json_or_jsonl_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [dict(item) for item in parsed if isinstance(item, Mapping)]
        if isinstance(parsed, Mapping):
            for key in ("pull_requests", "prs", "items", "records", "data"):
                val = parsed.get(key)
                if isinstance(val, list):
                    return [dict(item) for item in val if isinstance(item, Mapping)]
            return [dict(parsed)]

    from actuator.data.jsonl import iter_jsonl_lines

    records: list[dict[str, Any]] = []
    for line in iter_jsonl_lines(text):
        parsed_line = json.loads(line.strip())
        if isinstance(parsed_line, Mapping):
            records.append(dict(parsed_line))
    return records


def _extract_pr_chosen_rejected(
    record: Mapping[str, Any], *, max_diff_chars: int
) -> tuple[str, str, str]:
    """Return ``(chosen_diff, rejected_diff, review_feedback)`` from a PR export dict."""
    chosen = ""
    for key in ("merged_diff", "passing_diff", "final_diff", "chosen_diff", "head_diff", "diff"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            chosen = val.strip()
            break

    rejected = ""
    for key in (
        "rejected_diff",
        "failed_diff",
        "changes_requested_diff",
        "initial_diff",
        "ci_failed_diff",
    ):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            rejected = val.strip()
            break

    feedback_parts: list[str] = []
    for key in ("review_feedback", "review_comments", "ci_error", "failure_reason"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            feedback_parts.append(val.strip())
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for entry in val:
                if isinstance(entry, str) and entry.strip():
                    feedback_parts.append(entry.strip())
                elif isinstance(entry, Mapping):
                    body = str(entry.get("body") or entry.get("comment") or "").strip()
                    if body:
                        feedback_parts.append(body)

    # Also support revision/attempt timelines inside a PR export.
    revisions = record.get("revisions") or record.get("attempts")
    if isinstance(revisions, Sequence) and not isinstance(revisions, (str, bytes)):
        for rev in revisions:
            if not isinstance(rev, Mapping):
                continue
            status = str(
                rev.get("status") or rev.get("state") or rev.get("review_state") or ""
            ).strip().lower()
            rev_diff = str(rev.get("diff") or rev.get("patch") or "").strip()
            if not rev_diff:
                continue
            if status in _PR_FAIL_STATUSES and not rejected:
                rejected = rev_diff
                rev_msg = str(rev.get("feedback") or rev.get("error") or "").strip()
                if rev_msg:
                    feedback_parts.append(rev_msg)
            elif status in _PR_PASS_STATUSES:
                chosen = rev_diff

    return (
        _truncate_text(chosen, max_diff_chars),
        _truncate_text(rejected, max_diff_chars),
        "\n".join(feedback_parts).strip(),
    )


def mine_pr_export(
    pr_export_path: str | Path,
    *,
    repo_name: str = "",
    max_diff_chars: int = DEFAULT_MAX_DIFF_CHARS,
) -> MineResult:
    """Mine PR diff recovery rows and DPO pairs from a ``gh pr list --json`` or API export."""
    path = Path(pr_export_path).expanduser().resolve()
    if not path.is_file():
        raise ActuatorRefusal(f"PR export file does not exist: {path}")

    records = _load_json_or_jsonl_records(path)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    matched = 0

    for rec in records:
        chosen, rejected, feedback = _extract_pr_chosen_rejected(
            rec, max_diff_chars=max_diff_chars
        )
        if not chosen:
            continue
        matched += 1

        title = str(rec.get("title") or rec.get("subject") or "Pull Request Fix").strip()
        body = str(rec.get("body") or rec.get("description") or "").strip()
        pr_number = rec.get("number", rec.get("pr_number"))
        commit_sha = str(
            rec.get("merge_commit_sha")
            or rec.get("head_sha")
            or rec.get("commit_sha")
            or ""
        ).strip()
        parent_sha = str(rec.get("base_sha") or rec.get("parent_sha") or "").strip()
        raw_files = rec.get("files") or rec.get("files_changed") or []
        parsed_files: list[str] = []
        if isinstance(raw_files, Sequence) and not isinstance(raw_files, (str, bytes)):
            for item in raw_files:
                if isinstance(item, str) and item.strip():
                    parsed_files.append(item.strip())
                elif isinstance(item, Mapping):
                    fpath = str(item.get("path") or item.get("filename") or "").strip()
                    if fpath:
                        parsed_files.append(fpath)
        if any(_is_sensitive_path(p) for p in parsed_files):
            continue
        diff_header_paths = [
            m.group(1).split(" b/", 1)[0].strip()
            for m in _SENSITIVE_DIFF_HEADER_RE.finditer(f"{chosen}\n{rejected}")
        ]
        if any(_is_sensitive_path(p) for p in diff_header_paths):
            continue
        files_changed = parsed_files

        rec_repo = str(rec.get("repo") or rec.get("repository") or repo_name or path.stem).strip()
        prompt_parts = [f"Repository: {rec_repo}", f"Pull Request: {title}"]
        if files_changed:
            prompt_parts.append(f"Files: {', '.join(files_changed[:20])}")
        if body:
            prompt_parts.append(f"Description:\n{_truncate_text(body, 1500)}")
        if feedback:
            prompt_parts.append(f"Review / CI Feedback:\n{_truncate_text(feedback, 1500)}")
        prompt_parts.append("Produce the passing diff that addresses all checks and review feedback.")
        prompt_text = "\n\n".join(prompt_parts)

        prov = {
            "source_mode": "pr_export",
            "repo": rec_repo,
            "pr_number": pr_number,
            "commit_sha": commit_sha,
            "parent_sha": parent_sha,
            "files_changed": files_changed,
            "review_feedback": _truncate_text(feedback, 500) if feedback else "",
        }

        sft_rows.append(
            {
                "prompt": [{"role": "user", "content": prompt_text}],
                "completion": [{"role": "assistant", "content": chosen}],
                "provenance": dict(prov),
            }
        )

        if rejected and rejected != chosen:
            dpo_rows.append(
                {
                    "prompt": [{"role": "user", "content": prompt_text}],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    "provenance": {**prov, "pair_kind": "pr_merged_vs_rejected_diff"},
                }
            )

    clean_sft, clean_dpo, pii_report, stripped = _stamp_and_scrub_rows(sft_rows, dpo_rows)
    return MineResult(
        source_mode="pr_export",
        source_path=str(path),
        sft_rows=clean_sft,
        dpo_rows=clean_dpo,
        pii_report=pii_report,
        encrypted_blocks_stripped=stripped,
        commits_or_records_scanned=len(records),
        matched_records=matched,
        metadata={"repo": repo_name or path.stem},
    )


def _turn_is_compile_or_tool_error(turn: TraceTurn) -> bool:
    if is_tool_error_turn(turn):
        return True
    if turn.role == "tool" and _COMPILER_OR_TEST_ERROR_RE.search(turn.content or ""):
        return True
    for tc in turn.tool_calls:
        if tc.is_error or (tc.exit_code is not None and tc.exit_code != 0):
            return True
        if tc.output and _COMPILER_OR_TEST_ERROR_RE.search(tc.output):
            return True
    return False


def _matching_tool_calls(turn: TraceTurn, parent_turn: TraceTurn | None) -> tuple[ToolCallRecord, ...]:
    if parent_turn is None or not parent_turn.tool_calls:
        return ()
    if turn.tool_call_id:
        exact = tuple(tc for tc in parent_turn.tool_calls if tc.call_id == turn.tool_call_id)
        if exact:
            return exact
    return parent_turn.tool_calls


def _tool_command_strings(turn: TraceTurn, parent_turn: TraceTurn | None) -> list[str]:
    commands: list[str] = []
    for tc in _matching_tool_calls(turn, parent_turn):
        for key in ("command", "cmd", "script", "args", "raw"):
            val = tc.arguments.get(key)
            if isinstance(val, str) and val.strip():
                commands.append(val.strip())
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                joined = " ".join(str(x) for x in val if x is not None).strip()
                if joined:
                    commands.append(joined)
    return commands


def _is_non_verify_tool(turn: TraceTurn, parent_turn: TraceTurn | None) -> bool:
    names = {turn.tool_name.strip().lower()} if turn.tool_name else set()
    for tc in _matching_tool_calls(turn, parent_turn):
        if tc.name:
            names.add(tc.name.strip().lower())
    if names and names.issubset(_NON_VERIFY_TOOL_NAMES):
        return True
    commands = _tool_command_strings(turn, parent_turn)
    if commands and not any(_VERIFY_SHELL_CMD_RE.search(cmd) for cmd in commands):
        first_tokens = {cmd.split()[0].rsplit("/", 1)[-1].lower() for cmd in commands if cmd.split()}
        if first_tokens and first_tokens.issubset(_NON_VERIFY_TOOL_NAMES):
            return True
    return False


def _is_verification_tool_turn(turn: TraceTurn, parent_turn: TraceTurn | None) -> bool:
    if _is_non_verify_tool(turn, parent_turn):
        return False
    names = {turn.tool_name.strip().lower()} if turn.tool_name else set()
    for tc in _matching_tool_calls(turn, parent_turn):
        if tc.name:
            names.add(tc.name.strip().lower())
    if any(name in _VERIFY_TOOL_NAMES for name in names):
        return True
    commands = _tool_command_strings(turn, parent_turn)
    if any(_VERIFY_SHELL_CMD_RE.search(cmd) for cmd in commands):
        return True
    return False


def _turn_is_verified_success(
    turn: TraceTurn,
    *,
    parent_turn: TraceTurn | None = None,
    trace_passed: bool | None = True,
) -> bool:
    if trace_passed is not True:
        return False
    if _turn_is_compile_or_tool_error(turn):
        return False
    if turn.role != "tool":
        return False
    if _is_non_verify_tool(turn, parent_turn):
        return False
    if turn.exit_code == 0 and _is_verification_tool_turn(turn, parent_turn):
        return True
    if turn.content and _VERIFY_PASS_RE.search(turn.content):
        return True
    return False


_EDIT_TOOL_NAMES = frozenset(
    {
        "write_file",
        "edit_file",
        "apply_patch",
        "patch",
        "create_file",
        "replace_file_content",
        "multi_replace_file_content",
        "str_replace",
        "str_replace_editor",
        "insert_text",
        "modify_file",
        "update_file",
        "write",
        "edit",
    }
)
_EDIT_SHELL_CMD_RE = re.compile(
    r"(?:\bsed\s+-i\b|\btee\b|\bgit\s+apply\b|\bpatch\b|>{1,2}\s*[^\s&|;]+)",
    re.IGNORECASE,
)


def _assistant_turn_signature(turn: TraceTurn) -> str:
    msg = turn.to_chat_message(include_tool_calls=True)
    return json.dumps(msg, sort_keys=True, ensure_ascii=False)


def _trajectory_signature(turns_slice: Sequence[TraceTurn]) -> str:
    msgs = [t.to_chat_message(include_tool_calls=True) for t in turns_slice]
    return json.dumps(msgs, sort_keys=True, ensure_ascii=False)


def _assistant_turn_has_edit(turn: TraceTurn) -> bool:
    if turn.role != "assistant":
        return False
    if not turn.tool_calls:
        return bool((turn.content or "").strip())
    for tc in turn.tool_calls:
        if tc.name and tc.name.strip().lower() in _EDIT_TOOL_NAMES:
            return True
        for key in ("command", "cmd", "script", "args", "raw"):
            val = tc.arguments.get(key)
            if isinstance(val, str) and _EDIT_SHELL_CMD_RE.search(val):
                return True
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                joined = " ".join(str(x) for x in val if x is not None)
                if _EDIT_SHELL_CMD_RE.search(joined):
                    return True
    return False


def _trajectory_tool_calls_signature(turns_slice: Sequence[TraceTurn]) -> tuple[tuple[str, str], ...]:
    sig: list[tuple[str, str]] = []
    for t in turns_slice:
        if t.role != "assistant":
            continue
        for tc in t.tool_calls:
            sig.append(
                (
                    (tc.name or "").strip().lower(),
                    json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False),
                )
            )
    return tuple(sig)


def _dpo_trajectories_differ(
    chosen_turns: Sequence[TraceTurn],
    rejected_turns: Sequence[TraceTurn],
) -> bool:
    """Require DPO (chosen, rejected) pairs to differ in tool calls or actual code edits."""
    if _trajectory_signature(chosen_turns) == _trajectory_signature(rejected_turns):
        return False
    chosen_tcs = _trajectory_tool_calls_signature(chosen_turns)
    rejected_tcs = _trajectory_tool_calls_signature(rejected_turns)
    if chosen_tcs and chosen_tcs == rejected_tcs:
        # Reject identical non-edit tool calls (e.g. flaky re-running identical `pytest` commands).
        if not any(_assistant_turn_has_edit(t) for t in chosen_turns):
            return False
    return True


def _assistant_turn_non_empty(turn: TraceTurn) -> bool:
    return bool((turn.content or "").strip() or turn.tool_calls)


def _coerce_simple_jsonl_to_traces(path: Path) -> list[CapturedTrace]:
    """Fallback loader for plain JSONL ``{trace_id, passed, turns|messages}`` logs."""
    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(_load_json_or_jsonl_records(path)):
        raw_turns = rec.get("turns") or rec.get("messages") or []
        if not isinstance(raw_turns, Sequence) or isinstance(raw_turns, (str, bytes)):
            continue
        turns: list[TraceTurn] = []
        for raw_t in raw_turns:
            if not isinstance(raw_t, Mapping):
                continue
            role = str(raw_t.get("role") or "").strip().lower()
            if role not in ("system", "user", "assistant", "tool"):
                continue
            raw_tcs = raw_t.get("tool_calls") or ()
            tcs: list[ToolCallRecord] = []
            if isinstance(raw_tcs, Sequence) and not isinstance(raw_tcs, (str, bytes)):
                for raw_tc in raw_tcs:
                    if not isinstance(raw_tc, Mapping):
                        continue
                    fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), Mapping) else {}
                    name = str(raw_tc.get("name") or fn.get("name") or "tool")
                    args = raw_tc.get("arguments") or fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    tcs.append(
                        ToolCallRecord(
                            name=name,
                            arguments=dict(args) if isinstance(args, Mapping) else {},
                            call_id=str(raw_tc.get("call_id") or raw_tc.get("id") or ""),
                            output=raw_tc.get("output"),
                            exit_code=raw_tc.get("exit_code"),
                            is_error=bool(raw_tc.get("is_error", False)),
                        )
                    )
            exit_code = raw_t.get("exit_code")
            turns.append(
                TraceTurn(
                    role=role,  # type: ignore[arg-type]
                    content=str(raw_t.get("content") or ""),
                    tool_calls=tuple(tcs),
                    tool_call_id=str(raw_t.get("tool_call_id") or ""),
                    tool_name=str(raw_t.get("tool_name") or raw_t.get("name") or ""),
                    exit_code=int(exit_code) if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None,
                    is_error=bool(raw_t.get("is_error", False)),
                )
            )
        if not turns:
            continue
        traces.append(
            CapturedTrace(
                trace_id=str(rec.get("trace_id") or f"trace-{idx}"),
                source_format="session_jsonl",
                harness=str(rec.get("harness") or ""),
                model=str(rec.get("model") or ""),
                task_id=str(rec.get("task_id") or ""),
                passed=rec.get("passed") if isinstance(rec.get("passed"), bool) else None,
                reward=float(rec["reward"]) if isinstance(rec.get("reward"), (int, float)) else None,
                acl_scope=str(rec.get("acl_scope") or "org"),
                weight_eligible=bool(rec.get("weight_eligible", False)),
                turns=tuple(turns),
                metadata=dict(rec.get("metadata") or {}),
            )
        )
    return traces


def mine_session_traces(
    source: str | Path | Sequence[CapturedTrace],
    *,
    trace_format: TraceFormat = "auto",
    max_rows: int = 500,
    require_weight_eligible: bool = True,
) -> MineResult:
    """Mine compiler/test error recovery trajectories and DPO pairs from agent traces.

    Detects sequences ``assistant(failing attempt) -> tool(compile/test error) ->
    assistant(fix) -> tool(passing verification)`` within ``passed=True`` traces,
    emitting:

    - SFT recovery rows where ``prompt`` ends with the compiler/tool error and
      ``completion`` is the verified fixing assistant turn.
    - DPO preference pairs where ``prompt`` precedes the failing attempt,
      ``chosen`` is the verified fix, and ``rejected`` is the failing attempt.
    """
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")

    if isinstance(source, (str, Path)):
        src_path = Path(source).expanduser().resolve()
        if not src_path.exists():
            raise ActuatorRefusal(f"Trace source does not exist: {src_path}")
        source_label = str(src_path)
        try:
            traces = list(load_traces(src_path, format=trace_format))
        except (ActuatorRefusal, ValueError, json.JSONDecodeError):
            if (
                trace_format == "auto"
                and src_path.is_file()
                and src_path.suffix.lower() in (".jsonl", ".json")
            ):
                traces = _coerce_simple_jsonl_to_traces(src_path)
            else:
                raise
    else:
        traces = list(source)
        source_label = "<in-memory-traces>"

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    matched = 0

    for trace in traces:
        if len(sft_rows) >= max_rows:
            break
        if require_weight_eligible and not trace.weight_eligible:
            continue
        if trace.passed is not True:
            continue
        turns = trace.turns
        if len(turns) < 3:
            continue

        # Scan for tool/compiler errors and match them to preceding bad attempt + later verified fix.
        idx = 0
        while idx < len(turns) and len(sft_rows) < max_rows:
            turn = turns[idx]
            if not _turn_is_compile_or_tool_error(turn):
                idx += 1
                continue

            # Backtrack to the assistant turn that caused this error.
            bad_idx: int | None = None
            for back in range(idx - 1, -1, -1):
                if turns[back].role == "assistant":
                    bad_idx = back
                    break
            if bad_idx is None or not _assistant_turn_non_empty(turns[bad_idx]):
                idx += 1
                continue

            # Advance across consecutive error turns from the same failed action.
            err_end = idx
            while err_end + 1 < len(turns) and turns[err_end + 1].role == "tool" and _turn_is_compile_or_tool_error(turns[err_end + 1]):
                err_end += 1

            # Locate the subsequent assistant turn followed by verified success.
            verify_idx: int | None = None
            verified_by = ""
            for fwd in range(err_end + 1, len(turns)):
                cand = turns[fwd]
                if cand.role != "assistant" or not _assistant_turn_non_empty(cand):
                    continue
                next_tool: TraceTurn | None = None
                for probe in range(fwd + 1, len(turns)):
                    if turns[probe].role == "tool":
                        next_tool = turns[probe]
                        break
                    if turns[probe].role == "assistant":
                        break
                if next_tool is not None and _turn_is_verified_success(
                    next_tool,
                    parent_turn=cand,
                    trace_passed=trace.passed,
                ):
                    verify_idx = fwd
                    verified_by = "tool_pass"
                    break

            if verify_idx is None:
                idx = err_end + 1
                continue

            # Start the recovery trajectory at the FIRST post-error assistant edit turn
            # through the passing verification check so actual code fixes are mined,
            # not just a trailing "Re-running tests." verification call.
            fix_start_idx = verify_idx
            for cand_i in range(err_end + 1, verify_idx + 1):
                if _assistant_turn_non_empty(turns[cand_i]) and _assistant_turn_has_edit(turns[cand_i]):
                    fix_start_idx = cand_i
                    break

            # For DPO, if the failing turn was purely a test/verify command preceded by a
            # buggy edit turn in the same attempt, include that buggy edit in rejected.
            bad_start_idx = bad_idx
            if not _assistant_turn_has_edit(turns[bad_idx]):
                for back in range(bad_idx - 1, -1, -1):
                    if turns[back].role == "user":
                        break
                    if turns[back].role == "tool" and _turn_is_compile_or_tool_error(turns[back]):
                        break
                    if _assistant_turn_non_empty(turns[back]) and _assistant_turn_has_edit(turns[back]):
                        bad_start_idx = back
                        break

            matched += 1
            chosen_turns = turns[fix_start_idx : verify_idx + 1]
            rejected_turns = turns[bad_start_idx : bad_idx + 1]
            error_excerpt = _truncate_text((turn.content or "").strip(), 1000)

            sft_prompt = [t.to_chat_message(include_tool_calls=True) for t in turns[:fix_start_idx]]
            chosen_msgs = [t.to_chat_message(include_tool_calls=True) for t in chosen_turns]
            rejected_msgs = [t.to_chat_message(include_tool_calls=True) for t in rejected_turns]

            prov = {
                "source_mode": "session_trace",
                "trace_id": trace.trace_id,
                "task_id": trace.task_id,
                "harness": trace.harness,
                "model": trace.model,
                "acl_scope": trace.acl_scope,
                "bad_turn_index": bad_start_idx,
                "bad_end_turn_index": bad_idx,
                "error_turn_index": idx,
                "fix_start_turn_index": fix_start_idx,
                "fix_turn_index": verify_idx,
                "verified_by": verified_by,
                "error_excerpt": error_excerpt,
            }

            sft_rows.append(
                {
                    "prompt": sft_prompt,
                    "completion": chosen_msgs,
                    "provenance": dict(prov),
                }
            )

            if bad_start_idx > 0 and _dpo_trajectories_differ(chosen_turns, rejected_turns):
                dpo_prompt = [t.to_chat_message(include_tool_calls=True) for t in turns[:bad_start_idx]]
                if any(m.get("role") == "user" for m in dpo_prompt):
                    dpo_rows.append(
                        {
                            "prompt": dpo_prompt,
                            "chosen": chosen_msgs,
                            "rejected": rejected_msgs,
                            "provenance": {**prov, "pair_kind": "compiler_error_recovery"},
                        }
                    )

            idx = verify_idx + 1

    clean_sft, clean_dpo, pii_report, stripped = _stamp_and_scrub_rows(sft_rows, dpo_rows)
    return MineResult(
        source_mode="session_trace",
        source_path=source_label,
        sft_rows=clean_sft,
        dpo_rows=clean_dpo,
        pii_report=pii_report,
        encrypted_blocks_stripped=stripped,
        commits_or_records_scanned=len(traces),
        matched_records=matched,
        metadata={"trace_format": trace_format},
    )


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return digest


def write_mine_artifacts(result: MineResult, out_dir: str | Path) -> MineArtifactPaths:
    """Atomically write ``sft.jsonl``, ``dpo.jsonl``, and cryptographic ``mine_manifest.json``."""
    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    sft_path = root / "sft.jsonl"
    dpo_path = root / "dpo.jsonl"
    manifest_path = root / "mine_manifest.json"

    sft_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result.sft_rows
    )
    dpo_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result.dpo_rows
    )

    sft_sha = _atomic_write_text(sft_path, sft_text)
    dpo_sha = _atomic_write_text(dpo_path, dpo_text)

    run_prov = capture_run_provenance(
        {
            "source_mode": result.source_mode,
            "source_path": result.source_path,
            "sft_sha256": sft_sha,
            "dpo_sha256": dpo_sha,
        }
    )

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "summary": result.to_summary_dict(),
        "artifacts": {
            "sft_jsonl": {"path": sft_path.name, "sha256": sft_sha, "rows": len(result.sft_rows)},
            "dpo_jsonl": {"path": dpo_path.name, "sha256": dpo_sha, "rows": len(result.dpo_rows)},
        },
        "provenance": run_prov.as_dict(),
    }
    manifest_sha = _atomic_write_text(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )

    return MineArtifactPaths(
        out_dir=root,
        sft_path=sft_path,
        dpo_path=dpo_path,
        manifest_path=manifest_path,
        sft_sha256=sft_sha,
        dpo_sha256=dpo_sha,
        manifest_sha256=manifest_sha,
        sft_count=len(result.sft_rows),
        dpo_count=len(result.dpo_rows),
    )
