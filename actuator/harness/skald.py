"""Abstract skill-card teacher views for self-distillation (SKALD).

Pure Python (stdlib + ``pyyaml`` + Actuator stdlib helpers; zero ``torch`` or
``trl`` imports). Validates Markdown skill cards fail-closed against symlink
escapes, ACL widening, ``weight_eligible: false``, embedded secrets, revoked
Company Brain documents, and benchmark/verifier hint leakage before pairing
each training prompt with a concise, answer-stripped procedural skill view in
``privileged_context`` while keeping the student ``prompt`` untouched.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.harness.semantic_floor import (
    scan_benchmark_hint_leakage,
    scan_benchmark_hint_leakage_text,
)
from actuator.proxy.redact import RedactionStats, redact_text
from actuator.recipes.stages import acl_allows_target, validate_acl_scope

__all__ = [
    "SKALD_SDPO_FEEDBACK_TEMPLATE",
    "SKALD_TEACHER_PROMPT",
    "SkillCard",
    "attach_skald_privileged_context",
    "load_and_validate_skill_cards",
    "load_consolidation_manifest",
    "strip_explicit_answer",
]

SKALD_TEACHER_PROMPT = (
    "{prompt}\n\n"
    "Use the following abstract procedural skill guide to inform your reasoning "
    "(do not quote or copy it verbatim):\n"
    "{privileged_context}\n\n"
    "Now answer with a concise, accurate response of your own."
)
"""Default ``SDFTConfig.teacher_prompt_template`` when abstract skill cards are active."""

SKALD_SDPO_FEEDBACK_TEMPLATE = (
    "\nUse the following abstract procedural skill guide to inform your reasoning "
    "(apply the procedure; do not quote or copy it verbatim):\n\n"
    "{feedback_raw}\n\n"
)
"""Default ``SDPOConfig.feedback_template`` when abstract skill cards are active."""

_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")
_MIN_STRIP_SPAN_LEN = 12
_EXPLICIT_ANSWER_COLUMNS: tuple[str, ...] = (
    "answer",
    "solution",
    "completion",
    "expected_answer",
    "reference",
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "your",
        "our",
        "their",
        "into",
        "about",
        "can",
        "will",
        "should",
        "must",
        "only",
        "when",
        "where",
        "what",
        "which",
        "who",
        "how",
        "all",
        "any",
        "use",
        "using",
        "used",
        "apply",
        "cleared",
        "workflow",
        "procedure",
    }
)


@dataclass(frozen=True)
class SkillCard:
    """Validated Markdown skill card stripped of frontmatter and ready for teacher views."""

    path: Path
    rel_path: str
    title: str
    body: str
    doc_id: str | None = None
    doc_sha: str | None = None
    acl_scope: str | None = None
    classification: str | None = None
    weight_eligible: bool | None = None
    tags: tuple[str, ...] = ()
    headings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "title": self.title,
            "doc_id": self.doc_id,
            "doc_sha": self.doc_sha,
            "acl_scope": self.acl_scope,
            "classification": self.classification,
            "weight_eligible": self.weight_eligible,
            "tags": list(self.tags),
        }


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _content_tokens(text: str) -> set[str]:
    return {
        tok for tok in _WORD_RE.findall(text.lower()) if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        return _extract_text(value.get("content", value.get("text")))
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts = [_extract_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    return str(value).strip()


def _is_turn_sequence(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and bool(value)
        and all(isinstance(turn, Mapping) and "role" in turn for turn in value)
    )


def _extract_student_prompt(row: Mapping[str, Any]) -> tuple[Any, str, str] | None:
    """Return ``(student_prompt, prompt_text, trailing_assistant_text)`` or ``None``."""
    raw_prompt = row.get("prompt")
    if not _is_turn_sequence(raw_prompt) and not (
        isinstance(raw_prompt, str) and raw_prompt.strip()
    ):
        raw_prompt = row.get("messages")
    if not _is_turn_sequence(raw_prompt) and not (
        isinstance(raw_prompt, str) and raw_prompt.strip()
    ):
        raw_prompt = row.get("question")

    trailing_assistant = ""
    if _is_turn_sequence(raw_prompt):
        user_indices = [i for i, turn in enumerate(raw_prompt) if turn.get("role") == "user"]
        if not user_indices:
            return None
        last_user = user_indices[-1]
        student_prompt: Any = [dict(turn) for turn in raw_prompt[: last_user + 1]]
        trailing_assistant = _extract_text(raw_prompt[last_user + 1 :])
        prompt_text = _extract_text(student_prompt)
        return student_prompt, prompt_text, trailing_assistant
    if isinstance(raw_prompt, str) and raw_prompt.strip():
        clean = raw_prompt.strip()
        return clean, clean, ""
    return None


def _parse_frontmatter(raw_text: str, *, rel_path: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from Markdown body; fail closed on malformed YAML."""
    match = _FRONTMATTER_RE.match(raw_text)
    if match is None:
        return {}, raw_text.strip()
    yaml_block = match.group(1)
    body = raw_text[match.end() :].strip()
    try:
        parsed = yaml.safe_load(yaml_block)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(
            f"Skill card {rel_path!r} has invalid YAML frontmatter: {exc}",
            code="skald_invalid_frontmatter",
            facts={"card": rel_path},
        ) from exc
    if parsed is None:
        return {}, body
    if not isinstance(parsed, Mapping):
        raise ActuatorRefusal(
            (
                f"Skill card {rel_path!r} frontmatter must be a YAML mapping, got "
                f"{type(parsed).__name__}."
            ),
            code="skald_invalid_frontmatter",
            facts={"card": rel_path},
        )
    return dict(parsed), body


def _normalize_tags(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[,;]", raw) if p.strip()]
        return tuple(dict.fromkeys(parts))
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
        return tuple(dict.fromkeys(parts))
    return ()


def _read_manifest_file(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActuatorRefusal(
            f"Could not read consolidation manifest {path}: {exc}",
            code="skald_invalid_manifest",
            facts={"manifest_path": str(path)},
        ) from exc
    if not isinstance(loaded, dict):
        raise ActuatorRefusal(
            f"Consolidation manifest {path} must be a JSON object, got {type(loaded).__name__}.",
            code="skald_invalid_manifest",
            facts={"manifest_path": str(path)},
        )
    return loaded


def load_consolidation_manifest(
    cards_dir: Path | str,
    manifest_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Load an explicit or sibling ``consolidation_manifest.json`` safely without symlink escape."""
    cards_root = Path(cards_dir).expanduser()
    if manifest_path is not None:
        explicit = Path(manifest_path).expanduser()
        if not explicit.is_file():
            raise ActuatorRefusal(
                f"Skill card manifest not found at {explicit}.",
                code="skald_manifest_missing",
                facts={"manifest_path": str(explicit)},
            )
        return _read_manifest_file(explicit)

    if not cards_root.exists():
        return None
    resolved_cards = cards_root.resolve()
    for candidate in (
        resolved_cards / "consolidation_manifest.json",
        resolved_cards.parent / "consolidation_manifest.json",
    ):
        if candidate.is_symlink():
            target = candidate.resolve()
            if not target.is_relative_to(resolved_cards.parent):
                raise ActuatorRefusal(
                    (
                        f"Manifest symlink {candidate} escapes parent directory "
                        f"{resolved_cards.parent}."
                    ),
                    code="skald_symlink_escape",
                )
        if candidate.is_file():
            return _read_manifest_file(candidate)
    return None


def _check_text_secrets(text: str, *, label: str) -> None:
    stats = RedactionStats()
    redacted = redact_text(text, stats)
    if stats.total > 0 or redacted != text:
        kinds = sorted(stats.by_kind) or ["secret"]
        raise ActuatorRefusal(
            f"Skill card {label!r} contains unredacted secret material ({', '.join(kinds)}). "
            "Scrub credentials before using skill cards in training. Nothing was run.",
            code="skald_secret_detected",
            facts={"card": label, "secret_kinds": kinds, "count": stats.total},
        )


def _check_inline_hint_leakage(
    text: str,
    *,
    label: str,
    forbidden_task_ids: Sequence[str] = (),
    benchmark_names: Sequence[str] = (),
) -> None:
    """Enforce the same fail-closed benchmark/verifier hint scan on inline skill cards as disk cards."""
    leakage = scan_benchmark_hint_leakage_text(
        text,
        "inline_skill_card.md",
        forbidden_task_ids=forbidden_task_ids,
        benchmark_names=benchmark_names,
    )
    if leakage:
        raise ActuatorRefusal(
            f"Skill card {label!r} failed benchmark/verifier hint leakage scan: {leakage[:5]}. "
            "Remove task IDs, benchmark names, and verifier references before training.",
            code="skald_hint_leakage",
            facts={"card": label, "findings": leakage[:10]},
        )


def load_and_validate_skill_cards(
    cards_dir: Path | str,
    *,
    target_acl_scope: str | None = None,
    manifest_path: Path | str | None = None,
    forbidden_task_ids: Sequence[str] = (),
    benchmark_names: Sequence[str] = (),
) -> list[SkillCard]:
    """Load and fail-closed validate all ``*.md`` skill cards under ``cards_dir``.

    Enforces:
    1. Non-empty directory with zero symlink escapes outside ``cards_dir``.
    2. Valid YAML frontmatter, ``weight_eligible is True`` when present, and
       non-widening ``acl_allows_target`` when ``target_acl_scope`` is set.
    3. Active non-revoked status when a ``consolidation_manifest.json`` is present.
    4. Zero unredacted secrets (:func:`actuator.proxy.redact.redact_text`).
    5. Zero benchmark/task-ID/verifier tamper hint leakage
       (:func:`actuator.harness.semantic_floor.scan_benchmark_hint_leakage`).
    """
    raw_root = Path(cards_dir).expanduser()
    if not raw_root.exists() or not raw_root.is_dir():
        raise ActuatorRefusal(
            f"Skill cards directory does not exist or is not a directory: {raw_root}.",
            code="skald_cards_missing",
            facts={"cards_dir": str(raw_root)},
        )

    clean_target_acl: str | None = None
    if target_acl_scope is not None:
        try:
            clean_target_acl = validate_acl_scope(target_acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"Invalid target_acl_scope {target_acl_scope!r}: {exc}",
                code="skald_acl_violation",
            ) from exc

    resolved_root = raw_root.resolve(strict=True)
    manifest = load_consolidation_manifest(resolved_root, manifest_path=manifest_path)
    revoked_shas: set[str] = set()
    if manifest is not None:
        status = str(manifest.get("status") or "active").strip().lower()
        if status != "active":
            raise ActuatorRefusal(
                f"Consolidation manifest for {resolved_root} has status={status!r}; "
                "rebuild consolidated skill cards before training.",
                code="skald_card_revoked",
                facts={"cards_dir": str(resolved_root), "status": status},
            )
        raw_revoked = manifest.get("revoked_doc_shas") or ()
        if isinstance(raw_revoked, Sequence) and not isinstance(raw_revoked, (str, bytes)):
            revoked_shas = {str(sha).strip() for sha in raw_revoked if str(sha).strip()}

    md_entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        base = Path(dirpath)
        for dirname in list(dirnames):
            entry = base / dirname
            if entry.is_symlink():
                target = entry.resolve()
                if not target.exists() or not target.is_relative_to(resolved_root):
                    raise ActuatorRefusal(
                        f"Symlink directory {entry} escapes skill cards root {resolved_root}.",
                        code="skald_symlink_escape",
                        facts={"path": str(entry)},
                    )
        for filename in sorted(filenames):
            entry = base / filename
            if entry.is_symlink():
                target = entry.resolve()
                if not target.exists() or not target.is_relative_to(resolved_root):
                    raise ActuatorRefusal(
                        f"Symlink {entry} escapes skill cards root {resolved_root}.",
                        code="skald_symlink_escape",
                        facts={"path": str(entry)},
                    )
                if target.is_file() and entry.suffix.lower() == ".md":
                    md_entries.append((entry.relative_to(resolved_root).as_posix(), target))
            elif entry.is_file() and entry.suffix.lower() == ".md":
                md_entries.append((entry.relative_to(resolved_root).as_posix(), entry))

    md_entries.sort(key=lambda item: item[0])
    if not md_entries:
        raise ActuatorRefusal(
            f"Skill cards directory {resolved_root} contains no Markdown (*.md) skill cards.",
            code="skald_cards_empty",
            facts={"cards_dir": str(resolved_root)},
        )

    rel_paths = [rel for rel, _ in md_entries]
    leakage = scan_benchmark_hint_leakage(
        resolved_root,
        forbidden_task_ids=forbidden_task_ids,
        benchmark_names=benchmark_names,
        relative_paths=rel_paths,
    )
    if leakage:
        raise ActuatorRefusal(
            f"Skill cards failed benchmark/verifier hint leakage scan: {leakage[:5]}. "
            "Remove task IDs, benchmark names, and verifier references from skill cards.",
            code="skald_hint_leakage",
            facts={"findings": leakage[:10]},
        )

    cards: list[SkillCard] = []
    for rel_path, file_path in md_entries:
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ActuatorRefusal(
                f"Skill card {rel_path!r} could not be read as UTF-8: {exc}",
                code="skald_card_unreadable",
                facts={"card": rel_path},
            ) from exc

        _check_text_secrets(raw_text, label=rel_path)
        frontmatter, body = _parse_frontmatter(raw_text, rel_path=rel_path)

        if "weight_eligible" in frontmatter:
            raw_elig = frontmatter["weight_eligible"]
            if raw_elig is not True:
                raise ActuatorRefusal(
                    f"Skill card {rel_path!r} has weight_eligible={raw_elig!r}; only cards "
                    "explicitly cleared with weight_eligible: true may inform weight training.",
                    code="skald_not_weight_eligible",
                    facts={"card": rel_path, "weight_eligible": raw_elig},
                )
            weight_eligible: bool | None = True
        else:
            weight_eligible = None

        raw_acl = frontmatter.get("acl_scope")
        card_acl: str | None = None
        if raw_acl is not None and str(raw_acl).strip():
            try:
                card_acl = validate_acl_scope(str(raw_acl))
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Skill card {rel_path!r} has invalid acl_scope {raw_acl!r}: {exc}",
                    code="skald_acl_violation",
                    facts={"card": rel_path, "acl_scope": raw_acl},
                ) from exc

        if clean_target_acl is not None:
            effective_src_acl = card_acl if card_acl is not None else "org"
            if not acl_allows_target(effective_src_acl, clean_target_acl):
                raise ActuatorRefusal(
                    f"Skill card {rel_path!r} has acl_scope={effective_src_acl!r}, which cannot "
                    f"enter target_acl_scope={clean_target_acl!r} (refusing cross-scope widening).",
                    code="skald_acl_violation",
                    facts={
                        "card": rel_path,
                        "card_acl_scope": effective_src_acl,
                        "target_acl_scope": clean_target_acl,
                    },
                )

        doc_id = (
            str(frontmatter["doc_id"]).strip() if frontmatter.get("doc_id") is not None else None
        )
        doc_sha = (
            str(frontmatter["doc_sha"]).strip() if frontmatter.get("doc_sha") is not None else None
        )
        if doc_id == "":
            doc_id = None
        if doc_sha == "":
            doc_sha = None
        if doc_sha is not None and doc_sha in revoked_shas:
            raise ActuatorRefusal(
                f"Skill card {rel_path!r} (doc_sha={doc_sha}) is listed as revoked in "
                "consolidation_manifest.json; remove or rebuild skill cards before training.",
                code="skald_card_revoked",
                facts={"card": rel_path, "doc_sha": doc_sha},
            )

        classification = (
            str(frontmatter["classification"]).strip().lower()
            if frontmatter.get("classification") is not None
            else None
        )
        if classification == "":
            classification = None

        if not body:
            raise ActuatorRefusal(
                f"Skill card {rel_path!r} has empty Markdown body.",
                code="skald_card_empty",
                facts={"card": rel_path},
            )

        headings = tuple(
            m.group(1).strip() for m in _HEADING_RE.finditer(body) if m.group(1).strip()
        )
        raw_title = frontmatter.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title.strip()
        elif headings:
            title = headings[0]
        else:
            title = file_path.stem.replace("-", " ").replace("_", " ").strip() or rel_path

        tags = _normalize_tags(frontmatter.get("tags"))
        cards.append(
            SkillCard(
                path=file_path,
                rel_path=rel_path,
                title=title,
                body=body,
                doc_id=doc_id,
                doc_sha=doc_sha,
                acl_scope=card_acl,
                classification=classification,
                weight_eligible=weight_eligible,
                tags=tags,
                headings=headings,
            )
        )

    return cards


def strip_explicit_answer(card_text: str, reference_answer: str | None) -> str:
    """Strip verbatim answer/solution spans (length >= 12 normalized chars) from ``card_text``.

    Ensures the teacher sees abstract procedural guidance rather than a
    copy-paste answer key for the active training example.
    """
    text = str(card_text or "").strip()
    ref = str(reference_answer or "").strip()
    if not text or not ref:
        return text

    # Collect normalized candidate spans (full reference + non-trivial lines), longest first.
    raw_candidates: list[str] = [ref]
    for line in ref.splitlines():
        cleaned = line.strip()
        if cleaned:
            raw_candidates.append(cleaned)

    spans: list[str] = []
    seen_norm: set[str] = set()
    for cand in raw_candidates:
        norm = _normalize_ws(cand)
        if len(norm) >= _MIN_STRIP_SPAN_LEN and norm not in seen_norm:
            seen_norm.add(norm)
            spans.append(cand)
    spans.sort(key=lambda s: len(_normalize_ws(s)), reverse=True)
    if not spans:
        return text

    # First drop whole lines whose normalized form matches or contains an answer span.
    kept_lines: list[str] = []
    for line in text.splitlines():
        norm_line = _normalize_ws(line)
        if not norm_line:
            kept_lines.append("")
            continue
        if any(
            norm_line == span_norm
            or (len(norm_line) >= _MIN_STRIP_SPAN_LEN and norm_line in span_norm)
            for span_norm in seen_norm
        ):
            continue
        kept_lines.append(line)
    out = "\n".join(kept_lines)

    # Next strip inline multi-word or exact verbatim spans (flexible whitespace, case-insensitive).
    for span in spans:
        tokens = span.split()
        if not tokens:
            continue
        pattern = re.compile(r"\s+".join(re.escape(tok) for tok in tokens), re.IGNORECASE)
        out = pattern.sub("", out)

    # Tidy residual blank lines / trailing spaces left by removals.
    cleaned_lines = [re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in out.splitlines()]
    collapsed: list[str] = []
    blank_run = 0
    for ln in cleaned_lines:
        if ln.strip():
            blank_run = 0
            collapsed.append(ln)
        else:
            blank_run += 1
            if blank_run <= 1 and collapsed:
                collapsed.append("")
    return "\n".join(collapsed).strip()


def _truncate_clean(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate ``text`` cleanly to ``max_chars`` on a paragraph, line, or word boundary."""
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean, False
    window = clean[:max_chars]
    min_keep = max(1, max_chars // 2)
    for sep in ("\n\n", "\n", ". ", " "):
        cut = window.rfind(sep)
        if cut >= min_keep:
            end = cut + (1 if sep == ". " else 0)
            return window[:end].rstrip(), True
    return window.rstrip(), True


def _non_heading_chars(text: str) -> int:
    body_lines = [
        ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    return sum(len(ln) for ln in body_lines)


def _match_card_for_row(
    row: Mapping[str, Any],
    prompt_text: str,
    cards: Sequence[SkillCard],
    *,
    by_sha: Mapping[str, SkillCard],
    by_id: Mapping[str, SkillCard],
    by_name: Mapping[str, SkillCard],
    card_tokens: Sequence[tuple[set[str], set[str]]],
    forbidden_task_ids: Sequence[str] = (),
    benchmark_names: Sequence[str] = (),
) -> tuple[SkillCard | None, str | None, str | None]:
    """Return ``(matched_card, inline_text, match_source)`` for one row."""
    raw_sha = row.get("doc_sha")
    if isinstance(raw_sha, str) and raw_sha.strip():
        card = by_sha.get(raw_sha.strip())
        if card is not None:
            return card, None, "doc_sha"

    raw_id = row.get("doc_id")
    if isinstance(raw_id, str) and raw_id.strip():
        card = by_id.get(raw_id.strip())
        if card is not None:
            return card, None, "doc_id"

    raw_explicit = row.get("skill_card")
    if isinstance(raw_explicit, str) and raw_explicit.strip():
        key = raw_explicit.strip().replace("\\", "/")
        for lookup in (key, key.removeprefix("skill_cards/"), Path(key).name, Path(key).stem):
            if lookup in by_name:
                return by_name[lookup], None, "skill_card"
        if key in by_id:
            return by_id[key], None, "skill_card"
        if key in by_sha:
            return by_sha[key], None, "skill_card"
        # Explicit inline skill-card guidance: enforce the same fail-closed secret & hint gates.
        _check_text_secrets(raw_explicit, label="row.skill_card")
        _check_inline_hint_leakage(
            raw_explicit,
            label="row.skill_card",
            forbidden_task_ids=forbidden_task_ids,
            benchmark_names=benchmark_names,
        )
        return None, raw_explicit.strip(), "skill_card_inline"

    prompt_toks = _content_tokens(prompt_text)
    if not prompt_toks:
        return None, None, None

    best_score = 0
    best_card: SkillCard | None = None
    for card, (header_toks, body_toks) in zip(cards, card_tokens, strict=True):
        header_hits = len(prompt_toks & header_toks)
        body_hits = len(prompt_toks & body_toks)
        score = 2 * header_hits + body_hits
        if score > best_score:
            best_score = score
            best_card = card
    if best_card is not None and best_score > 0:
        return best_card, None, "lexical"
    return None, None, None


def attach_skald_privileged_context(
    rows: Sequence[Mapping[str, Any]],
    cards: Sequence[SkillCard],
    *,
    max_chars: int = 2000,
    manifest: Mapping[str, Any] | None = None,
    forbidden_task_ids: Sequence[str] = (),
    benchmark_names: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pair each row with an abstract, answer-stripped skill card in ``privileged_context``.

    Keeps ``row["prompt"]`` strictly student-only (never injects skill cards into
    the student prompt), pairs via ``doc_sha``/``doc_id``/explicit ``skill_card``/
    deterministic lexical overlap, strips verbatim explicit answers, truncates
    cleanly to ``max_chars``, and refuses if zero rows match.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ActuatorRefusal(
            f"skald_max_chars must be a positive integer, got {max_chars!r}.",
            code="skald_invalid_budget",
        )
    if not cards:
        raise ActuatorRefusal(
            "SKALD requires at least one validated skill card.",
            code="skald_cards_empty",
        )
    if not rows:
        raise ActuatorRefusal(
            "SKALD received an empty dataset; at least one training row is required.",
            code="skald_empty_dataset",
        )

    by_sha: dict[str, SkillCard] = {}
    by_id: dict[str, SkillCard] = {}
    by_name: dict[str, SkillCard] = {}
    for card in cards:
        if card.doc_sha:
            by_sha[card.doc_sha] = card
        if card.doc_id:
            by_id[card.doc_id] = card
        by_name[card.rel_path] = card
        by_name[card.path.name] = card
        by_name.setdefault(card.path.stem, card)

    if isinstance(manifest, Mapping):
        manifest_paths = manifest.get("skill_card_paths")
        if isinstance(manifest_paths, Mapping):
            for sha, raw_rel in manifest_paths.items():
                rel = str(raw_rel).strip().replace("\\", "/")
                candidate = (
                    by_name.get(rel)
                    or by_name.get(rel.removeprefix("skill_cards/"))
                    or by_name.get(Path(rel).name)
                )
                if candidate is not None:
                    by_sha.setdefault(str(sha).strip(), candidate)

    card_tokens: list[tuple[set[str], set[str]]] = []
    for card in cards:
        header_text = " ".join([card.title, *card.headings, *card.tags])
        card_tokens.append((_content_tokens(header_text), _content_tokens(card.body)))

    updated_rows: list[dict[str, Any]] = []
    match_counts: dict[str, int] = {}
    matched_rows = 0
    unmatched_rows = 0
    answers_stripped = 0
    truncated_cards = 0

    for idx, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            raise ActuatorRefusal(
                f"SKALD row {idx} must be a mapping, got {type(raw_row).__name__}.",
                code="skald_invalid_row",
            )
        extracted = _extract_student_prompt(raw_row)
        if extracted is None:
            raise ActuatorRefusal(
                (
                    f"SKALD row {idx} has no usable prompt or user turn in messages. Nothing "
                    "was trained."
                ),
                code="skald_missing_prompt",
            )
        student_prompt, prompt_text, trailing_assistant = extracted

        card, inline_text, source = _match_card_for_row(
            raw_row,
            prompt_text,
            cards,
            by_sha=by_sha,
            by_id=by_id,
            by_name=by_name,
            card_tokens=card_tokens,
            forbidden_task_ids=forbidden_task_ids,
            benchmark_names=benchmark_names,
        )

        # Gather explicit answer text to strip from the teacher card.
        explicit_answers = [
            _extract_text(raw_row.get(col))
            for col in _EXPLICIT_ANSWER_COLUMNS
            if _extract_text(raw_row.get(col))
        ]
        # Company Brain procedural rows store the cleared procedure itself in the trailing
        # assistant turn; strip explicit answer columns always, and strip trailing assistant turns
        # on general Q&A/task rows so teacher cards never leak copy-paste answers.
        is_cb_procedural_row = (
            card is not None
            and not explicit_answers
            and str(raw_row.get("classification") or card.classification or "").lower()
            in ("workflow", "procedure")
            and bool(card.doc_sha)
            and str(raw_row.get("doc_sha") or "").strip() == card.doc_sha
        )
        if trailing_assistant and not is_cb_procedural_row:
            explicit_answers.append(trailing_assistant)

        privileged_context = ""
        if card is not None or inline_text is not None:
            matched_rows += 1
            if source is not None:
                match_counts[source] = match_counts.get(source, 0) + 1
            raw_card_body = card.body if card is not None else str(inline_text)
            filtered = raw_card_body
            for ref_ans in explicit_answers:
                after = strip_explicit_answer(filtered, ref_ans)
                if after != filtered:
                    answers_stripped += 1
                filtered = after
            if not filtered and card is not None:
                filtered = f"# {card.title}"
            elif (
                card is not None
                and _non_heading_chars(filtered) == 0
                and not filtered.startswith("#")
            ):
                filtered = f"# {card.title}"
            privileged_context, was_truncated = _truncate_clean(filtered, max_chars)
            if was_truncated:
                truncated_cards += 1
        else:
            unmatched_rows += 1

        # Preserve downstream reward/metadata columns while ensuring prompt is student-only.
        out_row = {k: v for k, v in raw_row.items() if k != "messages"}
        out_row["prompt"] = student_prompt
        out_row["privileged_context"] = privileged_context
        updated_rows.append(out_row)

    if matched_rows == 0:
        raise ActuatorRefusal(
            f"SKALD matched 0 of {len(rows)} row(s) to the {len(cards)} validated skill card(s). "
            "Include matching doc_sha/doc_id/skill_card metadata or ensure prompt terms overlap "
            "skill card titles/headings. Nothing was trained.",
            code="skald_zero_matches",
            facts={"total_rows": len(rows), "cards_loaded": len(cards)},
        )

    summary: dict[str, Any] = {
        "cards_loaded": len(cards),
        "total_rows": len(rows),
        "matched_rows": matched_rows,
        "unmatched_rows": unmatched_rows,
        "match_sources": dict(sorted(match_counts.items())),
        "answers_stripped": answers_stripped,
        "truncated_cards": truncated_cards,
        "max_chars": max_chars,
    }
    return updated_rows, summary
