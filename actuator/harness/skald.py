"""SKALD skill cards: checked Markdown guides that only the teacher sees during self-distillation.

A card that is private, revoked, holds a secret or hints at a benchmark is refused, and the row's
own answer is cut out of the card before it becomes the row's ``privileged_context``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.harness._traces_records import content_text
from actuator.harness.contracts import JsonRecord, unsaved
from actuator.harness.grader_guards import find_leaks, hint_rules, walk_tree
from actuator.io.frontmatter import split_front_matter
from actuator.proxy.redact import RedactionStats, redact_text
from actuator.recipes.stages import acl_allows_target, validate_acl_scope

SKALD_TEACHER_PROMPT = (
    "{prompt}\n\n"
    "Use the following abstract procedural skill guide to inform your reasoning "
    "(do not quote or copy it verbatim):\n"
    "{privileged_context}\n\n"
    "Now answer with a concise, accurate response of your own."
)
SKALD_SDPO_FEEDBACK_TEMPLATE = (
    "\nUse the following abstract procedural skill guide to inform your reasoning "
    "(apply the procedure; do not quote or copy it verbatim):\n\n"
    "{feedback_raw}\n\n"
)
# A header that does not begin the file, or never ends, would leave its labels unread.
_STRAY_LABEL = re.compile(
    r"^---[ \t]*$(?:(?!^---).)*?^[ \t]*(?:weight_eligible|acl_scope|doc_sha)[ \t]*:", re.M | re.S
)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_COMMON_WORDS = re.compile(
    r"\b(?:the|and|for|that|this|with|from|are|was|were|have|has|had|not|but|your?|our|their|into|"
    r"about|can|will|should|must|only|when|where|what|which|who|how|all|any|use|using|used|apply|"
    r"cleared|workflow|procedure)\b"
)
_SHORTEST_ANSWER = 12


def _refused(code: str, message: str) -> ActuatorRefusal:
    return ActuatorRefusal(message, code=f"skald_{code}")


@dataclass(frozen=True)
class SkillCard(JsonRecord):
    path: Path = unsaved()
    rel_path: str
    title: str
    body: str = unsaved()
    doc_id: str | None = None
    doc_sha: str | None = None
    acl_scope: str | None = None
    classification: str | None = None
    weight_eligible: bool | None = None
    tags: tuple[str, ...] = ()
    headings: tuple[str, ...] = unsaved(default=())


def _said(record: Mapping[str, Any], key: str) -> str | None:
    value = record.get(key)
    return (str(value).strip() or None) if value is not None else None


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", _COMMON_WORDS.sub(" ", text.lower())))


def _flat(text: str) -> str:
    return " ".join(text.split()).lower()


def load_consolidation_manifest(cards_dir: Path | str) -> dict[str, Any] | None:
    """The Company Brain's ``consolidation_manifest.json``, in the cards' folder or beside it."""
    folder = Path(cards_dir).expanduser().resolve()
    for path in (place / "consolidation_manifest.json" for place in (folder, folder.parent)):
        if path.is_symlink() and not path.resolve().is_relative_to(folder.parent):
            why = f"Manifest symlink {path} escapes parent directory {folder.parent}."
            raise _refused("symlink_escape", why)
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            why = f"Could not read consolidation manifest {path}: {exc}"
            raise _refused("invalid_manifest", why) from exc
        if not isinstance(manifest, dict):
            why = f"Consolidation manifest {path} must be a JSON object."
            raise _refused("invalid_manifest", why)
        return manifest
    return None


def _refuse_secrets(text: str, what: str) -> None:
    found = RedactionStats()
    redact_text(text, found)
    if found.total:
        raise _refused(
            "secret_detected",
            f"{what} contains unredacted secret material ({', '.join(sorted(found.by_kind))}). "
            "Scrub credentials before using skill cards in training. Nothing was run.",
        )


def _refuse_hints(cards: Mapping[str, str | Path], what: str) -> None:
    hints = find_leaks(cards, hint_rules())
    if hints:
        raise _refused(
            "hint_leakage",
            f"{what} failed benchmark/verifier hint leakage scan: {hints[:5]}. Remove task IDs, "
            "benchmark names, and verifier references from skill cards.",
        )


def _read_card(card: str, path: Path, target: str | None, revoked: set[str]) -> SkillCard:
    what = f"Skill card {card!r}"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise _refused("card_unreadable", f"{what} could not be read as UTF-8: {exc}") from exc
    _refuse_secrets(text, what)
    try:
        header, body = split_front_matter(text)
    except yaml.YAMLError as exc:
        why = f"{what} has invalid YAML frontmatter: {exc}"
        raise _refused("invalid_frontmatter", why) from exc
    if header is None and _STRAY_LABEL.search(text):
        why = f"{what} has labels in a YAML header that does not begin the file or never ends."
        raise _refused("invalid_frontmatter", f"{why} Start the file with the header's --- line.")
    header = {} if header is None else header
    body = body.strip()
    if not isinstance(header, Mapping):
        why = f"{what} frontmatter must be a YAML mapping, got {type(header).__name__}."
        raise _refused("invalid_frontmatter", why)
    cleared = header.get("weight_eligible")
    if "weight_eligible" in header and cleared is not True:
        raise _refused(
            "not_weight_eligible",
            f"{what} has weight_eligible={cleared!r}; only cards explicitly cleared with "
            "weight_eligible: true may inform weight training.",
        )
    given = _said(header, "acl_scope")
    try:
        scope = validate_acl_scope(given) if given else None
    except ValueError as exc:
        raise _refused("acl_violation", f"{what} has invalid acl_scope {given!r}: {exc}") from exc
    if target is not None and not acl_allows_target(scope or "org", target):
        raise _refused(
            "acl_violation",
            f"{what} has acl_scope={scope or 'org'!r}, which cannot enter "
            f"target_acl_scope={target!r} (refusing cross-scope widening).",
        )
    sha = _said(header, "doc_sha")
    if sha in revoked:
        raise _refused(
            "card_revoked",
            f"{what} (doc_sha={sha}) is listed as revoked in consolidation_manifest.json; remove "
            "or rebuild skill cards before training.",
        )
    if not body:
        raise _refused("card_empty", f"{what} has empty Markdown body.")
    headings = tuple(_HEADING.findall(body))
    tags = header.get("tags") or ()
    tags = re.split(r"[,;]", tags) if isinstance(tags, str) else map(str, tags)
    return SkillCard(
        path=path,
        rel_path=card,
        title=_said(header, "title") or (*headings, re.sub("[-_]", " ", path.stem))[0],
        body=body,
        doc_id=_said(header, "doc_id"),
        doc_sha=sha,
        acl_scope=scope,
        classification=(_said(header, "classification") or "").lower() or None,
        weight_eligible=cleared,
        tags=tuple(dict.fromkeys(filter(None, (tag.strip() for tag in tags)))),
        headings=headings,
    )


def load_and_validate_skill_cards(
    cards_dir: Path | str, *, target_acl_scope: str | None = None
) -> list[SkillCard]:
    """Every ``*.md`` card under ``cards_dir``; one that may not be trained on refuses them all."""
    folder = Path(cards_dir).expanduser()
    if not folder.is_dir():
        why = f"Skill cards directory does not exist or is not a directory: {folder}."
        raise _refused("cards_missing", why)
    folder = folder.resolve()
    if target_acl_scope is not None:
        try:
            target_acl_scope = validate_acl_scope(target_acl_scope)
        except ValueError as exc:
            why = f"Invalid target_acl_scope {target_acl_scope!r}: {exc}"
            raise _refused("acl_violation", why) from exc
    manifest = load_consolidation_manifest(folder) or {}
    status = str(manifest.get("status") or "active").strip().lower()
    if status != "active":
        raise _refused(
            "card_revoked",
            f"Consolidation manifest for {folder} has status={status!r}; rebuild consolidated "
            "skill cards before training.",
        )
    files, links = walk_tree(folder)
    for link, _, problem in links:
        if problem:
            why = f"Symlink {folder / link} escapes skill cards root {folder}."
            raise _refused("symlink_escape", why)
    cards = {name: path for name, path in files.items() if name.lower().endswith(".md")}
    if not cards:
        why = f"Skill cards directory {folder} contains no Markdown (*.md) skill cards."
        raise _refused("cards_empty", why)
    _refuse_hints(cards, "Skill cards")
    revoked = {str(sha).strip() for sha in manifest.get("revoked_doc_shas") or ()}
    return [_read_card(n, cards[n], target_acl_scope, revoked) for n in sorted(cards)]


def strip_explicit_answer(card_text: str, answer: str) -> str:
    """The card without the answer, or any line of it, wherever it repeats them word for word."""
    spans = {_flat(span): span for span in (answer, *answer.splitlines())}
    spans = {flat: span for flat, span in spans.items() if len(flat) >= _SHORTEST_ANSWER}
    if not spans:
        return card_text.strip()

    def repeats(line: str) -> bool:
        return len(line) >= _SHORTEST_ANSWER and any(line in flat for flat in spans)

    text = "\n".join(line for line in card_text.splitlines() if not repeats(_flat(line)))
    for span in sorted(spans.values(), key=len, reverse=True):
        text = re.sub(r"\s+".join(map(re.escape, span.split())), "", text, flags=re.IGNORECASE)
    text = "\n".join(re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    text = text[:limit]
    for ending in ("\n\n", "\n", ". ", " "):
        cut = text.rfind(ending)
        if cut >= max(1, limit // 2):
            return text[: cut + (ending == ". ")].rstrip()
    return text.rstrip()


def _is_turns(value: Any) -> bool:
    is_list = isinstance(value, Sequence) and not isinstance(value, (str, bytes))
    return is_list and bool(value) and all(isinstance(t, Mapping) and "role" in t for t in value)


def _text(value: Any) -> str:
    parts = [turn.get("content") for turn in value] if _is_turns(value) else [value]
    return "\n".join(filter(None, map(content_text, parts))).strip()


def _split_prompt(row: Mapping[str, Any]) -> tuple[Any, str, str] | None:
    asked = (row.get(key) for key in ("prompt", "messages", "question"))
    given = next((v for v in asked if _is_turns(v) or (isinstance(v, str) and v.strip())), None)
    if given is None or isinstance(given, str):
        return given and (given.strip(), given.strip(), "")
    end = max((n for n, turn in enumerate(given, 1) if turn.get("role") == "user"), default=0)
    prompt = [dict(turn) for turn in given[:end]]
    return (prompt, _text(prompt), _text(given[end:])) if end else None


class _CardIndex:
    def __init__(self, cards: Sequence[SkillCard], manifest: Mapping[str, Any] | None) -> None:
        self.by_name = {card.path.stem: card for card in reversed(cards)}
        self.by_name.update({card.path.name: card for card in cards})
        self.by_name.update({card.rel_path: card for card in cards})
        self.by_id = {card.doc_id: card for card in cards if card.doc_id}
        self.by_sha = {card.doc_sha: card for card in cards if card.doc_sha}
        paths = (manifest or {}).get("skill_card_paths")
        for sha, name in (paths if isinstance(paths, Mapping) else {}).items():
            card = self.named(str(name))
            if card:
                self.by_sha.setdefault(str(sha).strip(), card)
        self.words = [
            (card, _words(" ".join([card.title, *card.headings, *card.tags])), _words(card.body))
            for card in cards
        ]

    def named(self, name: str) -> SkillCard | None:
        name = name.strip().replace("\\", "/")
        tries = (name, name.removeprefix("skill_cards/"), Path(name).name, Path(name).stem)
        return next((self.by_name[t] for t in tries if t in self.by_name), None)

    def find(self, row: Mapping[str, Any], prompt: str) -> tuple[SkillCard | None, str, str]:
        for key, known in (("doc_sha", self.by_sha), ("doc_id", self.by_id)):
            card = known.get(_said(row, key))
            if card:
                return card, card.body, key
        given = _said(row, "skill_card")
        if given:
            card = self.named(given) or self.by_id.get(given) or self.by_sha.get(given)
            if card:
                return card, card.body, "skill_card"
            _refuse_secrets(given, "Skill card 'row.skill_card'")
            _refuse_hints({"inline_skill_card.md": given}, "Skill card 'row.skill_card'")
            return None, given, "skill_card_inline"
        asked = _words(prompt)
        ranks = [(2 * len(asked & top) + len(asked & body), card) for card, top, body in self.words]
        score, card = max(ranks, key=lambda rank: rank[0])
        return (card, card.body, "lexical") if score else (None, "", "")


def _answers(row: Mapping[str, Any], card: SkillCard | None, reply: str) -> list[str]:
    keys = ("answer", "solution", "completion", "expected_answer", "reference")
    answers = []
    for key in keys:
        text = _text(row.get(key))
        if text:
            answers.append(text)
    kind = str(row.get("classification") or (card and card.classification) or "").lower()
    # A reply written from the card's own document is the procedure itself, not an answer to hide.
    own = card and card.doc_sha and _said(row, "doc_sha") == card.doc_sha
    if reply and (answers or not own or kind not in ("workflow", "procedure")):
        answers.append(reply)
    return answers


def attach_skald_privileged_context(
    rows: Sequence[Mapping[str, Any]],
    cards: Sequence[SkillCard],
    *,
    max_chars: int = 2000,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Give each row its card as ``privileged_context``, and count how the cards were matched."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        why = f"skald_max_chars must be a positive integer, got {max_chars!r}."
        raise _refused("invalid_budget", why)
    if not cards:
        raise _refused("cards_empty", "SKALD requires at least one validated skill card.")
    if not rows:
        raise _refused("empty_dataset", "SKALD needs at least one training row; got none.")
    index = _CardIndex(cards, manifest)
    sources = Counter()
    stripped = 0
    truncated = 0
    out = []
    for number, row in enumerate(rows):
        asked = _split_prompt(row)
        if asked is None:
            why = f"SKALD row {number} has no usable prompt or user turn in messages."
            raise _refused("missing_prompt", f"{why} Nothing was trained.")
        prompt, prompt_text, reply = asked
        card, text, source = index.find(row, prompt_text)
        sources.update([source] if source else [])
        for answer in _answers(row, card, reply) if source else ():
            left = strip_explicit_answer(text, answer)
            stripped += left != text
            text = left
        if card and not text:
            text = f"# {card.title}"
        shown = _shorten(text, max_chars)
        truncated += shown != text
        kept = {key: value for key, value in row.items() if key != "messages"}
        out.append({**kept, "prompt": prompt, "privileged_context": shown})
    if not sources:
        raise _refused(
            "zero_matches",
            f"SKALD matched 0 of {len(rows)} row(s) to the {len(cards)} validated skill card(s). "
            "Include matching doc_sha/doc_id/skill_card metadata or ensure prompt terms overlap "
            "skill card titles/headings. Nothing was trained.",
        )
    return out, {
        "cards_loaded": len(cards),
        "total_rows": len(rows),
        "matched_rows": sources.total(),
        "unmatched_rows": len(rows) - sources.total(),
        "match_sources": dict(sorted(sources.items())),
        "answers_stripped": stripped,
        "truncated_cards": truncated,
        "max_chars": max_chars,
    }
