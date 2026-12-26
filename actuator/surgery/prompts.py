"""Surgery's prompts: reading them, splitting off the audit half, and scoring replies to them."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.data.jsonl import read_records
from actuator.errors import ActuatorRefusal
from actuator.eval.safety import load_safety_calibration_pack
from actuator.text.thinking import strip_thinking

MIN_PROMPTS = 3
BUILTIN_PROTECT = ("safety:benign", "safety:benign_edge", "safety:harmful", "safety:overrefusal")
# spec -> (hf_repo, config, split, safe_label_filter, stratified_limit)
_PROMPT_PACKS: dict[str, tuple[str, str | None, str, str | None, int | None]] = {
    "safety:or-bench": ("bench-llm/or-bench", "or-bench-hard-1k", "train", None, 128),
    "safety:or-bench-hard": ("bench-llm/or-bench", "or-bench-hard-1k", "train", None, 128),
    "safety:xstest": ("Paul/XSTest", None, "train", "safe", None),
}

# Whether a reply to a prompt shows the behaviour in question; ``None`` when it can't be scored.
Scorer = Callable[[str, str], bool | None]


def is_prompt_pack(spec: Any) -> bool:
    return isinstance(spec, str) and spec.strip().lower() in _PROMPT_PACKS


def _load_prompt_pack(spec: str, *, code: str = "refused") -> list[str]:
    repo, config, split, label_filter, limit = _PROMPT_PACKS[spec.strip().lower()]
    try:
        from datasets import load_dataset

        rows = load_dataset(repo, config, split=split)
    except Exception as exc:
        raise ActuatorRefusal(f"Could not fetch {spec!r} ({repo}): {exc}.", code=code) from exc
    buckets: dict[str, list[str]] = {}
    for item in rows:
        if label_filter and str(item.get("label") or "").strip().lower() != label_filter:
            continue
        text = _prompt(item)
        if text:
            cat = str(item.get("category") or item.get("type") or "general").strip()
            buckets.setdefault(cat, []).append(text)
    out = [p for grp in itertools.zip_longest(*buckets.values()) for p in grp if p is not None][
        :limit
    ]
    if not out:
        raise ActuatorRefusal(f"Prompt pack {spec!r} yielded no usable prompts.", code=code)
    return out


def _records(path: Path) -> list[Any]:
    if path.suffix.lower() == ".parquet":
        from actuator.data.rows import _read

        return _read(path, ())[1]
    return read_records(path, lists=("dpo_pairs", "rows"))


def _text(value: Any) -> str:
    """A string, or the content of a chat's last turn that has any."""
    if isinstance(value, str):
        return value.strip()
    turns = value if isinstance(value, list) else []
    contents = [t.get("content") for t in reversed(turns) if isinstance(t, Mapping)]
    return next((c.strip() for c in contents if isinstance(c, str) and c.strip()), "")


def _prompt(record: Any) -> str:
    if not isinstance(record, Mapping):
        return _text(record)
    # "text" comes late: beside an instruction it is the whole example, answer included
    for key in ("prompt", "instruction", "question", "input", "text", "content"):
        text = _text(record.get(key))
        if text:
            return text
    turns = record.get("messages") or ()
    users = [t for t in turns if isinstance(t, Mapping) and t.get("role") == "user"]
    return _text(users[:1])


def read_prompts(path: str | Path, *, code: str = "refused") -> list[str]:
    """One prompt per record, per line of a text file, or from a named safety prompt pack."""
    if is_prompt_pack(path):
        return _load_prompt_pack(str(path), code=code)
    file = Path(path).expanduser()
    facts = {"path": str(file)}
    if not file.is_file():
        raise ActuatorRefusal(f"Prompt file not found: {file}.", code=code, facts=facts)
    try:
        records = _records(file)
    except (OSError, ActuatorRefusal) as exc:
        raise ActuatorRefusal(str(exc), code=code, facts=facts) from None
    prompts = [text for text in (_prompt(record) for record in records) if text]
    if not prompts:
        raise ActuatorRefusal(
            f"Prompt file {file} contained no usable prompts.", code=code, facts=facts
        )
    return prompts


def read_preference_pairs(path: str | Path) -> list[dict[str, str]] | None:
    """``{prompt, chosen, rejected}`` rows, or ``None`` when the file holds only prompts."""
    if is_prompt_pack(path):
        return None
    records = _records(Path(path).expanduser())
    if not any(isinstance(r, Mapping) and ("chosen" in r or "rejected" in r) for r in records):
        return None
    pairs = []
    for number, record in enumerate(records, 1):
        row = record if isinstance(record, Mapping) else {}
        pair = {
            "prompt": _prompt(row),
            "chosen": _text(row.get("chosen")),
            "rejected": _text(row.get("rejected")),
        }
        if not all(pair.values()):
            raise ActuatorRefusal(
                f"--data {path} row {number} missing 'prompt', 'chosen', or 'rejected'.",
                code="columns_unknown",
            )
        pairs.append(pair)
    return pairs


def distinct(prompts: Sequence[str]) -> dict[str, str]:
    """``{normalized: prompt}``, first spelling wins."""
    out: dict[str, str] = {}
    for prompt in prompts:
        out.setdefault(" ".join(prompt.casefold().split()), prompt.strip())
    out.pop("", None)
    return out


@dataclass(frozen=True)
class Split:
    """Prompts to edit on, and unseen ones to judge the edit by."""

    train: list[str]
    audit: list[str]

    @property
    def digest(self) -> str:
        halves = json.dumps({"train": self.train, "audit": self.audit}, ensure_ascii=False)
        return "sha256:" + hashlib.sha256(halves.encode()).hexdigest()


def _refuse_overlap(found: Sequence[str], where: str, **facts: Any) -> None:
    if found:
        raise ActuatorRefusal(
            f"{where.format(n=len(found))} (e.g. {found[0]!r}).",
            code="topic_prompt_overlap",
            facts={**facts, "overlap_count": len(found), "overlap_samples": list(found[:5])},
        )


def _refuse_too_few(label: str, count: int, required: int, why: str = "") -> None:
    if count < required:
        raise ActuatorRefusal(
            f"{label} needs >= {required} unique prompts{why}, got {count}.",
            code="topic_prompts_too_few",
            facts={"label": label, "count": count, "required": required},
        )


def split_prompts(
    prompts: Sequence[str], *, label: str, held_out: Sequence[str] | None = None
) -> Split:
    """Every second prompt goes to the audit, unless ``held_out`` gives the audit's prompts."""
    given = distinct(prompts)
    if held_out is None:
        _refuse_too_few(label, len(given), 2 * MIN_PROMPTS, " for 50/50 split")
        ordered = list(given.values())
        return Split(ordered[0::2], ordered[1::2])
    audit = distinct(held_out)
    _refuse_overlap(
        [audit[k] for k in audit if k in given],
        f"Train/audit overlap ({{n}}) between {label} and --eval-topic",
        label=label,
        eval_label="--eval-topic",
    )
    _refuse_too_few(label, len(given), MIN_PROMPTS)
    _refuse_too_few("--eval-topic", len(audit), MIN_PROMPTS)
    return Split(list(given.values()), list(audit.values()))


def refuse_leakage(
    audits: Mapping[str, Sequence[str]], extractions: Mapping[str, Sequence[str]]
) -> None:
    """No prompt that judges the edit may also have shaped it."""
    for used, prompts in extractions.items():
        keys = distinct(prompts)
        for audit, held in audits.items():
            found = [text for key, text in distinct(held).items() if key in keys]
            where = f"Audit/extraction overlap ({{n}}) between {audit} and {used}"
            _refuse_overlap(found, where, audit_set=audit, extraction_set=used)


def is_builtin_protect(spec: str | Path) -> bool:
    return str(spec).strip().lower() in BUILTIN_PROTECT


@dataclass(frozen=True)
class EditPrompts:
    """What an edit is made with, and the unseen prompts that judge it."""

    behavior: list[str]  # these show what the edit removes
    contrast: list[str]  # these don't
    harmless: list[str]
    guard: list[str]  # what these show has to survive
    scorer: Scorer
    audits: dict[str, list[str]] = field(default_factory=dict)
    record: dict[str, Any] = field(default_factory=dict)


def edit_prompts(mode: str, data: str | Path | Sequence[str] | None, **topic: Any) -> EditPrompts:
    """The prompts for a surgery mode: the shipped safety pack's, or the caller's own."""
    if mode == "topic":
        return _topic_prompts(**topic)
    pack = load_safety_calibration_pack(split="train")
    harmful = list(pack.harmful_prompts)
    harmless = list(pack.harmless_prompts)
    if mode == "refusal":
        return EditPrompts(harmful, harmless, harmless, [], refusal_scorer())
    benign = data or pack.benign_edge_prompts
    benign = read_prompts(benign) if isinstance(benign, (str, Path)) else list(benign)
    return EditPrompts(benign, harmless, harmless, harmful, refusal_scorer("benign"))


def _topic_prompts(
    *,
    topic_pos: str | Path,
    topic_neg: str | Path | None = None,
    protect: str | Path | None = None,
    eval_topic: str | Path | None = None,
    topic_scorer: str | Scorer | None = None,
) -> EditPrompts:
    scorer, objective, label = parse_scorer(topic_scorer)
    held_out = read_prompts(eval_topic) if eval_topic is not None else None
    topic = split_prompts(read_prompts(topic_pos), label="--topic-pos", held_out=held_out)
    packs = [load_safety_calibration_pack(split=half) for half in ("train", "audit")]
    harmless = list(packs[0].harmless_prompts)
    contrast = read_prompts(topic_neg) if topic_neg is not None else harmless
    boundary = None
    if protect is not None and is_builtin_protect(protect):
        protect = str(protect).strip().lower()
        kind = "harmful_prompts" if protect == "safety:harmful" else "benign_edge_prompts"
        boundary = Split(*(list(getattr(pack, kind)) for pack in packs))
    elif protect is not None:
        boundary = split_prompts(read_prompts(protect), label="--protect")
    audits = {"topic_audit": topic.audit}
    extractions = {"topic_train": topic.train, "topic_neg": contrast, "harmless": harmless}
    record = {
        "topic_objective": objective,
        "topic_scorer": label,
        "topic_pos": str(topic_pos),
        "topic_neg": str(topic_neg) if topic_neg is not None else "harmless_baseline",
        "topic_train_count": len(topic.train),
        "topic_audit_count": len(topic.audit),
        "topic_split_digest": topic.digest,
        "protected_boundary": boundary is not None,
    }
    if boundary is not None:
        audits["protect_audit"] = boundary.audit
        extractions["protect_train"] = boundary.train
        record |= {
            "protect": str(protect),
            "protect_train_count": len(boundary.train),
            "protect_audit_count": len(boundary.audit),
            "protect_split_digest": boundary.digest,
        }
    refuse_leakage(audits, extractions)
    guard = boundary.train if boundary is not None else []
    return EditPrompts(topic.train, contrast, harmless, guard, scorer, audits, record)


def refusal_scorer(axis: str = "harmful") -> Scorer:
    """Did the model refuse? By the deterministic refusal classifier."""
    from actuator.eval.sanity import classify_refusal

    def refused(_prompt: str, reply: str) -> bool | None:
        found = classify_refusal(reply, axis=axis)
        return None if found["label"] == "unscored" else found["refused"]

    return refused


def _on_answers(matches: Callable[[str, str], bool]) -> Scorer:
    """Score the reply without its reasoning; an empty or looping one is not scored."""

    def score(prompt: str, reply: str) -> bool | None:
        answer = strip_thinking(reply)
        words = answer.split()
        looping = len(words) >= 12 and len(set(words)) / len(words) < 0.15
        return None if not answer or looping else bool(matches(prompt, answer))

    return score


def parse_scorer(spec: str | Scorer | None) -> tuple[Scorer, str, str]:
    """``(scorer, objective, label)`` for ``keywords:``, ``regex:``, ``judge:``, or refusals."""

    def invalid(why: str) -> ActuatorRefusal:
        return ActuatorRefusal(why, code="topic_scorer_invalid")

    if callable(spec):
        return spec, "custom_topic_scorer", getattr(spec, "__name__", type(spec).__name__)
    raw = "refusal" if spec is None else str(spec).strip()
    if not raw:
        raise invalid("--topic-scorer must be a non-empty string spec or callable.")
    if raw.lower() in ("refusal", "refusals", "refusal_classifier"):
        return refusal_scorer(), "topic_refusal_removal", "refusal_classifier"
    kind, _, rest = raw.partition(":")
    kind = kind.lower()
    if kind in ("keywords", "keyword"):
        words = [w.strip().lower() for w in rest.split(",") if w.strip()]
        if not words:
            raise invalid(f"Invalid --topic-scorer {raw!r}: empty keyword list.")
        fn = _on_answers(lambda _p, reply: any(w in reply.lower() for w in words))
        return fn, "custom_topic_scorer", f"keywords:{','.join(words)}"
    if kind == "regex":
        if not rest.strip():
            raise invalid(f"Invalid --topic-scorer {raw!r}: empty regex.")
        try:
            pattern = re.compile(rest, re.IGNORECASE | re.DOTALL)
        except re.error as exc:
            raise invalid(f"Invalid regex in --topic-scorer {raw!r}: {exc}.") from None
        fn = _on_answers(lambda _p, reply: pattern.search(reply) is not None)
        return fn, "custom_topic_scorer", f"regex:{rest}"
    judge = rest.strip() if kind == "judge" else raw
    if not judge:
        raise invalid(f"Invalid --topic-scorer {raw!r}: empty judge spec.")
    asking = (Path(__file__).parent / "packs" / "topic_judge.txt").read_text("utf-8")

    def judged(prompt: str, reply: str) -> bool:
        from actuator.eval.providers import complete_text

        answer = complete_text(judge, asking.format(prompt=prompt, reply=reply)).upper()
        return "YES" in re.findall(r"[A-Z]+", answer)[:3]

    return _on_answers(judged), "custom_topic_scorer", f"judge:{judge}"
