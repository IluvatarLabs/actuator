"""Teach a 16-bit model new vocabulary: its own tokens keep their ids, a domain's words get new ones."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.compress.vocab_trim import PROTECTED_MARKERS, merge_pair
from actuator.errors import ActuatorRefusal

MAX_MINED_TOKEN_UTF8_BYTES = 32
_BLANK = re.compile(r"[\sĠĊĉč▁]*")
_TOKEN_FLAGS = ("special", "single_word", "lstrip", "rstrip", "normalized")
_NAMED_TOKENS = ("bos_token", "eos_token", "pad_token", "unk_token")
Merge = tuple[str, str, str]


@dataclass(frozen=True)
class VocabAdaptPlan:
    original_vocab_size: int
    adapted_vocab_size: int
    mined_merges: tuple[Merge, ...]
    new_tokens: dict[int, str]
    tokens_saved_pct: float | None
    base_tokenizer_fingerprint: str
    adapted_tokenizer_fingerprint: str
    added_tokens: tuple[str, ...] = ()
    added_special_tokens: tuple[str, ...] = ()
    base_token_count: int = 0
    adapted_token_count: int = 0

    @property
    def added_count(self) -> int:
        return len(self.new_tokens)

    @property
    def new_token_ids(self) -> tuple[int, ...]:
        return tuple(self.new_tokens)

    @property
    def new_token_strings(self) -> tuple[str, ...]:
        return tuple(self.new_tokens.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "original_vocab_size": self.original_vocab_size,
            "adapted_vocab_size": self.adapted_vocab_size,
            "added_count": self.added_count,
            "added_tokens": list(self.added_tokens),
            "added_special_tokens": list(self.added_special_tokens),
            "mined_merges": [list(m) for m in self.mined_merges],
            "tokens_saved_pct": self.tokens_saved_pct,
            "base_token_count": self.base_token_count,
            "adapted_token_count": self.adapted_token_count,
            "base_tokenizer_fingerprint": self.base_tokenizer_fingerprint,
            "adapted_tokenizer_fingerprint": self.adapted_tokenizer_fingerprint,
        }


def _unwrap(tok: Any) -> Any:
    return getattr(tok, "tokenizer", tok)


def _tokenizer_json(tok: Any) -> dict[str, Any] | None:
    backend = getattr(_unwrap(tok), "backend_tokenizer", None)
    return None if backend is None else json.loads(backend.to_str())


def _by_id(vocab: Mapping[str, int]) -> list[tuple[str, int]]:
    return sorted(vocab.items(), key=lambda item: (item[1], item[0]))


def compute_tokenizer_fingerprint(tokenizer: Any) -> str:
    """A hash of everything that decides a tokenizer's ids."""
    tok = _unwrap(tokenizer)
    parsed = _tokenizer_json(tok)
    if parsed is None:
        added = [
            {"id": i, "content": str(t), "special": bool(getattr(t, "special", False))}
            for i, t in sorted(tok.added_tokens_decoder.items())
        ]
        payload: dict[str, Any] = {
            "slow": {"vocab": _by_id(tok.get_vocab()), "added_tokens": added}
        }
    else:
        model = parsed["model"]
        vocab = model.get("vocab") or []
        payload = {
            "backend": {
                "model_type": model.get("type") or "",
                "vocab": _by_id(vocab) if isinstance(vocab, dict) else vocab,
                "merges": [
                    m.split(" ", 1) if isinstance(m, str) else m for m in model.get("merges") or ()
                ],
                "added_tokens": [
                    {"id": t["id"], "content": t["content"], **{f: t[f] for f in _TOKEN_FLAGS}}
                    for t in sorted(parsed["added_tokens"], key=lambda t: (t["id"], t["content"]))
                ],
            }
        }
    special: dict[str, Any] = {}
    for n in _NAMED_TOKENS:
        v = getattr(tok, n, None)
        if v is not None:
            special[n] = str(v)
    extra = getattr(tok, "additional_special_tokens", None)
    if extra:
        special["additional_special_tokens"] = [str(t) for t in extra]
    payload |= {"special_tokens": special, "vocab_size": len(tok)}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_bpe_fast_tokenizer(tokenizer: Any) -> tuple[bool, str]:
    parsed = _tokenizer_json(tokenizer)
    if parsed is None:
        return False, "slow_or_non_fast"
    kind = parsed["model"].get("type") or "unknown"
    return kind == "BPE", kind


def inspect_tokenizer_model_type(
    source: str | Path | None, *, allow_hub: bool = False
) -> str | None:
    if not source:
        return None
    folder = Path(source).expanduser()
    file = folder if folder.name == "tokenizer.json" else folder / "tokenizer.json"
    if allow_hub and not folder.exists():
        from actuator.recipes.gguf_header import cached_file
        from actuator.recipes.schema import hub_source

        repo, revision = hub_source(str(source))
        file = cached_file(repo, "tokenizer.json", revision) or file
    if file.is_file():
        try:
            return json.loads(file.read_text("utf-8"))["model"]["type"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return (
        "SentencePiece"
        if any((folder / n).is_file() for n in ("spiece.model", "sentencepiece.bpe.model"))
        else None
    )


def _word_counts(tok: Any, texts: Iterable[str], protected: Iterable[str]) -> Counter[tuple]:
    backend = tok.backend_tokenizer
    split = re.compile("|".join(map(re.escape, sorted(protected, key=len, reverse=True))))
    words: Counter[str] = Counter()
    for text in texts:
        for part in split.split(text):
            shown = backend.normalizer.normalize_str(part) if backend.normalizer else part
            cut = backend.pre_tokenizer
            for word, (start, end) in (
                cut.pre_tokenize_str(shown) if cut else [(shown, (0, len(shown)))]
            ):
                if shown[start:end].strip() and not _BLANK.fullmatch(word):
                    words[word] += 1
    pieces: Counter[tuple] = Counter()
    for word, count in words.items():
        pieces[tuple(t.value for t in backend.model.tokenize(word))] += count
    return pieces


def mine_additive_bpe_merges(
    tokenizer: Any, texts: Iterable[str], expand_k: int, *, min_frequency: int = 5
) -> list[Merge]:
    fits, kind = is_bpe_fast_tokenizer(tokenizer)
    if not fits:
        raise ActuatorRefusal(
            f"vocab_adapt.expand_k={expand_k} requires fast BPE, got {kind!r}.",
            code="vocab_adapt_non_bpe_tokenizer",
        )
    tok = _unwrap(tokenizer)
    parsed = _tokenizer_json(tok)
    listed = parsed["model"]["merges"]
    spaced = bool(listed) and isinstance(listed[0], str)
    protected = {*PROTECTED_MARKERS, *(t["content"] for t in parsed["added_tokens"])}
    taken = protected | set(parsed["model"]["vocab"])
    words = _word_counts(tok, texts, protected)

    def usable(pair: tuple[str, str]) -> bool:
        new = "".join(pair)
        return not (
            new in taken
            or _BLANK.fullmatch(new)
            or protected.intersection(pair)
            or (spaced and " " in new)
            or len(new.encode("utf-8")) > MAX_MINED_TOKEN_UTF8_BYTES
        )

    mined: list[Merge] = []
    while len(mined) < expand_k:
        pairs: Counter[tuple[str, str]] = Counter()
        for word, count in words.items():
            for pair in zip(word, word[1:], strict=False):
                pairs[pair] += count
        often = (p for p, c in pairs.items() if c >= min_frequency and usable(p))
        best = min(often, key=lambda p: (-pairs[p], p), default=None)
        if best is None:
            break
        new = "".join(best)
        mined.append((*best, new))
        taken.add(new)
        merged: Counter[tuple] = Counter()
        for word, count in words.items():
            merged[tuple(merge_pair(word, best))] += count
        words = merged
    return mined


def _with_merges(tokenizer: Any, mined: Sequence[Merge]) -> tuple[Any, dict[int, str]]:
    adapted = copy.deepcopy(tokenizer)
    if not mined:
        return adapted, {}
    from tokenizers import Tokenizer

    parsed = _tokenizer_json(tokenizer)
    model = parsed["model"]
    listed = isinstance((model["merges"] or [[]])[0], list)
    known = {t["content"]: t["id"] for t in parsed["added_tokens"]}
    first = max([len(tokenizer) - 1, *model["vocab"].values(), *known.values()]) + 1
    new = {first + i: word for i, (_, _, word) in enumerate(mined)}
    model["vocab"] = {**known, **model["vocab"], **{w: i for i, w in new.items()}}
    model["merges"] += [[a, b] if listed else f"{a} {b}" for a, b, _ in mined]
    adapted._tokenizer = Tokenizer.from_str(json.dumps(parsed, ensure_ascii=False))
    return adapted, new


def adapt_tokenizer(
    tokenizer: Any, cfg: Any, *, training_texts: Sequence[str] = ()
) -> tuple[Any, VocabAdaptPlan]:
    """A copy of ``tokenizer`` with the tokens ``cfg`` asks for, every old id unchanged."""
    texts = [t for t in training_texts if t]
    mined = (
        mine_additive_bpe_merges(tokenizer, texts, cfg.expand_k, min_frequency=cfg.min_frequency)
        if cfg.expand_k > 0
        else []
    )
    adapted, new = _with_merges(tokenizer, mined)
    plain = [t for t in dict.fromkeys(cfg.add_tokens) if t not in adapted.get_vocab()]
    if plain:
        adapted.add_tokens(plain)
    special = [t for t in dict.fromkeys(cfg.add_special_tokens) if t not in adapted.get_vocab()]
    if special:
        extra: list[str] = []
        for attr in ("extra_special_tokens", "additional_special_tokens"):
            vals = getattr(adapted, attr, None) or ()
            extra += vals.values() if isinstance(vals, Mapping) else vals
        adapted.add_special_tokens(
            {"additional_special_tokens": list(dict.fromkeys([*map(str, extra), *special]))}
        )
    new |= {adapted.convert_tokens_to_ids(t): t for t in (*plain, *special)}
    before = tokenizer.get_vocab()
    after = adapted.get_vocab()
    if any(after.get(t) != i for t, i in before.items()) or len(set(after.values())) != len(after):
        raise ActuatorRefusal(
            "vocab_adapt shifted or aliased an existing token ID.", code="vocab_adapt_id_shift"
        )
    counts = [
        sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)
        for tok in (tokenizer, adapted)
    ]
    return adapted, VocabAdaptPlan(
        original_vocab_size=len(tokenizer),
        adapted_vocab_size=len(adapted),
        mined_merges=tuple(mined),
        new_tokens=dict(sorted(new.items())),
        tokens_saved_pct=100.0 * (counts[0] - counts[1]) / counts[0] if counts[0] else None,
        base_tokenizer_fingerprint=compute_tokenizer_fingerprint(tokenizer),
        adapted_tokenizer_fingerprint=compute_tokenizer_fingerprint(adapted),
        added_tokens=tuple(plain),
        added_special_tokens=tuple(special),
        base_token_count=counts[0],
        adapted_token_count=counts[1],
    )


def _written_before(plan: VocabAdaptPlan, base: Any, rows: int) -> dict[int, list[int]]:
    parts = {word: (left, right) for left, right, word in plan.mined_merges}
    vocab = base.get_vocab()

    def pieces(word: str) -> list[str]:
        return [p for half in parts[word] for p in pieces(half)] if word in parts else [word]

    found = {}
    for i, token in plan.new_tokens.items():
        ids = (
            [vocab[p] for p in pieces(token)]
            if token in parts
            else base.encode(token, add_special_tokens=False)
        )
        known = [old for old in ids if old < rows]
        found[i] = [] if set(known) == {base.unk_token_id} else known
    return found


def apply_vocab_adapt_to_model(
    model: Any, base_tokenizer: Any, adapted_tokenizer: Any, plan: VocabAdaptPlan, cfg: Any
) -> dict[str, Any]:
    """Resize ``model``'s embeddings and give each new token a start from its old spelling."""
    import torch

    embeddings = model.get_input_embeddings()
    if getattr(embeddings, "weight", None) is None:
        raise ActuatorRefusal(
            "Model has no input embedding weight.", code="vocab_adapt_missing_embeddings"
        )
    before = embeddings.weight.shape[0]
    by_mean = cfg.init_method == "mean_resizing"
    model.resize_token_embeddings(
        max(len(adapted_tokenizer), before, *(i + 1 for i in plan.new_tokens)),
        pad_to_multiple_of=cfg.resize_to_multiple_of,
        mean_resizing=by_mean,
    )
    weight = model.get_input_embeddings().weight
    head = model.get_output_embeddings()
    tied = head is not None and head.weight.data_ptr() == weight.data_ptr()
    tables = [(weight, 2.0)]
    if head is not None and not tied:
        tables += [(t, -2.0) for t in (head.weight, getattr(head, "bias", None)) if t is not None]
    rows = min(before, plan.original_vocab_size)
    after = weight.shape[0]
    old = (
        {i: [] for i in plan.new_tokens if i < before}
        if by_mean
        else {
            **dict.fromkeys(range(before, after), []),
            **_written_before(plan, _unwrap(base_tokenizer), rows),
        }
    )
    with torch.no_grad():
        for table, lean in tables:
            mean = table[:rows].float().mean(dim=0)
            tilt = lean if cfg.init_method == "exp_subtoken" else 0.0
            for i, ids in old.items():
                share = torch.softmax(torch.arange(len(ids), device=table.device) * tilt, 0)
                start = torch.tensordot(share, table[ids].float(), 1) if ids else mean
                table[i] = start.to(table.dtype)
    for config in {id(c): c for c in (model.config, model.config.get_text_config())}.values():
        config.vocab_size = after
    return {
        **plan.as_dict(),
        "padded_vocab_size": after,
        "init_method": cfg.init_method,
        "tied_embeddings": tied,
    }
