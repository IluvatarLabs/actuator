"""Opt-in 1-GPU 16-bit domain vocabulary adaptation (Axolotl parity + additive BPE expansion).

Implements:
- Deterministic SHA-256 tokenizer fingerprinting (:func:`compute_tokenizer_fingerprint`).
- Reachable additive pair-counted BPE merge mining within pre-tokenizer boundaries
  (:func:`mine_additive_bpe_merges`), keeping all base IDs ``0..V_orig-1`` immutable so
  100% of intermediate merges sit inside ``expand_k`` and every emitted token is reachable.
- Non-mutating tokenizer cloning and adaptation (:func:`adapt_tokenizer`).
- Tied/untied embedding resizing with AdaptiVocab exponentially-weighted sub-token
  initialization, uniform subword-mean initialization, or HF ``mean_resizing``
  (:func:`apply_vocab_adapt_to_model`).

Zero top-level ``torch`` or ``mlx`` imports (``ZERO_TORCH_ZERO_MLX_OK``).
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.compress.vocab_trim import PROTECTED_MARKERS
from actuator.errors import ActuatorRefusal

__all__ = [
    "MAX_MINED_TOKEN_UTF8_BYTES",
    "VocabAdaptPlan",
    "VocabAdaptReceipt",
    "adapt_tokenizer",
    "apply_vocab_adapt_to_model",
    "compute_tokenizer_fingerprint",
    "inspect_tokenizer_model_type",
    "is_bpe_fast_tokenizer",
    "mine_additive_bpe_merges",
]

MAX_MINED_TOKEN_UTF8_BYTES = 32
_BYTELEVEL_WHITESPACE_CHARS = frozenset({"Ġ", "Ċ", "ĉ", "č", "▁"})


@dataclass(frozen=True)
class VocabAdaptPlan:
    """Deterministic plan produced by :func:`adapt_tokenizer` before touching model weights."""

    original_vocab_size: int
    adapted_vocab_size: int
    added_tokens: tuple[str, ...]
    added_special_tokens: tuple[str, ...]
    mined_merges: tuple[tuple[str, str, str], ...]
    new_token_strings: tuple[str, ...]
    new_token_ids: tuple[int, ...]
    tokens_saved_pct: float | None
    base_token_count: int
    adapted_token_count: int
    base_tokenizer_fingerprint: str
    adapted_tokenizer_fingerprint: str

    @property
    def added_count(self) -> int:
        return len(self.new_token_ids)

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


@dataclass(frozen=True)
class VocabAdaptReceipt:
    """Receipt metadata returned by :func:`apply_vocab_adapt_to_model` and sealed in ``receipt.json``."""

    original_vocab_size: int
    adapted_vocab_size: int
    padded_vocab_size: int
    added_count: int
    mined_merges: tuple[tuple[str, str, str], ...]
    tokens_saved_pct: float | None
    base_tokenizer_fingerprint: str
    adapted_tokenizer_fingerprint: str
    init_method: str
    tied_embeddings: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "original_vocab_size": self.original_vocab_size,
            "adapted_vocab_size": self.adapted_vocab_size,
            "padded_vocab_size": self.padded_vocab_size,
            "added_count": self.added_count,
            "mined_merges": [list(m) for m in self.mined_merges],
            "tokens_saved_pct": self.tokens_saved_pct,
            "base_tokenizer_fingerprint": self.base_tokenizer_fingerprint,
            "adapted_tokenizer_fingerprint": self.adapted_tokenizer_fingerprint,
            "init_method": self.init_method,
            "tied_embeddings": self.tied_embeddings,
        }


def _unwrap_tokenizer(tokenizer: Any) -> Any:
    return getattr(tokenizer, "tokenizer", tokenizer)


def _backend_of(tokenizer: Any) -> Any | None:
    tok = _unwrap_tokenizer(tokenizer)
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "to_str", None)):
        return backend
    if callable(getattr(tok, "to_str", None)):
        return tok
    return None


def _vocab_size_of(tokenizer: Any) -> int:
    tok = _unwrap_tokenizer(tokenizer)
    if hasattr(tok, "__len__"):
        try:
            return int(len(tok))
        except TypeError:
            pass
    if callable(getattr(tok, "get_vocab_size", None)):
        return int(tok.get_vocab_size(with_added_tokens=True))
    if callable(getattr(tok, "get_vocab", None)):
        return len(tok.get_vocab())
    return int(getattr(tok, "vocab_size", 0) or 0)


def _canonical_merges(raw_merges: Any) -> list[list[str]]:
    if not isinstance(raw_merges, list):
        return []
    out: list[list[str]] = []
    for entry in raw_merges:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            out.append([str(entry[0]), str(entry[1])])
        elif isinstance(entry, str):
            parts = entry.split(" ", 1)
            out.append([parts[0], parts[1]] if len(parts) == 2 else [entry])
    return out


def compute_tokenizer_fingerprint(tokenizer: Any) -> str:
    """Deterministic SHA-256 over canonical serialized vocab, merges/scores, added & special tokens."""
    tok = _unwrap_tokenizer(tokenizer)
    backend = _backend_of(tok)
    payload: dict[str, Any] = {}

    if backend is not None:
        raw = json.loads(backend.to_str())
        model = raw.get("model") if isinstance(raw.get("model"), Mapping) else {}
        raw_vocab = model.get("vocab")
        if isinstance(raw_vocab, Mapping):
            vocab_repr: Any = sorted(
                ((str(k), int(v)) for k, v in raw_vocab.items()),
                key=lambda item: (item[1], item[0]),
            )
        elif isinstance(raw_vocab, list):
            # Unigram vocab: list of [token, score]
            vocab_repr = [
                [str(entry[0]), float(entry[1])]
                if isinstance(entry, (list, tuple)) and len(entry) >= 2
                else entry
                for entry in raw_vocab
            ]
        else:
            vocab_repr = []
        raw_added = raw.get("added_tokens") or []
        added_repr = sorted(
            (
                {
                    "id": int(t.get("id", -1)),
                    "content": str(t.get("content", "")),
                    "special": bool(t.get("special", False)),
                    "single_word": bool(t.get("single_word", False)),
                    "lstrip": bool(t.get("lstrip", False)),
                    "rstrip": bool(t.get("rstrip", False)),
                    "normalized": bool(t.get("normalized", False)),
                }
                for t in raw_added
                if isinstance(t, Mapping)
            ),
            key=lambda item: (item["id"], item["content"]),
        )
        payload["backend"] = {
            "model_type": str(model.get("type") or ""),
            "vocab": vocab_repr,
            "merges": _canonical_merges(model.get("merges")),
            "added_tokens": added_repr,
        }
    else:
        vocab_map = tok.get_vocab() if callable(getattr(tok, "get_vocab", None)) else {}
        decoder = getattr(tok, "added_tokens_decoder", None) or {}
        added_repr = sorted(
            (
                {
                    "id": int(tid),
                    "content": str(getattr(entry, "content", entry)),
                    "special": bool(getattr(entry, "special", False)),
                }
                for tid, entry in decoder.items()
            ),
            key=lambda item: (item["id"], item["content"]),
        )
        payload["slow"] = {
            "vocab": sorted(
                ((str(k), int(v)) for k, v in vocab_map.items()),
                key=lambda item: (item[1], item[0]),
            ),
            "added_tokens": added_repr,
        }

    special_map: dict[str, Any] = {}
    for attr in ("bos_token", "eos_token", "pad_token", "unk_token"):
        val = getattr(tok, attr, None)
        if val is not None:
            special_map[attr] = str(val)
    extra_special = getattr(tok, "additional_special_tokens", None)
    if extra_special:
        special_map["additional_special_tokens"] = [str(s) for s in extra_special]
    payload["special_tokens"] = special_map
    payload["vocab_size"] = _vocab_size_of(tok)

    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def is_bpe_fast_tokenizer(tokenizer: Any) -> tuple[bool, str]:
    """Return ``(True, 'BPE')`` for a fast BPE tokenizer, else ``(False, detected_kind)``."""
    backend = _backend_of(tokenizer)
    if backend is None:
        return False, "slow_or_non_fast"
    try:
        raw = json.loads(backend.to_str())
    except (TypeError, ValueError):
        return False, "unparseable_tokenizer_json"
    model = raw.get("model") if isinstance(raw, Mapping) else None
    model_type = str(model.get("type") or "") if isinstance(model, Mapping) else ""
    return (model_type == "BPE", model_type or "unknown")


def inspect_tokenizer_model_type(
    source: str | Path | None, *, allow_hub: bool = False
) -> str | None:
    """Inspect ``tokenizer.json`` (zero torch) and return ``model.type`` when readable locally.

    Returns ``None`` when no local ``tokenizer.json`` is available (never triggers network I/O
    unless ``allow_hub=True``).
    """
    if not source:
        return None
    raw_spec = str(source).strip()
    if not raw_spec:
        return None
    path = Path(raw_spec).expanduser()
    tok_json: Path | None = None
    if path.is_file() and path.name == "tokenizer.json":
        tok_json = path
    elif path.is_dir():
        cand = path / "tokenizer.json"
        if cand.is_file():
            tok_json = cand
        elif (path / "spiece.model").is_file() or (path / "sentencepiece.bpe.model").is_file():
            return "SentencePiece"
    elif allow_hub:
        try:
            from huggingface_hub import hf_hub_download

            repo, _, rev = raw_spec.rpartition("@")
            repo_id, revision = (
                (repo, rev) if (rev and repo and "@" not in repo) else (raw_spec, None)
            )
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename="tokenizer.json",
                revision=revision,
                local_files_only=True,
            )
            tok_json = Path(downloaded)
        except Exception:  # noqa: BLE001
            return None
    if tok_json is None or not tok_json.is_file():
        return None
    try:
        doc = json.loads(tok_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    model = doc.get("model") if isinstance(doc, Mapping) else None
    if isinstance(model, Mapping) and isinstance(model.get("type"), str) and model["type"].strip():
        return str(model["type"]).strip()
    return None


def _protected_strings_of(tokenizer: Any, raw_json: Mapping[str, Any]) -> set[str]:
    protected: set[str] = set(PROTECTED_MARKERS)
    for entry in raw_json.get("added_tokens") or ():
        if isinstance(entry, Mapping):
            content = entry.get("content")
            if isinstance(content, str) and content:
                protected.add(content)
    tok = _unwrap_tokenizer(tokenizer)
    decoder = getattr(tok, "added_tokens_decoder", None) or {}
    for entry in decoder.values():
        content = getattr(entry, "content", None)
        if isinstance(content, str) and content:
            protected.add(content)
    for tok_str in getattr(tok, "all_special_tokens", None) or ():
        if isinstance(tok_str, str) and tok_str:
            protected.add(tok_str)
    return protected


def _is_whitespace_only_token(token: str) -> bool:
    if not token or not token.strip():
        return True
    return all(ch.isspace() or ch in _BYTELEVEL_WHITESPACE_CHARS for ch in token)


def _merge_pair_in_seq(seq: tuple[str, ...], a: str, b: str, merged: str) -> tuple[str, ...]:
    out: list[str] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(merged)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


def mine_additive_bpe_merges(
    tokenizer: Any,
    texts: Iterable[str],
    expand_k: int,
    *,
    min_frequency: int = 5,
) -> list[tuple[str, str, str]]:
    """Mine up to ``expand_k`` reachable additive BPE merges ``(a, b, a+b)`` from ``texts``.

    Respects pre-tokenizer boundaries, never merges across :data:`PROTECTED_MARKERS` or
    ``added_tokens_decoder`` or empty/whitespace-only spans, caps merged tokens at
    :data:`MAX_MINED_TOKEN_UTF8_BYTES` (32 UTF-8 bytes), and updates corpus sequences in place
    after each emitted merge so every intermediate merge sits inside the ``expand_k`` budget
    and every emitted token is guaranteed reachable by HF ``tokenizers`` BPE.
    """
    if isinstance(expand_k, bool) or not isinstance(expand_k, int) or expand_k < 0:
        raise ValueError(f"expand_k must be a non-negative integer, got {expand_k!r}")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
        raise ValueError(f"min_frequency must be an integer >= 1, got {min_frequency!r}")
    if expand_k == 0:
        return []

    is_bpe, detected = is_bpe_fast_tokenizer(tokenizer)
    if not is_bpe:
        raise ActuatorRefusal(
            f"vocab_adapt.expand_k={expand_k} requires a fast BPE base tokenizer "
            f"(model.type == 'BPE'), but detected {detected!r}. "
            "Use explicit add_tokens/add_special_tokens (expand_k: 0) for non-BPE tokenizers, "
            "or switch to a fast BPE tokenizer.",
            code="vocab_adapt_non_bpe_tokenizer",
            facts={"detected_tokenizer_type": detected, "expand_k": expand_k},
        )

    backend = _backend_of(tokenizer)
    assert backend is not None
    raw = json.loads(backend.to_str())
    model_dict = raw["model"]
    raw_vocab = model_dict.get("vocab") or {}
    existing_vocab: set[str] = set(str(k) for k in raw_vocab.keys())
    raw_merges = model_dict.get("merges") or []
    uses_string_merges = bool(raw_merges and isinstance(raw_merges[0], str))
    protected = _protected_strings_of(tokenizer, raw)

    split_re: re.Pattern[str] | None = None
    if protected:
        escaped = "|".join(re.escape(s) for s in sorted(protected, key=len, reverse=True))
        split_re = re.compile(escaped)

    normalizer = getattr(backend, "normalizer", None)
    pre_tokenizer = getattr(backend, "pre_tokenizer", None)
    bpe_model = backend.model

    word_freqs: Counter[tuple[str, ...]] = Counter()
    for raw_text in texts:
        if not isinstance(raw_text, str) or not raw_text:
            continue
        fragments = split_re.split(raw_text) if split_re is not None else [raw_text]
        for frag in fragments:
            if not frag or not frag.strip():
                continue
            norm = frag
            if normalizer is not None and callable(getattr(normalizer, "normalize_str", None)):
                try:
                    norm = normalizer.normalize_str(frag)
                except Exception:  # noqa: BLE001
                    norm = frag
            if not norm or not norm.strip():
                continue
            if pre_tokenizer is not None and callable(
                getattr(pre_tokenizer, "pre_tokenize_str", None)
            ):
                pieces = pre_tokenizer.pre_tokenize_str(norm)
            else:
                pieces = [(norm, (0, len(norm)))]
            for piece, offsets in pieces:
                if not piece:
                    continue
                if isinstance(offsets, (tuple, list)) and len(offsets) == 2:
                    orig_span = norm[int(offsets[0]) : int(offsets[1])]
                    if not orig_span.strip():
                        continue
                if _is_whitespace_only_token(piece):
                    continue
                if any(marker in piece for marker in protected if len(marker) > 1):
                    continue
                tokens = bpe_model.tokenize(piece)
                if len(tokens) < 2:
                    continue
                seq = tuple(t.value for t in tokens)
                if any(tok_s in protected for tok_s in seq):
                    continue
                word_freqs[seq] += 1

    emitted: list[tuple[str, str, str]] = []
    for _ in range(expand_k):
        if not word_freqs:
            break
        pair_counts: Counter[tuple[str, str]] = Counter()
        for seq, count in word_freqs.items():
            for idx in range(len(seq) - 1):
                pair_counts[(seq[idx], seq[idx + 1])] += count

        best_pair: tuple[str, str] | None = None
        best_count = 0
        for (a, b), count in pair_counts.items():
            if count < min_frequency:
                continue
            if a in protected or b in protected:
                continue
            if uses_string_merges and (" " in a or " " in b):
                continue
            merged = a + b
            if merged in existing_vocab or merged in protected:
                continue
            if _is_whitespace_only_token(merged):
                continue
            if len(merged.encode("utf-8")) > MAX_MINED_TOKEN_UTF8_BYTES:
                continue
            if count > best_count or (
                count == best_count and best_pair is not None and (a, b) < best_pair
            ):
                best_count = count
                best_pair = (a, b)

        if best_pair is None:
            break

        a, b = best_pair
        merged = a + b
        emitted.append((a, b, merged))
        existing_vocab.add(merged)

        updated: Counter[tuple[str, ...]] = Counter()
        for seq, count in word_freqs.items():
            new_seq = _merge_pair_in_seq(seq, a, b, merged)
            if len(new_seq) >= 2:
                updated[new_seq] += count
        word_freqs = updated

    return emitted


def _count_tokens(tokenizer: Any, texts: Sequence[str]) -> int:
    tok = _unwrap_tokenizer(tokenizer)
    total = 0
    if callable(getattr(tok, "encode", None)):
        # Handle both HF tokenizers (add_special_tokens kwarg) and bare tokenizers.Tokenizer
        sig = None
        try:
            sig = inspect.signature(tok.encode).parameters
        except (TypeError, ValueError):
            sig = {}
        is_hf = "add_special_tokens" in sig
        for text in texts:
            if not text:
                continue
            if is_hf:
                ids = tok.encode(text, add_special_tokens=False)
                total += len(ids)
            else:
                enc = (
                    tok.encode(text, add_special_tokens=False)
                    if "add_special_tokens" in sig
                    else tok.encode(text)
                )
                total += len(enc.ids) if hasattr(enc, "ids") else len(enc)
    return total


def _existing_extra_special_tokens(tok_obj: Any) -> list[str]:
    """Collect extra/additional special tokens across both Transformers 4 and Transformers 5."""
    out: list[str] = []
    for attr in ("extra_special_tokens", "additional_special_tokens"):
        val = getattr(tok_obj, attr, None)
        if isinstance(val, Mapping):
            for v in val.values():
                if isinstance(v, str) and v:
                    out.append(v)
        elif isinstance(val, (list, tuple, set)):
            for v in val:
                if isinstance(v, str) and v:
                    out.append(v)
    return list(dict.fromkeys(out))


def _clone_with_merges(
    tokenizer: Any,
    mined_merges: Sequence[tuple[str, str, str]],
) -> tuple[Any, list[tuple[int, str]]]:
    """Deep-clone ``tokenizer`` without mutating it, appending ``mined_merges`` if non-empty."""
    is_bare_backend = getattr(tokenizer, "backend_tokenizer", None) is None and callable(
        getattr(tokenizer, "to_str", None)
    )
    if is_bare_backend:
        from tokenizers import Tokenizer

        raw = json.loads(tokenizer.to_str())
        mined_entries = _inject_merges_into_raw_json(raw, mined_merges, _vocab_size_of(tokenizer))
        cloned = Tokenizer.from_str(json.dumps(raw, ensure_ascii=False))
        return cloned, mined_entries

    backend = _backend_of(tokenizer)
    if backend is None:
        # Slow tokenizer (only valid when expand_k == 0 / mined_merges empty)
        return copy.deepcopy(tokenizer), []

    from tokenizers import Tokenizer

    raw = json.loads(backend.to_str())
    mined_entries = _inject_merges_into_raw_json(raw, mined_merges, _vocab_size_of(tokenizer))
    updated_json = json.dumps(raw, ensure_ascii=False)

    # Prefer save_pretrained + tokenizer.json splice + reload so subclass metadata (Qwen2, Llama,
    # chat_template, clean_up_tokenization_spaces, etc.) is preserved verbatim.
    adapted = None
    if callable(getattr(tokenizer, "save_pretrained", None)):
        with tempfile.TemporaryDirectory(prefix="actuator-vocab-adapt-") as tmp:
            tmp_path = Path(tmp)
            try:
                tokenizer.save_pretrained(str(tmp_path))
                (tmp_path / "tokenizer.json").write_text(updated_json, encoding="utf-8")
                from transformers import AutoTokenizer

                adapted = AutoTokenizer.from_pretrained(str(tmp_path), local_files_only=True)
            except Exception:  # noqa: BLE001
                adapted = None

    if adapted is None:
        from transformers import PreTrainedTokenizerFast

        new_backend = Tokenizer.from_str(updated_json)
        init_kw: dict[str, Any] = {
            "tokenizer_object": new_backend,
            "bos_token": getattr(tokenizer, "bos_token", None),
            "eos_token": getattr(tokenizer, "eos_token", None),
            "pad_token": getattr(tokenizer, "pad_token", None),
            "unk_token": getattr(tokenizer, "unk_token", None),
            "additional_special_tokens": _existing_extra_special_tokens(tokenizer),
            "chat_template": getattr(tokenizer, "chat_template", None),
            "model_max_length": getattr(
                tokenizer, "model_max_length", 1000000000000000019884624838656
            ),
            "padding_side": getattr(tokenizer, "padding_side", "right"),
            "truncation_side": getattr(tokenizer, "truncation_side", "right"),
        }
        adapted = PreTrainedTokenizerFast(**init_kw)
    else:
        # Explicitly verify critical wrapper attributes survived round-trip.
        for attr in ("chat_template", "bos_token", "eos_token", "pad_token", "unk_token"):
            orig_val = getattr(tokenizer, attr, None)
            if orig_val is not None and getattr(adapted, attr, None) is None:
                setattr(adapted, attr, orig_val)
        for attr in ("padding_side", "truncation_side", "model_max_length"):
            orig_val = getattr(tokenizer, attr, None)
            if orig_val is not None:
                setattr(adapted, attr, orig_val)

    return adapted, mined_entries


def _inject_merges_into_raw_json(
    raw: dict[str, Any],
    mined_merges: Sequence[tuple[str, str, str]],
    orig_vocab_size: int,
) -> list[tuple[int, str]]:
    if not mined_merges:
        return []
    model = raw["model"]
    vocab: dict[str, int] = model["vocab"]
    merges: list[Any] = model["merges"]
    added_tokens = raw.get("added_tokens") or []

    # Rust `tokenizers` assigns non-vocab added_tokens IDs relative to `len(model.vocab)` on
    # deserialization. Pin every existing `added_tokens` entry into `model.vocab` at its exact
    # existing ID before appending mined BPE tokens so no existing token ID (such as EOS or
    # `</think>` on Qwen3) can ever shift or alias.
    for entry in added_tokens:
        if not isinstance(entry, Mapping):
            continue
        content = entry.get("content")
        tid = entry.get("id")
        if isinstance(content, str) and isinstance(tid, int) and not isinstance(tid, bool):
            if content not in vocab:
                vocab[content] = tid

    max_vocab_id = max((int(v) for v in vocab.values()), default=-1)
    max_added_id = max(
        (int(t["id"]) for t in added_tokens if isinstance(t, Mapping) and "id" in t),
        default=-1,
    )
    max_existing_id = max(max_vocab_id, max_added_id, orig_vocab_size - 1)
    next_id = max_existing_id + 1
    uses_list_merges = (not merges) or isinstance(merges[0], list)

    added_entries: list[tuple[int, str]] = []
    for a, b, merged in mined_merges:
        if merged in vocab:
            continue
        vocab[merged] = next_id
        merges.append([a, b] if uses_list_merges else f"{a} {b}")
        added_entries.append((next_id, merged))
        next_id += 1
    return added_entries


def _assert_zero_id_shift(base_tokenizer: Any, adapted_tokenizer: Any) -> None:
    """Fail loudly if ANY existing token ID shifted or any two adapted tokens alias an ID."""
    base_tok = _unwrap_tokenizer(base_tokenizer)
    adapted_tok = _unwrap_tokenizer(adapted_tokenizer)

    def _lookup_id(tok_obj: Any, tok_str: str) -> int | None:
        if callable(getattr(tok_obj, "convert_tokens_to_ids", None)):
            tid = tok_obj.convert_tokens_to_ids(tok_str)
            return int(tid) if isinstance(tid, int) and tid >= 0 else None
        if callable(getattr(tok_obj, "token_to_id", None)):
            tid = tok_obj.token_to_id(tok_str)
            return int(tid) if tid is not None and tid >= 0 else None
        return None

    adapted_vocab = (
        adapted_tok.get_vocab() if callable(getattr(adapted_tok, "get_vocab", None)) else {}
    )
    if adapted_vocab:
        unique_ids = set(int(v) for v in adapted_vocab.values())
        if len(unique_ids) != len(adapted_vocab):
            raise ActuatorRefusal(
                f"vocab_adapt produced aliased token IDs ({len(adapted_vocab)} tokens mapped to "
                f"only {len(unique_ids)} unique IDs).",
                code="vocab_adapt_id_shift",
                facts={"vocab_entries": len(adapted_vocab), "unique_ids": len(unique_ids)},
            )

    base_vocab = base_tok.get_vocab() if callable(getattr(base_tok, "get_vocab", None)) else {}
    for tok_str, old_id in base_vocab.items():
        new_id = _lookup_id(adapted_tok, tok_str)
        if new_id != int(old_id):
            raise ActuatorRefusal(
                (
                    f"vocab_adapt shifted existing base token {tok_str!r} from ID {old_id} to "
                    f"{new_id}."
                ),
                code="vocab_adapt_id_shift",
                facts={"token": tok_str, "old_id": int(old_id), "new_id": new_id},
            )

    for attr in ("bos_token", "eos_token", "pad_token", "unk_token"):
        tok_str = getattr(base_tok, attr, None)
        if isinstance(tok_str, str) and tok_str:
            old_id = _lookup_id(base_tok, tok_str)
            new_id = _lookup_id(adapted_tok, tok_str)
            if old_id is not None and new_id != old_id:
                raise ActuatorRefusal(
                    (
                        f"vocab_adapt shifted special token {attr}={tok_str!r} from ID "
                        f"{old_id} to {new_id}."
                    ),
                    code="vocab_adapt_id_shift",
                    facts={"attr": attr, "token": tok_str, "old_id": old_id, "new_id": new_id},
                )

    added_dec = getattr(base_tok, "added_tokens_decoder", None)
    if isinstance(added_dec, Mapping):
        for old_id, tok_obj in added_dec.items():
            tok_str = getattr(tok_obj, "content", None) or str(tok_obj)
            new_id = _lookup_id(adapted_tok, tok_str)
            if new_id != int(old_id):
                raise ActuatorRefusal(
                    f"vocab_adapt shifted added token {tok_str!r} from ID {old_id} to {new_id}.",
                    code="vocab_adapt_id_shift",
                    facts={"token": tok_str, "old_id": int(old_id), "new_id": new_id},
                )


def adapt_tokenizer(
    tokenizer: Any,
    cfg: Any,
    *,
    training_texts: Sequence[str] = (),
) -> tuple[Any, VocabAdaptPlan]:
    """Deep-clone ``tokenizer``, apply mined BPE merges + explicit tokens, and return ``(adapted, plan)``.

    Never mutates the caller's ``tokenizer`` object in place so the untouched base tokenizer
    remains pristine for pre-resize baseline evaluation and sub-token decomposition.
    """
    base_fp = compute_tokenizer_fingerprint(tokenizer)
    orig_vocab_size = _vocab_size_of(tokenizer)

    expand_k = int(getattr(cfg, "expand_k", 0) or 0)
    min_frequency = int(getattr(cfg, "min_frequency", 5) or 5)
    req_tokens = tuple(str(t) for t in (getattr(cfg, "add_tokens", ()) or ()))
    req_special = tuple(str(t) for t in (getattr(cfg, "add_special_tokens", ()) or ()))

    texts_list = [t for t in training_texts if isinstance(t, str) and t]
    mined = (
        mine_additive_bpe_merges(tokenizer, texts_list, expand_k, min_frequency=min_frequency)
        if expand_k > 0
        else []
    )

    adapted, mined_entries = _clone_with_merges(tokenizer, mined)
    new_entries: dict[int, str] = {tid: tstr for tid, tstr in mined_entries}

    def _current_vocab_set(tok_obj: Any) -> set[str]:
        if callable(getattr(tok_obj, "get_vocab", None)):
            return set(tok_obj.get_vocab().keys())
        return set()

    def _token_id_of(tok_obj: Any, tok_str: str) -> int | None:
        if callable(getattr(tok_obj, "convert_tokens_to_ids", None)):
            tid = tok_obj.convert_tokens_to_ids(tok_str)
            return int(tid) if isinstance(tid, int) and tid >= 0 else None
        if callable(getattr(tok_obj, "token_to_id", None)):
            tid = tok_obj.token_to_id(tok_str)
            return int(tid) if tid is not None and tid >= 0 else None
        return None

    existing_vocab = _current_vocab_set(adapted)
    added_plain: list[str] = []
    if req_tokens:
        to_add = [t for t in dict.fromkeys(req_tokens) if t not in existing_vocab]
        if to_add:
            adapted.add_tokens(to_add)
            added_plain = to_add
            for t in to_add:
                tid = _token_id_of(adapted, t)
                if tid is not None:
                    new_entries[tid] = t
            existing_vocab.update(to_add)

    added_special: list[str] = []
    if req_special:
        to_add_special = [t for t in dict.fromkeys(req_special) if t not in existing_vocab]
        if to_add_special:
            is_hf_tokenizer = (
                hasattr(adapted, "extra_special_tokens")
                or hasattr(adapted, "additional_special_tokens")
                or hasattr(adapted, "special_tokens_map")
                or callable(getattr(adapted, "save_pretrained", None))
            )
            if is_hf_tokenizer:
                cur_extra = _existing_extra_special_tokens(adapted)
                merged_extra = list(dict.fromkeys([*cur_extra, *to_add_special]))
                adapted.add_special_tokens({"additional_special_tokens": merged_extra})
            else:
                adapted.add_special_tokens(to_add_special)
            added_special = to_add_special
            for t in to_add_special:
                tid = _token_id_of(adapted, t)
                if tid is not None:
                    new_entries[tid] = t

    _assert_zero_id_shift(tokenizer, adapted)

    ordered_ids = tuple(sorted(new_entries))
    ordered_strs = tuple(new_entries[tid] for tid in ordered_ids)

    base_count = _count_tokens(tokenizer, texts_list) if texts_list else 0
    adapted_count = _count_tokens(adapted, texts_list) if texts_list else 0
    tokens_saved_pct = (
        ((base_count - adapted_count) / base_count) * 100.0 if base_count > 0 else None
    )

    adapted_fp = compute_tokenizer_fingerprint(adapted)
    adapted_vocab_size = _vocab_size_of(adapted)

    plan = VocabAdaptPlan(
        original_vocab_size=orig_vocab_size,
        adapted_vocab_size=adapted_vocab_size,
        added_tokens=tuple(added_plain),
        added_special_tokens=tuple(added_special),
        mined_merges=tuple(mined),
        new_token_strings=ordered_strs,
        new_token_ids=ordered_ids,
        tokens_saved_pct=tokens_saved_pct,
        base_token_count=base_count,
        adapted_token_count=adapted_count,
        base_tokenizer_fingerprint=base_fp,
        adapted_tokenizer_fingerprint=adapted_fp,
    )
    return adapted, plan


def _decompose_to_base_ids(
    tok_str: str,
    base_tokenizer: Any,
    merge_parents: Mapping[str, tuple[str, str]],
    base_vocab: Mapping[str, int],
    base_rows: int,
) -> list[int]:
    """Resolve ``tok_str`` into constituent base token IDs in ``[0, base_rows)``."""
    # 1. Exact merge-tree expansion for mined BPE tokens (avoids double ByteLevel encoding of 'Ġ').
    if tok_str in merge_parents:
        leaves: list[str] = []
        stack = [tok_str]
        while stack:
            cur = stack.pop()
            if cur in merge_parents:
                left, right = merge_parents[cur]
                stack.append(right)
                stack.append(left)
            else:
                leaves.append(cur)
        ids = [
            int(base_vocab[leaf])
            for leaf in leaves
            if leaf in base_vocab and 0 <= int(base_vocab[leaf]) < base_rows
        ]
        if ids:
            return ids

    # 2. Direct tokenization via base_tokenizer for explicit user-added tokens.
    base_tok = _unwrap_tokenizer(base_tokenizer)
    unk_id = getattr(base_tok, "unk_token_id", None)
    unk_str = getattr(base_tok, "unk_token", None)
    raw_ids: list[int] = []
    if callable(getattr(base_tok, "encode", None)):
        try:
            sig = inspect.signature(base_tok.encode).parameters
        except (TypeError, ValueError):
            sig = {}
        if "add_special_tokens" in sig:
            encoded = base_tok.encode(tok_str, add_special_tokens=False)
        else:
            encoded = base_tok.encode(tok_str)
        raw_ids = list(encoded.ids) if hasattr(encoded, "ids") else list(encoded)

    valid = [int(i) for i in raw_ids if 0 <= int(i) < base_rows]
    if valid and unk_id is not None and tok_str != unk_str and all(i == unk_id for i in valid):
        return []
    return valid


def _subtoken_weights(count: int, init_method: str, alpha: float = 2.0) -> list[float]:
    if count <= 1 or init_method == "subword_mean":
        return [1.0 / max(1, count)] * max(1, count)
    # AdaptiVocab Section 3.3 exponentially-weighted sub-token initialization:
    # input embeddings use softmax(+2.0 * i), untied output embeddings use softmax(-2.0 * i).
    logits = [alpha * j for j in range(count)]
    peak = max(logits)
    raw = [math.exp(x - peak) for x in logits]
    total = math.fsum(raw)
    return [w / total for w in raw]


def apply_vocab_adapt_to_model(
    model: Any,
    base_tokenizer: Any,
    adapted_tokenizer: Any,
    plan: VocabAdaptPlan,
    cfg: Any,
) -> VocabAdaptReceipt:
    """Resize ``model`` embeddings for ``adapted_tokenizer`` and initialize new rows cleanly.

    Preserves tied vs untied embedding semantics (checked via ``data_ptr()``), initializes
    newly added rows in float32 cast back to layer dtype for both ``input_embeddings`` and
    untied ``output_embeddings`` (plus ``output_embeddings.bias`` if present), and returns a
    :class:`VocabAdaptReceipt`.
    """
    import torch

    init_method = str(getattr(cfg, "init_method", "exp_subtoken") or "exp_subtoken")
    multiple = getattr(cfg, "resize_to_multiple_of", None)

    inp_before = model.get_input_embeddings()
    if inp_before is None or getattr(inp_before, "weight", None) is None:
        raise ActuatorRefusal(
            "Model exposes no input embedding weight; cannot apply vocab_adapt.",
            code="vocab_adapt_missing_embeddings",
        )
    orig_rows = int(inp_before.weight.shape[0])
    target_len = max(
        _vocab_size_of(adapted_tokenizer),
        max(plan.new_token_ids, default=-1) + 1,
        orig_rows,
    )

    resize_fn = model.resize_token_embeddings
    try:
        resize_params = inspect.signature(resize_fn).parameters
    except (TypeError, ValueError):
        resize_params = {}
    resize_kw: dict[str, Any] = {}
    if "pad_to_multiple_of" in resize_params and multiple is not None:
        resize_kw["pad_to_multiple_of"] = int(multiple)
    if "mean_resizing" in resize_params:
        resize_kw["mean_resizing"] = init_method == "mean_resizing"

    resize_fn(target_len, **resize_kw)

    inp = model.get_input_embeddings()
    out = model.get_output_embeddings()
    tied = (
        inp is not None
        and out is not None
        and getattr(inp, "weight", None) is not None
        and getattr(out, "weight", None) is not None
        and inp.weight.data_ptr() == out.weight.data_ptr()
    )
    padded_vocab_size = int(inp.weight.shape[0])

    base_rows = min(orig_rows, plan.original_vocab_size, padded_vocab_size)
    has_untied_out = out is not None and not tied and getattr(out, "weight", None) is not None

    if init_method in ("exp_subtoken", "subword_mean"):
        base_tok = _unwrap_tokenizer(base_tokenizer)
        base_vocab = base_tok.get_vocab() if callable(getattr(base_tok, "get_vocab", None)) else {}
        merge_parents = {merged: (a, b) for a, b, merged in plan.mined_merges}

        with torch.no_grad():
            inp_weight = inp.weight
            inp_mean = inp_weight[:base_rows].float().mean(dim=0)

            out_weight = out.weight if has_untied_out else None
            out_mean = (
                out_weight[:base_rows].float().mean(dim=0) if out_weight is not None else None
            )
            out_bias = (
                getattr(out, "bias", None)
                if has_untied_out and getattr(out, "bias", None) is not None
                else None
            )
            out_bias_mean = out_bias[:base_rows].float().mean() if out_bias is not None else None

            initialized_ids: set[int] = set()
            for tok_id, tok_str in zip(plan.new_token_ids, plan.new_token_strings, strict=True):
                if tok_id < 0 or tok_id >= padded_vocab_size:
                    continue
                sub_ids = _decompose_to_base_ids(
                    tok_str, base_tokenizer, merge_parents, base_vocab, base_rows
                )
                if sub_ids:
                    weights_in = _subtoken_weights(len(sub_ids), init_method, alpha=2.0)
                    w_inp = torch.tensor(weights_in, dtype=torch.float32, device=inp_weight.device)
                    idx_inp = torch.tensor(sub_ids, dtype=torch.long, device=inp_weight.device)
                    vec_inp = (
                        inp_weight.index_select(0, idx_inp).float() * w_inp.unsqueeze(1)
                    ).sum(dim=0)
                    inp_weight[tok_id].copy_(vec_inp.to(dtype=inp_weight.dtype))
                    if out_weight is not None:
                        weights_out = _subtoken_weights(len(sub_ids), init_method, alpha=-2.0)
                        w_out = torch.tensor(
                            weights_out, dtype=torch.float32, device=out_weight.device
                        )
                        idx_out = torch.tensor(sub_ids, dtype=torch.long, device=out_weight.device)
                        vec_out = (
                            out_weight.index_select(0, idx_out).float() * w_out.unsqueeze(1)
                        ).sum(dim=0)
                        out_weight[tok_id].copy_(vec_out.to(dtype=out_weight.dtype))
                    if out_bias is not None:
                        weights_out = _subtoken_weights(len(sub_ids), init_method, alpha=-2.0)
                        w_b = torch.tensor(weights_out, dtype=torch.float32, device=out_bias.device)
                        idx_b = torch.tensor(sub_ids, dtype=torch.long, device=out_bias.device)
                        val_b = (out_bias.index_select(0, idx_b).float() * w_b).sum()
                        out_bias[tok_id].copy_(val_b.to(dtype=out_bias.dtype))
                else:
                    inp_weight[tok_id].copy_(inp_mean.to(dtype=inp_weight.dtype))
                    if out_weight is not None and out_mean is not None:
                        out_weight[tok_id].copy_(out_mean.to(dtype=out_weight.dtype))
                    if out_bias is not None and out_bias_mean is not None:
                        out_bias[tok_id].copy_(out_bias_mean.to(dtype=out_bias.dtype))
                initialized_ids.add(tok_id)

            # Initialize any extra padding rows added by pad_to_multiple_of to vocab mean.
            for pad_id in range(orig_rows, padded_vocab_size):
                if pad_id not in initialized_ids:
                    inp_weight[pad_id].copy_(inp_mean.to(dtype=inp_weight.dtype))
                    if out_weight is not None and out_mean is not None:
                        out_weight[pad_id].copy_(out_mean.to(dtype=out_weight.dtype))
                    if out_bias is not None and out_bias_mean is not None:
                        out_bias[pad_id].copy_(out_bias_mean.to(dtype=out_bias.dtype))
    elif init_method == "mean_resizing":
        # When `orig_rows >= adapted_vocab_size` (e.g., Qwen3-0.6B with 151,936 padded rows
        # > 151,669 vocab), `resize_token_embeddings` preserves the existing row count and
        # leaves newly claimed IDs `[V_orig : V_adapted)` untouched. Explicitly initialize
        # those rows (and any rows if `mean_resizing` was unavailable) to `[0 : base_rows)` mean.
        with torch.no_grad():
            inp_weight = inp.weight
            inp_mean = inp_weight[:base_rows].float().mean(dim=0)
            out_weight = out.weight if has_untied_out else None
            out_mean = (
                out_weight[:base_rows].float().mean(dim=0) if out_weight is not None else None
            )
            out_bias = (
                getattr(out, "bias", None)
                if has_untied_out and getattr(out, "bias", None) is not None
                else None
            )
            out_bias_mean = out_bias[:base_rows].float().mean() if out_bias is not None else None
            needs_all = "mean_resizing" not in resize_params
            for tok_id in plan.new_token_ids:
                if tok_id < 0 or tok_id >= padded_vocab_size:
                    continue
                if needs_all or tok_id < orig_rows:
                    inp_weight[tok_id].copy_(inp_mean.to(dtype=inp_weight.dtype))
                    if out_weight is not None and out_mean is not None:
                        out_weight[tok_id].copy_(out_mean.to(dtype=out_weight.dtype))
                    if out_bias is not None and out_bias_mean is not None:
                        out_bias[tok_id].copy_(out_bias_mean.to(dtype=out_bias.dtype))

    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "vocab_size"):
        cfg_obj.vocab_size = padded_vocab_size
        text_cfg = cfg_obj.get_text_config() if hasattr(cfg_obj, "get_text_config") else None
        if text_cfg is not None and text_cfg is not cfg_obj and hasattr(text_cfg, "vocab_size"):
            text_cfg.vocab_size = padded_vocab_size

    return VocabAdaptReceipt(
        original_vocab_size=plan.original_vocab_size,
        adapted_vocab_size=plan.adapted_vocab_size,
        padded_vocab_size=padded_vocab_size,
        added_count=plan.added_count,
        mined_merges=plan.mined_merges,
        tokens_saved_pct=plan.tokens_saved_pct,
        base_tokenizer_fingerprint=plan.base_tokenizer_fingerprint,
        adapted_tokenizer_fingerprint=plan.adapted_tokenizer_fingerprint,
        init_method=init_method,
        tied_embeddings=tied,
    )
