"""Rule-P BPE vocabulary trimming for quantized GGUF models.

Copies quantized embedding and untied output rows for kept tokens byte-for-byte
with zero requantization (no quantization drift on kept rows), preserves BPE
merge-parent closure and merge rank order, protects all special/byte/chat/tool/
reasoning tokens, renumbers every ``tokenizer.ggml.*_token_id`` header scalar,
and refuses hashed n-gram PLE architectures whose token IDs cannot be renumbered
safely. Dropped vocabulary entries cannot be generated on off-domain text.
"""

from __future__ import annotations

import math
import string
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from actuator.compress._gguf_io import (
    GGUFKVEntry,
    GGUF_VALUE_ARRAY,
    GGUF_VALUE_FLOAT_32,
    GGUF_VALUE_SIGNED_32,
    GGUF_VALUE_STRING,
    TensorPayload,
    TensorSliceSource,
    encode_kv_value,
    kv_get,
    read_gguf_header,
    splice_kv_entries,
    tensor_row_bytes,
    write_gguf_atomic,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "GGUFTokenizer",
    "PROTECTED_MARKERS",
    "VocabTrimResult",
    "count_tokens_from_texts",
    "read_gguf_tokenizer",
    "rule_p_keep_set",
    "trim_gguf_vocab",
]

PROTECTED_MARKERS: frozenset[str] = frozenset(
    {
        "<tool_call>",
        "</tool_call>",
        "<|tool_call|>",
        "<|/tool_call|>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
        "<|thought|>",
        "<|/thought|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|turn>",
        "<turn|>",
        "<function>",
        "</function>",
        "<|eot_id|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|endoftext|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|channel>",
        "<channel|>",
    }
)
"""Chat, tool-call, and reasoning markers always preserved during vocabulary trimming."""

_VOCAB_TENSOR_NAMES: frozenset[str] = frozenset(
    {
        "token_embd.weight",
        "per_layer_token_embd.weight",
        "output.weight",
        "output.bias",
    }
)


@dataclass(frozen=True)
class GGUFTokenizer:
    """Tokenizer tables decoded from a GGUF file header."""

    model: str
    tokens: tuple[str, ...]
    token_types: tuple[int, ...]
    scores: tuple[float, ...] | None
    merges: tuple[str, ...]
    special_token_ids: Mapping[str, int]


@dataclass(frozen=True)
class VocabTrimResult:
    """Summary returned by :func:`trim_gguf_vocab`."""

    src_gguf: Path
    dst_gguf: Path
    original_vocab_size: int
    new_vocab_size: int
    merges_before: int
    merges_after: int
    tensors_trimmed: tuple[str, ...]
    renumbered_token_ids: dict[str, tuple[int, int]]
    src_bytes: int
    dst_bytes: int


def _byte_level_unicode_map() -> dict[int, str]:
    """Standard 256-byte printable Unicode alphabet used by byte-level BPE tokenizers."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    offset = 0
    for byte_val in range(256):
        if byte_val not in bs:
            bs.append(byte_val)
            cs.append(256 + offset)
            offset += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def read_gguf_tokenizer(gguf_path: str | Path) -> GGUFTokenizer:
    """Read tokenizer metadata arrays and special token IDs from a GGUF header."""
    header = read_gguf_header(gguf_path)
    tokens_raw = kv_get(header, "tokenizer.ggml.tokens")
    if not tokens_raw:
        raise ActuatorRefusal(
            f"{header.path} does not contain tokenizer.ggml.tokens metadata.",
            code="incompatible_block",
            facts={"path": str(header.path)},
        )
    tokens = tuple(str(t) for t in tokens_raw)
    types_raw = kv_get(header, "tokenizer.ggml.token_type")
    if types_raw is None:
        token_types = tuple(1 for _ in tokens)
    else:
        token_types = tuple(int(t) for t in types_raw)
    scores_raw = kv_get(header, "tokenizer.ggml.scores")
    scores = None if scores_raw is None else tuple(float(s) for s in scores_raw)
    merges_raw = kv_get(header, "tokenizer.ggml.merges") or ()
    merges = tuple(str(m) for m in merges_raw)
    model = str(kv_get(header, "tokenizer.ggml.model", "") or "")

    special_ids: dict[str, int] = {}
    for entry in header.kv_entries:
        if entry.key.startswith("tokenizer.ggml.") and entry.key.endswith("_token_id"):
            val = entry.decode()
            if isinstance(val, int) and not isinstance(val, bool):
                special_ids[entry.key] = int(val)

    return GGUFTokenizer(
        model=model,
        tokens=tokens,
        token_types=token_types,
        scores=scores,
        merges=merges,
        special_token_ids=special_ids,
    )


def _bpe_merge_pieces(pieces: list[str], merge_ranks: Mapping[tuple[str, str], int]) -> list[str]:
    """Apply greedy lowest-rank BPE merges to ``pieces``."""
    if len(pieces) < 2 or not merge_ranks:
        return pieces
    work = list(pieces)
    while len(work) >= 2:
        best_rank: int | None = None
        best_pair: tuple[str, str] | None = None
        for idx in range(len(work) - 1):
            pair = (work[idx], work[idx + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        merged: list[str] = []
        i = 0
        left, right = best_pair
        combined = left + right
        while i < len(work):
            if i + 1 < len(work) and work[i] == left and work[i + 1] == right:
                merged.append(combined)
                i += 2
            else:
                merged.append(work[i])
                i += 1
        work = merged
    return work


def _require_bpe_tokenizer(tok: GGUFTokenizer, path: str | Path) -> None:
    """Refuse non-BPE tokenizers (missing merges or unsupported tokenizer.ggml.model)."""
    model_low = tok.model.strip().lower()
    if not tok.merges or model_low not in ("gpt2", "bpe"):
        raise ActuatorRefusal(
            f"Rule-P BPE vocabulary trimming requires a BPE tokenizer with merges "
            f"(tokenizer.ggml.model in ('gpt2', 'bpe') and non-empty tokenizer.ggml.merges), "
            f"but {path} has model={tok.model!r} and {len(tok.merges)} merges.",
            code="incompatible_block",
            facts={
                "path": str(path),
                "tokenizer_model": tok.model,
                "merges_count": len(tok.merges),
            },
        )


def count_tokens_from_texts(
    gguf_path: str | Path,
    texts: Iterable[str],
) -> dict[int, int]:
    """Count token frequencies over ``texts`` using the BPE vocabulary stored in ``gguf_path``."""
    tok = read_gguf_tokenizer(gguf_path)
    _require_bpe_tokenizer(tok, gguf_path)
    token_to_id = {piece: idx for idx, piece in enumerate(tok.tokens)}
    merge_ranks: dict[tuple[str, str], int] = {}
    for rank, merge in enumerate(tok.merges):
        parts = merge.split(" ", 1)
        if len(parts) == 2:
            merge_ranks[(parts[0], parts[1])] = rank

    byte_map = _byte_level_unicode_map()
    use_byte_bpe = tok.model.lower() == "gpt2" or all(
        byte_map[b] in token_to_id for b in (0x20, 0x0A, ord("a"))
    )

    special_strings = sorted(
        (
            tok.tokens[i]
            for i, ttype in enumerate(tok.token_types)
            if ttype != 1 and len(tok.tokens[i]) >= 2
        ),
        key=len,
        reverse=True,
    )

    counts: dict[int, int] = {}

    def _bump(tid: int) -> None:
        counts[tid] = counts.get(tid, 0) + 1

    def _encode_chunk(chunk: str) -> None:
        if not chunk:
            return
        if use_byte_bpe:
            encoded = [byte_map[b] for b in chunk.encode("utf-8")]
        else:
            encoded = list(chunk)
        for piece in _bpe_merge_pieces(encoded, merge_ranks):
            tid = token_to_id.get(piece)
            if tid is not None:
                _bump(tid)
            else:
                for b in piece.encode("utf-8"):
                    hex_tok = f"<0x{b:02X}>"
                    btid = token_to_id.get(hex_tok)
                    if btid is not None:
                        _bump(btid)

    for text in texts:
        if not text:
            continue
        pos = 0
        n = len(text)
        while pos < n:
            matched_special: str | None = None
            for sp in special_strings:
                if text.startswith(sp, pos):
                    matched_special = sp
                    break
            if matched_special is not None:
                _bump(token_to_id[matched_special])
                pos += len(matched_special)
                continue
            next_pos = n
            for sp in special_strings:
                idx = text.find(sp, pos)
                if idx != -1 and idx < next_pos:
                    next_pos = idx
            _encode_chunk(text[pos:next_pos])
            pos = next_pos

    return counts


def _build_merge_parents(
    tokens: Sequence[str],
    merges: Sequence[str],
) -> dict[int, tuple[int, int]]:
    """Map each merged token ID to its canonical ``(left_id, right_id)`` BPE parents."""
    token_to_id = {piece: idx for idx, piece in enumerate(tokens)}
    parents: dict[int, tuple[int, int]] = {}
    for merge in merges:
        parts = merge.split(" ", 1)
        if len(parts) != 2:
            continue
        left, right = parts
        merged = left + right
        mid = token_to_id.get(merged)
        lid = token_to_id.get(left)
        rid = token_to_id.get(right)
        if mid is not None and lid is not None and rid is not None and mid not in parents:
            parents[mid] = (lid, rid)
    return parents


def _close_under_parents(
    seed_ids: Iterable[int],
    parents: Mapping[int, tuple[int, int]],
) -> set[int]:
    """Return transitive BPE merge-parent closure of ``seed_ids``."""
    closed = set(seed_ids)
    stack = list(closed)
    while stack:
        tid = stack.pop()
        pair = parents.get(tid)
        if pair is None:
            continue
        for parent_id in pair:
            if parent_id not in closed:
                closed.add(parent_id)
                stack.append(parent_id)
    return closed


def rule_p_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Select up to ``target_vocab_size`` token IDs closed under BPE merge parents.

    Always preserves non-normal tokens (``token_type != 1``), all 256 byte-level
    tokens, chat/tool/reasoning markers, header ``tokenizer.ggml.*_token_id``
    scalars, ``must_keep`` tokens, and ASCII punctuation, then maximizes kept
    corpus-frequency tokens via binary search over merge-parent closures.
    """
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )

    tok = read_gguf_tokenizer(gguf_path)
    _require_bpe_tokenizer(tok, gguf_path)
    vocab_size = len(tok.tokens)
    token_to_id = {piece: idx for idx, piece in enumerate(tok.tokens)}
    parents = _build_merge_parents(tok.tokens, tok.merges)

    base: set[int] = set()

    # 1. All non-normal tokens (control, unknown, byte, user-defined, unused).
    for idx, ttype in enumerate(tok.token_types):
        if ttype != 1:
            base.add(idx)

    # 2. All 256 byte-level tokens (byte-to-unicode single chars and <0xNN> fallback bytes).
    byte_map = _byte_level_unicode_map()
    for b_val in range(256):
        tid = token_to_id.get(byte_map[b_val])
        if tid is not None:
            base.add(tid)
        hex_tid = token_to_id.get(f"<0x{b_val:02X}>")
        if hex_tid is not None:
            base.add(hex_tid)

    # 3. Chat, tool-call, and reasoning markers.
    for marker in PROTECTED_MARKERS:
        tid = token_to_id.get(marker)
        if tid is not None:
            base.add(tid)

    # 4. Header tokenizer.ggml.*_token_id scalars.
    for tid in tok.special_token_ids.values():
        if 0 <= tid < vocab_size:
            base.add(tid)

    # 5. Caller-requested must_keep entries.
    for item in must_keep:
        if isinstance(item, int) and not isinstance(item, bool):
            if 0 <= item < vocab_size:
                base.add(item)
            else:
                raise ActuatorRefusal(
                    f"must_keep token id {item} is outside vocabulary [0, {vocab_size}).",
                    code="incompatible_block",
                    facts={"token_id": item, "vocab_size": vocab_size},
                )
        else:
            tid = token_to_id.get(str(item))
            if tid is not None:
                base.add(tid)

    # 6. ASCII punctuation and whitespace (bare and space-prefixed).
    space_prefix = byte_map[0x20]
    for ch in string.punctuation + " \t\n\r":
        for variant in (ch, space_prefix + ch):
            tid = token_to_id.get(variant)
            if tid is not None:
                base.add(tid)

    closed_base = _close_under_parents(base, parents)
    if len(closed_base) > target_vocab_size:
        raise ActuatorRefusal(
            f"Mandatory merge-closed vocabulary requires {len(closed_base)} tokens, "
            f"exceeding target_vocab_size={target_vocab_size}.",
            code="incompatible_block",
            facts={
                "mandatory_size": len(closed_base),
                "target_vocab_size": target_vocab_size,
            },
        )

    if target_vocab_size >= vocab_size:
        return list(range(vocab_size))

    candidates = [
        tid for tid in range(vocab_size) if tid not in closed_base
    ]
    candidates.sort(key=lambda tid: (-int(token_counts.get(tid, 0)), tid))

    lo, hi = 0, len(candidates)
    best_kept = set(closed_base)
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = _close_under_parents(closed_base.union(candidates[:mid]), parents)
        if len(trial) <= target_vocab_size:
            best_kept = trial
            lo = mid + 1
        else:
            hi = mid - 1

    # Greedy top-up if a deep-parent candidate halted prefix search short of the budget.
    if len(best_kept) < target_vocab_size:
        for tid in candidates[lo:]:
            if tid in best_kept:
                continue
            needed = _close_under_parents((tid,), parents) - best_kept
            if len(best_kept) + len(needed) <= target_vocab_size:
                best_kept.update(needed)
                if len(best_kept) == target_vocab_size:
                    break

    return sorted(best_kept)


def _make_row_subset_writer(
    src_path: Path,
    abs_offset: int,
    row_bytes: int,
    keep_ids: Sequence[int],
) -> TensorPayload:
    """Copy exact quantized row bytes for ``keep_ids`` with zero requantization."""

    def _writer(out: BinaryIO) -> int:
        written = 0
        with src_path.open("rb") as fh:
            for tid in keep_ids:
                fh.seek(abs_offset + tid * row_bytes)
                remaining = row_bytes
                while remaining > 0:
                    chunk = fh.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        raise EOFError(
                            f"Short read copying vocab row {tid} from {src_path}."
                        )
                    out.write(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
        return written

    return _writer


def trim_gguf_vocab(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    keep_ids: Sequence[int],
) -> VocabTrimResult:
    """Trim a GGUF model vocabulary byte-for-byte without requantizing embeddings.

    Refuses hashed n-gram PLE architectures (``{arch}.ple.ngram_size`` present in
    KV header) because renumbering token IDs invalidates n-gram hashes.
    """
    header = read_gguf_header(src_gguf)
    arch = str(kv_get(header, "general.architecture", "") or "")

    ple_keys = [
        entry.key
        for entry in header.kv_entries
        if entry.key == f"{arch}.ple.ngram_size"
        or entry.key.endswith(".ple.ngram_size")
        or entry.key.endswith(".ple_ngram_size")
    ]
    if ple_keys:
        raise ActuatorRefusal(
            f"Cannot trim vocabulary on hashed n-gram PLE architecture ({ple_keys[0]} present): "
            "renumbering token IDs invalidates n-gram hashes.",
            code="incompatible_block",
            facts={"architecture": arch, "ple_keys": ple_keys},
        )

    tok = read_gguf_tokenizer(header.path)
    _require_bpe_tokenizer(tok, header.path)
    orig_vocab = len(tok.tokens)
    kept = [int(i) for i in keep_ids]
    if not kept:
        raise ActuatorRefusal(
            "keep_ids must contain at least one token ID.",
            code="incompatible_block",
            facts={"original_vocab_size": orig_vocab},
        )
    if len(set(kept)) != len(kept):
        raise ActuatorRefusal(
            "keep_ids must not contain duplicate token IDs.",
            code="incompatible_block",
        )
    if any(i < 0 or i >= orig_vocab for i in kept):
        raise ActuatorRefusal(
            f"keep_ids contains out-of-range token IDs for vocab size {orig_vocab}.",
            code="incompatible_block",
            facts={"original_vocab_size": orig_vocab},
        )

    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept)}

    # Ensure all valid special header token IDs are retained and renumbered.
    renumbered: dict[str, tuple[int, int]] = {}
    kv_updates: dict[str, GGUFKVEntry | None] = {}
    for key, old_id in tok.special_token_ids.items():
        if 0 <= old_id < orig_vocab:
            if old_id not in old_to_new:
                raise ActuatorRefusal(
                    f"Required header token {key}={old_id} was omitted from keep_ids.",
                    code="incompatible_block",
                    facts={"key": key, "token_id": old_id},
                )
            new_id = old_to_new[old_id]
            orig_entry = header.kv_map[key]
            kv_updates[key] = GGUFKVEntry(
                key=key,
                value_type=orig_entry.value_type,
                raw_value=encode_kv_value(orig_entry.value_type, new_id),
            )
            renumbered[key] = (old_id, new_id)

    new_tokens = [tok.tokens[i] for i in kept]
    kept_token_set = set(new_tokens)

    kv_updates["tokenizer.ggml.tokens"] = GGUFKVEntry(
        key="tokenizer.ggml.tokens",
        value_type=GGUF_VALUE_ARRAY,
        raw_value=encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_STRING, new_tokens)),
    )

    if "tokenizer.ggml.token_type" in header.kv_map:
        new_types = [tok.token_types[i] for i in kept]
        kv_updates["tokenizer.ggml.token_type"] = GGUFKVEntry(
            key="tokenizer.ggml.token_type",
            value_type=GGUF_VALUE_ARRAY,
            raw_value=encode_kv_value(
                GGUF_VALUE_ARRAY, (GGUF_VALUE_SIGNED_32, new_types)
            ),
        )

    if tok.scores is not None and "tokenizer.ggml.scores" in header.kv_map:
        new_scores = [tok.scores[i] for i in kept]
        kv_updates["tokenizer.ggml.scores"] = GGUFKVEntry(
            key="tokenizer.ggml.scores",
            value_type=GGUF_VALUE_ARRAY,
            raw_value=encode_kv_value(
                GGUF_VALUE_ARRAY, (GGUF_VALUE_FLOAT_32, new_scores)
            ),
        )

    new_merges: list[str] = []
    if "tokenizer.ggml.merges" in header.kv_map:
        for merge in tok.merges:
            parts = merge.split(" ", 1)
            if len(parts) != 2:
                continue
            left, right = parts
            if (
                left in kept_token_set
                and right in kept_token_set
                and (left + right) in kept_token_set
            ):
                new_merges.append(merge)
        kv_updates["tokenizer.ggml.merges"] = GGUFKVEntry(
            key="tokenizer.ggml.merges",
            value_type=GGUF_VALUE_ARRAY,
            raw_value=encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_STRING, new_merges)),
        )

    if arch and f"{arch}.vocab_size" in header.kv_map:
        vocab_entry = header.kv_map[f"{arch}.vocab_size"]
        kv_updates[f"{arch}.vocab_size"] = GGUFKVEntry(
            key=vocab_entry.key,
            value_type=vocab_entry.value_type,
            raw_value=encode_kv_value(vocab_entry.value_type, len(kept)),
        )

    new_kvs = splice_kv_entries(header.kv_entries, kv_updates)

    out_tensors: list[tuple[str, Sequence[int], int, TensorPayload]] = []
    trimmed_names: list[str] = []
    for info in header.tensors:
        abs_off = header.tensor_abs_offset(info)
        if info.name in _VOCAB_TENSOR_NAMES:
            if not info.dims or info.dims[-1] < orig_vocab:
                raise ActuatorRefusal(
                    f"Vocabulary tensor {info.name!r} has outer dim "
                    f"{info.dims[-1] if info.dims else 0}, smaller than tokenizer vocabulary "
                    f"size {orig_vocab}.",
                    code="incompatible_block",
                    facts={
                        "tensor": info.name,
                        "dims": list(info.dims),
                        "original_vocab_size": orig_vocab,
                    },
                )
            if len(info.dims) == 1:
                row_bytes = tensor_row_bytes(1, info.ggml_type)
            else:
                inner_rows = math.prod(info.dims[1:-1]) if len(info.dims) > 2 else 1
                row_bytes = tensor_row_bytes(info.dims[0], info.ggml_type) * inner_rows
            new_dims = (*info.dims[:-1], len(kept))
            payload = _make_row_subset_writer(header.path, abs_off, row_bytes, kept)
            out_tensors.append((info.name, new_dims, info.ggml_type, payload))
            trimmed_names.append(info.name)
        else:
            out_tensors.append(
                (
                    info.name,
                    info.dims,
                    info.ggml_type,
                    TensorSliceSource(header.path, abs_off, info.nbytes),
                )
            )

    if not trimmed_names:
        raise ActuatorRefusal(
            f"No vocabulary tensors ({', '.join(sorted(_VOCAB_TENSOR_NAMES))}) were found in "
            f"{header.path}; refusing to write a mismatched vocabulary header.",
            code="incompatible_block",
            facts={"path": str(header.path)},
        )

    dst_path = write_gguf_atomic(
        dst_gguf,
        version=header.version,
        kv_entries=new_kvs,
        tensors=out_tensors,
        alignment=header.alignment,
    )

    return VocabTrimResult(
        src_gguf=header.path,
        dst_gguf=dst_path,
        original_vocab_size=orig_vocab,
        new_vocab_size=len(kept),
        merges_before=len(tok.merges),
        merges_after=len(new_merges),
        tensors_trimmed=tuple(trimmed_names),
        renumbered_token_ids=renumbered,
        src_bytes=header.path.stat().st_size,
        dst_bytes=dst_path.stat().st_size,
    )
