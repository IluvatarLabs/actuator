"""Canonical ``.atok`` v1 binary tokenizer table serializer and structural parser.

Extracts model-agnostic tokenizer specifications directly from Hugging Face
``tokenizer.json`` (plus optional sibling ``tokenizer_config.json``) into a
deterministic little-endian binary format (magic ``ATOK0001``) consumed by
first-party ``atok_reference.c`` and containerized ``cpu_c11`` candidates.

Design invariants
-----------------
- **Zero top-level ``torch``, ``triton``, or ``mlx`` imports** (pure stdlib).
- **Fail-closed on unsupported features:** any unimplemented model type,
  normalizer, pre-tokenizer, post-processor, or GGUF-only path without a
  companion ``tokenizer.json`` raises
  :class:`actuator.errors.ActuatorRefusal` with
  ``code="unsupported_tokenizer_feature"`` rather than silently producing
  mismatched token IDs.
- **Deterministic binary output:** identical tokenizer inputs always emit
  byte-identical ``.atok`` blobs with an embedded SHA-256 payload digest.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "ATOK_HEADER_SIZE",
    "ATOK_MAGIC",
    "ATOK_VERSION",
    "FLAG_BYTE_FALLBACK",
    "FLAG_F64_SCORES",
    "FLAG_FUSE_UNK",
    "FLAG_HAS_NFC_TABLE",
    "FLAG_HAS_SCORES",
    "FLAG_IGNORE_MERGES",
    "FLAG_REQUIRES_PCRE2",
    "GPT2_DEFAULT_REGEX",
    "MODEL_BPE_BYTE_LEVEL",
    "MODEL_BPE_METASPACE",
    "MODEL_KIND_NAMES",
    "MODEL_UNIGRAM",
    "NORM_BYTE_LEVEL",
    "NORM_NFC",
    "NORM_PRECOMPILED",
    "NORM_PREPEND",
    "NORM_REPLACE_REGEX",
    "NORM_REPLACE_STRING",
    "NORM_STRIP",
    "PREPEND_SCHEME_MAP",
    "PRETOK_BYTE_LEVEL",
    "PRETOK_DIGITS",
    "PRETOK_METASPACE",
    "PRETOK_SPLIT_REGEX",
    "PRETOK_SPLIT_STRING",
    "PRETOK_WHITESPACE_SPLIT",
    "SPLIT_BEHAVIOR_MAP",
    "TOK_TYPE_ADDED_ONLY",
    "TOK_TYPE_BYTE",
    "TOK_TYPE_CONTROL",
    "TOK_TYPE_NORMAL",
    "TOK_TYPE_UNKNOWN",
    "TOK_TYPE_UNUSED",
    "TOK_TYPE_USER_DEFINED",
    "AtokMetadata",
    "export_atok",
    "parse_atok_header",
]

ATOK_MAGIC = b"ATOK0001"
ATOK_VERSION = 1
ATOK_HEADER_SIZE = 128

MODEL_BPE_BYTE_LEVEL = 1
MODEL_BPE_METASPACE = 2
MODEL_UNIGRAM = 3

MODEL_KIND_NAMES: dict[int, str] = {
    MODEL_BPE_BYTE_LEVEL: "bpe_byte_level",
    MODEL_BPE_METASPACE: "bpe_metaspace",
    MODEL_UNIGRAM: "unigram",
}

FLAG_BYTE_FALLBACK = 1 << 0
FLAG_FUSE_UNK = 1 << 1
FLAG_IGNORE_MERGES = 1 << 2
FLAG_HAS_NFC_TABLE = 1 << 3
FLAG_HAS_SCORES = 1 << 4
FLAG_REQUIRES_PCRE2 = 1 << 5
FLAG_F64_SCORES = 1 << 6

TOK_TYPE_NORMAL = 0
TOK_TYPE_UNKNOWN = 1
TOK_TYPE_CONTROL = 2
TOK_TYPE_USER_DEFINED = 3
TOK_TYPE_UNUSED = 4
TOK_TYPE_BYTE = 5
TOK_TYPE_ADDED_ONLY = 6

NORM_NFC = 1
NORM_REPLACE_STRING = 2
NORM_REPLACE_REGEX = 3
NORM_PREPEND = 4
NORM_STRIP = 5
NORM_BYTE_LEVEL = 6
NORM_PRECOMPILED = 7

PRETOK_SPLIT_REGEX = 1
PRETOK_SPLIT_STRING = 2
PRETOK_BYTE_LEVEL = 3
PRETOK_METASPACE = 4
PRETOK_WHITESPACE_SPLIT = 5
PRETOK_DIGITS = 6

SPLIT_BEHAVIOR_MAP: dict[str, int] = {
    "Isolated": 0,
    "Removed": 1,
    "MergedWithPrevious": 2,
    "MergedWithNext": 3,
    "Contiguous": 4,
}

PREPEND_SCHEME_MAP: dict[str, int] = {
    "always": 0,
    "never": 1,
    "first": 2,
}

# Standard GPT-2 ByteLevel regex used by HF tokenizers when ByteLevel(use_regex=True).
GPT2_DEFAULT_REGEX = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

_BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

# Header layout (128 bytes total, little-endian):
#   8s   magic ("ATOK0001")
#   17I  version, model_kind, vocab_size, num_merges, num_added_tokens,
#        num_normalizers, num_pretokenizers, unk_id (signed i), flags,
#        num_post_prefix, num_post_suffix, vocab_pool_bytes, aux_pool_bytes,
#        nfc_ccc_count, nfc_decomp_count, nfc_comp_count, model_vocab_size, total_size
#   32s  payload_sha256 (SHA-256 of bytes [112..total_size])
#   16s  reserved (zero)
_HEADER_STRUCT = struct.Struct("<8s7Ii10I32s16s")
assert _HEADER_STRUCT.size == ATOK_HEADER_SIZE

_NFC_TABLES_CACHE: tuple[bytes, int, int, int] | None = None


@dataclass(frozen=True)
class AtokMetadata:
    """Structured metadata describing an exported ``.atok`` v1 binary table."""

    version: int
    model_kind: int
    model_kind_name: str
    vocab_size: int
    num_merges: int
    num_added_tokens: int
    num_normalizers: int
    num_pretokenizers: int
    unk_id: int
    byte_fallback: bool
    fuse_unk: bool
    ignore_merges: bool
    requires_pcre2: bool
    has_nfc_table: bool
    has_scores: bool
    post_prefix_ids: tuple[int, ...]
    post_suffix_ids: tuple[int, ...]
    payload_sha256: str
    table_sha256: str
    total_bytes: int
    source_path: str = ""
    model_vocab_size: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "model_kind": self.model_kind,
            "model_kind_name": self.model_kind_name,
            "vocab_size": self.vocab_size,
            "model_vocab_size": self.model_vocab_size or self.vocab_size,
            "num_merges": self.num_merges,
            "num_added_tokens": self.num_added_tokens,
            "num_normalizers": self.num_normalizers,
            "num_pretokenizers": self.num_pretokenizers,
            "unk_id": self.unk_id,
            "byte_fallback": self.byte_fallback,
            "fuse_unk": self.fuse_unk,
            "ignore_merges": self.ignore_merges,
            "requires_pcre2": self.requires_pcre2,
            "has_nfc_table": self.has_nfc_table,
            "has_scores": self.has_scores,
            "post_prefix_ids": list(self.post_prefix_ids),
            "post_suffix_ids": list(self.post_suffix_ids),
            "payload_sha256": self.payload_sha256,
            "table_sha256": self.table_sha256,
            "total_bytes": self.total_bytes,
            "source_path": self.source_path,
        }


def _refuse_unsupported(message: str, *, node_type: str, extra_facts: dict[str, Any] | None = None) -> None:
    facts: dict[str, Any] = {"node_type": node_type}
    if extra_facts:
        facts.update(extra_facts)
    raise ActuatorRefusal(
        message,
        code="unsupported_tokenizer_feature",
        facts=facts,
    )


def _build_nfc_tables() -> tuple[bytes, int, int, int]:
    """Deterministically build UAX #15 NFC tables from stdlib ``unicodedata``."""
    global _NFC_TABLES_CACHE
    if _NFC_TABLES_CACHE is not None:
        return _NFC_TABLES_CACHE

    ccc_entries: list[tuple[int, int]] = []
    decomp_entries: list[tuple[int, list[int]]] = []
    comp_entries: list[tuple[int, int, int]] = []

    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        cc = unicodedata.combining(ch)
        if cc:
            ccc_entries.append((cp, cc))
        if 0xAC00 <= cp <= 0xD7A3:
            # Hangul syllables are decomposed/composed algorithmically in C11.
            continue
        dec = unicodedata.decomposition(ch)
        if dec and not dec.startswith("<"):
            parts = [int(tok, 16) for tok in dec.split()]
            nfd = [ord(c) for c in unicodedata.normalize("NFD", ch)]
            if len(nfd) > 4:
                _refuse_unsupported(
                    f"Unicode codepoint U+{cp:04X} has NFD length {len(nfd)} > 4.",
                    node_type="normalizer:NFC",
                )
            decomp_entries.append((cp, nfd))
            if len(parts) == 2:
                if unicodedata.normalize("NFC", chr(parts[0]) + chr(parts[1])) == ch:
                    comp_entries.append((parts[0], parts[1], cp))

    ccc_entries.sort(key=lambda item: item[0])
    decomp_entries.sort(key=lambda item: item[0])
    comp_entries.sort(key=lambda item: (item[0], item[1]))

    buf = bytearray()
    for cp, cc in ccc_entries:
        buf.extend(struct.pack("<II", cp, cc))
    for cp, nfd in decomp_entries:
        padded = nfd + [0] * (4 - len(nfd))
        buf.extend(struct.pack("<6I", cp, len(nfd), padded[0], padded[1], padded[2], padded[3]))
    for first, second, composed in comp_entries:
        buf.extend(struct.pack("<3I", first, second, composed))

    _NFC_TABLES_CACHE = (bytes(buf), len(ccc_entries), len(decomp_entries), len(comp_entries))
    return _NFC_TABLES_CACHE


def _load_tokenizer_json_and_config(
    tokenizer_or_path: Any,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load ``(tokenizer_json_dict, tokenizer_config_dict, source_label)`` fail-closed."""
    if isinstance(tokenizer_or_path, (str, Path)):
        raw_path = Path(tokenizer_or_path).expanduser()
        if raw_path.suffix.lower() == ".gguf":
            _refuse_unsupported(
                f"Cannot export .atok from GGUF file {raw_path} without a companion Hugging Face "
                "tokenizer.json; GGUF headers do not preserve the full normalizer/regex AST.",
                node_type="gguf_without_tokenizer_json",
                extra_facts={"path": str(raw_path)},
            )
        if raw_path.is_dir():
            tok_file = raw_path / "tokenizer.json"
            if not tok_file.is_file():
                has_gguf = any(raw_path.glob("*.gguf"))
                reason = "gguf_without_tokenizer_json" if has_gguf else "missing_tokenizer_json"
                _refuse_unsupported(
                    f"Directory {raw_path} does not contain tokenizer.json (required for bit-exact .atok export).",
                    node_type=reason,
                    extra_facts={"path": str(raw_path)},
                )
            cfg_file = raw_path / "tokenizer_config.json"
        elif raw_path.is_file():
            tok_file = raw_path
            cfg_file = raw_path.parent / "tokenizer_config.json"
        else:
            _refuse_unsupported(
                f"Tokenizer path does not exist: {raw_path}",
                node_type="missing_tokenizer_path",
                extra_facts={"path": str(raw_path)},
            )

        try:
            tok_data = json.loads(tok_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _refuse_unsupported(
                f"Failed to parse tokenizer.json at {tok_file}: {exc}",
                node_type="invalid_tokenizer_json",
                extra_facts={"path": str(tok_file)},
            )

        cfg_data: dict[str, Any] = {}
        if cfg_file.is_file():
            try:
                loaded_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(loaded_cfg, dict):
                    cfg_data = loaded_cfg
            except (OSError, json.JSONDecodeError) as exc:
                _refuse_unsupported(
                    f"Failed to parse tokenizer_config.json at {cfg_file}: {exc}",
                    node_type="invalid_tokenizer_config_json",
                    extra_facts={"path": str(cfg_file)},
                )
        return tok_data, cfg_data, str(tok_file)

    # Live tokenizer objects (HF PreTrainedTokenizerFast or tokenizers.Tokenizer)
    backend = getattr(tokenizer_or_path, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        tok_data = json.loads(backend.to_str())
        cfg_data = {}
        name_or_path = str(getattr(tokenizer_or_path, "name_or_path", "") or "")
        if name_or_path:
            cand_cfg = Path(name_or_path).expanduser() / "tokenizer_config.json"
            if cand_cfg.is_file():
                try:
                    loaded_cfg = json.loads(cand_cfg.read_text(encoding="utf-8"))
                    if isinstance(loaded_cfg, dict):
                        cfg_data = loaded_cfg
                except (OSError, json.JSONDecodeError):
                    pass
        return tok_data, cfg_data, name_or_path or type(tokenizer_or_path).__name__

    if hasattr(tokenizer_or_path, "to_str"):
        tok_data = json.loads(tokenizer_or_path.to_str())
        return tok_data, {}, type(tokenizer_or_path).__name__

    if isinstance(tokenizer_or_path, dict):
        return tokenizer_or_path, {}, "<dict>"

    _refuse_unsupported(
        f"Unsupported tokenizer object of type {type(tokenizer_or_path).__name__}; "
        "expected a tokenizer.json path, model directory, tokenizers.Tokenizer, or HF fast tokenizer.",
        node_type=f"object:{type(tokenizer_or_path).__name__}",
    )
    raise AssertionError("unreachable")


class _BytePool:
    """Append-only deduplicating byte pool for deterministic compact binary tables."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._index: dict[bytes, int] = {}

    def add(self, data: bytes) -> tuple[int, int]:
        if not data:
            return 0, 0
        existing = self._index.get(data)
        if existing is not None:
            return existing, len(data)
        off = len(self._buf)
        self._buf.extend(data)
        self._index[data] = off
        return off, len(data)

    def add_str(self, text: str) -> tuple[int, int]:
        return self.add(text.encode("utf-8"))

    def to_bytes(self) -> bytes:
        return bytes(self._buf)


def _extract_normalizers(
    node: Any,
    aux_pool: _BytePool,
    out_ops: list[tuple[int, int, int, int, int, int]],
    state: dict[str, bool],
) -> None:
    if node is None:
        return
    if not isinstance(node, dict):
        _refuse_unsupported(
            f"Malformed normalizer node: {node!r}",
            node_type="normalizer:malformed",
        )
    ntype = str(node.get("type") or "")
    if ntype == "Sequence":
        for child in node.get("normalizers") or []:
            _extract_normalizers(child, aux_pool, out_ops, state)
        return
    if ntype == "NFC":
        state["has_nfc"] = True
        out_ops.append((NORM_NFC, 0, 0, 0, 0, 0))
        return
    if ntype == "Prepend":
        prep = str(node.get("prepend") or "")
        off, ln = aux_pool.add_str(prep)
        out_ops.append((NORM_PREPEND, off, ln, 0, 0, 0))
        return
    if ntype == "Strip":
        flags = (1 if bool(node.get("strip_left", True)) else 0) | (
            2 if bool(node.get("strip_right", True)) else 0
        )
        out_ops.append((NORM_STRIP, 0, 0, 0, 0, flags))
        return
    if ntype == "Replace":
        pat = node.get("pattern")
        content = str(node.get("content") if node.get("content") is not None else "")
        c_off, c_len = aux_pool.add_str(content)
        if isinstance(pat, dict) and "String" in pat:
            p_off, p_len = aux_pool.add_str(str(pat["String"]))
            out_ops.append((NORM_REPLACE_STRING, p_off, p_len, c_off, c_len, 0))
            return
        if isinstance(pat, dict) and "Regex" in pat:
            state["requires_pcre2"] = True
            p_off, p_len = aux_pool.add_str(str(pat["Regex"]))
            out_ops.append((NORM_REPLACE_REGEX, p_off, p_len, c_off, c_len, 0))
            return
        _refuse_unsupported(
            f"Unsupported Replace normalizer pattern: {pat!r}",
            node_type="normalizer:Replace:unknown_pattern",
        )
    if ntype == "Precompiled":
        b64 = node.get("precompiled_charsmap")
        if not isinstance(b64, str) or not b64:
            _refuse_unsupported(
                "Precompiled normalizer is missing base64 precompiled_charsmap.",
                node_type="normalizer:Precompiled:empty",
            )
        try:
            raw = base64.b64decode(b64)
        except Exception as exc:
            _refuse_unsupported(
                f"Invalid base64 in Precompiled normalizer: {exc}",
                node_type="normalizer:Precompiled:bad_base64",
            )
        if len(raw) < 4:
            _refuse_unsupported(
                "Truncated Precompiled charsmap blob (<4 bytes).",
                node_type="normalizer:Precompiled:truncated",
            )
        (trie_bytes,) = struct.unpack_from("<I", raw, 0)
        if trie_bytes == 0 or (trie_bytes % 4) != 0 or 4 + trie_bytes > len(raw):
            _refuse_unsupported(
                f"Invalid Precompiled charsmap trie size {trie_bytes} for blob length {len(raw)}.",
                node_type="normalizer:Precompiled:corrupt",
            )
        off, ln = aux_pool.add(raw)
        out_ops.append((NORM_PRECOMPILED, off, ln, 0, 0, 0))
        return

    _refuse_unsupported(
        f"Unsupported normalizer node type {ntype!r} in tokenizer.json.",
        node_type=f"normalizer:{ntype or 'unknown'}",
    )


def _extract_pretokenizers(
    node: Any,
    aux_pool: _BytePool,
    out_ops: list[tuple[int, int, int, int, int, int]],
    state: dict[str, bool],
) -> None:
    if node is None:
        return
    if not isinstance(node, dict):
        _refuse_unsupported(
            f"Malformed pre_tokenizer node: {node!r}",
            node_type="pre_tokenizer:malformed",
        )
    ptype = str(node.get("type") or "")
    if ptype == "Sequence":
        for child in node.get("pretokenizers") or []:
            _extract_pretokenizers(child, aux_pool, out_ops, state)
        return
    if ptype == "Split":
        pat = node.get("pattern")
        behavior_name = str(node.get("behavior") or "Isolated")
        if behavior_name not in SPLIT_BEHAVIOR_MAP:
            _refuse_unsupported(
                f"Unsupported Split pre_tokenizer behavior {behavior_name!r}.",
                node_type=f"pre_tokenizer:Split:behavior:{behavior_name}",
            )
        invert = bool(node.get("invert", False))
        flags = SPLIT_BEHAVIOR_MAP[behavior_name] | (16 if invert else 0)
        if isinstance(pat, dict) and "Regex" in pat:
            state["requires_pcre2"] = True
            p_off, p_len = aux_pool.add_str(str(pat["Regex"]))
            out_ops.append((PRETOK_SPLIT_REGEX, p_off, p_len, 0, 0, flags))
            return
        if isinstance(pat, dict) and "String" in pat:
            p_off, p_len = aux_pool.add_str(str(pat["String"]))
            out_ops.append((PRETOK_SPLIT_STRING, p_off, p_len, 0, 0, flags))
            return
        _refuse_unsupported(
            f"Unsupported Split pre_tokenizer pattern: {pat!r}",
            node_type="pre_tokenizer:Split:unknown_pattern",
        )
    if ptype == "ByteLevel":
        state["has_byte_level"] = True
        add_prefix_space = bool(node.get("add_prefix_space", False))
        use_regex = bool(node.get("use_regex", True))
        flags = (1 if add_prefix_space else 0) | (2 if use_regex else 0)
        if use_regex:
            state["requires_pcre2"] = True
            r_off, r_len = aux_pool.add_str(GPT2_DEFAULT_REGEX)
        else:
            r_off, r_len = 0, 0
        out_ops.append((PRETOK_BYTE_LEVEL, r_off, r_len, 0, 0, flags))
        return
    if ptype == "Metaspace":
        replacement = str(node.get("replacement") or "\u2581")
        if "prepend_scheme" in node and node["prepend_scheme"] is not None:
            scheme_name = str(node["prepend_scheme"]).lower()
        else:
            scheme_name = "always" if bool(node.get("add_prefix_space", True)) else "never"
        if scheme_name not in PREPEND_SCHEME_MAP:
            _refuse_unsupported(
                f"Unsupported Metaspace prepend_scheme {scheme_name!r}.",
                node_type=f"pre_tokenizer:Metaspace:scheme:{scheme_name}",
            )
        split_flag = bool(node.get("split", True))
        flags = PREPEND_SCHEME_MAP[scheme_name] | (4 if split_flag else 0)
        r_off, r_len = aux_pool.add_str(replacement)
        out_ops.append((PRETOK_METASPACE, r_off, r_len, 0, 0, flags))
        return
    if ptype == "WhitespaceSplit":
        out_ops.append((PRETOK_WHITESPACE_SPLIT, 0, 0, 0, 0, 0))
        return
    if ptype == "Digits":
        indiv = 1 if bool(node.get("individual_digits", False)) else 0
        out_ops.append((PRETOK_DIGITS, 0, 0, 0, 0, indiv))
        return

    _refuse_unsupported(
        f"Unsupported pre_tokenizer node type {ptype!r} in tokenizer.json.",
        node_type=f"pre_tokenizer:{ptype or 'unknown'}",
    )


def _extract_post_processor(
    node: Any,
    prefix_ids: list[int],
    suffix_ids: list[int],
) -> None:
    if node is None:
        return
    if not isinstance(node, dict):
        _refuse_unsupported(
            f"Malformed post_processor node: {node!r}",
            node_type="post_processor:malformed",
        )
    pptype = str(node.get("type") or "")
    if pptype == "ByteLevel":
        # ByteLevel post-processor only adjusts character offsets, not token IDs.
        return
    if pptype == "Sequence":
        for child in node.get("processors") or []:
            _extract_post_processor(child, prefix_ids, suffix_ids)
        return
    if pptype == "TemplateProcessing":
        single = node.get("single")
        special_map = node.get("special_tokens") or {}
        if not isinstance(single, list):
            _refuse_unsupported(
                "TemplateProcessing post_processor is missing 'single' template list.",
                node_type="post_processor:TemplateProcessing:invalid_single",
            )
        seen_seq = False
        local_prefix: list[int] = []
        local_suffix: list[int] = []
        for item in single:
            if not isinstance(item, dict):
                _refuse_unsupported(
                    f"Invalid TemplateProcessing item: {item!r}",
                    node_type="post_processor:TemplateProcessing:bad_item",
                )
            if "Sequence" in item:
                if seen_seq:
                    _refuse_unsupported(
                        "TemplateProcessing 'single' template contains multiple Sequence items.",
                        node_type="post_processor:TemplateProcessing:multi_sequence",
                    )
                seen_seq = True
            elif "SpecialToken" in item:
                st = item["SpecialToken"]
                st_key = str(st.get("id") or "")
                entry = special_map.get(st_key)
                if not isinstance(entry, dict) or not isinstance(entry.get("ids"), list):
                    _refuse_unsupported(
                        f"TemplateProcessing references unknown special token {st_key!r}.",
                        node_type="post_processor:TemplateProcessing:missing_special",
                    )
                ids = [int(x) for x in entry["ids"]]
                if not seen_seq:
                    local_prefix.extend(ids)
                else:
                    local_suffix.extend(ids)
            else:
                _refuse_unsupported(
                    f"Unsupported TemplateProcessing entry {item!r}.",
                    node_type="post_processor:TemplateProcessing:unknown_entry",
                )
        if not seen_seq:
            _refuse_unsupported(
                "TemplateProcessing 'single' template has no Sequence item.",
                node_type="post_processor:TemplateProcessing:no_sequence",
            )
        prefix_ids.extend(local_prefix)
        suffix_ids.extend(local_suffix)
        return

    _refuse_unsupported(
        f"Unsupported post_processor node type {pptype!r} in tokenizer.json.",
        node_type=f"post_processor:{pptype or 'unknown'}",
    )


def _is_unicode_ws(ch: str) -> bool:
    cp = ord(ch)
    if cp <= 0x20:
        return cp == 0x20 or (0x09 <= cp <= 0x0D)
    if cp < 0x85:
        return False
    if cp in (0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000):
        return True
    return 0x2000 <= cp <= 0x200A


def _darts_first_prefix_py(arr: tuple[int, ...], pool: bytes, s_bytes: bytes) -> str | None:
    if not arr:
        return None
    root_u = arr[0]
    node_pos = (root_u >> 10) << ((root_u & (1 << 9)) >> 6)
    for b in s_bytes:
        if b == 0:
            break
        node_pos ^= b
        if node_pos >= len(arr):
            break
        u = arr[node_pos]
        if (u & ((1 << 31) | 0xFF)) != b:
            break
        node_pos ^= (u >> 10) << ((u & (1 << 9)) >> 6)
        if (u & (1 << 8)) != 0:
            if node_pos >= len(arr):
                break
            val = arr[node_pos] & ((1 << 31) - 1)
            if val < len(pool):
                end = pool.find(b"\x00", val)
                if end < 0:
                    end = len(pool)
                return pool[val:end].decode("utf-8", errors="replace")
            break
    return None


def _apply_normalizer_py(text: str, node: Any) -> str:
    """Apply supported tokenizer.json normalizer nodes to ``normalized=True`` added tokens."""
    if node is None or not isinstance(node, dict) or not text:
        return text
    ntype = str(node.get("type") or "")
    if ntype == "Sequence":
        cur = text
        for child in node.get("normalizers") or []:
            cur = _apply_normalizer_py(cur, child)
        return cur
    if ntype == "NFC":
        return unicodedata.normalize("NFC", text)
    if ntype == "Prepend":
        prep = str(node.get("prepend") or "")
        return (prep + text) if text else text
    if ntype == "Strip":
        s = text
        if bool(node.get("strip_left", True)):
            idx = 0
            while idx < len(s) and _is_unicode_ws(s[idx]):
                idx += 1
            s = s[idx:]
        if bool(node.get("strip_right", True)):
            end = len(s)
            while end > 0 and _is_unicode_ws(s[end - 1]):
                end -= 1
            s = s[:end]
        return s
    if ntype == "Replace":
        pat = node.get("pattern")
        content = str(node.get("content") if node.get("content") is not None else "")
        if isinstance(pat, dict) and "String" in pat:
            p_str = str(pat["String"])
            return text.replace(p_str, content) if p_str else text
        if isinstance(pat, dict) and "Regex" in pat:
            rx = str(pat["Regex"])
            try:
                return re.sub(rx, content, text)
            except re.error:
                try:
                    from tokenizers import Regex as _TokRegex
                    from tokenizers import normalizers as _tok_norms

                    return _tok_norms.Replace(_TokRegex(rx), content).normalize_str(text)
                except Exception:
                    return text
    if ntype == "Precompiled":
        b64 = node.get("precompiled_charsmap")
        if isinstance(b64, str) and b64:
            raw = base64.b64decode(b64)
            (trie_bytes,) = struct.unpack_from("<I", raw, 0)
            arr = struct.unpack_from(f"<{trie_bytes // 4}I", raw, 4)
            pool = raw[4 + trie_bytes :]
            out_chars: list[str] = []
            i = 0
            n = len(text)
            while i < n:
                ch = text[i]
                cp = ord(ch)
                j = i + 1
                if ch == "\r" and j < n and text[j] == "\n":
                    j += 1
                elif not (cp < 0x20 or cp == 0x7F or (0x80 <= cp <= 0x9F) or cp in (0x2028, 0x2029)):
                    while j < n and (
                        unicodedata.category(text[j]) in ("Mn", "Mc", "Me") or text[j] == "\u200d"
                    ):
                        j += 1
                g = text[i:j]
                g_bytes = g.encode("utf-8")
                rep: str | None = None
                if len(g_bytes) < 6:
                    rep = _darts_first_prefix_py(arr, pool, g_bytes)
                if rep is not None:
                    out_chars.append(rep)
                else:
                    for c in g:
                        r = _darts_first_prefix_py(arr, pool, c.encode("utf-8"))
                        out_chars.append(r if r is not None else c)
                i = j
            return "".join(out_chars)
    return text


def export_atok(
    tokenizer_or_path: Any,
    out_path: str | Path | None = None,
) -> tuple[bytes, AtokMetadata]:
    """Export a Hugging Face tokenizer into a canonical ``.atok`` v1 binary table.

    Parameters
    ----------
    tokenizer_or_path:
        Path to a ``tokenizer.json`` file, a model directory containing
        ``tokenizer.json``, a ``tokenizers.Tokenizer`` instance, or a Hugging Face
        fast tokenizer object. GGUF files without ``tokenizer.json`` are refused
        loudly.
    out_path:
        Optional file path where the ``.atok`` bytes are written atomically.

    Returns
    -------
    tuple[bytes, AtokMetadata]
        The exact binary ``.atok`` payload and its structured metadata.
    """
    tok_data, cfg_data, source_label = _load_tokenizer_json_and_config(tokenizer_or_path)
    if not isinstance(tok_data, dict):
        _refuse_unsupported(
            "tokenizer.json root must be a JSON object.",
            node_type="root:not_object",
        )

    model = tok_data.get("model")
    if not isinstance(model, dict):
        _refuse_unsupported(
            "tokenizer.json is missing 'model' object.",
            node_type="model:missing",
        )

    model_type = str(model.get("type") or "")
    if model_type not in ("BPE", "Unigram"):
        _refuse_unsupported(
            f"Unsupported tokenizer model type {model_type!r}; supported: 'BPE', 'Unigram'.",
            node_type=f"model:{model_type or 'unknown'}",
        )

    if model_type == "BPE":
        if model.get("dropout") is not None:
            _refuse_unsupported(
                f"BPE dropout ({model.get('dropout')!r}) is non-deterministic and unsupported in .atok.",
                node_type="model:BPE:dropout",
            )
        if model.get("continuing_subword_prefix"):
            _refuse_unsupported(
                "BPE continuing_subword_prefix is unsupported in .atok v1.",
                node_type="model:BPE:continuing_subword_prefix",
            )
        if model.get("end_of_word_suffix"):
            _refuse_unsupported(
                "BPE end_of_word_suffix is unsupported in .atok v1.",
                node_type="model:BPE:end_of_word_suffix",
            )

    aux_pool = _BytePool()
    norm_ops: list[tuple[int, int, int, int, int, int]] = []
    pretok_ops: list[tuple[int, int, int, int, int, int]] = []
    state = {"has_nfc": False, "requires_pcre2": False, "has_byte_level": False}

    _extract_normalizers(tok_data.get("normalizer"), aux_pool, norm_ops, state)
    _extract_pretokenizers(tok_data.get("pre_tokenizer"), aux_pool, pretok_ops, state)

    prefix_ids: list[int] = []
    suffix_ids: list[int] = []
    _extract_post_processor(tok_data.get("post_processor"), prefix_ids, suffix_ids)

    # Collect added_tokens strictly from tokenizer.json (authoritative for HF tokenizers).
    # Do NOT inject tokenizer_config.json added_tokens_decoder entries absent from tokenizer.json.
    _ = cfg_data
    added_raw = tok_data.get("added_tokens") or []
    added_by_id: dict[int, dict[str, Any]] = {}
    added_list: list[dict[str, Any]] = []
    for item in added_raw:
        if not isinstance(item, dict) or "id" not in item or "content" not in item:
            continue
        tid = int(item["id"])
        rec = {
            "id": tid,
            "content": str(item["content"]),
            "special": bool(item.get("special", False)),
            "lstrip": bool(item.get("lstrip", False)),
            "rstrip": bool(item.get("rstrip", False)),
            "single_word": bool(item.get("single_word", False)),
            "normalized": bool(item.get("normalized", False)),
        }
        added_by_id[tid] = rec
        added_list.append(rec)

    # Extract vocab + optional scores + optional merges
    vocab_strings: dict[int, str] = {}
    model_vocab_ids: set[int] = set()
    model_vocab_size = 0
    vocab_scores: list[float] = []
    merges_packed: list[tuple[int, int, int, int]] = []
    unk_id = -1
    byte_fallback = bool(model.get("byte_fallback", False))
    fuse_unk = bool(model.get("fuse_unk", False))
    ignore_merges = bool(model.get("ignore_merges", False))
    has_scores = False

    if model_type == "BPE":
        raw_vocab = model.get("vocab")
        if not isinstance(raw_vocab, dict) or not raw_vocab:
            _refuse_unsupported(
                "BPE model is missing non-empty vocab dict.",
                node_type="model:BPE:empty_vocab",
            )
        str_to_id: dict[str, int] = {}
        max_model_id = -1
        for tok_str, tid_val in raw_vocab.items():
            tid = int(tid_val)
            if tid < 0:
                _refuse_unsupported(
                    f"Negative vocab token ID {tid} for {tok_str!r}.",
                    node_type="model:BPE:negative_id",
                )
            vocab_strings[tid] = str(tok_str)
            model_vocab_ids.add(tid)
            str_to_id[str(tok_str)] = tid
            if tid > max_model_id:
                max_model_id = tid
        model_vocab_size = max_model_id + 1
        max_id = max_model_id
        for rec in added_list:
            tid = rec["id"]
            if tid not in vocab_strings:
                vocab_strings[tid] = rec["content"]
            if tid > max_id:
                max_id = tid

        unk_tok = model.get("unk_token")
        if isinstance(unk_tok, str) and unk_tok in str_to_id:
            unk_id = str_to_id[unk_tok]
        elif isinstance(unk_tok, str):
            for rec in added_list:
                if rec["content"] == unk_tok:
                    unk_id = rec["id"]
                    break

        vocab_size = max_id + 1
        raw_merges = model.get("merges") or []
        for rank, entry in enumerate(raw_merges):
            if isinstance(entry, str):
                found_pair: tuple[str, str] | None = None
                if entry.count(" ") == 1:
                    p0, p1 = entry.split(" ", 1)
                    found_pair = (p0, p1)
                else:
                    matches: list[tuple[str, str]] = []
                    sp_idx = entry.find(" ")
                    while sp_idx != -1:
                        cand_l = entry[:sp_idx]
                        cand_r = entry[sp_idx + 1 :]
                        if (
                            cand_l in str_to_id
                            and cand_r in str_to_id
                            and (cand_l + cand_r) in str_to_id
                        ):
                            matches.append((cand_l, cand_r))
                        sp_idx = entry.find(" ", sp_idx + 1)
                    if matches:
                        non_empty = [m for m in matches if m[0] and m[1]]
                        found_pair = non_empty[0] if non_empty else matches[0]
                if found_pair is None:
                    _refuse_unsupported(
                        f"Malformed BPE merge string at rank {rank}: {entry!r}",
                        node_type="model:BPE:malformed_merge",
                    )
                left_s, right_s = found_pair
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                left_s, right_s = str(entry[0]), str(entry[1])
            else:
                _refuse_unsupported(
                    f"Unsupported BPE merge entry at rank {rank}: {entry!r}",
                    node_type="model:BPE:malformed_merge",
                )
            left_id = str_to_id.get(left_s)
            right_id = str_to_id.get(right_s)
            merged_id = str_to_id.get(left_s + right_s)
            if left_id is None or right_id is None or merged_id is None:
                _refuse_unsupported(
                    f"BPE merge at rank {rank} ({left_s!r}, {right_s!r}) references token missing from vocab.",
                    node_type="model:BPE:orphan_merge",
                    extra_facts={"rank": rank},
                )
            merges_packed.append((left_id, right_id, merged_id, rank))

        model_kind = MODEL_BPE_BYTE_LEVEL if state["has_byte_level"] else MODEL_BPE_METASPACE
    else:
        # Unigram
        raw_vocab = model.get("vocab")
        if not isinstance(raw_vocab, list) or not raw_vocab:
            _refuse_unsupported(
                "Unigram model is missing non-empty vocab list.",
                node_type="model:Unigram:empty_vocab",
            )
        has_scores = True
        model_vocab_size = len(raw_vocab)
        max_id = model_vocab_size - 1
        for rec in added_list:
            if rec["id"] > max_id:
                max_id = rec["id"]
        vocab_size = max_id + 1
        vocab_scores = [0.0] * vocab_size
        for idx, pair in enumerate(raw_vocab):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                _refuse_unsupported(
                    f"Malformed Unigram vocab entry at index {idx}: {pair!r}",
                    node_type="model:Unigram:malformed_vocab",
                )
            vocab_strings[idx] = str(pair[0])
            vocab_scores[idx] = float(pair[1])
            model_vocab_ids.add(idx)
        for rec in added_list:
            tid = rec["id"]
            if tid not in vocab_strings:
                vocab_strings[tid] = rec["content"]
        raw_unk = model.get("unk_id")
        if raw_unk is None:
            _refuse_unsupported(
                "Unigram model is missing required 'unk_id' (null/None unk_id is unsupported).",
                node_type="model:Unigram:missing_unk_id",
            )
        unk_id = int(raw_unk)
        if unk_id < 0 or unk_id >= model_vocab_size:
            _refuse_unsupported(
                f"Unigram model unk_id={unk_id} is out of range [0, {model_vocab_size}).",
                node_type="model:Unigram:invalid_unk_id",
            )
        # HF tokenizers Unigram fuses consecutive unks when byte_fallback is False.
        if "fuse_unk" not in model or model.get("fuse_unk") is None:
            fuse_unk = not byte_fallback
        model_kind = MODEL_UNIGRAM

    # Pack vocab entries + vocab string pool
    vocab_pool = _BytePool()
    vocab_table = bytearray()
    for tid in range(vocab_size):
        tok_s = vocab_strings.get(tid)
        if tok_s is None:
            vocab_table.extend(struct.pack("<3I", 0, 0, TOK_TYPE_UNUSED))
            continue
        off, ln = vocab_pool.add_str(tok_s)
        if tid not in model_vocab_ids:
            ttype = TOK_TYPE_ADDED_ONLY
        elif tid == unk_id:
            ttype = TOK_TYPE_UNKNOWN
        elif tid in added_by_id:
            ttype = TOK_TYPE_CONTROL if added_by_id[tid]["special"] else TOK_TYPE_USER_DEFINED
        elif _BYTE_TOKEN_RE.match(tok_s):
            ttype = TOK_TYPE_BYTE
        else:
            ttype = TOK_TYPE_NORMAL
        vocab_table.extend(struct.pack("<3I", off, ln, ttype))

    vocab_pool_bytes = vocab_pool.to_bytes()

    # Pack scores as float64 (double) for bit-exact HF Unigram parity
    scores_bytes = bytearray()
    if has_scores:
        for sc in vocab_scores:
            scores_bytes.extend(struct.pack("<d", sc))

    # Pack merges
    merges_bytes = bytearray()
    for left_id, right_id, merged_id, rank in merges_packed:
        merges_bytes.extend(struct.pack("<3iI", left_id, right_id, merged_id, rank))

    # Pack added tokens (strings placed in aux_pool; normalize content when normalized=True)
    normalizer_node = tok_data.get("normalizer")
    added_bytes = bytearray()
    for rec in added_list:
        match_content = (
            _apply_normalizer_py(rec["content"], normalizer_node)
            if rec["normalized"]
            else rec["content"]
        )
        s_off, s_len = aux_pool.add_str(match_content)
        a_flags = (
            (1 if rec["special"] else 0)
            | (2 if rec["lstrip"] else 0)
            | (4 if rec["rstrip"] else 0)
            | (8 if rec["single_word"] else 0)
            | (16 if rec["normalized"] else 0)
        )
        added_bytes.extend(struct.pack("<i4I", rec["id"], s_off, s_len, a_flags, 0))

    # Pack normalizer ops (24 bytes each)
    norm_bytes = bytearray()
    for op_kind, a0_off, a0_len, a1_off, a1_len, op_flags in norm_ops:
        norm_bytes.extend(struct.pack("<6I", op_kind, a0_off, a0_len, a1_off, a1_len, op_flags))

    # Pack pretokenizer ops (24 bytes each)
    pretok_bytes = bytearray()
    for op_kind, a0_off, a0_len, a1_off, a1_len, op_flags in pretok_ops:
        pretok_bytes.extend(struct.pack("<6I", op_kind, a0_off, a0_len, a1_off, a1_len, op_flags))

    # Pack post-processor prefix/suffix IDs
    post_bytes = bytearray()
    for tid in prefix_ids:
        post_bytes.extend(struct.pack("<i", tid))
    for tid in suffix_ids:
        post_bytes.extend(struct.pack("<i", tid))

    aux_pool_bytes = aux_pool.to_bytes()

    # Optional NFC tables
    nfc_bytes = b""
    nfc_ccc_count = 0
    nfc_decomp_count = 0
    nfc_comp_count = 0
    if state["has_nfc"]:
        nfc_bytes, nfc_ccc_count, nfc_decomp_count, nfc_comp_count = _build_nfc_tables()

    flags = (
        (FLAG_BYTE_FALLBACK if byte_fallback else 0)
        | (FLAG_FUSE_UNK if fuse_unk else 0)
        | (FLAG_IGNORE_MERGES if ignore_merges else 0)
        | (FLAG_HAS_NFC_TABLE if state["has_nfc"] else 0)
        | (FLAG_HAS_SCORES if has_scores else 0)
        | (FLAG_REQUIRES_PCRE2 if state["requires_pcre2"] else 0)
        | (FLAG_F64_SCORES if has_scores else 0)
    )

    body = (
        bytes(vocab_table)
        + vocab_pool_bytes
        + bytes(scores_bytes)
        + bytes(merges_bytes)
        + bytes(added_bytes)
        + bytes(norm_bytes)
        + bytes(pretok_bytes)
        + bytes(post_bytes)
        + aux_pool_bytes
        + nfc_bytes
    )

    total_size = ATOK_HEADER_SIZE + len(body)
    reserved_tail = b"\x00" * 16
    payload_digest = hashlib.sha256(reserved_tail + body).digest()

    header = _HEADER_STRUCT.pack(
        ATOK_MAGIC,
        ATOK_VERSION,
        model_kind,
        vocab_size,
        len(merges_packed),
        len(added_list),
        len(norm_ops),
        len(pretok_ops),
        unk_id,
        flags,
        len(prefix_ids),
        len(suffix_ids),
        len(vocab_pool_bytes),
        len(aux_pool_bytes),
        nfc_ccc_count,
        nfc_decomp_count,
        nfc_comp_count,
        model_vocab_size,
        total_size,
        payload_digest,
        reserved_tail,
    )
    blob = header + body
    table_sha = hashlib.sha256(blob).hexdigest()

    if out_path is not None:
        dest = Path(out_path).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(blob)
        tmp.replace(dest)

    meta = AtokMetadata(
        version=ATOK_VERSION,
        model_kind=model_kind,
        model_kind_name=MODEL_KIND_NAMES[model_kind],
        vocab_size=vocab_size,
        num_merges=len(merges_packed),
        num_added_tokens=len(added_list),
        num_normalizers=len(norm_ops),
        num_pretokenizers=len(pretok_ops),
        unk_id=unk_id,
        byte_fallback=byte_fallback,
        fuse_unk=fuse_unk,
        ignore_merges=ignore_merges,
        requires_pcre2=state["requires_pcre2"],
        has_nfc_table=state["has_nfc"],
        has_scores=has_scores,
        post_prefix_ids=tuple(prefix_ids),
        post_suffix_ids=tuple(suffix_ids),
        payload_sha256=payload_digest.hex(),
        table_sha256=table_sha,
        total_bytes=total_size,
        source_path=source_label,
        model_vocab_size=model_vocab_size,
    )
    return blob, meta


def parse_atok_header(data: bytes, *, verify_sha256: bool = True) -> AtokMetadata:
    """Validate and parse an ``.atok`` v1 binary blob's header and checksum."""
    if len(data) < ATOK_HEADER_SIZE:
        raise ValueError(f"Truncated .atok buffer ({len(data)} < {ATOK_HEADER_SIZE} bytes).")

    fields = _HEADER_STRUCT.unpack_from(data, 0)
    (
        magic,
        version,
        model_kind,
        vocab_size,
        num_merges,
        num_added_tokens,
        num_normalizers,
        num_pretokenizers,
        unk_id,
        flags,
        num_post_prefix,
        num_post_suffix,
        vocab_pool_bytes,
        aux_pool_bytes,
        _nfc_ccc,
        _nfc_decomp,
        _nfc_comp,
        raw_model_vocab_size,
        total_size,
        payload_digest,
        _reserved_tail,
    ) = fields

    if magic != ATOK_MAGIC:
        raise ValueError(f"Invalid .atok magic {magic!r}; expected {ATOK_MAGIC!r}.")
    if version != ATOK_VERSION:
        raise ValueError(f"Unsupported .atok version {version}; expected {ATOK_VERSION}.")
    if model_kind not in MODEL_KIND_NAMES:
        raise ValueError(f"Unknown .atok model_kind {model_kind}.")
    if total_size != len(data):
        raise ValueError(f".atok total_size mismatch: header={total_size}, actual={len(data)}.")
    model_vocab_size = raw_model_vocab_size if raw_model_vocab_size > 0 else vocab_size
    if model_vocab_size > vocab_size:
        raise ValueError(
            f"Corrupt .atok header: model_vocab_size ({model_vocab_size}) > vocab_size ({vocab_size})."
        )
    if verify_sha256:
        actual_digest = hashlib.sha256(data[112:]).digest()
        if actual_digest != payload_digest:
            raise ValueError(".atok payload SHA-256 checksum mismatch.")

    # Locate post-processor prefix/suffix IDs in the body
    has_scores = bool(flags & FLAG_HAS_SCORES)
    f64_scores = bool(flags & FLAG_F64_SCORES)
    off = ATOK_HEADER_SIZE
    off += vocab_size * 12
    off += vocab_pool_bytes
    if has_scores:
        off += vocab_size * (8 if f64_scores else 4)
    off += num_merges * 16
    off += num_added_tokens * 20
    off += num_normalizers * 24
    off += num_pretokenizers * 24
    post_end = off + (num_post_prefix + num_post_suffix) * 4
    if post_end > len(data):
        raise ValueError("Corrupt .atok section offsets exceed buffer length.")

    prefix_ids = tuple(
        struct.unpack_from(f"<{num_post_prefix}i", data, off) if num_post_prefix else ()
    )
    suffix_ids = tuple(
        struct.unpack_from(f"<{num_post_suffix}i", data, off + num_post_prefix * 4)
        if num_post_suffix
        else ()
    )

    return AtokMetadata(
        version=version,
        model_kind=model_kind,
        model_kind_name=MODEL_KIND_NAMES[model_kind],
        vocab_size=vocab_size,
        num_merges=num_merges,
        num_added_tokens=num_added_tokens,
        num_normalizers=num_normalizers,
        num_pretokenizers=num_pretokenizers,
        unk_id=unk_id,
        byte_fallback=bool(flags & FLAG_BYTE_FALLBACK),
        fuse_unk=bool(flags & FLAG_FUSE_UNK),
        ignore_merges=bool(flags & FLAG_IGNORE_MERGES),
        requires_pcre2=bool(flags & FLAG_REQUIRES_PCRE2),
        has_nfc_table=bool(flags & FLAG_HAS_NFC_TABLE),
        has_scores=has_scores,
        post_prefix_ids=prefix_ids,
        post_suffix_ids=suffix_ids,
        payload_sha256=payload_digest.hex(),
        table_sha256=hashlib.sha256(data).hexdigest(),
        total_bytes=total_size,
        model_vocab_size=model_vocab_size,
    )
