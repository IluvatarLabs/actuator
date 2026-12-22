"""Multi-format vocabulary trimming for quantized GGUF models.

Copies quantized embedding and untied output rows for kept tokens byte-for-byte with
zero requantization, supports all llama.cpp GGUF tokenizer kinds (Rule-P BPE for
``gpt2``/``bpe``/``gemma4``; Rule-L score-ordered SPM for ``llama``; Rule-U atom
closure for ``t5``), renumbers every ``tokenizer.ggml.*_token_id`` scalar, refuses
hashed n-gram PLE architectures, and verifies post-trim parity via ``llama-tokenize``.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import shutil
import string
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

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
from actuator.io.atomic import atomic_write_json
from actuator.text.thinking import THINK_CLOSE_MARKERS, THINK_OPEN_MARKERS

__all__ = [
    "GGUFTokenizer",
    "PROTECTED_MARKERS",
    "VocabTrimResult",
    "count_tokens_from_texts",
    "count_tokens_llama_tokenize",
    "is_unsupported_bpe_llama_tokenize_failure",
    "read_gguf_tokenizer",
    "resolve_trim_keep_ids",
    "rule_keep_set",
    "rule_l_keep_set",
    "rule_p_keep_set",
    "rule_u_keep_set",
    "tokenizer_family",
    "trim_gguf_vocab",
    "verify_trimmed_gguf_parity",
    "write_vocab_trim_meta",
]

PROTECTED_MARKERS: frozenset[str] = (
    frozenset(
        {
            "<tool_call>",
            "</tool_call>",
            "<|tool_call|>",
            "<|/tool_call|>",
            "<tool_response>",
            "</tool_response>",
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
    | frozenset(THINK_OPEN_MARKERS)
    | frozenset(THINK_CLOSE_MARKERS)
)
_VOCAB_TENSOR_NAMES: frozenset[str] = frozenset(
    {
        "token_embd.weight",
        "per_layer_token_embd.weight",
        "output.weight",
        "output.bias",
    }
)
_LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT: dict[str, bool] = {}
_UNSUPPORTED_BPE_DIAG_MARKERS: tuple[str, ...] = (
    "unknown tokenizer",
    "unknown vocab",
    "unsupported tokenizer",
    "unsupported vocab",
    "failed to load vocab",
    "invalid vocab",
)


@dataclass(frozen=True)
class GGUFTokenizer:
    model: str
    tokens: tuple[str, ...]
    token_types: tuple[int, ...]
    scores: tuple[float, ...] | None
    merges: tuple[str, ...]
    special_token_ids: Mapping[str, int]


@dataclass(frozen=True)
class VocabTrimResult:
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
    parity_gate: str = "NOT RUN"
    tokenizer_family: str = "bpe"


def _byte_level_unicode_map() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    offset = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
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
    token_types = (
        tuple(1 for _ in tokens) if types_raw is None else tuple(int(t) for t in types_raw)
    )
    if len(token_types) != len(tokens):
        raise ActuatorRefusal(
            (
                f"{header.path} has mismatched tokenizer.ggml.token_type length ("
                f"{len(token_types)} != {len(tokens)})."
            ),
            code="incompatible_block",
            facts={
                "path": str(header.path),
                "tokens_count": len(tokens),
                "token_types_count": len(token_types),
            },
        )
    scores_raw = kv_get(header, "tokenizer.ggml.scores")
    scores = None if scores_raw is None else tuple(float(s) for s in scores_raw)
    merges = tuple(str(m) for m in (kv_get(header, "tokenizer.ggml.merges") or ()))
    model = str(kv_get(header, "tokenizer.ggml.model", "") or "")
    special_ids = {
        e.key: int(val)
        for e in header.kv_entries
        if e.key.startswith("tokenizer.ggml.")
        and e.key.endswith("_token_id")
        and isinstance(val := e.decode(), int)
        and not isinstance(val, bool)
    }
    return GGUFTokenizer(
        model=model,
        tokens=tokens,
        token_types=token_types,
        scores=scores,
        merges=merges,
        special_token_ids=special_ids,
    )


def _bpe_merge_pieces(pieces: list[str], merge_ranks: Mapping[tuple[str, str], int]) -> list[str]:
    if len(pieces) < 2 or not merge_ranks:
        return pieces
    work = list(pieces)
    while len(work) >= 2:
        best_rank = None
        best_pair = None
        for idx in range(len(work) - 1):
            pair = (work[idx], work[idx + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        left, right = best_pair
        combined = left + right
        merged = []
        i = 0
        while i < len(work):
            if i + 1 < len(work) and work[i] == left and work[i + 1] == right:
                merged.append(combined)
                i += 2
            else:
                merged.append(work[i])
                i += 1
        work = merged
    return work


def _validate_finite_scores(tok: GGUFTokenizer, path: str | Path | None, *, required: bool) -> None:
    where = str(path) if path is not None else "<tokenizer>"
    if tok.scores is None:
        if required:
            raise ActuatorRefusal(
                (
                    f"Tokenizer model {tok.model!r} in {where} requires finite "
                    "tokenizer.ggml.scores (missing)."
                ),
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "tokens_count": len(tok.tokens),
                    "scores_present": False,
                },
            )
        return
    if len(tok.scores) != len(tok.tokens):
        raise ActuatorRefusal(
            (
                f"Tokenizer model {tok.model!r} in {where} has scores length {len(tok.scores)}"
                f", expected {len(tok.tokens)}."
            ),
            code="incompatible_block",
            facts={
                "path": where,
                "tokenizer_model": tok.model,
                "tokens_count": len(tok.tokens),
                "scores_count": len(tok.scores),
            },
        )
    for idx, score in enumerate(tok.scores):
        if not math.isfinite(score):
            raise ActuatorRefusal(
                (
                    f"Tokenizer model {tok.model!r} in {where} has non-finite score {score!r} "
                    f"at index {idx}."
                ),
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "bad_score_index": idx,
                    "bad_score_value": str(score),
                },
            )


def tokenizer_family(tok: GGUFTokenizer, path: str | Path | None = None) -> str:
    """Classify a :class:`GGUFTokenizer` into ``'bpe'``, ``'llama_spm'``, or ``'unigram'``."""
    where = str(path) if path is not None else "<tokenizer>"
    model_low = tok.model.strip().lower()
    if model_low in ("gpt2", "bpe", "gemma4"):
        if not tok.merges:
            raise ActuatorRefusal(
                (
                    f"BPE tokenizer model {tok.model!r} in {where} requires non-empty "
                    "tokenizer.ggml.merges."
                ),
                code="incompatible_block",
                facts={"path": where, "tokenizer_model": tok.model, "merges_count": 0},
            )
        _validate_finite_scores(tok, path, required=False)
        return "bpe"
    if model_low in ("llama", "t5"):
        if tok.merges:
            raise ActuatorRefusal(
                (
                    f"Tokenizer {tok.model!r} in {where} unexpectedly contains "
                    f"{len(tok.merges)} merges."
                ),
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "merges_count": len(tok.merges),
                },
            )
        _validate_finite_scores(tok, path, required=True)
        return "llama_spm" if model_low == "llama" else "unigram"
    raise ActuatorRefusal(
        (
            f"Unsupported GGUF tokenizer.ggml.model {tok.model!r} in {where}; supported: "
            "'gpt2', 'bpe', 'gemma4', 'llama', 't5'."
        ),
        code="incompatible_block",
        facts={
            "path": where,
            "tokenizer_model": tok.model,
            "merges_count": len(tok.merges),
            "scores_present": tok.scores is not None,
        },
    )


def _require_bpe_tokenizer(tok: GGUFTokenizer, path: str | Path) -> None:
    if not tok.merges or tok.model.strip().lower() not in ("gpt2", "bpe"):
        raise ActuatorRefusal(
            (
                "Rule-P BPE trimming requires model in ('gpt2', 'bpe') with non-empty "
                f"merges; {path} has model={tok.model!r}, merges={len(tok.merges)}."
            ),
            code="incompatible_block",
            facts={
                "path": str(path),
                "tokenizer_model": tok.model,
                "merges_count": len(tok.merges),
            },
        )
    _validate_finite_scores(tok, path, required=False)


def _locate_llama_tokenize(tools_dir: str | Path | None = None) -> Path | None:
    exe = ".exe" if os.name == "nt" else ""
    if tools_dir is not None:
        base = Path(tools_dir)
        for cand in (base / "bin" / f"llama-tokenize{exe}", base / f"llama-tokenize{exe}"):
            if cand.is_file():
                return Path(os.path.abspath(str(cand)))
    found_tools: Path | None = None
    try:
        from actuator.actuators._gguf_tools import locate_tools

        found_tools = locate_tools(need_perplexity=True)
    except (OSError, ActuatorRefusal, ImportError):
        found_tools = None
    if found_tools is not None:
        cand = Path(os.path.abspath(str(found_tools / "bin" / f"llama-tokenize{exe}")))
        if (cand).is_file():
            return cand
    which = shutil.which(f"llama-tokenize{exe}") or shutil.which("llama-tokenize")
    if which and Path(which).is_file():
        return Path(os.path.abspath(which))
    return None


def is_unsupported_bpe_llama_tokenize_failure(tok: GGUFTokenizer, exc: ActuatorRefusal) -> bool:
    if tok.model.strip().lower() != "bpe" or exc.code != "vocab_trim_parity_failed":
        return False
    facts = exc.facts if isinstance(exc.facts, Mapping) else {}
    rc = facts.get("returncode")
    if not (isinstance(rc, int) and rc != 0):
        return False
    diag = f"{facts.get('stderr', '')}\n{facts.get('stdout', '')}".lower()
    return any(m in diag for m in _UNSUPPORTED_BPE_DIAG_MARKERS)


def _supports_no_escape_flag(tokenize_bin: Path) -> bool:
    key = str(tokenize_bin)
    if key in _LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT:
        return _LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT[key]
    try:
        probe = subprocess.run(
            [key, "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15.0,
            check=False,
            cwd=str(tokenize_bin.parent),
        )
        supported = "--no-escape" in ((probe.stdout or "") + "\n" + (probe.stderr or ""))
    except (OSError, subprocess.TimeoutExpired):
        supported = False
    _LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT[key] = supported
    return supported


def _tokenize_file_llama_tokenize(
    tokenize_bin: Path, gguf_path: str | Path, prompt_file: Path
) -> list[int]:
    model_abs = os.path.abspath(str(gguf_path))
    prompt_abs = os.path.abspath(str(prompt_file))
    use_no_esc = _supports_no_escape_flag(tokenize_bin)

    def _exec(no_esc: bool) -> subprocess.CompletedProcess[str]:
        cmd = [
            str(tokenize_bin),
            "-m",
            model_abs,
            "-f",
            prompt_abs,
            "--ids",
            "--no-bos",
            *(["--no-escape"] if no_esc else []),
        ]
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=120.0,
                check=False,
                cwd=str(tokenize_bin.parent),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ActuatorRefusal(
                f"Failed to execute llama-tokenize on {model_abs}: {exc}",
                code="vocab_trim_parity_failed",
                facts={"gguf_path": model_abs, "binary": str(tokenize_bin), "error": str(exc)},
            ) from exc

    done = _exec(use_no_esc)
    if (done.returncode != 0) and (use_no_esc):
        err = (done.stderr or "").lower()
        if ("--no-escape" in err) and ("invalid" in err or "unknown" in err):
            _LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT[str(tokenize_bin)] = False
            done = _exec(False)
    if done.returncode != 0:
        raise ActuatorRefusal(
            f"llama-tokenize exited {done.returncode} on {model_abs}.",
            code="vocab_trim_parity_failed",
            facts={
                "gguf_path": model_abs,
                "binary": str(tokenize_bin),
                "returncode": done.returncode,
                "stderr": (done.stderr or "")[-600:],
                "stdout": (done.stdout or "")[-600:],
            },
        )
    raw = (done.stdout or "").strip()
    start = raw.rfind("[")
    end = raw.rfind("]")
    if start == -1 or end <= start:
        raise ActuatorRefusal(
            f"llama-tokenize produced unparseable token ID output on {model_abs}.",
            code="vocab_trim_parity_failed",
            facts={
                "gguf_path": model_abs,
                "binary": str(tokenize_bin),
                "stdout": raw[-400:],
                "stderr": (done.stderr or "")[-400:],
            },
        )
    try:
        parsed = json.loads(raw[start : end + 1])
    except ValueError as exc:
        raise ActuatorRefusal(
            f"llama-tokenize output was not valid JSON int list on {model_abs}: {exc}",
            code="vocab_trim_parity_failed",
            facts={"gguf_path": model_abs, "binary": str(tokenize_bin)},
        ) from exc
    if not isinstance(parsed, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in parsed
    ):
        raise ActuatorRefusal(
            f"llama-tokenize returned non-integer token IDs on {model_abs}.",
            code="vocab_trim_parity_failed",
            facts={"gguf_path": model_abs, "binary": str(tokenize_bin)},
        )
    return parsed


def count_tokens_llama_tokenize(
    gguf_path: str | Path, texts: Iterable[str], *, tools_dir: str | Path | None = None
) -> dict[int, int]:
    """Count exact token frequencies over ``texts`` using ``llama-tokenize --ids --no-bos``."""
    tokenizer_family(read_gguf_tokenizer(gguf_path), gguf_path)
    tokenize_bin = _locate_llama_tokenize(tools_dir)
    if tokenize_bin is None:
        raise ActuatorRefusal(
            "llama-tokenize binary was not found; install llama.cpp tools or pass tools_dir.",
            code="incompatible_block",
            facts={"path": str(gguf_path), "tools_dir": str(tools_dir) if tools_dir else None},
        )
    non_empty = [str(t) for t in texts if t]
    if not non_empty:
        return {}
    counts: dict[int, int] = {}
    with tempfile.TemporaryDirectory(prefix="actuator-tok-count-") as tmp_dir:
        pf = Path(tmp_dir) / "prompt.txt"
        for text in non_empty:
            pf.write_bytes(text.encode("utf-8"))
            for tid in _tokenize_file_llama_tokenize(tokenize_bin, gguf_path, pf):
                counts[tid] = counts.get(tid, 0) + 1
    return counts


def _collect_span_probes(non_empty: Sequence[str], *, split_lines: bool) -> list[str]:
    seen = set(non_empty)
    out = []
    for text in non_empty:
        for piece in text.splitlines() if split_lines else text.split():
            if piece and piece not in seen:
                seen.add(piece)
                out.append(piece)
                if len(out) >= 64:
                    return out
    return out


def verify_trimmed_gguf_parity(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    keep_ids: Sequence[int],
    texts: Iterable[str],
    *,
    tools_dir: str | Path | None = None,
) -> dict[str, int]:
    """Verify exact ID-mapped tokenization parity between ``src_gguf`` and ``dst_gguf``."""
    kept = [int(i) for i in keep_ids]
    if not kept or len(set(kept)) != len(kept):
        raise ActuatorRefusal(
            "verify_trimmed_gguf_parity requires a non-empty list of unique keep_ids.",
            code="vocab_trim_parity_failed",
            facts={"keep_ids_len": len(kept)},
        )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept)}
    tokenize_bin = _locate_llama_tokenize(tools_dir)
    if tokenize_bin is None:
        raise ActuatorRefusal(
            "Post-trim parity verification requires llama-tokenize, which was not found.",
            code="incompatible_block",
            facts={
                "src_gguf": str(src_gguf),
                "dst_gguf": str(dst_gguf),
                "tools_dir": str(tools_dir) if tools_dir else None,
            },
        )
    non_empty = [str(t) for t in texts if t]
    if not non_empty:
        raise ActuatorRefusal(
            "Post-trim parity verification requires at least one non-empty calibration text.",
            code="vocab_trim_parity_failed",
            facts={"src_gguf": str(src_gguf), "dst_gguf": str(dst_gguf), "texts_total": 0},
        )

    st = {"checked": 0, "tokens": 0, "skipped": 0}

    def _check(pf: Path, idx: int, text: str) -> None:
        pf.write_bytes(text.encode("utf-8"))
        orig = _tokenize_file_llama_tokenize(tokenize_bin, src_gguf, pf)
        trimmed = _tokenize_file_llama_tokenize(tokenize_bin, dst_gguf, pf)
        if all(tid in old_to_new for tid in orig):
            expected = [old_to_new[tid] for tid in orig]
            if trimmed != expected:
                raise ActuatorRefusal(
                    (
                        f"Post-trim tokenization parity failed on text #{idx}: expected "
                        f"{len(expected)} remapped tokens, got {len(trimmed)}."
                    ),
                    code="vocab_trim_parity_failed",
                    facts={
                        "src_gguf": str(src_gguf),
                        "dst_gguf": str(dst_gguf),
                        "text_index": idx,
                        "orig_len": len(orig),
                        "trimmed_len": len(trimmed),
                        "orig_ids_sample": orig[:16],
                        "expected_ids_sample": expected[:16],
                        "trimmed_ids_sample": trimmed[:16],
                    },
                )
            st["checked"] += 1
            st["tokens"] += len(orig)
        else:
            st["skipped"] += 1

    with tempfile.TemporaryDirectory(prefix="actuator-tok-parity-") as tmp_dir:
        pf = Path(tmp_dir) / "prompt.txt"
        for idx, text in enumerate(non_empty):
            _check(pf, idx, text)
        for split_lines in (True, False):
            if st["checked"] == 0:
                for idx, probe in enumerate(
                    _collect_span_probes(non_empty, split_lines=split_lines), start=len(non_empty)
                ):
                    _check(pf, idx, probe)
    if st["checked"] == 0:
        raise ActuatorRefusal(
            (
                "Post-trim parity verification could not verify any calibration text or span "
                "(all tokens dropped)."
            ),
            code="vocab_trim_parity_failed",
            facts={
                "src_gguf": str(src_gguf),
                "dst_gguf": str(dst_gguf),
                "texts_total": len(non_empty),
                "texts_checked": 0,
                "texts_skipped_dropped": st["skipped"],
            },
        )
    return {
        "texts_total": len(non_empty),
        "texts_checked": st["checked"],
        "tokens_checked": st["tokens"],
        "texts_skipped_dropped": st["skipped"],
    }


def count_tokens_from_texts(gguf_path: str | Path, texts: Iterable[str]) -> dict[int, int]:
    """Count token frequencies over ``texts`` using the BPE vocabulary stored in ``gguf_path``."""
    tok = read_gguf_tokenizer(gguf_path)
    _require_bpe_tokenizer(tok, gguf_path)
    token_to_id = {piece: idx for idx, piece in enumerate(tok.tokens)}
    merge_ranks = {
        (p[0], p[1]): r for r, m in enumerate(tok.merges) if len(p := m.split(" ", 1)) == 2
    }
    byte_map = _byte_level_unicode_map()
    use_byte_bpe = tok.model.lower() == "gpt2" or all(
        byte_map[b] in token_to_id for b in (0x20, 0x0A, ord("a"))
    )
    specials = sorted(
        (
            tok.tokens[i]
            for i, t in enumerate(tok.token_types)
            if t != 1 and len(tok.tokens[i]) >= 2
        ),
        key=len,
        reverse=True,
    )
    counts: dict[int, int] = {}

    def _encode_chunk(chunk: str) -> None:
        if not chunk:
            return
        enc = [byte_map[b] for b in chunk.encode("utf-8")] if use_byte_bpe else list(chunk)
        for piece in _bpe_merge_pieces(enc, merge_ranks):
            tid = token_to_id.get(piece)
            if tid is not None:
                counts[tid] = counts.get(tid, 0) + 1
            else:
                for b in piece.encode("utf-8"):
                    btid = token_to_id.get(f"<0x{b:02X}>")
                    if btid is not None:
                        counts[btid] = counts.get(btid, 0) + 1

    for text in texts:
        pos = 0
        n = len(text)
        while pos < n:
            sp = next((s for s in specials if text.startswith(s, pos)), None)
            if sp is not None:
                tid = token_to_id[sp]
                counts[tid] = counts.get(tid, 0) + 1
                pos += len(sp)
                continue
            next_pos = min((idx for s in specials if (idx := text.find(s, pos)) != -1), default=n)
            _encode_chunk(text[pos:next_pos])
            pos = next_pos
    return counts


def _build_merge_parents(
    tokens: Sequence[str], merges: Sequence[str]
) -> dict[int, tuple[int, ...]]:
    t2i = {piece: idx for idx, piece in enumerate(tokens)}
    parents: dict[int, set[int]] = {}
    for merge in merges:
        parts = merge.split(" ", 1)
        if len(parts) == 2:
            mid = t2i.get(parts[0] + parts[1])
            lid = t2i.get(parts[0])
            rid = t2i.get(parts[1])
            if mid is not None and lid is not None and rid is not None:
                parents.setdefault(mid, set()).update((lid, rid))
    return {mid: tuple(sorted(pids)) for mid, pids in parents.items()}


def _close_under_parents(
    seed_ids: Iterable[int], parents: Mapping[int, tuple[int, ...]]
) -> set[int]:
    closed = set(seed_ids)
    stack = list(closed)
    while stack:
        for pid in parents.get(stack.pop(), ()):
            if pid not in closed:
                closed.add(pid)
                stack.append(pid)
    return closed


def _collect_common_mandatory_ids(
    tok: GGUFTokenizer, token_to_id: Mapping[str, int], must_keep: Iterable[int | str]
) -> set[int]:
    vocab_size = len(tok.tokens)
    base = {i for i, tt in enumerate(tok.token_types) if tt != 1}
    base.update(tid for b in range(256) if (tid := token_to_id.get(f"<0x{b:02X}>")) is not None)
    base.update(tid for m in PROTECTED_MARKERS if (tid := token_to_id.get(m)) is not None)
    base.update(tid for tid in tok.special_token_ids.values() if 0 <= tid < vocab_size)
    for item in must_keep:
        if isinstance(item, int) and not isinstance(item, bool):
            if not (0 <= item < vocab_size):
                raise ActuatorRefusal(
                    f"must_keep token id {item} is outside vocabulary [0, {vocab_size}).",
                    code="incompatible_block",
                    facts={"token_id": item, "vocab_size": vocab_size},
                )
            base.add(item)
        else:
            tid = token_to_id.get(str(item))
            if tid is not None:
                base.add(tid)
    return base


def _binary_search_closure_keep_set(
    closed_base: set[int],
    candidates: Sequence[int],
    parents: Mapping[int, tuple[int, ...]],
    target_vocab_size: int,
) -> list[int]:
    lo = 0
    hi = len(candidates)
    best = set(closed_base)
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = _close_under_parents(closed_base.union(candidates[:mid]), parents)
        if len(trial) <= target_vocab_size:
            best = trial
            lo = mid + 1
        else:
            hi = mid - 1
    if len(best) < target_vocab_size:
        for tid in candidates[lo:]:
            if tid in best:
                continue
            needed = _close_under_parents((tid,), parents) - best
            if len(best) + len(needed) <= target_vocab_size:
                best.update(needed)
                if len(best) == target_vocab_size:
                    break
    return sorted(best)


def _rule_p_keep_set_for_bpe(
    tok: GGUFTokenizer,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    vocab_size = len(tok.tokens)
    t2i = {p: i for i, p in enumerate(tok.tokens)}
    parents = _build_merge_parents(tok.tokens, tok.merges)
    base = _collect_common_mandatory_ids(tok, t2i, must_keep)
    bmap = _byte_level_unicode_map()
    base.update(tid for b in range(256) if (tid := t2i.get(bmap[b])) is not None)
    sp = bmap[0x20]
    base.update(
        tid
        for ch in string.punctuation + " \t\n\r"
        for v in (ch, sp + ch)
        if (tid := t2i.get(v)) is not None
    )
    if tok.model.strip().lower() == "gemma4":
        ms = "\u2581"
        base.update(
            tid
            for v in (ms, *(ms + ch for ch in string.punctuation + " \t\n\r"))
            if (tid := t2i.get(v)) is not None
        )
    closed_base = _close_under_parents(base, parents)
    if len(closed_base) > target_vocab_size:
        raise ActuatorRefusal(
            (
                f"Mandatory merge-closed vocabulary requires {len(closed_base)} tokens, "
                f"exceeding target_vocab_size={target_vocab_size}."
            ),
            code="incompatible_block",
            facts={"mandatory_size": len(closed_base), "target_vocab_size": target_vocab_size},
        )
    if target_vocab_size >= vocab_size:
        return list(range(vocab_size))
    cands = sorted(
        (i for i in range(vocab_size) if i not in closed_base),
        key=lambda i: (-int(token_counts.get(i, 0)), i),
    )
    return _binary_search_closure_keep_set(closed_base, cands, parents, target_vocab_size)


def rule_p_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    tok = read_gguf_tokenizer(gguf_path)
    _require_bpe_tokenizer(tok, gguf_path)
    return _rule_p_keep_set_for_bpe(tok, token_counts, target_vocab_size, must_keep=must_keep)


def _spm_piece_parents(
    tid: int,
    piece: str,
    merge_vocab: Mapping[str, int],
    t2i: Mapping[str, int],
    scores: Sequence[float],
) -> tuple[int, ...] | None:
    texts = list(piece)
    n = len(piece)
    prev_i = [i - 1 for i in range(n)]
    next_i = [i + 1 if i + 1 < n else -1 for i in range(n)]
    alive = [True] * n
    ver = [0] * n
    heap = [
        (-scores[mid], i, i + 1, 0, 0, mid)
        for i in range(n - 1)
        if (mid := merge_vocab.get(texts[i] + texts[i + 1])) is not None
    ]
    heapq.heapify(heap)
    rem = n
    last_l = ""
    last_r = ""
    last_mid = -1
    while heap and rem > 1:
        _, li, ri, vl, vr, mid = heapq.heappop(heap)
        if not alive[li] or not alive[ri] or next_i[li] != ri or ver[li] != vl or ver[ri] != vr:
            continue
        last_l = texts[li]
        last_r = texts[ri]
        last_mid = mid
        texts[li], ver[li], alive[ri], nr = last_l + last_r, ver[li] + 1, False, next_i[ri]
        next_i[li] = nr
        if nr != -1:
            prev_i[nr] = li
        rem -= 1
        pl = prev_i[li]
        if pl != -1:
            pmid = merge_vocab.get(texts[pl] + texts[li])
            if pmid is not None:
                heapq.heappush(heap, (-scores[pmid], pl, li, ver[pl], ver[li], pmid))
        if nr != -1:
            nmid = merge_vocab.get(texts[li] + texts[nr])
            if nmid is not None:
                heapq.heappush(heap, (-scores[nmid], li, nr, ver[li], ver[nr], nmid))
    if rem == 1 and last_mid == tid:
        pids = tuple(x for x in (t2i.get(last_l), t2i.get(last_r)) if x is not None)
        return pids or None
    return None


def _build_spm_merge_parents(
    tokens: Sequence[str], token_types: Sequence[int], scores: Sequence[float]
) -> dict[int, tuple[int, ...]]:
    t2i = {p: i for i, p in enumerate(tokens)}
    mvocab = {p: i for i, p in enumerate(tokens) if token_types[i] == 1}
    parents: dict[int, tuple[int, ...]] = {}
    for tid, piece in enumerate(tokens):
        if (token_types[tid] == 1) and (len(piece) >= 2):
            pids = _spm_piece_parents(tid, piece, mvocab, t2i, scores)
            if pids:
                parents[tid] = pids
    return parents


def _rule_l_keep_set_for_spm(
    tok: GGUFTokenizer,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    assert tok.scores is not None
    vocab_size = len(tok.tokens)
    t2i = {p: i for i, p in enumerate(tok.tokens)}
    parents = _build_spm_merge_parents(tok.tokens, tok.token_types, tok.scores)
    base = _collect_common_mandatory_ids(tok, t2i, must_keep)
    ms = "\u2581"
    atoms = (
        ms,
        *(chr(c) for c in range(0x20, 0x7F)),
        "\t",
        "\n",
        "\r",
        *(ms + ch for ch in string.punctuation + " \t\n\r"),
    )
    base.update(tid for a in atoms if (tid := t2i.get(a)) is not None)
    base.update(
        int(tr)
        for tr, c in token_counts.items()
        if int(c) > 0 and 0 <= int(tr) < vocab_size and len(tok.tokens[int(tr)]) == 1
    )
    closed_base = _close_under_parents(base, parents)
    if len(closed_base) > target_vocab_size:
        raise ActuatorRefusal(
            (
                f"Mandatory SPM merge-closed vocabulary requires {len(closed_base)} tokens, "
                f"exceeding target_vocab_size={target_vocab_size}."
            ),
            code="incompatible_block",
            facts={"mandatory_size": len(closed_base), "target_vocab_size": target_vocab_size},
        )
    if target_vocab_size >= vocab_size:
        return list(range(vocab_size))
    cands = sorted(
        (i for i in range(vocab_size) if i not in closed_base),
        key=lambda i: (-int(token_counts.get(i, 0)), -float(tok.scores[i]), i),
    )
    return _binary_search_closure_keep_set(closed_base, cands, parents, target_vocab_size)


def rule_l_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    tok = read_gguf_tokenizer(gguf_path)
    fam = tokenizer_family(tok, gguf_path)
    if fam != "llama_spm":
        raise ActuatorRefusal(
            f"rule_l_keep_set requires 'llama' SPM tokenizer, got model={tok.model!r} ({fam!r}).",
            code="incompatible_block",
            facts={"path": str(gguf_path), "tokenizer_model": tok.model, "tokenizer_family": fam},
        )
    return _rule_l_keep_set_for_spm(tok, token_counts, target_vocab_size, must_keep=must_keep)


def _rule_u_keep_set_for_unigram(
    tok: GGUFTokenizer,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    assert tok.scores is not None
    vocab_size = len(tok.tokens)
    t2i = {p: i for i, p in enumerate(tok.tokens)}
    base = _collect_common_mandatory_ids(tok, t2i, must_keep)
    atoms = ("\u2581", *(chr(c) for c in range(0x20, 0x7F)), "\t", "\n", "\r")
    base.update(tid for a in atoms if (tid := t2i.get(a)) is not None)
    for tr, c in token_counts.items():
        if int(c) > 0:
            if 0 <= (tid := int(tr)) < vocab_size:
                piece = tok.tokens[tid]
                if len(piece) == 1:
                    base.add(tid)
                else:
                    base.update(ctid for ch in piece if (ctid := t2i.get(ch)) is not None)
    if len(base) > target_vocab_size:
        raise ActuatorRefusal(
            (
                f"Mandatory Unigram atom vocabulary requires {len(base)} tokens, exceeding "
                f"target_vocab_size={target_vocab_size}."
            ),
            code="incompatible_block",
            facts={"mandatory_size": len(base), "target_vocab_size": target_vocab_size},
        )
    if target_vocab_size >= vocab_size:
        return list(range(vocab_size))
    cands = sorted(
        (i for i in range(vocab_size) if i not in base),
        key=lambda i: (-int(token_counts.get(i, 0)), -float(tok.scores[i]), i),
    )
    return sorted(base | set(cands[: target_vocab_size - len(base)]))


def rule_u_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    tok = read_gguf_tokenizer(gguf_path)
    fam = tokenizer_family(tok, gguf_path)
    if fam != "unigram":
        raise ActuatorRefusal(
            f"rule_u_keep_set requires 't5' Unigram tokenizer, got model={tok.model!r} ({fam!r}).",
            code="incompatible_block",
            facts={"path": str(gguf_path), "tokenizer_model": tok.model, "tokenizer_family": fam},
        )
    return _rule_u_keep_set_for_unigram(tok, token_counts, target_vocab_size, must_keep=must_keep)


def rule_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Select up to ``target_vocab_size`` token IDs dispatching by GGUF tokenizer family."""
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    tok = read_gguf_tokenizer(gguf_path)
    fam = tokenizer_family(tok, gguf_path)
    if fam == "bpe":
        return _rule_p_keep_set_for_bpe(tok, token_counts, target_vocab_size, must_keep=must_keep)
    if fam == "llama_spm":
        return _rule_l_keep_set_for_spm(tok, token_counts, target_vocab_size, must_keep=must_keep)
    if fam == "unigram":
        return _rule_u_keep_set_for_unigram(
            tok, token_counts, target_vocab_size, must_keep=must_keep
        )
    raise ActuatorRefusal(
        f"Unsupported tokenizer family {fam!r} for {gguf_path}.",
        code="incompatible_block",
        facts={"path": str(gguf_path), "tokenizer_family": fam},
    )


def resolve_trim_keep_ids(
    gguf_path: str | Path,
    trim_spec: str | int,
    texts: Sequence[str],
    *,
    tools_dir: str | Path | None = None,
) -> list[int]:
    """Compute merge/atom-closed keep IDs for ``trim_spec`` (``'auto'`` or integer K)."""
    path = Path(gguf_path)
    tok = read_gguf_tokenizer(path)
    tokenizer_family(tok, path)
    orig_vocab = len(tok.tokens)
    model_low = tok.model.strip().lower()
    try:
        counts = count_tokens_llama_tokenize(path, texts, tools_dir=tools_dir)
    except ActuatorRefusal as exc:
        if (
            exc.code == "incompatible_block" and model_low in ("gpt2", "bpe")
        ) or is_unsupported_bpe_llama_tokenize_failure(tok, exc):
            counts = count_tokens_from_texts(path, texts)
        else:
            raise
    if trim_spec == "auto":
        target = min(orig_vocab, max(len(counts) * 2, min(orig_vocab, 32768)))
        try:
            return rule_keep_set(path, counts, target)
        except ActuatorRefusal as exc:
            mand = (exc.facts or {}).get("mandatory_size")
            if isinstance(mand, int) and mand > target:
                return rule_keep_set(path, counts, min(orig_vocab, mand))
            raise
    return rule_keep_set(path, counts, int(trim_spec))


def write_vocab_trim_meta(
    artifact_path: str | Path, spec: str | int, res: VocabTrimResult, keep_ids: Sequence[int]
) -> Path:
    """Write ``vocab_trim_meta.json`` alongside the trimmed GGUF so ``eval/quantized`` can read coverage."""
    orig_v = int(res.original_vocab_size)
    new_v = int(res.new_vocab_size)
    dropped = orig_v - new_v
    doc = {
        "spec": spec,
        "original_vocab_size": orig_v,
        "trimmed_vocab_size": new_v,
        "tokens_dropped": dropped,
        "tokens_dropped_fraction": round(dropped / max(orig_v, 1), 6),
        "merges_before": int(res.merges_before),
        "merges_after": int(res.merges_after),
        "tensors_trimmed": list(res.tensors_trimmed),
        "parity_gate": res.parity_gate,
        "tokenizer_family": res.tokenizer_family,
        "kept_token_ids": [int(i) for i in keep_ids],
    }
    return atomic_write_json(Path(artifact_path).parent / "vocab_trim_meta.json", doc)


def _make_row_subset_writer(
    src_path: Path, abs_offset: int, row_bytes: int, keep_ids: Sequence[int]
) -> TensorPayload:
    def _writer(out: BinaryIO) -> int:
        written = 0
        with src_path.open("rb") as fh:
            for tid in keep_ids:
                fh.seek(abs_offset + tid * row_bytes)
                rem = row_bytes
                while rem > 0:
                    chunk = fh.read(min(8 * 1024 * 1024, rem))
                    if not chunk:
                        raise EOFError(f"Short read copying vocab row {tid} from {src_path}.")
                    out.write(chunk)
                    written += len(chunk)
                    rem -= len(chunk)
        return written

    return _writer


def _preflight_trim_parity(
    header: Any,
    dst_gguf: str | Path,
    tok: GGUFTokenizer,
    family: str,
    calibration_texts: Iterable[str] | None,
    tools_dir: str | Path | None,
) -> tuple[list[str] | None, Path | None]:
    is_gpt2_bpe = tok.model.strip().lower() in ("gpt2", "bpe")
    if not is_gpt2_bpe and calibration_texts is None:
        raise ActuatorRefusal(
            (
                f"Trimming {tok.model!r} ({family}) GGUF vocabularies requires passing "
                "calibration_texts for mandatory llama-tokenize parity."
            ),
            code="incompatible_block",
            facts={
                "path": str(header.path),
                "tokenizer_model": tok.model,
                "tokenizer_family": family,
                "requires_calibration_texts": True,
            },
        )
    cal_texts = None if calibration_texts is None else [str(t) for t in calibration_texts]
    if cal_texts is None:
        return None, None
    tok_bin = _locate_llama_tokenize(tools_dir)
    if not is_gpt2_bpe and tok_bin is None:
        raise ActuatorRefusal(
            (
                f"Trimming {tok.model!r} ({family}) requires llama-tokenize for parity "
                "verification (not found)."
            ),
            code="incompatible_block",
            facts={
                "path": str(header.path),
                "tokenizer_model": tok.model,
                "tokenizer_family": family,
            },
        )
    if (not is_gpt2_bpe or tok_bin is not None) and not any(t for t in cal_texts):
        raise ActuatorRefusal(
            (
                f"Post-trim parity verification for {tok.model!r} ({family}) requires at "
                "least one non-empty calibration text."
            ),
            code="vocab_trim_parity_failed",
            facts={
                "path": str(header.path),
                "tokenizer_model": tok.model,
                "tokenizer_family": family,
                "texts_total": 0,
            },
        )
    if tok_bin is not None and Path(os.path.realpath(str(header.path))) == Path(
        os.path.realpath(str(dst_gguf))
    ):
        raise ActuatorRefusal(
            "dst_gguf must be distinct from src_gguf when running post-trim parity verification.",
            code="incompatible_block",
            facts={"src_gguf": str(header.path), "dst_gguf": str(dst_gguf)},
        )
    return cal_texts, tok_bin


def _build_trimmed_kvs_and_tensors(
    header: Any, tok: GGUFTokenizer, arch: str, kept: list[int]
) -> tuple[
    list[GGUFKVEntry],
    list[tuple[str, Sequence[int], int, TensorPayload]],
    list[str],
    dict[str, tuple[int, int]],
    list[str],
]:
    orig_vocab = len(tok.tokens)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept)}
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
            orig_e = header.kv_map[key]
            kv_updates[key] = GGUFKVEntry(
                key=key,
                value_type=orig_e.value_type,
                raw_value=encode_kv_value(orig_e.value_type, old_to_new[old_id]),
            )
            renumbered[key] = (old_id, old_to_new[old_id])
    new_tokens = [tok.tokens[i] for i in kept]
    kept_set = set(new_tokens)
    kv_updates["tokenizer.ggml.tokens"] = GGUFKVEntry(
        key="tokenizer.ggml.tokens",
        value_type=GGUF_VALUE_ARRAY,
        raw_value=encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_STRING, new_tokens)),
    )
    if "tokenizer.ggml.token_type" in header.kv_map:
        kv_updates["tokenizer.ggml.token_type"] = GGUFKVEntry(
            key="tokenizer.ggml.token_type",
            value_type=GGUF_VALUE_ARRAY,
            raw_value=encode_kv_value(
                GGUF_VALUE_ARRAY, (GGUF_VALUE_SIGNED_32, [tok.token_types[i] for i in kept])
            ),
        )
    if tok.scores is not None and "tokenizer.ggml.scores" in header.kv_map:
        kv_updates["tokenizer.ggml.scores"] = GGUFKVEntry(
            key="tokenizer.ggml.scores",
            value_type=GGUF_VALUE_ARRAY,
            raw_value=encode_kv_value(
                GGUF_VALUE_ARRAY, (GGUF_VALUE_FLOAT_32, [tok.scores[i] for i in kept])
            ),
        )
    new_merges: list[str] = []
    if "tokenizer.ggml.merges" in header.kv_map:
        new_merges = [
            m
            for m in tok.merges
            if len(p := m.split(" ", 1)) == 2
            and p[0] in kept_set
            and p[1] in kept_set
            and (p[0] + p[1]) in kept_set
        ]
        kv_updates["tokenizer.ggml.merges"] = GGUFKVEntry(
            key="tokenizer.ggml.merges",
            value_type=GGUF_VALUE_ARRAY,
            raw_value=encode_kv_value(GGUF_VALUE_ARRAY, (GGUF_VALUE_STRING, new_merges)),
        )
    if arch and f"{arch}.vocab_size" in header.kv_map:
        ve = header.kv_map[f"{arch}.vocab_size"]
        kv_updates[ve.key] = GGUFKVEntry(
            key=ve.key,
            value_type=ve.value_type,
            raw_value=encode_kv_value(ve.value_type, len(kept)),
        )

    out_tensors: list[tuple[str, Sequence[int], int, TensorPayload]] = []
    trimmed_names: list[str] = []
    for info in header.tensors:
        abs_off = header.tensor_abs_offset(info)
        if info.name in _VOCAB_TENSOR_NAMES:
            if not info.dims or info.dims[-1] < orig_vocab:
                raise ActuatorRefusal(
                    (
                        f"Vocabulary tensor {info.name!r} has outer dim "
                        f"{info.dims[-1] if info.dims else 0} < {orig_vocab}."
                    ),
                    code="incompatible_block",
                    facts={
                        "tensor": info.name,
                        "dims": list(info.dims),
                        "original_vocab_size": orig_vocab,
                    },
                )
            row_bytes = (
                tensor_row_bytes(1, info.ggml_type)
                if len(info.dims) == 1
                else tensor_row_bytes(info.dims[0], info.ggml_type)
                * (math.prod(info.dims[1:-1]) if len(info.dims) > 2 else 1)
            )
            out_tensors.append(
                (
                    info.name,
                    (*info.dims[:-1], len(kept)),
                    info.ggml_type,
                    _make_row_subset_writer(header.path, abs_off, row_bytes, kept),
                )
            )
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
            (
                f"No vocabulary tensors ({', '.join(sorted(_VOCAB_TENSOR_NAMES))}) found in "
                f"{header.path}."
            ),
            code="incompatible_block",
            facts={"path": str(header.path)},
        )
    return (
        splice_kv_entries(header.kv_entries, kv_updates),
        out_tensors,
        trimmed_names,
        renumbered,
        new_merges,
    )


def trim_gguf_vocab(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    keep_ids: Sequence[int],
    *,
    calibration_texts: Iterable[str] | None = None,
    tools_dir: str | Path | None = None,
) -> VocabTrimResult:
    """Trim a GGUF model vocabulary byte-for-byte without requantizing embeddings."""
    header = read_gguf_header(src_gguf)
    arch = str(kv_get(header, "general.architecture", "") or "")
    ple_keys = [
        e.key
        for e in header.kv_entries
        if e.key == f"{arch}.ple.ngram_size"
        or e.key.endswith((".ple.ngram_size", ".ple_ngram_size"))
    ]
    if ple_keys:
        raise ActuatorRefusal(
            f"Cannot trim vocabulary on hashed n-gram PLE architecture ({ple_keys[0]} present).",
            code="incompatible_block",
            facts={"architecture": arch, "ple_keys": ple_keys},
        )
    tok = read_gguf_tokenizer(header.path)
    family = tokenizer_family(tok, header.path)
    cal_texts, tok_bin = _preflight_trim_parity(
        header, dst_gguf, tok, family, calibration_texts, tools_dir
    )

    orig_vocab = len(tok.tokens)
    kept = [int(i) for i in keep_ids]
    if not kept or len(set(kept)) != len(kept) or any(i < 0 or i >= orig_vocab for i in kept):
        raise ActuatorRefusal(
            f"keep_ids must be non-empty, unique, and in [0, {orig_vocab}).",
            code="incompatible_block",
            facts={"original_vocab_size": orig_vocab},
        )
    new_kvs, out_tensors, trimmed_names, renumbered, new_merges = _build_trimmed_kvs_and_tensors(
        header, tok, arch, kept
    )

    final_dst = Path(dst_gguf).expanduser()
    final_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_dst.with_name(f".{final_dst.name}.{os.getpid()}.trim.tmp")
    parity_gate = "NOT RUN"
    try:
        write_gguf_atomic(
            tmp_path,
            version=header.version,
            kv_entries=new_kvs,
            tensors=out_tensors,
            alignment=header.alignment,
        )
        if cal_texts is not None and tok_bin is not None:
            try:
                verify_trimmed_gguf_parity(
                    header.path, tmp_path, kept, cal_texts, tools_dir=tools_dir
                )
                parity_gate = "PASSED"
            except ActuatorRefusal as exc:
                if not is_unsupported_bpe_llama_tokenize_failure(tok, exc):
                    raise
                parity_gate = "NOT RUN"
        tmp_path.replace(final_dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    dst_path = final_dst.resolve()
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
        parity_gate=parity_gate,
        tokenizer_family=family,
    )
