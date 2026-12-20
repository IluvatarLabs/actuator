"""Multi-format vocabulary trimming for quantized GGUF models.

Copies quantized embedding and untied output rows for kept tokens byte-for-byte
with zero requantization (no quantization drift on kept rows), supports all
llama.cpp GGUF tokenizer kinds (Rule-P BPE merge-parent closure for ``gpt2``,
``bpe``, and ``gemma4``; Rule-L score-ordered greedy-merge parent closure for
``llama`` SentencePiece BPE; Rule-U atom closure for ``t5`` SentencePiece
Unigram), protects all special/byte/chat/tool/reasoning tokens, renumbers every
``tokenizer.ggml.*_token_id`` header scalar, refuses hashed n-gram PLE
architectures whose token IDs cannot be renumbered safely, and verifies
post-trim ID-mapped tokenization parity via ``llama-tokenize``.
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
    "count_tokens_llama_tokenize",
    "is_unsupported_bpe_llama_tokenize_failure",
    "read_gguf_tokenizer",
    "rule_keep_set",
    "rule_l_keep_set",
    "rule_p_keep_set",
    "rule_u_keep_set",
    "tokenizer_family",
    "trim_gguf_vocab",
    "verify_trimmed_gguf_parity",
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
    parity_gate: str = "NOT RUN"
    tokenizer_family: str = "bpe"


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
        if len(token_types) != len(tokens):
            raise ActuatorRefusal(
                f"{header.path} has mismatched tokenizer.ggml.token_type length "
                f"({len(token_types)} != {len(tokens)}).",
                code="incompatible_block",
                facts={
                    "path": str(header.path),
                    "tokens_count": len(tokens),
                    "token_types_count": len(token_types),
                },
            )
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


def _validate_finite_scores(
    tok: GGUFTokenizer,
    path: str | Path | None,
    *,
    required: bool,
) -> None:
    """Ensure ``tok.scores`` matches ``len(tok.tokens)`` and contains only finite floats."""
    where = str(path) if path is not None else "<tokenizer>"
    if tok.scores is None:
        if required:
            raise ActuatorRefusal(
                f"Tokenizer model {tok.model!r} in {where} requires finite tokenizer.ggml.scores "
                f"with length {len(tok.tokens)}, but tokenizer.ggml.scores is missing.",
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
            f"Tokenizer model {tok.model!r} in {where} has tokenizer.ggml.scores length "
            f"{len(tok.scores)}, expected {len(tok.tokens)}.",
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
                f"Tokenizer model {tok.model!r} in {where} has non-finite score "
                f"{score!r} at token index {idx}.",
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "bad_score_index": idx,
                    "bad_score_value": str(score),
                },
            )


def tokenizer_family(tok: GGUFTokenizer, path: str | Path | None = None) -> str:
    """Classify a :class:`GGUFTokenizer` into ``'bpe'``, ``'llama_spm'``, or ``'unigram'``.

    Fails loudly with :class:`ActuatorRefusal` (``code="incompatible_block"``) on
    unknown ``tokenizer.ggml.model`` kinds, missing merges on BPE, unexpected
    merges on SentencePiece/Unigram, or missing/wrong-length/NaN/Inf scores.
    """
    where = str(path) if path is not None else "<tokenizer>"
    model_low = tok.model.strip().lower()
    if model_low in ("gpt2", "bpe", "gemma4"):
        if not tok.merges:
            raise ActuatorRefusal(
                f"BPE tokenizer model {tok.model!r} in {where} requires non-empty "
                "tokenizer.ggml.merges.",
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "merges_count": 0,
                },
            )
        _validate_finite_scores(tok, path, required=False)
        return "bpe"
    if model_low == "llama":
        if tok.merges:
            raise ActuatorRefusal(
                f"SentencePiece 'llama' tokenizer in {where} unexpectedly contains "
                f"{len(tok.merges)} merges; expected score-driven SPM without merges.",
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "merges_count": len(tok.merges),
                },
            )
        _validate_finite_scores(tok, path, required=True)
        return "llama_spm"
    if model_low == "t5":
        if tok.merges:
            raise ActuatorRefusal(
                f"SentencePiece Unigram 't5' tokenizer in {where} unexpectedly contains "
                f"{len(tok.merges)} merges; expected Unigram without merges.",
                code="incompatible_block",
                facts={
                    "path": where,
                    "tokenizer_model": tok.model,
                    "merges_count": len(tok.merges),
                },
            )
        _validate_finite_scores(tok, path, required=True)
        return "unigram"
    raise ActuatorRefusal(
        f"Unsupported GGUF tokenizer.ggml.model {tok.model!r} in {where}; "
        "supported models are 'gpt2', 'bpe', 'gemma4', 'llama', and 't5'.",
        code="incompatible_block",
        facts={
            "path": where,
            "tokenizer_model": tok.model,
            "merges_count": len(tok.merges),
            "scores_present": tok.scores is not None,
        },
    )


def _require_bpe_tokenizer(tok: GGUFTokenizer, path: str | Path) -> None:
    """Refuse tokenizers outside ``'gpt2'`` / ``'bpe'`` with non-empty merges."""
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
    _validate_finite_scores(tok, path, required=False)


def _locate_llama_tokenize(tools_dir: str | Path | None = None) -> Path | None:
    """Locate the ``llama-tokenize`` binary via ``tools_dir``, Actuator tools, or ``PATH``."""
    exe = ".exe" if os.name == "nt" else ""
    if tools_dir is not None:
        base = Path(tools_dir)
        for cand in (base / "bin" / f"llama-tokenize{exe}", base / f"llama-tokenize{exe}"):
            if cand.is_file():
                return Path(os.path.abspath(str(cand)))
    try:
        from actuator.actuators._gguf_tools import locate_tools

        cand = Path(
            os.path.abspath(str(locate_tools(need_perplexity=True) / "bin" / f"llama-tokenize{exe}"))
        )
        if cand.is_file():
            return cand
    except Exception:  # noqa: BLE001
        pass
    which = shutil.which(f"llama-tokenize{exe}") or shutil.which("llama-tokenize")
    if which:
        cand = Path(which)
        if cand.is_file():
            return Path(os.path.abspath(str(cand)))
    return None


_LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT: dict[str, bool] = {}


_UNSUPPORTED_BPE_DIAG_MARKERS: tuple[str, ...] = (
    "unknown tokenizer",
    "unknown vocab",
    "unsupported tokenizer",
    "unsupported vocab",
    "failed to load vocab",
    "invalid vocab",
)


def is_unsupported_bpe_llama_tokenize_failure(
    tok: GGUFTokenizer, exc: ActuatorRefusal
) -> bool:
    """Return True when ``llama-tokenize`` explicitly rejected a literal ``bpe`` vocab model.

    llama.cpp only recognizes ``gpt2`` for BPE GGUFs (not literal ``bpe``). Requires both a
    nonzero ``returncode`` AND explicit stderr/stdout diagnostics naming an unknown/unsupported
    vocab model so arbitrary crashes, segfaults, missing files, or parity mismatches are never
    misclassified.
    """
    if tok.model.strip().lower() != "bpe":
        return False
    if exc.code != "vocab_trim_parity_failed":
        return False
    facts = exc.facts if isinstance(exc.facts, Mapping) else {}
    rc = facts.get("returncode")
    if not (isinstance(rc, int) and rc != 0):
        return False
    diag = f"{facts.get('stderr', '')}\n{facts.get('stdout', '')}".lower()
    return any(marker in diag for marker in _UNSUPPORTED_BPE_DIAG_MARKERS)


def _supports_no_escape_flag(tokenize_bin: Path) -> bool:
    """Check once per binary path whether ``llama-tokenize`` accepts ``--no-escape``."""
    key = str(tokenize_bin)
    cached = _LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT.get(key)
    if cached is not None:
        return cached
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
    tokenize_bin: Path,
    gguf_path: str | Path,
    prompt_file: Path,
) -> list[int]:
    """Run ``llama-tokenize -m <gguf> -f <prompt_file> --ids --no-bos [--no-escape]`` and parse IDs."""
    model_abs = os.path.abspath(str(gguf_path))
    prompt_abs = os.path.abspath(str(prompt_file))
    use_no_escape = _supports_no_escape_flag(tokenize_bin)

    def _run_cmd(with_no_escape: bool) -> subprocess.CompletedProcess[str]:
        cmd = [
            str(tokenize_bin),
            "-m",
            model_abs,
            "-f",
            prompt_abs,
            "--ids",
            "--no-bos",
        ]
        if with_no_escape:
            cmd.append("--no-escape")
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

    done = _run_cmd(use_no_escape)
    if done.returncode != 0 and use_no_escape:
        err_low = (done.stderr or "").lower()
        if "--no-escape" in err_low and ("invalid" in err_low or "unknown" in err_low):
            _LLAMA_TOKENIZE_NO_ESCAPE_SUPPORT[str(tokenize_bin)] = False
            done = _run_cmd(False)

    if done.returncode != 0:
        raise ActuatorRefusal(
            f"llama-tokenize exited with status {done.returncode} on {model_abs}.",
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
    start, end = raw.rfind("["), raw.rfind("]")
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
            facts={
                "gguf_path": model_abs,
                "binary": str(tokenize_bin),
                "stdout": raw[start : end + 1][:400],
            },
        ) from exc
    if not isinstance(parsed, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in parsed
    ):
        raise ActuatorRefusal(
            f"llama-tokenize returned non-integer token IDs on {model_abs}.",
            code="vocab_trim_parity_failed",
            facts={"gguf_path": model_abs, "binary": str(tokenize_bin)},
        )
    return parsed


def count_tokens_llama_tokenize(
    gguf_path: str | Path,
    texts: Iterable[str],
    *,
    tools_dir: str | Path | None = None,
) -> dict[int, int]:
    """Count exact token frequencies over ``texts`` using ``llama-tokenize --ids --no-bos``."""
    tok = read_gguf_tokenizer(gguf_path)
    tokenizer_family(tok, gguf_path)
    tokenize_bin = _locate_llama_tokenize(tools_dir)
    if tokenize_bin is None:
        raise ActuatorRefusal(
            "llama-tokenize binary was not found; install llama.cpp tools or pass tools_dir.",
            code="incompatible_block",
            facts={
                "path": str(gguf_path),
                "tools_dir": str(tools_dir) if tools_dir is not None else None,
            },
        )

    non_empty = [str(t) for t in texts if t]
    if not non_empty:
        return {}

    counts: dict[int, int] = {}
    with tempfile.TemporaryDirectory(prefix="actuator-tok-count-") as tmp_dir:
        prompt_file = Path(tmp_dir) / "prompt.txt"
        for text in non_empty:
            prompt_file.write_bytes(text.encode("utf-8"))
            ids = _tokenize_file_llama_tokenize(tokenize_bin, gguf_path, prompt_file)
            for tid in ids:
                counts[tid] = counts.get(tid, 0) + 1
    return counts


def verify_trimmed_gguf_parity(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    keep_ids: Sequence[int],
    texts: Iterable[str],
    *,
    tools_dir: str | Path | None = None,
) -> dict[str, int]:
    """Verify exact ID-mapped tokenization parity between ``src_gguf`` and ``dst_gguf``.

    Re-tokenizes each calibration text with ``llama-tokenize --ids --no-bos`` on both
    GGUFs and asserts ``[old_to_new[t] for t in orig_ids] == trimmed_ids`` for every
    text whose original token IDs are all present in ``keep_ids``. Raises
    :class:`ActuatorRefusal` (``code="vocab_trim_parity_failed"``) on any mismatch.
    """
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
                "tools_dir": str(tools_dir) if tools_dir is not None else None,
            },
        )

    non_empty = [str(t) for t in texts if t]
    if not non_empty:
        raise ActuatorRefusal(
            "Post-trim parity verification requires at least one non-empty calibration text.",
            code="vocab_trim_parity_failed",
            facts={"src_gguf": str(src_gguf), "dst_gguf": str(dst_gguf), "texts_total": 0},
        )

    texts_checked = 0
    tokens_checked = 0
    texts_skipped_dropped = 0

    def _check_one(prompt_file: Path, idx: int, text: str) -> bool:
        nonlocal texts_checked, tokens_checked, texts_skipped_dropped
        prompt_file.write_bytes(text.encode("utf-8"))
        orig_ids = _tokenize_file_llama_tokenize(tokenize_bin, src_gguf, prompt_file)
        trimmed_ids = _tokenize_file_llama_tokenize(tokenize_bin, dst_gguf, prompt_file)
        if all(tid in old_to_new for tid in orig_ids):
            expected = [old_to_new[tid] for tid in orig_ids]
            if trimmed_ids != expected:
                raise ActuatorRefusal(
                    f"Post-trim tokenization parity failed on calibration text #{idx}: "
                    f"expected {len(expected)} remapped tokens, got {len(trimmed_ids)}.",
                    code="vocab_trim_parity_failed",
                    facts={
                        "src_gguf": str(src_gguf),
                        "dst_gguf": str(dst_gguf),
                        "text_index": idx,
                        "orig_len": len(orig_ids),
                        "trimmed_len": len(trimmed_ids),
                        "orig_ids_sample": orig_ids[:16],
                        "expected_ids_sample": expected[:16],
                        "trimmed_ids_sample": trimmed_ids[:16],
                    },
                )
            texts_checked += 1
            tokens_checked += len(orig_ids)
            return True
        texts_skipped_dropped += 1
        return False

    with tempfile.TemporaryDirectory(prefix="actuator-tok-parity-") as tmp_dir:
        prompt_file = Path(tmp_dir) / "prompt.txt"
        for idx, text in enumerate(non_empty):
            _check_one(prompt_file, idx, text)

        # If every document contained at least one dropped token, verify line-level
        # and then word-level spans from the calibration texts so kept spans inside
        # long documents are still parity-checked.
        if texts_checked == 0:
            seen_texts = set(non_empty)
            line_probes: list[str] = []
            for text in non_empty:
                for line in text.splitlines():
                    if line and line not in seen_texts:
                        seen_texts.add(line)
                        line_probes.append(line)
                        if len(line_probes) >= 64:
                            break
                if len(line_probes) >= 64:
                    break
            for idx, line in enumerate(line_probes, start=len(non_empty)):
                _check_one(prompt_file, idx, line)

        if texts_checked == 0:
            seen_words = set(non_empty)
            word_probes: list[str] = []
            for text in non_empty:
                for word in text.split():
                    if word and word not in seen_words:
                        seen_words.add(word)
                        word_probes.append(word)
                        if len(word_probes) >= 64:
                            break
                if len(word_probes) >= 64:
                    break
            for idx, word in enumerate(word_probes, start=len(non_empty)):
                _check_one(prompt_file, idx, word)

    if texts_checked == 0:
        raise ActuatorRefusal(
            "Post-trim parity verification could not verify any calibration text or span "
            "(every calibration token was dropped from keep_ids).",
            code="vocab_trim_parity_failed",
            facts={
                "src_gguf": str(src_gguf),
                "dst_gguf": str(dst_gguf),
                "texts_total": len(non_empty),
                "texts_checked": 0,
                "texts_skipped_dropped": texts_skipped_dropped,
            },
        )

    return {
        "texts_total": len(non_empty),
        "texts_checked": texts_checked,
        "tokens_checked": tokens_checked,
        "texts_skipped_dropped": texts_skipped_dropped,
    }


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
    parents: Mapping[int, tuple[int, ...]],
) -> set[int]:
    """Return transitive merge-parent closure of ``seed_ids``."""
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


def _collect_common_mandatory_ids(
    tok: GGUFTokenizer,
    token_to_id: Mapping[str, int],
    must_keep: Iterable[int | str],
) -> set[int]:
    """Collect mandatory base token IDs shared across all GGUF tokenizer families."""
    vocab_size = len(tok.tokens)
    base: set[int] = set()

    # 1. All non-normal tokens (control, unknown, byte, user-defined, unused).
    for idx, ttype in enumerate(tok.token_types):
        if ttype != 1:
            base.add(idx)

    # 2. All <0x00>..<0xFF> byte fallback tokens.
    for b_val in range(256):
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

    return base


def _binary_search_closure_keep_set(
    closed_base: set[int],
    candidates: Sequence[int],
    parents: Mapping[int, tuple[int, ...]],
    target_vocab_size: int,
) -> list[int]:
    """Maximize kept prefix of ``candidates`` under transitive parent closure within budget."""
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


def _rule_p_keep_set_for_bpe(
    tok: GGUFTokenizer,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Internal Rule-P closure for ``gpt2``, ``bpe``, and ``gemma4`` BPE tokenizers."""
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )

    vocab_size = len(tok.tokens)
    token_to_id = {piece: idx for idx, piece in enumerate(tok.tokens)}
    parents = _build_merge_parents(tok.tokens, tok.merges)

    base = _collect_common_mandatory_ids(tok, token_to_id, must_keep)

    # All 256 byte-to-unicode single chars (ByteLevel BPE alphabet).
    byte_map = _byte_level_unicode_map()
    for b_val in range(256):
        tid = token_to_id.get(byte_map[b_val])
        if tid is not None:
            base.add(tid)

    # ASCII punctuation and whitespace (bare and space-prefixed).
    space_prefix = byte_map[0x20]
    for ch in string.punctuation + " \t\n\r":
        for variant in (ch, space_prefix + ch):
            tid = token_to_id.get(variant)
            if tid is not None:
                base.add(tid)

    # Gemma 4 uses Metaspace (U+2581) BPE alongside <0xNN> bytes; keep U+2581 and
    # U+2581-prefixed ASCII punctuation/whitespace without altering gpt2/bpe output.
    if tok.model.strip().lower() == "gemma4":
        metaspace = "\u2581"
        ms_tid = token_to_id.get(metaspace)
        if ms_tid is not None:
            base.add(ms_tid)
        for ch in string.punctuation + " \t\n\r":
            tid = token_to_id.get(metaspace + ch)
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

    candidates = [tid for tid in range(vocab_size) if tid not in closed_base]
    candidates.sort(key=lambda tid: (-int(token_counts.get(tid, 0)), tid))
    return _binary_search_closure_keep_set(closed_base, candidates, parents, target_vocab_size)


def rule_p_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Select up to ``target_vocab_size`` token IDs closed under BPE merge parents.

    Direct ``gpt2``/``bpe`` entrypoint: preserves exact backward-compatible behavior
    on ``gpt2`` and ``bpe`` and refuses ``gemma4``, ``llama``, and ``t5`` (use
    :func:`rule_keep_set` with the mandatory ``llama-tokenize`` parity gate for
    multi-format trimming).
    """
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )

    tok = read_gguf_tokenizer(gguf_path)
    _require_bpe_tokenizer(tok, gguf_path)
    return _rule_p_keep_set_for_bpe(
        tok,
        token_counts,
        target_vocab_size,
        must_keep=must_keep,
    )


def _build_spm_merge_parents(
    tokens: Sequence[str],
    token_types: Sequence[int],
    scores: Sequence[float],
) -> dict[int, tuple[int, ...]]:
    """Build exact score-ordered greedy-merge parents for ``llama`` SentencePiece BPE.

    Simulates llama.cpp's ``llm_tokenizer_spm_session`` over each multi-character
    normal token: starting from Unicode codepoints, greedily merges the highest-score
    adjacent pair (breaking ties by leftmost index) until reaching the piece or no
    further valid merge exists.
    """
    token_to_id = {piece: idx for idx, piece in enumerate(tokens)}
    merge_vocab = {
        piece: idx for idx, piece in enumerate(tokens) if token_types[idx] == 1
    }
    parents: dict[int, tuple[int, ...]] = {}

    for tid, piece in enumerate(tokens):
        if token_types[tid] != 1 or len(piece) < 2:
            continue
        texts = list(piece)
        n = len(texts)
        prev_i = [i - 1 for i in range(n)]
        next_i = [i + 1 if i + 1 < n else -1 for i in range(n)]
        alive = [True] * n
        ver = [0] * n
        heap: list[tuple[float, int, int, int, int, int]] = []

        for i in range(n - 1):
            mid = merge_vocab.get(texts[i] + texts[i + 1])
            if mid is not None:
                heapq.heappush(heap, (-scores[mid], i, i + 1, 0, 0, mid))

        remaining = n
        last_left = ""
        last_right = ""
        last_mid = -1

        while heap and remaining > 1:
            _, li, ri, v_l, v_r, mid = heapq.heappop(heap)
            if (
                not alive[li]
                or not alive[ri]
                or next_i[li] != ri
                or ver[li] != v_l
                or ver[ri] != v_r
            ):
                continue
            last_left = texts[li]
            last_right = texts[ri]
            last_mid = mid

            texts[li] = last_left + last_right
            ver[li] += 1
            alive[ri] = False
            nr = next_i[ri]
            next_i[li] = nr
            if nr != -1:
                prev_i[nr] = li
            remaining -= 1

            pl = prev_i[li]
            if pl != -1:
                pmid = merge_vocab.get(texts[pl] + texts[li])
                if pmid is not None:
                    heapq.heappush(heap, (-scores[pmid], pl, li, ver[pl], ver[li], pmid))
            if nr != -1:
                nmid = merge_vocab.get(texts[li] + texts[nr])
                if nmid is not None:
                    heapq.heappush(heap, (-scores[nmid], li, nr, ver[li], ver[nr], nmid))

        if remaining == 1 and last_mid == tid:
            lid = token_to_id.get(last_left)
            rid = token_to_id.get(last_right)
            pair_ids = tuple(x for x in (lid, rid) if x is not None)
            if pair_ids:
                parents[tid] = pair_ids

    return parents


def _rule_l_keep_set_for_spm(
    tok: GGUFTokenizer,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Internal Rule-L score-ordered greedy-merge closure for ``llama`` SPM tokenizers."""
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    assert tok.scores is not None

    vocab_size = len(tok.tokens)
    token_to_id = {piece: idx for idx, piece in enumerate(tok.tokens)}
    parents = _build_spm_merge_parents(tok.tokens, tok.token_types, tok.scores)

    base = _collect_common_mandatory_ids(tok, token_to_id, must_keep)

    # Protect Metaspace (U+2581), all single-codepoint printable ASCII + whitespace,
    # U+2581-prefixed ASCII punctuation/whitespace, and seen single-codepoint tokens.
    metaspace = "\u2581"
    ms_tid = token_to_id.get(metaspace)
    if ms_tid is not None:
        base.add(ms_tid)
    for codepoint in range(0x20, 0x7F):
        tid = token_to_id.get(chr(codepoint))
        if tid is not None:
            base.add(tid)
    for ch in "\t\n\r":
        tid = token_to_id.get(ch)
        if tid is not None:
            base.add(tid)
    for ch in string.punctuation + " \t\n\r":
        tid = token_to_id.get(metaspace + ch)
        if tid is not None:
            base.add(tid)
    for tid_raw, count in token_counts.items():
        if int(count) > 0:
            tid = int(tid_raw)
            if 0 <= tid < vocab_size and len(tok.tokens[tid]) == 1:
                base.add(tid)

    closed_base = _close_under_parents(base, parents)
    if len(closed_base) > target_vocab_size:
        raise ActuatorRefusal(
            f"Mandatory SPM merge-closed vocabulary requires {len(closed_base)} tokens, "
            f"exceeding target_vocab_size={target_vocab_size}.",
            code="incompatible_block",
            facts={
                "mandatory_size": len(closed_base),
                "target_vocab_size": target_vocab_size,
            },
        )

    if target_vocab_size >= vocab_size:
        return list(range(vocab_size))

    candidates = [tid for tid in range(vocab_size) if tid not in closed_base]
    candidates.sort(
        key=lambda tid: (-int(token_counts.get(tid, 0)), -float(tok.scores[tid]), tid)
    )
    return _binary_search_closure_keep_set(closed_base, candidates, parents, target_vocab_size)


def rule_l_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Select up to ``target_vocab_size`` token IDs closed under ``llama`` SPM merges."""
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )

    tok = read_gguf_tokenizer(gguf_path)
    family = tokenizer_family(tok, gguf_path)
    if family != "llama_spm":
        raise ActuatorRefusal(
            f"rule_l_keep_set requires a 'llama' SentencePiece tokenizer (family='llama_spm'), "
            f"but {gguf_path} has model={tok.model!r} (family={family!r}).",
            code="incompatible_block",
            facts={"path": str(gguf_path), "tokenizer_model": tok.model, "tokenizer_family": family},
        )
    return _rule_l_keep_set_for_spm(
        tok,
        token_counts,
        target_vocab_size,
        must_keep=must_keep,
    )


def _rule_u_keep_set_for_unigram(
    tok: GGUFTokenizer,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Internal Rule-U atom closure for ``t5`` SentencePiece Unigram tokenizers."""
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )
    assert tok.scores is not None

    vocab_size = len(tok.tokens)
    token_to_id = {piece: idx for idx, piece in enumerate(tok.tokens)}
    base = _collect_common_mandatory_ids(tok, token_to_id, must_keep)

    # Protect U+2581, all single-codepoint printable ASCII + whitespace, and every
    # distinct single character occurring inside ANY token with count > 0 in token_counts.
    ms_tid = token_to_id.get("\u2581")
    if ms_tid is not None:
        base.add(ms_tid)
    for codepoint in range(0x20, 0x7F):
        tid = token_to_id.get(chr(codepoint))
        if tid is not None:
            base.add(tid)
    for ch in "\t\n\r":
        tid = token_to_id.get(ch)
        if tid is not None:
            base.add(tid)
    for tid_raw, count in token_counts.items():
        if int(count) > 0:
            tid = int(tid_raw)
            if 0 <= tid < vocab_size:
                piece = tok.tokens[tid]
                if len(piece) == 1:
                    base.add(tid)
                else:
                    for ch in piece:
                        ch_tid = token_to_id.get(ch)
                        if ch_tid is not None:
                            base.add(ch_tid)

    if len(base) > target_vocab_size:
        raise ActuatorRefusal(
            f"Mandatory Unigram atom vocabulary requires {len(base)} tokens, "
            f"exceeding target_vocab_size={target_vocab_size}.",
            code="incompatible_block",
            facts={
                "mandatory_size": len(base),
                "target_vocab_size": target_vocab_size,
            },
        )

    if target_vocab_size >= vocab_size:
        return list(range(vocab_size))

    candidates = [tid for tid in range(vocab_size) if tid not in base]
    candidates.sort(
        key=lambda tid: (-int(token_counts.get(tid, 0)), -float(tok.scores[tid]), tid)
    )
    remaining_budget = target_vocab_size - len(base)
    kept = set(base)
    kept.update(candidates[:remaining_budget])
    return sorted(kept)


def rule_u_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Select up to ``target_vocab_size`` token IDs with Unigram atom closure for ``t5``."""
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )

    tok = read_gguf_tokenizer(gguf_path)
    family = tokenizer_family(tok, gguf_path)
    if family != "unigram":
        raise ActuatorRefusal(
            f"rule_u_keep_set requires a 't5' Unigram tokenizer (family='unigram'), "
            f"but {gguf_path} has model={tok.model!r} (family={family!r}).",
            code="incompatible_block",
            facts={"path": str(gguf_path), "tokenizer_model": tok.model, "tokenizer_family": family},
        )
    return _rule_u_keep_set_for_unigram(
        tok,
        token_counts,
        target_vocab_size,
        must_keep=must_keep,
    )


def rule_keep_set(
    gguf_path: str | Path,
    token_counts: Mapping[int, int],
    target_vocab_size: int,
    *,
    must_keep: Iterable[int | str] = (),
) -> list[int]:
    """Select up to ``target_vocab_size`` token IDs dispatching by GGUF tokenizer family.

    Dispatches ``gpt2``/``bpe``/``gemma4`` to Rule-P, ``llama`` to Rule-L, and
    ``t5`` to Rule-U.
    """
    if target_vocab_size <= 0:
        raise ActuatorRefusal(
            f"target_vocab_size must be positive, got {target_vocab_size}.",
            code="incompatible_block",
            facts={"target_vocab_size": target_vocab_size},
        )

    tok = read_gguf_tokenizer(gguf_path)
    family = tokenizer_family(tok, gguf_path)
    if family == "bpe":
        return _rule_p_keep_set_for_bpe(
            tok,
            token_counts,
            target_vocab_size,
            must_keep=must_keep,
        )
    if family == "llama_spm":
        return _rule_l_keep_set_for_spm(
            tok,
            token_counts,
            target_vocab_size,
            must_keep=must_keep,
        )
    if family == "unigram":
        return _rule_u_keep_set_for_unigram(
            tok,
            token_counts,
            target_vocab_size,
            must_keep=must_keep,
        )
    raise ActuatorRefusal(
        f"Unsupported tokenizer family {family!r} for {gguf_path}.",
        code="incompatible_block",
        facts={"path": str(gguf_path), "tokenizer_family": family},
    )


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
    *,
    calibration_texts: Iterable[str] | None = None,
    tools_dir: str | Path | None = None,
) -> VocabTrimResult:
    """Trim a GGUF model vocabulary byte-for-byte without requantizing embeddings.

    Refuses hashed n-gram PLE architectures (``{arch}.ple.ngram_size`` present in
    KV header) because renumbering token IDs invalidates n-gram hashes.

    For ``gemma4``, ``llama``, and ``t5`` tokenizers, ``calibration_texts`` and a
    working ``llama-tokenize`` binary are mandatory: post-trim ID-mapped parity is
    verified before returning, and ``dst_gguf`` is deleted on any parity failure.
    Callers omitting ``calibration_texts`` remain restricted to ``gpt2``/``bpe``.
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
    family = tokenizer_family(tok, header.path)
    model_low = tok.model.strip().lower()
    is_gpt2_bpe = model_low in ("gpt2", "bpe")

    if not is_gpt2_bpe and calibration_texts is None:
        raise ActuatorRefusal(
            f"Trimming {tok.model!r} ({family}) GGUF vocabularies requires passing "
            "calibration_texts for the mandatory llama-tokenize post-trim parity gate.",
            code="incompatible_block",
            facts={
                "path": str(header.path),
                "tokenizer_model": tok.model,
                "tokenizer_family": family,
                "requires_calibration_texts": True,
            },
        )

    cal_texts: list[str] | None = (
        None if calibration_texts is None else [str(t) for t in calibration_texts]
    )
    tokenize_bin: Path | None = None
    if cal_texts is not None:
        tokenize_bin = _locate_llama_tokenize(tools_dir)
        if not is_gpt2_bpe:
            if tokenize_bin is None:
                raise ActuatorRefusal(
                    f"Trimming {tok.model!r} ({family}) GGUF vocabularies requires "
                    "llama-tokenize for the mandatory post-trim parity gate, but "
                    "llama-tokenize was not found.",
                    code="incompatible_block",
                    facts={
                        "path": str(header.path),
                        "tokenizer_model": tok.model,
                        "tokenizer_family": family,
                        "tools_dir": str(tools_dir) if tools_dir is not None else None,
                    },
                )
            if not any(t for t in cal_texts):
                raise ActuatorRefusal(
                    f"Trimming {tok.model!r} ({family}) GGUF vocabularies requires at least "
                    "one non-empty calibration text for the mandatory post-trim parity gate.",
                    code="vocab_trim_parity_failed",
                    facts={
                        "path": str(header.path),
                        "tokenizer_model": tok.model,
                        "tokenizer_family": family,
                        "texts_total": 0,
                    },
                )
        if tokenize_bin is not None:
            if not any(t for t in cal_texts):
                raise ActuatorRefusal(
                    f"Post-trim parity verification for {tok.model!r} ({family}) requires at "
                    "least one non-empty calibration text.",
                    code="vocab_trim_parity_failed",
                    facts={
                        "path": str(header.path),
                        "tokenizer_model": tok.model,
                        "tokenizer_family": family,
                        "texts_total": 0,
                    },
                )
            if Path(os.path.realpath(str(header.path))) == Path(os.path.realpath(str(dst_gguf))):
                raise ActuatorRefusal(
                    "dst_gguf must be distinct from src_gguf when running post-trim parity "
                    "verification.",
                    code="incompatible_block",
                    facts={"src_gguf": str(header.path), "dst_gguf": str(dst_gguf)},
                )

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

    final_dst = Path(dst_gguf).expanduser()
    final_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{final_dst.name}.",
        suffix=".trim.tmp",
        dir=str(final_dst.parent),
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    parity_gate = "NOT RUN"
    try:
        write_gguf_atomic(
            tmp_path,
            version=header.version,
            kv_entries=new_kvs,
            tensors=out_tensors,
            alignment=header.alignment,
        )
        if cal_texts is not None and tokenize_bin is not None:
            try:
                verify_trimmed_gguf_parity(
                    header.path,
                    tmp_path,
                    kept,
                    cal_texts,
                    tools_dir=tools_dir,
                )
                parity_gate = "PASSED"
            except ActuatorRefusal as exc:
                if is_unsupported_bpe_llama_tokenize_failure(tok, exc):
                    parity_gate = "NOT RUN"
                else:
                    raise
        os.replace(tmp_path, final_dst)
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
