"""Drop the tokens a domain never uses from a GGUF, and check the kept ones still tokenize alike."""

from __future__ import annotations

import functools
import itertools
import json
import math
import re
import string
import subprocess
import tempfile
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from actuator.actuators._gguf_tools import resolve as _find_tool
from actuator.compress._gguf_io import (
    GGUF_VALUE_ARRAY,
    GGUF_VALUE_FLOAT_32,
    GGUF_VALUE_SIGNED_32,
    GGUF_VALUE_STRING,
    kv_get,
    read_gguf_header,
    rewrite_gguf,
)
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.text.thinking import THINK_CLOSE_MARKERS, THINK_OPEN_MARKERS

PROTECTED_MARKERS = {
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
    *THINK_OPEN_MARKERS,
    *THINK_CLOSE_MARKERS,
}
_VOCAB_TENSORS = {
    "token_embd.weight",
    "per_layer_token_embd.weight",
    "output.weight",
    "output.bias",
}
_FAMILIES = {"gpt2": "bpe", "gemma4": "bpe", "llama": "llama_spm", "t5": "unigram"}
_NORMAL = 1
_AUTO_SIZE = 32768
_FALLBACK_PROBES = 64
Parents = Mapping[int, Collection[int]]


@dataclass(frozen=True)
class GGUFTokenizer:
    model: str
    tokens: list[str]
    token_types: list[int]
    scores: list[float] | None
    merges: list[str]
    special_token_ids: dict[str, int]

    @functools.cached_property
    def ids(self) -> dict[str, int]:
        return {token: i for i, token in enumerate(self.tokens)}


@dataclass(frozen=True)
class VocabTrimResult:
    dst_gguf: Path
    original_vocab_size: int
    new_vocab_size: int
    merges_before: int
    merges_after: int
    tensors_trimmed: list[str]
    src_bytes: int
    dst_bytes: int
    parity_gate: str
    tokenizer_family: str


def _refuse(msg: str, code: str = "incompatible_block", **facts: object) -> NoReturn:
    raise ActuatorRefusal(msg, code=code, facts=facts)


def read_gguf_tokenizer(gguf_path: str | Path) -> GGUFTokenizer:
    hdr = read_gguf_header(gguf_path)
    tokens = kv_get(hdr, "tokenizer.ggml.tokens")
    if not tokens:
        _refuse(f"{hdr.path} has no tokenizer.ggml.tokens.")
    types = kv_get(hdr, "tokenizer.ggml.token_type", [_NORMAL] * len(tokens))
    if len(types) != len(tokens):
        _refuse(f"{hdr.path} token_type length mismatch.")
    specials = {
        k: e.decode()
        for k, e in hdr.kv_map.items()
        if re.fullmatch(r"tokenizer\.ggml\.\w+_token_id", k)
    }
    return GGUFTokenizer(
        model=str(kv_get(hdr, "tokenizer.ggml.model", "")),
        tokens=tokens,
        token_types=types,
        scores=kv_get(hdr, "tokenizer.ggml.scores"),
        merges=kv_get(hdr, "tokenizer.ggml.merges", []),
        special_token_ids=specials,
    )


def tokenizer_family(tok: GGUFTokenizer, path: str | Path | None = None) -> str:
    where = f" in {path}" if path else ""
    family = _FAMILIES.get(tok.model.lower())
    if family is None:
        _refuse(f"Unsupported GGUF tokenizer.ggml.model {tok.model!r}{where}.")
    if family == "bpe" and not tok.merges:
        _refuse(f"BPE tokenizer {tok.model!r} requires merges{where}.")
    if family != "bpe" and tok.merges:
        _refuse(f"Tokenizer {tok.model!r} unexpectedly has merges{where}.")
    if family != "bpe" and tok.scores is None:
        _refuse(f"{tok.model!r} requires tokenizer.ggml.scores{where}.")
    scores = tok.scores or []
    if scores and (len(scores) != len(tok.tokens) or not all(map(math.isfinite, scores))):
        _refuse(f"{tok.model!r} has invalid or non-finite scores{where}.")
    return family


def _llama_tokenize(tools_dir: str | Path | None) -> Path:
    then = " Or put llama-tokenize on PATH. Nothing was written."
    found = _find_tool("llama-tokenize", tools_dir, fetch=True, then=then)
    assert found is not None
    return found


@functools.cache
def _keeps_escapes(binary: Path) -> bool:
    asked = subprocess.run([binary, "--help"], capture_output=True, timeout=120)
    return b"--no-escape" in asked.stdout + asked.stderr


def _tokenize_file_llama_tokenize(binary: Path, gguf: str | Path, text: Path) -> list[int]:
    cmd = [binary, "-m", Path(gguf).absolute(), "-f", text.absolute(), "--ids", "--no-bos"]
    if _keeps_escapes(binary):
        cmd.append("--no-escape")
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=120, cwd=binary.parent
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _refuse(f"llama-tokenize failed: {exc}", code="vocab_trim_parity_failed")
    ids = re.findall(r"\[[\d,\s]*\]", done.stdout) if done.returncode == 0 else []
    if done.returncode != 0 or not ids:
        msg = (
            "Unparseable llama-tokenize output."
            if done.returncode == 0
            else f"llama-tokenize exited {done.returncode}."
        )
        _refuse(
            msg,
            code="vocab_trim_parity_failed",
            returncode=done.returncode,
            stderr=done.stderr[-600:],
            stdout=done.stdout[-600:],
        )
    return json.loads(ids[-1])


def _tokenize_batch(
    gguf: str | Path, texts: Sequence[str], binary: Path, tools_dir: str | Path | None = None
) -> list[list[int]]:
    """Tokenize ``texts`` via one persistent llama-server ``/tokenize`` session (CLI fallback)."""
    with tempfile.TemporaryDirectory(prefix="actuator-tokenize-") as folder:
        tmp = Path(folder)
        if len(texts) > 1:
            from actuator.runtime import llama_server as ls
            from actuator.runtime import vllm_server as vs

            handle = None
            try:
                tdir = Path(tools_dir) if tools_dir is not None else None
                server_bin = ls.resolve_llama_server_bin(tools_dir=tdir, auto_install=False)
                port = vs.find_free_local_port()
                argv = ls.build_llama_server_argv(
                    server_bin, Path(gguf).absolute(), port=port, context=32
                )
                handle = ls.start_llama_server(
                    [*argv, "-ngl", "0", "--no-warmup"],
                    port=port,
                    cwd=server_bin.parent,
                    log_path=tmp / "llama-tokenize.log",
                )
                ls.wait_llama_server_ready(handle, timeout_s=60.0, poll_interval_s=0.05)
                post = ls.llama_server_post_json
                opts = {"add_special": False, "parse_special": True}
                return [
                    list(
                        post(
                            handle.base_url, "/tokenize", {"content": t, **opts}, timeout_s=60.0
                        ).get("tokens")
                        or ()
                    )
                    for t in texts
                ]
            except (ActuatorRefusal, OSError, RuntimeError, TimeoutError, ValueError):
                pass
            finally:
                if handle is not None:
                    ls.stop_llama_server(handle, grace_s=5.0)
        file = tmp / "text.txt"
        out: list[list[int]] = []
        for text in texts:
            file.write_bytes(text.encode("utf-8"))
            out.append(_tokenize_file_llama_tokenize(binary, gguf, file))
        return out


def count_tokens_llama_tokenize(
    gguf_path: str | Path, texts: Iterable[str], *, tools_dir: str | Path | None = None
) -> Counter[int]:
    items = [text for text in texts if text]
    if not items:
        return Counter()
    batch = _tokenize_batch(gguf_path, items, _llama_tokenize(tools_dir), tools_dir)
    return Counter(i for ids in batch for i in ids)


def _verify_parity(
    src: Path,
    dst: Path,
    keep_ids: Sequence[int],
    texts: Sequence[str],
    binary: Path,
    *,
    tools_dir: str | Path | None = None,
) -> None:
    new_id = {old: new for new, old in enumerate(keep_ids)}
    lines = dict.fromkeys(line for text in texts for line in text.splitlines() if line)
    words = dict.fromkeys(word for text in texts for word in text.split())
    for round_ in (texts, [*lines][:_FALLBACK_PROBES], [*words][:_FALLBACK_PROBES]):
        before_all = _tokenize_batch(src, round_, binary, tools_dir)
        eligible = [
            (n, t, ids)
            for n, (t, ids) in enumerate(zip(round_, before_all, strict=True))
            if all(i in new_id for i in ids)
        ]
        if not eligible:
            continue
        after_all = _tokenize_batch(dst, [t for _, t, _ in eligible], binary, tools_dir)
        for (number, _, before), after in zip(eligible, after_all, strict=True):
            if after != [new_id[i] for i in before]:
                _refuse(
                    f"Post-trim tokenization parity failed on text #{number}.",
                    code="vocab_trim_parity_failed",
                )
        return
    _refuse("Post-trim parity verified zero texts.", code="vocab_trim_parity_failed")


def _byte_chars() -> list[str]:
    shown = {*range(33, 127), *range(161, 173), *range(174, 256)}
    spare = itertools.count(256)
    return [chr(b) if b in shown else chr(next(spare)) for b in range(256)]


def merge_pair(pieces: Sequence[str], pair: tuple[str, str]) -> list[str]:
    joined: list[str] = []
    for piece in pieces:
        if joined and (joined[-1], piece) == pair:
            joined[-1] += piece
        else:
            joined.append(piece)
    return joined


def _merge_parents(tok: GGUFTokenizer) -> Parents:
    parents: dict[int, set[int]] = {}
    for merge in tok.merges:
        left, _, right = merge.partition(" ")
        if left + right in tok.ids and left in tok.ids and right in tok.ids:
            parents.setdefault(tok.ids[left + right], set()).update({tok.ids[left], tok.ids[right]})
    return parents


def _score_parents(tok: GGUFTokenizer) -> Parents:
    scored = zip(tok.tokens, tok.token_types, tok.scores or (), strict=True)
    score = {t: v for t, kind, v in scored if kind == _NORMAL}
    parents = {}
    for token in score:
        pieces = list(token)
        last: list[str] = []
        while len(pieces) > 1:
            joins = [
                (-score[p], at)
                for at, p in enumerate(map("".join, itertools.pairwise(pieces)))
                if p in score
            ]
            if not joins:
                break
            _, at = min(joins)
            last = pieces[at : at + 2]
            pieces[at : at + 2] = ["".join(last)]
        if last and len(pieces) == 1:
            parents[tok.ids[token]] = [tok.ids[p] for p in last if p in tok.ids]
    return parents


def _with_parents(ids: Iterable[int], parents: Parents) -> set[int]:
    closed = set(ids)
    todo = list(closed)
    while todo:
        new = set(parents.get(todo.pop(), ())) - closed
        closed |= new
        todo += new
    return closed


def _mandatory(tok: GGUFTokenizer, family: str, counts: Mapping[int, int]) -> set[int]:
    marks = string.punctuation + " \t\n\r"
    atoms = {*PROTECTED_MARKERS, *(f"<0x{b:02X}>" for b in range(256))}
    if family == "bpe":
        chars = _byte_chars()
        atoms |= {*chars, *marks, *(chars[0x20] + m for m in marks)}
    else:
        atoms |= {"\u2581", *map(chr, range(0x20, 0x7F)), "\t", "\n", "\r"}
        seen = [tok.tokens[i] for i, c in counts.items() if c > 0]
        atoms |= {ch for t in seen for ch in t if family == "unigram" or t == ch}
    if tok.model.lower() == "gemma4" or family == "llama_spm":
        atoms |= {"\u2581", *("\u2581" + m for m in marks)}
    must = {tok.ids[a] for a in atoms if a in tok.ids}
    must |= {i for i, k in enumerate(tok.token_types) if k != _NORMAL}
    return must | {i for i in tok.special_token_ids.values() if 0 <= i < len(tok.tokens)}


def resolve_trim_keep_ids(
    gguf_path: str | Path,
    trim_spec: str | int,
    texts: Sequence[str],
    *,
    tools_dir: str | Path | None = None,
) -> list[int]:
    tok = read_gguf_tokenizer(gguf_path)
    family = tokenizer_family(tok, gguf_path)
    counts = count_tokens_llama_tokenize(gguf_path, texts, tools_dir=tools_dir)
    parents: Parents = (
        _merge_parents(tok)
        if family == "bpe"
        else (_score_parents(tok) if family == "llama_spm" else {})
    )
    kept = _with_parents(_mandatory(tok, family, counts), parents)
    size = len(tok.tokens)
    target = max(2 * len(counts), _AUTO_SIZE, len(kept)) if trim_spec == "auto" else int(trim_spec)
    if target <= 0:
        _refuse(f"target_vocab_size must be positive, got {target}.")
    if len(kept) > target:
        _refuse(
            f"Mandatory vocabulary requires {len(kept)} tokens > target {target}.",
            mandatory_size=len(kept),
            target_vocab_size=target,
        )
    if target >= size:
        return list(range(size))
    scores = tok.scores if family != "bpe" and tok.scores else [0.0] * size
    for token in sorted(set(range(size)) - kept, key=lambda i: (-counts[i], -scores[i], i)):
        if len(kept) == target:
            break
        needed = _with_parents([token], parents) - kept
        if len(kept) + len(needed) <= target:
            kept |= needed
    return sorted(kept)


def vocab_trim_summary(spec: str | int, res: VocabTrimResult) -> dict[str, Any]:
    before = res.original_vocab_size
    dropped = before - res.new_vocab_size
    return {
        "spec": spec,
        "original_vocab_size": before,
        "trimmed_vocab_size": res.new_vocab_size,
        "tokens_dropped": dropped,
        "tokens_dropped_fraction": round(dropped / before, 6),
        "merges_before": res.merges_before,
        "merges_after": res.merges_after,
        "tensors_trimmed": res.tensors_trimmed,
        "parity_gate": res.parity_gate,
        "tokenizer_family": res.tokenizer_family,
    }


def write_vocab_trim_meta(
    artifact_path: str | Path, spec: str | int, res: VocabTrimResult, keep_ids: Sequence[int]
) -> Path:
    meta = {**vocab_trim_summary(spec, res), "kept_token_ids": list(keep_ids)}
    return atomic_write_json(Path(artifact_path).parent / "vocab_trim_meta.json", meta)


def trim_gguf_vocab(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    keep_ids: Sequence[int],
    *,
    calibration_texts: Iterable[str],
    tools_dir: str | Path | None = None,
) -> VocabTrimResult:
    """Write ``src_gguf`` with only ``keep_ids``, after checking it tokenizes the texts alike."""
    hdr = read_gguf_header(src_gguf)
    if any(re.search(r"\.ple[._]ngram_size$", k) for k in hdr.kv_map):
        _refuse("Cannot trim hashed n-gram PLE architecture.")
    tok = read_gguf_tokenizer(hdr.path)
    family = tokenizer_family(tok, hdr.path)
    texts = [t for t in calibration_texts if t]
    binary = _llama_tokenize(tools_dir)
    if not texts:
        _refuse(
            "Post-trim parity requires non-empty calibration text.", code="vocab_trim_parity_failed"
        )
    dst = Path(dst_gguf).expanduser()
    if hdr.path.resolve() == dst.resolve():
        _refuse("dst_gguf must differ from src_gguf for parity check.")
    size = len(tok.tokens)
    kept = [int(i) for i in keep_ids]
    if not kept or len(set(kept)) != len(kept) or not 0 <= min(kept) <= max(kept) < size:
        _refuse(f"keep_ids must be non-empty, unique, in [0, {size}).")
    new_id = {old: new for new, old in enumerate(kept)}
    kv: dict[str, tuple[int, Any]] = {}
    for key, old in tok.special_token_ids.items():
        if 0 <= old < size:
            if old not in new_id:
                _refuse(f"Required token {key}={old} omitted from keep_ids.")
            kv[key] = (hdr.kv_map[key].value_type, new_id[old])
    tokens = {tok.tokens[i] for i in kept}
    merges = [m for m in tok.merges if {*m.split(" ", 1), m.replace(" ", "", 1)} <= tokens]
    lists = {
        "tokens": (GGUF_VALUE_STRING, [tok.tokens[i] for i in kept]),
        "token_type": (GGUF_VALUE_SIGNED_32, [tok.token_types[i] for i in kept]),
        "scores": (GGUF_VALUE_FLOAT_32, [tok.scores[i] for i in kept] if tok.scores else []),
        "merges": (GGUF_VALUE_STRING, merges),
    }
    for name, values in lists.items():
        key = f"tokenizer.ggml.{name}"
        if key in hdr.kv_map:
            kv[key] = (GGUF_VALUE_ARRAY, values)
    stated = f"{kv_get(hdr, 'general.architecture')}.vocab_size"
    if stated in hdr.kv_map:
        kv[stated] = (hdr.kv_map[stated].value_type, len(kept))
    trimmed = [t for t in hdr.tensors if t.name in _VOCAB_TENSORS]
    if not trimmed:
        _refuse(f"No vocabulary tensors found in {hdr.path}.")
    for info in trimmed:
        if info.dims[-1] < size:
            _refuse(f"Vocab tensor {info.name!r} outer dim < {size}.")
    unchecked = dst.with_name(f".{dst.name}.unchecked")
    try:
        rewrite_gguf(hdr, unchecked, kv=kv, keep={t.name: {len(t.dims) - 1: kept} for t in trimmed})
        _verify_parity(hdr.path, unchecked, kept, texts, binary, tools_dir=tools_dir)
        unchecked.replace(dst)
    finally:
        unchecked.unlink(missing_ok=True)
    return VocabTrimResult(
        dst.resolve(),
        size,
        len(kept),
        len(tok.merges),
        len(merges),
        [t.name for t in trimmed],
        hdr.path.stat().st_size,
        dst.stat().st_size,
        "PASSED",
        family,
    )
