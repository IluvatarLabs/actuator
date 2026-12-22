# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The size of the GGUF file ``actuator export --gguf`` writes for one of ``llama-quantize``'s types,
worked out before it is written, from the model's own files, by llama.cpp's rules at the pinned
release (b11669, ``src/llama-quant`` C++ source).

Each tensor in the model's safetensors headers takes the type llama.cpp picks for it: a 1-D tensor
(a norm, a bias) stays 32-bit, as the converter writes it; a tensor llama.cpp does not quantize (an
expert router, the small Gemma ``altup``/``laurel`` tensors) keeps the converter's type; every
other tensor takes the type's own (``llama_ftype_get_default_type``), changed by
``llama_tensor_get_type_impl``'s rules for its role (the output layer, or the token embeddings that
share its weights, in ``q6_k``; half of the ``attn_v`` and ``ffn_down`` layers in ``q6_k`` for
``q4_k_m``; and the rest), then by ``tensor_type_fallback`` where its rows are not a whole number of
the type's blocks (a 896-wide row of ``Qwen/Qwen2.5-0.5B`` takes ``q5_0`` in place of ``q4_k``).
Each tensor's role is read from the name Hugging Face models give it (``v_proj``, ``down_proj``,
``lm_head``, ...), as llama.cpp's converter maps those names. Then the file's metadata: the
tokenizer's vocabulary, merges and chat template (``tokenizer.json``, ``tokenizer_config.json``)
and one entry per tensor.

Left out, as no export the app starts uses them: an importance matrix (``--imatrix``), and the
rules llama.cpp keeps for one architecture alone (Falcon, GLM-5, a 70B Llama's ``attn_v``).
Stdlib only.
"""

from __future__ import annotations

import json
import math
import re
import struct
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "BLOCKS",
    "MOSTLY",
    "SAFETENSORS_BITS",
    "ModelLayout",
    "gguf_bytes",
    "gguf_sizes",
    "load_layout",
    "tensors",
    "weight_totals",
]

BLOCKS = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "q4_0": (32, 18),
    "q4_1": (32, 20),
    "q5_0": (32, 22),
    "q5_1": (32, 24),
    "q8_0": (32, 34),
    "q2_k": (256, 84),
    "q3_k": (256, 110),
    "q4_k": (256, 144),
    "q5_k": (256, 176),
    "q6_k": (256, 210),
    "iq2_xxs": (256, 66),
    "iq2_xs": (256, 74),
    "iq3_xxs": (256, 98),
    "iq1_s": (256, 50),
    "iq4_nl": (32, 18),
    "iq3_s": (256, 110),
    "iq2_s": (256, 82),
    "iq4_xs": (256, 136),
    "iq1_m": (256, 56),
    "tq1_0": (256, 54),
    "tq2_0": (256, 66),
    "mxfp4": (32, 17),
    "q1_0": (128, 18),
    "q2_0": (64, 18),
}
"""Each ggml tensor type, in lower case: ``(weights per block, bytes per block)``, gguf-py's
``GGML_QUANT_SIZES`` at llama.cpp b11669 (``QK_K`` = 256)."""

MOSTLY = {
    "q1_0": "q1_0",
    "q2_0": "q2_0",
    "q4_0": "q4_0",
    "q4_1": "q4_1",
    "mxfp4_moe": "mxfp4",
    "q5_0": "q5_0",
    "q5_1": "q5_1",
    "iq2_xxs": "iq2_xxs",
    "iq2_xs": "iq2_xs",
    "iq2_s": "iq2_xs",
    "iq2_m": "iq2_s",
    "iq1_s": "iq1_s",
    "iq1_m": "iq1_m",
    "tq1_0": "tq1_0",
    "tq2_0": "tq2_0",
    "q2_k": "q2_k",
    "q2_k_s": "q2_k",
    "iq3_xxs": "iq3_xxs",
    "iq3_s": "iq3_s",
    "iq3_m": "iq3_s",
    "q3_k": "q3_k",
    "iq3_xs": "iq3_s",
    "q3_k_s": "q3_k",
    "q3_k_m": "q3_k",
    "q3_k_l": "q3_k",
    "iq4_nl": "iq4_nl",
    "iq4_xs": "iq4_xs",
    "q4_k": "q4_k",
    "q4_k_s": "q4_k",
    "q4_k_m": "q4_k",
    "q5_k": "q5_k",
    "q5_k_s": "q5_k",
    "q5_k_m": "q5_k",
    "q6_k": "q6_k",
    "q8_0": "q8_0",
    "f16": "f16",
    "bf16": "bf16",
    "f32": "f32",
}
"""The type each of ``llama-quantize``'s types gives a tensor before its rules
(``llama_ftype_get_default_type``); ``q3_k``, ``q4_k`` and ``q5_k`` are its names for the ``_m``
mixes (``quantize.GGUF_NOTES``)."""
_ALIAS = {"q3_k": "q3_k_m", "q4_k": "q4_k_m", "q5_k": "q5_k_m"}

SAFETENSORS_BITS = {
    "F64": 64,
    "F32": 32,
    "F16": 16,
    "BF16": 16,
    "I64": 64,
    "I32": 32,
    "I16": 16,
    "I8": 8,
    "U8": 8,
    "BOOL": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
}
_ROLES = (
    ("output", r"(?:^|\.)(?:lm_head|embed_out)\.weight$"),
    ("token_embd", r"(?:^|\.)(?:embed_tokens|wte|word_embeddings|tok_embeddings)\.weight$"),
    ("token_embd", r"(?:^|\.)embed_tokens_per_layer\.weight$"),
    ("attn_qkv", r"\.(?:qkv_proj|query_key_value|c_attn|wqkv|Wqkv)\.weight$"),
    ("attn_kv_b", r"\.kv_b_proj\.weight$"),
    ("attn_v", r"\.(?:v_proj|value)\.weight$"),
    ("attn_k", r"\.(?:k_proj|key)\.weight$"),
    ("attn_q", r"\.(?:q_proj|query)\.weight$"),
    ("attn_output", r"\.(?:self_attn|attention|attn)\.(?:o_proj|out_proj|dense|c_proj)\.weight$"),
    ("ffn_up", r"\.(?:up_proj|gate_up_proj|w3|fc1|c_fc)\.weight$"),
    ("ffn_gate", r"\.(?:gate_proj|w1)\.weight$"),
    ("ffn_down", r"\.(?:down_proj|w2|fc2)\.weight$"),
)
"""Each tensor role llama.cpp's ``src/llama-quant`` has a rule for (``tensor_get_category``), by
the names Hugging Face models give it, as the converter maps them
(``gguf-py/gguf/tensor_mapping.py``)."""
_KEPT = re.compile(
    r"(?:\.gate\.weight$|\.router\.|altup|laurel|per_layer_model_proj|position_embeddings|"
    r"token_type_embeddings|conv1d)"
)
"""Tensors llama.cpp does not quantize (``tensor_allows_quantization``): an expert router
(``ffn_gate_inp``), Gemma's small ``altup`` and ``laurel`` tensors and its per-layer projection,
position and token-type embeddings, a state-space model's convolution."""
_FULL_PRECISION = re.compile(
    r"(?:\.gate\.weight$|\.router\.|position_embeddings|token_type_embeddings|conv1d)"
)
"""Of those, the ones the converter itself writes in 32 bits (``prepare_tensors``)."""
_LAYER = re.compile(r"\.(?:layers|h|blocks|layer)\.(\d+)\.")
_ATTN_V = ("attn_v", "attn_qkv", "attn_kv_b")
_TWO_BIT_IQ = ("iq2_xxs", "iq2_xs", "iq1_s", "iq2_s", "iq2_m", "iq1_m")


_MAX_HEADER_BYTES = 100 * 1024 * 1024


def tensors(folder: Path) -> list[tuple[str, tuple[int, ...], str]] | None:
    """``(name, shape, dtype)`` of each tensor in ``folder``'s safetensors files, read from each
    file's header (its 8-byte length, then its JSON); ``None`` where there are none or one cannot
    be read."""
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        return None
    found: list[tuple[str, tuple[int, ...], str]] = []
    try:
        for file in files:
            with file.open("rb") as stream:
                raw_length = stream.read(8)
                if len(raw_length) < 8:
                    return None
                (length,) = struct.unpack("<Q", raw_length)
                if length > _MAX_HEADER_BYTES:
                    return None
                header = json.loads(stream.read(length))
            for name, tensor in header.items():
                if name != "__metadata__":
                    found.append((name, tuple(int(n) for n in tensor["shape"]), tensor["dtype"]))
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return None
    return found


_ROLE_PATTERNS = tuple((role, re.compile(pattern)) for role, pattern in _ROLES)


def _role(name: str) -> str:
    return next((role for role, pattern in _ROLE_PATTERNS if pattern.search(name)), "other")


def weight_totals(
    found: Sequence[tuple[str, tuple[int, ...], str]] | None,
) -> tuple[int, int] | None:
    """``(parameters, bytes)`` from parsed safetensors headers, or ``None`` where absent or an
    unknown dtype appears."""
    if found is None:
        return None
    total_params = 0
    total_bytes = 0
    for _, shape, dtype in found:
        bits = SAFETENSORS_BITS.get(dtype)
        if bits is None:
            return None
        n = math.prod(shape)
        total_params += n
        total_bytes += n * bits // 8
    return total_params, total_bytes


def _more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


def _picked(kind: str, role: str, at: dict[str, Any]) -> str:
    """``llama_tensor_get_type_impl`` for the type ``kind`` and a tensor of ``role``: ``at`` holds
    its ``layer`` and ``layers``, its place among the ``attn_v`` tensors (``v``, ``vs``), its rows'
    width (``cols``), whether the embeddings are ``tied`` to the output layer, the model's
    ``gqa`` and ``experts``, and whether it is an expert's (``expert``)."""
    t = MOSTLY[kind]
    i = at["layer"]
    n = at["layers"]
    gqa = at["gqa"]
    experts = at["experts"]
    if role == "output" or (at["tied"] and role == "token_embd"):
        if kind == "mxfp4_moe" or at["cols"] % BLOCKS[t][0]:
            t = "q8_0"
        elif kind in ("iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s", "iq2_s", "iq2_m", "iq1_m"):
            t = "q5_k"
        elif t != "q8_0":
            t = "q6_k"
    elif kind == "mxfp4_moe":
        t = "mxfp4" if at["expert"] else "q8_0"
    elif role == "token_embd":
        if kind in ("iq2_xxs", "iq2_xs", "iq1_s", "iq1_m"):
            t = "q2_k"
        elif kind in ("iq2_s", "iq2_m", "iq3_xxs"):
            t = "iq3_s"
        elif kind in ("tq1_0", "tq2_0", "q2_0"):
            t = "q4_k"
    elif kind in _TWO_BIT_IQ:
        bigger = "iq3_s" if kind in ("iq2_s", "iq2_m") else "q2_k"
        if role in _ATTN_V:
            t = "q4_k" if gqa >= 4 or experts >= 4 else bigger
        elif experts == 8 and role == "attn_k":
            t = "q4_k"
        elif role == "ffn_down":
            t = bigger if i < n // 8 else t
        elif role == "attn_output":
            if experts == 8:
                t = "q5_k"
            elif kind in ("iq1_s", "iq1_m"):
                t = "iq2_xxs"
            elif kind in ("iq2_s", "iq2_m"):
                t = "iq3_s"
    elif role in _ATTN_V:
        v = at["v"]
        vs = at["vs"]
        if kind == "q2_k":
            t = "q4_k" if gqa >= 4 else "q3_k"
        elif kind == "q2_k_s" and gqa >= 4:
            t = "q4_k"
        elif kind == "iq3_xxs":
            t = "q4_k" if gqa >= 4 else "iq3_s"
        elif (kind in ("iq3_xs", "iq3_s") and gqa >= 4) or kind == "iq3_m":
            t = "q4_k"
        elif kind == "q3_k_m":
            t = "q5_k" if v < 2 else "q4_k"
        elif kind == "q3_k_l" or (kind in ("iq4_nl", "iq4_xs") and gqa >= 4):
            t = "q5_k"
        elif kind in ("q4_k_m", "q5_k_m") and _more_bits(v, vs):
            t = "q6_k"
        elif kind == "q4_k_s" and v < 4:
            t = "q5_k"
        if experts == 8:
            t = "q8_0"
    elif role == "attn_k":
        if experts == 8:
            t = "q8_0"
        elif kind == "iq3_xs":
            t = "iq3_xxs"
        elif kind == "iq3_xxs":
            t = "iq2_s"
    elif role == "attn_q":
        if kind == "iq3_xs":
            t = "iq3_xxs"
        elif kind == "iq3_xxs":
            t = "iq2_s"
    elif role == "ffn_down":
        if kind == "q2_k":
            t = "q3_k"
        elif kind == "q2_k_s":
            t = "q4_k" if i < n // 8 else t
        elif kind == "iq3_xxs":
            t = "q4_k" if i < n // 8 else "q3_k"
        elif kind == "q3_k_m":
            t = "q5_k" if i < n // 16 else "q4_k"
        elif kind == "iq3_m" and (i < n // 8 or (experts == 8 and _more_bits(i, n))):
            t = "q4_k"
        elif kind == "q3_k_l":
            t = "q5_k"
        elif kind == "q4_k_m":
            t = "q6_k" if _more_bits(i, n) else t
        elif i < n // 8 and kind in ("iq4_nl", "iq4_xs"):
            t = "q5_k"
        elif kind == "q5_k_m" and _more_bits(i, n):
            t = "q6_k"
        elif kind == "q4_k_s" and i < n // 8:
            t = "q5_k"
    elif role == "attn_output":
        if experts == 8:
            if kind in (
                "q2_k",
                "iq3_xs",
                "iq3_xxs",
                "q3_k_s",
                "q3_k_m",
                "iq4_nl",
                "q4_k_s",
                "q4_k_m",
                "iq3_s",
                "iq3_m",
                "iq4_xs",
            ):
                t = "q5_k"
        elif kind == "q2_k":
            t = "q3_k"
        elif kind == "iq3_xxs":
            t = "iq3_s"
        elif kind in ("q3_k_m", "iq3_m"):
            t = "q4_k"
        elif kind == "q3_k_l":
            t = "q5_k"
    elif role in ("ffn_gate", "ffn_up") and kind == "iq3_xs" and n // 8 <= i < 7 * n // 8:
        t = "iq3_xxs"
    return t


def _fallback(t: str, cols: int) -> str:
    """``tensor_type_fallback``: a type whose blocks do not divide the rows' width falls back to
    one whose do, else to 16 bits."""
    if cols % BLOCKS[t][0] == 0:
        return t
    if t in ("iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs"):
        back = "iq4_nl"
    elif t in ("q2_0", "q2_k", "q3_k", "tq1_0", "tq2_0"):
        back = "q4_0"
    else:
        back = {"q4_k": "q5_0", "q5_k": "q5_1", "q6_k": "q8_0"}.get(t, t)
    return back if cols % BLOCKS[back][0] == 0 else "f16"


def _config(folder: Path) -> dict[str, Any]:
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(config, dict):
        return {}
    text = config.get("text_config")
    return {**config, **text} if isinstance(text, dict) else config


def _string(text: str) -> int:
    """A GGUF string's bytes: its 8-byte length, then its UTF-8."""
    return 8 + len(text.encode("utf-8"))


_METADATA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.model",
)
_metadata_kept: dict[tuple[Any, ...], int] = {}
_metadata_lock = threading.Lock()


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_mtime_ns, found.st_size


def _metadata(folders: list[Path], vocab_size: int, listed: list[str]) -> int:
    """:func:`_metadata_bytes`, kept for the files it read as they are now: the Export page asks
    for every type's size at once, and the tokenizer is the same for each (reading and counting a
    large one each time took seconds per type)."""
    key = (
        tuple((str(f), tuple(_stamp(f / name) for name in _METADATA_FILES)) for f in folders),
        vocab_size,
        tuple(listed),
    )
    with _metadata_lock:
        kept = _metadata_kept.get(key)
    if kept is None:
        kept = _metadata_bytes(folders, vocab_size, listed)
        with _metadata_lock:
            if len(_metadata_kept) >= 16:
                _metadata_kept.clear()
            _metadata_kept[key] = kept
    return kept


def _metadata_bytes(folders: list[Path], vocab_size: int, listed: list[str]) -> int:
    """The file's bytes before its tensors: the tokenizer's tokens (one string each, padded with
    llama.cpp's ``[PAD<id>]`` up to the model's vocabulary size), their types and, for a
    SentencePiece tokenizer, their scores; its merges; its chat template; and one entry per
    tensor (its name, shape, type and offset), from the first of ``folders`` that holds a
    ``tokenizer.json``. 0 where none does."""
    for folder in folders:
        try:
            tokenizer = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        model = tokenizer.get("model") or {}
        raw = model.get("vocab") or {}
        ids: dict[int, str] = (
            {int(i): str(t) for t, i in raw.items()}
            if isinstance(raw, dict)
            else {i: str(entry[0]) for i, entry in enumerate(raw)}
        )
        for added in tokenizer.get("added_tokens") or ():
            ids[int(added["id"])] = str(added["content"])
        count = max(vocab_size, max(ids, default=-1) + 1)
        size = sum(_string(ids.get(i, f"[PAD{i}]")) for i in range(count)) + 4 * count
        if model.get("type") == "Unigram" or (folder / "tokenizer.model").is_file():
            size += 4 * count  # scores
        merges = model.get("merges") or ()
        size += sum(_string(m if isinstance(m, str) else " ".join(m)) for m in merges)
        template = ""
        try:
            settings = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
            template = settings.get("chat_template") or ""
        except (OSError, ValueError, AttributeError):
            pass
        if not isinstance(template, str):
            template = ""
        if not template and (folder / "chat_template.jinja").is_file():
            template = (folder / "chat_template.jinja").read_text(encoding="utf-8")
        size += _string(template)
        # one entry per tensor: its name (about as long as llama.cpp's), dimensions, type, offset
        size += sum(_string(name) + 4 + 8 * 2 + 4 + 8 for name in listed)
        return size + 4096  # the header and the rest of the model's settings
    return 0


@dataclass(frozen=True)
class ModelLayout:
    """Parsed safetensors header layout for one model directory, reused to compute parameter
    totals and all GGUF quant-type byte estimates in a single pass."""

    folder: Path
    tensors: tuple[tuple[str, tuple[int, ...], str], ...]
    parameters: tuple[int, int] | None

    def gguf_sizes(self, kinds: Sequence[str], *, tokenizer: Path | None = None) -> dict[str, int]:
        """Byte sizes of the GGUF files for every type in ``kinds`` in a single pass: reads
        ``config.json`` once, classifies each tensor once, and reads/stats tokenizer metadata
        once."""
        if not kinds:
            return {}
        kept = self.tensors
        config = _config(self.folder)
        heads = config.get("num_attention_heads") or 0
        gqa = heads // (config.get("num_key_value_heads") or heads) if heads else 1
        experts = next(
            (
                int(config[key])
                for key in ("num_local_experts", "num_experts", "n_routed_experts")
                if isinstance(config.get(key), int)
            ),
            0,
        )
        layer_by_name: dict[str, int] = {}
        roles: dict[str, str] = {}
        for name, *_ in kept:
            if name not in roles:
                roles[name] = _role(name)
                match = _LAYER.search(name)
                if match is not None:
                    layer_by_name[name] = int(match.group(1))
        layers = set(layer_by_name.values())
        n_layers = int(config.get("num_hidden_layers") or (max(layers) + 1 if layers else 1))
        tied = not any(role == "output" for role in roles.values())
        v_names = sorted(
            (name for name, role in roles.items() if role in _ATTN_V),
            key=lambda name: (layer_by_name.get(name, -1), name),
        )
        v_index = {name: index for index, name in enumerate(v_names)}
        n_vs = len(v_names)

        fixed_bytes = 0
        variable_elements = 0
        variable: list[tuple[int, str, int, dict[str, Any]]] = []
        for name, shape, dtype in kept:
            elements = math.prod(shape)
            if len(shape) < 2 or name.endswith("norm.weight") or _FULL_PRECISION.search(name):
                fixed_bytes += elements * 4  # f32: (1, 4)
            elif _KEPT.search(name) or not name.endswith("weight"):
                fixed_bytes += elements * 2  # bf16/f16: (1, 2)
            else:
                variable_elements += elements
                cols = shape[-1]
                variable.append(
                    (
                        elements,
                        roles[name],
                        cols,
                        {
                            "layer": layer_by_name.get(name, 0),
                            "layers": n_layers,
                            "v": v_index.get(name, 0),
                            "vs": n_vs,
                            "cols": cols,
                            "tied": tied,
                            "gqa": gqa,
                            "experts": experts,
                            "expert": ".experts." in name or name.endswith(".experts.down_proj"),
                        },
                    )
                )

        folders = [tokenizer, self.folder] if tokenizer is not None else [self.folder]
        vocab = config.get("vocab_size") if isinstance(config.get("vocab_size"), int) else 0
        meta_bytes = _metadata(folders, vocab, [name for name, *_ in kept])

        computed: dict[str, int] = {}
        result: dict[str, int] = {}
        for raw_kind in kinds:
            kind = _ALIAS.get(raw_kind, raw_kind)
            total_with_meta = computed.get(kind)
            if total_with_meta is None:
                mostly = MOSTLY[kind]
                mostly_block, mostly_size = BLOCKS[mostly]
                if mostly_block == 1:
                    total = fixed_bytes + variable_elements * mostly_size
                else:
                    total = fixed_bytes
                    for elements, role, cols, at in variable:
                        t = _fallback(_picked(kind, role, at), cols)
                        block, size = BLOCKS[t]
                        total += math.ceil(elements / block) * size
                total_with_meta = total + meta_bytes
                computed[kind] = total_with_meta
            result[raw_kind] = total_with_meta
        return result


def load_layout(weights: Path) -> ModelLayout | None:
    """Read ``weights``'s safetensors headers once into a reusable :class:`ModelLayout`, or
    ``None`` where there are none or one cannot be read."""
    found = tensors(weights)
    if found is None:
        return None
    return ModelLayout(folder=weights, tensors=tuple(found), parameters=weight_totals(found))


def gguf_sizes(
    weights: Path, kinds: Sequence[str], *, tokenizer: Path | None = None
) -> dict[str, int] | None:
    """The bytes of each GGUF file in ``kinds`` for ``weights``, worked out in a single pass
    over its safetensors headers, ``config.json``, and tokenizer metadata; ``None`` where its
    headers cannot be read."""
    layout = load_layout(weights)
    if layout is None:
        return None
    return layout.gguf_sizes(kinds, tokenizer=tokenizer)


def gguf_bytes(weights: Path, kind: str, *, tokenizer: Path | None = None) -> int | None:
    """The bytes of the GGUF file of ``kind`` (one of ``llama-quantize``'s types) for the model
    whose weights are in ``weights`` (its safetensors files and ``config.json``), with the
    tokenizer in ``tokenizer`` (a run's adapter folder holds the run's own) else in ``weights``;
    ``None`` where its headers cannot be read."""
    sizes = gguf_sizes(weights, (kind,), tokenizer=tokenizer)
    return None if sizes is None else sizes[kind]
