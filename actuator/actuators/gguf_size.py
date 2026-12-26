"""Pre-export GGUF file size estimation from safetensors headers (Apache-2.0, zero torch)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.actuators.dynamic_gguf import _SIZE_RULES, _fitting_type, tensor_type
from actuator.compress._gguf_io import tensor_nbytes
from actuator.errors import ActuatorRefusal
from actuator.io.checkpoints import SAFETENSORS_DTYPE_BITS, read_safetensors_header
from actuator.recipes.traits import _read_json_dict, text_config

TensorSpec = tuple[str, tuple[int, ...], str]
_MIX_RULES: Mapping[str, Mapping[str, Any]] = _SIZE_RULES["mix_rules"]
_EMBED_OVERRIDE: Mapping[str, str] = _SIZE_RULES["embed_override"]
_IQ_V_MOE = frozenset(_SIZE_RULES["iq_v_moe"])
_MOE_O_Q5K = frozenset(_SIZE_RULES["moe_o_q5k"])
_MOE_KEYS: Sequence[str] = _SIZE_RULES["moe_keys"]
_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|blk)\.(\d+)\.")
_FIXED_RE = re.compile(_SIZE_RULES["size_fixed"], re.IGNORECASE)
_EXPERT_RE = re.compile(r"(?:^|\.)experts\.", re.IGNORECASE)
_ROLE_RES = tuple((r, re.compile(p, re.IGNORECASE)) for r, p in _SIZE_RULES["size_roles"])
_UNIFORM = frozenset({"f16", "bf16", "f32", "q8_0", "q6_k"})
_KIND_ALIASES = {"q3_k": "q3_k_m", "q4_k": "q4_k_m", "q5_k": "q5_k_m"}


def _raw_nbytes(shape: tuple[int, ...], dtype: str) -> int:
    return math.ceil(math.prod(shape) * SAFETENSORS_DTYPE_BITS.get(dtype, 16) / 8)


def _confined(path: Path, root_real: Path) -> bool:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return False
    if not resolved.is_file():
        return False
    if not path.is_symlink():
        return resolved.is_relative_to(root_real)
    blobs = root_real.parents[1] / "blobs"
    return root_real.parent.name == "snapshots" and resolved.parent == blobs


def tensors(directory: Path) -> list[TensorSpec] | None:
    """Read ``(name, shape, dtype)`` from safetensors headers in ``directory``, or None on error."""
    root = directory.expanduser()
    if not root.is_dir() or root.is_symlink():
        return None
    root_real = root.resolve()
    index = root / "model.safetensors.index.json"
    single = root / "model.safetensors"
    if index.is_file():
        doc = _read_json_dict(index) if _confined(index, root_real) else None
        wmap = doc.get("weight_map") if isinstance(doc, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            return None
        names = list(dict.fromkeys(wmap.values()))
        if any(
            not isinstance(r, str)
            or not r
            or "\\" in r
            or Path(r).is_absolute()
            or ".." in Path(r).parts
            for r in names
        ):
            return None
        files = [root / r for r in names if (root / r).exists() or (root / r).is_symlink()]
    elif single.exists() or single.is_symlink():
        files = [single]
    else:
        files = sorted(p for p in root.glob("*.safetensors") if p.exists() or p.is_symlink())
    if not files or not all(_confined(p, root_real) for p in files):
        return None
    found: dict[str, TensorSpec] = {}
    try:
        for shard in files:
            for name, info in read_safetensors_header(shard).tensors.items():
                found.setdefault(name, (name, info.shape, info.dtype))
    except ActuatorRefusal:
        return None
    return list(found.values()) or None


def _boost(mode: str, layer: int | None, n_layers: int) -> bool:
    if not mode or layer is None or n_layers <= 0:
        return False
    eighth = n_layers // 8
    edge = layer < eighth or layer >= n_layers - eighth
    checks = {
        "first2": layer < 2,
        "first4": layer < 4,
        "even": layer % 2 == 0,
        "edge": edge,
        "more": edge or (layer - eighth) % 3 == 2,
        "eighth": layer < eighth,
    }
    return checks.get(mode, layer < n_layers // 16)


def _header_overhead(specs: Sequence[TensorSpec], tokenizer: Path | None) -> int:
    doc = _read_json_dict(tokenizer / "tokenizer.json") if tokenizer else None
    if not doc:
        return 0
    model = doc.get("model") if isinstance(doc.get("model"), dict) else {}
    vocab = model.get("vocab")
    toks = (
        list(vocab)
        if isinstance(vocab, dict)
        else [x[0] for x in (vocab or ()) if isinstance(x, list) and x]
    )
    toks += [e.get("content") for e in doc.get("added_tokens") or () if isinstance(e, dict)]
    merges = (" ".join(m) if isinstance(m, list) else m for m in model.get("merges") or ())
    tpl = (_read_json_dict(tokenizer / "tokenizer_config.json") or {}).get("chat_template")
    return (
        4104
        + sum(40 + len(n.encode("utf-8")) for n, _, _ in specs)
        + sum(len(t.encode("utf-8")) + 12 for t in dict.fromkeys(toks) if isinstance(t, str))
        + sum(len(m.encode("utf-8")) + 8 for m in merges if isinstance(m, str))
        + (len(tpl.encode("utf-8")) if isinstance(tpl, str) else 0)
    )


def _pick_type(
    kind: str,
    rule: Mapping[str, Any] | None,
    base: str,
    head_t: str,
    role: str,
    expert: bool,
    layer: int | None,
    *,
    is_moe: bool,
    has_head: bool,
    n_layers: int,
) -> str:
    if role == "fixed":
        return "f32"
    if kind in ("f16", "bf16", "f32", "q8_0"):
        return kind
    if kind == "mxfp4_moe":
        return "mxfp4" if expert else "q8_0"
    if is_moe and role in ("k", "v"):
        return "q4_k" if kind in _IQ_V_MOE else "q8_0"
    if kind == "q6_k":
        return "q6_k"
    if is_moe and role == "o" and kind in _MOE_O_Q5K:
        return "q5_k"
    if is_moe and role == "o" and kind == "q3_k_l":
        return "q3_k"
    if is_moe and role == "down" and kind == "iq3_m":
        return "q4_k" if _boost("more", layer, n_layers) else "iq3_s"
    if role == "head":
        return head_t
    if role == "embed":
        return _EMBED_OVERRIDE.get(kind, base) if has_head else head_t
    spec = rule.get("qk" if role in ("q", "k") else role) if rule else None
    if isinstance(spec, str):
        return spec
    if not spec:
        return base
    return (spec[1] if spec[1] and _boost(spec[0], layer, n_layers) else spec[2]) or base


@dataclass(frozen=True)
class ModelLayout:
    """Safetensors layout of a local HF checkpoint for pre-export size estimation."""

    specs: tuple[TensorSpec, ...]
    n_layers: int
    is_moe: bool = False

    @property
    def parameters(self) -> tuple[int, int] | None:
        if not self.specs:
            return None
        count = sum(math.prod(s) for _, s, _ in self.specs if s)
        return count, sum(_raw_nbytes(s, d) for _, s, d in self.specs if s)

    def gguf_sizes(self, kinds: Sequence[str], *, tokenizer: Path | None = None) -> dict[str, int]:
        parsed = []
        for name, shape, dtype in self.specs:
            if not shape or not math.prod(shape):
                continue
            if len(shape) <= 1 or _FIXED_RE.search(name):
                role = "fixed"
            elif not name.endswith(".weight"):
                role = "raw"
            else:
                role = next((r for r, p in _ROLE_RES if p.search(name)), "")
            m = _LAYER_RE.search(name)
            parsed.append(
                (shape, dtype, role, bool(_EXPERT_RE.search(name)), int(m[1]) if m else None)
            )
        has_head = any(item[2] == "head" for item in parsed)
        overhead = _header_overhead(self.specs, tokenizer)
        out: dict[str, int] = {}
        for raw_kind in kinds:
            raw = str(raw_kind).strip().lower()
            kind = _KIND_ALIASES.get(raw, raw)
            rule = _MIX_RULES.get(kind)
            base = rule["base"] if rule else (kind if kind in _UNIFORM else tensor_type(kind))
            head_t = rule["head"] if rule else "q6_k"
            total = overhead
            for shape, dtype, role, expert, layer in parsed:
                if role == "raw":
                    total += _raw_nbytes(shape, dtype)
                    continue
                chosen = _pick_type(
                    kind,
                    rule,
                    base,
                    head_t,
                    role,
                    expert,
                    layer,
                    is_moe=self.is_moe,
                    has_head=has_head,
                    n_layers=self.n_layers,
                )
                total += tensor_nbytes(shape[::-1], _fitting_type(int(shape[-1]), chosen))
            out[raw] = total
        return out


def load_layout(folder: Path) -> ModelLayout | None:
    """Load tensor shapes/dtypes from ``folder``, returning None if unreadable or unsafe."""
    found = tensors(folder)
    if not found:
        return None
    cfg = text_config(_read_json_dict(folder / "config.json") or {})
    stated = cfg.get("num_hidden_layers")
    layers = [int(m[1]) for m in (_LAYER_RE.search(n) for n, _, _ in found) if m]
    n_layers = stated if type(stated) is int and stated > 0 else (max(layers) + 1 if layers else 0)
    experts = max((cfg[k] for k in _MOE_KEYS if type(cfg.get(k)) is int and cfg[k] > 0), default=0)
    return ModelLayout(tuple(found), n_layers, is_moe=experts > 1)
