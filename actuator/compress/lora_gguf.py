"""Write a PEFT LoRA adapter as the GGUF file ``llama-server --lora`` takes, without its base model."""

from __future__ import annotations

import functools
import itertools
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from actuator.compress._gguf_contracts import (
    FusedSliceSpec,
    GgufBaseManifest,
    read_gguf_base_manifest,
    resolve_gguf_shard_paths,
)
from actuator.compress._gguf_io import (
    GGML_TYPE_BY_NAME,
    GGUF_VALUE_FLOAT_32,
    GGUF_VALUE_STRING,
    GGUF_VALUE_UNSIGNED_64,
    GGUFHeader,
    kv_entry,
    kv_get,
    read_gguf_header,
    write_gguf_atomic,
)
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import (
    load_lora_tensors,
    match_lora_pattern,
    parse_lora_key,
    resolve_lora_scale,
    strip_peft_prefix,
)
from actuator.recipes.schema.fields import setting
from actuator.recipes.schema.options import File, Options, one_of
from actuator.recipes.traits import _read_json_dict

LORA_GGUF_DTYPES = ("q8_0", "f16", "bf16", "f32")


class LoraGgufOptions(Options):
    """Options for direct PEFT LoRA to llama.cpp ``--lora`` GGUF export."""

    base_gguf: File = setting(None, "Base GGUF file used to check architecture and tensor shapes.")
    lora_dtype: one_of(*LORA_GGUF_DTYPES) = setting(
        "q8_0", "Tensor precision for the exported LoRA GGUF."
    )
    export_anyway: bool = setting(False, "Go on with a model that its check held back.")


_Q8_BLOCK = 32
_REORDERS_VALUES = {"qwen4exp", "qwen35", "qwen35moe"}
_TOKENS = "token_embd.weight"
_OUTSIDE_LAYERS = {
    "embed_tokens": _TOKENS,
    "language_model.embed_tokens": _TOKENS,
    "transformer.wte": _TOKENS,
    "lm_head": "output.weight",
    "output": "output.weight",
}
_HF_MODEL_TYPE_TO_GGUF_ARCH = {
    "mistral": "llama",
    "mixtral": "llama",
    "qwen2_moe": "qwen2moe",
    "qwen3_moe": "qwen3moe",
    "qwen3_next": "qwen3next",
    "qwen4_moe": "qwen4exp",
    "qwen4_exp": "qwen4exp",
    "qwen4_exp_text": "qwen4exp",
    "gemma3_text": "gemma3",
    "phi": "phi2",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "deepseek_v41": "deepseek41",
    "cohere": "command-r",
    "gpt_oss": "gpt-oss",
    "glm4_moe": "glm4moe",
    "granitemoehybrid": "granitehybrid",
}
_IN_LAYER = {
    "self_attn.qkv_proj": "attn_qkv.weight",
    "self_attn.q_a_proj": "attn_q_a.weight",
    "self_attn.q_b_proj": "attn_q_b.weight",
    "self_attn.kv_a_proj_with_mqa": "attn_kv_a_mqa.weight",
    "self_attn.kv_b_proj": "attn_kv_b.weight",
    "mlp.gate_up_proj": "ffn_gate_up.weight",
    "block_sparse_moe.gate": "ffn_gate_inp.weight",
}
_EXPERT_PARTS = {
    "gate_proj": "ffn_gate",
    "w1": "ffn_gate",
    "up_proj": "ffn_up",
    "w3": "ffn_up",
    "down_proj": "ffn_down",
    "w2": "ffn_down",
    "gate_up_proj": "ffn_gate_up",
}
_EXPERT_PARAMETERS = ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
_LAYER = re.compile(r"(?:(?:model|language_model|transformer)\.)*(?:layers|h)\.(\d+)\.(.+)")
_EXPERT = re.compile(r"(?:mlp|block_sparse_moe|feed_forward)\.experts\.(?:(\d+)\.)?([^.]+)")
_ONE_EXPERT = re.compile(r"(blk\.\d+\.ffn_\w+)\.(\d+)\.weight")


def _refuse(msg: str, code: str = "incompatible_block") -> NoReturn:
    raise ActuatorRefusal(msg, code=code)


def _norm(name: str) -> str:
    return strip_peft_prefix(name).removesuffix(".weight")


@functools.cache
def _in_layer() -> dict[str, str]:
    from actuator.adapters.trl.fastpath import gguf_archs as archs

    names = dict(_IN_LAYER)
    named = [*archs._LAYER.items(), *((k, (v,)) for k, v in archs._DEEPSEEK41_LAYER.items())]
    for tensor, weights in named:
        for weight in weights:
            names.setdefault(weight.removesuffix(".weight"), tensor)
    return names


def _encode(values: Any, kind: str) -> tuple[tuple[int, ...], int, bytes]:
    import numpy as np

    values = np.ascontiguousarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        _refuse("Refusing to export LoRA tensor with NaN/Inf.", code="runtime_failed")
    if kind == "q8_0" and values.shape[-1] % _Q8_BLOCK:
        kind = "f16"
    dims = values.shape[::-1]
    if kind == "q8_0":
        blocks = values.reshape(-1, _Q8_BLOCK)
        scale = (np.abs(blocks).max(axis=1) / np.float32(127.0)).astype("<f2")
        step = scale.astype(np.float32)
        inv = np.divide(1.0, step, out=np.zeros_like(step), where=step != 0.0)
        packed = np.empty(len(blocks), dtype=[("scale", "<f2"), ("values", "i1", (_Q8_BLOCK,))])
        packed["scale"] = scale
        packed["values"] = np.rint(blocks * inv[:, None]).clip(-127, 127)
        values = packed
    elif kind == "f16":
        values = values.astype("<f2")
    elif kind == "bf16":
        bits = values.view("<u4")
        values = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return dims, GGML_TYPE_BY_NAME[kind].type_id, values.tobytes()


class _ValueHeads(NamedTuple):
    keys: int
    per_key: int
    key_size: int
    value_size: int


@dataclass
class _Base:
    arch: str = ""
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    heads: _ValueHeads | None = None
    q_heads: Any = None
    kv_heads: Any = None

    @classmethod
    def read(cls, path: str | Path | None) -> _Base:
        base = cls()
        if path is None:
            return base
        shards = resolve_gguf_shard_paths(path)
        if not shards:
            _refuse(f"Base GGUF not found at {path}.")
        grouped: list[int] = []
        for hdr in map(read_gguf_header, shards):
            base.shapes |= {t.name: t.dims for t in hdr.tensors}
            arch = kv_get(hdr, "general.architecture")
            if arch:
                base.arch = base.arch or arch
                base.heads = base.heads or cls._value_heads(hdr, arch)
                if base.q_heads is None:
                    base.q_heads = kv_get(hdr, f"{arch}.attention.head_count")
                if base.kv_heads is None:
                    base.kv_heads = kv_get(hdr, f"{arch}.attention.head_count_kv")
                keys = ("output_lora_rank", "output_group_count")
                grouped = grouped or [kv_get(hdr, f"{arch}.attention.{k}", 0) for k in keys]
        if grouped and grouped[0] > 0 and grouped[1] > 1:
            for name, dims in base.shapes.items():
                if name.endswith(".attn_output_a.weight") and dims[1:] == (
                    grouped[0] * grouped[1],
                ):
                    base.shapes[name] = (dims[0], *grouped)
        return base

    @staticmethod
    def _value_heads(hdr: GGUFHeader, arch: str) -> _ValueHeads | None:
        if arch not in _REORDERS_VALUES:
            return None
        names = ("group_count", "time_step_rank", "state_size", "inner_size")
        found = [kv_get(hdr, f"{arch}.ssm.{n}", 0) for n in names]
        keys, values, key_size, inner = found
        if min(found) < 1 or values <= keys or values % keys or inner % values:
            return None
        return _ValueHeads(keys, values // keys, key_size, inner // values)


@dataclass
class _Factors:
    a: Any = None
    b: Any = None
    embedding: bool = False
    parameter: bool = False


def _read_hf_heads(config: Mapping[str, Any]) -> tuple[Any, Any]:
    raw = str(config.get("base_model_name_or_path") or "").strip()
    if not raw:
        return None, None
    local = Path(raw).expanduser() / "config.json"
    cfg = _read_json_dict(local)
    if cfg is None and not local.parent.exists():
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(raw, "config.json")
            if isinstance(cached, str):
                cfg = _read_json_dict(Path(cached))
        except Exception:
            cfg = None
    if not cfg:
        return None, None
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    q = text.get("num_attention_heads") or cfg.get("num_attention_heads")
    kv = text.get("num_key_value_heads") or cfg.get("num_key_value_heads") or q
    return q, kv


def _permute_qk_rows(values: Any, heads: int) -> Any:
    """Permute HF split-half RoPE Q/K rows into llama.cpp's interleaved order along axis 0."""
    if heads < 1 or values.shape[0] % (2 * heads):
        _refuse(
            f"Cannot apply interleaved-RoPE Q/K permutation: {values.shape[0]} rows "
            f"is not divisible by 2 * {heads}."
        )
    head_half = values.shape[0] // heads // 2
    return (
        values.reshape(heads, 2, head_half, *values.shape[1:]).swapaxes(1, 2).reshape(values.shape)
    )


class _LoraWriter:
    """Gathers an adapter's factors under the names and shapes of the base's own tensors."""

    def __init__(
        self,
        config: Mapping[str, Any],
        base: _Base,
        manifest: GgufBaseManifest | None,
        *,
        arch: str = "",
    ) -> None:
        self.config = config
        self.base = base
        self.manifest = manifest or GgufBaseManifest()
        self.arch = (arch or self.manifest.architecture or self.base.arch or "").strip().lower()
        hf_q, hf_kv = (None, None) if self.base.q_heads is not None else _read_hf_heads(config)
        self.q_heads = self.base.q_heads if self.base.q_heads is not None else hf_q
        self.kv_heads = (
            self.base.kv_heads
            if self.base.kv_heads is not None
            else (hf_kv if hf_kv is not None else self.q_heads)
        )
        self.alpha = float(config.get("lora_alpha", config.get("r", 16))) or 1.0
        self.transposed = {_TOKENS, *self.manifest.transposed_lora_a}
        self.out: dict[str, tuple[Any, Any]] = {}

    def gguf_name(self, module: str) -> str | None:
        name = _norm(module)
        bare = name.removeprefix("model.")
        for spelled in (module, name, bare, f"model.{bare}"):
            for key in (spelled, f"{spelled}.weight"):
                found = self.manifest.hf_to_gguf.get(key)
                if found:
                    return found
        if bare in _OUTSIDE_LAYERS:
            return _OUTSIDE_LAYERS[bare]
        layer = _LAYER.fullmatch(name)
        if layer is None:
            return None
        inside = _in_layer().get(layer[2])
        if inside:
            return f"blk.{layer[1]}.{inside}"
        expert = _EXPERT.fullmatch(layer[2])
        if expert is None or expert[2] not in _EXPERT_PARTS:
            return None
        suffix = f".{expert[1]}" if expert[1] else "_exps"
        return f"blk.{layer[1]}.{_EXPERT_PARTS[expert[2]]}{suffix}.weight"

    def read(self, tensors: Mapping[str, Any]) -> dict[str, _Factors]:
        nested: dict[str, dict[int, _Factors]] = defaultdict(lambda: defaultdict(_Factors))
        for key, tensor in tensors.items():
            name = strip_peft_prefix(key)
            if "lora_magnitude_vector" in name:
                _refuse(f"DoRA tensor {key!r} unsupported.")
            parsed = parse_lora_key(name)
            if parsed is None:
                if ".base_layer" not in name:
                    _refuse(f"Unexpected non-LoRA tensor {key!r}.")
                continue
            module, side, embedding = parsed
            module, *wrappers = _norm(module).split(".base_layer")
            factors = nested[module][len(wrappers)]
            if getattr(factors, side.lower()) is not None:
                _refuse(f"Duplicate LoRA {side} for {module!r}.")
            setattr(factors, side.lower(), tensor)
            factors.embedding |= embedding
        found: dict[str, _Factors] = {}
        for module, depths in nested.items():
            if any(f.a is None or f.b is None for f in depths.values()):
                _refuse(f"Incomplete LoRA pair for {module!r}.")
            names = self._parameters(module, depths)
            for depth, factors in depths.items():
                name = f"{module}.{names[depth]}" if names else module
                if name in found:
                    _refuse(f"Duplicate ParamWrapper target {name!r}.")
                factors.parameter = bool(names)
                found[name] = factors
        if not found:
            _refuse("Adapter contains no LoRA pairs.")
        return found

    def _parameters(self, module: str, depths: Mapping[int, _Factors]) -> list[str]:
        asked = [strip_peft_prefix(p) for p in self.config.get("target_parameters") or ()]
        split = [path.rpartition(".") for path in asked]
        own = [n for parent, dot, n in split if dot and f".{module}".endswith(f".{parent}")]
        names = list(dict.fromkeys(own or [p for p in asked if "." not in p]))
        mapped = {n: self.gguf_name(f"{module}.{n}") for n in names}
        deepest = max(depths)
        if deepest == 0 and (self.gguf_name(module) or not any(mapped.values())):
            return []
        shapes = self.base.shapes
        real = [n for n in names if mapped[n] and (not shapes or mapped[n] in shapes)]
        if len(names) > len(depths) and len(real) >= len(depths):
            names = real
        if len(names) <= deepest:
            _refuse(f"ParamWrapper target_parameters insufficient for {module!r}.")
        names = names[: deepest + 1]
        rank = {n: i for i, n in enumerate(_EXPERT_PARAMETERS)}
        built = sorted(names, key=lambda n: (rank.get(n, len(rank)), n), reverse=True)
        experts = ".experts." in f".{module}." and set(names) <= set(rank)
        orders = [built, names[::-1]] if experts else [names[::-1], built]

        def fits(order: Sequence[str]) -> bool:
            for depth, f in depths.items():
                dims = shapes.get(mapped[order[depth]] or "", ())
                if len(dims) > 1 and f.a.ndim == 2 and (f.a.shape[-1], f.b.shape[0]) != dims[:2]:
                    return False
            return True

        return next(filter(fits, orders), orders[0])

    def _scaled(self, module: str, factors: _Factors, rank: int, stored_rank: int) -> Any:
        import numpy as np

        scale = resolve_lora_scale(module, self.config, rank, strict_rank=True)[2]
        return factors.b * np.float32(scale * stored_rank / self.alpha)

    def _qk_head_count(self, *, is_k: bool, layer: int) -> int:
        raw = self.kv_heads if (is_k and self.kv_heads is not None) else self.q_heads
        if isinstance(raw, (list, tuple)):
            if not raw:
                return 0
            raw = raw[layer] if 0 <= layer < len(raw) else raw[0]
        return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else 0

    def _reorder(self, module: str, factors: _Factors) -> None:
        import numpy as np

        from actuator.adapters.trl.fastpath.gguf_archs import INTERLEAVED_ROPE_ARCHS

        if self.arch in INTERLEAVED_ROPE_ARCHS:
            name = self.gguf_name(module) or ""
            is_q = (
                module == "self_attn.q_proj"
                or module.endswith(".self_attn.q_proj")
                or name.endswith(".attn_q.weight")
            )
            is_k = (
                module == "self_attn.k_proj"
                or module.endswith(".self_attn.k_proj")
                or name.endswith(".attn_k.weight")
            )
            if is_q or is_k:
                layer_match = _LAYER.fullmatch(module)
                layer = int(layer_match[1]) if layer_match else 0
                heads = self._qk_head_count(is_k=is_k, layer=layer)
                if heads < 1:
                    _refuse(
                        f"Interleaved-RoPE architecture {self.arch!r} requires attention head "
                        "counts to permute q_proj/k_proj LoRA rows; pass --base-gguf or ensure "
                        "the base model's config.json is available."
                    )
                factors.b = _permute_qk_rows(factors.b, heads)
        _, linear, part = module.rpartition(".linear_attn.")
        heads = self.base.heads
        if not linear or heads is None:
            return

        def moved(vals: Any, size: int) -> Any:
            if len(vals) != heads.keys * heads.per_key * size:
                return vals
            return (
                vals.reshape(heads.keys, heads.per_key, size, -1).swapaxes(0, 1).reshape(vals.shape)
            )

        if part == "in_proj_qkv":
            rest = 2 * heads.keys * heads.key_size
            factors.b = np.concatenate(
                [factors.b[:rest], moved(factors.b[rest:], heads.value_size)]
            )
        elif part == "in_proj_z":
            factors.b = moved(factors.b, heads.value_size)
        elif part in ("in_proj_a", "in_proj_b"):
            factors.b = moved(factors.b, 1)
        elif part == "out_proj":
            factors.a = moved(factors.a.T, heads.value_size).T

    def _fused(self, found: Mapping[str, _Factors]) -> list[FusedSliceSpec]:
        from actuator.adapters.trl.fastpath.gguf_archs import _SHARED_ROWS

        specs = list(self.manifest.fused_slices)
        listed = {s.gguf_tensor for s in specs}
        in_layer = {m.groups(): m.string for m in filter(None, map(_LAYER.fullmatch, found))}
        for name, dims in self.base.shapes.items():
            _, _, inside = name.partition("blk.")
            layer, _, rest = inside.partition(".")
            sharers = _SHARED_ROWS.get(rest, ())
            parts = [in_layer.get((layer, s)) for s in sharers]
            if name in listed or not any(parts):
                continue
            if None in parts:
                _refuse(f"Base tensor {name!r} fuses {list(sharers)}, missing slices.")
            rows = tuple(len(found[p].b) for p in parts)
            if len(dims) > 1 and sum(rows) != dims[1]:
                _refuse(f"Fused dims {rows} != {name!r} ({dims[1]}).")
            specs.append(
                FusedSliceSpec(
                    name,
                    tuple(parts),
                    tuple(itertools.accumulate((0, *rows[:-1]))),
                    rows,
                    sum(rows),
                )
            )
        return specs

    def _add_fused(self, spec: FusedSliceSpec, found: dict[str, _Factors]) -> None:
        import numpy as np

        parts: list[tuple[int, str, _Factors]] = []
        end = 0
        for start, count, listed in sorted(
            zip(spec.row_offsets, spec.row_counts, spec.hf_modules, strict=True)
        ):
            bare = _norm(listed).removeprefix("model.")
            module = next((n for n in (bare, f"model.{bare}") if n in found), None)
            if module is None:
                continue
            f = found.pop(module)
            if (
                not (f.a.ndim == f.b.ndim == 2 and not f.embedding)
                or len(f.a) != f.b.shape[1]
                or len(f.b) != count
            ):
                _refuse(f"Invalid fused slice {module!r} for {spec.gguf_tensor!r}.")
            width = parts[0][2].a.shape[1] if parts else f.a.shape[1]
            if start < end or start + count > spec.total_rows or f.a.shape[1] != width:
                _refuse(f"Overlapping or mismatched fused slices for {spec.gguf_tensor!r}.")
            end = start + count
            parts.append((start, module, f))
        if not parts:
            return
        rank = sum(len(f.a) for _, _, f in parts)
        whole = np.zeros((spec.total_rows, rank), dtype=np.float32)
        used = 0
        for start, module, f in parts:
            own = len(f.a)
            rows = self._scaled(module, f, own, rank)
            whole[start : start + len(rows), used : used + own] = rows
            used += own
        self.out[spec.gguf_tensor] = (np.concatenate([f.a for _, _, f in parts]), whole)

    def _split_experts(self, module: str, f: _Factors, dims: Sequence[int]) -> None:
        rows = len(f.a)
        rank = int(
            match_lora_pattern(module, self.config.get("rank_pattern")) or self.config.get("r") or 0
        )
        experts = dims[2] if len(dims) == 3 else rows // max(rank, 1)
        if rows != f.b.shape[1]:
            _refuse(f"ParamWrapper rank mismatch for {module!r}.")
        if experts < 1 or rows % experts or (len(dims) != 3 and rows != rank * experts):
            _refuse(f"Invalid ParamWrapper LoRA rows for {module!r}.")
        if experts > 1:
            f.a = f.a.reshape(experts, rows // experts, -1)
            f.b = f.b.reshape(len(f.b), -1, experts).transpose(2, 0, 1)

    def _add(self, module: str, f: _Factors) -> None:
        import numpy as np

        name = self.gguf_name(module)
        if name is None:
            _refuse(f"Could not map PEFT module {module!r} to GGUF tensor name.")
        dims = self.base.shapes.get(name, ())
        if f.parameter and f.a.ndim == 2:
            self._split_experts(module, f, dims)
        if f.a.ndim not in (2, 3) or f.a.ndim != f.b.ndim:
            _refuse(f"Unsupported LoRA dims for {module!r}.")
        rank = f.a.shape[-2]
        if f.a.shape[:-2] != f.b.shape[:-2] or rank != f.b.shape[-1]:
            _refuse(f"Rank mismatch for {module!r} -> {name!r}.")
        a = f.a.T if name in self.transposed else f.a
        b = self._scaled(module, f, rank, rank)
        if name in self.out:
            _refuse(f"Duplicate GGUF target tensor {name!r}.")
        if (
            name not in self.transposed
            and a.ndim == 2
            and len(dims) == 3
            and len(b) == dims[1] * dims[2]
        ):
            a = np.broadcast_to(a, (dims[2], *a.shape))
            b = b.reshape(dims[2], dims[1], rank)
        each = name.removesuffix("_exps.weight")
        if a.ndim == 3 and name not in self.base.shapes and f"{each}.0.weight" in self.base.shapes:
            for expert in range(len(a)):
                self.out[f"{each}.{expert}.weight"] = (a[expert], b[expert])
        else:
            self.out[name] = (a, b)

    def _add_experts(self, name: str, experts: Mapping[int, tuple[str, _Factors]]) -> None:
        import numpy as np

        dims = self.base.shapes[name]
        if len(dims) != 3:
            _refuse(f"Expected 3D base tensor for {name!r}.")
        first = next(iter(experts.values()))[1]
        a = np.zeros((dims[2], *first.a.shape), dtype=np.float32)
        b = np.zeros((dims[2], *first.b.shape), dtype=np.float32)
        for expert, (module, f) in experts.items():
            if (
                expert >= dims[2]
                or f.a.shape != first.a.shape
                or f.b.shape != first.b.shape
                or len(f.a) != f.b.shape[1]
            ):
                _refuse(f"Incompatible per-expert LoRA {module!r} for {name!r}.")
            a[expert] = f.a
            b[expert] = self._scaled(module, f, len(f.a), len(f.a))
        self.out[name] = (a, b)

    def gather(self, found: dict[str, _Factors]) -> dict[str, tuple[Any, Any]]:
        for module, factors in found.items():
            self._reorder(module, factors)
        for spec in self._fused(found):
            self._add_fused(spec, found)
        stacks: dict[str, dict[int, tuple[str, _Factors]]] = defaultdict(dict)
        for module, factors in sorted(found.items()):
            name = self.gguf_name(module) or ""
            one = _ONE_EXPERT.fullmatch(name)
            stack = f"{one[1]}_exps.weight" if one else None
            if stack in self.base.shapes and name not in self.base.shapes:
                stacks[stack][int(one[2])] = (module, factors)
            else:
                self._add(module, factors)
        for name, experts in stacks.items():
            self._add_experts(name, experts)
        if not self.out:
            _refuse("No LoRA tensors mapped for GGUF export.")
        for name, (a, b) in self.out.items():
            dims = self.base.shapes.get(name)
            fits = (
                (len(b), len(a))
                if name in self.transposed
                else (a.shape[-1], b.shape[-2], *a.shape[-3::-1])
            )
            if dims is not None and dims != fits:
                _refuse(f"Exported LoRA {name!r} dims mismatch base {dims}.")
        return self.out


def _architecture(config: Mapping[str, Any], manifest: GgufBaseManifest | None, base: _Base) -> str:
    stated = (manifest and manifest.architecture) or base.arch or config.get("architecture")
    if stated:
        return stated
    model = Path(config.get("base_model_name_or_path") or "")
    kind = str((_read_json_dict(model / "config.json") or {}).get("model_type") or "").lower()
    if not kind:
        _refuse("Could not determine general.architecture; pass --base-gguf.")
    return _HF_MODEL_TYPE_TO_GGUF_ARCH.get(kind, kind)


def export_peft_to_lora_gguf(
    adapter_dir: str | Path,
    output_path: str | Path,
    *,
    manifest: GgufBaseManifest | None = None,
    base_gguf: str | Path | None = None,
    lora_dtype: str = "q8_0",
    architecture: str | None = None,
) -> Path:
    kind = lora_dtype.strip().lower()
    if kind not in LORA_GGUF_DTYPES:
        _refuse(f"Unsupported lora_dtype {lora_dtype!r}.", code="compat_conflict")
    source = Path(adapter_dir).expanduser()
    config = _read_json_dict(source / "adapter_config.json")
    if config is None:
        _refuse(f"{source} missing adapter_config.json.")
    if str(config.get("peft_type") or "LORA").upper() != "LORA" or config.get("use_dora"):
        _refuse("Direct GGUF LoRA export supports non-DoRA peft_type='LORA' only.")
    manifest = manifest or read_gguf_base_manifest(source)
    if manifest is None and (source.parent / "receipt.json").is_file():
        manifest = read_gguf_base_manifest(source.parent)
    trained_on = (
        Path(manifest.base_gguf_paths[0]) if manifest and manifest.base_gguf_paths else None
    )
    if base_gguf is None and trained_on is not None and trained_on.is_file():
        base_gguf = trained_on
    base = _Base.read(base_gguf)
    arch = architecture or _architecture(config, manifest, base)
    writer = _LoraWriter(config, base, manifest, arch=arch)
    pairs = writer.gather(writer.read(load_lora_tensors(source, framework="numpy")[0]))
    tensors = [
        (f"{name}.lora_{side}", *_encode(factor, kind))
        for name, pair in sorted(pairs.items())
        for side, factor in zip("ab", pair, strict=True)
    ]
    facts: dict[str, tuple[int, Any]] = {
        "general.architecture": (GGUF_VALUE_STRING, arch),
        "general.type": (GGUF_VALUE_STRING, "adapter"),
        "adapter.type": (GGUF_VALUE_STRING, "lora"),
        "adapter.lora.alpha": (GGUF_VALUE_FLOAT_32, writer.alpha),
    }
    if manifest is not None:
        file = manifest.base_gguf_file or (trained_on.name if trained_on else None)
        facts |= {
            "adapter.actuator.base_gguf": (GGUF_VALUE_STRING, file),
            "adapter.actuator.base_gguf_sha256": (GGUF_VALUE_STRING, manifest.base_gguf_sha256),
            "adapter.actuator.base_gguf_size": (GGUF_VALUE_UNSIGNED_64, manifest.base_gguf_size),
            "adapter.actuator.base_gguf_repo": (GGUF_VALUE_STRING, manifest.base_gguf_repo),
        }
    return write_gguf_atomic(
        output_path,
        kv_entries=[kv_entry(k, *fact) for k, fact in facts.items() if fact[1]],
        tensors=tensors,
    )
