"""One-pass clean-room Apache-2.0 PEFT LoRA -> llama.cpp ``--lora`` GGUF writer.

Converts a Hugging Face PEFT LoRA adapter directory directly into a single
``llama.cpp --lora``-compatible ``.gguf`` file atop :mod:`actuator.compress._gguf_io`
without needing a 16-bit base model or llama.cpp checkout.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.compress._gguf_contracts import (
    FUSED_GGUF_SPLITS,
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
    GGUFKVEntry,
    GGUFTensorInfo,
    encode_kv_value,
    kv_get,
    read_gguf_header,
    write_gguf_atomic,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "LORA_GGUF_DTYPES",
    "dequantize_q8_0",
    "encode_lora_tensor",
    "export_peft_to_lora_gguf",
    "quantize_q8_0",
    "resolve_hf_to_gguf_name",
    "resolve_lora_scale",
]

LORA_GGUF_DTYPES: tuple[str, ...] = ("q8_0", "f16", "bf16", "f32")
_GGML_FLOAT32 = GGML_TYPE_BY_NAME["f32"].type_id
_GGML_FLOAT16 = GGML_TYPE_BY_NAME["f16"].type_id
_GGML_Q8_0 = GGML_TYPE_BY_NAME["q8_0"].type_id
_GGML_BFLOAT16 = GGML_TYPE_BY_NAME["bf16"].type_id
_Q8_0_BLOCK_SIZE = 32
_TILED_V_HEAD_ARCHS = frozenset({"qwen4exp", "qwen35", "qwen35moe"})

_HF_MODEL_TYPE_TO_GGUF_ARCH: dict[str, str] = {
    "llama": "llama",
    "mistral": "llama",
    "mixtral": "llama",
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2moe",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen3_next": "qwen3next",
    "qwen4_moe": "qwen4exp",
    "qwen4_exp": "qwen4exp",
    "qwen4_exp_text": "qwen4exp",
    "qwen4exp": "qwen4exp",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "phi3": "phi3",
    "phi": "phi2",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "deepseek_v41": "deepseek41",
    "deepseek41": "deepseek41",
    "starcoder2": "starcoder2",
    "cohere": "command-r",
    "cohere2": "cohere2",
    "olmo2": "olmo2",
    "granite": "granite",
    "gpt2": "gpt2",
    "gpt_oss": "gpt-oss",
    "glm4": "glm4",
    "glm4_moe": "glm4moe",
}
_LAYER_RE = re.compile(r"^(?:(?:model|language_model|transformer)\.)*(?:layers|h)\.(\d+)\.(.+)$")
_EXPERT_INDIVIDUAL_RE = re.compile(
    r"^(?:mlp|block_sparse_moe|feed_forward)\.experts\.(\d+)\.([^.]+)$"
)
_EXPERT_STACKED_RE = re.compile(r"^(?:mlp|block_sparse_moe|feed_forward)\.experts\.([^.]+)$")
_LAYER_SUBMODULE_TO_GGUF: dict[str, str] = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "self_attn.qkv_proj": "attn_qkv.weight",
    "self_attn.q_a_proj": "attn_q_a.weight",
    "self_attn.q_b_proj": "attn_q_b.weight",
    "self_attn.kv_a_proj_with_mqa": "attn_kv_a_mqa.weight",
    "self_attn.kv_b_proj": "attn_kv_b.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
    "mlp.gate_up_proj": "ffn_gate_up.weight",
    "feed_forward.w1": "ffn_gate.weight",
    "feed_forward.w3": "ffn_up.weight",
    "feed_forward.w2": "ffn_down.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_experts.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_experts.down_proj": "ffn_down_shexp.weight",
    "mlp.shared_expert_gate": "ffn_gate_inp_shexp.weight",
    "mlp.gate": "ffn_gate_inp.weight",
    "block_sparse_moe.gate": "ffn_gate_inp.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.in_proj_b": "ssm_beta.weight",
    "linear_attn.in_proj_a": "ssm_alpha.weight",
    "self_attn.wq_a": "attn_q_a.weight",
    "self_attn.wq_b": "attn_q_b.weight",
    "self_attn.wkv": "attn_kv.weight",
    "self_attn.wo_a": "attn_output_a.weight",
    "self_attn.wo_b": "attn_output_b.weight",
    "self_attn.compressor.wkv": "attn_compressor_kv.weight",
    "self_attn.compressor.wgate": "attn_compressor_gate.weight",
    "self_attn.indexer.wk": "indexer.attn_k.weight",
    "self_attn.indexer.wq_b": "indexer.attn_q_b.weight",
    "self_attn.indexer.weights_proj": "indexer.proj.weight",
    "engram.wkv": "engram_kv.weight",
}
_EXPERT_PROJ_MAP: dict[str, str] = {
    "gate_proj": "ffn_gate",
    "w1": "ffn_gate",
    "up_proj": "ffn_up",
    "w3": "ffn_up",
    "down_proj": "ffn_down",
    "w2": "ffn_down",
    "gate_up_proj": "ffn_gate_up",
}
_LORA_KEY_RE = re.compile(r"^(?P<mod>.+?)\.lora_(?P<kind>A|B)(?:\.(?P<adapter>[^.]+))?\.weight$")
_LORA_EMBED_KEY_RE = re.compile(
    r"^(?P<mod>.+?)\.lora_embedding_(?P<kind>A|B)(?:\.(?P<adapter>[^.]+))?(?:\.weight)?$"
)


def _strip_peft_prefix(name: str) -> str:
    cur = name
    while cur.startswith("base_model.model."):
        cur = cur[17:]
    return cur.removeprefix("base_model.")


def _normalize_module_key(name: str) -> str:
    return _strip_peft_prefix(name).removesuffix(".weight")


def _load_safetensors_f32(path: Path) -> dict[str, Any]:
    import numpy as np

    size = path.stat().st_size
    if size < 10:
        raise ActuatorRefusal(
            f"Adapter weight file {path} is too small.",
            code="incompatible_block",
            facts={"path": str(path)},
        )
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len < 2 or header_len > size - 8:
            raise ActuatorRefusal(
                f"Invalid safetensors header length ({header_len}) in {path}.",
                code="incompatible_block",
                facts={"path": str(path)},
            )
        header = json.loads(fh.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            raise ActuatorRefusal(
                f"Non-object safetensors header in {path}.", code="incompatible_block"
            )
        data_start = 8 + header_len
        payload_size = size - 8 - header_len
        tensors = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(meta, Mapping):
                raise ActuatorRefusal(
                    f"Malformed safetensors entry for {key!r} in {path}.", code="incompatible_block"
                )
            dt = str(meta["dtype"]).upper()
            shape = tuple(int(d) for d in meta["shape"])
            s_off = int(meta["data_offsets"][0])
            e_off = int(meta["data_offsets"][1])
            if not (0 <= s_off <= e_off <= payload_size):
                raise ActuatorRefusal(
                    f"Out-of-bounds safetensors offsets for {key!r} in {path}.",
                    code="incompatible_block",
                )
            fh.seek(data_start + s_off)
            raw = fh.read(e_off - s_off)
            if dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dt == "BF16":
                arr = (
                    (
                        np.frombuffer(raw, dtype="<u2").reshape(shape).astype(np.uint32)
                        << np.uint32(16)
                    )
                    .view("<f4")
                    .copy()
                )
            elif dt == "F64":
                arr = np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
            else:
                raise ActuatorRefusal(
                    f"Unsupported safetensors dtype {dt!r} for LoRA tensor {key!r}.",
                    code="incompatible_block",
                    facts={"tensor": key, "dtype": dt},
                )
            tensors[key] = np.ascontiguousarray(arr, dtype=np.float32)
    return tensors


def _load_adapter_weights(adapter_dir: Path) -> dict[str, Any]:
    st = adapter_dir / "adapter_model.safetensors"
    if st.is_file():
        return _load_safetensors_f32(st)
    bp = adapter_dir / "adapter_model.bin"
    if bp.is_file():
        import numpy as np
        import torch

        state = torch.load(str(bp), map_location="cpu", weights_only=True)
        if not isinstance(state, Mapping):
            raise ActuatorRefusal(
                f"Adapter file {bp} did not contain a state dictionary.", code="incompatible_block"
            )
        return {
            str(k): np.ascontiguousarray(
                v.detach().to(torch.float32).cpu().numpy(), dtype=np.float32
            )
            for k, v in state.items()
        }
    raise ActuatorRefusal(
        (
            f"Adapter directory {adapter_dir} is missing adapter_model.safetensors and "
            "adapter_model.bin."
        ),
        code="incompatible_block",
        facts={"adapter_dir": str(adapter_dir)},
    )


def _match_pattern(pattern_map: Mapping[str, Any], module_name: str, default: Any) -> Any:
    if not pattern_map:
        return default
    cands = [module_name, *([module_name[6:]] if module_name.startswith("model.") else [])]
    for c in cands:
        if c in pattern_map:
            return pattern_map[c]
    for pat, val in pattern_map.items():
        ps = str(pat)
        for c in cands:
            try:
                if re.match(rf"(?:.*\.)?({ps})$", c):
                    return val
            except re.error:
                if re.match(rf"(?:.*\.)?({re.escape(ps)})$", c):
                    return val
    return default


def resolve_lora_scale(
    module_name: str,
    actual_rank: int,
    *,
    lora_alpha: float,
    use_rslora: bool = False,
    alpha_pattern: Mapping[str, Any] | None = None,
    rank_pattern: Mapping[str, Any] | None = None,
) -> float:
    """Compute exact PEFT effective scaling factor ``s`` honoring ``use_rslora`` and patterns."""
    if actual_rank <= 0:
        raise ActuatorRefusal(
            f"LoRA tensor for {module_name!r} has invalid rank {actual_rank}.",
            code="incompatible_block",
            facts={"module": module_name, "rank": actual_rank},
        )
    eff_alpha = float(_match_pattern(alpha_pattern or {}, module_name, lora_alpha))
    declared_rank = int(_match_pattern(rank_pattern or {}, module_name, actual_rank))
    if declared_rank != actual_rank:
        raise ActuatorRefusal(
            (
                f"LoRA rank mismatch for {module_name!r}: declared {declared_rank} != weight "
                f"{actual_rank}."
            ),
            code="incompatible_block",
            facts={
                "module": module_name,
                "declared_rank": declared_rank,
                "actual_rank": actual_rank,
            },
        )
    return eff_alpha / (math.sqrt(float(actual_rank)) if use_rslora else float(actual_rank))


def quantize_q8_0(arr: Any) -> bytes:
    """Quantize a float32 array (``shape[-1] % 32 == 0``) into Q8_0 (34 bytes per 32-value block)."""
    import numpy as np

    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim == 0 or f32.shape[-1] == 0 or f32.shape[-1] % _Q8_0_BLOCK_SIZE != 0:
        raise ActuatorRefusal(
            f"Q8_0 requires innermost dim divisible by {_Q8_0_BLOCK_SIZE}, got {f32.shape}.",
            code="incompatible_block",
            facts={"shape": list(f32.shape)},
        )
    blocks = f32.reshape(-1, _Q8_0_BLOCK_SIZE)
    scales_f16 = (np.max(np.abs(blocks), axis=1) / np.float32(127.0)).astype("<f2")
    scales_f32 = scales_f16.astype(np.float32)
    inv = np.zeros_like(scales_f32)
    np.divide(np.float32(1.0), scales_f32, out=inv, where=scales_f32 != 0.0)
    out = np.empty(
        blocks.shape[0], dtype=np.dtype([("d", "<f2"), ("qs", "i1", (_Q8_0_BLOCK_SIZE,))])
    )
    out["d"], out["qs"] = (
        scales_f16,
        np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8),
    )
    return out.tobytes()


def dequantize_q8_0(data: bytes | bytearray | memoryview, shape: Sequence[int]) -> Any:
    import numpy as np

    st = tuple(int(d) for d in shape)
    if not st or st[-1] % _Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"Q8_0 shape {st} must have innermost dim divisible by 32.")
    bd = np.dtype([("d", "<f2"), ("qs", "i1", (_Q8_0_BLOCK_SIZE,))])
    exp = (math.prod(st) // _Q8_0_BLOCK_SIZE) * bd.itemsize
    if len(data) != exp:
        raise ValueError(f"Expected {exp} Q8_0 bytes for shape {st}, got {len(data)}.")
    blocks = np.frombuffer(data, dtype=bd)
    return (blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]).reshape(st)


def _float32_to_bf16_bytes(arr: Any) -> bytes:
    import numpy as np

    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (
        np.where(is_nan, (u32 >> np.uint32(16)) | np.uint32(0x0040), (u32 + bias) >> np.uint32(16))
        .astype("<u2")
        .tobytes()
    )


def encode_lora_tensor(arr: Any, lora_dtype: str) -> tuple[tuple[int, ...], int, bytes]:
    """Encode a C-order numpy array for GGUF storage, falling back ``q8_0`` -> ``f16`` when ``dims[0] % 32 != 0``."""
    import numpy as np

    dk = str(lora_dtype).strip().lower()
    if dk not in LORA_GGUF_DTYPES:
        raise ActuatorRefusal(
            f"Unsupported lora_dtype {lora_dtype!r}; expected {', '.join(LORA_GGUF_DTYPES)}.",
            code="compat_conflict",
            facts={"lora_dtype": lora_dtype, "allowed": list(LORA_GGUF_DTYPES)},
        )
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise ActuatorRefusal(
            "Refusing to export LoRA tensor containing NaN or Inf values.", code="runtime_failed"
        )
    dims = tuple(int(d) for d in reversed(f32.shape))
    if dk == "q8_0":
        return (
            (dims, _GGML_Q8_0, quantize_q8_0(f32))
            if (dims and dims[0] % _Q8_0_BLOCK_SIZE == 0)
            else (dims, _GGML_FLOAT16, f32.astype("<f2").tobytes())
        )
    if dk == "f16":
        return dims, _GGML_FLOAT16, f32.astype("<f2").tobytes()
    if dk == "bf16":
        return dims, _GGML_BFLOAT16, _float32_to_bf16_bytes(f32)
    return dims, _GGML_FLOAT32, f32.astype("<f4").tobytes()


def _read_merged_base_headers(
    base_gguf: str | Path | None,
) -> tuple[str | None, dict[str, GGUFTensorInfo], dict[str, int]]:
    if base_gguf is None:
        return None, {}, {}
    shards = resolve_gguf_shard_paths(base_gguf)
    if not shards:
        p = Path(base_gguf)
        if p.is_file():
            shards = (p,)
        else:
            raise ActuatorRefusal(
                f"Base GGUF file not found at {base_gguf}.",
                code="incompatible_block",
                facts={"base_gguf": str(base_gguf)},
            )
    arch: str | None = None
    tensors: dict[str, GGUFTensorInfo] = {}
    ssm_meta: dict[str, int] = {}
    for shard in shards:
        hdr = read_gguf_header(shard)
        if arch is None:
            ra = kv_get(hdr, "general.architecture")
            if (isinstance(ra, str)) and (ra.strip()):
                arch = ra.strip()
        if arch:
            if "num_k" not in ssm_meta:
                nk, nv, hk, iv = (
                    kv_get(hdr, f"{arch}.ssm.{k}")
                    for k in ("group_count", "time_step_rank", "state_size", "inner_size")
                )
                if (
                    all(isinstance(v, int) and v > 0 for v in (nk, nv, hk, iv))
                    and nv > nk
                    and nv % nk == 0
                    and iv % nv == 0
                ):
                    ssm_meta.update(
                        {
                            "num_k": nk,
                            "num_v": nv,
                            "ratio": nv // nk,
                            "head_k": hk,
                            "head_v": iv // nv,
                        }
                    )
            if "output_group_count" not in ssm_meta:
                og = kv_get(hdr, f"{arch}.attention.output_group_count")
                ork = kv_get(hdr, f"{arch}.attention.output_lora_rank")
                if isinstance(og, int) and isinstance(ork, int) and og > 1 and ork > 0:
                    ssm_meta.update({"output_group_count": og, "output_lora_rank": ork})
        for info in hdr.tensors:
            tensors[info.name] = info
    return arch, tensors, ssm_meta


def _tile_v_heads_np(arr: Any, axis: int, num_k: int, ratio: int, head_dim: int) -> Any:
    import numpy as np

    shape = list(arr.shape)
    exp = num_k * ratio * head_dim
    if shape[axis] != exp:
        return arr
    new_shape = shape[:axis] + [num_k, ratio, head_dim] + shape[axis + 1 :]
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(
        arr.reshape(new_shape).transpose(perm).reshape(shape[:axis] + [exp] + shape[axis + 1 :])
    )


def _retile_linear_attn_lora(
    mod_name: str, a_arr: Any, b_arr: Any, architecture: str, ssm_meta: Mapping[str, int]
) -> tuple[Any, Any]:
    import numpy as np

    if architecture not in _TILED_V_HEAD_ARCHS or "num_k" not in ssm_meta:
        return a_arr, b_arr
    nk = ssm_meta["num_k"]
    nv = ssm_meta["num_v"]
    r = ssm_meta["ratio"]
    hk = ssm_meta["head_k"]
    hv = ssm_meta["head_v"]
    if (
        mod_name.endswith(".linear_attn.in_proj_qkv")
        and b_arr.shape[0] == (qk := 2 * nk * hk) + nv * hv
    ):
        b_arr = np.ascontiguousarray(
            np.concatenate([b_arr[:qk], _tile_v_heads_np(b_arr[qk:], 0, nk, r, hv)], axis=0)
        )
    elif mod_name.endswith(".linear_attn.in_proj_z"):
        b_arr = _tile_v_heads_np(b_arr, 0, nk, r, hv)
    elif mod_name.endswith((".linear_attn.in_proj_b", ".linear_attn.in_proj_a")):
        b_arr = _tile_v_heads_np(b_arr, 0, nk, r, 1)
    elif mod_name.endswith(".linear_attn.out_proj"):
        a_arr = _tile_v_heads_np(a_arr, 1, nk, r, hv)
    return a_arr, b_arr


def _infer_architecture(
    adapter_cfg: Mapping[str, Any], manifest: GgufBaseManifest | None, base_arch: str | None
) -> str:
    if manifest is not None and manifest.architecture.strip():
        return manifest.architecture.strip()
    if base_arch and base_arch.strip():
        return base_arch.strip()
    exp = adapter_cfg.get("architecture")
    if isinstance(exp, str) and exp.strip():
        return exp.strip()
    ref = adapter_cfg.get("base_model_name_or_path")
    if (isinstance(ref, str)) and (ref.strip()):
        cf = Path(ref) / "config.json"
        if cf.is_file():
            try:
                mt = (
                    str(json.loads(cf.read_text(encoding="utf-8")).get("model_type") or "")
                    .strip()
                    .lower()
                )
            except (OSError, ValueError):
                mt = ""
            if mt:
                return _HF_MODEL_TYPE_TO_GGUF_ARCH.get(mt, mt)
    raise ActuatorRefusal(
        (
            "Could not determine GGUF general.architecture; pass --base-gguf PATH pointing "
            "to the target GGUF model."
        ),
        code="incompatible_block",
    )


def resolve_hf_to_gguf_name(
    module_name: str,
    *,
    manifest: GgufBaseManifest | None = None,
    base_tensors: Mapping[str, GGUFTensorInfo] | None = None,
) -> str | None:
    """Resolve a normalized HF module path to its canonical llama.cpp GGUF base tensor name."""
    norm = _normalize_module_key(module_name)
    if manifest is not None and manifest.hf_to_gguf:
        alt = norm[6:] if norm.startswith("model.") else f"model.{norm}"
        for cand in (module_name, norm, f"{norm}.weight", alt, f"{alt}.weight"):
            mapped = manifest.hf_to_gguf.get(cand)
            if mapped:
                return mapped
    if norm in (
        "model.embed_tokens",
        "embed_tokens",
        "transformer.wte",
        "model.language_model.embed_tokens",
    ):
        return "token_embd.weight"
    if norm in ("lm_head", "model.lm_head", "output"):
        return "output.weight"
    lm = _LAYER_RE.match(norm)
    if lm is None:
        return None
    bid = lm.group(1)
    rest = lm.group(2)
    direct = _LAYER_SUBMODULE_TO_GGUF.get(rest)
    if direct is not None:
        return f"blk.{bid}.{direct}"
    im = _EXPERT_INDIVIDUAL_RE.match(rest)
    if im is not None:
        gp = _EXPERT_PROJ_MAP.get(im.group(2))
        if gp:
            return f"blk.{bid}.{gp}.{im.group(1)}.weight"
    sm = _EXPERT_STACKED_RE.match(rest)
    if sm is not None:
        gp = _EXPERT_PROJ_MAP.get(sm.group(1))
        if gp:
            return f"blk.{bid}.{gp}_exps.weight"
    return None


def _match_target_parameters(
    base_mod: str,
    target_parameters: Sequence[str],
    *,
    expected_count: int,
    manifest: GgufBaseManifest | None,
    base_tensors: Mapping[str, GGUFTensorInfo] | None,
) -> list[str]:
    qualified = []
    bare = []
    for raw_tp in target_parameters:
        tp = _strip_peft_prefix(str(raw_tp).strip())
        if not tp:
            continue
        if "." in tp:
            tp_mod, tp_param = tp.rsplit(".", 1)
            if (
                base_mod == tp_mod or base_mod.endswith(f".{tp_mod}")
            ) and tp_param not in qualified:
                qualified.append(tp_param)
        elif tp not in bare:
            bare.append(tp)
    cands = qualified or bare
    if len(cands) > expected_count and (manifest is not None or base_tensors):
        filt = [
            p
            for p in cands
            if (
                m := resolve_hf_to_gguf_name(
                    f"{base_mod}.{p}", manifest=manifest, base_tensors=base_tensors
                )
            )
            and (not base_tensors or m in base_tensors)
        ]
        if len(filt) >= expected_count:
            return filt
    return cands


def _resolve_param_wrapper_order(
    base_mod: str,
    depth_map: Mapping[int, Mapping[str, Any]],
    tp_list: list[str],
    manifest: GgufBaseManifest | None,
    base_tensors: Mapping[str, GGUFTensorInfo] | None,
) -> list[str]:
    max_depth = max(depth_map)
    if not tp_list:
        raise ActuatorRefusal(
            (
                f"Nested ParamWrapper LoRA weights on {base_mod!r} require target_parameters "
                "in adapter_config.json."
            ),
            code="incompatible_block",
            facts={"module": base_mod, "depths": sorted(depth_map)},
        )
    matched = _match_target_parameters(
        base_mod,
        tp_list,
        expected_count=len(depth_map),
        manifest=manifest,
        base_tensors=base_tensors,
    )
    if len(matched) < max_depth + 1:
        raise ActuatorRefusal(
            (
                f"ParamWrapper nesting depth {max_depth + 1} on {base_mod!r} exceeds matched "
                f"target_parameters {matched!r}."
            ),
            code="incompatible_block",
        )
    cand = list(matched[: max_depth + 1])
    crank = {"gate_proj": 0, "up_proj": 1, "gate_up_proj": 2, "down_proj": 3}
    is_exp = base_mod == "experts" or base_mod.endswith(".experts") or ".experts." in base_mod
    ordered = (
        sorted(cand, key=lambda p: crank[p], reverse=True)
        if (is_exp and all(p in crank for p in cand))
        else list(reversed(cand))
    )
    fallback = (
        list(reversed(cand))
        if (is_exp and all(p in crank for p in cand))
        else sorted(cand, key=lambda p: (crank.get(p, 99), p), reverse=True)
    )

    def _fits(order: Sequence[str]) -> bool:
        for d, slot in depth_map.items():
            g = resolve_hf_to_gguf_name(
                f"{base_mod}.{order[d]}", manifest=manifest, base_tensors=base_tensors
            )
            bi = base_tensors.get(g) if (base_tensors and g) else None
            if bi is not None and len(bi.dims) >= 2 and slot["A"].ndim == 2 and slot["B"].ndim == 2:
                if int(slot["A"].shape[1]) != int(bi.dims[0]) or int(slot["B"].shape[0]) != int(
                    bi.dims[1]
                ):
                    return False
        return True

    if (
        base_tensors
        and len(ordered) > 1
        and not _fits(ordered)
        and fallback != ordered
        and _fits(fallback)
    ):
        return fallback
    return ordered


def _parse_peft_pairs(
    weights: Mapping[str, Any],
    *,
    target_parameters: Sequence[str] | None = None,
    manifest: GgufBaseManifest | None = None,
    base_tensors: Mapping[str, GGUFTensorInfo] | None = None,
) -> dict[str, tuple[Any, Any, bool, bool]]:
    """Bundle raw PEFT weights into ``{norm_module: (lora_A, lora_B, is_embedding, is_param_wrapper)}``."""
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    unexpected: list[str] = []
    for raw_key, tensor in weights.items():
        stripped = _strip_peft_prefix(raw_key)
        if "lora_magnitude_vector" in stripped:
            raise ActuatorRefusal(
                f"DoRA tensor {raw_key!r} cannot be exported to llama.cpp --lora GGUF.",
                code="incompatible_block",
                facts={"tensor": raw_key},
            )
        m_lin = _LORA_KEY_RE.match(stripped)
        m_emb = None if m_lin is not None else _LORA_EMBED_KEY_RE.match(stripped)
        if m_lin is None and m_emb is None:
            if ".base_layer." not in stripped and not stripped.endswith(".base_layer"):
                unexpected.append(raw_key)
            continue
        m = m_lin or m_emb
        assert m is not None
        base_mod = _normalize_module_key(m.group("mod"))
        kind = m.group("kind")
        is_emb = m_lin is None
        depth = 0
        while base_mod.endswith(".base_layer"):
            base_mod = base_mod[:-11]
            depth = depth + 1
        slot = grouped.setdefault((base_mod, depth), {"A": None, "B": None, "is_emb": is_emb})
        if slot[kind] is not None:
            raise ActuatorRefusal(
                f"Multiple LoRA {kind} tensors found for module {base_mod!r}.",
                code="incompatible_block",
            )
        slot[kind], slot["is_emb"] = tensor, bool(slot["is_emb"] or is_emb)
    if unexpected:
        raise ActuatorRefusal(
            f"Adapter contains non-LoRA tensor(s): {', '.join(unexpected[:5])}.",
            code="incompatible_block",
            facts={"unexpected_tensors": unexpected[:10]},
        )

    by_base: dict[str, dict[int, dict[str, Any]]] = {}
    for (bm, d), slot in grouped.items():
        if slot["A"] is None or slot["B"] is None:
            raise ActuatorRefusal(
                (
                    f"Incomplete LoRA pair for module {bm!r}: missing "
                    f"{'lora_A' if slot['A'] is None else 'lora_B'}."
                ),
                code="incompatible_block",
            )
        by_base.setdefault(bm, {})[d] = slot

    tp_list = [str(p) for p in (target_parameters or ()) if str(p).strip()]
    pairs: dict[str, tuple[Any, Any, bool, bool]] = {}
    for bm, dmap in by_base.items():
        is_pw = max(dmap) > 0
        if not is_pw and tp_list:
            mtp = _match_target_parameters(
                bm, tp_list, expected_count=1, manifest=manifest, base_tensors=base_tensors
            )
            is_pw = bool(
                mtp
                and resolve_hf_to_gguf_name(bm, manifest=manifest, base_tensors=base_tensors)
                is None
                and any(
                    resolve_hf_to_gguf_name(
                        f"{bm}.{p}", manifest=manifest, base_tensors=base_tensors
                    )
                    is not None
                    for p in mtp
                )
            )
        if not is_pw:
            s0 = dmap[0]
            pairs[bm] = (s0["A"], s0["B"], bool(s0["is_emb"]), False)
            continue
        ordered_rev = _resolve_param_wrapper_order(bm, dmap, tp_list, manifest, base_tensors)
        for d, slot in sorted(dmap.items()):
            rmod = f"{bm}.{ordered_rev[d]}"
            if rmod in pairs:
                raise ActuatorRefusal(
                    f"Duplicate resolved ParamWrapper target {rmod!r}.", code="incompatible_block"
                )
            pairs[rmod] = (slot["A"], slot["B"], bool(slot["is_emb"]), True)
    if not pairs:
        raise ActuatorRefusal(
            "Adapter contains no LoRA A/B weight pairs to export.", code="incompatible_block"
        )
    return pairs


def _infer_fused_specs_from_base(
    pairs: Mapping[str, tuple[Any, Any, bool, bool]],
    base_tensors: Mapping[str, GGUFTensorInfo],
    existing: Sequence[FusedSliceSpec],
) -> tuple[FusedSliceSpec, ...]:
    if not base_tensors:
        return tuple(existing)
    covered = {s.gguf_tensor for s in existing}
    synth = list(existing)
    by_lk: dict[tuple[str, str], str] = {}
    for mod in pairs:
        m = _LAYER_RE.match(mod)
        if m:
            by_lk[(m.group(1), m.group(2))] = mod
            by_lk.setdefault((m.group(1), m.group(2).rsplit(".", 1)[-1]), mod)
    for gname, info in base_tensors.items():
        if (gname in covered) or (not gname.startswith("blk.")):
            continue
        parts = gname.split(".", 2)
        if len(parts) != 3:
            continue
        leaves = FUSED_GGUF_SPLITS.get(parts[2])
        if leaves is None:
            continue
        matched = [by_lk.get((parts[1], lf)) for lf in leaves]
        if not any(matched):
            continue
        if not all(matched):
            miss = [lf for lf, m in zip(leaves, matched, strict=True) if m is None]
            raise ActuatorRefusal(
                f"Base GGUF tensor {gname!r} fuses {list(leaves)}, missing {miss}.",
                code="incompatible_block",
                facts={"gguf_tensor": gname, "missing_slices": miss},
            )
        hf_mods = tuple(m for m in matched if m is not None)
        counts = tuple(int(pairs[m][1].shape[0]) for m in hf_mods)
        offsets = []
        cursor = 0
        for c in counts:
            offsets.append(cursor)
            cursor += c
        total_rows = int(info.dims[1]) if len(info.dims) >= 2 else cursor
        if cursor != total_rows:
            raise ActuatorRefusal(
                (
                    f"Constituent LoRA output dims {list(counts)} sum to {cursor} != fused "
                    f"base {gname!r} ({total_rows})."
                ),
                code="incompatible_block",
            )
        synth.append(
            FusedSliceSpec(
                gguf_tensor=gname,
                hf_modules=hf_mods,
                row_offsets=tuple(offsets),
                row_counts=counts,
                total_rows=total_rows,
            )
        )
    return tuple(synth)


def _validate_against_base(
    gguf_name: str,
    lora_a: Any,
    lora_b: Any,
    *,
    is_token_embd: bool,
    base_tensors: Mapping[str, GGUFTensorInfo],
    arch_meta: Mapping[str, int] | None = None,
) -> None:
    base = base_tensors.get(gguf_name)
    if base is None:
        return
    bdims = tuple(int(d) for d in base.dims)
    if (
        gguf_name.endswith(".attn_output_a.weight")
        and len(bdims) == 2
        and arch_meta
        and "output_group_count" in arch_meta
        and "output_lora_rank" in arch_meta
    ):
        og = int(arch_meta["output_group_count"])
        ork = int(arch_meta["output_lora_rank"])
        if bdims[1] == og * ork:
            bdims = (bdims[0], ork, og)
    ad = tuple(reversed(lora_a.shape))
    bd = tuple(reversed(lora_b.shape))
    if is_token_embd:
        if len(bdims) < 2 or bdims[0] != bd[1] or bdims[1] != ad[1]:
            raise ActuatorRefusal(
                f"Embedding LoRA {gguf_name!r} dims mismatch base {bdims} (a={ad}, b={bd}).",
                code="incompatible_block",
            )
        return
    if (
        len(bdims) != len(ad)
        or len(bdims) != len(bd)
        or bdims[0] != ad[0]
        or bdims[1] != bd[1]
        or ad[1] != bd[0]
        or (len(bdims) >= 3 and (bdims[2:] != ad[2:] or bdims[2:] != bd[2:]))
    ):
        raise ActuatorRefusal(
            f"Exported LoRA {gguf_name!r} dims mismatch base {bdims} (a={ad}, b={bd}).",
            code="incompatible_block",
        )


def _lookup_pair(
    pairs: Mapping[str, tuple[Any, Any, bool, bool]], mod_raw: str
) -> tuple[str, tuple[Any, Any, bool, bool]] | None:
    nm = _normalize_module_key(mod_raw)
    for cand in (nm, nm[6:] if nm.startswith("model.") else f"model.{nm}"):
        pair = pairs.get(cand)
        if pair is not None:
            return cand, pair
    return None


def _emit_fused_slices(
    fused_specs: Sequence[FusedSliceSpec],
    pairs: Mapping[str, tuple[Any, Any, bool, bool]],
    *,
    scale_ctx: Mapping[str, Any],
    emitted: dict[str, tuple[Any, Any, bool]],
    consumed: set[str],
) -> None:
    import numpy as np

    for spec in fused_specs:
        if len(spec.hf_modules) != len(spec.row_offsets) or len(spec.hf_modules) != len(
            spec.row_counts
        ):
            raise ActuatorRefusal(
                f"Malformed FusedSliceSpec for {spec.gguf_tensor!r}.", code="incompatible_block"
            )
        adapted: list[tuple[int, int, str, Any, Any, float]] = []
        for mod_raw, off, cnt in zip(
            spec.hf_modules, spec.row_offsets, spec.row_counts, strict=True
        ):
            found = _lookup_pair(pairs, mod_raw)
            if found is None:
                continue
            nm, (a, b, is_emb, _) = found
            if (
                is_emb
                or a.ndim != 2
                or b.ndim != 2
                or a.shape[0] != b.shape[1]
                or b.shape[0] != cnt
                or off < 0
                or off + cnt > spec.total_rows
            ):
                raise ActuatorRefusal(
                    (
                        f"Invalid fused slice {nm!r} for {spec.gguf_tensor!r} (A={a.shape}, B="
                        f"{b.shape}, [{off}:{off + cnt}]/{spec.total_rows})."
                    ),
                    code="incompatible_block",
                )
            s_k = resolve_lora_scale(
                nm,
                int(a.shape[0]),
                lora_alpha=scale_ctx["lora_alpha"],
                use_rslora=scale_ctx["use_rslora"],
                alpha_pattern=scale_ctx["alpha_pattern"],
                rank_pattern=scale_ctx["rank_pattern"],
            )
            adapted.append((off, cnt, nm, a, b, s_k))
            consumed.add(nm)
        if not adapted:
            continue
        for (_, pe), (ns, _) in itertools.pairwise(sorted((o, o + c) for o, c, *_ in adapted)):
            if ns < pe:
                raise ActuatorRefusal(
                    f"Overlapping fused slice row ranges in {spec.gguf_tensor!r}.",
                    code="incompatible_block",
                )
        in_f = int(adapted[0][3].shape[1])
        if any(int(x[3].shape[1]) != in_f for x in adapted):
            raise ActuatorRefusal(
                f"Fused slices for {spec.gguf_tensor!r} do not share input dimension.",
                code="incompatible_block",
            )
        tot_r = sum(int(x[3].shape[0]) for x in adapted)
        a_f = np.concatenate([x[3] for x in adapted], axis=0).astype(np.float32, copy=False)
        b_f = np.zeros((spec.total_rows, tot_r), dtype=np.float32)
        rc = 0
        for off, cnt, nm, a, b, s_k in adapted:
            rk = int(a.shape[0])
            _, b_ret = _retile_linear_attn_lora(nm, a, b, scale_ctx["arch"], scale_ctx["ssm_meta"])
            b_f[off : off + cnt, rc : rc + rk] = b_ret.astype(np.float32, copy=False) * np.float32(
                s_k * tot_r / scale_ctx["alpha_gguf"]
            )
            rc += rk
        emitted[spec.gguf_tensor] = (a_f, b_f, False)


def _unflatten_param_wrapper(
    mod: str,
    gguf_name: str,
    a_arr: Any,
    b_arr: Any,
    *,
    base_tensors: Mapping[str, GGUFTensorInfo],
    adapter_cfg: Mapping[str, Any],
    rank_pattern: Mapping[str, Any],
) -> tuple[Any, Any]:
    import numpy as np

    if a_arr.shape[0] != b_arr.shape[1]:
        raise ActuatorRefusal(
            (
                f"ParamWrapper rank mismatch for {mod!r} -> {gguf_name!r}: A={a_arr.shape}, B="
                f"{b_arr.shape}."
            ),
            code="incompatible_block",
        )
    tot = int(a_arr.shape[0])
    bi = base_tensors.get(gguf_name)
    if bi is not None and len(bi.dims) == 3:
        n_exp = int(bi.dims[2])
        if n_exp <= 0 or tot % n_exp != 0:
            raise ActuatorRefusal(
                f"ParamWrapper LoRA {mod!r} rows ({tot}) not divisible by expert count {n_exp}.",
                code="incompatible_block",
            )
        r_pw = tot // n_exp
    else:
        r_pw = int(_match_pattern(rank_pattern, mod, adapter_cfg.get("r", 0)))
        if r_pw <= 0 or tot % r_pw != 0:
            raise ActuatorRefusal(
                f"ParamWrapper LoRA {mod!r} rows ({tot}) not divisible by rank {r_pw}.",
                code="incompatible_block",
            )
        n_exp = tot // r_pw
    if n_exp <= 1:
        return a_arr, b_arr
    return (
        np.ascontiguousarray(a_arr.reshape(n_exp, r_pw, int(a_arr.shape[1])), dtype=np.float32),
        np.ascontiguousarray(
            b_arr.reshape(int(b_arr.shape[0]), r_pw, n_exp).transpose(2, 0, 1), dtype=np.float32
        ),
    )


def _emit_unfused_pair(
    mod: str,
    gguf_name: str,
    a_arr: Any,
    b_arr: Any,
    *,
    is_emb: bool,
    is_pw: bool,
    scale_ctx: Mapping[str, Any],
    emitted: dict[str, tuple[Any, Any, bool]],
) -> None:
    import numpy as np

    base_tensors = scale_ctx["base_tensors"]
    ssm_meta = scale_ctx["ssm_meta"]
    if is_pw and a_arr.ndim == 2 and b_arr.ndim == 2:
        a_arr, b_arr = _unflatten_param_wrapper(
            mod,
            gguf_name,
            a_arr,
            b_arr,
            base_tensors=base_tensors,
            adapter_cfg=scale_ctx["adapter_cfg"],
            rank_pattern=scale_ctx["rank_pattern"],
        )
    if a_arr.ndim == 2 and b_arr.ndim == 2:
        if a_arr.shape[0] != b_arr.shape[1]:
            raise ActuatorRefusal(
                f"Rank mismatch for {mod!r} -> {gguf_name!r}: A={a_arr.shape}, B={b_arr.shape}.",
                code="incompatible_block",
            )
        rk = int(a_arr.shape[0])
        sk = resolve_lora_scale(
            mod,
            rk,
            lora_alpha=scale_ctx["lora_alpha"],
            use_rslora=scale_ctx["use_rslora"],
            alpha_pattern=scale_ctx["alpha_pattern"],
            rank_pattern=scale_ctx["rank_pattern"],
        )
        a_out = np.ascontiguousarray(a_arr, dtype=np.float32)
        b_out = np.ascontiguousarray(
            b_arr.astype(np.float32, copy=False) * np.float32(sk * rk / scale_ctx["alpha_gguf"]),
            dtype=np.float32,
        )
        a_out, b_out = _retile_linear_attn_lora(mod, a_out, b_out, scale_ctx["arch"], ssm_meta)
        is_tok = gguf_name in scale_ctx["transposed_lora_a"] or is_emb
        if is_tok and gguf_name in scale_ctx["transposed_lora_a"]:
            a_out = np.ascontiguousarray(a_out.T, dtype=np.float32)
        bi = base_tensors.get(gguf_name)
        g3d = (
            (int(bi.dims[0]), int(bi.dims[1]), int(bi.dims[2]))
            if (not is_tok and bi is not None and len(bi.dims) == 3)
            else (
                (
                    int(a_out.shape[1]),
                    int(ssm_meta["output_lora_rank"]),
                    int(ssm_meta["output_group_count"]),
                )
                if (
                    not is_tok
                    and gguf_name.endswith(".attn_output_a.weight")
                    and "output_group_count" in ssm_meta
                    and "output_lora_rank" in ssm_meta
                )
                else None
            )
        )
        if g3d is not None and a_out.shape == (rk, g3d[0]) and b_out.shape == (g3d[2] * g3d[1], rk):
            a_out = np.ascontiguousarray(
                np.broadcast_to(a_out[None, :, :], (g3d[2], rk, g3d[0])).copy(), dtype=np.float32
            )
            b_out = np.ascontiguousarray(b_out.reshape(g3d[2], g3d[1], rk), dtype=np.float32)
        if gguf_name in emitted:
            raise ActuatorRefusal(
                f"Duplicate GGUF target tensor {gguf_name!r} produced by module {mod!r}.",
                code="incompatible_block",
            )
        emitted[gguf_name] = (a_out, b_out, gguf_name == "token_embd.weight")
        return
    if a_arr.ndim == 3 and b_arr.ndim == 3:
        if a_arr.shape[0] != b_arr.shape[0] or a_arr.shape[1] != b_arr.shape[2]:
            raise ActuatorRefusal(
                (
                    f"Unsupported 3D MoE expert LoRA layout for {mod!r}: A={a_arr.shape}, B="
                    f"{b_arr.shape}."
                ),
                code="incompatible_block",
            )
        n_exp = int(a_arr.shape[0])
        rk = int(a_arr.shape[1])
        sk = resolve_lora_scale(
            mod,
            rk,
            lora_alpha=scale_ctx["lora_alpha"],
            use_rslora=scale_ctx["use_rslora"],
            alpha_pattern=scale_ctx["alpha_pattern"],
            rank_pattern=scale_ctx["rank_pattern"],
        )
        a_out = np.ascontiguousarray(a_arr, dtype=np.float32)
        b_out = np.ascontiguousarray(
            b_arr.astype(np.float32, copy=False) * np.float32(sk * rk / scale_ctx["alpha_gguf"]),
            dtype=np.float32,
        )
        a_out, b_out = _retile_linear_attn_lora(mod, a_out, b_out, scale_ctx["arch"], ssm_meta)
        if (
            gguf_name.endswith("_exps.weight")
            and gguf_name not in base_tensors
            and f"{gguf_name[:-12]}.0.weight" in base_tensors
        ):
            for ei in range(n_exp):
                emitted[f"{gguf_name[:-12]}.{ei}.weight"] = (
                    np.ascontiguousarray(a_out[ei]),
                    np.ascontiguousarray(b_out[ei]),
                    False,
                )
        else:
            emitted[gguf_name] = (a_out, b_out, False)
        return
    raise ActuatorRefusal(
        f"Unsupported LoRA tensor dimensions for {mod!r}: A={a_arr.shape}, B={b_arr.shape}.",
        code="incompatible_block",
    )


def _stack_per_expert_buckets(
    buckets: Mapping[tuple[str, str], Mapping[int, tuple[str, Any, Any, float]]],
    base_tensors: Mapping[str, GGUFTensorInfo],
    alpha_gguf: float,
    emitted: dict[str, tuple[Any, Any, bool]],
) -> None:
    import numpy as np

    for (bid, gproj), emap in sorted(buckets.items()):
        sname = f"blk.{bid}.{gproj}_exps.weight"
        bi = base_tensors[sname]
        if len(bi.dims) != 3:
            raise ActuatorRefusal(
                f"Expected 3D base tensor for {sname!r}, got dims {bi.dims}.",
                code="incompatible_block",
            )
        n_exp = int(bi.dims[2])
        sa, sb = next(iter(emap.values()))[1:3]
        rk = int(sa.shape[0])
        in_f = int(sa.shape[1])
        out_f = int(sb.shape[0])
        a_st = np.zeros((n_exp, rk, in_f), dtype=np.float32)
        b_st = np.zeros((n_exp, out_f, rk), dtype=np.float32)
        for ei, (mod, a, b, sk) in emap.items():
            if not (0 <= ei < n_exp) or a.shape != (rk, in_f) or b.shape != (out_f, rk):
                raise ActuatorRefusal(
                    (
                        f"Incompatible per-expert LoRA {mod!r} (expert {ei}, A={a.shape}, B="
                        f"{b.shape}) for {sname!r}."
                    ),
                    code="incompatible_block",
                )
            a_st[ei], b_st[ei] = a, b * np.float32(sk * rk / alpha_gguf)
        emitted[sname] = (a_st, b_st, False)


def _build_lora_gguf_kvs(
    architecture: str, alpha_gguf: float, manifest: GgufBaseManifest | None
) -> list[GGUFKVEntry]:
    kvs = [
        GGUFKVEntry(
            "general.architecture",
            GGUF_VALUE_STRING,
            encode_kv_value(GGUF_VALUE_STRING, architecture),
        ),
        GGUFKVEntry(
            "general.type", GGUF_VALUE_STRING, encode_kv_value(GGUF_VALUE_STRING, "adapter")
        ),
        GGUFKVEntry("adapter.type", GGUF_VALUE_STRING, encode_kv_value(GGUF_VALUE_STRING, "lora")),
        GGUFKVEntry(
            "adapter.lora.alpha",
            GGUF_VALUE_FLOAT_32,
            encode_kv_value(GGUF_VALUE_FLOAT_32, float(alpha_gguf)),
        ),
    ]
    if manifest is not None:
        base_label = manifest.base_gguf_file or (
            Path(manifest.base_gguf_paths[0]).name if manifest.base_gguf_paths else None
        )
        if base_label:
            kvs.append(
                GGUFKVEntry(
                    "adapter.actuator.base_gguf",
                    GGUF_VALUE_STRING,
                    encode_kv_value(GGUF_VALUE_STRING, base_label),
                )
            )
        if manifest.base_gguf_sha256:
            kvs.append(
                GGUFKVEntry(
                    "adapter.actuator.base_gguf_sha256",
                    GGUF_VALUE_STRING,
                    encode_kv_value(GGUF_VALUE_STRING, manifest.base_gguf_sha256),
                )
            )
        if manifest.base_gguf_size > 0:
            kvs.append(
                GGUFKVEntry(
                    "adapter.actuator.base_gguf_size",
                    GGUF_VALUE_UNSIGNED_64,
                    encode_kv_value(GGUF_VALUE_UNSIGNED_64, int(manifest.base_gguf_size)),
                )
            )
        if manifest.base_gguf_repo:
            kvs.append(
                GGUFKVEntry(
                    "adapter.actuator.base_gguf_repo",
                    GGUF_VALUE_STRING,
                    encode_kv_value(GGUF_VALUE_STRING, manifest.base_gguf_repo),
                )
            )
    return kvs


def export_peft_to_lora_gguf(
    adapter_dir: str | Path,
    output_path: str | Path,
    *,
    manifest: GgufBaseManifest | None = None,
    base_gguf: str | Path | None = None,
    lora_dtype: str = "q8_0",
) -> Path:
    """Convert a PEFT LoRA adapter directory directly into a ``llama.cpp --lora`` GGUF file."""
    dtype_key = str(lora_dtype).strip().lower()
    if dtype_key not in LORA_GGUF_DTYPES:
        raise ActuatorRefusal(
            f"Unsupported lora_dtype {lora_dtype!r}; expected {', '.join(LORA_GGUF_DTYPES)}.",
            code="compat_conflict",
            facts={"lora_dtype": lora_dtype, "allowed": list(LORA_GGUF_DTYPES)},
        )
    src_dir = Path(adapter_dir).expanduser()
    cfg_path = src_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{src_dir} is not a PEFT adapter directory (missing adapter_config.json).",
            code="incompatible_block",
        )
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if (
        not isinstance(adapter_cfg, Mapping)
        or str(adapter_cfg.get("peft_type") or "LORA").strip().upper() != "LORA"
    ):
        raise ActuatorRefusal(
            "Direct GGUF LoRA export supports peft_type='LORA' only.", code="incompatible_block"
        )
    if bool(adapter_cfg.get("use_dora", False)):
        raise ActuatorRefusal(
            "Direct GGUF LoRA export does not support DoRA (use_dora=true).",
            code="incompatible_block",
        )

    lora_alpha = float(adapter_cfg.get("lora_alpha", adapter_cfg.get("r", 16)))
    alpha_gguf = float(lora_alpha) if lora_alpha != 0.0 else 1.0
    resolved_manifest = (
        manifest
        or read_gguf_base_manifest(src_dir)
        or (
            read_gguf_base_manifest(src_dir.parent)
            if (src_dir.parent / "receipt.json").is_file()
            else None
        )
    )
    eff_base = base_gguf or (
        Path(resolved_manifest.base_gguf_paths[0])
        if (
            resolved_manifest
            and resolved_manifest.base_gguf_paths
            and Path(resolved_manifest.base_gguf_paths[0]).is_file()
        )
        else None
    )
    base_arch, base_tensors, ssm_meta = _read_merged_base_headers(eff_base)
    architecture = _infer_architecture(adapter_cfg, resolved_manifest, base_arch)

    tp = adapter_cfg.get("target_parameters")
    pairs = _parse_peft_pairs(
        _load_adapter_weights(src_dir),
        target_parameters=tp if isinstance(tp, Sequence) and not isinstance(tp, str) else None,
        manifest=resolved_manifest,
        base_tensors=base_tensors,
    )
    fused_specs = _infer_fused_specs_from_base(
        pairs, base_tensors, resolved_manifest.fused_slices if resolved_manifest else ()
    )
    transposed_a = {"token_embd.weight"} | (
        set(resolved_manifest.transposed_lora_a) if resolved_manifest else set()
    )
    scale_ctx: dict[str, Any] = {
        "lora_alpha": lora_alpha,
        "alpha_gguf": alpha_gguf,
        "use_rslora": bool(adapter_cfg.get("use_rslora", False)),
        "alpha_pattern": dict(adapter_cfg.get("alpha_pattern") or {}),
        "rank_pattern": dict(adapter_cfg.get("rank_pattern") or {}),
        "arch": architecture,
        "ssm_meta": ssm_meta,
        "base_tensors": base_tensors,
        "adapter_cfg": adapter_cfg,
        "transposed_lora_a": transposed_a,
    }

    emitted: dict[str, tuple[Any, Any, bool]] = {}
    consumed: set[str] = set()
    _emit_fused_slices(fused_specs, pairs, scale_ctx=scale_ctx, emitted=emitted, consumed=consumed)

    unmapped: list[str] = []
    per_exp_buckets: dict[tuple[str, str], dict[int, tuple[str, Any, Any, float]]] = {}
    for mod, (a_arr, b_arr, is_emb, is_pw) in sorted(pairs.items()):
        if mod in consumed:
            continue
        lm = _LAYER_RE.match(mod)
        if (lm is not None) and (a_arr.ndim == 2) and (not is_pw):
            em = _EXPERT_INDIVIDUAL_RE.match(lm.group(2))
            if em is not None:
                gp = _EXPERT_PROJ_MAP.get(em.group(2))
                if gp:
                    bid = lm.group(1)
                    ei = int(em.group(1))
                    if (
                        f"blk.{bid}.{gp}_exps.weight" in base_tensors
                        and f"blk.{bid}.{gp}.{ei}.weight" not in base_tensors
                    ):
                        if a_arr.shape[0] != b_arr.shape[1]:
                            raise ActuatorRefusal(
                                f"Rank mismatch for {mod!r}: A={a_arr.shape}, B={b_arr.shape}.",
                                code="incompatible_block",
                            )
                        sk = resolve_lora_scale(
                            mod,
                            int(a_arr.shape[0]),
                            lora_alpha=lora_alpha,
                            use_rslora=scale_ctx["use_rslora"],
                            alpha_pattern=scale_ctx["alpha_pattern"],
                            rank_pattern=scale_ctx["rank_pattern"],
                        )
                        per_exp_buckets.setdefault((bid, gp), {})[ei] = (mod, a_arr, b_arr, sk)
                        continue
        gname = resolve_hf_to_gguf_name(mod, manifest=resolved_manifest, base_tensors=base_tensors)
        if (gname) is None:
            unmapped.append(mod)
            continue
        _emit_unfused_pair(
            mod,
            gname,
            a_arr,
            b_arr,
            is_emb=is_emb,
            is_pw=is_pw,
            scale_ctx=scale_ctx,
            emitted=emitted,
        )

    _stack_per_expert_buckets(per_exp_buckets, base_tensors, alpha_gguf, emitted)
    if unmapped:
        raise ActuatorRefusal(
            (
                f"Could not map {len(unmapped)} PEFT module(s) to GGUF tensor names: "
                f"{', '.join(unmapped[:5])}."
            ),
            code="incompatible_block",
            facts={"unmapped_modules": unmapped[:20]},
        )
    if not emitted:
        raise ActuatorRefusal(
            "No LoRA tensors were mapped for GGUF export.", code="incompatible_block"
        )

    planned: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for gname in sorted(emitted):
        a_out, b_out, is_tok = emitted[gname]
        _validate_against_base(
            gname, a_out, b_out, is_token_embd=is_tok, base_tensors=base_tensors, arch_meta=ssm_meta
        )
        ad, at, ab = encode_lora_tensor(a_out, dtype_key)
        bd, bt, bb = encode_lora_tensor(b_out, dtype_key)
        planned.extend([(f"{gname}.lora_a", ad, at, ab), (f"{gname}.lora_b", bd, bt, bb)])
    return write_gguf_atomic(
        output_path,
        version=3,
        kv_entries=_build_lora_gguf_kvs(architecture, alpha_gguf, resolved_manifest),
        tensors=planned,
    )
