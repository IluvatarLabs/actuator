"""One-pass clean-room Apache-2.0 PEFT LoRA -> llama.cpp ``--lora`` GGUF writer.

Converts a Hugging Face PEFT LoRA adapter directory (``adapter_config.json`` +
``adapter_model.safetensors`` or ``adapter_model.bin``) directly into a single
``llama.cpp --lora``-compatible ``.gguf`` file in one atomic pass atop
:mod:`actuator.compress._gguf_io` — requiring **zero** 16-bit base model weights,
**zero** ``llama.cpp`` git clone, and **zero** third-party ``gguf`` dependency.

Supported precisions: ``q8_0`` (default), ``f16``, ``bf16``, ``f32``. When
``lora_dtype="q8_0"``, any tensor whose innermost GGUF dimension ``dims[0]`` is not
divisible by 32 (for example ``lora_b`` with rank ``r=16``, or an odd-width
``lora_a``) automatically falls back to ``f16`` so every exported tensor satisfies
ggml's block-size alignment contract.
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
    GGUFHeader,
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

_LAYER_RE = re.compile(
    r"^(?:(?:model|language_model|transformer)\.)*(?:layers|h)\.(\d+)\.(.+)$"
)
_EXPERT_INDIVIDUAL_RE = re.compile(
    r"^(?:mlp|block_sparse_moe|feed_forward)\.experts\.(\d+)\.([^.]+)$"
)
_EXPERT_STACKED_RE = re.compile(
    r"^(?:mlp|block_sparse_moe|feed_forward)\.experts\.([^.]+)$"
)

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
    # DeepSeek-V4.1 MLA / Compressor / Indexer / Engram projections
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

_LORA_KEY_RE = re.compile(
    r"^(?P<mod>.+?)\.lora_(?P<kind>A|B)(?:\.(?P<adapter>[^.]+))?\.weight$"
)
_LORA_EMBED_KEY_RE = re.compile(
    r"^(?P<mod>.+?)\.lora_embedding_(?P<kind>A|B)(?:\.(?P<adapter>[^.]+))?(?:\.weight)?$"
)


def _strip_peft_prefix(name: str) -> str:
    cur = name
    while cur.startswith("base_model.model."):
        cur = cur[len("base_model.model.") :]
    return cur.removeprefix("base_model.")


def _strip_weight_suffix(name: str) -> str:
    return name.removesuffix(".weight")


def _normalize_module_key(name: str) -> str:
    return _strip_weight_suffix(_strip_peft_prefix(name))


def _load_safetensors_f32(path: Path) -> dict[str, Any]:
    """Read a ``.safetensors`` file directly into float32 numpy arrays (supports bf16/f16/f32/f64)."""
    import numpy as np

    size = path.stat().st_size
    if size < 10:
        raise ActuatorRefusal(
            f"Adapter weight file {path} is too small to be a valid safetensors file.",
            code="incompatible_block",
            facts={"path": str(path)},
        )
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len < 2 or header_len > size - 8:
            raise ActuatorRefusal(
                f"Adapter weight file {path} has an invalid safetensors header length ({header_len}).",
                code="incompatible_block",
                facts={"path": str(path)},
            )
        header = json.loads(fh.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            raise ActuatorRefusal(
                f"Adapter weight file {path} has a non-object safetensors header.",
                code="incompatible_block",
                facts={"path": str(path)},
            )
        data_start = 8 + header_len
        payload_size = size - data_start
        tensors: dict[str, Any] = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(meta, Mapping):
                raise ActuatorRefusal(
                    f"Malformed safetensors entry for {key!r} in {path}.",
                    code="incompatible_block",
                )
            dtype_str = str(meta["dtype"]).upper()
            shape = tuple(int(d) for d in meta["shape"])
            start_off, end_off = (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]))
            if not (0 <= start_off <= end_off <= payload_size):
                raise ActuatorRefusal(
                    f"Out-of-bounds safetensors offsets for {key!r} in {path}.",
                    code="incompatible_block",
                )
            fh.seek(data_start + start_off)
            raw = fh.read(end_off - start_off)
            if dtype_str == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                u32 = u16.astype(np.uint32) << np.uint32(16)
                arr = u32.view("<f4").copy()
            elif dtype_str == "F64":
                arr = np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
            else:
                raise ActuatorRefusal(
                    f"Unsupported safetensors dtype {dtype_str!r} for LoRA tensor {key!r}.",
                    code="incompatible_block",
                    facts={"tensor": key, "dtype": dtype_str},
                )
            tensors[key] = np.ascontiguousarray(arr, dtype=np.float32)
    return tensors


def _load_adapter_weights(adapter_dir: Path) -> dict[str, Any]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        return _load_safetensors_f32(st_path)
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        import numpy as np
        import torch

        state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        if not isinstance(state, Mapping):
            raise ActuatorRefusal(
                f"Adapter file {bin_path} did not contain a state dictionary.",
                code="incompatible_block",
                facts={"path": str(bin_path)},
            )
        return {
            str(k): np.ascontiguousarray(v.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)
            for k, v in state.items()
        }
    raise ActuatorRefusal(
        f"Adapter directory {adapter_dir} is missing adapter_model.safetensors and adapter_model.bin.",
        code="incompatible_block",
        facts={"adapter_dir": str(adapter_dir)},
    )


def _match_pattern(pattern_map: Mapping[str, Any], module_name: str, default: Any) -> Any:
    """Match PEFT ``alpha_pattern`` / ``rank_pattern`` keys using PEFT's suffix/regex rule."""
    if not pattern_map:
        return default
    candidates = [module_name]
    if module_name.startswith("model."):
        candidates.append(module_name[len("model.") :])
    for cand in candidates:
        if cand in pattern_map:
            return pattern_map[cand]
    for pattern, value in pattern_map.items():
        pat_str = str(pattern)
        for cand in candidates:
            try:
                if re.match(rf"(?:.*\.)?({pat_str})$", cand):
                    return value
            except re.error:
                if re.match(rf"(?:.*\.)?({re.escape(pat_str)})$", cand):
                    return value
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
    """Compute exact PEFT effective scaling factor ``s`` for ``module_name``.

    Honors ``use_rslora`` (``alpha / sqrt(r)`` vs ``alpha / r``) as well as per-module
    ``alpha_pattern`` and ``rank_pattern`` overrides.
    """
    if actual_rank <= 0:
        raise ActuatorRefusal(
            f"LoRA tensor for {module_name!r} has invalid non-positive rank {actual_rank}.",
            code="incompatible_block",
            facts={"module": module_name, "rank": actual_rank},
        )
    eff_alpha = float(_match_pattern(alpha_pattern or {}, module_name, lora_alpha))
    declared_rank = int(_match_pattern(rank_pattern or {}, module_name, actual_rank))
    if declared_rank != actual_rank:
        raise ActuatorRefusal(
            f"LoRA rank mismatch for {module_name!r}: rank_pattern/config declares {declared_rank}, "
            f"but weight tensor has rank {actual_rank}.",
            code="incompatible_block",
            facts={"module": module_name, "declared_rank": declared_rank, "actual_rank": actual_rank},
        )
    denom = math.sqrt(float(actual_rank)) if use_rslora else float(actual_rank)
    return eff_alpha / denom


def quantize_q8_0(arr: Any) -> bytes:
    """Quantize a float32 array whose innermost dim ``arr.shape[-1]`` is divisible by 32 into Q8_0.

    Layout per 32-element block (34 bytes total):
    - 2 bytes: IEEE-754 little-endian float16 scale ``d = max(|x|) / 127.0``
    - 32 bytes: signed int8 quants ``round(x / d)`` clamped to ``[-127, 127]``
    """
    import numpy as np

    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim == 0 or f32.shape[-1] == 0 or f32.shape[-1] % _Q8_0_BLOCK_SIZE != 0:
        raise ActuatorRefusal(
            f"Q8_0 quantization requires innermost dim divisible by {_Q8_0_BLOCK_SIZE}, got shape {f32.shape}.",
            code="incompatible_block",
            facts={"shape": list(f32.shape)},
        )
    blocks = f32.reshape(-1, _Q8_0_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f16 = (amax / np.float32(127.0)).astype("<f2")
    scales_f32 = scales_f16.astype(np.float32)
    inv_scales = np.zeros_like(scales_f32)
    np.divide(np.float32(1.0), scales_f32, out=inv_scales, where=scales_f32 != 0.0)
    quants = np.clip(np.rint(blocks * inv_scales[:, None]), -127, 127).astype(np.int8)

    out = np.empty(blocks.shape[0], dtype=np.dtype([("d", "<f2"), ("qs", "i1", (_Q8_0_BLOCK_SIZE,))]))
    out["d"] = scales_f16
    out["qs"] = quants
    return out.tobytes()


def dequantize_q8_0(data: bytes | bytearray | memoryview, shape: Sequence[int]) -> Any:
    """Dequantize raw Q8_0 bytes back into a float32 numpy array of ``shape``."""
    import numpy as np

    shape_t = tuple(int(d) for d in shape)
    if not shape_t or shape_t[-1] % _Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"Q8_0 shape {shape_t} must have innermost dim divisible by 32.")
    n_blocks = math.prod(shape_t) // _Q8_0_BLOCK_SIZE
    block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (_Q8_0_BLOCK_SIZE,))])
    expected_bytes = n_blocks * block_dtype.itemsize
    if len(data) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} Q8_0 bytes for shape {shape_t}, got {len(data)}.")
    blocks = np.frombuffer(data, dtype=block_dtype)
    scales = blocks["d"].astype(np.float32)[:, None]
    vals = blocks["qs"].astype(np.float32) * scales
    return vals.reshape(shape_t)


def _float32_to_bf16_bytes(arr: Any) -> bytes:
    """Convert float32 array to IEEE-754 round-to-nearest-even little-endian bfloat16 bytes."""
    import numpy as np

    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = np.where(
        is_nan,
        (u32 >> np.uint32(16)) | np.uint32(0x0040),
        (u32 + rounding_bias) >> np.uint32(16),
    ).astype("<u2")
    return bf16.tobytes()


def encode_lora_tensor(arr: Any, lora_dtype: str) -> tuple[tuple[int, ...], int, bytes]:
    """Encode a C-order numpy array for GGUF storage, returning ``(gguf_dims, ggml_type, payload)``.

    GGUF stores dimensions in reversed (innermost-first) order: ``dims[0] == arr.shape[-1]``.
    For ``lora_dtype == "q8_0"``, any tensor whose ``dims[0] % 32 != 0`` falls back cleanly
    to ``f16``.
    """
    import numpy as np

    dtype_key = str(lora_dtype).strip().lower()
    if dtype_key not in LORA_GGUF_DTYPES:
        raise ActuatorRefusal(
            f"Unsupported lora_dtype {lora_dtype!r}; expected one of {', '.join(LORA_GGUF_DTYPES)}.",
            code="compat_conflict",
            facts={"lora_dtype": lora_dtype, "allowed": list(LORA_GGUF_DTYPES)},
        )
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise ActuatorRefusal(
            "Refusing to export LoRA tensor containing NaN or Inf values.",
            code="runtime_failed",
        )
    gguf_dims = tuple(int(d) for d in reversed(f32.shape))
    if dtype_key == "q8_0":
        if gguf_dims and gguf_dims[0] % _Q8_0_BLOCK_SIZE == 0:
            return gguf_dims, _GGML_Q8_0, quantize_q8_0(f32)
        return gguf_dims, _GGML_FLOAT16, f32.astype("<f2").tobytes()
    if dtype_key == "f16":
        return gguf_dims, _GGML_FLOAT16, f32.astype("<f2").tobytes()
    if dtype_key == "bf16":
        return gguf_dims, _GGML_BFLOAT16, _float32_to_bf16_bytes(f32)
    return gguf_dims, _GGML_FLOAT32, f32.astype("<f4").tobytes()


_TILED_V_HEAD_ARCHS = frozenset({"qwen4exp", "qwen35", "qwen35moe"})


def _read_merged_base_headers(
    base_gguf: str | Path | None,
) -> tuple[str | None, dict[str, GGUFTensorInfo], dict[str, int]]:
    """Read architecture, merged tensor directory, and SSM V-head metadata across GGUF shards."""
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
        header: GGUFHeader = read_gguf_header(shard)
        if arch is None:
            raw_arch = kv_get(header, "general.architecture")
            if isinstance(raw_arch, str) and raw_arch.strip():
                arch = raw_arch.strip()
        if arch:
            if "num_k" not in ssm_meta:
                num_k = kv_get(header, f"{arch}.ssm.group_count")
                num_v = kv_get(header, f"{arch}.ssm.time_step_rank")
                head_k = kv_get(header, f"{arch}.ssm.state_size")
                inner_v = kv_get(header, f"{arch}.ssm.inner_size")
                if (
                    isinstance(num_k, int)
                    and isinstance(num_v, int)
                    and isinstance(head_k, int)
                    and isinstance(inner_v, int)
                    and num_k > 0
                    and num_v > num_k
                    and num_v % num_k == 0
                    and inner_v > 0
                    and inner_v % num_v == 0
                ):
                    ssm_meta.update(
                        {
                            "num_k": num_k,
                            "num_v": num_v,
                            "ratio": num_v // num_k,
                            "head_k": head_k,
                            "head_v": inner_v // num_v,
                        }
                    )
            if "output_group_count" not in ssm_meta:
                o_groups = kv_get(header, f"{arch}.attention.output_group_count")
                o_rank = kv_get(header, f"{arch}.attention.output_lora_rank")
                if isinstance(o_groups, int) and isinstance(o_rank, int) and o_groups > 1 and o_rank > 0:
                    ssm_meta["output_group_count"] = o_groups
                    ssm_meta["output_lora_rank"] = o_rank
        for info in header.tensors:
            tensors[info.name] = info
    return arch, tensors, ssm_meta


def _tile_v_heads_np(arr: Any, axis: int, num_k: int, ratio: int, head_dim: int) -> Any:
    """Retile HF grouped ``(num_k, ratio, head_dim)`` to llama.cpp tiled ``(ratio, num_k, head_dim)``."""
    import numpy as np

    shape = list(arr.shape)
    expected = num_k * ratio * head_dim
    if shape[axis] != expected:
        return arr
    new_shape = shape[:axis] + [num_k, ratio, head_dim] + shape[axis + 1 :]
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    out_shape = shape[:axis] + [expected] + shape[axis + 1 :]
    return np.ascontiguousarray(arr.reshape(new_shape).transpose(perm).reshape(out_shape))


def _retile_linear_attn_lora(
    mod_name: str,
    a_arr: Any,
    b_arr: Any,
    architecture: str,
    ssm_meta: Mapping[str, int],
) -> tuple[Any, Any]:
    """Match llama.cpp tiled V-head order on ``qwen4exp``/``qwen35``/``qwen35moe`` linear_attn LoRAs."""
    import numpy as np

    if architecture not in _TILED_V_HEAD_ARCHS or "num_k" not in ssm_meta:
        return a_arr, b_arr
    nk = ssm_meta["num_k"]
    nv = ssm_meta["num_v"]
    r = ssm_meta["ratio"]
    hk = ssm_meta["head_k"]
    hv = ssm_meta["head_v"]
    if mod_name.endswith(".linear_attn.in_proj_qkv"):
        qk_ch = 2 * nk * hk
        if b_arr.shape[0] == qk_ch + nv * hv:
            b_v = _tile_v_heads_np(b_arr[qk_ch:], 0, nk, r, hv)
            b_arr = np.ascontiguousarray(np.concatenate([b_arr[:qk_ch], b_v], axis=0))
    elif mod_name.endswith(".linear_attn.in_proj_z"):
        b_arr = _tile_v_heads_np(b_arr, 0, nk, r, hv)
    elif mod_name.endswith((".linear_attn.in_proj_b", ".linear_attn.in_proj_a")):
        b_arr = _tile_v_heads_np(b_arr, 0, nk, r, 1)
    elif mod_name.endswith(".linear_attn.out_proj"):
        a_arr = _tile_v_heads_np(a_arr, 1, nk, r, hv)
    return a_arr, b_arr


def _infer_architecture(
    adapter_cfg: Mapping[str, Any],
    manifest: GgufBaseManifest | None,
    base_arch: str | None,
) -> str:
    if manifest is not None and manifest.architecture.strip():
        return manifest.architecture.strip()
    if base_arch and base_arch.strip():
        return base_arch.strip()
    explicit = adapter_cfg.get("architecture")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    base_ref = adapter_cfg.get("base_model_name_or_path")
    if isinstance(base_ref, str) and base_ref.strip():
        cfg_file = Path(base_ref) / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                model_type = str(cfg.get("model_type") or "").strip().lower()
                if model_type:
                    return _HF_MODEL_TYPE_TO_GGUF_ARCH.get(model_type, model_type)
            except (OSError, ValueError):
                pass
    raise ActuatorRefusal(
        "Could not determine GGUF general.architecture for this PEFT adapter: "
        "no actuator_gguf_base.json manifest, base_gguf header, or local base config.json was found. "
        "Pass --base-gguf PATH (or base_gguf=...) pointing to the target GGUF model.",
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
        for cand in (
            module_name,
            norm,
            f"{norm}.weight",
            norm[len("model.") :] if norm.startswith("model.") else f"model.{norm}",
            (
                f"{norm[len('model.'):]}.weight"
                if norm.startswith("model.")
                else f"model.{norm}.weight"
            ),
        ):
            mapped = manifest.hf_to_gguf.get(cand)
            if mapped:
                return mapped

    if norm in ("model.embed_tokens", "embed_tokens", "transformer.wte", "model.language_model.embed_tokens"):
        return "token_embd.weight"
    if norm in ("lm_head", "model.lm_head", "output"):
        return "output.weight"

    layer_match = _LAYER_RE.match(norm)
    if layer_match is None:
        return None
    bid, rest = layer_match.group(1), layer_match.group(2)

    direct = _LAYER_SUBMODULE_TO_GGUF.get(rest)
    if direct is not None:
        return f"blk.{bid}.{direct}"

    ind_match = _EXPERT_INDIVIDUAL_RE.match(rest)
    if ind_match is not None:
        exp_idx, proj = ind_match.group(1), ind_match.group(2)
        gguf_proj = _EXPERT_PROJ_MAP.get(proj)
        if gguf_proj is not None:
            per_exp = f"blk.{bid}.{gguf_proj}.{exp_idx}.weight"
            if base_tensors and per_exp in base_tensors:
                return per_exp
            return per_exp

    stacked_match = _EXPERT_STACKED_RE.match(rest)
    if stacked_match is not None:
        proj = stacked_match.group(1)
        gguf_proj = _EXPERT_PROJ_MAP.get(proj)
        if gguf_proj is not None:
            return f"blk.{bid}.{gguf_proj}_exps.weight"

    return None


def _match_target_parameters_for_module(
    base_mod: str,
    target_parameters: Sequence[str],
    *,
    expected_count: int,
    manifest: GgufBaseManifest | None = None,
    base_tensors: Mapping[str, GGUFTensorInfo] | None = None,
) -> list[str]:
    """Return ordered parameter leaf names from ``target_parameters`` that apply to ``base_mod``."""
    qualified: list[str] = []
    bare: list[str] = []
    for raw_tp in target_parameters:
        tp = _strip_peft_prefix(str(raw_tp).strip())
        if not tp:
            continue
        if "." in tp:
            tp_mod, tp_param = tp.rsplit(".", 1)
            if (base_mod == tp_mod or base_mod.endswith(f".{tp_mod}")) and tp_param not in qualified:
                qualified.append(tp_param)
        else:
            if tp not in bare:
                bare.append(tp)

    candidates = qualified if qualified else bare
    if len(candidates) > expected_count and (manifest is not None or base_tensors):
        filtered = []
        for param_name in candidates:
            full_mod = f"{base_mod}.{param_name}"
            mapped = resolve_hf_to_gguf_name(
                full_mod, manifest=manifest, base_tensors=base_tensors
            )
            if mapped is not None and (not base_tensors or mapped in base_tensors):
                filtered.append(param_name)
        if len(filtered) >= expected_count:
            candidates = filtered
    return candidates


def _parse_peft_pairs(
    weights: Mapping[str, Any],
    *,
    target_parameters: Sequence[str] | None = None,
    manifest: GgufBaseManifest | None = None,
    base_tensors: Mapping[str, GGUFTensorInfo] | None = None,
) -> dict[str, tuple[Any, Any, bool, bool]]:
    """Bundle raw PEFT weights into ``{norm_module: (lora_A, lora_B, is_embedding, is_param_wrapper)}``.

    Preserves nested ``ParamWrapper`` keys (``experts(.base_layer)*.lora_{A,B}.weight``) and
    resolves each nesting depth back to its exact parameter name using ``target_parameters``
    in reverse nesting order (depth 0 = outermost = last target_parameter; depth k-1 = innermost
    = first target_parameter).
    """
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    unexpected: list[str] = []
    for raw_key, tensor in weights.items():
        stripped = _strip_peft_prefix(raw_key)
        if "lora_magnitude_vector" in stripped:
            raise ActuatorRefusal(
                f"DoRA tensor {raw_key!r} cannot be exported to llama.cpp --lora GGUF "
                "(llama.cpp --lora supports standard LoRA A/B pairs only).",
                code="incompatible_block",
                facts={"tensor": raw_key},
            )
        m_lin = _LORA_KEY_RE.match(stripped)
        m_emb = None if m_lin is not None else _LORA_EMBED_KEY_RE.match(stripped)
        if m_lin is not None:
            mod = _normalize_module_key(m_lin.group("mod"))
            kind = m_lin.group("kind")
            is_emb = False
        elif m_emb is not None:
            mod = _normalize_module_key(m_emb.group("mod"))
            kind = m_emb.group("kind")
            is_emb = True
        else:
            # Skip non-LoRA base weight entries (e.g. *.base_layer.weight / *.base_layer.bias)
            if ".base_layer." in stripped or stripped.endswith(".base_layer"):
                continue
            unexpected.append(raw_key)
            continue

        # Count trailing `.base_layer` segments from nested PEFT ParamWrappers
        base_mod = mod
        depth = 0
        while base_mod.endswith(".base_layer"):
            base_mod = base_mod[: -len(".base_layer")]
            depth += 1

        slot = grouped.setdefault((base_mod, depth), {"A": None, "B": None, "is_emb": is_emb})
        if slot[kind] is not None:
            raise ActuatorRefusal(
                f"Multiple LoRA {kind} tensors found for module {mod!r}; export a single active adapter.",
                code="incompatible_block",
                facts={"module": mod, "kind": kind},
            )
        slot[kind] = tensor
        slot["is_emb"] = bool(slot["is_emb"] or is_emb)

    if unexpected:
        sample = ", ".join(unexpected[:5])
        raise ActuatorRefusal(
            f"Adapter contains non-LoRA trainable tensor(s) unsupported by llama.cpp --lora: {sample}.",
            code="incompatible_block",
            facts={"unexpected_tensors": unexpected[:10]},
        )

    # Group slots by base_mod to detect single- or multi-level ParamWrapper stacks.
    by_base: dict[str, dict[int, dict[str, Any]]] = {}
    for (base_mod, depth), slot in grouped.items():
        if slot["A"] is None or slot["B"] is None:
            missing = "lora_A" if slot["A"] is None else "lora_B"
            raise ActuatorRefusal(
                f"Incomplete LoRA pair for module {base_mod!r}: missing {missing}.",
                code="incompatible_block",
                facts={"module": base_mod, "missing": missing},
            )
        by_base.setdefault(base_mod, {})[depth] = slot

    tp_list = [str(p) for p in (target_parameters or ()) if str(p).strip()]
    pairs: dict[str, tuple[Any, Any, bool, bool]] = {}

    for base_mod, depth_map in by_base.items():
        max_depth = max(depth_map)
        is_pw = max_depth > 0
        if not is_pw and tp_list:
            # Single-parameter ParamWrapper (depth 0 only): detect when base_mod itself is a
            # container (e.g. `*.experts`) or explicitly referenced in target_parameters.
            matched_tp = _match_target_parameters_for_module(
                base_mod,
                tp_list,
                expected_count=1,
                manifest=manifest,
                base_tensors=base_tensors,
            )
            if matched_tp and (
                resolve_hf_to_gguf_name(base_mod, manifest=manifest, base_tensors=base_tensors) is None
                and any(
                    resolve_hf_to_gguf_name(
                        f"{base_mod}.{p}", manifest=manifest, base_tensors=base_tensors
                    )
                    is not None
                    for p in matched_tp
                )
            ):
                is_pw = True

        if not is_pw:
            slot = depth_map[0]
            pairs[base_mod] = (slot["A"], slot["B"], bool(slot["is_emb"]), False)
            continue

        if not tp_list:
            raise ActuatorRefusal(
                f"Nested ParamWrapper LoRA weights found on {base_mod!r}, but adapter_config.json "
                "does not declare target_parameters needed to map nesting depth to parameter names.",
                code="incompatible_block",
                facts={"module": base_mod, "depths": sorted(depth_map)},
            )
        matched_params = _match_target_parameters_for_module(
            base_mod,
            tp_list,
            expected_count=len(depth_map),
            manifest=manifest,
            base_tensors=base_tensors,
        )
        if len(matched_params) < max_depth + 1:
            raise ActuatorRefusal(
                f"ParamWrapper nesting depth {max_depth + 1} on {base_mod!r} exceeds matched "
                f"target_parameters {matched_params!r}.",
                code="incompatible_block",
                facts={"module": base_mod, "matched_params": matched_params, "depths": sorted(depth_map)},
            )
        # Reverse nesting order: depth 0 is outermost (last wrapped parameter),
        # depth k-1 is innermost (first wrapped parameter).
        # PEFT wraps module._parameters in registration order, whereas adapter_config.json's
        # target_parameters is often alphabetically sorted. Default to canonical MoE expert
        # registration order ("gate_proj", "up_proj", "gate_up_proj", "down_proj") whenever
        # matched target_parameters on an experts module are known expert projection names,
        # so exporting with base_tensors={} or square dims never swaps down_proj with gate/up.
        cand_params = list(matched_params[: max_depth + 1])
        canonical_rank = {
            "gate_proj": 0,
            "up_proj": 1,
            "gate_up_proj": 2,
            "down_proj": 3,
        }
        is_expert_mod = (
            base_mod == "experts"
            or base_mod.endswith(".experts")
            or ".experts." in base_mod
        )
        if is_expert_mod and all(p in canonical_rank for p in cand_params):
            ordered_rev = sorted(
                cand_params, key=lambda p: canonical_rank[p], reverse=True
            )
            fallback_rev = list(reversed(cand_params))
        else:
            ordered_rev = list(reversed(cand_params))
            fallback_rev = sorted(
                cand_params,
                key=lambda p: (canonical_rank.get(p, 99), p),
                reverse=True,
            )

        # When base_tensors is available, verify each depth's (in, out) matches its mapped base
        # tensor and adjust to fallback order if an unusual module registered parameters differently.
        if base_tensors and len(ordered_rev) > 1:
            def _order_matches_base(
                cand_order: Sequence[str],
                _dm: Mapping[int, Mapping[str, Any]] = depth_map,
                _bm: str = base_mod,
            ) -> bool:
                for d, slot in _dm.items():
                    p_name = cand_order[d]
                    g_name = resolve_hf_to_gguf_name(
                        f"{_bm}.{p_name}", manifest=manifest, base_tensors=base_tensors
                    )
                    b_info = base_tensors.get(g_name) if g_name else None
                    if b_info is not None and len(b_info.dims) >= 2:
                        a_t, b_t = slot["A"], slot["B"]
                        if (
                            a_t.ndim == 2
                            and b_t.ndim == 2
                            and (
                                int(a_t.shape[1]) != int(b_info.dims[0])
                                or int(b_t.shape[0]) != int(b_info.dims[1])
                            )
                        ):
                            return False
                return True

            if (
                not _order_matches_base(ordered_rev)
                and fallback_rev != ordered_rev
                and _order_matches_base(fallback_rev)
            ):
                ordered_rev = fallback_rev

        for depth, slot in sorted(depth_map.items()):
            param_name = ordered_rev[depth]
            resolved_mod = f"{base_mod}.{param_name}"
            if resolved_mod in pairs:
                raise ActuatorRefusal(
                    f"Duplicate resolved ParamWrapper target {resolved_mod!r}.",
                    code="incompatible_block",
                    facts={"module": resolved_mod},
                )
            pairs[resolved_mod] = (slot["A"], slot["B"], bool(slot["is_emb"]), True)

    if not pairs:
        raise ActuatorRefusal(
            "Adapter contains no LoRA A/B weight pairs to export.",
            code="incompatible_block",
        )
    return pairs


def _infer_fused_specs_from_base(
    pairs: Mapping[str, tuple[Any, Any, bool, bool]],
    base_tensors: Mapping[str, GGUFTensorInfo],
    existing_specs: Sequence[FusedSliceSpec],
) -> tuple[FusedSliceSpec, ...]:
    """Synthesize FusedSliceSpecs from a base GGUF header when manifest.fused_slices is absent."""
    if not base_tensors:
        return tuple(existing_specs)
    covered_gguf = {spec.gguf_tensor for spec in existing_specs}
    synthesized: list[FusedSliceSpec] = list(existing_specs)

    # Index adapted per-layer submodules by (bid, leaf_name) and (bid, relative_path).
    by_layer_key: dict[tuple[str, str], str] = {}
    for mod in pairs:
        m = _LAYER_RE.match(mod)
        if m is None:
            continue
        bid, rest = m.group(1), m.group(2)
        leaf = rest.rsplit(".", 1)[-1]
        by_layer_key[(bid, rest)] = mod
        by_layer_key.setdefault((bid, leaf), mod)

    for gguf_name, info in base_tensors.items():
        if gguf_name in covered_gguf or not gguf_name.startswith("blk."):
            continue
        parts = gguf_name.split(".", 2)
        if len(parts) != 3:
            continue
        bid, suffix = parts[1], parts[2]
        leaves = FUSED_GGUF_SPLITS.get(suffix)
        if leaves is None:
            continue
        matched_mods = [by_layer_key.get((bid, leaf)) for leaf in leaves]
        if not any(matched_mods):
            continue
        if not all(matched_mods):
            missing = [leaf for leaf, mod in zip(leaves, matched_mods, strict=True) if mod is None]
            raise ActuatorRefusal(
                f"Base GGUF tensor {gguf_name!r} fuses {list(leaves)}, but only a subset of "
                f"constituent modules is adapted (missing {missing}) and no actuator_gguf_base.json "
                f"fused_slices row offsets were provided.",
                code="incompatible_block",
                facts={"gguf_tensor": gguf_name, "missing_slices": missing},
            )
        hf_mods = tuple(m for m in matched_mods if m is not None)
        counts = tuple(int(pairs[m][1].shape[0]) for m in hf_mods)
        offsets: list[int] = []
        cursor = 0
        for cnt in counts:
            offsets.append(cursor)
            cursor += cnt
        total_rows = int(info.dims[1]) if len(info.dims) >= 2 else cursor
        if cursor != total_rows:
            raise ActuatorRefusal(
                f"Constituent LoRA output dims {list(counts)} sum to {cursor}, which does not "
                f"match fused base tensor {gguf_name!r} output dim {total_rows}.",
                code="incompatible_block",
                facts={"gguf_tensor": gguf_name, "sum_rows": cursor, "base_rows": total_rows},
            )
        synthesized.append(
            FusedSliceSpec(
                gguf_tensor=gguf_name,
                hf_modules=hf_mods,
                row_offsets=tuple(offsets),
                row_counts=counts,
                total_rows=total_rows,
            )
        )
    return tuple(synthesized)


def _validate_against_base(
    gguf_name: str,
    lora_a: Any,
    lora_b: Any,
    *,
    is_token_embd: bool,
    base_tensors: Mapping[str, GGUFTensorInfo],
    arch_meta: Mapping[str, int] | None = None,
) -> None:
    """Validate emitted LoRA A/B shapes against llama.cpp's exact loader checks."""
    base = base_tensors.get(gguf_name)
    if base is None:
        return
    base_dims = tuple(int(d) for d in base.dims)
    # llama.cpp loads DeepSeek-V4.1's 2D (group_in, o_groups * o_lora_rank) attn_output_a.weight
    # as a 3D (group_in, o_lora_rank, o_groups) tensor in memory.
    if (
        gguf_name.endswith(".attn_output_a.weight")
        and len(base_dims) == 2
        and arch_meta
        and "output_group_count" in arch_meta
        and "output_lora_rank" in arch_meta
    ):
        o_groups = int(arch_meta["output_group_count"])
        o_rank = int(arch_meta["output_lora_rank"])
        if base_dims[1] == o_groups * o_rank:
            base_dims = (base_dims[0], o_rank, o_groups)
    a_dims = tuple(reversed(lora_a.shape))
    b_dims = tuple(reversed(lora_b.shape))
    if is_token_embd:
        if len(base_dims) < 2 or base_dims[0] != b_dims[1] or base_dims[1] != a_dims[1]:
            raise ActuatorRefusal(
                f"Exported embedding LoRA {gguf_name!r} has incompatible dims "
                f"(lora_a={a_dims}, lora_b={b_dims}) for base tensor dims {base_dims}.",
                code="incompatible_block",
                facts={"tensor": gguf_name, "base_dims": list(base_dims)},
            )
        return
    if len(base_dims) != len(a_dims) or len(base_dims) != len(b_dims):
        raise ActuatorRefusal(
            f"Exported LoRA {gguf_name!r} rank/ndim mismatch: lora_a={a_dims}, lora_b={b_dims}, "
            f"base={base_dims}.",
            code="incompatible_block",
            facts={"tensor": gguf_name, "base_dims": list(base_dims)},
        )
    if base_dims[0] != a_dims[0] or base_dims[1] != b_dims[1] or a_dims[1] != b_dims[0]:
        raise ActuatorRefusal(
            f"Exported LoRA {gguf_name!r} dims mismatch base tensor: "
            f"lora_a={a_dims}, lora_b={b_dims}, base={base_dims}.",
            code="incompatible_block",
            facts={"tensor": gguf_name, "base_dims": list(base_dims)},
        )
    if len(base_dims) >= 3 and (base_dims[2:] != a_dims[2:] or base_dims[2:] != b_dims[2:]):
        raise ActuatorRefusal(
            f"Exported 3D LoRA {gguf_name!r} expert/group count mismatch: "
            f"lora_a={a_dims}, lora_b={b_dims}, base={base_dims}.",
            code="incompatible_block",
            facts={"tensor": gguf_name, "base_dims": list(base.dims)},
        )


def _lookup_pair(
    pairs: Mapping[str, tuple[Any, Any, bool, bool]],
    mod_raw: str,
) -> tuple[str, tuple[Any, Any, bool, bool]] | None:
    norm_m = _normalize_module_key(mod_raw)
    candidates = [norm_m]
    if norm_m.startswith("model."):
        candidates.append(norm_m[len("model.") :])
    else:
        candidates.append(f"model.{norm_m}")
    for cand in candidates:
        pair = pairs.get(cand)
        if pair is not None:
            return cand, pair
    return None


def export_peft_to_lora_gguf(
    adapter_dir: str | Path,
    output_path: str | Path,
    *,
    manifest: GgufBaseManifest | None = None,
    base_gguf: str | Path | None = None,
    lora_dtype: str = "q8_0",
) -> Path:
    """Convert a PEFT LoRA adapter directory directly into a ``llama.cpp --lora`` GGUF file.

    Args:
        adapter_dir: Directory containing ``adapter_config.json`` and
            ``adapter_model.safetensors`` (or ``adapter_model.bin``).
        output_path: Destination ``.gguf`` path written atomically.
        manifest: Optional :class:`GgufBaseManifest`; when omitted, read from
            ``adapter_dir/actuator_gguf_base.json`` if present.
        base_gguf: Optional path to the base ``.gguf`` file (or first shard) used to
            derive architecture, fused tensor layout, and shape verification when no
            manifest is present.
        lora_dtype: Tensor precision: ``"q8_0"`` (default), ``"f16"``, ``"bf16"``, or ``"f32"``.
            When ``"q8_0"``, any tensor whose GGUF ``dims[0] % 32 != 0`` falls back to ``"f16"``.

    Returns:
        Path to the written GGUF LoRA adapter file.
    """
    import numpy as np

    dtype_key = str(lora_dtype).strip().lower()
    if dtype_key not in LORA_GGUF_DTYPES:
        raise ActuatorRefusal(
            f"Unsupported lora_dtype {lora_dtype!r}; expected one of {', '.join(LORA_GGUF_DTYPES)}.",
            code="compat_conflict",
            facts={"lora_dtype": lora_dtype, "allowed": list(LORA_GGUF_DTYPES)},
        )

    src_dir = Path(adapter_dir).expanduser()
    cfg_path = src_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{src_dir} is not a PEFT adapter directory (missing adapter_config.json).",
            code="incompatible_block",
            facts={"adapter_dir": str(src_dir)},
        )
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(adapter_cfg, Mapping):
        raise ActuatorRefusal(
            f"{cfg_path} does not contain a valid JSON object.",
            code="incompatible_block",
        )
    peft_type = str(adapter_cfg.get("peft_type") or "LORA").strip().upper()
    if peft_type != "LORA":
        raise ActuatorRefusal(
            f"Direct GGUF LoRA export supports peft_type='LORA' only, got {peft_type!r}.",
            code="incompatible_block",
            facts={"peft_type": peft_type},
        )
    if bool(adapter_cfg.get("use_dora", False)):
        raise ActuatorRefusal(
            "Direct GGUF LoRA export does not support DoRA (use_dora=true); "
            "llama.cpp --lora supports standard LoRA A/B adapters only.",
            code="incompatible_block",
        )

    lora_alpha = float(adapter_cfg.get("lora_alpha", adapter_cfg.get("r", 16)))
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    alpha_pattern = dict(adapter_cfg.get("alpha_pattern") or {})
    rank_pattern = dict(adapter_cfg.get("rank_pattern") or {})
    alpha_gguf = float(lora_alpha) if lora_alpha != 0.0 else 1.0

    resolved_manifest = manifest
    if resolved_manifest is None:
        resolved_manifest = read_gguf_base_manifest(src_dir)
        if resolved_manifest is None and (src_dir.parent / "receipt.json").is_file():
            resolved_manifest = read_gguf_base_manifest(src_dir.parent)

    effective_base_gguf: str | Path | None = base_gguf
    if effective_base_gguf is None and resolved_manifest is not None and resolved_manifest.base_gguf_paths:
        first_candidate = Path(resolved_manifest.base_gguf_paths[0])
        if first_candidate.is_file():
            effective_base_gguf = first_candidate

    base_arch, base_tensors, ssm_meta = _read_merged_base_headers(effective_base_gguf)
    architecture = _infer_architecture(adapter_cfg, resolved_manifest, base_arch)

    raw_weights = _load_adapter_weights(src_dir)
    target_parameters = adapter_cfg.get("target_parameters")
    pairs = _parse_peft_pairs(
        raw_weights,
        target_parameters=target_parameters if isinstance(target_parameters, Sequence) and not isinstance(target_parameters, str) else None,
        manifest=resolved_manifest,
        base_tensors=base_tensors,
    )

    fused_specs = _infer_fused_specs_from_base(
        pairs,
        base_tensors,
        resolved_manifest.fused_slices if resolved_manifest is not None else (),
    )

    transposed_lora_a: set[str] = {"token_embd.weight"}
    if resolved_manifest is not None:
        transposed_lora_a.update(resolved_manifest.transposed_lora_a)

    # Index fused slices by normalized HF module name.
    fused_by_mod: dict[str, FusedSliceSpec] = {}
    for spec in fused_specs:
        if len(spec.hf_modules) != len(spec.row_offsets) or len(spec.hf_modules) != len(spec.row_counts):
            raise ActuatorRefusal(
                f"Malformed FusedSliceSpec for {spec.gguf_tensor!r}: "
                "hf_modules, row_offsets, and row_counts must have equal length.",
                code="incompatible_block",
            )
        for mod in spec.hf_modules:
            norm_m = _normalize_module_key(mod)
            fused_by_mod[norm_m] = spec

    emitted_pairs: dict[str, tuple[Any, Any, bool]] = {}
    consumed_mods: set[str] = set()

    # 1. Process fused tensors in a single block-diagonal pass (zero-padding unadapted slices).
    for spec in fused_specs:
        adapted_slices: list[tuple[int, int, str, Any, Any, float]] = []
        for mod_raw, row_off, row_cnt in zip(
            spec.hf_modules, spec.row_offsets, spec.row_counts, strict=True
        ):
            found = _lookup_pair(pairs, mod_raw)
            if found is None:
                continue
            norm_m, pair = found
            a_arr, b_arr, is_emb, _is_pw = pair
            if is_emb or a_arr.ndim != 2 or b_arr.ndim != 2:
                raise ActuatorRefusal(
                    f"Fused slice {norm_m!r} for {spec.gguf_tensor!r} must be a 2D linear LoRA pair, "
                    f"got A={a_arr.shape}, B={b_arr.shape}.",
                    code="incompatible_block",
                )
            if a_arr.shape[0] != b_arr.shape[1]:
                raise ActuatorRefusal(
                    f"Rank mismatch in fused slice {norm_m!r}: A={a_arr.shape}, B={b_arr.shape}.",
                    code="incompatible_block",
                )
            if b_arr.shape[0] != row_cnt:
                raise ActuatorRefusal(
                    f"Fused slice {norm_m!r} B rows ({b_arr.shape[0]}) != manifest row_count ({row_cnt}).",
                    code="incompatible_block",
                )
            if row_off < 0 or row_off + row_cnt > spec.total_rows:
                raise ActuatorRefusal(
                    f"Fused slice {norm_m!r} [{row_off}:{row_off + row_cnt}] exceeds total_rows={spec.total_rows}.",
                    code="incompatible_block",
                )
            r_k = int(a_arr.shape[0])
            s_k = resolve_lora_scale(
                norm_m,
                r_k,
                lora_alpha=lora_alpha,
                use_rslora=use_rslora,
                alpha_pattern=alpha_pattern,
                rank_pattern=rank_pattern,
            )
            adapted_slices.append((row_off, row_cnt, norm_m, a_arr, b_arr, s_k))
            consumed_mods.add(norm_m)

        if not adapted_slices:
            continue

        # Check non-overlapping row spans and shared input dimension.
        sorted_spans = sorted((off, off + cnt) for off, cnt, *_ in adapted_slices)
        for (_, prev_end), (next_start, _) in itertools.pairwise(sorted_spans):
            if next_start < prev_end:
                raise ActuatorRefusal(
                    f"Overlapping fused slice row ranges in {spec.gguf_tensor!r}.",
                    code="incompatible_block",
                )
        in_features = int(adapted_slices[0][3].shape[1])
        if any(int(item[3].shape[1]) != in_features for item in adapted_slices):
            raise ActuatorRefusal(
                f"Fused slices for {spec.gguf_tensor!r} do not share the same input dimension.",
                code="incompatible_block",
            )

        total_rank = sum(int(item[3].shape[0]) for item in adapted_slices)
        a_fused = np.concatenate([item[3] for item in adapted_slices], axis=0).astype(np.float32, copy=False)
        b_fused = np.zeros((spec.total_rows, total_rank), dtype=np.float32)
        r_cursor = 0
        for row_off, row_cnt, norm_m, a_arr, b_arr, s_k in adapted_slices:
            r_k = int(a_arr.shape[0])
            scale_factor = float(s_k * total_rank / alpha_gguf)
            _, b_retiled = _retile_linear_attn_lora(norm_m, a_arr, b_arr, architecture, ssm_meta)
            b_fused[row_off : row_off + row_cnt, r_cursor : r_cursor + r_k] = (
                b_retiled.astype(np.float32, copy=False) * np.float32(scale_factor)
            )
            r_cursor += r_k

        emitted_pairs[spec.gguf_tensor] = (a_fused, b_fused, False)

    # 2. Process all remaining unfused 2D and 3D LoRA pairs.
    # Also collect per-expert 2D pairs in case base_gguf expects a stacked 3D expert tensor.
    unmapped: list[str] = []
    per_expert_buckets: dict[tuple[str, str], dict[int, tuple[str, Any, Any, float]]] = {}

    for mod, (a_arr, b_arr, is_emb, is_pw) in sorted(pairs.items()):
        if mod in consumed_mods:
            continue

        # Check whether per-expert 2D LoRA targets a stacked 3D base tensor.
        layer_m = _LAYER_RE.match(mod)
        if layer_m is not None and a_arr.ndim == 2 and not is_pw:
            exp_m = _EXPERT_INDIVIDUAL_RE.match(layer_m.group(2))
            if exp_m is not None:
                bid = layer_m.group(1)
                exp_idx = int(exp_m.group(1))
                gguf_proj = _EXPERT_PROJ_MAP.get(exp_m.group(2))
                if gguf_proj is not None:
                    stacked_name = f"blk.{bid}.{gguf_proj}_exps.weight"
                    per_exp_name = f"blk.{bid}.{gguf_proj}.{exp_idx}.weight"
                    if stacked_name in base_tensors and per_exp_name not in base_tensors:
                        r_k = int(a_arr.shape[0])
                        if a_arr.shape[0] != b_arr.shape[1]:
                            raise ActuatorRefusal(
                                f"Rank mismatch for {mod!r}: A={a_arr.shape}, B={b_arr.shape}.",
                                code="incompatible_block",
                            )
                        s_k = resolve_lora_scale(
                            mod,
                            r_k,
                            lora_alpha=lora_alpha,
                            use_rslora=use_rslora,
                            alpha_pattern=alpha_pattern,
                            rank_pattern=rank_pattern,
                        )
                        per_expert_buckets.setdefault((bid, gguf_proj), {})[exp_idx] = (
                            mod,
                            a_arr,
                            b_arr,
                            s_k,
                        )
                        continue

        gguf_name = resolve_hf_to_gguf_name(
            mod, manifest=resolved_manifest, base_tensors=base_tensors
        )
        if gguf_name is None:
            unmapped.append(mod)
            continue

        # Unflatten PEFT ParamWrapper 2D expert LoRA layout:
        # A: (E*r, in) -> (E, r, in); B: (out, E*r) -> (out, r, E).transpose(2, 0, 1) -> (E, out, r)
        if is_pw and a_arr.ndim == 2 and b_arr.ndim == 2:
            if a_arr.shape[0] != b_arr.shape[1]:
                raise ActuatorRefusal(
                    f"ParamWrapper rank mismatch for {mod!r} -> {gguf_name!r}: A={a_arr.shape}, B={b_arr.shape}.",
                    code="incompatible_block",
                )
            base_info_pw = base_tensors.get(gguf_name)
            total_er = int(a_arr.shape[0])
            if base_info_pw is not None and len(base_info_pw.dims) == 3:
                n_exp_pw = int(base_info_pw.dims[2])
                if n_exp_pw <= 0 or total_er % n_exp_pw != 0:
                    raise ActuatorRefusal(
                        f"ParamWrapper LoRA {mod!r} rows ({total_er}) not divisible by base expert count {n_exp_pw}.",
                        code="incompatible_block",
                    )
                r_pw = total_er // n_exp_pw
            else:
                r_cfg = int(_match_pattern(rank_pattern, mod, adapter_cfg.get("r", 0)))
                if r_cfg <= 0 or total_er % r_cfg != 0:
                    raise ActuatorRefusal(
                        f"ParamWrapper LoRA {mod!r} rows ({total_er}) not divisible by declared rank {r_cfg}.",
                        code="incompatible_block",
                    )
                r_pw = r_cfg
                n_exp_pw = total_er // r_pw
            if n_exp_pw > 1:
                a_arr = np.ascontiguousarray(
                    a_arr.reshape(n_exp_pw, r_pw, int(a_arr.shape[1])), dtype=np.float32
                )
                b_arr = np.ascontiguousarray(
                    b_arr.reshape(int(b_arr.shape[0]), r_pw, n_exp_pw).transpose(2, 0, 1),
                    dtype=np.float32,
                )

        if a_arr.ndim == 2 and b_arr.ndim == 2:
            if a_arr.shape[0] != b_arr.shape[1]:
                raise ActuatorRefusal(
                    f"Rank mismatch for {mod!r} -> {gguf_name!r}: A={a_arr.shape}, B={b_arr.shape}.",
                    code="incompatible_block",
                )
            r_k = int(a_arr.shape[0])
            s_k = resolve_lora_scale(
                mod,
                r_k,
                lora_alpha=lora_alpha,
                use_rslora=use_rslora,
                alpha_pattern=alpha_pattern,
                rank_pattern=rank_pattern,
            )
            scale_factor = float(s_k * r_k / alpha_gguf)
            a_out = np.ascontiguousarray(a_arr, dtype=np.float32)
            b_out = np.ascontiguousarray(
                b_arr.astype(np.float32, copy=False) * np.float32(scale_factor),
                dtype=np.float32,
            )
            a_out, b_out = _retile_linear_attn_lora(mod, a_out, b_out, architecture, ssm_meta)
            is_tok = gguf_name in transposed_lora_a or is_emb
            if is_tok and gguf_name in transposed_lora_a:
                a_out = np.ascontiguousarray(a_out.T, dtype=np.float32)

            # DeepSeek-V4.1 grouped wo_a (`attn_output_a.weight`): llama.cpp loads this as 3D
            # `(group_in, o_lora_rank, o_groups)` (even when stored 2D on disk as `(group_in, o_groups*o_lora_rank)`),
            # while PEFT LoRA is 2D A=(r, group_in), B=(o_groups * o_lora_rank, r). Expand A across
            # o_groups and reshape B to (o_groups, o_lora_rank, r) for exact llama.cpp --lora parity!
            base_info_2d = base_tensors.get(gguf_name)
            grouped_3d: tuple[int, int, int] | None = None
            if not is_tok and base_info_2d is not None and len(base_info_2d.dims) == 3:
                grouped_3d = (int(base_info_2d.dims[0]), int(base_info_2d.dims[1]), int(base_info_2d.dims[2]))
            elif (
                not is_tok
                and gguf_name.endswith(".attn_output_a.weight")
                and "output_group_count" in ssm_meta
                and "output_lora_rank" in ssm_meta
            ):
                grouped_3d = (
                    int(a_out.shape[1]),
                    int(ssm_meta["output_lora_rank"]),
                    int(ssm_meta["output_group_count"]),
                )
            if grouped_3d is not None:
                g_in, g_out, n_groups = grouped_3d
                if a_out.shape == (r_k, g_in) and b_out.shape == (n_groups * g_out, r_k):
                    a_out = np.ascontiguousarray(
                        np.broadcast_to(a_out[None, :, :], (n_groups, r_k, g_in)).copy(),
                        dtype=np.float32,
                    )
                    b_out = np.ascontiguousarray(
                        b_out.reshape(n_groups, g_out, r_k),
                        dtype=np.float32,
                    )

            if gguf_name in emitted_pairs:
                raise ActuatorRefusal(
                    f"Duplicate GGUF target tensor {gguf_name!r} produced by module {mod!r}.",
                    code="incompatible_block",
                )
            emitted_pairs[gguf_name] = (a_out, b_out, gguf_name == "token_embd.weight")

        elif a_arr.ndim == 3 and b_arr.ndim == 3:
            if a_arr.shape[0] != b_arr.shape[0] or a_arr.shape[1] != b_arr.shape[2]:
                raise ActuatorRefusal(
                    f"Unsupported 3D MoE expert LoRA layout for {mod!r} -> {gguf_name!r}: "
                    f"expected A=(E, r, in) and B=(E, out, r), got A={a_arr.shape}, B={b_arr.shape}.",
                    code="incompatible_block",
                    facts={"module": mod, "a_shape": list(a_arr.shape), "b_shape": list(b_arr.shape)},
                )
            n_experts = int(a_arr.shape[0])
            r_k = int(a_arr.shape[1])
            s_k = resolve_lora_scale(
                mod,
                r_k,
                lora_alpha=lora_alpha,
                use_rslora=use_rslora,
                alpha_pattern=alpha_pattern,
                rank_pattern=rank_pattern,
            )
            scale_factor = float(s_k * r_k / alpha_gguf)
            a_out = np.ascontiguousarray(a_arr, dtype=np.float32)
            b_out = np.ascontiguousarray(
                b_arr.astype(np.float32, copy=False) * np.float32(scale_factor),
                dtype=np.float32,
            )
            a_out, b_out = _retile_linear_attn_lora(mod, a_out, b_out, architecture, ssm_meta)
            # If base GGUF stores unstacked per-expert tensors, unstack cleanly along dim 0.
            if (
                gguf_name.endswith("_exps.weight")
                and gguf_name not in base_tensors
                and f"{gguf_name[:-12]}.0.weight" in base_tensors
            ):
                prefix = gguf_name[:-12]
                for exp_idx in range(n_experts):
                    target_name = f"{prefix}.{exp_idx}.weight"
                    emitted_pairs[target_name] = (
                        np.ascontiguousarray(a_out[exp_idx]),
                        np.ascontiguousarray(b_out[exp_idx]),
                        False,
                    )
            else:
                emitted_pairs[gguf_name] = (a_out, b_out, False)
        else:
            raise ActuatorRefusal(
                f"Unsupported LoRA tensor dimensions for {mod!r}: A={a_arr.shape}, B={b_arr.shape}.",
                code="incompatible_block",
                facts={"module": mod, "a_shape": list(a_arr.shape), "b_shape": list(b_arr.shape)},
            )

    # Stack per-expert 2D LoRA buckets into 3D when base GGUF uses stacked *_exps.weight.
    for (bid, gguf_proj), exp_map in sorted(per_expert_buckets.items()):
        stacked_name = f"blk.{bid}.{gguf_proj}_exps.weight"
        base_info = base_tensors[stacked_name]
        if len(base_info.dims) != 3:
            raise ActuatorRefusal(
                f"Expected 3D base tensor for {stacked_name!r}, got dims {base_info.dims}.",
                code="incompatible_block",
            )
        n_experts = int(base_info.dims[2])
        sample_a, sample_b = next(iter(exp_map.values()))[1:3]
        r_k = int(sample_a.shape[0])
        in_f = int(sample_a.shape[1])
        out_f = int(sample_b.shape[0])
        a_stack = np.zeros((n_experts, r_k, in_f), dtype=np.float32)
        b_stack = np.zeros((n_experts, out_f, r_k), dtype=np.float32)
        for exp_idx, (mod, a_arr, b_arr, s_k) in exp_map.items():
            if not (0 <= exp_idx < n_experts):
                raise ActuatorRefusal(
                    f"Expert index {exp_idx} for {mod!r} out of range [0, {n_experts}).",
                    code="incompatible_block",
                )
            if a_arr.shape != (r_k, in_f) or b_arr.shape != (out_f, r_k):
                raise ActuatorRefusal(
                    f"Heterogeneous per-expert LoRA shapes under {stacked_name!r} cannot be stacked "
                    f"(expert {exp_idx} has A={a_arr.shape}, B={b_arr.shape}, expected A={(r_k, in_f)}, B={(out_f, r_k)}).",
                    code="incompatible_block",
                )
            a_stack[exp_idx] = a_arr
            b_stack[exp_idx] = b_arr * np.float32(s_k * r_k / alpha_gguf)
        emitted_pairs[stacked_name] = (a_stack, b_stack, False)

    if unmapped:
        sample = ", ".join(unmapped[:5])
        raise ActuatorRefusal(
            f"Could not map {len(unmapped)} PEFT module(s) to GGUF tensor names: {sample}. "
            "Ensure actuator_gguf_base.json is present in the adapter directory or supply a "
            "compatible base_gguf.",
            code="incompatible_block",
            facts={"unmapped_modules": unmapped[:20]},
        )

    if not emitted_pairs:
        raise ActuatorRefusal(
            "No LoRA tensors were mapped for GGUF export.",
            code="incompatible_block",
        )

    # 3. Validate shapes against base GGUF (when available) and encode tensors.
    planned_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for gguf_name in sorted(emitted_pairs):
        a_out, b_out, is_tok = emitted_pairs[gguf_name]
        _validate_against_base(
            gguf_name,
            a_out,
            b_out,
            is_token_embd=is_tok,
            base_tensors=base_tensors,
            arch_meta=ssm_meta,
        )
        a_dims, a_type, a_bytes = encode_lora_tensor(a_out, dtype_key)
        b_dims, b_type, b_bytes = encode_lora_tensor(b_out, dtype_key)
        planned_tensors.append((f"{gguf_name}.lora_a", a_dims, a_type, a_bytes))
        planned_tensors.append((f"{gguf_name}.lora_b", b_dims, b_type, b_bytes))

    # 4. Assemble exact llama.cpp --lora KV metadata + Actuator provenance.
    kv_entries: list[GGUFKVEntry] = [
        GGUFKVEntry(
            key="general.architecture",
            value_type=GGUF_VALUE_STRING,
            raw_value=encode_kv_value(GGUF_VALUE_STRING, architecture),
        ),
        GGUFKVEntry(
            key="general.type",
            value_type=GGUF_VALUE_STRING,
            raw_value=encode_kv_value(GGUF_VALUE_STRING, "adapter"),
        ),
        GGUFKVEntry(
            key="adapter.type",
            value_type=GGUF_VALUE_STRING,
            raw_value=encode_kv_value(GGUF_VALUE_STRING, "lora"),
        ),
        GGUFKVEntry(
            key="adapter.lora.alpha",
            value_type=GGUF_VALUE_FLOAT_32,
            raw_value=encode_kv_value(GGUF_VALUE_FLOAT_32, float(alpha_gguf)),
        ),
    ]
    if resolved_manifest is not None:
        base_label = resolved_manifest.base_gguf_file or (
            Path(resolved_manifest.base_gguf_paths[0]).name
            if resolved_manifest.base_gguf_paths
            else None
        )
        if base_label:
            kv_entries.append(
                GGUFKVEntry(
                    key="adapter.actuator.base_gguf",
                    value_type=GGUF_VALUE_STRING,
                    raw_value=encode_kv_value(GGUF_VALUE_STRING, base_label),
                )
            )
        if resolved_manifest.base_gguf_sha256:
            kv_entries.append(
                GGUFKVEntry(
                    key="adapter.actuator.base_gguf_sha256",
                    value_type=GGUF_VALUE_STRING,
                    raw_value=encode_kv_value(GGUF_VALUE_STRING, resolved_manifest.base_gguf_sha256),
                )
            )
        if resolved_manifest.base_gguf_size > 0:
            kv_entries.append(
                GGUFKVEntry(
                    key="adapter.actuator.base_gguf_size",
                    value_type=GGUF_VALUE_UNSIGNED_64,
                    raw_value=encode_kv_value(GGUF_VALUE_UNSIGNED_64, int(resolved_manifest.base_gguf_size)),
                )
            )
        if resolved_manifest.base_gguf_repo:
            kv_entries.append(
                GGUFKVEntry(
                    key="adapter.actuator.base_gguf_repo",
                    value_type=GGUF_VALUE_STRING,
                    raw_value=encode_kv_value(GGUF_VALUE_STRING, resolved_manifest.base_gguf_repo),
                )
            )

    return write_gguf_atomic(
        output_path,
        version=3,
        kv_entries=kv_entries,
        tensors=planned_tensors,
    )
