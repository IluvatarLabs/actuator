"""GGUF shard resolution, embedded tokenizer builder, tier planning, and tensor streaming helpers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import importlib
import logging
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from actuator.adapters.trl.fastpath._gguf_experts import (
    _TILED_V_HEAD_ARCHS,
    _ZERO_CENTERED_RMSNORM_ARCHS,
    ActuatorGGUFExpertParam,
    _untile_v_heads,
)
from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes
from actuator.adapters.trl.fastpath.gguf_archs import (
    GGUFShardTensor,
    MergedGGUFIndex,
    build_fused_slice_specs,
    map_gguf_tensor_to_hf,
    merge_gguf_headers,
    resolve_hf_submodule_for_gguf,
    synthesize_hf_config,
)
from actuator.adapters.trl.fastpath.gguf_formats import (
    dequantize_tensor_torch,
    is_quantized_ggml_type,
)
from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41
from actuator.compress._gguf_contracts import (
    GGUF_SHARD_RE,
    FusedSliceSpec,
    TensorTierSpec,
    TierKind,
    expand_gguf_shard_patterns,
    is_packed_expert_param,
    resolve_gguf_shard_paths,
)
from actuator.compress._gguf_io import UNQUANTIZED_TYPES
from actuator.errors import ActuatorRefusal

_LOG = logging.getLogger(__name__)


def _split_repo_revision(ref: str) -> tuple[str, str | None]:
    if "@" in ref:
        head, tail = ref.rsplit("@", 1)
        if head and tail and "/" not in tail:
            return head, tail
    return ref, None


def _require_complete_gguf_shards(
    anchor: Path, shards: tuple[Path, ...], *, source_desc: str
) -> tuple[Path, ...]:
    probe = anchor if GGUF_SHARD_RE.match(anchor.name) else (shards[0] if shards else anchor)
    match = GGUF_SHARD_RE.match(probe.name)
    if match is None:
        return shards
    total = int(match.group("total"))
    prefix = match.group("prefix")
    width = len(match.group("index"))
    expected: list[Path] = []
    missing: list[str] = []
    for idx in range(1, total + 1):
        sib = probe.parent / f"{prefix}-{idx:0{width}d}-of-{total:0{width}d}.gguf"
        (expected if sib.is_file() else missing).append(sib if sib.is_file() else sib.name)
    if missing:
        raise FileNotFoundError(
            f"Multi-shard GGUF {source_desc!r} is incomplete: missing shard(s) "
            f"{', '.join(missing)} in {probe.parent}."
        )
    return tuple(expected)


def _resolve_gguf_shards(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    local_files_only: bool = False,
) -> tuple[tuple[Path, ...], str | None]:
    """Resolve ``source`` (+ optional ``gguf_file``) to ordered local GGUF shard paths."""
    src_str = str(source).strip()
    src_path = Path(src_str)

    if src_path.is_file() and src_path.suffix.lower() == ".gguf":
        resolved = resolve_gguf_shard_paths(src_path) or (src_path,)
        return _require_complete_gguf_shards(src_path, resolved, source_desc=src_str), None

    if src_path.is_dir():
        if gguf_file:
            candidate = src_path / gguf_file
            shards = resolve_gguf_shard_paths(candidate)
            if shards:
                return _require_complete_gguf_shards(
                    candidate, shards, source_desc=str(candidate)
                ), None
            if GGUF_SHARD_RE.match(candidate.name) is not None:
                _require_complete_gguf_shards(candidate, (), source_desc=str(candidate))
        shards = resolve_gguf_shard_paths(src_path)
        if shards:
            return _require_complete_gguf_shards(shards[0], shards, source_desc=src_str), None
        raise FileNotFoundError(f"No .gguf files found in directory {src_path}.")

    repo_id, revision = _split_repo_revision(src_str)
    if not gguf_file:
        raise ActuatorRefusal(
            f"Remote GGUF repo {src_str!r} requires gguf_file to select a quant variant.",
            code="incompatible_block",
            facts={"source": src_str},
        )
    rel_file = gguf_file.strip().lstrip("/")
    patterns = expand_gguf_shard_patterns(rel_file)

    from huggingface_hub import snapshot_download, try_to_load_from_cache

    if local_files_only:
        cached = try_to_load_from_cache(repo_id=repo_id, filename=rel_file, revision=revision)
        if isinstance(cached, str) and Path(cached).is_file():
            posix_parent, _, fname = rel_file.rpartition("/")
            m_shard = GGUF_SHARD_RE.match(fname)
            if m_shard is None:
                return (Path(cached),), repo_id
            total = int(m_shard.group("total"))
            prefix = m_shard.group("prefix")
            width = len(m_shard.group("index"))
            shard_paths: list[Path] = []
            for idx in range(1, total + 1):
                s_name = f"{prefix}-{idx:0{width}d}-of-{total:0{width}d}.gguf"
                s_rel = f"{posix_parent}/{s_name}" if posix_parent else s_name
                s_cached = try_to_load_from_cache(
                    repo_id=repo_id, filename=s_rel, revision=revision
                )
                if not isinstance(s_cached, str) or not Path(s_cached).is_file():
                    raise FileNotFoundError(
                        f"Cached multi-shard GGUF {src_str!r} is missing shard {s_rel!r} "
                        f"under local_files_only=True."
                    )
                shard_paths.append(Path(s_cached))
            return tuple(shard_paths), repo_id

    try:
        snap_dir = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=list(patterns),
                local_files_only=local_files_only,
            )
        )
    except Exception as exc:
        if local_files_only:
            raise FileNotFoundError(
                (
                    f"GGUF file {rel_file!r} for {src_str!r} is not cached locally "
                    "(local_files_only=True)."
                )
            ) from exc
        raise

    first_local = snap_dir / rel_file
    shards = resolve_gguf_shard_paths(first_local)
    if not shards:
        label = "Local cached" if local_files_only else "Downloaded"
        raise FileNotFoundError(
            f"{label} snapshot {snap_dir} for {src_str!r} did not contain {rel_file!r}."
        )
    return _require_complete_gguf_shards(
        first_local, shards, source_desc=f"{src_str}:{rel_file}"
    ), repo_id


def load_gguf_model_config(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Any:
    """Synthesize a Hugging Face ``PretrainedConfig`` directly from GGUF KV headers."""
    del tokenizer, trust_remote_code
    register_deepseek_v41()
    shards, _ = _resolve_gguf_shards(source, gguf_file=gguf_file, local_files_only=local_files_only)
    index = merge_gguf_headers(shards)
    return synthesize_hf_config(index.kv, index.tensors)


def load_gguf_tokenizer(
    source: str | Path,
    *,
    gguf_file: str | None = None,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Any:
    """Load an explicit HF tokenizer or build a native ``PreTrainedTokenizerFast`` from GGUF KVs."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if tokenizer:
        tok_str = str(tokenizer).strip()
        if Path(tok_str).exists():
            return AutoTokenizer.from_pretrained(
                tok_str, trust_remote_code=trust_remote_code, local_files_only=local_files_only
            )
        tok_repo, tok_rev = _split_repo_revision(tok_str)
        kw: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if tok_rev is not None:
            kw["revision"] = tok_rev
        return AutoTokenizer.from_pretrained(tok_repo, **kw)

    shards, _ = _resolve_gguf_shards(source, gguf_file=gguf_file, local_files_only=local_files_only)
    kv = merge_gguf_headers(shards).kv
    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise ActuatorRefusal(
            f"GGUF file {shards[0]} does not contain embedded tokenizer.ggml.tokens; "
            f"pass --tokenizer <repo_or_path>.",
            code="incompatible_block",
            facts={"path": str(shards[0])},
        )

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    model_kind = str(kv.get("tokenizer.ggml.model", "gpt2")).strip().lower()
    merges_raw = kv.get("tokenizer.ggml.merges")
    scores_raw = kv.get("tokenizer.ggml.scores")
    token_types = kv.get("tokenizer.ggml.token_type")
    vocab_list = [str(t) for t in tokens]
    vocab_dict = {tok: idx for idx, tok in enumerate(vocab_list)}

    def _tok_at(tid: Any) -> str | None:
        if tid is None:
            return None
        i = int(tid)
        return vocab_list[i] if 0 <= i < len(vocab_list) else None

    bos_tok = _tok_at(kv.get("tokenizer.ggml.bos_token_id"))
    eos_tok = _tok_at(kv.get("tokenizer.ggml.eos_token_id"))
    pad_tok = _tok_at(kv.get("tokenizer.ggml.pad_token_id"))
    unk_id = kv.get("tokenizer.ggml.unk_token_id")
    unk_tok = _tok_at(unk_id)

    use_bpe = model_kind in ("gpt2", "bpe") or (
        isinstance(merges_raw, (list, tuple)) and len(merges_raw) > 0
    )
    if use_bpe:
        merges = [
            (parts[0], parts[1])
            for m in (merges_raw if isinstance(merges_raw, (list, tuple)) else ())
            if len((parts := str(m).split(" "))) == 2
        ]
        tok_obj = Tokenizer(
            models.BPE(vocab=vocab_dict, merges=merges, unk_token=unk_tok, byte_fallback=True)
        )
        if model_kind == "gpt2":
            tok_obj.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok_obj.decoder = decoders.ByteLevel()
        else:
            tok_obj.pre_tokenizer = pre_tokenizers.Metaspace()
            tok_obj.decoder = decoders.Metaspace()
    elif model_kind in ("llama", "spm", "unigram"):
        scores = (
            [float(s) for s in scores_raw]
            if isinstance(scores_raw, (list, tuple)) and len(scores_raw) == len(vocab_list)
            else [-float(i) for i in range(len(vocab_list))]
        )
        u_id = int(unk_id) if unk_id is not None and 0 <= int(unk_id) < len(vocab_list) else 0
        tok_obj = Tokenizer(
            models.Unigram(list(zip(vocab_list, scores)), unk_id=u_id, byte_fallback=True)
        )
        tok_obj.pre_tokenizer = pre_tokenizers.Metaspace()
        tok_obj.decoder = decoders.Metaspace()
    else:
        tok_obj = Tokenizer(models.WordLevel(vocab=vocab_dict, unk_token=unk_tok or "<unk>"))
        tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()

    special_tokens: list[str] = []
    if isinstance(token_types, (list, tuple)) and len(token_types) == len(vocab_list):
        special_tokens = [tok for tok, ttype in zip(vocab_list, token_types) if int(ttype) == 3]
    for st in (bos_tok, eos_tok, pad_tok, unk_tok):
        if st is not None and st not in special_tokens:
            special_tokens.append(st)
    if special_tokens:
        tok_obj.add_special_tokens(special_tokens)

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token=bos_tok,
        eos_token=eos_tok,
        pad_token=pad_tok if pad_tok is not None else eos_tok,
        unk_token=unk_tok,
    )
    chat_template = kv.get("tokenizer.chat_template")
    if isinstance(chat_template, str) and chat_template.strip():
        fast_tok.chat_template = chat_template
    return fast_tok


def _read_tensor_bytes(entry: GGUFShardTensor) -> torch.Tensor:
    nbytes = int(entry.info.nbytes)
    buf = torch.empty(nbytes, dtype=torch.uint8)
    if nbytes == 0:
        return buf
    mv = memoryview(buf.numpy())
    with entry.shard_path.open("rb") as fh:
        fh.seek(entry.abs_offset)
        pos = 0
        while pos < nbytes:
            got = fh.readinto(mv[pos:])
            if not got:
                raise EOFError(
                    f"Short read for GGUF tensor {entry.info.name!r}: got {pos} of {nbytes} bytes."
                )
            pos += int(got)
    return buf


def _decode_unquantized_tensor(
    raw_u8: torch.Tensor,
    ggml_type: int,
    hf_shape: tuple[int, ...],
    *,
    target_dtype: torch.dtype,
    preserve_f32: bool = False,
) -> torch.Tensor:
    out_dt = torch.float32 if preserve_f32 else target_dtype
    if ggml_type == 0:
        t = raw_u8.view(torch.float32).reshape(hf_shape)
        return t if preserve_f32 else t.to(target_dtype)
    if ggml_type == 1:
        return raw_u8.view(torch.float16).reshape(hf_shape).to(out_dt)
    if ggml_type == 30:
        return raw_u8.view(torch.bfloat16).reshape(hf_shape).to(out_dt)
    return dequantize_tensor_torch(raw_u8, ggml_type, hf_shape, dtype=out_dt)


def _plan_layer_tiers(
    index: MergedGGUFIndex,
    num_layers: int,
    *,
    offload_layers: str | int,
    vram_limit_bytes: int | None,
    device: torch.device,
    compute_dtype_itemsize: int = 2,
    _avail_ram_bytes: int | None = None,
) -> dict[int, TierKind]:
    per_layer_bytes = [0] * num_layers
    non_layer_vram = 0
    for name, entry in index.tensors.items():
        if name.endswith(".scale"):
            continue
        m = map_gguf_tensor_to_hf(name, index.architecture)
        if m is None or m.is_frozen_table:
            continue
        if m.layer_index is not None:
            if 0 <= m.layer_index < num_layers:
                per_layer_bytes[m.layer_index] += entry.info.nbytes
            continue
        if name == "token_embd.weight":
            non_layer_vram += math.prod(entry.info.dims) * max(2, int(compute_dtype_itemsize))
            if "output.weight" not in index.tensors and is_quantized_ggml_type(
                entry.info.ggml_type
            ):
                non_layer_vram += entry.info.nbytes
        elif name == "output.weight" and not is_quantized_ggml_type(entry.info.ggml_type):
            non_layer_vram += math.prod(entry.info.dims) * max(2, int(compute_dtype_itemsize))
        else:
            non_layer_vram += entry.info.nbytes

    norm_offload: str | int = "none" if offload_layers in (False, "off", None) else offload_layers
    if norm_offload == "none" or norm_offload == 0:
        return {i: "vram" for i in range(num_layers)}

    avail_ram = (
        int(_avail_ram_bytes) if _avail_ram_bytes is not None else _available_host_ram_bytes()
    )
    if avail_ram > 24 * 1024**3:
        host_ram_budget = min(int(avail_ram * 0.50), max(0, avail_ram - 16 * 1024**3))
    elif avail_ram > 0:
        host_ram_budget = int(avail_ram * 0.55)
    else:
        host_ram_budget = 16 * 1024**3

    if isinstance(norm_offload, int) and not isinstance(norm_offload, bool):
        resident_count = num_layers - max(0, min(num_layers, int(norm_offload)))
    else:
        if vram_limit_bytes is not None:
            cuda_ctx_bytes = int(0.85 * 1024**3) if int(vram_limit_bytes) >= 12 * 1024**3 else 0
            vram_avail = max(0, int(vram_limit_bytes) - cuda_ctx_bytes)
        elif device.type == "cuda" and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(device)
            vram_avail = int(free_b)
        else:
            vram_avail = 0
        if vram_avail >= 4 * 1024**3:
            reserve_bytes = min(
                int(4.75 * 1024**3), max(int(2.25 * 1024**3), int(vram_avail * 0.28))
            )
        elif vram_avail > 0:
            reserve_bytes = min(2 * 1024**3, max(256 * 1024**2, int(vram_avail * 0.15)))
        else:
            reserve_bytes = 0
        if vram_avail > 0 and sum(per_layer_bytes) <= max(
            0, vram_avail - non_layer_vram - reserve_bytes
        ):
            resident_count = num_layers
        else:
            streaming_pool = 2 * (max(per_layer_bytes) if per_layer_bytes else 0)
            vram_budget = max(0, vram_avail - non_layer_vram - streaming_pool - reserve_bytes)
            used_vram = resident_count = 0
            for i in range(num_layers):
                if used_vram + per_layer_bytes[i] <= vram_budget:
                    used_vram += per_layer_bytes[i]
                    resident_count += 1
                else:
                    break

    tiers: dict[int, TierKind] = {}
    used_ram = 0
    for i in range(num_layers):
        if i < resident_count:
            tiers[i] = "vram"
        elif used_ram + per_layer_bytes[i] <= host_ram_budget:
            tiers[i] = "ram"
            used_ram += per_layer_bytes[i]
        else:
            tiers[i] = "ssd"
    return tiers


def _resolve_frozen_table_tier(
    nbytes: int,
    *,
    engram_offload: str,
    device: torch.device,
    vram_limit_bytes: int | None,
) -> TierKind:
    mode = "none" if engram_offload in (False, "off", None) else str(engram_offload).strip().lower()
    if mode in ("gpu", "none"):
        return "vram"
    if mode == "ram":
        return "ram"
    if mode == "ssd":
        return "ssd"
    if vram_limit_bytes is not None:
        vram_free = vram_limit_bytes
    elif device.type == "cuda" and torch.cuda.is_available():
        vram_free, _ = torch.cuda.mem_get_info(device)
    else:
        vram_free = 0
    if vram_free > 0 and nbytes < int(vram_free * 0.05):
        return "vram"
    avail_ram = _available_host_ram_bytes()
    ram_budget = avail_ram if avail_ram > 0 else (16 * 1024**3)
    return "ram" if nbytes < int(ram_budget * 0.50) else "ssd"


def _quant_summary(index: MergedGGUFIndex) -> str:
    counts = Counter(
        e.info.type_name
        for e in index.tensors.values()
        if e.info.ggml_type not in UNQUANTIZED_TYPES
    )
    return "+".join(name for name, _ in counts.most_common(3)) if counts else "unquantized"


@dataclass
class _GgufLoadCtx:
    model: Any
    index: MergedGGUFIndex
    config: Any
    scale_tensors: dict[str, GGUFShardTensor]
    target_device: torch.device
    cdtype: torch.dtype
    linear_cls: type
    output_head_cls: type
    output_head_mod: Any
    hf_to_gguf: dict[str, str] = field(default_factory=dict)
    fused_slices: list[FusedSliceSpec] = field(default_factory=list)
    tier_specs: list[TensorTierSpec] = field(default_factory=list)
    processed_concat: set[str] = field(default_factory=set)

    def place(self, tensor: torch.Tensor, tier: TierKind) -> torch.Tensor:
        return tensor.to(device=self.target_device) if tier == "vram" else tensor


def _make_tier_spec(
    name: str,
    layer_index: int | None,
    tier: TierKind,
    entry: GGUFShardTensor,
    logical_shape: tuple[int, ...],
) -> TensorTierSpec:
    return TensorTierSpec(
        name=name,
        layer_index=layer_index,
        tier=tier,
        nbytes=entry.info.nbytes,
        ggml_type=entry.info.ggml_type,
        logical_shape=logical_shape,
        file_path=str(entry.shard_path) if tier == "ssd" else None,
        data_offset=entry.abs_offset if tier == "ssd" else 0,
        alignment=4096 if tier == "ssd" else entry.alignment,
        is_frozen_table=False,
    )


def _load_fused_linear_tensor(
    ctx: _GgufLoadCtx,
    gname: str,
    entry: GGUFShardTensor,
    mapping: Any,
    hf_shape: tuple[int, int],
    tier: TierKind,
    w_scale: torch.Tensor | None,
) -> None:
    total_rows, in_features = hf_shape
    fspec = build_fused_slice_specs(ctx.model, gname, mapping.hf_targets, total_rows)
    if fspec is None:
        return
    ctx.fused_slices.append(fspec)
    for mod_path in fspec.hf_modules:
        ctx.hf_to_gguf[f"{mod_path}.weight"] = gname

    ggml_type = entry.info.ggml_type
    is_quant = is_quantized_ggml_type(ggml_type)
    spec_t = _make_tier_spec(gname, mapping.layer_index, tier, entry, hf_shape)
    ctx.tier_specs.append(spec_t)
    shared_packed = (
        torch.empty((entry.info.nbytes,), dtype=torch.uint8, device="meta")
        if tier == "ssd"
        else ctx.place(_read_tensor_bytes(entry), tier)
    )

    for mod_path, r_off, r_cnt in zip(fspec.hf_modules, fspec.row_offsets, fspec.row_counts):
        resolved = resolve_hf_submodule_for_gguf(ctx.model, mod_path)
        if resolved is None:
            continue
        parent, attr = resolved
        if is_quant or tier == "ssd":
            setattr(
                parent,
                attr,
                ctx.linear_cls(
                    in_features=in_features,
                    out_features=total_rows,
                    ggml_type=ggml_type,
                    packed_weight=shared_packed,
                    bias=None,
                    compute_dtype=ctx.cdtype,
                    row_offset=r_off,
                    row_count=r_cnt,
                    weight_scale=w_scale,
                    gguf_name=gname,
                    tier_spec=spec_t,
                    target_device=ctx.target_device,
                ),
            )
        else:
            full_w = _decode_unquantized_tensor(
                shared_packed.cpu(), ggml_type, hf_shape, target_dtype=ctx.cdtype
            )
            sliced_w = ctx.place(full_w[r_off : r_off + r_cnt].contiguous(), tier)
            getattr(parent, attr)._parameters["weight"] = nn.Parameter(
                sliced_w, requires_grad=False
            )


def _load_concat_tensor(
    ctx: _GgufLoadCtx, entry: GGUFShardTensor, mapping: Any, tier: TierKind
) -> None:
    hf_path = mapping.hf_targets[0]
    if hf_path in ctx.processed_concat:
        return
    resolved = resolve_hf_submodule_for_gguf(ctx.model, hf_path)
    if resolved is None or not all(src in ctx.index.tensors for src in mapping.concat_sources):
        return
    parent, attr = resolved
    parts: list[torch.Tensor] = []
    for src_name in mapping.concat_sources:
        src_entry = ctx.index.tensors[src_name]
        src_shape = tuple(int(d) for d in reversed(src_entry.info.dims))
        part = _decode_unquantized_tensor(
            _read_tensor_bytes(src_entry),
            src_entry.info.ggml_type,
            src_shape,
            target_dtype=ctx.cdtype,
        )
        src_sc = ctx.scale_tensors.get(src_name.removesuffix(".weight"))
        if src_sc is not None:
            sc_shape = tuple(int(d) for d in reversed(src_sc.info.dims))
            sc_t = _decode_unquantized_tensor(
                _read_tensor_bytes(src_sc),
                src_sc.info.ggml_type,
                sc_shape,
                target_dtype=torch.float32,
                preserve_f32=True,
            )
            part = part * sc_t.to(part.dtype)
        parts.append(part)
    concat_w = torch.cat(parts, dim=0).contiguous()
    dec_tier: TierKind = "ram" if tier == "ssd" else tier
    placed = ctx.place(concat_w, dec_tier)
    if attr in getattr(parent, "_parameters", {}):
        parent._parameters[attr] = nn.Parameter(placed, requires_grad=False)
    elif attr in getattr(parent, "_buffers", {}):
        parent._buffers[attr] = placed
    ctx.tier_specs.append(
        TensorTierSpec(
            name=hf_path,
            layer_index=mapping.layer_index,
            tier=dec_tier,
            nbytes=int(concat_w.numel() * concat_w.element_size()),
            ggml_type=entry.info.ggml_type,
            logical_shape=tuple(int(d) for d in concat_w.shape),
            file_path=None,
            data_offset=0,
            alignment=entry.alignment,
            is_frozen_table=False,
        )
    )
    ctx.hf_to_gguf[hf_path] = mapping.concat_sources[0]
    ctx.processed_concat.add(hf_path)


def _load_expert_stack_tensor(
    ctx: _GgufLoadCtx,
    entry: GGUFShardTensor,
    mapping: Any,
    hf_shape: tuple[int, int, int],
    tier: TierKind,
    w_scale: torch.Tensor | None,
    target_slot: tuple[Any, str, str],
) -> None:
    parent, attr, hf_path = target_slot
    if attr in ("gate_proj", "up_proj") and "gate_up_proj" in getattr(parent, "_parameters", {}):
        parent._parameters.pop("gate_up_proj", None)
        parent._actuator_split_gate_up = True

    is_transposed = bool(getattr(parent, "is_transposed", False))
    exp_logical_shape = (hf_shape[0], hf_shape[2], hf_shape[1]) if is_transposed else hf_shape
    spec_t = _make_tier_spec(hf_path, mapping.layer_index, tier, entry, exp_logical_shape)
    ctx.tier_specs.append(spec_t)
    raw_exp = (
        torch.empty((entry.info.nbytes,), dtype=torch.uint8, device="meta")
        if tier == "ssd"
        else ctx.place(_read_tensor_bytes(entry), tier)
    )
    ggml_type = entry.info.ggml_type
    if is_quantized_ggml_type(ggml_type) or tier == "ssd":
        parent._parameters[attr] = ActuatorGGUFExpertParam(
            raw_exp,
            ggml_type=ggml_type,
            logical_shape=exp_logical_shape,
            compute_dtype=ctx.cdtype,
            packed_scales=w_scale,
            packed_transposed=is_transposed,
            tier_spec=spec_t,
        )
    else:
        w_dec = _decode_unquantized_tensor(
            raw_exp.cpu(), ggml_type, hf_shape, target_dtype=ctx.cdtype
        )
        if is_transposed:
            w_dec = w_dec.transpose(-1, -2).contiguous()
        parent._parameters[attr] = nn.Parameter(ctx.place(w_dec, tier), requires_grad=False)

    if getattr(parent, "_actuator_split_gate_up", False):
        order = ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
        reordered = {k: parent._parameters[k] for k in order if k in parent._parameters}
        reordered.update({k: v for k, v in parent._parameters.items() if k not in reordered})
        parent._parameters.clear()
        parent._parameters.update(reordered)


def _load_single_linear_tensor(
    ctx: _GgufLoadCtx,
    gname: str,
    entry: GGUFShardTensor,
    mapping: Any,
    eff_shape: tuple[int, int],
    tier: TierKind,
    w_scale: torch.Tensor | None,
    target_slot: tuple[Any, str],
) -> None:
    parent, hf_path = target_slot
    out_f, in_f = eff_shape
    ggml_type = entry.info.ggml_type
    spec_t = _make_tier_spec(hf_path, mapping.layer_index, tier, entry, eff_shape)
    ctx.tier_specs.append(spec_t)

    if is_quantized_ggml_type(ggml_type) or tier == "ssd":
        raw_w = (
            torch.empty((entry.info.nbytes,), dtype=torch.uint8, device="meta")
            if tier == "ssd"
            else ctx.place(_read_tensor_bytes(entry), tier)
        )
        mod_path = hf_path[: -len(".weight")]
        mod_resolved = resolve_hf_submodule_for_gguf(ctx.model, mod_path)
        if mod_resolved is not None:
            grandparent, mod_attr = mod_resolved
            is_head = parent is ctx.output_head_mod or mod_path == "lm_head"
            lin_cls = ctx.output_head_cls if is_head else ctx.linear_cls
            existing_bias = (
                parent.bias.data
                if (parent.bias is not None and parent.bias.device.type != "meta")
                else None
            )
            new_lin = lin_cls(
                in_features=in_f,
                out_features=out_f,
                ggml_type=ggml_type,
                packed_weight=raw_w,
                bias=existing_bias,
                compute_dtype=ctx.cdtype,
                weight_scale=w_scale,
                gguf_name=gname,
                tier_spec=spec_t,
                target_device=ctx.target_device,
            )
            setattr(grandparent, mod_attr, new_lin)
            if is_head:
                ctx.output_head_mod = new_lin
    else:
        w_dec = _decode_unquantized_tensor(
            _read_tensor_bytes(entry), ggml_type, eff_shape, target_dtype=ctx.cdtype
        )
        parent._parameters["weight"] = nn.Parameter(ctx.place(w_dec, tier), requires_grad=False)


def _load_dense_param_tensor(
    ctx: _GgufLoadCtx,
    gname: str,
    entry: GGUFShardTensor,
    mapping: Any,
    hf_shape: tuple[int, ...],
    tier: TierKind,
    w_scale: torch.Tensor | None,
    target_slot: tuple[Any, str, str],
) -> None:
    parent, attr, hf_path = target_slot
    ggml_type = entry.info.ggml_type
    is_conv_or_emb = isinstance(parent, (nn.Conv1d, nn.Linear, nn.Embedding))
    preserve_f32 = (not is_conv_or_emb) and (
        len(hf_shape) <= 1 or "hc_" in gname or "sinks" in gname or "exp_probs" in gname
    )
    t_dec = _decode_unquantized_tensor(
        _read_tensor_bytes(entry),
        ggml_type,
        hf_shape,
        target_dtype=ctx.cdtype,
        preserve_f32=preserve_f32,
    )
    if w_scale is not None:
        t_dec = t_dec * w_scale.to(t_dec.dtype)
    if (
        ctx.index.architecture in _ZERO_CENTERED_RMSNORM_ARCHS
        and attr == "weight"
        and (
            gname.endswith("norm.weight")
            or gname.endswith(
                ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight")
            )
        )
        and not gname.endswith("ssm_norm.weight")
    ):
        t_dec = t_dec - 1.0
    if gname.endswith(".ssm_a") and attr == "A_log":
        t_dec = torch.log((-t_dec.float()).clamp_min(1e-30)).to(t_dec.dtype)
    if ctx.index.architecture in _TILED_V_HEAD_ARCHS:
        nk = int(getattr(ctx.config, "linear_num_key_heads", 0) or 0)
        nv = int(getattr(ctx.config, "linear_num_value_heads", 0) or 0)
        hk = int(getattr(ctx.config, "linear_key_head_dim", 0) or 0)
        hv = int(getattr(ctx.config, "linear_value_head_dim", 0) or 0)
        if nk > 0 and nv > nk and nv % nk == 0:
            r = nv // nk
            if (gname.endswith(".ssm_a") and attr == "A_log") or (
                gname.endswith(".ssm_dt.bias") and attr == "dt_bias"
            ):
                if t_dec.ndim == 1 and t_dec.shape[0] == nv:
                    t_dec = _untile_v_heads(t_dec.unsqueeze(-1), 0, nk, r, 1).squeeze(-1)
            elif gname.endswith(".ssm_conv1d.weight") and t_dec.ndim >= 1:
                qk_ch = 2 * nk * hk
                if t_dec.shape[0] == qk_ch + nv * hv:
                    t_dec = torch.cat(
                        (t_dec[:qk_ch], _untile_v_heads(t_dec[qk_ch:], 0, nk, r, hv)), dim=0
                    )
    existing_slot = (
        parent._parameters.get(attr)
        if attr in getattr(parent, "_parameters", {})
        else getattr(parent, "_buffers", {}).get(attr)
    )
    if (
        existing_slot is not None
        and tuple(existing_slot.shape) != tuple(t_dec.shape)
        and existing_slot.numel() == t_dec.numel()
    ):
        t_dec = t_dec.reshape(existing_slot.shape)
    dec_tier: TierKind = "ram" if tier == "ssd" else tier
    ctx.tier_specs.append(
        TensorTierSpec(
            name=hf_path,
            layer_index=mapping.layer_index,
            tier=dec_tier,
            nbytes=int(t_dec.numel() * t_dec.element_size()),
            ggml_type=ggml_type,
            logical_shape=tuple(int(d) for d in t_dec.shape),
            file_path=None,
            data_offset=0,
            alignment=entry.alignment,
            is_frozen_table=False,
        )
    )
    placed = ctx.place(t_dec, dec_tier)
    if attr in getattr(parent, "_parameters", {}):
        parent._parameters[attr] = nn.Parameter(placed, requires_grad=False)
    elif attr in getattr(parent, "_buffers", {}):
        parent._buffers[attr] = placed


def _restore_ple_hash_buffers(mod: Any, config: Any, target_device: torch.device) -> None:
    if not (
        hasattr(mod, "ngram_heads_vocab_sizes")
        and hasattr(mod, "ngram_heads_offsets")
        and hasattr(mod, "layer_multipliers")
    ):
        return
    ple_idx = int(getattr(mod, "ple_layer_index", 0))
    n_heads_ple = int(getattr(mod, "ngram_heads", 0))
    n_gram_ple = int(getattr(mod, "ngram_size", 0))
    gguf_hv = getattr(config, "_gguf_ple_head_vocab_sizes", None)
    gguf_ho = getattr(config, "_gguf_ple_head_offsets", None)
    gguf_lm = getattr(config, "_gguf_ple_layer_multipliers", None)

    hv_vals = (
        gguf_hv[ple_idx * n_heads_ple : (ple_idx + 1) * n_heads_ple]
        if (gguf_hv and n_heads_ple > 0 and len(gguf_hv) >= (ple_idx + 1) * n_heads_ple)
        else getattr(mod, "head_vocab_sizes", None)
    )
    ho_vals = (
        gguf_ho[ple_idx * n_heads_ple : (ple_idx + 1) * n_heads_ple]
        if (gguf_ho and n_heads_ple > 0 and len(gguf_ho) >= (ple_idx + 1) * n_heads_ple)
        else getattr(mod, "head_offsets", None)
    )
    lm_vals = (
        gguf_lm[ple_idx * n_gram_ple : (ple_idx + 1) * n_gram_ple]
        if (gguf_lm and n_gram_ple > 0 and len(gguf_lm) >= (ple_idx + 1) * n_gram_ple)
        else None
    )
    if hv_vals:
        mod._buffers["ngram_heads_vocab_sizes"] = torch.tensor(
            [int(x) for x in hv_vals], dtype=torch.long, device=target_device
        )
    if ho_vals:
        mod._buffers["ngram_heads_offsets"] = torch.tensor(
            [int(x) for x in ho_vals], dtype=torch.long, device=target_device
        )
    if lm_vals:
        mod._buffers["layer_multipliers"] = torch.tensor(
            [int(x) for x in lm_vals], dtype=torch.long, device=target_device
        )
        return
    try:
        src_mod = importlib.import_module(mod.__class__.__module__)
        build_fn = getattr(src_mod, "_build_layer_multipliers", None)
        if callable(build_fn):
            mod._buffers["layer_multipliers"] = build_fn(
                int(getattr(mod, "unigram_vocab_size", getattr(config, "vocab_size", 1))),
                n_gram_ple,
                ple_idx,
                int(getattr(mod, "seed", 1234)),
            ).to(device=target_device)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
        _LOG.debug("Skipping PLE multiplier recompute on %s: %s", type(mod).__name__, exc)


def _refresh_rotary_buffers(mod: Any, config: Any, target_device: torch.device) -> None:
    mod_bufs = getattr(mod, "_buffers", {})
    if not (hasattr(mod, "inv_freq") or any(str(bn).endswith("_inv_freq") for bn in mod_bufs)):
        return
    try:
        if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn") and callable(mod.rope_init_fn):
            inv_freq, attn_factor = mod.rope_init_fn(getattr(mod, "config", config), target_device)
            mod.register_buffer("inv_freq", inv_freq.to(device=target_device), persistent=False)
            if "original_inv_freq" in mod_bufs:
                mod.register_buffer(
                    "original_inv_freq", inv_freq.clone().to(device=target_device), persistent=False
                )
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attn_factor
            return
        fresh = type(mod)(getattr(mod, "config", config))
        for rb_name, rb_val in getattr(fresh, "_buffers", {}).items():
            if isinstance(rb_val, torch.Tensor):
                is_pers = rb_name not in getattr(fresh, "_non_persistent_buffers_set", set())
                mod.register_buffer(rb_name, rb_val.to(device=target_device), persistent=is_pers)
        for attr_name, attr_val in vars(fresh).items():
            if attr_name == "attention_scaling" or attr_name.endswith("_attention_scaling"):
                setattr(mod, attr_name, attr_val)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        _LOG.debug("Skipping RoPE buffer refresh on %s: %s", type(mod).__name__, exc)


def _materialize_meta_and_rope(ctx: _GgufLoadCtx, is_gguf_linear_fn: Any) -> None:
    frozen_param_paths = {s.name for s in ctx.tier_specs if s.is_frozen_table}
    frozen_mod_paths = {s.name.removesuffix(".weight") for s in ctx.tier_specs if s.is_frozen_table}
    for mod_name, mod in ctx.model.named_modules():
        if mod_name in frozen_mod_paths:
            continue
        _restore_ple_hash_buffers(mod, ctx.config, ctx.target_device)
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                if (f"{mod_name}.{bname}" if mod_name else bname) not in frozen_param_paths:
                    mod._buffers[bname] = torch.zeros(
                        buf.shape, dtype=buf.dtype, device=ctx.target_device
                    )
        for pname, param in list(mod._parameters.items()):
            if param is None or param.device.type != "meta":
                continue
            if (f"{mod_name}.{pname}" if mod_name else pname) in frozen_param_paths:
                continue
            if (
                is_gguf_linear_fn(mod)
                and pname == "weight"
                and getattr(mod, "tier_spec", None) is not None
                and mod.tier_spec.tier == "ssd"
            ):
                continue
            if (
                is_packed_expert_param(param)
                and getattr(param, "tier_spec", None) is not None
                and param.tier_spec.tier == "ssd"
            ):
                continue
            mod._parameters[pname] = nn.Parameter(
                torch.zeros(param.shape, dtype=param.dtype, device=ctx.target_device),
                requires_grad=False,
            )
        _refresh_rotary_buffers(mod, ctx.config, ctx.target_device)
