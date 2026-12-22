"""Model trait inspection, hardware normalization, and local artifact helpers (zero torch)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._traits_normalize import (
    _EXPERT_COUNT_KEYS,
    _arch_of as _arch_of,
    _as_float as _as_float,
    _as_int as _as_int,
    _as_mapping as _as_mapping,
    _compute_capability as _compute_capability,
    _decimal as _decimal,
    _first_present as _first_present,
    _first_present_including_false as _first_present_including_false,
    _get_attr_or_key as _get_attr_or_key,
    _gguf_uses_k_quants as _gguf_uses_k_quants,
    _HardwareInfo as _HardwareInfo,
    _is_hybrid_traits as _is_hybrid_traits,
    _is_power_of_two as _is_power_of_two,
    _is_sub3bit_quant as _is_sub3bit_quant,
    _is_vlm as _is_vlm,
    _model_family as _model_family,
    _ModelTraits as _ModelTraits,
    _norm_artifact_kind as _norm_artifact_kind,
    _normalize_hardware as _normalize_hardware,
    _normalize_host as _normalize_host,
    _normalize_kv as _normalize_kv,
    _normalize_model_traits as _normalize_model_traits,
    _normalize_quant_list as _normalize_quant_list,
    _resolve_host as _resolve_host,
    _schema_bool as _schema_bool,
)
from actuator.recipes.contracts import (
    _HYBRID_MODEL_TYPE_TOKENS,
    GGUF_DROPS_OUTPUT,
    ArtifactKind,
)

_TRUE_ENV = frozenset({"1", "ON", "YES", "TRUE"})
_PROCESSOR_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)
_FUSED_QKV_MODEL_TYPES = frozenset(
    {
        "phi3",
        "phi3_v",
        "phi4mm",
        "baichuan",
        "chatglm",
        "glm",
        "gpt2",
        "gpt_bigcode",
        "falcon",
        "bloom",
        "mpt",
        "internlm2",
        "persimmon",
    }
)
_MLA_MODEL_TYPES = frozenset({"deepseek_v2", "deepseek_v3", "glm4_moe_lite"})
_KEPT_MODEL_SUBDIRS = (
    "export-native",
    "export-adapter",
    "export-native.scoring",
    "adapter",
    "model",
)
_GGUF_VISION_ARCH_NAMES = frozenset(
    {
        "clip",
        "llava",
        "mllama",
        "pixtral",
        "qwen2vl",
        "qwen25vl",
        "qwen3vl",
        "qwen35vl",
        "internvl",
        "minicpmv",
        "paligemma",
        "idefics3",
    }
)


@dataclass(frozen=True)
class ModelTraits:
    """Lightweight pre-load metadata inspected from disk or Hub ``config.json`` (zero torch)."""

    source: str
    artifact_kind: ArtifactKind = "hf-16bit"
    architectures: tuple[str, ...] = ()
    model_type: str | None = None
    hidden_size: int | None = None
    head_dim: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    tie_word_embeddings: bool | None = None
    quantization_config: dict[str, Any] | None = None
    is_moe: bool = False
    num_nextn_predict_layers: int = 0
    has_processor: bool = False
    is_reward_model: bool = False
    is_fused_qkv: bool = False
    is_mla: bool = False
    gguf_drops_output: bool = False
    blocked_run_dir: str | None = None
    vocab_size: int | None = None
    base_model: str | None = None
    adapter_task_type: str | None = None
    offline_missing: bool = False
    offline_reason: str | None = None
    config_loaded: bool = False
    num_hidden_layers: int | None = None
    has_engram: bool = False
    has_ple: bool = False
    ple_ngram_size: int | None = None
    gguf_file: str | None = None
    hidden_act: str | None = None
    is_hybrid: bool = False
    layer_types: tuple[str, ...] | None = None
    full_attention_interval: int | None = None
    non_interval_hybrid: bool = False

    @property
    def is_quantized(self) -> bool:
        return self.artifact_kind in ("gguf", "compressed-tensors", "mlx", "torchao") or bool(
            self.quantization_config
        )


def _is_offline() -> bool:
    return any(
        os.environ.get(v, "").strip().upper() in _TRUE_ENV
        for v in ("HF_HUB_OFFLINE", "ACTUATOR_OFFLINE")
    )


def _split_hub_source(spec: str) -> tuple[str, str | None]:
    name, at, revision = spec.rpartition("@")
    return (name, revision) if (at and name and revision and "@" not in name) else (spec, None)


def _looks_local_path(spec: str) -> bool:
    return (
        spec.startswith(("/", "./", "../", "~"))
        or spec.endswith(".gguf")
        or Path(spec).expanduser().exists()
    )


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _dir_has_processor(folder: Path | None) -> bool:
    return bool(
        folder is not None
        and folder.is_dir()
        and any((folder / n).is_file() for n in _PROCESSOR_FILES)
    )


def _find_blocked_run_dir(path: Path) -> str | None:
    resolved = path.expanduser().absolute()
    for folder in (resolved, *resolved.parents):
        receipt = folder / "receipt.json"
        if receipt.is_file():
            exported = ((_read_json_dict(receipt) or {}).get("export")) or {}
            return str(folder) if (isinstance(exported, dict) and exported.get("blocked")) else None
        if (folder / "convert_manifest.json").is_file() or (folder / "gates.json").is_file():
            from actuator.actuators.quantize import _conversion_blocked

            return str(folder) if _conversion_blocked(folder) else None
    return None


def _resolve_local_model_dir(path: Path) -> Path:
    if (
        not path.is_dir()
        or (path / "config.json").is_file()
        or (path / "adapter_config.json").is_file()
    ):
        return path
    doc = _read_json_dict(path / "receipt.json") or {}
    exported = doc.get("export") if isinstance(doc.get("export"), dict) else {}
    cands: list[str] = []
    if exported.get("performed") and exported.get("path"):
        cands.append(Path(str(exported["path"])).name)
    if exported.get("blocked"):
        kept = exported.get("kept")
        if (isinstance(kept, dict)) and (kept.get("path")):
            cands.append(Path(str(kept["path"])).name)
    for name in (*cands, *_KEPT_MODEL_SUBDIRS):
        if ((sub := path / name) / "config.json").is_file() or (
            sub / "adapter_config.json"
        ).is_file():
            return sub
    return path


def _detect_hybrid_traits(
    text: Mapping[str, Any], model_type_low: str, num_hidden_layers: int | None
) -> tuple[bool, tuple[str, ...] | None, int | None, bool]:
    raw_lt = text.get("layer_types")
    lt_valid = (
        isinstance(raw_lt, Sequence)
        and not isinstance(raw_lt, (str, bytes))
        and len(raw_lt) > 0
        and all(isinstance(lt, str) for lt in raw_lt)
    )
    layer_types: tuple[str, ...] | None = tuple(raw_lt) if lt_valid else None
    is_hybrid = any(tok in model_type_low for tok in _HYBRID_MODEL_TYPE_TOKENS) or (
        layer_types is not None and any(lt != "full_attention" for lt in layer_types)
    )
    is_qwen_hybrid = model_type_low in {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    }
    raw_interval = text.get("full_attention_interval")
    interval_invalid = raw_interval is not None and not (
        isinstance(raw_interval, int) and not isinstance(raw_interval, bool) and raw_interval >= 1
    )
    eff_interval: int | None = (
        (4 if is_qwen_hybrid else None)
        if raw_interval is None
        else (None if interval_invalid else int(raw_interval))
    )
    if not is_hybrid:
        return False, layer_types, eff_interval, False
    if interval_invalid:
        return True, layer_types, None, True
    if raw_lt is None:
        return True, layer_types, eff_interval, False
    if (
        not lt_valid
        or layer_types is None
        or (num_hidden_layers is not None and len(layer_types) != num_hidden_layers)
    ):
        return True, layer_types, eff_interval, True

    from actuator.doors.convert import fixed_interval

    computed = fixed_interval(layer_types)
    bad = (
        computed is None
        or (eff_interval is not None and computed != eff_interval)
        or (
            is_qwen_hybrid
            and not all(lt in ("full_attention", "linear_attention") for lt in layer_types)
        )
    )
    return (
        (True, layer_types, eff_interval, True)
        if bad
        else (True, layer_types, eff_interval or computed, False)
    )


def _traits_from_config(
    source: str,
    config: Mapping[str, Any],
    *,
    model_dir: Path | None = None,
    blocked_run_dir: str | None = None,
) -> ModelTraits:
    sub = (
        config.get("text_config")
        if isinstance(config.get("text_config"), Mapping)
        else (config.get("decoder") if isinstance(config.get("decoder"), Mapping) else {})
    )
    text: dict[str, Any] = {**config, **sub}
    raw_archs = config.get("architectures")
    architectures = (
        tuple(str(a) for a in raw_archs if isinstance(a, str))
        if (isinstance(raw_archs, Sequence) and not isinstance(raw_archs, str))
        else ()
    )
    mt_raw = text.get("model_type") or config.get("model_type")
    model_type = str(mt_raw) if isinstance(mt_raw, str) else None
    model_type_low = (model_type or "").lower()

    def _pos_int(val: Any) -> int | None:
        return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None

    hidden_size = _pos_int(text.get("hidden_size"))
    num_heads = _pos_int(text.get("num_attention_heads"))
    num_kv_heads = _pos_int(text.get("num_key_value_heads"))
    head_dim = _pos_int(text.get("head_dim")) or (
        hidden_size // num_heads
        if hidden_size and num_heads and hidden_size % num_heads == 0
        else None
    )
    tie_raw = text.get("tie_word_embeddings")
    tie_word_embeddings = tie_raw if isinstance(tie_raw, bool) else None
    qcfg = (
        dict(qcfg_raw)
        if isinstance((qcfg_raw := config.get("quantization_config")), Mapping)
        else None
    )
    mlx_quant_raw = config.get("quantization")
    has_mlx_quant = isinstance(mlx_quant_raw, Mapping) and (
        "bits" in mlx_quant_raw or "group_size" in mlx_quant_raw
    )
    q_method = str(qcfg.get("quant_method") or "").lower() if qcfg is not None else ""
    from actuator.adapters.mlx import is_prequantized_mlx_config

    artifact_kind: ArtifactKind = "hf-16bit"
    if q_method == "compressed-tensors":
        artifact_kind = "compressed-tensors"
    elif q_method == "torchao":
        artifact_kind = "torchao"
    elif q_method == "mlx" or (
        not q_method and (has_mlx_quant or is_prequantized_mlx_config(config))
    ):
        artifact_kind = "mlx"
        if qcfg is None and isinstance(mlx_quant_raw, Mapping):
            qcfg = {"quant_method": "mlx", **mlx_quant_raw}
        elif isinstance(qcfg, dict) and not qcfg.get("quant_method"):
            qcfg = {"quant_method": "mlx", **qcfg}

    is_moe = max((_pos_int(text.get(k)) or 0 for k in _EXPERT_COUNT_KEYS), default=0) > 1 or (
        "moe" in model_type_low
    )
    has_processor = _dir_has_processor(model_dir) or (
        model_dir is None
        and any(isinstance(config.get(k), Mapping) for k in ("vision_config", "visual_config"))
    )
    is_mla = (
        any(
            (_pos_int(text.get(k)) or 0) > 0
            for k in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim")
        )
        or model_type_low in _MLA_MODEL_TYPES
    )
    num_layers = _pos_int(text.get("num_hidden_layers"))
    hidden_act = (
        str(raw_act).strip().lower()
        if isinstance((raw_act := text.get("hidden_act")), str) and raw_act.strip()
        else None
    )
    is_hybrid, layer_types, full_attn_interval, non_interval = _detect_hybrid_traits(
        text, model_type_low, num_layers
    )
    ple_raw = (
        text.get("ple")
        if isinstance(text.get("ple"), Mapping)
        else (config.get("ple") if isinstance(config.get("ple"), Mapping) else None)
    )
    ple_ngram = _pos_int(
        (ple_raw.get("ngram_size") if ple_raw is not None else None)
        or text.get("ple_ngram_size")
        or config.get("ple_ngram_size")
        or text.get("ple.ngram_size")
        or config.get("ple.ngram_size")
    )
    return ModelTraits(
        source=source,
        artifact_kind=artifact_kind,
        architectures=architectures,
        model_type=model_type,
        hidden_size=hidden_size,
        head_dim=head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        tie_word_embeddings=tie_word_embeddings,
        quantization_config=qcfg,
        is_moe=is_moe,
        num_nextn_predict_layers=_pos_int(text.get("num_nextn_predict_layers")) or 0,
        has_processor=has_processor,
        is_reward_model=any(a.endswith("ForSequenceClassification") for a in architectures),
        is_fused_qkv=(
            model_type_low in _FUSED_QKV_MODEL_TYPES
            or bool(text.get("fused_qkv"))
            or bool(text.get("multi_query"))
        ),
        is_mla=is_mla,
        gguf_drops_output=any(a in GGUF_DROPS_OUTPUT for a in architectures)
        and tie_word_embeddings is False,
        blocked_run_dir=blocked_run_dir,
        vocab_size=_pos_int(text.get("vocab_size")),
        config_loaded=True,
        num_hidden_layers=num_layers,
        has_ple=bool(
            ple_ngram is not None or text.get("ple_layer_ids") or config.get("ple_layer_ids")
        ),
        ple_ngram_size=ple_ngram,
        hidden_act=hidden_act,
        is_hybrid=is_hybrid,
        layer_types=layer_types,
        full_attention_interval=full_attn_interval,
        non_interval_hybrid=non_interval,
    )


def _traits_from_gguf(
    source: str,
    shard_path: Path,
    *,
    blocked_run_dir: str | None = None,
    gguf_file: str | None = None,
) -> ModelTraits:
    """Populate :class:`ModelTraits` from a local ``.gguf`` shard header via ``compress._gguf_io``."""
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths
    from actuator.compress._gguf_io import read_gguf_header

    shards = resolve_gguf_shard_paths(shard_path) or ((shard_path,) if shard_path.is_file() else ())
    if not shards:
        return ModelTraits(
            source=source,
            artifact_kind="gguf",
            blocked_run_dir=blocked_run_dir,
            config_loaded=False,
            gguf_file=gguf_file,
        )
    kv_map: dict[str, Any] = {}
    has_engram = has_ple = has_output = False
    has_vision = shard_path.name.lower().startswith("mmproj")
    for shard in shards:
        try:
            hdr = read_gguf_header(shard)
        except (ActuatorRefusal, OSError, EOFError, ValueError, KeyError, TypeError):
            return ModelTraits(
                source=source,
                artifact_kind="gguf",
                blocked_run_dir=blocked_run_dir,
                config_loaded=False,
                gguf_file=gguf_file,
            )
        for k, v in hdr.kv_map.items():
            kv_map.setdefault(k, v)
            k_low = k.lower()
            if k_low == "clip.has_vision_encoder":
                try:
                    has_vision = has_vision or bool(v.decode())
                except (ValueError, TypeError, KeyError):
                    has_vision = True
            elif k_low.startswith("clip.vision.") or ".vision." in k_low:
                has_vision = True
        for t in hdr.tensors:
            low = t.name.lower()
            has_output = has_output or (t.name == "output.weight")
            has_engram = has_engram or ("engram" in low or "ngram_embedding" in low)
            has_ple = has_ple or ("per_layer_token_embd" in low or "embed_tokens_per_layer" in low)
            has_vision = has_vision or low.startswith(("v.", "mm.", "visual.", "vision."))

    def _kv_int(key: str) -> int | None:
        entry = kv_map.get(key)
        if entry is None:
            return None
        try:
            val = entry.decode()
        except (ValueError, TypeError, KeyError):
            return None
        return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    arch = (
        str(kv_map["general.architecture"].decode()).strip().lower()
        if "general.architecture" in kv_map
        else None
    )
    hidden = _kv_int(f"{arch}.embedding_length") if arch else None
    heads = _kv_int(f"{arch}.attention.head_count") if arch else None
    head_dim = (_kv_int(f"{arch}.attention.key_length") if arch else None) or (
        hidden // heads if hidden and heads else None
    )
    vocab = _kv_int(f"{arch}.vocab_size") if arch else None
    if vocab is None and "tokenizer.ggml.tokens" in kv_map:
        try:
            vocab = len(kv_map["tokenizer.ggml.tokens"].decode())
        except (ValueError, TypeError, KeyError):
            vocab = None
    n_experts = _kv_int(f"{arch}.expert_count") if arch else None
    has_engram = has_engram or bool(arch and f"{arch}.engram_layer_ids" in kv_map)
    gguf_ple_ngram = (_kv_int(f"{arch}.ple.ngram_size") if arch else None) or _kv_int(
        "ple.ngram_size"
    )
    has_ple = (
        has_ple
        or bool(arch and f"{arch}.ple_layer_ids" in kv_map)
        or bool(gguf_ple_ngram and gguf_ple_ngram > 0)
    )
    has_vision = has_vision or bool(
        arch and (arch in _GGUF_VISION_ARCH_NAMES or arch.endswith(("vl", "vision", "vlmoe")))
    )
    return ModelTraits(
        source=source,
        artifact_kind="gguf",
        model_type=arch,
        hidden_size=hidden,
        head_dim=head_dim,
        num_attention_heads=heads,
        num_key_value_heads=(_kv_int(f"{arch}.attention.head_count_kv") if arch else None) or heads,
        tie_word_embeddings=not has_output,
        is_moe=bool(n_experts and n_experts > 1),
        has_processor=has_vision,
        is_mla=bool(arch and ("deepseek" in arch) and _kv_int(f"{arch}.attention.kv_lora_rank")),
        blocked_run_dir=blocked_run_dir,
        vocab_size=vocab,
        config_loaded=True,
        num_hidden_layers=_kv_int(f"{arch}.block_count") if arch else None,
        has_engram=has_engram,
        has_ple=has_ple,
        ple_ngram_size=gguf_ple_ngram,
        gguf_file=gguf_file,
    )


def _traits_from_local_dir(
    raw: str, path: Path, *, allow_hub: bool, gguf_file: str | None
) -> ModelTraits:
    resolved = _resolve_local_model_dir(path)
    blocked = _find_blocked_run_dir(path) or _find_blocked_run_dir(resolved)
    if gguf_file and (resolved / gguf_file).is_file():
        return _traits_from_gguf(
            raw, resolved / gguf_file, blocked_run_dir=blocked, gguf_file=gguf_file
        )
    has_cfg = (resolved / "config.json").is_file()
    has_adp = (resolved / "adapter_config.json").is_file()
    if not has_cfg and not has_adp:
        ggufs = sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
        if ggufs:
            return _traits_from_gguf(raw, ggufs[0], blocked_run_dir=blocked, gguf_file=gguf_file)
    if has_adp and not has_cfg:
        adp = _read_json_dict(resolved / "adapter_config.json") or {}
        base_str = (
            str(adp["base_model_name_or_path"])
            if isinstance(adp.get("base_model_name_or_path"), str)
            and adp["base_model_name_or_path"]
            else None
        )
        task_type = str(adp.get("task_type") or "").upper() or None
        base_traits: ModelTraits | None = None
        if base_str:
            same_dir = False
            base_path = Path(base_str).expanduser()
            if base_path.is_dir():
                try:
                    same_dir = base_path.resolve() == resolved.resolve()
                except OSError:
                    same_dir = False
            if not same_dir:
                base_traits = inspect_model_traits(base_str, allow_hub=allow_hub)
        base_fields = dict(base_traits.__dict__) if base_traits is not None else {}
        base_fields.update(
            source=raw,
            artifact_kind="peft-adapter",
            has_processor=_dir_has_processor(resolved)
            or bool(base_traits and base_traits.has_processor),
            is_reward_model=(task_type == "SEQ_CLS")
            or bool(base_traits and base_traits.is_reward_model),
            blocked_run_dir=blocked,
            base_model=base_str,
            adapter_task_type=task_type,
            config_loaded=bool(base_traits and base_traits.config_loaded),
            offline_missing=False,
            offline_reason=None,
            gguf_file=None,
        )
        return ModelTraits(**base_fields)
    if (resolved / "cartridge_config.json").is_file() and (
        resolved / "cartridge.safetensors"
    ).is_file():
        cart = _read_json_dict(resolved / "cartridge_config.json") or {}
        hid = cart.get("hidden_size")
        return ModelTraits(
            source=raw,
            artifact_kind="cartridge-bundle",
            hidden_size=int(hid) if isinstance(hid, int) and not isinstance(hid, bool) else None,
            base_model=str(cart["base_model"])
            if isinstance(cart.get("base_model"), str) and cart["base_model"]
            else None,
            blocked_run_dir=blocked,
            config_loaded=True,
        )
    cfg = _read_json_dict(resolved / "config.json")
    if cfg is not None:
        return _traits_from_config(raw, cfg, model_dir=resolved, blocked_run_dir=blocked)
    return ModelTraits(source=raw, artifact_kind="hf-16bit", blocked_run_dir=blocked)


def inspect_model_traits(
    source: str | Path, *, allow_hub: bool = False, gguf_file: str | None = None
) -> ModelTraits:
    """Inspect model metadata from local disk, GGUF headers, or Hub ``config.json`` (zero torch)."""
    raw = str(source)
    path = Path(str(source)).expanduser()
    if path.suffix.lower() == ".gguf":
        blocked = _find_blocked_run_dir(path.parent) if path.parent.exists() else None
        return (
            _traits_from_gguf(raw, path, blocked_run_dir=blocked, gguf_file=gguf_file)
            if path.is_file()
            else ModelTraits(
                source=raw,
                artifact_kind="gguf",
                blocked_run_dir=blocked,
                config_loaded=False,
                gguf_file=gguf_file,
            )
        )
    if path.is_dir():
        return _traits_from_local_dir(raw, path, allow_hub=allow_hub, gguf_file=gguf_file)
    if _looks_local_path(raw):
        return ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)
    repo, revision = _split_hub_source(raw)
    if gguf_file:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached_gguf = try_to_load_from_cache(repo, gguf_file, revision=revision)
            if isinstance(cached_gguf, str) and Path(cached_gguf).is_file():
                return _traits_from_gguf(raw, Path(cached_gguf), gguf_file=gguf_file)
        except (ImportError, OSError, ValueError):
            return ModelTraits(
                source=raw, artifact_kind="gguf", config_loaded=False, gguf_file=gguf_file
            )
        return ModelTraits(
            source=raw, artifact_kind="gguf", config_loaded=False, gguf_file=gguf_file
        )
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
    except ImportError:
        return (
            ModelTraits(
                source=raw,
                artifact_kind="hf-16bit",
                offline_missing=True,
                offline_reason=(
                    f"Offline mode is enabled and {repo}'s config.json cannot be checked "
                    "without huggingface_hub."
                ),
            )
            if _is_offline()
            else ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)
        )
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except (OSError, ValueError):
        cached = None
    if (isinstance(cached, str)) and (Path(cached).is_file()):
        cfg = _read_json_dict(Path(cached))
        if cfg is not None:
            return _traits_from_config(raw, cfg, model_dir=Path(cached).parent)
    if _is_offline():
        return ModelTraits(
            source=raw,
            artifact_kind="hf-16bit",
            offline_missing=True,
            offline_reason=(
                f"Offline mode is active (HF_HUB_OFFLINE/ACTUATOR_OFFLINE) and {repo}'s "
                "config.json is not in the local Hugging Face cache."
            ),
        )
    if not allow_hub:
        return ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)
    try:
        downloaded = hf_hub_download(repo, "config.json", revision=revision)
    except Exception as exc:
        return ModelTraits(
            source=raw,
            artifact_kind="hf-16bit",
            offline_missing=True,
            offline_reason=f"Could not fetch {repo}'s config.json from Hugging Face Hub ({exc}).",
        )
    return (
        _traits_from_config(raw, cfg, model_dir=Path(downloaded).parent)
        if (cfg := _read_json_dict(Path(downloaded))) is not None
        else ModelTraits(source=raw, artifact_kind="hf-16bit", config_loaded=False)
    )
