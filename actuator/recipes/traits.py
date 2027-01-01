"""Model metadata reader: HF config.json, GGUF headers, and MLX configs to ModelTraits (zero torch)."""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

from actuator.errors import ActuatorRefusal, as_refusal
from actuator.io.atomic import read_json as _read_json_dict
from actuator.recipes.contracts import _HYBRID_MODEL_TYPE_TOKENS, GGUF_DROPS_OUTPUT
from actuator.recipes.gguf_header import (
    _GGUF_META,
    _pos_int,
    _pos_int_of,
    cached_file,
    gguf_config,
    resolve_local_or_cached_gguf_shards,
    split_revision,
)
from actuator.recipes.registry import ArtifactKind


_TRUE_ENV = frozenset({"1", "ON", "YES", "TRUE"})
_PROCESSOR_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)
_FUSED_QKV_TYPES = frozenset(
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
_MLA_TYPES = frozenset({"deepseek_v2", "deepseek_v3", "glm4_moe_lite"})
_PACKED_KINDS = {"compressed-tensors": "vllm", "torchao": "torchao", "mlx": "mlx"}
# What the name of a model says of its weights where its files cannot be read.
_QUANTIZED_NAME = re.compile(r"-(bnb-)?[48]bit|-nf4|-fp4|-awq|-gptq|-exl2|\.gguf$", re.IGNORECASE)
_KEPT_SUBDIRS = ("export-native", "export-adapter", "export-native.scoring", "adapter", "model")
# The names of GGUF models that read pictures, whose encoder may be a file of its own.
_READS_PICTURES = re.compile(
    r"clip|llava|mllama|pixtral|minicpmv|paligemma|idefics3|.*(vl|vision|vlmoe)", re.IGNORECASE
)
_EXPERT_COUNT_KEYS = ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
_EXPERTS_USED_KEYS = ("num_experts_per_tok", "num_experts_per_token", "top_k_experts")
_QWEN_HYBRID_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"}
)
_NON_ABSORBABLE_NORMS = frozenset({"layernorm", "layernorm_bias", "post_norm", "non_absorbable"})
_VISION_TRAIT_KEYS = (
    "has_processor",
    "is_vlm",
    "has_vision",
    "has_vision_tower",
    "has_vision_processor",
    "vision",
    "vision_config",
    "multimodal",
)
_ROTATION_BOOL_KEYS = (
    "absorbable_rotation",
    "rotation_absorbable",
    "supports_rotation",
    "absorbable_rmsnorm",
)
_NON_ABSORBABLE_FLAGS = ("has_norm_bias", "parallel_residual", "has_post_norm")
_MULTIMODAL_KEYS = (
    "vision_config",
    "visual",
    "visual_config",
    "vision_tower",
    "image_token_id",
    "image_token_index",
    "audio_config",
)
ENCODER_CONFIG_KEYS = ("vision_config", "visual", "visual_config", "vision_tower", "audio_config")
PROCESSOR_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if value is None:
        return {}
    for meth in ("model_dump", "to_dict"):
        fn = getattr(value, meth, None)
        if callable(fn):
            d = fn()
            if isinstance(d, Mapping):
                return dict(d)
    return (
        {k: v for k, v in vars(value).items() if not k.startswith("_")}
        if hasattr(value, "__dict__")
        else {}
    )


def text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """A config with what it says of its language model over the rest."""
    parts = (config.get(name) for name in ("text_config", "decoder", "generator"))
    part = next((part for part in parts if isinstance(part, Mapping)), {})
    return {**config, **{key: value for key, value in part.items() if value is not None}}


class Stored(NamedTuple):
    """How a checkpoint's weights are packed: ``nf4``, ``mxfp4``, ``mlx``, the name of another tool,
    or empty for plain weights; and MLX's bits for each group of weights."""

    method: str = ""
    bits: int = 0
    group: int = 0


def stored_as(config: Mapping[str, Any]) -> Stored:
    """How the weights of a checkpoint with this ``config.json`` are packed."""
    said = config.get("quantization_config")
    said = said if isinstance(said, Mapping) else {}
    method = str(said.get("quant_method") or "").lower()
    own = config.get("quantization")
    own = own if isinstance(own, Mapping) else {} if method not in ("", "mlx") else said
    layers = [own, *(part for part in own.values() if isinstance(part, Mapping))]
    if method == "mlx" or any({"bits", "group_size"} & layer.keys() for layer in layers):
        bits = next(filter(None, (_pos_int_of(layer, "bits") for layer in layers)), 4)
        return Stored("mlx", bits, _pos_int_of(own, "group_size") or 64)
    if said.get("load_in_4bit"):
        return Stored("nf4")
    return Stored(method or "an unnamed method" if said else "")


class Unavailable(Exception):
    """Raised when model metadata cannot be read; ``str()`` explains why."""


class _Offline(Unavailable):
    """Offline and config.json is not cached locally."""


@dataclass(frozen=True)
class ModelTraits:
    source: str
    artifact_kind: ArtifactKind = "merged"
    architectures: tuple[str, ...] = ()
    model_type: str | None = None
    hidden_size: int | None = None
    head_dim: int | None = None
    num_hidden_layers: int | None = None
    num_nextn_predict_layers: int = 0
    quantization_config: dict[str, Any] | None = None
    is_moe: bool = False
    expert_count: int | None = None
    expert_used_count: int | None = None
    hidden_act: str | None = None
    is_fused_qkv: bool = False
    is_mla: bool = False
    is_hybrid: bool = False
    non_interval_hybrid: bool = False
    layer_types: tuple[str, ...] | None = None
    has_ple: bool = False
    has_processor: bool = False
    is_reward_model: bool = False
    gguf_drops_output: bool = False
    gguf_file: str | None = None
    absorbable_rotation: bool | None = None
    config_loaded: bool = False
    offline_missing: bool = False
    blocked_run_dir: str | None = None

    @property
    def is_quantized(self) -> bool:
        if self.artifact_kind in ("gguf", "vllm", "mlx", "torchao") or self.quantization_config:
            return True
        return not self.config_loaded and bool(_QUANTIZED_NAME.search(self.source))


def _is_offline() -> bool:
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "ACTUATOR_OFFLINE")
    return any(os.environ.get(name, "").strip().upper() in _TRUE_ENV for name in names)


def _load(path: Path) -> dict[str, Any]:
    try:
        cfg = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise Unavailable(f"{path} could not be read as JSON: {exc.args[-1]}") from None
    if not isinstance(cfg, dict):
        raise Unavailable(f"{path} is not a JSON object")
    return cfg


def _config_file(model: str, *, read_hub: bool = True) -> Path:
    """A model's ``config.json``: in its folder, the Hugging Face cache, or fetched from the Hub."""
    local = Path(model).expanduser()
    if local.is_dir():
        return local / "config.json"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        HfHubHTTPError,
        HFValidationError,
        LocalEntryNotFoundError,
    )

    from actuator.recipes.schema import hub_source

    repo, revision = hub_source(model)
    try:
        cached = cached_file(repo, "config.json", revision)
    except HFValidationError as exc:
        raise as_refusal(exc) or ActuatorRefusal(str(exc)) from None
    if cached is not None:
        return cached
    absent = f"{repo}'s config.json is not in the Hugging Face cache"
    if not read_hub:
        raise _Offline(f"{absent} (dry run skips Hub downloads)")
    if _is_offline():
        raise _Offline(f"offline (HF_HUB_OFFLINE), and {absent}")
    try:
        return Path(hf_hub_download(repo, "config.json", revision=revision))
    except (LocalEntryNotFoundError, ConnectionError, TimeoutError):
        raise _Offline(f"offline (the Hub could not be reached), and {absent}") from None
    except OSError as exc:
        why = f"{repo}'s config.json could not be saved in the Hugging Face cache "
        why += f"({exc.strerror or 'write failed'})"
        if isinstance(exc, GatedRepoError):
            why = f"the Hugging Face Hub keeps {repo} gated, and this computer has no access to it"
        elif isinstance(exc, EntryNotFoundError):
            why = f"{repo} holds no config.json"
        elif isinstance(exc, HfHubHTTPError):
            why = f"the Hugging Face Hub did not give {repo}'s config.json: the model is "
            why += "private, or its name or revision does not exist"
        raise Unavailable(why) from None


def _read_gguf_config(model: str, *, gguf_file: str | None = None) -> dict[str, Any]:
    shards = resolve_local_or_cached_gguf_shards(model, gguf_file)
    if not shards:
        raise Unavailable(
            f"{model} ({gguf_file or 'GGUF'}) is not downloaded locally yet; packed GGUF header "
            "memory counts are computed once the shard is available locally"
        )
    try:
        return gguf_config(shards)
    except (ActuatorRefusal, OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        raise Unavailable(f"could not read GGUF header from {shards[0].name}: {exc}") from None


def read_model_config(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None
) -> dict[str, Any]:
    from actuator.recipes.schema import is_gguf_source

    if is_gguf_source(model, gguf_file):
        return _read_gguf_config(model, gguf_file=gguf_file)
    return _load(_config_file(model, read_hub=read_hub))


def _dir_has_processor(folder: Path) -> bool:
    return any((folder / name).is_file() for name in _PROCESSOR_FILES)


def _export_of(folder: Path) -> dict[str, Any]:
    """What a run's receipt says about the model it exported."""
    said = (_read_json_dict(folder / "receipt.json") or {}).get("export")
    return said if isinstance(said, dict) else {}


def _find_blocked_run_dir(path: Path) -> str | None:
    """The run or conversion a model lies in, when its checks hold that model back."""
    from actuator.actuators.quantize import _conversion_blocked

    resolved = path.expanduser().absolute()
    for folder in (resolved, *resolved.parents):
        if (folder / "receipt.json").is_file():
            return str(folder) if _export_of(folder).get("blocked") else None
        if any((folder / name).is_file() for name in ("convert_manifest.json", "gates.json")):
            return str(folder) if _conversion_blocked(folder) else None
    return None


def _resolve_local_model_dir(path: Path) -> Path:
    """The folder that holds the model: ``path``, or the export inside a run's folder."""

    def holds(folder: Path) -> bool:
        return any((folder / name).is_file() for name in ("config.json", "adapter_config.json"))

    if not path.is_dir() or holds(path):
        return path
    export = _export_of(path)
    kept = export.get("kept") if isinstance(export.get("kept"), dict) else {}
    made = [export.get("path")] if export.get("performed") else []
    made += [kept.get("path")] if export.get("blocked") else []
    names = (*(Path(str(name)).name for name in made if name), *_KEPT_SUBDIRS)
    return next(filter(holds, (path / name for name in names)), path)


def _hybrid_traits(text: Mapping[str, Any], kind: str, count: int | None) -> dict[str, Any]:
    """Whether a model mixes full attention with other layers, and at which fixed interval."""
    listed = text.get("layer_types")
    named = tuple(listed) if isinstance(listed, (list, tuple)) else ()
    named = named if all(isinstance(name, str) for name in named) else ()
    stated = text.get("full_attention_interval")
    qwen = kind in _QWEN_HYBRID_TYPES
    every = _pos_int(4 if stated is None and qwen else stated)
    hybrid = any(token in kind for token in _HYBRID_MODEL_TYPE_TOKENS)
    hybrid = hybrid or any(name != "full_attention" for name in named)
    hybrid = hybrid or _pos_int_of(text, "linear_conv_kernel_dim", "state_size") is not None
    uneven = stated is not None and every is None
    if hybrid and not uneven and listed is not None:
        from actuator.doors.convert import fixed_interval

        real = fixed_interval(named) if named and count in (None, len(named)) else None
        others = {*named} - {"full_attention", "linear_attention"}
        uneven = real is None or every not in (None, real) or bool(qwen and others)
    return {
        "is_hybrid": hybrid,
        "layer_types": named or None,
        "non_interval_hybrid": hybrid and uneven,
    }


def _traits_from_config(
    source: str,
    config: Mapping[str, Any],
    *,
    model_dir: Path | None = None,
    blocked_run_dir: str | None = None,
) -> ModelTraits:
    text = text_config(config)
    listed = config.get("architectures")
    listed = listed if isinstance(listed, (list, tuple)) else ()
    architectures = tuple(name for name in listed if isinstance(name, str))
    named = text.get("model_type")
    kind = named.lower() if isinstance(named, str) else ""
    hidden = _pos_int_of(text, "hidden_size")
    heads = _pos_int_of(text, "num_attention_heads")
    even = hidden and heads and hidden % heads == 0
    packed = stored_as(config).method
    quant = config.get("quantization_config") or config.get("quantization") if packed else None
    if packed == "mlx":
        quant = {"quant_method": "mlx", **quant}
    experts = max((_pos_int(text.get(key)) or 0 for key in _EXPERT_COUNT_KEYS), default=0)
    ngram = _as_mapping(text.get("ple")).get("ngram_size") or text.get("ple_ngram_size")
    layers = _pos_int_of(text, "num_hidden_layers")
    pictures = any(config.get(key) is not None for key in _MULTIMODAL_KEYS)
    return ModelTraits(
        source=source,
        artifact_kind=_PACKED_KINDS.get(packed, "merged"),
        architectures=architectures,
        model_type=named if isinstance(named, str) else None,
        hidden_size=hidden,
        head_dim=_pos_int_of(text, "head_dim") or (hidden // heads if even else None),
        num_hidden_layers=layers,
        num_nextn_predict_layers=_pos_int_of(text, "num_nextn_predict_layers") or 0,
        quantization_config=quant,
        is_moe=experts > 1 or "moe" in kind,
        expert_count=experts or None,
        expert_used_count=_pos_int_of(text, *_EXPERTS_USED_KEYS),
        hidden_act=text.get("hidden_act"),
        is_fused_qkv=bool(
            kind in _FUSED_QKV_TYPES or text.get("fused_qkv") or text.get("multi_query")
        ),
        is_mla=kind in _MLA_TYPES
        or _pos_int_of(text, "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim") is not None,
        has_ple=bool(ngram or text.get("ple_layer_ids")),
        has_processor=_dir_has_processor(model_dir) if model_dir else pictures,
        is_reward_model=any(a.endswith("ForSequenceClassification") for a in architectures),
        gguf_drops_output=text.get("tie_word_embeddings") is False
        and any(a in GGUF_DROPS_OUTPUT for a in architectures),
        config_loaded=True,
        blocked_run_dir=blocked_run_dir,
        **_hybrid_traits(text, kind, layers),
    )


def _traits_from_gguf(
    source: str, path: Path, file: str | None, blocked: str | None
) -> ModelTraits:
    try:
        config = _read_gguf_config(str(path), gguf_file=file)
    except Unavailable:
        return ModelTraits(source, "gguf", blocked_run_dir=blocked, gguf_file=file)
    held = config[_GGUF_META]
    read = _traits_from_config(source, config, blocked_run_dir=blocked)
    looks = _READS_PICTURES.fullmatch(read.model_type or "")
    return replace(
        read,
        artifact_kind="gguf",
        gguf_file=file,
        has_processor=held["has_vision"] or bool(looks),
        has_ple=read.has_ple or held["frozen_table_bytes"] > 0,
    )


def _traits_of_adapter(source: str, folder: Path, *, allow_hub: bool) -> ModelTraits:
    """The traits of an adapter's base model, as far as they can be read, and its own."""
    said = _read_json_dict(folder / "adapter_config.json") or {}
    named = said.get("base_model_name_or_path")
    base = ModelTraits(source)
    if isinstance(named, str) and named and Path(named).expanduser().resolve() != folder.resolve():
        base = inspect_model_traits(named, allow_hub=allow_hub)
    return replace(
        base,
        source=source,
        artifact_kind="adapter",
        has_processor=_dir_has_processor(folder) or base.has_processor,
        is_reward_model=str(said.get("task_type")).upper() == "SEQ_CLS" or base.is_reward_model,
        offline_missing=False,
        gguf_file=None,
    )


def _traits_from_local_dir(
    source: str, folder: Path, blocked: str | None, *, allow_hub: bool
) -> ModelTraits:
    config = _read_json_dict(folder / "config.json")
    if config is None and (folder / "adapter_config.json").is_file():
        adapter = _traits_of_adapter(source, folder, allow_hub=allow_hub)
        return replace(adapter, blocked_run_dir=blocked)
    soft_prompt = _read_json_dict(folder / "cartridge_config.json")
    if soft_prompt is not None:
        return ModelTraits(
            source,
            "cartridge_bundle",
            hidden_size=_pos_int(soft_prompt.get("hidden_size")),
            blocked_run_dir=blocked,
            config_loaded=True,
        )
    if config is None:
        return ModelTraits(source, blocked_run_dir=blocked)
    return _traits_from_config(source, config, model_dir=folder, blocked_run_dir=blocked)


def traits_from_mapping(raw: Mapping[str, Any]) -> ModelTraits:
    """Build ``ModelTraits`` from a user or v0.4.0 compatibility trait dictionary."""
    raw_kind = raw.get("artifact_kind")
    kind = str(raw_kind).strip().lower().replace("-", "_") if raw_kind else "merged"
    raw_mt = next(
        (
            raw[k].strip().lower()
            for k in ("model_type", "arch", "architecture", "gguf_arch")
            if isinstance(raw.get(k), str) and raw[k].strip()
        ),
        None,
    )
    archs = raw.get("architectures")
    raw_lt = raw.get("layer_types")
    layer_types = (
        tuple(raw_lt)
        if isinstance(raw_lt, (list, tuple)) and all(isinstance(x, str) for x in raw_lt)
        else None
    )
    exp_key = next((k for k in ("expert_count", *_EXPERT_COUNT_KEYS) if k in raw), None)
    experts = _pos_int(raw.get(exp_key)) if exp_key is not None else None
    moe_known = (
        isinstance(raw.get("is_moe"), bool)
        or exp_key is not None
        or bool(raw_mt and "moe" in raw_mt)
    )
    is_moe = (
        raw["is_moe"]
        if isinstance(raw.get("is_moe"), bool)
        else (
            bool(experts and experts > 1)
            if exp_key is not None
            else bool(raw_mt and "moe" in raw_mt)
        )
    )
    is_hybrid = (
        raw["is_hybrid"]
        if isinstance(raw.get("is_hybrid"), bool)
        else bool(
            raw.get("non_interval_hybrid")
            or (raw_mt and any(tok in raw_mt for tok in _HYBRID_MODEL_TYPE_TOKENS))
            or (layer_types and any(lt != "full_attention" for lt in layer_types))
        )
    )
    mods = raw.get("modalities")
    has_vis_mod = isinstance(mods, (list, tuple, set, frozenset)) and any(
        str(m).strip().lower() in ("vision", "image", "multimodal") for m in mods
    )
    qcfg = raw.get("quantization_config")
    bits = raw.get("bits")
    if isinstance(qcfg, Mapping) and qcfg:
        quant: dict[str, Any] | None = dict(qcfg)
    elif any(raw.get(k) is True for k in ("is_quantized", "quantized", "pre_quantized")) or raw.get(
        "quant_method"
    ):
        quant = {
            "quant_method": str(
                raw.get("quant_method") or raw.get("quantization") or "pre-quantized"
            )
        }
    elif isinstance(bits, (int, float)) and not isinstance(bits, bool) and bits <= 8:
        quant = {"quant_method": f"{bits:g}-bit"}
    else:
        quant = None
    rot = next((raw[k] for k in _ROTATION_BOOL_KEYS if isinstance(raw.get(k), bool)), None)
    if rot is None and (
        str(raw.get("norm_type") or "").strip().lower() in _NON_ABSORBABLE_NORMS
        or any(raw.get(k) is True for k in _NON_ABSORBABLE_FLAGS)
    ):
        rot = False
    loaded = raw["config_loaded"] if isinstance(raw.get("config_loaded"), bool) else moe_known
    return ModelTraits(
        source=str(raw.get("source") or "<unspecified>"),
        artifact_kind=kind,
        architectures=tuple(a for a in archs if isinstance(a, str))
        if isinstance(archs, (list, tuple))
        else (),
        model_type=raw_mt,
        hidden_size=_pos_int(raw.get("hidden_size")),
        head_dim=_pos_int(raw.get("head_dim")),
        num_hidden_layers=_pos_int(raw.get("num_hidden_layers")),
        num_nextn_predict_layers=_pos_int(raw.get("num_nextn_predict_layers")) or 0,
        quantization_config=quant,
        is_moe=is_moe,
        expert_count=experts,
        expert_used_count=_pos_int_of(
            raw, "expert_used_count", "active_experts", *_EXPERTS_USED_KEYS
        ),
        hidden_act=raw.get("hidden_act") if isinstance(raw.get("hidden_act"), str) else None,
        is_fused_qkv=bool(
            raw.get("is_fused_qkv")
            or raw.get("fused_qkv")
            or raw.get("multi_query")
            or raw_mt in _FUSED_QKV_TYPES
        ),
        is_mla=bool(raw.get("is_mla") or raw_mt in _MLA_TYPES),
        is_hybrid=is_hybrid,
        non_interval_hybrid=bool(raw.get("non_interval_hybrid")),
        layer_types=layer_types,
        has_ple=bool(
            raw.get("has_ple")
            or raw.get("has_hashed_ple")
            or raw.get("ple_layer_ids")
            or (_pos_int(raw.get("ple_ngram_size")) or 0) > 0
        ),
        has_processor=bool(has_vis_mod or any(raw.get(k) for k in _VISION_TRAIT_KEYS)),
        is_reward_model=bool(raw.get("is_reward_model")),
        gguf_drops_output=bool(raw.get("gguf_drops_output")),
        gguf_file=raw.get("gguf_file") if isinstance(raw.get("gguf_file"), str) else None,
        absorbable_rotation=rot,
        config_loaded=loaded,
        offline_missing=bool(raw.get("offline_missing")),
        blocked_run_dir=raw.get("blocked_run_dir"),
    )


def inspect_model_traits(
    source: str | Path, *, allow_hub: bool = False, gguf_file: str | None = None
) -> ModelTraits:
    """What can be read about a model here, or from the Hub when ``allow_hub``."""
    from actuator.recipes.schema import is_gguf_source

    raw = str(source)
    path = Path(raw).expanduser()
    folder = _resolve_local_model_dir(path)
    here = path.exists()
    blocked = (_find_blocked_run_dir(path) or _find_blocked_run_dir(folder)) if here else None
    where = folder if here else Path(raw)
    if is_gguf_source(str(where), gguf_file):
        return _traits_from_gguf(raw, where, gguf_file, blocked)
    if path.is_dir():
        return _traits_from_local_dir(raw, folder, blocked, allow_hub=allow_hub)
    if here or raw.startswith(("/", "./", "../", "~")):
        return ModelTraits(raw)
    try:
        file = _config_file(raw, read_hub=allow_hub)
    except (Unavailable, ActuatorRefusal):
        with contextlib.suppress(ValueError):
            repo, revision = split_revision(raw)
            adapter = cached_file(repo, "adapter_config.json", revision)
            if adapter:
                return _traits_of_adapter(raw, adapter.parent, allow_hub=allow_hub)
        return ModelTraits(raw, offline_missing=_is_offline())
    config = _read_json_dict(file)
    if config is None:
        return ModelTraits(raw)
    return _traits_from_config(raw, config, model_dir=file.parent)
