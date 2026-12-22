"""Model config, safetensors header, GGUF shard header, and HF cache readers (zero torch)."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal
from actuator.recipes.memory.lora_targets import MLP_NAMES, is_excluded_lora_target_name
from actuator.recipes.memory.types import (
    _BNB_STATE,
    _BYTES,
    _COUNTED,
    _GGUF_META,
    _HEADER_BYTES,
    _HEADER_DTYPES,
    _WEIGHT_FILES,
    Unavailable,
    _check_stored_quantization,
    _Count,
    _extract_shape,
    _is_multimodal,
    _mlx_stored_bits,
    _Offline,
    _text_config,
    stored_quantization,
)
from actuator.recipes.schema import hub_source, is_gguf_source

_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.")
_GGUF_FROZEN_TABLE_TOKENS = (
    "per_layer_token_embd",
    "embed_tokens_per_layer",
    "engram",
    "ngram_embedding",
)
_GGUF_DECODE_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    UnicodeDecodeError,
    OverflowError,
)

_CONFIG_READING = """\
import json, sys
try:
    from transformers import CONFIG_MAPPING, AutoConfig
except ImportError:
    raise SystemExit(print("null"))
raw = json.load(sys.stdin)
if raw.get("model_type") not in CONFIG_MAPPING:
    raise SystemExit(print(json.dumps(f"does not know model type {raw.get('model_type')!r}")))
try:
    config = AutoConfig.for_model(**raw).get_text_config()
except (KeyError, ValueError, TypeError):
    raise SystemExit(print("{}"))
print(json.dumps({key: getattr(config, key, None) for key in sys.argv[1:]}))
"""


def _gguf_kv_decoded(kv_map: Mapping[str, Any], keys: tuple[str, ...]) -> list[Any]:
    out: list[Any] = []
    for key in keys:
        entry = kv_map.get(key)
        if entry is None:
            continue
        try:
            out.append(entry.decode())
        except _GGUF_DECODE_ERRORS:
            continue
    return out


def _gguf_kv_int(kv_map: Mapping[str, Any], *keys: str) -> int | None:
    for val in _gguf_kv_decoded(kv_map, keys):
        if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
            return int(val)
    return None


def _gguf_kv_int_list(kv_map: Mapping[str, Any], *keys: str) -> list[int]:
    for val in _gguf_kv_decoded(kv_map, keys):
        if isinstance(val, (list, tuple)):
            return [int(x) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return []


def _resolve_gguf_shards(model: str, gguf_file: str | None) -> tuple[Path, ...]:
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths

    local = Path(model).expanduser()
    if local.is_file() and local.suffix.lower() == ".gguf":
        return resolve_gguf_shard_paths(local)
    if local.is_dir():
        return resolve_gguf_shard_paths((local / gguf_file) if gguf_file else local)
    if gguf_file:
        try:
            from huggingface_hub import try_to_load_from_cache

            repo, revision = hub_source(model)
            cached = try_to_load_from_cache(repo, gguf_file, revision=revision)
            if isinstance(cached, str) and Path(cached).is_file():
                return resolve_gguf_shard_paths(Path(cached))
        except (ImportError, OSError, ValueError):
            return ()
    return ()


def _read_gguf_config(
    model: str, *, gguf_file: str | None = None, read_hub: bool = True
) -> dict[str, Any]:
    """Synthesize a model config + packed layer byte counts from local/cached ``.gguf`` headers."""
    from actuator.compress._gguf_io import read_gguf_header

    shards = _resolve_gguf_shards(model, gguf_file)
    if not shards:
        raise Unavailable(
            f"{model} ({gguf_file or 'GGUF'}) is not downloaded locally yet; packed GGUF header "
            "memory counts are computed once the shard is available locally"
        )
    kv_map: dict[str, Any] = {}
    layer_bytes: dict[int, int] = {}
    non_layer = frozen_tbl = total_bytes = param_count = 0
    ple_layers: set[int] = set()
    engram_layers: set[int] = set()
    type_bytes: Counter[str] = Counter()
    has_output_weight = False
    for shard in shards:
        try:
            hdr = read_gguf_header(shard)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise Unavailable(f"could not read GGUF header from {shard.name}: {exc}") from None
        for k, v in hdr.kv_map.items():
            kv_map.setdefault(k, v)
        for t in hdr.tensors:
            has_output_weight = has_output_weight or t.name == "output.weight"
            total_bytes += t.nbytes
            param_count += math.prod(int(d) for d in t.dims) if t.dims else 0
            type_bytes[t.type_name] += t.nbytes
            low = t.name.lower()
            blk = _GGUF_BLK_RE.match(t.name)
            if any(tok in low for tok in _GGUF_FROZEN_TABLE_TOKENS):
                frozen_tbl += t.nbytes
                if blk is not None:
                    (engram_layers if ("engram" in low or "ngram" in low) else ple_layers).add(
                        int(blk.group(1))
                    )
            elif blk is not None:
                idx = int(blk.group(1))
                layer_bytes[idx] = layer_bytes.get(idx, 0) + t.nbytes
            else:
                non_layer += t.nbytes

    arch_entry = kv_map.get("general.architecture")
    arch = str(arch_entry.decode()).strip().lower() if arch_entry is not None else "llama"
    raw_blocks = _gguf_kv_int(kv_map, f"{arch}.block_count")
    nextn = (_gguf_kv_int(kv_map, f"{arch}.nextn_predict_layers") or 0) if arch == "qwen4exp" else 0
    n_layers = (
        max(1, raw_blocks - nextn)
        if raw_blocks is not None
        else (max(layer_bytes) + 1 if layer_bytes else 1)
    )
    if nextn > 0:
        layer_bytes = {k: v for k, v in layer_bytes.items() if k < n_layers}
    hidden = _gguf_kv_int(kv_map, f"{arch}.embedding_length") or 4096
    heads = _gguf_kv_int(kv_map, f"{arch}.attention.head_count") or max(1, hidden // 128)
    vocab = _gguf_kv_int(kv_map, f"{arch}.vocab_size")
    if vocab is None:
        toks = _gguf_kv_decoded(kv_map, ("tokenizer.ggml.tokens",))
        if toks:
            vocab = len(toks[0]) if isinstance(toks[0], Sequence) else None
    cfg: dict[str, Any] = {
        "model_type": arch,
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": _gguf_kv_int(kv_map, f"{arch}.feed_forward_length") or hidden * 4,
        "num_attention_heads": heads,
        "num_key_value_heads": _gguf_kv_int(kv_map, f"{arch}.attention.head_count_kv") or heads,
        "head_dim": _gguf_kv_int(kv_map, f"{arch}.attention.key_length") or max(1, hidden // heads),
        "vocab_size": vocab or 32000,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": not has_output_weight,
        _GGUF_META: {
            "arch": arch,
            "total_bytes": total_bytes,
            "non_layer_bytes": non_layer,
            "layer_bytes": layer_bytes,
            "frozen_table_bytes": frozen_tbl,
            "param_count": param_count,
            "quant_summary": type_bytes.most_common(1)[0][0] if type_bytes else "gguf",
            "shard_count": len(shards),
        },
    }
    for cfg_key, val in (
        ("num_local_experts", _gguf_kv_int(kv_map, f"{arch}.expert_count")),
        ("num_experts_per_tok", _gguf_kv_int(kv_map, f"{arch}.expert_used_count")),
        ("moe_intermediate_size", _gguf_kv_int(kv_map, f"{arch}.expert_feed_forward_length")),
        (
            "ple_layer_ids",
            sorted(
                ple_layers
                | set(_gguf_kv_int_list(kv_map, f"{arch}.ple_layer_ids", f"{arch}.ple.layers"))
            ),
        ),
        (
            "engram_layer_ids",
            sorted(engram_layers | set(_gguf_kv_int_list(kv_map, f"{arch}.engram_layer_ids"))),
        ),
    ):
        if val:
            cfg[cfg_key] = val
    return cfg


def read_config(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None
) -> dict[str, Any]:
    """Read ``config.json`` (or packed ``.gguf`` headers) with optional safetensors tensor counts."""
    if is_gguf_source(model, gguf_file):
        return _read_gguf_config(model, gguf_file=gguf_file, read_hub=read_hub)
    config = _config_json(model, read_hub=read_hub)
    shape = _extract_shape(config)
    needs_count = (
        shape is None
        or _is_multimodal(config)
        or shape.mxfp4
        or (
            "quantization_config" in config
            and stored_quantization(config) is None
            and _mlx_stored_bits(config) is None
        )
    )
    if not needs_count:
        return config
    try:
        counted: _Count | Unavailable = _count(model, config, read_hub=read_hub)
    except Unavailable as why:
        if shape is not None:
            return config
        counted = why
    return {**config, _COUNTED: counted}


def _offline() -> bool:
    from huggingface_hub import constants

    return os.environ.get("HF_HUB_OFFLINE", "").upper() in constants.ENV_VARS_TRUE_VALUES or bool(
        constants.HF_HUB_OFFLINE
    )


def _config_json(model: str, *, read_hub: bool = True) -> dict[str, Any]:
    local = Path(model).expanduser()
    if local.is_dir():
        return _load(local / "config.json")
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        HfHubHTTPError,
        HFValidationError,
        LocalEntryNotFoundError,
    )

    repo, revision = hub_source(model)
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except HFValidationError as exc:
        raise as_refusal(exc) or ActuatorRefusal(str(exc)) from None
    if isinstance(cached, str):
        return _load(Path(cached))
    if not read_hub:
        raise _Offline(
            f"{repo}'s config.json is not in the Hugging Face cache (dry run skips Hub downloads)"
        )
    if _offline():
        raise _Offline(
            f"offline (HF_HUB_OFFLINE), and {repo}'s config.json is not in the Hugging Face cache"
        )
    try:
        return _load(Path(hf_hub_download(repo, "config.json", revision=revision)))
    except (LocalEntryNotFoundError, ConnectionError, TimeoutError):
        raise _Offline(
            (
                f"offline (the Hub could not be reached), and {repo}'s config.json is not in "
                "the Hugging Face cache"
            )
        ) from None
    except OSError as exc:
        why = (
            f"the Hugging Face Hub keeps {repo} gated, and this computer has no access to it"
            if isinstance(exc, GatedRepoError)
            else f"{repo} holds no config.json"
            if isinstance(exc, EntryNotFoundError)
            else (
                f"the Hugging Face Hub did not give {repo}'s config.json: the model is "
                "private, or its name or revision is wrong"
            )
            if isinstance(exc, HfHubHTTPError)
            else (
                f"{repo}'s config.json could not be saved in the Hugging Face cache ("
                f"{exc.strerror or 'the write failed'})"
            )
        )
        raise Unavailable(why) from None


def _expert(features: dict[str, int], name: str, count: int) -> None:
    if not is_excluded_lora_target_name(name, freeze_moe_router=False):
        leaf = name.rpartition(".")[2]
        if leaf in MLP_NAMES:
            features[leaf] = features.get(leaf, 0) + count


def _count(model: str, config: Mapping[str, Any], *, read_hub: bool = True) -> _Count:
    _check_stored_quantization(config)
    qcfg = config.get("quantization_config")
    method = qcfg.get("quant_method") if isinstance(qcfg, Mapping) else None
    text = _text_config(config)
    fields = {k: text.get(k) for k in ("vocab_size", "hidden_size", "num_hidden_layers")}
    missing = [k for k, v in fields.items() if not isinstance(v, int) or v < 1]
    if missing:
        read = _read_by_transformers(json.dumps(config, sort_keys=True), tuple(missing))
        if isinstance(read, str):
            raise Unavailable(
                f"the config has no {', '.join(missing)} by those names, and "
                f"transformers, which reads the names each model stores them under, {read}"
            )
        fields.update({k: read.get(k) for k in missing})
        missing = [k for k in missing if not isinstance(fields[k], int) or fields[k] < 1]
        if missing:
            raise Unavailable(f"transformers reads no {', '.join(missing)} from the config")
    vocab = fields["vocab_size"]
    tensors = _tensors(model, read_hub=read_hub)
    names = {name for name, _, _ in tensors}
    packed = {name.partition(_BNB_STATE)[0] for name in names if _BNB_STATE in name}
    parameters = quantizable = experts = embeddings = 0
    adapted: list[tuple[str, int]] = []
    expert_features: dict[str, int] = {}
    hidden_shapes = False
    floats: dict[str, int] = {}
    leaves: list[tuple[str, int]] = []
    for name, dtype, shape in tensors:
        numel = math.prod(shape)
        head, sep, _ = name.partition(".weight.")
        if sep and f"{head}.weight" in packed:
            continue
        module = name.rpartition(".")[0]
        if name in packed:
            values = numel * _HEADER_BYTES.get(dtype, 1) * 2
            parameters = parameters + values
            quantizable = quantizable + values
            hidden_shapes = True
            leaves.append((module, values))
            continue
        stem, _, suffix = name.rpartition("_")
        if suffix == "scales" and f"{stem}_blocks" in names:
            continue
        if suffix == "blocks" and f"{stem}_scales" in names:
            parameters = parameters + numel * 2
            quantizable = quantizable + numel * 2
            experts += numel * 2 if ".experts." in name else 0
            leaves.append((module, numel * 2))
            if ".experts." in name and len(shape) == 4:
                _expert(expert_features, stem, shape[0] * (shape[1] + shape[2] * 32))
            continue
        parameters += numel
        leaves.append((module, numel))
        if sorted(shape) == sorted((vocab, fields["hidden_size"])):
            embeddings += 1
        if dtype in _HEADER_DTYPES:
            floats[dtype] = floats.get(dtype, 0) + numel
        if len(shape) < 2 or name.endswith("bias") or vocab in shape:
            continue
        if ".experts." in name:
            quantizable = quantizable + numel
            experts = experts + numel
            _expert(
                expert_features,
                name if len(shape) == 3 else module,
                shape[0] * (shape[1] + shape[2]) if len(shape) == 3 else (shape[0] + shape[1]),
            )
        elif len(shape) == 2:
            quantizable += numel
            adapted.append((module, shape[0] + shape[1]))
    declared = (
        text.get("dtype")
        or text.get("torch_dtype")
        or config.get("dtype")
        or config.get("torch_dtype")
    )
    dtype = (
        declared
        if declared in _BYTES
        else (_HEADER_DTYPES[max(floats, key=floats.__getitem__)] if floats else None)
    )
    if dtype is None or not parameters:
        raise Unavailable("its safetensors header holds no floating-point weights it counts")
    own = any(
        name.rpartition(".")[0].endswith("lm_head") and not name.endswith(".bias") for name in names
    )
    tied = not own and (
        embeddings == 1 or any(part.get("tie_word_embeddings") for part in (text, config))
    )
    if tied:
        leaves.append(("lm_head", vocab * fields["hidden_size"]))
    return _Count(
        parameters=parameters,
        quantizable=quantizable,
        experts=experts,
        leaves=tuple(leaves),
        adapted=None if hidden_shapes else tuple(adapted),
        expert_features=tuple(sorted(expert_features.items())),
        kind=" ".join(
            [str(text.get("model_type") or config.get("model_type") or "")]
            + list(config.get("architectures") or [])
        ),
        tied=tied,
        stored4=stored_quantization(config) is not None,
        mxfp4=method == "mxfp4",
        vocab=vocab,
        hidden=fields["hidden_size"],
        layers=fields["num_hidden_layers"],
        dtype=dtype,
    )


@functools.cache
def _read_by_transformers(config: str, keys: tuple[str, ...]) -> dict[str, Any] | str:
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CONFIG_READING, *keys],
            input=config,
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        read = json.loads(done.stdout.splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "could not be run to read them"
    return "is not installed" if read is None else read


@functools.cache
def _tensors(model: str, read_hub: bool = True) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    try:
        from huggingface_hub import get_local_safetensors_metadata, get_safetensors_metadata
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            NotASafetensorsRepoError,
            SafetensorsParsingError,
        )
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    local = Path(model).expanduser()
    repo, revision = (str(local), None) if local.is_dir() else hub_source(model)
    folder = local if local.is_dir() else _cached_snapshot(repo, revision, _WEIGHT_FILES[:1])
    if folder is None and not read_hub:
        raise _Offline(
            (
                f"{repo}'s weights are not in the Hugging Face cache to count (dry run skips "
                "Hub downloads)"
            )
        )
    if folder is None and _offline():
        raise _Offline(
            (
                f"offline (HF_HUB_OFFLINE), and {repo}'s weights are not in the Hugging Face "
                "cache to count"
            )
        )
    try:
        metadata = (
            get_local_safetensors_metadata(folder)
            if folder is not None
            else get_safetensors_metadata(repo, revision=revision)
        )
    except NotASafetensorsRepoError:
        raise Unavailable(f"{repo} holds no safetensors weights, whose header it counts") from None
    except (SafetensorsParsingError, ValueError):
        raise Unavailable(f"{repo}'s safetensors header could not be read") from None
    except GatedRepoError:
        raise Unavailable(
            f"the Hugging Face Hub keeps {repo} gated, and this computer has no access to it"
        ) from None
    except HfHubHTTPError as exc:
        raise Unavailable(
            (
                f"the Hugging Face Hub did not give {repo}'s weights' header: it answered "
                f"{exc.response.status_code}"
            )
        ) from None
    except OSError as exc:
        raise _Offline(
            (
                f"{repo}'s weights' header could not be read ("
                f"{exc.strerror or 'the Hub could not be reached'})"
            )
        ) from None
    except Exception as exc:
        from actuator.errors import refusal_record

        try:
            code = refusal_record(exc)["code"]
        except TypeError:
            raise exc from None
        if code not in ("hub_unreachable", "offline_missing"):
            raise
        raise _Offline(
            (
                f"the Hub could not be reached, and {repo}'s weights are not in the Hugging "
                "Face cache to count"
            )
        ) from None
    return tuple(
        (name, info.dtype, tuple(info.shape))
        for f in metadata.files_metadata.values()
        for name, info in f.tensors.items()
    )


def _cache_file(repo: str, filename: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        pass
    else:
        return (
            found
            if isinstance(found := try_to_load_from_cache(repo, filename, revision=revision), str)
            else None
        )
    env = os.environ
    hf_home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "huggingface"
    )
    cache = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
    folder = Path(os.path.expandvars(os.path.expanduser(cache or os.path.join(hf_home, "hub")))) / (
        "models--" + repo.replace("/", "--")
    )
    commit = revision or "main"
    try:
        commit = (folder / "refs" / commit).read_text(encoding="utf-8").strip() or commit
    except OSError:
        pass
    path = folder / "snapshots" / commit / filename
    return str(path) if path.is_file() else None


def _cached_snapshot(
    repo: str, revision: str | None, names: Sequence[tuple[str, str]] = _WEIGHT_FILES
) -> Path | None:
    def cached(fn: str) -> str | None:
        return _cache_file(repo, fn, revision)

    for index, single in names:
        found = cached(index)
        if found is not None:
            try:
                files = set(json.loads(Path(found).read_bytes())["weight_map"].values())
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return None
            return Path(found).parent if files and all(map(cached, files)) else None
        found = cached(single)
        if found is not None:
            return Path(found).parent
    return None


def downloaded(model: str) -> bool:
    """Return True if ``model`` is a local folder or all weight shards are cached locally."""
    local = Path(model).expanduser()
    return True if local.is_dir() else _cached_snapshot(*hub_source(model)) is not None


def _load(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise Unavailable(f"{path} could not be read as JSON: {exc.args[-1]}") from None
    if not isinstance(config, dict):
        raise Unavailable(f"{path} is not a JSON object")
    return config
