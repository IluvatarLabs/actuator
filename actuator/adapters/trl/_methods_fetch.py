"""Pinned Hub snapshots, source binding, LoRA merge/export, page-cache drop, and model classes."""

from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect
from actuator.recipes.schema import ApplianceRecipe, hub_source

logger = logging.getLogger(__name__)

LOADER_FILES = (
    "*.json",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
)
HF_WEIGHTS = ("model*.safetensors", "pytorch_model*.bin")
_NO_ABORT: list[bool] = []
_SPECIAL_TOKENS = ("bos_token_id", "eos_token_id", "pad_token_id")


def _byte_bars(on_bytes: Callable[[int, int], None]) -> Any:
    """Progress bar subclass handed to ``snapshot_download`` to stream written/received bytes."""
    from huggingface_hub.utils import tqdm as hub_tqdm

    written: list[Any] = []
    received: list[Any] = []

    class Bars(hub_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.counted = {
                "huggingface_hub.snapshot_download": written,
                "huggingface_hub.snapshot_download.transfer": received,
            }.get(kwargs.get("name"))
            super().__init__(*args, **kwargs)
            if self.counted is not None:
                self.counted.append(self)

        def update(self, n: float | None = 1) -> bool | None:
            shown = super().update(n)
            if self.disable:
                self.n += n or 0
            if self.counted is not None:
                total = sum(int(bar.total or 0) for bar in written)
                done = max(sum(int(bar.n) for bar in written), sum(int(bar.n) for bar in received))
                on_bytes(min(done, total), total)
            return shown

    return Bars


def pinned_snapshot(
    model: str,
    weights: Sequence[str],
    *,
    on_bytes: Callable[[int, int], None] | None = None,
    gguf_file: str | None = None,
) -> Path:
    """Return local directory for ``model`` at its pinned revision, downloading missing weights."""
    from huggingface_hub import HfApi, is_offline_mode, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    from actuator.recipes.pipeline import FlowError

    source, revision = hub_source(model)
    local = Path(source).expanduser()
    if local.exists():
        return local
    if gguf_file:
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        weights = expand_gguf_shard_patterns(gguf_file)
    bars = None if on_bytes is None else _byte_bars(on_bytes)

    def _fetched(patterns: list[str]) -> Path:
        asked = {"revision": revision, "allow_patterns": patterns, "tqdm_class": bars}
        if not is_offline_mode():
            try:
                return Path(snapshot_download(source, **asked))
            except Exception as exc:
                httpx = sys.modules.get("httpx")
                cut = () if httpx is None else (httpx.ConnectError, httpx.TimeoutException)
                if not isinstance(exc, cut):
                    raise
        return Path(snapshot_download(source, local_files_only=True, **asked))

    if not weights:
        return _fetched(list(LOADER_FILES))
    is_gguf = any(str(pat).lower().endswith(".gguf") for pat in weights)
    if is_gguf:
        folder = _fetched(
            [
                *weights,
                "tokenizer*.json",
                "tokenizer.model",
                "special_tokens_map.json",
                "chat_template*.jinja",
            ]
        )
        if any(any(folder.glob(pattern)) for pattern in weights):
            return folder
    else:
        for pattern in weights:
            folder = _fetched([*LOADER_FILES, pattern])
            if any(folder.glob(pattern)):
                return folder

    info = HfApi().model_info(source, revision=revision)
    listed = [sibling.rfilename for sibling in info.siblings or ()]

    def _holds(patterns: Sequence[str]) -> bool:
        return (
            next(filter_repo_objects(items=listed, allow_patterns=list(patterns)), None) is not None
        )

    files = " or ".join(weights)
    if _holds(weights):
        raise FlowError(
            f"The download of {model} did not complete: the Hub lists its weights ({files} "
            "files), and this computer's copy does not hold them. Check the network and the free "
            "disk, then run again. Nothing was run."
        )
    if _holds(("pytorch_model*.bin",)) and "pytorch_model*.bin" not in weights:
        raise FlowError(
            f"{model} keeps its weights as .bin files (pytorch_model*.bin), and the Mac engine "
            "(training.engine: mlx) reads safetensors weights only. Train it on the TRL engine, "
            "which reads them: training.engine: trl in the recipe, or actuator train --engine "
            "trl. Nothing was run."
        )
    if is_gguf:
        raise FlowError(
            f"{model} holds no GGUF files matching {files} at that revision. Check --gguf-file "
            "against the repository's file list. Nothing was run."
        )
    if _holds(("*.gguf", "*/*.gguf")):
        raise FlowError(
            f"{model} is a GGUF repository (holds .gguf files rather than safetensors weights). "
            "Pass --gguf-file <quant/model.gguf> to train a packed GGUF directly, or name the "
            "original 16-bit model repository. Nothing was run."
        )
    raise FlowError(
        f"{model} holds no transformers weights ({files} files) at that revision, so there is "
        "no model to load. Name a Hugging Face transformers repository or pass --gguf-file for "
        "a GGUF repository. Nothing was run."
    )


def abort_fetch() -> None:
    """Abort active Xet file transfers started by :func:`pinned_snapshot` during shutdown."""
    try:
        from huggingface_hub.utils._xet import abort_xet_session
    except ImportError:
        if not _NO_ABORT:
            _NO_ABORT.append(True)
            import huggingface_hub

            logger.warning(
                "The installed huggingface_hub (%s) cannot end a download under way, so this "
                "stop waits for the files already downloading. huggingface_hub 1.20 or later can end them.",
                huggingface_hub.__version__,
            )
        return
    try:
        abort_xet_session()
    except Exception as exc:
        if not _NO_ABORT:
            _NO_ABORT.append(True)
            logger.warning("could not end the model download under way: %s", exc)


def snapshot_bytes(model: str, weights: Sequence[str]) -> int | None:
    """Estimate bytes :func:`pinned_snapshot` will fetch via ``dry_run``, or ``None`` if unavailable."""
    from huggingface_hub import is_offline_mode, snapshot_download
    from huggingface_hub.utils import filter_repo_objects
    from huggingface_hub.utils import tqdm as hub_tqdm

    source, revision = hub_source(model)
    if Path(source).expanduser().exists() or is_offline_mode():
        return 0
    if "dry_run" not in inspect.signature(snapshot_download).parameters:
        return None

    class _Silent(hub_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **{**kwargs, "disable": True})

    for pattern in weights:
        try:
            listed = snapshot_download(
                source,
                revision=revision,
                allow_patterns=[*LOADER_FILES, pattern],
                dry_run=True,
                tqdm_class=_Silent,
            )
        except Exception as exc:
            logger.debug("dry_run size check skipped for %s (%s): %s", source, pattern, exc)
            return None
        names = [entry.filename for entry in listed]
        if next(filter_repo_objects(items=names, allow_patterns=[pattern]), None) is not None:
            sizes = [entry.file_size for entry in listed if entry.will_download]
            return None if None in sizes else sum(sizes)
    return None


def source_binding(
    spec: str, weights: Sequence[str], *, gguf_file: str | None = None
) -> dict[str, str]:
    """Bind a model/tokenizer/template/teacher spec to its exact local digest or Hub commit."""
    source, revision = hub_source(spec)
    local = Path(source).expanduser()
    if local.exists():
        from actuator.actuators.export import inspect_artifact
        from actuator.audit.evidence import digest_file

        resolved = local.resolve()
        if resolved.is_file():
            if resolved.suffix.lower() == ".gguf" and resolved.stat().st_size > 64 * 1024 * 1024:
                import hashlib

                size = resolved.stat().st_size
                chunk = 4 * 1024 * 1024
                h = hashlib.sha256()
                h.update(f"gguf:{size}:".encode("ascii"))
                with resolved.open("rb") as fh:
                    h.update(fh.read(chunk))
                    fh.seek(max(0, size - chunk))
                    h.update(fh.read(chunk))
                identity = f"sha256:{h.hexdigest()}"
            else:
                identity = digest_file(resolved)
        else:
            identity = inspect_artifact(resolved).digest
        return {
            "declared": spec,
            "effective": spec,
            "identity": identity,
            "kind": "local",
            "path": str(resolved),
        }

    snapshot = pinned_snapshot(spec, weights, gguf_file=gguf_file)
    commit = snapshot.name
    effective = spec if revision == commit and len(commit) == 40 else f"{source}@{commit}"
    return {
        "declared": spec,
        "effective": effective,
        "identity": f"hub:{source}@{commit}",
        "kind": "hub",
        "revision": commit,
    }


def model_class(kind: str) -> type:
    """Return the transformers model class for ``transform.kind``."""
    if kind == "reward":
        return _reward_model()
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM


@functools.cache
def _reward_model() -> type:
    """``AutoModelForSequenceClassification`` defaulting to ``num_labels=1``."""
    from transformers import AutoModelForSequenceClassification

    class RewardModel(AutoModelForSequenceClassification):
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            return super().from_pretrained(*args, **{"num_labels": 1, **kwargs})

    return RewardModel


def trained_config(model: Any) -> dict[str, Any]:
    """Serialize special-token ids and generation config from the trained PEFT model."""
    trained = model.get_base_model()
    generation = trained.generation_config if trained.can_generate() else None
    return {
        **{name: getattr(trained.config, name, None) for name in _SPECIAL_TOKENS},
        "generation_config": None
        if generation is None
        else json.loads(generation.to_json_string(keys_to_pop=["compile_config"])),
    }


def _reclaimable_room() -> int | None:
    try:
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        room = int(fields["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None
    try:
        group = next(
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
    except (OSError, StopIteration):
        return room
    root = Path("/sys/fs/cgroup")
    folder = root / group.strip("/")
    while True:
        try:
            values = [
                (folder / n).read_text().strip()
                for n in ("memory.max", "memory.high")
                if (folder / n).is_file()
            ]
            limits = [int(v) for v in values if v != "max"]
            if limits:
                held = int((folder / "memory.current").read_text())
                stat = dict(
                    line.split() for line in (folder / "memory.stat").read_text().splitlines()
                )
                room = min(room, min(limits) - held + int(stat["file"]))
        except (OSError, KeyError, ValueError):
            return None
        if folder == root or root not in folder.parents:
            return room
        folder = folder.parent


def _fit_together(base: Sequence[Path]) -> bool:
    from huggingface_hub import parse_local_safetensors_file_metadata
    from huggingface_hub.errors import SafetensorsParsingError

    room = _reclaimable_room()
    if room is None:
        return False
    weights = 0
    try:
        for path in base:
            if path.suffix != ".safetensors":
                return False
            counts = parse_local_safetensors_file_metadata(path).parameter_count
            weights += sum(n * (2 if dtype == "U8" else 1) for dtype, n in counts.items())
        stored = sum(path.stat().st_size for path in base)
    except (OSError, SafetensorsParsingError) as exc:
        logger.warning("the base's size could not be read, so its page cache is dropped: %s", exc)
        return False
    return stored + 4 * weights <= room


def drop_page_cache(model: str, model_args: Mapping[str, Any], adapter: Path | None = None) -> None:
    """Advise kernel to drop clean page-cache pages for read base/adapter weights when RAM is tight."""
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return
    from huggingface_hub import try_to_load_from_cache

    base: list[Path] = []
    try:
        source, revision = hub_source(model)
        folder: Path | None = Path(source).expanduser()
        if not folder.is_dir():
            config = try_to_load_from_cache(
                source, "config.json", cache_dir=model_args.get("cache_dir"), revision=revision
            )
            folder = Path(config).parent if isinstance(config, str) else None
        if folder is not None:
            base = [path for pattern in HF_WEIGHTS for path in folder.glob(pattern)]
    except (OSError, ValueError) as exc:
        logger.warning("the files of %s keep their page cache: %s", model, exc)
    if base and _fit_together(base):
        return
    for path in ([] if adapter is None else [adapter]) + base:
        try:
            with path.open("rb") as stream:
                advise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            logger.warning("%s keeps its page cache: %s", path, exc)


def _merged(model: Any) -> Any:
    """Merge PEFT adapter with ``safe_merge=True``, converting NaN failure to ``FlowError``."""
    from actuator.recipes.pipeline import FlowError

    try:
        return model.merge_and_unload(safe_merge=True)
    except ValueError as exc:
        if not str(exc).startswith("NaNs detected in the merged"):
            raise
        raise FlowError(
            "Training diverged: the trained weights hold NaN or inf (values that are not "
            "numbers), so nothing was exported. Run it again with a lower training.learning_rate."
        ) from None


def merge_lora(model: Any, dtype: Any = None) -> Any:
    """Merge a 16-bit single-process LoRA adapter into its base weights and optionally cast."""
    from accelerate.utils.memory import clear_device_cache

    clear_device_cache()
    merged = _merged(model)
    return merged if dtype is None else merged.to(dtype)


def merge_onto_base(spec: Mapping[str, Any]) -> Any:
    """Load the unquantized 16-bit base, apply the saved adapter, merge, and return ``(model, tokenizer)``."""
    import torch
    from accelerate.hooks import remove_hook_from_submodules
    from peft import (
        MODEL_TYPE_TO_PEFT_MODEL_MAPPING,
        PeftConfig,
        PeftModel,
        set_peft_model_state_dict,
    )
    from peft.utils import SAFETENSORS_WEIGHTS_NAME, TrainableTokensWrapper, load_peft_weights
    from transformers import AutoConfig, GenerationConfig

    from actuator.adapters.loading import dequantized, holds_processor, unquantized
    from actuator.adapters.trl.appliance import resolve_vlm_loaders
    from actuator.adapters.trl.measure import _spread
    from actuator.recipes.pipeline import FlowError

    merge = spec["merge"]
    saved = Path(merge["adapter"])
    trained = merge["trained"]
    shared = {k: v for k, v in spec["model_args"].items() if k == "trust_remote_code"}
    options = dict(spec["model_args"])
    options["dtype"] = (
        getattr(torch, spec["dtype"]) if spec["dtype"] else options.get("dtype", "auto")
    )
    source, revision = hub_source(spec["model"])
    config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    unpack = dequantized(config)
    options.update(unpack)
    loader, encoder = resolve_vlm_loaders(
        merge["kind"], config, images=holds_processor(saved), declared=merge["vllm"]
    )
    template = spec["chat_template"]
    tokenizer = None
    if template is not None:
        tok_src, tok_rev = hub_source(spec["tokenizer"] or spec["model"])
        tokenizer = encoder.from_pretrained(tok_src, revision=tok_rev, **shared)

    if torch.cuda.is_available():
        base = _spread(loader, source, revision, options, template=template, tokenizer=tokenizer)
        if base is None:
            raise FlowError(
                f"{spec['model']} in 16 bits does not fit the GPUs this run uses and this "
                "computer's memory together. Run on a computer with more memory; the adapter is "
                "kept in adapter/. Nothing was exported."
            )
        remove_hook_from_submodules(base)
        base.__dict__.pop("hf_device_map", None)
    else:
        from actuator.adapters.loading import full_precision
        from actuator.adapters.trl.measure import _cloned

        base = full_precision(loader.from_pretrained(source, revision=revision, **options))
        if template is not None:
            base = _cloned(base, tokenizer, template)
    if unpack:
        base = unquantized(base)
    if trained is not None:
        for name in _SPECIAL_TOKENS:
            setattr(base.config, name, trained[name])
        if base.can_generate():
            base.generation_config = GenerationConfig.from_dict(trained["generation_config"])

    peft_cfg = PeftConfig.from_pretrained(str(saved))
    rebuild = (
        MODEL_TYPE_TO_PEFT_MODEL_MAPPING["SEQ_CLS"]
        if peft_cfg.task_type == "SEQ_CLS"
        else PeftModel
    )
    adapted = rebuild(base, peft_cfg)
    loaded = set_peft_model_state_dict(adapted, load_peft_weights(str(saved), device="cpu"))
    tied = tuple(
        f"{name}.token_adapter."
        for name, module in adapted.named_modules()
        if isinstance(module, TrainableTokensWrapper)
        and module.token_adapter.tied_adapter is not None
    )
    weight_tags = ("lora_", "trainable_tokens_delta", "modules_to_save")
    dropped = [
        k
        for k in loaded.missing_keys
        if any(w in k for w in weight_tags) and not k.startswith(tied)
    ] + list(loaded.unexpected_keys)
    if dropped:
        raise ActuatorDefect(
            f"the trained LoRA adapter did not load onto the unquantized base for the merge: "
            f"{len(dropped)} key(s) dropped, first {dropped[:3]}"
        )
    merged = _merged(adapted)
    drop_page_cache(spec["model"], spec["model_args"], saved / SAFETENSORS_WEIGHTS_NAME)
    tokenizer = encoder.from_pretrained(str(saved), **shared)
    if trained is None:
        from transformers.trainer_utils import align_special_tokens

        align_special_tokens(merged, tokenizer)
    return merged, tokenizer


def merged_export(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the saved LoRA adapter onto its 16-bit base and export to ``spec['merge']['export']``."""
    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl.measure import _placement
    from actuator.recipes.pipeline import save_model_and_tokenizer

    model, tokenizer = merge_onto_base(spec)
    exported = export_backend_native(
        (model, tokenizer),
        Path(spec["merge"]["export"]),
        exporter=save_model_and_tokenizer,
        hashed=False,
    )
    return {"staged": exported.as_dict(), "placement": _placement(model)}


def _name_by_snapshot(recipe: ApplianceRecipe, model: Any) -> None:
    """Point ``model.name_or_path`` at the pinned Hub snapshot so TRL reloads load exact pinned bytes."""
    snapshot = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
    model.config.name_or_path = snapshot
    model.name_or_path = snapshot


def name_as_recipe(recipe: ApplianceRecipe, model: Any) -> None:
    """Restore ``model`` and PEFT adapter base names back to ``recipe.model`` (without Hub cache path)."""
    name, _ = hub_source(recipe.model)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.config.name_or_path = name
    base.name_or_path = name
    for adapter in getattr(model, "peft_config", {}).values():
        adapter.base_model_name_or_path = name
