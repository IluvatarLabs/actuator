"""Model files and what is done with a trained adapter: Hub snapshots, digests, merging, naming."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect
from actuator.recipes.pipeline import FlowError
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
_SPECIAL = ("bos_token_id", "eos_token_id", "pad_token_id")
_GGUF_EXTRAS = (
    "tokenizer*.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "chat_template*.jinja",
)
_MIB = 1024**2
_ELSEWHERE = {
    "_apply_reward_combinator": "_methods_rewards",
    "group_size_problem": "_methods_rewards",
    "model_reward": "_methods_rewards",
    "trl_reward": "_methods_rewards",
    "vllm_unavailable": "_methods_trainers",
}


def __getattr__(name: str) -> Any:
    if name not in _ELSEWHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"actuator.adapters.trl.{_ELSEWHERE[name]}"), name)


# --- Hub snapshots ---


def _byte_bars(on_bytes: Callable[[int, int], None]) -> Any:
    """A progress bar class that tells ``on_bytes`` how much of a download is done."""
    from huggingface_hub.utils import tqdm

    prefix = "huggingface_hub.snapshot_download"
    bars: dict[str, list[Any]] = {prefix: [], f"{prefix}.transfer": []}

    class Bars(tqdm):
        def __init__(self, *args: Any, **kw: Any) -> None:
            self.counted = kw.get("name") in bars
            super().__init__(*args, **kw)
            if self.counted:
                bars[kw["name"]].append(self)

        def update(self, n: float | None = 1) -> bool | None:
            shown = super().update(n)
            if self.disable:
                self.n += n or 0
            if self.counted:
                total = sum(int(bar.total or 0) for bar in bars[prefix])
                done = max(sum(int(bar.n) for bar in kind) for kind in bars.values())
                on_bytes(min(done, total), total)
            return shown

    return Bars


def pinned_snapshot(
    model: str,
    weights: Sequence[str],
    *,
    on_bytes: Callable[[int, int], None] | None = None,
    gguf_file: str | None = None,
    offline: bool = False,
) -> Path:
    """The local folder of ``model`` at its pinned revision, with the files loading it needs. Missing
    ones are fetched, unless ``offline``."""
    from huggingface_hub import is_offline_mode, snapshot_download
    from huggingface_hub.utils import httpx

    source, revision = hub_source(model)
    local = Path(source).expanduser()
    if local.exists():
        return local
    if gguf_file:
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        weights = expand_gguf_shard_patterns(gguf_file)
    bars = None if on_bytes is None else _byte_bars(on_bytes)
    offline = offline or is_offline_mode()

    def fetch(patterns: Sequence[str]) -> Path:
        told = {"revision": revision, "allow_patterns": list(patterns), "tqdm_class": bars}
        with contextlib.suppress(httpx.ConnectError, httpx.TimeoutException):
            if not offline:
                return Path(snapshot_download(source, **told))
        return Path(snapshot_download(source, local_files_only=True, **told))

    if any(pattern.lower().endswith(".gguf") for pattern in weights):
        tries = [(tuple(weights), _GGUF_EXTRAS)]
    else:
        tries = [((pattern,), LOADER_FILES) for pattern in weights]
    for wanted, beside in tries:
        folder = fetch([*beside, *wanted])
        if any(any(folder.glob(pattern)) for pattern in wanted):
            return folder
    if not tries:
        return fetch(LOADER_FILES)
    missing = f"The downloaded copy of {model} holds no weights ({' or '.join(weights)})."
    raise FlowError(f"{missing if offline else _no_weights(model, weights)} Nothing was run.")


def _no_weights(model: str, weights: Sequence[str]) -> str:
    """What the repo holds instead of ``weights``."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    source, revision = hub_source(model)
    listed = [file.rfilename for file in HfApi().model_info(source, revision=revision).siblings]

    def holds(*patterns: str) -> bool:
        return any(filter_repo_objects(items=listed, allow_patterns=list(patterns)))

    files = " or ".join(weights)
    if holds(*weights):
        return f"Download of {model} incomplete ({files} missing locally)."
    if holds("pytorch_model*.bin"):
        return f"{model} uses .bin weights; use training.engine: trl."
    if weights[0].lower().endswith(".gguf"):
        return f"{model} holds no GGUF files matching {files}."
    if holds("*.gguf", "*/*.gguf"):
        return f"{model} is a GGUF repo; pass --gguf-file or use 16-bit base."
    return f"{model} holds no transformers weights ({files})."


def abort_fetch() -> None:
    """Abort active Xet file transfers started by :func:`pinned_snapshot`."""
    from huggingface_hub.utils._xet import abort_xet_session

    try:
        abort_xet_session()
    except Exception as exc:  # a download that cannot be aborted must not hide why it was
        logger.warning("Could not abort Hub download: %s", exc)


def snapshot_bytes(model: str, weights: Sequence[str]) -> int | None:
    """Estimate bytes :func:`pinned_snapshot` will fetch via ``dry_run``, or ``None``."""
    from huggingface_hub import is_offline_mode, snapshot_download
    from huggingface_hub.utils import filter_repo_objects, tqdm

    source, revision = hub_source(model)
    if Path(source).expanduser().exists() or is_offline_mode():
        return 0

    class Silent(tqdm):
        def __init__(self, *args: Any, **kw: Any) -> None:
            super().__init__(*args, **{**kw, "disable": True})

    for pattern in weights:
        try:
            files = snapshot_download(
                source,
                revision=revision,
                allow_patterns=[*LOADER_FILES, pattern],
                dry_run=True,
                tqdm_class=Silent,
            )
        except Exception as exc:  # only an estimate: the download itself says what is wrong
            logger.debug("dry_run size check skipped for %s (%s): %s", source, pattern, exc)
            return None
        names = [file.filename for file in files]
        if any(filter_repo_objects(items=names, allow_patterns=[pattern])):
            sizes = [file.file_size for file in files if file.will_download]
            return None if None in sizes else sum(sizes)
    return None


def source_binding(spec: str, weights: Sequence[str]) -> dict[str, str]:
    """Bind a model/tokenizer/template/teacher spec to its local digest or Hub commit."""
    from actuator.actuators.export import inspect_artifact
    from actuator.audit.evidence import digest_file

    source, revision = hub_source(spec)
    local = Path(source).expanduser()
    if local.exists():
        path = local.resolve()
        if not path.is_file():
            identity = inspect_artifact(path).digest
        elif path.suffix.lower() != ".gguf" or path.stat().st_size <= 64 * _MIB:
            identity = digest_file(path)
        else:
            size = path.stat().st_size
            read = hashlib.sha256(f"gguf:{size}:".encode("ascii"))
            with path.open("rb") as file:
                read.update(file.read(4 * _MIB))
                file.seek(size - 4 * _MIB)
                read.update(file.read(4 * _MIB))
            identity = f"sha256:{read.hexdigest()}"
        return {
            "declared": spec,
            "effective": spec,
            "identity": identity,
            "kind": "local",
            "path": str(path),
        }
    commit = pinned_snapshot(spec, weights).name
    exact = revision == commit and len(commit) == 40
    return {
        "declared": spec,
        "effective": spec if exact else f"{source}@{commit}",
        "identity": f"hub:{source}@{commit}",
        "kind": "hub",
        "revision": commit,
    }


# --- The trained model ---


@functools.cache
def model_class(kind: str) -> type:
    """Return the transformers model class for ``transform.kind``."""
    if kind != "reward":
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM
    from transformers import AutoModelForSequenceClassification

    class RewardModel(AutoModelForSequenceClassification):
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            return super().from_pretrained(*a, **{"num_labels": 1, **kw})

    return RewardModel


def trained_config(model: Any) -> dict[str, Any]:
    """Serialize special-token ids and generation config from the trained PEFT model."""
    base = model.get_base_model()
    told = None
    if base.can_generate():
        told = json.loads(base.generation_config.to_json_string(keys_to_pop=["compile_config"]))
    ids = {name: getattr(base.config, name, None) for name in _SPECIAL}
    return {**ids, "generation_config": told}


def drop_page_cache(model: str, model_args: Mapping[str, Any], adapter: Path | None = None) -> None:
    """Let the system drop a model's weight files from memory, where they take much of it."""
    from huggingface_hub import try_to_load_from_cache

    from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes

    if not hasattr(os, "posix_fadvise"):
        return
    source, revision = hub_source(model)
    folder: Path | None = Path(source).expanduser()
    if not folder.is_dir():
        cache = model_args.get("cache_dir")
        found = try_to_load_from_cache(source, "config.json", cache_dir=cache, revision=revision)
        folder = Path(found).parent if isinstance(found, str) else None
    files = [] if folder is None else [f for kind in HF_WEIGHTS for f in folder.glob(kind)]
    if files and 4 * sum(file.stat().st_size for file in files) <= _available_host_ram_bytes():
        return
    for path in files if adapter is None else [adapter, *files]:
        try:
            with path.open("rb") as file:
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            logger.warning("%s stays in the page cache: %s", path, exc)


def merge_lora(model: Any) -> Any:
    """Merge a 16-bit single-process LoRA adapter into its base weights."""
    from accelerate.utils.memory import clear_device_cache

    clear_device_cache()
    try:
        return model.merge_and_unload(safe_merge=True)
    except ValueError as exc:
        if not str(exc).startswith("NaNs detected in the merged"):
            raise
        raise FlowError(
            "Training diverged (NaN/inf in merged weights); lower learning_rate."
        ) from None


def _full_base(spec: Mapping[str, Any], trusts: Mapping[str, Any]) -> tuple[Any, type]:
    """The base in 16 bits, on the cards and the computer's memory, and its tokenizer's class."""
    import torch
    from accelerate.hooks import remove_hook_from_submodules

    from actuator.adapters.loading import (
        DoesNotFit,
        dequantized,
        holds_processor,
        load,
        unquantized,
    )
    from actuator.adapters.trl._appliance_data import resolve_vlm_loaders
    from actuator.adapters.trl._appliance_load import read_config
    from actuator.adapters.trl.measure import _cloned, _load_spec

    asked = spec["merge"]
    config = read_config(spec["model"], **trusts)
    kinds = {"images": holds_processor(Path(asked["adapter"])), "declared": asked["vllm"]}
    reader = resolve_vlm_loaders(asked["kind"], config, **kinds)[1]
    name, pinned = hub_source(spec["tokenizer"] or spec["model"])
    encoder = reader.from_pretrained(name, revision=pinned, **trusts)
    template = spec["chat_template"]
    dress = None if template is None else functools.partial(_cloned, template=template)
    kind = None if kinds["images"] else asked["kind"]
    card = "cuda" if torch.cuda.is_available() else None
    asks = _load_spec(spec, spec["model"], card, kind=kind, **kinds)
    try:
        base = load(asks, tokenizer=encoder, spread="always", dress=dress).model
    except DoesNotFit:
        raise FlowError(
            f"{spec['model']} in 16 bits does not fit GPU+RAM; adapter kept in adapter/."
        ) from None
    remove_hook_from_submodules(base)
    vars(base).pop("hf_device_map", None)
    return (unquantized(base) if dequantized(config) else base), reader


def merge_onto_base(spec: Mapping[str, Any]) -> Any:
    """Load the unquantized 16-bit base, apply the saved adapter, merge, and return ``(model, tok)``."""
    from peft import (
        MODEL_TYPE_TO_PEFT_MODEL_MAPPING,
        PeftConfig,
        PeftModel,
        set_peft_model_state_dict,
    )
    from peft.utils import SAFETENSORS_WEIGHTS_NAME, TrainableTokensWrapper, load_peft_weights
    from transformers import GenerationConfig
    from transformers.trainer_utils import align_special_tokens

    saved = Path(spec["merge"]["adapter"])
    trained = spec["merge"]["trained"]
    trusts = {k: v for k, v in spec["model_args"].items() if k == "trust_remote_code"}
    base, reader = _full_base(spec, trusts)
    if trained is not None:
        for name in _SPECIAL:
            setattr(base.config, name, trained[name])
        if base.can_generate():
            base.generation_config = GenerationConfig.from_dict(trained["generation_config"])
    config = PeftConfig.from_pretrained(str(saved))
    classifies = config.task_type == "SEQ_CLS"
    adapted = (MODEL_TYPE_TO_PEFT_MODEL_MAPPING["SEQ_CLS"] if classifies else PeftModel)(
        base, config
    )
    read = set_peft_model_state_dict(adapted, load_peft_weights(str(saved), device="cpu"))
    tied = tuple(  # these follow the layer they are tied to
        f"{name}.token_adapter."
        for name, module in adapted.named_modules()
        if isinstance(module, TrainableTokensWrapper)
        and module.token_adapter.tied_adapter is not None
    )
    parts = ("lora_", "trainable_tokens_delta", "modules_to_save")
    missing = [key for key in read.missing_keys if any(part in key for part in parts)]
    dropped = [key for key in missing if not key.startswith(tied)] + list(read.unexpected_keys)
    if dropped:
        raise ActuatorDefect(f"LoRA merge dropped {len(dropped)} key(s): {dropped[:3]}")
    merged = merge_lora(adapted)
    drop_page_cache(spec["model"], spec["model_args"], saved / SAFETENSORS_WEIGHTS_NAME)
    tokenizer = reader.from_pretrained(str(saved), **trusts)
    if trained is None:
        align_special_tokens(merged, tokenizer)
    return merged, tokenizer


def merged_export(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the saved LoRA adapter onto its 16-bit base and export."""
    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl.measure import _placement
    from actuator.recipes.pipeline import save_model_and_tokenizer

    pair = merge_onto_base(spec)
    folder = Path(spec["merge"]["export"])
    staged = export_backend_native(pair, folder, exporter=save_model_and_tokenizer, hashed=False)
    return {"staged": staged.as_dict(), "placement": _placement(pair[0])}


def name_as_recipe(recipe: ApplianceRecipe, model: Any) -> None:
    """Restore ``model`` and PEFT adapter base names back to ``recipe.model``."""
    from actuator.adapters.trl.fastpath._patch import base_of

    name = hub_source(recipe.model)[0]
    base = base_of(model)
    base.config.name_or_path = base.name_or_path = name
    for ad in getattr(model, "peft_config", {}).values():
        ad.base_model_name_or_path = name
