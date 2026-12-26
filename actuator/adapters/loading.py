"""Model/encoder class selection, and MXFP4/4-bit loading (zero-torch import)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.mlx._peft import is_mlx_adapter_dir, mlx_adapter_refusal
from actuator.errors import ActuatorRefusal, install_command
from actuator.io.atomic import atomic_write_json, read_json
from actuator.recipes.schema import hub_source

MXFP4 = "mxfp4"
_TRANSFORMERS = (5, 18)
"""The first that runs an installed ``fla`` in the models whose layers it speeds up."""


def loader_names(kind: str | None, *, images: bool = False) -> tuple[str, str]:
    if images:
        return "AutoModelForImageTextToText", "AutoProcessor"
    if kind in ("embed", "rerank"):
        return ("SentenceTransformer" if kind == "embed" else "CrossEncoder"), "AutoTokenizer"
    return (
        "AutoModelForSequenceClassification" if kind == "reward" else "AutoModelForCausalLM"
    ), "AutoTokenizer"


def trains(config: Any, kind: str | None) -> bool | None:
    mtype = config.get("model_type") if hasattr(config, "get") else None
    if not isinstance(mtype, str):
        return None
    named, _ = loader_names(kind)
    key = (
        "MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES"
        if named == "AutoModelForSequenceClassification"
        else "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES"
    )
    try:
        from transformers.models.auto import modeling_auto

        # Without PyTorch the module is a placeholder, and reading a list from it is what fails.
        return named in (config.get("auto_map") or {}) or mtype in getattr(modeling_auto, key)
    except ImportError:
        return None


def loaders(
    kind: str | None, config: Any, *, images: bool = False, declared: bool = False
) -> tuple[type, type]:
    import transformers

    held = transformers.__version__
    if tuple(map(int, held.split(".")[:2])) < _TRANSFORMERS:
        needs = ".".join(map(str, _TRANSFORMERS))
        raise ActuatorRefusal(
            f"transformers {held} is installed, and Actuator needs {needs} or newer (older ones run "
            f"hybrid models many times slower). Run: {install_command('trl')}. Nothing was loaded."
        )
    named, encoder = loader_names(kind, images=images)
    enc_cls = getattr(transformers, encoder)
    amap = getattr(config, "auto_map", None) or {}
    if declared and not images:
        decl = (getattr(config, "architectures", None) or [None])[0]
        m_cls = getattr(transformers, decl, None) if decl else None
        if m_cls is None and decl:
            cands = ("AutoModelForImageTextToText", "AutoModelForCausalLM")
            m_cls = next((getattr(transformers, c) for c in cands if c in amap), None)
        return m_cls or transformers.AutoModelForCausalLM, enc_cls
    if not images:
        if kind == "reward":
            from actuator.adapters.trl.methods import model_class

            return model_class("reward"), enc_cls
        return getattr(transformers, named), enc_cls
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING

    mname = getattr(config, "name_or_path", "") or f"this {config.model_type} model"
    if kind not in (None, "sft"):
        raise ActuatorRefusal(
            f"transform.kind: {kind}: image rows train by SFT only on {mname}. Nothing was loaded."
        )
    if type(config) not in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING and named not in amap:
        raise ActuatorRefusal(
            f"{mname} reads text only ({config.model_type}), but rows carry images. Nothing was loaded."
        )
    return getattr(transformers, named), enc_cls


def _stored(config: Any, key: str) -> Any:
    st = getattr(config, "quantization_config", None)
    return st.get(key) if isinstance(st, dict) else getattr(st, key, None)


def dequantized(config: Any) -> dict[str, Any]:
    if _stored(config, "quant_method") != MXFP4:
        return {}
    from transformers import Mxfp4Config

    return {"quantization_config": Mxfp4Config(dequantize=True)}


def is_packed_mxfp4(value: Any) -> bool:
    return getattr(value, "packed_format", None) == "mxfp4"


@contextlib.contextmanager
def _swapped(*changes: tuple[Any, str, Any]) -> Any:
    """Each ``(owner, name, value)`` in place for the block."""
    before = [(owner, name, getattr(owner, name)) for owner, name, _ in changes]
    try:
        for owner, name, value in changes:
            setattr(owner, name, value)
        yield
    finally:
        for owner, name, value in before:
            setattr(owner, name, value)


def packed_mxfp4() -> Any:
    """While it lasts, MXFP4 experts load as they are stored; None with another transformers."""
    import transformers.modeling_utils as modeling
    from transformers.integrations import mxfp4

    from actuator.adapters.trl.fastpath.experts import PackedMxfp4

    orig = getattr(mxfp4, "dequantize_convertops", None)
    if orig is None or tuple(inspect.signature(orig).parameters) != ("blocks", "scales"):
        return None

    def _keep_packed(blocks: Any, scales: Any) -> Any:
        if blocks.dtype == mxfp4.torch.uint8 and blocks.dim() == 4 and blocks.shape[-1] == 16:
            return PackedMxfp4(blocks, scales=scales)
        return orig(blocks, scales)

    def _noop_warmup(*_a: Any, **_kw: Any) -> None:
        return None

    return _swapped(
        (mxfp4, "dequantize_convertops", _keep_packed),
        (modeling, "caching_allocator_warmup", _noop_warmup),
    )


def nf4_config(compute: Any, *, storage: Any = None) -> Any:
    """How Actuator packs a model to 4 bits as it loads."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute,
        bnb_4bit_quant_storage=storage,
    )


def _expert(name: str, tensor: Any) -> bool:
    return "expert" in name.lower() and getattr(tensor, "ndim", 0) >= 3


def packs_on_card(*, experts: bool) -> Any:
    """While it lasts, the card packs what loads in 4 bits, also what then waits in the computer's
    memory: the CPU rounds the scales differently. Stacked ``experts`` are packed with it."""
    import torch
    import transformers.core_model_loading as core_loading
    import transformers.modeling_utils as modeling
    from bitsandbytes.nn import Params4bit
    from bitsandbytes.nn.parametrize import replace_parameter_4bit

    pack = Params4bit._quantize
    set_param = core_loading.set_param_for_module
    warmup = modeling.caching_allocator_warmup
    for fn, leading in (
        (pack, ["self", "device"]),
        (set_param, ["model", "target_name", "param_value"]),
        (warmup, ["model", "expanded_device_map", "hf_quantizer"]),
    ):
        if list(inspect.signature(fn).parameters)[: len(leading)] != leading:
            raise ActuatorRefusal(f"{fn.__module__}.{fn.__name__} does not take {leading}.")

    def on_card(weight: Any, home: Any) -> Any:
        pack(weight, torch.cuda.current_device())
        weight.data = weight.data.to(home)
        weight.quant_state.to(home)
        return weight

    def packing(model: Any, target: str, value: Any, *args: Any, **kw: Any) -> None:
        set_param(model, target, value, *args, **kw)
        if experts and _expert(target, value):
            path, _, name = target.rpartition(".")
            module = model.get_submodule(path)
            held = getattr(module, name)
            home = held.device
            held.data = held.data.to(torch.cuda.current_device())
            replace_parameter_4bit(module, name, compress_statistics=True, quant_type="nf4")
            packed = module.parametrizations[name].original
            packed.data = packed.data.to(home)
            module._is_hf_initialized = True
            value.data = torch.empty(0, device="cpu")
            torch.cuda.empty_cache()

    def sized(model: Any, *args: Any, **kw: Any) -> None:
        if not experts or not any(_expert(name, value) for name, value in model.named_parameters()):
            warmup(model, *args, **kw)

    return _swapped(
        (Params4bit, "_quantize", on_card),
        (core_loading, "set_param_for_module", packing),
        (modeling, "caching_allocator_warmup", sized),
    )


def experts_held(model: Any) -> tuple[int, int]:
    """Return ``(4-bit held expert parameters, total expert parameters)`` on ``model``."""
    packed: tuple[type, ...] = ()
    with contextlib.suppress(ImportError):
        from bitsandbytes.nn.parametrize import Bnb4bitParametrization

        packed = (Bnb4bitParametrization,)
    held = total = 0
    for path, module in model.named_modules():
        for name, steps in (getattr(module, "parametrizations", None) or {}).items():
            if "expert" in f"{path}.{name}".lower() and any(isinstance(s, packed) for s in steps):
                held += 1
                total += 1
        for name, value in module.named_parameters(recurse=False):
            if _expert(f"{path}.{name}", value):
                total += 1
                held += is_packed_mxfp4(value)
    return held, total


def stored_in_4bit(config: Any) -> bool:
    return bool(_stored(config, "load_in_4bit"))


def unquantized(model: Any) -> Any:
    if hasattr(model, "_weight_conversions"):
        del model._weight_conversions
    return model


def holds_processor(folder: str | Path) -> bool:
    try:
        from transformers.utils import PROCESSOR_NAME
    except ImportError:
        PROCESSOR_NAME = "processor_config.json"
    return (Path(folder) / PROCESSOR_NAME).is_file()


def write_adapter_config(
    folder: Path, base_model: str, *, rank: int, targets: Iterable[str], **settings: Any
) -> dict[str, Any]:
    """Write the ``adapter_config.json`` PEFT loads a LoRA adapter by; ``settings`` go over it."""
    source, revision = hub_source(base_model)
    config = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": source,
        "revision": revision,
        "inference_mode": True,
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted(targets),
        "modules_to_save": None,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        **settings,
    }
    atomic_write_json(folder / "adapter_config.json", config)
    return config


@dataclass(frozen=True)
class LoadSpec:
    """What to load. ``source`` may be a PEFT adapter folder: its base model loads and the adapter
    is attached. ``dtype`` and ``device`` left at their defaults keep the checkpoint's own dtype
    and transformers' placement; ``device="auto"`` is the current accelerator, else the CPU.
    ``dequantize`` unpacks weights stored as MXFP4 or in 4 bits; ``declared`` loads the class the
    checkpoint names. ``options`` are ``from_pretrained`` arguments."""

    source: str
    revision: str | None = None
    kind: str | None = None
    images: bool = False
    declared: bool = False
    dtype: str = "auto"
    device: str | None = None
    dequantize: bool = False
    adapter: str | None = None
    adapter_revision: str | None = None
    tokenizer: str | None = None
    tokenizer_revision: str | None = None
    trust_remote_code: bool = False
    local_files_only: bool = False
    pad_to_eos: bool = True
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Loaded:
    model: Any
    tokenizer: Any
    eos_ids: tuple[int, ...]


def _spec_sources(spec: LoadSpec) -> tuple[str, str | None, str | None, str | None]:
    from actuator.adapters.inference.transformers import adapter_base

    if spec.adapter is not None:
        return spec.source, spec.revision, spec.adapter, spec.adapter_revision
    base = adapter_base(spec.source, revision=spec.revision, local_files_only=spec.local_files_only)
    if base is not None:
        return base[0], base[1], spec.source, spec.revision
    if spec.revision is not None:
        return spec.source, spec.revision, None, None
    src, rev = hub_source(spec.source)
    return src, rev, None, None


def load_config(spec: LoadSpec) -> Any:
    from transformers import AutoConfig

    src, rev, _, _ = _spec_sources(spec)
    return AutoConfig.from_pretrained(
        src,
        revision=rev,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=spec.local_files_only,
    )


def load_tokenizer(spec: LoadSpec) -> Any:
    import transformers

    src, rev, adp, arev = _spec_sources(spec)
    if spec.tokenizer is not None:
        src = spec.tokenizer
        rev = spec.tokenizer_revision
    elif adp is not None and (Path(adp) / "tokenizer_config.json").is_file():
        src = adp
        rev = arev
    enc_cls = getattr(transformers, loader_names(spec.kind, images=spec.images)[1])
    tok = enc_cls.from_pretrained(
        src,
        revision=rev,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=spec.local_files_only,
    )
    inner = getattr(tok, "tokenizer", tok)
    if spec.pad_to_eos and inner.pad_token is None and inner.eos_token is not None:
        inner.pad_token = inner.eos_token
    return tok


def eos_ids(model: Any, tokenizer: Any) -> tuple[int, ...]:
    """The token ids that end a reply: the generation config's and the tokenizer's."""
    config = getattr(model, "generation_config", None)
    text = getattr(tokenizer, "tokenizer", tokenizer)
    held = [getattr(at, "eos_token_id", None) for at in (config, text)]
    ids = [each if isinstance(each, (list, tuple)) else [each] for each in held]
    return tuple(dict.fromkeys(int(i) for each in ids for i in each if i is not None))


class DoesNotFit(ActuatorRefusal):
    """Neither the cards nor the computer's memory can hold the model."""


def _device(spec: LoadSpec) -> Any | None:
    """Where the whole model goes; None leaves it to ``from_pretrained``."""
    import torch

    if spec.device is None or "device_map" in spec.options:
        return None
    if spec.device == "auto":
        device = torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")
    else:
        device = torch.device(spec.device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


_HOOKED = ("_hf_hook", "_old_forward", "forward")  # what accelerate's add_hook_to_module sets


@contextlib.contextmanager
def _in_place(model: Any) -> Iterator[None]:
    """While an adapter goes onto ``model``, a weight waiting in memory or in its file is a stand-in
    on the card that runs it, and the map of places names that card for it. So each piece of the
    adapter goes on that card, and nothing places the model again: PEFT would, writing the model's
    files a second time under a path it makes relative to the working directory, which can be the
    model's own files."""
    import torch

    waiting = [
        m for m in model.modules() if getattr(getattr(m, "_hf_hook", None), "offload", False)
    ]
    places = getattr(model, "hf_device_map", None)
    if not waiting:
        yield
        return
    card = waiting[0]._hf_hook.execution_device
    for module in waiting:
        for name, held in [*module.named_parameters(recurse=False)]:
            spot = torch.empty((), dtype=held.dtype, device=module._hf_hook.execution_device)
            setattr(module, name, torch.nn.Parameter(spot.expand(held.shape), requires_grad=False))
    if places:
        model.hf_device_map = {k: card if at in ("cpu", "disk") else at for k, at in places.items()}
    # PEFT copies a module it trains whole (modules_to_save) with its hook, which would read the
    # original weights back into the copy; without them the trained copy stays on the card
    hooks = {m: {k: m.__dict__.pop(k) for k in _HOOKED if k in m.__dict__} for m in waiting}
    try:
        yield
    finally:
        for module, held in hooks.items():
            module.__dict__.update(held)
        if places:
            model.hf_device_map = places


def attach_adapter(
    model: Any,
    adapter: str,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    strict_adapter_check: str = "warn",
) -> Any:
    """``model`` with the PEFT adapter in ``adapter`` exactly as saved, wherever its weights are.
    PEFT's own loader makes the adapter's layers float32 before it copies the file into them
    (transformers' ``load_adapter`` copies into 16-bit layers, rounding them). Switch it off with
    :func:`without_adapter`."""
    if is_mlx_adapter_dir(Path(adapter)):
        raise mlx_adapter_refusal(adapter)
    from peft import PeftModel

    with _in_place(model):
        peft = PeftModel.from_pretrained(
            model,
            adapter,
            revision=revision,
            local_files_only=local_files_only,
            strict_adapter_check=strict_adapter_check,
        )
    if peft.active_peft_config.is_prompt_learning:
        raise ValueError(f"{adapter} is a prompt-learning adapter; only adapters on layers load.")
    model._hf_peft_config_loaded = True
    return model


@contextlib.contextmanager
def without_adapter(model: Any) -> Iterator[None]:
    """``model`` without the adapter attached to it, then with it again. (transformers 5.26's
    ``enable_adapters`` leaves layers trained whole, ``modules_to_save``, off once
    ``disable_adapters`` has turned them off.)"""
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import AuxiliaryTrainingWrapper

    adapted = [
        m for m in model.modules() if isinstance(m, (BaseTunerLayer, AuxiliaryTrainingWrapper))
    ]
    for module in adapted:
        module.enable_adapters(False)
    try:
        yield
    finally:
        for module in adapted:
            module.enable_adapters(True)


def _spread(read: Any, dress: Any, *, in_4bit: bool, disk: bool) -> Any | None:
    """The model over the cards and the computer's memory, then with ``disk`` read from its files;
    None where it does not fit there. ``dress`` changes it before it is placed."""
    from transformers.integrations.accelerate import (
        accelerate_dispatch,
        get_balanced_memory,
        get_max_memory,
        infer_auto_device_map,
    )

    free = get_max_memory().items()
    room = {at: int(size * 0.9) if isinstance(at, int) else size for at, size in free}
    if not in_4bit:  # those unpack to more than the placement counted
        try:
            model = read(device_map="auto", max_memory=room)
        except ValueError:
            return None
        places = set(getattr(model, "hf_device_map", {}).values())  # absent on one device
        if "disk" in places and not disk:
            return None
        if dress is None:
            return model
        if "disk" in places or "cpu" not in places:  # what ``dress`` adds gets no hooks once placed
            return dress(model)
        del model
        gc.collect()
    model = read(device_map="cpu")
    model = model if dress is None else dress(model)
    whole = model._no_split_modules
    room = get_balanced_memory(model, max_memory=room, no_split_module_classes=whole)
    places = infer_auto_device_map(model, max_memory=room, no_split_module_classes=whole)
    if "disk" in places.values():
        return None
    accelerate_dispatch(model, None, places, None, None, False)
    return model


def load(
    spec: LoadSpec, *, tokenizer: Any = None, spread: bool | str = False, dress: Any = None
) -> Loaded:
    """The model ready to answer, its tokenizer, and the ids that end a reply.

    With ``spread`` a model one card cannot hold goes over the cards and the computer's memory
    (``"always"``: without trying one card first) and is refused where that is too small as well,
    unless ``"disk"`` lets the rest stay in the model's files, which is slow.
    ``dress(model, tokenizer)`` returns the bare model changed, before an adapter is attached and,
    for one that is spread, before it is placed.
    """
    import torch

    src, rev, adp, arev = _spec_sources(spec)
    if adp is not None and is_mlx_adapter_dir(Path(adp)):
        raise mlx_adapter_refusal(adp)
    tok = load_tokenizer(spec) if tokenizer is None else tokenizer
    cfg = load_config(spec)
    device = _device(spec)
    on_card = device is not None and device.type == "cuda"
    dtype = "float32" if device and device.type == "mps" and spec.dtype == "auto" else spec.dtype
    kw: dict[str, Any] = {
        "dtype": dtype if dtype == "auto" else getattr(torch, dtype),
        "trust_remote_code": spec.trust_remote_code,
        "local_files_only": spec.local_files_only,
        **(dequantized(cfg) if spec.dequantize else {}),
        "use_kernels": "kernel_config" in spec.options,  # transformers takes the Hub's unasked
        **spec.options,
    }
    cls = loaders(spec.kind, cfg, images=spec.images, declared=spec.declared)[0]

    def read(**placed: Any) -> Any:
        try:
            model = cls.from_pretrained(src, revision=rev, **{**kw, **placed})
        except Exception as why:
            folder = Path(src)
            names = ("model.safetensors", "pytorch_model.bin")
            if (
                isinstance(why, OSError)
                and folder.is_dir()
                and not any((folder / n).is_file() for n in names)
            ):
                maps = [
                    (read_json(folder / f"{n}.index.json") or {}).get("weight_map") for n in names
                ]
                shards = sorted({str(s) for held in maps if held for s in held.values()})
                lacks = [s for s in shards if not (folder / s).is_file()]
                if not shards or lacks:
                    more = f" and {len(lacks) - 3} more" if len(lacks) > 3 else ""
                    said = ", ".join(lacks[:3]) + more if lacks else " or ".join(names)
                    raise ActuatorRefusal(
                        f"{folder} cannot be loaded: its weights are missing ({said}). Give a "
                        "folder with weights, an adapter folder or a Hub id."
                    ) from why
            if not kw["use_kernels"]:
                raise
            # Offline, or a cache on a disk that runs no programs; anything else fails again.
            model = cls.from_pretrained(
                src, revision=rev, **{**kw, **placed, "use_kernels": False, "kernel_config": None}
            )
            if int(os.environ.get("RANK", "0")) == 0:
                from actuator.cli._render import labelled

                msg = f"Hugging Face Hub kernel could not load; running without Hub kernels: {type(why).__name__}: {why}"
                print("\n".join(labelled("Note", [msg])), flush=True)
        q = getattr(model, "hf_quantizer", None)
        if (
            spec.dequantize
            and getattr(model, "is_loaded_in_4bit", False)
            and getattr(q, "pre_quantized", False)
        ):
            return unquantized(model.dequantize())
        return model

    def dressed(model: Any) -> Any:
        return model if dress is None else dress(model, tok)

    def adapted(model: Any) -> Any:
        if adp is None:
            return model
        return attach_adapter(model, adp, revision=arev, local_files_only=spec.local_files_only)

    in_4bit = spec.dequantize and stored_in_4bit(cfg)
    model = None
    if spread != "always" or not on_card:
        try:
            model = adapted(dressed(read(**({"device_map": device} if on_card else {}))))
            model = model if device is None else model.to(device)
        except torch.OutOfMemoryError:
            if not (spread and on_card):
                raise
    if model is None:
        gc.collect()
        torch.cuda.empty_cache()
        model = _spread(read, dress and dressed, in_4bit=in_4bit, disk=spread == "disk")
        model = None if model is None else adapted(model)
        if model is None or all(p.device.type != "cuda" for p in model.parameters()):
            raise DoesNotFit(
                f"{spec.source} does not fit GPU + host memory and cannot be measured."
            )
    return Loaded(model.eval(), tok, eos_ids(model, tok))
