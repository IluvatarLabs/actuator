"""How a model is loaded: the one choice of the class that loads its weights and the class that
loads what encodes its inputs, a tokenizer for text and a processor for images.

A model trained on rows with images is an image-text model, loaded by transformers'
``AutoModelForImageTextToText`` with its ``AutoProcessor``, the pair TRL's vision path trains (it
takes a run for a vision one when it is handed a processor, TRL 1.14.2
``trainer/sft_trainer.py:1009-1016``); a model vLLM's copy is synced from while it trains loads
as the class its checkpoint declares, as TRL loads a model given by name (:func:`loaders`); every
other load is a causal language model, or a reward model's one-score head, with its tokenizer.

This module lives outside ``actuator/adapters/trl/`` because importing that package loads torch and
TRL and runs TRL's seam check (``adapters/trl/__init__.py``), while chat and the exports, which load
models too, import neither. It imports transformers inside its functions, as those loads do.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = [
    "MXFP4",
    "bind_hybrid_kernels",
    "dequantized",
    "full_precision",
    "holds_processor",
    "loader_names",
    "loaders",
    "stored_in_4bit",
    "trains",
    "unquantized",
]

_HYBRID_KERNEL_SPECS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "torch_chunk_gated_delta_rule",
        "fla.ops.gated_delta_rule",
        ("chunk_gated_delta_rule",),
        "fla",
    ),
    (
        "torch_recurrent_gated_delta_rule",
        "fla.ops.gated_delta_rule",
        ("recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule"),
        "fla",
    ),
    ("causal_conv1d_fn", "causal_conv1d", ("causal_conv1d_fn",), "causal_conv1d"),
    ("causal_conv1d_update", "causal_conv1d", ("causal_conv1d_update",), "causal_conv1d"),
)

MXFP4 = "mxfp4"
"""The ``quant_method`` of a checkpoint stored in MXFP4 (transformers' ``QuantizationMethod.MXFP4``),
one of the two quantized forms Actuator trains from, unpacked to full precision as it loads
(:func:`dequantized`); the other is bitsandbytes 4-bit (:func:`stored_in_4bit`)."""


def loader_names(kind: str | None, *, images: bool = False) -> tuple[str, str]:
    """The names of the two transformers classes :func:`loaders` loads with, which it resolves
    from here, so the choice is made once; read without importing transformers by what says how
    to load a model (the account ``actuator train`` closes with). With ``images``,
    ``AutoModelForImageTextToText`` and ``AutoProcessor``; for the kind ``reward``,
    ``AutoModelForSequenceClassification`` (the class ``methods.model_class`` loads a reward
    model's one-score head with; a saved one's configuration records its one output, so the
    class loads it by name) and ``AutoTokenizer``; else ``AutoModelForCausalLM`` and
    ``AutoTokenizer``."""
    if images:
        return "AutoModelForImageTextToText", "AutoProcessor"
    if kind == "embed":
        return "SentenceTransformer", "AutoTokenizer"
    if kind == "rerank":
        return "CrossEncoder", "AutoTokenizer"
    model = "AutoModelForSequenceClassification" if kind == "reward" else "AutoModelForCausalLM"
    return model, "AutoTokenizer"


def trains(config: Any, kind: str | None) -> bool | None:
    """Whether a model whose ``config.json`` is ``config`` (a dict) loads for a run of ``kind``
    on text rows, by the test the class :func:`loader_names` names makes itself (transformers
    5.15.1 ``models/auto/auto_factory.py:355-356``): its model type in that class's mapping
    (``models/auto/modeling_auto.py``), or remote code whose ``auto_map`` names the class. The
    run's own check asks the same of the loaded configuration before anything is spent
    (``trl/appliance._refuse_quantized_base``); this reads only the file, so the default model
    can be chosen by it (``recipes/hardware.default_model``). ``None`` where it cannot be told:
    transformers not installed, or a configuration that names no model type."""
    model_type = config.get("model_type") if hasattr(config, "get") else None
    if not isinstance(model_type, str):
        return None
    try:
        from transformers.models.auto import modeling_auto

        named, _ = loader_names(kind)
        if named in (config.get("auto_map") or {}):
            return True
        mapping = (
            modeling_auto.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES
            if named == "AutoModelForSequenceClassification"
            else modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        )
        return model_type in mapping
    except ImportError:
        return None


def loaders(
    kind: str | None, config: Any, *, images: bool = False, declared: bool = False
) -> tuple[type, type]:
    """``(the transformers class that loads the model, the class that loads what encodes its
    inputs)`` for the model whose configuration is ``config``. ``kind`` is the run's
    ``transform.kind``, or ``None`` for a load that belongs to no run (chat, an export, a
    quantizer), which loads as a causal language model. ``images``: this load will be given
    images (a run whose rows carry them; a model folder that holds its processor,
    :func:`holds_processor`), so the image-text class and the processor are wanted; without it,
    a tokenizer. ``declared``: the model is the one vLLM's copy is synced from while it trains
    (GRPO's policy, on-policy distillation's student), so it loads as the class its checkpoint
    declares (below). Every load of a model in Actuator asks here, but the conformance check's
    load of its own fixed model.

    With ``declared`` (and no ``images``): the class TRL loads a model it is given by name with,
    TRL 1.14.2 ``create_model_from_path`` (``trainer/utils.py:1306-1320``): the configuration's
    ``architectures[0]`` from transformers; for remote code, whose class is not there, the
    first of ``AutoModelForImageTextToText`` and ``AutoModelForCausalLM`` its ``auto_map``
    names; else ``AutoModelForCausalLM``, as also for a configuration that declares no class
    (where TRL's own read would fail). vLLM builds that same class from the checkpoint, and TRL's
    weight sync sends each parameter under its name in the trained model
    (``generation/vllm_generation.py:435-470``), so only this class's names are ones vLLM loads:
    a Qwen3.5 checkpoint declares ``Qwen3_5ForConditionalGeneration``, which vLLM builds, while
    ``AutoModelForCausalLM`` loads ``Qwen3_5ForCausalLM``, whose ``model.layers.*`` vLLM's copy
    does not have. Its inputs are still encoded by ``AutoTokenizer``.

    Without ``images`` or ``declared``: for the kind ``reward``, ``methods.model_class("reward")``
    (the sequence classifier with one output, as TRL loads a reward model), imported only there
    since a run of that kind has TRL; for every other kind and for ``None``,
    ``AutoModelForCausalLM``; and ``AutoTokenizer``. ``config`` is not read, so such a load may
    pass ``None`` for it.

    With ``images``: ``AutoModelForImageTextToText`` and ``AutoProcessor``. Refused first, each in
    a plain sentence naming the model and what would work: a ``kind`` other than ``sft`` (rows
    with images train by SFT, through TRL's vision path; ``None`` is no method and is not refused
    by this rule), and a configuration ``AutoModelForImageTextToText`` does not load, by the test
    that class makes itself: the configuration's class in its mapping, or remote code that names
    the class (transformers 5.15.1 ``models/auto/auto_factory.py:355-356``,
    ``MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING``, ``models/auto/modeling_auto.py:2057``).

    Each class but ``declared``'s model is the one :func:`loader_names` names, resolved from
    transformers. Before any of them is resolved, the kernels transformers takes from another
    package are made findable (:func:`_original_kernels`)."""
    import transformers

    _original_kernels()
    named, encoder = loader_names(kind, images=images)
    if declared and not images:
        declares = (getattr(config, "architectures", None) or [None])[0]
        model = getattr(transformers, declares, None) if declares else None
        if model is None and declares:  # remote code: the auto class its auto_map names
            auto_map = getattr(config, "auto_map", None) or {}
            remote = ("AutoModelForImageTextToText", "AutoModelForCausalLM")
            model = next((getattr(transformers, c) for c in remote if c in auto_map), None)
        return model or transformers.AutoModelForCausalLM, getattr(transformers, encoder)
    if not images:
        if kind == "reward":  # the named class, loading one output unless told otherwise
            from actuator.adapters.trl.methods import model_class

            return model_class("reward"), getattr(transformers, encoder)
        return getattr(transformers, named), getattr(transformers, encoder)
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING

    from actuator.errors import ActuatorRefusal

    model = getattr(config, "name_or_path", "") or f"this {config.model_type} model"
    if kind not in (None, "sft"):
        raise ActuatorRefusal(
            f"transform.kind: {kind}: rows with images train by SFT only (transform.kind: sft), "
            f"through TRL's vision path, and {model} was asked to train on them by {kind}. Train "
            f"them with transform.kind: sft, or train {kind} on rows without images. Nothing was "
            f"loaded."
        )
    remote = named in (getattr(config, "auto_map", None) or {})
    if type(config) not in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING and not remote:
        raise ActuatorRefusal(
            f"{model} reads text only (transformers has no image-text class for its model type, "
            f"{config.model_type}), and these rows carry images. Name a model that reads images, "
            f"one transformers loads with AutoModelForImageTextToText, or train on rows without "
            f"images. Nothing was loaded."
        )
    return getattr(transformers, named), getattr(transformers, encoder)


def _patch_kernels_telemetry() -> None:
    """Fix the ``DO_NOT_TRACK=1`` empty user-agent bug in ``kernels`` 0.16.

    When Hugging Face telemetry is disabled (``DO_NOT_TRACK=1``), ``kernels.utils._get_hf_api``
    passes ``user_agent=""`` instead of ``None`` to ``HfApi``, producing a User-Agent header
    ending with a trailing space that ``h11`` rejects with ``LocalProtocolError``. Setting an
    empty ``user_agent`` back to ``None`` keeps telemetry off while allowing Hub kernel trust
    checks to succeed.
    """
    import functools
    import sys

    try:
        import transformers.integrations.hub_kernels  # noqa: F401
    except Exception:  # noqa: BLE001 - optional Hub kernels integration
        return
    ku = sys.modules.get("kernels.utils")
    original = getattr(ku, "_get_hf_api", None)
    if original is None or getattr(original, "_actuator_patched", False):
        return

    @functools.wraps(original)
    def _get_hf_api(*args: Any, **kwargs: Any) -> Any:
        api = original(*args, **kwargs)
        if getattr(api, "user_agent", None) == "":
            api.user_agent = None
        return api

    _get_hf_api._actuator_patched = True  # type: ignore[attr-defined]
    ku._get_hf_api = _get_hf_api


_SAID_HUB_KERNELS: set[str] = set()
"""The Hub kernel failures this process has reported (:func:`_say_hub_kernels_skipped`)."""


def _hub_kernels_where_asked() -> None:
    """Every model loads with Hugging Face Hub kernels off unless its load asks for them
    (``use_kernels: true`` or a ``kernel_config``), treating omitted or ``None`` ``use_kernels``
    (without ``kernel_config``) as ``False``, as transformers loaded every model up to 5.20.

    transformers 5.15.1 to 5.20.1 read a ``from_pretrained`` without ``use_kernels`` as ``False``
    (5.15.1 ``modeling_utils.py:4125``); 5.26.0 reads it as ``True`` wherever the ``kernels``
    package is installed and ``USE_HUB_KERNELS`` does not say no (``modeling_utils.py:4224``,
    ``:4415-4423``), and ``[cuda]`` installs ``kernels`` for padding-free batching. Kernelized
    there, every RMSNorm takes Liger's Hub kernel (``integrations/hub_kernels.py:236-242``) before
    Actuator's fast path is installed, so the fast path's own norm finds every norm's forward
    already replaced and fuses none, and the run is that much slower; a kernel whose shared
    library cannot be mapped ended the run (:func:`_run_without_failed_hub_kernels`). So the
    default is put back where the load does not name it, the rule Axolotl adopted with its move to
    transformers 5.25.1 ("from_pretrained kernelizes by default; keep hub kernels opt-in",
    ``loaders/model.py``, commit ``08476b1e``, ``model_kwargs.setdefault("use_kernels", False)``)
    and Unsloth Studio keeps (``USE_HUB_KERNELS=NO``,
    ``studio/backend/utils/transformers_version.py:469-471``). The keyword rather than the
    environment variable, which would also stop the kernels transformers' modeling code loads
    itself (``lazy_load_kernel``, ``hub_kernels.py:456-463``). Kernels that come from an installed
    package (flash-linear-attention's gated delta rule for a hybrid model, ``causal_conv1d``) are
    picked by the modeling code without Hub kernels (``use_kernel_func_from_hub_with_fallback``,
    ``hub_kernels.py:566-603``), and the padding-free FlashAttention kernel is loaded by name
    (``load_and_register_attn_kernel``), neither of which this keyword gates. Every load in the
    process goes through ``PreTrainedModel.from_pretrained``, the Auto classes' too, so the
    default is set there, once."""
    import functools

    try:
        from transformers import PreTrainedModel

        original = getattr(PreTrainedModel.__dict__.get("from_pretrained"), "__func__", None)
    except ImportError:
        return
    if original is None or getattr(original, "_actuator_patched", False):
        return

    @functools.wraps(original)
    def from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("use_kernels") is None and kwargs.get("kernel_config") is None:
            kwargs["use_kernels"] = False
        return original(cls, *args, **kwargs)

    from_pretrained._actuator_patched = True  # type: ignore[attr-defined]
    PreTrainedModel.from_pretrained = classmethod(from_pretrained)  # type: ignore[assignment]


def _run_without_failed_hub_kernels() -> None:
    """A model whose prebuilt Hugging Face Hub kernel cannot load runs without Hub kernels, and
    the run says so once, rather than ending.

    A model loads with Hub kernels only where its load asks (:func:`_hub_kernels_where_asked`;
    ``model_args.use_kernels: true``), and on transformers 5.26 each later ``model.train()`` or
    ``model.eval()`` kernelizes such a model again for the new mode (``kernels_mode``,
    ``modeling_utils.py:4839-4854``, ``:5092-5099``), which downloads and imports each layer's
    kernel then. transformers asks the
    ``kernels`` library to keep a layer's own code where its kernel cannot load
    (``KernelizeFallback.ALL``, ``integrations/hub_kernels.py:541-544``), but kernels 0.19.1 (and
    its main branch at commit ``d80ea99f``) keeps it only on ``FileNotFoundError``
    (``_internals/layer/layer.py:689-700``): a kernel whose shared library cannot be mapped (a
    Hugging Face cache on a drive mounted ``noexec``) raises ``ImportError`` out of
    ``model.train()`` and the run ended as an internal error. So
    ``PreTrainedModel.set_use_kernels``, the one call every one of those kernelizations goes
    through (``from_pretrained``, the mode setter), is wrapped, as Axolotl wraps the same method
    for its own kernelize repairs
    (``monkeypatch/kernelize_fixes.py:44-65``): where turning kernels on fails, the model is put
    back on transformers' own code for every layer with transformers' own reset
    (``reset_kernels``, ``modeling_utils.py:3926-3949``, which also leaves ``use_kernels`` off, so
    no later mode switch tries again), the failure is printed once as a note, and the run goes on
    without Hub kernels. Any exception counts, as transformers counts any exception from
    loading a Hub attention kernel as that kernel failing to load
    (``integrations/hub_kernels.py:420-426``) and as this module treats flash-linear-attention's
    import below. Nothing is wrapped where transformers has no ``reset_kernels`` (5.15.1 has
    none, and loads Hub kernels only where asked, ``use_kernels`` defaulting to ``False``, as
    5.17 and 5.20 do too): there a model uses them only where a recipe asks
    (``model_args.use_kernels``), and a failure stays the error it was."""
    import functools

    try:
        from transformers import PreTrainedModel

        original = getattr(PreTrainedModel, "set_use_kernels", None)
        has_reset = hasattr(PreTrainedModel, "reset_kernels")
    except ImportError:
        return
    if original is None or getattr(original, "_actuator_patched", False) or not has_reset:
        return

    @functools.wraps(original)
    def set_use_kernels(self: Any, use_kernels: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return original(self, use_kernels, *args, **kwargs)
        except Exception as why:  # noqa: BLE001 - any failure of an optional kernel
            if not use_kernels:
                raise
            self.reset_kernels()
            _say_hub_kernels_skipped(why)
            return None

    set_use_kernels._actuator_patched = True  # type: ignore[attr-defined]
    PreTrainedModel.set_use_kernels = set_use_kernels


def _say_hub_kernels_skipped(why: BaseException) -> None:
    """The one note a run prints, in the first process of a launch, when a Hub kernel could not
    be loaded (:func:`_run_without_failed_hub_kernels`); each distinct failure once."""
    import os

    notes = " ".join(str(note) for note in getattr(why, "__notes__", ()))
    error = f"{type(why).__name__}: {why}" + (f" ({notes})" if notes else "")
    if error in _SAID_HUB_KERNELS or int(os.environ.get("RANK", "0")) != 0:
        return
    _SAID_HUB_KERNELS.add(error)
    from actuator.cli._render import labelled

    said = (
        f"A prebuilt kernel from the Hugging Face Hub could not be loaded here, so the model "
        f"runs without Hub kernels, on transformers' own code for every layer: {error}"
    )
    for line in labelled("Note", [said]):
        print(line, flush=True)


def _kernel_uses_package(fn: Any, package: str) -> bool:
    """Return True if *fn* (or a wrapper/closure it delegates to) invokes *package*."""
    stack = [fn]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        replaced = getattr(cur, "actuator_replaced", None)
        if replaced is not None:
            stack.append(replaced)
        forward = getattr(cur, "forward", None)
        if forward is not None and hasattr(forward, "__func__"):
            stack.append(forward.__func__)
        func = getattr(cur, "__func__", cur)
        mod = getattr(func, "__module__", "") or ""
        if mod.split(".")[0] == package:
            return True
        for cell in getattr(func, "__closure__", None) or ():
            try:
                inner = cell.cell_contents
            except ValueError:
                continue
            if callable(inner) and not isinstance(inner, type):
                stack.append(inner)
    return False


def _make_kernel_wrapper(original: Any, impl: Any) -> Any:
    """Wrap *impl* with transformers-compatible kwarg filtering while keeping *impl* reachable."""
    import functools
    import inspect

    sig = inspect.signature(impl)
    param_names = list(sig.parameters)
    accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    applicable_params = frozenset(param_names)
    pos4_is_seq_idx = (
        len(param_names) >= 4 and param_names[3] == "seq_idx" and "activation" in applicable_params
    )

    @functools.wraps(original)
    def _bound_kernel(*args: Any, **kwargs: Any) -> Any:
        if callable(original):
            first_tensor = next(
                (a for a in args if hasattr(a, "is_cuda")),
                next((v for v in kwargs.values() if hasattr(v, "is_cuda")), None),
            )
            if first_tensor is not None and not first_tensor.is_cuda:
                return original(*args, **kwargs)
        if (
            pos4_is_seq_idx
            and len(args) == 4
            and isinstance(args[3], str)
            and "activation" not in kwargs
        ):
            kwargs = {**kwargs, "activation": args[3]}
            args = args[:3]
        if not accepts_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in applicable_params}
        return impl(*args, **kwargs)

    _bound_kernel._actuator_kernel_bound = True  # type: ignore[attr-defined]
    return _bound_kernel


def _model_uses_cuda(model: Any) -> bool:
    """Return True unless *model* is explicitly placed exclusively on non-CUDA devices."""
    if model is None:
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.cuda.is_available())
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        return any(
            isinstance(dev, int) or str(dev).startswith("cuda") for dev in device_map.values()
        )
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        saw_real_device = False
        for param in params_fn():
            dev_type = getattr(getattr(param, "device", None), "type", None)
            if dev_type == "cuda":
                return True
            if dev_type and dev_type != "meta":
                saw_real_device = True
        if saw_real_device:
            return False
    dev = getattr(model, "device", None)
    if dev is not None:
        return str(dev).startswith("cuda")
    return True


def _candidate_hybrid_modules(model: Any = None) -> list[Any]:
    """Return already-loaded modeling modules that declare hybrid linear-attention kernels."""
    import sys

    names: set[str] = set()
    if model is not None:
        names.add(type(model).__module__)
        modules_fn = getattr(model, "modules", None)
        if callable(modules_fn):
            for sub in modules_fn():
                mod_name = type(sub).__module__
                if mod_name and not mod_name.startswith(("torch.", "peft.")):
                    names.add(mod_name)
    for mod_name in list(sys.modules):
        if mod_name.startswith("transformers.models."):
            names.add(mod_name)

    kernel_attrs = tuple(spec[0] for spec in _HYBRID_KERNEL_SPECS)
    found: list[Any] = []
    for mod_name in sorted(names):
        mod = sys.modules.get(mod_name)
        if mod is not None and any(hasattr(mod, attr) for attr in kernel_attrs):
            found.append(mod)
    return found


def _bind_hybrid_modules(
    model: Any = None,
    *,
    fla_ready: bool,
    conv_ready: bool,
) -> dict[str, str]:
    """Upgrade any already-loaded hybrid modeling module still pointing at pure-PyTorch fallbacks.

    Patches both module-level kernel globals (``torch_chunk_gated_delta_rule``,
    ``torch_recurrent_gated_delta_rule``, ``causal_conv1d_*``) and per-module
    ``transformers 5.26+`` ``_kernel_funcs[...].forward`` hooks via :class:`types.MethodType`.
    """
    import importlib
    import types

    if not (fla_ready or conv_ready) or not _model_uses_cuda(model):
        return {}
    modules = _candidate_hybrid_modules(model)

    bound: dict[str, str] = {}
    resolved_cache: dict[tuple[str, tuple[str, ...]], Any] = {}

    def _resolve_impl(pkg_mod: str, attr_names: tuple[str, ...]) -> Any:
        key = (pkg_mod, attr_names)
        if key in resolved_cache:
            return resolved_cache[key]
        impl = None
        try:
            loaded = importlib.import_module(pkg_mod)
            for attr_name in attr_names:
                cand = getattr(loaded, attr_name, None)
                if callable(cand):
                    impl = cand
                    break
        except Exception:  # noqa: BLE001 - optional fast kernel package
            impl = None
        resolved_cache[key] = impl
        return impl

    for mod in modules:
        mod_name = getattr(mod, "__name__", "")
        for attr, pkg_mod, impl_names, package in _HYBRID_KERNEL_SPECS:
            if not hasattr(mod, attr):
                continue
            if package == "fla" and not fla_ready:
                continue
            if package == "causal_conv1d" and not conv_ready:
                continue
            current = getattr(mod, attr)
            if _kernel_uses_package(current, package):
                bound[f"{mod_name}.{attr}"] = f"{package}:active"
                continue
            if not callable(current):
                continue
            # Preserve an existing fastpath.deltanet wrapper if already installed; otherwise
            # replace the pure-PyTorch fallback global with the fast kernel wrapper.
            if hasattr(current, "actuator_replaced"):
                continue
            impl = _resolve_impl(pkg_mod, impl_names)
            if impl is None:
                continue
            setattr(mod, attr, _make_kernel_wrapper(current, impl))
            bound[f"{mod_name}.{attr}"] = f"{impl.__module__}.{impl.__qualname__}"

    # transformers 5.26+ binds GatedDeltaNet kernels on instantiated modules via
    # `sub.chunk_gated_delta_rule` and `sub._kernel_funcs["chunk_gated_delta_rule"].forward`.
    # Patch those per-module hooks via MethodType so `use_kernels=True` and offline runs stay
    # on local `fla` Triton kernels without falling back to pure-PyTorch chunk loops.
    if fla_ready and model is not None:
        modules_fn = getattr(model, "modules", None)
        if callable(modules_fn):
            gdn_specs = (
                ("chunk_gated_delta_rule", ("chunk_gated_delta_rule",)),
                (
                    "recurrent_gated_delta_rule",
                    ("recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule"),
                ),
                (
                    "fused_recurrent_gated_delta_rule",
                    ("fused_recurrent_gated_delta_rule", "recurrent_gated_delta_rule"),
                ),
            )
            resolved_gdn = [
                (name, impl)
                for name, impl_names in gdn_specs
                if (impl := _resolve_impl("fla.ops.gated_delta_rule", impl_names)) is not None
            ]
            if resolved_gdn:
                patched_counts: dict[str, int] = {}
                for sub in modules_fn():
                    kf = getattr(sub, "_kernel_funcs", None)
                    for name, impl in resolved_gdn:
                        sub_hit = False
                        cur_attr = getattr(sub, name, None)
                        if (
                            callable(cur_attr)
                            and not _kernel_uses_package(cur_attr, "fla")
                            and not hasattr(cur_attr, "actuator_replaced")
                        ):
                            setattr(sub, name, _make_kernel_wrapper(cur_attr, impl))
                            sub_hit = True
                        if isinstance(kf, dict) and name in kf:
                            kf_obj = kf[name]
                            cur_fwd = getattr(kf_obj, "forward", None)
                            if (
                                callable(cur_fwd)
                                and not _kernel_uses_package(cur_fwd, "fla")
                                and not hasattr(cur_fwd, "actuator_replaced")
                            ):
                                wrapped_fwd = _make_kernel_wrapper(cur_fwd, impl)

                                def _make_method(fn: Any) -> Any:
                                    def _bound_forward(
                                        _self: Any, *args: Any, **kwargs: Any
                                    ) -> Any:
                                        return fn(*args, **kwargs)

                                    _bound_forward._actuator_kernel_bound = True  # type: ignore[attr-defined]
                                    return _bound_forward

                                kf_obj.forward = types.MethodType(_make_method(wrapped_fwd), kf_obj)
                                sub_hit = True
                            elif (
                                cur_fwd is None
                                and callable(kf_obj)
                                and not _kernel_uses_package(kf_obj, "fla")
                                and not hasattr(kf_obj, "actuator_replaced")
                            ):
                                kf[name] = _make_kernel_wrapper(kf_obj, impl)
                                sub_hit = True
                        if sub_hit:
                            patched_counts[name] = patched_counts.get(name, 0) + 1
                for name, count in patched_counts.items():
                    impl = next(fn for spec_name, fn in resolved_gdn if spec_name == name)
                    bound[f"model._kernel_funcs.{name}"] = (
                        f"{impl.__module__}.{impl.__qualname__} ({count} modules)"
                    )

    return bound


def _ensure_optional_hybrid_packages() -> tuple[bool, bool]:
    """Pre-import ``fla.ops.gated_delta_rule`` and ``causal_conv1d`` when available on CUDA."""
    import importlib
    import importlib.util
    import warnings

    fla_ready = False
    conv_ready = False

    try:
        from transformers.utils import is_flash_linear_attention_available
    except ImportError:
        is_flash_linear_attention_available = None

    if is_flash_linear_attention_available is not None and is_flash_linear_attention_available():
        try:
            rule = importlib.import_module("fla.ops.gated_delta_rule")
        except Exception as why:  # noqa: BLE001 - any failure of an optional kernel: the torch rule runs
            warnings.warn(
                f"flash-linear-attention is installed but its gated-delta rule did not import "
                f"({type(why).__name__}: {why}), so a hybrid model's linear-attention layers run "
                f"transformers' own rule, several times slower.",
                stacklevel=3,
            )
        else:
            # Generation's one-token step asks for recurrent_gated_delta_rule, which fla 0.4 names
            # fused_recurrent_gated_delta_rule with the same signature and return value (output, final_state).
            # Alias it under the name transformers expects.
            if not hasattr(rule, "recurrent_gated_delta_rule") and hasattr(
                rule, "fused_recurrent_gated_delta_rule"
            ):
                rule.recurrent_gated_delta_rule = rule.fused_recurrent_gated_delta_rule
            fla_ready = True

    try:
        from transformers.utils import is_causal_conv1d_available
    except ImportError:
        is_causal_conv1d_available = None

    if (
        is_causal_conv1d_available is not None
        and is_causal_conv1d_available()
        and importlib.util.find_spec("causal_conv1d") is not None
    ):
        try:
            importlib.import_module("causal_conv1d")
        except Exception:  # noqa: BLE001 - optional package; pure-PyTorch conv1d fallback remains active
            conv_ready = False
        else:
            conv_ready = True

    return fla_ready, conv_ready


def bind_hybrid_kernels(model: Any = None) -> dict[str, str]:
    """Ensure fast ``fla`` and ``causal_conv1d`` kernels are bound for hybrid DeltaNet models.

    Safe and idempotent: works both before a hybrid modeling module is imported (making
    optional packages findable to transformers' import-time decorators) and after a hybrid
    model is already loaded (upgrading any pure-PyTorch fallback globals on loaded Gated
    DeltaNet modules on CUDA). Returns a mapping of ``<module>.<attr>`` to bound kernel name
    (empty when no hybrid module is loaded, on non-CUDA devices, or when optional packages
    are not installed).
    """
    _patch_kernels_telemetry()
    _hub_kernels_where_asked()
    _run_without_failed_hub_kernels()
    fla_ready, conv_ready = _ensure_optional_hybrid_packages()
    return _bind_hybrid_modules(model, fla_ready=fla_ready, conv_ready=conv_ready)


def _original_kernels() -> None:
    """Make optional kernels findable and fix ``DO_NOT_TRACK=1`` compatibility before
    transformers imports a model's file.

    1. Patches ``kernels.utils._get_hf_api`` when present so ``DO_NOT_TRACK=1`` never sends an
       illegal trailing-space User-Agent header.
    2. Loads every model with Hub kernels off unless its load names ``use_kernels``
       (:func:`_hub_kernels_where_asked`), and runs a model that asked for them without them, and
       says so once, where one cannot load (:func:`_run_without_failed_hub_kernels`).
    3. Imports ``fla.ops.gated_delta_rule`` and ``causal_conv1d`` when available on CUDA and
       rebinds any already-loaded hybrid Gated DeltaNet modules so linear-attention layers use
       fast kernels during both training and verdict generation."""
    bind_hybrid_kernels(None)


def dequantized(config: Any) -> dict[str, Any]:
    """The ``from_pretrained`` option that loads a checkpoint stored in MXFP4 unpacked to full
    precision, for the checkpoint whose configuration is ``config``; empty for any other.

    transformers' own route (``Mxfp4Config(dequantize=True)``): passed beside a checkpoint whose
    ``quantization_config`` is MXFP4, it sets the checkpoint's config to dequantize, the
    experts' weights are unpacked as they load (``quantizers/quantizer_mxfp4.py:289-303``), and the
    loaded model's config no longer carries a quantization config (``quantizers/base.py:187-190``,
    ``:196-206``). The model still keeps the weight conversions of that load, which a save would
    reverse into keys the model does not have, so every load whose model is saved whole (the
    model trained, the base a merge reads) passes it through :func:`unquantized`: what is trained,
    merged and exported is then the plain full-precision model. A load of
    the original checkpoint for a run passes it beside its other options: the model trained, a
    frozen reference, the base a merge reads; the measurement of the untouched model should too,
    so both ends are scored in one numerics (without it, transformers keeps MXFP4 where its
    kernels run, ``quantizers/quantizer_mxfp4.py:66-140``). Nothing to pass for a folder written
    from such a load (an export, a checkpoint): its config holds no quantization config, so this
    returns nothing for it."""
    if _stored(config, "quant_method") != MXFP4:
        return {}
    from transformers import Mxfp4Config

    return {"quantization_config": Mxfp4Config(dequantize=True)}


def _build_packed_mxfp4() -> type:
    """The parameter subclass holding a checkpoint's MXFP4 expert stack when :func:`packed_mxfp4`
    loads it. A frozen ``torch.nn.Parameter`` whose data are the checkpoint's own uint8
    blocks, ``(experts, out, in / 32, 16)``, two values a byte, with their uint8 ``scales``
    ``(experts, out, in / 32)`` beside them; ``logical_shape`` is the ``(experts, in, out)`` the
    model's experts read, and :meth:`dequantize` unpacks via transformers'
    ``convert_moe_packed_tensors``. A device move keeps the type and moves the scales with it;
    nothing casts its bytes. Built lazily on first use, since this module does not import torch."""
    global _PACKED_MXFP4
    if _PACKED_MXFP4 is not None:
        return _PACKED_MXFP4
    import torch

    class PackedMxfp4(torch.nn.Parameter):
        def __new__(cls, data: Any, requires_grad: bool = False, scales: Any = None, **_: Any):
            if (
                scales is None
                or data.dtype != torch.uint8
                or data.dim() != 4
                or data.shape[-1] != 16
            ):
                raise ValueError("an MXFP4 expert stack is uint8 blocks (E, N, G, 16) and scales")
            param = torch.Tensor._make_subclass(cls, data, False)
            param.scales = scales
            param.is_packed_expert = True
            experts, out, groups, _ = data.shape
            param.logical_shape = torch.Size((experts, groups * 32, out))
            return param

        def dequantize(self, dtype: Any = None) -> Any:
            """The stack unpacked, ``(experts, in, out)``, in ``dtype`` (bfloat16 by default)."""
            from transformers.integrations.mxfp4 import convert_moe_packed_tensors

            if self.scales.device != self.device:
                self.scales = self.scales.to(self.device)
            return convert_moe_packed_tensors(self.data, self.scales, dtype=dtype or torch.bfloat16)

        def to(self, *args: Any, **kwargs: Any) -> Any:
            device, _, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
            if device is None or torch.device(device) == self.device:
                return self
            return PackedMxfp4(
                self.data.to(device, non_blocking=non_blocking),
                scales=self.scales.to(device, non_blocking=non_blocking),
            )

        def detach(self) -> Any:
            return PackedMxfp4(torch.Tensor.detach(self), scales=self.scales)

        def __deepcopy__(self, memo: Any) -> Any:
            return PackedMxfp4(self.data.clone(), scales=self.scales.clone())

        def __reduce_ex__(self, protocol: Any) -> Any:
            return (_rebuild_packed_mxfp4, (self.data, self.scales))

        def __repr__(self) -> str:
            return f"PackedMxfp4(logical_shape={tuple(self.logical_shape)}, device={self.device})"

    _PACKED_MXFP4 = PackedMxfp4
    return PackedMxfp4


_PACKED_MXFP4: type | None = None


def _rebuild_packed_mxfp4(data: Any, scales: Any) -> Any:
    return _build_packed_mxfp4()(data, scales=scales)


def is_packed_mxfp4(value: Any) -> bool:
    """Whether ``value`` is an expert stack :func:`packed_mxfp4` kept packed."""
    return _PACKED_MXFP4 is not None and isinstance(value, _PACKED_MXFP4)


def packed_mxfp4() -> Any:
    """Context manager keeping an MXFP4 checkpoint's expert tensors packed as stored during
    ``from_pretrained`` (wrapping blocks and scales in :func:`_build_packed_mxfp4` instead of
    dequantizing to 16-bit inside transformers' ``dequantize_convertops``).

    Skips transformers' allocator warmup so the loader does not pre-reserve unpacked 16-bit
    expert buffers. Returns ``None`` if transformers' conversion signature differs from
    ``(blocks, scales)``, falling back to normal loading. Restores both hooks on exit."""
    import contextlib
    import inspect

    import transformers.modeling_utils as modeling
    from transformers.integrations import mxfp4

    original = getattr(mxfp4, "dequantize_convertops", None)
    if original is None or tuple(inspect.signature(original).parameters) != ("blocks", "scales"):
        return None
    packed = _build_packed_mxfp4()
    warmup = modeling.caching_allocator_warmup

    def kept(blocks: Any, scales: Any) -> Any:
        if blocks.dtype == mxfp4.torch.uint8 and blocks.dim() == 4 and blocks.shape[-1] == 16:
            return packed(blocks, scales=scales)
        return original(blocks, scales)

    def warm(model: Any, *args: Any, **kwargs: Any) -> None:
        return None  # every gpt-oss layer holds an expert stack: nothing to reserve ahead

    @contextlib.contextmanager
    def loading() -> Any:
        mxfp4.dequantize_convertops = kept
        modeling.caching_allocator_warmup = warm
        try:
            yield
        finally:
            mxfp4.dequantize_convertops = original
            modeling.caching_allocator_warmup = warmup

    return loading()


def stored_in_4bit(config: Any) -> bool:
    """Whether the checkpoint whose configuration is ``config`` is stored in bitsandbytes 4-bit,
    as a Hub ``-bnb-4bit`` repository is: its own ``quantization_config`` sets ``load_in_4bit``,
    the field transformers itself reads to take a checkpoint for bitsandbytes 4-bit, whatever
    its ``quant_method`` says (5.15.1 ``quantizers/auto.py:278-282``). A checkpoint stored in
    bitsandbytes 8-bit is not."""
    return bool(_stored(config, "load_in_4bit"))


def full_precision(model: Any) -> Any:
    """``model`` in full precision where transformers loaded it in 4 bits from a checkpoint stored
    in bitsandbytes 4-bit (:func:`stored_in_4bit`), else ``model`` unchanged.

    transformers loads such a checkpoint 4-bit from its own config, with no option that loads it
    otherwise; its own route back is ``PreTrainedModel.dequantize()`` (5.15.1
    ``modeling_utils.py:1430-1440``): each 4-bit linear layer is replaced by a ``nn.Linear`` holding
    bitsandbytes' dequantization of its weight, on that weight's device, in the dtype the model
    loaded in (``quantizers/quantizer_bnb_4bit.py:157-161``, ``integrations/bitsandbytes.py:287-329``,
    ``quantizers/base.py:208-220``), and the model's quantization config is removed
    (``quantizers/base.py:196-206``), with the weight conversions of its load (:func:`unquantized`),
    so what is saved from it is a full-precision model with none.
    Axolotl merges such a base the same way: the adapter folded into the dequantized weights, the
    result a 16-bit checkpoint with no ``quantization_config``. Both ends of a verdict on such a
    checkpoint are scored on it, the untouched model and the base the trained adapter is merged
    into, so both are scored in one numerics, as :func:`dequantized` gives for MXFP4.

    Which load it is, is read off the model: transformers' bitsandbytes 4-bit quantizer marks the
    model it loads (``is_loaded_in_4bit``, ``quantizer_bnb_4bit.py:146``) and keeps whether the
    checkpoint itself was quantized (``pre_quantized``, ``quantizers/auto.py:334-348``), so a
    16-bit checkpoint quantized as it loaded (``quantization: nf4``) is returned unchanged: its
    16-bit weights are its checkpoint's."""
    quantizer = getattr(model, "hf_quantizer", None)
    if not getattr(model, "is_loaded_in_4bit", False) or not getattr(
        quantizer, "pre_quantized", False
    ):
        return model
    return unquantized(model.dequantize())


def unquantized(model: Any) -> Any:
    """``model``, loaded from a quantized checkpoint and brought to full precision
    (:func:`dequantized`, :func:`full_precision`), as transformers saves a model loaded from a
    16-bit one: without the weight conversions its load kept, so ``save_pretrained`` reverses only
    those of the model's own class.

    transformers' own fix, which landed in v5.24.0 (pull request 50271), done here at the pin: the
    step that removes a model's quantization config, which a load with ``dequantize=True`` and
    ``dequantize()`` both run, also deletes the model's ``_weight_conversions``. At 5.15.1 that
    step keeps them (``quantizers/base.py:196-206``): the loader keeps every conversion that
    fired, the quantizer's among them (``core_model_loading.py:1752-1754``), and
    ``save_pretrained`` reverses
    each (``modeling_utils.py:3497-3498``, ``core_model_loading.py:1759-1814``). MXFP4's unpacking
    has no inverse (its reverse is the identity, ``integrations/mxfp4.py:126-128``), so the
    unpacked weights are written under the quantizer's patterns, keys the model does not have,
    and load back freshly drawn; bitsandbytes' 4-bit reading has no reverse at all
    (``integrations/bitsandbytes.py:64``, ``core_model_loading.py:98-100``), and reversing it
    raises. Without the attribute a save takes the conversions of the model's class, as for a
    model transformers did not load (``core_model_loading.py:1764-1777``), so the folder is laid
    out as a 16-bit checkpoint of the same model. Once the pin carries the fix, the attribute is
    already gone and this changes nothing."""
    if hasattr(model, "_weight_conversions"):
        del model._weight_conversions
    return model


def _stored(config: Any, key: str) -> Any:
    """``key`` of the checkpoint's own ``quantization_config``, as a dict (a config read from
    ``config.json``) or an object (transformers' config class), ``None`` without one."""
    stored = getattr(config, "quantization_config", None)
    return stored.get(key) if isinstance(stored, dict) else getattr(stored, key, None)


def holds_processor(folder: str | Path) -> bool:
    """Whether the model folder ``folder`` holds a saved processor: the file transformers'
    ``ProcessorMixin.save_pretrained`` writes, ``transformers.utils.PROCESSOR_NAME``. It is the
    mark of an export of a run on rows with images, which loads with ``images``.

    The name is read from transformers, never typed here: at the pin a processor's save writes
    ``processor_config.json`` (``processing_utils.py:1171``) and a tokenizer's save writes none,
    so a text run's export, whatever its model, does not hold it. Where transformers is not
    installed (the base install, which exports with a converter of the person's own), the name
    it writes at the pin is read."""
    try:
        from transformers.utils import PROCESSOR_NAME
    except ImportError:
        PROCESSOR_NAME = "processor_config.json"  # transformers 5.15.1 utils/__init__.py

    return (Path(folder) / PROCESSOR_NAME).is_file()
