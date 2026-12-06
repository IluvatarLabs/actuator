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
    "dequantized",
    "full_precision",
    "holds_processor",
    "loader_names",
    "loaders",
    "stored_in_4bit",
    "trains",
    "unquantized",
]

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
    except ImportError:
        return None
    named, _ = loader_names(kind)
    if named in (config.get("auto_map") or {}):
        return True
    mapping = (
        modeling_auto.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES
        if named == "AutoModelForSequenceClassification"
        else modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    )
    return model_type in mapping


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


def _original_kernels() -> None:
    """Make optional kernels findable and fix ``DO_NOT_TRACK=1`` compatibility before
    transformers imports a model's file.

    1. Patches ``kernels.utils._get_hf_api`` when present so ``DO_NOT_TRACK=1`` never sends an
       illegal trailing-space User-Agent header.
    2. Imports ``fla.ops.gated_delta_rule`` when ``flash-linear-attention`` is available on CUDA
       so hybrid linear-attention models discover the fast kernels instead of the pure-PyTorch
       fallback."""
    import importlib
    import warnings

    _patch_kernels_telemetry()

    try:
        from transformers.utils import is_flash_linear_attention_available
    except ImportError:
        return

    if not is_flash_linear_attention_available():
        return
    try:
        rule = importlib.import_module("fla.ops.gated_delta_rule")
    except Exception as why:  # noqa: BLE001 - any failure of an optional kernel: the torch rule runs
        warnings.warn(
            f"flash-linear-attention is installed but its gated-delta rule did not import "
            f"({type(why).__name__}: {why}), so a hybrid model's linear-attention layers run "
            f"transformers' own rule, several times slower.",
            stacklevel=2,
        )
        return
    # Generation's one-token step asks for recurrent_gated_delta_rule, which fla 0.4 names
    # fused_recurrent_gated_delta_rule: the same arguments transformers passes (q, k, v, g, beta,
    # initial_state, output_final_state, use_qk_l2norm_in_kernel, cu_seqlens) and the same return,
    # (output, final state). Bound under the name looked up, as Unsloth binds it
    # (unsloth_zoo temporary_patches/fla_vendor.py:778-812).
    if not hasattr(rule, "recurrent_gated_delta_rule") and hasattr(
        rule, "fused_recurrent_gated_delta_rule"
    ):
        rule.recurrent_gated_delta_rule = rule.fused_recurrent_gated_delta_rule


def dequantized(config: Any) -> dict[str, Any]:
    """The ``from_pretrained`` option that loads a checkpoint stored in MXFP4 unpacked to full
    precision, for the checkpoint whose configuration is ``config``; empty for any other.

    transformers' own route, the one Axolotl's gpt-oss recipes take (``Mxfp4Config(dequantize=
    True)``): passed beside a checkpoint whose ``quantization_config`` is MXFP4, it sets the
    checkpoint's config to dequantize (transformers 5.15.1 ``quantizers/auto.py:260-266``), the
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


def packed_mxfp4_class() -> type:
    """The parameter a checkpoint's MXFP4 expert stack is held in when :func:`packed_mxfp4` loads
    it: Unsloth's ``Mxfp4ExpertParam`` (unsloth_zoo 2026.11.8 ``mxfp4_dequant.py:431-510``),
    reimplemented. A frozen ``torch.nn.Parameter`` whose data are the checkpoint's own uint8
    blocks, ``(experts, out, in / 32, 16)``, two values a byte, with their uint8 ``scales``
    ``(experts, out, in / 32)`` beside them; ``logical_shape`` is the ``(experts, in, out)`` the
    model's experts read, and :meth:`dequantize` gives it, by transformers' own unpacking
    (``integrations/mxfp4.py`` ``convert_moe_packed_tensors``, which returns that layout,
    ``:257-313``). A device move keeps the type and moves the scales with it; nothing casts its
    bytes. Made on first use, since this module does not import torch."""
    return _build_packed_mxfp4()


def _build_packed_mxfp4() -> type:
    global _PACKED_MXFP4
    if _PACKED_MXFP4 is not None:
        return _PACKED_MXFP4
    import torch

    class PackedMxfp4(torch.nn.Parameter):
        def __new__(cls, data: Any, requires_grad: bool = False, scales: Any = None, **_: Any):
            if scales is None or data.dtype != torch.uint8 or data.dim() != 4 or data.shape[-1] != 16:
                raise ValueError("an MXFP4 expert stack is uint8 blocks (E, N, G, 16) and scales")
            param = torch.Tensor._make_subclass(cls, data, False)
            param.scales = scales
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
    """For the load inside it, with :func:`dequantized`'s option, a checkpoint stored in MXFP4
    keeps its experts packed as stored, each stack a :func:`packed_mxfp4_class` parameter, where
    transformers would unpack them to 16 bits as they load: Unsloth's
    ``keep_mxfp4_experts_packed`` (unsloth_zoo 2026.11.8 ``temporary_patches/mxfp4.py:76-100``,
    ``:466-592``, its ``dequantize_convertops`` for transformers 5.1 to 5.22), which hands the
    blocks and scales back as the parameter where transformers' MXFP4 dequantizing conversion
    (``integrations/mxfp4.py:111-124``) would unpack them (``:527-529``). transformers 5.15.1
    takes the parameter as it is: it compares a loaded tensor's shape with the module's only
    without a quantizer (``core_model_loading.py:1352``), and the MXFP4 quantizer is there.

    transformers' allocator warmup, which would reserve each stack at its unpacked size, is
    skipped for the model, as the expert pass skips it (``appliance._experts_in_4bit``; Unsloth
    counts the packed stack at 17/32 of a byte a value instead, ``mxfp4.py:192-215``).

    ``None`` where the pin's conversion is not the one this replaces (its parameters other than
    ``(blocks, scales)``), so the caller loads as before. Both are put back when the load ends."""
    import contextlib
    import inspect

    import transformers.modeling_utils as modeling
    from transformers.integrations import mxfp4

    original = getattr(mxfp4, "dequantize_convertops", None)
    if original is None or tuple(inspect.signature(original).parameters) != ("blocks", "scales"):
        return None
    packed, warmup = _build_packed_mxfp4(), modeling.caching_allocator_warmup

    def kept(blocks: Any, scales: Any) -> Any:
        if blocks.dtype == mxfp4.torch.uint8 and blocks.dim() == 4 and blocks.shape[-1] == 16:
            return packed(blocks, scales=scales)
        return original(blocks, scales)

    def warm(model: Any, *args: Any, **kwargs: Any) -> None:
        return None  # every gpt-oss layer holds an expert stack: nothing to reserve ahead

    @contextlib.contextmanager
    def loading() -> Any:
        mxfp4.dequantize_convertops, modeling.caching_allocator_warmup = kept, warm
        try:
            yield
        finally:
            mxfp4.dequantize_convertops, modeling.caching_allocator_warmup = original, warmup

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
    if not getattr(model, "is_loaded_in_4bit", False) or not getattr(quantizer, "pre_quantized", False):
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
