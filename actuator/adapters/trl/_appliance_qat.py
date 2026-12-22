"""QAT preparation/conversion, FP8 training speed mode, spend metering, and router config guards."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)

QAT_SCHEMES = (
    "int4",
    "int8",
    "fp8-int4",
    "fp8-fp8",
    "int8-int4",
    "phone-deployment",
    "nvfp4",
    "mxfp4",
    "mxfp8",
    "cactus",
    "ste-1.58",
    "ste-2bit",
)
"""``training.qat_scheme`` names supported across the actuator, trl, and unsloth engines."""

_QAT_ON_TRL: dict[str, int | None] = {
    "int4": 128,
    "int8": None,
    "fp8-int4": 128,
    "fp8-fp8": None,
    "nvfp4": 16,
    "mxfp4": 32,
    "mxfp8": 32,
    "ste-1.58": None,
    "ste-2bit": None,
}
_BLACKWELL_QAT_SCHEMES = frozenset({"nvfp4", "mxfp4", "mxfp8"})
_STE_QAT_SCHEMES = frozenset({"ste-1.58", "ste-2bit"})
_FP8_TRAINING_MODES = ("tensorwise", "rowwise")
_QAT_LORA_PARTS = frozenset(
    {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "lora_magnitude_vector"}
)
_QAT_EXCLUDED_PARTS = frozenset(
    {"lm_head", "embed_tokens", "wte", "wpe", "embed_in", "embed_out", "score"}
)
_BIAS_PRESERVING_QAT_CLASSES: dict[tuple[type, Any], type] = {}


def _output_head_module_ids(model: Any) -> set[int]:
    """Collect module IDs for the output head and every descendant inside it."""
    ids: set[int] = set()
    candidates: list[Any] = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        with contextlib.suppress(Exception):
            base = get_base()
            if base is not None:
                candidates.append(base)
    raw_base = getattr(model, "base_model", None)
    if raw_base is not None:
        candidates.append(raw_base)
    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            try:
                head = getter()
            except Exception as exc:
                logger.debug("Output embedding lookup failed on %r: %s", type(candidate), exc)
                head = None
            if head is not None:
                ids.add(id(head))
                modules_fn = getattr(head, "modules", None)
                if callable(modules_fn):
                    for desc in modules_fn():
                        ids.add(id(desc))
    return ids


def _bias_preserving_mx_class(base_cls: type, autograd_cls: Any) -> type:
    """Subclass ``MXFakeQuantizedLinear`` to add ``self.bias`` outside the custom autograd op."""
    key = (base_cls, autograd_cls)
    cached = _BIAS_PRESERVING_QAT_CLASSES.get(key)
    if cached is not None:
        return cached

    def _forward(self: Any, x: Any) -> Any:
        fq = autograd_cls.apply(x, self.weight, None, self.activation_config, self.weight_config)
        assert fq.dtype == x.dtype
        if self.bias is not None:
            bias = self.bias if self.bias.dtype == fq.dtype else self.bias.to(dtype=fq.dtype)
            fq = fq + bias
        return fq

    cls = type("_BiasPreservingMXFakeQuantizedLinear", (base_cls,), {"forward": _forward})
    _BIAS_PRESERVING_QAT_CLASSES[key] = cls
    return cls


def _bias_preserving_nvfp4_class(base_cls: type, autograd_cls: Any) -> type:
    """Subclass ``NVFP4FakeQuantizedLinear`` to add ``self.bias`` outside the custom autograd op."""
    key = (base_cls, autograd_cls)
    cached = _BIAS_PRESERVING_QAT_CLASSES.get(key)
    if cached is not None:
        return cached

    def _forward(self: Any, x: Any) -> Any:
        if x.dim() > 2:
            orig_shape = x.shape
            x_in = x.reshape(-1, orig_shape[-1])
        else:
            orig_shape = None
            x_in = x
        fq = autograd_cls.apply(x_in, self.weight, None, self.activation_config, self.weight_config)
        assert fq.dtype == x.dtype
        if orig_shape is not None:
            fq = fq.reshape(*orig_shape[:-1], fq.shape[-1])
        if self.bias is not None:
            bias = self.bias if self.bias.dtype == fq.dtype else self.bias.to(dtype=fq.dtype)
            fq = fq + bias
        return fq

    cls = type("_BiasPreservingNVFP4FakeQuantizedLinear", (base_cls,), {"forward": _forward})
    _BIAS_PRESERVING_QAT_CLASSES[key] = cls
    return cls


def _enable_blackwell_qat_bias_grad(model: Any, scheme: str) -> int:
    """Patch prepared MX/NVFP4 fake-quantized linears with bias so bias gradients propagate."""
    mx_cls = mx_autograd = nv_cls = nv_autograd = None
    try:
        mx_mod = importlib.import_module("torchao.prototype.qat.mx")
        mx_cls = getattr(mx_mod, "MXFakeQuantizedLinear", None)
        mx_autograd = getattr(mx_mod, "_MXQuantizedForwardFakeQuantizedBackward", None)
    except ImportError:
        pass
    try:
        nv_mod = importlib.import_module("torchao.prototype.qat.nvfp4")
        nv_cls = getattr(nv_mod, "NVFP4FakeQuantizedLinear", None)
        nv_autograd = getattr(nv_mod, "_NVFP4QuantizedForwardFakeQuantizedBackward", None)
    except ImportError:
        pass

    patched = 0
    for name, module in model.named_modules():
        bias = getattr(module, "bias", None)
        if bias is None:
            continue
        if mx_cls is not None and isinstance(module, mx_cls):
            if mx_autograd is None:
                if getattr(bias, "requires_grad", False):
                    raise ActuatorRefusal(
                        f"training.qat_scheme: {scheme} cannot guarantee bias gradients on "
                        f"biased layer {name!r} with this torchao build (missing "
                        f"_MXQuantizedForwardFakeQuantizedBackward)."
                    )
                continue
            module.__class__ = _bias_preserving_mx_class(mx_cls, mx_autograd)
            patched += 1
        elif nv_cls is not None and isinstance(module, nv_cls):
            if nv_autograd is None:
                if getattr(bias, "requires_grad", False):
                    raise ActuatorRefusal(
                        f"training.qat_scheme: {scheme} cannot guarantee bias gradients on "
                        f"biased layer {name!r} with this torchao build (missing "
                        f"_NVFP4QuantizedForwardFakeQuantizedBackward)."
                    )
                continue
            module.__class__ = _bias_preserving_nvfp4_class(nv_cls, nv_autograd)
            patched += 1
    return patched


def _cuda_sm_version() -> int | None:
    """Return the active CUDA GPU's integer SM capability (e.g. 89, 100, 120), or ``None``."""
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            return int(major) * 10 + int(minor)
    from actuator.recipes import hardware

    caps = hardware.detect().compute_caps_sm
    return min(caps) if caps else None


def _qat_fsdp_active(recipe: ApplianceRecipe | None = None) -> bool:
    """Return True if FSDP/FSDP2 is active via accelerate env vars, recipe trainer_args, or transformers."""
    if os.environ.get("ACCELERATE_USE_FSDP", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if os.environ.get("FSDP_SHARDING_STRATEGY", "").strip():
        return True
    if recipe is not None:
        ta = recipe.trainer_args if isinstance(recipe.trainer_args, Mapping) else {}
        if bool(ta.get("fsdp")) or bool(ta.get("fsdp_config")):
            return True
    if "transformers" in sys.modules:
        with contextlib.suppress(ImportError):
            from transformers.integrations import is_fsdp_enabled

            return bool(is_fsdp_enabled())
    return False


def _qat_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``training.qat_scheme`` (and ``training.qat_warmup_steps``) cannot run, or ``None``."""
    from actuator.adapters.trl._appliance_runtime import appliance_device

    settings = recipe.trainer_settings
    scheme = settings.qat_scheme
    warmup = int(settings.qat_warmup_steps or 0)
    if scheme is None:
        return (
            "training.qat_warmup_steps requires training.qat_scheme to be set"
            if warmup > 0
            else None
        )
    if warmup > 0 and _qat_fsdp_active(recipe):
        return (
            "training.qat_warmup_steps > 0 cannot run with FSDP/FSDP2 because mid-training "
            "module replacement breaks FSDP sharded wrapping; set training.qat_warmup_steps: 0 "
            "or train without FSDP"
        )
    if scheme not in QAT_SCHEMES:
        return f"training.qat_scheme: {scheme!r} is not a scheme; the schemes are " + ", ".join(
            QAT_SCHEMES
        )
    if recipe.quantization is not None:
        return (
            f"training.qat_scheme: {scheme} trains the model against the quantization it will be "
            f"served in, on full-precision weights, and quantization: {recipe.quantization} holds "
            f"the base in 4 bits already. Drop quantization, or drop the QAT scheme"
        )
    engine = settings.engine or "trl"
    if engine == "unsloth":
        if scheme in _STE_QAT_SCHEMES:
            return (
                f"training.qat_scheme: {scheme} runs on training.engine: actuator or trl, not "
                "unsloth. Set training.engine: actuator or trl"
            )
        if warmup > 0:
            return (
                "training.qat_warmup_steps is not supported on training.engine: unsloth; "
                "use training.engine: actuator or trl"
            )
    elif scheme not in _QAT_ON_TRL:
        this = "the TRL engine" if engine == "trl" else f"the {engine} engine"
        return (
            f"training.qat_scheme: {scheme} runs on the unsloth engine (training.engine: "
            f"unsloth); {this} builds {', '.join(_QAT_ON_TRL)}"
        )
    if scheme in _STE_QAT_SCHEMES:
        return None
    if importlib.util.find_spec("torchao") is None:
        return (
            "training.qat_scheme: quantization-aware training needs torchao, which is not "
            "installed here. The cuda extra installs it on Linux x86_64: "
            f"{install_command('cuda')}"
        )
    if scheme in _BLACKWELL_QAT_SCHEMES:
        if importlib.util.find_spec("torchao.prototype.qat") is None:
            return (
                f"training.qat_scheme: {scheme} requires torchao.prototype.qat "
                f"(torchao >= 0.18). Upgrade torchao ({install_command('cuda')}) or use "
                "int4, int8, fp8-fp8, ste-1.58, or ste-2bit"
            )
        device = appliance_device(recipe)
        if device != "cuda":
            return (
                f"training.qat_scheme: {scheme} requires an NVIDIA Blackwell CUDA GPU (SM100+); "
                f"this run targets {device!r}. Run on a Blackwell GPU or switch to "
                "--qat-scheme int4, int8, ste-1.58, or ste-2bit"
            )
        sm = _cuda_sm_version()
        if sm is not None and sm < 100:
            return (
                f"training.qat_scheme: {scheme} requires NVIDIA Blackwell CUDA (SM100+); "
                f"detected SM{sm}. Run on a Blackwell GPU (SM100+) or switch to "
                "--qat-scheme int4, int8, fp8-fp8, ste-1.58, or ste-2bit"
            )
    return None


def _qat_prepare(model: Any, scheme: str) -> int:
    """Prepare ``model`` for quantization-aware training under ``scheme``."""
    if scheme in _STE_QAT_SCHEMES:
        from actuator.adapters.trl.fastpath.ste_qat import prepare_ste_qat

        return prepare_ste_qat(model, scheme)

    import torch
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8DynamicActivationInt4WeightConfig,
        Int4WeightOnlyConfig,
        IntxWeightOnlyConfig,
        PerRow,
        quantize_,
    )
    from torchao.quantization.granularity import PerAxis
    from torchao.quantization.qat import QATConfig

    if scheme in _BLACKWELL_QAT_SCHEMES:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            sm = int(major) * 10 + int(minor)
            if sm < 100:
                raise ActuatorRefusal(
                    f"training.qat_scheme: {scheme} requires NVIDIA Blackwell CUDA (SM100+); "
                    f"detected SM{sm}. Run on a Blackwell GPU or choose --qat-scheme int4, "
                    "int8, fp8-fp8, ste-1.58, or ste-2bit."
                )
        from torchao.prototype.qat import MXFakeQuantizeConfig, NVFP4FakeQuantizeConfig

        if scheme == "nvfp4":
            fq = NVFP4FakeQuantizeConfig()
        elif scheme == "mxfp4":
            fq = MXFakeQuantizeConfig(dtype=torch.float4_e2m1fn_x2, block_size=32)
        else:
            fq = MXFakeQuantizeConfig(dtype=torch.float8_e4m3fn, block_size=32)
        qat_cfg = QATConfig(activation_config=fq, weight_config=fq, step="prepare")
    else:
        base = {
            "int4": lambda: Int4WeightOnlyConfig(group_size=128),
            "int8": lambda: IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
            "fp8-int4": lambda: Float8DynamicActivationInt4WeightConfig(),
            "fp8-fp8": lambda: Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
        }[scheme]()
        qat_cfg = QATConfig(base, step="prepare")

    group = _QAT_ON_TRL[scheme]
    excluded_ids = _output_head_module_ids(model)
    prepared = 0

    def linear(module: Any, name: str) -> bool:
        nonlocal prepared
        if type(module) is not torch.nn.Linear or id(module) in excluded_ids:
            return False
        parts = name.split(".")
        if any(part in _QAT_LORA_PARTS or part in _QAT_EXCLUDED_PARTS for part in parts):
            return False
        if group is not None and module.in_features % group != 0:
            return False
        prepared += 1
        return True

    quantize_(model, qat_cfg, filter_fn=linear)
    if scheme in _BLACKWELL_QAT_SCHEMES:
        _enable_blackwell_qat_bias_grad(model, scheme)
    return prepared


def _qat_warmup_callback(scheme: str, warmup_steps: int, qat_state: dict[str, Any]) -> Any:
    """Defer :func:`_qat_prepare` until ``state.global_step >= warmup_steps``."""
    if int(warmup_steps) > 0 and _qat_fsdp_active():
        raise ActuatorRefusal(
            (
                "training.qat_warmup_steps > 0 cannot run with FSDP/FSDP2; set "
                "training.qat_warmup_steps: 0 or train without FSDP."
            ),
            code="compat_conflict",
            facts={"qat_warmup_steps": int(warmup_steps), "fsdp": True},
        )
    from transformers import TrainerCallback

    class _QATWarmupCallback(TrainerCallback):
        def __init__(self) -> None:
            self.scheme = scheme
            self.warmup_steps = int(warmup_steps)
            self.qat_state = qat_state

        def _maybe_prepare(self, state: Any, model: Any) -> None:
            if model is None or self.qat_state.get("prepared"):
                return
            step = int(getattr(state, "global_step", 0) or 0)
            if step >= self.warmup_steps:
                count = _qat_prepare(model, self.scheme)
                self.qat_state["prepared"] = True
                self.qat_state["prepared_at_step"] = step
                self.qat_state["prepared_modules"] = count
                logger.info(
                    "Enabled QAT (%s) at step %d (%d linear layers prepared).",
                    self.scheme,
                    step,
                    count,
                )

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self._maybe_prepare(state, model)
            return control

        def on_step_end(self, args, state, control, model=None, **kwargs):
            self._maybe_prepare(state, model)
            return control

    return _QATWarmupCallback()


def _qat_convert(scheme: str | None = None, qat_state: dict[str, Any] | None = None) -> Any:
    """Restore fake-quantized QAT layers back to plain ``nn.Linear`` when training ends."""
    from transformers import TrainerCallback

    class _QATConvert(TrainerCallback):
        def on_train_end(self, args, state, control, model=None, **kwargs):
            if model is None:
                return control
            if qat_state is not None and (
                not qat_state.get("prepared", False) or qat_state.get("converted", False)
            ):
                return control
            effective_scheme = scheme or (qat_state.get("scheme") if qat_state else None)
            if effective_scheme in _STE_QAT_SCHEMES:
                from actuator.adapters.trl.fastpath.ste_qat import convert_ste_qat

                convert_ste_qat(model)
            else:
                from torchao.quantization import quantize_
                from torchao.quantization.qat import QATConfig

                quantize_(model, QATConfig(step="convert"))
            if qat_state is not None:
                qat_state["converted"] = True
            return control

    return _QATConvert()


def _fp8_training_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``training.fp8_training`` cannot run, or ``None``."""
    from actuator.adapters.trl._appliance_runtime import appliance_device

    settings = recipe.trainer_settings
    mode = settings.fp8_training
    if mode is None:
        return None
    if mode not in _FP8_TRAINING_MODES:
        return f"training.fp8_training: {mode!r} is not supported; choose " + " or ".join(
            _FP8_TRAINING_MODES
        )
    if settings.qat_scheme is not None:
        return (
            f"training.fp8_training: {mode} is an FP8 training-speed mode and cannot combine "
            f"with training.qat_scheme ({settings.qat_scheme}). Drop one of them"
        )
    if recipe.quantization is not None:
        return (
            f"training.fp8_training: {mode} requires 16-bit base weights and cannot combine with "
            f"quantization: {recipe.quantization}. Drop quantization or drop training.fp8_training"
        )
    if recipe.transform.kind not in ("sft", "distill"):
        return (
            f"training.fp8_training: {mode} currently supports sft and distill runs (where token "
            f"batches are padded to a multiple of 16 for FP8 _scaled_mm), not "
            f"{recipe.transform.kind!r}. Drop training.fp8_training"
        )
    if recipe.transform.kind == "distill" and bool(settings.distill_on_policy):
        return (
            f"training.fp8_training: {mode} cannot combine with training.distill_on_policy: true "
            "because on-policy distillation rollouts are not padded to a multiple of 16 tokens "
            "for FP8 _scaled_mm. Set training.distill_on_policy: false or drop training.fp8_training"
        )
    from actuator.recipes.compat import _schema_bool

    if settings.packing or _schema_bool(recipe.trainer_args.get("packing")):
        return (
            f"training.fp8_training: {mode} cannot combine with packing=true because packed "
            f"batches are not guaranteed to be a multiple of 16 tokens for FP8 _scaled_mm. "
            f"Set training.packing: false or drop training.fp8_training"
        )
    engine = settings.engine or "trl"
    if engine not in ("actuator", "trl"):
        return (
            f"training.fp8_training: {mode} runs on training.engine: actuator or trl, not "
            f"{engine!r}"
        )
    device = appliance_device(recipe)
    if device != "cuda":
        return (
            f"training.fp8_training: {mode} requires an NVIDIA Ada/Hopper/Blackwell CUDA GPU "
            f"(SM89+); this run targets {device!r}"
        )
    sm = _cuda_sm_version()
    if sm is not None and sm < 89:
        return (
            f"training.fp8_training: {mode} requires NVIDIA CUDA SM89+ (Ada/Hopper/Blackwell); "
            f"detected SM{sm}. Drop --fp8-training on this GPU"
        )
    if importlib.util.find_spec("torchao.float8") is None:
        return (
            f"training.fp8_training: {mode} needs torchao.float8, which is not installed here. "
            f"The cuda extra installs torchao on Linux x86_64: {install_command('cuda')}"
        )
    return None


def _fp8_training_prepare(model: Any, mode: str) -> int:
    """Convert eligible ``nn.Linear`` modules to ``torchao.float8.Float8Linear`` for FP8 speed."""
    import torch
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        sm = int(major) * 10 + int(minor)
        if sm < 89:
            raise ActuatorRefusal(
                f"training.fp8_training: {mode} requires NVIDIA CUDA SM89+ "
                f"(Ada/Hopper/Blackwell); detected SM{sm}. Drop --fp8-training on this GPU."
            )

    excluded_leaves = frozenset({"lm_head", "embed_out", "score"})
    excluded_tokens = (
        "vision",
        "visual",
        "mm_projector",
        "multi_modal_projector",
        "image_proj",
        "embed",
    )
    output_emb_ids = _output_head_module_ids(model)
    converted = 0

    def module_filter_fn(mod: Any, fqn: str) -> bool:
        nonlocal converted
        if type(mod) is not torch.nn.Linear or id(mod) in output_emb_ids:
            return False
        parts = fqn.split(".")
        if any(part in _QAT_LORA_PARTS or part in excluded_leaves for part in parts):
            return False
        low = fqn.lower()
        if any(tok in low for tok in excluded_tokens):
            return False
        if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
            return False
        converted += 1
        return True

    convert_to_float8_training(
        model, config=Float8LinearConfig.from_recipe_name(mode), module_filter_fn=module_filter_fn
    )
    return converted


def _fp8_training_restore(model: Any) -> int:
    """Restore every ``torchao.float8.Float8Linear`` in ``model`` back to a plain ``nn.Linear``."""
    if model is None:
        return 0
    import torch
    from torchao.float8.float8_linear import Float8Linear

    targets = [
        (name, module) for name, module in model.named_modules() if isinstance(module, Float8Linear)
    ]
    for name, module in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        weight = module.weight
        if hasattr(weight, "_tensor"):
            weight = torch.nn.Parameter(weight._tensor.detach(), requires_grad=weight.requires_grad)
        with torch.device("meta"):
            plain = torch.nn.Linear(module.in_features, module.out_features, bias=False)
        plain.weight = weight
        plain.bias = module.bias
        setattr(parent, child_name, plain)
    return len(targets)


def _spend_limit_is_distributed() -> bool:
    if "torch" not in sys.modules:
        return False
    try:
        import torch.distributed as dist
    except ImportError:
        return False
    return bool(dist.is_available() and dist.is_initialized())


def _spend_limit_sync_stop(local_stop: bool) -> bool:
    if not _spend_limit_is_distributed():
        return local_stop
    import torch
    import torch.distributed as dist

    backend = ""
    try:
        backend = str(dist.get_backend() or "").lower()
    except Exception as exc:
        logger.debug("Distributed backend lookup fallback: %s", exc)
        backend = ""
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if (backend == "nccl" and torch.cuda.is_available())
        else torch.device("cpu")
    )
    flag = torch.tensor([1 if local_stop else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(int(flag.item()) > 0)


def _spend_limit_callback(ledger: Any, *, num_processes: int = 1) -> Any:
    """Build a ``TrainerCallback`` metering elapsed GPU seconds against ``ledger``."""
    base_cls: type = object
    if "transformers" in sys.modules:
        try:
            from transformers import TrainerCallback

            base_cls = TrainerCallback
        except (ImportError, ValueError):
            base_cls = object

    def _init(self: Any, spend_ledger: Any, *, world_size: int = 1) -> None:
        self.ledger = spend_ledger
        self.world_size = max(1, int(world_size))
        self._last_ts: float | None = None
        self._last_step_s: float = 0.0

    def _should_stop_before_next(self: Any, step_dt: float = 0.0, *, is_zero: bool = True) -> bool:
        max_cost = getattr(self.ledger, "max_cost_usd", None)
        if max_cost is None:
            return False
        if self.ledger.stopped_budget:
            return True
        if not is_zero and _spend_limit_is_distributed():
            return False
        gpu_rate = getattr(self.ledger, "gpu_hourly_usd", None) or 0.0
        next_step_usd = (max(0.0, step_dt) * self.world_size / 3600.0) * float(gpu_rate)
        if self.ledger.total_usd + next_step_usd >= float(max_cost) - 1e-12:
            self.ledger.mark_stopped_budget()
            return True
        return False

    def _record_elapsed(self: Any, state: Any, *, is_step_boundary: bool) -> float:
        now = time.monotonic()
        if self._last_ts is None:
            self._last_ts = now
            return 0.0
        dt = max(0.0, now - self._last_ts)
        self._last_ts = now
        if is_step_boundary and dt > 0.0:
            self._last_step_s = dt
        if getattr(state, "is_world_process_zero", True) and dt > 0.0:
            self.ledger.record_gpu_seconds(dt * self.world_size, raise_on_exceed=False)
        return dt

    def on_train_begin(self: Any, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._last_ts = time.monotonic()
        local_stop = self._should_stop_before_next(
            0.0, is_zero=getattr(state, "is_world_process_zero", True)
        )
        if _spend_limit_sync_stop(local_stop):
            control.should_training_stop = True
        return control

    def on_step_end(self: Any, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        dt = self._record_elapsed(state, is_step_boundary=True)
        local_stop = self._should_stop_before_next(
            dt or self._last_step_s, is_zero=getattr(state, "is_world_process_zero", True)
        )
        if _spend_limit_sync_stop(local_stop):
            control.should_training_stop = True
        return control

    def on_log(self: Any, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if _spend_limit_is_distributed():
            return control
        self._record_elapsed(state, is_step_boundary=False)
        if self._should_stop_before_next(self._last_step_s):
            control.should_training_stop = True
        return control

    callback_cls = type(
        "SpendLimitTrainerCallback",
        (base_cls,),
        {
            "__init__": _init,
            "_should_stop_before_next": _should_stop_before_next,
            "_record_elapsed": _record_elapsed,
            "on_train_begin": on_train_begin,
            "on_step_end": on_step_end,
            "on_log": on_log,
        },
    )
    return callback_cls(ledger, world_size=num_processes)


def _fp8_restore_callback() -> Any:
    """Restore ``Float8Linear`` modules to plain ``nn.Linear`` at ``on_train_end``."""
    from transformers import TrainerCallback

    class _FP8TrainingRestore(TrainerCallback):
        def on_train_end(self, args, state, control, model=None, **kwargs):
            _fp8_training_restore(model)
            return control

    return _FP8TrainingRestore()


def _loaded_router_config(model: Any) -> Callable[[Any], None]:
    """Preserve the model's loaded MoE router config across TRL SFTTrainer mutations."""
    from transformers import TrainerCallback

    text = model.config.get_text_config()
    switch = "output_router_logits"
    loaded = {k: getattr(text, k) for k in (switch, "router_aux_loss_coef") if hasattr(text, k)}

    class _LoadedRouterConfig(TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            for key, value in loaded.items():
                setattr(text, key, value)
            return control

    def keep(trainer: Any) -> None:
        if switch in loaded and not loaded[switch]:
            setattr(text, switch, loaded[switch])
        trainer.add_callback(_LoadedRouterConfig())

    return keep
