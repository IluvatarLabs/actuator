"""Which kernels a Qwen3.5 Gated DeltaNet layer really runs, made right before any is built.

transformers picks each linear-attention kernel once, when ``models/qwen3_5/modeling_qwen3_5.py``
is first imported: ``use_kernel_func_from_hub_with_fallback`` imports the package (``fla``,
``causal_conv1d``) and walks attributes to the function (transformers 5.15.1
``integrations/hub_kernels.py:764-797``, paths at ``:65-73``). ``fla/__init__.py`` (0.4.2) does
not import ``fla.ops``, so unless ``fla.ops.gated_delta_rule`` was imported first the walk finds
nothing and the pure-PyTorch rule runs, several times slower; and fla names its one-token rule
``fused_recurrent_gated_delta_rule`` where transformers asks for ``recurrent_gated_delta_rule``.

:func:`bind` makes both findable the way ``actuator train`` does (``adapters/loading.py``,
``_original_kernels``: it imports ``fla.ops.gated_delta_rule`` and aliases the recurrent rule),
then reads back what the module holds (:func:`report`). With transformers 5.15.1 and fla 0.4.2 the
binding is what puts fla's kernels in place (without it a forward pass runs the PyTorch rules);
transformers 5.17.0 with fla 0.6.1 (the versions ``uv.lock`` pins) finds both on its own, and the
binding changes nothing (both measured on an RTX 3090, by the kernels a forward pass and a
generation launched).

``causal_conv1d`` is found by transformers where its package imports before this module does
(:func:`_import_convolution`); without it the causal convolution runs the PyTorch rule, at a
measured cost of :data:`CONVOLUTION_COST`.

On CUDA with either package installed, reading the module is not taken on trust: a two-layer
Qwen3.5 model of the module's own classes generates three tokens (its prompt through the chunked
rule and the convolution, each new token through the one-token rule and the one-token
convolution) while the profiler hook records whether the package's functions were entered
(:func:`_called`). A module still holding a PyTorch rule where the package is installed and
imports, or a call that never reaches a kernel the module names, stops the run loudly: a
conversion on it would run at a fraction of the speed while saying otherwise. Where neither
package is installed the module is only reported, and :func:`sentence` says what is missing.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorDefect, ActuatorRefusal

if TYPE_CHECKING:
    import torch

__all__ = ["CONVOLUTION_COST", "MODULE", "bind", "report", "sentence"]

MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"
_NAMES = {
    "chunk": "torch_chunk_gated_delta_rule",
    "recurrent": "torch_recurrent_gated_delta_rule",
    "conv": "causal_conv1d_fn",
    "conv_update": "causal_conv1d_update",
}
_FAST_PACKAGES = ("fla", "causal_conv1d")


def _reachable(fn: Any) -> list[Any]:
    """Every plain function reachable from a module global without leaving its call chain: the
    ``kernels`` library's ``Func`` module (``forward``), transformers' wrapper (its closure holds
    the implementation; ``__wrapped__`` is the PyTorch function it replaced and is not followed),
    and the training fast path's stand-in (``actuator_replaced``)."""
    out, stack, seen = [], [fn], set()
    while stack:
        f = stack.pop()
        if id(f) in seen or f is None:
            continue
        seen.add(id(f))
        replaced = getattr(f, "actuator_replaced", None)
        if replaced is not None:
            stack.append(replaced)
        forward = getattr(f, "forward", None)
        if forward is not None and hasattr(forward, "__func__"):
            stack.append(forward.__func__)
        func = getattr(f, "__func__", f)
        if hasattr(func, "__code__"):
            out.append(func)
        for cell in getattr(func, "__closure__", None) or ():
            try:
                inner = cell.cell_contents
            except ValueError:
                continue
            if callable(inner) and not isinstance(inner, type):
                stack.append(inner)
    return out


def _implementation(fn: Any) -> str:
    """``<module>.<name>`` of the fast kernel a global ends in, or ``torch`` for transformers'
    own PyTorch function."""
    for f in _reachable(fn):
        module = getattr(f, "__module__", "") or ""
        if module.split(".")[0] in _FAST_PACKAGES:
            return f"{module}.{f.__qualname__}"
    return "torch"


def report() -> dict[str, str]:
    """What the imported Qwen3.5 module holds for each kernel (importing it if needed)."""
    module = importlib.import_module(MODULE)
    return {key: _implementation(getattr(module, name, None)) for key, name in _NAMES.items()}


def _kernel_code(fn: Any) -> Any:
    """The code object of the fast-package function a module global ends in (``fla`` or
    ``causal_conv1d``), or ``None``."""
    for f in _reachable(fn):
        if (getattr(f, "__module__", "") or "").split(".")[0] in _FAST_PACKAGES:
            return f.__code__
    return None


def _import_convolution() -> str | None:
    """Import ``causal_conv1d`` before transformers' Qwen3.5 module is, so that module finds its
    convolution. ``None`` where the package is not installed; where it is, an empty string when it
    imported, else why it did not."""
    if importlib.util.find_spec("causal_conv1d") is None:
        return None
    try:
        importlib.import_module("causal_conv1d")
    except Exception as why:  # noqa: BLE001 - any failure of an optional package: the torch rule runs
        return f"{type(why).__name__}: {why}"[:300]
    return ""


def _called(device: torch.device, dtype: torch.dtype) -> dict[str, bool]:
    """Whether a real generation on CUDA enters the fast kernels the module holds: a two-layer
    Qwen3.5 model (one Gated DeltaNet layer at the head size of Qwen3's, one full-attention layer)
    of the module's own classes, on ``device`` in ``dtype``, generates three tokens from a
    64-token prompt, once to compile the kernels and once with a profiler hook
    (``sys.setprofile``) watching for the kernels' code objects: the prompt runs the chunked rule
    and the convolution, each new token the one-token rule and the one-token convolution. Only the
    kernels the module names are reported."""
    import torch

    module = importlib.import_module(MODULE)
    codes = {
        code: key
        for key in _NAMES
        if (code := _kernel_code(getattr(module, _NAMES[key], None))) is not None
    }
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    entered: set[str] = set()

    def watch(frame: Any, event: str, _arg: Any) -> None:
        if event == "call":
            key = codes.get(frame.f_code)
            if key is not None:
                entered.add(key)

    with torch.cuda.device(device):
        ids = torch.arange(1, 65, device=device).unsqueeze(0)

        def generate(model: Any) -> Any:
            return model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=3,
                min_new_tokens=3,
                do_sample=False,
                pad_token_id=0,
            )

        holder = [module.Qwen3_5ForCausalLM(config).to(device, dtype).eval()]
        try:
            with torch.no_grad():
                generate(holder[0])
                previous = sys.getprofile()
                sys.setprofile(watch)
                try:
                    out = generate(holder[0])
                finally:
                    sys.setprofile(previous)
            torch.cuda.synchronize(device)
            if out.shape[1] != ids.shape[1] + 3:
                raise RuntimeError(
                    f"the test generation made {out.shape[1] - ids.shape[1]} of 3 tokens"
                )
        finally:
            holder.clear()
            torch.cuda.empty_cache()
    return {key: key in entered for key in codes.values()}


CONVOLUTION_COST = (
    "measured on one RTX 3090: a conversion trained 12% faster with the kernel installed, 4,969 "
    "against 4,437 tokens a second"
)
"""What the PyTorch convolution costs against ``causal_conv1d``'s kernel, both measured on the same
card (``experiments/convert_verify/measure_conv_share.py``, and the real stage 2 of Qwen3-0.6B
twice, 20 steps each, with and without the package): the PyTorch rule takes 11% to 17% of a prefill
and 14% of a training step, where the kernel takes 2% to 4%; a decoded token is 8% either way,
its cost being the call's overhead. The figures are one card's."""


def sentence(report: dict[str, Any]) -> str:
    """The run's kernels in plain words, for its Kernels line: which rule each step runs, whether a
    test generation was seen entering it, and, where a fast kernel is missing, what runs instead,
    what that costs and what removes it."""
    held, called = report.get("kernels") or {}, report.get("called") or {}

    def one(key: str, what: str) -> str:
        found = held.get(key, "torch")
        if found != "torch":
            if called.get(key):
                seen = "; seen running in a test generation"
            elif called:
                seen = "; NOT seen running in a test generation"
            else:
                seen = ""
            return f"{what}: {found.split('.')[0]} ({found}){seen}"
        if key in ("conv", "conv_update"):
            if report.get("causal_conv1d_error"):
                return (
                    f"{what}: transformers' own PyTorch rule, as causal-conv1d is installed but "
                    f"did not load ({report['causal_conv1d_error']})"
                )
            if report.get("causal_conv1d_installed"):
                return (
                    f"{what}: transformers' own PyTorch rule, though causal-conv1d is installed "
                    f"(this Python loaded the model's code before it could bind the convolution)"
                )
            return (
                f"{what}: transformers' own PyTorch rule, as causal-conv1d is not installed "
                f"({CONVOLUTION_COST}; installing it for this PyTorch, pip install causal-conv1d, "
                f"which builds it, does that here)"
            )
        return f"{what}: transformers' own PyTorch rule (several times slower than fla's)"

    parts = [one("chunk", "prefill rule"), one("recurrent", "one-token rule")]
    if held.get("conv_update") == held.get("conv"):
        parts.append(one("conv", "convolution and its one-token step"))
    else:
        parts += [one("conv", "convolution"), one("conv_update", "one-token convolution")]
    return "; ".join(parts)


def bind(device: str | torch.device, *, dtype: torch.dtype | None = None) -> dict[str, Any]:
    """Make the fast kernels findable before the Qwen3.5 module is imported, then report which ones
    it holds and, on CUDA, prove by a real call (:func:`_called`) that a generation runs them: the
    ``causal_conv1d`` package where it is installed (without it the causal convolution runs
    transformers' own PyTorch rule, which trains a conversion about a tenth slower,
    :data:`CONVOLUTION_COST`), and ``fla`` where it is installed. A module holding a PyTorch rule
    where the package is installed and imports, or a call that does not reach a kernel the module
    names, is a defect (the binding failed); a test call that fails is refused, with the remedy.
    Where neither package is installed, the module is only reported: :func:`sentence` says what is
    missing."""
    already = MODULE in sys.modules
    conv_problem = _import_convolution()
    from actuator.adapters.loading import _original_kernels

    _original_kernels()
    held = report()
    fla_installed = importlib.util.find_spec("fla") is not None
    conv_installed = importlib.util.find_spec("causal_conv1d") is not None
    dev_str = str(device)
    dev_type = dev_str.split(":", 1)[0] if isinstance(device, str) else device.type
    out: dict[str, Any] = {
        "device": dev_str,
        "fla_installed": fla_installed,
        "causal_conv1d_installed": conv_installed,
        "kernels": held,
        "called": None,
    }
    if conv_problem:
        out["causal_conv1d_error"] = conv_problem
    if dev_type != "cuda" or not (fla_installed or conv_installed):
        return out
    import torch

    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        return out
    out["device"] = str(dev)
    probe_dtype = (
        dtype
        if dtype is not None
        else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    )
    unbound = [key for key in ("chunk", "recurrent") if fla_installed and held[key] == "torch"]
    if unbound:
        raise ActuatorDefect(
            "flash-linear-attention is installed but transformers' Qwen3.5 module holds its own "
            f"PyTorch rule for {' and '.join(unbound)}"
            + (" (the module was imported before fla.ops was)" if already else "")
            + "; a conversion on it would run several times slower. Nothing was trained."
        )
    unbound = [
        key
        for key in ("conv", "conv_update")
        if conv_installed and not conv_problem and held[key] == "torch"
    ]
    if unbound:
        raise ActuatorDefect(
            "causal-conv1d is installed and imports, but transformers' Qwen3.5 module holds its "
            f"own PyTorch rule for {' and '.join(unbound)}"
            + (" (the module was imported before it)" if already else "")
            + "; a conversion on it would train without the faster convolution. Nothing was trained."
        )
    try:
        called = _called(dev, probe_dtype)
    except Exception as why:  # noqa: BLE001 - any failure of the kernels on this GPU
        raise ActuatorRefusal(
            f"convert: a test generation with the installed kernels (flash-linear-attention, "
            f"causal-conv1d) failed on this GPU ({type(why).__name__}: {why}). Update them and "
            f"Triton, or uninstall the one that fails to convert on transformers' own (several "
            f"times slower) rule. Nothing was trained."
        ) from why
    out["called"] = called
    missed = [key for key, hit in called.items() if not hit]
    if missed:
        raise ActuatorDefect(
            "transformers' Qwen3.5 module names fast kernels, but a test generation never entered "
            f"{' or '.join(missed)}; a conversion would run on another rule while saying it runs "
            "the fast one. Nothing was trained."
        )
    return out
