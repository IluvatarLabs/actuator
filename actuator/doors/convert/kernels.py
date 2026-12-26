"""Bind and verify Qwen3.5 Gated DeltaNet kernels (``fla``, ``causal_conv1d``) before model load."""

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

CONVOLUTION_COST = (
    "measured on one RTX 3090: a conversion trained 12% faster with the kernel installed, 4,969 "
    "against 4,437 tokens a second"
)


def _reachable(fn: Any) -> list[Any]:
    out = []
    stack = [fn]
    seen = set()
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
    for f in _reachable(fn):
        module = getattr(f, "__module__", "") or ""
        if module.split(".")[0] in _FAST_PACKAGES:
            return f"{module}.{f.__qualname__}"
    return "torch"


def report() -> dict[str, str]:
    """Report which implementation the imported Qwen3.5 module holds for each kernel."""
    module = importlib.import_module(MODULE)
    return {key: _implementation(getattr(module, name, None)) for key, name in _NAMES.items()}


def _kernel_code(fn: Any) -> Any:
    for f in _reachable(fn):
        if (getattr(f, "__module__", "") or "").split(".")[0] in _FAST_PACKAGES:
            return f.__code__
    return None


def _import_fla() -> str | None:
    if importlib.util.find_spec("fla") is None:
        return None
    try:
        rule = importlib.import_module("fla.ops.gated_delta_rule")
    except Exception as why:
        return f"{type(why).__name__}: {why}"[:300]
    if not hasattr(rule, "recurrent_gated_delta_rule") and hasattr(
        rule, "fused_recurrent_gated_delta_rule"
    ):
        rule.recurrent_gated_delta_rule = rule.fused_recurrent_gated_delta_rule
    return ""


def _import_convolution() -> str | None:
    if importlib.util.find_spec("causal_conv1d") is None:
        return None
    try:
        importlib.import_module("causal_conv1d")
    except Exception as why:
        return f"{type(why).__name__}: {why}"[:300]
    return ""


def _called(device: torch.device, dtype: torch.dtype) -> dict[str, bool]:
    """Run a 2-layer Qwen3.5 generation on CUDA under ``sys.setprofile`` to prove kernel dispatch."""
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    module = importlib.import_module(MODULE)
    codes: dict[Any, str] = {}
    for key, name in _NAMES.items():
        code = _kernel_code(getattr(module, name, None))
        if code is not None:
            codes[code] = key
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


def sentence(bound: dict[str, Any]) -> str:
    """Summarize the bound kernels in plain words for the run banner."""
    held = bound.get("kernels") or {}
    called = bound.get("called") or {}

    def one(key: str, what: str) -> str:
        found = held.get(key, "torch")
        if found != "torch":
            seen = (
                "; seen running in a test generation"
                if called.get(key)
                else ("; NOT seen running in a test generation" if called else "")
            )
            return f"{what}: {found.split('.')[0]} ({found}){seen}"
        if key in ("conv", "conv_update"):
            if bound.get("causal_conv1d_error"):
                return (
                    f"{what}: transformers' own PyTorch rule, as causal-conv1d is installed but "
                    f"did not load ({bound['causal_conv1d_error']})"
                )
            if bound.get("causal_conv1d_installed"):
                return (
                    f"{what}: transformers' own PyTorch rule, though causal-conv1d is installed "
                    "(this Python loaded the model's code before it could bind the convolution)"
                )
            return (
                f"{what}: transformers' own PyTorch rule, as causal-conv1d is not installed "
                f"({CONVOLUTION_COST}; installing it for this PyTorch, pip install causal-conv1d, "
                "which builds it, does that here)"
            )
        if bound.get("fla_error"):
            return (
                f"{what}: transformers' own PyTorch rule, as flash-linear-attention is installed "
                f"but did not load ({bound['fla_error']})"
            )
        return f"{what}: transformers' own PyTorch rule (several times slower than fla's)"

    parts = [one("chunk", "prefill rule"), one("recurrent", "one-token rule")]
    if held.get("conv_update") == held.get("conv"):
        parts.append(one("conv", "convolution and its one-token step"))
    else:
        parts += [one("conv", "convolution"), one("conv_update", "one-token convolution")]
    return "; ".join(parts)


def bind(device: str | torch.device, *, dtype: torch.dtype | None = None) -> dict[str, Any]:
    """Bind fast linear-attention/conv kernels before Qwen3.5 import and verify dispatch on CUDA."""
    already = MODULE in sys.modules
    fla_problem = _import_fla()
    conv_problem = _import_convolution()
    held = report()
    fla_installed = fla_problem is not None
    conv_installed = conv_problem is not None
    dev_str = str(device)
    dev_type = dev_str.split(":", 1)[0] if isinstance(device, str) else device.type
    out: dict[str, Any] = {
        "device": dev_str,
        "fla_installed": fla_installed,
        "causal_conv1d_installed": conv_installed,
        "kernels": held,
        "called": None,
    }
    if fla_problem:
        out["fla_error"] = fla_problem
    if conv_problem:
        out["causal_conv1d_error"] = conv_problem
    if dev_type != "cuda" or not (fla_installed or conv_installed):
        return out
    import torch

    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        return out
    out["device"] = str(dev)
    unbound_fla = [
        k
        for k in ("chunk", "recurrent")
        if fla_installed and not fla_problem and held[k] == "torch"
    ]
    if unbound_fla:
        raise ActuatorDefect(
            "flash-linear-attention is installed and imports, but transformers' Qwen3.5 module "
            f"holds its own PyTorch rule for {' and '.join(unbound_fla)}"
            + (" (the module was imported before fla.ops was)" if already else "")
            + "; a conversion on it would run several times slower. Nothing was trained."
        )
    unbound_conv = [
        k
        for k in ("conv", "conv_update")
        if conv_installed and not conv_problem and held[k] == "torch"
    ]
    if unbound_conv:
        raise ActuatorDefect(
            "causal-conv1d is installed and imports, but transformers' Qwen3.5 module holds its "
            f"own PyTorch rule for {' and '.join(unbound_conv)}"
            + (" (the module was imported before it)" if already else "")
            + "; a conversion on it would train without the faster convolution. Nothing was "
            "trained."
        )
    if not any(v != "torch" for v in held.values()):
        return out
    probe_dtype = (
        dtype
        if dtype is not None
        else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    )
    try:
        called = _called(dev, probe_dtype)
    except Exception as why:
        raise ActuatorRefusal(
            "convert: a test generation with the installed kernels (flash-linear-attention, "
            f"causal-conv1d) failed on this GPU ({type(why).__name__}: {why}). Update them and "
            "Triton, or uninstall the one that fails to convert on transformers' own (several "
            "times slower) rule. Nothing was trained."
        ) from why
    out["called"] = called
    missed = [k for k, hit in called.items() if not hit]
    if missed:
        raise ActuatorDefect(
            "transformers' Qwen3.5 module names fast kernels, but a test generation never entered "
            f"{' or '.join(missed)}; a conversion would run on another rule while saying it runs "
            "the fast one. Nothing was trained."
        )
    return out
