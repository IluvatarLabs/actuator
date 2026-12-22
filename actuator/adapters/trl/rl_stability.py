"""Model-agnostic RL training stability primitives for dense and MoE architectures.

Provides modular, opt-in building blocks with zero top-level PyTorch imports:

- :func:`make_cache_salt` / :func:`apply_cache_salt`: version-scoped ``cache_salt`` injection
  for asynchronous vLLM rollout payloads to invalidate stale prefix caches after weight sync.
- :func:`is_moe_router_name` / :func:`is_excluded_lora_target_name`: canonical structural
  predicates shared with :mod:`actuator.recipes.memory` excluding ``shared_expert_gate``,
  sparse-attention ``indexer`` projections, multi-token-prediction (``mtp``) heads, and MoE
  routers while preserving dense SwiGLU projections such as ``gate_proj`` and ``gate_up_proj``.
- :func:`is_moe_model`: model-agnostic structural MoE trait discovery across configs and live
  modules.
- :func:`freeze_moe_routers`: structurally freezes MoE router parameters (clean no-op on dense
  models).
- :func:`install_fp32_router_guard`: runs each MoE router module that routes in its own
  forward (transformers' ``TopKRouter``: projection, softmax and top-k) in FP32 under BF16/FP16
  autocast, so experts are chosen from FP32 scores; floating-point outputs return in the
  input's dtype. A bare ``nn.Linear`` gate is left alone (its caller routes). Returns removable
  handles (clean no-op on dense models).
- :func:`compute_rollout_drift_and_veto`: computes raw rollout-vs-trainer log-probability drift
  diagnostics (non-negative k3 KL, signed mean diff, absolute mean/max mismatch, pre-rejection
  token count, and veto counts) and vetoes sequences containing catastrophic off-policy tokens.
- :class:`MergeAwareBF16LoraContext` / :func:`install_lora_merge_aware_bf16`: opt-in
  merge-aware BF16 LoRA forward wrapper using a straight-through estimator so forward outputs
  match BF16-merged inference weights without mutating frozen base weights.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

from actuator.recipes.memory import is_excluded_lora_target_name, is_moe_router_name

logger = logging.getLogger(__name__)

__all__ = [
    "MergeAwareBF16LoraContext",
    "apply_cache_salt",
    "compute_rollout_drift_and_veto",
    "freeze_moe_routers",
    "install_fp32_router_guard",
    "install_lora_merge_aware_bf16",
    "is_excluded_lora_target_name",
    "is_moe_model",
    "is_moe_router_name",
    "make_cache_salt",
]

_EXPERT_COUNT_KEYS = (
    "num_local_experts",
    "num_experts",
    "n_routed_experts",
    "moe_num_experts",
)
_TEXT_CONFIG_KEYS = ("text_config", "decoder", "generator")
_EXPERT_CHILD_KEYS = ("experts", "routed_experts")
_ROUTER_CHILD_KEYS = ("gate", "router", "moe_router", "expert_router")
_MERGE_AWARE_ATTR = "_actuator_merge_aware_bf16"
_FP32_GUARD_ATTR = "_actuator_fp32_router_guard"

_MERGE_AWARE_FN: Any = None


def make_cache_salt(run_id: str, policy_version: int) -> str:
    """Build a deterministic vLLM ``cache_salt`` scoped to ``run_id`` and ``policy_version``."""
    if (
        isinstance(policy_version, bool)
        or not isinstance(policy_version, int)
        or policy_version < 0
    ):
        raise ValueError(f"policy_version must be a non-negative integer, got {policy_version!r}")
    clean_run_id = str(run_id).strip() if run_id is not None else ""
    if not clean_run_id:
        clean_run_id = "run"
    return f"{clean_run_id}:v{policy_version}"


def apply_cache_salt(
    payload: Mapping[str, Any],
    *,
    run_id: str,
    policy_version: int,
) -> dict[str, Any]:
    """Return a shallow copy of ``payload`` with a version-scoped ``cache_salt`` injected."""
    out = dict(payload)
    out["cache_salt"] = make_cache_salt(run_id, policy_version)
    return out


def _config_parts(model_or_config: Any) -> list[Any]:
    """Return config objects/mappings to inspect (top-level plus nested text/decoder configs)."""
    root = getattr(model_or_config, "config", None)
    if root is None:
        root = model_or_config
    parts: list[Any] = []
    if root is not None:
        parts.append(root)
        for key in _TEXT_CONFIG_KEYS:
            sub = root.get(key) if isinstance(root, Mapping) else getattr(root, key, None)
            if sub is not None:
                parts.append(sub)
    return parts


def _extract_expert_count(model_or_config: Any) -> int | None:
    """Return the routed expert count (> 1) from config traits, or ``None`` if absent."""
    for part in _config_parts(model_or_config):
        for key in _EXPERT_COUNT_KEYS:
            val = part.get(key) if isinstance(part, Mapping) else getattr(part, key, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return val
    return None


def _is_moe_container(module: Any) -> bool:
    """Return True when ``module`` owns both an experts submodule and a router submodule."""
    children = getattr(module, "_modules", None)
    if not isinstance(children, dict):
        return False
    has_experts = any(children.get(k) is not None for k in _EXPERT_CHILD_KEYS)
    has_router = any(children.get(k) is not None for k in _ROUTER_CHILD_KEYS)
    return has_experts and has_router


def is_moe_model(model_or_config: Any) -> bool:
    """Return True when ``model_or_config`` structurally represents a Mixture-of-Experts model.

    Checks standard Hugging Face config traits (``num_local_experts > 1``, ``num_experts > 1``,
    ``n_routed_experts > 1``, ``moe_num_experts > 1`` across top-level and nested text configs)
    and, when given a module, discovers MoE containers or router submodules structurally.
    """
    if _extract_expert_count(model_or_config) is not None:
        return True
    named_modules = getattr(model_or_config, "named_modules", None)
    if callable(named_modules):
        for name, mod in named_modules():
            if _is_moe_container(mod):
                return True
            if name and is_moe_router_name(name):
                return True
    return False


def _discover_moe_routers(model: Any, *, linear_only: bool) -> list[tuple[str, Any]]:
    """Structurally locate MoE router modules in ``model``, sorted by module name."""
    if not is_moe_model(model):
        return []

    import torch

    expert_count = _extract_expert_count(model)
    moe_containers: set[str] = set()
    all_modules: list[tuple[str, Any]] = list(model.named_modules())
    for name, mod in all_modules:
        if _is_moe_container(mod):
            moe_containers.add(name)

    def _inside_moe_container(mod_name: str) -> bool:
        return any(
            (not prefix) or mod_name == prefix or mod_name.startswith(f"{prefix}.")
            for prefix in moe_containers
        )

    routers: list[tuple[str, Any]] = []
    for name, mod in all_modules:
        if not name:
            continue
        parent, _, leaf = name.rpartition(".")
        is_container_router = parent in moe_containers and leaf in _ROUTER_CHILD_KEYS
        if not is_moe_router_name(name) and not is_container_router:
            continue
        in_container = _inside_moe_container(name)
        if isinstance(mod, torch.nn.Linear):
            if in_container or (expert_count is not None and mod.out_features == expert_count):
                routers.append((name, mod))
        elif not linear_only:
            # Support custom router modules (e.g. TopKRouter) owning a 2D weight parameter
            # directly without wrapping an nn.Linear child.
            weight = getattr(mod, "weight", None)
            has_linear_child = any(isinstance(child, torch.nn.Linear) for child in mod.children())
            if (
                not has_linear_child
                and isinstance(weight, torch.nn.Parameter)
                and weight.ndim == 2
                and (in_container or expert_count is not None)
                and (expert_count is None or int(weight.shape[0]) == expert_count)
            ):
                routers.append((name, mod))

    routers.sort(key=lambda item: item[0])
    return routers


def freeze_moe_routers(model: Any) -> list[str]:
    """Freeze all structurally discovered MoE router modules in ``model``.

    Sets ``requires_grad_(False)`` on every router parameter without touching dense MLP
    projections such as ``gate_proj``. Returns the sorted list of frozen module names
    (empty list on dense models).
    """
    routers = _discover_moe_routers(model, linear_only=False)
    frozen: list[str] = []
    for name, mod in routers:
        for param in mod.parameters():
            param.requires_grad_(False)
        frozen.append(name)
    return frozen


class _RestoreForwardHandle:
    """Removable handle restoring a module's original ``forward`` method."""

    def __init__(self, module: Any, had_attr: bool, saved_attr: Any) -> None:
        self._module = module
        self._had_attr = had_attr
        self._saved_attr = saved_attr
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        if self._had_attr:
            self._module.__dict__["forward"] = self._saved_attr
        else:
            self._module.__dict__.pop("forward", None)


def _autocast_device_type(tensor: Any) -> str:
    dev_type = getattr(getattr(tensor, "device", None), "type", "cpu")
    return dev_type if dev_type in ("cuda", "cpu", "xpu", "mps") else "cpu"


def _cast_floating_output(value: Any, target_dtype: Any, torch_mod: Any) -> Any:
    """Cast floating-point tensors in ``value`` (tensor/tuple/list) back to ``target_dtype``."""
    if isinstance(value, torch_mod.Tensor):
        return value.to(target_dtype) if value.is_floating_point() else value
    if isinstance(value, tuple):
        casted = (_cast_floating_output(item, target_dtype, torch_mod) for item in value)
        if hasattr(value, "_fields"):
            return type(value)(*casted)
        return tuple(casted)
    if isinstance(value, list):
        return [_cast_floating_output(item, target_dtype, torch_mod) for item in value]
    return value


def install_fp32_router_guard(model: Any) -> tuple[list[str], list[Any]]:
    """Run each MoE router module that routes in its own forward in FP32 under autocast.

    transformers' MoE families route through a ``TopKRouter`` module whose forward projects the
    hidden states, softmaxes and takes the top-k (Qwen3-MoE ``Qwen3MoeTopKRouter``): run there
    with autocast off and its weight read in ``torch.float32``, the experts are picked from FP32
    scores, not from BF16-rounded logits; floating-point outputs return in the input's dtype,
    integer indices and tuple structure untouched. A router that is a bare ``nn.Linear`` is not
    wrapped: its caller does the routing, and an FP32 projection cast back to the caller's dtype
    equals the BF16 GEMM's own FP32-accumulated result, so the guard would change nothing.
    Returns ``(guarded_module_names, removable_handles)``; ``([], [])`` on dense models.
    """
    routers = _discover_moe_routers(model, linear_only=False)
    if not routers:
        return [], []

    import torch

    guarded: list[str] = []
    handles: list[Any] = []
    for name, mod in routers:
        weight = getattr(mod, "weight", None)
        if weight is None or not weight.is_floating_point() or isinstance(mod, torch.nn.Linear):
            continue
        if getattr(mod.forward, _FP32_GUARD_ATTR, False):
            continue
        had_attr = "forward" in mod.__dict__
        saved_attr = mod.__dict__.get("forward")
        orig_forward = mod.forward

        def _fp32_router_forward(
            x: Any,
            *args: Any,
            _mod: Any = mod,
            _orig: Any = orig_forward,
            **kwargs: Any,
        ) -> Any:
            if not isinstance(x, torch.Tensor) or not x.is_floating_point():
                return _orig(x, *args, **kwargs)
            orig_dtype = x.dtype
            dev_type = _autocast_device_type(x)
            saved_params: list[tuple[str, Any]] = []
            params = getattr(_mod, "_parameters", None)
            try:
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    if isinstance(params, dict):
                        for p_name in ("weight", "bias"):
                            p = params.get(p_name)
                            if (
                                isinstance(p, torch.Tensor)
                                and p.is_floating_point()
                                and p.dtype != torch.float32
                            ):
                                saved_params.append((p_name, p))
                                params[p_name] = p.float()
                    out = _orig(x.float(), *args, **kwargs)
            finally:
                if isinstance(params, dict):
                    for p_name, p in saved_params:
                        params[p_name] = p
            return _cast_floating_output(out, orig_dtype, torch)

        setattr(_fp32_router_forward, _FP32_GUARD_ATTR, True)
        mod.forward = _fp32_router_forward
        guarded.append(name)
        handles.append(_RestoreForwardHandle(mod, had_attr, saved_attr))
    return guarded, handles


def compute_rollout_drift_and_veto(
    trainer_logps: Any,
    rollout_logps: Any,
    completion_mask: Any,
    *,
    veto_threshold: float = 1e-4,
) -> tuple[Any, dict[str, float]]:
    """Compute raw rollout-vs-trainer drift diagnostics and catastrophic-token sequence veto.

    Any sequence containing a valid completion token whose importance ratio
    ``exp(trainer_logp - rollout_logp)`` falls below ``veto_threshold`` (or whose active
    log-probability is non-finite) is vetoed (``keep = 0.0``). Empty or all-masked inputs
    return finite float diagnostics without NaN crashes.

    Returns:
        ``(sequence_keep_mask, metrics_dict)`` where ``sequence_keep_mask`` has shape ``(B,)``
        (or scalar for 1D inputs) with values ``1.0`` (keep) / ``0.0`` (veto), and
        ``metrics_dict`` reports ``kl_sample_train``, ``logp_diff_mean``, ``mismatch_mean``,
        ``mismatch_max``, ``pre_rs_token_count``, ``veto_seq_count``, and
        ``veto_seq_fraction``.
    """
    if (
        isinstance(veto_threshold, bool)
        or not isinstance(veto_threshold, (int, float))
        or not math.isfinite(float(veto_threshold))
        or float(veto_threshold) < 0.0
    ):
        raise ValueError(f"veto_threshold must be a finite float >= 0, got {veto_threshold!r}")

    import torch

    squeeze_1d = trainer_logps.ndim == 1
    if squeeze_1d:
        t_in = trainer_logps.unsqueeze(0)
        r_in = rollout_logps.unsqueeze(0)
        m_in = completion_mask.unsqueeze(0)
    else:
        t_in = trainer_logps
        r_in = rollout_logps
        m_in = completion_mask

    t_lp = t_in.detach().float()
    r_lp = r_in.detach().float()
    mask = m_in.detach().bool()

    batch_size = int(t_lp.shape[0])

    finite_pair = torch.isfinite(t_lp) & torch.isfinite(r_lp)
    valid = mask & finite_pair
    safe_diff = torch.where(valid, t_lp - r_lp, torch.zeros_like(t_lp))

    threshold = float(veto_threshold)
    if threshold > 0.0:
        log_veto = math.log(threshold)
        catastrophic = mask & (~finite_pair | (safe_diff < log_veto))
    else:
        catastrophic = mask & ~finite_pair

    if t_lp.numel() == 0:
        seq_vetoed = torch.zeros((batch_size,), dtype=torch.bool, device=t_lp.device)
    else:
        seq_vetoed = catastrophic.reshape(batch_size, -1).any(dim=-1)

    keep_dtype = trainer_logps.dtype if trainer_logps.is_floating_point() else torch.float32
    sequence_keep_mask = (~seq_vetoed).to(dtype=keep_dtype, device=trainer_logps.device)
    if squeeze_1d:
        sequence_keep_mask = sequence_keep_mask.squeeze(0)

    # Every statistic stays on the device and is read back in one transfer (one host sync per
    # call, not one per number); masked sums over the valid tokens, zero where there are none.
    zero = t_lp.new_zeros(())
    counted = valid.sum().clamp(min=1).float()
    d = safe_diff.clamp(-20.0, 20.0)
    k3 = torch.where(valid, (torch.expm1(d) - d).clamp_min(0.0), torch.zeros_like(d))
    gaps = safe_diff.abs()
    vetoed = seq_vetoed.float()
    names = (
        "kl_sample_train",
        "logp_diff_mean",
        "mismatch_mean",
        "mismatch_max",
        "pre_rs_token_count",
        "veto_seq_count",
        "veto_seq_fraction",
    )
    stats = torch.stack(
        [
            k3.sum() / counted,
            safe_diff.sum() / counted,
            gaps.sum() / counted,
            gaps.amax() if gaps.numel() else zero,
            mask.sum().float(),
            vetoed.sum() if batch_size > 0 else zero,
            vetoed.mean() if batch_size > 0 else zero,
        ]
    ).tolist()
    return sequence_keep_mask, dict(zip(names, (float(value) for value in stats), strict=True))


def _get_merge_aware_bf16_linear_fn() -> Any:
    """Lazily construct the custom autograd function for merge-aware BF16 LoRA."""
    global _MERGE_AWARE_FN
    if _MERGE_AWARE_FN is not None:
        return _MERGE_AWARE_FN

    import torch

    class _MergeAwareBF16LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            base_weight: Any,
            base_bias: Any,
            lora_a_weight: Any,
            lora_b_weight: Any,
            scale: float,
        ) -> Any:
            ctx.scale = float(scale)
            ctx.orig_dtype = x.dtype
            ctx.save_for_backward(x, base_weight, base_bias, lora_a_weight, lora_b_weight)
            dev_type = _autocast_device_type(base_weight)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                delta_bf16 = ((lora_b_weight.float() @ lora_a_weight.float()) * ctx.scale).to(
                    torch.bfloat16
                )
                w_eff = (base_weight.to(torch.bfloat16) + delta_bf16).to(torch.bfloat16)
                bias_bf16 = base_bias.to(torch.bfloat16) if base_bias is not None else None
                out = torch.nn.functional.linear(x.to(torch.bfloat16), w_eff, bias_bf16)
            return out.to(ctx.orig_dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
            x, base_weight, base_bias, lora_a_weight, lora_b_weight = ctx.saved_tensors
            scale = ctx.scale
            orig_dtype = ctx.orig_dtype
            dev_type = _autocast_device_type(base_weight)

            grad_x = grad_base_w = grad_base_b = grad_a = grad_b = None
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                x_2d = x.reshape(-1, x.shape[-1])
                dy_2d = grad_output.reshape(-1, grad_output.shape[-1])

                if ctx.needs_input_grad[0]:
                    delta_bf16 = ((lora_b_weight.float() @ lora_a_weight.float()) * scale).to(
                        torch.bfloat16
                    )
                    w_eff = (base_weight.to(torch.bfloat16) + delta_bf16).to(torch.bfloat16)
                    grad_x = (dy_2d.to(torch.bfloat16) @ w_eff).to(orig_dtype).reshape(x.shape)

                if ctx.needs_input_grad[1]:
                    grad_base_w = (dy_2d.float().t() @ x_2d.float()).to(base_weight.dtype)

                if base_bias is not None and ctx.needs_input_grad[2]:
                    grad_base_b = dy_2d.float().sum(dim=0).to(base_bias.dtype)

                if ctx.needs_input_grad[3]:
                    # STE: dL/dA = scale * (dY @ B)^T @ X without materializing [out, in].
                    dy_b = dy_2d.float() @ lora_b_weight.float()
                    grad_a = (scale * (dy_b.t() @ x_2d.float())).to(lora_a_weight.dtype)

                if ctx.needs_input_grad[4]:
                    # STE: dL/dB = scale * dY^T @ (X @ A^T) without materializing [out, in].
                    x_a = x_2d.float() @ lora_a_weight.float().t()
                    grad_b = (scale * (dy_2d.float().t() @ x_a)).to(lora_b_weight.dtype)

            return grad_x, grad_base_w, grad_base_b, grad_a, grad_b, None

    _MERGE_AWARE_FN = _MergeAwareBF16LinearFn
    return _MERGE_AWARE_FN


def _active_lora_adapters(module: Any) -> list[str]:
    """Return active adapter names on a PEFT LoRA module."""
    active = getattr(module, "active_adapters", None)
    if active is None:
        single = getattr(module, "active_adapter", None)
        if isinstance(single, str):
            active = [single]
        elif isinstance(single, (list, tuple)):
            active = list(single)
        else:
            active = list(getattr(module, "lora_A", {}).keys())
    return [str(name) for name in active]


def _is_lora_linear_module(module: Any, torch_mod: Any) -> bool:
    """Structurally identify a PEFT-style LoRA linear wrapper without importing ``peft``."""
    base = getattr(module, "base_layer", None)
    lora_a = getattr(module, "lora_A", None)
    lora_b = getattr(module, "lora_B", None)
    scaling = getattr(module, "scaling", None)
    if base is None or not isinstance(scaling, Mapping):
        return False
    if not isinstance(lora_a, (torch_mod.nn.ModuleDict, Mapping)) or len(lora_a) == 0:
        return False
    if not isinstance(lora_b, (torch_mod.nn.ModuleDict, Mapping)) or len(lora_b) == 0:
        return False
    return hasattr(base, "weight")


def _adapter_supported_for_merge_aware(module: Any, adapter: str, torch_mod: Any) -> bool:
    lora_a = module.lora_A.get(adapter) if hasattr(module.lora_A, "get") else module.lora_A[adapter]
    lora_b = module.lora_B.get(adapter) if hasattr(module.lora_B, "get") else module.lora_B[adapter]
    scale = module.scaling.get(adapter)
    if lora_a is None or lora_b is None:
        return False
    if not isinstance(lora_a, torch_mod.nn.Linear) or not isinstance(lora_b, torch_mod.nn.Linear):
        return False
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        return False
    if getattr(module, "fan_in_fan_out", False):
        return False
    if (getattr(module, "use_dora", None) or {}).get(adapter, False):
        return False
    if (getattr(module, "lora_bias", None) or {}).get(adapter, False):
        return False
    if adapter in (getattr(module, "lora_variant", None) or {}):
        return False
    if module.training:
        dropouts = getattr(module, "lora_dropout", None)
        dropout = dropouts[adapter] if dropouts is not None and adapter in dropouts else None
        if getattr(dropout, "p", 0.0) > 0.0:
            return False
    return True


class MergeAwareBF16LoraContext:
    """Manage merge-aware BF16 LoRA forward wrappers on a PEFT model.

    Can be used either as a context manager (``with MergeAwareBF16LoraContext(model) as ctx:``)
    or as a standalone handle via :func:`install_lora_merge_aware_bf16` and :meth:`remove`.
    """

    def __init__(self, model: Any, *, install_immediately: bool = False) -> None:
        self._model = model
        self._saved: list[tuple[str, Any, bool, Any]] = []
        self._installed = False
        if install_immediately:
            self.install()

    @property
    def wrapped_modules(self) -> list[str]:
        """Sorted list of adapted LoRA module names currently wrapped."""
        return [name for name, _, _, _ in self._saved]

    def install(self) -> MergeAwareBF16LoraContext:
        """Install merge-aware BF16 forward wrappers on all compatible LoRA linear layers."""
        if self._installed:
            return self

        import torch

        merge_fn = _get_merge_aware_bf16_linear_fn()
        candidates: list[tuple[str, Any]] = []
        for name, mod in self._model.named_modules():
            if not _is_lora_linear_module(mod, torch):
                continue
            if getattr(mod, _MERGE_AWARE_ATTR, False):
                continue
            base = mod.base_layer
            weight = getattr(base, "weight", None)
            if (
                hasattr(base, "quant_state")
                or weight is None
                or not isinstance(weight, torch.Tensor)
                or not weight.is_floating_point()
                or not isinstance(base, torch.nn.Linear)
            ):
                raise ValueError(
                    f"lora_merge_aware='bf16' requires 16-bit/32-bit floating-point base weights "
                    f"(found incompatible base_layer on {name!r})"
                )
            candidates.append((name, mod))

        candidates.sort(key=lambda item: item[0])
        for name, mod in candidates:
            had_attr = "forward" in mod.__dict__
            saved_attr = mod.__dict__.get("forward")
            orig_forward = mod.forward

            def _merge_aware_forward(
                x: Any,
                *args: Any,
                _mod: Any = mod,
                _orig: Any = orig_forward,
                _fn: Any = merge_fn,
                **kwargs: Any,
            ) -> Any:
                if (
                    args
                    or kwargs
                    or not isinstance(x, torch.Tensor)
                    or getattr(_mod, "disable_adapters", False)
                    or getattr(_mod, "merged", False)
                    or bool(getattr(_mod, "merged_adapters", None))
                ):
                    return _orig(x, *args, **kwargs)
                active = [
                    adapter
                    for adapter in _active_lora_adapters(_mod)
                    if adapter in _mod.lora_A and adapter in _mod.lora_B
                ]
                if not active or not all(
                    _adapter_supported_for_merge_aware(_mod, adapter, torch) for adapter in active
                ):
                    return _orig(x, *args, **kwargs)

                base = _mod.base_layer
                if len(active) == 1:
                    adapter = active[0]
                    return _fn.apply(
                        x,
                        base.weight,
                        base.bias,
                        _mod.lora_A[adapter].weight,
                        _mod.lora_B[adapter].weight,
                        float(_mod.scaling[adapter]),
                    )

                # Multi-adapter fallback using explicit STE over combined delta weight.
                orig_dtype = x.dtype
                dev_type = _autocast_device_type(base.weight)
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    delta_total = None
                    for adapter in active:
                        a_w = _mod.lora_A[adapter].weight.float()
                        b_w = _mod.lora_B[adapter].weight.float()
                        contrib = (b_w @ a_w) * float(_mod.scaling[adapter])
                        delta_total = contrib if delta_total is None else delta_total + contrib
                    w_fp = base.weight.float() + delta_total
                    w_eff_bf16 = (
                        base.weight.to(torch.bfloat16) + delta_total.to(torch.bfloat16)
                    ).to(torch.bfloat16)
                    w_ste = w_fp + (w_eff_bf16.float() - w_fp).detach()
                    bias_bf16 = base.bias.to(torch.bfloat16) if base.bias is not None else None
                    out = torch.nn.functional.linear(
                        x.to(torch.bfloat16), w_ste.to(torch.bfloat16), bias_bf16
                    )
                return out.to(orig_dtype)

            mod.forward = _merge_aware_forward
            setattr(mod, _MERGE_AWARE_ATTR, True)
            self._saved.append((name, mod, had_attr, saved_attr))

        self._installed = True
        return self

    def remove(self) -> None:
        """Restore original ``forward`` methods and remove merge-aware markers."""
        if not self._installed:
            return
        for _name, mod, had_attr, saved_attr in self._saved:
            if had_attr:
                mod.__dict__["forward"] = saved_attr
            else:
                mod.__dict__.pop("forward", None)
            if hasattr(mod, _MERGE_AWARE_ATTR):
                delattr(mod, _MERGE_AWARE_ATTR)
        self._saved.clear()
        self._installed = False

    def __enter__(self) -> MergeAwareBF16LoraContext:
        return self.install()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.remove()


def install_lora_merge_aware_bf16(model: Any) -> MergeAwareBF16LoraContext:
    """Install merge-aware BF16 LoRA wrappers on ``model`` and return a removable handle."""
    return MergeAwareBF16LoraContext(model, install_immediately=True)
