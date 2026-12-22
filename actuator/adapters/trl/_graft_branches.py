"""GRAFT parallel MLP branch modules, structural attachment, and algebraic export folding."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn as nn

from actuator.adapters.trl.fastpath.compile import _find_layer_lists
from actuator.errors import ActuatorRefusal

GraftMode = Literal["both", "retain_only", "base_only"]

_MLP_ATTR_NAMES = ("mlp", "feed_forward", "ffn")
_ACT_ATTR_NAMES = ("act_fn", "activation_fn", "act")
_INTERMEDIATE_CONFIG_KEYS = ("intermediate_size", "ffn_dim", "n_inner", "d_ff")


def _resolve_act_fn(mlp: nn.Module) -> Callable[[torch.Tensor], torch.Tensor] | None:
    for attr in _ACT_ATTR_NAMES:
        fn = getattr(mlp, attr, None)
        if callable(fn):
            return fn
    return None


def _require_plain_linears(layer_index: int, pairs: tuple[tuple[str, Any], ...]) -> None:
    for proj_name, proj in pairs:
        if type(proj) is not nn.Linear:
            raise ActuatorRefusal(
                f"GRAFT requires plain unquantized nn.Linear projections on layer "
                f"{layer_index}.{proj_name}, got {type(proj).__name__}.",
                code="unsupported_architecture",
            )


def _inspect_mlp_structure(
    mlp: nn.Module, *, layer_index: int
) -> tuple[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Inspect ``mlp`` structurally by module traits; refuse unsupported layouts loudly."""
    if any(hasattr(mlp, attr) for attr in ("experts", "shared_experts", "gate_up_proj")):
        raise ActuatorRefusal(
            f"GRAFT cannot attach to decoder layer {layer_index} MLP ({type(mlp).__name__}): "
            "MoE / fused gate_up_proj MLPs are not supported by GRAFT branch folding.",
            code="unsupported_architecture",
        )
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if gate is not None and up is not None and down is not None:
        _require_plain_linears(
            layer_index, (("gate_proj", gate), ("up_proj", up), ("down_proj", down))
        )
        if not (
            gate.in_features == up.in_features == down.out_features
            and gate.out_features == up.out_features == down.in_features
        ):
            raise ActuatorRefusal(
                f"GRAFT found inconsistent gated MLP dimensions on layer {layer_index} "
                f"({type(mlp).__name__}): gate={gate.in_features}->{gate.out_features}, "
                f"up={up.in_features}->{up.out_features}, down={down.in_features}->{down.out_features}.",
                code="unsupported_architecture",
            )
        kind = "gated"
    else:
        fc1 = getattr(mlp, "fc1", None)
        fc2 = getattr(mlp, "fc2", None)
        if fc1 is None or fc2 is None:
            raise ActuatorRefusal(
                f"GRAFT does not recognize the MLP structure of layer {layer_index} ({type(mlp).__name__}); "
                "expected gated (gate_proj/up_proj/down_proj) or 2-layer (fc1/fc2) nn.Linear MLP.",
                code="unsupported_architecture",
            )
        _require_plain_linears(layer_index, (("fc1", fc1), ("fc2", fc2)))
        if not (fc1.in_features == fc2.out_features and fc1.out_features == fc2.in_features):
            raise ActuatorRefusal(
                f"GRAFT found inconsistent 2-layer MLP dimensions on layer {layer_index} "
                f"({type(mlp).__name__}): fc1={fc1.in_features}->{fc1.out_features}, "
                f"fc2={fc2.in_features}->{fc2.out_features}.",
                code="unsupported_architecture",
            )
        kind = "two_layer"

    act_fn = _resolve_act_fn(mlp)
    if act_fn is None:
        raise ActuatorRefusal(
            f"GRAFT could not locate a callable activation function on MLP layer {layer_index} "
            f"({type(mlp).__name__}).",
            code="unsupported_architecture",
        )
    return kind, act_fn


class _GatedBranch(nn.Module):
    """Parallel SwiGLU/GeGLU branch of width ``branch_width`` with zero-init down_proj."""

    def __init__(
        self,
        hidden_size: int,
        branch_width: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        gate_bias: bool,
        up_bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            hidden_size, branch_width, bias=gate_bias, device=device, dtype=dtype
        )
        self.up_proj = nn.Linear(
            hidden_size, branch_width, bias=up_bias, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            branch_width, hidden_size, bias=False, device=device, dtype=dtype
        )
        self.act_fn = act_fn
        nn.init.zeros_(self.down_proj.weight)
        for proj in (self.gate_proj, self.up_proj):
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.gate_proj.weight.dtype
        x_in = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        y = self.down_proj(self.act_fn(self.gate_proj(x_in)) * self.up_proj(x_in))
        return y if y.dtype == x.dtype else y.to(dtype=x.dtype)


class _TwoLayerBranch(nn.Module):
    """Parallel 2-layer MLP branch of width ``branch_width`` with zero-init fc2."""

    def __init__(
        self,
        hidden_size: int,
        branch_width: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        fc1_bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, branch_width, bias=fc1_bias, device=device, dtype=dtype)
        self.fc2 = nn.Linear(branch_width, hidden_size, bias=False, device=device, dtype=dtype)
        self.act_fn = act_fn
        nn.init.zeros_(self.fc2.weight)
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.fc1.weight.dtype
        x_in = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        y = self.fc2(self.act_fn(self.fc1(x_in)))
        return y if y.dtype == x.dtype else y.to(dtype=x.dtype)


class GraftMLPWrapper(nn.Module):
    """Wraps a frozen base MLP with parallel trainable ``retain_branch`` and ``forget_branch``."""

    def __init__(
        self,
        base_mlp: nn.Module,
        *,
        kind: Literal["gated", "two_layer"],
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        branch_width: int,
        layer_index: int,
        attr_name: str,
        forget_branch_width: int | None = None,
        branch_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        self.kind = kind
        self.branch_width = int(branch_width)
        self.retain_branch_width = int(branch_width)
        self.forget_branch_width = int(
            forget_branch_width if forget_branch_width is not None else branch_width
        )
        self.layer_index = int(layer_index)
        self.attr_name = attr_name
        self.mode: GraftMode = "both"

        ref_proj = base_mlp.gate_proj if kind == "gated" else base_mlp.fc1
        hidden_size = int(ref_proj.in_features)
        device = ref_proj.weight.device
        base_dtype = ref_proj.weight.dtype
        # Keep fp32 master params when base is fp16 so GradScaler.unscale_() never sees fp16 grads.
        param_dtype = (
            branch_dtype
            if branch_dtype is not None
            else (torch.float32 if base_dtype == torch.float16 else base_dtype)
        )

        def _make_branch(width: int) -> nn.Module:
            if kind == "gated":
                return _GatedBranch(
                    hidden_size,
                    width,
                    act_fn,
                    gate_bias=base_mlp.gate_proj.bias is not None,
                    up_bias=base_mlp.up_proj.bias is not None,
                    device=device,
                    dtype=param_dtype,
                )
            return _TwoLayerBranch(
                hidden_size,
                width,
                act_fn,
                fc1_bias=base_mlp.fc1.bias is not None,
                device=device,
                dtype=param_dtype,
            )

        self.retain_branch: nn.Module = _make_branch(self.retain_branch_width)
        self.forget_branch: nn.Module = _make_branch(self.forget_branch_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_mlp(x)
        if self.mode == "base_only":
            return out
        delta = (
            self.retain_branch(x)
            if self.mode == "retain_only"
            else self.retain_branch(x) + self.forget_branch(x)
        )
        return out + (delta if delta.dtype == out.dtype else delta.to(dtype=out.dtype))


def _iter_graft_wrappers(model: nn.Module) -> list[GraftMLPWrapper]:
    return [m for m in model.modules() if isinstance(m, GraftMLPWrapper)]


def has_graft_branches(model: Any) -> bool:
    """Return ``True`` if ``model`` currently has attached GRAFT MLP wrappers."""
    return isinstance(model, nn.Module) and any(
        isinstance(m, GraftMLPWrapper) for m in model.modules()
    )


def set_graft_mode(model: nn.Module, mode: GraftMode) -> None:
    """Switch every attached :class:`GraftMLPWrapper` to ``both``, ``retain_only``, or ``base_only``."""
    if mode not in ("both", "retain_only", "base_only"):
        raise ValueError(f"Unsupported GRAFT mode {mode!r}")
    for wrapper in _iter_graft_wrappers(model):
        wrapper.mode = mode


@contextlib.contextmanager
def graft_mode(model: nn.Module, mode: GraftMode) -> Iterator[None]:
    """Temporarily switch all GRAFT wrappers to ``mode`` and restore prior modes on exit."""
    wrappers = _iter_graft_wrappers(model)
    previous = [w.mode for w in wrappers]
    for w in wrappers:
        w.mode = mode
    try:
        yield
    finally:
        for w, prev in zip(wrappers, previous, strict=True):
            w.mode = prev


def graft_branch_parameters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return ``(retain_params, forget_params)`` across all wrapped GRAFT MLP layers."""
    retain: list[nn.Parameter] = []
    forget: list[nn.Parameter] = []
    for wrapper in _iter_graft_wrappers(model):
        retain.extend(wrapper.retain_branch.parameters())
        forget.extend(wrapper.forget_branch.parameters())
    return retain, forget


def attach_graft_branches(
    model: nn.Module,
    *,
    branch_width: int = 128,
    fp16: bool = False,
    branch_dtype: torch.dtype | None = None,
) -> list[GraftMLPWrapper]:
    """Discover decoder MLPs, freeze base weights, and attach parallel GRAFT branches atomically."""
    if has_graft_branches(model):
        return _iter_graft_wrappers(model)
    if isinstance(branch_width, bool) or not (16 <= int(branch_width) <= 1024):
        raise ActuatorRefusal(
            f"GRAFT branch_width must be an integer in [16, 1024], got {branch_width!r}."
        )

    layers: list[nn.Module] = []
    seen_ids: set[int] = set()
    for layer_list in _find_layer_lists(model):
        for layer in layer_list:
            if id(layer) not in seen_ids:
                seen_ids.add(id(layer))
                layers.append(layer)
    if not layers:
        raise ActuatorRefusal(
            (
                f"GRAFT could not discover any text decoder layers on {type(model).__name__} "
                "via _find_layer_lists(model)."
            ),
            code="unsupported_architecture",
        )

    # Pass 1: validate every layer before mutating the model (fail-closed, atomic).
    targets: list[
        tuple[nn.Module, str, nn.Module, str, Callable[[torch.Tensor], torch.Tensor], int]
    ] = []
    for idx, layer in enumerate(layers):
        found = next(
            (
                (a, getattr(layer, a))
                for a in _MLP_ATTR_NAMES
                if isinstance(getattr(layer, a, None), nn.Module)
            ),
            None,
        )
        if found is None:
            raise ActuatorRefusal(
                f"GRAFT could not locate an MLP submodule ({', '.join(_MLP_ATTR_NAMES)}) on "
                f"decoder layer {idx} ({type(layer).__name__}).",
                code="unsupported_architecture",
            )
        found_attr, found_mlp = found
        kind, act_fn = _inspect_mlp_structure(found_mlp, layer_index=idx)
        targets.append((layer, found_attr, found_mlp, kind, act_fn, idx))

    # Pass 2: freeze base weights and attach parallel branches.
    for param in model.parameters():
        param.requires_grad_(False)
    resolved_dtype = branch_dtype if branch_dtype is not None else (torch.float32 if fp16 else None)
    wrappers: list[GraftMLPWrapper] = []
    for layer, attr_name, mlp, kind, act_fn, idx in targets:
        wrapper = GraftMLPWrapper(
            mlp,
            kind=cast(Literal["gated", "two_layer"], kind),
            act_fn=act_fn,
            branch_width=int(branch_width),
            layer_index=idx,
            attr_name=attr_name,
            branch_dtype=resolved_dtype,
        )
        setattr(layer, attr_name, wrapper)
        wrappers.append(wrapper)
    model._actuator_graft_meta = {
        "branch_width": int(branch_width),
        "num_layers": len(wrappers),
        "kind": targets[0][3],
    }
    return wrappers


def _concat_linear(base: nn.Linear, branch: nn.Linear, *, dim: int) -> nn.Linear:
    branch_w = branch.weight.detach().to(device=base.weight.device, dtype=base.weight.dtype)
    new_weight = torch.cat([base.weight.detach(), branch_w], dim=dim).contiguous()
    del branch_w
    if not torch.isfinite(new_weight).all():
        label = "retain branch weights" if dim == 0 else "retain branch down projection"
        raise ActuatorRefusal(f"GRAFT fold aborted: non-finite values detected in {label}.")
    has_bias = base.bias is not None
    new_bias: torch.Tensor | None = None
    if has_bias:
        assert base.bias is not None
        if dim == 0:
            branch_b = (
                branch.bias.detach().to(device=base.bias.device, dtype=base.bias.dtype)
                if branch.bias is not None
                else torch.zeros(
                    branch.out_features, device=base.bias.device, dtype=base.bias.dtype
                )
            )
            new_bias = torch.cat([base.bias.detach(), branch_b], dim=0).contiguous()
            del branch_b
        else:
            new_bias = base.bias.detach().clone().contiguous()
        if not torch.isfinite(new_bias).all():
            label = "retain branch bias" if dim == 0 else "retain branch down bias"
            raise ActuatorRefusal(f"GRAFT fold aborted: non-finite values detected in {label}.")
    in_f = base.in_features + (branch.in_features if dim == 1 else 0)
    out_f = base.out_features + (branch.out_features if dim == 0 else 0)
    new_linear = nn.Linear(in_f, out_f, bias=has_bias, device="meta", dtype=base.weight.dtype)
    new_linear.weight = nn.Parameter(new_weight, requires_grad=False)
    if has_bias:
        assert new_bias is not None
        new_linear.bias = nn.Parameter(new_bias, requires_grad=False)
    return new_linear


def _concat_linear_out(base: nn.Linear, branch: nn.Linear) -> nn.Linear:
    """Concatenate ``base`` and ``branch`` along output features (dim 0)."""
    return _concat_linear(base, branch, dim=0)


def _concat_linear_in(base: nn.Linear, branch: nn.Linear) -> nn.Linear:
    """Concatenate ``base`` and ``branch`` along input features (dim 1)."""
    return _concat_linear(base, branch, dim=1)


def _update_config_intermediate_size(model: nn.Module, delta_width: int) -> dict[str, int]:
    """Update ``intermediate_size`` (or 2-layer equivalent) on ``model.config`` and ``text_config``."""
    updated: dict[str, int] = {}
    cfg = getattr(model, "config", None)
    if cfg is None:
        return updated
    configs = [cfg]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and text_cfg is not cfg:
        configs.append(text_cfg)
    for target_cfg in configs:
        for key in _INTERMEDIATE_CONFIG_KEYS:
            val = getattr(target_cfg, key, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                new_val = val + int(delta_width)
                setattr(target_cfg, key, new_val)
                updated[key] = new_val
                break
    return updated


def _fold_one_wrapper(wrapper: GraftMLPWrapper) -> nn.Module:
    base_mlp = wrapper.base_mlp
    retain = wrapper.retain_branch
    if wrapper.kind == "gated":
        for name, fn in (
            ("gate_proj", _concat_linear_out),
            ("up_proj", _concat_linear_out),
            ("down_proj", _concat_linear_in),
        ):
            old = getattr(base_mlp, name)
            setattr(base_mlp, name, fn(old, getattr(retain, name)))
            del old
        if isinstance(getattr(base_mlp, "intermediate_size", None), int):
            base_mlp.intermediate_size += wrapper.branch_width
    elif wrapper.kind == "two_layer":
        for name, fn in (("fc1", _concat_linear_out), ("fc2", _concat_linear_in)):
            old = getattr(base_mlp, name)
            setattr(base_mlp, name, fn(old, getattr(retain, name)))
            del old
    else:
        raise ActuatorRefusal(f"Unsupported GRAFT wrapper kind {wrapper.kind!r}.")

    for p in wrapper.forget_branch.parameters():
        p.zero_()
        p.grad = None
        if hasattr(p, "_graft_pre_grad"):
            p._graft_pre_grad = None
    for p in retain.parameters():
        p.grad = None
        if hasattr(p, "_graft_pre_grad"):
            p._graft_pre_grad = None
    return base_mlp


def fold_graft_branches(model: nn.Module, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Drop ``forget_branch`` and algebraically fold ``retain_branch`` into native wider MLPs."""
    folded_layers = 0
    branch_width: int | None = None
    seen_layers: set[int] = set()
    emptied_initial = False

    with torch.no_grad():
        for layer_list in _find_layer_lists(model):
            for layer in layer_list:
                if id(layer) in seen_layers:
                    continue
                seen_layers.add(id(layer))
                for attr in _MLP_ATTR_NAMES:
                    wrapper = getattr(layer, attr, None)
                    if not isinstance(wrapper, GraftMLPWrapper):
                        continue
                    if branch_width is None:
                        branch_width = wrapper.branch_width
                    elif branch_width != wrapper.branch_width:
                        raise ActuatorRefusal(
                            f"GRAFT fold requires uniform branch_width across layers, found "
                            f"{branch_width} and {wrapper.branch_width}."
                        )
                    used_cuda = any(p.is_cuda for p in wrapper.base_mlp.parameters())
                    if used_cuda and not emptied_initial and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        emptied_initial = True
                    base_mlp = _fold_one_wrapper(wrapper)
                    setattr(layer, attr, base_mlp)
                    del wrapper
                    folded_layers += 1
                    if used_cuda and torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if folded_layers == 0 or branch_width is None:
        raise ActuatorRefusal("fold_graft_branches found no GRAFT-wrapped MLP layers on model.")
    config_updates = _update_config_intermediate_size(model, branch_width)
    if hasattr(model, "_actuator_graft_meta"):
        delattr(model, "_actuator_graft_meta")
    leftover = [
        n for n, _ in model.named_parameters() if "retain_branch" in n or "forget_branch" in n
    ]
    if leftover:
        raise ActuatorRefusal(
            f"GRAFT fold verification failed: leftover branch parameter(s) remain ({leftover[:3]})."
        )

    saved_path: str | None = None
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained") and callable(model.save_pretrained):
            model.save_pretrained(str(target))
        else:
            torch.save(model.state_dict(), target / "pytorch_model.bin")
            cfg = getattr(model, "config", None)
            if cfg is not None and hasattr(cfg, "to_json_string"):
                (target / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
        saved_path = str(target)

    return {
        "folded_layers": folded_layers,
        "branch_width": branch_width,
        "config_updates": config_updates,
        "saved_path": saved_path,
    }
