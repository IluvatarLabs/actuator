"""Streamed layer checkpoint autograd, resident GPU pause/resume offload, and generate guards."""

from __future__ import annotations

import contextlib
import gc
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.adapters.trl.fastpath._layer_stream_plan import (
    _is_frozen_table_module,
    _tensor_nbytes,
)
from actuator.compress._gguf_contracts import is_packed_expert_param
from actuator.errors import ActuatorRefusal

_STREAMED_CKPT_CLS: type | None = None


def _flatten_nested(obj: Any, tensors: list[Any]) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        idx = len(tensors)
        tensors.append(obj)
        return ("__T__", idx)
    if isinstance(obj, tuple):
        return ("__TUP__", tuple(_flatten_nested(x, tensors) for x in obj))
    if isinstance(obj, list):
        return ("__LST__", [_flatten_nested(x, tensors) for x in obj])
    if isinstance(obj, dict):
        return ("__DCT__", {k: _flatten_nested(v, tensors) for k, v in obj.items()})
    return ("__VAL__", obj)


def _unflatten_nested(template: Any, tensors: Sequence[Any]) -> Any:
    tag, payload = template
    if tag == "__T__":
        return tensors[payload]
    if tag == "__TUP__":
        return tuple(_unflatten_nested(x, tensors) for x in payload)
    if tag == "__LST__":
        return [_unflatten_nested(x, tensors) for x in payload]
    if tag == "__DCT__":
        return {k: _unflatten_nested(v, tensors) for k, v in payload.items()}
    return payload


def _build_streamed_checkpoint_fn() -> type:
    import torch

    from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

    class _StreamedLayerCheckpoint(torch.autograd.Function):
        """Synchronous per-layer streaming checkpoint: forward offloads input + streams weights;
        backward restores input + streams weights in reverse + runs backward + releases slot."""

        @staticmethod
        def forward(
            ctx: Any,
            controller: Any,
            pos: int,
            preserve_rng: bool,
            raw_fn: Any,
            in_template: Any,
            out_box: list[Any],
            has_anchor: bool,
            *flat_tensors: Any,
        ) -> Any:
            ctx.controller = controller
            ctx.pos = pos
            ctx.preserve_rng = preserve_rng
            ctx.raw_fn = raw_fn
            ctx.in_template = in_template
            ctx.has_anchor = has_anchor
            ctx.n_real_inputs = len(flat_tensors) - (1 if has_anchor else 0)
            ctx.input_req_grad = [
                bool(isinstance(t, torch.Tensor) and t.requires_grad)
                for t in flat_tensors[: ctx.n_real_inputs]
            ]

            cuda_avail = torch.cuda.is_available()
            ctx.device_autocast = {
                "enabled": torch.is_autocast_enabled("cuda") if cuda_avail else False,
                "dtype": torch.get_autocast_dtype("cuda") if cuda_avail else torch.bfloat16,
                "cache_enabled": torch.is_autocast_cache_enabled(),
            }
            ctx.cpu_autocast = {
                "enabled": torch.is_autocast_enabled("cpu"),
                "dtype": torch.get_autocast_dtype("cpu"),
                "cache_enabled": torch.is_autocast_cache_enabled(),
            }

            real_tensors = list(flat_tensors[: ctx.n_real_inputs])
            devices = sorted(
                {t.device.index for t in real_tensors if isinstance(t, torch.Tensor) and t.is_cuda}
            )
            ctx.devices = devices if preserve_rng else []
            if preserve_rng:
                ctx.cpu_state = torch.get_rng_state()
                ctx.device_states = [torch.cuda.get_rng_state(d) for d in ctx.devices]

            ctx.host_offload = None
            ctx.host_cpu_clone = None
            is_last_streamed = pos == len(controller.packs) - 1
            to_save: list[Any] = list(real_tensors)
            if real_tensors and isinstance(real_tensors[0], torch.Tensor) and not is_last_streamed:
                first = real_tensors[0]
                if first.is_cuda:
                    ctx.host_offload = fp_ckpt.HostOffload(first)
                else:
                    ctx.host_cpu_clone = first.detach().clone()
                to_save[0] = None

            ctx.save_for_backward(*to_save)
            args, kwargs = _unflatten_nested(in_template, real_tensors)
            slot = controller.prepare_forward(pos)
            try:
                with torch.no_grad(), fp_ckpt.forwarding_scope():
                    outputs = raw_fn(*args, **kwargs)
            finally:
                if ctx.host_offload is not None:
                    first_dev = real_tensors[0].device
                    torch.cuda.current_stream(first_dev).wait_stream(fp_ckpt._stream(first_dev))
                controller.finish_forward(pos, slot)

            out_tensors: list[torch.Tensor] = []
            out_template = _flatten_nested(outputs, out_tensors)
            non_diff = [t for t in out_tensors if not (t.is_floating_point() or t.is_complex())]
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            out_box.clear()
            out_box.append((len(out_tensors), out_template))
            return out_tensors[0] if len(out_tensors) == 1 else tuple(out_tensors)

        @staticmethod
        def backward(ctx: Any, *grads: Any) -> Any:
            controller = ctx.controller
            pos: int = ctx.pos
            saved = list(ctx.saved_tensors)
            host_offload = ctx.host_offload
            ctx.host_offload = None
            staging_release = None
            if host_offload is not None:
                saved[0], staging_release = host_offload.read_back_staged()
            elif ctx.host_cpu_clone is not None:
                saved[0] = ctx.host_cpu_clone
                ctx.host_cpu_clone = None

            slot = controller.prepare_backward(pos)
            try:
                detached = [
                    t.detach().requires_grad_(wants) if isinstance(t, torch.Tensor) else t
                    for t, wants in zip(saved, ctx.input_req_grad, strict=True)
                ]
                args, kwargs = _unflatten_nested(ctx.in_template, detached)
                layer = controller.packs[pos].layer
                cuda_avail = torch.cuda.is_available()
                with torch.random.fork_rng(
                    devices=ctx.devices,
                    enabled=bool(ctx.preserve_rng),
                    device_type="cuda" if cuda_avail else "cpu",
                ):
                    if ctx.preserve_rng:
                        torch.set_rng_state(ctx.cpu_state)
                        for dev, state in zip(ctx.devices, ctx.device_states, strict=True):
                            torch.cuda.set_rng_state(state, dev)
                    with (
                        fp_ckpt.replay_scope(layer),
                        torch.enable_grad(),
                        torch.amp.autocast("cpu", **ctx.cpu_autocast),
                    ):
                        if cuda_avail:
                            with torch.amp.autocast("cuda", **ctx.device_autocast):
                                outputs = ctx.raw_fn(*args, **kwargs)
                        else:
                            outputs = ctx.raw_fn(*args, **kwargs)

                out_tensors: list[torch.Tensor] = []
                _flatten_nested(outputs, out_tensors)
                pairs = [
                    (out_t, g)
                    for out_t, g in zip(out_tensors, grads, strict=True)
                    if isinstance(out_t, torch.Tensor) and out_t.requires_grad and g is not None
                ]
                if pairs:
                    torch.autograd.backward([p[0] for p in pairs], [p[1] for p in pairs])
                in_grads = tuple(
                    t.grad if (isinstance(t, torch.Tensor) and wants) else None
                    for t, wants in zip(detached, ctx.input_req_grad, strict=True)
                )
                return (
                    (None, None, None, None, None, None, None)
                    + in_grads
                    + ((None,) if ctx.has_anchor else ())
                )
            finally:
                if staging_release is not None:
                    staging, st_slot, st_dev = staging_release
                    staging.compute_done[st_slot].record(torch.cuda.current_stream(st_dev))
                    staging.in_use[st_slot] = False
                controller.finish_backward(pos, slot)

    return _StreamedLayerCheckpoint


def _get_streamed_checkpoint_cls() -> type:
    global _STREAMED_CKPT_CLS
    if _STREAMED_CKPT_CLS is None:
        _STREAMED_CKPT_CLS = _build_streamed_checkpoint_fn()
    return _STREAMED_CKPT_CLS


def _cuda_tensor_dedup_key(tensor: Any) -> tuple[Any, ...] | None:
    try:
        ptr = int(tensor.untyped_storage().data_ptr())
        if ptr != 0:
            return (
                str(tensor.device),
                ptr,
                int(tensor.storage_offset()),
                tuple(int(d) for d in tensor.shape),
                tuple(int(s) for s in tensor.stride()),
                tensor.dtype,
            )
    except (RuntimeError, AttributeError, TypeError):
        return None
    return None


def _offload_cuda_attr(obj: Any, attr: str, out_records: list[tuple[Any, str, Any]]) -> int:
    import torch

    tensor = getattr(obj, attr, None)
    if not (isinstance(tensor, torch.Tensor) and tensor.is_cuda and tensor.numel() > 0):
        return 0
    orig_dev = tensor.device
    nbytes = _tensor_nbytes(tensor)
    setattr(obj, attr, tensor.detach().to("cpu", non_blocking=False))
    del tensor
    out_records.append((obj, attr, orig_dev))
    return nbytes


def _offload_param_extras(param: Any, out_records: list[tuple[Any, str, Any]]) -> int:
    """Offload packed-expert scale attributes and bnb quant_state tensors attached to ``param``."""
    moved = 0
    if is_packed_expert_param(param):
        for comp_attr in ("scales", "packed_scales", "weight_scale", "scale", "extra_scales"):
            moved += _offload_cuda_attr(param, comp_attr, out_records)
    qstate = getattr(param, "quant_state", None)
    if qstate is not None:
        for qobj in (qstate, getattr(qstate, "state2", None)):
            if qobj is not None:
                for q_attr in ("absmax", "code", "offset"):
                    moved += _offload_cuda_attr(qobj, q_attr, out_records)
    return moved


def offload_resident_gpu_state(model: Any, *, grad_anchor: Any = None) -> dict[str, Any]:
    """Atomically offload all resident CUDA tensors on ``model`` to CPU, preserving Parameter identity."""
    import torch

    offloaded_params: list[tuple[Any, Any, tuple[Any, ...] | None]] = []
    offloaded_grads: list[tuple[Any, Any]] = []
    offloaded_attrs: list[tuple[Any, str, Any]] = []
    offloaded_buffers: list[tuple[Any, str, Any, tuple[Any, ...] | None]] = []
    offloaded_frozen_tables: list[tuple[Any, str, Any]] = []
    cpu_by_key: dict[tuple[Any, ...], Any] = {}
    seen_mods: set[int] = set()
    seen_params: set[int] = set()
    offloaded_bytes = 0
    anchor_orig_dev: Any = None

    def _move_tensor_dedup(tensor: Any) -> tuple[Any, tuple[Any, ...] | None]:
        nonlocal offloaded_bytes
        dkey = _cuda_tensor_dedup_key(tensor)
        if dkey is not None and dkey in cpu_by_key:
            return cpu_by_key[dkey], dkey
        cpu_t = tensor.detach().to("cpu", non_blocking=False)
        offloaded_bytes += _tensor_nbytes(tensor)
        if dkey is not None:
            cpu_by_key[dkey] = cpu_t
        return cpu_t, dkey

    try:
        for mod in model.modules():
            if id(mod) in seen_mods:
                continue
            seen_mods.add(id(mod))
            if _is_frozen_table_module(mod):
                if callable(getattr(mod, "clear_recompute_cache", None)):
                    mod.clear_recompute_cache()
                for ft_attr in ("_gpu_bytes", "_weight_scale"):
                    offloaded_bytes += _offload_cuda_attr(mod, ft_attr, offloaded_frozen_tables)
                continue

            for _, param in list(mod.named_parameters(recurse=False)):
                if param is None or param.is_meta or id(param) in seen_params:
                    continue
                seen_params.add(id(param))
                if param.is_cuda and param.numel() > 0:
                    orig_dev = param.device
                    cpu_t, dkey = _move_tensor_dedup(param.data)
                    param.data = cpu_t
                    offloaded_params.append((param, orig_dev, dkey))
                if param.grad is not None and param.grad.is_cuda and param.grad.numel() > 0:
                    orig_gdev = param.grad.device
                    offloaded_bytes += _tensor_nbytes(param.grad)
                    param.grad = param.grad.detach().to("cpu", non_blocking=False)
                    offloaded_grads.append((param, orig_gdev))
                offloaded_bytes += _offload_param_extras(param, offloaded_attrs)

            buf_dict = getattr(mod, "_buffers", None)
            if isinstance(buf_dict, dict):
                for b_name in list(buf_dict.keys()):
                    buf = buf_dict.get(b_name)
                    if buf is not None and not buf.is_meta and buf.is_cuda and buf.numel() > 0:
                        orig_bdev = buf.device
                        cpu_b, dkey = _move_tensor_dedup(buf)
                        buf_dict[b_name] = cpu_b
                        offloaded_buffers.append((mod, b_name, orig_bdev, dkey))

        if isinstance(grad_anchor, torch.Tensor) and grad_anchor.is_cuda:
            anchor_orig_dev = grad_anchor.device
            grad_anchor.data = grad_anchor.data.detach().to("cpu", non_blocking=False)
    except BaseException:
        with contextlib.suppress(RuntimeError, ValueError, TypeError):
            restore_resident_gpu_state(
                {
                    "params": offloaded_params,
                    "grads": offloaded_grads,
                    "attrs": offloaded_attrs,
                    "buffers": offloaded_buffers,
                    "frozen_tables": offloaded_frozen_tables,
                    "anchor_dev": anchor_orig_dev,
                    "offloaded_bytes": offloaded_bytes,
                },
                grad_anchor=grad_anchor,
            )
        raise

    return {
        "params": offloaded_params,
        "grads": offloaded_grads,
        "attrs": offloaded_attrs,
        "buffers": offloaded_buffers,
        "frozen_tables": offloaded_frozen_tables,
        "anchor_dev": anchor_orig_dev,
        "offloaded_bytes": offloaded_bytes,
    }


def restore_resident_gpu_state(pause_state: Mapping[str, Any], *, grad_anchor: Any = None) -> int:
    """Restore resident CUDA tensors previously offloaded by :func:`offload_resident_gpu_state`."""
    import torch

    gpu_by_key: dict[tuple[Any, ...], Any] = {}

    def _restore_dedup(cpu_t: Any, target_dev: Any, dkey: tuple[Any, ...] | None) -> Any:
        if dkey is not None and dkey in gpu_by_key:
            return gpu_by_key[dkey]
        gpu_t = cpu_t.to(target_dev, non_blocking=False)
        if dkey is not None:
            gpu_by_key[dkey] = gpu_t
        return gpu_t

    restored_params = 0
    for param, orig_dev, dkey in pause_state.get("params", ()):
        param.data = _restore_dedup(param.data, orig_dev, dkey)
        restored_params += 1
    for param, orig_gdev in pause_state.get("grads", ()):
        if param.grad is not None:
            param.grad = param.grad.to(orig_gdev, non_blocking=False)
    for owner_obj, attr_name, orig_dev in pause_state.get("attrs", ()):
        cur_val = getattr(owner_obj, attr_name, None)
        if isinstance(cur_val, torch.Tensor):
            setattr(owner_obj, attr_name, cur_val.to(orig_dev, non_blocking=False))
    for mod, b_name, orig_bdev, dkey in pause_state.get("buffers", ()):
        cur_buf = mod._buffers.get(b_name)
        if isinstance(cur_buf, torch.Tensor):
            mod._buffers[b_name] = _restore_dedup(cur_buf, orig_bdev, dkey)
    for ft_entry in pause_state.get("frozen_tables", ()):
        mod, ft_attr, orig_dev = (
            ft_entry if len(ft_entry) == 3 else (ft_entry[0], "_gpu_bytes", ft_entry[1])
        )
        cur_ft = getattr(mod, ft_attr, None)
        if isinstance(cur_ft, torch.Tensor):
            setattr(mod, ft_attr, cur_ft.to(orig_dev, non_blocking=False))
    anchor_dev = pause_state.get("anchor_dev")
    if anchor_dev is not None and isinstance(grad_anchor, torch.Tensor):
        grad_anchor.data = grad_anchor.data.to(anchor_dev, non_blocking=False)
    return restored_params


def _clear_gpu_caches(device: Any, is_cuda: bool) -> None:
    import torch

    with contextlib.suppress(ImportError):
        from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

        fp_ckpt.clear_staging()
    with contextlib.suppress(ImportError):
        from actuator.adapters.trl.fastpath import gguf_kernels

        gguf_kernels.clear_scratch_cache()
    gc.collect()
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _install_generate_guards(model: Any, controller: Any) -> None:
    """Guard ``model.generate()`` against naive token-by-token HF decode while streamed or paused."""
    gen_targets: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(AttributeError, TypeError, RuntimeError):
            base_m = model.get_base_model()
            if base_m is not None and base_m is not model:
                gen_targets.append(base_m)
    for target_m in gen_targets:
        if not callable(getattr(target_m, "generate", None)):
            continue
        controller._orig_generate_hooks.append(
            (target_m, "generate" in target_m.__dict__, target_m.__dict__.get("generate"))
        )
        bound_gen = target_m.generate

        def _make_guarded(_bound: Any = bound_gen, _ctrl: Any = controller) -> Any:
            def _guarded_generate(*args: Any, **kwargs: Any) -> Any:
                if _ctrl._paused:
                    raise RuntimeError(
                        (
                            "LayerStreamHandle is paused; call handle.resume() before "
                            "running generate()."
                        )
                    )
                if _ctrl._refuse_generate:
                    raise ActuatorRefusal(
                        "Naive token-by-token Hugging Face generate() through 3-tier "
                        "layer_stream (~1.0 s/tok) is refused during streamed GRPO. "
                        "Use Actuator's stop-and-swap SequentialGRPOTrainer with "
                        "LlamaServerRolloutBackend (llama-server --lora --cpu-moe).",
                        code="compat_conflict",
                    )
                return _bound(*args, **kwargs)

            return _guarded_generate

        target_m.generate = _make_guarded()


class _ResidentPauseController:
    """Lightweight pause/resume + generate-guard controller when all layers fit in VRAM."""

    def __init__(self, *, model: Any, target_device: Any, refuse_generate: bool = False) -> None:
        import torch

        self.model = model
        self.device = torch.device(target_device)
        self.is_cuda = self.device.type == "cuda"
        self._paused = False
        self._pause_state: dict[str, Any] | None = None
        self._refuse_generate = bool(refuse_generate)
        self._orig_generate_hooks: list[tuple[Any, bool, Any]] = []
        self.stats: dict[str, int | bool] = {"pauses": 0, "resumes": 0, "resident_only": True}

    def active_resident_count(self) -> int:
        return 0

    def pause(self) -> dict[str, Any]:
        import torch

        if self._paused:
            return {
                "paused": True,
                "already_paused": True,
                "slots_freed": 0,
                "offloaded_params": 0,
                "offloaded_buffers": 0,
                "offloaded_bytes": 0,
                "resident_only": True,
            }
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        pstate = offload_resident_gpu_state(self.model)
        try:
            _clear_gpu_caches(self.device, self.is_cuda)
            self._pause_state = pstate
            self._paused = True
            self.stats["pauses"] = int(self.stats["pauses"]) + 1
            return {
                "paused": True,
                "already_paused": False,
                "slots_freed": 0,
                "offloaded_params": len(pstate["params"]),
                "offloaded_buffers": len(pstate["buffers"]),
                "offloaded_bytes": int(pstate["offloaded_bytes"]),
                "resident_only": True,
            }
        except BaseException:
            self._pause_state = None
            self._paused = False
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                restore_resident_gpu_state(pstate)
            raise

    def resume(self) -> dict[str, Any]:
        import torch

        if not self._paused:
            return {
                "resumed": True,
                "already_resumed": True,
                "slots_allocated": 0,
                "restored_params": 0,
                "resident_only": True,
            }
        restored_params = restore_resident_gpu_state(self._pause_state or {})
        self._pause_state = None
        self._paused = False
        self.stats["resumes"] = int(self.stats["resumes"]) + 1
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        return {
            "resumed": True,
            "already_resumed": False,
            "slots_allocated": 0,
            "restored_params": restored_params,
            "resident_only": True,
        }

    def restore_and_close(self, *, restore: bool = True) -> None:
        if restore and self._paused and self._pause_state is not None:
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                restore_resident_gpu_state(self._pause_state)
        self._pause_state = None
        self._paused = False
        for target_mod, had_gen, orig_gen in self._orig_generate_hooks:
            if had_gen:
                target_mod.generate = orig_gen
            else:
                target_mod.__dict__.pop("generate", None)
        self._orig_generate_hooks.clear()
