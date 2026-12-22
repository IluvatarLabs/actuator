"""Zero-copy HF-to-vLLM parameter binding, meta-buffer materialization, and GPU LoRA extraction."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import inspect
import logging
import os
import sys
from collections.abc import Iterator, Mapping
from typing import Any

from actuator.adapters.trl._vllm_shared_bind_lora import (
    _cfg_get as _cfg_get,
    _container_get as _container_get,
    _extract_active_lora_tensors as _extract_active_lora_tensors,
    _extract_module_lora_pair as _extract_module_lora_pair,
    _normalize_shared_lora_config as _normalize_shared_lora_config,
    _resolve_active_adapter_name as _resolve_active_adapter_name,
    _resolve_hf_param as _resolve_hf_param,
    _round_vllm_lora_rank as _round_vllm_lora_rank,
    _verify_vllm_lora_coverage as _verify_vllm_lora_coverage,
)
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)
_INPROCESS_ENV_KEY = "VLLM_ENABLE_V1_MULTIPROCESSING"


def _next_peft_inner(cur: Any) -> Any:
    get_base = getattr(cur, "get_base_model", None)
    if callable(get_base):
        with contextlib.suppress(Exception):
            inner = get_base()
            if inner is not None and inner is not cur:
                return inner
    if hasattr(cur, "peft_config") or not hasattr(cur, "base_model_prefix"):
        base_mod = getattr(cur, "base_model", None)
        if base_mod is not None and base_mod is not cur:
            base_inner = getattr(base_mod, "model", None)
            return base_inner if (base_inner is not None and base_inner is not cur) else base_mod
        if hasattr(cur, "peft_config"):
            inner_m = getattr(cur, "model", None)
            if (inner_m is not None) and (inner_m is not cur):
                return inner_m
    return None


def _unwrap_compiled_or_ddp(model: Any) -> Any:
    cur = model
    seen = set[int]()
    for _ in range(12):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        nxt = getattr(cur, "_orig_mod", None) or getattr(cur, "module", None)
        if nxt is None or nxt is cur:
            return cur
        cur = nxt
    return cur


def _effective_free_cuda_bytes(device: Any, vram_limit_bytes: int | None) -> int:
    import torch

    free_int = int(torch.cuda.mem_get_info(device)[0])
    if vram_limit_bytes is None:
        return free_int
    return min(free_int, max(0, int(vram_limit_bytes) - int(torch.cuda.memory_reserved(device))))


def _configure_inprocess_vllm() -> None:
    existing = os.environ.get(_INPROCESS_ENV_KEY)
    if existing is not None and existing != "0":
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM requires {_INPROCESS_ENV_KEY}=0, but the environment explicitly sets "
            f"{_INPROCESS_ENV_KEY}={existing!r}. Unset it or switch training.vllm_weight_sharing to 'sleep' or 'none'.",
            code="incompatible",
            facts={"env": _INPROCESS_ENV_KEY, "value": existing},
        )
    if any(name == "vllm" or name.startswith("vllm.") for name in sys.modules) and existing != "0":
        raise ActuatorRefusal(
            f"vLLM was imported before {_INPROCESS_ENV_KEY}=0 was configured. Set {_INPROCESS_ENV_KEY}=0 before "
            "importing vLLM or use training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"env": _INPROCESS_ENV_KEY},
        )
    os.environ[_INPROCESS_ENV_KEY] = "0"


def _iter_tensors(value: Any) -> Iterator[Any]:
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _extract_runner_and_model(llm: Any) -> tuple[Any, Any]:
    from torch import nn

    engine = getattr(llm, "llm_engine", None)
    executors: list[Any] = []
    direct_exec = getattr(engine, "model_executor", None)
    if direct_exec is not None:
        executors.append(direct_exec)
    engine_core = getattr(engine, "engine_core", None)
    if engine_core is not None:
        for core in (engine_core, getattr(engine_core, "engine_core", None)):
            ce = getattr(core, "model_executor", None)
            if ce is not None and ce not in executors:
                executors.append(ce)
    for executor in executors:
        dw = getattr(executor, "driver_worker", None)
        if dw is None:
            continue
        for runner in (
            getattr(getattr(dw, "worker", None), "model_runner", None),
            getattr(dw, "model_runner", None),
        ):
            if runner is not None:
                model = getattr(runner, "model", None)
                if isinstance(model, nn.Module):
                    return runner, model
    raise RuntimeError(
        (
            "Could not locate vLLM's in-process model_runner and nn.Module. Ensure "
            f"{_INPROCESS_ENV_KEY}=0 and distributed_executor_backend='uni' are active."
        )
    )


def _import_model_code(config: Any, *, trust_remote_code: bool = False) -> None:
    importlib.import_module("torch._dynamo")
    from transformers import AutoModelForCausalLM

    importlib.import_module("transformers.generation.utils")
    if config is None:
        return
    mapping = getattr(AutoModelForCausalLM, "_model_mapping", None)
    if mapping is not None and type(config) in mapping:
        _ = mapping[type(config)]
        return
    if (
        trust_remote_code
        and hasattr(config, "auto_map")
        and "AutoModelForCausalLM" in config.auto_map
    ):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        class_ref = config.auto_map["AutoModelForCausalLM"]
        repo_id = getattr(config, "_name_or_path", None)
        if "--" in class_ref:
            repo_id, class_ref = class_ref.split("--", 1)
        if repo_id:
            with contextlib.suppress(Exception):
                get_class_from_dynamic_module(class_ref, repo_id)


def _normalize_dtype(dtype: Any) -> tuple[Any, str]:
    import torch

    if isinstance(dtype, str):
        mapping = {
            "bfloat16": (torch.bfloat16, "bfloat16"),
            "bf16": (torch.bfloat16, "bfloat16"),
            "float16": (torch.float16, "float16"),
            "fp16": (torch.float16, "float16"),
            "half": (torch.float16, "float16"),
        }
        hit = mapping.get(dtype.strip().lower())
        if hit is not None:
            return hit
    elif dtype in (torch.bfloat16, torch.float16):
        return (
            (torch.bfloat16, "bfloat16") if dtype == torch.bfloat16 else (torch.float16, "float16")
        )
    raise ActuatorRefusal(
        f"Shared-weight colocated vLLM requires bfloat16 or float16 weights, got {dtype!r}.",
        code="incompatible",
        facts={"dtype": str(dtype)},
    )


def _vllm_supported_kwargs(llm_cls: Any) -> set[str]:
    supported: set[str] = set()
    with contextlib.suppress(TypeError, ValueError):
        supported.update(inspect.signature(llm_cls.__init__).parameters)
    try:
        from vllm.engine.arg_utils import EngineArgs

        supported.update(
            (f.name for f in dataclasses.fields(EngineArgs))
            if dataclasses.is_dataclass(EngineArgs)
            else inspect.signature(EngineArgs.__init__).parameters
        )
    except (ImportError, TypeError, ValueError) as exc:
        logger.debug("Could not inspect vLLM EngineArgs fields: %s", exc)
    return supported


def _make_alias_param(parameter: Any, tensor: Any, *, name: str) -> Any:
    import torch
    from torch import nn

    data = tensor.data
    if tuple(data.shape) != tuple(parameter.shape) or data.dtype != parameter.dtype:
        raise RuntimeError(
            (
                f"Shared vLLM weight mismatch for {name!r}: vLLM is {tuple(data.shape)} "
                f"{data.dtype}, HF expects {tuple(parameter.shape)} {parameter.dtype}."
            )
        )
    bound = torch.Tensor._make_subclass(nn.Parameter, data, bool(parameter.requires_grad))
    if int(bound.data_ptr()) != int(data.data_ptr()):
        raise RuntimeError(f"Shared vLLM binding for {name!r} copied storage instead of aliasing.")
    return bound


def _resolve_vocab_slice(hf_param: Any, vllm_tensor: Any, vllm_mod: Any, *, name: str) -> Any:
    data = vllm_tensor.data
    if tuple(data.shape) == tuple(hf_param.shape):
        return data
    if (
        data.ndim == hf_param.ndim
        and tuple(data.shape[1:]) == tuple(hf_param.shape[1:])
        and int(data.shape[0]) > int(hf_param.shape[0])
    ):
        org_vocab = getattr(vllm_mod, "org_vocab_size", None)
        if org_vocab is not None and int(org_vocab) == int(hf_param.shape[0]):
            return data.narrow(0, 0, int(hf_param.shape[0]))
    raise RuntimeError(
        (
            f"Shared vLLM shape mismatch for {name!r}: vLLM {tuple(data.shape)} "
            f"(org_vocab_size={getattr(vllm_mod, 'org_vocab_size', None)!r}), HF "
            f"{tuple(hf_param.shape)}."
        )
    )


def _lookup_vllm_module(
    vllm_modules: Mapping[str, Any], parent_path: str, child_name: str
) -> tuple[str, Any] | None:
    base = f"{parent_path}.{child_name}" if parent_path else child_name
    cands = [
        base,
        f"language_model.{base}",
        *([base.removeprefix("language_model.")] if base.startswith("language_model.") else []),
    ]
    return next(((k, vllm_modules[k]) for k in cands if k in vllm_modules), None)


def _unwrap_vllm_lora_layer(path: str, mod: Any) -> tuple[str, Any]:
    seen = set[int]()
    cur_path = path
    cur_mod = mod
    while cur_mod is not None and id(cur_mod) not in seen:
        seen.add(id(cur_mod))
        base_layer = getattr(cur_mod, "base_layer", None)
        if base_layer is None or base_layer is cur_mod:
            break
        cur_path = f"{cur_path}.base_layer" if cur_path else "base_layer"
        cur_mod = base_layer
    return cur_path, cur_mod


def _lookup_vllm_param(
    vllm_params: Mapping[str, Any], vllm_modules: Mapping[str, Any], full_name: str
) -> tuple[str, Any, Any] | None:
    bases = [
        full_name,
        f"language_model.{full_name}",
        *(
            [full_name.removeprefix("language_model.")]
            if full_name.startswith("language_model.")
            else []
        ),
    ]
    cands: list[str] = []
    for cand in bases:
        cands.append(cand)
        parent, sep, attr = cand.rpartition(".")
        if sep:
            cands.append(f"{parent}.base_layer.{attr}")
    for key in cands:
        param = vllm_params.get(key)
        if param is not None:
            return key, param, vllm_modules.get(key.rpartition(".")[0])
    return None


def _rebuild_buffer_module(mod: Any, policy_cfg: Any, target_device: Any) -> Any:
    import torch

    mod_cls = type(mod)
    mod_cfg = getattr(mod, "config", None) or policy_cfg
    try:
        params = [
            p
            for n, p in inspect.signature(mod_cls.__init__).parameters.items()
            if n != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        required = [p for p in params if p.default is inspect.Parameter.empty]
    except (TypeError, ValueError):
        params = []
        required = []
    rebuilt: Any = None
    with torch.device(target_device):
        if mod_cfg is not None and (
            any(p.name == "config" for p in params)
            or (len(required) == 1 and required[0].kind != inspect.Parameter.KEYWORD_ONLY)
        ):
            with contextlib.suppress(Exception):
                rebuilt = mod_cls(mod_cfg)
        if rebuilt is None and not required:
            with contextlib.suppress(Exception):
                rebuilt = mod_cls()
    return rebuilt


def _materialize_meta_buffers(policy: Any, vllm_model: Any, target_device: Any) -> None:
    vllm_buffers = dict(vllm_model.named_buffers())
    policy_cfg = getattr(policy, "config", None)
    for mod_path, mod in list(policy.named_modules()):
        direct_meta = [
            (bn, b) for bn, b in mod.named_buffers(recurse=False) if b is not None and b.is_meta
        ]
        if not direct_meta:
            continue
        still_meta: list[tuple[str, Any]] = []
        for b_name, buf in direct_meta:
            full_bname = f"{mod_path}.{b_name}" if mod_path else b_name
            vbuf = vllm_buffers.get(full_bname)
            if vbuf is None:
                vbuf = vllm_buffers.get(f"language_model.{full_bname}")
            if (
                vbuf is not None
                and not vbuf.is_meta
                and tuple(vbuf.shape) == tuple(buf.shape)
                and vbuf.dtype == buf.dtype
            ):
                mod._buffers[b_name] = vbuf.detach().to(device=target_device)
            else:
                still_meta.append((b_name, buf))
        if not still_meta:
            continue
        rebuilt = _rebuild_buffer_module(mod, policy_cfg, target_device)
        if rebuilt is None or any(b is not None and b.is_meta for b in rebuilt.buffers()):
            continue
        if not any(True for _ in mod.parameters()) and mod_path:
            parent_path, _, child_attr = mod_path.rpartition(".")
            setattr(
                policy.get_submodule(parent_path) if parent_path else policy, child_attr, rebuilt
            )
            continue
        rebuilt_bufs = dict(rebuilt.named_buffers(recurse=False))
        for b_name, _ in still_meta:
            rb = rebuilt_bufs.get(b_name)
            if rb is not None and not rb.is_meta:
                mod._buffers[b_name] = rb.to(device=target_device)


def _extract_packed_map(vllm_model: Any) -> dict[str, tuple[str, ...]]:
    raw = getattr(vllm_model, "packed_modules_mapping", None) or getattr(
        getattr(vllm_model, "language_model", None), "packed_modules_mapping", None
    )
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for k, subs_raw in raw.items():
        subs = (
            tuple(str(s) for s in subs_raw)
            if isinstance(subs_raw, (list, tuple))
            else (str(subs_raw),)
        )
        if subs:
            out[str(k)] = subs
    return out


def _packed_probe_key(packed_name: str, idx: int) -> str:
    low = packed_name.lower()
    if "qkv" in low:
        return "qkv_narrow" if idx == 0 else "qkv_narrow_offset"
    if "gate" in low or "up" in low:
        return "gate_up_narrow" if idx == 0 else "gate_up_narrow_offset"
    return f"packed_{packed_name}_{idx}"


def _bind_multi_packed_param(
    parent_path: str,
    packed_name: str,
    subs: tuple[str, ...],
    children: Mapping[str, Any],
    vllm_packed_path: str,
    attr: str,
    v_param: Any,
    bound_params: set[str],
    record: Any,
) -> None:
    hf_sub_params = [getattr(children[sub], attr, None) for sub in subs]
    if all(p is None for p in hf_sub_params):
        return
    if any(p is None for p in hf_sub_params):
        missing = [s for s, p in zip(subs, hf_sub_params, strict=True) if p is None]
        raise RuntimeError(
            (
                f"Partial {attr!r} presence across packed sub-modules {subs} under "
                f"{parent_path!r} (missing on {missing})."
            )
        )
    fused = v_param.data
    expected_rows = sum(int(p.shape[0]) for p in hf_sub_params)
    if int(fused.shape[0]) != expected_rows:
        raise RuntimeError(
            (
                f"Packed vLLM tensor {vllm_packed_path}.{attr} has {int(fused.shape[0])} "
                f"rows, expected {expected_rows} across {subs} under {parent_path!r}."
            )
        )
    v_full = f"{vllm_packed_path}.{attr}"
    offset = 0
    for idx, (sub, hf_param) in enumerate(zip(subs, hf_sub_params, strict=True)):
        rows = int(hf_param.shape[0])
        if tuple(fused.shape[1:]) != tuple(hf_param.shape[1:]) or fused.dtype != hf_param.dtype:
            raise RuntimeError(
                (
                    f"Packed vLLM tensor {v_full!r} ({tuple(fused.shape)} {fused.dtype}) does "
                    f"not match {parent_path}.{sub}.{attr} ({tuple(hf_param.shape)} "
                    f"{hf_param.dtype})."
                )
            )
        hf_full = f"{parent_path}.{sub}.{attr}" if parent_path else f"{sub}.{attr}"
        bound = _make_alias_param(hf_param, fused.narrow(0, offset, rows), name=hf_full)
        setattr(children[sub], attr, bound)
        bound_params.add(hf_full)
        record(
            hf_full,
            v_full,
            (offset, rows),
            probe_kind=_packed_probe_key(packed_name, idx)
            if (attr == "weight" and bound.ndim >= 2)
            else None,
        )
        offset += rows


def _bind_packed_modules(
    policy: Any,
    vllm_model: Any,
    vllm_modules: Mapping[str, Any],
    bound_params: set[str],
    record: Any,
) -> None:
    packed_map = _extract_packed_map(vllm_model)
    if not packed_map:
        return
    for parent_path, parent_mod in dict(policy.named_modules()).items():
        children = dict(parent_mod.named_children())
        if not children:
            continue
        for packed_name, subs in packed_map.items():
            if not all(sub in children for sub in subs):
                continue
            found = _lookup_vllm_module(vllm_modules, parent_path, packed_name)
            if found is None:
                continue
            v_path, v_mod = _unwrap_vllm_lora_layer(*found)
            if len(subs) == 1:
                sub = subs[0]
                hf_child = children[subs[0]]
                for attr, hf_param in list(hf_child.named_parameters(recurse=False)):
                    hf_full = f"{parent_path}.{sub}.{attr}" if parent_path else f"{sub}.{attr}"
                    if hf_full in bound_params:
                        continue
                    v_param = getattr(v_mod, attr, None)
                    if v_param is None:
                        raise RuntimeError(
                            (
                                f"Shared vLLM module {v_path!r} is missing parameter {attr!r} "
                                f"needed for {hf_full!r}."
                            )
                        )
                    bound = _make_alias_param(hf_param, v_param, name=hf_full)
                    setattr(hf_child, attr, bound)
                    bound_params.add(hf_full)
                    record(
                        hf_full,
                        f"{v_path}.{attr}",
                        None,
                        probe_kind="linear_1to1"
                        if (attr == "weight" and bound.ndim >= 2)
                        else None,
                    )
                continue
            for attr, v_param in list(v_mod.named_parameters(recurse=False)):
                _bind_multi_packed_param(
                    parent_path,
                    packed_name,
                    subs,
                    children,
                    v_path,
                    attr,
                    v_param,
                    bound_params,
                    record,
                )


def _find_module_path(root: Any, target: Any) -> str | None:
    return (
        None if target is None else next((p for p, m in root.named_modules() if m is target), None)
    )


def _bind_embeddings(
    policy: Any,
    vllm_model: Any,
    vllm_params: Mapping[str, Any],
    vllm_modules: Mapping[str, Any],
    bound_params: set[str],
    probes_by_kind: Mapping[str, Any],
    record: Any,
) -> tuple[str | None, str | None]:
    in_emb = policy.get_input_embeddings() if hasattr(policy, "get_input_embeddings") else None
    out_emb = policy.get_output_embeddings() if hasattr(policy, "get_output_embeddings") else None
    in_path = _find_module_path(policy, in_emb)
    out_path = _find_module_path(policy, out_emb)
    in_name = f"{in_path}.weight" if in_path else None
    out_name = f"{out_path}.weight" if out_path else None
    tied = bool(getattr(getattr(policy, "config", None), "tie_word_embeddings", False))

    if in_emb is not None and in_name is not None and in_name not in bound_params:
        found = _lookup_vllm_param(vllm_params, vllm_modules, in_name)
        if found is None:
            raise RuntimeError(
                (
                    f"Shared vLLM binding could not find input embedding {in_name!r} in "
                    f"{type(vllm_model).__name__}."
                )
            )
        v_name, v_param, v_mod = found
        in_emb.weight = _make_alias_param(
            in_emb.weight,
            _resolve_vocab_slice(in_emb.weight, v_param, v_mod, name=in_name),
            name=in_name,
        )
        bound_params.add(in_name)
        spec = (
            (0, int(in_emb.weight.shape[0]))
            if int(v_param.data.shape[0]) != int(in_emb.weight.shape[0])
            else None
        )
        record(in_name, v_name, spec, probe_kind="embed")

    if out_emb is not None and out_name is not None and out_name not in bound_params:
        found = _lookup_vllm_param(vllm_params, vllm_modules, out_name)
        if tied:
            if in_emb is None or in_name not in bound_params:
                raise RuntimeError(
                    (
                        f"Shared vLLM binding cannot tie {out_name!r}: input embedding weight "
                        "is missing."
                    )
                )
            if found is not None and int(found[1].data.untyped_storage().data_ptr()) != int(
                in_emb.weight.untyped_storage().data_ptr()
            ):
                raise RuntimeError(
                    (
                        f"tie_word_embeddings=True but vLLM {out_name!r} does not share "
                        "storage with input embeddings."
                    )
                )
            out_emb.weight = in_emb.weight
            bound_params.add(out_name)
            if "embed" in probes_by_kind:
                record(out_name, probes_by_kind["embed"][1], probes_by_kind["embed"][2])
        elif found is None:
            raise RuntimeError(
                (
                    f"Shared vLLM binding could not find untied output head {out_name!r} in "
                    f"{type(vllm_model).__name__}."
                )
            )
        else:
            v_name, v_param, v_mod = found
            out_emb.weight = _make_alias_param(
                out_emb.weight,
                _resolve_vocab_slice(out_emb.weight, v_param, v_mod, name=out_name),
                name=out_name,
            )
            bound_params.add(out_name)
            spec = (
                (0, int(out_emb.weight.shape[0]))
                if int(v_param.data.shape[0]) != int(out_emb.weight.shape[0])
                else None
            )
            record(out_name, v_name, spec)
    return in_name, out_name


def bind_hf_to_vllm(policy: Any, vllm_model: Any) -> list[tuple[str, Any, Any]]:
    """Bind every parameter of *policy* directly onto *vllm_model*'s CUDA weights."""
    import torch

    with torch.no_grad():
        vllm_modules = dict(vllm_model.named_modules())
        vllm_params = dict(vllm_model.named_parameters())
        bound_params: set[str] = set()
        all_bindings: list[tuple[str, str, tuple[int, int] | None]] = []
        probes_by_kind: dict[str, tuple[str, str, tuple[int, int] | None]] = {}

        def _record(
            hf_n: str, v_n: str, sl: tuple[int, int] | None, *, probe_kind: str | None = None
        ) -> None:
            spec = (hf_n, v_n, sl)
            all_bindings.append(spec)
            if probe_kind is not None and probe_kind not in probes_by_kind:
                probes_by_kind[probe_kind] = spec

        _bind_packed_modules(policy, vllm_model, vllm_modules, bound_params, _record)
        in_name, out_name = _bind_embeddings(
            policy, vllm_model, vllm_params, vllm_modules, bound_params, probes_by_kind, _record
        )

        for full_name, hf_param in list(policy.named_parameters()):
            if full_name in bound_params:
                continue
            found = _lookup_vllm_param(vllm_params, vllm_modules, full_name)
            if found is None:
                raise RuntimeError(
                    (
                        f"Shared vLLM binding failed: HF parameter {full_name!r} has no "
                        f"matching weight in {type(vllm_model).__name__}."
                    )
                )
            v_name, v_param, v_mod = found
            bound = _make_alias_param(
                hf_param,
                _resolve_vocab_slice(hf_param, v_param, v_mod, name=full_name),
                name=full_name,
            )
            parent_path, _, attr = full_name.rpartition(".")
            setattr(policy.get_submodule(parent_path) if parent_path else policy, attr, bound)
            bound_params.add(full_name)
            sl = (
                (0, int(bound.shape[0]))
                if int(v_param.data.shape[0]) != int(bound.shape[0])
                else None
            )
            pk = (
                "linear_1to1"
                if (bound.ndim >= 2 and full_name not in (in_name, out_name))
                else ("norm" if (bound.ndim == 1 and "norm" in full_name.lower()) else None)
            )
            _record(full_name, v_name, sl, probe_kind=pk)

        if "norm" not in probes_by_kind:
            for full_name, hf_param in policy.named_parameters():
                if hf_param.ndim == 1:
                    found = _lookup_vllm_param(vllm_params, vllm_modules, full_name)
                    if found is not None:
                        probes_by_kind["norm"] = (full_name, found[0], None)
                        break

        first_param = next(policy.parameters(), None)
        if first_param is None:
            raise RuntimeError("Policy has no parameters to bind to shared vLLM.")
        _materialize_meta_buffers(policy, vllm_model, first_param.device)

        meta_p = [n for n, p in policy.named_parameters() if p.is_meta]
        meta_b = [n for n, b in policy.named_buffers() if b is not None and b.is_meta]
        if meta_p or meta_b:
            raise RuntimeError(
                (
                    f"Shared vLLM binding left meta tensors behind: params={meta_p[:8]}, "
                    f"buffers={meta_b[:8]}."
                )
            )
        vllm_ptrs = {int(p.data.untyped_storage().data_ptr()) for p in vllm_model.parameters()}
        unbound = [
            n
            for n, p in policy.named_parameters()
            if int(p.untyped_storage().data_ptr()) not in vllm_ptrs
        ]
        if unbound:
            raise RuntimeError(
                f"Shared vLLM binding left parameters outside vLLM storage: {unbound[:8]}."
            )

        ordered_kinds = (
            "linear_1to1",
            "qkv_narrow",
            "qkv_narrow_offset",
            "gate_up_narrow",
            "gate_up_narrow_offset",
            "norm",
            "embed",
        )
        prioritized = (
            [probes_by_kind[k] for k in ordered_kinds if k in probes_by_kind]
            + [v for k, v in probes_by_kind.items() if k not in ordered_kinds]
            + all_bindings
        )
        ordered_bindings = list(dict.fromkeys(prioritized))
        if not ordered_bindings:
            raise RuntimeError("Shared vLLM binding produced zero alias probes.")
        return ordered_bindings
