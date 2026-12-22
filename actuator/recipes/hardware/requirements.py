"""Recipe hardware requirement extraction and non-CUDA / non-Apple refusals (zero torch)."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.recipes.hardware.detect import _WORDS, Machine, detect

_BOOL_HARDWARE_FLAGS = (
    "padding_free",
    "expandable_segments",
    "use_liger_kernel",
    "activation_offloading",
    "experts_in_4bit",
    "ple_cpu_offload",
    "cpu_offload_activations",
    "fsdp",
)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _cuda_gpu_count(machine: Machine) -> int:
    return len(machine.gpu_ids or machine.gpu_memory_gib) if machine.kind == "cuda" else 0


def _is_cuda_only_optim(optim: str) -> bool:
    """Whether ``optim`` names a bitsandbytes or registered CUDA-only optimizer."""
    from actuator.recipes.optimizers import get_custom_optimizer

    spec = get_custom_optimizer(optim)
    if spec is not None and spec.cuda_only:
        return True
    low = optim.strip().lower()
    return bool(low) and (
        low.startswith("paged_")
        or "_bnb" in low
        or low.endswith(("_8bit", "_4bit"))
        or low in {"bnb_8bit", "lion_8bit", "adamw_8bit"}
    )


def _extract_single_hardware_fields(recipe: Any) -> dict[str, Any]:
    """Read hardware-relevant recipe keys from a single-stage recipe or mapping."""
    from actuator.recipes.schema import (
        is_gguf_source,
        offload_layers_active,
        vllm_weight_sharing_active,
    )
    from actuator.recipes.stages import is_local_mlx_harness_recipe

    if (
        not isinstance(recipe, Mapping)
        and hasattr(recipe, "recipe")
        and not hasattr(recipe, "steps")
    ):
        recipe = recipe.recipe
    is_local_mlx = is_local_mlx_harness_recipe(recipe)
    is_map = isinstance(recipe, Mapping)
    settings = (
        recipe.get("training")
        if is_map
        else (getattr(recipe, "trainer_settings", None) or getattr(recipe, "training", None))
    )
    ta = _get(recipe, "trainer_args")
    ta_map = ta if isinstance(ta, Mapping) else {}
    transform = _get(recipe, "transform")
    t_kind = str(_get(transform, "kind") or "").strip().lower()
    has_harness = bool(str(_get(transform, "harness") or "").strip())
    mopd_ext = t_kind == "mopd" and (
        (
            bool(str(ta_map.get("vllm_server_base_url") or "").strip())
            and bool(_get(transform, "teacher_server_urls"))
        )
        or bool(
            os.environ.get("ACTUATOR_TRAINING_STAGE") and os.environ.get("ACTUATOR_VLLM_SERVER")
        )
    )
    model_val = _get(recipe, "model")
    gguf_file_val = _get(recipe, "gguf_file")
    gguf_packed_val = _get(settings, "gguf_packed", None if is_map else "auto")
    return {
        "quantization": _get(recipe, "quantization"),
        "engine": _get(settings, "engine"),
        "device": _get(settings, "device"),
        "padding_free": bool(_get(settings, "padding_free", False)),
        "expandable_segments": bool(_get(settings, "expandable_segments", False)),
        "use_liger_kernel": bool(_get(settings, "use_liger_kernel", False)),
        "activation_offloading": bool(_get(settings, "activation_offloading", False)),
        "experts_in_4bit": _get(settings, "experts_in_4bit") is True,
        "ple_cpu_offload": _get(settings, "ple_cpu_offload") is True,
        "cpu_offload_activations": _get(settings, "cpu_offload_activations", False) is True,
        "offload_layers": offload_layers_active(_get(settings, "offload_layers")),
        "engram_offload": _get(settings, "engram_offload") in ("gpu", "ram", "ssd"),
        "gguf_packed": (
            gguf_packed_val is True
            or (
                gguf_packed_val is not False
                and is_gguf_source(
                    str(model_val) if model_val is not None else None,
                    str(gguf_file_val) if gguf_file_val is not None else None,
                )
            )
        ),
        "use_vllm": (
            bool(_get(settings, "use_vllm", False))
            or _get(settings, "vllm_mode") is not None
            or vllm_weight_sharing_active(_get(settings, "vllm_weight_sharing"))
            or t_kind == "mopd"
        ),
        "requires_two_cuda_gpus": t_kind == "mopd" and not mopd_ext,
        "optim": str(_get(settings, "optim") or ""),
        "fsdp": bool(_get(settings, "fsdp", False)) or bool(ta_map.get("fsdp")),
        "harness_cuda_steps": () if (not has_harness or is_local_mlx) else ("transform.harness",),
    }


def _extract_hardware_fields(recipe: Any) -> dict[str, Any]:
    """Read hardware-relevant keys from an ``ApplianceRecipe``, ``PipelineRecipe``, or mapping."""
    if (
        not isinstance(recipe, Mapping)
        and hasattr(recipe, "recipe")
        and not hasattr(recipe, "steps")
    ):
        recipe = recipe.recipe
    candidate_steps = _get(recipe, "steps")
    if not isinstance(candidate_steps, Sequence) or isinstance(candidate_steps, (str, bytes)):
        return _extract_single_hardware_fields(recipe)

    from actuator.recipes.schema import offload_layers_active
    from actuator.recipes.stages import is_local_mlx_harness_step

    merged: dict[str, Any] = {
        "quantization": None,
        "engine": None,
        "device": None,
        **{flag: False for flag in _BOOL_HARDWARE_FLAGS},
        "offload_layers": False,
        "engram_offload": False,
        "gguf_packed": False,
        "use_vllm": False,
        "requires_two_cuda_gpus": False,
        "optim": "",
    }
    harness_cuda_steps: list[str] = []
    for step in candidate_steps:
        if _get(step, "enabled", True) is False:
            continue
        kind = str(_get(step, "kind") or "").strip().lower()
        sr = _get(step, "recipe")
        sc = _get(step, "config")
        cfg = sc if isinstance(sc, Mapping) else {}
        sub = (
            _extract_single_hardware_fields(sr)
            if (isinstance(sr, Mapping) or (sr is not None and not isinstance(sr, (str, bytes))))
            else None
        )
        sq = (sub["quantization"] if sub else None) or cfg.get("quantization")
        if sq == "nf4" or (sq is not None and merged["quantization"] is None):
            merged["quantization"] = sq
        se = (sub["engine"] if sub else None) or cfg.get("engine")
        if (
            se == "unsloth"
            or (se == "mlx" and merged["engine"] != "unsloth")
            or (se is not None and merged["engine"] is None)
        ):
            merged["engine"] = se
        sd = (sub["device"] if sub else None) or cfg.get("device")
        if sd == "cuda" or (sd is not None and merged["device"] is None):
            merged["device"] = sd
        for flag in _BOOL_HARDWARE_FLAGS:
            if (sub and sub[flag]) or cfg.get(flag) is True:
                merged[flag] = True
        if (sub and sub["offload_layers"]) or offload_layers_active(cfg.get("offload_layers")):
            merged["offload_layers"] = True
        if (sub and sub["engram_offload"]) or cfg.get("engram_offload") in ("gpu", "ram", "ssd"):
            merged["engram_offload"] = True
        if (sub and sub["gguf_packed"]) or cfg.get("gguf_packed") is True:
            merged["gguf_packed"] = True
        exec_mode = str(cfg.get("execution_mode") or "").strip().lower()
        step_mopd = (
            kind == "mopd"
            or bool(sub and sub.get("requires_two_cuda_gpus"))
            or (
                kind == "distill"
                and (
                    cfg.get("async_distill") is True
                    or str(cfg.get("vllm_mode") or "").strip().lower() == "async"
                )
            )
        )
        if step_mopd:
            merged["requires_two_cuda_gpus"] = True
        if (
            step_mopd
            or bool(sub and sub["use_vllm"])
            or bool(cfg.get("use_vllm"))
            or cfg.get("vllm_mode") is not None
            or cfg.get("vllm_sleep_level") is not None
            or exec_mode in ("sleep_wake_1gpu", "shared_vllm_async")
        ):
            merged["use_vllm"] = True
        so = (sub["optim"] if sub else "") or str(cfg.get("optim") or "")
        if _is_cuda_only_optim(so) or (so and not merged["optim"]):
            merged["optim"] = so
        wt = cfg.get("weight_train")
        wt_off = wt is False or (
            isinstance(wt, str) and wt.strip().lower() in ("off", "false", "none")
        )
        has_harness = bool(
            (sub and sub.get("harness_cuda_steps"))
            or str(cfg.get("harness") or "").strip()
            or cfg.get("harnesses")
        )
        is_cuda_h = (
            cfg.get("weights_frozen") is not True
            and not is_local_mlx_harness_step(step)
            and (
                kind == "harness_adapter"
                or (kind == "coopt" and not wt_off)
                or (kind == "grpo" and has_harness)
            )
        )
        if is_cuda_h and kind not in harness_cuda_steps:
            harness_cuda_steps.append(kind)
    merged["harness_cuda_steps"] = tuple(harness_cuda_steps)
    return merged


def _cuda_only_settings(recipe: Any) -> list[str]:
    """List exact CUDA-only settings declared by ``recipe``."""
    f = _extract_hardware_fields(recipe)
    harness_labels = [k if "." in k else f"steps.{k}" for k in f.get("harness_cuda_steps", ())]
    common = (
        ("quantization: nf4", f["quantization"] == "nf4"),
        ("training.device: cuda", f["device"] == "cuda"),
        ("training.cpu_offload_activations", f["cpu_offload_activations"]),
        ("training.use_vllm", f["use_vllm"]),
        ("transform.kind: mopd (>=2 CUDA GPUs)", bool(f.get("requires_two_cuda_gpus"))),
    )
    if f["engine"] == "mlx":
        out = [label for label, on in common if on]
        if _is_cuda_only_optim(f["optim"]):
            out.append(f"training.optim: {f['optim']}")
        return out + harness_labels
    extra = (
        ("training.engine: unsloth", f["engine"] == "unsloth"),
        *(
            (f"training.{k}", f[k])
            for k in (
                "experts_in_4bit",
                "ple_cpu_offload",
                "offload_layers",
                "engram_offload",
                "gguf_packed",
                "use_liger_kernel",
                "padding_free",
                "activation_offloading",
                "expandable_segments",
            )
        ),
        ("fsdp", f["fsdp"]),
    )
    ordered = (*extra[:1], *common[:2], *extra[1:-1], *common[2:], extra[-1])
    out = [label for label, on in ordered if on] + harness_labels
    if _is_cuda_only_optim(f["optim"]):
        out.append(f"training.optim: {f['optim']}")
    return out


def recipe_hardware_requirement(recipe: Any) -> str | None:
    """Plain-English hardware requirement when ``recipe`` cannot run on this host, else ``None``."""
    from actuator.recipes.stages import agent_tasks_refusal

    if agent_tasks_refusal(recipe) is not None:
        return "Needs a Linux computer with Docker"
    f = _extract_hardware_fields(recipe)
    machine = detect()
    if f.get("requires_two_cuda_gpus") and _cuda_gpu_count(machine) < 2:
        return "Needs 2 or more NVIDIA graphics cards"
    if f["engine"] == "mlx" or f["quantization"] == "affine4":
        if machine.kind != "mps":
            return "Needs an Apple silicon Mac"
        return "Needs an NVIDIA graphics card" if _cuda_only_settings(recipe) else None
    return (
        "Needs an NVIDIA graphics card"
        if (machine.kind != "cuda" and _cuda_only_settings(recipe))
        else None
    )


def cuda_only_recipe_refusal(recipe: Any) -> Any | None:
    """Return an ``ActuatorRefusal`` naming CUDA-only settings on non-CUDA hosts, else ``None``."""
    machine = detect()
    if machine.kind == "cuda":
        return None
    cuda_only = _cuda_only_settings(recipe)
    if not cuda_only:
        return None
    from actuator.errors import ActuatorRefusal

    here = _WORDS.get(machine.kind, machine.kind)
    tip = (
        " On an Apple Silicon Mac, use an MLX recipe (such as sft/apple-silicon-mlx-qwen3-4b) "
        "or switch those CUDA-only settings off."
        if machine.kind == "mps"
        else " Switch those CUDA-only settings off, or run on a machine with an NVIDIA GPU."
    )
    return ActuatorRefusal(
        (
            f"This recipe requires an NVIDIA graphics card ({', '.join(cuda_only)}), and this "
            f"computer is {here}.{tip} Nothing was run."
        )
    )


def hardware_recipe_refusal(recipe: Any) -> Any | None:
    """Return an ``ActuatorRefusal`` when ``recipe`` requires hardware this host lacks, else ``None``."""
    from actuator.recipes.stages import agent_tasks_refusal

    platform_refusal = agent_tasks_refusal(recipe)
    if platform_refusal is not None:
        return platform_refusal
    f = _extract_hardware_fields(recipe)
    machine = detect()
    if f.get("requires_two_cuda_gpus"):
        cuda_gpus = _cuda_gpu_count(machine)
        if cuda_gpus < 2:
            from actuator.errors import ActuatorRefusal

            return ActuatorRefusal(
                f"This recipe requires 2 or more NVIDIA graphics cards (transform.kind: mopd), "
                f"and this computer has {cuda_gpus} CUDA GPU(s) ({_WORDS.get(machine.kind, machine.kind)}). "
                "Run on a host with 2+ NVIDIA GPUs or switch to single-GPU on-policy distill. Nothing was run."
            )
    if (f["engine"] == "mlx" or f["quantization"] == "affine4") and machine.kind != "mps":
        from actuator.errors import ActuatorRefusal

        needs = [
            lbl
            for lbl, on in (
                ("training.engine: mlx", f["engine"] == "mlx"),
                ("quantization: affine4", f["quantization"] == "affine4"),
            )
            if on
        ]
        return ActuatorRefusal(
            f"This recipe requires an Apple Silicon Mac ({', '.join(needs)}), and this computer "
            f"is {_WORDS.get(machine.kind, machine.kind)}. Train on Actuator's own engine "
            "(training.engine: actuator) instead. Nothing was run."
        )
    return cuda_only_recipe_refusal(recipe)
