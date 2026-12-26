"""Single source of truth for ``training.vllm_mode`` placement and TRL config translation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def normalize_vllm_mode(vllm_mode: Any) -> str | None:
    return (str(vllm_mode).strip().lower() or None) if vllm_mode is not None else None


def is_dedicated_vllm_server(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    return bool(use_vllm) and normalize_vllm_mode(vllm_mode) in ("server", "async")


def is_sequential_vllm(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    return bool(use_vllm) and normalize_vllm_mode(vllm_mode) == "sequential"


def is_colocated_vllm(use_vllm: Any, vllm_mode: Any) -> bool:
    return use_vllm is not False and (
        normalize_vllm_mode(vllm_mode) == "colocate"
        or (bool(use_vllm) and normalize_vllm_mode(vllm_mode) is None)
    )


def is_non_colocated_vllm(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    return bool(use_vllm) and normalize_vllm_mode(vllm_mode) in ("server", "async", "sequential")


def trl_vllm_config_kwargs(use_vllm: Any, vllm_mode: Any) -> dict[str, Any]:
    if not bool(use_vllm):
        return {}
    if is_sequential_vllm(vllm_mode, use_vllm=True):
        return {"use_vllm": False}
    if is_dedicated_vllm_server(vllm_mode, use_vllm=True):
        return {"use_vllm": True, "vllm_mode": "server"}
    mode = normalize_vllm_mode(vllm_mode)
    return {"use_vllm": True, **({"vllm_mode": mode} if mode is not None else {})}


def resolve_readback_vllm_mode(
    trainer: Any, training: Mapping[str, Any]
) -> tuple[bool | None, str | None]:
    mode = getattr(trainer, "actuator_vllm_mode", None)
    return (True, mode) if mode else (training.get("use_vllm"), training.get("vllm_mode"))
