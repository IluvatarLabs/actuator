"""Single source of truth for ``training.vllm_mode`` placement and TRL config translation.

Pure Python standard library only (zero top-level ``torch``, ``transformers``, ``trl``, or
``vllm`` imports) so CLI, recipe schema, hardware/memory planners, compatibility checks, and
trainer builders all classify ``colocate`` / ``server`` / ``async`` / ``sequential`` identically.

Placement semantics:
- ``colocate`` (or unset when ``use_vllm: true``): in-process vLLM sharing GPU VRAM
  simultaneously with the trainer (TRL colocate, PocketRL ``shared``/``sleep``, or Unsloth).
- ``server``: persistent dedicated HTTP vLLM server (separate GPU via ``cli/launch.py`` or
  external ``vllm_server_base_url``) driven by TRL's ``GRPOTrainer``.
- ``async``: persistent dedicated HTTP vLLM server (separate GPU via ``cli/launch.py`` or
  external ``vllm_server_base_url``) driven by Actuator's ``AsyncAgenticGRPOTrainer``.
- ``sequential``: single-GPU stop-and-swap time-sliced rollout server (policy pauses to CPU ->
  rollout backend runs with full GPU VRAM -> backend stops & VRAM verified clear -> optional
  sequential non-same-family judge -> trainer resumes for off-policy IS updates). Never shares
  GPU VRAM simultaneously with the trainer and never passes raw ``"sequential"`` to TRL's
  ``GRPOConfig``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "VLLM_MODES",
    "is_colocated_vllm",
    "is_dedicated_vllm_server",
    "is_non_colocated_vllm",
    "is_sequential_vllm",
    "normalize_vllm_mode",
    "resolve_readback_vllm_mode",
    "trl_vllm_config_kwargs",
    "uses_dedicated_vllm_memory_share",
]

VLLM_MODES: tuple[str, ...] = ("colocate", "server", "async", "sequential")


def normalize_vllm_mode(vllm_mode: Any) -> str | None:
    """Return a canonical lowercase ``vllm_mode`` string or ``None`` when unset."""
    if vllm_mode is None:
        return None
    text = str(vllm_mode).strip().lower()
    return text or None


def is_dedicated_vllm_server(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    """Whether vLLM runs as a persistent dedicated HTTP server (``server`` or ``async``).

    Returns ``False`` for ``colocate`` and ``sequential`` (both run on the training GPU rather
    than allocating an extra dedicated vLLM server GPU in ``cli/launch.py``).
    """
    if use_vllm is False or not bool(use_vllm):
        return False
    vllm_mode = normalize_vllm_mode(vllm_mode)
    return vllm_mode in ("server", "async")


def is_sequential_vllm(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    """Whether vLLM runs in single-GPU stop-and-swap ``sequential`` mode."""
    if use_vllm is False or not bool(use_vllm):
        return False
    return normalize_vllm_mode(vllm_mode) == "sequential"


def is_colocated_vllm(use_vllm: Any, vllm_mode: Any) -> bool:
    """Whether vLLM is resident in-process on the training GPU simultaneously with training.

    Explicit ``use_vllm is False`` always disables vLLM regardless of any stale ``vllm_mode``.
    Explicit ``vllm_mode == "colocate"`` is colocated; ``use_vllm: true`` with an unset
    ``vllm_mode`` defaults to TRL's colocated mode. ``server``, ``async``, and ``sequential``
    are never colocated.
    """
    if use_vllm is False:
        return False
    mode = normalize_vllm_mode(vllm_mode)
    if mode == "colocate":
        return True
    return bool(use_vllm) and mode is None


def is_non_colocated_vllm(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    """Whether vLLM runs outside the training process (``server``, ``async``, or ``sequential``)."""
    if use_vllm is False or not bool(use_vllm):
        return False
    return is_dedicated_vllm_server(vllm_mode, use_vllm=True) or is_sequential_vllm(
        vllm_mode, use_vllm=True
    )


def uses_dedicated_vllm_memory_share(vllm_mode: Any, *, use_vllm: Any = True) -> bool:
    """Whether vLLM gets a full dedicated GPU memory share (``SERVER_VLLM_SHARE``) while running.

    True for ``server`` and ``async`` (separate GPU) AND ``sequential`` (time-sliced full GPU
    while the policy trainer is paused on CPU).
    """
    return is_non_colocated_vllm(vllm_mode, use_vllm=use_vllm)


def trl_vllm_config_kwargs(use_vllm: Any, vllm_mode: Any) -> dict[str, Any]:
    """Translate Actuator's ``(use_vllm, vllm_mode)`` into safe kwargs for TRL configs.

    TRL's ``GRPOConfig`` / ``DistillationConfig`` / ``SDPOConfig`` only accept
    ``vllm_mode`` in ``("colocate", "server")``:
    - ``sequential``: returns ``{"use_vllm": False}`` so TRL never rejects ``"sequential"``,
      never initializes an in-process colocated ``vllm.LLM``, and never connects to a default
      HTTP server at ``__init__`` time. ``SequentialGRPOTrainer`` owns the stop-and-swap
      subprocess lifecycle and stamps ``actuator_vllm_mode = "sequential"`` for readback.
    - ``server`` / ``async``: returns ``{"use_vllm": True, "vllm_mode": "server"}``.
    - ``colocate`` / unset: returns ``{"use_vllm": True}`` (plus ``"vllm_mode": "colocate"``
      when explicitly requested).
    """
    if not bool(use_vllm):
        return {}
    if is_sequential_vllm(vllm_mode, use_vllm=True):
        return {"use_vllm": False}
    if is_dedicated_vllm_server(vllm_mode, use_vllm=True):
        return {"use_vllm": True, "vllm_mode": "server"}
    mode = normalize_vllm_mode(vllm_mode)
    out: dict[str, Any] = {"use_vllm": True}
    if mode is not None:
        out["vllm_mode"] = mode
    return out


def resolve_readback_vllm_mode(
    trainer: Any,
    training: Mapping[str, Any],
) -> tuple[bool | None, str | None]:
    """Recover Actuator's canonical ``(use_vllm, vllm_mode)`` for ``receipt.json`` readback.

    Preserves ``"sequential"`` (even though TRL's ``GRPOConfig`` received ``use_vllm=False``)
    and ``"async"`` (even though TRL's ``GRPOConfig`` received ``vllm_mode="server"``).
    """
    stamped = normalize_vllm_mode(getattr(trainer, "actuator_vllm_mode", None))
    if stamped == "sequential":
        return True, "sequential"
    if stamped == "async":
        return True, "async"
    use_vllm = training.get("use_vllm")
    raw_mode = training.get("vllm_mode")
    if use_vllm and normalize_vllm_mode(raw_mode) == "server":
        if type(trainer).__name__ == "AsyncAgenticGRPOTrainer" or any(
            cls.__name__ == "AsyncAgenticGRPOTrainer" for cls in type(trainer).__mro__
        ):
            return True, "async"
    return use_vllm, raw_mode
