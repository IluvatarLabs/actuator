"""Native Apple Silicon MLX online harness-adapter GRPO trainer and helpers.

Pure-Python configuration, Apple Silicon Docker VM memory accounting, success-gated
efficiency reward shaping, and segment-aware advantage broadcasting live at module
scope with zero top-level ``mlx``, ``mlx_lm``, or ``torch`` imports so validation and
tests run on any platform. All MLX operations load ``mlx`` and ``mlx_lm`` lazily.
"""

from __future__ import annotations

import json
import math
import re
import time
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.harness.contracts import (
    RolloutResult,
    reasoning_control,
    reasoning_setting,
)

__all__ = [
    "BaseReferenceContext",
    "MLXHarnessGRPOTrainer",
    "MLXHarnessRLConfig",
    "MLXRolloutEpisode",
    "MLXStepMetrics",
    "apply_mlx_lora",
    "broadcast_segment_advantages",
    "chunked_sequence_logprobs",
    "collate_episodes_to_batch",
    "compute_group_advantages",
    "detect_docker_vm_ram_gib",
    "mac_room_with_docker",
    "save_mlx_adapter",
]

_GIB = float(1024**3)
_VALID_TOKEN_WEIGHT_MODES: tuple[str, ...] = ("uniform", "dr_grpo")
_VALID_QUANTIZATIONS: tuple[str, ...] = ("affine4", "4bit", "8bit")
_COLIMA_MEMORY_RE = re.compile(
    r"^\s*memory\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)\s*(gib|gb|g|mib|mb|m)?['\"]?\s*(?:#.*)?$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Pure-Python Configuration & Episode Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MLXHarnessRLConfig:
    """Configuration for native Apple Silicon MLX online harness-adapter GRPO."""

    model: str
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_layers: int = 16
    learning_rate: float = 1e-5
    group_size: int = 4
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    logprob_chunk_size: int = 128
    token_weight_mode: Literal["uniform", "dr_grpo"] = "uniform"
    efficiency_weight: float = 0.0
    efficiency_budget_calls: int = 30
    max_seq_len: int = 4096
    max_grad_norm: float = 1.0
    seed: int = 42
    reasoning_effort: str | None = None
    quantization: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty model identifier or local directory path")
        if isinstance(self.lora_rank, bool) or self.lora_rank < 1:
            raise ValueError(f"lora_rank must be an integer >= 1, got {self.lora_rank!r}")
        if not math.isfinite(self.lora_alpha) or self.lora_alpha <= 0.0:
            raise ValueError(f"lora_alpha must be finite and > 0, got {self.lora_alpha!r}")
        if isinstance(self.lora_layers, bool) or self.lora_layers < 1:
            raise ValueError(f"lora_layers must be an integer >= 1, got {self.lora_layers!r}")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {self.learning_rate!r}")
        if isinstance(self.group_size, bool) or self.group_size < 1:
            raise ValueError(f"group_size must be an integer >= 1, got {self.group_size!r}")
        if not math.isfinite(self.kl_beta) or self.kl_beta < 0.0:
            raise ValueError(f"kl_beta must be finite and >= 0, got {self.kl_beta!r}")
        if not math.isfinite(self.clip_eps) or self.clip_eps <= 0.0:
            raise ValueError(f"clip_eps must be finite and > 0, got {self.clip_eps!r}")
        if isinstance(self.logprob_chunk_size, bool) or self.logprob_chunk_size < 1:
            raise ValueError(
                f"logprob_chunk_size must be an integer >= 1, got {self.logprob_chunk_size!r}"
            )
        if self.token_weight_mode not in _VALID_TOKEN_WEIGHT_MODES:
            raise ValueError(
                f"token_weight_mode must be one of {_VALID_TOKEN_WEIGHT_MODES}, "
                f"got {self.token_weight_mode!r}"
            )
        if not math.isfinite(self.efficiency_weight) or self.efficiency_weight < 0.0:
            raise ValueError(
                f"efficiency_weight must be finite and >= 0, got {self.efficiency_weight!r}"
            )
        if isinstance(self.efficiency_budget_calls, bool) or self.efficiency_budget_calls < 1:
            raise ValueError(
                "efficiency_budget_calls must be an integer >= 1, "
                f"got {self.efficiency_budget_calls!r}"
            )
        if isinstance(self.max_seq_len, bool) or self.max_seq_len < 2:
            raise ValueError(f"max_seq_len must be an integer >= 2, got {self.max_seq_len!r}")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be finite and > 0, got {self.max_grad_norm!r}")
        normalized_effort = reasoning_control(self.reasoning_effort)
        object.__setattr__(self, "reasoning_effort", normalized_effort)
        if self.quantization is not None:
            if not isinstance(self.quantization, str):
                raise ValueError(
                    f"quantization must be None or one of {_VALID_QUANTIZATIONS}, "
                    f"got {self.quantization!r}"
                )
            q_norm = self.quantization.strip().lower()
            if q_norm in ("", "none"):
                object.__setattr__(self, "quantization", None)
            elif q_norm in _VALID_QUANTIZATIONS:
                object.__setattr__(self, "quantization", q_norm)
            else:
                raise ValueError(
                    f"Unsupported MLX quantization {self.quantization!r}; expected None or one "
                    f"of {_VALID_QUANTIZATIONS}."
                )

    @property
    def lora_scale(self) -> float:
        """MLX LoRA scaling factor ``lora_alpha / lora_rank``."""
        return float(self.lora_alpha) / float(self.lora_rank)

    def lora_parameters(self) -> dict[str, Any]:
        """Exact ``mlx_lm.tuner.utils.linear_to_lora_layers`` config mapping."""
        return {
            "rank": int(self.lora_rank),
            "scale": self.lora_scale,
            "dropout": 0.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_scale": self.lora_scale,
            "lora_layers": self.lora_layers,
            "learning_rate": self.learning_rate,
            "group_size": self.group_size,
            "kl_beta": self.kl_beta,
            "clip_eps": self.clip_eps,
            "logprob_chunk_size": self.logprob_chunk_size,
            "token_weight_mode": self.token_weight_mode,
            "efficiency_weight": self.efficiency_weight,
            "efficiency_budget_calls": self.efficiency_budget_calls,
            "max_seq_len": self.max_seq_len,
            "max_grad_norm": self.max_grad_norm,
            "seed": self.seed,
            "reasoning_effort": self.reasoning_effort,
            "trained_reasoning": reasoning_setting(self.reasoning_effort),
            "quantization": self.quantization,
        }


@dataclass(frozen=True)
class MLXRolloutEpisode:
    """One tokenized rollout (or compaction segment) consumed by :class:`MLXHarnessGRPOTrainer`."""

    prompt_ids: tuple[int, ...] = ()
    completion_ids: tuple[int, ...] = ()
    old_logprobs: tuple[float, ...] = ()
    correctness: float = 0.0
    n_tool_calls: int = 0
    ok: bool = True
    infra_error: str | None = None
    guard_blocks: int = 0
    episode_id: str | None = None
    segment_idx: int = 0
    group_id: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MLXStepMetrics:
    """Structured metrics emitted by a single MLX GRPO optimizer step."""

    step: int
    loss: float
    pg_loss: float
    mean_kl: float
    grad_norm: float
    mean_advantage: float
    mean_correctness: float
    active_tokens: int
    clip_frac: float
    skipped: bool = False
    peak_memory_gib: float = 0.0
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "loss": round(self.loss, 6),
            "pg_loss": round(self.pg_loss, 6),
            "mean_kl": round(self.mean_kl, 6),
            "grad_norm": round(self.grad_norm, 6),
            "mean_advantage": round(self.mean_advantage, 6),
            "mean_correctness": round(self.mean_correctness, 6),
            "active_tokens": self.active_tokens,
            "clip_frac": round(self.clip_frac, 6),
            "skipped": self.skipped,
            "peak_memory_gib": round(self.peak_memory_gib, 4),
            "wall_s": round(self.wall_s, 4),
        }


# ---------------------------------------------------------------------------
# 2. Apple Silicon Docker VM Memory Accounting (Read-Only)
# ---------------------------------------------------------------------------


def _positive_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) and f > 0.0 else None
    if isinstance(value, str):
        try:
            f = float(value.strip())
        except ValueError:
            return None
        return f if math.isfinite(f) and f > 0.0 else None
    return None


def _extract_mib_or_gib_from_json(data: Mapping[str, Any]) -> float | None:
    for mib_key in ("MemoryMiB", "memoryMiB", "memory_mib", "memory_mb"):
        val = _positive_finite_float(data.get(mib_key))
        if val is not None:
            return val / 1024.0
    for gib_key in ("MemoryGiB", "memoryGiB", "memory_gib"):
        val = _positive_finite_float(data.get(gib_key))
        if val is not None:
            return val
    return None


def _read_docker_desktop_ram_gib(home: Path) -> float | None:
    base = home / "Library" / "Group Containers" / "group.com.docker"
    for filename in ("settings-store.json", "settings.json"):
        path = base / filename
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(raw, Mapping):
            gib = _extract_mib_or_gib_from_json(raw)
            if gib is not None:
                return gib
    return None


def _read_orbstack_ram_gib(home: Path) -> float | None:
    candidates = (
        home / "Library" / "Group Containers" / "HUAQ24HBR6.dev.orbstack" / "config.json",
        home / ".orbstack" / "config" / "docker.json",
        home / ".orbstack" / "config" / "config.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, Mapping):
            continue
        gib = _extract_mib_or_gib_from_json(raw)
        if gib is not None:
            return gib
        machine = raw.get("machine")
        if isinstance(machine, Mapping):
            gib = _extract_mib_or_gib_from_json(machine)
            if gib is not None:
                return gib
    return None


def _read_colima_ram_gib(home: Path) -> float | None:
    candidates = (
        home / ".colima" / "default" / "colima.yaml",
        home / ".config" / "colima" / "default" / "colima.yaml",
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith((" ", "\t")):
                continue
            match = _COLIMA_MEMORY_RE.match(line)
            if not match:
                continue
            amount = _positive_finite_float(match.group(1))
            if amount is None:
                continue
            unit = (match.group(2) or "gib").lower()
            if unit in ("mib", "mb", "m"):
                return amount / 1024.0
            return amount
    return None


def _docker_desktop_socket_active(home: Path) -> bool:
    sockets = (
        home / ".docker" / "run" / "docker.sock",
        home / "Library" / "Containers" / "com.docker.docker" / "Data" / "docker-cli.sock",
    )
    return any(sock.exists() for sock in sockets)


def _orbstack_socket_active(home: Path) -> bool:
    return (home / ".orbstack" / "run" / "docker.sock").exists()


def _colima_socket_active(home: Path) -> bool:
    sockets = (
        home / ".colima" / "default" / "docker.sock",
        home / ".config" / "colima" / "default" / "docker.sock",
    )
    return any(sock.exists() for sock in sockets)


def detect_docker_vm_ram_gib(
    *,
    home: Path | None = None,
    only_running: bool = False,
) -> float:
    """Inspect Docker Desktop, OrbStack, or Colima VM memory allocation in GiB (read-only).

    Never starts a container VM or daemon. Prefers a runtime whose local Unix socket is
    active; when ``only_running=False`` (default), falls back to reading configured VM
    memory limits from Docker Desktop (``settings-store.json`` / ``settings.json``),
    OrbStack, or Colima config files under ``home``. Returns ``0.0`` when none is present.
    """
    root = Path(home).expanduser() if home is not None else Path.home()
    probes = (
        (_docker_desktop_socket_active, _read_docker_desktop_ram_gib),
        (_orbstack_socket_active, _read_orbstack_ram_gib),
        (_colima_socket_active, _read_colima_ram_gib),
    )
    for is_active, reader in probes:
        if is_active(root):
            gib = reader(root)
            if gib is not None:
                return gib
    if only_running:
        return 0.0
    for _is_active, reader in probes:
        gib = reader(root)
        if gib is not None:
            return gib
    return 0.0


def mac_room_with_docker(
    total_ram_gib: float | None = None,
    docker_vm_gib: float | None = None,
    *,
    home: Path | None = None,
    only_running: bool = False,
) -> float:
    """Available Apple Silicon MLX memory in GiB after subtracting container VM RAM.

    When ``total_ram_gib`` is omitted, queries :func:`actuator.recipes.hardware.mac_room`
    (Metal's ``recommendedMaxWorkingSetSize`` in bytes), falling back to host memory when
    unavailable. When ``docker_vm_gib`` is omitted, detects Docker Desktop, OrbStack, or
    Colima allocation via :func:`detect_docker_vm_ram_gib`. Clamps cleanly at ``>= 0.0``.
    """
    if total_ram_gib is not None:
        if (
            isinstance(total_ram_gib, bool)
            or not math.isfinite(total_ram_gib)
            or total_ram_gib < 0.0
        ):
            raise ValueError(f"total_ram_gib must be finite and >= 0, got {total_ram_gib!r}")
        base_gib = float(total_ram_gib)
    else:
        from actuator.recipes import hardware

        room_bytes = hardware.mac_room()
        if room_bytes is not None and room_bytes > 0:
            base_gib = room_bytes / _GIB
        else:
            host_bytes = hardware.host_memory()
            base_gib = (host_bytes / _GIB) if (host_bytes is not None and host_bytes > 0) else 0.0

    if docker_vm_gib is not None:
        if (
            isinstance(docker_vm_gib, bool)
            or not math.isfinite(docker_vm_gib)
            or docker_vm_gib < 0.0
        ):
            raise ValueError(f"docker_vm_gib must be finite and >= 0, got {docker_vm_gib!r}")
        vm_gib = float(docker_vm_gib)
    else:
        vm_gib = detect_docker_vm_ram_gib(home=home, only_running=only_running)

    return max(0.0, base_gib - vm_gib)


# ---------------------------------------------------------------------------
# 3. Efficiency-Shaped Group Advantages & Segment-Aware Broadcasting
# ---------------------------------------------------------------------------


def _ep_field(ep: Any, key: str, default: Any = None) -> Any:
    if isinstance(ep, Mapping):
        return ep.get(key, default)
    return getattr(ep, key, default)


def _ep_ok(ep: Any) -> bool:
    ok = bool(_ep_field(ep, "ok", True))
    infra_error = _ep_field(ep, "infra_error", None)
    corr = _ep_field(ep, "correctness", 0.0)
    try:
        corr_f = float(corr)
    except (TypeError, ValueError):
        return False
    return ok and infra_error is None and math.isfinite(corr_f)


def _ep_guard_blocked(ep: Any) -> bool:
    blocks = int(_ep_field(ep, "guard_blocks", 0) or 0)
    if blocks > 0:
        return True
    turns = _ep_field(ep, "turns", ()) or ()
    return any(bool(_ep_field(t, "guard_blocked", False)) for t in turns)


def _ep_correctness(ep: Any) -> float:
    if _ep_guard_blocked(ep):
        return 0.0
    return float(_ep_field(ep, "correctness", 0.0))


def _ep_tool_calls(ep: Any) -> int:
    direct = int(_ep_field(ep, "n_tool_calls", 0) or 0)
    turns = _ep_field(ep, "turns", ()) or ()
    turn_calls = sum(len(_ep_field(t, "tool_calls", ()) or ()) for t in turns)
    return max(0, direct, turn_calls)


def _ep_segment_idx(ep: Any, fallback: int) -> int:
    raw = _ep_field(ep, "segment_idx", None)
    if raw is None:
        raw = _ep_field(ep, "segment_index", None)
    if raw is None or isinstance(raw, bool):
        return fallback
    return int(raw)


def _ep_group_id(ep: Any) -> str:
    raw = _ep_field(ep, "group_id", None)
    if raw is None or not str(raw).strip():
        return "default"
    return str(raw)


def _ep_episode_key(ep: Any, idx: int) -> tuple[str, Any]:
    gid = _ep_group_id(ep)
    raw = _ep_field(ep, "episode_id", None)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return gid, f"__row_{idx}"
    return gid, raw


def _validate_advantage_args(
    *,
    efficiency_weight: float,
    efficiency_budget_calls: float,
    token_weight_mode: str,
    spread_eps: float,
) -> None:
    if not math.isfinite(efficiency_weight) or efficiency_weight < 0.0:
        raise ValueError(
            f"efficiency_weight must be finite and >= 0.0, got {efficiency_weight!r}"
        )
    if not math.isfinite(efficiency_budget_calls) or efficiency_budget_calls <= 0.0:
        raise ValueError(
            f"efficiency_budget_calls must be finite and > 0, got {efficiency_budget_calls!r}"
        )
    if token_weight_mode not in _VALID_TOKEN_WEIGHT_MODES:
        raise ValueError(
            f"token_weight_mode must be one of {_VALID_TOKEN_WEIGHT_MODES}, "
            f"got {token_weight_mode!r}"
        )
    if not math.isfinite(spread_eps) or spread_eps < 0.0:
        raise ValueError(f"spread_eps must be finite and >= 0.0, got {spread_eps!r}")


def _logical_episode_buckets(
    episodes: Sequence[MLXRolloutEpisode | RolloutResult | Mapping[str, Any]],
) -> dict[str, list[tuple[Any, list[int]]]]:
    """Group episode indices by ``(group_id, episode_id)`` preserving first-seen order."""
    by_group: dict[str, dict[Any, list[int]]] = {}
    for idx, ep in enumerate(episodes):
        gid, ep_key = _ep_episode_key(ep, idx)
        by_group.setdefault(gid, {}).setdefault(ep_key, []).append(idx)
    return {gid: list(buckets.items()) for gid, buckets in by_group.items()}


def _terminal_index(
    episodes: Sequence[Any],
    indices: Sequence[int],
) -> int:
    """Choose the terminal segment of a logical episode (highest ``segment_idx``, tie-break last)."""
    best_idx = indices[0]
    best_key = (_ep_segment_idx(episodes[best_idx], 0), best_idx)
    for pos, idx in enumerate(indices[1:], start=1):
        cand_key = (_ep_segment_idx(episodes[idx], pos), idx)
        if cand_key >= best_key:
            best_idx = idx
            best_key = cand_key
    return best_idx


def broadcast_segment_advantages(
    episodes: Sequence[MLXRolloutEpisode | RolloutResult | Mapping[str, Any]],
    *,
    episode_advantages: Mapping[Any, float] | None = None,
    efficiency_weight: float = 0.0,
    efficiency_budget_calls: int = 30,
    token_weight_mode: Literal["uniform", "dr_grpo"] = "uniform",
    spread_eps: float = 1e-6,
) -> tuple[list[float], list[float]]:
    """Compute or broadcast episode-level advantages and prompt-equal segment weights.

    Episodes sharing an ``episode_id`` (compaction or subagent forks) inherit the terminal
    segment's group advantage identically so unequal compaction counts never skew the group
    baseline. Each valid prompt group's ``segment_weights`` sum to ``1.0``, split equally
    across valid logical episodes and then equally across each episode's valid segments
    (``1.0 / (n_valid_episodes * n_valid_segments_in_episode)``).
    """
    _validate_advantage_args(
        efficiency_weight=efficiency_weight,
        efficiency_budget_calls=float(efficiency_budget_calls),
        token_weight_mode=token_weight_mode,
        spread_eps=spread_eps,
    )
    n = len(episodes)
    if n == 0:
        return [], []

    advantages = [0.0] * n
    segment_weights = [0.0] * n
    grouped = _logical_episode_buckets(episodes)

    for buckets in grouped.values():
        # Evaluate logical episode validity and terminal outcome once per episode_id.
        logical_valid: list[tuple[Any, list[int], list[int], float, int]] = []
        for ep_key, indices in buckets:
            term_idx = _terminal_index(episodes, indices)
            term_ep = episodes[term_idx]
            has_infra = any(_ep_field(episodes[i], "infra_error", None) is not None for i in indices)
            if has_infra or not _ep_ok(term_ep):
                continue
            valid_seg_indices = [i for i in indices if _ep_ok(episodes[i])]
            if not valid_seg_indices:
                continue
            any_guard = any(_ep_guard_blocked(episodes[i]) for i in indices)
            corr = 0.0 if any_guard else _ep_correctness(term_ep)
            calls = _ep_tool_calls(term_ep)
            logical_valid.append((ep_key, indices, valid_seg_indices, corr, calls))

        n_valid_ep = len(logical_valid)
        if n_valid_ep == 0:
            continue

        # Assign prompt-equal denominator weights across valid logical episodes & segments.
        for _ep_key, _indices, valid_seg_indices, _corr, _calls in logical_valid:
            seg_w = 1.0 / (float(n_valid_ep) * float(len(valid_seg_indices)))
            for seg_i in valid_seg_indices:
                segment_weights[seg_i] = seg_w

        if episode_advantages is not None:
            for ep_key, _indices, valid_seg_indices, _corr, _calls in logical_valid:
                if ep_key not in episode_advantages:
                    raise KeyError(
                        f"Unknown episode_id {ep_key!r} in episode_advantages mapping"
                    )
                adv_val = float(episode_advantages[ep_key])
                if not math.isfinite(adv_val):
                    adv_val = 0.0
                for seg_i in valid_seg_indices:
                    advantages[seg_i] = adv_val
            continue

        # Zero-correctness-spread gate: disable efficiency shaping and emit 0 advantage
        # when all valid logical episodes in the group share equal correctness.
        valid_corrs = [corr for _k, _idx, _vs, corr, _calls in logical_valid]
        if n_valid_ep < 2 or (max(valid_corrs) - min(valid_corrs)) <= spread_eps:
            continue

        budget = float(efficiency_budget_calls)
        shaped_rewards: list[float] = []
        for _ep_key, _indices, _vs, corr, calls in logical_valid:
            if efficiency_weight > 0.0 and corr >= 1.0:
                eff = max(0.0, min(1.0, 1.0 - (calls / budget)))
                shaped_rewards.append(corr + efficiency_weight * eff)
            else:
                shaped_rewards.append(corr)

        mean_r = sum(shaped_rewards) / float(n_valid_ep)
        if token_weight_mode == "dr_grpo":
            ep_advs = [r - mean_r for r in shaped_rewards]
        else:
            var_r = sum((r - mean_r) ** 2 for r in shaped_rewards) / float(n_valid_ep)
            std_r = math.sqrt(var_r)
            if std_r <= 1e-12:
                ep_advs = [0.0] * n_valid_ep
            else:
                ep_advs = [(r - mean_r) / (std_r + 1e-8) for r in shaped_rewards]

        for (_ep_key, _indices, valid_seg_indices, _corr, _calls), adv_val in zip(
            logical_valid, ep_advs, strict=True
        ):
            for seg_i in valid_seg_indices:
                advantages[seg_i] = adv_val

    return advantages, segment_weights


def compute_group_advantages(
    episodes: Sequence[MLXRolloutEpisode | RolloutResult | Mapping[str, Any]],
    *,
    efficiency_weight: float = 0.0,
    efficiency_budget_calls: int = 30,
    token_weight_mode: Literal["uniform", "dr_grpo"] = "uniform",
    spread_eps: float = 1e-6,
) -> list[float]:
    """Compute success-gated efficiency-shaped GRPO advantages for a prompt group.

    Shaping formula on valid logical episodes when ``max(c) - min(c) > spread_eps``:
    ``r = c + efficiency_weight * 1[c >= 1.0] * clip(1 - n_calls / B, 0, 1)``.
    When valid logical episodes share equal correctness within ``spread_eps``, shaping is
    disabled and all advantages are ``0.0``. Multi-segment episodes sharing ``episode_id``
    are grouped at episode granularity and inherit the terminal episode's advantage.
    """
    advantages, _weights = broadcast_segment_advantages(
        episodes,
        efficiency_weight=efficiency_weight,
        efficiency_budget_calls=efficiency_budget_calls,
        token_weight_mode=token_weight_mode,
        spread_eps=spread_eps,
    )
    return advantages


# ---------------------------------------------------------------------------
# 4. Lazy MLX LoRA Setup, Zero-Copy Reference Context & Chunked Logprobs
# ---------------------------------------------------------------------------


def _assert_no_dora_modules(model: Any) -> None:
    from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear

    dora_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, (DoRALinear, DoRAEmbedding))
    ]
    if dora_names:
        sample = ", ".join(dora_names[:4])
        raise ValueError(
            "Zero-copy adapter-toggle reference scoring forbids DoRA layers "
            f"(found DoRALinear/DoRAEmbedding at {sample}) because learned magnitude "
            "vectors scale outputs even when scale=0.0. Use standard LoRA (use_dora=False)."
        )


def _quantize_mlx_model(model: Any, quantization: str | None) -> bool:
    """Quantize linear/embedding layers in place for MLX QLoRA before attaching LoRA adapters.

    Skips quantization if the loaded model already contains ``nn.QuantizedLinear`` layers.
    Returns ``True`` when quantization was applied, ``False`` otherwise.
    """
    if quantization is None:
        return False
    q_norm = str(quantization).strip().lower()
    if q_norm in ("", "none"):
        return False
    if q_norm in ("affine4", "4bit"):
        bits = 4
    elif q_norm == "8bit":
        bits = 8
    else:
        raise ValueError(
            f"Unsupported MLX quantization {quantization!r}; expected None or one of "
            f"{_VALID_QUANTIZATIONS}."
        )

    import mlx.core as mx
    from mlx import nn

    if any(isinstance(mod, nn.QuantizedLinear) for _name, mod in model.named_modules()):
        return False

    group_size = 64
    model_predicate = getattr(model, "quant_predicate", None)

    def _predicate(path: str, mod: Any) -> Any:
        if not hasattr(mod, "to_quantized"):
            return False
        weight = getattr(mod, "weight", None)
        shape = getattr(weight, "shape", ()) if weight is not None else ()
        if not shape or int(shape[-1]) % group_size != 0:
            return False
        if callable(model_predicate):
            return model_predicate(path, mod)
        return True

    nn.quantize(
        model,
        group_size=group_size,
        bits=bits,
        mode="affine",
        class_predicate=_predicate,
    )
    mx.eval(model.parameters())
    return True


def apply_mlx_lora(model: Any, config: MLXHarnessRLConfig) -> tuple[int, dict[str, Any]]:
    """Freeze base weights and apply standard MLX LoRA (never DoRA) to ``model``."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    layers = getattr(model, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError(f"Model {type(model).__name__} exposes no transformer layers for LoRA")
    num_layers = min(int(config.lora_layers), len(layers))
    lora_params = config.lora_parameters()

    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
    _assert_no_dora_modules(model)
    return num_layers, lora_params


class BaseReferenceContext:
    """Zero-copy base-reference context that disables LoRA scales in place and restores them.

    Explicitly rejects DoRA modules (``DoRALinear`` / ``DoRAEmbedding``) because their
    learned magnitude parameter ``m`` alters forward outputs even when ``scale == 0.0``.
    Collects every ``LoRALinear``, ``LoRAEmbedding``, and ``LoRASwitchLinear`` in the model,
    sets ``scale = 0.0`` (and switches to ``eval()`` if any dropout module has ``p > 0``),
    and guarantees exact restoration of scales and training mode in ``__exit__``.
    """

    def __init__(self, model: Any) -> None:
        self._model = model
        self._saved_scales: list[tuple[Any, Any]] = []
        self._saved_training: list[tuple[Any, bool]] | None = None

    def __enter__(self) -> Any:
        from mlx import nn
        from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear

        _assert_no_dora_modules(self._model)
        modules = list(self._model.named_modules())
        lora_mods = [
            (mod, mod.scale)
            for _name, mod in modules
            if isinstance(mod, (LoRALinear, LoRAEmbedding, LoRASwitchLinear))
        ]
        has_dropout = any(
            isinstance(mod, nn.Dropout) and float(getattr(mod, "_p_1", 1.0)) < 1.0
            for _name, mod in modules
        )
        self._saved_scales = lora_mods
        self._saved_training = (
            [(mod, bool(mod.training)) for _name, mod in modules] if has_dropout else None
        )
        try:
            for mod, _orig_scale in self._saved_scales:
                mod.scale = 0.0
            if has_dropout:
                self._model.eval()
        except Exception:
            self._restore()
            raise
        return self._model

    def _restore(self) -> None:
        for mod, orig_scale in self._saved_scales:
            mod.scale = orig_scale
        if self._saved_training is not None:
            for mod, was_training in self._saved_training:
                mod.train(was_training)
        self._saved_scales = []
        self._saved_training = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> Literal[False]:
        self._restore()
        return False


def _resolve_backbone_and_head(model: Any) -> tuple[Any, Any, bool, float | None]:
    """Structurally resolve ``(backbone, head_module, use_as_linear, logit_softcap)``.

    Handles both direct text models (``Qwen3``, ``Llama``, ``Gemma2``, ``Mistral``) and
    nested language-model wrappers (``Qwen3.5``, ``Gemma3``, ``Gemma4``, ``Mistral3``).
    Raises ``RuntimeError`` rather than falling back to full ``(B, T, V)`` logit projection.
    """
    lm = getattr(model, "language_model", model)
    backbone = getattr(lm, "model", None)
    if backbone is None or not callable(backbone):
        raise RuntimeError(
            f"Cannot structurally resolve backbone (.model) on {type(model).__name__} "
            f"(resolved language_model={type(lm).__name__}); refusing to materialize full "
            "(B, T, V) logits."
        )

    args = getattr(lm, "args", None)
    tied = getattr(args, "tie_word_embeddings", None)
    if tied is None:
        tied = getattr(lm, "tie_word_embeddings", None)

    lm_head = getattr(lm, "lm_head", None)
    embed_tokens = getattr(backbone, "embed_tokens", None)

    if tied is True:
        if embed_tokens is None or not callable(getattr(embed_tokens, "as_linear", None)):
            raise RuntimeError(
                f"{type(lm).__name__} declares tie_word_embeddings=True but backbone "
                f"{type(backbone).__name__} lacks embed_tokens.as_linear."
            )
        head_mod = embed_tokens
        use_as_linear = True
    elif lm_head is not None and callable(lm_head):
        head_mod = lm_head
        use_as_linear = False
    elif embed_tokens is not None and callable(getattr(embed_tokens, "as_linear", None)):
        head_mod = embed_tokens
        use_as_linear = True
    else:
        raise RuntimeError(
            f"Cannot structurally resolve LM head (.lm_head or .model.embed_tokens.as_linear) "
            f"on {type(lm).__name__}; refusing to materialize full (B, T, V) logits."
        )

    softcap = getattr(lm, "final_logit_softcapping", None)
    if softcap is None:
        softcap = getattr(args, "final_logit_softcapping", None)
    cap_val: float | None = None
    if softcap is not None:
        cap_f = float(softcap)
        if math.isfinite(cap_f) and cap_f > 0.0:
            cap_val = cap_f

    return backbone, head_mod, use_as_linear, cap_val


def _project_logits(
    head_mod: Any,
    h_chunk: Any,
    *,
    use_as_linear: bool,
    softcap: float | None,
) -> Any:
    import mlx.core as mx

    logits = head_mod.as_linear(h_chunk) if use_as_linear else head_mod(h_chunk)
    logits = logits.astype(mx.float32)
    if softcap is not None:
        logits = mx.tanh(logits / softcap) * softcap
    return logits


def chunked_sequence_logprobs(
    model: Any,
    tokens: Any,
    prompt_lens: Sequence[int] | Any,
    chunk_size: int = 128,
    *,
    seq_lens: Sequence[int] | Any | None = None,
    use_checkpoint: bool = True,
    temperature: float = 1.0,
) -> tuple[Any, Any]:
    """Compute exact per-token completion log-probabilities in sequence chunks.

    For ``tokens`` of shape ``(B, L)``, inputs are ``tokens[:, :-1]`` predicting targets
    ``tokens[:, 1:]``. Completion token at original position ``pos`` (``prompt_len <= pos <
    seq_len``, requiring ``prompt_len >= 1``) is predicted by hidden index ``pos - 1``, so
    only valid completion indices ``[prompt_len - 1 : seq_len - 1]`` are scored.

    When ``use_checkpoint=True`` (policy gradient pass), each chunk projection + log-softmax
    is wrapped with ``mx.checkpoint`` and never calls ``mx.eval()`` inside the autograd
    graph. When ``use_checkpoint=False`` (reference / inference pass), each chunk's scalar
    token log-probabilities are stopped and evaluated per chunk so intermediate
    ``(B, chunk_size, V)`` logit buffers are freed immediately.

    Returns ``(logprobs, completion_mask)``, each of shape ``(B, L - 1)``.
    """
    if isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    import mlx.core as mx

    tok_arr = tokens if isinstance(tokens, mx.array) else mx.array(tokens, dtype=mx.int32)
    if tok_arr.ndim != 2:
        raise ValueError(f"tokens must be 2D (B, L), got shape {tuple(tok_arr.shape)}")
    batch_size, seq_total = int(tok_arr.shape[0]), int(tok_arr.shape[1])
    if batch_size < 1 or seq_total < 2:
        raise ValueError(f"tokens shape must have B >= 1 and L >= 2, got {(batch_size, seq_total)}")
    target_len = seq_total - 1

    p_list = (
        [int(x) for x in prompt_lens.tolist()]
        if isinstance(prompt_lens, mx.array)
        else [int(x) for x in prompt_lens]
    )
    if len(p_list) != batch_size:
        raise ValueError(
            f"prompt_lens length ({len(p_list)}) must match batch size ({batch_size})"
        )

    if seq_lens is None:
        s_list = [seq_total] * batch_size
    else:
        s_list = (
            [int(x) for x in seq_lens.tolist()]
            if isinstance(seq_lens, mx.array)
            else [int(x) for x in seq_lens]
        )
        if len(s_list) != batch_size:
            raise ValueError(
                f"seq_lens length ({len(s_list)}) must match batch size ({batch_size})"
            )

    for idx, (p_len, s_len) in enumerate(zip(p_list, s_list, strict=True)):
        if p_len < 1:
            raise ValueError(
                f"prompt_lens[{idx}] must be >= 1 for causal next-token shift, got {p_len}"
            )
        if s_len < p_len or s_len > seq_total:
            raise ValueError(
                f"Invalid sequence span for row {idx}: prompt_len={p_len}, seq_len={s_len}, L={seq_total}"
            )

    # Exact causal completion mask over hidden/target positions t in [0, L - 2].
    positions = mx.arange(target_len, dtype=mx.int32)[None, :]
    starts = mx.array([p - 1 for p in p_list], dtype=mx.int32)[:, None]
    ends = mx.array([s - 1 for s in s_list], dtype=mx.int32)[:, None]
    completion_mask = mx.logical_and(positions >= starts, positions < ends)

    valid_spans = [(p - 1, s - 1) for p, s in zip(p_list, s_list, strict=True) if s > p]
    if not valid_spans:
        return mx.zeros((batch_size, target_len), dtype=mx.float32), completion_mask

    min_start = min(start for start, _end in valid_spans)
    max_end = max(end for _start, end in valid_spans)

    backbone, head_mod, use_as_linear, softcap = _resolve_backbone_and_head(model)
    inputs = tok_arr[:, :-1]
    targets = tok_arr[:, 1:]

    hidden = backbone(inputs)
    head_params = head_mod.trainable_parameters() if use_checkpoint else None
    temp = float(temperature)

    chunk_outputs: list[Any] = []
    for start in range(min_start, max_end, chunk_size):
        end = min(start + chunk_size, max_end)
        h_slice = hidden[:, start:end, :]
        y_slice = targets[:, start:end]

        if use_checkpoint:
            # Close over integer target indices so MLX never differentiates w.r.t. gather indices.
            def _ckpt_chunk(h_c: Any, h_p: Any, _y: Any = y_slice) -> Any:
                if h_p:
                    head_mod.update(h_p)
                logits = _project_logits(
                    head_mod, h_c, use_as_linear=use_as_linear, softcap=softcap
                )
                if temp != 1.0:
                    logits = logits / temp
                log_z = mx.logsumexp(logits, axis=-1)
                chosen = mx.take_along_axis(logits, _y[..., None], axis=-1).squeeze(-1)
                return chosen - log_z

            chunk_lp = mx.checkpoint(_ckpt_chunk)(h_slice, head_params)
            chunk_outputs.append(chunk_lp)
        else:
            logits = _project_logits(
                head_mod, h_slice, use_as_linear=use_as_linear, softcap=softcap
            )
            if temp != 1.0:
                logits = logits / temp
            log_z = mx.logsumexp(logits, axis=-1)
            chosen = mx.take_along_axis(logits, y_slice[..., None], axis=-1).squeeze(-1)
            chunk_lp = mx.stop_gradient(chosen - log_z)
            mx.eval(chunk_lp)
            chunk_outputs.append(chunk_lp)

    active_logps = mx.concatenate(chunk_outputs, axis=1)
    segments: list[Any] = []
    if min_start > 0:
        segments.append(mx.zeros((batch_size, min_start), dtype=mx.float32))
    segments.append(active_logps)
    if max_end < target_len:
        segments.append(mx.zeros((batch_size, target_len - max_end), dtype=mx.float32))
    full_logps = segments[0] if len(segments) == 1 else mx.concatenate(segments, axis=1)
    masked_logps = mx.where(completion_mask, full_logps, mx.array(0.0, dtype=mx.float32))
    return masked_logps, completion_mask


# ---------------------------------------------------------------------------
# 5. Batch Collation, Adapter-Only Export, and Online GRPO Trainer
# ---------------------------------------------------------------------------


def collate_episodes_to_batch(
    episodes: Sequence[MLXRolloutEpisode | Mapping[str, Any]],
    *,
    max_seq_len: int,
    pad_token_id: int = 0,
) -> tuple[Any, list[int], list[int], Any | None]:
    """Pack variable-length tokenized episodes into right-padded MLX tensors.

    Returns ``(tokens, prompt_lens, seq_lens, old_logprobs_or_none)`` where ``tokens`` has
    shape ``(B, L)`` and ``old_logprobs`` (when provided by all episodes) has shape
    ``(B, L - 1)`` aligned to exact causal completion positions ``[prompt_len - 1 : seq_len - 1]``.
    """
    if not episodes:
        raise ValueError("episodes must be non-empty")
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")

    import mlx.core as mx

    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    seq_lens: list[int] = []
    raw_old_lps: list[tuple[float, ...]] = []
    has_any_old_lp = False
    all_have_old_lp = True

    for idx, ep in enumerate(episodes):
        p_ids = [int(t) for t in (_ep_field(ep, "prompt_ids", ()) or ())]
        c_ids = [int(t) for t in (_ep_field(ep, "completion_ids", ()) or ())]
        if len(p_ids) < 1:
            raise ValueError(f"Episode {idx} must have at least 1 prompt token")
        combined = (p_ids + c_ids)[:max_seq_len]
        p_len = min(len(p_ids), max_seq_len)
        s_len = len(combined)
        eff_c = max(0, s_len - p_len)

        old_lp = tuple(float(x) for x in (_ep_field(ep, "old_logprobs", ()) or ()))
        if old_lp:
            has_any_old_lp = True
            if len(old_lp) < eff_c:
                raise ValueError(
                    f"Episode {idx} old_logprobs length ({len(old_lp)}) is shorter than "
                    f"effective completion length ({eff_c})"
                )
        else:
            if eff_c > 0:
                all_have_old_lp = False
        seqs.append(combined)
        prompt_lens.append(p_len)
        seq_lens.append(s_len)
        raw_old_lps.append(old_lp)

    max_len = max(2, max(seq_lens))
    padded_tokens: list[list[int]] = []
    for seq in seqs:
        if len(seq) < max_len:
            padded_tokens.append(seq + [int(pad_token_id)] * (max_len - len(seq)))
        else:
            padded_tokens.append(seq)
    tokens_arr = mx.array(padded_tokens, dtype=mx.int32)

    if not (has_any_old_lp and all_have_old_lp):
        return tokens_arr, prompt_lens, seq_lens, None

    target_len = max_len - 1
    old_lp_rows: list[list[float]] = []
    for p_len, s_len, old_lp in zip(prompt_lens, seq_lens, raw_old_lps, strict=True):
        row = [0.0] * target_len
        eff_c = max(0, s_len - p_len)
        start = p_len - 1
        for k in range(eff_c):
            row[start + k] = old_lp[k]
        old_lp_rows.append(row)
    return tokens_arr, prompt_lens, seq_lens, mx.array(old_lp_rows, dtype=mx.float32)


def save_mlx_adapter(
    model: Any,
    config: MLXHarnessRLConfig,
    output_dir: str | Path,
    *,
    num_layers: int | None = None,
    metrics: Sequence[MLXStepMetrics | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export adapter-only MLX weights (``adapters.safetensors`` + ``adapter_config.json``).

    Never saves frozen base model weights. Stamps ``trained_reasoning`` via
    :func:`actuator.harness.contracts.reasoning_setting` and writes ``metrics.jsonl``.
    Compatible with ``mlx_lm.tuner.utils.load_adapters``.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trainable = dict(tree_flatten(model.trainable_parameters()))
    if not trainable:
        raise ValueError("Model has no trainable adapter parameters to export")
    mx.eval(trainable)
    mx.save_safetensors(str(out / "adapters.safetensors"), trainable)

    resolved_layers = (
        int(num_layers)
        if num_layers is not None
        else min(int(config.lora_layers), len(getattr(model, "layers", ())))
    )
    adapter_cfg: dict[str, Any] = {
        "fine_tune_type": "lora",
        "model": config.model,
        "num_layers": resolved_layers,
        "lora_parameters": config.lora_parameters(),
        "lora_rank": int(config.lora_rank),
        "lora_alpha": float(config.lora_alpha),
        "token_weight_mode": config.token_weight_mode,
        "quantization": config.quantization,
        "trained_reasoning": reasoning_setting(config.reasoning_effort),
    }
    if extra_metadata:
        adapter_cfg.update(dict(extra_metadata))
    (out / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metrics_path = out / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for row in metrics:
            payload = row.to_dict() if isinstance(row, MLXStepMetrics) else dict(row)
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    return out


class MLXHarnessGRPOTrainer:
    """Native Apple Silicon MLX online GRPO trainer for harness-adapter RL.

    Combines:
    - Standard LoRA (``use_dora=False``) with frozen base weights,
    - Zero-copy base-reference logprobs via :class:`BaseReferenceContext`,
    - Exact chunked LM-head logprobs with ``mx.checkpoint`` inside ``nn.value_and_grad``,
    - Clipped GRPO surrogate + Schulman non-negative KL penalty,
    - Dressage segment-aware advantage broadcasting with ``uniform`` or ``dr_grpo`` weighting,
    - Global L2 gradient clipping via ``optim.clip_grad_norm``,
    - Adapter-only export with ``trained_reasoning`` provenance.
    """

    def __init__(
        self,
        model: Any,
        config: MLXHarnessRLConfig,
        *,
        tokenizer: Any = None,
        apply_lora: bool = True,
        pad_token_id: int = 0,
    ) -> None:
        import mlx.core as mx
        import mlx.optimizers as optim

        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.pad_token_id = int(pad_token_id)
        mx.random.seed(int(config.seed))

        if apply_lora:
            self.num_lora_layers, self.lora_parameters = apply_mlx_lora(self.model, config)
        else:
            _assert_no_dora_modules(self.model)
            layers = getattr(self.model, "layers", ())
            self.num_lora_layers = min(int(config.lora_layers), len(layers)) if layers else int(
                config.lora_layers
            )
            self.lora_parameters = config.lora_parameters()

        self.optimizer = optim.AdamW(learning_rate=float(config.learning_rate))
        self.step_count = 0
        self.metrics_history: list[MLXStepMetrics] = []

    @classmethod
    def from_pretrained(
        cls,
        config: MLXHarnessRLConfig,
        *,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> MLXHarnessGRPOTrainer:
        """Load a Hugging Face or local model into MLX and attach LoRA adapters."""
        from mlx_lm.utils import load as mlx_load

        model_ref = config.model
        if local_files_only and not Path(model_ref).expanduser().is_dir():
            from huggingface_hub import snapshot_download

            model_ref = snapshot_download(model_ref, local_files_only=True)

        model, tokenizer = mlx_load(
            model_ref,
            tokenizer_config={"trust_remote_code": trust_remote_code},
            trust_remote_code=trust_remote_code,
        )
        _quantize_mlx_model(model, config.quantization)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        return cls(
            model=model,
            config=config,
            tokenizer=tokenizer,
            apply_lora=True,
            pad_token_id=int(pad_id),
        )

    def train_step(
        self,
        episodes: Sequence[MLXRolloutEpisode | Mapping[str, Any]],
        *,
        out_dir: str | Path | None = None,
    ) -> MLXStepMetrics:
        """Run one clipped GRPO + Schulman KL optimizer step over a group/batch of episodes."""
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx import nn

        t0 = time.perf_counter()
        self.step_count += 1

        advantages_list, seg_weights_list = broadcast_segment_advantages(
            episodes,
            efficiency_weight=self.config.efficiency_weight,
            efficiency_budget_calls=self.config.efficiency_budget_calls,
            token_weight_mode=self.config.token_weight_mode,
        )
        valid_corrs = [_ep_correctness(ep) for ep in episodes if _ep_ok(ep)]
        mean_corr = sum(valid_corrs) / len(valid_corrs) if valid_corrs else 0.0
        mean_adv = (
            sum(advantages_list) / len(advantages_list) if advantages_list else 0.0
        )

        has_signal = any(abs(a) > 0.0 and w > 0.0 for a, w in zip(advantages_list, seg_weights_list, strict=True))
        if not episodes or not has_signal:
            metric = MLXStepMetrics(
                step=self.step_count,
                loss=0.0,
                pg_loss=0.0,
                mean_kl=0.0,
                grad_norm=0.0,
                mean_advantage=mean_adv,
                mean_correctness=mean_corr,
                active_tokens=0,
                clip_frac=0.0,
                skipped=True,
                peak_memory_gib=float(mx.get_peak_memory()) / _GIB,
                wall_s=time.perf_counter() - t0,
            )
            self._record_metric(metric, out_dir=out_dir)
            return metric

        tokens, prompt_lens, seq_lens, old_logps = collate_episodes_to_batch(
            episodes,
            max_seq_len=self.config.max_seq_len,
            pad_token_id=self.pad_token_id,
        )
        if all(s <= p for p, s in zip(prompt_lens, seq_lens, strict=True)) or not any(
            s > p and w > 0.0
            for p, s, w in zip(prompt_lens, seq_lens, seg_weights_list, strict=True)
        ):
            metric = MLXStepMetrics(
                step=self.step_count,
                loss=0.0,
                pg_loss=0.0,
                mean_kl=0.0,
                grad_norm=0.0,
                mean_advantage=mean_adv,
                mean_correctness=mean_corr,
                active_tokens=0,
                clip_frac=0.0,
                skipped=True,
                peak_memory_gib=float(mx.get_peak_memory()) / _GIB,
                wall_s=time.perf_counter() - t0,
            )
            self._record_metric(metric, out_dir=out_dir)
            return metric

        # Behavior policy logprobs: use captured rollout logprobs when supplied, else current policy.
        if old_logps is None:
            old_logps, mask_check = chunked_sequence_logprobs(
                self.model,
                tokens,
                prompt_lens,
                chunk_size=self.config.logprob_chunk_size,
                seq_lens=seq_lens,
                use_checkpoint=False,
            )
            old_logps = mx.stop_gradient(old_logps)
            mx.eval(old_logps, mask_check)
        else:
            old_logps = mx.stop_gradient(old_logps)

        # Zero-copy base-reference logprobs when kl_beta > 0.
        if self.config.kl_beta > 0.0:
            with BaseReferenceContext(self.model):
                ref_logps, _ref_mask = chunked_sequence_logprobs(
                    self.model,
                    tokens,
                    prompt_lens,
                    chunk_size=self.config.logprob_chunk_size,
                    seq_lens=seq_lens,
                    use_checkpoint=False,
                )
            ref_logps = mx.stop_gradient(ref_logps)
            mx.eval(ref_logps)
        else:
            ref_logps = None

        adv_arr = mx.array(advantages_list, dtype=mx.float32)[:, None]
        seg_w_arr = mx.array(seg_weights_list, dtype=mx.float32)[:, None]
        prompt_groups = max(
            1,
            len(
                {
                    _ep_group_id(ep)
                    for ep, w in zip(episodes, seg_weights_list, strict=True)
                    if w > 0.0
                }
            ),
        )
        kl_beta = float(self.config.kl_beta)
        clip_eps = float(self.config.clip_eps)
        chunk_size = int(self.config.logprob_chunk_size)
        weight_mode = self.config.token_weight_mode
        dr_grpo_denom = float(self.config.max_seq_len * prompt_groups)

        self.model.train()

        def _loss_fn(model: Any) -> tuple[Any, tuple[Any, Any, Any, Any]]:
            # Never call mx.eval() inside nn.value_and_grad.
            logps, mask = chunked_sequence_logprobs(
                model,
                tokens,
                prompt_lens,
                chunk_size=chunk_size,
                seq_lens=seq_lens,
                use_checkpoint=True,
            )
            mask_f = mask.astype(mx.float32)
            active_toks = mask_f.sum()
            w_tok = mask_f * seg_w_arr

            log_ratio = mx.clip(logps - old_logps, -20.0, 20.0)
            ratio = mx.exp(log_ratio)
            clipped_ratio = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr1 = ratio * adv_arr
            surr2 = clipped_ratio * adv_arr
            pg_per_tok = -mx.minimum(surr1, surr2)

            is_clipped = mx.logical_or(ratio > (1.0 + clip_eps), ratio < (1.0 - clip_eps))
            clip_frac = (is_clipped.astype(mx.float32) * mask_f).sum() / mx.maximum(
                active_toks, mx.array(1.0, dtype=mx.float32)
            )

            if ref_logps is not None and kl_beta > 0.0:
                # Exact unbiased Schulman k3 for x <= 2.5; smooth linear continuation above 2.5
                # (slope = expm1(2.5) ~= 11.18) so outlier tokens keep a bounded, non-zero
                # restoring gradient without exp(20) = 4.85e8 blowups.
                c = 2.5
                kl_diff = mx.clip(ref_logps - logps, -50.0, 50.0)
                kl_lo = mx.clip(kl_diff, -50.0, c)
                k3_c = math.expm1(c) - c
                slope_c = math.expm1(c)
                kl_per_tok = mx.maximum(
                    mx.where(
                        kl_diff <= c,
                        mx.expm1(kl_lo) - kl_lo,
                        k3_c + slope_c * (kl_diff - c),
                    ),
                    0.0,
                )
                per_tok_loss = pg_per_tok + kl_beta * kl_per_tok
                mean_kl = (kl_per_tok * mask_f).sum() / mx.maximum(
                    active_toks, mx.array(1.0, dtype=mx.float32)
                )
            else:
                per_tok_loss = pg_per_tok
                mean_kl = mx.array(0.0, dtype=mx.float32)

            if weight_mode == "dr_grpo":
                denom = mx.array(dr_grpo_denom, dtype=mx.float32)
                total_loss = (per_tok_loss * w_tok).sum() / denom
                pg_mean = (pg_per_tok * w_tok).sum() / denom
            else:
                denom = mx.maximum(w_tok.sum(), mx.array(1.0, dtype=mx.float32))
                total_loss = (per_tok_loss * w_tok).sum() / denom
                pg_mean = (pg_per_tok * w_tok).sum() / denom

            return total_loss, (pg_mean, mean_kl, active_toks, clip_frac)

        (loss, aux), grads = nn.value_and_grad(self.model, _loss_fn)(self.model)
        grads, grad_norm = optim.clip_grad_norm(grads, float(self.config.max_grad_norm))
        self.optimizer.update(self.model, grads)

        pg_mean, mean_kl, active_toks, clip_frac = aux
        mx.eval(
            self.model.state,
            self.optimizer.state,
            loss,
            grad_norm,
            pg_mean,
            mean_kl,
            active_toks,
            clip_frac,
        )

        metric = MLXStepMetrics(
            step=self.step_count,
            loss=float(loss.item()),
            pg_loss=float(pg_mean.item()),
            mean_kl=float(mean_kl.item()),
            grad_norm=float(grad_norm.item()),
            mean_advantage=mean_adv,
            mean_correctness=mean_corr,
            active_tokens=int(active_toks.item()),
            clip_frac=float(clip_frac.item()),
            skipped=False,
            peak_memory_gib=float(mx.get_peak_memory()) / _GIB,
            wall_s=time.perf_counter() - t0,
        )
        self._record_metric(metric, out_dir=out_dir)
        return metric

    def _record_metric(self, metric: MLXStepMetrics, *, out_dir: str | Path | None) -> None:
        self.metrics_history.append(metric)
        if out_dir is not None:
            path = Path(out_dir)
            path.mkdir(parents=True, exist_ok=True)
            with (path / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric.to_dict(), sort_keys=True) + "\n")

    def save_adapter(
        self,
        output_dir: str | Path,
        *,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save adapter-only weights, config (with ``trained_reasoning``), and ``metrics.jsonl``."""
        meta = {"steps_completed": self.step_count}
        if extra_metadata:
            meta.update(dict(extra_metadata))
        return save_mlx_adapter(
            self.model,
            self.config,
            output_dir,
            num_layers=self.num_lora_layers,
            metrics=self.metrics_history,
            extra_metadata=meta,
        )
