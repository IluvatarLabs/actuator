"""Native Apple Silicon MLX online harness-adapter GRPO trainer and helpers.

Pure-Python configuration, Apple Silicon Docker VM memory accounting, success-gated
efficiency reward shaping, and segment-aware advantage broadcasting live at module scope
with zero top-level ``mlx``, ``mlx_lm``, or ``torch`` imports.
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

from actuator.harness.contracts import RolloutResult, reasoning_control, reasoning_setting
from actuator.io.atomic import atomic_write_json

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


def _check_int_ge(name: str, val: Any, low: int) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {val!r}")


def _check_finite(name: str, val: Any, *, allow_zero: bool = False) -> None:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or (val < 0.0 if allow_zero else val <= 0.0)
    ):
        raise ValueError(f"{name} must be finite and {'>=' if allow_zero else '>'} 0, got {val!r}")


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
        for name, val, low in (
            ("lora_rank", self.lora_rank, 1),
            ("lora_layers", self.lora_layers, 1),
            ("group_size", self.group_size, 1),
            ("logprob_chunk_size", self.logprob_chunk_size, 1),
            ("efficiency_budget_calls", self.efficiency_budget_calls, 1),
            ("max_seq_len", self.max_seq_len, 2),
        ):
            _check_int_ge(name, val, low)
        for name, val, az in (
            ("lora_alpha", self.lora_alpha, False),
            ("learning_rate", self.learning_rate, False),
            ("kl_beta", self.kl_beta, True),
            ("clip_eps", self.clip_eps, False),
            ("efficiency_weight", self.efficiency_weight, True),
            ("max_grad_norm", self.max_grad_norm, False),
        ):
            _check_finite(name, val, allow_zero=az)
        if self.token_weight_mode not in _VALID_TOKEN_WEIGHT_MODES:
            raise ValueError(
                (
                    f"token_weight_mode must be one of {_VALID_TOKEN_WEIGHT_MODES}, got "
                    f"{self.token_weight_mode!r}"
                )
            )
        object.__setattr__(self, "reasoning_effort", reasoning_control(self.reasoning_effort))
        if self.quantization is not None:
            if not isinstance(self.quantization, str):
                raise ValueError(
                    (
                        f"quantization must be None or one of {_VALID_QUANTIZATIONS}, got "
                        f"{self.quantization!r}"
                    )
                )
            qn = self.quantization.strip().lower()
            if qn in ("", "none"):
                object.__setattr__(self, "quantization", None)
            elif qn in _VALID_QUANTIZATIONS:
                object.__setattr__(self, "quantization", qn)
            else:
                raise ValueError(
                    (
                        f"Unsupported MLX quantization {self.quantization!r}; expected None "
                        f"or {_VALID_QUANTIZATIONS}."
                    )
                )

    @property
    def lora_scale(self) -> float:
        return float(self.lora_alpha) / float(self.lora_rank)

    def lora_parameters(self) -> dict[str, Any]:
        return {"rank": int(self.lora_rank), "scale": self.lora_scale, "dropout": 0.0}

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
# Apple Silicon Docker VM Memory Accounting (Read-Only)
# ---------------------------------------------------------------------------


def _positive_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def _extract_mib_or_gib(data: Mapping[str, Any]) -> float | None:
    for k in ("MemoryMiB", "memoryMiB", "memory_mib", "memory_mb"):
        v = _positive_finite_float(data.get(k))
        if v is not None:
            return v / 1024.0
    for k in ("MemoryGiB", "memoryGiB", "memory_gib"):
        v = _positive_finite_float(data.get(k))
        if v is not None:
            return v
    return None


def _read_json_vm_ram(paths: Sequence[Path], *, check_machine: bool = False) -> float | None:
    for path in paths:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, Mapping):
            continue
        gib = _extract_mib_or_gib(raw)
        if gib is not None:
            return gib
        if check_machine:
            mach = raw.get("machine")
            if isinstance(mach, Mapping):
                gib = _extract_mib_or_gib(mach)
                if gib is not None:
                    return gib
    return None


def _read_colima_ram_gib(home: Path) -> float | None:
    for path in (home / ".colima/default/colima.yaml", home / ".config/colima/default/colima.yaml"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.startswith((" ", "\t")):
                m = _COLIMA_MEMORY_RE.match(line)
                if m:
                    amt = _positive_finite_float(m.group(1))
                    if amt is not None:
                        return (
                            amt / 1024.0
                            if (m.group(2) or "gib").lower() in ("mib", "mb", "m")
                            else amt
                        )
    return None


def detect_docker_vm_ram_gib(*, home: Path | None = None, only_running: bool = False) -> float:
    """Inspect Docker Desktop, OrbStack, or Colima VM memory allocation in GiB (read-only)."""
    root = Path(home).expanduser() if home is not None else Path.home()
    probes = (
        (
            lambda r: (
                (r / ".docker/run/docker.sock").exists()
                or (r / "Library/Containers/com.docker.docker/Data/docker-cli.sock").exists()
            ),
            lambda r: _read_json_vm_ram(
                (
                    r / "Library/Group Containers/group.com.docker/settings-store.json",
                    r / "Library/Group Containers/group.com.docker/settings.json",
                )
            ),
        ),
        (
            lambda r: (r / ".orbstack/run/docker.sock").exists(),
            lambda r: _read_json_vm_ram(
                (
                    r / "Library/Group Containers/HUAQ24HBR6.dev.orbstack/config.json",
                    r / ".orbstack/config/docker.json",
                    r / ".orbstack/config/config.json",
                ),
                check_machine=True,
            ),
        ),
        (
            lambda r: (
                (r / ".colima/default/docker.sock").exists()
                or (r / ".config/colima/default/docker.sock").exists()
            ),
            _read_colima_ram_gib,
        ),
    )
    for is_active, reader in probes:
        if is_active(root):
            gib = reader(root)
            if gib is not None:
                return gib
    if only_running:
        return 0.0
    for _, reader in probes:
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
    """Available Apple Silicon MLX memory in GiB after subtracting container VM RAM."""
    if total_ram_gib is not None:
        _check_finite("total_ram_gib", total_ram_gib, allow_zero=True)
        base_gib = float(total_ram_gib)
    else:
        from actuator.recipes import hardware

        room = hardware.mac_room()
        host = hardware.host_memory() if not (room and room > 0) else None
        base_gib = (
            (room / _GIB)
            if (room and room > 0)
            else ((host / _GIB) if (host and host > 0) else 0.0)
        )
    if docker_vm_gib is not None:
        _check_finite("docker_vm_gib", docker_vm_gib, allow_zero=True)
        vm_gib = float(docker_vm_gib)
    else:
        vm_gib = detect_docker_vm_ram_gib(home=home, only_running=only_running)
    return max(0.0, base_gib - vm_gib)


# ---------------------------------------------------------------------------
# Efficiency-Shaped Group Advantages & Segment-Aware Broadcasting
# ---------------------------------------------------------------------------


def _ep_field(ep: Any, key: str, default: Any = None) -> Any:
    return ep.get(key, default) if isinstance(ep, Mapping) else getattr(ep, key, default)


def _ep_ok(ep: Any) -> bool:
    try:
        corr_f = float(_ep_field(ep, "correctness", 0.0))
    except (TypeError, ValueError):
        return False
    return (
        bool(_ep_field(ep, "ok", True))
        and _ep_field(ep, "infra_error", None) is None
        and math.isfinite(corr_f)
    )


def _ep_guard_blocked(ep: Any) -> bool:
    return int(_ep_field(ep, "guard_blocks", 0) or 0) > 0 or any(
        bool(_ep_field(t, "guard_blocked", False)) for t in (_ep_field(ep, "turns", ()) or ())
    )


def _ep_correctness(ep: Any) -> float:
    return 0.0 if _ep_guard_blocked(ep) else float(_ep_field(ep, "correctness", 0.0))


def _ep_tool_calls(ep: Any) -> int:
    direct = int(_ep_field(ep, "n_tool_calls", 0) or 0)
    turn_calls = sum(
        len(_ep_field(t, "tool_calls", ()) or ()) for t in (_ep_field(ep, "turns", ()) or ())
    )
    return max(0, direct, turn_calls)


def _ep_group_id(ep: Any) -> str:
    raw = _ep_field(ep, "group_id", None)
    return "default" if (raw is None or not str(raw).strip()) else str(raw)


def _terminal_index(episodes: Sequence[Any], indices: Sequence[int]) -> int:
    def _seg(ep: Any, fb: int) -> int:
        raw = _ep_field(ep, "segment_idx", None)
        raw = _ep_field(ep, "segment_index", None) if raw is None else raw
        return fb if (raw is None or isinstance(raw, bool)) else int(raw)

    best_idx = indices[0]
    best_key = (_seg(episodes[indices[0]], 0), indices[0])
    for pos, idx in enumerate(indices[1:], start=1):
        cand = (_seg(episodes[idx], pos), idx)
        if cand >= best_key:
            best_idx = idx
            best_key = cand
    return best_idx


def _compute_group_ep_advs(
    logical_valid: list[tuple[Any, list[int], float, int]],
    *,
    efficiency_weight: float,
    efficiency_budget_calls: int,
    token_weight_mode: str,
    spread_eps: float,
) -> list[float]:
    n_valid = len(logical_valid)
    corrs = [c for _, _, c, _ in logical_valid]
    if n_valid < 2 or (max(corrs) - min(corrs)) <= spread_eps:
        return [0.0] * n_valid
    budget = float(efficiency_budget_calls)
    shaped = [
        c
        + (
            efficiency_weight * max(0.0, min(1.0, 1.0 - calls / budget))
            if (efficiency_weight > 0.0 and c >= 1.0)
            else 0.0
        )
        for _, _, c, calls in logical_valid
    ]
    mean_r = sum(shaped) / float(n_valid)
    if token_weight_mode == "dr_grpo":
        return [r - mean_r for r in shaped]
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in shaped) / float(n_valid))
    return [0.0] * n_valid if std_r <= 1e-12 else [(r - mean_r) / (std_r + 1e-8) for r in shaped]


def broadcast_segment_advantages(
    episodes: Sequence[MLXRolloutEpisode | RolloutResult | Mapping[str, Any]],
    *,
    episode_advantages: Mapping[Any, float] | None = None,
    efficiency_weight: float = 0.0,
    efficiency_budget_calls: int = 30,
    token_weight_mode: Literal["uniform", "dr_grpo"] = "uniform",
    spread_eps: float = 1e-6,
) -> tuple[list[float], list[float]]:
    """Compute or broadcast episode-level advantages and prompt-equal segment weights."""
    _check_finite("efficiency_weight", efficiency_weight, allow_zero=True)
    _check_finite("efficiency_budget_calls", float(efficiency_budget_calls), allow_zero=False)
    _check_finite("spread_eps", spread_eps, allow_zero=True)
    if token_weight_mode not in _VALID_TOKEN_WEIGHT_MODES:
        raise ValueError(
            (
                f"token_weight_mode must be one of {_VALID_TOKEN_WEIGHT_MODES}, got "
                f"{token_weight_mode!r}"
            )
        )
    n = len(episodes)
    if n == 0:
        return [], []
    advantages = [0.0] * n
    seg_weights = [0.0] * n
    by_group: dict[str, dict[Any, list[int]]] = {}
    for idx, ep in enumerate(episodes):
        gid = _ep_group_id(ep)
        raw_id = _ep_field(ep, "episode_id", None)
        ep_key = (
            f"__row_{idx}"
            if (raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()))
            else raw_id
        )
        by_group.setdefault(gid, {}).setdefault(ep_key, []).append(idx)

    for buckets in by_group.values():
        logical_valid: list[tuple[Any, list[int], float, int]] = []
        for ep_key, indices in buckets.items():
            term_ep = episodes[_terminal_index(episodes, indices)]
            if any(
                _ep_field(episodes[i], "infra_error", None) is not None for i in indices
            ) or not _ep_ok(term_ep):
                continue
            valid_segs = [i for i in indices if _ep_ok(episodes[i])]
            if not valid_segs:
                continue
            corr = (
                0.0
                if any(_ep_guard_blocked(episodes[i]) for i in indices)
                else _ep_correctness(term_ep)
            )
            logical_valid.append((ep_key, valid_segs, corr, _ep_tool_calls(term_ep)))
        if not logical_valid:
            continue
        for _, valid_segs, _, _ in logical_valid:
            sw = 1.0 / (float(len(logical_valid)) * float(len(valid_segs)))
            for si in valid_segs:
                seg_weights[si] = sw
        if episode_advantages is not None:
            for ep_key, valid_segs, _, _ in logical_valid:
                if ep_key not in episode_advantages:
                    raise KeyError(f"Unknown episode_id {ep_key!r} in episode_advantages mapping")
                val = float(episode_advantages[ep_key])
                for si in valid_segs:
                    advantages[si] = val if math.isfinite(val) else 0.0
            continue
        ep_advs = _compute_group_ep_advs(
            logical_valid,
            efficiency_weight=efficiency_weight,
            efficiency_budget_calls=efficiency_budget_calls,
            token_weight_mode=token_weight_mode,
            spread_eps=spread_eps,
        )
        for (_, valid_segs, _, _), av in zip(logical_valid, ep_advs, strict=True):
            for si in valid_segs:
                advantages[si] = av
    return advantages, seg_weights


def compute_group_advantages(
    episodes: Sequence[MLXRolloutEpisode | RolloutResult | Mapping[str, Any]],
    *,
    efficiency_weight: float = 0.0,
    efficiency_budget_calls: int = 30,
    token_weight_mode: Literal["uniform", "dr_grpo"] = "uniform",
    spread_eps: float = 1e-6,
) -> list[float]:
    return broadcast_segment_advantages(
        episodes,
        efficiency_weight=efficiency_weight,
        efficiency_budget_calls=efficiency_budget_calls,
        token_weight_mode=token_weight_mode,
        spread_eps=spread_eps,
    )[0]


# ---------------------------------------------------------------------------
# Lazy MLX LoRA Setup, Zero-Copy Reference Context & Chunked Logprobs
# ---------------------------------------------------------------------------


def _assert_no_dora_modules(model: Any) -> None:
    from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear

    dora = [n for n, m in model.named_modules() if isinstance(m, (DoRALinear, DoRAEmbedding))]
    if dora:
        raise ValueError(
            (
                "Zero-copy adapter-toggle reference scoring forbids DoRA layers (found "
                f"{', '.join(dora[:4])}). Use standard LoRA (use_dora=False)."
            )
        )


def _quantize_mlx_model(model: Any, quantization: str | None) -> bool:
    if quantization is None:
        return False
    qn = str(quantization).strip().lower()
    if qn in ("", "none"):
        return False
    bits = 4 if qn in ("affine4", "4bit") else (8 if qn == "8bit" else None)
    if bits is None:
        raise ValueError(
            (
                f"Unsupported MLX quantization {quantization!r}; expected None or "
                f"{_VALID_QUANTIZATIONS}."
            )
        )
    import mlx.core as mx
    from mlx import nn

    if any(isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules()):
        return False
    pred = getattr(model, "quant_predicate", None)

    def _cls_pred(path: str, mod: Any) -> Any:
        w = getattr(mod, "weight", None)
        sh = getattr(w, "shape", ()) if w is not None else ()
        if not hasattr(mod, "to_quantized") or not sh or int(sh[-1]) % 64 != 0:
            return False
        return pred(path, mod) if callable(pred) else True

    nn.quantize(model, group_size=64, bits=bits, mode="affine", class_predicate=_cls_pred)
    mx.eval(model.parameters())
    return True


def apply_mlx_lora(model: Any, config: MLXHarnessRLConfig) -> tuple[int, dict[str, Any]]:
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
    """Zero-copy base-reference context disabling LoRA scales in place and restoring them."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._saved_scales: list[tuple[Any, Any]] = []
        self._saved_training: list[tuple[Any, bool]] | None = None

    def __enter__(self) -> Any:
        from mlx import nn
        from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear

        _assert_no_dora_modules(self._model)
        mods = list(self._model.named_modules())
        self._saved_scales = [
            (m, m.scale)
            for _, m in mods
            if isinstance(m, (LoRALinear, LoRAEmbedding, LoRASwitchLinear))
        ]
        has_drop = any(
            isinstance(m, nn.Dropout) and float(getattr(m, "_p_1", 1.0)) < 1.0 for _, m in mods
        )
        self._saved_training = [(m, bool(m.training)) for _, m in mods] if has_drop else None
        try:
            for mod, _ in self._saved_scales:
                mod.scale = 0.0
            if has_drop:
                self._model.eval()
        except Exception:
            self._restore()
            raise
        return self._model

    def _restore(self) -> None:
        for mod, orig in self._saved_scales:
            mod.scale = orig
        if self._saved_training is not None:
            for mod, was in self._saved_training:
                mod.train(was)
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
    lm = getattr(model, "language_model", model)
    backbone = getattr(lm, "model", None)
    if backbone is None or not callable(backbone):
        raise RuntimeError(
            (
                f"Cannot structurally resolve backbone (.model) on {type(model).__name__}; "
                "refusing full (B, T, V) logits."
            )
        )
    args = getattr(lm, "args", None)
    tied = getattr(args, "tie_word_embeddings", None)
    tied = getattr(lm, "tie_word_embeddings", None) if tied is None else tied
    lm_head = getattr(lm, "lm_head", None)
    embed = getattr(backbone, "embed_tokens", None)
    if tied is True:
        if embed is None or not callable(getattr(embed, "as_linear", None)):
            raise RuntimeError(
                (
                    f"{type(lm).__name__} declares tie_word_embeddings=True without "
                    "embed_tokens.as_linear."
                )
            )
        head_mod = embed
        use_as_linear = True
    elif lm_head is not None and callable(lm_head):
        head_mod = lm_head
        use_as_linear = False
    elif embed is not None and callable(getattr(embed, "as_linear", None)):
        head_mod = embed
        use_as_linear = True
    else:
        raise RuntimeError(
            (
                f"Cannot structurally resolve LM head on {type(lm).__name__}; refusing full "
                "(B, T, V) logits."
            )
        )
    softcap = getattr(lm, "final_logit_softcapping", None)
    softcap = getattr(args, "final_logit_softcapping", None) if softcap is None else softcap
    cap_val = (
        float(softcap)
        if (softcap is not None and math.isfinite(float(softcap)) and float(softcap) > 0.0)
        else None
    )
    return backbone, head_mod, use_as_linear, cap_val


def _project_logits(
    head_mod: Any, h_chunk: Any, *, use_as_linear: bool, softcap: float | None
) -> Any:
    import mlx.core as mx

    logits = (head_mod.as_linear(h_chunk) if use_as_linear else head_mod(h_chunk)).astype(
        mx.float32
    )
    return mx.tanh(logits / softcap) * softcap if softcap is not None else logits


def _validate_logprob_spans(
    tok_arr: Any, prompt_lens: Any, seq_lens: Any | None
) -> tuple[int, int, list[int], list[int]]:
    import mlx.core as mx

    if tok_arr.ndim != 2:
        raise ValueError(f"tokens must be 2D (B, L), got shape {tuple(tok_arr.shape)}")
    bs = int(tok_arr.shape[0])
    total = int(tok_arr.shape[1])
    if bs < 1 or total < 2:
        raise ValueError(f"tokens shape must have B >= 1 and L >= 2, got {(bs, total)}")
    p_list = [
        int(x) for x in (prompt_lens.tolist() if isinstance(prompt_lens, mx.array) else prompt_lens)
    ]
    if len(p_list) != bs:
        raise ValueError(f"prompt_lens length ({len(p_list)}) must match batch size ({bs})")
    s_list = (
        [total] * bs
        if seq_lens is None
        else [int(x) for x in (seq_lens.tolist() if isinstance(seq_lens, mx.array) else seq_lens)]
    )
    if len(s_list) != bs:
        raise ValueError(f"seq_lens length ({len(s_list)}) must match batch size ({bs})")
    for i, (pl, sl) in enumerate(zip(p_list, s_list, strict=True)):
        if pl < 1 or sl < pl or sl > total:
            raise ValueError(f"Invalid span for row {i}: prompt_len={pl}, seq_len={sl}, L={total}")
    return bs, total, p_list, s_list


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
    """Compute exact per-token completion log-probabilities in sequence chunks."""
    _check_int_ge("chunk_size", chunk_size, 1)
    _check_finite("temperature", temperature, allow_zero=False)
    import mlx.core as mx

    tok_arr = tokens if isinstance(tokens, mx.array) else mx.array(tokens, dtype=mx.int32)
    bs, total, p_list, s_list = _validate_logprob_spans(tok_arr, prompt_lens, seq_lens)
    t_len = total - 1
    pos = mx.arange(t_len, dtype=mx.int32)[None, :]
    mask = mx.logical_and(
        pos >= mx.array([p - 1 for p in p_list], dtype=mx.int32)[:, None],
        pos < mx.array([s - 1 for s in s_list], dtype=mx.int32)[:, None],
    )
    spans = [(p - 1, s - 1) for p, s in zip(p_list, s_list, strict=True) if s > p]
    if not spans:
        return mx.zeros((bs, t_len), dtype=mx.float32), mask
    min_s = min(a for a, _ in spans)
    max_e = max(b for _, b in spans)
    backbone, head_mod, use_as_linear, softcap = _resolve_backbone_and_head(model)
    hidden = backbone(tok_arr[:, :-1])
    targets = tok_arr[:, 1:]
    head_params = head_mod.trainable_parameters() if use_checkpoint else None
    temp = float(temperature)
    chunks: list[Any] = []
    for start in range(min_s, max_e, chunk_size):
        end = min(start + chunk_size, max_e)
        h_sl = hidden[:, start:end, :]
        y_sl = targets[:, start:end]
        if use_checkpoint:

            def _ckpt(h_c: Any, h_p: Any, _y: Any = y_sl) -> Any:
                if h_p:
                    head_mod.update(h_p)
                lg = _project_logits(head_mod, h_c, use_as_linear=use_as_linear, softcap=softcap)
                lg = lg / temp if temp != 1.0 else lg
                return mx.take_along_axis(lg, _y[..., None], axis=-1).squeeze(-1) - mx.logsumexp(
                    lg, axis=-1
                )

            chunks.append(mx.checkpoint(_ckpt)(h_sl, head_params))
        else:
            lg = _project_logits(head_mod, h_sl, use_as_linear=use_as_linear, softcap=softcap)
            lg = lg / temp if temp != 1.0 else lg
            clp = mx.stop_gradient(
                mx.take_along_axis(lg, y_sl[..., None], axis=-1).squeeze(-1)
                - mx.logsumexp(lg, axis=-1)
            )
            mx.eval(clp)
            chunks.append(clp)
    segs = [
        *(mx.zeros((bs, min_s), dtype=mx.float32) for _ in (1,) if min_s > 0),
        mx.concatenate(chunks, axis=1),
        *(mx.zeros((bs, t_len - max_e), dtype=mx.float32) for _ in (1,) if max_e < t_len),
    ]
    full_lp = segs[0] if len(segs) == 1 else mx.concatenate(segs, axis=1)
    return mx.where(mask, full_lp, mx.array(0.0, dtype=mx.float32)), mask


def collate_episodes_to_batch(
    episodes: Sequence[MLXRolloutEpisode | Mapping[str, Any]],
    *,
    max_seq_len: int,
    pad_token_id: int = 0,
) -> tuple[Any, list[int], list[int], Any | None]:
    """Pack variable-length tokenized episodes into right-padded MLX tensors."""
    if not episodes:
        raise ValueError("episodes must be non-empty")
    _check_int_ge("max_seq_len", max_seq_len, 2)
    import mlx.core as mx

    seqs = []
    p_lens = []
    s_lens = []
    raw_old = []
    any_old = False
    all_old = True
    for i, ep in enumerate(episodes):
        p_ids = [int(t) for t in (_ep_field(ep, "prompt_ids", ()) or ())]
        c_ids = [int(t) for t in (_ep_field(ep, "completion_ids", ()) or ())]
        if not p_ids:
            raise ValueError(f"Episode {i} must have at least 1 prompt token")
        comb = (p_ids + c_ids)[:max_seq_len]
        pl = min(len(p_ids), max_seq_len)
        sl = len(comb)
        eff_c = max(0, sl - pl)
        old_lp = tuple(float(x) for x in (_ep_field(ep, "old_logprobs", ()) or ()))
        if old_lp:
            any_old = True
            if len(old_lp) < eff_c:
                raise ValueError(
                    (
                        f"Episode {i} old_logprobs length ({len(old_lp)}) < effective "
                        f"completion ({eff_c})"
                    )
                )
        elif eff_c > 0:
            all_old = False
        seqs.append(comb)
        p_lens.append(pl)
        s_lens.append(sl)
        raw_old.append(old_lp)
    max_len = max(2, max(s_lens))
    tok_arr = mx.array([s + [int(pad_token_id)] * (max_len - len(s)) for s in seqs], dtype=mx.int32)
    if not (any_old and all_old):
        return tok_arr, p_lens, s_lens, None
    t_len = max_len - 1
    rows = []
    for pl, sl, olp in zip(p_lens, s_lens, raw_old, strict=True):
        row = [0.0] * t_len
        for k in range(max(0, sl - pl)):
            row[pl - 1 + k] = olp[k]
        rows.append(row)
    return tok_arr, p_lens, s_lens, mx.array(rows, dtype=mx.float32)


def save_mlx_adapter(
    model: Any,
    config: MLXHarnessRLConfig,
    output_dir: str | Path,
    *,
    num_layers: int | None = None,
    metrics: Sequence[MLXStepMetrics | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export adapter-only MLX weights (``adapters.safetensors`` + ``adapter_config.json``)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if not trainable:
        raise ValueError("Model has no trainable adapter parameters to export")
    mx.eval(trainable)
    mx.save_safetensors(str(out / "adapters.safetensors"), trainable)
    resolved = (
        int(num_layers)
        if num_layers is not None
        else min(int(config.lora_layers), len(getattr(model, "layers", ())))
    )
    cfg = {
        "fine_tune_type": "lora",
        "model": config.model,
        "num_layers": resolved,
        "lora_parameters": config.lora_parameters(),
        "lora_rank": int(config.lora_rank),
        "lora_alpha": float(config.lora_alpha),
        "token_weight_mode": config.token_weight_mode,
        "quantization": config.quantization,
        "trained_reasoning": reasoning_setting(config.reasoning_effort),
        **(dict(extra_metadata) if extra_metadata else {}),
    }
    atomic_write_json(out / "adapter_config.json", cfg, sort_keys=True)
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for row in metrics:
            fh.write(
                json.dumps(
                    row.to_dict() if isinstance(row, MLXStepMetrics) else dict(row), sort_keys=True
                )
                + "\n"
            )
    return out


def _grpo_step_loss(
    model: Any,
    *,
    tokens: Any,
    prompt_lens: list[int],
    seq_lens: list[int],
    old_logps: Any,
    ref_logps: Any | None,
    adv_arr: Any,
    seg_w_arr: Any,
    cfg: MLXHarnessRLConfig,
    dr_grpo_denom: float,
) -> tuple[Any, tuple[Any, Any, Any, Any]]:
    import mlx.core as mx

    logps, mask = chunked_sequence_logprobs(
        model,
        tokens,
        prompt_lens,
        chunk_size=int(cfg.logprob_chunk_size),
        seq_lens=seq_lens,
        use_checkpoint=True,
    )
    mask_f = mask.astype(mx.float32)
    active_toks = mask_f.sum()
    w_tok = mask_f * seg_w_arr
    ratio = mx.exp(mx.clip(logps - old_logps, -20.0, 20.0))
    eps = float(cfg.clip_eps)
    pg_per_tok = -mx.minimum(ratio * adv_arr, mx.clip(ratio, 1.0 - eps, 1.0 + eps) * adv_arr)
    clip_frac = (
        mx.logical_or(ratio > (1.0 + eps), ratio < (1.0 - eps)).astype(mx.float32) * mask_f
    ).sum() / mx.maximum(active_toks, mx.array(1.0, dtype=mx.float32))
    if ref_logps is not None and cfg.kl_beta > 0.0:
        c = 2.5
        kl_diff = mx.clip(ref_logps - logps, -50.0, 50.0)
        kl_lo = mx.clip(kl_diff, -50.0, c)
        kl_tok = mx.maximum(
            mx.where(
                kl_diff <= c,
                mx.expm1(kl_lo) - kl_lo,
                (math.expm1(c) - c) + math.expm1(c) * (kl_diff - c),
            ),
            0.0,
        )
        per_tok_loss = pg_per_tok + float(cfg.kl_beta) * kl_tok
        mean_kl = (kl_tok * mask_f).sum() / mx.maximum(active_toks, mx.array(1.0, dtype=mx.float32))
    else:
        per_tok_loss = pg_per_tok
        mean_kl = mx.array(0.0, dtype=mx.float32)
    denom = (
        mx.array(dr_grpo_denom, dtype=mx.float32)
        if cfg.token_weight_mode == "dr_grpo"
        else mx.maximum(w_tok.sum(), mx.array(1.0, dtype=mx.float32))
    )
    return (per_tok_loss * w_tok).sum() / denom, (
        (pg_per_tok * w_tok).sum() / denom,
        mean_kl,
        active_toks,
        clip_frac,
    )


class MLXHarnessGRPOTrainer:
    """Native Apple Silicon MLX online GRPO trainer for harness-adapter RL."""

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
            self.num_lora_layers = (
                min(int(config.lora_layers), len(layers)) if layers else int(config.lora_layers)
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
        pad_id = getattr(tokenizer, "eos_token_id", None) if pad_id is None else pad_id
        return cls(
            model=model,
            config=config,
            tokenizer=tokenizer,
            apply_lora=True,
            pad_token_id=int(pad_id or 0),
        )

    def _skipped_metric(
        self, mean_adv: float, mean_corr: float, t0: float, out_dir: str | Path | None
    ) -> MLXStepMetrics:
        import mlx.core as mx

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
        advs, seg_ws = broadcast_segment_advantages(
            episodes,
            efficiency_weight=self.config.efficiency_weight,
            efficiency_budget_calls=self.config.efficiency_budget_calls,
            token_weight_mode=self.config.token_weight_mode,
        )
        valid_corrs = [_ep_correctness(ep) for ep in episodes if _ep_ok(ep)]
        mean_corr = sum(valid_corrs) / len(valid_corrs) if valid_corrs else 0.0
        mean_adv = sum(advs) / len(advs) if advs else 0.0
        if not episodes or not any(
            abs(a) > 0.0 and w > 0.0 for a, w in zip(advs, seg_ws, strict=True)
        ):
            return self._skipped_metric(mean_adv, mean_corr, t0, out_dir)
        tokens, p_lens, s_lens, old_lp = collate_episodes_to_batch(
            episodes, max_seq_len=self.config.max_seq_len, pad_token_id=self.pad_token_id
        )
        if not any(s > p and w > 0.0 for p, s, w in zip(p_lens, s_lens, seg_ws, strict=True)):
            return self._skipped_metric(mean_adv, mean_corr, t0, out_dir)
        if old_lp is None:
            old_lp, m_chk = chunked_sequence_logprobs(
                self.model,
                tokens,
                p_lens,
                chunk_size=self.config.logprob_chunk_size,
                seq_lens=s_lens,
                use_checkpoint=False,
            )
            old_lp = mx.stop_gradient(old_lp)
            mx.eval(old_lp, m_chk)
        else:
            old_lp = mx.stop_gradient(old_lp)
        ref_lp = None
        if self.config.kl_beta > 0.0:
            with BaseReferenceContext(self.model):
                ref_lp, _ = chunked_sequence_logprobs(
                    self.model,
                    tokens,
                    p_lens,
                    chunk_size=self.config.logprob_chunk_size,
                    seq_lens=s_lens,
                    use_checkpoint=False,
                )
            ref_lp = mx.stop_gradient(ref_lp)
            mx.eval(ref_lp)
        adv_arr = mx.array(advs, dtype=mx.float32)[:, None]
        seg_w_arr = mx.array(seg_ws, dtype=mx.float32)[:, None]
        pgroups = max(
            1, len({_ep_group_id(ep) for ep, w in zip(episodes, seg_ws, strict=True) if w > 0.0})
        )
        dr_denom = float(self.config.max_seq_len * pgroups)
        self.model.train()
        (loss, aux), grads = nn.value_and_grad(
            self.model,
            lambda m: _grpo_step_loss(
                m,
                tokens=tokens,
                prompt_lens=p_lens,
                seq_lens=s_lens,
                old_logps=old_lp,
                ref_logps=ref_lp,
                adv_arr=adv_arr,
                seg_w_arr=seg_w_arr,
                cfg=self.config,
                dr_grpo_denom=dr_denom,
            ),
        )(self.model)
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
            with (path / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(metric.to_dict(), sort_keys=True) + "\n")

    def save_adapter(
        self, output_dir: str | Path, *, extra_metadata: Mapping[str, Any] | None = None
    ) -> Path:
        meta = {
            "steps_completed": self.step_count,
            **(dict(extra_metadata) if extra_metadata else {}),
        }
        return save_mlx_adapter(
            self.model,
            self.config,
            output_dir,
            num_layers=self.num_lora_layers,
            metrics=self.metrics_history,
            extra_metadata=meta,
        )
