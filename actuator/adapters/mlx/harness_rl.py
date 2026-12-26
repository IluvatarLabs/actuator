"""GRPO on agent episodes with MLX: LoRA training of a harness adapter on an Apple Silicon Mac.

MLX is imported inside functions, so recipes can be checked where it is not installed.
"""

from __future__ import annotations

import functools
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Annotated, Any, Literal

from actuator.harness.contracts import reasoning_control, reasoning_setting
from actuator.io.atomic import atomic_write_json, atomic_write_jsonl
from actuator.recipes.schema.fields import AFFINE_BITS, Count, Positive, checked, option

__all__ = [
    "BaseReferenceContext",
    "MLXHarnessGRPOTrainer",
    "MLXHarnessRLConfig",
    "MLXRolloutEpisode",
    "MLXStepMetrics",
    "apply_mlx_lora",
    "chunked_sequence_logprobs",
    "collate_episodes_to_batch",
    "episode_advantages",
    "save_mlx_adapter",
]

_GIB = float(1024**3)
_WEIGHT_MODES = ("uniform", "dr_grpo")
_KL_BEND = 2.5  # nats above which a token's KL grows linearly, so one token cannot blow up a step


def _check_int(name: str, value: Any, low: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")


def _check_number(name: str, value: Any, *, zero: bool = False) -> None:
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not number or not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f"{name} must be finite and {'>=' if zero else '>'} 0, got {value!r}")


@dataclass(frozen=True)
class MLXHarnessRLConfig:
    model: str
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_layers: Annotated[Count, option("Layers that get an adapter.")] = 16
    learning_rate: float = 1e-5
    group_size: int = 4
    kl_beta: float = 0.04
    clip_eps: Annotated[Positive, option("How far one update may move an answer.")] = 0.2
    logprob_chunk_size: Annotated[Count, option("Tokens computed at a time.")] = 128
    token_weight_mode: Literal["uniform", "dr_grpo"] = "uniform"
    efficiency_weight: float = 0.0
    efficiency_budget_calls: Annotated[
        Count, option("Tool calls after which a run counts as long.")
    ] = 30
    max_seq_len: int = 4096
    max_grad_norm: Annotated[Positive, option("Largest gradient.")] = 1.0
    seed: int = 42
    reasoning_effort: Annotated[
        str | None, checked(reasoning_control), option("How hard the model thinks.")
    ] = None
    quantization: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty identifier or path")
        for name in ("lora_rank", "lora_layers", "group_size"):
            _check_int(name, getattr(self, name), 1)
        for name in ("logprob_chunk_size", "efficiency_budget_calls"):
            _check_int(name, getattr(self, name), 1)
        _check_int("max_seq_len", self.max_seq_len, 2)
        for name in ("lora_alpha", "learning_rate", "clip_eps", "max_grad_norm"):
            _check_number(name, getattr(self, name))
        for name in ("kl_beta", "efficiency_weight"):
            _check_number(name, getattr(self, name), zero=True)
        if self.token_weight_mode not in _WEIGHT_MODES:
            raise ValueError(
                f"token_weight_mode must be in {_WEIGHT_MODES}, got {self.token_weight_mode!r}"
            )
        object.__setattr__(self, "reasoning_effort", reasoning_control(self.reasoning_effort))
        if self.quantization not in (None, *AFFINE_BITS):
            raise ValueError(f"quantization is one of {', '.join(AFFINE_BITS)} on a Mac")

    @property
    def lora_scale(self) -> float:
        return float(self.lora_alpha) / float(self.lora_rank)

    def lora_parameters(self) -> dict[str, Any]:
        return {"rank": int(self.lora_rank), "scale": self.lora_scale, "dropout": 0.0}

    def to_dict(self) -> dict[str, Any]:
        trained = reasoning_setting(self.reasoning_effort)
        return {**asdict(self), "lora_scale": self.lora_scale, "trained_reasoning": trained}


@dataclass(frozen=True)
class MLXRolloutEpisode:
    """One model turn of an agent run; segments of one run share its ``episode_id``."""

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

    @classmethod
    def of(cls, raw: MLXRolloutEpisode | Mapping[str, Any]) -> MLXRolloutEpisode:
        if isinstance(raw, cls):
            return raw
        known = {f.name for f in fields(cls)}
        return cls(**{key: raw[key] for key in raw if key in known and raw[key] is not None})

    @property
    def usable(self) -> bool:
        return self.ok and self.infra_error is None and math.isfinite(self.correctness)


@dataclass(frozen=True)
class MLXStepMetrics:
    step: int
    loss: float = 0.0
    pg_loss: float = 0.0
    mean_kl: float = 0.0
    grad_norm: float = 0.0
    mean_advantage: float = 0.0
    mean_correctness: float = 0.0
    active_tokens: int = 0
    clip_frac: float = 0.0
    skipped: bool = False
    peak_memory_gib: float = 0.0
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            key: round(value, 4 if key in ("peak_memory_gib", "wall_s") else 6)
            if isinstance(value, float)
            else value
            for key, value in asdict(self).items()
        }


def episode_advantages(
    episodes: Sequence[MLXRolloutEpisode], config: MLXHarnessRLConfig
) -> tuple[list[float], list[float]]:
    """Each segment's advantage and weight, from its group's episode rewards.

    An episode's last segment holds its reward, a guard block makes that 0, and every segment
    shares the result. Segments of failed runs, and groups whose rewards are all equal, teach
    nothing.
    """
    from actuator.adapters.trl._grpo_shared import group_advantages

    advantages = [0.0] * len(episodes)
    weights = [0.0] * len(episodes)
    groups: dict[str, dict[str, list[int]]] = {}
    for i, episode in enumerate(episodes):
        name = episode.episode_id or f"row {i}"
        groups.setdefault(episode.group_id or "default", {}).setdefault(name, []).append(i)
    for runs in groups.values():
        learned: list[tuple[list[int], float]] = []
        rewards = []
        for rows in runs.values():
            last = episodes[max(rows, key=lambda i: (episodes[i].segment_idx, i))]
            if not last.usable or any(episodes[i].infra_error is not None for i in rows):
                continue
            blocked = any(episodes[i].guard_blocks for i in rows)
            correct = 0.0 if blocked else last.correctness
            spared = 1.0 - last.n_tool_calls / config.efficiency_budget_calls
            bonus = config.efficiency_weight * max(0.0, spared) if correct >= 1.0 else 0.0
            learned.append(([i for i in rows if episodes[i].usable], correct))
            rewards.append(correct + bonus)
        for rows, _ in learned:
            for i in rows:
                weights[i] = 1.0 / (len(learned) * len(rows))
        correctness = [correct for _, correct in learned]
        if len(learned) < 2 or max(correctness) - min(correctness) <= 1e-6:
            continue
        scale = "none" if config.token_weight_mode == "dr_grpo" else "group"
        for (rows, _), advantage in zip(
            learned, group_advantages(rewards, scale=scale), strict=True
        ):
            for i in rows:
                advantages[i] = advantage
    return advantages, weights


def apply_mlx_lora(model: Any, config: MLXHarnessRLConfig) -> tuple[int, dict[str, Any]]:
    """Freeze ``model`` and add LoRA to its last ``lora_layers`` layers."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    layers = getattr(model, "layers", None)
    if not layers:
        raise ValueError(f"Model {type(model).__name__} exposes no transformer layers for LoRA")
    count = min(config.lora_layers, len(layers))
    model.freeze()
    linear_to_lora_layers(model, count, config.lora_parameters(), use_dora=False)
    return count, config.lora_parameters()


class BaseReferenceContext:
    """The base model inside a LoRA model: adapters and dropout are off until the block ends."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def __enter__(self) -> Any:
        from mlx_lm.tuner import dora
        from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear

        modules = [module for _, module in self._model.named_modules()]
        dora_names = ("DoRALinear", "DoRAEmbedding", "DoRASwitchLinear")
        dora_list = []
        for name in dora_names:
            cls = getattr(dora, name, None)
            if cls:
                dora_list.append(cls)
        dora_types = tuple(dora_list)
        if dora_types and any(isinstance(m, dora_types) for m in modules):
            raise ValueError(
                "BaseReferenceContext does not support DoRA layers: setting scale=0 leaves "
                "DoRA magnitude rescaling active."
            )
        lora = (LoRALinear, LoRAEmbedding, LoRASwitchLinear)
        self._training = [(module, module.training) for module in modules]
        self._scales = [(m, m.scale) for m in modules if isinstance(m, lora)]
        for module, _ in self._scales:
            module.scale = 0.0
        self._model.eval()
        return self._model

    def __exit__(self, *_: object) -> None:
        for module, scale in self._scales:
            module.scale = scale
        for module, training in self._training:
            module.train(training)


def chunked_sequence_logprobs(
    model: Any,
    tokens: Any,
    prompt_lens: Sequence[int],
    chunk_size: int = 128,
    *,
    seq_lens: Sequence[int] | None = None,
    use_checkpoint: bool = True,
) -> tuple[Any, Any]:
    """Each completion token's log-probability, and the mask of those tokens.

    Logits are computed ``chunk_size`` positions at a time and, with ``use_checkpoint``, again in
    the backward pass, so the full vocabulary is never held for the whole sequence.
    """
    import mlx.core as mx

    _check_int("chunk_size", chunk_size, 1)
    tokens = mx.array(tokens, dtype=mx.int32)
    if tokens.ndim != 2 or tokens.shape[0] < 1 or tokens.shape[1] < 2:
        raise ValueError(f"tokens must be 2D (B>=1, L>=2), got shape {tuple(tokens.shape)}")
    rows, length = tokens.shape
    starts = mx.array(prompt_lens, dtype=mx.int32).reshape(-1)
    ends = mx.full(rows, length) if seq_lens is None else mx.array(seq_lens).reshape(-1)
    if not starts.shape == ends.shape == (rows,) or not mx.all(
        (starts >= 1) & (starts <= ends) & (ends <= length)
    ):
        raise ValueError(f"Invalid prompt_lens/seq_lens for batch shape {(rows, length)}")
    # Position i predicts token i + 1.
    position = mx.arange(length - 1)[None]
    mask = (position >= starts[:, None] - 1) & (position < ends[:, None] - 1)
    logprobs = mx.zeros((rows, length - 1), dtype=mx.float32)
    if not mx.any(mask):
        return logprobs, mask
    lm = getattr(model, "language_model", model)
    args = getattr(lm, "args", None)
    body = getattr(lm, "model", None)
    if body is None:
        raise RuntimeError(f"Cannot resolve backbone (.model) on {type(model).__name__}.")
    head = getattr(lm, "lm_head", None)
    project = head
    if head is None or getattr(args, "tie_word_embeddings", False):
        head = getattr(body, "embed_tokens", None)
        project = getattr(head, "as_linear", None)
    if project is None:
        raise RuntimeError(f"Cannot resolve LM head on {type(lm).__name__}.")
    cap = getattr(lm, "final_logit_softcapping", None) or getattr(
        args, "final_logit_softcapping", None
    )
    inp = tokens[:, :-1]
    if inp.shape[1] < 9:
        inp = mx.pad(inp, ((0, 0), (0, 9 - inp.shape[1])))
    hidden = body(inp)[:, : length - 1]
    targets = tokens[:, 1:]

    def score(wanted: Any, states: Any, weights: Any) -> Any:
        if weights:
            head.update(weights)
        scaled = project(states).astype(mx.float32)
        if cap:
            scaled = mx.tanh(scaled / cap) * cap
        chosen = mx.take_along_axis(scaled, wanted[..., None], axis=-1).squeeze(-1)
        return chosen - mx.logsumexp(scaled, axis=-1)

    first = starts.min().item() - 1
    last = ends.max().item() - 1
    chunks = [logprobs[:, :first]]
    weights = head.trainable_parameters() if use_checkpoint else None
    for at in range(first, last, chunk_size):
        part = slice(at, min(at + chunk_size, last))
        chunk = functools.partial(score, targets[:, part])
        if use_checkpoint:
            chunks.append(mx.checkpoint(chunk)(hidden[:, part], weights))
        else:
            chunks.append(mx.stop_gradient(chunk(hidden[:, part], None)))
            mx.eval(chunks[-1])
    chunks.append(logprobs[:, last:])
    return mx.where(mask, mx.concatenate(chunks, axis=1), 0.0), mask


def collate_episodes_to_batch(
    episodes: Sequence[MLXRolloutEpisode | Mapping[str, Any]],
    *,
    max_seq_len: int,
    pad_token_id: int = 0,
) -> tuple[Any, list[int], list[int], Any | None]:
    """Padded tokens, prompt and sequence lengths, and the old log-probabilities if all have them."""
    if not episodes:
        raise ValueError("episodes must be non-empty")
    _check_int("max_seq_len", max_seq_len, 2)
    import mlx.core as mx

    turns = [MLXRolloutEpisode.of(episode) for episode in episodes]
    sequences = [[*turn.prompt_ids, *turn.completion_ids][:max_seq_len] for turn in turns]
    prompts = [min(len(turn.prompt_ids), max_seq_len) for turn in turns]
    lengths = [len(sequence) for sequence in sequences]
    known = True
    old = []
    longest = max(2, *lengths)
    for i, (turn, prompt, length) in enumerate(zip(turns, prompts, lengths, strict=True)):
        if not prompt:
            raise ValueError(f"Episode {i} must have at least 1 prompt token")
        said = length - prompt
        logprobs = turn.old_logprobs[:said]
        if logprobs and len(logprobs) < said:
            raise ValueError(f"Episode {i} old_logprobs ({len(logprobs)}) < completion ({said})")
        known = known and len(logprobs) == said
        old.append([0.0] * (prompt - 1) + [*logprobs] + [0.0] * (longest - prompt - len(logprobs)))
    padded = [row + [int(pad_token_id)] * (longest - len(row)) for row in sequences]
    known = known and any(turn.old_logprobs for turn in turns)
    return (
        mx.array(padded, dtype=mx.int32),
        prompts,
        lengths,
        mx.array(old, dtype=mx.float32) if known else None,
    )


def save_mlx_adapter(
    model: Any,
    config: MLXHarnessRLConfig,
    output_dir: str | Path,
    *,
    num_layers: int,
    metrics: Sequence[MLXStepMetrics] = (),
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    weights = dict(tree_flatten(model.trainable_parameters()))
    if not weights:
        raise ValueError("Model has no trainable adapter parameters to export")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), weights)
    settings = {
        "fine_tune_type": "lora",
        "model": config.model,
        "num_layers": num_layers,
        "lora_parameters": config.lora_parameters(),
        "lora_rank": config.lora_rank,
        "lora_alpha": float(config.lora_alpha),
        "token_weight_mode": config.token_weight_mode,
        "quantization": config.quantization,
        "trained_reasoning": reasoning_setting(config.reasoning_effort),
        **(extra_metadata or {}),
    }
    atomic_write_json(out / "adapter_config.json", settings, sort_keys=True)
    atomic_write_jsonl(out / "metrics.jsonl", (step.to_dict() for step in metrics))
    return out


class MLXHarnessGRPOTrainer:
    """Clipped GRPO with a KL penalty to the base model, one update per group of episodes."""

    def __init__(
        self,
        model: Any,
        config: MLXHarnessRLConfig,
        *,
        tokenizer: Any = None,
        pad_token_id: int = 0,
    ) -> None:
        import mlx.core as mx
        import mlx.optimizers as optim

        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.pad_token_id = int(pad_token_id)
        mx.random.seed(int(config.seed))
        self.num_lora_layers, _ = apply_mlx_lora(model, config)
        self.optimizer = optim.AdamW(learning_rate=float(config.learning_rate))
        self.step_count = 0
        self.metrics_history: list[MLXStepMetrics] = []

    @classmethod
    def from_pretrained(
        cls,
        config: MLXHarnessRLConfig,
        *,
        trust_remote_code: bool = False,
    ) -> MLXHarnessGRPOTrainer:
        from mlx import nn
        from mlx_lm.utils import load, quantize_model

        model, tokenizer = load(
            config.model,
            tokenizer_config={"trust_remote_code": trust_remote_code},
            trust_remote_code=trust_remote_code,
        )
        ready = any(isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules())
        if config.quantization is not None and not ready:
            quantize_model(model, {}, 64, AFFINE_BITS[config.quantization])
        pad = tokenizer.pad_token_id
        pad = tokenizer.eos_token_id if pad is None else pad
        return cls(model, config, tokenizer=tokenizer, pad_token_id=pad or 0)

    def _logprobs(self, tokens: Any, prompts: list[int], lengths: list[int]) -> Any:
        size = self.config.logprob_chunk_size
        return chunked_sequence_logprobs(
            self.model, tokens, prompts, size, seq_lens=lengths, use_checkpoint=False
        )[0]

    def _loss(self, model: Any, batch: Mapping[str, Any]) -> tuple[Any, tuple[Any, ...]]:
        import mlx.core as mx

        config = self.config
        logprobs, mask = chunked_sequence_logprobs(
            model,
            batch["tokens"],
            batch["prompts"],
            config.logprob_chunk_size,
            seq_lens=batch["lengths"],
        )
        mask = mask.astype(mx.float32)
        weights = mask * batch["weights"]
        ratio = mx.exp(mx.clip(logprobs - batch["old"], -20.0, 20.0))
        clipped = mx.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
        policy = -mx.minimum(ratio * batch["advantages"], clipped * batch["advantages"])
        total = policy
        active = mask.sum()
        tokens = mx.maximum(active, 1.0)
        kl = mx.array(0.0)
        if batch["reference"] is not None:
            gap = mx.clip(batch["reference"] - logprobs, -50.0, 50.0)
            near = mx.minimum(gap, _KL_BEND)
            slope = math.expm1(_KL_BEND)
            per_token = mx.maximum(mx.expm1(near) - near + slope * (gap - near), 0.0)
            total = policy + config.kl_beta * per_token
            kl = (per_token * mask).sum() / tokens
        divisor = batch["divisor"] or mx.maximum(weights.sum(), 1.0)
        clip_fraction = ((ratio != clipped) * mask).sum() / tokens
        policy_loss = (policy * weights).sum() / divisor
        return (total * weights).sum() / divisor, (policy_loss, kl, active, clip_fraction)

    def train_step(
        self,
        episodes: Sequence[MLXRolloutEpisode | Mapping[str, Any]],
        *,
        out_dir: str | Path | None = None,
    ) -> MLXStepMetrics:
        """One update; skipped when no episode in the batch did better than another."""
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx import nn

        started = time.perf_counter()
        self.step_count += 1
        config = self.config
        episodes = [MLXRolloutEpisode.of(episode) for episode in episodes]
        advantages, weights = episode_advantages(episodes, config)
        scores = [0.0 if e.guard_blocks else e.correctness for e in episodes if e.usable]
        measured: dict[str, Any] = {
            "mean_advantage": sum(advantages) / max(1, len(advantages)),
            "mean_correctness": sum(scores) / max(1, len(scores)),
        }
        batch = None
        if any(advantages):
            tokens, prompts, lengths, old = collate_episodes_to_batch(
                episodes, max_seq_len=config.max_seq_len, pad_token_id=self.pad_token_id
            )
            if any(n > p and w for p, n, w in zip(prompts, lengths, weights, strict=True)):
                groups = {e.group_id for e, w in zip(episodes, weights, strict=True) if w}
                batch = {
                    "tokens": tokens,
                    "prompts": prompts,
                    "lengths": lengths,
                    "old": self._logprobs(tokens, prompts, lengths) if old is None else old,
                    "reference": None,
                    "advantages": mx.array(advantages)[:, None],
                    "weights": mx.array(weights)[:, None],
                    # Dr. GRPO divides by a constant, so long answers are not favoured.
                    "divisor": float(config.max_seq_len * len(groups))
                    if config.token_weight_mode == "dr_grpo"
                    else None,
                }
        if batch is None:
            measured["skipped"] = True
        else:
            if config.kl_beta > 0.0:
                with BaseReferenceContext(self.model):
                    batch["reference"] = self._logprobs(tokens, prompts, lengths)
            self.model.train()
            compute = nn.value_and_grad(self.model, self._loss)
            (loss, (policy, kl, active, clipped)), grads = compute(self.model, batch)
            grads, norm = optim.clip_grad_norm(grads, config.max_grad_norm)
            self.optimizer.update(self.model, grads)
            mx.eval(self.model.state, self.optimizer.state, loss, norm, policy, kl, clipped)
            measured.update(
                loss=loss.item(),
                pg_loss=policy.item(),
                mean_kl=kl.item(),
                grad_norm=norm.item(),
                active_tokens=int(active.item()),
                clip_frac=clipped.item(),
            )
        step = MLXStepMetrics(
            self.step_count,
            **measured,
            peak_memory_gib=mx.get_peak_memory() / _GIB,
            wall_s=time.perf_counter() - started,
        )
        self.metrics_history.append(step)
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            with (Path(out_dir) / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(step.to_dict(), sort_keys=True) + "\n")
        return step

    def save_adapter(
        self, output_dir: str | Path, *, extra_metadata: Mapping[str, Any] | None = None
    ) -> Path:
        return save_mlx_adapter(
            self.model,
            self.config,
            output_dir,
            num_layers=self.num_lora_layers,
            metrics=self.metrics_history,
            extra_metadata={"steps_completed": self.step_count, **(extra_metadata or {})},
        )
