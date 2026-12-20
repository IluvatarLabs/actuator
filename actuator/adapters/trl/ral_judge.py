"""Opt-in Kosmos Deslopper — Reinforced Adversarial Learning (RAL) co-trained judge.

Trains a style/quality discriminator alongside a generator to suppress generic AI slop while
strictly enforcing all three proven RAL stability laws (zero top-level ``torch``):

1. **Final-answer isolation (:func:`strip_reasoning_for_judge`):** Strips ``<think>...</think>``,
   ``<reasoning>...</reasoning>``, ``<thought>...</thought>``, ``<scratchpad>...</scratchpad>``,
   unclosed reasoning blocks, and chain-of-thought prefixes *strictly* before the discriminator
   ever sees an answer. The judge never sees chain-of-thought.
2. **Accuracy-capped judge updates:** Tracks discriminator accuracy on
   ``(real_reference, generated_final_answer)`` and skips judge weight updates whenever
   accuracy exceeds ``accuracy_cap`` (default ``0.85``), preventing generator gradient collapse.
3. **Historical replay (:class:`HistoricalReplayBuffer`):** Maintains a reservoir or FIFO
   replay buffer of past stripped generations and mixes them into every judge update batch at
   ``replay_ratio`` (default ``0.5``) so the discriminator never forgets earlier generator exploits.
"""

from __future__ import annotations

import math
import random
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "DEFAULT_ACCURACY_CAP",
    "DEFAULT_REPLAY_RATIO",
    "HFRalDiscriminator",
    "HistoricalReplayBuffer",
    "RalJudgeConfig",
    "RalJudgeController",
    "RalReplayItem",
    "RalScorerProtocol",
    "RalStepResult",
    "strip_reasoning_for_judge",
]

DEFAULT_ACCURACY_CAP = 0.85
DEFAULT_REPLAY_RATIO = 0.5

_REASONING_TAGS = ("think", "reasoning", "thought", "scratchpad")
_CLOSED_BLOCK_RE = re.compile(
    r"<(?P<tag>think|reasoning|thought|scratchpad)\b[^>]*>.*?</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_OPEN_TAG_RE = re.compile(
    r"<(?:think|reasoning|thought|scratchpad)\b[^>]*>.*$",
    re.IGNORECASE | re.DOTALL,
)
_CLOSE_TAG_RE = re.compile(
    r"</(?:think|reasoning|thought|scratchpad)\s*>",
    re.IGNORECASE,
)
_COT_PREFIX_WITH_DELIM_RE = re.compile(
    r"^\s*(?:(?:thought|reasoning|chain[- ]of[- ]thought|scratchpad|analysis)\s*[:\-]"
    r"|let(?:'s| us)\s+think\s+step[- ]by[- ]step\b)"
    r".*?\b(?:final\s+answer|final\s+response|answer|response)\s*:\s*",
    re.IGNORECASE | re.DOTALL,
)
_BARE_FINAL_PREFIX_RE = re.compile(
    r"^\s*(?:final\s+answer|answer)\s*:\s*",
    re.IGNORECASE,
)


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)) and value:
        for item in reversed(value):
            if isinstance(item, Mapping) and item.get("role") == "assistant":
                content = item.get("content", "")
                return content if isinstance(content, str) else str(content)
        last = value[-1]
        if isinstance(last, Mapping):
            content = last.get("content", "")
            return content if isinstance(content, str) else str(content)
    return str(value)


def strip_reasoning_for_judge(text: Any) -> str:
    """Strictly strip all reasoning tags and CoT prefixes before passing text to the judge.

    Guarantees that ``<think>...</think>``, ``<reasoning>...</reasoning>``,
    ``<thought>...</thought>``, ``<scratchpad>...</scratchpad>``, unclosed reasoning blocks,
    stray closing tags, and ``Thought: ... Final Answer: ...`` prefixes are removed completely
    so the discriminator only ever grades the user-facing final answer.
    """
    raw = _extract_text(text)
    if not raw:
        return ""

    # 1. Remove all well-formed paired reasoning blocks (iteratively for nested tags).
    cleaned = raw
    for _ in range(8):
        updated = _CLOSED_BLOCK_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated

    # 2. If a stray closing tag remains (e.g. opening tag lived in the prompt), drop everything before it.
    close_matches = list(_CLOSE_TAG_RE.finditer(cleaned))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]

    # 3. If an unclosed opening reasoning tag remains, truncate from that tag to EOF.
    cleaned = _OPEN_TAG_RE.sub("", cleaned)

    # 4. Strip explicit chain-of-thought prefixes preceding a Final Answer / Answer delimiter.
    cleaned = _COT_PREFIX_WITH_DELIM_RE.sub("", cleaned)
    cleaned = _BARE_FINAL_PREFIX_RE.sub("", cleaned)

    return cleaned.strip()


@dataclass(frozen=True)
class RalJudgeConfig:
    """Configuration for :class:`RalJudgeController`."""

    accuracy_cap: float = DEFAULT_ACCURACY_CAP
    replay_ratio: float = DEFAULT_REPLAY_RATIO
    replay_capacity: int = 1024
    replay_mode: Literal["reservoir", "fifo"] = "reservoir"
    accuracy_ema_alpha: float = 0.5
    reward_scale: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.accuracy_cap) or not (0.5 <= self.accuracy_cap <= 1.0):
            raise ValueError(
                f"accuracy_cap must be in [0.5, 1.0], got {self.accuracy_cap!r}."
            )
        if not math.isfinite(self.replay_ratio) or not (0.0 <= self.replay_ratio < 1.0):
            raise ValueError(
                f"replay_ratio must be in [0.0, 1.0), got {self.replay_ratio!r}."
            )
        if isinstance(self.replay_capacity, bool) or self.replay_capacity < 1:
            raise ValueError(
                f"replay_capacity must be a positive integer, got {self.replay_capacity!r}."
            )
        if self.replay_mode not in ("reservoir", "fifo"):
            raise ValueError(
                f"replay_mode must be 'reservoir' or 'fifo', got {self.replay_mode!r}."
            )
        if not math.isfinite(self.accuracy_ema_alpha) or not (0.0 < self.accuracy_ema_alpha <= 1.0):
            raise ValueError(
                f"accuracy_ema_alpha must be in (0.0, 1.0], got {self.accuracy_ema_alpha!r}."
            )
        if not math.isfinite(self.reward_scale) or self.reward_scale <= 0.0:
            raise ValueError(
                f"reward_scale must be a positive finite float, got {self.reward_scale!r}."
            )


@dataclass(frozen=True)
class RalReplayItem:
    """One historical stripped generation stored in :class:`HistoricalReplayBuffer`."""

    prompt: Any
    answer: str
    step: int


@dataclass(frozen=True)
class RalStepResult:
    """Telemetry and rewards produced by one :meth:`RalJudgeController.step` call."""

    step: int
    generator_rewards: tuple[float, ...]
    judge_accuracy: float
    moving_judge_accuracy: float
    judge_updated: bool
    skip_reason: str | None
    current_batch_size: int
    replayed_count: int
    judge_loss: float | None
    stripped_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "generator_rewards": list(self.generator_rewards),
            "judge_accuracy": self.judge_accuracy,
            "moving_judge_accuracy": self.moving_judge_accuracy,
            "judge_updated": self.judge_updated,
            "skip_reason": self.skip_reason,
            "current_batch_size": self.current_batch_size,
            "replayed_count": self.replayed_count,
            "judge_loss": self.judge_loss,
            "stripped_count": self.stripped_count,
        }


class HistoricalReplayBuffer:
    """Reservoir or FIFO replay buffer of historical stripped generator answers.

    Ensures the discriminator retains coverage of past generator outputs so the generator cannot
    cycle back to previously defeated slop patterns. Every inserted answer is passed through
    :func:`strip_reasoning_for_judge` so chain-of-thought can never enter the buffer.
    """

    def __init__(
        self,
        *,
        capacity: int = 1024,
        mode: Literal["reservoir", "fifo"] = "reservoir",
        seed: int = 0,
    ) -> None:
        if isinstance(capacity, bool) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}.")
        if mode not in ("reservoir", "fifo"):
            raise ValueError(f"mode must be 'reservoir' or 'fifo', got {mode!r}.")
        self.capacity = int(capacity)
        self.mode: Literal["reservoir", "fifo"] = mode
        self._rng = random.Random(seed)
        self._seen = 0
        self._fifo: deque[RalReplayItem] = deque(maxlen=self.capacity)
        self._reservoir: list[RalReplayItem] = []

    def __len__(self) -> int:
        return len(self._fifo) if self.mode == "fifo" else len(self._reservoir)

    @property
    def total_seen(self) -> int:
        return self._seen

    def items(self) -> tuple[RalReplayItem, ...]:
        if self.mode == "fifo":
            return tuple(self._fifo)
        return tuple(self._reservoir)

    def add(self, prompt: Any, generated_text: Any, *, step: int = 0) -> RalReplayItem:
        """Strip reasoning and insert one generation into the replay buffer."""
        item = RalReplayItem(
            prompt=prompt,
            answer=strip_reasoning_for_judge(generated_text),
            step=int(step),
        )
        self._seen += 1
        if self.mode == "fifo":
            self._fifo.append(item)
        else:
            if len(self._reservoir) < self.capacity:
                self._reservoir.append(item)
            else:
                slot = self._rng.randrange(self._seen)
                if slot < self.capacity:
                    self._reservoir[slot] = item
        return item

    def add_batch(
        self,
        prompts: Sequence[Any],
        generated_texts: Sequence[Any],
        *,
        step: int = 0,
    ) -> list[RalReplayItem]:
        if len(prompts) != len(generated_texts):
            raise ValueError(
                f"prompts ({len(prompts)}) and generated_texts ({len(generated_texts)}) must align."
            )
        return [self.add(p, g, step=step) for p, g in zip(prompts, generated_texts)]

    def sample(self, k: int) -> list[RalReplayItem]:
        """Sample up to ``k`` historical items uniformly without replacement."""
        if k <= 0 or len(self) == 0:
            return []
        pool = list(self._fifo) if self.mode == "fifo" else self._reservoir
        take = min(int(k), len(pool))
        return self._rng.sample(pool, take)

    def mix_batch(
        self,
        current_prompts: Sequence[Any],
        current_answers: Sequence[str],
        *,
        replay_ratio: float = DEFAULT_REPLAY_RATIO,
    ) -> tuple[list[Any], list[str], int]:
        """Mix current generations with historical replay samples at ``replay_ratio``.

        For ``replay_ratio = 0.5`` and ``B`` current items, draws up to ``B`` historical items
        (so replayed items form ~50% of the judge's negative batch when history is populated).
        Returns ``(mixed_prompts, mixed_answers, replayed_count)``.
        """
        if len(current_prompts) != len(current_answers):
            raise ValueError(
                f"current_prompts ({len(current_prompts)}) and current_answers ({len(current_answers)}) must align."
            )
        if not math.isfinite(replay_ratio) or not (0.0 <= replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio!r}.")

        cur_p = list(current_prompts)
        cur_a = [strip_reasoning_for_judge(a) for a in current_answers]
        if replay_ratio == 0.0 or len(self) == 0 or not cur_p:
            return cur_p, cur_a, 0

        desired_replay = max(1, int(round(len(cur_p) * (replay_ratio / (1.0 - replay_ratio)))))
        replayed = self.sample(desired_replay)
        mixed_p = cur_p + [item.prompt for item in replayed]
        mixed_a = cur_a + [item.answer for item in replayed]
        return mixed_p, mixed_a, len(replayed)


@runtime_checkable
class RalScorerProtocol(Protocol):
    """Protocol implemented by mock/pure-Python judges and :class:`HFRalDiscriminator`."""

    def score(self, prompts: Sequence[Any], answers: Sequence[str]) -> Sequence[float]:
        """Return real-ness probability in ``[0.0, 1.0]`` for each ``(prompt, answer)``."""
        ...

    def update(
        self,
        real_prompts: Sequence[Any],
        real_answers: Sequence[str],
        generated_prompts: Sequence[Any],
        generated_answers: Sequence[str],
    ) -> float:
        """Perform one discriminator update step and return scalar training loss."""
        ...


class HFRalDiscriminator:
    """Lazy-PyTorch Hugging Face sequence-classifier discriminator for RAL co-training.

    Imports ``torch`` strictly inside :meth:`score` and :meth:`update` so module import stays
    zero-torch.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        optimizer: Any = None,
        lr: float = 1e-5,
        max_length: int = 1024,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._optimizer = optimizer
        self.lr = float(lr)
        self.max_length = int(max_length)
        self.device = device

    def _ensure_optimizer(self) -> Any:
        if self._optimizer is None:
            import torch

            self._optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        return self._optimizer

    def _format_pairs(self, prompts: Sequence[Any], answers: Sequence[str]) -> list[str]:
        return [f"Prompt:\n{_extract_text(p)}\n\nAnswer:\n{a}" for p, a in zip(prompts, answers)]

    def _forward_logits(self, texts: Sequence[str]) -> Any:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        target_device = self.device
        if target_device is None:
            first_param = next(self.model.parameters(), None)
            if first_param is not None:
                target_device = first_param.device
        if target_device is not None:
            encoded = {k: v.to(target_device) for k, v in encoded.items()}
        outputs = self.model(**encoded)
        logits = outputs.logits
        if logits.ndim == 2 and logits.shape[-1] == 1:
            return logits.squeeze(-1)
        if logits.ndim == 2 and logits.shape[-1] == 2:
            return logits[:, 1] - logits[:, 0]
        return logits.reshape(-1)

    def score(self, prompts: Sequence[Any], answers: Sequence[str]) -> list[float]:
        import torch

        if not answers:
            return []
        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        try:
            with torch.no_grad():
                logits = self._forward_logits(self._format_pairs(prompts, answers))
                probs = torch.sigmoid(logits.float())
                return [float(x) for x in probs.detach().cpu().tolist()]
        finally:
            if was_training:
                self.model.train()

    def update(
        self,
        real_prompts: Sequence[Any],
        real_answers: Sequence[str],
        generated_prompts: Sequence[Any],
        generated_answers: Sequence[str],
    ) -> float:
        import torch
        import torch.nn.functional as F

        optimizer = self._ensure_optimizer()
        self.model.train()
        optimizer.zero_grad()

        real_texts = self._format_pairs(real_prompts, real_answers)
        gen_texts = self._format_pairs(generated_prompts, generated_answers)
        all_texts = real_texts + gen_texts
        logits = self._forward_logits(all_texts).float()
        targets = torch.cat(
            [
                torch.ones(len(real_texts), device=logits.device, dtype=torch.float32),
                torch.zeros(len(gen_texts), device=logits.device, dtype=torch.float32),
            ]
        )
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu().item())


class RalJudgeController:
    """Orchestrates RAL discriminator scoring, accuracy-capped updates, and replay mixing."""

    def __init__(
        self,
        scorer: RalScorerProtocol,
        config: RalJudgeConfig | None = None,
    ) -> None:
        self.scorer = scorer
        self.config = config if config is not None else RalJudgeConfig()
        self.replay_buffer = HistoricalReplayBuffer(
            capacity=self.config.replay_capacity,
            mode=self.config.replay_mode,
            seed=self.config.seed,
        )
        self._step = 0
        self._moving_accuracy: float | None = None
        self._updates_applied = 0
        self._updates_skipped = 0

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def moving_accuracy(self) -> float | None:
        return self._moving_accuracy

    @property
    def updates_applied(self) -> int:
        return self._updates_applied

    @property
    def updates_skipped(self) -> int:
        return self._updates_skipped

    def score_for_generator(
        self,
        prompts: Sequence[Any],
        generated_completions: Sequence[Any],
    ) -> list[float]:
        """Strip CoT from every completion (Law 1) and return generator rewards."""
        if len(prompts) != len(generated_completions):
            raise ValueError(
                f"prompts ({len(prompts)}) and generated_completions ({len(generated_completions)}) must align."
            )
        if not generated_completions:
            return []
        stripped = [strip_reasoning_for_judge(c) for c in generated_completions]
        probs = [float(p) for p in self.scorer.score(prompts, stripped)]
        return [p * self.config.reward_scale for p in probs]

    def step(
        self,
        prompts: Sequence[Any],
        real_references: Sequence[Any],
        generated_completions: Sequence[Any],
    ) -> RalStepResult:
        """Run one co-training step enforcing all three RAL stability laws."""
        n = len(prompts)
        if n == 0:
            raise ValueError("prompts, real_references, and generated_completions must be non-empty.")
        if len(real_references) != n or len(generated_completions) != n:
            raise ValueError(
                "prompts, real_references, and generated_completions must have equal lengths."
            )

        self._step += 1

        # Law 1: Strip reasoning/CoT strictly before the discriminator ever sees real or generated text.
        stripped_real: list[str] = []
        stripped_gen: list[str] = []
        stripped_count = 0
        for r_raw, g_raw in zip(real_references, generated_completions):
            r_text = _extract_text(r_raw)
            g_text = _extract_text(g_raw)
            r_clean = strip_reasoning_for_judge(r_text)
            g_clean = strip_reasoning_for_judge(g_text)
            if r_clean != r_text.strip():
                stripped_count += 1
            if g_clean != g_text.strip():
                stripped_count += 1
            stripped_real.append(r_clean)
            stripped_gen.append(g_clean)

        real_probs = [float(p) for p in self.scorer.score(prompts, stripped_real)]
        gen_probs = [float(p) for p in self.scorer.score(prompts, stripped_gen)]
        if len(real_probs) != n or len(gen_probs) != n:
            raise ValueError("scorer.score returned unexpected length.")

        correct_real = sum(1 for p in real_probs if p >= 0.5)
        correct_gen = sum(1 for p in gen_probs if p < 0.5)
        batch_accuracy = (correct_real + correct_gen) / float(2 * n)

        if self._moving_accuracy is None:
            self._moving_accuracy = batch_accuracy
        else:
            alpha = self.config.accuracy_ema_alpha
            self._moving_accuracy = alpha * batch_accuracy + (1.0 - alpha) * self._moving_accuracy

        # Law 2: Skip judge weight updates whenever judge accuracy exceeds accuracy_cap.
        judge_updated = False
        skip_reason: str | None = None
        judge_loss: float | None = None
        replayed_count = 0

        if batch_accuracy > self.config.accuracy_cap or self._moving_accuracy > self.config.accuracy_cap:
            self._updates_skipped += 1
            skip_reason = "accuracy_cap_exceeded"
        else:
            # Law 3: Mix historical generations from replay buffer into the judge update batch.
            mixed_gen_prompts, mixed_gen_answers, replayed_count = self.replay_buffer.mix_batch(
                prompts,
                stripped_gen,
                replay_ratio=self.config.replay_ratio,
            )
            judge_loss = float(
                self.scorer.update(
                    list(prompts),
                    stripped_real,
                    mixed_gen_prompts,
                    mixed_gen_answers,
                )
            )
            judge_updated = True
            self._updates_applied += 1

        # Push current stripped generations into replay history AFTER this step's update.
        self.replay_buffer.add_batch(prompts, stripped_gen, step=self._step)

        rewards = tuple(p * self.config.reward_scale for p in gen_probs)
        return RalStepResult(
            step=self._step,
            generator_rewards=rewards,
            judge_accuracy=batch_accuracy,
            moving_judge_accuracy=self._moving_accuracy,
            judge_updated=judge_updated,
            skip_reason=skip_reason,
            current_batch_size=n,
            replayed_count=replayed_count,
            judge_loss=judge_loss,
            stripped_count=stripped_count,
        )
