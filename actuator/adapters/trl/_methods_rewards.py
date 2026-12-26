"""A run's reward functions: TRL's and reward models', how a recipe combines them with judges, and a
teacher's opinion of each answer as a reward."""

from __future__ import annotations

import functools
import inspect
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import RolloutEnvironment, ToolCall, ToolResult, completion_text
from actuator.probes.reward import _entries, reward_functions
from actuator.probes.rubrics import (
    GateReward,
    RewardStage,
    RubricCriterion,
    RubricJudge,
    RubricSpec,
    SequentialReward,
    WeightedSumReward,
    load_rubric_spec,
    read_rubric_file,
)
from actuator.recipes.compat import veto_requested
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import ApplianceRecipe, hub_source

UNSCORED_SHARE = "frac_answers_unscored"
_NOT_TOOLS = ("reset", "get_reward")


class TrainingEnvironment(RolloutEnvironment):
    """An environment that knows why it could not score an answer.

    ``causes`` counts the errors by type; ``advice`` says what the latest one was and what to do.
    """

    def __init__(self) -> None:
        self.causes: Counter[str] = Counter()
        self.advice = ""

    def scores(self, completions: Sequence[Any], **columns: Any) -> list[float]:
        """One reward per answer, NaN where nothing could score it."""
        return RolloutEnvironment.reward_func(self)(completions, **columns)

    def reward_func(self) -> EnvironmentReward:
        return EnvironmentReward(self, "".join(c if c.isalnum() else "_" for c in self.name))


class RecordedReward:
    """An environment's reward function, with a record of the answers it could not score."""

    causes: Counter[str] = Counter()

    def __init__(self, score: Callable[..., list[float]], name: str) -> None:
        self._score = score
        self.__name__ = name
        self.answers = 0
        self.unscored = 0
        self.missed: list[bool] = []  # the latest batch's answers that nothing could score

    def __call__(
        self, completions: Sequence[Any] = (), *, log_metric: Any = None, **columns: Any
    ) -> list[float]:
        scores = self._score(completions, **columns)
        self.missed = [not math.isfinite(score) for score in scores]
        if log_metric is not None and scores:
            log_metric(UNSCORED_SHARE, sum(self.missed) / len(scores))
        self.answers += len(scores)
        self.unscored += sum(self.missed)
        return scores


class EnvironmentReward(RecordedReward):
    """A :class:`TrainingEnvironment`'s scores as the reward function TRL calls."""

    def __init__(self, env: TrainingEnvironment, name: str) -> None:
        super().__init__(env.scores, name)
        self.env = env
        self.causes = env.causes

    def __call__(self, completions: Sequence[Any] = (), **columns: Any) -> list[float]:
        first = self.answers == 0
        before = Counter(self.causes)
        scores = super().__call__(completions, **columns)
        if first:
            parts = _on_every_process(
                [len(scores), sum(self.missed), dict(self.causes - before), self.env.advice]
            )
            played = sum(part[0] for part in parts)
            if played and sum(part[1] for part in parts) >= played:
                advice = next((part[3] for part in parts if part[3]), "")
                raise none_scored(self.env.name, played, _summed(part[2] for part in parts), advice)
        return scores


def none_scored(name: str, answers: int, causes: Mapping[str, int], advice: str) -> ActuatorRefusal:
    """What to tell a user whose environment scored none of the first step's answers."""
    why = ", ".join(f"{cause} {count}" for cause, count in sorted(causes.items()))
    said = f"{name} could not score any of the first {answers} answers ({why}). {advice}"
    return ActuatorRefusal(said.rstrip())


def _on_every_process(value: Any) -> list[Any]:
    from accelerate import PartialState
    from accelerate.utils import gather_object

    return [value] if PartialState().num_processes == 1 else gather_object([value])


def _summed(counts: Any) -> dict[str, int]:
    return dict(sorted(sum(map(Counter, counts), Counter()).items()))


def unscored(trainer: Any) -> dict[str, Any]:
    """What the receipt says of the answers ``trainer``'s environment could not score."""
    rewards = map(inspect.unwrap, getattr(trainer, "reward_funcs", ()))
    reward = next((found for found in rewards if isinstance(found, RecordedReward)), None)
    if reward is None:
        return {}
    parts = _on_every_process([reward.answers, reward.unscored, dict(reward.causes)])
    return {
        "answers": sum(part[0] for part in parts),
        "answers_unscored": sum(part[1] for part in parts),
        "unscored_causes": _summed(part[2] for part in parts),
    }


def leaves_out_unscored(func: Callable[..., Any], reward: RecordedReward) -> Callable[..., Any]:
    """``func``, leaving out the answers ``reward``, called before it, could not score."""

    def kept(values: Any) -> list[Any]:
        return [math.nan if gone else v for gone, v in zip(reward.missed, values, strict=True)]

    if inspect.iscoroutinefunction(func):

        async def gated(*args: Any, **kwargs: Any) -> list[Any]:
            return kept(await func(*args, **kwargs))
    else:

        def gated(*args: Any, **kwargs: Any) -> list[Any]:
            return kept(func(*args, **kwargs))

    return functools.wraps(func)(gated)


def call_tools(env: Any, calls: Sequence[ToolCall]) -> list[ToolResult]:
    """Call ``env``'s public methods as tools. What one raises is its answer to the model."""
    results = []
    for call in calls:
        hidden = call.name.startswith("_") or call.name in _NOT_TOOLS
        tool = None if hidden else getattr(env, call.name, None)
        error = f"unknown tool {call.name!r}"
        if callable(tool):
            try:
                results.append(ToolResult(call.call_id, call.name, str(tool(**call.arguments))))
                continue
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        results.append(ToolResult(call.call_id, call.name, f"Error: {error}", is_error=True))
    return results


def tools_schema(env_class: type) -> list[dict[str, Any]]:
    """The JSON schemas of ``env_class``'s public methods."""
    from transformers.utils import get_json_schema

    return [
        get_json_schema(method)
        for name, method in inspect.getmembers(env_class, inspect.isfunction)
        if not name.startswith("_") and name not in _NOT_TOOLS
    ]


# --- Combining rewards with judges ---


def _is_judge(reward: Any) -> bool:
    name = str(getattr(reward, "__name__", "")).lower()
    graded = hasattr(reward, "judge") or hasattr(reward, "rubric_judge")
    return graded or name.startswith(("judge_", "judge:", "rubric_", "rubric:"))


def _judge_model(rubric: Any, *settings: Any) -> str | None:
    """The judge a combinator's entry names, itself or in its rubric file."""
    if isinstance(rubric, str) and Path(rubric).expanduser().is_file():
        rubric = read_rubric_file(rubric)
    for place in (*settings, rubric):
        for key in ("judge_model", "model") if isinstance(place, Mapping) else ():
            if str(place.get(key) or "").strip():
                return str(place[key]).strip()
    return None


def _rubric_reward(rubric: Any, mode: str | None, model: str | None) -> Any:
    """A judge asked about ``rubric``: a rubric, its file, or a ``judge:`` entry."""
    if isinstance(rubric, str) and rubric.strip().startswith("judge:"):
        from actuator.probes.judge import parse_judge_spec

        model = rubric.strip()
        mode = "score" if mode == "score" else "veto"
        asked = parse_judge_spec(model)
        whole = RubricCriterion("rubric", asked.rubric, weight=1.0, blocker=mode == "veto")
        spec = RubricSpec(name=f"veto:{asked.model}", mode=mode, criteria=(whole,))
    else:
        spec = load_rubric_spec(rubric)
        spec = replace(spec, mode=mode) if mode in ("veto", "score") else spec
    if not (model or "").strip():
        raise FlowError("reward_combinator rubric needs a judge model.")
    return RubricJudge(spec, model=model.strip()).as_reward_func()


CombinedRewards = tuple[list[Any], list[float] | None]


class _Combinator:
    """How ``transform.reward_combinator`` and ``rubric_mode`` join a run's rewards."""

    def __init__(self, recipe: ApplianceRecipe, funcs: list[Any], dataset: Any) -> None:
        self.recipe = recipe
        self.funcs = funcs
        self.dataset = dataset
        self.asked = dict(recipe.transform.reward_combinator or {})
        self.vetoes = veto_requested(recipe.transform)
        self.judged = [_is_judge(func) for func in funcs]
        named = _entries(str(recipe.transform.reward)) if recipe.transform.reward else []
        given = [1.0 if weight is None else float(weight) for _, weight in named]
        self.own = len(funcs) - len(given)
        self.names = [name for name, _ in named]
        self.weights = [1.0, *given] if self.own == 1 else given
        if self.own not in (0, 1):
            self.weights = [1.0] * len(funcs)

    def judges_take_away(self) -> CombinedRewards:
        if not self.vetoes or not any(self.judged):
            return self.funcs, None
        rows = list(zip(self.funcs, self.judged, self.weights, strict=True))
        checked = [(f, w) for f, judge, w in rows if not judge]
        if not checked:
            raise FlowError(
                "rubric_mode: veto requires a deterministic checker; every reward is a judge."
            )
        reward: Any = checked[0][0]
        if len(checked) > 1:
            reward = WeightedSumReward(checked, normalize_weights=True)
        for func, judge, _ in rows:
            if judge:
                reward = GateReward(reward, func, threshold=0.5, mode="veto")
        return [reward], [1.0]

    def gate(self) -> CombinedRewards:
        name = str(self.asked.get("primary") or "").strip()
        if not name:
            at = next((i for i, judge in enumerate(self.judged) if not judge), None)
            reward = None if at is None else self.funcs[at]
        elif self.own == 1 and name == str(self.recipe.transform.environment or "").strip():
            at = 0
            reward = self.funcs[0]
        elif self.own >= 0 and name in self.names:
            at = self.own + self.names.index(name)
            reward = self.funcs[at]
        else:
            at = None
            reward = reward_functions(name, self.dataset, training=True)[0][0]
        rubric = self.asked.get("veto_rubric") or self.asked.get("secondary")
        if reward is None:
            if self.vetoes and (any(self.judged) or rubric is not None):
                raise FlowError(
                    "reward_combinator gate requires a deterministic primary under veto."
                )
            return self.funcs, None
        if self.vetoes and _is_judge(reward):
            named = self.asked.get("primary")
            raise FlowError(f"reward_combinator.primary ({named}) is a judge under veto.")
        others = [i for i in range(len(self.funcs)) if i != at]
        gates = [self.funcs[i] for i in others if self.vetoes and self.judged[i]]
        kept = [i for i in others if not (self.vetoes and self.judged[i])]
        if rubric is not None:
            model = _judge_model(rubric, self.asked) or self.recipe.eval.judge
            gates.insert(0, _rubric_reward(rubric, "veto" if self.vetoes else "score", model))
        if not gates:
            return self.funcs, None
        for judge in gates:
            reward = GateReward(
                reward,
                judge,
                threshold=float(self.asked.get("threshold", 0.5)),
                mode="veto" if self.vetoes else "bonus",
                veto_threshold=float(self.asked.get("veto_threshold", 0.0)),
                bonus_weight=float(self.asked.get("bonus_weight", 0.1)),
            )
        first = 1.0 if at is None else self.weights[at]
        return [reward, *(self.funcs[i] for i in kept)], [first, *(self.weights[i] for i in kept)]

    def _entry(self, entry: Mapping[str, Any], mode: str, own: Any = None) -> Any:
        named = entry.get("reward") or entry.get("rubric")
        judge = isinstance(named, Mapping) or str(named or "").strip().startswith("judge:")
        reward = own
        if named and not judge:
            reward = reward_functions(str(named), self.dataset, training=True)[0][0]
        if self.vetoes and (judge or _is_judge(reward)):
            raise FlowError(f"reward_combinator {mode} cannot add judge score under veto.")
        if not judge:
            return reward
        scored = (self.recipe.transform.rubric_mode or "").strip().lower() or None
        model = _judge_model(named, entry, self.asked) or self.recipe.eval.judge
        return _rubric_reward(named, scored, model)

    def joined(self, mode: str) -> CombinedRewards:
        listed = self.asked.get("stages" if mode == "sequential" else "rewards")
        parts = []
        for at, e in enumerate(listed if isinstance(listed, list) else ()):
            base_fn = self.funcs[at] if mode == "sequential" and at < len(self.funcs) else None
            reward = self._entry(e, mode, base_fn)
            if reward is not None:
                parts.append((reward, e))
        if not parts:
            return self.funcs, None
        if mode == "weighted_sum":
            return [WeightedSumReward([(r, float(e.get("weight", 1.0))) for r, e in parts])], None
        return [
            SequentialReward(
                [
                    RewardStage(r, str(e.get("name") or ""), float(e.get("threshold", 0.5)))
                    for r, e in parts
                ]
            )
        ], None


def _apply_reward_combinator(
    recipe: ApplianceRecipe, funcs: list[Any], dataset: Any
) -> CombinedRewards:
    """``funcs`` joined as the recipe asks, and their weights where joining changed them."""
    rewards = _Combinator(recipe, funcs, dataset)
    if not rewards.asked:
        return rewards.judges_take_away()
    mode = str(rewards.asked.get("mode") or "gate").strip().lower()
    if mode in ("sequential", "weighted_sum"):
        return rewards.joined(mode)
    return rewards.gate() if mode == "gate" else (funcs, None)


def with_abstentions(recipe: ApplianceRecipe, funcs: Sequence[Any]) -> list[Any]:
    """``funcs`` paying for an honest "I don't know" when ``graceful_abstention`` is on."""
    if not recipe.transform.graceful_abstention:
        return list(funcs)
    if recipe.transform.kind != "grpo":
        raise ActuatorRefusal(
            f"graceful_abstention applies only to grpo, not {recipe.transform.kind!r}.",
            code="refused",
        )
    from actuator.probes.abstention import GracefulRewardWrapper

    group = recipe.trainer_args.get("num_generations")
    return [
        func
        if isinstance(func, GracefulRewardWrapper)
        else GracefulRewardWrapper(func, group_size=group)
        for func in funcs
    ]


# --- A teacher's opinion ---


class TeacherReward:
    """How much likelier a frozen teacher finds each answer than the policy does, per token, as a
    score standardized over the batch and capped at 5 deviations."""

    __name__ = "teacher_guidance_reward"

    def __init__(self, recipe: ApplianceRecipe, tokenizer: Any) -> None:
        self.recipe = recipe
        self.weight = float(recipe.transform.teacher_weight)
        self.limit = int(recipe.trainer_settings.max_length or 2048)
        self.thinks = bool(recipe.trainer_settings.enable_thinking)
        self.tokenizer = tokenizer
        self.trainer: Any = None  # set once the trainer exists: the policy is its model
        self._teacher: Any = None

    def _prompt_ids(self, prompt: Any) -> list[int]:
        text = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        chat = isinstance(prompt, (list, tuple)) and prompt and isinstance(prompt[0], Mapping)
        if not chat or not getattr(self.tokenizer, "chat_template", None):
            return text.encode(str(prompt or ""), add_special_tokens=True)
        from actuator.modeling.probes import render_chat

        return render_chat(self.tokenizer, prompt, tokenize=True, thinking=self.thinks)

    def __call__(
        self,
        completions: Sequence[Any],
        prompts: Sequence[Any] | None = None,
        completion_ids: Sequence[Sequence[int]] | None = None,
        **_: Any,
    ) -> list[float]:
        import torch

        from actuator.adapters.trl._methods_trainers import load_teacher
        from actuator.adapters.trl.fastpath.chunked_lm_head import score
        from actuator.adapters.trl.measure import _eval_context, pad_id, padded, padded_mask

        policy = self.trainer.accelerator.unwrap_model(self.trainer.model)
        if self._teacher is None:
            teacher = load_teacher(self.recipe, self.recipe.transform.teacher_model)
            self._teacher = teacher.eval().requires_grad_(False).to(policy.device)
        text = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        if completion_ids is None:
            completion_ids = [
                text.encode(completion_text(answer), add_special_tokens=False)
                for answer in completions
            ]
        rows = []
        labels = []
        for prompt, answer in zip(prompts or [""] * len(completions), completion_ids, strict=True):
            asked = list(self._prompt_ids(prompt))
            answer = list(answer)[: max(0, self.limit - len(asked))]
            rows.append(asked + answer)
            labels.append([-100] * len(asked) + answer)
        batch = {
            "input_ids": padded(rows, pad_id(text)).to(policy.device),
            "attention_mask": padded_mask(rows, policy.device),
            "labels": padded(labels, -100).to(policy.device),
        }
        with _eval_context(policy, use_adapter=None):
            ours = score(policy, batch)
            theirs = score(self._teacher, batch)
        gaps = theirs.logps.float() - ours.logps.float()
        valid = ours.mask & gaps.isfinite()
        counts = valid.sum(dim=1)
        means = gaps.masked_fill(~valid, 0.0).sum(dim=1) / counts.clamp(min=1)
        scored = means[counts > 0]
        if len(scored) < 2 or float(scored.std(unbiased=False)) <= 1e-8:
            return [0.0] * len(rows)
        shares = (means - scored.mean()) / (scored.std(unbiased=False) + 1e-8)
        return torch.where(counts > 0, shares.clamp(-5.0, 5.0) * self.weight, 0.0).tolist()


# --- TRL's rewards and reward models ---


class TrlReward:
    """``trl.rewards.<name>`` for text and chat completions alike. Picklable: the async trainer
    hands it to its rollout process."""

    def __init__(self, name: str) -> None:
        import trl.rewards

        self.__name__ = name
        self.__doc__ = getattr(trl.rewards, name).__doc__

    def __call__(self, completions: list[Any], **columns: Any) -> list[float | None]:
        import trl.rewards

        chats = [
            [{"role": "assistant", "content": text}] if isinstance(text, str) else text
            for text in completions
        ]
        return getattr(trl.rewards, self.__name__)(chats, **columns)


trl_reward = TrlReward


class ModelReward:
    """A reward model (``rm:<id>``) scoring as TRL does.

    Pickling ships only the id, and the copy loads on first use, so the async trainer's rollout
    process scores on the GPU as the trainer does."""

    def __init__(self, spec: str, *, training: bool = False) -> None:
        self.spec = spec
        self.training = training
        self.__name__ = Path(hub_source(spec)[0]).name or spec
        self._load()

    def _load(self) -> None:
        from actuator.adapters.loading import loaders

        source, revision = hub_source(self.spec)
        models, tokenizers = loaders("reward", None)
        self._model = models.from_pretrained(source, revision=revision, use_kernels=False).eval()
        self._tokenizer = tokenizers.from_pretrained(source, revision=revision)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model.config.get_text_config().pad_token_id = self._tokenizer.pad_token_id

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_model": None, "_tokenizer": None}

    def __call__(self, prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        import torch
        from accelerate import PartialState
        from trl.data_utils import apply_chat_template, is_conversational

        if self._model is None:
            self._load()
        texts = [prompt + answer for prompt, answer in zip(prompts, completions, strict=True)]
        if is_conversational({"prompt": prompts[0]}):
            texts = [
                apply_chat_template({"messages": turns}, self._tokenizer)["text"] for turns in texts
            ]
        device = PartialState().device
        read = self._tokenizer(
            text=texts,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            scores = self._model.to(device)(**read).logits[:, 0].float().tolist()
        if not self.training:
            from actuator.adapters.trl.measure import _release

            del read
            self._model.to("cpu")
            _release(str(device))
        return scores


model_reward = ModelReward


def group_size_problem(recipe: ApplianceRecipe, processes: int) -> str | None:
    """Why a run's batches cannot hold whole groups of answers to one prompt, else ``None``."""
    kind = recipe.transform.kind
    if kind not in ("grpo", "sdpo"):
        return None
    from trl import GRPOConfig

    s = recipe.trainer_settings
    told = recipe.trainer_args
    group = told.get("num_generations", 4 if kind == "sdpo" else GRPOConfig.num_generations)
    whole = s.per_device_train_batch_size * processes
    made = told.get("generation_batch_size")
    steps = told.get("steps_per_generation")
    batch = whole * (steps if steps is not None else s.gradient_accumulation_steps)
    scored = told.get("num_generations_eval") or group
    rows = told.get("per_device_eval_batch_size", GRPOConfig.per_device_eval_batch_size)
    why = None
    if made is not None and steps is not None:
        why = "trainer_args sets both generation_batch_size and steps_per_generation; keep one."
    elif group < (1 if kind == "sdpo" else 2):
        why = f"num_generations={group} is too small for {kind}."
    elif made is not None and (made % whole or made % group):
        why = f"generation_batch_size={made} must be a multiple of {math.lcm(whole, group)}."
    elif s.select_best and rows * processes % scored:
        why = f"select_best eval batch {rows * processes} must be divisible by {scored}."
    elif made is None and batch % group:
        why = (
            f"GRPO samples {batch}/step, not divisible by num_generations={group}. "
            f"Set per_device_train_batch_size={group}."
        )
    return None if why is None else f"{why} Nothing was run."
