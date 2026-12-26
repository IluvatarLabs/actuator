"""What of a recipe costs memory: how it trains, on what model, and what it holds beside it."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from actuator.recipes.gguf_header import _GGUF_META
from actuator.recipes.memory.layout import Layout, layout, read_config, stored_quantization
from actuator.recipes.optimizers import get_custom_optimizer, is_actgra_optimizer
from actuator.recipes.schema import HEADS, ApplianceRecipe, TrainingSettings, run_dtype
from actuator.recipes.traits import Unavailable

PAIRED = ("dpo", "orpo", "simpo", "reward")
_METHOD_NAMES = {
    "simpo": "SimPO",
    "embed": "embeddings",
    "rerank": "a reranker",
    "distill": "distillation",
    "self_distill": "self-distillation",
    "reward": "a reward model",
    "circuit_breaker": "a circuit breaker",
}


def method_name(kind: str) -> str:
    """A training method as a sentence names it."""
    return _METHOD_NAMES.get(kind, kind.replace("_", " ") if kind in HEADS else kind.upper())


@dataclass(frozen=True)
class Load:
    """A recipe with its model's config, as the memory estimate reads the two.

    ``strict`` adds the strict check to what the recipe asks for, and ``device`` is where it trains
    if the recipe does not say.
    """

    recipe: ApplianceRecipe
    config: Mapping[str, Any]
    strict: bool = False
    device: str | None = None
    read_hub: bool = True

    @cached_property
    def s(self) -> TrainingSettings:
        return self.recipe.trainer_settings

    @cached_property
    def model(self) -> Layout:
        return layout(self.config, engine=self.s.engine)

    @property
    def kind(self) -> str:
        return self.recipe.transform.kind

    @property
    def gguf(self) -> Mapping[str, Any]:
        """What the header of a GGUF file says of its size."""
        return self.config.get(_GGUF_META) or {}

    @property
    def lora(self) -> bool:
        return self.recipe.lora is not None

    @property
    def mlx(self) -> bool:
        return self.s.engine == "mlx"

    @property
    def batch(self) -> int:
        return self.s.per_device_train_batch_size or 1

    @property
    def quantization(self) -> str | None:
        """The bits the weights are held in; a checkpoint stored in 4 stays in them."""
        return (self.recipe.quantization or stored_quantization(self.config)) if self.lora else None

    @property
    def optim(self) -> str:
        return self.s.optim or ""

    @property
    def actgra(self) -> bool:
        return not self.lora and is_actgra_optimizer(self.s.optim)

    @property
    def kept_whole(self) -> tuple[str, ...]:
        """What trains whole beside an adapter: the modules named, and both tables of new words."""
        words = ("embed_tokens", "lm_head") if self.recipe.vocab_adapt else ()
        return (*(self.recipe.lora_args.get("modules_to_save") or ()), *words) if self.lora else ()

    @property
    def branch(self) -> int:
        """The width of GRAFT's branches, or 0 without them."""
        return 0 if self.lora or not self.s.route_flagged else self.s.graft_branch_width or 128

    @property
    def checkpoints(self) -> bool:
        """Whether layers are recomputed: the default of every engine but MLX."""
        asked = self.s.gradient_checkpointing
        return bool(asked) if self.mlx else asked is not False

    @property
    def streams_loss(self) -> bool:
        """Whether Liger computes the loss without ever holding the logits."""
        chunked = ("dpo", "grpo") if self.s.engine == "actuator" else ("sft", "dpo", "grpo")
        plain = not self.branch and not is_actgra_optimizer(self.s.optim)
        return self.s.use_liger_kernel and plain and self.kind in chunked

    @property
    def takes_loss_in_parts(self) -> bool:
        """Whether a kernel works through the scores in parts; none does while their layer trains."""
        distills = self.kind == "distill" and self.writes_answers
        return (
            distills
            or self.kind == "mopd"
            or self.kind == "sft"
            and "lm_head" not in self.kept_whole
        )

    @property
    def writes_answers(self) -> bool:
        writes = ("grpo", "self_distill", "sdpo", "mopd")
        return self.kind in writes or self.s.distill_on_policy

    @property
    def scores_strictly(self) -> bool:
        return self.strict or self.recipe.eval.mode == "strict"

    @cached_property
    def fuses(self) -> bool:
        """Whether a Mac run merges its adapter into a 16-bit copy of the model."""
        from actuator.adapters.mlx import is_prequantized_mlx_base

        asked = {"merged", "gguf"} & {*self.recipe.formats}
        asked = asked or self.recipe.transform.merge_back is not None
        packed = {"read_hub": self.read_hub}
        return self.lora and bool(asked or is_prequantized_mlx_base(self.recipe.model, **packed))

    @cached_property
    def dtype(self) -> str:
        from actuator.recipes import hardware

        custom = get_custom_optimizer(self.s.optim)
        if self.s.dtype is not None:
            return self.s.dtype
        if self.actgra or (custom is not None and custom.requires_bf16_weights):
            return "bfloat16"
        if self.mlx:
            return self.model.dtype
        here = self.s.device or self.device
        here = here or ("cuda" if hardware.detect().kind == "cuda" else "cpu")
        slow = run_dtype(None, here, fast_bfloat16=hardware.processor_bfloat16())
        return slow or (self.model.dtype if self.lora or self.s.route_flagged else "float32")

    @property
    def keeps_reference(self) -> bool:
        """Whether a second frozen copy of the model stays loaded to compare against."""
        kind = self.kind
        if self.mlx or self.lora:
            return self.mlx and kind in ("dpo", "grpo")
        if kind == "dpo":
            return not self.recipe.trainer_args.get("precompute_ref_log_probs")
        if kind == "grpo":
            return self.recipe.effective_grpo_beta() > 0.0
        copies = kind in ("self_distill", "sdpo") and self.recipe.transform.teacher_model_kind
        return kind == "kto" or copies in (None, "base", "ema")

    def held(self, models: Iterable[str], **how: Any) -> int:
        """The bytes of other models that stay loaded beside the one that trains."""
        from actuator.recipes.memory.estimate import weights

        return sum(weights(read_config(m, read_hub=self.read_hub), **how) for m in models)

    @cached_property
    def teachers(self) -> int:
        transform = self.recipe.transform
        if self.kind not in ("distill", "grpo"):
            return 0
        several = self.kind == "distill" and (transform.teacher_models or {}).values()
        return self.held(set(several or filter(None, [transform.teacher_model])))

    @cached_property
    def reward_models(self) -> int:
        if self.kind not in ("grpo", "sdpo"):
            return 0
        entries = (
            e.partition("=")[0].strip() for e in (self.recipe.transform.reward or "").split(",")
        )
        scorers = [e.removeprefix("rm:").strip() for e in entries if e.startswith("rm:")]
        return self.held(filter(None, scorers), head=False)

    def having(self, changes: Mapping[str, Any]) -> Load:
        """The same load with some settings of the recipe changed, by their places."""
        return replace(self, recipe=self.recipe.having(changes))

    @property
    def basis(self) -> str:
        """What trains and at what size, in words."""
        how = "QLoRA" if self.quantization else "LoRA" if self.lora else "full fine-tuning"
        if self.branch:
            how = f"GRAFT (branches {self.branch} wide)"
        elif self.actgra:
            how += f" with ActGRA (rank {self.s.actgra_rank or 128})"
        method = "" if self.kind == "sft" else f"{method_name(self.kind)}, "
        unit = "tokens in each answer" if self.writes_answers else "tokens"
        unit += ", chosen and rejected" if self.kind in PAIRED else ""
        engine = " on MLX" if self.mlx else ""
        return f"{method}{how}{engine} at batch {self.batch} x {self.s.max_length} {unit}"


def load(recipe: ApplianceRecipe, *, config: Mapping[str, Any] | None = None, **known: Any) -> Load:
    """The load of a recipe, or :class:`Unavailable` with the reason why it cannot be estimated."""
    if recipe.transform.kind in HEADS:
        raise Unavailable("the memory of a small head beside a frozen model is not estimated")
    if recipe.trainer_settings.max_length is None:
        raise Unavailable(
            "training.padding_free without training.packing and training.max_length cuts no "
            "example, so its longest rows decide the memory"
        )
    if config is None:
        hub = known.get("read_hub", True)
        config = read_config(recipe.model, read_hub=hub, gguf_file=recipe.gguf_file)
    return Load(recipe, config, **known)
