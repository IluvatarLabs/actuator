"""What a check is asked about: the steps, each with its options, its recipe and what it works on.

One recipe is a pipeline of one step, and so is one block; the rules never see the difference.
"""

from __future__ import annotations

import contextlib
import os
import platform
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

from actuator.adapters.trl.vllm_placement import is_non_colocated_vllm
from actuator.errors import ActuatorRefusal
from actuator.recipes import stages
from actuator.recipes.compat.files import has_pictures
from actuator.recipes.contracts import CompatFinding
from actuator.recipes.hardware.detect import Machine
from actuator.recipes.optimizers import get_custom_optimizer, given_adapters
from actuator.recipes.registry import BlockDef
from actuator.recipes.schema import (
    VERIFIERS,
    ApplianceRecipe,
    ControlConfig,
    is_gguf_source,
    offload_layers_active,
    rollout_kv_cache_mode,
    value_at,
)
from actuator.recipes.traits import ModelTraits, inspect_model_traits, stored_as


class Options(dict):
    """The options a step states; as attributes also what its block has for the others."""

    def __init__(self, stated: Mapping[str, Any] = {}, usual: Any = None) -> None:
        super().__init__(stated)
        self.usual = usual

    def __getattr__(self, name: str) -> Any:
        return self[name] if name in self else getattr(self.usual, name, None)


@dataclass(frozen=True)
class Made:
    """Something a step works on: what an earlier step made, or a path or model the recipe names.

    ``step`` made it, or nobody here did. ``weights`` is the step whose weights are in it, which a
    merge, an export or a quantization passes on. ``about`` is what a verdict judged.
    """

    kind: str
    step: str = ""
    name: str = ""
    weights: str = ""
    traits: ModelTraits | None = None
    scope: str | None = None
    about: tuple[Made, ...] = ()


class Input(NamedTuple):
    """One entry of a step's ``inputs``: its key, the step or path it names, and what of it."""

    key: str
    step: str
    path: str
    artifact: str


@dataclass(eq=False)
class Step:
    """One step with its options, the recipe it trains with, and what the steps before it left."""

    block: BlockDef
    options: Options = field(default_factory=Options)
    id: str = ""
    recipe: ApplianceRecipe | None = None
    spec: stages.StepSpec | None = None
    inputs: tuple[Input, ...] = ()
    scope: str | None = None
    before: list[Step] = field(default_factory=list)
    start: Made | None = None
    taken: list[tuple[str, Made]] = field(default_factory=list)
    leaves: tuple[Made, ...] = ()
    asked: Asked | None = None
    problems: list[CompatFinding] = field(default_factory=list)

    # What it is

    @property
    def kind(self) -> str:
        return self.block.kind

    @property
    def trains(self) -> bool:
        """Whether it trains with a recipe of its own, so that training settings count."""
        return self.recipe is not None and self.kind != "abliterate"

    @property
    def named(self) -> str:
        """How a sentence begins that is about this step."""
        return f"Step `{self.id}`" if self.id else f"`{self.kind}`"

    @property
    def body(self) -> Mapping[str, Any]:
        """The recipe a pipeline step carries, as it is written."""
        return (self.spec and self.spec.recipe) or {}

    def after(self, *kinds: str) -> Step | None:
        """The last step of these kinds before this one."""
        return next((step for step in reversed(self.before) if step.kind in kinds), None)

    # What it works on

    @property
    def model(self) -> ModelTraits:
        """What is known of the model it starts from."""
        held = self.start.traits if self.start else None
        return held or ModelTraits(self.model_name)

    @property
    def model_name(self) -> str:
        named = self.recipe.model if self.recipe else None
        return str((self.start and self.start.name) or named or "")

    @property
    def is_gguf(self) -> bool:
        file = self.recipe.gguf_file if self.recipe else None
        return self.model.artifact_kind == "gguf" or is_gguf_source(self.model_name, file)

    @property
    def is_moe(self) -> bool | None:
        """Whether the model has experts; ``None`` when its files could not be read."""
        return self.model.is_moe if self.model.config_loaded else self.model.is_moe or None

    @cached_property
    def reads_pictures(self) -> bool:
        return self.model.has_processor or bool(self.trains and has_pictures(self.t.dataset))

    # Where it runs

    @property
    def gpus(self) -> int:
        return self.asked.gpus

    @property
    def on(self) -> str:
        """``cuda``, ``mps`` or ``cpu``: what it computes on; empty when nobody asked."""
        chosen = self.s.device if self.trains else None
        if chosen in ("cpu", "mps") or self.asked.machine is None:
            return chosen or ""
        return self.asked.machine.kind

    @property
    def builds_no_torchao(self) -> bool:
        """TorchAO is built for Linux on Intel and AMD processors.

        A Mac that asks about an NVIDIA GPU plans for another computer.
        """
        here = (platform.system(), platform.machine().lower())
        plans = here[0] == "Darwin" and self.on == "cuda"
        return bool(self.asked.machine) and not plans and here != ("Linux", "x86_64")

    @property
    def cards(self) -> int:
        """How many NVIDIA GPUs this computer has."""
        here = self.asked.machine
        return len(here.gpu_ids or here.gpu_memory_gib) if here and here.kind == "cuda" else 0

    @cached_property
    def sharded(self) -> bool:
        launched = map(os.environ.get, ("ACCELERATE_USE_FSDP", "FSDP_SHARDING_STRATEGY"))
        said = (self.args.get("fsdp"), self.args.get("fsdp_config"))
        return self.asked.shares or self.asked.offload or any(said) or any(launched)

    # Its training recipe

    @cached_property
    def s(self) -> Any:
        """The training settings, with the method's defaults."""
        return self.recipe.trainer_settings

    @property
    def t(self) -> Any:
        return self.recipe.transform

    @property
    def args(self) -> Mapping[str, Any]:
        return self.recipe.trainer_args if self.recipe else {}

    @property
    def engine(self) -> str:
        return (self.s.engine or "actuator") if self.trains else ""

    @property
    def method(self) -> str:
        """The training method, which some steps are not named after."""
        return self.t.kind if self.trains else ""

    @cached_property
    def optimizer(self) -> Any:
        return get_custom_optimizer(self.s.optim)

    @cached_property
    def control(self) -> ControlConfig:
        return self.recipe.control_config()

    @property
    def kept(self) -> Any:
        """What the run protects of the original model's behavior."""
        return self.control.preserve if self.control.enabled else None

    @property
    def anchored(self) -> bool:
        """Whether training is held close to the original model."""
        held = self.control.adaptive_kl if self.control.enabled else None
        return bool(held or (self.kept and (self.kept.kl_coef > 0 or self.kept.safety_anchor)))

    @property
    def offloads(self) -> bool:
        return offload_layers_active(self.s.offload_layers)

    @property
    def compresses_kv(self) -> bool:
        return rollout_kv_cache_mode(self.s.rollout_kv_cache) is not None

    @property
    def vllm_elsewhere(self) -> bool:
        """Whether vLLM runs beside or between training rather than inside it."""
        return is_non_colocated_vllm(self.s.vllm_mode, use_vllm=self.s.use_vllm)

    @property
    def held_in_4bit(self) -> bool:
        """Whether bitsandbytes holds the model in 4 bits, as it is stored or as it is loaded."""
        method = stored_as({"quantization_config": self.model.quantization_config}).method
        return method == "nf4" or (self.recipe.quantization == "nf4" and method != "mxfp4")

    @property
    def has_server(self) -> bool:
        """Whether this run is told of a vLLM server that is up already."""
        return bool(self.args.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER"))

    @property
    def has_teacher_servers(self) -> bool:
        """Whether MOPD teacher server URLs are set in the recipe or launcher environment."""
        return bool(
            self.t.teacher_server_urls
            or os.environ.get("ACTUATOR_TEACHER_SERVERS")
            or os.environ.get("ACTUATOR_TEACHER_SERVER_URLS")
        )

    @cached_property
    def adapters(self) -> list[Mapping[str, Any]]:
        """The PEFT settings of the adapter it makes, or of those it goes on from."""
        earlier = (self.t.init_adapter_path, self.t.uni_mopd_init_adapters)
        found = given_adapters(self.recipe.lora, self.recipe.lora_args, *earlier)
        return [settings for settings in found.values() if settings]

    @property
    def plays_episodes(self) -> bool:
        """Whether an answer takes several turns: with an environment, tools or an agent program."""
        from actuator.probes.envs import _REGISTRY

        named = (self.t.environment or "").lower()
        if self.t.tools or self.harnesses or not named.startswith("env:"):
            other = named and not named.startswith(VERIFIERS)  # those often ask for one answer
            return bool(self.t.tools or self.harnesses or other)
        return bool(getattr(_REGISTRY.get(named[4:].strip()), "multi_turn", False))

    @property
    def harnesses(self) -> tuple[str, ...]:
        """The agent programs a training run plays its tasks with."""
        return self.t.harnesses if self.trains else ()

    @property
    def trains_agent(self) -> bool:
        """Whether weights learn from an agent program that plays in containers."""
        plays = self.kind in ("harness_adapter", "coopt") or bool(self.harnesses)
        return self.trains and self.method == "grpo" and plays and not self.agent_on_mac

    @property
    def agent_on_mac(self) -> bool:
        return self.spec is not None and stages.is_local_mlx_harness_step(self.spec)

    def value(self, setting: str) -> Any:
        """What the recipe says for a setting by its path, or the block for an option."""
        if setting == "kind":
            return self.kind
        if not self.trains:
            return self.options.get(setting)
        section, _, name = setting.partition(".")
        return (
            getattr(self.s, name)
            if section == "training" and name
            else self.recipe.setting(setting)
        )

    def stated(self, setting: str) -> Any:
        """What the recipe itself says for a setting, without the method's defaults."""
        return value_at(self._written, setting)

    @cached_property
    def _written(self) -> Mapping[str, Any]:
        return self.recipe.model_dump(exclude_unset=True)

    def has_part(self, name: str) -> bool:
        """Whether a speed-up of Actuator's engine is on, as each is unless a recipe says no."""
        return self.engine == "actuator" and self.recipe.engine_args.get(name) is not False

    @property
    def distillation_mode(self) -> str:
        default = "sampled_token" if self.method == "sdpo" else "topk_logits"
        return str(self.args.get("distillation_mode") or default).lower()

    @property
    def unscaled(self) -> bool:
        """Whether the loss takes rewards as they are."""
        scaled = str(self.args.get("scale_rewards")).lower() not in ("false", "none")
        stated = "scale_rewards" in self.args
        return self.s.loss_type == "dr_grpo" or (stated and not scaled)

    @property
    def packs(self) -> tuple[str, ...]:
        """The checks that ask prompts of a pack."""
        from actuator.eval.spec import is_pack

        return tuple(filter(is_pack, self.recipe.probes))

    # What it writes

    @property
    def ctx(self) -> Mapping[str, Any]:
        return self.asked.context if self.asked else {}

    @property
    def block_qat(self) -> bool:
        return self.kind in ("qat", "recovery_qat") or (
            self.block.trains and bool(self.ctx.get("qat_scheme"))
        )

    @property
    def block_four_bit(self) -> bool:
        if not (self.block.trains or self.kind == "recovery_qat"):
            return False
        q = str(self.ctx.get("quantization") or "").strip().lower()
        return q == "nf4" or (q == "affine4" and self.block_qat)

    @property
    def block_unanchored(self) -> bool:
        if self.kind != "agem":
            return False
        retain = ("fused_kl", "safety_anchor", "safe_sft", "heal", "circuit_breaker")
        if self.asked and any(s.kind in retain for s in self.asked.steps):
            return False
        c = self.ctx
        return not (
            float(c.get("kl_coef") or 0) > 0
            or float(c.get("preserve_kl") or 0) > 0
            or c.get("adaptive_kl")
            or c.get("safety_anchor")
        )

    @property
    def block_eager_kl(self) -> bool:
        if self.kind != "fused_kl":
            return False
        c = self.ctx
        return bool(
            self.on in ("cpu", "mps")
            or str(c.get("dtype") or "").strip().lower() == "float16"
            or c.get("trainable_lm_head") is True
            or c.get("full_finetune") is True
        )

    @property
    def budgeted(self) -> bool:
        """Whether a size or a quality limit chooses the types of a GGUF file."""
        o = self.options
        return self.kind == "quantize_gguf" and (o.target_vram or o.max_kld) is not None

    @cached_property
    def quants(self) -> tuple[str, ...]:
        """The types a GGUF file is written in, or the scheme of another format."""
        from actuator.actuators.quantize import gguf_types

        o = self.options
        if self.kind != "quantize_gguf":
            default = "int4" if self.kind == "quantize_torchao" else None
            return tuple(filter(None, [o.scheme or default]))
        return () if self.budgeted or o.allocation else tuple(gguf_types(o.quant))


@dataclass
class Asked:
    """One check: its steps in order, and what is known beside them.

    ``start`` is the model it begins with. ``named`` says the steps are blocks named in a list,
    whose order is what is asked, ``alone`` that each works on ``start`` itself, and ``draft`` that
    the recipe is a form not filled in yet. ``machine`` is the computer it is for, and ``gpus`` how
    many of its GPUs. ``can_reflect`` says a model that proposes edits is at hand, ``looks_up`` that
    files and task sets are looked up, and ``read_hub`` that the ``config.json`` of a model that is
    not here may be fetched. ``shares`` says the GPUs share the model, which is too large for one,
    and ``offload`` that they keep it in main memory (``--fsdp-offload``). ``chooses`` says that
    Actuator writes the recipe for this computer: what is not installed is asked too, and what is
    in doubt.
    """

    steps: list[Step] = field(default_factory=list)
    pipe: stages.PipelineRecipe | None = None
    skipped: tuple[str, ...] = ()
    scope: str = "org"
    start: Made | None = None
    named: bool = False
    alone: bool = False
    draft: bool = False
    machine: Machine | None = None
    gpus: int = 1
    export_mode: str | None = None
    export_anyway: bool = False
    can_reflect: bool = False
    looks_up: bool = True
    read_hub: bool = False
    shares: bool = False
    offload: bool = False
    chooses: bool = False
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for at, step in enumerate(self.steps):
            step.asked = self
            step.before = self.steps[:at]


def read_model(named: Any, file: str | None = None, read_hub: bool = False) -> ModelTraits:
    """What the files of a model say about it, or nothing where they cannot be read."""
    if isinstance(named, ModelTraits):
        return named
    with contextlib.suppress(ActuatorRefusal, OSError, ValueError, TypeError, KeyError):
        return inspect_model_traits(str(named or ""), allow_hub=read_hub, gguf_file=file)
    return ModelTraits(str(named or ""))


def input_of(key: str, raw: Any, steps: list[str]) -> Input:
    """An entry of ``inputs``: ``$q.gguf`` is the GGUF of step ``q``, or else a step of that name."""
    parsed = stages.parse_step_input_ref(raw, known_step_ids=steps)
    where, name, artifact = parsed or ("step", f"{raw or '$'}", "")
    named = str(key).strip().lower().replace("-", "_")
    if where == "path":
        return Input(named, "", str(name), "")
    return Input(named, str(name), "", artifact.lower().replace("-", "_"))


def reward_names(spec: Any) -> list[str]:
    return [name.strip() for name in str(spec or "").split(",") if name.strip()]


def by_judge(reward: str) -> bool:
    """Whether a model gives this reward, and no rule."""
    return reward.lower().startswith(("judge:", "rubric:", "rm:"))
