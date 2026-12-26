"""What a setting is: one field with its type, limits, default, help, methods and former places."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
)

from actuator.errors import ActuatorRefusal
from actuator.eval.spec import normalize_canary_suites

PREFERENCES = ("dpo", "kto", "orpo", "simpo")
OWN_TEACHER = ("self_distill", "sdpo")
TEXT = ("sft", *PREFERENCES, "grpo", "reward", "distill", *OWN_TEACHER, "mopd", "circuit_breaker")
VECTORS = ("embed", "rerank")
HEADS = ("decision", "router", "cartridge", "reward_head")
TRAINED = (*TEXT, *VECTORS)
BY_TRL = tuple(method for method in TEXT if method != "circuit_breaker")  # which has its own loop
WRITERS = tuple(method for method in TEXT if method != "reward")  # what they train writes answers
METHODS = (*TRAINED, *HEADS, "abliterate")

HARBOR = "harbor:"
VERIFIERS = "vf:"
OPENENV = "openenv:"
# What a Mac holds a model in, and its bits.
AFFINE_BITS = {"affine4": 4, "affine8": 8}
MANAGED_ENV_PREFIXES = (HARBOR, VERIFIERS, "env:", OPENENV)
FAST_PATH_PARTS = (
    "fused_lora",
    "fast_attention",
    "fast_qsa",
    "fused_nf4",
    "fused_norm",
    "fused_loss",
    "compile_layers",
    "lean_step",
)
# The losses of TRL's DPO.
DPO_LOSSES = (
    "sigmoid",
    "hinge",
    "ipo",
    "exo_pair",
    "nca_pair",
    "robust",
    "bco_pair",
    "sppo_hard",
    "aot",
    "aot_unpaired",
    "discopop",
    "apo_zero",
    "apo_down",
    "sft",
    "sigmoid_norm",
    "udpo",
)
# The losses GRPO has with answers that are older than the weights, and those TRL has beside them.
ASYNC_LOSSES = ("icepop", "ipo", "ppo", "cispo", "dapo", "dr_grpo")
ASYNC_DEFAULT_LOSS = "icepop"
TRL_GRPO_LOSSES = ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo", "vespo")
ASYNC_IMPORTANCE_SAMPLING_MODE = "token_truncate"
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
VLLM_ADAPTER_SLOTS = 4
# The PEFT starts that move a part of the original weights into the adapter.
_MOVING_STARTS = ("pissa", "olora", "corda", "loftq", "astra", "lora_ga")


@dataclass(frozen=True)
class About:
    """What Actuator knows of a setting beside what Pydantic keeps.

    ``methods`` read it; none named means those its section is for. ``was`` are the places it had
    before, which are still read, and ``owns`` the library options that would set the same thing.
    ``flag`` is its command-line flag, with other spellings after it, where that is not its name, and
    ``bare`` what the flag means without a value. ``holds`` is the section whose settings are keys
    of a mapping, and ``file`` says that the value can name a file of the user's.
    """

    methods: tuple[str, ...] = ()
    was: tuple[str, ...] = ()
    owns: tuple[str, ...] = ()
    flag: str = ""
    bare: Any = None
    holds: Any = None
    file: bool = False

    def __call__(self, schema: Any) -> None:
        """Pydantic hands its JSON schema to whatever is kept with a field."""


def setting(default: Any, said: str, **known: Any) -> Any:
    """A field of a section: its default, one line of help, and what :class:`About` holds."""
    return Field(default, description=said, json_schema_extra=About(**known))


def option(said: str, **known: Any) -> Any:
    """The same in the type of a dataclass field, whose default stands after the type."""
    return Field(description=said, json_schema_extra=About(**known))


def about(field: Any) -> About:
    known = field.json_schema_extra
    return known if isinstance(known, About) else About()


def own_section(method: str) -> str:
    """The part of ``transform:`` that is one method's own."""
    return {"abliterate": "surgery", "rerank": "embed"}.get(method, method)


class Section(BaseModel):
    """A part of a recipe. ``read_by`` are the methods that read its settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# Reading one value


def _not_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"must be a number, not a boolean, got {value!r}")
    return value


def names(value: Any) -> Any:
    """A comma-separated string as a list."""
    return [n.strip() for n in value.split(",") if n.strip()] if isinstance(value, str) else value


def _switch(value: Any) -> Any:
    """A setting that takes words, where off and false mean ``none``."""
    word = value.strip().lower() if isinstance(value, str) else value
    return "none" if word is False or word in ("off", "false", "") else word


def checked(check: Callable[[Any], Any]) -> AfterValidator:
    """A value its own reader accepts, kept as it was written."""

    def asked(value: Any) -> Any:
        try:
            check(value)
        except ActuatorRefusal as exc:
            raise ValueError(str(exc)) from None
        return value

    return AfterValidator(asked)


# Types. The numbers refuse true and false, which Pydantic otherwise reads as 1 and 0.
Switch = BeforeValidator(_switch)
Names = BeforeValidator(names)
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Loss = Annotated[Text, Field(examples=list(DPO_LOSSES))]
Int = Annotated[int, BeforeValidator(_not_bool)]
Count = Annotated[Int, Field(gt=0)]
Whole = Annotated[Int, Field(ge=0)]
Tokens = Annotated[Int, Field(ge=16, le=32768)]
Number = Annotated[float, BeforeValidator(_not_bool), Field(allow_inf_nan=False)]
Positive = Annotated[Number, Field(gt=0.0)]
Amount = Annotated[Number, Field(ge=0.0)]
Share = Annotated[Number, Field(ge=0.0, le=1.0)]
Canary = Annotated[bool | str | tuple[str, ...] | list[str], checked(normalize_canary_suites)]
EvalMode = Literal["fast", "strict", "none"]
SavedAs = Literal["adapter", "merged", "lora-gguf", "bundle"]


# What a value means to its readers


def offload_layers_active(value: Any) -> bool:
    return value == "auto" or (isinstance(value, int) and not isinstance(value, bool) and value > 0)


def vllm_weight_sharing_active(value: Any) -> bool:
    return value in ("auto", "shared", "sleep")


def rollout_kv_cache_mode(value: Any) -> str | None:
    return value if value in ("int4", "int3") else None


def vllm_lora_rank(rank: int) -> int | None:
    return next((each for each in VLLM_LORA_RANKS if each >= rank), None)


def run_dtype(declared: str | None, device: str, *, fast_bfloat16: bool) -> str | None:
    """The number format weights load in, or nothing for the checkpoint's own."""
    slow = declared is None and device == "cpu" and not fast_bfloat16
    return "float32" if slow else declared


def moves_base(start: Any) -> bool:
    """Whether an adapter with this ``init_lora_weights`` changes the weights beneath it.

    With it switched off, or put on the original again, a model like that is another one.
    """
    return str(start or "").lower().startswith(_MOVING_STARTS)


def is_gguf_source(model: str | None, gguf_file: str | None = None) -> bool:
    """Whether the model is a GGUF file, or a folder holding one instead of a checkpoint."""
    name = str(model or "").strip()
    if str(gguf_file or "").strip() or name.lower().endswith(".gguf"):
        return True
    folder = Path(name or ".").expanduser()
    checkpoint = (folder / "config.json", folder / "adapter_config.json")
    try:
        if not name or not folder.is_dir() or any(path.is_file() for path in checkpoint):
            return False
        return any(p.is_file() and p.suffix.lower() == ".gguf" for p in folder.iterdir())
    except OSError:
        return False
