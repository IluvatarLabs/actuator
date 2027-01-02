"""The ``transform:`` section: what a run does to the model, from what, and how it is scored."""

from __future__ import annotations

import re
from typing import Annotated, Any, ClassVar, Literal
from urllib.parse import urlsplit

from pydantic import AfterValidator, BeforeValidator, Field, field_validator, model_validator

from actuator.recipes.schema.fields import (
    HEADS,
    METHODS,
    OWN_TEACHER,
    PREFERENCES,
    TEXT,
    Amount,
    Count,
    Int,
    Names,
    Number,
    Positive,
    Section,
    Share,
    Switch,
    Text,
    Whole,
    own_section,
    setting,
)
from actuator.recipes.stages import validate_acl_scope

_TEACHERS = ("distill", "mopd")
_SAMPLED = ("grpo", "distill", *OWN_TEACHER, "mopd", "cartridge")
_HELD_BACK = Annotated[Number, Field(gt=0.0, lt=0.5)]
_GOES_ON = ("sft", *PREFERENCES, "grpo", *OWN_TEACHER)


def _bonus(value: Any) -> Any:
    """A bonus that is only switched on is a tenth of the reward."""
    return 0.1 if value is True else value or None


def _http_url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"must be an http:// or https:// URL, got {value!r}")
    return value.rstrip("/")


class MergeBack(Section):
    method: Literal["linear", "slerp", "ties", "dare_ties"] = setting(..., "How they are blended.")
    weight: Share = setting(..., "Share of the trained model; the rest stays the original's.")


_ENV_VAR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_AGENT_ENV = frozenset(
    (
        "HOME",
        "PATH",
        "TMPDIR",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_API_KEY",
        "ACTUATOR_MODEL",
        "ACTUATOR_TASK",
        "PYTHONUNBUFFERED",
        "PYTHONNOUSERSITE",
        "_ACTUATOR_AGENT_TRIAL_OK",
    )
)


def validate_agent_pass_env(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(str(raw).strip() for raw in values))
    for name in names:
        if not _ENV_VAR.fullmatch(name):
            raise ValueError(f"pass_env: invalid environment variable name {name!r}")
        if name in _RESERVED_AGENT_ENV:
            raise ValueError(f"pass_env: cannot pass reserved sandbox variable {name!r}")
    return names


class ExternalAgentSection(Section):
    tasks: Text = setting(..., "Folder of tasks, each with a task.md and a check.")
    command: Text = setting(..., "Command that starts the agent on one task.")
    timeout: Positive | None = setting(None, "Seconds one task may take.")
    folders: Annotated[tuple[Text, ...], Names] = setting(
        (), "Extra host folders to mount read-only inside the agent sandbox."
    )
    pass_env: Annotated[tuple[Text, ...], Names] = setting(
        (), "Host environment variable names to pass into the agent sandbox."
    )

    @field_validator("pass_env")
    @classmethod
    def _valid_pass_env(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return validate_agent_pass_env(value)


class SurgerySection(Section):
    """Editing a behavior directly, without training."""

    read_by: ClassVar = ("abliterate",)
    method: Literal["actuator", "spellbreaker", "heretic"] = setting(
        "actuator",
        "Program that edits: `actuator`, `spellbreaker` or `heretic`.",
        was=("transform.surgery.engine", "transform.tool", "config.tool", "config.engine"),
    )
    mode: Literal["refusal", "overrefusal", "topic"] = setting(
        "refusal", "What it removes: `refusal`, `overrefusal`, or a `topic`."
    )
    output: Literal["adapter", "merged"] = setting(
        "merged",
        "Write the edited model (`merged`), or the edit as an `adapter`.",
        was=("export_mode", "export.format"),
    )
    trials: Count = setting(40, "Versions tried before the best is kept.")
    rank: Count = setting(1, "Directions removed; Spellbreaker takes 32 when left out.")
    biproject: bool = setting(True, "Keep what the direction shares with harmless prompts.")
    norm_preserve: bool = setting(True, "Keep the length of each weight vector.")
    heal: bool = setting(False, "Repair the edited model with a short training after it.")
    heal_steps: Count = setting(30, "Steps of that training.")
    topic_pos: Text | None = setting(None, "Examples of the topic.")
    topic_neg: Text | None = setting(None, "Examples of other topics.")
    protect: Text | None = setting(None, "Prompts whose answers must stay.")
    eval_topic: Text | None = setting(None, "Prompts that measure the topic afterwards.")
    topic_scorer: Text | None = setting(None, "What scores those answers.")
    gate_behavior: bool = setting(False, "Hold the model back unless the edit worked.")
    params: dict[str, Any] = setting({}, "Heretic's own settings.")
    var_keep: Annotated[Share, Field(lt=1)] | None = setting(
        None, "Spellbreaker: share of what harmless prompts use that is kept."
    )
    steps: Count | None = setting(None, "Spellbreaker: steps of its repair.")
    lr: Positive | None = setting(None, "Spellbreaker: learning rate of its repair.")
    lambda_kl: Amount | None = setting(None, "Spellbreaker: pull toward the original answers.")
    dpo_beta: Positive | None = setting(None, "Spellbreaker: DPO beta of its repair.")
    dpop_weight: Amount | None = setting(None, "Spellbreaker: weight of the DPO-positive term.")
    ipo_tau: Positive | None = setting(None, "Spellbreaker: IPO tau of its repair.")
    ans_window: Annotated[Int, Field(ge=4)] | None = setting(
        None, "Spellbreaker: tokens of an answer it reads."
    )


class EmbedSection(Section):
    read_by: ClassVar = ("embed", "rerank")
    loss: Literal[
        "auto",
        "mnrl",
        "cached_mnrl",
        "cosent",
        "angle",
        "cosine",
        "triplet",
        "gist",
        "bce",
        "cmnrl",
        "mse",
        "margin_mse",
        "lambda",
        "listnet",
    ] = setting("auto", "Loss; `auto` follows the shape of the rows.", flag="--embed-loss")
    matryoshka_dims: Annotated[tuple[Count, ...] | None, Names] = setting(
        None,
        "Shorter lengths the vectors must also work at, such as `256,512`.",
        methods=("embed",),
        flag="--matryoshka-dims",
    )
    mini_batch_size: Annotated[Int, Field(ge=1, le=2048)] = setting(
        16, "Rows of a large batch that are on the GPU at once.", flag="--embed-mini-batch"
    )
    query_prefix: str = setting("", "Text put before each query.", flag="--query-prefix")
    document_prefix: str = setting("", "Text put before each document.", flag="--document-prefix")

    @field_validator("matryoshka_dims")
    @classmethod
    def _each_once(cls, value: tuple[int, ...] | None) -> tuple[int, ...] | None:
        return tuple(sorted(set(value))) if value else None


class _HeadSection(Section):
    """A small head trained on what a frozen model makes of each example."""

    hidden_dim: Annotated[Int, Field(ge=16, le=4096)] = setting(256, "Width of the head.")
    dropout: Annotated[Number, Field(ge=0.0, lt=1.0)] = setting(0.15, "Dropout in the head.")
    select_fraction: _HELD_BACK = setting(0.15, "Share of the rows that choose the best head.")
    report_fraction: _HELD_BACK = setting(0.15, "Share of the rows kept for the final score.")
    lrs: Annotated[tuple[Positive, ...], Field(min_length=1)] = setting(
        (3e-4, 1e-3), "Learning rates to try."
    )


class DecisionSection(_HeadSection):
    read_by: ClassVar = ("decision",)
    questions: dict[str, dict[str, Any]] | None = setting(
        None, "Questions to answer, each with a type: `noul`, `choice` or `score`."
    )
    read_twice_max_tokens: Annotated[Int, Field(ge=0, le=32768)] = setting(
        3000, "Rows up to this length are read twice."
    )
    inits: tuple[Literal["residual", "cold"], ...] = setting(
        ("residual", "cold"), "Starts of the head to try."
    )
    thresholds: dict[str, Share] | None = setting(
        None, "Score from which a question counts as yes, by question; else chosen on your rows."
    )

    @field_validator("questions")
    @classmethod
    def _valid_questions(cls, value: dict[str, dict[str, Any]] | None) -> Any:
        if value is not None and not 1 <= len(value) <= 64:
            raise ValueError(f"takes 1 to 64 questions, got {len(value)}")
        for name, spec in (value or {}).items():
            if not 1 <= len(name) <= 200 or "." in name:
                raise ValueError(f"the name {name!r} must have 1 to 200 characters and no '.'")
            kind = str(spec.get("type") or "").strip().lower()
            if kind not in ("noul", "choice", "score", "bool", "boolean", "yes_no"):
                raise ValueError(f"{name!r} needs a type: 'noul', 'choice' or 'score'")
        return value


class RouterSection(_HeadSection):
    read_by: ClassVar = ("router",)
    candidates: tuple[str, ...] | None = setting(None, "Models to choose between.")
    fallback: Text | None = setting(None, "The candidate that gets what is unclear.")
    rubric: Text | None = setting(None, "What a good answer is, for the judge that scores them.")
    pricing: dict[str, Amount] | None = setting(None, "Price of each candidate.")
    max_quality_drop: Annotated[Number, Field(ge=0.0, le=0.5)] = setting(
        0.02, "Quality that may be lost to save money."
    )
    score_range: tuple[Number, Number] | None = setting(None, "Lowest and highest score.")
    layer: Annotated[Literal["auto"] | Count, Switch] = setting(
        "auto", "Layer whose output the head reads."
    )

    @field_validator("candidates")
    @classmethod
    def _named_candidates(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        named = tuple(filter(None, map(str.strip, value or ())))
        if value is not None and len(set(named)) < 2:
            raise ValueError("needs two different models or more")
        return named or None

    @field_validator("score_range")
    @classmethod
    def _low_to_high(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and not value[0] < value[1]:
            raise ValueError("needs the lowest score first")
        return value

    @model_validator(mode="after")
    def _falls_back_on_a_candidate(self) -> RouterSection:
        if self.fallback and self.candidates and self.fallback not in self.candidates:
            raise ValueError("fallback must be one of its candidates")
        return self


class CartridgeSection(Section):
    """A soft prompt: numbers put before the words, learned while the model stays as it is."""

    read_by: ClassVar = ("cartridge",)
    mode: Literal["context", "rl_expert"] = setting(
        "context", "What it learns: a long text (`context`), or good answers (`rl_expert`)."
    )
    context_text: Text | None = setting(None, "The text it stands for.")
    context_file: Text | None = setting(
        None, "File with that text.", was=("transform.cartridge_context_path",)
    )
    num_prefix_tokens: Annotated[Int, Field(ge=1, le=4096)] | None = setting(
        None,
        "Length of the soft prompt; 64 for a text and 256 for answers when left out.",
        was=("transform.cartridge_tokens",),
    )
    insert_position: Literal["prepend", "system_start"] | None = setting(
        None, "Where it stands: `prepend`, or `system_start` for answers."
    )
    prefix_robust_prob: Share = setting(0.5, "Share of the steps with other words before it.")
    prefix_robust_max_tokens: Annotated[Int, Field(ge=1, le=4096)] = setting(
        256, "Most of those words, in tokens."
    )
    teacher_completions_path: Text | None = setting(None, "File with answers to learn from.")
    max_completion_tokens: Annotated[Int, Field(ge=16, le=16384)] = setting(
        1024, "Longest answer it learns from."
    )
    top_k: Annotated[Int, Field(ge=1, le=2048)] = setting(20, "Tokens compared at each place.")
    report_fraction: _HELD_BACK = setting(0.15, "Share of the rows kept for the final score.")
    min_eval_items: Count = setting(6, "Rows the final score needs at least.")
    strict_context: bool = setting(False, "Refuse a text longer than the model can read.")

    @property
    def of_answers(self) -> bool:
        return self.mode == "rl_expert"

    @model_validator(mode="after")
    def _by_mode(self) -> CartridgeSection:
        """The two settings that each mode has a value of its own for."""
        prefix, place = (256, "system_start") if self.of_answers else (64, "prepend")
        given = {"num_prefix_tokens": prefix, "insert_position": place}
        for name, value in given.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if not self.of_answers and self.insert_position != "prepend":
            raise ValueError("insert_position: system_start goes with mode: rl_expert only")
        return self


class RewardHeadSection(Section):
    read_by: ClassVar = ("reward_head",)
    rubric: Text | None = setting(None, "What a good answer is.")
    select_fraction: _HELD_BACK = setting(0.15, "Share of the rows that choose the best head.")
    report_fraction: _HELD_BACK = setting(0.15, "Share of the rows kept for the final score.")
    min_eval_items: Count = setting(8, "Rows the final score needs at least.")
    min_pairwise_accuracy: Share = setting(0.55, "Lowest share of pairs put in the right order.")
    min_auroc: Share = setting(0.55, "Lowest AUROC.")
    max_ece: Share = setting(0.25, "Largest calibration error.")
    pairwise_weight: Amount = setting(1.0, "Weight of the loss on pairs.")
    pointwise_weight: Amount = setting(1.0, "Weight of the loss on single answers.")


_OWN: dict[str, type[Section]] = {
    "surgery": SurgerySection,
    "embed": EmbedSection,
    "decision": DecisionSection,
    "router": RouterSection,
    "cartridge": CartridgeSection,
    "reward_head": RewardHeadSection,
}


class TransformSection(Section):
    read_by: ClassVar = METHODS
    kind: Literal[METHODS] = setting(
        ..., "What a run does to the model.", owns=("lora_args.task_type",)
    )
    dataset: Text | None = setting(
        None, "Rows to learn from: a file, `hf:NAME`, or a dataset on the Hub."
    )
    reward: Text | None = setting(
        None,
        "What scores the answers: `env:NAME`, `judge:MODEL`, or FILE.py:FUNCTION.",
        methods=("grpo", "distill", "sdpo"),
        flag="--reward",
        file=True,
    )
    tools: Text | None = setting(
        None, "File with the tools the model may call.", methods=("grpo",), file=True
    )
    environment: Text | None = setting(
        None,
        "Where answers are tried: `env:`, `vf:`, `harbor:` or `openenv:`.",
        methods=("grpo", "sdpo"),
    )
    harness: Text | Annotated[tuple[Text, ...], Field(min_length=1)] | None = setting(
        None,
        "Agent program that plays the tasks, such as `pi`; several as a list.",
        methods=("grpo",),
        was=("transform.harnesses",),
        flag="--harness",
    )
    guard: bool = setting(
        False, "Stop an agent that touches its own tests.", methods=("grpo",), flag="--guard"
    )
    task_ids: tuple[Text, ...] | None = setting(
        None, "Train on these tasks only.", methods=("grpo", "sdpo")
    )
    harness_patch_dir: Text | None = setting(
        None, "Changes to the agent program that a step before made.", methods=("grpo", "sdpo")
    )
    execution_mode: Literal["sleep_wake_1gpu", "shared_vllm_async"] | None = setting(
        None, "How an agent run shares GPUs with vLLM.", methods=("grpo",)
    )
    vllm_sleep_level: Annotated[Int, Field(ge=1, le=2)] | None = setting(
        None, "How deep vLLM sleeps: 2 also frees main memory.", methods=("grpo",)
    )
    vllm_lora_name: Text | None = setting(
        None, "Name of the adapter on the vLLM server.", methods=("grpo",)
    )
    efficiency_weight: Annotated[Share | None, BeforeValidator(_bonus)] = setting(
        None,
        "Extra reward a right answer earns for using fewer calls, such as 0.1.",
        methods=("grpo",),
        was=("transform.efficiency_shaping",),
        flag="--efficiency-shaping",
        bare=0.1,
    )
    token_weight_mode: Literal["uniform", "dr_grpo", "episode_token_norm"] | None = setting(
        None, "How the tokens of an agent's answers are weighted.", methods=("grpo",)
    )
    max_concurrent_containers: Count | None = setting(
        None, "Tasks played at a time.", methods=("grpo",)
    )
    sandbox: Literal["docker", "podman", "apple-container"] | None = setting(
        None, "What runs the containers.", methods=("grpo",)
    )
    guard_plugins: Annotated[tuple[Text, ...], Names] = setting(
        (), "More checks for the guard.", methods=("grpo",)
    )
    allow_task_env: Annotated[tuple[Text, ...], Names] = setting(
        (), "Environment variables a task may read.", methods=("grpo",)
    )
    agent_timeout_sec: Positive | None = setting(
        None, "Seconds one try may take.", methods=("grpo",), was=("config.timeout_sec",)
    )
    agent_step_limit: Count | None = setting(None, "Turns one try may take.", methods=("grpo",))
    init_adapter_path: Text | None = setting(
        None,
        "Adapter to go on from.",
        methods=_GOES_ON,
        was=("config.init_adapter",),
    )
    allow_init_adapter_mismatch: bool = setting(
        False, "Go on from it although its shape differs.", methods=_GOES_ON
    )
    acl_scope: Annotated[str, AfterValidator(validate_acl_scope)] = setting(
        "org", "Who may read what is made of these rows: `public`, `org` or `team:NAME`."
    )
    system_prompt: Text | None = setting(
        None,
        "Instructions put before every example that has none.",
        methods=(*TEXT, *HEADS),
        was=("transform.cartridge.system_prompt",),
        flag="--system-prompt",
    )
    merge_back: MergeBack | None = setting(
        None, "Blend the trained model with the original.", methods=TEXT
    )
    teacher_model: Text | None = setting(
        None,
        "Model to learn from; `self` is the model itself.",
        methods=("distill", "mopd", "grpo", "embed", "cartridge"),
        flag="--teacher --distill-teacher",
        was=("training.distill_teacher", "transform.cartridge.teacher_model"),
    )
    teacher_models: Annotated[dict[Text, Text], Field(min_length=1)] | None = setting(
        None, "Several teachers by name; each row names its own.", methods=_TEACHERS
    )
    teacher_server_urls: (
        Annotated[dict[Text, Annotated[Text, AfterValidator(_http_url)]], Field(min_length=1)]
        | None
    ) = setting(None, "Addresses of the teachers' servers.", methods=("mopd",))
    teacher_model_kind: Literal["base", "ema", "live", "init_adapter"] | None = setting(
        None,
        "Which version of itself teaches the model.",
        methods=OWN_TEACHER,
        flag="--teacher-model-kind",
    )
    teacher_weight: Positive | None = setting(
        None,
        "Weight of a frozen teacher beside the reward.",
        methods=("grpo",),
        flag="--teacher-weight",
    )
    skald_enabled: bool = setting(False, "Show the teacher skill cards.", methods=OWN_TEACHER)
    skald_skill_cards_dir: Text | None = setting(
        None, "Folder with those cards.", methods=OWN_TEACHER, was=("config.skill_cards_dir",)
    )
    skald_max_chars: Count = setting(2000, "Longest text of the cards.", methods=OWN_TEACHER)
    skald_tilt_init: Amount = setting(
        0.0, "How far the cards shift the teacher's words at the start.", methods=OWN_TEACHER
    )
    skald_advantage_gate: bool = setting(
        False, "Use the cards only where they help.", methods=("sdpo",)
    )
    ssd_jsd_threshold: Positive | None = setting(
        None, "Learn only where teacher and student differ by this much.", methods=("self_distill",)
    )
    antidoom_enabled: bool = setting(
        False, "Teach the model to leave endless loops.", methods=("sft", *PREFERENCES)
    )
    graceful_abstention: bool = setting(
        False, "Reward `I do not know` above a wrong answer.", methods=("grpo",)
    )
    uni_mopd_init_adapters: tuple[Text, ...] = setting(
        (), "Specialist adapters the student starts from.", methods=_TEACHERS
    )
    uni_mopd_merge_method: Literal["svd", "cat"] = setting(
        "svd", "How they are joined.", methods=_TEACHERS
    )
    uni_mopd_target_rank: Count | None = setting(
        None, "Rank of the joined adapter.", methods=_TEACHERS
    )
    rubric_mode: Literal["veto", "score"] | None = setting(
        None,
        "Whether a judge gives points (`score`) or only takes them (`veto`).",
        methods=("grpo",),
        flag="--rubric-mode",
    )
    reward_combinator: dict[str, Any] | None = setting(
        None, "How several rewards become one.", methods=("grpo",)
    )
    reward_normalization: Annotated[
        Literal["group", "batch", "none", "per_reward"] | None,
        BeforeValidator(lambda v: "per_reward" if str(v).strip().lower() == "gdpo" else v),
    ] = setting(
        None, "How rewards are put on one scale.", methods=("grpo",), flag="--reward-normalization"
    )
    external_agent: ExternalAgentSection | None = setting(
        None, "An agent program of your own that plays tasks.", methods=("grpo",)
    )
    temperature: Amount | None = setting(
        None,
        "Temperature of sampled answers, or of the teacher's scores.",
        methods=_SAMPLED,
        was=("trainer_args.temperature", "transform.cartridge.temperature"),
        flag="--temperature",
    )
    circuit_breaker_layers: str | tuple[Whole, ...] | None = setting(
        None, "Layers to change: `auto`, `START:END`, or a list.", methods=("circuit_breaker",)
    )
    retain_dataset: Text | None = setting(
        None, "Rows whose answers must stay.", methods=("circuit_breaker",)
    )
    surgery: SurgerySection | None = setting(None, "How to edit.", methods=("abliterate",))
    embed: EmbedSection | None = setting(None, "Embeddings.", methods=("embed", "rerank"))
    decision: DecisionSection | None = setting(None, "The head.", methods=("decision",))
    router: RouterSection | None = setting(None, "The head.", methods=("router",))
    cartridge: CartridgeSection | None = setting(None, "The soft prompt.", methods=("cartridge",))
    reward_head: RewardHeadSection | None = setting(None, "The head.", methods=("reward_head",))

    @model_validator(mode="after")
    def _with_own_section(self) -> TransformSection:
        """A method that has a section of its own has it with its defaults when it is left out."""
        name = own_section(self.kind)
        if name in _OWN and getattr(self, name) is None:
            object.__setattr__(self, name, _OWN[name]())
        return self

    @property
    def harnesses(self) -> tuple[str, ...]:
        """The agent programs, also when it is one."""
        named = (self.harness,) if isinstance(self.harness, str) else self.harness or ()
        return tuple(dict.fromkeys(named))

    @field_validator("circuit_breaker_layers")
    @classmethod
    def _layer_range(cls, value: str | tuple[int, ...] | None) -> str | tuple[int, ...] | None:
        if not isinstance(value, str) or value.strip() == "auto":
            return value.strip() if isinstance(value, str) else value or None
        ends = [end.strip() for end in value.split(":")]
        if len(ends) != 2 or not all(map(str.isdigit, ends)) or int(ends[0]) > int(ends[1]):
            raise ValueError(f"takes 'auto', 'START:END' or a list of layers, got {value!r}")
        return f"{int(ends[0])}:{int(ends[1])}"
