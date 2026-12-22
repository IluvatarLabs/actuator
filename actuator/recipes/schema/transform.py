"""TransformSection schema model and decomposed cross-field validators."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import BeforeValidator, Field, field_validator, model_validator

from actuator.recipes.schema.constants import (
    HARBOR,
    INIT_ADAPTER_ALLOWED_KINDS,
    _check_rules,
    _is_managed_env,
    _normalize_reward_normalization,
)
from actuator.recipes.schema.sections import (
    CartridgeSection,
    DecisionSection,
    EmbedSection,
    ExternalAgentSection,
    MergeBack,
    RewardHeadSection,
    RouterSection,
    SurgerySection,
    _reject_bool,
    _Strict,
)
from actuator.recipes.stages import validate_acl_scope

_ENV_OR_HARNESS_FIELDS = ("task_ids", "harness_patch_dir")
_HARNESS_RUNTIME_FIELDS = (
    "harnesses",
    "execution_mode",
    "vllm_sleep_level",
    "vllm_lora_name",
    "efficiency_weight",
    "token_weight_mode",
    "max_concurrent_containers",
    "sandbox",
    "guard_plugins",
    "allow_task_env",
    "agent_timeout_sec",
    "agent_step_limit",
)
_SECTION_KIND_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("surgery", ("abliterate",), "abliterate"),
    ("embed", ("embed", "rerank"), "embed or rerank"),
    ("decision", ("decision",), "decision"),
    ("router", ("router",), "router"),
    ("cartridge", ("cartridge",), "cartridge"),
    ("reward_head", ("reward_head",), "reward_head"),
)


class _RewardNeeded(ValueError):
    """Marker raised when GRPO lacks a reward and has no managed environment."""


def _clean_non_empty_map(
    value: dict[str, str] | None, field: str, item_desc: str, *, require_url: bool = False
) -> dict[str, str] | None:
    if value is None:
        return None
    if not value:
        raise ValueError(f"{field} must map at least one teacher id to a {item_desc}")
    cleaned: dict[str, str] = {}
    for tid, raw in value.items():
        key = str(tid).strip()
        val = str(raw).strip()
        if not key or not val:
            raise ValueError(
                (
                    f"{field} keys and {'URLs' if require_url else 'model values'} must be "
                    "non-empty strings"
                )
            )
        if require_url:
            parsed = urlparse(val)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(
                    f"{field}[{key!r}] must be an http:// or https:// URL, got {raw!r}"
                )
            val = val.rstrip("/")
        cleaned[key] = val
    return cleaned


def _validate_sections_and_harness(t: TransformSection) -> None:
    for attr, allowed, label in _SECTION_KIND_RULES:
        if t.kind not in allowed and getattr(t, attr) is not None:
            raise ValueError(f"transform.{attr} applies only to {label}, not {t.kind!r}")
    if t.kind == "rerank" and t.embed is not None and t.embed.matryoshka_dims:
        raise ValueError(
            "transform.embed.matryoshka_dims applies only to transform.kind: embed, not 'rerank'"
        )
    if t.kind != "circuit_breaker":
        for cb_key in ("circuit_breaker_layers", "retain_dataset"):
            if cb_key in t.model_fields_set and getattr(t, cb_key) is not None:
                raise ValueError(
                    f"transform.{cb_key} applies only to circuit_breaker, not {t.kind!r}"
                )
    has_harness = t.harness is not None or bool(t.harnesses)
    for key in _ENV_OR_HARNESS_FIELDS:
        if (
            key in t.model_fields_set
            and getattr(t, key) is not None
            and not (t.kind in ("grpo", "sdpo") and (t.environment is not None or has_harness))
        ):
            raise ValueError(
                (
                    f"transform.{key} applies only to transform.kind: grpo/sdpo with "
                    f"transform.environment or transform.harness set, not {t.kind!r}"
                )
            )
    for key in _HARNESS_RUNTIME_FIELDS:
        if key in t.model_fields_set:
            val = getattr(t, key)
            if (
                val is not None
                and not (key in ("guard_plugins", "harnesses", "allow_task_env") and val == ())
                and not (t.kind == "grpo" and has_harness)
            ):
                raise ValueError(
                    (
                        f"transform.{key} applies only to transform.kind: grpo with "
                        f"transform.harness set, not {t.kind!r}"
                    )
                )
    _check_rules(
        (
            (
                t.init_adapter_path is not None and t.kind not in INIT_ADAPTER_ALLOWED_KINDS,
                (
                    "transform.init_adapter_path applies only to "
                    f"{', '.join(sorted(INIT_ADAPTER_ALLOWED_KINDS))}, not {t.kind!r}"
                ),
            ),
            (
                t.allow_init_adapter_mismatch and t.init_adapter_path is None,
                (
                    "transform.allow_init_adapter_mismatch requires "
                    "transform.init_adapter_path to be set"
                ),
            ),
            (
                t.teacher_model_kind == "init_adapter" and t.init_adapter_path is None,
                (
                    "transform.teacher_model_kind: 'init_adapter' requires "
                    "transform.init_adapter_path to be set"
                ),
            ),
        )
    )


def _validate_cartridge_section(t: TransformSection) -> None:
    if t.kind != "cartridge":
        _check_rules(
            (
                (
                    "cartridge_tokens" in t.model_fields_set,
                    f"transform.cartridge_tokens applies only to cartridge, not {t.kind!r}",
                ),
                (
                    t.cartridge_context_path is not None,
                    f"transform.cartridge_context_path applies only to cartridge, not {t.kind!r}",
                ),
            )
        )
        return
    cart = t.cartridge
    cart_mode = cart.mode if cart is not None else "context"
    if cart is not None and "cartridge_tokens" in t.model_fields_set:
        if "num_prefix_tokens" in cart.model_fields_set and int(t.cartridge_tokens) != int(
            cart.num_prefix_tokens or 0
        ):
            raise ValueError(
                (
                    f"transform.cartridge_tokens ({t.cartridge_tokens}) conflicts with "
                    f"transform.cartridge.num_prefix_tokens ({cart.num_prefix_tokens}); "
                    "specify one"
                )
            )
        if "num_prefix_tokens" not in cart.model_fields_set:
            object.__setattr__(cart, "num_prefix_tokens", int(t.cartridge_tokens))
    if cart is not None and t.cartridge_context_path is not None:
        if cart.context_file is not None and str(t.cartridge_context_path) != str(
            cart.context_file
        ):
            raise ValueError(
                (
                    f"transform.cartridge_context_path ({t.cartridge_context_path!r}) "
                    f"conflicts with transform.cartridge.context_file ({cart.context_file!r}"
                    "); specify one"
                )
            )
        if "context_file" not in cart.model_fields_set and cart.context_file is None:
            object.__setattr__(cart, "context_file", str(t.cartridge_context_path))
    if cart_mode == "rl_expert":
        if t.dataset is None and not (
            cart is not None and cart.teacher_completions_path is not None
        ):
            raise ValueError(
                (
                    "transform.kind: cartridge (mode: rl_expert) requires transform.dataset "
                    "or transform.cartridge.teacher_completions_path"
                )
            )
    elif (
        t.dataset is None
        and t.cartridge_context_path is None
        and not (
            cart is not None and (cart.context_file is not None or cart.context_text is not None)
        )
    ):
        raise ValueError(
            (
                "transform.kind: cartridge requires transform.cartridge_context_path, "
                "transform.cartridge.context_file/context_text, or transform.dataset"
            )
        )


def _validate_external_agent(t: TransformSection) -> None:
    if t.kind != "grpo":
        raise ValueError(f"transform.external_agent applies only to grpo, not {t.kind!r}")
    for key in ("dataset", "reward", "environment", "tools"):
        if getattr(t, key) is not None:
            raise ValueError(
                (
                    f"transform.{key} cannot combine with transform.external_agent: its tasks "
                    "are the data and each task's own check is the reward"
                )
            )
    if t.harness is not None or bool(t.harnesses):
        ck = "harness" if t.harness is not None else "harnesses"
        raise ValueError(
            f"transform.{ck} cannot combine with transform.external_agent: external-harness GRPO runs inside a Harbor container task set "
            "(transform.environment: harbor:...), while transform.external_agent runs an outside agent program over task.md tasks"
        )
    for key in ("efficiency_shaping", "guard"):
        if getattr(t, key):
            raise ValueError(
                (
                    f"transform.{key} applies only to external-harness GRPO "
                    "(transform.harness), not transform.external_agent"
                )
            )


def _validate_method_fields(t: TransformSection, managed_env: bool) -> None:
    cart_has_src = t.kind == "cartridge" and (
        t.cartridge_context_path is not None
        or (
            t.cartridge is not None
            and (
                t.cartridge.context_file is not None
                or t.cartridge.context_text is not None
                or (
                    t.cartridge.mode == "rl_expert"
                    and t.cartridge.teacher_completions_path is not None
                )
            )
        )
    )
    if t.dataset is None and not managed_env and t.kind != "circuit_breaker" and not cart_has_src:
        raise ValueError(
            (
                "transform.dataset is required unless transform.environment names a managed "
                "environment (env:, vf:, harbor:, or openenv:)"
            )
        )
    if t.kind == "grpo" and t.reward is None and not managed_env:
        raise _RewardNeeded(
            (
                f"transform.reward is required on transform.kind: {t.kind} unless using a "
                "managed environment (env:, vf:, harbor:, or openenv:)"
            )
        )
    _check_rules(
        (
            (
                bool(
                    t.environment
                    and t.environment.startswith(HARBOR)
                    and "reward" in t.model_fields_set
                ),
                (
                    f"transform.reward beside {t.environment}: Harbor tasks are rewarded by "
                    "their own test suites; drop transform.reward"
                ),
            ),
            (
                t.kind not in ("grpo", "distill", "sdpo") and "reward" in t.model_fields_set,
                (
                    "transform.reward applies only to grpo, sdpo, or on-policy distill, not "
                    f"{t.kind!r}"
                ),
            ),
            (
                t.kind != "grpo" and "tools" in t.model_fields_set and t.tools is not None,
                f"transform.tools applies only to grpo, not {t.kind!r}",
            ),
            (
                t.kind not in ("grpo", "sdpo")
                and "environment" in t.model_fields_set
                and t.environment is not None,
                f"transform.environment applies only to grpo or sdpo, not {t.kind!r}",
            ),
            *(
                (
                    t.kind != "grpo" and k in t.model_fields_set and getattr(t, k) is not None,
                    f"transform.{k} applies only to grpo, not {t.kind!r}",
                )
                for k in ("rubric_mode", "reward_combinator", "reward_normalization")
            ),
            *(
                (
                    t.kind not in allowed and getattr(t, attr) is not None,
                    f"transform.{attr} applies only to {label}, not {t.kind!r}",
                )
                for attr, allowed, label in (
                    ("teacher_model_kind", ("self_distill", "sdpo"), "self_distill or sdpo"),
                    ("ssd_jsd_threshold", ("self_distill",), "self_distill (sdft)"),
                    ("teacher_models", ("distill", "mopd"), "on-policy distill or mopd"),
                    ("teacher_server_urls", ("mopd",), "mopd"),
                    ("harness", ("grpo",), "grpo"),
                )
            ),
            *(
                (
                    bool(getattr(t, flag)) and t.kind not in allowed,
                    f"transform.{flag} applies only to {label}, not {t.kind!r}",
                )
                for flag, allowed, label in (
                    ("graceful_abstention", ("grpo",), "grpo"),
                    (
                        "antidoom_enabled",
                        ("sft", "dpo", "simpo", "orpo", "kto"),
                        "sft, dpo, simpo, orpo, or kto",
                    ),
                    ("efficiency_shaping", ("grpo",), "grpo"),
                    ("guard", ("grpo",), "grpo"),
                )
            ),
            (
                t.teacher_weight is not None
                and not (t.kind == "grpo" and t.teacher_model is not None),
                (
                    "transform.teacher_weight weighs GRPO's teacher guidance and needs "
                    "transform.teacher_model on transform.kind: grpo"
                )
                + ("" if t.kind == "grpo" else f", not {t.kind!r}"),
            ),
            (
                t.kind == "grpo" and t.teacher_model is not None and t.teacher_weight is None,
                (
                    "transform.teacher_model on grpo guides the answers by a frozen teacher, "
                    "weighted by transform.teacher_weight; set it above 0 (for example 0.1)"
                ),
            ),
            (
                t.kind == "reward" and t.merge_back is not None,
                "transform.merge_back cannot be used on a reward model",
            ),
        )
    )
    if t.kind == "distill":
        missing = [
            f
            for f, bad in (
                ("teacher_model", t.teacher_model is None and not t.teacher_models),
                ("temperature", t.temperature is None),
            )
            if bad
        ]
        if missing:
            raise ValueError(
                (
                    f"{', '.join(f'transform.{f}' for f in missing)} required for "
                    "transform.kind: distill"
                )
            )
    elif t.kind == "mopd":
        if t.teacher_model is None and not t.teacher_models and not t.teacher_server_urls:
            raise ValueError(
                (
                    "transform.teacher_model, transform.teacher_models, or "
                    "transform.teacher_server_urls is required for transform.kind: mopd"
                )
            )
    elif t.kind == "sdpo":
        if "teacher_model" in t.model_fields_set and t.teacher_model is not None:
            raise ValueError(
                (
                    "transform.teacher_model applies only to distill, mopd, or grpo (with "
                    "teacher_weight), not 'sdpo'"
                )
            )
    elif t.kind in ("grpo", "embed"):
        if "temperature" in t.model_fields_set and t.temperature is not None:
            raise ValueError(
                (
                    "transform.temperature applies only to distill, self_distill, sdpo, or "
                    f"mopd, not {t.kind!r}"
                )
            )
    else:
        if t.kind != "self_distill":
            distill_declared = t.model_fields_set & {"teacher_model", "temperature"}
            if distill_declared:
                raise ValueError(
                    (
                        f"transform.{min(distill_declared)} applies only to distillation transforms, "
                        f"not {t.kind!r}"
                    )
                )


class TransformSection(_Strict):
    """Transform objective, dataset/environment, reward, and method-specific sub-blocks."""

    kind: Literal[
        "sft",
        "dpo",
        "distill",
        "self_distill",
        "sdpo",
        "mopd",
        "kto",
        "orpo",
        "simpo",
        "grpo",
        "embed",
        "rerank",
        "decision",
        "router",
        "reward",
        "reward_head",
        "cartridge",
        "abliterate",
        "circuit_breaker",
    ]
    dataset: str | None = Field(default=None, min_length=1)
    reward: str | None = Field(default=None, min_length=1)
    tools: str | None = Field(default=None, min_length=1)
    environment: str | None = Field(default=None, min_length=1)
    harness: str | None = Field(default=None, min_length=1)
    harnesses: tuple[str, ...] = ()
    efficiency_shaping: bool = False
    guard: bool = False
    task_ids: tuple[str, ...] | None = None
    harness_patch_dir: str | None = Field(default=None, min_length=1)
    execution_mode: Literal["sleep_wake_1gpu", "shared_vllm_async"] | None = None
    vllm_sleep_level: int | None = Field(default=None, ge=1, le=2)
    vllm_lora_name: str | None = Field(default=None, min_length=1)
    efficiency_weight: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    token_weight_mode: Literal["uniform", "dr_grpo", "episode_token_norm"] | None = None
    max_concurrent_containers: int | None = Field(default=None, ge=1)
    sandbox: Literal["docker", "podman", "apple-container"] | None = None
    guard_plugins: tuple[str, ...] = ()
    allow_task_env: tuple[str, ...] = ()
    agent_timeout_sec: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    agent_step_limit: int | None = Field(default=None, ge=1)
    init_adapter_path: str | None = Field(default=None, min_length=1)
    allow_init_adapter_mismatch: bool = False
    cartridge_tokens: int = Field(default=256, gt=0)
    cartridge_context_path: str | None = Field(default=None, min_length=1)
    reward_loss: Literal["bradley_terry", "bce", "mixed"] = "bradley_terry"
    acl_scope: str = "org"
    system_prompt: str | None = Field(
        default=None,
        min_length=1,
        description="Optional system prompt prepended to rows lacking one.",
    )
    merge_back: MergeBack | None = None
    teacher_model: str | None = Field(default=None, min_length=1)
    teacher_models: dict[str, str] | None = None
    teacher_server_urls: dict[str, str] | None = None
    teacher_model_kind: Literal["base", "ema", "live", "init_adapter"] | None = None
    skald_enabled: bool = False
    skald_skill_cards_dir: str | None = Field(default=None, min_length=1)
    skald_max_chars: int = Field(default=2000, gt=0)
    skald_tilt_init: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    skald_advantage_gate: bool = False
    ssd_jsd_threshold: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    antidoom_enabled: bool = False
    graceful_abstention: bool = False
    uni_mopd_init_adapters: tuple[str, ...] = ()
    uni_mopd_merge_method: Literal["svd", "cat"] = "svd"
    uni_mopd_target_rank: int | None = Field(default=None, gt=0)
    teacher_weight: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    rubric_mode: Literal["veto", "score"] | None = None
    reward_combinator: dict[str, Any] | None = None
    reward_normalization: Annotated[
        Literal["group", "batch", "none", "per_reward"] | None,
        BeforeValidator(_normalize_reward_normalization),
    ] = None
    external_agent: ExternalAgentSection | None = None
    temperature: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    tool: str | None = Field(default=None, min_length=1)
    circuit_breaker_layers: str | list[int] | None = None
    retain_dataset: str | None = Field(default=None, min_length=1)
    surgery: SurgerySection | None = None
    embed: EmbedSection | None = None
    decision: DecisionSection | None = None
    router: RouterSection | None = None
    cartridge: CartridgeSection | None = None
    reward_head: RewardHeadSection | None = None
    backend: Literal["trl"] = "trl"

    @field_validator("teacher_model")
    @classmethod
    def _teacher_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("transform.teacher_model must be a non-empty model id or local path")
        return value

    @field_validator("teacher_models")
    @classmethod
    def _valid_teacher_models(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        return _clean_non_empty_map(value, "transform.teacher_models", "model id or path")

    @field_validator("teacher_server_urls")
    @classmethod
    def _valid_teacher_server_urls(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        return _clean_non_empty_map(value, "transform.teacher_server_urls", "URL", require_url=True)

    @field_validator(
        "skald_skill_cards_dir",
        "harness",
        "harness_patch_dir",
        "vllm_lora_name",
        "init_adapter_path",
        "cartridge_context_path",
    )
    @classmethod
    def _strip_non_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("transform path/string field must be non-empty when provided")
        return cleaned

    @field_validator(
        "uni_mopd_init_adapters", "task_ids", "guard_plugins", "harnesses", "allow_task_env"
    )
    @classmethod
    def _tuple_not_blank(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        cleaned = [str(item).strip() for item in value]
        if any(not text for text in cleaned):
            raise ValueError("transform list field cannot contain blank entries")
        return tuple(cleaned)

    @field_validator(
        "skald_max_chars",
        "skald_tilt_init",
        "ssd_jsd_threshold",
        "uni_mopd_target_rank",
        "cartridge_tokens",
        mode="before",
    )
    @classmethod
    def _reject_bool_numbers(cls, value: Any) -> Any:
        return _reject_bool(value, "numeric transform setting must be a number, not a boolean")

    @field_validator("circuit_breaker_layers")
    @classmethod
    def _valid_cb_layers(cls, value: str | list[int] | None) -> str | list[int] | None:
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            if text == "auto":
                return "auto"
            if ":" in text:
                parts = text.split(":")
                if len(parts) == 2 and all(p.strip().isdigit() for p in parts):
                    start = int(parts[0].strip())
                    end = int(parts[1].strip())
                    if start >= 0 and end >= start:
                        return f"{start}:{end}"
            raise ValueError(
                (
                    "transform.circuit_breaker_layers must be 'auto', 'START:END', or a list "
                    f"of non-negative ints, got {value!r}"
                )
            )
        if not value or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in value):
            raise ValueError(
                "transform.circuit_breaker_layers list must contain non-empty non-negative ints"
            )
        return list(value)

    @field_validator("acl_scope")
    @classmethod
    def _valid_acl_scope(cls, value: str) -> str:
        return validate_acl_scope(value)

    @model_validator(mode="after")
    def _validate_transform(self) -> TransformSection:
        managed_env = _is_managed_env(self.environment)
        _validate_sections_and_harness(self)
        _validate_cartridge_section(self)
        if self.kind != "reward" and "reward_loss" in self.model_fields_set:
            raise ValueError(f"transform.reward_loss applies only to reward, not {self.kind!r}")
        if self.kind == "abliterate":
            return self
        if self.external_agent is not None:
            _validate_external_agent(self)
            managed_env = True
        _validate_method_fields(self, managed_env)
        return self
