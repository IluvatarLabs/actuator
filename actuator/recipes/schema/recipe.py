"""Canonical ApplianceRecipe model, validation errors, and YAML/TOML loaders."""

from __future__ import annotations

import hashlib
import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from actuator.control import ControlConfig
from actuator.errors import ActuatorRefusal
from actuator.eval.runtime import RuntimeProfile
from actuator.eval.spec import normalize_canary_suites
from actuator.recipes.optimizers import get_custom_optimizer
from actuator.recipes.schema.constants import (
    ASYNC_IMPORTANCE_SAMPLING_MODE,
    DEFAULT_SAVE_TOTAL_LIMIT,
    EXPORT_MODES,
    ExportMode,
    default_save_steps,
    normalize_control_dict,
    offload_layers_active,
    resolve_distill_teacher,
)
from actuator.recipes.schema.sections import (
    BudgetSection,
    EvalSection,
    ExportSection,
    LoRASettings,
    NamedRecipes,
    PreFlightSection,
    PreserveSpec,
    ProbeScores,
    RunSection,
    TrainingSettings,
    VocabAdaptSection,
    _Strict,
    training_defaults,
)
from actuator.recipes.schema.transform import TransformSection, _RewardNeeded
from actuator.recipes.schema.validators import (
    steps_for_epochs,
    validate_engine,
    validate_passthroughs,
    validate_training_settings,
)
from actuator.recipes.stages import PipelineRecipe, is_pipeline_document, parse_pipeline_recipe


class ApplianceRecipe(_Strict):
    """Canonical Actuator single-stage recipe document."""

    run: RunSection = Field(default_factory=RunSection)
    model: str = Field(min_length=1)
    gguf_file: str | None = Field(
        default=None,
        min_length=1,
        description="Optional GGUF filename (or first shard path) inside a Hub GGUF repository.",
    )
    tokenizer: str | None = None
    training: TrainingSettings | None = None
    lora: LoRASettings | None = None
    quantization: Literal["nf4", "affine4"] | None = Field(
        default=None,
        description=(
            "4-bit base quantization for QLoRA: ``nf4`` (CUDA) or ``affine4`` (Apple Silicon MLX)."
        ),
    )
    vocab_adapt: VocabAdaptSection | None = None
    transform: TransformSection
    budget: BudgetSection | None = None
    eval_mode: Literal["fast", "strict", "none"] = "fast"
    strict_gate: bool = False
    export_mode: ExportMode = "adapter"
    canary: bool | str | tuple[str, ...] | list[str] = False
    safety_audit: bool = False
    epistemic: bool = False
    integrity_audit: bool = False
    judge: str | None = None
    pre_flight: PreFlightSection | None = None
    control: dict[str, Any] | None = None
    preserve: list[PreserveSpec] = Field(default_factory=list)
    eval: EvalSection | None = None
    export: ExportSection | None = None
    evaluation: RuntimeProfile | None = None
    probe_scores: ProbeScores | None = None
    named_recipes: NamedRecipes | None = None
    trainer_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments passed directly to the TRL trainer config.",
    )
    lora_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments passed directly to PEFT ``LoraConfig``.",
    )
    model_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments passed directly to ``from_pretrained``.",
    )
    engine_args: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Engine-specific switches (fastpath toggles on ``actuator``, loader args on "
            "``unsloth``)."
        ),
    )
    compute: Literal["local"] = "local"
    report: str = Field(default="runs/run", min_length=1)
    source: str = "<recipe>"

    _source_sha256: str | None = PrivateAttr(default=None)
    _original_sources: dict[str, dict[str, str]] = PrivateAttr(default_factory=dict)

    @property
    def probes(self) -> tuple[str, ...]:
        return tuple(entry.probe for entry in self.preserve)

    @property
    def canary_suites(self) -> tuple[str, ...]:
        return normalize_canary_suites(self.canary)

    @field_validator("canary")
    @classmethod
    def _validate_canary(
        cls, value: bool | str | tuple[str, ...] | list[str]
    ) -> bool | str | tuple[str, ...] | list[str]:
        try:
            normalize_canary_suites(value)
        except ActuatorRefusal as exc:
            raise ValueError(str(exc)) from None
        return value

    @field_validator("evaluation", mode="before")
    @classmethod
    def _evaluation_from_document(cls, value: Any) -> Any:
        if value is None or isinstance(value, RuntimeProfile):
            return value
        try:
            return RuntimeProfile(**value)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("control", mode="before")
    @classmethod
    def _validate_control(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, ControlConfig):
            return value.to_dict()
        if not isinstance(value, Mapping):
            raise ValueError(f"control must be a mapping, got {type(value).__name__}")
        normalized = normalize_control_dict(value)
        try:
            ControlConfig.from_dict(normalized)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid control configuration: {exc}") from None
        return normalized

    @model_validator(mode="before")
    @classmethod
    def _sync_yaml_blocks(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        payload = dict(data)
        raw_eval = payload.get("eval")
        if isinstance(raw_eval, Mapping):
            mode = raw_eval.get("mode")
            if isinstance(mode, str):
                if mode.startswith("judge:"):
                    payload.setdefault("judge", mode)
                    payload.setdefault("eval_mode", "fast")
                elif mode in ("fast", "strict", "none"):
                    payload.setdefault("eval_mode", mode)
            for flag in ("strict_gate", "safety_audit", "epistemic", "integrity_audit"):
                if flag in raw_eval and flag not in payload:
                    payload[flag] = bool(raw_eval[flag])
            if "canary" in raw_eval and "canary" not in payload:
                payload["canary"] = raw_eval["canary"]
            if raw_eval.get("judge") and "judge" not in payload:
                payload["judge"] = raw_eval["judge"]
            checks = raw_eval.get("checks")
            if checks and not payload.get("preserve"):
                payload["preserve"] = [
                    {"probe": str(c), "setpoint": "no-regression"} for c in checks
                ]
        raw_exp = payload.get("export")
        if (
            isinstance(raw_exp, Mapping)
            and raw_exp.get("format") in EXPORT_MODES
            and "export_mode" not in payload
        ):
            payload["export_mode"] = raw_exp["format"]
        raw_t = payload.get("transform")
        if isinstance(raw_t, Mapping):
            t_kind = raw_t.get("kind")
            if t_kind == "distill":
                raw_tr = payload.get("training")
                raw_teacher = raw_t.get("teacher_model")
                tr_teacher = raw_tr.get("distill_teacher") if isinstance(raw_tr, Mapping) else None
                mval = payload.get("model")
                mstr = mval.strip() if isinstance(mval, str) and mval.strip() else None
                if (
                    raw_teacher is not None
                    and tr_teacher is not None
                    and resolve_distill_teacher(str(raw_teacher), mstr or "")
                    != resolve_distill_teacher(str(tr_teacher), mstr or "")
                ):
                    raise ValueError(
                        (
                            f"transform.teacher_model ({raw_teacher!r}) conflicts with "
                            f"training.distill_teacher ({tr_teacher!r}); specify one"
                        )
                    )
                chosen = raw_teacher if raw_teacher is not None else tr_teacher
                if isinstance(chosen, str) and chosen.strip():
                    resolved = resolve_distill_teacher(chosen, mstr) if mstr else chosen
                    if resolved != raw_t.get("teacher_model"):
                        payload["transform"] = {**raw_t, "teacher_model": resolved}
            elif t_kind == "cartridge" and "export_mode" not in payload:
                payload["export_mode"] = "bundle"
            elif t_kind in ("decision", "router", "reward_head") and "export_mode" not in payload:
                payload["export_mode"] = "merged"
        raw_tr = payload.get("training")
        if (isinstance(raw_tr, Mapping)) and ("export_mode" not in payload):
            opt_spec = get_custom_optimizer(raw_tr.get("optim"))
            if (opt_spec is not None) and (opt_spec.default_export_mode in EXPORT_MODES):
                payload["export_mode"] = opt_spec.default_export_mode
        return payload

    @model_validator(mode="after")
    def _validate_recipe(self) -> ApplianceRecipe:
        if (
            self.transform.kind
            not in ("abliterate", "decision", "router", "cartridge", "reward_head")
            and self.budget is None
        ):
            raise ValueError("budget is required (declare budget.steps or budget.epochs)")
        self._validate_training_settings()
        self._validate_passthroughs()
        if self.probe_scores is not None:
            unknown = set(self.probe_scores.items or ()) - {p.probe for p in self.preserve}
            if unknown:
                raise ValueError(
                    f"probe_scores.items names {sorted(unknown)}, which no preserve entry declares"
                )
        return self

    def _validate_training_settings(self) -> None:
        validate_training_settings(self)

    def _validate_engine(self, settings: TrainingSettings, declared: set[str]) -> None:
        validate_engine(self, settings, declared)

    def _validate_passthroughs(self) -> None:
        validate_passthroughs(self)

    def control_config(self) -> ControlConfig:
        return ControlConfig.from_dict(self.control) if self.control else ControlConfig.none()

    def effective_grpo_beta(self) -> float:
        base_beta = float(self.trainer_settings.beta or 0.0)
        if self.transform.kind != "grpo":
            return base_beta
        ctrl = self.control_config()
        if not ctrl.enabled:
            return base_beta
        control_beta = 0.0
        if ctrl.adaptive_kl is not None:
            init = float(ctrl.adaptive_kl.init_value or 0.0)
            mx = float(ctrl.adaptive_kl.max_value or 0.0)
            control_beta = init if init > 0.0 else (min(1e-8, mx) if mx > 0.0 else 0.0)
        elif ctrl.preserve is not None and float(ctrl.preserve.kl_coef or 0.0) > 0.0:
            control_beta = float(ctrl.preserve.kl_coef)
        if base_beta > 0.0:
            return (
                control_beta if (ctrl.adaptive_kl is not None and control_beta > 0.0) else base_beta
            )
        return control_beta

    @property
    def trainer_settings(self) -> TrainingSettings:
        on_policy = bool(self.training and self.training.distill_on_policy)
        defaults = training_defaults(
            self.transform.kind, lora=self.lora is not None, on_policy=on_policy
        )
        values: dict[str, Any] = {
            k.removeprefix("training."): val
            for k, (val, _) in defaults.items()
            if k.startswith("training.")
        }
        values["save_steps"] = default_save_steps(
            self.budget.steps if self.budget is not None else None
        )
        values["save_total_limit"] = DEFAULT_SAVE_TOTAL_LIMIT
        declared = getattr(self.training, "model_fields_set", set())
        if self.training is not None:
            for name in declared:
                val = getattr(self.training, name)
                if val is not None or name == "save_steps":
                    values[name] = val
        if values.get("save_steps") == 0:
            values["save_steps"] = values["save_total_limit"] = None
        if (
            offload_layers_active(values.get("offload_layers"))
            or values.get("cpu_offload_activations") is True
        ) and values.get("gradient_checkpointing") is None:
            values["gradient_checkpointing"] = True
        if values.get("ple_cpu_offload") is True and values.get("engram_offload") is None:
            values["engram_offload"] = "ram"
        if (
            values.get("padding_free")
            and not values.get("packing")
            and (values.get("engine") or "trl") != "actuator"
            and "max_length" not in declared
        ):
            values["max_length"] = None
        return TrainingSettings(**values)

    @property
    def source_sha256(self) -> str | None:
        return self._source_sha256

    @property
    def original_sources(self) -> Mapping[str, Mapping[str, str]]:
        return {role: dict(record) for role, record in self._original_sources.items()}

    def bind_original_sources(self, sources: Mapping[str, Mapping[str, str]]) -> ApplianceRecipe:
        expected = {
            "model": self.model,
            "tokenizer": self.tokenizer or self.model,
            **(
                {"chat_template": self.trainer_settings.chat_template}
                if self.trainer_settings.chat_template is not None
                else {}
            ),
            **(
                {"teacher": self.transform.teacher_model}
                if self.transform.teacher_model is not None
                else {}
            ),
            **(
                {
                    f"teacher:{tid}": spec
                    for tid, spec in sorted(self.transform.teacher_models.items())
                }
                if self.transform.teacher_models
                else {}
            ),
        }
        if set(sources) != set(expected):
            raise ValueError(
                f"original-source handoff has roles {sorted(sources)}, expected {sorted(expected)}"
            )
        normalized: dict[str, dict[str, str]] = {}
        for role, declared in expected.items():
            rec = dict(sources[role])
            missing = {"declared", "effective", "identity", "kind"} - set(rec)
            if missing or rec.get("declared") != declared:
                raise ValueError(
                    (
                        f"original-source handoff for {role} is invalid: "
                        f"{f'missing {sorted(missing)}' if missing else 'declared locator differs'}"
                    )
                )
            if not all(isinstance(v, str) and v for v in rec.values()):
                raise ValueError(f"original-source handoff for {role} has empty/non-text value")
            normalized[role] = rec
        updates: dict[str, Any] = {"model": normalized["model"]["effective"]}
        if self.tokenizer is not None:
            updates["tokenizer"] = normalized["tokenizer"]["effective"]
        if self.trainer_settings.chat_template is not None and self.training is not None:
            updates["training"] = self.training.model_copy(
                update={"chat_template": normalized["chat_template"]["effective"]}
            )
        t_updates: dict[str, Any] = {}
        if self.transform.teacher_model is not None and "teacher" in normalized:
            t_updates["teacher_model"] = normalized["teacher"]["effective"]
        if self.transform.teacher_models:
            t_updates["teacher_models"] = {
                tid: normalized[f"teacher:{tid}"]["effective"]
                for tid in sorted(self.transform.teacher_models)
                if f"teacher:{tid}" in normalized
            }
        if t_updates:
            updates["transform"] = self.transform.model_copy(update=t_updates)
        bound = self.model_copy(update=updates)
        bound._source_sha256 = self._source_sha256
        bound._original_sources = normalized
        return bound


class FieldProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str
    message: str


class RecipeValidationError(ActuatorRefusal, ValueError):
    """Structured recipe validation error naming every invalid field path."""

    def __init__(
        self,
        source: str,
        problems: tuple[FieldProblem, ...],
        *,
        code: str | None = None,
        facts: Mapping[str, Any] | None = None,
        remedies: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.source = source
        self.problems = problems
        lines = [
            f"{source}: {len(problems)} problem(s)",
            *(f"  {p.path}: {p.message}" for p in problems),
        ]
        super().__init__("\n".join(lines), code=code, facts=facts, remedies=remedies)


def hub_source(spec: str) -> tuple[str, str | None]:
    """Split ``owner/repo@revision`` into ``(source, revision)``; local paths stay verbatim."""
    from actuator.recipes.pipeline import looks_like_local_dataset_path

    if Path(spec).expanduser().exists() or looks_like_local_dataset_path(spec):
        return spec, None
    name, at, revision = spec.rpartition("@")
    if at and (not name or not revision or "@" in name):
        raise ActuatorRefusal(
            (
                f"{spec!r} is neither a local folder nor name@revision. Use "
                "owner/name@<revision>, owner/name, or a local directory path."
            )
        )
    return (name, revision) if at else (spec, None)


def _path_of(loc: tuple[Any, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "<document>"


def _problems(exc: ValidationError) -> tuple[FieldProblem, ...]:
    raw = list(exc.errors())
    paths = [_path_of(tuple(e.get("loc", ()))) for e in raw]
    out: list[FieldProblem] = []
    for err, path in zip(raw, paths):
        kind = err.get("type", "")
        msg = err.get("msg", "invalid value")
        if kind == "too_short" and any(other != path and other.startswith(path) for other in paths):
            continue
        if kind == "extra_forbidden":
            msg = (
                "unknown key (check spelling or pass library options via "
                "trainer_args/lora_args/model_args)"
            )
        elif kind == "missing":
            msg = "missing required key"
        elif kind.startswith("literal_error"):
            msg = f"{msg} (closed vocabulary)"
        out.append(FieldProblem(path=path, message=msg))
    return tuple(out)


def _with_epochs_compiled(
    recipe: ApplianceRecipe, source: str, processes: int | None = None
) -> ApplianceRecipe:
    if (
        recipe.budget is None
        or recipe.budget.steps is not None
        or recipe.budget.epochs is None
        or not recipe.transform.dataset
    ):
        return recipe
    path = Path(str(recipe.transform.dataset)).expanduser()
    if not path.is_file():
        return recipe
    from actuator.data.rows import DataRefusal, validate

    try:
        rows = validate(path)
    except DataRefusal as exc:
        raise RecipeValidationError(
            source, (FieldProblem(path="budget.epochs", message=f"could not read dataset: {exc}"),)
        ) from None
    s = recipe.trainer_settings
    count = processes if processes is not None else int(os.environ.get("WORLD_SIZE", "1"))
    try:
        steps, _ = steps_for_epochs(
            len(rows.rows),
            int(recipe.budget.epochs),
            kind=recipe.transform.kind,
            batch=int(s.per_device_train_batch_size or 1),
            accumulation=int(s.gradient_accumulation_steps or 1),
            processes=count,
            shape=rows.shape,
            trainer_args=recipe.trainer_args,
        )
    except ActuatorRefusal as exc:
        raise RecipeValidationError(
            source, (FieldProblem(path="budget.epochs", message=str(exc)),)
        ) from None
    return recipe.model_copy(update={"budget": recipe.budget.model_copy(update={"steps": steps})})


def parse_recipe(
    document: Mapping[str, Any], *, source: str = "<recipe>", processes: int | None = None
) -> ApplianceRecipe:
    """Validate an already-deserialized recipe mapping."""
    payload = dict(document)
    if "source" in payload:
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="source",
                    message=(
                        "source is recorded automatically by the loader and cannot be set in YAML"
                    ),
                ),
            ),
        )
    payload["source"] = source
    try:
        recipe = ApplianceRecipe(**payload)
    except ValidationError as exc:
        problems = _problems(exc)
        if len(problems) == 1 and any(
            isinstance(e.get("ctx", {}).get("error"), _RewardNeeded) for e in exc.errors()
        ):
            raise RecipeValidationError(
                source,
                problems,
                code="reward_needed",
                facts={"key": "transform.reward"},
                remedies=({"choose": "reward"},),
            ) from None
        raise RecipeValidationError(source, problems) from None
    if (
        recipe.transform.kind == "grpo"
        and recipe.trainer_settings.vllm_mode == "async"
        and "vllm_importance_sampling_mode" not in recipe.trainer_args
    ):
        recipe = recipe.model_copy(
            update={
                "trainer_args": {
                    **recipe.trainer_args,
                    "vllm_importance_sampling_mode": ASYNC_IMPORTANCE_SAMPLING_MODE,
                }
            }
        )
    if recipe.budget is not None and recipe.budget.steps is None:
        recipe = _with_epochs_compiled(recipe, source, processes)
    if "run" in payload and "id" in dict(payload["run"] or {}):
        return recipe
    run_id = PurePosixPath(str(recipe.report).rstrip("/")).name or "run"
    return recipe.model_copy(update={"run": recipe.run.model_copy(update={"id": run_id})})


def _read_recipe_document(path: Path) -> tuple[Mapping[str, Any], bytes, str]:
    source = str(path)
    try:
        data = path.read_bytes()
        text = data.decode()
    except OSError as exc:
        raise RecipeValidationError(
            source, (FieldProblem(path="<file>", message=f"cannot be read: {exc.strerror}"),)
        ) from None
    except UnicodeDecodeError as exc:
        raise RecipeValidationError(
            source, (FieldProblem(path="<file>", message=f"is not UTF-8 text: {exc}"),)
        ) from None
    is_toml = path.suffix.lower() == ".toml"
    grammar = "TOML" if is_toml else "YAML"
    try:
        document = tomllib.loads(text) if is_toml else yaml.safe_load(text)
    except (tomllib.TOMLDecodeError, yaml.YAMLError) as exc:
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path=f"<{grammar.lower()}>",
                    message=f"invalid {grammar}: {str(exc).replace(chr(10), ' ')}",
                ),
            ),
        ) from None
    if not isinstance(document, Mapping):
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="<document>",
                    message=f"expected a {grammar} mapping, got {type(document).__name__}",
                ),
            ),
        )
    return document, data, source


def _parse_doc_or_pipeline(
    document: Mapping[str, Any], source: str, processes: int | None, raw_bytes: bytes | None = None
) -> ApplianceRecipe | PipelineRecipe:
    if is_pipeline_document(document):
        try:
            return parse_pipeline_recipe(document, source=source)
        except ValidationError as exc:
            raise RecipeValidationError(source, _problems(exc)) from None
    recipe = parse_recipe(document, source=source, processes=processes)
    if raw_bytes is not None:
        recipe._source_sha256 = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
    return recipe


def load_recipe(path: str | Path, *, processes: int | None = None) -> ApplianceRecipe:
    """Read and validate a YAML or TOML single-stage recipe file."""
    document, data, source = _read_recipe_document(Path(path))
    recipe = parse_recipe(document, source=source, processes=processes)
    recipe._source_sha256 = "sha256:" + hashlib.sha256(data).hexdigest()
    return recipe


def load_recipe_or_pipeline(
    path_or_doc: str | Path | Mapping[str, Any] | ApplianceRecipe | PipelineRecipe,
    *,
    source: str | None = None,
    processes: int | None = None,
) -> ApplianceRecipe | PipelineRecipe:
    """Load and validate either a single-stage ``ApplianceRecipe`` or a multi-step ``PipelineRecipe``."""
    if isinstance(path_or_doc, (ApplianceRecipe, PipelineRecipe)):
        return path_or_doc
    if isinstance(path_or_doc, Mapping):
        default_src = "<pipeline>" if is_pipeline_document(path_or_doc) else "<recipe>"
        return _parse_doc_or_pipeline(path_or_doc, source or default_src, processes)
    document, data, file_source = _read_recipe_document(Path(path_or_doc))
    return _parse_doc_or_pipeline(document, source or file_source, processes, raw_bytes=data)


def recipe_config_dict(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Deterministic plain-dict representation of ``recipe`` for provenance hashing."""
    return recipe.model_dump(mode="json", exclude_none=True)
