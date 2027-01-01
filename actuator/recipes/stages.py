"""The ``steps:`` pipeline schema, access scopes, step references, and ``stages:`` reader."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from actuator.errors import ActuatorRefusal
from actuator.recipes.registry import STEP_BLOCKS, ArtifactKind

BlockKind = Literal[tuple(STEP_BLOCKS)]
EXECUTABLE_BLOCK_KINDS = frozenset(k for k, b in STEP_BLOCKS.items() if b.runnable)
TRAINING_RECIPE_KINDS = frozenset(k for k, b in STEP_BLOCKS.items() if b.trains)
EVAL_ONLY_BLOCK_KINDS = frozenset(k for k, b in STEP_BLOCKS.items() if b.eval_only)
AGENT_TASK_STEP_KINDS = frozenset(k for k, b in STEP_BLOCKS.items() if b.agent_tasks)
CANONICAL_STAGE_INDEX: dict[str, int] = {k: b.stage for k, b in STEP_BLOCKS.items()}
AGENT_TASKS_PLATFORM_CODE = "agent_tasks_need_linux"
METHOD_OF_STEP = {
    "sdft": "self_distill",
    "qat": "sft",
    "harness_adapter": "grpo",
    "coopt": "grpo",
    "trace_sft": "sft",
}
ADAPTER_BY_DEFAULT = ("harness_adapter", "coopt")
REFLECT_KINDS = ("harness_refine", "coopt", "trace_repair", "skillopt_sleep")
_ACL_SCOPE_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,31}:[a-zA-Z0-9._/-]{1,128}")
_STEP_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
_PUBLIC_ACLS = frozenset({"public", "public:public"})
_ORG_ACLS = frozenset({"org", "org:public"})
_BROAD_ACLS = _PUBLIC_ACLS | _ORG_ACLS
_STAGE_KINDS = {"surgery": "abliterate", "prune": "prune_moe", "recover": "recover_eora"}
_STAGE_EVALS = {"long-context": "long_context", "agent-env": "agent_eval"}
_HANDS_OVER = TRAINING_RECIPE_KINDS - {
    "abliterate",
    "cartridge",
    "decision",
    "reward",
    "reward_head",
    "router",
}


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def method_of(kind: str) -> str | None:
    return METHOD_OF_STEP.get(kind) or (kind if kind in TRAINING_RECIPE_KINDS else None)


def is_local_mlx_harness_step(step: StepSpec) -> bool:
    if step.kind != "harness_adapter" or _norm(step.asked("engine")) != "mlx":
        return False
    tasks = (_norm(step.asked(k)) for k in ("dataset", "environment", "source"))
    flags = ("sandbox", "execution_mode", "use_vllm", "vllm_mode", "vllm_sleep_level")
    return not (
        _norm(step.asked("device")) == "cuda"
        or _norm(step.asked("quantization")) == "nf4"
        or any(t.startswith(("harbor:", "vf:")) for t in tasks)
        or any(step.asked(k) for k in flags)
    )


def agent_task_steps(pipe: PipelineRecipe) -> list[StepSpec]:
    return [
        s
        for s in pipe.enabled_steps()
        if (
            not is_local_mlx_harness_step(s)
            if s.kind == "harness_adapter"
            else (
                s.kind in AGENT_TASK_STEP_KINDS
                or (s.kind == "task_synth" and _norm(s.config.get("verify_mode")) == "docker")
                or s.config.get("tune_weights_on_dev") is True
                or (method_of(s.kind) == "grpo" and bool(s.asked("harness") or pipe.harness))
            )
        )
    ]


def runs_agent_tasks(recipe: Any) -> bool:
    return (
        bool(agent_task_steps(recipe))
        if isinstance(recipe, PipelineRecipe)
        else bool(recipe.transform.harnesses)
    )


def agent_tasks_refusal(recipe: Any, *, ends: str = "Nothing was run.") -> ActuatorRefusal | None:
    from actuator.harness.contracts import container_runs_refusal

    reason = container_runs_refusal()
    if reason is None or not runs_agent_tasks(recipe):
        return None
    return ActuatorRefusal(f"{reason} {ends}".strip(), code=AGENT_TASKS_PLATFORM_CODE)


def validate_acl_scope(scope: str) -> str:
    text = scope.strip() if isinstance(scope, str) else ""
    if text in ("public", "org"):
        return text
    if ".." in text or not _ACL_SCOPE_RE.fullmatch(text):
        raise ValueError(
            f"invalid acl_scope {scope!r}; expected 'public', 'org', or '<namespace>:<id>' "
            "(for example 'org:public', 'team:ml', 'tenant:acme/ml', or 'dept:finance') "
            "without wildcards or '..' path segments"
        )
    if not all(text.partition(":")[2].split("/")):
        raise ValueError(
            f"invalid acl_scope {scope!r}; scope identifier must not have leading, trailing, "
            "or repeated '/' separators"
        )
    return text


def intersect_acl_scopes(scopes: Sequence[str]) -> str | None:
    cleaned = {validate_acl_scope(s) for s in scopes} or {"org"}
    restricted = cleaned - _BROAD_ACLS
    if restricted:
        return restricted.pop() if len(restricted) == 1 else None
    return next(s for s in ("org", "org:public", "public", "public:public") if s in cleaned)


def is_public_acl_scope(scope: str) -> bool:
    return validate_acl_scope(scope) in _PUBLIC_ACLS


def is_restricted_acl_scope(scope: str) -> bool:
    return validate_acl_scope(scope) not in _BROAD_ACLS


def acl_allows_target(source_scope: str, target_scope: str) -> bool:
    source = validate_acl_scope(source_scope)
    target = validate_acl_scope(target_scope)
    if source in _ORG_ACLS:
        return target not in _PUBLIC_ACLS
    return source in _PUBLIC_ACLS or source == target


class _StrictStageModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageArtifactRef(_StrictStageModel):
    from_step: str = Field(min_length=1)
    artifact: ArtifactKind


def parse_step_input_ref(
    ref: Any, *, known_step_ids: Collection[str] | None = None
) -> tuple[str, str, str] | tuple[str, Path, str] | None:
    if isinstance(ref, StageArtifactRef):
        return ("step", ref.from_step, str(ref.artifact))
    if isinstance(ref, Mapping):
        step = str(ref.get("from_step") or "").strip()
        return ("step", step, str(ref.get("artifact") or "").strip()) if step else None
    text = str(ref).strip() if isinstance(ref, (str, Path)) else ""
    if isinstance(ref, Path) or not text.startswith("$"):
        return ("path", Path(text).expanduser(), text) if text else None
    name = text[1:].strip()
    if "." not in name or (known_step_ids is not None and name in known_step_ids):
        return ("step", name, "") if name else None
    step, _, artifact = name.rpartition(".")
    return ("step", step.strip(), artifact.strip()) if step.strip() else None


def _parse_deliver_target(
    deliver: Any, *, known_step_ids: Collection[str]
) -> tuple[str, str | None]:
    if isinstance(deliver, Mapping):
        extra = sorted(str(k) for k in deliver if k not in {"from_step", "artifact"})
        if extra:
            raise ValueError(f"deliver mapping has unknown key(s): {extra}")
    elif isinstance(deliver, str):
        text = deliver.strip()
        if not text:
            raise ValueError("deliver must be non-empty when set")
        if not text.startswith("$"):
            return text, None
    elif not isinstance(deliver, StageArtifactRef):
        raise ValueError(
            f"deliver must be a step id, '$step[.artifact]', or mapping; got {type(deliver).__name__}"
        )
    parsed = parse_step_input_ref(deliver, known_step_ids=known_step_ids)
    if parsed is None or parsed[0] != "step":
        raise ValueError(f"invalid deliver reference {deliver!r}")
    return str(parsed[1]), parsed[2] or None


class StepSpec(_StrictStageModel):
    id: str = Field(min_length=1)
    kind: BlockKind
    enabled: bool = True
    inputs: dict[str, StageArtifactRef | str] = Field(default_factory=dict)
    recipe: dict[str, Any] | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    allow_degraded: bool = False
    acl_scope: str | None = None
    _notes: tuple[str, ...] = PrivateAttr(default=())

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        if not _STEP_ID_RE.fullmatch(value):
            raise ValueError(
                f"step id {value!r} must start with an alphanumeric character and use only "
                "letters, digits, '.', '_', '-'"
            )
        return value

    @field_validator("acl_scope")
    @classmethod
    def _valid_acl(cls, value: str | None) -> str | None:
        return None if value is None else validate_acl_scope(value)

    @model_validator(mode="after")
    def _settings_in_place(self) -> StepSpec:
        from actuator.recipes.schema.options import settle

        config, recipe, notes, wrong = settle(self.kind, self.config, self.recipe or {})
        if wrong:
            said = "; ".join(f"{name}: {why}" for name, why in wrong)
            raise ValueError(f"step {self.id!r} ({self.kind}): {said}")
        self._notes = notes
        self.__dict__.update(config=config, recipe=recipe or None)
        self.model_fields_set.add("recipe")
        return self

    @property
    def options(self) -> Any:
        from actuator.recipes.schema.options import read_options

        return read_options(self.kind, self.config).options

    @property
    def notes(self) -> tuple[str, ...]:
        return self._notes

    def told(self, config: Mapping[str, Any]) -> StepSpec:
        said = {name: getattr(self, name) for name in self.model_fields_set}
        step = type(self)(**said | {"config": dict(config)})
        step._notes = (*self.notes, *step.notes)
        return step

    def stated(self, name: str) -> Any:
        """Value written by the user in config or recipe (never class defaults)."""
        from actuator.recipes.schema.places import bare_names, value_at

        method = method_of(self.kind)
        place = name if "." in name or method is None else bare_names(method).get(name, name)
        val = self.config.get(name)
        return val if val is not None else value_at(self.recipe or {}, place)

    def asked(self, name: str, default: Any = None) -> Any:
        candidates = (
            self.stated(name),
            default,
            None if "." in name else getattr(self.options, name, None),
        )
        return next((value for value in candidates if value is not None), None)


class PipelineRunSection(_StrictStageModel):
    id: str = Field(default="pipeline", min_length=1)
    seed: int = 42


class PipelineBudgetSection(_StrictStageModel):
    max_cost_usd: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    gpu_hourly_usd: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @field_validator("max_cost_usd", "gpu_hourly_usd", mode="before")
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("budget cost fields must be positive numbers, not booleans")
        return value


class PipelineRecipe(_StrictStageModel):
    name: str | None = Field(default=None, min_length=1)
    run: PipelineRunSection = Field(default_factory=PipelineRunSection)
    model: str | None = Field(default=None, min_length=1)
    calibration_data: str | None = None
    eval_data: str | None = None
    harness: str | None = Field(default=None, min_length=1)
    harness_versions: dict[str, str] = Field(default_factory=dict)
    acl_scope: str = "org"
    budget: PipelineBudgetSection | None = None
    steps: tuple[StepSpec, ...] = Field(min_length=1)
    deliver: str | StageArtifactRef | dict[str, Any] | None = None
    report: str = Field(default="runs/pipeline", min_length=1)
    source: str = "<pipeline>"

    @model_validator(mode="before")
    @classmethod
    def _known_schema(cls, value: Any) -> Any:
        from actuator.audit.report import PIPELINE_SCHEMA

        if not isinstance(value, Mapping) or "schema" not in value:
            return value
        if value["schema"] != PIPELINE_SCHEMA:
            raise ValueError(f"schema: {value['schema']!r} is not one of ['{PIPELINE_SCHEMA}']")
        return {k: v for k, v in value.items() if k != "schema"}

    @field_validator("acl_scope")
    @classmethod
    def _valid_acl(cls, value: str) -> str:
        return validate_acl_scope(value)

    @field_validator("harness_versions")
    @classmethod
    def _exact_harness_versions(cls, value: dict[str, str]) -> dict[str, str]:
        from actuator.harness.contracts import HARNESS_VERSION_RE

        pins = {name.strip(): version.strip() for name, version in value.items()}
        for name, version in pins.items():
            if not name:
                raise ValueError("harness_versions keys must be harness names like 'pi'")
            if not HARNESS_VERSION_RE.fullmatch(version):
                raise ValueError(
                    f"harness_versions.{name} = {version!r} is not an exact release number "
                    "(like 0.85.1); 'latest' and ranges are not allowed"
                )
        return pins

    @model_validator(mode="after")
    def _valid_graph(self) -> PipelineRecipe:
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            dup = next(s for i, s in enumerate(ids) if s in ids[:i])
            raise ValueError(f"duplicate step id {dup!r}")
        if self.deliver is not None:
            target, _ = _parse_deliver_target(self.deliver, known_step_ids=set(ids))
            if target not in {step.id for step in self.enabled_steps()}:
                raise ValueError(f"deliver step {target!r} is missing or disabled")
        return self

    def enabled_steps(self) -> tuple[StepSpec, ...]:
        return tuple(step for step in self.steps if step.enabled)

    def delivery_target(self) -> tuple[StepSpec, str | None]:
        if self.deliver is not None:
            by_id = {step.id: step for step in self.steps}
            target, artifact = _parse_deliver_target(self.deliver, known_step_ids=by_id)
            return by_id[target], artifact
        steps = self.enabled_steps()
        makers = [step for step in steps if step.kind not in EVAL_ONLY_BLOCK_KINDS]
        return (makers or steps)[-1], None

    def delivery_step(self) -> StepSpec:
        return self.delivery_target()[0]

    def effective_acl_scope(self, step: StepSpec) -> str:
        return step.acl_scope or self.acl_scope

    def compile_step_recipe(self, step: StepSpec, *, parent_out: Path) -> dict[str, Any]:
        body: dict[str, Any] = {
            "report": str(parent_out / "steps" / step.id),
            **(step.recipe or {}),
        }
        body["run"] = {
            "id": f"{self.run.id}-{step.id}",
            "seed": self.run.seed,
            **(body.get("run") or {}),
        }
        model = str(body.get("model") or "").strip() or self.model
        if model:
            body["model"] = model
        return body


def is_pipeline_document(doc: Mapping[str, Any]) -> bool:
    return isinstance(doc, Mapping) and "steps" in doc


def is_stages_pipeline_document(doc: Mapping[str, Any]) -> bool:
    return isinstance(doc, Mapping) and "stages" in doc and "steps" not in doc


def _stage_kind(kind: str, rest: dict[str, Any]) -> str:
    if kind == "train":
        transform = rest.get("transform") if isinstance(rest.get("transform"), Mapping) else {}
        said = rest.pop("method", None) or transform.get("kind")
        method = _norm(said or "sft").replace("-", "_")
        if method not in (*TRAINING_RECIPE_KINDS, "self_distill"):
            raise ValueError(
                f"method: {said!r} is not one of {', '.join(sorted(TRAINING_RECIPE_KINDS))}"
            )
        if "vllm" in rest:
            rest.setdefault("use_vllm", bool(rest.pop("vllm")))
        if "distributed" in rest:
            raise ValueError("distributed: pass --gpus or --fsdp-offload to the command instead")
        if rest.pop("async_grpo", False):
            if method != "grpo":
                raise ValueError(f"async_grpo: true goes with method: grpo, not {method}")
            rest |= {"use_vllm": True, "vllm_mode": "async"}
        if method == "self_distill":
            return "sdft"
        return "qat" if method == "sft" and rest.get("qat_scheme") else method
    if kind == "merge":
        mode = _norm(rest.pop("mode", ""))
        keys = sorted(rest.keys() & {"config", "base_model", "weight", "weights"})
        if mode not in ("", "adapter", "mergekit") or (mode == "adapter" and keys):
            raise ValueError(
                f"mode: {mode!r} does not go with {keys}; use mode: mergekit to mix models"
            )
        if mode == "mergekit" or keys or _norm(rest.get("method")) not in ("", "adapter"):
            return "mergekit"
        rest["method"] = "adapter"
        return "merge_base"
    if kind == "eval":
        raw = rest.pop("eval", None) or ()
        said = ",".join(map(str, raw)) if isinstance(raw, (list, tuple)) else str(raw)
        names = {_norm(p).replace("_", "-") for p in said.split(",") if p.strip()}
        if any(rest.get(k) for k in ("behavioral_checks", "redteam", "redteam_pack")):
            names.add("safety")
        if rest.get("runtime") or rest.get("kv_quant"):
            names.add("quantized")
        for name in _STAGE_EVALS.keys() & names:
            rest.setdefault(_STAGE_EVALS[name], True)
        kinds = {"quantized" if n in _STAGE_EVALS else n for n in names} or {"heldout"}
        if len(kinds) > 1 or not kinds <= {"heldout", "safety", "epistemic", "quantized"}:
            raise ValueError(
                f"eval: {', '.join(sorted(kinds))} must be one of heldout, safety, epistemic, "
                "quantized, long-context or agent-env; give each its own eval stage"
            )
        return f"eval_{kinds.pop()}"
    if kind == "export":
        rest["format"] = _norm(rest.pop("runtime", None) or rest.get("format") or "gguf")
        return "quantize"
    return _STAGE_KINDS.get(kind, kind)


def stages_doc_to_steps(doc: Mapping[str, Any]) -> dict[str, Any]:
    listed = doc["stages"] if isinstance(doc["stages"], (list, tuple)) else ()
    steps = []
    for at, stage in enumerate((s for s in listed if isinstance(s, Mapping)), 1):
        kind = _norm(stage.get("kind"))
        rest = {k: v for k, v in stage.items() if k != "kind" and v is not None}
        try:
            kind = _stage_kind(kind, rest)
        except ValueError as exc:
            raise ValueError(f"stage {at} ({kind}) {exc}") from None
        steps.append({"id": f"stage_{at:02d}_{kind}", "kind": kind, "config": rest})
    out = {k: v for k, v in doc.items() if k != "stages" and v is not None}
    out = {"run": {"id": out.get("name") or "pipeline"}, **out, "steps": steps}
    makers = [s for s in steps if s["kind"] not in EVAL_ONLY_BLOCK_KINDS]
    for before, step in pairwise(makers):
        if step["kind"] in TRAINING_RECIPE_KINDS and step["kind"] != "abliterate":
            spec = StepSpec(**step)
            prev = StepSpec(**before)
            lora = (prev.recipe or {}).get("lora", {} if prev.kind in ADAPTER_BY_DEFAULT else None)
            leaves = (
                prev.kind in _HANDS_OVER
                and "merged" not in str(prev.asked("export.format"))
                and lora not in (None, False)
            )
            if not any(map(spec.asked, ("model", "init_adapter_path"))) and leaves:
                step["inputs"] = {"adapter": f"${before['id']}.adapter"}
    if makers and steps[-1]["kind"] in EVAL_ONLY_BLOCK_KINDS:
        out.setdefault("deliver", f"${makers[-1]['id']}.model")
    return out


def parse_pipeline_recipe(doc: Mapping[str, Any], *, source: str = "<pipeline>") -> PipelineRecipe:
    if is_stages_pipeline_document(doc):
        doc = stages_doc_to_steps(doc)
    return PipelineRecipe.model_validate({**doc, "source": doc.get("source", source)})


def load_pipeline_document(
    path_or_doc: Path | str | Mapping[str, Any], *, source: str | None = None
) -> PipelineRecipe:
    from actuator.recipes.schema import load_recipe_or_pipeline

    recipe = load_recipe_or_pipeline(path_or_doc, source=source)
    if not isinstance(recipe, PipelineRecipe):
        raise ValueError(f"{source or 'This recipe'} has no `steps:`, which a pipeline lists")
    return recipe


@dataclass(frozen=True)
class StepExecutionResult:
    step_id: str
    kind: str
    status: Literal["ok", "skipped", "failed", "stopped"]
    artifact_kind: ArtifactKind | None = None
    artifact_path: Path | None = None
    receipt_path: Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "kind": self.kind,
            "status": self.status,
            "artifact_kind": self.artifact_kind,
            "artifact_path": str(self.artifact_path) if self.artifact_path else None,
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "metrics": dict(self.metrics),
            "elapsed_s": round(self.elapsed_s, 3),
            **({"error": self.error} if self.error else {}),
        }
