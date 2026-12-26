"""The recipe: its sections together, and reading one from YAML or TOML."""

from __future__ import annotations

import math
import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, ClassVar, Literal, NamedTuple

import yaml
from pydantic import AfterValidator, BeforeValidator, PrivateAttr, ValidationError

from actuator.audit.evidence import digest_file
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import normalize_canary_suites
from actuator.recipes.gguf_header import split_revision
from actuator.recipes.schema import defaults
from actuator.recipes.schema.control import ControlConfig
from actuator.recipes.schema.fields import (
    AFFINE_BITS,
    HEADS,
    METHODS,
    TEXT,
    TRAINED,
    Section,
    Text,
    moves_base,
    offload_layers_active,
    setting,
)
from actuator.recipes.schema.places import bare_names, in_place, put, unknown, value_at
from actuator.recipes.schema.sections import (
    BudgetSection,
    EvalSection,
    ExportSection,
    LoRASettings,
    NamedRecipes,
    PreFlightSection,
    ProbeScores,
    RunSection,
    TrainerArgs,
    TrainingSettings,
    VocabAdaptSection,
)
from actuator.recipes.schema.transform import TransformSection
from actuator.recipes.stages import (
    PipelineRecipe,
    is_pipeline_document,
    is_stages_pipeline_document,
    parse_pipeline_recipe,
)

# ``true`` is a section with its defaults, and ``false`` none.
_SWITCHED = BeforeValidator(lambda said: ({} if said else None) if isinstance(said, bool) else said)


def _on_a_mac(said: Any) -> Any:
    """``4bit`` and ``8bit`` are other names of what a Mac's trainers hold a model in."""
    bits = str(said).removesuffix("bit")
    return next((name for name, held in AFFINE_BITS.items() if str(held) == bits), said)


def _trainer_args(value: dict[str, Any]) -> dict[str, Any]:
    return TrainerArgs.model_validate(value).model_dump(exclude_unset=True)


class ApplianceRecipe(Section):
    read_by: ClassVar = METHODS
    model: str = setting(
        ...,
        "Model to start from: a name on the Hub, or a folder.",
        owns=(
            "model_args.pretrained_model_name_or_path",
            "model_args.revision",
            "engine_args.model_name",
            "engine_args.revision",
            "engine_args.use_exact_model_name",
        ),
    )
    gguf_file: Text | None = setting(
        None,
        "The file, where the model is a folder of GGUF files.",
        methods=TEXT,
        flag="--gguf-file",
    )
    tokenizer: str | None = setting(
        None,
        "Tokenizer, where it is not the model's.",
        methods=TEXT,
        owns=("engine_args.fix_tokenizer",),
    )
    transform: TransformSection = setting(..., "What it does.", owns=("engine_args.num_labels",))
    budget: BudgetSection | None = setting(None, "How long it takes.")
    training: TrainingSettings | None = setting(None, "How it trains.", methods=(*TRAINED, *HEADS))
    lora: Annotated[LoRASettings | None, _SWITCHED] = setting(
        None,
        "Train a small adapter; left out, all weights train.",
        owns=("engine_args.full_finetuning",),
    )
    quantization: Annotated[
        Literal["nf4", "affine4", "affine8"] | None, BeforeValidator(_on_a_mac)
    ] = setting(
        None,
        "Hold the model in 4 bits, a quarter of the memory: `nf4`, or `affine4` on a Mac "
        "(`affine8`: in 8 bits).",
        methods=TRAINED,
        flag="--quant",
        owns=(
            "model_args.quantization_config",
            "model_args.load_in_4bit",
            "model_args.load_in_8bit",
            "engine_args.load_in_4bit",
            "engine_args.load_in_8bit",
            "engine_args.load_in_16bit",
        ),
    )
    vocab_adapt: VocabAdaptSection | None = setting(None, "Words to add.")
    eval: EvalSection = EvalSection()
    export: ExportSection = ExportSection()
    pre_flight: PreFlightSection | None = None
    control: ControlConfig | None = setting(
        None, "What training keeps the model close to, and what stops it."
    )
    probe_scores: ProbeScores | None = setting(None, "Checks scored during training.")
    named_recipes: NamedRecipes | None = None
    trainer_args: Annotated[dict[str, Any], AfterValidator(_trainer_args)] = setting(
        {}, "Options of TRL's trainer.", methods=TRAINED, flag="--trainer-args", holds=TrainerArgs
    )
    lora_args: dict[str, Any] = setting(
        {}, "Options of PEFT.", methods=TRAINED, owns=("engine_args.bias",)
    )
    model_args: dict[str, Any] = setting({}, "Options of transformers' loading.", methods=TRAINED)
    engine_args: dict[str, Any] = setting({}, "Options of the engine.", methods=TEXT)
    run: RunSection = RunSection()
    report: Text = setting("runs/run", "Folder of the run.", owns=("trainer_args.output_dir",))

    _notes: tuple[str, ...] = PrivateAttr(default=())
    _reasons: dict[str, str] = PrivateAttr(default_factory=dict)
    _original_sources: dict[str, dict[str, str]] = PrivateAttr(default_factory=dict)
    _source_sha256: str | None = PrivateAttr(default=None)

    @property
    def notes(self) -> tuple[str, ...]:
        """What reading the file moved or left out, one sentence each."""
        return self._notes

    @property
    def reasons(self) -> dict[str, str]:
        """Why each line that Actuator wrote into it is there, by its place."""
        return self._reasons

    @property
    def original_sources(self) -> dict[str, dict[str, str]]:
        """What each model it names was pinned to, by its role."""
        return self._original_sources

    @property
    def source_sha256(self) -> str | None:
        """The digest of the file it was read from, which its receipt records."""
        return self._source_sha256

    # What it checks and writes

    @property
    def probes(self) -> tuple[str, ...]:
        return tuple(check.probe for check in self.eval.checks)

    @property
    def canary_suites(self) -> tuple[str, ...]:
        return normalize_canary_suites(self.eval.canary)

    @property
    def formats(self) -> tuple[str, ...]:
        """What is saved, as stated."""
        named = self.export.format
        return (named,) if isinstance(named, str) else named or ()

    @property
    def saved_as(self) -> str:
        """What a run leaves: the adapter, merged weights, a GGUF adapter or a bundle."""
        usual, _ = self.defaults.get("export.format", ("merged", ""))
        return next((name for name in self.formats if name != "gguf"), usual)

    # How it trains

    @property
    def rewrites_base(self) -> bool:
        """Whether the adapter changes the weights beneath it when training starts."""
        return self.lora is not None and moves_base(self.lora_args.get("init_lora_weights"))

    def control_config(self) -> ControlConfig:
        return self.control or ControlConfig.none()

    def effective_grpo_beta(self) -> float:
        """The KL penalty GRPO trains with, which the control section may set or steer."""
        beta = float(self.trainer_settings.beta or 0.0)
        control = self.control_config()
        if self.transform.kind != "grpo" or not control.enabled:
            return beta
        steered = control.adaptive_kl
        if steered is not None:
            return control.start or min(1e-8, steered.max_value) or beta
        return beta or (control.preserve.kl_coef if control.preserve else 0.0)

    @property
    def defaults(self) -> dict[str, tuple[Any, str]]:
        """What the method takes for each setting that is left out, by its place, and why."""
        head = self.transform.cartridge
        return defaults.rows(
            self.transform.kind,
            lora=self.lora is not None,
            on_policy=bool(self.training and self.training.distill_on_policy),
            from_answers=bool(head and head.of_answers),
            optim=str((self.training and self.training.optim) or ""),
        )

    def setting(self, path: str) -> Any:
        """A setting by its place, or what the method takes where it is left out."""
        held: Any = self
        for name in path.split("."):
            held = held.get(name) if isinstance(held, Mapping) else getattr(held, name, None)
        return self.defaults.get(path, (None,))[0] if held is None else held

    @property
    def settings(self) -> dict[str, Any]:
        """Every setting its method reads that a step can write by its bare name, by that name."""
        named = bare_names(self.transform.kind)
        return {name: self.setting(place) for name, place in named.items()}

    @property
    def trainer_settings(self) -> TrainingSettings:
        """The settings the run trains with: the method's defaults under what the recipe says."""
        section = "training."
        rows = self.defaults.items()
        values = {
            path.removeprefix(section): row[0] for path, row in rows if path.startswith(section)
        }
        stated = self.training.model_fields_set if self.training else set()
        said = {name: getattr(self.training, name) for name in stated}
        values |= {k: v for k, v in said.items() if v is not None or k == "save_steps"}
        if values.get("save_steps") == 0:
            values |= {"save_steps": None, "save_total_limit": None}
        if values.get("cpu_offload_activations") or offload_layers_active(
            values.get("offload_layers")
        ):
            values.setdefault("gradient_checkpointing", True)
        if values.get("ple_cpu_offload"):
            values.setdefault("engram_offload", "ram")
        flattened = values.get("padding_free") and not values.get("packing")
        if flattened and values.get("engine") != "actuator" and "max_length" not in stated:
            values["max_length"] = None
        return TrainingSettings(**values)

    def steps_over(
        self, rows: int, *, processes: int | None = None, shape: str | None = None
    ) -> tuple[int, str]:
        """The optimizer steps ``budget.epochs`` takes over ``rows`` training rows, and the sum."""
        s = self.trainer_settings
        kind = self.transform.kind
        processes = processes or int(os.environ.get("WORLD_SIZE", "1"))
        epochs = int((self.budget and self.budget.epochs) or 1)
        batch = s.per_device_train_batch_size or 1
        added = s.gradient_accumulation_steps or 1
        per_step = batch * added * processes
        where = f"({batch} per device × {added} accumulation × {processes} process(es))"
        if kind in ("grpo", "sdpo"):
            most = defaults.GRPO_GENERATIONS if kind == "grpo" else defaults.SDPO_GENERATIONS
            answers = int(self.trainer_args.get("num_generations") or most)
            again = int(self.trainer_args.get("num_iterations") or 1)
            each = rows * answers // per_step * again
            if each < 1:
                raise ActuatorRefusal(
                    f"One pass over {rows} prompts fills no whole batch of completions: "
                    f"{kind.upper()} samples {answers} completions per prompt and trains on "
                    f"{per_step} at a time, needing at least {math.ceil(per_step / answers)} "
                    "prompts."
                )
            counted = f"{rows} prompts × {answers} generations"
            formula = f"floor({rows * answers} / {where}) × {again}"
        else:
            paired = kind == "kto" and shape == "preference"
            seen = rows * 2 if paired else rows
            each = math.ceil(seen / per_step)
            counted = f"{seen} unpaired rows (KTO)" if paired else f"{rows} training rows"
            formula = f"ceil({seen} / {where})"
        steps = each * epochs
        return steps, f"{epochs} epoch(s) over {counted}: {formula} × {epochs} = {steps} steps"

    # Another recipe made of it

    def having(self, changes: Mapping[str, Any]) -> ApplianceRecipe:
        """This recipe with other values for some settings, by their places."""
        doc = self.model_dump(exclude_unset=True)
        for path, value in changes.items():
            put(doc, path, value)
        try:
            changed = type(self)(**doc)
        except ValidationError as exc:
            raise RecipeValidationError("<recipe>", problems_in(exc, self.transform.kind)) from None
        if not any(path.startswith("budget") for path in changes):
            changed = changed.model_copy(update={"budget": self.budget})  # with its epochs counted
        for name in self.__private_attributes__:
            setattr(changed, name, getattr(self, name))
        return changed

    def models(self) -> dict[str, str]:
        """Every model it names, by its role."""
        t = self.transform
        template = self.trainer_settings.chat_template
        found = {"model": self.model, "tokenizer": self.tokenizer or self.model}
        found |= {"chat_template": template, "teacher": t.teacher_model}
        found |= {f"teacher:{name}": model for name, model in (t.teacher_models or {}).items()}
        return {role: model for role, model in found.items() if model is not None}

    def naming(self, models: Mapping[str, str]) -> ApplianceRecipe:
        """This recipe with another name for the model of each of these roles."""
        places = {"model": "model", "chat_template": "training.chat_template"}
        places |= {"teacher": "transform.teacher_model"}
        places |= {"tokenizer": "tokenizer"} if self.tokenizer else {}
        changes: dict[str, Any] = {places[role]: models[role] for role in places if role in models}
        several = self.transform.teacher_models
        if several:
            named = {name: models.get(f"teacher:{name}", model) for name, model in several.items()}
            changes["transform.teacher_models"] = named
        return self.having(changes)

    def bind_original_sources(self, sources: Mapping[str, Mapping[str, str]]) -> ApplianceRecipe:
        """This recipe reading the copies a launcher made, and remembering what they copy."""
        declared = {role: record["declared"] for role, record in sources.items()}
        if declared != self.models():
            named = f"are not those of this recipe ({self.models()})"
            raise ValueError(f"the handed-over sources ({declared}) {named}")
        bound = self.naming({role: record["effective"] for role, record in sources.items()})
        bound._original_sources = {role: dict(record) for role, record in sources.items()}
        return bound


# Reading a file, and what is wrong with it


class FieldProblem(NamedTuple):
    path: str
    message: str


class RecipeValidationError(ActuatorRefusal, ValueError):
    """A recipe that cannot be used, and every field that is wrong with it."""

    def __init__(self, source: str, problems: Sequence[tuple[str, str]], **record: Any) -> None:
        self.source = source
        self.problems = tuple(FieldProblem(*problem) for problem in problems)
        listed = "".join(f"\n  {path}: {message}" for path, message in problems)
        super().__init__(f"{source}: {len(problems)} problem(s){listed}", **record)


def problems_in(exc: ValidationError, method: str | None = None) -> list[tuple[str, str]]:
    """Pydantic's errors as the field and one sentence each."""
    found: dict[str, str] = {}
    for error in exc.errors():
        parts = (f"[{at}]" if isinstance(at, int) else f".{at}" for at in error["loc"])
        path = "".join(parts).removeprefix(".") or "<document>"
        message = error["msg"].removeprefix("Value error, ")
        if error["type"] in ("extra_forbidden", "missing"):
            missing = error["type"] == "missing"
            message = "missing required key" if missing else unknown(path, method)
        found.setdefault(path, message)
    return list(found.items())


def hub_source(spec: str) -> tuple[str, str | None]:
    """``owner/name@revision`` as its name and revision; a local path stays whole."""
    from actuator.recipes.pipeline import looks_like_local_dataset_path

    if Path(spec).expanduser().exists() or looks_like_local_dataset_path(spec):
        return spec, None
    name, revision = split_revision(spec)
    if "@" in name:
        raise ActuatorRefusal(
            f"{spec!r} is neither a local folder nor name@revision. Use owner/name@<revision>, "
            "owner/name, or a local directory path."
        )
    return name, revision


def parse_recipe(document: Mapping[str, Any], *, source: str = "<recipe>") -> ApplianceRecipe:
    """A document as a recipe, whatever release of Actuator wrote it."""
    method = value_at(document, "transform.kind")
    method = method if method in METHODS else None
    doc, notes, problems = in_place(document, method) if method else (document, [], [])
    if problems:
        raise RecipeValidationError(source, problems)

    def own(teacher: Any) -> Any:
        return doc.get("model") if str(teacher).strip().lower() == "self" else teacher

    for path in ("transform.teacher_model", "transform.teacher_models") if method else ():
        named = value_at(doc, path)
        if named:
            several = isinstance(named, dict)
            put(doc, path, {k: own(v) for k, v in named.items()} if several else own(named))
    if method and not value_at(doc, "run.id"):
        put(doc, "run.id", PurePosixPath(str(doc.get("report") or "runs/run")).name or "run")
    try:
        recipe = ApplianceRecipe(**doc)
    except ValidationError as exc:
        raise RecipeValidationError(source, problems_in(exc, method)) from None
    recipe._notes = tuple(notes)
    recipe._source_sha256 = digest_file(source) if os.path.isfile(source) else None
    return recipe


def read_document(path: Path) -> Mapping[str, Any]:
    source = str(path)
    grammar = "TOML" if path.suffix.lower() == ".toml" else "YAML"
    try:
        text = path.read_bytes().decode()
        document = tomllib.loads(text) if grammar == "TOML" else yaml.safe_load(text)
    except OSError as exc:
        problem = ("<file>", f"cannot be read: {exc.strerror}")
    except UnicodeDecodeError as exc:
        problem = ("<file>", f"is not UTF-8 text: {exc}")
    except (tomllib.TOMLDecodeError, yaml.YAMLError) as exc:
        problem = (f"<{grammar.lower()}>", f"invalid {grammar}: " + str(exc).replace("\n", " "))
    else:
        if isinstance(document, Mapping):
            return document
        got = type(document).__name__
        problem = ("<document>", f"expected a {grammar} mapping, got {got}")
    raise RecipeValidationError(source, [problem])


def load_spec(path: str | Path, kind: type[Any], *, inside: str | None = None) -> Any:
    """The YAML or TOML file at ``path`` as a ``kind``, which may all stand under ``inside``."""
    document = read_document(Path(path))
    if set(document) == {inside} and isinstance(document[inside], Mapping):
        document = document[inside]
    try:
        return kind(**document)
    except ValidationError as exc:
        raise RecipeValidationError(str(path), problems_in(exc)) from None


def load_recipe(path: str | Path) -> ApplianceRecipe:
    return parse_recipe(read_document(Path(path)), source=str(path))


def load_recipe_or_pipeline(
    given: str | Path | Mapping[str, Any] | ApplianceRecipe | PipelineRecipe,
    *,
    source: str | None = None,
) -> ApplianceRecipe | PipelineRecipe:
    if isinstance(given, (ApplianceRecipe, PipelineRecipe)):
        return given
    document = given if isinstance(given, Mapping) else read_document(Path(given))
    source = source or ("<recipe>" if document is given else str(given))
    if not is_pipeline_document(document) and not is_stages_pipeline_document(document):
        return parse_recipe(document, source=source)
    try:
        return parse_pipeline_recipe(document, source=source)
    except ValidationError as exc:
        raise RecipeValidationError(source, problems_in(exc)) from None
    except ValueError as exc:
        raise RecipeValidationError(source, [("stages", str(exc))]) from None


def recipe_config_dict(recipe: ApplianceRecipe) -> dict[str, Any]:
    return recipe.model_dump(mode="json", exclude_none=True)
