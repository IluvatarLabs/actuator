"""The ``unsloth`` engine: Unsloth's model loaders under TRL's own trainers.

``training.engine: unsloth``. Unsloth loads the model and applies the LoRA adapter through its
public loaders (``FastLanguageModel`` for text tasks and ``FastVisionModel`` for multimodal
vision tasks, supporting ``unsloth >= 2026.11`` as well as ``2026.10``); the appliance then
builds the method's TRL trainer with that model and no ``peft_config``. Unsloth's speed-up is
its own import-time patching of TRL's trainer and config classes, so the engine trains in a
process whose first import is ``unsloth`` (``cli/launch.py``), and this module imports none of
``unsloth``, ``torch``, ``transformers`` or ``trl`` at module level: importing it never patches
a process.

Unsloth caps the TRL and Transformers it runs with below the ones Actuator's own engine needs, so
it lives in an environment of its own beside Actuator's (:func:`python`, ``<prefix>/unsloth``,
which ``scripts/install.sh --with-unsloth`` and the app's Unsloth Engine add-on make with
Actuator's ``[unsloth]`` extra, the training stage's libraries at Unsloth's versions). The
training stage of an unsloth run executes there (:func:`interpreter`), and so do the checks that
read the training libraries, before anything is downloaded (:func:`checked_elsewhere`); the
model is measured, judged and exported by Actuator's own environment, as on every engine.

One CUDA GPU per process: one process, or several under DDP, each process loading the whole
model on its own card. Not under FSDP or DeepSpeed, which shard the model across processes.
``engine_args`` passes any additional option of the loader by name (:func:`engine_args_problem`),
including vision-specific switches such as ``finetune_vision_layers`` and
``finetune_language_layers``.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import io
import json
import os
import pickle
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, installer_command

__all__ = [
    "INSTALL",
    "REMEDIES",
    "REPAIR",
    "checked_elsewhere",
    "conflicts",
    "engine_args_problem",
    "environment_problem",
    "installed_version",
    "interpreter",
    "is_vision_run",
    "load",
    "python",
    "standby",
    "unsloth_unavailable",
    "versions",
    "vllm_problem",
]

ENVIRONMENT = "unsloth"
"""The folder of Unsloth's own environment, beside Actuator's (:func:`python`)."""

_NEXT = "or train on Actuator's own engine (training.engine: actuator)"


def _home() -> Path:
    """Actuator's own environment: this Python's, or, in a process that runs in Unsloth's
    environment (the training stage, :func:`checked_elsewhere`'s check), the one beside which
    that environment was made."""
    from actuator.engine import program

    here = Path(sys.prefix)
    if here.name == ENVIRONMENT and program(here.parent, "python").is_file():
        return here.parent
    return here


INSTALL = installer_command(f"--dir {shlex.quote(str(_home()))}", "--with-unsloth")
"""The terminal command that makes Unsloth's environment beside this Actuator's: the installer,
run on this environment with ``--with-unsloth`` (``scripts/install.sh``), which updates it in
place and adds the environment at the versions Actuator's ``uv.lock`` records. Never a ``pip
install`` into this environment: Unsloth's TRL would replace the one Actuator's own engine
needs."""

REPAIR = (
    "install the Unsloth Engine from the app's Add-ons, which makes it an environment of its own "
    f"beside Actuator's, or run: {INSTALL}"
)
"""What a person does to make or remake Unsloth's environment, as a sentence's ending."""

REMEDIES: tuple[dict[str, str], ...] = ({"addon": ENVIRONMENT}, {"command": INSTALL})
"""The remedies of a refusal :data:`REPAIR` answers (``errors.ActuatorRefusal``)."""

STANDBY = "unsloth_vllm_standby"
"""Unsloth's switch for Standby, its memory-saving vLLM mode for GRPO (vLLM sleep mode on
shared weights). Requires ``UNSLOTH_VLLM_STANDBY=1`` set before Unsloth's first import."""

_HOMES = {
    "model_name": "model:",
    "revision": "model: (owner/repo@revision)",
    "load_in_4bit": "quantization:",
    "load_in_16bit": "quantization:",
    "full_finetuning": "lora: (the engine trains a LoRA adapter)",
    "max_seq_length": "training.max_length",
    "num_labels": "transform.kind: reward (one score per row)",
    "use_gradient_checkpointing": "training.gradient_checkpointing",
    "random_state": "run.seed",
    "fast_inference": "training.use_vllm",
    "max_lora_rank": "lora.r",
    "gpu_memory_utilization": "trainer_args.vllm_gpu_memory_utilization",
    "r": "lora.r",
    "lora_alpha": "lora.alpha",
    "lora_dropout": "lora.dropout",
    "target_modules": "lora.targets",
    "bias": "lora_args.bias",
    "qat_scheme": "training.qat_scheme",
}
"""For a key Actuator passes to Unsloth's loader itself, the recipe key that decides it; the rest
(``dtype``, ``device_map``, ``use_exact_model_name``, ``fix_tokenizer``) the engine fixes, for
the reasons :func:`load` gives."""


def python() -> Path:
    """The Python of Unsloth's own environment beside Actuator, where the installer
    (``--with-unsloth``) and the Unsloth Engine add-on put it: ``Scripts\\python.exe``
    on Windows, ``bin/python`` elsewhere (``engine.program``)."""
    from actuator.engine import program

    return program(Path(sys.prefix) / ENVIRONMENT, "python")


def _site_packages(environment: Path) -> list[str]:
    """The folders another Python environment installs its distributions in, as ``venv`` and uv
    lay one out: ``Lib/site-packages`` on Windows, ``lib/python3.X/site-packages`` elsewhere."""
    if os.name == "nt":
        found = [environment / "Lib" / "site-packages"]
    else:
        found = sorted((environment / "lib").glob("python3*/site-packages"))
    return [str(folder) for folder in found if folder.is_dir()]


def _distribution(name: str, environment: Path | None = None) -> Any:
    """The installed distribution ``name`` in this environment, or in the environment at
    ``environment``, read from its metadata alone (nothing is imported); ``None`` where it is
    not installed."""
    if environment is None:
        try:
            return importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    return next(
        iter(importlib.metadata.distributions(name=name, path=_site_packages(environment))), None
    )


def _version(name: str, environment: Path | None = None) -> str | None:
    found = _distribution(name, environment)
    return None if found is None else found.version


def conflicts(environment: Path | None = None) -> list[str]:
    """Where the installed libraries break Unsloth's own requirements, in this environment or the
    one at ``environment``: each of ``unsloth``'s and ``unsloth_zoo``'s requirements that holds
    on this machine whose installed version it does not take, as pip's dependency check reads
    them (``pip check``). What Actuator's own upgrade causes where an earlier release installed
    Unsloth beside it: Actuator's TRL is newer than Unsloth takes. ``[]`` where Unsloth is not
    installed there, or ``packaging`` (which pip and transformers bring) is not here to read the
    requirements."""
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        return []
    found = []
    for owner in ("unsloth", "unsloth_zoo"):
        dist = _distribution(owner, environment)
        if dist is None:
            continue
        for line in dist.requires or ():
            try:
                requirement = Requirement(line)
            except InvalidRequirement:
                continue
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            installed = _version(requirement.name, environment)
            if installed is None or requirement.specifier.contains(installed, prereleases=True):
                continue
            found.append(
                f"{requirement.name} {installed}, where {owner} {dist.version} takes "
                f"{requirement.name}{requirement.specifier}"
            )
    return found


def interpreter() -> str | None:
    """The Python the unsloth engine runs in, or ``None`` where it cannot run anywhere here.

    Unsloth's own environment beside Actuator's (:func:`python`) where it has been made; else
    this Python, where Unsloth is installed in it (in Unsloth's environment itself, and where an
    earlier release installed it beside Actuator) and the libraries here are ones it takes
    (:func:`conflicts`). An Unsloth beside a TRL newer than it takes is not used: Actuator's own
    upgrade leaves one behind, and its patches would not hold."""
    own = python()
    if own.is_file():
        return str(own)
    if importlib.util.find_spec("unsloth") is not None and not conflicts():
        return sys.executable
    return None


def installed_version() -> str | None:
    """The version of the Unsloth installed for the engine, for ``actuator doctor`` and the
    app's add-on: in Unsloth's own environment where that is made, else in this one, whether or
    not it can run (:func:`environment_problem` says); ``None`` where there is none."""
    own = python()
    if own.is_file():
        return _version("unsloth", own.parent.parent)
    return _version("unsloth")


def vllm_problem(here: Callable[[], str | None]) -> str | None:
    """Why GRPO's vLLM generation cannot run where the unsloth engine trains, or ``None``, for
    ``actuator train``'s choice of ``training.use_vllm``: in Unsloth's own environment, read from
    its metadata (no vLLM there: the installer and the add-on put none, as the TRL Unsloth takes
    supports vLLM up to 0.30.0, below what this torch runs; one put there by hand is checked
    against that TRL with the rest, :func:`checked_elsewhere`); elsewhere ``here()``, this
    environment's own check, where the engine trains in this one."""
    own = python()
    if not own.is_file():
        return here()
    environment = own.parent.parent
    if _version("vllm", environment) is None:
        return (
            f"vLLM is not installed in Unsloth's environment ({environment}), where this run "
            f"generates, so transformers generates the answers there"
        )
    return None


def environment_problem() -> str | None:
    """Why the unsloth engine has no environment to train in here, in plain sentences with the
    next action, or ``None``: Unsloth is not installed; it is installed beside Actuator, where an
    earlier release put it, and Actuator's own upgrade made its TRL newer than Unsloth takes
    (:func:`conflicts`); or Unsloth's own environment holds another Actuator version than this
    one, is missing Unsloth, or has conflicting library versions. Read from the environments'
    metadata alone, so ``actuator doctor``, the app and every run ask it without starting a
    Python."""
    from actuator import version

    own = python()
    if own.is_file():
        env_dir = own.parent.parent
        ours = version()
        theirs = _version("actuator-train", env_dir)
        if theirs != ours:
            holds = f"Actuator {theirs}" if theirs else "no Actuator"
            return (
                f"Unsloth's environment ({env_dir}) holds {holds}, and this Actuator is "
                f"{ours}: its training would run other code than the code that checks and judges "
                f"the run. To bring it to {ours}, {REPAIR}; {_NEXT}."
            )
        if _version("unsloth", env_dir) is None:
            return (
                f"Unsloth's environment ({env_dir}) does not have Unsloth installed. "
                f"To repair it, {REPAIR}; {_NEXT}."
            )
        broken = conflicts(env_dir)
        if broken:
            return (
                f"Unsloth's environment ({env_dir}) has library versions that conflict with "
                f"Unsloth ({'; '.join(broken)}). To repair it, {REPAIR}; {_NEXT}."
            )
        return None
    if importlib.util.find_spec("unsloth") is not None:
        broken = conflicts()
        if not broken:
            return None
        return (
            f"Unsloth is installed in Actuator's own environment, where an earlier release put "
            f"it, and Actuator's libraries there are now newer than it takes "
            f"({'; '.join(broken)}). Unsloth now runs in an environment of its own: {REPAIR}; "
            f"{_NEXT}."
        )
    return f"Unsloth is not installed here: {REPAIR}; {_NEXT}."


_CHECKED: set[tuple[str, bool]] = set()
"""The recipes (as their JSON) whose checks passed in Unsloth's environment in this process, with
``read_hub``: ``actuator train`` asks before writing its recipe and again before the download."""

PROBE = """\
import sys
from actuator.adapters.trl.unsloth import probe
sys.exit(probe(sys.argv[1], sys.argv[2] == "1", sys.argv[3]))
"""
"""The program :func:`checked_elsewhere` runs with Unsloth's environment's Python
(``python -c``): :func:`probe` on the recipe file it writes."""


def checked_elsewhere(recipe: Any, *, read_hub: bool = True) -> bool:
    """Whether this recipe's checks ran in Unsloth's own environment, where its training stage
    runs: ``False`` where the engine trains in this process, is installed nowhere or cannot run
    on this computer (the caller's own checks then refuse the run, and the unsloth engine's
    refusal names why); ``True`` once they passed there; raises their refusal otherwise.

    The checks are ``appliance.refuse_unavailable``'s, the ones the training stage makes as it
    starts, asked of the libraries that stage trains with (Unsloth's TRL takes other
    ``trainer_args`` than Actuator's, and Unsloth's loader is there to read the model's
    tokenizer, :func:`_pad_problem`), so a recipe they refuse is refused before the model is
    downloaded and measured. First, from the environments' metadata, an environment that cannot
    run this Actuator's training at all (:func:`environment_problem`). Asked first by
    ``appliance.refuse_unavailable`` in the process that launches, which then checks nothing
    of its own for this engine. A check that cannot start there (a broken environment) is
    refused with the way to remake it."""
    from actuator import engine

    where = interpreter()
    if where is None or where == sys.executable or engine.machine() != "cuda":
        return False
    why = environment_problem()
    if why is not None:
        raise ActuatorRefusal(
            f"training.engine: unsloth: {why} Nothing was run.",
            code="addon_missing",
            facts={"addon": ENVIRONMENT, "again": True},
            remedies=REMEDIES,
        )
    seen = recipe.model_dump_json(exclude_unset=True)
    if (seen, read_hub) in _CHECKED:
        return True
    with tempfile.TemporaryDirectory(prefix="actuator-unsloth-check-") as work:
        recipe_file = Path(work) / "recipe.pickle"
        out = Path(work) / "refused.json"
        # The recipe object itself, as this process holds it: the schema reads documents,
        # and a recipe's own dump is not one it reads back (a setpoint dumps as its parts).
        recipe_file.write_bytes(pickle.dumps(recipe))
        done = subprocess.run(
            [where, "-c", PROBE, str(recipe_file), "1" if read_hub else "0", str(out)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        record = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
    environment = Path(where).parent.parent
    if record is not None:
        missing = record.get("code") in ("addon_missing", "engine_missing")
        kept = [remedy for remedy in record.get("remedies", ()) if "set" in remedy]
        message = str(record["message"]).replace(" Nothing was run.", "").rstrip(". ")
        then = f" To remake that environment with what it needs, {REPAIR}." if missing else ""
        raise ActuatorRefusal(
            f"In Unsloth's environment ({environment}): {message}.{then} Nothing was run.",
            code=record.get("code"),
            facts=record.get("facts") or {},
            remedies=(*kept, *(REMEDIES if missing else ())),
        )
    if done.returncode != 0:
        said = [line for line in (done.stderr or "").splitlines() if line.strip()]
        ended = said[-1].strip() if said else f"exit status {done.returncode}"
        raise ActuatorRefusal(
            f"training.engine: unsloth: Unsloth's environment ({environment}) could not check "
            f"this run ({ended}). To remake it, {REPAIR}; {_NEXT}. Nothing was run.",
            code="addon_missing",
            facts={"addon": ENVIRONMENT, "again": True},
            remedies=REMEDIES,
        )
    _CHECKED.add((seen, read_hub))
    return True


def probe(recipe_file: str, read_hub: bool, out: str) -> int:
    """:func:`checked_elsewhere`'s check, in Unsloth's environment: the recipe written to
    ``recipe_file`` (pickled by the launching process: the same Actuator, so the same classes)
    checked by ``appliance.refuse_unavailable`` (``read_hub`` as the launching
    process asked), and the refusal it raises, or a failure ``errors.as_refusal`` names, written
    to ``out`` as its record; nothing written where the recipe passes. Anything else is raised,
    and the launching process says the check could not run."""
    from actuator.errors import as_refusal

    recipe = pickle.loads(Path(recipe_file).read_bytes())  # written by the launching process
    try:
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(recipe, read_hub=read_hub)
    except Exception as exc:  # noqa: BLE001 - a refusal is recorded, anything else re-raised
        refused = as_refusal(exc)
        if refused is None:
            raise
        record = {
            "message": str(refused),
            "code": refused.code,
            "facts": refused.facts,
            "remedies": list(refused.remedies),
        }
        Path(out).write_text(json.dumps(record, default=str), encoding="utf-8")
    return 0


def unsloth_unavailable(recipe: Any = None, *, read_hub: bool = True) -> str | None:
    """Why the unsloth engine cannot run, in plain sentences with the next action, or
    ``None``: the engine's own check, which ``actuator doctor`` asks of this machine and the run
    asks of its recipe before anything is spent. ``actuator train`` never chooses this engine; it
    is written only where the user types it.

    Without a recipe, this machine: no environment for Unsloth to train in
    (:func:`environment_problem`: not installed, left beside a TRL newer than it takes, or holding
    another Actuator version), no CUDA device, or a launch that
    shards the model (FSDP or DeepSpeed, read from accelerate's launch flags by
    ``appliance.launch_engine``); several processes under DDP are Unsloth's own multi-GPU route.
    With one, also the recipe's settings the engine does not run: the explicit-precision lane
    (Unsloth switches autocast on itself), the TRL engine's own
    kernels and offloading, vLLM in server mode or ``async``, which generates from that server
    (Unsloth generates in the training process and sets ``vllm_mode`` to colocate), and Standby
    (:data:`STANDBY`) beside ``training.expandable_segments: true``, which Standby needs off
    (Unsloth removes it at import, and the run would set it again). DPO keeps
    ``training.use_liger_kernel``: there it selects TRL's chunked log-probabilities, which never
    build the full-vocabulary logits, with every Liger kernel switched off so Unsloth's own stay
    (``appliance.LIGER_KERNELS_OFF``). What the document alone refuses beside this
    engine (a method it does not train, a full-weight run, a controller) is the schema's
    (``ApplianceRecipe._engine_is_meaningful``). Last, a tokenizer Unsloth's loader cannot give a
    pad token (:func:`_pad_problem`), read where Unsloth is installed: in Unsloth's own
    environment this check runs there, before the download (:func:`checked_elsewhere`). A model
    type Unsloth cannot load is left to the load: Unsloth exposes no check that reads only the
    config (``FastLanguageModel`` sends an unknown type to ``FastModel``)."""
    missing = environment_problem()
    if missing is not None:
        return missing
    import torch

    from actuator.adapters.trl.appliance import launch_engine

    if not torch.cuda.is_available():
        return f"Unsloth trains on an NVIDIA GPU, and torch sees none here. Run on one, {_NEXT}."
    sharded = launch_engine()
    if sharded is not None:
        return (
            f"This launch shards the model across its GPUs ({sharded}), and the unsloth engine "
            f"keeps a whole model on each GPU (DDP). Launch it with DDP, {_NEXT} to shard the "
            f"model."
        )
    if recipe is None:
        return None
    settings = recipe.trainer_settings
    if settings.dtype is not None or settings.device not in (None, "cuda"):
        return (
            "training.device and training.dtype (or sft:) declare the explicit-precision "
            "lane, trained without autocast, and Unsloth picks its own precision and switches "
            f"autocast on. Drop them, {_NEXT}."
        )
    kept = ("use_liger_kernel",) if recipe.transform.kind == "dpo" else ()
    levers = [
        name
        for name in ("use_liger_kernel", "activation_offloading")
        if getattr(settings, name) and name not in kept
    ]
    if levers:
        return (
            f"{', '.join(f'training.{name}' for name in levers)}: the TRL engine's kernels and "
            f"offloading; Unsloth brings its own (fused kernels, offloaded checkpointing). "
            f"Switch them off, {_NEXT}."
        )
    from actuator.adapters.trl.vllm_placement import is_non_colocated_vllm

    if is_non_colocated_vllm(settings.vllm_mode, use_vllm=settings.use_vllm):
        # server, async, and sequential run vLLM outside the training process.
        return (
            "Unsloth generates with vLLM inside the training process, sharing the model's "
            f"weights, so vllm_mode: {settings.vllm_mode} runs on the actuator and trl engines. "
            "Use vllm_mode: colocate, "
            f"{_NEXT}."
        )
    if standby(recipe) and settings.expandable_segments:
        return (
            f"engine_args.{STANDBY}: Unsloth's Standby needs the CUDA allocator's expandable "
            f"segments off, and training.expandable_segments switches them on. Drop one of the "
            f"two."
        )
    return _pad_problem(recipe, read_hub=read_hub)


def is_vision_run(recipe: Any, tokenizer: Any = None, *, images: bool = False) -> bool:
    """Whether ``recipe`` / ``tokenizer`` represents a multimodal vision training run that should
    load via ``FastVisionModel`` instead of ``FastLanguageModel``."""
    if images:
        return True
    if tokenizer is not None and (
        hasattr(tokenizer, "image_processor") or hasattr(tokenizer, "video_processor")
    ):
        return True
    dataset = getattr(getattr(recipe, "transform", None), "dataset", None)
    if dataset:
        try:
            from actuator.data.rows import split_parts, validate

            parts = split_parts(dataset)
            if parts and "train" in parts and validate(parts["train"]).images:
                return True
        except Exception:  # noqa: BLE001 - best-effort check before model load
            pass
    return False


def _pad_problem(recipe: Any, *, read_hub: bool = True) -> str | None:
    """Why Unsloth's loader would stop at the model's tokenizer, or ``None``.

    Skipped for multimodal vision runs (which use ``AutoProcessor`` via ``FastVisionModel``) and
    tolerant of ``unsloth_zoo >= 2026.11`` internal module layout changes."""
    if is_vision_run(recipe):
        return None
    zoo = importlib.util.find_spec("unsloth_zoo")  # found on disk, not imported
    if zoo is None or not zoo.submodule_search_locations:
        return None
    path = os.path.join(next(iter(zoo.submodule_search_locations)), "pad_token.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("actuator_unsloth_pad_token", path)
    if spec is None or spec.loader is None:
        return None
    pads = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(pads)
    except Exception:  # noqa: BLE001 - unsloth_zoo >= 2026.11 may import additional helpers
        return None
    fix_pad_token = getattr(pads, "fix_pad_token", None)
    if not callable(fix_pad_token):
        return None
    from transformers import AutoConfig

    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    tokenizers = loaders(recipe.transform.kind, None)[1]
    local_only = {"local_files_only": True} if not read_hub else {}
    try:
        tokenizer = tokenizers.from_pretrained(source, revision=revision, **local_only, **shared)
        config = AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
    except (OSError, ValueError):
        return None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            found = fix_pad_token(tokenizer, model_config=config, allow_add=False)
    except TypeError:
        return None
    rows = getattr(config.get_text_config(), "vocab_size", None)
    if not isinstance(found, dict):
        return None
    if found.get("reason") is None or found.get("new_pad") is not None or not isinstance(rows, int):
        return None
    if len(tokenizer) < rows:
        return None
    return (
        f"{recipe.model}'s tokenizer has no pad token apart from its end-of-sequence token, and "
        f"the unsloth engine pads only with a token the tokenizer already has or one added on a "
        f"spare row of the model's embeddings, which this model has none of. Actuator's own "
        f"engine pads with the end-of-sequence token: train on it (training.engine: actuator)."
    )


def standby(recipe: Any) -> bool:
    """Whether this run's engine process starts with ``UNSLOTH_VLLM_STANDBY=1``: the unsloth
    engine sampling GRPO with vLLM (``fast_inference``), and ``engine_args`` switching Standby
    on (:data:`STANDBY`). The launcher sets the variable before Unsloth's first import."""
    settings = recipe.trainer_settings
    return (
        settings.engine == "unsloth"
        and recipe.transform.kind == "grpo"
        and bool(settings.use_vllm)
        and recipe.engine_args.get(STANDBY) is True
    )


def _arguments(
    recipe: Any,
    *,
    source: Any = None,
    revision: Any = None,
    device: Any = None,
    images: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The arguments Actuator passes to Unsloth's ``from_pretrained`` and ``get_peft_model``
    (for ``FastVisionModel`` when ``images`` is True, else ``FastLanguageModel``)."""
    from actuator.adapters.trl.appliance import _stored_4bit
    from actuator.adapters.trl.methods import lora_kwargs

    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    vllm = kind == "grpo" and bool(settings.use_vllm)
    checkpointing = "unsloth" if settings.gradient_checkpointing is not False else False
    in_4bit = recipe.quantization == "nf4" or (source is not None and _stored_4bit(recipe))
    loading: dict[str, Any] = {
        "model_name": source,
        "revision": revision,
        "dtype": None,
        "load_in_4bit": in_4bit,
        "load_in_16bit": not in_4bit,
        "full_finetuning": False,
        "use_exact_model_name": True,
        "fix_tokenizer": False,
        "device_map": {"": device},
        "use_gradient_checkpointing": checkpointing,
        "random_state": recipe.run.seed,
        "fast_inference": vllm,
    }
    whole_rows = kind in ("sft", "dpo", "kto", "orpo", "reward")
    if whole_rows and not (settings.padding_free and not settings.packing):
        loading["max_seq_length"] = settings.max_length
    if kind == "reward" and not images:
        loading["num_labels"] = 1
    if vllm:
        loading["max_lora_rank"] = recipe.lora.r
        if "vllm_gpu_memory_utilization" in recipe.trainer_args:
            loading["gpu_memory_utilization"] = recipe.trainer_args["vllm_gpu_memory_utilization"]
    adapting = {
        "bias": "none",
        **lora_kwargs(recipe),
        "use_gradient_checkpointing": checkpointing,
        "random_state": recipe.run.seed,
    }
    if settings.qat_scheme is not None:
        adapting["qat_scheme"] = settings.qat_scheme
    return loading, adapting


def _named_parameters(*, images: bool = False) -> tuple[set[str], set[str]] | None:
    """The options Unsloth's loader takes by name: ``from_pretrained``'s (plus :data:`STANDBY`),
    and ``get_peft_model``'s. Uses ``FastVisionModel`` when ``images`` is True (falling back to
    ``FastLanguageModel`` if unavailable), and returns ``None`` when Unsloth is not imported."""
    if "unsloth" not in sys.modules:
        return None
    import inspect

    import unsloth

    loader = (
        getattr(unsloth, "FastVisionModel", unsloth.FastLanguageModel)
        if images
        else unsloth.FastLanguageModel
    )

    def named(function: Any) -> set[str]:
        kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        return {
            name
            for name, parameter in inspect.signature(function).parameters.items()
            if parameter.kind in kinds
        }

    loading = named(loader.from_pretrained) | {STANDBY}
    return loading, named(loader.get_peft_model) - {"model"}


def engine_args_problem(recipe: Any) -> str | None:
    """Why ``engine_args`` cannot be passed to Unsloth's loader as written, or ``None``.

    A recipe that does not train on the unsloth engine, where nothing would read them; a key
    given in ``lora_args`` too (both reach ``get_peft_model``) or in ``model_args`` too (both
    reach ``from_pretrained``); a key Actuator passes itself from the recipe (:func:`_arguments`,
    named with the recipe key that decides it); a key by which a recipe decides what trains
    beside a cloned template (``methods.names_embeddings``: ``modules_to_save``,
    ``trainable_token_indices``, ``target_parameters``), whose one home is ``lora_args``, the key
    the rule reads; and, in the engine's own process, where Unsloth
    is imported, a name neither ``from_pretrained`` nor ``get_peft_model`` takes, with the
    closest ones they do (:func:`_named_parameters`). The launching process cannot read the
    signatures without importing Unsloth, so a misspelt name is refused there by the training
    stage's own check, before the model loads. Beside the actuator engine ``engine_args`` are not
    Unsloth's: they switch the parts of Actuator's own fast path, and the recipe's schema checks
    them (``FAST_PATH_PARTS``), so there is nothing to ask here."""
    import difflib

    given = dict(recipe.engine_args)
    if not given:
        return None
    engine = recipe.trainer_settings.engine or "trl"
    if engine == "actuator":
        return None
    if engine != "unsloth":
        return (
            f"engine_args: options for Unsloth's loader, which only the unsloth engine reads, "
            f"and this recipe trains on the {engine} engine, where they would do nothing. Drop "
            f"them, or set training.engine: unsloth"
        )
    from actuator.adapters.trl.methods import _OWN_SETUP

    vision = is_vision_run(recipe)
    loading, adapting = _arguments(recipe, images=vision)
    problems = []
    for key in given:
        if key in recipe.lora_args:
            problems.append(
                f"engine_args.{key}: given in lora_args too; keep it in lora_args, which both "
                f"engines read"
            )
        elif key in _OWN_SETUP:
            problems.append(
                f"engine_args.{key}: set it in lora_args, which both engines read and which "
                f"reaches get_peft_model (each setting has one home in a recipe)"
            )
        elif key in recipe.model_args:
            problems.append(
                f"engine_args.{key}: given in model_args too, and both reach Unsloth's loader; "
                f"keep one"
            )
        elif key in loading or key in adapting:
            home = _HOMES.get(key)
            problems.append(
                f"engine_args.{key}: set by {home}; set it there (each setting has one home in a "
                f"recipe)"
                if home
                else f"engine_args.{key}: the unsloth engine sets it itself; drop it"
            )
    named = _named_parameters(images=vision)
    if named is not None:
        known = sorted(named[0] | named[1])
        loader_name = "FastVisionModel" if vision else "FastLanguageModel"
        for key in given:
            if key not in known:
                close = difflib.get_close_matches(key, known, n=3)
                hint = f"; did you mean {' or '.join(close)}?" if close else ""
                problems.append(
                    f"engine_args.{key}: Unsloth's {loader_name}.from_pretrained and "
                    f"get_peft_model take no option of that name{hint}"
                )
    return "; ".join(problems) or None


def load(recipe: Any, tokenizer: Any, *, images: bool = False) -> Any:
    """The recipe's model, loaded by Unsloth with its LoRA adapter applied (a PEFT model).

    Uses ``FastVisionModel`` for multimodal vision runs (:func:`is_vision_run`) and
    ``FastLanguageModel`` for text runs, compatible with ``unsloth >= 2026.11`` as well as
    ``2026.10``. Keeps the caller's ``tokenizer`` / processor so tokenization matches the TRL
    and actuator engines."""
    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")  # Unsloth reads it at each load
    import torch
    import unsloth

    from actuator.adapters.trl.appliance import template_source
    from actuator.recipes.schema import hub_source

    vision = is_vision_run(recipe, tokenizer, images=images)
    loader = (
        getattr(unsloth, "FastVisionModel", unsloth.FastLanguageModel)
        if vision
        else unsloth.FastLanguageModel
    )
    source, revision = hub_source(recipe.model)
    if recipe.transform.kind == "grpo" and recipe.trainer_settings.use_vllm:
        from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

        source = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
        revision = None
    loading, adapting = _arguments(
        recipe,
        source=source,
        revision=revision,
        device=torch.cuda.current_device(),
        images=vision,
    )
    named = _named_parameters(images=vision)
    only_adapter = set() if named is None else named[1] - named[0]
    engine = dict(recipe.engine_args)
    model, _tokenizer = loader.from_pretrained(
        **loading,
        **recipe.model_args,
        **{key: value for key, value in engine.items() if key not in only_adapter},
    )
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl.methods import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model, _, _ = clone_chat_template(model, tokenizer, template)
    model = loader.get_peft_model(
        model,
        **adapting,
        **{key: value for key, value in engine.items() if key in only_adapter},
    )
    if vision and hasattr(loader, "for_training"):
        loader.for_training(model)
    return model


def versions() -> dict[str, str]:
    """The installed ``unsloth`` and ``unsloth_zoo`` versions, for the receipt."""
    from importlib.metadata import version

    return {name: version(name) for name in ("unsloth", "unsloth_zoo")}
