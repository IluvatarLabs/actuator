"""The ``unsloth`` engine: Unsloth's model loaders under TRL's trainers (zero-torch at import)."""

from __future__ import annotations

import contextlib
import difflib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import pickle
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_data import _images, template_source
from actuator.engine import program
from actuator.errors import ActuatorRefusal, as_refusal, installer_command
from actuator.io.atomic import atomic_write_json
from actuator.recipes.schema import hub_source

ENVIRONMENT = "unsloth"
STANDBY = "unsloth_vllm_standby"
_NEXT = "or train on Actuator's own engine (training.engine: actuator)"
_CHECKED: set[tuple[str, bool]] = set()
_PROBE = (
    "import sys; from actuator.adapters.trl.unsloth import probe; "
    "sys.exit(probe(sys.argv[1], sys.argv[2] == '1', sys.argv[3]))"
)


# --- Unsloth's environment ---


_HERE = Path(sys.prefix)
_HOME = (
    _HERE.parent
    if _HERE.name == ENVIRONMENT and program(_HERE.parent, "python").is_file()
    else _HERE
)
INSTALL = installer_command(f"--dir {shlex.quote(str(_HOME))}", "--with-unsloth")
REPAIR = f"install the Unsloth Engine from Add-ons, or run: {INSTALL}"
REMEDIES: tuple[dict[str, str], ...] = ({"addon": ENVIRONMENT}, {"command": INSTALL})


def python() -> Path:
    """Where the Python of Unsloth's own environment, beside Actuator's, would be."""
    return program(Path(sys.prefix) / ENVIRONMENT, "python")


def _apart() -> Path | None:
    """Unsloth's own environment, when it has one."""
    return python().parent.parent if python().is_file() else None


def _distribution(name: str, env: Path | None) -> Any:
    if env is None:
        return next(iter(importlib.metadata.distributions(name=name)), None)
    folders = [env / "Lib" / "site-packages"] if os.name == "nt" else []
    folders += sorted((env / "lib").glob("python3*/site-packages"))
    return next(
        iter(importlib.metadata.distributions(name=name, path=list(map(str, folders)))), None
    )


def _version(name: str, env: Path | None) -> str | None:
    found = _distribution(name, env)
    return None if found is None else found.version


def conflicts(env: Path | None = None) -> list[str]:
    """The packages in ``env`` whose versions Unsloth does not work with."""
    from packaging.requirements import Requirement

    found = []
    for owner in ("unsloth", "unsloth_zoo"):
        dist = _distribution(owner, env)
        for needs in map(Requirement, (dist and dist.requires) or ()):
            if needs.marker is not None and not needs.marker.evaluate({"extra": ""}):
                continue
            held = _version(needs.name, env)
            if held is not None and not needs.specifier.contains(held, prereleases=True):
                why = f"{owner} {dist.version} needs {needs.specifier}"
                found.append(f"{needs.name} {held} ({why})")
    return found


def interpreter() -> str | None:
    """The Python the unsloth engine runs in, if there is one that can."""
    if _apart() is not None:
        return str(python())
    here = importlib.util.find_spec("unsloth") is not None and not conflicts()
    return sys.executable if here else None


def installed_version(name: str = "unsloth") -> str | None:
    return _version(name, _apart())


def versions() -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in ("unsloth", "unsloth_zoo")}


def vllm_problem() -> str | None:
    """Why vLLM cannot generate in Unsloth's own environment."""
    env = _apart()
    if _version("vllm", env) is not None:
        return None
    return f"vLLM is not installed in Unsloth's env ({env}), so transformers generates there"


def environment_problem() -> str | None:
    """What is wrong with Unsloth's installation, read without importing it."""
    from actuator import version

    env = _apart()
    if env is None and importlib.util.find_spec("unsloth") is None:
        return f"Unsloth is not installed here: {REPAIR}; {_NEXT}."
    where = "Unsloth in main env" if env is None else f"Unsloth env ({env})"
    if env is not None:
        ours = version()
        theirs = _version("actuator-train", env)
        if theirs != ours:
            got = f"Actuator {theirs}" if theirs else "no Actuator"
            return f"{where} has {got}, expected {ours}. Update: {REPAIR}; {_NEXT}."
        if _version("unsloth", env) is None:
            return f"{where} lacks Unsloth. Repair: {REPAIR}; {_NEXT}."
    broken = "; ".join(conflicts(env))
    return f"{where} has conflicts ({broken}). {REPAIR}; {_NEXT}." if broken else None


# --- Checking a recipe there ---


def _env_refusal(why: str) -> ActuatorRefusal:
    facts = {"addon": ENVIRONMENT, "again": True}
    return ActuatorRefusal(
        f"training.engine: unsloth: {why}", code="addon_missing", facts=facts, remedies=REMEDIES
    )


def checked_elsewhere(recipe: Any, *, read_hub: bool = True) -> bool:
    """Have Unsloth's own environment check the recipe, where Unsloth has one."""
    from actuator import engine

    where = interpreter()
    if where in (None, sys.executable) or engine.machine() != "cuda":
        return False
    why = environment_problem()
    if why is not None:
        raise _env_refusal(f"{why} Nothing was run.")
    asked = (recipe.model_dump_json(exclude_unset=True), read_hub)
    if asked in _CHECKED:
        return True
    with tempfile.TemporaryDirectory(prefix="actuator-unsloth-check-") as work:
        given = Path(work) / "recipe.pickle"
        out = Path(work) / "refused.json"
        given.write_bytes(pickle.dumps(recipe))
        command = [where, "-c", _PROBE, str(given), str(int(read_hub)), str(out)]
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        refused = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
    if refused is not None:
        broken = refused["code"] in ("addon_missing", "engine_missing")
        said = str(refused["message"]).replace(" Nothing was run.", "").rstrip(". ")
        said += f". To remake it, {REPAIR}." if broken else "."
        remedies = [way for way in refused["remedies"] if "set" in way]
        raise ActuatorRefusal(
            f"In Unsloth's env ({_apart()}): {said} Nothing was run.",
            code=refused["code"],
            facts=refused["facts"],
            remedies=(*remedies, *(REMEDIES if broken else ())),
        )
    if done.returncode != 0:
        ended = (done.stderr.strip() or f"exit status {done.returncode}").splitlines()[-1].strip()
        raise _env_refusal(f"env ({_apart()}) check failed ({ended}). {REPAIR}; {_NEXT}.")
    _CHECKED.add(asked)
    return True


def probe(recipe_file: str, read_hub: bool, out: str) -> int:
    """:func:`checked_elsewhere`'s other end."""
    from actuator.adapters.trl._appliance_checks import refuse_unavailable

    try:
        refuse_unavailable(pickle.loads(Path(recipe_file).read_bytes()), read_hub=read_hub)
    except Exception as exc:
        why = as_refusal(exc)
        if why is None:
            raise
        told = {"code": why.code, "facts": why.facts, "remedies": list(why.remedies)}
        atomic_write_json(out, {"message": str(why), **told}, indent=None)
    return 0


def unsloth_unavailable(recipe: Any = None, *, read_hub: bool = True) -> str | None:
    """Why Unsloth cannot run this recipe, or anything, on this machine."""
    missing = environment_problem()
    if missing is not None:
        return missing
    import torch

    from actuator.adapters.trl._appliance_runtime import launch_engine

    if not torch.cuda.is_available():
        return f"Unsloth trains on an NVIDIA GPU, and torch sees none here. {_NEXT}."
    sharded = launch_engine()
    if sharded is not None:
        return f"Launch shards the model ({sharded}); unsloth uses DDP. {_NEXT}."
    if recipe is None:
        return None
    s = recipe.trainer_settings
    if s.dtype is not None or s.device not in (None, "cuda"):
        return f"training.device/dtype conflict with Unsloth autocast. Drop them, {_NEXT}."
    if standby(recipe) and s.expandable_segments:
        return f"engine_args.{STANDBY}: Unsloth Standby needs training.expandable_segments off."
    return _pad_problem(recipe, read_hub=read_hub)


def _pad_problem(recipe: Any, *, read_hub: bool) -> str | None:
    """Unsloth pads with a token of its own, for which some models have no embedding row left."""
    from actuator.adapters.loading import loaders
    from actuator.adapters.trl._appliance_load import hub_config, trust

    zoo = importlib.util.find_spec("unsloth_zoo")
    if zoo is None or _images(recipe, read_hub=read_hub):
        return None
    # unsloth_zoo imports torch and vLLM; the file that picks the token needs neither
    path = Path(zoo.submodule_search_locations[0]) / "pad_token.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("actuator_unsloth_pad_token", path)
    pads = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pads)
    fix_pad_token = getattr(pads, "fix_pad_token", None)
    if fix_pad_token is None:  # the installed Unsloth may be older or newer than this function
        return None
    source, revision = hub_source(recipe.model)
    told = {"revision": revision, "local_files_only": not read_hub, **trust(recipe)}
    try:
        tokenizer = loaders(recipe.transform.kind, None)[1].from_pretrained(source, **told)
        config = hub_config(recipe, read_hub=read_hub)
    except (OSError, ValueError):  # the model's own check says why it cannot be read
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        found = fix_pad_token(tokenizer, model_config=config, allow_add=False)
    none_fits = isinstance(found, dict) and found.get("reason") and found.get("new_pad") is None
    if not none_fits or len(tokenizer) < config.get_text_config().vocab_size:
        return None
    return f"{recipe.model} has no distinct pad token or spare embedding row for Unsloth. {_NEXT}."


def standby(recipe: Any) -> bool:
    """Whether the launcher must set ``UNSLOTH_VLLM_STANDBY=1`` before Unsloth's first import."""
    s = recipe.trainer_settings
    generates = s.engine == "unsloth" and recipe.transform.kind == "grpo" and bool(s.use_vllm)
    return generates and recipe.engine_args.get(STANDBY) is True


# --- Loading ---


def _arguments(recipe: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the recipe sets of ``from_pretrained``'s arguments and of ``get_peft_model``'s."""
    from actuator.adapters.trl._appliance_load import _stored_4bit
    from actuator.adapters.trl._methods_lora import lora_kwargs

    s = recipe.trainer_settings
    kind = recipe.transform.kind
    in_4bit = recipe.quantization == "nf4" or _stored_4bit(recipe, read_hub=False)
    shared = {
        "use_gradient_checkpointing": s.gradient_checkpointing is not False and "unsloth",
        "random_state": recipe.run.seed,
    }
    loading: dict[str, Any] = {
        **shared,
        "model_name": recipe.model,
        "revision": None,
        "dtype": None,
        "load_in_4bit": in_4bit,
        "load_in_16bit": not in_4bit,
        "full_finetuning": False,
        "use_exact_model_name": True,
        "fix_tokenizer": False,
        "device_map": None,
        "fast_inference": kind == "grpo" and bool(s.use_vllm),
    }
    if kind in ("sft", "dpo", "kto", "orpo", "reward") and not (s.padding_free and not s.packing):
        loading["max_seq_length"] = s.max_length
    if kind == "reward" and not _images(recipe, read_hub=False):
        loading["num_labels"] = 1
    if loading["fast_inference"]:
        loading["max_lora_rank"] = recipe.lora.r
        share = recipe.trainer_args.get("vllm_gpu_memory_utilization")
        loading.update({} if share is None else {"gpu_memory_utilization": share})
    adapting = {"bias": "none", **lora_kwargs(recipe), **shared}
    if s.qat_scheme is not None:
        adapting["qat_scheme"] = s.qat_scheme
    return loading, adapting


def _loader(images: bool) -> Any:
    import unsloth

    return unsloth.FastVisionModel if images else unsloth.FastLanguageModel


def _named_parameters(loader: Any) -> tuple[set[str], set[str]]:
    def named(function: Any) -> set[str]:
        parameters = inspect.signature(function).parameters.values()
        return {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}

    return named(loader.from_pretrained) | {STANDBY}, named(loader.get_peft_model) - {"model"}


def engine_args_problem(recipe: Any) -> str | None:
    """Why ``engine_args`` cannot go to Unsloth's loader as they are."""
    from actuator.adapters.trl._methods_lora import _OWN_SETUP

    engine = recipe.trainer_settings.engine or "trl"
    if not recipe.engine_args or engine != "unsloth":
        return None
    loading, adapting = _arguments(recipe)
    known = None
    if "unsloth" in sys.modules:
        known = sorted(set().union(*_named_parameters(_loader(_images(recipe, read_hub=False)))))
    problems = []
    for name in recipe.engine_args:
        if name in recipe.lora_args:
            why = "given in lora_args too; keep it in lora_args"
        elif name in _OWN_SETUP:
            why = "set it in lora_args"
        elif name in recipe.model_args:
            why = "given in model_args too; keep one"
        elif name in loading or name in adapting:
            why = "set by unsloth engine; drop it"
        elif known is not None and name not in known:
            close = " or ".join(difflib.get_close_matches(name, known, n=3))
            why = f"unknown Unsloth option{f'; did you mean {close}?' if close else ''}"
        else:
            continue
        problems.append(f"engine_args.{name}: {why}")
    return "; ".join(problems) or None


def load(recipe: Any, tokenizer: Any, before_change: Any, *, images: bool = False) -> Any:
    """The recipe's model with its LoRA adapter, loaded by Unsloth."""
    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
    import torch

    from actuator.adapters.trl._appliance_load import load_args

    images = images or hasattr(tokenizer, "image_processor")
    loader = _loader(images)
    loading, adapting = _arguments(recipe)
    loading["model_name"], loading["revision"] = hub_source(recipe.model)
    loading["device_map"] = {"": torch.cuda.current_device()}
    if loading["fast_inference"]:  # vLLM reads the same files again
        from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

        loading["model_name"] = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
        loading["revision"] = None
    to_load, to_adapt = _named_parameters(loader)
    for name, value in recipe.engine_args.items():
        (adapting if name in to_adapt - to_load else loading)[name] = value
    model, _ = loader.from_pretrained(**loading, **load_args(recipe))
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl._methods_lora import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model, _, _ = clone_chat_template(model, tokenizer, template)
    before_change(model, tokenizer)
    model = loader.get_peft_model(model, **adapting)
    if images:
        loader.for_training(model)
    return model
