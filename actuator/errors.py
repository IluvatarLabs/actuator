"""Structured exception markers (:class:`ActuatorRefusal` vs :class:`ActuatorDefect`),
plain-English library failure messages (:func:`plain_error`), and machine-readable refusal
records (:func:`refusal_record`, :func:`write_refusal`).

Pure stdlib: imported by CLI, measurement, and MLX processes without loading PyTorch.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import sys
import traceback
import urllib.parse
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "CODES",
    "OUTPUT_LAYER",
    "OUT_OF_MEMORY",
    "PACKAGE_SOURCE",
    "REFUSAL_FILE",
    "REPOSITORY",
    "ActuatorDefect",
    "ActuatorRefusal",
    "as_refusal",
    "install_command",
    "installer_command",
    "own_refusal_file",
    "plain",
    "plain_error",
    "refusal_record",
    "relay_refusal",
    "stalled_collective",
    "write_refusal",
]

CODES = (
    "out_of_memory",
    "gated_model",
    "hub_denied",
    "hub_unreachable",
    "offline_missing",
    "disk_full",
    "columns_unknown",
    "reward_needed",
    "no_chat_template",
    "export_tools_missing",
    "ollama_missing",
    "ollama_name_taken",
    "ollama_name_invalid",
    "engine_missing",
    "engine_unavailable",
    "addon_missing",
    "model_unsupported",
    "model_parts_unsupported",
    "chat_busy",
    "no_model",
    "images_unsupported",
    "images_in_compare",
    "image_unreadable",
    "no_original_model",
    "thinking_unsupported",
    "conversation_full",
    "setting_unknown",
    "steering_invalid",
    "canary_unscored",
    "budget_infeasible",
    "calibration_eval_overlap",
    "compat_conflict",
    "order_violation",
    "hardware_unsupported",
    "eval_data_missing",
    "calibration_data_missing",
    "unsupported_stage",
    "max_kld_unmet",
    "imatrix_mapping_unsupported",
    "runtime_failed",
    "service_unavailable",
    "in_use",
    "incompatible",
    "refused",
)

REPOSITORY = "https://github.com/IluvatarLabs/actuator"
PACKAGE_SOURCE = ""
OFFLINE_SET_IN = "ACTUATOR_OFFLINE_SET_IN"
REFUSAL_FILE = "ACTUATOR_REFUSAL_FILE"
SCHEMA = "actuator.refusal/v1"


def install_command(*extras: str) -> str:
    """Return the pip install line for Actuator ``extras``."""
    return f'pip install "actuator-train[{",".join(extras)}]{PACKAGE_SOURCE}"'


def installer_command(*flags: str) -> str:
    """Return the clone-and-install command line for :data:`REPOSITORY`."""
    return f"git clone {REPOSITORY} && cd actuator && sh scripts/install.sh --source ." + "".join(
        f" {flag}" for flag in flags
    )


class ActuatorRefusal(Exception):
    """Actionable operator or environment refusal (CLI exit 2, never a traceback)."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        facts: Mapping[str, Any] | None = None,
        remedies: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.facts = dict(facts or {})
        self.remedies = tuple(dict(remedy) for remedy in remedies)


class ActuatorDefect(Exception):
    """Internal invariant violation (CLI exit 3 with traceback; verdict unknown)."""


_LOOPBACK = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
_TRUE = frozenset({"1", "ON", "YES", "TRUE"})

_APPLE_OUT_OF_MEMORY = (
    "MPS backend out of memory",
    "[malloc] Unable to allocate",
    "[metal::malloc] Attempting to allocate",
    "kIOGPUCommandBufferCallbackErrorOutOfMemory",
)

_VLLM_OUT_OF_MEMORY = (
    "is less than desired GPU memory utilization",
    "No available memory for the cache blocks",
    "Error in memory profiling.",
)

OUT_OF_MEMORY = (
    (
        "This ran out of GPU memory. If something else was using the GPU, run it again once "
        "that memory is free; otherwise run it again with a smaller model (`--model`, or "
        "`model` in the recipe), the low-memory recipe (`--low-memory`; `actuator recipes` "
        "lists the keys it sets), shorter examples (`--max-length`, or `training.max_length` "
        "in the recipe) or a smaller batch (`--per-device-train-batch-size`, or "
        "`training.per_device_train_batch_size` in the recipe); if it ran out while the "
        "model was being measured, measure fewer rows at a time (`--eval-batch-size`, or "
        "`evaluation.batch_size` in the recipe)."
    ),
    (
        "This ran out of this Mac's memory. If other apps were using much of it, run it again "
        "once they are closed; otherwise run it again with a smaller model (`--model`, or "
        "`model` in the recipe), shorter examples (`--max-length`, or `training.max_length` "
        "in the recipe) or a smaller batch (`--per-device-train-batch-size`, or "
        "`training.per_device_train_batch_size` in the recipe); if it ran out while the "
        "model was being measured, measure fewer rows at a time (`--eval-batch-size`, or "
        "`evaluation.batch_size` in the recipe)."
    ),
)


def plain_error(exc: BaseException, *, subject: str | None = None) -> str | None:
    """Return one plain-English actionable sentence for known library failures, else ``None``."""
    found = _diagnosis(exc, subject)
    return None if found is None else found[1]


def as_refusal(exc: BaseException, *, subject: str | None = None) -> ActuatorRefusal | None:
    """Convert ``exc`` into a coded :class:`ActuatorRefusal` if recognized, else ``None``."""
    if isinstance(exc, ActuatorRefusal):
        return exc
    found = _diagnosis(exc, subject)
    if found is None:
        return None
    code, message, facts, remedies = found
    return ActuatorRefusal(message, code=code, facts=facts, remedies=remedies)


def refusal_record(exc: BaseException) -> dict[str, Any]:
    """Return the structured ``actuator.refusal/v1`` JSON record for ``exc``."""
    if isinstance(exc, ActuatorRefusal):
        code = exc.code or "refused"
        message = str(exc)
        facts = exc.facts
        remedies = exc.remedies
    else:
        found = _diagnosis(exc, None)
        if found is None:
            raise TypeError(
                f"{type(exc).__name__} is neither a refusal nor a failure plain_error names"
            )
        code, message, facts, remedies = found
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "code": code,
        "message": message,
        "facts": dict(facts),
        "remedies": [dict(remedy) for remedy in remedies],
    }
    said = plain(code, facts)
    if said is not None:
        record["plain"] = said
    return record


_NEEDS = {
    "merge": "Merging models",
    "heretic": "Removing refusals",
    "unsloth": "Training on the Unsloth engine",
    "documents": "Reading documents",
    "science": "Scientific verifiers",
    "vllm": "Checking a copy made for a vLLM server",
    "vllm-export": "Compressing or exporting a model for vLLM",
}

_UNSUPPORTED = {
    "no_model_type": (
        "This is not a model Actuator can use: it has no description of what kind of model it is."
    ),
    "unknown_type": "This model is newer than the libraries installed here can read.",
    "remote_code": (
        "This model loads with code of its own, which Actuator runs only for a model you "
        "train and only when you allow it."
    ),
    "no_classifier": "This model has no form that gives one score per answer, which reward training needs.",
    "no_language_model": (
        "This model has no plain language-model form (it may be a model for pictures and "
        "text together), so Actuator cannot use it for text alone."
    ),
    "bad_config": "This model's description file is damaged.",
}

_NO_MODEL = {
    "unknown_job": "There is no such run.",
    "unfinished": "This run has not finished, so there is no model to use yet.",
    "search_none": "This search chose no try whose model was saved, so there is no model to use.",
    "not_a_model": "This folder holds no model.",
}

_PLAIN_STATIC: dict[str, str] = {
    "hub_unreachable": (
        "Actuator could not reach Hugging Face to download what this needs. Check the "
        "internet connection and try again."
    ),
    "disk_full": "The disk is full. Free some space, then try again.",
    "columns_unknown": (
        "Actuator cannot tell which columns of these examples hold what. Say which column "
        "holds what, or choose other examples."
    ),
    "reward_needed": (
        "This training learns from answers it writes itself, and nothing says how to score "
        "them. Choose how answers are scored."
    ),
    "no_chat_template": (
        "This model has no chat template to lay out a conversation with: it is a base model, "
        "not a chat one. Choose a chat model."
    ),
    "ollama_missing": (
        "Ollama is not installed on this computer, so the model cannot be added to it. Save "
        "the file instead (it opens in Ollama once Ollama is installed), or install Ollama "
        "and try again."
    ),
    "images_in_compare": (
        "A picture cannot be sent while comparing with the original. Send it in a chat with "
        "one model."
    ),
    "image_unreadable": "The picture could not be read. Try another picture.",
    "no_original_model": (
        "Actuator cannot tell which model this run started from, so there is nothing to "
        "compare it with. Choose the model to compare with."
    ),
    "thinking_unsupported": "This model cannot turn its thinking on or off. Leave thinking as it is.",
    "conversation_full": "This conversation is longer than the model can read at once. Start a new chat.",
    "steering_invalid": (
        "The steering settings could not be used as given. Check the preset, prompt files, "
        "strength, and layers, and try again."
    ),
    "canary_unscored": (
        "The requested check cannot run while evaluation is turned off or set to a mode that "
        "does not score it. Use the default check or leave that option off."
    ),
    "budget_infeasible": (
        "This model does not fit inside the requested memory budget with the chosen context "
        "and KV cache settings. Reduce the context length, quantize the KV cache, or choose "
        "a smaller model."
    ),
    "calibration_eval_overlap": (
        "Calibration data and evaluation data overlap. Choose separate datasets so "
        "quantization quality is judged on unseen examples."
    ),
    "compat_conflict": (
        "Two requested compression or export settings conflict with each other. Adjust the "
        "conflicting setting and try again."
    ),
    "order_violation": (
        "These pipeline stages are in an incompatible order. Reorder the stages so each "
        "stage receives the artifact format it expects."
    ),
    "eval_data_missing": (
        "Quantized evaluation needs unseen examples to compare against the full-size model. "
        "Provide a separate evaluation dataset or evaluate a training run that held examples "
        "back."
    ),
    "calibration_data_missing": (
        "This compression method needs calibration examples, and none were supplied. Provide "
        "a calibration dataset or target a training run with local rows."
    ),
    "unsupported_stage": "This pipeline stage is not available in this release.",
    "max_kld_unmet": (
        "No quantized tier met the requested KL divergence ceiling. Raise the ceiling or "
        "export the model unquantized."
    ),
    "imatrix_mapping_unsupported": (
        "This model's layers could not be mapped cleanly for assistant-masked importance "
        "calibration. Use assistant-dense calibration instead."
    ),
    "service_unavailable": (
        "A required external service is not reachable at the configured URL. Start the "
        "service or pass the reachable endpoint URL and try again."
    ),
    "in_use": (
        "This run is still in use by another run or job that depends on its files. Remove or "
        "finish the dependent run first, then try again."
    ),
}

_ENGINE_BLOCK_PLAIN: dict[str, str] = {
    "export-mlx": "Exporting to MLX requires a Mac with Apple silicon. Export to GGUF or vLLM instead.",
    "export-torchao": (
        "Exporting to TorchAO requires a Linux x86_64 computer. Export to GGUF or MLX instead."
    ),
    "draft-head": (
        "Training a speculative draft head requires a Linux computer with an NVIDIA graphics card."
    ),
}


def _gib(value: Any) -> str:
    return f"{float(value):.1f}".removesuffix(".0")


def _plain_oom(facts: Mapping[str, Any]) -> str:
    if facts.get("during") == "chat":
        where = "this Mac's memory" if facts.get("device") == "mps" else "graphics card memory"
        return (
            f"Answering ran out of {where}. Start a new chat, or lower the longest answer in "
            "Chat Settings, then try again."
        )
    need = facts.get("need_gib")
    if "gpu_free_gib" in facts:
        return (
            f"Measuring the model before and after training needs about {_gib(need)} GiB, "
            "more than the graphics cards and this computer's memory can hold together. "
            "Choose a smaller model."
        )
    if "host_gib" in facts:
        return (
            "This run would hold the whole model in this computer's memory, about "
            f"{_gib(need)} GiB, more than its {_gib(facts['host_gib'])} GiB. Choose a smaller "
            "model."
        )
    if "memory_gib" in facts:
        return (
            f"By the memory estimate this needs at least {_gib(need)} GiB, more than the "
            f"{_gib(facts['memory_gib'])} GiB of memory this Mac lets its graphics use. "
            "Choose a smaller model."
        )
    if "gpu_gib" in facts:
        if need is None:
            return (
                "By the memory estimate this does not fit the graphics cards' memory, even "
                "with the model shared between them. Choose a smaller model."
            )
        return (
            f"By the memory estimate this needs {_gib(need)} GiB of graphics card memory, and "
            f"the card has {_gib(facts['gpu_gib'])} GiB. Choose a smaller model."
        )
    if facts.get("device") == "mps":
        return (
            "Training ran out of this Mac's memory. If other apps were using much of it, try "
            "again once they are closed; otherwise choose a smaller model, shorter examples "
            "or fewer examples at a time."
        )
    return (
        "Training ran out of graphics card memory. If something else was using the card, try "
        "again once it is free; otherwise choose a smaller model, shorter examples or fewer "
        "examples at a time, or use Low Memory."
    )


def _plain_export_tools(facts: Mapping[str, Any]) -> str:
    if facts.get("tool") == "llm-compressor":
        return "Quantizing for vLLM needs an add-on that is not installed on this computer yet."
    if facts.get("published") is False:
        return (
            "Actuator cannot fetch the tools that make a model file for Ollama and other "
            "apps on this kind of computer yet: make that file on Linux or an Apple Silicon "
            "Mac (on Windows, in WSL)."
        )
    if facts.get("error"):
        return (
            "Actuator could not download the tools that make a model file for Ollama and "
            "other apps. Check the internet connection and try again."
        )
    if facts.get("offline"):
        return (
            "The tools that make a model file for Ollama and other apps are downloaded the "
            "first time one is made, and Actuator is offline. Connect to the internet, turn "
            "offline mode off, and try again."
        )
    return (
        "This needs the export tools that come with the Training Engine, which are not "
        "installed on this computer yet."
    )


def _plain_engine_unavailable(facts: Mapping[str, Any]) -> str:
    if facts.get("engine") == "mlx" or (
        facts.get("block") == "train" and facts.get("quantization") == "affine4"
    ):
        return (
            "The Mac engine trains only on a Mac with Apple silicon. Train on Actuator's own "
            "engine instead."
        )
    if facts.get("block") or facts.get("compat_state"):
        block = str(facts.get("block") or "")
        if block in _ENGINE_BLOCK_PLAIN:
            return _ENGINE_BLOCK_PLAIN[block]
        if block == "train" and facts.get("scheme"):
            return (
                "Quantization-aware training with this scheme requires a Linux x86_64 "
                "computer with a supported NVIDIA graphics card."
            )
        return "This operation is not supported on this computer's hardware or operating system."
    return (
        "The Unsloth engine trains only on an NVIDIA graphics card, and this computer has "
        "none. Train on Actuator's own engine instead."
    )


def _plain_model_parts(facts: Mapping[str, Any]) -> str:
    spec = str(facts.get("model") or "").split("@")[0].rstrip("/\\")
    local = spec.startswith(("/", "~", ".", "\\")) or ":" in spec or "\\" in spec
    name = spec.replace("\\", "/").rsplit("/", 1)[-1] if local else spec
    kinds = [
        {"vision": "picture", "audio": "sound"}.get(str(p), str(p))
        for p in facts.get("parts") or ()
    ]
    return (
        f"{name or 'This model'} has {' and '.join(kinds) or 'other'} parts as well as its "
        "language model, and on a Mac Actuator trains the language model alone, so the "
        "trained model could not be judged or exported. Choose a text model, or train this "
        "one on a computer with an NVIDIA graphics card. The model was not downloaded."
    )


def _plain_hub_or_ollama(code: str, facts: Mapping[str, Any]) -> str | None:
    if code == "gated_model":
        return (
            f"Hugging Face keeps {facts.get('repo_id') or 'this model'} gated. Ask for access "
            "on its page there, then sign in to Hugging Face and try again."
        )
    if code == "hub_denied":
        return (
            f"Hugging Face would not give access to {facts.get('repo_id') or 'this model'}: "
            "it is private or gated, or its name is wrong. Check the name, or ask for access "
            "on its page and sign in to Hugging Face."
        )
    if code == "offline_missing":
        if facts.get("set_in") == "Settings":
            return (
                "Offline is on in Settings, and something this needs is not downloaded yet. "
                "Connect to the internet, turn Offline off in Settings, and try again."
            )
        return (
            "Actuator was started offline, and something this needs is not downloaded yet. "
            "Connect to the internet and start Actuator again without offline mode."
        )
    if code == "ollama_name_taken":
        names = [str(name) for name in facts.get("names") or ()]
        named = f"a model named {', '.join(names)}" if names else "a model of that name"
        return (
            f"Ollama already has {named}, so nothing was added to it. Choose another name, or "
            f"choose to replace {'that model' if len(names) <= 1 else 'those models'}."
        )
    if code == "ollama_name_invalid":
        name = facts.get("name")
        return (
            f"Ollama does not take the name {name if name else 'given'}: a name is letters, "
            "digits, _, - and ., starting with a letter, a digit or _, at most 80 "
            "characters. Choose another name."
        )
    if code == "setting_unknown":
        names = [str(name) for name in facts.get("settings") or ()]
        named = (
            f"the setting {names[0]}"
            if len(names) == 1
            else (f"the settings {', '.join(names[:-1])} and {names[-1]}" if names else "a setting")
        )
        return (
            f"Nothing was started: the request held {named}, which this kind of job does not "
            "take, and a setting is never dropped without a word."
        )
    return None


def _plain_runtime_or_addon(code: str, facts: Mapping[str, Any]) -> str | None:
    if code == "engine_missing":
        if facts.get("runtime") == "vllm":
            return (
                "Checking a copy made for a vLLM server needs vLLM, which is not installed "
                "on this computer yet."
            )
        if facts.get("part"):
            return (
                "Part of the Training Engine that this needs is not installed on this computer yet."
            )
        return (
            f"The Training Engine for {facts.get('for') or 'this computer'} is not installed yet."
        )
    if code == "addon_missing":
        if facts.get("addon") == "engine":
            return (
                "Part of the Training Engine that this needs is not installed on this computer yet."
            )
        doing = _NEEDS.get(str(facts.get("addon")), "This")
        return (
            f"{doing} needs its add-on installed again for this version of Actuator."
            if facts.get("again")
            else f"{doing} needs an add-on that is not installed on this computer yet."
        )
    if code == "model_unsupported":
        return (
            f"{_UNSUPPORTED.get(str(facts.get('cause')), 'Actuator cannot use this model here.')}"
            " Choose another model."
        )
    if code == "chat_busy":
        return (
            "Actuator is stopping. Start it again to chat."
            if facts.get("stopping")
            else (
                "Chat waits while a run or an export is using this computer. Chat again when "
                "it ends."
            )
        )
    if code == "no_model":
        return _NO_MODEL.get(str(facts.get("why")), "This run kept no model to use.")
    if code == "images_unsupported":
        if facts.get("block") or facts.get("compat_state"):
            return (
                "This model includes a vision or multimodal processor, which this text-only "
                "export format does not carry. Serve the merged checkpoint in transformers "
                "or export its LoRA adapter instead."
            )
        return "This chat reads text only, so it cannot be shown a picture."
    if code == "hardware_unsupported":
        if facts.get("backend") == "vllm":
            return (
                "The vLLM rollout backend requires an NVIDIA graphics card, which this "
                "computer does not have. Switch Rollout backend to Auto, MLX, or PyTorch."
            )
        if facts.get("backend") == "mlx":
            return (
                "The MLX rollout backend requires an Apple Silicon Mac. Switch Rollout "
                "backend to Auto, vLLM, or PyTorch."
            )
        return "This computer's hardware does not support the requested format or precision."
    if code == "runtime_failed":
        runtime = str(facts.get("runtime") or "").strip()
        named = f" ({runtime})" if runtime else ""
        return (
            f"The evaluation runtime{named} failed or produced invalid numbers while checking "
            "this model. Check the run log or try another export setting."
        )
    return None


def plain(code: str, facts: Mapping[str, Any]) -> str | None:
    """Return one app-friendly plain sentence for a coded refusal, or ``None`` for ``refused``."""
    if code in _PLAIN_STATIC:
        return _PLAIN_STATIC[code]
    if code == "incompatible":
        said = facts.get("plain")
        return said if isinstance(said, str) and said else None
    if code == "out_of_memory":
        return _plain_oom(facts)
    if code == "export_tools_missing":
        return _plain_export_tools(facts)
    if code == "engine_unavailable":
        return _plain_engine_unavailable(facts)
    if code == "model_parts_unsupported":
        return _plain_model_parts(facts)
    return _plain_hub_or_ollama(code, facts) or _plain_runtime_or_addon(code, facts)


_OWNED: list[str] = []
_CHILD = ".child"


def own_refusal_file() -> None:
    """Claim :data:`REFUSAL_FILE` for this process and direct child processes to ``<file>.child``."""
    path = os.environ.get(REFUSAL_FILE)
    if _OWNED and path == _OWNED[0] + _CHILD:
        return
    _OWNED.clear()
    if not path:
        return
    for left in (path, path + _CHILD):
        try:
            os.unlink(left)
        except FileNotFoundError:
            pass
        except OSError as problem:
            print(
                f"actuator: could not remove {left}, a record left from before "
                f"({problem.strerror or problem}); it does not say why this command ends.",
                file=sys.stderr,
            )
    _OWNED.append(path)
    os.environ[REFUSAL_FILE] = path + _CHILD


def relay_refusal() -> None:
    """Promote ``<file>.child`` to this process's refusal record when a child refused."""
    if _OWNED and os.path.exists(_OWNED[0] + _CHILD):
        os.replace(_OWNED[0] + _CHILD, _OWNED[0])


def write_refusal(exc: BaseException) -> None:
    """Atomically write :func:`refusal_record` to the active refusal file, if configured."""
    path = _OWNED[0] if _OWNED else os.environ.get(REFUSAL_FILE)
    if not path:
        return
    staged = f"{path}.{os.getpid()}.tmp"
    try:
        with open(staged, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(refusal_record(exc), indent=2) + "\n")
        os.replace(staged, path)
    except OSError as problem:
        print(
            f"actuator: could not write the refusal's record to {path} "
            f"({problem.strerror or problem}); the refusal above stands.",
            file=sys.stderr,
        )


def _diagnose_hub_or_net(
    chain: list[BaseException], subject: str | None
) -> tuple[str, str, dict[str, Any], tuple[dict[str, Any], ...]] | None:
    hub = "huggingface_hub.errors"
    login = ({"command": "hf auth login"},)
    invalid = _first(chain, _loaded(hub, "HFValidationError"))
    if invalid is not None:
        rule = str(invalid).removesuffix(" Use `repo_type` argument if needed.")
        return (
            "refused",
            (
                "The Hugging Face Hub's own check refuses this name, and no folder on this "
                f'computer has it: "{rule}" Give a folder\'s full path, or the name the Hub '
                "shows (owner/name, optionally @revision)."
            ),
            {},
            (),
        )
    gated = _first(chain, _loaded(hub, "GatedRepoError"))
    if gated is not None:
        repo = getattr(gated, "repo_id", None)
        return (
            "gated_model",
            (
                f"The Hugging Face Hub keeps {repo or subject or 'the model'} gated: request "
                "access on its page there, then run `hf auth login`, and run again."
            ),
            {"repo_id": repo} if repo else {},
            login,
        )
    refused = _first(chain, _loaded(hub, "RepositoryNotFoundError")) or next(
        (
            e
            for e in chain
            if isinstance(e, _loaded(hub, "HfHubHTTPError"))
            and getattr(getattr(e, "response", None), "status_code", None) in (401, 403)
        ),
        None,
    )
    if refused is not None:
        repo = getattr(refused, "repo_id", None)
        return (
            "hub_denied",
            (
                "The Hugging Face Hub would not give access to "
                f"{repo or subject or 'the model'}: it is private or gated, or its name is "
                "wrong. Check the name; if it is private or gated, request access on its "
                "page on the Hub, then run `hf auth login`, and run again."
            ),
            {"repo_id": repo} if repo else {},
            login,
        )
    unreachable = _loaded(hub, "OfflineModeIsEnabled", "LocalEntryNotFoundError")
    transport = (
        *_loaded("httpx", "TransportError"),
        *_loaded("requests.exceptions", "ConnectionError", "Timeout"),
    )
    if any(
        isinstance(e, unreachable)
        or (isinstance(e, transport) and not _local(e))
        or _xet_cut(e)
        or (type(e) is ConnectionError and str(e).startswith("Couldn't reach "))
        for e in chain
    ):
        which = "HF_HUB_OFFLINE" if os.environ.get("HF_HUB_OFFLINE") else "TRANSFORMERS_OFFLINE"
        if which == "HF_HUB_OFFLINE" and os.environ.get(OFFLINE_SET_IN) == "Settings":
            return (
                "offline_missing",
                (
                    "Offline is on (Settings › Offline), and something this run needs is not "
                    "downloaded on this computer. Connect to the internet, turn off Settings "
                    "› Offline, and run again."
                ),
                {"variable": which, "set_in": "Settings"},
                (),
            )
        if os.environ.get(which, "").upper() in _TRUE:
            return (
                "offline_missing",
                (
                    f"Offline mode is on ({which}), and something this run needs is not "
                    f"downloaded on this computer. Connect to the internet, unset {which}, "
                    "and run again."
                ),
                {"variable": which},
                (),
            )
        return (
            "hub_unreachable",
            (
                "Actuator could not reach the Hugging Face Hub to download what this run "
                "needs. Check the internet connection and run again; if the model and data "
                "are already downloaded, set HF_HUB_OFFLINE=1 to run without a connection."
            ),
            {},
            (),
        )
    return None


def _diagnosis(
    exc: BaseException, subject: str | None
) -> tuple[str, str, dict[str, Any], tuple[dict[str, Any], ...]] | None:
    """Return ``(code, sentence, facts, remedies)`` for a known fixable failure, else ``None``."""
    chain = _causes(exc)
    cuda = _loaded("torch", "OutOfMemoryError")
    if any(
        isinstance(e, cuda)
        or (
            isinstance(e, (ValueError, AssertionError))
            and any(t in str(e) for t in _VLLM_OUT_OF_MEMORY)
        )
        for e in chain
    ):
        return (
            "out_of_memory",
            OUT_OF_MEMORY[0],
            {"device": "cuda"},
            ({"choose": "model"}, {"recipe": "low-memory"}),
        )
    if any(
        isinstance(e, RuntimeError) and any(t in str(e) for t in _APPLE_OUT_OF_MEMORY)
        for e in chain
    ):
        return ("out_of_memory", OUT_OF_MEMORY[1], {"device": "mps"}, ({"choose": "model"},))
    hub_hit = _diagnose_hub_or_net(chain, subject)
    if hub_hit is not None:
        return hub_hit
    full = next((e for e in chain if _disk_full(e)), None)
    if full is not None:
        written = getattr(full, "filename", None)
        where = f" (writing {written})" if written else ""
        return (
            "disk_full",
            (
                f"The disk is full{where}. Free some space, or move what fills it to a larger "
                "disk: downloaded models are kept under HF_HOME, and each run writes its "
                "trained model into its own report directory (--out). Then run again."
            ),
            {"file": str(written)} if written else {},
            (),
        )
    too_old = next((a for e in chain if (a := _flashinfer_cuda(e)) is not None), None)
    if (too_old) is not None:
        needs, ver, found = too_old
        return (
            "refused",
            (
                f"FlashInfer, whose kernels vLLM runs this model with, says {needs}, and the "
                f"CUDA it found is {ver}, from {found}. Set CUDA_HOME to the folder of a CUDA "
                "toolkit that meets this (the folder that holds its bin/nvcc), then run "
                "again."
            ),
            {"variable": "CUDA_HOME"},
            (),
        )
    if any(_vllm_rows(e) for e in chain):
        return (
            "refused",
            (
                "vLLM cannot be given the token rows this run's LoRA trains: its copy of the "
                "model has no place for them. Switch vLLM off (`--no-use-vllm`, or "
                "`training.use_vllm: false` in the recipe), or remove "
                "`lora_args.trainable_token_indices`, then run again."
            ),
            {},
            (),
        )
    refusal = next((s for e in chain if (s := _adapter_refused(e)) is not None), None)
    if (refusal) is not None:
        return "refused", refusal, {}, ()
    unread = next((s for e in chain if (s := _unreadable(e, subject)) is not None), None)
    if (unread) is not None:
        return "model_unsupported", unread[0], {"cause": unread[1]}, ({"choose": "model"},)
    if any(type(e) is RuntimeError and "Failed to find C compiler" in str(e) for e in chain):
        return "refused", _NO_COMPILER, {}, ()
    return None


_NO_COMPILER = (
    "Triton, which builds kernels this model runs on the GPU, needs a C compiler and found none (gcc "
    "or clang). Install one (`sudo apt install gcc` on Debian and Ubuntu, `sudo dnf install gcc` on "
    "Fedora), then run again."
)

_NCCL_TIMEOUT = re.compile(
    r"Watchdog caught collective operation timeout: WorkNCCL\(SeqNum=\d+, OpType=(?P<op>\w+)"
    r"[^)]*Timeout\(ms\)=(?P<limit>\d+)\) ran for (?P<ran>\d+) milliseconds before timing out"
)


def stalled_collective(text: str, log: str | None = None) -> str | None:
    """Return a plain diagnosis when multi-GPU output contains an NCCL collective timeout."""
    found = _NCCL_TIMEOUT.search(text)
    if found is None:
        return None
    seconds = int(found.group("limit")) // 1000
    waited = f"{seconds // 60} minutes" if seconds >= 120 else f"{seconds} seconds"
    where = f"in the run's log ({log})" if log else "above"
    return (
        f"The run on several GPUs stopped: one GPU's process waited {waited} for the others at "
        f"a step they take together ({found.group('op')}) and gave up, so another process had "
        f"stalled or failed first; what that one printed is {where}, before this report. If it "
        f"was busy rather than stuck (a long save, or a long step on one GPU), "
        f"let the processes wait longer: set ddp_timeout, in seconds, under trainer_args in the "
        f"recipe (`--trainer-args '{{\"ddp_timeout\": 3600}}'`; this run waited {seconds}), then "
        f"run again."
    )


_RUST_DISK_FULL = f"(os error {errno.ENOSPC})"
_XET_TRANSPORT = ("error sending request", "request or response body error")


def _xet_cut(error: BaseException) -> bool:
    return (
        type(error) is RuntimeError
        and "hf_xet" in sys.modules
        and any(t in str(error) for t in _XET_TRANSPORT)
    )


def _disk_full(error: BaseException) -> bool:
    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return True
    saved = _loaded("safetensors", "SafetensorError")
    written = isinstance(error, saved) or (type(error) is RuntimeError and "hf_xet" in sys.modules)
    return written and _RUST_DISK_FULL in str(error)


_FLASHINFER_NO_CARD = (
    "FlashInfer requires GPUs with sm75 or higher",
    "No supported CUDA architectures found for major versions",
)


def _flashinfer_cuda(error: BaseException) -> tuple[str, str, str] | None:
    context = sys.modules.get("flashinfer.compilation_context")
    cuda = sys.modules.get("flashinfer.jit.cpp_ext")
    torch = sys.modules.get("torch")
    if (
        type(error) is not RuntimeError
        or not any(t in str(error) for t in _FLASHINFER_NO_CARD)
        or context is None
        or cuda is None
        or torch is None
        or "FLASHINFER_CUDA_ARCH_LIST" in os.environ
    ):
        return None
    try:
        version = cuda.get_cuda_version()
        nvcc = os.path.join(cuda.get_cuda_path(), "bin/nvcc")
        for device in range(torch.cuda.device_count()):
            gpu = torch.cuda.get_device_capability(device)
            try:
                context.CompilationContext._normalize_cuda_arch(*gpu)
            except RuntimeError as refusal:
                return (
                    str(refusal),
                    str(version),
                    (nvcc if os.path.exists(nvcc) else "PyTorch's own build"),
                )
    except (RuntimeError, OSError, AttributeError, ValueError) as exc:
        logger.debug("FlashInfer CUDA diagnostic probe failed: %s", exc)
        return None
    return None


def _vllm_rows(error: BaseException) -> bool:
    return (
        type(error) is ValueError
        and "vllm" in sys.modules
        and "There is no module or parameter named" in str(error)
        and "token_adapter" in str(error)
    )


OUTPUT_LAYER = (
    "LoRA cannot train the output layer (`lm_head` on most models) beside {beside}. Leave the "
    "layer, and the input embeddings where they share its weight, out of `--lora-targets` "
    "(`lora.targets` in the recipe) and `lora_args.target_parameters`; or, where they do not "
    "share it, {way}. Then run again."
)

_ADAPTER_REFUSALS = {
    (
        "`loss_type='chunked_nll'` is not supported when `lm_head` is wrapped by a PEFT adapter"
    ): OUTPUT_LAYER.format(
        beside="SFT's `loss_type: chunked_nll`, its default",
        way="choose `loss_type: nll` (`--trainer-args`, or `trainer_args` in the recipe)",
    ),
    "`use_liger_kernel=True` is incompatible with applying a PEFT adapter to `lm_head`": OUTPUT_LAYER.format(
        beside="`use_liger_kernel`",
        way=(
            "switch that off (`--no-use-liger-kernel`, or `training.use_liger_kernel: false` "
            "in the recipe)"
        ),
    ),
    "`cast_lm_head_to_fp32=True` is not supported when the lm_head carries a PEFT adapter": OUTPUT_LAYER.format(
        beside="`cast_lm_head_to_fp32`",
        way="take that out of `--trainer-args` (`trainer_args` in the recipe)",
    ),
}


def _adapter_refused(error: BaseException) -> str | None:
    if type(error) is not ValueError or "trl" not in sys.modules:
        return None
    return next((said for text, said in _ADAPTER_REFUSALS.items() if text in str(error)), None)


_UNREADABLE = {
    "Should have a `model_type` key in its config.json": (
        "no_model_type",
        (
            "{model} is not a model transformers can load: it holds no config.json, or one "
            "that names no model_type (a repository of GGUF files or a diffusers model, for "
            "one). Name the original model instead."
        ),
    ),
    "but Transformers does not recognize this architecture": (
        "unknown_type",
        (
            "transformers {version} does not know `{word}`, the model type of {model}: the "
            "model may be newer than that version. Choose another model."
        ),
    ),
    "must be executed to correctly load the model": (
        "remote_code",
        (
            "{model} loads with code of its own. Actuator runs such code only for the model "
            "it trains, on any engine but mlx, and only where `--model-args` (`model_args` "
            "in the recipe) sets `trust_remote_code: true`. Read that code before you allow "
            "it, or choose another model."
        ),
    ),
    "for this kind of AutoModel: RewardModel": (
        "no_classifier",
        (
            "transformers has no classifier of its own for {model}, and a reward model's own "
            "code is not used. Choose another model."
        ),
    ),
    "for this kind of AutoModel": (
        "no_language_model",
        "transformers has no language model class of its own for {model}. Choose another model.",
    ),
    "is not a valid JSON file": (
        "bad_config",
        "{model}'s config file is not valid JSON. Fix it or choose another model.",
    ),
}


def _unreadable(error: BaseException, subject: str | None) -> tuple[str, str] | None:
    transformers = sys.modules.get("transformers")
    text = str(error)
    text = text if type(error) in (ValueError, OSError) else ""
    found = next((val for part, val in _UNREADABLE.items() if part in text), None)
    if transformers is None or found is None:
        return None
    cause, said = found
    frames = [frame.f_locals for frame, _ in traceback.walk_tb(error.__traceback__)]
    given = ("pretrained_model_name_or_path", "path_or_repo_id")
    model = subject or next(
        (str(f[key]) for f in frames for key in given if key in f), "this model"
    )
    word = (text + "``").split("`")[1]
    return said.format(model=model, version=transformers.__version__, word=word), cause


def _causes(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and all(current is not seen for seen in chain):
        chain.append(current)
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return chain


def _loaded(module: str, *names: str) -> tuple[type, ...]:
    found = sys.modules.get(module)
    classes = (getattr(found, name, None) for name in names) if found is not None else ()
    return tuple(c for c in classes if isinstance(c, type))


def _first(chain: list[BaseException], classes: tuple[type, ...]) -> BaseException | None:
    return next((e for e in chain if isinstance(e, classes)), None)


def _local(error: BaseException) -> bool:
    try:
        url = str(error.request.url)
    except (AttributeError, RuntimeError):
        return False
    return urllib.parse.urlsplit(url).hostname in _LOOPBACK
