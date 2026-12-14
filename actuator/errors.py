"""Structured exception markers (:class:`ActuatorRefusal` vs :class:`ActuatorDefect`),
plain-English library failure messages (:func:`plain_error`), and machine-readable refusal
records (:func:`refusal_record`, :func:`write_refusal`).

**Stdlib only.** ``actuator/cli/_main.py``, the measurement process, and MLX child processes
import this module without pulling in PyTorch or any trainer dependency.

**Refusal vs defect.** The CLI maps :class:`ActuatorRefusal` to exit code 2 (actionable user
or environment error) and any unmarked exception or :class:`ActuatorDefect` to exit code 3
(internal defect with traceback). Refusal membership is declared explicitly at raise sites
rather than guessed from builtin exception types.

**Structured refusal records.** Each refusal may carry a stable ``code`` from :data:`CODES`,
structured ``facts``, and machine-actionable ``remedies`` (``{"recipe": NAME}``,
``{"set": {KEY: VALUE}}``, ``{"choose": "model" | "data" | "reward"}``, ``{"command": "..."}``,
or ``{"addon": NAME}`` for ``POST /v0/addons/NAME/install``). :func:`write_refusal` writes this
JSON record to :data:`REFUSAL_FILE` when set so the Studio UI and scripts can act on refusals
without parsing terminal prose.
"""

from __future__ import annotations

import errno
import json
import os
import re
import sys
import traceback
import urllib.parse
from collections.abc import Iterable, Mapping
from typing import Any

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
"""Every code a refusal's record carries, one per cause: the GPU or this Mac out of memory, a
gated model, the Hub refusing access (private, gated or a wrong name), the Hub out of reach,
offline mode with something not downloaded, a full disk, rows whose columns name no format
Actuator reads, prompt-only rows with nothing to score their answers, a model with no chat
template, the export's tools not installed, Ollama not installed, a name Ollama already has, a
name Ollama does not take, the training engine (or a part of it) not installed, an engine that cannot run on this computer at all, an add-on not installed,
a model that cannot train or answer as asked (one transformers has no class of the kind for, or
cannot read), a model with vision or audio parts for the Mac engine, which trains the language
model alone; and chat's own: a job running (chat waits for it), no model to chat with (none saved,
or the run unfinished), a picture for a model that reads text only, a picture in a side-by-side
compare, a picture that cannot be read, no original model recorded to compare with, a thinking
switch the template lacks, a conversation that fills the model's context; a job request holding a
setting its kind does not take; settings that cannot work together (``incompatible``, whose
``plain`` fact is the sentence); ``refused`` for any other."""

REPOSITORY = "https://github.com/IluvatarLabs/actuator"
"""Actuator's public source; its installer (``scripts/install.sh``) installs from a clone."""

PACKAGE_SOURCE = ""
"""Where pip fetches Actuator from in every install line Actuator prints (:func:`install_command`),
as the README's install line has it. Empty because the package is published on PyPI."""


def install_command(*extras: str) -> str:
    """The pip line that adds Actuator's ``extras`` here, in the README's form
    (:data:`PACKAGE_SOURCE`): ``pip install "actuator-train[trl]"``."""
    return f'pip install "actuator-train[{",".join(extras)}]{PACKAGE_SOURCE}"'


def installer_command(*flags: str) -> str:
    """The installer's line, from a fresh clone of :data:`REPOSITORY`, that makes an Actuator
    environment (``actuator/actuator-env``) with what ``flags`` add."""
    return (
        f"git clone {REPOSITORY} && cd actuator && sh scripts/install.sh --source ."
        + "".join(f" {flag}" for flag in flags)
    )


OFFLINE_SET_IN = "ACTUATOR_OFFLINE_SET_IN"
"""The environment variable ``actuator serve`` sets to ``Settings`` beside ``HF_HUB_OFFLINE`` when
the person turned Offline on in its Settings, so the refusal for want of a download says where to
turn it off."""

REFUSAL_FILE = "ACTUATOR_REFUSAL_FILE"
"""The environment variable naming the file the CLI writes a refusal's record to
(:func:`write_refusal`); unset, nothing is written."""

SCHEMA = "actuator.refusal/v1"


class ActuatorRefusal(Exception):
    """Actuator declined, and the operator can act on it.

    A malformed recipe, a capability the backend does not declare, a report
    directory that already holds a record, a probe pack whose bytes do not match
    its manifest. Rendered as one line naming the recipe key that caused it, exit
    ``2``, never a traceback.

    The test of membership is not "is this an error we anticipated" but **"is
    there something the operator can do about it"**. A message that says the
    compiler and the builder disagree fails that test no matter how carefully it
    is written, and belongs to :class:`ActuatorDefect`.

    ``code`` (one of :data:`CODES`; ``None`` is ``refused``), ``facts`` (what the message
    names, as JSON values) and ``remedies`` (the module's remedy objects) are declared at the
    raise site, as membership is, and read by :func:`refusal_record`; the message is unchanged
    by them.
    """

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
    """Actuator is broken, and this run's verdict is unknown.

    Raised where a guard upstream should already have made the condition
    impossible — so reaching it means two layers of this codebase disagree with
    each other. The operator is not the audience; they cannot fix it and must not
    be told their recipe was refused.

    Exit ``3`` exactly (``4`` is a completed-but-indeterminate workflow, not a
    defect), and the **traceback is printed**, because that is the only output
    that helps the person who can fix it. Anything not marked as either kind is
    treated as a defect: an unclassified exception is a defect by definition,
    since nothing has claimed the operator could act on it.
    """


_LOOPBACK = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
_TRUE = frozenset({"1", "ON", "YES", "TRUE"})
"""huggingface_hub's ``ENV_VARS_TRUE_VALUES`` (``constants.py:12``, 1.27.0)."""

_APPLE_OUT_OF_MEMORY = (
    "MPS backend out of memory",  # torch's MPS allocator, a plain RuntimeError (MPSAllocator.mm)
    "[malloc] Unable to allocate",  # mlx 0.32.4 backend/metal/allocator.cpp:156
    "[metal::malloc] Attempting to allocate",  # the same file, :116-120: one buffer too large
    # mlx's command-buffer failure (backend/metal/device.cpp:566) with Metal's out-of-memory
    # description, as mlx-lm users report it (ml-explore/mlx-lm issues 854, 1047, 1390).
    "kIOGPUCommandBufferCallbackErrorOutOfMemory",
)

_VLLM_OUT_OF_MEMORY = (
    # vllm 0.30.0+ v1/worker/utils.py:544 (request_memory): free VRAM < gpu_memory_utilization
    "is less than desired GPU memory utilization",
    # vllm 0.30.0+ v1/core/kv_cache_planning.py:57 (_check_enough_kv_cache_memory)
    "No available memory for the cache blocks",
    # vllm 0.33.0+ v1/worker/gpu_worker.py:732 (determine_available_memory): shared-GPU race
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
"""The sentences :func:`plain_error` gives for a GPU (CUDA) and for a Mac out of memory, in that
order: a launched training stage records the sentence alone (``pipeline.REFUSED_FILE``), and the
command that launched it reads the refusal's cause from it (``cli/_main``). Run again as it was,
a run ends the same way unless the memory something else held is free: a resume replays the
same settings and data order, which is why the lines after it (``cli/_main``'s ``Kept`` and
``Next``) say to resume once more memory is free and to train again with less where it runs out
again."""


def plain_error(exc: BaseException, *, subject: str | None = None) -> str | None:
    """One plain sentence with the next action for a failure the user can fix, or ``None``,
    which keeps the crash path.

    Out of memory, a gated or private model, the network, a full disk, a CUDA too old for
    FlashInfer, token rows vLLM has no place for, LoRA on an output layer TRL refuses it on, a model
    transformers cannot read, no C compiler for Triton: each
    matched by its library's own class or its own fixed text, on the exception and what it was
    raised from (transformers re-raises the Hub's errors as ``OSError(...) from e``,
    ``utils/hub.py:466-531``, 5.15.0). A class is read
    from ``sys.modules``, never imported: one whose module is not loaded cannot have been raised
    in this process, and this module stays stdlib only. One sentence for every caller
    (``actuator train`` and ``run``, the stock measurement process, the mlx engine's child
    processes, the web app's jobs), so each setting is named both ways: the ``actuator train``
    flag first, then its recipe key, which every caller can set (each flag checked against
    ``actuator train --help``).

    ``subject`` is what the caller was fetching ("the dataset owner/name", "the model
    owner/name@revision"), named where the library cannot name the repository: huggingface_hub
    fills an error's ``repo_id`` only from its ``/api/`` routes, not from a file's ``resolve``
    route, where a gated file and a missing repository first answer. Without either, the
    sentence says "the model"."""
    found = _diagnosis(exc, subject)
    return None if found is None else found[1]


def as_refusal(exc: BaseException, *, subject: str | None = None) -> ActuatorRefusal | None:
    """The refusal for a failure :func:`plain_error` names, carrying the code, facts and remedies
    of the same mapping, so a caller that raises it in place of the failure (the web app's routes)
    keeps what :func:`refusal_record` would have written; an :class:`ActuatorRefusal` is itself;
    ``None`` for anything else, which keeps the crash path."""
    if isinstance(exc, ActuatorRefusal):
        return exc
    found = _diagnosis(exc, subject)
    if found is None:
        return None
    code, message, facts, remedies = found
    return ActuatorRefusal(message, code=code, facts=facts, remedies=remedies)


def refusal_record(exc: BaseException) -> dict[str, Any]:
    """The refusal's record, ``{"schema": "actuator.refusal/v1", "code", "message", "facts",
    "remedies", "plain"}`` (``plain``, :func:`plain`'s sentence, on every coded refusal; absent on
    ``refused``, whose ``message`` is all there is): for an :class:`ActuatorRefusal`, its own message and what its raise site
    declared (``refused`` where it declared no code); for a failure :func:`plain_error` names,
    that sentence with the code, facts and remedies of the same mapping. Anything else has no
    plain sentence, so no record: :class:`TypeError`, a caller's defect."""
    if isinstance(exc, ActuatorRefusal):
        code, message, facts, remedies = exc.code or "refused", str(exc), exc.facts, exc.remedies
    else:
        found = _diagnosis(exc, None)
        if found is None:
            raise TypeError(
                f"{type(exc).__name__} is neither a refusal nor a failure plain_error names"
            )
        code, message, facts, remedies = found
    record = {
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
"""What each add-on a refusal names (``addon_missing``'s ``addon`` fact) makes possible, in words."""

_UNSUPPORTED = {
    "no_model_type": "This is not a model Actuator can use: it has no description of what kind "
    "of model it is.",
    "unknown_type": "This model is newer than the libraries installed here can read.",
    "remote_code": "This model loads with code of its own, which Actuator runs only for a model "
    "you train and only when you allow it.",
    "no_classifier": "This model has no form that gives one score per answer, which reward "
    "training needs.",
    "no_language_model": "This model has no plain language-model form (it may be a model for "
    "pictures and text together), so Actuator cannot use it for text alone.",
    "bad_config": "This model's description file is damaged.",
}
"""``model_unsupported``'s sentence for each ``cause`` fact (:data:`_UNREADABLE`'s causes), true
of training and of a chat alike."""

_NO_MODEL = {
    "unknown_job": "There is no such run.",
    "unfinished": "This run has not finished, so there is no model to use yet.",
    "search_none": "This search chose no try whose model was saved, so there is no model to use.",
    "not_a_model": "This folder holds no model.",
}
"""``no_model``'s sentence for each ``why`` fact; without one, the run kept none."""


def _gib(value: Any) -> str:
    """A size the facts give in GiB, as the core rounds it: one decimal, a trailing ``.0`` dropped."""
    return f"{float(value):.1f}".removesuffix(".0")


def plain(code: str, facts: Mapping[str, Any]) -> str | None:
    """The refusal of ``code`` in one sentence for a person using the app, from its code and
    facts alone, so it is written once, here: no flag, command, environment variable, library or
    file path, and only what is true of this computer, which the facts say (the remedies are the
    actions; this says what happened and the way forward). ``None`` for ``refused``, which has
    only its message. The command line prints the message, unchanged. A chat's failure carries
    the fact ``during``: ``chat`` (``server/chat.coded``), so its sentence is said of a chat."""
    if code == "out_of_memory":
        if facts.get("during") == "chat":
            where = "this Mac's memory" if facts.get("device") == "mps" else "graphics card memory"
            return (
                f"Answering ran out of {where}. Start a new chat, or lower the longest answer in "
                f"Chat Settings, then try again."
            )
        need = facts.get("need_gib")
        if "gpu_free_gib" in facts:
            return (
                f"Measuring the model before and after training needs about {_gib(need)} GiB, more "
                f"than the graphics cards and this computer's memory can hold together. Choose a "
                f"smaller model."
            )
        if "host_gib" in facts:
            return (
                f"This run would hold the whole model in this computer's memory, about "
                f"{_gib(need)} GiB, more than its {_gib(facts['host_gib'])} GiB. Choose a smaller "
                f"model."
            )
        if "memory_gib" in facts:
            return (
                f"By the memory estimate this needs at least {_gib(need)} GiB, more than the "
                f"{_gib(facts['memory_gib'])} GiB of memory this Mac lets its graphics use. "
                f"Choose a smaller model."
            )
        if "gpu_gib" in facts:
            if need is None:
                return (
                    "By the memory estimate this does not fit the graphics cards' memory, even "
                    "with the model shared between them. Choose a smaller model."
                )
            return (
                f"By the memory estimate this needs {_gib(need)} GiB of graphics card memory, "
                f"and the card has {_gib(facts['gpu_gib'])} GiB. Choose a smaller model."
            )
        if facts.get("device") == "mps":
            return (
                "Training ran out of this Mac's memory. If other apps were using much of it, try "
                "again once they are closed; otherwise choose a smaller model, shorter examples "
                "or fewer examples at a time."
            )
        return (
            "Training ran out of graphics card memory. If something else was using the card, "
            "try again once it is free; otherwise choose a smaller model, shorter examples or "
            "fewer examples at a time, or use Low Memory."
        )
    if code == "gated_model":
        repo = facts.get("repo_id") or "this model"
        return (
            f"Hugging Face keeps {repo} gated. Ask for access on its page there, then sign in to "
            f"Hugging Face and try again."
        )
    if code == "hub_denied":
        repo = facts.get("repo_id") or "this model"
        return (
            f"Hugging Face would not give access to {repo}: it is private or gated, or its name "
            f"is wrong. Check the name, or ask for access on its page and sign in to Hugging Face."
        )
    if code == "hub_unreachable":
        return (
            "Actuator could not reach Hugging Face to download what this needs. Check the "
            "internet connection and try again."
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
    if code == "disk_full":
        return "The disk is full. Free some space, then try again."
    if code == "columns_unknown":
        return (
            "Actuator cannot tell which columns of these examples hold what. Say which column "
            "holds what, or choose other examples."
        )
    if code == "reward_needed":
        return (
            "This training learns from answers it writes itself, and nothing says how to score "
            "them. Choose how answers are scored."
        )
    if code == "no_chat_template":
        return (
            "This model has no chat template to lay out a conversation with: it is a base model, "
            "not a chat one. Choose a chat model."
        )
    if code == "export_tools_missing":
        if facts.get("tool") == "llm-compressor":
            return (
                "Quantizing for vLLM needs an add-on that is not installed on this computer yet."
            )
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
    if code == "ollama_missing":
        return (
            "Ollama is not installed on this computer, so the model cannot be added to it. Save "
            "the file instead (it opens in Ollama once Ollama is installed), or install Ollama "
            "and try again."
        )
    if code == "ollama_name_taken":
        names = [str(name) for name in facts.get("names") or ()]
        one = len(names) <= 1
        named = f"a model named {', '.join(names)}" if names else "a model of that name"
        return (
            f"Ollama already has {named}, so nothing was added to it. Choose another name, or "
            f"choose to replace {'that model' if one else 'those models'}."
        )
    if code == "incompatible":
        said = facts.get("plain")
        return said if isinstance(said, str) and said else None
    if code == "setting_unknown":
        names = [str(name) for name in facts.get("settings") or ()]
        named = (
            f"the setting {names[0]}"
            if len(names) == 1
            else f"the settings {', '.join(names[:-1])} and {names[-1]}"
            if names
            else "a setting"
        )
        return (
            f"Nothing was started: the request held {named}, which this kind of job does not "
            f"take, and a setting is never dropped without a word."
        )
    if code == "ollama_name_invalid":
        name = facts.get("name")
        return (
            f"Ollama does not take the name {name if name else 'given'}: a name is letters, "
            f"digits, _, - and ., starting with a letter, a digit or _, at most 80 characters. "
            f"Choose another name."
        )
    if code == "engine_missing":
        if facts.get("runtime") == "vllm":
            # The comparison of a vLLM copy (eval/quantized): vLLM, not the engine, is missing.
            return (
                "Checking a copy made for a vLLM server needs vLLM, which is not installed on "
                "this computer yet."
            )
        if facts.get("part"):
            return (
                "Part of the Training Engine that this needs is not installed on this computer "
                "yet."
            )
        where = facts.get("for") or "this computer"
        return f"The Training Engine for {where} is not installed yet."
    if code == "engine_unavailable":
        if facts.get("engine") == "mlx" or (
            facts.get("block") == "train" and facts.get("quantization") == "affine4"
        ):
            return (
                "The Mac engine trains only on a Mac with Apple silicon. Train on Actuator's own "
                "engine instead."
            )
        if facts.get("block") or facts.get("compat_state"):
            block = str(facts.get("block") or "")
            if block == "export-mlx":
                return (
                    "Exporting to MLX requires a Mac with Apple silicon. Export to GGUF or "
                    "vLLM instead."
                )
            if block == "export-torchao":
                return (
                    "Exporting to TorchAO requires a Linux x86_64 computer. Export to GGUF "
                    "or MLX instead."
                )
            if block == "draft-head":
                return (
                    "Training a speculative draft head requires a Linux computer with an "
                    "NVIDIA graphics card."
                )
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
    if code == "addon_missing":
        if facts.get("addon") == "engine":
            return (
                "Part of the Training Engine that this needs is not installed on this computer "
                "yet."
            )
        doing = _NEEDS.get(str(facts.get("addon")), "This")
        if facts.get("again"):
            return f"{doing} needs its add-on installed again for this version of Actuator."
        return f"{doing} needs an add-on that is not installed on this computer yet."
    if code == "model_unsupported":
        said = _UNSUPPORTED.get(str(facts.get("cause")), "Actuator cannot use this model here.")
        return f"{said} Choose another model."
    if code == "model_parts_unsupported":
        # The model by its name: a Hub id without its revision, a local folder by its own name.
        spec = str(facts.get("model") or "").split("@")[0].rstrip("/\\")
        local = spec.startswith(("/", "~", ".", "\\")) or ":" in spec or "\\" in spec
        name = spec.replace("\\", "/").rsplit("/", 1)[-1] if local else spec
        kinds = [
            {"vision": "picture", "audio": "sound"}.get(str(part), str(part))
            for part in facts.get("parts") or ()
        ]
        return (
            f"{name or 'This model'} has {' and '.join(kinds) or 'other'} parts as well as its "
            "language model, and on a Mac Actuator trains the language model alone, so the "
            "trained model could not be judged or exported. Choose a text model, or train this "
            "one on a computer with an NVIDIA graphics card. The model was not downloaded."
        )
    if code == "chat_busy":
        if facts.get("stopping"):
            return "Actuator is stopping. Start it again to chat."
        return "Chat waits while a run or an export is using this computer. Chat again when it ends."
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
    if code == "images_in_compare":
        return "A picture cannot be sent while comparing with the original. Send it in a chat with one model."
    if code == "image_unreadable":
        return "The picture could not be read. Try another picture."
    if code == "no_original_model":
        return (
            "Actuator cannot tell which model this run started from, so there is nothing to "
            "compare it with. Choose the model to compare with."
        )
    if code == "thinking_unsupported":
        return "This model cannot turn its thinking on or off. Leave thinking as it is."
    if code == "conversation_full":
        return "This conversation is longer than the model can read at once. Start a new chat."
    if code == "steering_invalid":
        return (
            "The steering settings could not be used as given. Check the preset, prompt files, "
            "strength, and layers, and try again."
        )
    if code == "canary_unscored":
        return (
            "The requested check cannot run while evaluation is turned off or set to a mode "
            "that does not score it. Use the default check or leave that option off."
        )
    if code == "budget_infeasible":
        return (
            "This model does not fit inside the requested memory budget with the chosen "
            "context and KV cache settings. Reduce the context length, quantize the KV "
            "cache, or choose a smaller model."
        )
    if code == "calibration_eval_overlap":
        return (
            "Calibration data and evaluation data overlap. Choose separate datasets so "
            "quantization quality is judged on unseen examples."
        )
    if code == "compat_conflict":
        return (
            "Two requested compression or export settings conflict with each other. "
            "Adjust the conflicting setting and try again."
        )
    if code == "order_violation":
        return (
            "These pipeline stages are in an incompatible order. Reorder the stages "
            "so each stage receives the artifact format it expects."
        )
    if code == "hardware_unsupported":
        if facts.get("backend") == "vllm":
            return (
                "The vLLM rollout backend requires an NVIDIA graphics card, which this computer "
                "does not have. Switch Rollout backend to Auto, MLX, or PyTorch."
            )
        if facts.get("backend") == "mlx":
            return (
                "The MLX rollout backend requires an Apple Silicon Mac. Switch Rollout backend "
                "to Auto, vLLM, or PyTorch."
            )
        return "This computer's hardware does not support the requested format or precision."
    if code == "eval_data_missing":
        return (
            "Quantized evaluation needs unseen examples to compare against the full-size "
            "model. Provide a separate evaluation dataset or evaluate a training run that "
            "held examples back."
        )
    if code == "calibration_data_missing":
        return (
            "This compression method needs calibration examples, and none were supplied. "
            "Provide a calibration dataset or target a training run with local rows."
        )
    if code == "unsupported_stage":
        return "This pipeline stage is not available in this release."
    if code == "max_kld_unmet":
        return (
            "No quantized tier met the requested KL divergence ceiling. Raise the ceiling "
            "or export the model unquantized."
        )
    if code == "imatrix_mapping_unsupported":
        return (
            "This model's layers could not be mapped cleanly for assistant-masked "
            "importance calibration. Use assistant-dense calibration instead."
        )
    if code == "runtime_failed":
        runtime = str(facts.get("runtime") or "").strip()
        named = f" ({runtime})" if runtime else ""
        return (
            f"The evaluation runtime{named} failed or produced invalid numbers while checking "
            f"this model. Check the run log or try another export setting."
        )
    if code == "service_unavailable":
        return (
            "A required external service is not reachable at the configured URL. "
            "Start the service or pass the reachable endpoint URL and try again."
        )
    if code == "in_use":
        return (
            "This run is still in use by another run or job that depends on its files. "
            "Remove or finish the dependent run first, then try again."
        )
    return None


_OWNED: list[str] = []
"""The file this process owns (:func:`own_refusal_file`), once it has claimed it."""
_CHILD = ".child"
"""The suffix of the file the commands this one starts write their records to."""


def own_refusal_file() -> None:
    """Make this process the owner of the file :data:`REFUSAL_FILE` names, so the file says why
    *this* command ended and nothing else: a record left from before is removed, and the
    commands this one starts (a training stage, ``run --live``'s run, a search's trials, a
    workflow's stages) write theirs to ``<file>.child`` instead, which inherits the variable.
    That one becomes this command's record only through :func:`relay_refusal`, where this
    command ends because that child refused; a child's refusal it goes on past (a pruned
    trial) is never what the file says, nor one left by a command stopped by a signal, which
    writes nothing. The CLI's ``main`` calls it as each command starts, outside a training
    stage, whose processes write to the file their launcher gave them; a call where this
    process already owns the variable's file changes nothing."""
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
        except OSError as problem:  # said, as a record that cannot be written is
            print(
                f"actuator: could not remove {left}, a record left from before "
                f"({problem.strerror or problem}); it does not say why this command ends.",
                file=sys.stderr,
            )
    _OWNED.append(path)
    os.environ[REFUSAL_FILE] = path + _CHILD


def relay_refusal() -> None:
    """This command ends because the command it started refused: that child's record
    (``<file>.child``, :func:`own_refusal_file`) becomes this one's. Nothing, where the child
    wrote none."""
    if _OWNED and os.path.exists(_OWNED[0] + _CHILD):
        os.replace(_OWNED[0] + _CHILD, _OWNED[0])


def write_refusal(exc: BaseException) -> None:
    """:func:`refusal_record` of ``exc``, as JSON, to this process's file: the one it owns
    (:func:`own_refusal_file`), else the one :data:`REFUSAL_FILE` names (a training stage's
    process, given ``<file>.child`` by the process that launched it); nothing when neither is
    set. Written beside it and renamed into place, so a reader never sees half a record. A
    file that cannot be written is said on stderr, under the refusal it would have recorded,
    and never raised over it."""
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


def _diagnosis(
    exc: BaseException, subject: str | None
) -> tuple[str, str, dict[str, Any], tuple[dict[str, Any], ...]] | None:
    """``(code, sentence, facts, remedies)`` for a failure the user can fix, else ``None``: the
    one mapping behind :func:`plain_error`'s sentence and :func:`refusal_record`'s code.
    ``facts`` are what the sentence names that the exception carries (the device, the
    repository, the variable, the file); ``remedies`` the actions the sentence names that
    a remedy object (the module docstring's closed set) can express."""
    chain = _causes(exc)
    cuda = _loaded("torch", "OutOfMemoryError")  # CUDA's; torch 2.13 cuda/__init__.py:484
    if any(
        isinstance(e, cuda)
        or (
            isinstance(e, (ValueError, AssertionError))
            and any(text in str(e) for text in _VLLM_OUT_OF_MEMORY)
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
        isinstance(e, RuntimeError) and any(text in str(e) for text in _APPLE_OUT_OF_MEMORY)
        for e in chain
    ):
        return (
            "out_of_memory",
            OUT_OF_MEMORY[1],
            {"device": "mps"},
            ({"choose": "model"},),
        )
    hub = "huggingface_hub.errors"
    login = ({"command": "hf auth login"},)
    invalid = _first(chain, _loaded(hub, "HFValidationError"))
    if invalid is not None:  # the library's own check of a name, bare or inside transformers'
        rule = str(invalid).removesuffix(" Use `repo_type` argument if needed.")  # its API's
        return (
            "refused",
            (
                f"The Hugging Face Hub's own check refuses this name, and no folder on this computer "
                f'has it: "{rule}" Give a folder\'s full path, or the name the Hub shows (owner/name, '
                f"optionally @revision)."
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
                f"The Hugging Face Hub keeps {repo or subject or 'the model'} gated: request access "
                f"on its page there, then run `hf auth login`, and run again."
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
                f"The Hugging Face Hub would not give access to {repo or subject or 'the model'}: it "
                f"is private or gated, or its name is wrong. Check the name; if it is private or "
                f"gated, request access on its page on the Hub, then run `hf auth login`, and run "
                f"again."
            ),
            {"repo_id": repo} if repo else {},
            login,
        )
    unreachable = _loaded(hub, "OfflineModeIsEnabled", "LocalEntryNotFoundError")
    transport = (  # what the Hub's clients raise when the network fails
        *_loaded("httpx", "TransportError"),
        *_loaded("requests.exceptions", "ConnectionError", "Timeout"),
    )
    if any(
        isinstance(e, unreachable) or (isinstance(e, transport) and not _local(e)) or _xet_cut(e)
        or (type(e) is ConnectionError and str(e).startswith("Couldn't reach "))  # datasets', alone
        for e in chain
    ):
        # huggingface_hub's own rule, which transformers reads (5.15.0 utils/hub.py imports
        # its is_offline_mode): HF_HUB_OFFLINE, else TRANSFORMERS_OFFLINE (1.32.0
        # constants.py:194; 1.27.0 :203).
        which = "HF_HUB_OFFLINE" if os.environ.get("HF_HUB_OFFLINE") else "TRANSFORMERS_OFFLINE"
        if which == "HF_HUB_OFFLINE" and os.environ.get(OFFLINE_SET_IN) == "Settings":
            return (
                "offline_missing",
                (
                    "Offline is on (Settings › Offline), and something this run needs is not "
                    "downloaded on this computer. Connect to the internet, turn off Settings › "
                    "Offline, and run again."
                ),
                {"variable": which, "set_in": "Settings"},
                (),
            )
        if os.environ.get(which, "").upper() in _TRUE:
            return (
                "offline_missing",
                (
                    f"Offline mode is on ({which}), and something this run needs is not "
                    f"downloaded on this computer. Connect to the internet, unset {which}, and run "
                    f"again."
                ),
                {"variable": which},
                (),
            )
        return (
            "hub_unreachable",
            (
                "Actuator could not reach the Hugging Face Hub to download what this run needs. "
                "Check the internet connection and run again; if the model and data are already "
                "downloaded, set HF_HUB_OFFLINE=1 to run without a connection."
            ),
            {},
            (),
        )
    full = next((e for e in chain if _disk_full(e)), None)
    if full is not None:
        written = getattr(full, "filename", None)
        where = f" (writing {written})" if written else ""
        return (
            "disk_full",
            (
                f"The disk is full{where}. Free some space, or move what fills it to a larger disk: "
                f"downloaded models are kept under HF_HOME, and each run writes its trained model "
                f"into its own report directory (--out). Then run again."
            ),
            {"file": str(written)} if written else {},
            (),
        )
    too_old = next((asked for e in chain if (asked := _flashinfer_cuda(e)) is not None), None)
    if too_old is not None:
        needs, version, found = too_old
        return (
            "refused",
            (
                f"FlashInfer, whose kernels vLLM runs this model with, says {needs}, and the CUDA "
                f"it found is {version}, from {found}. Set CUDA_HOME to the folder of a CUDA "
                f"toolkit that meets this (the folder that holds its bin/nvcc), then run again."
            ),
            {"variable": "CUDA_HOME"},
            (),
        )
    if any(_vllm_rows(e) for e in chain):
        return (
            "refused",
            (
                "vLLM cannot be given the token rows this run's LoRA trains: its copy of the model "
                "has no place for them. Switch vLLM off (`--no-use-vllm`, or `training.use_vllm: "
                "false` in the recipe), or remove `lora_args.trainable_token_indices`, then run "
                "again."
            ),
            {},
            (),
        )
    refusal = next((said for e in chain if (said := _adapter_refused(e)) is not None), None)
    if refusal is not None:
        return "refused", refusal, {}, ()
    unread = next((said for e in chain if (said := _unreadable(e, subject)) is not None), None)
    if unread is not None:
        sentence, cause = unread
        return "model_unsupported", sentence, {"cause": cause}, ({"choose": "model"},)
    if any(type(e) is RuntimeError and "Failed to find C compiler" in str(e) for e in chain):
        return "refused", _NO_COMPILER, {}, ()
    return None


_NO_COMPILER = (
    "Triton, which builds kernels this model runs on the GPU, needs a C compiler and found none (gcc "
    "or clang). Install one (`sudo apt install gcc` on Debian and Ubuntu, `sudo dnf install gcc` on "
    "Fedora), then run again."
)
"""Triton 3.7.1's fixed text for no C compiler (``runtime/build.py:32-33``, a builtin
``RuntimeError``): ``CC``, else gcc, else clang (``:26-30``), asked only where the launcher it
builds is not already in its cache (``:80-84``)."""


_NCCL_TIMEOUT = re.compile(
    r"Watchdog caught collective operation timeout: WorkNCCL\(SeqNum=\d+, OpType=(?P<op>\w+)"
    r"[^)]*Timeout\(ms\)=(?P<limit>\d+)\) ran for (?P<ran>\d+) milliseconds before timing out"
)
"""PyTorch's NCCL watchdog's own report of a collective one process waited in until the process
group's timeout passed (torch 2.14.1 ``torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp``,
``WorkNCCL::checkTimeout`` with the ``WorkNCCL`` printer above it). The watchdog's thread then
rethrows it, uncaught, which ends that process (``std::terminate``, SIGABRT; ``Watchdog::run``,
``TORCH_NCCL_RETHROW_CUDA_ERRORS`` on by default): no Python handler in it ever sees it, so the
command that launched the processes reads it from what they printed (:func:`stalled_collective`)."""


def stalled_collective(text: str, log: str | None = None) -> str | None:
    """The sentence for a run on several GPUs that ended because one process gave up waiting for
    the others at a step they take together, where ``text``, what its processes printed, holds
    the watchdog's report (:data:`_NCCL_TIMEOUT`); else ``None``. ``log`` is the file that holds
    what they printed, named where given; without one (``-v``) they printed it above, on the
    terminal. The wait it gave up after is ``ddp_timeout``'s, which
    ``trainer_args`` sets (1800 seconds by default, transformers' ``TrainingArguments``)."""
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
"""How Rust prints an operating-system error (``{detail} (os error {code})``, Rust 1.85.0
``library/std/src/io/error.rs:1036-1038``): safetensors 0.8.0's save failure reaches Python as
``SafetensorError("Error while serializing: I/O error: …")`` with no ``errno``
(``bindings/python/src/lib.rs:258``; ``safetensors/src/tensor.rs:80``), the class transformers'
``save_pretrained`` meets when the trained model is written; hf_xet's download failure reaches
it as a builtin ``RuntimeError`` (:func:`_xet_cut`), with the same text where the disk filled."""

_XET_TRANSPORT = ("error sending request", "request or response body error")
"""The fixed texts of reqwest, the HTTP client hf_xet 1.6.0 downloads a model's files with (both
are in its built library), for a request that never got its answer (a connection refused or
reset, a name that did not resolve, a timeout) and for a body whose transfer broke off: the
network's failures. hf_xet re-raises a failed transfer as a builtin ``RuntimeError`` carrying
that text, after its own (``CAS Client Error: Request middleware error: …``), and the request's
signed address."""


def _xet_cut(error: BaseException) -> bool:
    """A model download the network cut, as hf_xet reports it: a builtin ``RuntimeError`` holding
    one of reqwest's transport texts (:data:`_XET_TRANSPORT`), raised while hf_xet is loaded. Its
    signed address never reaches the sentence: the network's sentence names no address."""
    return (
        type(error) is RuntimeError
        and "hf_xet" in sys.modules
        and any(text in str(error) for text in _XET_TRANSPORT)
    )


def _disk_full(error: BaseException) -> bool:
    """A full disk, as Python reports it (``errno``) or as safetensors' save and hf_xet's
    download do (Rust's text, :data:`_RUST_DISK_FULL`)."""
    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return True
    saved = _loaded("safetensors", "SafetensorError")
    written = isinstance(error, saved) or (type(error) is RuntimeError and "hf_xet" in sys.modules)
    return written and _RUST_DISK_FULL in str(error)


_FLASHINFER_NO_CARD = (
    "FlashInfer requires GPUs with sm75 or higher",
    "No supported CUDA architectures found for major versions",
)
"""FlashInfer 0.6.18.post1's two texts for a kernel it has no GPU to build for
(``jit/core.py:109``, ``compilation_context.py:124-126``), both a builtin ``RuntimeError``. A GPU
it refused as it loaded, for the CUDA it found, is missing from its list like one that is too
old, and neither text says which (``compilation_context.py:103-108`` only logs it)."""


def _flashinfer_cuda(error: BaseException) -> tuple[str, str, str] | None:
    """What FlashInfer says this computer's GPU needs, the CUDA version it found and where from,
    or ``None``: not its failure, not the CUDA's (a GPU that is too old), or a list of GPUs the
    user gave it. Each answer is its own loaded function's: the rule it refused the GPU by
    (``CompilationContext._normalize_cuda_arch``), and the version and folder it compared
    (``jit/cpp_ext.py:47-87``: the ``nvcc`` of ``CUDA_HOME``, ``CUDA_PATH``, the first on
    ``PATH``, else ``/usr/local/cuda``; with none there, PyTorch's version). Where it cannot be
    asked, nothing is named, and the crash path shows the failure itself."""
    context = sys.modules.get("flashinfer.compilation_context")
    cuda, torch = sys.modules.get("flashinfer.jit.cpp_ext"), sys.modules.get("torch")
    if (
        type(error) is not RuntimeError
        or not any(text in str(error) for text in _FLASHINFER_NO_CARD)
        or context is None
        or cuda is None
        or torch is None
        or "FLASHINFER_CUDA_ARCH_LIST" in os.environ  # read in place of asking the GPUs
    ):
        return None
    try:
        version, nvcc = cuda.get_cuda_version(), os.path.join(cuda.get_cuda_path(), "bin/nvcc")
        for device in range(torch.cuda.device_count()):
            gpu = torch.cuda.get_device_capability(device)
            try:
                context.CompilationContext._normalize_cuda_arch(*gpu)
            except RuntimeError as refusal:
                found = nvcc if os.path.exists(nvcc) else "PyTorch's own build"
                return str(refusal), str(version), found
    except Exception:  # noqa: BLE001 - it cannot be asked: the failure itself is shown
        return None
    return None


def _vllm_rows(error: BaseException) -> bool:
    """vLLM given a weight of the layer PEFT trains token rows in (``token_adapter``), which its
    copy of the model does not have: a builtin ``ValueError`` (vLLM 0.30.0
    ``model_executor/models/utils.py:411-417``), raised while vLLM is loaded."""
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
"""The sentence for LoRA on an output layer that the run's loss does not call: where TRL refuses it
(:data:`_ADAPTER_REFUSALS`), and where only Liger's loss for SFT reads the layer
(``adapters/trl/methods.embedding_layers_problem``)."""
_ADAPTER_REFUSALS = {
    "`loss_type='chunked_nll'` is not supported when `lm_head` is wrapped by a PEFT adapter": (
        OUTPUT_LAYER.format(
            beside="SFT's `loss_type: chunked_nll`, its default",
            way="choose `loss_type: nll` (`--trainer-args`, or `trainer_args` in the recipe)",
        )
    ),
    "`use_liger_kernel=True` is incompatible with applying a PEFT adapter to `lm_head`": (
        OUTPUT_LAYER.format(
            beside="`use_liger_kernel`",
            way="switch that off (`--no-use-liger-kernel`, or `training.use_liger_kernel: false` "
            "in the recipe)",
        )
    ),
    "`cast_lm_head_to_fp32=True` is not supported when the lm_head carries a PEFT adapter": (
        OUTPUT_LAYER.format(
            beside="`cast_lm_head_to_fp32`",
            way="take that out of `--trainer-args` (`trainer_args` in the recipe)",
        )
    ),
}
"""The fixed texts by which TRL 1.14.2 refuses, as it builds a trainer, LoRA on the output layer,
which ``lora.targets`` named or PEFT's ``ensure_weight_tying`` added, each with its sentence: under
SFT's ``chunked_nll`` (``sft_trainer.py:1355-1360``), under ``use_liger_kernel``
(``dpo_trainer.py:837-842``, ``grpo_trainer.py:826-830``) and under GRPO's
``cast_lm_head_to_fp32`` (``grpo_trainer.py:1010-1014``)."""


def _adapter_refused(error: BaseException) -> str | None:
    """The sentence for TRL's refusal of LoRA on the output layer (:data:`_ADAPTER_REFUSALS`), a
    builtin ``ValueError`` raised while TRL is loaded; ``None`` for anything else."""
    if type(error) is not ValueError or "trl" not in sys.modules:
        return None
    return next((said for text, said in _ADAPTER_REFUSALS.items() if text in str(error)), None)


_UNREADABLE = {
    "Should have a `model_type` key in its config.json": (
        "no_model_type",
        (
            "{model} is not a model transformers can load: it holds no config.json, or one that names no "
            "model_type (a repository of GGUF files or a diffusers model, for one). Name the original "
            "model instead."
        ),
    ),
    "but Transformers does not recognize this architecture": (
        "unknown_type",
        (
            "transformers {version} does not know `{word}`, the model type of {model}: the model may be "
            "newer than that version. Choose another model."
        ),
    ),
    "must be executed to correctly load the model": (
        "remote_code",
        (
            "{model} loads with code of its own. Actuator runs such code only for the model it trains, on "
            "any engine but mlx, and only where `--model-args` (`model_args` in the recipe) sets "
            "`trust_remote_code: true`. Read that code before you allow it, or choose another model."
        ),
    ),
    "for this kind of AutoModel: RewardModel": (
        "no_classifier",
        (
            "transformers has no classifier of its own for {model}, and a reward model's own code is "
            "not used. Choose another model."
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
"""The fixed texts by which transformers 5.15.1 refuses to read a model's ``config.json``, each with
its cause (the record's ``cause`` fact, code ``model_unsupported``) and sentence: none, or no
``model_type`` in it (``configuration_auto.py:433``), one it does not know (``:421``), one only the
model's own code reads (``dynamic_module_utils.py:735-792``), one it has no class of the kind asked
for (``auto_factory.py:405``), and a file that is not JSON, an ``OSError``
(``configuration_utils.py:838``)."""


def _unreadable(error: BaseException, subject: str | None) -> tuple[str, str] | None:
    """``(sentence, cause)`` for a model transformers cannot read (:data:`_UNREADABLE`), a builtin
    ``ValueError`` or ``OSError`` raised while transformers is loaded; ``None`` for anything else.
    The model is ``subject``, else what transformers' load was given: not every one of its texts
    names it."""
    transformers, text = sys.modules.get("transformers"), str(error)
    text = text if type(error) in (ValueError, OSError) else ""
    found = next((found for part, found in _UNREADABLE.items() if part in text), None)
    if transformers is None or found is None:
        return None
    cause, said = found
    frames = [frame.f_locals for frame, _ in traceback.walk_tb(error.__traceback__)]
    given = ("pretrained_model_name_or_path", "path_or_repo_id")
    model = subject or next((str(f[key]) for f in frames for key in given if key in f), "this model")
    word = (text + "``").split("`")[1]
    return said.format(model=model, version=transformers.__version__, word=word), cause


def _causes(exc: BaseException) -> list[BaseException]:
    """``exc`` and what it was raised from or while handling, as a traceback shows them."""
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and all(current is not seen for seen in chain):
        chain.append(current)
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return chain


def _loaded(module: str, *names: str) -> tuple[type, ...]:
    """The named classes of ``module`` if it is loaded, else none."""
    found = sys.modules.get(module)
    classes = (getattr(found, name, None) for name in names) if found is not None else ()
    return tuple(c for c in classes if isinstance(c, type))


def _first(chain: list[BaseException], classes: tuple[type, ...]) -> BaseException | None:
    return next((e for e in chain if isinstance(e, classes)), None)


def _local(error: BaseException) -> bool:
    """Whether a connection error was on its way to this computer: TRL's vLLM client reaches
    its server with requests (``trl/generation/vllm_client.py``), and the Hub's advice does not
    fit a local server that stopped."""
    try:
        url = str(error.request.url)  # httpx raises RuntimeError when no request was recorded
    except (AttributeError, RuntimeError):
        return False
    return urllib.parse.urlsplit(url).hostname in _LOOPBACK
