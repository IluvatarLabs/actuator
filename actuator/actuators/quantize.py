"""Every way ``actuator export`` writes a model smaller or elsewhere.

Actuator quantizes nothing itself. Each format is its owner's tool, run the way that tool's users
run it, and published through :mod:`actuator.actuators.export`'s seam (staged, checked, then
renamed into place, never over an existing file):

* **GGUF** (:func:`gguf`): llama.cpp's converter writes one 16-bit file, then ``llama-quantize``
  writes each requested type from it. With ``calibration`` texts, ``llama-imatrix`` first builds
  an importance matrix from them and every type is quantized with it. Preflight checks the
  tokenizer against the model's vocabulary, warns on a missing chat template, and verifies disk
  space. A run's quantized types are judged against that 16-bit file before it is deleted, and a
  run's system prompt goes into each Ollama ``Modelfile``.
* **torchao** (:func:`torchao`): transformers' ``TorchAoConfig`` quantizes at load and
  ``save_pretrained`` writes the safetensors checkpoint transformers and vLLM reload. The schemes
  are ``training.qat_scheme``'s (:data:`TORCHAO_SCHEMES`).
* **vLLM's formats** (:func:`vllm`): llm-compressor in its own environment
  (:mod:`actuator.adapters.llmcompressor.runner`).
* **MLX** (:func:`mlx`): ``mlx_lm convert`` as a child process.
* **the LoRA adapter** (:func:`adapter`): a copy of the one a run keeps (``<run>/adapter``, or
  ``<run>/export-adapter``, the adapter kept alone as the run's model).

A LoRA adapter a run kept alone as its model (:func:`run_adapter`) is merged onto the model it
started from (:func:`merged`) before every format but the adapter itself, and ``--merged`` writes
that merge as a 16-bit checkpoint of its own.

The training rows that calibrate an importance matrix or a static llm-compressor scheme are the
run's own (:func:`calibration_texts`), so a run's export is calibrated on the task it was trained
for. A reward model (a sequence classifier)
is refused every chat format before anything converts: it is used as a GRPO reward instead. So
is a model that reads images as well as text (its folder holds its processor), by GGUF, torchao,
llm-compressor and MLX alike, none of which this export writes with that part whole; the refusal
names the classes the model itself loads with in transformers. Its LoRA adapter is copied as any
other. GGUF alone is refused a model whose own output layer llama.cpp's converter would leave out
(:func:`refuse_dropped_output`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.actuators.export import (
    ExportArtifact,
    ExportRefused,
    export_backend_native,
    export_checkpoint,
    export_gguf,
    export_mlx,
    inspect_artifact,
)
from actuator.errors import ActuatorRefusal, install_command, installer_command

__all__ = [
    "CALIBRATION_ROWS",
    "EXPORT_LOG",
    "GGUF_DEFAULT",
    "GGUF_NOTES",
    "GGUF_TYPES",
    "TORCHAO_SCHEMES",
    "TORCHAO_UNSUPPORTED",
    "adapter",
    "adapter_load",
    "adapter_takes_template",
    "calibration_texts",
    "gguf",
    "gguf_ready",
    "gguf_tools",
    "held_back_by",
    "is_adapter",
    "is_hub_repo_id",
    "kept_model",
    "merged",
    "merges_here",
    "mlx",
    "mlx_ready",
    "ollama_listed",
    "ollama_names",
    "ollama_taken",
    "prune",
    "qat_scheme",
    "refuse_dropped_output",
    "refuse_held",
    "refuse_taken_ollama",
    "refuse_without_ollama",
    "resolve_model_source",
    "rotate",
    "run_adapter",
    "run_export",
    "system_prompt",
    "torchao",
    "torchao_ready",
    "trained_as_chat",
    "training_rows",
    "vllm",
    "vllm_ready",
]

GGUF_TYPES: tuple[str, ...] = (
    "q1_0", "q2_0", "q4_0", "q4_1", "mxfp4_moe", "q5_0", "q5_1", "iq2_xxs", "iq2_xs", "iq2_s",
    "iq2_m", "iq1_s", "iq1_m", "tq1_0", "tq2_0", "q2_k", "q2_k_s", "iq3_xxs", "iq3_s", "iq3_m",
    "q3_k", "iq3_xs", "q3_k_s", "q3_k_m", "q3_k_l", "iq4_nl", "iq4_xs", "q4_k", "q4_k_s",
    "q4_k_m", "q5_k", "q5_k_s", "q5_k_m", "q6_k", "q8_0", "f16", "bf16", "f32",
)
"""Every type the pinned ``llama-quantize`` writes, by the name it takes, in the order of its own
type table (``tools/quantize/quantize.cpp:34-74`` at b11669, the release ``_gguf_tools``
pins; ``COPY``, which quantizes nothing, is left out). ``llama-quantize`` reads a name in any
case (``quantize.cpp:92-118``), and ``llama-quantize --help`` prints every type with llama.cpp's
own description of it."""

GGUF_NOTES: dict[str, str] = {
    "q3_k": "the same type as q3_k_m",
    "q4_k": "the same type as q4_k_m",
    "q4_k_m": "mostly 4-bit; Actuator's default, and the smallest of q4_k_m, q5_k_m and q8_0",
    "q5_k": "the same type as q5_k_m",
    "q5_k_m": "mostly 5-bit: larger than q4_k_m, and closer to the original",
    "q8_0": "mostly 8-bit: about half of f16's size, and the closest to the original of the "
    "quantized types",
    "f16": "16-bit, not quantized",
    "bf16": "16-bit, not quantized, in bfloat16",
    "f32": "32-bit, not quantized: about twice f16's size",
}
"""Actuator's own one-line note for some of :data:`GGUF_TYPES`, each true from what the type is:
how many bits most of its weights take, whether it is quantized at all, which one is
:data:`GGUF_DEFAULT`, and which names ``llama-quantize`` takes as another name for one type. A type
with no note is absent; ``llama-quantize --help`` describes every type."""

GGUF_DEFAULT = "q4_k_m"
GGUF_UNQUANTIZED = ("f16", "bf16", "f32")
"""The types that are not quantized: there is nothing for a quantized-file judgement to judge."""

GGUF_DIRECT = "f16"
"""The one type this export asks llama.cpp's converter for directly (``--outtype f16``), a file the
runtimes built on llama.cpp load: ``f16`` alone, with no importance matrix, needs no
``llama-quantize``."""

GGUF_DROPS_OUTPUT = ("GemmaForCausalLM", "Gemma2ForCausalLM", "GraniteSwitchForCausalLM")
"""Every language model whose ``lm_head.weight`` the pinned converter leaves out of the file without
a word, whether or not it differs from the embeddings, by the name in ``config.json`` the converter
chooses its code by: ``conversion/gemma.py:59,111`` and ``conversion/granite.py:385`` at llama.cpp
b11669, commit 620d222, the pin in ``_gguf_tools``. For every other it leaves the output
layer out only when the configuration ties it or it equals the embeddings, or stops with an error.
Recheck all of ``conversion/`` when that pin moves."""

TORCHAO_SCHEMES: dict[str, str] = {
    "int4": "4-bit weights in groups of 128 (Int4WeightOnlyConfig; an Ampere or newer NVIDIA GPU)",
    "int8": "8-bit weights, one scale per row (IntxWeightOnlyConfig)",
    "fp8-fp8": (
        "8-bit float weights and activations, one scale per row "
        "(Float8DynamicActivationFloat8WeightConfig; an Ada or newer NVIDIA GPU)"
    ),
    "nvfp4": (
        "4-bit float weights and activations in blocks of 16 "
        "(NVFP4DynamicActivationNVFP4WeightConfig; a Blackwell NVIDIA GPU)"
    ),
    "mxfp8": (
        "8-bit float weights and activations in blocks of 32 "
        "(MXDynamicActivationMXWeightConfig; a Blackwell NVIDIA GPU)"
    ),
    "cactus": "8-bit weights in groups of 32, Cactus's layout (IntxWeightOnlyConfig)",
}
"""``--torchao``'s schemes this install writes, using the ``training.qat_scheme`` vocabulary
(``adapters/trl/appliance.py``'s ``QAT_SCHEMES``). Each writes tensors that transformers
saves and loads via safetensors."""

TORCHAO_UNSUPPORTED: dict[str, str] = {
    "fp8-int4": (
        "it needs Meta's mslk kernels, which no Actuator install carries, and this install's "
        "torchao (0.18) cannot save its 4-bit weights into a checkpoint"
    ),
    "int8-int4": (
        "it is a mobile (ExecuTorch) scheme that also quantizes embeddings and unties the output "
        "layer, whereas this export quantizes the saved model as transformers loads it"
    ),
    "phone-deployment": (
        "it is an alias for int8-int4 (ExecuTorch), which also quantizes embeddings and unties "
        "the output layer, whereas this export quantizes the saved model as transformers loads it"
    ),
}
"""Schemes in ``training.qat_scheme`` that ``--torchao`` refuses here, with why: ``fp8-int4``
requires mslk kernels and cannot be written to safetensors by torchao 0.18, and ``int8-int4``
(``phone-deployment``) applies a separate embedding config and unties the output layer."""

CALIBRATION_ROWS = 512
"""Maximum training rows used to calibrate an importance matrix or an llm-compressor scheme."""

INSTALLER = (
    "Actuator downloads them the first time an export needs them, which "
    "ACTUATOR_NO_AUTO_INSTALL_TOOLS turns off: unset it and export again while online"
)
"""How llama.cpp's tools get here when an export found none and fetched none: the export's own
download (``_gguf_tools.ensure_tools``), at the release ``_gguf_tools`` pins, into the place
this Actuator looks (``_gguf_tools.locate_tools``). It works from every install; the installer,
which needs a clone, puts them in the environment it makes, not in this one."""


def tools_facts(tool: str, path: Path) -> dict[str, Any]:
    """The facts of a refusal for want of llama.cpp's tools (``export_tools_missing``): the tool
    and where it was looked for; ``published``, whether Actuator pins llama.cpp's prebuilt tools
    for this platform (where not, nothing installs them, and no add-on is named); ``offline``,
    whether offline mode (``HF_HUB_OFFLINE``, ``ACTUATOR_OFFLINE``) keeps anything here from
    fetching them, the add-on's install included (``_gguf_tools.offline``)."""
    from actuator.actuators import _gguf_tools

    return {
        "tool": tool,
        "path": str(path),
        "published": _gguf_tools.tools_published(),
        "offline": _gguf_tools.offline(asked=True),
    }


def _installer() -> tuple[str, tuple[dict[str, str], ...]]:
    """How a refusal for want of llama.cpp's tools says to get them, and its remedies. An export
    fetches them itself the first time it needs them (``_gguf_tools.ensure_tools``), so they are
    missing only where Actuator pins no build for this platform (neither the app nor the
    installer can put them here: that is said and nothing is offered), where offline mode kept
    the export from fetching them (then turning it off), or where the fetch could not finish or
    ``ACTUATOR_NO_AUTO_INSTALL_TOOLS`` turned it off; then
    the training engine's add-on, which installs them the same way, where it would here
    (``engine.tools_missing``), and :data:`INSTALLER`."""
    from actuator import engine
    from actuator.actuators import _gguf_tools

    if not engine.tools_published():
        return (
            f"{_gguf_tools.unpublished()}, so make the GGUF file on one of those (on Windows, in WSL)"
        ), ()
    if _gguf_tools.offline(asked=True):
        return (
            "Actuator downloads them the first time an export needs them, and offline mode is on "
            "(HF_HUB_OFFLINE or ACTUATOR_OFFLINE): connect and turn it off, then export again"
        ), ()
    if not engine.tools_missing():
        return INSTALLER, ()
    said = f"The training engine installs them: install it from the app. {INSTALLER}"
    return said, ({"addon": engine.ADDON},)


def tools_refusal(sentence: str) -> ActuatorRefusal:
    """The refusal of a GGUF export (or adding it to Ollama) that needs llama.cpp's converter
    and ``llama-quantize`` where they are not, and cannot be fetched now: ``sentence`` says what
    was looked for, the rest how to get them (:func:`_installer`). The server's refusal before
    an export job starts (``server.jobs.refuse_unequipped``) is this one."""
    from actuator.actuators import _gguf_tools

    tools = _gguf_tools.locate_tools(need_converter=True, need_quantize=True)
    install, remedies = _installer()
    return ActuatorRefusal(
        f"{sentence} {install}. Nothing was exported.",
        code="export_tools_missing",
        facts=tools_facts("llama.cpp", tools),
        remedies=remedies,
    )


_OLLAMA_HOST = r"(?:[A-Za-z]+://)?[A-Za-z0-9_][A-Za-z0-9_.:\-]{0,349}"
_OLLAMA_NAMESPACE = r"[A-Za-z0-9_][A-Za-z0-9_\-]{0,79}"
_OLLAMA_PART = r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,79}"
_OLLAMA_NAME = re.compile(
    rf"(?:(?:{_OLLAMA_HOST}/)?{_OLLAMA_NAMESPACE}/)?{_OLLAMA_PART}(?::{_OLLAMA_PART})?"
)
"""A name ``ollama create`` takes, ``[[host/]namespace/]model[:tag]``, each part by Ollama's rule
(``types/model/name.go:101-133`` and ``isValidPart``, ``:344-372``, v0.40.10): it starts with a
letter, a digit or ``_``; then letters, digits, ``_`` and ``-``, with ``.`` in a host, model or tag
and ``:`` in a host; a host up to 350 characters, every other part up to 80."""

_NOMINAL_BITS = re.compile(r"^i?q(\d+)")
_TRUE_ENV = frozenset({"1", "ON", "YES", "TRUE"})
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HUB_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


def _env_offline() -> bool:
    for var in ("HF_HUB_OFFLINE", "ACTUATOR_OFFLINE"):
        if os.environ.get(var, "").strip().upper() in _TRUE_ENV:
            return True
    return False


def _split_hub_spec(spec: str) -> tuple[str, str | None]:
    name, at, revision = spec.rpartition("@")
    if at and name and revision and "@" not in name:
        return name, revision
    return spec, None


def is_hub_repo_id(artifact: str | Path) -> bool:
    """Return True when ``artifact`` looks like an external Hugging Face Hub ``owner/repo[@rev]``
    identifier rather than a local filesystem path."""
    raw = str(artifact).strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    if (
        raw.startswith(("/", "./", "../", "~", "\\"))
        or raw.lower().endswith(".gguf")
        or Path(raw).expanduser().exists()
    ):
        return False
    if len(raw) >= 2 and raw[1] == ":":  # Windows drive prefix
        return False
    repo, revision = _split_hub_spec(raw)
    if "@" in raw and revision is None:
        return False
    if revision is not None:
        if (
            not _HUB_REVISION_RE.fullmatch(revision)
            or revision.startswith("/")
            or revision.endswith("/")
            or ".." in revision.split("/")
        ):
            return False
    if not _HUB_REPO_RE.fullmatch(repo):
        return False
    owner, name = repo.split("/", 1)
    if owner in ("runs", ".", "..") or name in (".", ".."):
        return False
    return True


def resolve_model_source(artifact: str | Path, *, export_anyway: bool = False) -> Path:
    """Resolve a local model path, local Actuator run folder, or external Hugging Face Hub ID
    (``owner/repo[@rev]``) to a local filesystem ``Path``.

    When ``artifact`` is an Actuator run folder (holding ``receipt.json`` without a model at its
    root), resolves to its kept model folder via :func:`kept_model` and enforces Ship-Gate hold
    unless ``export_anyway`` is True. Respects ``HF_HUB_OFFLINE`` and ``ACTUATOR_OFFLINE`` by
    using local Hugging Face cache only and raising a clean :class:`ActuatorRefusal`
    (``code="offline_missing"``) if uncached.
    """
    raw = str(artifact).strip()
    local = Path(raw).expanduser()
    if local.exists():
        is_convert_dir = local.is_dir() and (
            (local / "convert_manifest.json").is_file() or (local / "gates.json").is_file()
        )
        if (
            local.is_dir()
            and ((local / "receipt.json").is_file() or is_convert_dir)
            and not _holds_model(local)
        ):
            found = kept_model(local)
            if found is not None:
                model_path, held = found
                if held or (is_convert_dir and _conversion_blocked(local)):
                    refuse_held(local, model_path, export_anyway=export_anyway)
                return model_path
        elif local.is_dir():
            blocked = held_back_by(local)
            if blocked is not None:
                refuse_held(blocked, local, export_anyway=export_anyway)
        return local
    if not is_hub_repo_id(raw):
        return Path(artifact)

    repo, revision = _split_hub_spec(raw)
    offline = _env_offline()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ActuatorRefusal(
            f"{raw} looks like a Hugging Face Hub model ID, which needs huggingface_hub "
            f"installed ({exc}): {install_command('trl')}.",
            code="engine_missing",
            facts={"repo": repo, "revision": revision},
        ) from exc

    try:
        cached_dir = snapshot_download(repo, revision=revision, local_files_only=offline)
    except Exception as exc:
        if offline:
            raise ActuatorRefusal(
                f"Offline mode is active (HF_HUB_OFFLINE or ACTUATOR_OFFLINE), and {raw} is not "
                f"in the local Hugging Face cache ({exc}). Disable offline mode to download it, "
                f"or pass a local model directory.",
                code="offline_missing",
                facts={"repo": repo, "revision": revision, "offline": True},
            ) from exc
        raise ActuatorRefusal(
            f"Could not download {raw} from Hugging Face Hub ({exc}). Check the model ID, "
            f"network connection, and Hugging Face authentication if gated.",
            facts={"repo": repo, "revision": revision},
        ) from exc
    return Path(cached_dir)


def _tools() -> Path:
    """Where llama.cpp's export tools live: ``<sys.prefix>/llama.cpp`` (``scripts/install.sh``),
    or ``~/.cache/actuator/llama.cpp`` when auto-installed under a read-only Python prefix."""
    from actuator.actuators._gguf_tools import locate_tools

    return locate_tools()


def _refuse_reward_model(model_dir: Path, form: str) -> None:
    """Refuse a chat-model format for a sequence classifier, read from the artifact's own
    ``config.json`` ``architectures``: a ``transform.kind: reward`` run's export is
    ``AutoModelForSequenceClassification`` with one label, which scores answers and writes none,
    so llama.cpp, mlx-lm, torchao's and llm-compressor's chat checkpoints do not fit it. A LoRA
    adapter kept alone is read by its ``adapter_config.json`` ``task_type`` (``SEQ_CLS``), so it
    is refused before it is merged."""
    if is_adapter(model_dir):
        try:
            adp_cfg = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(adp_cfg, dict) and str(adp_cfg.get("task_type") or "").upper() == "SEQ_CLS":
            raise ActuatorRefusal(
                f"{model_dir} is a reward model adapter (SEQ_CLS): it scores answers rather than "
                f"writing them, so {form}, a format for chatting with a model, does not fit it. "
                f"Use it as a GRPO reward, or export its LoRA adapter with --adapter. Nothing was "
                f"exported."
            )
        return
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    names = config.get("architectures") if isinstance(config, dict) else None
    scorer = next(
        (name for name in names or () if str(name).endswith("ForSequenceClassification")), None
    )
    if scorer is not None:
        raise ActuatorRefusal(
            f"{model_dir} is a reward model ({scorer}): it scores answers rather than writing "
            f"them, so {form}, a format for chatting with a model, does not fit it. Use it as a "
            f"GRPO reward, rm:{model_dir}, or export its LoRA adapter with --adapter. Nothing was "
            f"exported."
        )


def _refuse_images(model_dir: Path, what: str) -> None:
    """Refuse a format that does not carry what a model reads images with, before anything
    converts: ``what`` says what this format's export of it would be. Such a model is one whose
    folder holds its processor (:func:`~actuator.adapters.loading.holds_processor`: the export of
    a run on rows with images holds one, a run on text alone does not, whatever its family). The
    refusal names what does load it whole, the merged model in transformers, with the classes
    :func:`~actuator.adapters.loading.loaders` gives a load that will be given images."""
    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import holds_processor, loaders

    if not holds_processor(model_dir):
        return
    try:
        import transformers  # noqa: F401 - only whether it is here
    except ImportError:  # the base install: the classes are not named, the refusal stands
        raise ActuatorRefusal(
            f"{model_dir} reads images as well as text, and {what}. The model itself loads "
            f"whole in transformers. Nothing was exported."
        ) from None
    config, _ = model_config(str(model_dir))  # an adapter kept alone: its original's
    model, encoder = loaders(None, config, images=True)
    raise ActuatorRefusal(
        f"{model_dir} reads images as well as text, and {what}. The model itself loads whole "
        f"in transformers: {model.__name__}.from_pretrained({str(model_dir)!r}) with "
        f"{encoder.__name__}.from_pretrained({str(model_dir)!r}). Nothing was exported."
    )


def refuse_dropped_output(model_dir: Path, outcome: str = "Nothing was exported.") -> None:
    """Refuse to convert to GGUF a checkpoint whose output layer is its own, not the embeddings
    again, and whose architecture is one the pinned converter drops that layer from
    (:data:`GGUF_DROPS_OUTPUT`): its ``config.json`` says untied and its weights hold the layer.
    ``outcome`` ends the refusal."""
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    names = config.get("architectures") if isinstance(config, dict) else None
    if (
        not names
        or names[0] not in GGUF_DROPS_OUTPUT
        or config.get("tie_word_embeddings") is not False
    ):
        return
    from huggingface_hub import get_local_safetensors_metadata
    from huggingface_hub.errors import NotASafetensorsRepoError

    try:
        stored = "lm_head.weight" in get_local_safetensors_metadata(model_dir).weight_map
    except NotASafetensorsRepoError:
        stored = True  # torch's own .bin files, whose names this does not read: the config's word
    if stored:
        raise ActuatorRefusal(
            f"{model_dir} has an output layer of its own, separate from its embeddings, and GGUF, "
            f"as llama.cpp's converter writes this family ({names[0]}), cannot hold one, so the "
            f"file (and Ollama's model) would answer differently: use the model as it is, in "
            f"transformers, or export it with --torchao. {outcome}"
        )


def run_export(path: str | Path, *, export_anyway: bool = False) -> tuple[Path, Path] | None:
    """The ``(run, model)`` association for a run or its model: its ``export-native``, or, with
    ``export_anyway`` (``actuator export --export-anyway``), the weights a run whose gate blocked
    the export keeps for its final measurement (``flows.SCORED_EXPORT``), which its receipt's
    ``export.kept`` identifies. Without ``export_anyway`` a blocked run's model is refused, naming
    the switch.

    A receipt associates its run-specific metadata with exact export bytes, not merely with the
    conventional ``export-native`` pathname.  Resolve that association only on export/push paths,
    where the metadata is consumed; receipt rendering deliberately remains a record-integrity
    check and does not hash a large model on every status read.  ``None`` means ``path`` is an
    arbitrary model, while a recognized run whose bytes no longer match refuses rather than
    silently shedding its receipt.
    """
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.pipeline import SCORED_EXPORT

    # Keep the spelling long enough to recognize ``RUN/export-native`` even when that directory
    # is replaced by a symlink; ``inspect_artifact`` resolves it before hashing the target bytes.
    candidate = Path(path).expanduser().absolute()
    if (candidate / "receipt.json").is_file():
        run, model = candidate, candidate / "export-native"
        if not model.is_dir():
            model = candidate / SCORED_EXPORT
            if not model.is_dir():
                raise ActuatorRefusal(
                    f"{run} holds no export-native: the run's gate blocked its export, and the "
                    f"model it scored is not kept there (`actuator explain {run}` says why)."
                )
    elif candidate.name in ("export-native", SCORED_EXPORT) and (
        candidate.parent / "receipt.json"
    ).is_file():
        run, model = candidate.parent, candidate
    else:
        return None

    blocked = model.name == SCORED_EXPORT
    if blocked:
        refuse_held(run, model, export_anyway=export_anyway)
    exported = read_receipt(run).get("export") or {}
    recorded = (exported.get("kept") or {}).get("digest") if blocked else exported.get("digest")
    try:
        current = inspect_artifact(model).digest
    except ExportRefused as exc:
        raise ActuatorRefusal(
            f"{model} is recognized as {run}'s {model.name}, but its current bytes cannot be "
            f"identified ({exc}). Refusing to use them with that run's metadata."
        ) from exc
    if not isinstance(recorded, str) or recorded != current:
        expected = recorded if isinstance(recorded, str) else "no recorded export digest"
        raise ActuatorRefusal(
            f"{model} is recognized as {run}'s {model.name}, but its current identity {current} "
            f"does not match the receipt ({expected}). Refusing to use these bytes with that "
            f"run's gate, training, calibration, or model-card metadata."
        )
    return run, model


_KEPT = (
    ("export-native", False),
    ("export-adapter", False),
    ("export-native.scoring", True),
    ("adapter", True),
    ("model", False),
)
"""The folders a run or a job keeps its model in, by the writers' names, and whether a model there
is one its gate held back: ``export-native`` (merged or full weights), ``export-adapter`` (the
LoRA adapter alone, ``--export adapter``, the default: ``appliance._save_single_process_artifact``,
``pipeline._after_training``), ``export-native.scoring`` and ``adapter`` (what a run whose gate
blocked its export keeps, ``flows.SCORED_EXPORT`` and ``flows.ADAPTER_DIR``), and ``model`` (what
``actuator merge`` and ``actuator abliterate`` write)."""


def _holds_model(folder: Path) -> bool:
    return (folder / "config.json").is_file() or (folder / "adapter_config.json").is_file()


def kept_model(run_dir: str | Path) -> tuple[Path, bool] | None:
    """The model a run kept, ``(folder, held)``: the folder its receipt's export names (the one
    the run wrote), else, where its gate held the export back, the one it kept for that
    (``export.kept``), ``held`` true; each found by its name in the run's folder, so a run that
    was moved is still found. Without a receipt that names one, the first of :data:`_KEPT` that
    holds a model (its ``config.json``, or a LoRA adapter's ``adapter_config.json``). ``None``
    where the run kept none. The one rule chat, export and judging find a run's model by."""
    run = Path(run_dir)
    exported: dict = {}
    receipt = run / "receipt.json"
    if receipt.is_file():
        try:
            document = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            document = {}
        exported = (document.get("export") if isinstance(document, dict) else None) or {}
    named: list[tuple[str, bool]] = []
    if exported.get("performed") and exported.get("path"):
        named.append((Path(str(exported["path"])).name, False))
    kept = exported.get("kept") or {}
    if exported.get("blocked") and isinstance(kept, dict) and kept.get("path"):
        named.append((Path(str(kept["path"])).name, True))
    for name, held in (*named, *_KEPT):
        if _holds_model(run / name):
            return run / name, held
    return None


def is_adapter(model_dir: str | Path) -> bool:
    """Whether ``model_dir`` holds a LoRA adapter alone: an adapter's configuration and no
    model's ``config.json`` of its own."""
    folder = Path(model_dir)
    return (folder / "adapter_config.json").is_file() and not (folder / "config.json").is_file()


def run_adapter(
    path: str | Path, *, export_anyway: bool = False
) -> tuple[Path, Path, bool] | None:
    """``(run, adapter, held)`` where ``path`` is the LoRA adapter a run kept as its model
    (:func:`kept_model`: ``export-adapter``, or the ``adapter`` a run whose gate blocked its
    export kept), or any other LoRA adapter inside a run whose gate blocked its export
    (:func:`held_back_by`: the adapter beside its scored weights, a checkpoint), held, ``None``
    for anything else. The kept model's bytes are checked against the identity the receipt
    recorded for them (``export.digest``, or ``export.kept.digest`` where held), as
    :func:`run_export` checks a run's ``export-native``; the receipt records none for another
    folder. A held adapter is refused without ``export_anyway``, naming the switch."""
    from actuator.audit.receipt import read_receipt

    candidate = Path(path).expanduser().absolute()
    run = candidate.parent
    if not is_adapter(candidate):
        return None
    found = kept_model(run) if (run / "receipt.json").is_file() else None
    if found is None or found[0].name != candidate.name:
        # Not the model the run kept, but inside a run whose gate blocked its export (the
        # adapter kept beside its scored weights, a checkpoint): held as the run's model is.
        blocked = held_back_by(candidate)
        if blocked is None:
            return None
        refuse_held(blocked, candidate, export_anyway=export_anyway)
        return blocked, candidate, True  # its receipt records no identity for this folder
    held = found[1]
    if held:
        refuse_held(run, candidate, export_anyway=export_anyway)
    exported = read_receipt(run).get("export") or {}
    adapter_path_str = exported.get("adapter_path")
    if (
        not held
        and isinstance(exported.get("adapter_digest"), str)
        and adapter_path_str
        and Path(str(adapter_path_str)).name == candidate.name
    ):
        recorded = exported.get("adapter_digest")
    else:
        recorded = (exported.get("kept") or {}).get("digest") if held else exported.get("digest")
    try:
        current = inspect_artifact(candidate).digest
    except ExportRefused as exc:
        raise ActuatorRefusal(
            f"{candidate} is recognized as {run}'s {candidate.name}, but its current bytes cannot "
            f"be identified ({exc}). Refusing to use them with that run's metadata."
        ) from exc
    if not isinstance(recorded, str) or recorded != current:
        expected = recorded if isinstance(recorded, str) else "no recorded digest"
        raise ActuatorRefusal(
            f"{candidate} is recognized as {run}'s {candidate.name}, but its current identity "
            f"{current} does not match the receipt ({expected}). Refusing to use these bytes "
            f"with that run's metadata."
        )
    return run, candidate, held


def _conversion_blocked(folder: Path) -> bool:
    """Whether a conversion folder's export checks hold its model back: missing or unreadable
    ``gates.json``, non-empty ``blocked`` list, or an ``against-1/receipt.json`` that fails
    integrity verification or has a blocking ship gate."""
    gates_path = folder / "gates.json"
    if not gates_path.is_file():
        return True
    try:
        gates = json.loads(gates_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(gates, dict):
        return True
    blocked = gates.get("blocked")
    if not isinstance(blocked, list) or bool(blocked):
        return True
    for key, filename in (("chat_check", "chat_check.json"), ("niah", "niah_report.json")):
        entry = gates.get(key)
        expected = entry is not None and entry != "skipped"
        report_path = folder / filename
        if not expected and not report_path.is_file():
            continue
        if isinstance(entry, dict) and entry.get("blocks_export") is True:
            return True
        if not report_path.is_file():
            return True
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        if not isinstance(rep, dict) or rep.get("blocks_export") is not False:
            return True
    against = folder / "against-1"
    judge_entry = gates.get("judge")
    judge_expected = judge_entry is not None and judge_entry != "skipped"
    if judge_expected and not (against / "receipt.json").is_file():
        return True
    if (against / "receipt.json").is_file():
        from actuator.audit.receipt import ReceiptError, read_receipt, verify_receipt

        try:
            doc = read_receipt(against)
            _, problems = verify_receipt(against, doc)
        except (ReceiptError, OSError, ValueError):
            return True
        if problems:
            return True
        gate = doc.get("ship_gate") if isinstance(doc, dict) else None
        gate = gate if isinstance(gate, dict) else {}
        if gate.get("blocks_export") or gate.get("status") in (
            "regressed",
            "blocked",
            "generation_warning",
        ):
            return True
    return False


def held_back_by(path: str | Path) -> Path | None:
    """The run or conversion folder ``path`` is inside (the nearest folder above it that holds a
    receipt or conversion record), where that run's gate blocked its export (a training receipt's
    ``export.blocked``, or a conversion's ``gates.json`` / ``against-1/receipt.json``); ``None``
    anywhere else. Whatever such a run keeps (its scored weights, the adapter beside them, a
    checkpoint, or a converted model) is exported or uploaded only as the run's own model is:
    with ``--export-anyway``, marked as blocked."""
    for folder in Path(path).expanduser().absolute().parents:
        receipt = folder / "receipt.json"
        if receipt.is_file():
            try:
                document = json.loads(receipt.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            exported = (document.get("export") if isinstance(document, dict) else None) or {}
            return folder if exported.get("blocked") else None
        if (folder / "convert_manifest.json").is_file() or (folder / "gates.json").is_file():
            return folder if _conversion_blocked(folder) else None
    return None


def refuse_held(run: Path, model: Path, *, export_anyway: bool) -> None:
    """Refuse a model the gate of the run in ``run`` held back (``model``, what it kept) unless
    ``export_anyway`` (``--export-anyway``), naming the switch."""
    if export_anyway:
        return
    if not (run / "receipt.json").is_file() and (
        (run / "convert_manifest.json").is_file() or (run / "gates.json").is_file()
    ):
        why = (
            f"see {run / 'gates.json'}"
            if (run / "gates.json").is_file()
            else f"its checks have not finished ({run / 'gates.json'} is missing)"
        )
        raise ActuatorRefusal(
            f"The conversion in {run} did not clear its export checks ({why}), so its model, "
            f"kept in {model}, is not exported unless you ask: `actuator export {model} "
            f"--export-anyway` with a format (or `actuator push {model} --export-anyway`) "
            f"exports it anyway, marked as blocked. Nothing was done."
        )
    raise ActuatorRefusal(
        f"The gate of the run in {run} blocked its export, so its model, kept in {model}, is not "
        f"exported unless you ask: `actuator explain {run}` says why it was blocked, and "
        f"`actuator export {model} --export-anyway` with a format (or `actuator push {model} "
        f"--export-anyway`) exports it anyway, marked as blocked. Nothing was done."
    )


def merges_here() -> bool:
    """Whether a LoRA adapter kept alone can be merged onto its original here (:func:`merged`):
    where the training engine (torch, transformers and PEFT, ``engine.unavailable``) is installed.
    The merge places its base on this computer's NVIDIA GPUs where it has any, else whole in its
    memory (``methods.merge_onto_base``)."""
    from actuator import engine

    return engine.unavailable("trl") is None


def merged(
    run_dir: str | Path | None,
    adapter: str | Path,
    into: str | Path,
    *,
    recipe: Any = None,
) -> Path:
    """The LoRA adapter ``adapter`` (of the run in ``run_dir``; ``None`` for an adapter of no
    run) merged onto the model it started from, written to the new folder ``into``, for every
    format but the adapter itself and as ``--merged``'s checkpoint: the merge a 4-bit or sharded
    run's adapter gets before its final measurement (``methods.merged_export``, in a process of
    its own through ``pipeline.run_measurement``, which frees its memory when it ends), so a key
    of the adapter that does not land is refused rather than exported as the untouched base. The
    base loads as the run's did (:func:`_merge_load`). Unsloth's ``save_pretrained_gguf`` and
    Axolotl's ``merge-lora`` likewise merge a LoRA run into 16-bit weights before converting. The
    trained model's special tokens and generation config are the run's record of them
    (``flows.TRAINED_FILE``) where it wrote one, else transformers' own alignment of them with
    the run's tokenizer, which its trainer made at the start of training
    (``methods.merge_onto_base``). Needs the training engine (:func:`merges_here`)."""
    from actuator import engine

    missing = engine.unavailable("trl")
    if missing is not None:
        raise missing
    from actuator.recipes.pipeline import TRAINED_FILE, run_measurement

    run = Path(run_dir) if run_dir is not None else None
    load = _merge_load(run, Path(adapter), recipe=recipe)
    trained = None
    if run is not None and (run / TRAINED_FILE).is_file():
        trained = json.loads((run / TRAINED_FILE).read_text(encoding="utf-8")).get("merge")
    print(f"Merging the trained adapter onto {load['model']} ...", flush=True)
    run_measurement(
        {
            **{key: load[key] for key in ("model", "tokenizer", "dtype", "model_args")},
            "chat_template": load["chat_template"],
            "merge": {
                "kind": load["kind"],
                "vllm": load["vllm"],
                "adapter": str(Path(adapter)),
                "trained": trained,
                "export": str(Path(into)),
            },
        },
        "the trained adapter",
        doing="Merging",
    )
    return Path(into)


def _merge_load(
    run: Path | None,
    adapter: Path,
    *,
    recipe: Any = None,
) -> dict[str, Any]:
    """How the merge loads the model ``adapter`` goes onto (:func:`merged`): as the run's own
    recipe loaded it (an in-hand ``recipe``, its ``recipe.yaml``, else the file its receipt names:
    :func:`_original_load`, the run's ``kind``, and the class its checkpoint declares where its
    model was synced to vLLM, ``appliance.synced_to_vllm``); where there is no recipe (a run that
    kept none, or an adapter of no run), the original the one rule names
    (:func:`~actuator.adapters.inference.transformers.adapter_base`) loaded as the run's receipt
    records it, where there is one: ``training.model_args`` and ``training.precision.dtype``, the chat
    template and tokenizer its sources resolved (``provenance.original_sources``' ``effective``)
    and ``run.transform``; else a reward model's adapter (``task_type`` ``SEQ_CLS``) as one."""
    resolved = recipe if recipe is not None else (_run_recipe(run) if run is not None else None)
    if resolved is not None:
        from actuator.adapters.trl.appliance import synced_to_vllm

        return {
            **_original_load(resolved),
            "kind": resolved.transform.kind,
            "vllm": synced_to_vllm(resolved),
        }
    from actuator.adapters.inference.transformers import adapter_base, named
    from actuator.audit.receipt import read_receipt

    base = adapter_base(str(adapter))
    if base is None:
        raise ActuatorRefusal(
            f"{adapter} is a LoRA adapter that names no model it goes onto "
            f"(base_model_name_or_path in its adapter_config.json), so it cannot be merged onto "
            f"one. Export the adapter itself with --adapter. Nothing was exported."
        )
    receipt = read_receipt(run) if run is not None and (run / "receipt.json").is_file() else {}
    training = receipt.get("training") or {}
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    effective = {
        role: record.get("effective") for role, record in sources.items() if isinstance(record, dict)
    }
    kind = (receipt.get("run") or {}).get("transform")
    if kind is None:
        try:
            task = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            task = {}
        kind = "reward" if str(task.get("task_type") or "").upper() == "SEQ_CLS" else None
    return {
        "model": named(base),
        "tokenizer": effective.get("tokenizer"),
        "dtype": (training.get("precision") or {}).get("dtype") or training.get("dtype"),
        "model_args": dict(training.get("model_args") or {}),
        "chat_template": effective.get("chat_template"),
        "kind": kind,
        "vllm": False,
    }


def _run_recipe(run: Path) -> Any | None:
    """The recipe the run in ``run`` ran (its ``recipe.yaml``, else the file its receipt names),
    or ``None`` where neither is there."""
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.schema import load_recipe

    written = run / "recipe.yaml"
    receipt = read_receipt(run) if (run / "receipt.json").is_file() else {}
    source = (receipt.get("run") or {}).get("source")
    recipe_file = written if written.is_file() else Path(str(source)) if source else None
    if recipe_file is None or not recipe_file.is_file():
        return None
    return load_recipe(recipe_file)


def _original_load(recipe: Any) -> dict[str, Any]:
    """How a run's original model loads, as its measurement and merge load it
    (``adapters/trl/measure``): ``model``, ``tokenizer``, ``dtype``, ``model_args`` and
    ``chat_template``."""
    from actuator.adapters.trl.appliance import template_source

    return {
        "model": recipe.model,
        "tokenizer": recipe.tokenizer,
        "dtype": recipe.trainer_settings.dtype,
        "model_args": dict(recipe.model_args),
        "chat_template": template_source(recipe),
    }


def adapter_load(adapter: str | Path) -> dict[str, Any] | None:
    """How the measurement loads the LoRA adapter in ``adapter`` (a folder, a run's adapter kept
    alone among them, or a Hub repository holding one), or ``None`` where it names a whole model:
    onto its original (the one rule,
    :func:`~actuator.adapters.inference.transformers.adapter_base`), loaded as its run loaded it
    where it is a run's (the run's recipe, :func:`_original_load`, but for the dtype, which the
    judgement sets), with the adapter's own tokenizer where its run saved one beside it, then
    merged in memory, the model the run's export of it is (``measure``'s ``adapter``). Needs no
    GPU of a kind: every format but the adapter writes a merge to disk (:func:`merged`); a
    judgement does not."""
    from actuator.adapters.inference.transformers import adapter_base, named

    folder = Path(adapter)
    if folder.is_dir() and not is_adapter(folder):
        return None
    base = adapter_base(str(adapter))
    if base is None:
        return None
    found = (  # its bytes, checked as an export checks them
        run_adapter(folder, export_anyway=True) if folder.is_dir() else None
    )
    recipe = _run_recipe(found[0]) if found is not None else None
    load = {"model": named(base), "tokenizer": None} if recipe is None else _original_load(recipe)
    load.pop("dtype", None)
    if (folder / "tokenizer_config.json").is_file():
        load["tokenizer"] = str(folder)
    return {**load, "adapter": str(adapter)}


def training_rows(run_dir: str | Path) -> Path | None:
    """The file the run trained on (``run.dataset`` in its receipt: ``actuator train``'s split,
    ``<run>/data/train.jsonl``), or ``None`` when that is not a file on this computer (a Hub
    dataset a recipe named)."""
    if not (Path(run_dir) / "receipt.json").is_file():
        return None
    from actuator.audit.receipt import read_receipt

    dataset = (read_receipt(run_dir).get("run") or {}).get("dataset")
    path = Path(str(dataset)).expanduser() if dataset else None
    return path if path is not None and path.is_file() else None


def system_prompt(run_dir: str | Path) -> str | None:
    """The run's ``transform.system_prompt``, or ``None``. The data step writes it into every row
    of the split the run trained on and records it in that split's ``split.json``, beside the
    rows :func:`training_rows` finds; a recipe naming one runs only on a split recording the same
    text (``recipes/compile.py``, ``_refuse_unwritten_system_prompt``)."""
    rows = training_rows(run_dir)
    if rows is None:
        return None
    try:
        record = json.loads((rows.parent / "split.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text = record.get("system_prompt") if isinstance(record, dict) else None
    return text if isinstance(text, str) and text else None


def qat_scheme(run_dir: str | Path) -> str | None:
    """The ``training.qat_scheme`` the run trained for, as its receipt's training block records
    it (``adapters/trl/readback.py``, ``qat_scheme``), or ``None``."""
    if not (Path(run_dir) / "receipt.json").is_file():
        return None
    from actuator.audit.receipt import read_receipt

    scheme = (read_receipt(run_dir).get("training") or {}).get("qat_scheme")
    return str(scheme) if scheme else None


def trained_as_chat(
    run_dir: str | Path,
    rows_file: str | Path,
    *,
    recipe: Any = None,
) -> bool:
    """Whether the run in ``run_dir`` trained its text prompts and answers, the rows in
    ``rows_file`` (:func:`training_rows`), as chat turns laid out by the chat template: the
    training engine's own rule (``appliance.trained_as_chat``, which keeps rows that already
    hold the template's markup as text), asked of the run's recipe on those rows. ``False``
    where the run kept no recipe."""
    resolved = recipe if recipe is not None else _run_recipe(Path(run_dir))
    if resolved is None:
        return False
    from actuator.adapters.trl.appliance import trained_as_chat as engine_rule

    on_rows = resolved.transform.model_copy(update={"dataset": str(rows_file)})
    return engine_rule(resolved.model_copy(update={"transform": on_rows}))


def calibration_texts(
    model_dir: str | Path,
    rows_file: str | Path,
    limit: int = CALIBRATION_ROWS,
    *,
    chat: bool = False,
) -> list[str]:
    """Up to ``limit`` of the training rows in ``rows_file`` (:func:`training_rows`), each as the
    run trained it, the form the data step wrote it in, as TRL reads it (TRL 1.14.2
    ``sft_trainer.py:1552-1615``): a conversation rendered by the trained model's chat template
    when it has one, as Ollama and LM Studio frame a chat, and its turns one per line without
    one; a ``text`` row as its text, and a text prompt followed by its answer (the answer the run
    trained toward), each ended by the end-of-sequence token TRL appends to a text row and a text
    answer (``sft_trainer.py:1520-1531``, ``dpo_trainer.py:1042-1055``, ``kto_trainer.py:1061-1066``).
    With ``chat`` (the run trained such rows as chat turns, :func:`trained_as_chat`), a text
    prompt and its answer are one user turn and one assistant turn
    (``actuator.data.rows.conversational``), rendered as a conversation is.
    The tokenizer is the one :func:`~actuator.adapters.loading.loaders` gives a
    load that belongs to no run and is given no images: the rows are rendered as text."""
    from actuator.adapters.inference.transformers import adapter_base, model_config
    from actuator.adapters.loading import loaders
    from actuator.data.rows import conversational, validate

    rows = validate(rows_file)  # a split part is read by the shape its split.json records
    config, _ = model_config(str(model_dir))
    _, tokenizer_class = loaders(None, config)
    if (Path(model_dir) / "tokenizer_config.json").is_file():
        tokenizer = tokenizer_class.from_pretrained(model_dir)
    else:
        base_info = adapter_base(str(model_dir))
        if base_info is not None:
            tokenizer = tokenizer_class.from_pretrained(base_info[0], revision=base_info[1])
        else:
            tokenizer = tokenizer_class.from_pretrained(model_dir)
    answer = {"prompt-completion": "completion", "unpaired-preference": "completion"}
    answer["preference"] = "chosen"  # the answer the run trained toward
    eos = tokenizer.eos_token or ""

    def ended(text: str) -> str:  # TRL's add_eos: unless the text already ends in it
        return text if text.endswith(eos) else text + eos

    texts = []
    for row in rows.rows[:limit]:
        if rows.shape == "text":
            texts.append(ended(str(row["text"])))
            continue
        if chat:
            row = conversational(row, rows.shape)
        if rows.shape == "messages":
            turns = list(row["messages"])
        else:
            prompt, reply = row.get("prompt"), row.get(answer.get(rows.shape))
            if isinstance(prompt, str):  # text, as TRL trains it (prompt + completion + its end)
                texts.append(prompt + (ended(reply) if isinstance(reply, str) else ""))
                continue
            turns = [*(prompt or []), *(reply or [])]
        if tokenizer.chat_template:
            texts.append(tokenizer.apply_chat_template(turns, tokenize=False))
        else:
            texts.append("\n".join(str(turn.get("content", "")) for turn in turns))
    return texts


def ollama_names(name: str, types: Sequence[str]) -> list[str]:
    """The Ollama model each GGUF type becomes: ``name`` itself for one type; for several, one tag
    per type (``name:q8_0``, or ``name:tag-q8_0`` when ``name`` has a tag), the Ollama library's
    own naming (``qwen2.5:7b-instruct-q4_K_M``). Refused before anything converts when Ollama
    would refuse a name, which it otherwise does only at ``ollama create``, minutes later."""
    if len(types) == 1:
        names = [name]
    else:
        head, colon, tag = name.rpartition(":")
        base, tag = (head, f"{tag}-") if colon and "/" not in tag else (name, "")
        names = [f"{base}:{tag}{kind}" for kind in types]
    for each in names:
        if not _OLLAMA_NAME.fullmatch(each):
            raise ActuatorRefusal(
                f"--ollama {name}: Ollama would refuse the name {each}. A name is letters, digits, "
                f"_, - and ., starting with a letter, a digit or _, at most 80 characters (a "
                f"namespace/ before it and a :tag after it follow the same rule). Choose another "
                f"name. Nothing was exported.",
                code="ollama_name_invalid",
                facts={"name": name},
            )
    return names


def ollama_listed() -> list[str] | None:
    """The models Ollama has, as ``ollama list`` names them (its first column, under its ``NAME``
    heading); ``None`` where Ollama is not installed or did not answer (its server not running,
    which ``ollama create`` needs too)."""
    ollama = shutil.which("ollama")
    if ollama is None:
        return None
    try:
        done = subprocess.run(
            [ollama, "list"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    rows = (line.split() for line in done.stdout.splitlines())
    return [row[0] for row in rows if row and row[0] != "NAME"]


def _ollama_key(name: str) -> tuple[str, str, str, str]:
    """``(host, namespace, model, tag)`` of an Ollama name, the parts Ollama leaves out filled in
    as it fills them (``registry.ollama.ai``, ``library``, ``latest``; ``types/model/name.go``
    ``DefaultName``), in lower case: Ollama compares names without case (``Name.EqualFold``), so
    ``Sample`` and ``sample:latest`` are one model."""
    rest = re.sub(r"^[A-Za-z]+://", "", name)
    head, colon, tag = rest.rpartition(":")
    if colon and "/" not in tag:
        rest = head
    else:
        tag = "latest"
    parts = rest.split("/")
    host, namespace = "registry.ollama.ai", "library"
    if len(parts) >= 3:
        host, namespace = parts[-3], parts[-2]
    elif len(parts) == 2:
        namespace = parts[0]
    return host.lower(), namespace.lower(), parts[-1].lower(), tag.lower()


def ollama_taken(names: Sequence[str]) -> list[str] | None:
    """Those of ``names`` Ollama already has (:func:`ollama_listed`, compared as Ollama compares
    names, :func:`_ollama_key`), which ``ollama create`` would replace without a word; ``None``
    where Ollama cannot be asked (not installed, or not answering)."""
    listed = ollama_listed()
    if listed is None:
        return None
    have = {_ollama_key(each) for each in listed}
    return [name for name in names if _ollama_key(name) in have]


def refuse_taken_ollama(names: Sequence[str], *, replace: bool) -> None:
    """Refuse, before anything converts, adding a model to Ollama under a name Ollama already has
    (:func:`ollama_taken`), unless ``replace`` (``--replace``) says to replace it. Where Ollama
    does not answer, nothing is refused yet: ``actuator export`` asks again just before ``ollama
    create`` and adds nothing it cannot check, so a model added while it ran is kept too."""
    taken = None if replace else ollama_taken(names)
    if taken:
        one = len(taken) == 1
        raise ActuatorRefusal(
            f"Ollama already has a model named {', '.join(taken)}, which adding this model under "
            f"{'that name' if one else 'those names'} would replace. Choose another --ollama "
            f"name, or add --replace to replace {'it' if one else 'them'}. Nothing was exported.",
            code="ollama_name_taken",
            facts={"names": taken},
        )


def refuse_without_ollama() -> None:
    """Refuse adding a model to Ollama (``--ollama``) where Ollama is not installed, before
    anything is merged or converted: a model is never said to be added when it was not."""
    if shutil.which("ollama") is None:
        raise ActuatorRefusal(
            "--ollama adds the model to Ollama, which is not installed on this computer. Install "
            "it from https://ollama.com/download and export again, or export the file alone, "
            "without --ollama. Nothing was exported.",
            code="ollama_missing",
        )


def _converter(converter: str | None, *, tools: Path | None = None) -> tuple[list[str], str, str]:
    """The command that runs a GGUF converter, its name for the record, and what a ``--converter``
    needs, said with its refusals. ``tools``: where llama.cpp's tools are (``gguf``'s
    :func:`~actuator.actuators._gguf_tools.ensure_tools`), else :func:`_tools`."""
    if converter is None:
        # Run under this interpreter so the transformers version that wrote the tokenizer also
        # reads it (older transformers cannot parse list-valued extra_special_tokens). The script
        # prepends its own gguf-py on sys.path; [trl] installs the rest.
        root = tools if tools is not None else _tools()
        script = root / "convert" / "convert_hf_to_gguf.py"
        if not script.is_file():
            install, remedies = _installer()
            raise ActuatorRefusal(
                f"nothing was exported: llama.cpp's GGUF converter is not installed beside this "
                f"Actuator (looked in {root}). {install}; or give your own with --converter.",
                code="export_tools_missing",
                facts=tools_facts("convert_hf_to_gguf.py", root),
                remedies=remedies,
            )
        return [sys.executable, "-B", str(script)], f"{sys.executable} {script}", ""
    # What the converter needs, said with either refusal: the interpreter a .py runs under, and
    # the documented command for llama.cpp's own environment (docs/usage.md, the export row).
    needs = (
        f"A .py converter runs under this Python ({sys.executable}) and needs its requirements "
        f"installed there; to use llama.cpp's own environment, give the command that runs it, "
        f'for example --converter "/path/to/llama.cpp/.venv/bin/python '
        f'/path/to/llama.cpp/convert_hf_to_gguf.py".'
    )
    path = Path(converter)
    if path.is_file():  # a script: a .py runs under this interpreter
        command = [sys.executable, str(path)] if path.suffix == ".py" else [str(path)]
    else:  # the command that runs it, as given (llama.cpp's own Python, say)
        command = shlex.split(converter)
        if not command or shutil.which(command[0]) is None:
            raise ActuatorRefusal(
                f"--converter {converter} is neither a file nor a command whose program exists. "
                f"Give the path of a GGUF converter, for example llama.cpp's "
                f"convert_hf_to_gguf.py. {needs}"
            )
    return command, converter, needs


def _tokenizer_size(model_dir: Path) -> int | None:
    """How many token ids ``tokenizer.json`` uses, added tokens included: its vocabulary's length,
    or one past the highest added token's id when that is more. ``None`` when the file cannot be
    read, which skips the check."""
    try:
        spec = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        size = len(spec["model"]["vocab"])
        for added in spec.get("added_tokens", []):
            size = max(size, added["id"] + 1)
        return size
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _has_chat_template(model_dir: Path) -> bool:
    """Whether a chat template was saved with the model, in either ``chat_template.jinja`` or
    ``tokenizer_config.json``'s ``chat_template``; an unreadable config is treated as absent."""
    if (model_dir / "chat_template.jinja").is_file():
        return True
    try:
        saved = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        return bool(saved["chat_template"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _gguf_share(kind: str) -> float:
    """Upper-bound estimate of one output's size as a share of the 16-bit file's: its own width
    for an unquantized type, nominal bits plus 1.5 for block scales for a quantized one, or a full
    copy for a type whose name specifies neither."""
    if kind in GGUF_UNQUANTIZED:
        return 2.0 if kind == "f32" else 1.0
    nominal = _NOMINAL_BITS.match(kind)
    return (int(nominal.group(1)) + 1.5) / 16 if nominal else 1.0


def _dynamic_gguf_peak_share() -> float:
    """Upper-bound share of the 16-bit model size for the largest dynamic GGUF candidate tier."""
    from actuator.actuators import dynamic_gguf

    peak = _gguf_share("q6_k")
    for tier in dynamic_gguf.DYNAMIC_TIERS:
        peak = max(peak, _gguf_share(tier.base_type))
        for role_type in tier.role_types.values():
            peak = max(peak, _gguf_share(role_type))
    return min(1.0, peak)


def _preflight(
    model_dir: Path,
    out: Path,
    types: Sequence[str],
    direct: bool,
    *,
    dynamic: bool = False,
    max_kld: bool = False,
) -> None:
    """Preflight vocabulary, chat-template, and disk-space checks before GGUF conversion."""
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        config = {}
    vocab = config.get("vocab_size") if isinstance(config, dict) else None
    tokens = _tokenizer_size(model_dir)
    if isinstance(vocab, int) and tokens and tokens > vocab:
        raise ActuatorRefusal(
            f"The model's tokenizer has {tokens} tokens, but its config.json gives the model room "
            f"for {vocab}, so llama.cpp cannot convert it: tokens were added without resizing the "
            f"model's embeddings. Resize them (transformers' resize_token_embeddings) and save "
            f"the model again. Nothing was exported."
        )
    if not _has_chat_template(model_dir):
        print(
            f"  warning: {model_dir} has no chat template, so Ollama and LM Studio will frame "
            f"your chats with a default one, which usually makes a fine-tuned model answer worse.",
            file=sys.stderr,
        )
    # Estimate peak temporary disk headroom: intermediate 16-bit GGUF plus requested outputs, or
    # for dynamic GGUF the largest candidate tier (and concurrent trial + cached winner files
    # during --max-kld search).
    weights = sum(
        path.stat().st_size
        for path in model_dir.iterdir()
        if path.suffix in (".safetensors", ".bin") and path.is_file()
    )
    if direct:
        need = weights
    elif dynamic:
        tier_share = _dynamic_gguf_peak_share()
        concurrent_copies = 2.0 if max_kld else 1.0
        need = weights + concurrent_copies * weights * tier_share
    else:
        need = weights + sum(weights * _gguf_share(kind) for kind in types)
    disk = next(parent for parent in (out, *out.parents) if parent.exists())
    free = shutil.disk_usage(disk).free
    if free < need:
        raise ActuatorRefusal(
            f"{disk} has {free / 1e9:.1f} GB free, and this export needs about {need / 1e9:.1f} GB "
            f"while it converts. Free some space, or give an --out on a disk with more room. "
            f"Nothing was exported."
        )


EXPORT_LOG = ".export.log"
"""Added to the name of a GGUF export's directory ``DIR``, the file ``DIR.export.log`` beside it
that holds the converter's, ``llama-imatrix``'s and ``llama-quantize``'s own output, and the
comparison's (``llama-perplexity``, ``llama-bench``), each after its command line, when
:func:`gguf` is given a log (``actuator export --gguf`` without ``-v``).
Beside the directory, never in it: a GGUF export's directory holds only the export, which
``actuator push`` uploads as it is, and the log names this computer's folders."""

_TAIL = 30
"""The last lines of that log printed when a program fails, as ``cli/launch`` prints the vLLM
server's."""


def _show_tail(log: Path) -> None:
    """Print the last lines of ``log`` (:data:`_TAIL`) and its path here, so the refusal that
    follows can say that a program's output is above."""
    tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-_TAIL:]
    print("\n".join([*tail, f"(the whole output is in {log})"]), file=sys.stderr)


def _start(line: Sequence[str], log: Path | None, cwd: Path | None = None) -> None:
    """Run one program the export starts, in ``cwd`` when given, raising ``CalledProcessError``
    when it fails. Without ``log`` its output reaches this terminal as it runs; with one it is
    appended there after its command line, and when it fails :func:`_show_tail` prints the log's
    last lines and its path here first, so the error that follows can say that its output is
    above."""
    if log is None:
        subprocess.run(list(line), check=True, cwd=cwd)
        return
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"$ {shlex.join(line)}\n")
        stream.flush()  # before the program writes to the same file
        done = subprocess.run(
            list(line), stdout=stream, stderr=subprocess.STDOUT, check=False, cwd=cwd
        )
    if done.returncode != 0:
        _show_tail(log)
        raise subprocess.CalledProcessError(done.returncode, list(line))


_MTP_FAMILY = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"}
)
"""The ``model_type`` values whose llama.cpp converter class takes the multi-token prediction
block (b11669 ``conversion/qwen.py:278-357``, ``_QwenMtpMixin``)."""


def _needs_no_mtp(model_dir: Path) -> bool:
    """Whether llama.cpp's converter must be told ``--no-mtp`` for ``model_dir``: a Qwen3.5 or
    Qwen3-Next checkpoint that holds no ``mtp.`` tensors. The converter adds the block's layers
    whenever it is not told so: ``mtp_num_hidden_layers`` from the configuration, else the count
    of ``mtp.`` tensors it saw, asserting there was one (b11669 ``conversion/qwen.py:300-306``).
    transformers never loads those tensors (``_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]``,
    5.15.1 ``modeling_qwen3_5.py:804,1577``, ``modeling_qwen3_5_moe.py:888,1764``,
    ``modeling_qwen3_next.py:876``), so a checkpoint it saves (a merged fine-tune, an
    ``actuator convert`` model) has none, whatever its configuration says. An ``actuator convert``
    model's configuration names no ``mtp_num_hidden_layers``, so without the flag the converter
    stops at that assertion. A re-saved fine-tune's still names one, and without the flag the file
    declares a prediction layer whose tensors it lacks (b11669 loaded such a file of a re-saved
    Qwen3.5-4B and answered as the flagged file did). So the tensors decide, never the
    configuration. Weights that cannot be read (torch's ``.bin``) leave the converter's own rule."""
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or config.get("model_type") not in _MTP_FAMILY:
        return False
    from huggingface_hub import get_local_safetensors_metadata
    from huggingface_hub.errors import NotASafetensorsRepoError

    try:
        names = get_local_safetensors_metadata(model_dir).weight_map
    except (NotASafetensorsRepoError, OSError, ValueError):
        return False
    return not any(name.startswith(("mtp.", "model.mtp.")) for name in names)


def _strip_zero_qwen35_output_biases(gguf_path: Path) -> int:
    """Drop all-zero ``blk.*.attn_output.bias`` tensors from a ``qwen35`` GGUF.

    ``transformers`` ``Qwen3_5Attention`` allocates ``o_proj.bias`` whenever
    ``attention_bias=True`` (e.g., Qwen2/Qwen2.5 hybrids that have q/k/v biases but no
    source ``o_proj.bias``), and ``convert_hf_to_gguf.py`` emits ``blk.*.attn_output.bias``.
    ``llama.cpp`` b11669's ``qwen35`` loader loads ``attn_q/k/v.bias`` but never loads
    ``attn_output.bias``, failing with ``done_getting_tensors: wrong number of tensors``.
    When those output biases are exact zero, omitting them is mathematically lossless; if
    any output bias is non-zero, refuse loudly rather than silently dropping real weights.
    """
    import math

    from actuator.compress import _gguf_io as gio

    hdr = gio.read_gguf_header(gguf_path)
    if gio.kv_get(hdr, "general.architecture") != "qwen35":
        return 0
    targets = [
        t
        for t in hdr.tensors
        if t.name.startswith("blk.") and t.name.endswith(".attn_output.bias")
    ]
    if not targets:
        return 0

    with gguf_path.open("rb") as fh:
        for tensor in targets:
            count = 1
            for dim in tensor.dims:
                count *= int(dim)
            fh.seek(hdr.tensor_abs_offset(tensor))
            raw = fh.read(tensor.nbytes)
            if len(raw) != tensor.nbytes:
                raise ActuatorRefusal(
                    f"Truncated tensor {tensor.name!r} while inspecting {gguf_path}.",
                    code="runtime_failed",
                    facts={"tensor": tensor.name, "path": str(gguf_path)},
                )
            if tensor.ggml_type == 0:  # f32
                vals = struct.unpack(f"<{count}f", raw)
            elif tensor.ggml_type == 1:  # f16
                vals = struct.unpack(f"<{count}e", raw)
            elif tensor.ggml_type == 30:  # bf16
                raw_u16 = struct.unpack(f"<{count}H", raw)
                vals = tuple(
                    struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in raw_u16
                )
            else:
                raise ActuatorRefusal(
                    f"Cannot export {gguf_path} to llama.cpp qwen35 GGUF: unexpected type "
                    f"{tensor.type_name!r} for {tensor.name!r} (llama.cpp's qwen35 loader "
                    "does not load attn_output.bias tensors).",
                    code="compat_conflict",
                    facts={"tensor": tensor.name, "type": tensor.type_name},
                )
            has_nonfinite = any(not math.isfinite(v) for v in vals)
            max_abs = (
                None if has_nonfinite else max((abs(v) for v in vals), default=0.0)
            )
            if has_nonfinite or (max_abs is not None and max_abs > 1e-6):
                detail = "non-finite values" if has_nonfinite else f"non-zero values (max |x| = {max_abs:.3e})"
                raise ActuatorRefusal(
                    f"Cannot export {gguf_path} to llama.cpp qwen35 GGUF: {tensor.name!r} has "
                    f"{detail}, and llama.cpp's qwen35 loader "
                    "does not support attn_output.bias tensors. Refusing to silently drop "
                    "trained weights.",
                    code="compat_conflict",
                    facts={"tensor": tensor.name, "max_abs": max_abs},
                )

    drop_names = {t.name for t in targets}
    kept = [
        (
            t.name,
            t.dims,
            t.ggml_type,
            gio.TensorSliceSource(
                path=gguf_path,
                abs_offset=hdr.tensor_abs_offset(t),
                nbytes=t.nbytes,
            ),
        )
        for t in hdr.tensors
        if t.name not in drop_names
    ]
    gio.write_gguf_atomic(
        gguf_path,
        version=hdr.version,
        kv_entries=hdr.kv_entries,
        tensors=kept,
        alignment=hdr.alignment,
    )
    return len(drop_names)


def _refuse_mlx_unloadable(model_dir: Path) -> None:
    """Refuse an MLX export that mlx-lm cannot rebuild as the model it is. mlx-lm picks its model
    by ``config.json`` ``model_type`` (0.32.2 ``utils.py:205-226``: ``mlx_lm.models.<type>``
    after ``MODEL_REMAPPING``), and its Qwen3.5 and Qwen3-Next models put full attention every
    ``full_attention_interval`` layers (``models/qwen3_5.py:212``, ``models/qwen3_next.py:352``),
    never where ``layer_types`` puts it. An ``actuator convert`` model is ``qwen3_5_text``, which
    Actuator stages to ``qwen3_5`` for ``mlx-lm`` when its ``layer_types`` match
    ``full_attention_interval`` (:func:`actuator.actuators._mlx_compress.stage_mlx_compatible_source`).
    A LoRA adapter kept alone is read by its original's configuration."""
    from actuator.adapters.inference.transformers import adapter_base

    base = adapter_base(str(model_dir))
    source = Path(base[0]).expanduser() if base is not None else model_dir
    try:
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # a Hub original or no configuration: mlx-lm's own error stands
    if not isinstance(config, dict) or not isinstance(config.get("model_type"), str):
        return
    kind = config["model_type"]
    if kind == "qwen3_5_text" and importlib.util.find_spec("mlx_lm.models.qwen3_5") is not None:
        pass  # staged to qwen3_5 by _mlx_compress.stage_mlx_compatible_source if interval matches
    elif not kind.isidentifier() or importlib.util.find_spec(f"mlx_lm.models.{kind}") is None:
        from mlx_lm.utils import MODEL_REMAPPING

        mapped = MODEL_REMAPPING.get(kind, kind)
        if (
            not isinstance(mapped, str)
            or not mapped.isidentifier()
            or importlib.util.find_spec(f"mlx_lm.models.{mapped}") is None
        ):
            raise ActuatorRefusal(
                f"{model_dir} is a {kind} model, and mlx-lm has no model of that type, so it "
                f"cannot convert or load it. Export it with --gguf (Ollama, LM Studio) or --vllm "
                f"instead. Nothing was exported."
            )
    if kind in _MTP_FAMILY:
        from actuator.actuators._mlx_compress import validate_mlx_hybrid_interval

        valid, every = validate_mlx_hybrid_interval(config)
        if not valid:
            if every is None:
                text = (
                    config.get("text_config")
                    if isinstance(config.get("text_config"), dict)
                    else config
                )
                bad_interval = text.get("full_attention_interval")
                raise ActuatorRefusal(
                    f"{model_dir} has an invalid full_attention_interval ({bad_interval!r}), so "
                    f"mlx-lm cannot rebuild its hybrid attention layout reliably. Export it with "
                    f"--gguf (Ollama, LM Studio) or --vllm instead. Nothing was exported."
                )
            raise ActuatorRefusal(
                f"{model_dir} keeps full attention in layers that mlx-lm would not put it in "
                f"(mlx-lm places it every {every} layers), so an MLX copy would answer as another "
                f"model. Export it with --gguf (Ollama, LM Studio) or --vllm instead. Nothing was "
                f"exported."
            )


def _refuse_unconvertible(model: Path) -> None:
    """Refuse a GGUF export of a reward model or of a model that reads images, from its
    configuration alone (a LoRA adapter kept alone: its original's)."""
    _refuse_reward_model(model, "GGUF (and Ollama)")
    # The converter is asked for the language model (no --mmproj, below), and llama.cpp's
    # converter keeps no tensor of the image or audio parts in that file (b11669
    # conversion/base.py:1555-1570, TextModel.filter_tensors).
    _refuse_images(
        model,
        "a GGUF of it (and Ollama's model) would answer without seeing them: this export asks "
        "the converter for the language model alone, and llama.cpp's converter leaves the part "
        "that reads images out of that file",
    )


def _model_traits_from_dir(model_dir: Path) -> dict[str, Any]:
    """Read lightweight architecture traits from ``config.json`` without importing torch."""
    if is_adapter(model_dir):
        return {}
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(config, dict):
        return {}
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    traits: dict[str, Any] = {}
    arch = text_cfg.get("model_type") or config.get("model_type")
    if isinstance(arch, str) and arch.strip():
        traits["arch"] = arch.strip().lower()
    expert_count = None
    for key in ("num_local_experts", "num_experts", "n_routed_experts"):
        raw = text_cfg.get(key) if text_cfg.get(key) is not None else config.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool):
            expert_count = raw
            break
    if expert_count is not None:
        traits["expert_count"] = expert_count
        traits["is_moe"] = expert_count > 0
    else:
        traits["is_moe"] = False
    for key in ("num_experts_per_tok", "num_experts_per_token", "top_k_experts"):
        raw = text_cfg.get(key) if text_cfg.get(key) is not None else config.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool):
            traits["expert_used_count"] = raw
            break
    ple_ngram = text_cfg.get("ple_ngram_size") or config.get("ple_ngram_size")
    if isinstance(ple_ngram, int) and not isinstance(ple_ngram, bool) and ple_ngram > 0:
        traits["ple_ngram_size"] = ple_ngram
        traits["has_hashed_ple"] = True
    return traits


def _parse_trim_vocab_spec(trim_vocab: str | int | None) -> str | int | None:
    if trim_vocab is None:
        return None
    if isinstance(trim_vocab, bool):
        raise ActuatorRefusal("--trim-vocab must be 'auto' or a positive integer.")
    if isinstance(trim_vocab, int):
        if trim_vocab <= 0:
            raise ActuatorRefusal(f"--trim-vocab must be positive, got {trim_vocab}.")
        return trim_vocab
    text = str(trim_vocab).strip().lower()
    if text == "auto":
        return "auto"
    if text.isdigit() and int(text) > 0:
        return int(text)
    raise ActuatorRefusal(
        f"--trim-vocab {trim_vocab!r} must be 'auto' or a positive integer (e.g. 32768)."
    )


def _validate_gguf_options(
    model: Path,
    types: Sequence[str],
    *,
    has_imatrix: bool,
    target_vram: str | int | None = None,
    max_kld: float | None = None,
    alloc_mode: str = "imatrix",
    allocation: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    context_length: int = 4096,
    kv_quant: str | None = "f16",
    prune_experts: int | None = None,
    trim_vocab: str | int | None = None,
    allow_custom_runtime: bool = False,
) -> tuple[Any, Any | None]:
    """Run compatibility and option validation before converting or quantizing weights."""
    from actuator.actuators import _calibration, dynamic_gguf
    from actuator.recipes import compat, hardware

    mode_norm = str(alloc_mode).strip().lower()
    if mode_norm not in ("imatrix", "kl-surrogate"):
        raise ActuatorRefusal(
            f"Unsupported --alloc-mode {alloc_mode!r}; choose 'imatrix' or 'kl-surrogate'."
        )
    allowed_cal = (*_calibration.CALIBRATION_MODES, "assistant-only")
    cal_norm = str(calibration_mode).strip().lower()
    if cal_norm not in allowed_cal:
        raise ActuatorRefusal(
            f"unknown calibration mode {calibration_mode!r}; choose one of "
            f"{', '.join(allowed_cal)}. Nothing was exported."
        )
    if not (0.0 <= float(calibration_mix) <= 1.0):
        raise ActuatorRefusal(
            f"--calibration-mix must be between 0.0 and 1.0, got {calibration_mix}."
        )
    if context_length <= 0:
        raise ActuatorRefusal(f"--context must be positive, got {context_length}.")
    eff_kv = (kv_quant or "f16").strip().lower()
    if eff_kv not in dynamic_gguf.KV_QUANT_BYTES_PER_ELEM and eff_kv not in dynamic_gguf.KV_QUANT_BYTES:
        supported = ", ".join(sorted(dynamic_gguf.KV_QUANT_BYTES))
        raise ActuatorRefusal(
            f"Unsupported --kv-quant {kv_quant!r}; choose one of {supported}."
        )
    if allocation is not None and (target_vram is not None or max_kld is not None):
        raise ActuatorRefusal(
            "--allocation cannot be combined with --target-vram or --max-kld; pass either an "
            "existing allocation mask or a target budget."
        )
    if target_vram is not None:
        dynamic_gguf.parse_byte_size(target_vram)
    if max_kld is not None and (
        isinstance(max_kld, bool) or not isinstance(max_kld, (int, float)) or max_kld <= 0.0
    ):
        raise ActuatorRefusal(f"--max-kld must be a positive number, got {max_kld!r}.")
    parsed_trim = _parse_trim_vocab_spec(trim_vocab)
    loaded_mask = (
        dynamic_gguf.load_allocation_mask(allocation) if allocation is not None else None
    )

    traits = _model_traits_from_dir(model)
    report = compat.validate_export_compatibility(
        format="gguf",
        model_traits=traits,
        quant_types=types,
        target_vram=target_vram,
        max_kld=max_kld,
        imatrix=has_imatrix,
        prune_experts=prune_experts,
        trim_vocab=parsed_trim,
        allow_custom_runtime=allow_custom_runtime,
        host_kind=hardware.detect().kind,
    )
    report.raise_if_blocked()
    return report, loaded_mask


def _load_trim_calibration_texts(
    model: Path,
    run_dir: Path | None,
    prepared_calibration: Sequence[str] | None,
    *,
    calibration_data: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
) -> list[str]:
    """Return calibration corpus texts for vocab trimming: prepared calibration, else calibration
    data / run training rows when available, else built-in general calibration texts."""
    from actuator.actuators import dynamic_gguf

    if prepared_calibration:
        return list(prepared_calibration)

    rows_file: Path | None = None
    if calibration_data is not None:
        cand = Path(calibration_data).expanduser()
        if cand.is_file():
            rows_file = cand
    candidate_run = run_dir
    if candidate_run is None and (model.parent / "receipt.json").is_file():
        candidate_run = model.parent
    if rows_file is None and candidate_run is not None:
        if (candidate_run / "receipt.json").is_file():
            rows_file = training_rows(candidate_run)
        elif (candidate_run / "data" / "train.jsonl").is_file():
            rows_file = candidate_run / "data" / "train.jsonl"
    if rows_file is not None:
        cal_norm = str(calibration_mode).strip().lower()
        if cal_norm == "assistant-only":
            from actuator.data.rows import validate as validate_rows

            rows = list(validate_rows(rows_file).rows[:CALIBRATION_ROWS])
            texts = dynamic_gguf.prepare_calibration_texts(
                rows, mode="assistant-only", mix_ratio=float(calibration_mix)
            )
            if texts:
                return texts
        else:
            try:
                chat_flag = (
                    trained_as_chat(candidate_run, rows_file)
                    if candidate_run is not None
                    else False
                )
                texts = calibration_texts(model, rows_file, chat=chat_flag)
                if texts:
                    return texts
            except (ImportError, OSError, ValueError):
                from actuator.data.rows import validate as validate_rows

                rows = list(validate_rows(rows_file).rows[:CALIBRATION_ROWS])
                texts = dynamic_gguf.prepare_calibration_texts(rows, mode="full", mix_ratio=0.0)
                if texts:
                    return texts

    return list(dynamic_gguf.DEFAULT_GENERAL_CALIBRATION_TEXTS)


def _verify_loaded_allocation_mask(
    loaded_mask: Any,
    base: Path,
    *,
    pruned: bool,
) -> None:
    """Verify a loaded allocation mask's tensor layout and override names against ``base``."""
    from actuator.actuators import dynamic_gguf

    base_inv = dynamic_gguf.read_gguf_inventory(base, compute_sha256=False)
    base_layout = dynamic_gguf.layout_sha256(base_inv)
    if (
        not pruned
        and getattr(loaded_mask, "layout_sha256", None)
        and base_layout != loaded_mask.layout_sha256
    ):
        raise ActuatorRefusal(
            f"Allocation mask was built for model layout {loaded_mask.layout_sha256}, "
            f"which does not match this checkpoint ({base_layout}).",
            code="allocation_source_mismatch",
            facts={
                "expected_layout_sha256": base_layout,
                "mask_layout_sha256": loaded_mask.layout_sha256,
            },
        )
    inv_names = {t.name for t in base_inv.tensors}
    missing_overrides = sorted(
        name for name in loaded_mask.tensor_type_overrides if name not in inv_names
    )
    if missing_overrides:
        preview = ", ".join(missing_overrides[:5])
        extra = f" (+{len(missing_overrides) - 5} more)" if len(missing_overrides) > 5 else ""
        raise ActuatorRefusal(
            f"Allocation mask overrides tensor(s) not present in this model: {preview}{extra}.",
            code="allocation_source_mismatch",
            facts={"missing_tensors": missing_overrides},
        )


def _mask_overrides_for_file(mask: Any) -> dict[str, str]:
    """Build exact per-tensor overrides for ``--tensor-type-file`` from an ``AllocationMask``.

    Guards non-uniform ``base_quant`` masks by explicitly naming every non-fixed tensor so
    ``llama-quantize`` never promotes un-overridden tensors.
    """
    from actuator.actuators import dynamic_gguf

    uniform_base = mask.base_quant.strip().lower() in dynamic_gguf._UNIFORM_BASE_QUANTS
    base_canonical = dynamic_gguf.canonical_tensor_type(mask.base_quant)
    overrides: dict[str, str] = {
        name: dynamic_gguf.canonical_tensor_type(qtype)
        for name, qtype in mask.tensor_type_overrides.items()
        if (not uniform_base) or dynamic_gguf.canonical_tensor_type(qtype) != base_canonical
    }
    if not uniform_base:
        for name, qtype in mask.tensor_types.items():
            if name in overrides:
                continue
            canon = dynamic_gguf.canonical_tensor_type(qtype)
            if (
                canon in ("f32", "f16", "bf16")
                or dynamic_gguf.classify_tensor_role(name, 0) == "norm_or_fixed"
            ):
                continue
            overrides[name] = canon
    return overrides


def _resolve_trim_keep_ids(
    gguf_path: Path,
    trim_spec: str | int,
    texts: Sequence[str],
    *,
    tools_dir: str | Path | None = None,
) -> list[int]:
    """Compute merge/atom-closed keep IDs for ``trim_spec`` (``'auto'`` or integer K).

    Uses ``llama-tokenize`` as the primary counter across all supported GGUF tokenizer
    families (``gpt2``/``bpe``/``gemma4``, ``llama``, ``t5``), falling back to the
    pure-Python BPE counter only for ``gpt2``/``bpe`` when ``llama-tokenize`` is absent.
    """
    from actuator.compress import vocab_trim

    tok = vocab_trim.read_gguf_tokenizer(gguf_path)
    vocab_trim.tokenizer_family(tok, gguf_path)
    orig_vocab = len(tok.tokens)
    model_low = tok.model.strip().lower()
    try:
        counts = vocab_trim.count_tokens_llama_tokenize(gguf_path, texts, tools_dir=tools_dir)
    except ActuatorRefusal as exc:
        if (
            (exc.code == "incompatible_block" and model_low in ("gpt2", "bpe"))
            or vocab_trim.is_unsupported_bpe_llama_tokenize_failure(tok, exc)
        ):
            counts = vocab_trim.count_tokens_from_texts(gguf_path, texts)
        else:
            raise
    if trim_spec == "auto":
        target = min(orig_vocab, max(len(counts) * 2, min(orig_vocab, 32768)))
        try:
            return vocab_trim.rule_keep_set(gguf_path, counts, target)
        except ActuatorRefusal as exc:
            mandatory = (exc.facts or {}).get("mandatory_size")
            if isinstance(mandatory, int) and mandatory > target:
                return vocab_trim.rule_keep_set(gguf_path, counts, min(orig_vocab, mandatory))
            raise
    return vocab_trim.rule_keep_set(gguf_path, counts, int(trim_spec))


def _probe_group_map(inventory: Any, *, max_depth_bands: int = 4) -> dict[str, list[str]]:
    """Group quantizable GGUF tensors by depth band and functional role for solo KL probing."""
    from actuator.actuators import dynamic_gguf

    layer_re = re.compile(r"^blk\.(\d+)\.")
    n_layers = max(1, int(inventory.n_layers or 1))
    bands = max(1, min(int(max_depth_bands), n_layers))
    groups: dict[str, list[str]] = {}
    for tensor in inventory.tensors:
        role = (
            "norm_or_fixed"
            if len(tensor.dims) <= 1
            else dynamic_gguf.classify_tensor_role(tensor.name, inventory.n_layers)
        )
        if role == "norm_or_fixed":
            continue
        match = layer_re.match(tensor.name)
        if match is not None and role not in ("edge_layer", "moe_router", "shared_expert"):
            layer_idx = int(match.group(1))
            band = min(bands - 1, (layer_idx * bands) // n_layers)
            gid = f"band{band}.{role}"
        else:
            gid = role
        groups.setdefault(gid, []).append(tensor.name)
    return groups


def _measure_plan_kld(
    plan: Any,
    *,
    base: Path,
    quantize: Path,
    perplexity: Path,
    logits_file: Path,
    matrix: Path | None,
    staging: Path,
    log: Path | None,
) -> float:
    """Quantize a temporary probe GGUF for ``plan`` and measure Mean KLD vs ``base``."""
    from actuator.actuators import dynamic_gguf

    probe = staging / "kld-probe.gguf"
    tt_path = staging / "kld-probe-types.txt"
    flags = ["--imatrix", matrix.name] if matrix is not None else []
    overrides = _mask_overrides_for_file(plan)
    extra: list[str] = []
    if overrides:
        dynamic_gguf.write_tensor_type_file(overrides, tt_path)
        extra = ["--tensor-type-file", tt_path.name]
    try:
        _start(
            [str(quantize), *flags, *extra, str(base), str(probe), plan.base_quant.upper()],
            log,
            staging,
        )
        done = subprocess.run(
            [
                str(perplexity),
                "-m",
                str(probe),
                "--kl-divergence-base",
                str(logits_file),
                "--kl-divergence",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            cwd=staging,
        )
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llama-perplexity failed while scoring candidate dynamic allocation "
                f"(exit {done.returncode})."
            )
        match = re.search(r"Mean\s+KLD:\s*(-?[\d.]+)", done.stdout + "\n" + done.stderr)
        if match is None:
            raise ActuatorRefusal("llama-perplexity reported no Mean KLD for candidate allocation.")
        return float(match.group(1))
    finally:
        probe.unlink(missing_ok=True)
        tt_path.unlink(missing_ok=True)


PROBE_CHUNKS = 4
"""Windows of 512 tokens ``llama-perplexity`` reads when a mixed-precision plan is measured
(``--max-kld``, ``--alloc-mode kl-surrogate``, and every plan's check against the uniform file
of the same budget)."""

_IMATRIX_CHARS = 32 * 512 * 6
"""Characters that surely hold the 32 windows of 512 tokens ``llama-imatrix`` reads."""

_PROBE_CHARS = (PROBE_CHUNKS + 1) * 512 * 6
"""Characters that surely hold :data:`PROBE_CHUNKS` windows of 512 tokens."""


def _probe_text(staging: Path, prepared_calibration: Sequence[str] | None) -> Path:
    """The text a mixed-precision plan is measured on, written into ``staging``: the calibration
    rows after the part ``llama-imatrix`` read, so the plans are judged on text their importance
    matrix never saw, when there are enough rows for that; else every calibration row; else
    Actuator's general calibration anchors."""
    from actuator.actuators import dynamic_gguf

    texts = [str(t) for t in (prepared_calibration or ()) if str(t).strip()]
    path = staging / "probe.txt"
    seen, start = 0, len(texts)
    for idx, text in enumerate(texts):
        seen += len(text) + 1
        if seen > _IMATRIX_CHARS:
            start = idx + 1
            break
    unseen = texts[start:]
    if sum(len(t) + 1 for t in unseen) >= _PROBE_CHARS:
        path.write_text("\n".join(unseen), encoding="utf-8")
    elif texts:
        path.write_text("\n".join(texts), encoding="utf-8")
    else:
        seed = list(dynamic_gguf.DEFAULT_GENERAL_CALIBRATION_TEXTS) * 6
        path.write_text("\n\n".join(seed) + "\n", encoding="utf-8")
    return path


def _measured_choice(
    candidate: Any,
    anchored: tuple[str, Any] | None,
    measure: Callable[[Any], float],
    *,
    probe: Mapping[str, Any],
    say: Callable[[str, str], None],
) -> Any:
    """The plan an export writes: ``candidate`` (the mixed-precision allocation) or the uniform
    file of the same budget (``anchored``, llama.cpp's largest mixture that fits,
    ``dynamic_gguf.anchor_plan``), whichever ``measure`` (KL divergence against the 16-bit model
    on the probe text) finds lower; the uniform one on a tie."""
    if anchored is None:
        candidate.selection = {"anchor": None, "chosen": "dynamic", "candidates": []}
        return candidate
    preset, anchor = anchored
    entries = [
        {"label": "dynamic", "estimated_file_bytes": int(candidate.estimated_file_bytes)},
        {"label": preset, "estimated_file_bytes": int(anchor.estimated_file_bytes)},
    ]
    if candidate.tensor_types == anchor.tensor_types:
        candidate.selection = {"anchor": preset, "chosen": "dynamic", "candidates": entries}
        return candidate
    say(
        f"  measuring the mixed-precision plan against llama.cpp's {preset} at the same budget "
        f"(llama-perplexity)",
        f"Checking the mixed-precision layers against a plain {preset} file of the same "
        f"budget ...",
    )
    entries[0]["probe_kld"] = dynamic_kld = float(measure(candidate))
    entries[1]["probe_kld"] = anchor_kld = float(measure(anchor))
    chosen, label, kld = (
        (candidate, "dynamic", dynamic_kld)
        if dynamic_kld < anchor_kld
        else (anchor, preset, anchor_kld)
    )
    chosen.measured_kld = kld
    chosen.selection = {
        "anchor": preset,
        "probe": dict(probe),
        "candidates": entries,
        "chosen": label,
    }
    if chosen is anchor:
        print(
            f"  llama.cpp's own {preset} measured closer to the 16-bit model "
            f"(KLD {anchor_kld:.4f}) than the mixed-precision plan ({dynamic_kld:.4f}), so the "
            f"file is {preset}.",
            flush=True,
        )
    else:
        print(
            f"  the mixed-precision plan measured closer to the 16-bit model "
            f"(KLD {dynamic_kld:.4f}) than llama.cpp's own {preset} ({anchor_kld:.4f}).",
            flush=True,
        )
    return chosen


def _dynamic_plan(
    *,
    base: Path,
    matrix: Path | None,
    staging: Path,
    tools: Path,
    quantize: Path,
    prepared_calibration: Sequence[str] | None,
    target_vram: str | int | None,
    max_kld: float | None,
    alloc_mode: str,
    calibration_mode: str,
    context_length: int,
    kv_quant: str,
    log: Path | None,
    say: Callable[[str, str], None],
) -> Any:
    """Stage 5a's mixed-precision water-filling plan for ``--target-vram`` or ``--max-kld``:
    reads llama.cpp's own mixtures via ``llama-quantize --dry-run``
    (``dynamic_gguf.preset_type_maps``), solves convex rate-distortion water-filling, and
    compares against llama.cpp's largest fitting preset anchor via ``llama-perplexity``."""
    from actuator.actuators import dynamic_gguf

    inventory = dynamic_gguf.read_gguf_inventory(base, compute_sha256=True)
    imatrix_stats = dynamic_gguf.read_imatrix_importance(matrix) if matrix is not None else None
    exe = ".exe" if os.name == "nt" else ""
    perplexity_bin = tools / "bin" / f"llama-perplexity{exe}"
    if not perplexity_bin.is_file():
        install, remedies = _installer()
        raise ActuatorRefusal(
            f"nothing was exported: a mixed-precision GGUF is measured against the 16-bit model "
            f"with llama-perplexity (looked for {perplexity_bin}). {install}.",
            code="export_tools_missing",
            facts=tools_facts("llama-perplexity", perplexity_bin),
            remedies=remedies,
        )
    presets = (
        *dynamic_gguf.PRESET_ANCHORS,
        *(dynamic_gguf.IMATRIX_PRESET_ANCHORS if matrix is not None else ()),
    )
    say(
        f"  listing llama.cpp's own mixtures for this model (llama-quantize --dry-run, "
        f"{len(presets)} types)",
        "Reading llama.cpp's own quantization mixtures for this model ...",
    )
    preset_maps = dynamic_gguf.preset_type_maps(
        base,
        presets,
        quantize_bin=quantize,
        imatrix_path=matrix,
        cwd=staging,
        inventory=inventory,
    )
    probe_cal = _probe_text(staging, prepared_calibration)
    logits_file = staging / "probe.kld"
    _start(
        [
            str(perplexity_bin),
            "-m",
            str(base),
            "-f",
            str(probe_cal),
            "-c",
            "512",
            "--chunks",
            str(PROBE_CHUNKS),
            "--kl-divergence-base",
            str(logits_file),
        ],
        log,
        staging,
    )

    def measure(plan: Any) -> float:
        return _measure_plan_kld(
            plan,
            base=base,
            quantize=quantize,
            perplexity=perplexity_bin,
            logits_file=logits_file,
            matrix=matrix,
            staging=staging,
            log=log,
        )

    common: dict[str, Any] = {
        "context_length": int(context_length),
        "kv_quant": str(kv_quant).lower(),
        "calibration_mode": str(calibration_mode).lower(),
    }
    if max_kld is not None:
        say(
            f"  searching mixed-precision allocation for --max-kld {max_kld:g}",
            f"Searching for the smallest model within KLD <= {max_kld:g} ...",
        )
        return dynamic_gguf.search_max_kld(
            inventory,
            imatrix_stats,
            max_kld=float(max_kld),
            evaluate_plan_kld=measure,
            preset_maps=preset_maps,
            target_vram=target_vram,
            **common,
        )
    assert target_vram is not None
    if str(alloc_mode).strip().lower() == "kl-surrogate":
        groups = _probe_group_map(inventory)
        say(
            f"  measuring empirical solo KL shifts across {len(groups)} tensor groups",
            f"Measuring per-layer quantization sensitivity across {len(groups)} groups ...",
        )
        solo_kl = dynamic_gguf.measure_solo_group_kls(
            inventory,
            groups,
            ("q4_k_m", "q3_k_m", "q2_k"),
            base_gguf=base,
            calibration_file=probe_cal,
            imatrix_path=matrix,
            tools_dir=tools,
            chunks=PROBE_CHUNKS,
            work_dir=staging,
        )
        candidate = dynamic_gguf.allocate_kl_surrogate(
            inventory,
            solo_kl,
            target_vram=target_vram,
            preset_maps=preset_maps,
            tensor_groups=groups,
            imatrix=imatrix_stats,
            **common,
        )
    else:
        say(
            f"  solving mixed-precision allocation for --target-vram {target_vram}",
            f"Sizing mixed-precision layers to fit {target_vram} ...",
        )
        candidate = dynamic_gguf.allocate_imatrix(
            inventory,
            imatrix_stats,
            target_vram=target_vram,
            preset_maps=preset_maps,
            **common,
        )
    anchored = dynamic_gguf.anchor_plan(
        inventory,
        target_vram=target_vram,
        preset_maps=preset_maps,
        imatrix=imatrix_stats,
        alloc_mode=candidate.alloc_mode,
        **common,
    )
    probe = {
        "text": "calibration" if prepared_calibration else "general",
        "context": 512,
        "chunks": PROBE_CHUNKS,
    }
    return _measured_choice(candidate, anchored, measure, probe=probe, say=say)


def _gguf_tool_needs(
    types: Sequence[str],
    *,
    dynamic: bool = False,
    imatrix: bool = False,
    masked_imatrix: bool = False,
    has_imatrix_file: bool = False,
    force_quantize: bool = False,
) -> tuple[bool, bool, bool]:
    """Single source of truth for ``(direct, need_quantize, need_llama_imatrix)`` shared across
    :func:`gguf_ready`, :func:`gguf_tools`, and :func:`gguf`."""
    any_imatrix = bool(imatrix or masked_imatrix or has_imatrix_file)
    direct = (not dynamic) and (not force_quantize) and list(types) == [GGUF_DIRECT] and not any_imatrix
    need_quantize = not direct
    need_llama_imatrix = bool(imatrix) and not masked_imatrix and not has_imatrix_file
    return direct, need_quantize, need_llama_imatrix


def gguf_ready(
    model: str | Path,
    types: Sequence[str],
    *,
    converter: str | None = None,
    imatrix: bool = False,
    masked_imatrix: bool = False,
    has_imatrix_file: bool = False,
    dynamic: bool = False,
    verbose: bool = True,
    target_vram: str | int | None = None,
    max_kld: float | None = None,
    alloc_mode: str = "imatrix",
    allocation: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    context: int | None = None,
    context_length: int | None = None,
    kv_quant: str | None = None,
    prune_experts: int | None = None,
    trim_vocab: str | int | None = None,
    allow_unverified: bool = False,
    allow_custom_runtime: bool = False,
) -> None:
    """The checks of a GGUF export of ``model`` that need none of its weights: a reward model or
    one that reads images is refused, compatibility is validated, and llama.cpp's tools are
    fetched or refused (:func:`gguf_tools`). ``actuator export`` makes them before it merges a
    LoRA adapter kept alone onto its original, so no refusal comes after the merge's work;
    :func:`gguf` makes them again on the merged model, where the tools are then found."""
    model_path = Path(model)
    _refuse_unconvertible(model_path)
    eff_context = context if context is not None else (context_length if context_length is not None else 4096)
    has_extra_opts = any(
        x is not None
        for x in (target_vram, max_kld, allocation, prune_experts, trim_vocab)
    ) or alloc_mode != "imatrix" or calibration_mode != "full" or allow_custom_runtime
    if has_extra_opts:
        _validate_gguf_options(
            model_path,
            types,
            has_imatrix=bool(imatrix or masked_imatrix or has_imatrix_file),
            target_vram=target_vram,
            max_kld=max_kld,
            alloc_mode=alloc_mode,
            allocation=allocation,
            calibration_mode=calibration_mode,
            calibration_mix=calibration_mix,
            context_length=int(eff_context),
            kv_quant=kv_quant or "f16",
            prune_experts=prune_experts,
            trim_vocab=trim_vocab,
            allow_custom_runtime=allow_custom_runtime,
        )
    force_quantize = any(
        x is not None for x in (target_vram, max_kld, allocation, prune_experts, trim_vocab)
    )
    need_ppl = (
        max_kld is not None
        or target_vram is not None
        or (prune_experts is not None and not allow_unverified)
    )
    gguf_tools(
        types,
        converter=converter,
        imatrix=imatrix,
        masked_imatrix=masked_imatrix,
        has_imatrix_file=has_imatrix_file,
        dynamic=bool(dynamic or target_vram is not None or max_kld is not None),
        verbose=verbose,
        force_quantize=force_quantize,
        need_perplexity=need_ppl,
    )


def gguf_tools(
    types: Sequence[str],
    *,
    converter: str | None = None,
    imatrix: bool = False,
    masked_imatrix: bool = False,
    has_imatrix_file: bool = False,
    dynamic: bool = False,
    verbose: bool = True,
    force_quantize: bool = False,
    need_perplexity: bool = False,
) -> tuple[Path, Path, Path, tuple[list[str], str, str]]:
    """llama.cpp's tools a GGUF export of ``types`` needs (``converter``: another converter;
    ``imatrix``: an importance matrix is built with ``llama-imatrix``; ``masked_imatrix``:
    assistant-masked imatrix via PyTorch hooks; ``has_imatrix_file``: precomputed ``imatrix.gguf``;
    ``dynamic``: dynamic mixed-precision allocation), fetched once at the pinned release where
    they are not here (:func:`~actuator.actuators._gguf_tools.ensure_tools`; each step said as it
    says it where ``verbose``, else one plain line), else the export's refusal:
    ``(tools, llama-quantize, llama-imatrix, (the converter's command, its name, what it needs))``.
    :func:`gguf` asks it after every check that needs none of the tools (and :func:`gguf_ready`
    before a merge)."""
    _direct, need_quantize, need_llama_imatrix = _gguf_tool_needs(
        types,
        dynamic=dynamic,
        imatrix=imatrix,
        masked_imatrix=masked_imatrix,
        has_imatrix_file=has_imatrix_file,
        force_quantize=force_quantize,
    )
    said: list[str] = []

    def say(line: str) -> None:
        if verbose:
            print(line, flush=True)
        elif not said:
            said.append(line)
            print("Downloading the export tools (only the first time) ...", flush=True)

    tools = _tools()
    if converter is None or need_quantize or need_llama_imatrix or need_perplexity:
        from actuator.actuators._gguf_tools import ensure_tools

        try:
            fetched = ensure_tools(
                need_converter=converter is None,
                need_quantize=need_quantize or need_perplexity,
                need_imatrix=need_llama_imatrix,
                say=say,
            )
        except OSError as exc:
            raise ActuatorRefusal(
                f"nothing was exported: llama.cpp's GGUF export tools could not be downloaded "
                f"({exc}). Check the internet connection and export again, or pass your own "
                f"converter with --converter.",
                code="export_tools_missing",
                facts={**tools_facts("llama.cpp", tools), "error": str(exc)},
                remedies=(),
            ) from exc
        if fetched is not None:
            tools = fetched
    exe = ".exe" if os.name == "nt" else ""
    quantize, matrix = tools / "bin" / f"llama-quantize{exe}", tools / "bin" / f"llama-imatrix{exe}"
    command, converter_name, needs = _converter(converter, tools=tools)
    if need_quantize and not quantize.is_file():
        install, remedies = _installer()
        raise ActuatorRefusal(
            f"nothing was exported: {', '.join(types)} needs llama.cpp's llama-quantize, which is "
            f"not installed beside this Actuator (looked for {quantize}). {install}; or pass "
            f"--quant f16, without --imatrix, for the model unquantized.",
            code="export_tools_missing",
            facts=tools_facts("llama-quantize", quantize),
            remedies=remedies,
        )
    if need_llama_imatrix and not matrix.is_file():
        install, remedies = _installer()
        raise ActuatorRefusal(
            f"nothing was exported: --imatrix needs llama.cpp's llama-imatrix, which is not "
            f"installed beside this Actuator (looked for {matrix}). {install}; or leave out "
            f"--imatrix.",
            code="export_tools_missing",
            facts=tools_facts("llama-imatrix", matrix),
            remedies=remedies,
        )
    return tools, quantize, matrix, (command, converter_name, needs)


def gguf(
    model_dir: str | Path,
    out: str | Path,
    types: Sequence[str] = (GGUF_DEFAULT,),
    *,
    converter: str | None = None,
    calibration: Sequence[Any] | None = None,
    system: str | None = None,
    judge_run: Path | None = None,
    log: Path | None = None,
    making: str | None = None,
    target_vram: str | int | None = None,
    max_kld: float | None = None,
    alloc_mode: str = "imatrix",
    allocation: str | Path | None = None,
    context: int | None = None,
    context_length: int | None = None,
    kv_quant: str | None = None,
    kv_quant_v: str | None = None,
    cpu_moe: str | int | None = None,
    calibration_mode: str = "full",
    calibration_data: str | Path | None = None,
    calibration_mix: float = 0.3,
    imatrix_path: str | Path | None = None,
    eval_data: str | Path | None = None,
    no_nextn: bool = False,
    mtp: bool = False,
    no_judge: bool = False,
    skip_final_judge: bool = False,
    prune_experts: int | None = None,
    trim_vocab: str | int | None = None,
    allow_unverified: bool = False,
    allow_custom_runtime: bool = False,
) -> list[tuple[str, ExportArtifact, Path]]:
    """Write ``model_dir`` into the directory ``out`` as a GGUF file of each type in ``types``
    (:data:`GGUF_TYPES`), each with an Ollama ``Modelfile``: ``model.gguf`` and ``Modelfile`` for
    one type, ``model-<type>.gguf`` and ``Modelfile-<type>`` for several. One conversion feeds every
    type. ``calibration`` (texts, :func:`calibration_texts`) or ``calibration_data`` builds an
    importance matrix that every type is quantized with (supporting ``full``, ``assistant-dense``,
    ``assistant-masked``, and ``assistant-only`` modes). ``target_vram``, ``max_kld``, or
    ``allocation`` enable open dynamic mixed-precision allocation via
    :mod:`actuator.actuators.dynamic_gguf` (convex rate-distortion water-filling with preset anchor
    comparison, portable ``allocation-mask.json``, and optional ``--cpu-moe`` offloading).
    Optional ``prune_experts`` (Stage 4c physical MoE pruning with 16-bit structural KLD gate
    unless ``allow_unverified``) and ``trim_vocab`` (Stage 5b Rule-P BPE vocabulary trimming) run
    in canonical order. ``judge_run`` / ``eval_data`` judges quantized files against the unpruned
    16-bit reference before staging is deleted (``actuator.eval.quantized.judge_export``).
    Returns ``(type, artifact, Modelfile)`` for each file written."""
    from actuator.actuators import _calibration

    model, out = Path(model_dir), Path(out)
    eff_ctx_arg = context if context is not None else context_length
    # The window dynamic sizing plans for: the one asked (--context), else 4096. The judgement
    # reads the window asked, or, for a dynamic file, the one it was sized for; a plain export
    # asked for none is judged at llama-perplexity's own 512 (eval/quantized.CONTEXT).
    judge_context = eff_ctx_arg if eff_ctx_arg is not None else (
        4096
        if target_vram is not None or max_kld is not None or allocation is not None
        else None
    )
    context = 4096 if eff_ctx_arg is None else int(eff_ctx_arg)
    if no_nextn and mtp:
        raise ActuatorRefusal(
            "--no-nextn and --mtp cannot both be set; choose --no-nextn to omit NextN/MTP "
            "layers or --mtp to export them. Nothing was exported."
        )
    cal_norm = str(calibration_mode).strip().lower()
    allowed_cal_modes = (*_calibration.CALIBRATION_MODES, "assistant-only")
    if cal_norm not in allowed_cal_modes:
        raise ActuatorRefusal(
            f"unknown calibration mode {calibration_mode!r}; choose one of "
            f"{', '.join(allowed_cal_modes)}. Nothing was exported."
        )
    if max_kld is not None:
        if no_judge:
            raise ActuatorRefusal(
                "--max-kld measures KL divergence against the 16-bit model and cannot be combined "
                "with --no-judge. Remove --no-judge or omit --max-kld. Nothing was exported.",
                code="compat_conflict",
                facts={"max_kld": max_kld, "no_judge": True},
            )
        has_eval_source = False
        if eval_data is not None:
            eval_path = Path(eval_data).expanduser()
            if not eval_path.is_file():
                raise ActuatorRefusal(
                    f"--max-kld evaluation data file not found at {eval_path}. "
                    f"Pass a readable --eval-data FILE. Nothing was exported.",
                    code="eval_data_missing",
                    facts={"eval_data": str(eval_path)},
                )
            has_eval_source = True
        elif judge_run is not None:
            from actuator.audit.receipt import read_receipt
            from actuator.eval import heldout

            try:
                if (judge_run / "receipt.json").is_file():
                    dataset = read_receipt(judge_run)["run"].get("dataset")
                else:
                    split_train = judge_run / "data" / "train.jsonl"
                    dataset = str(split_train) if split_train.is_file() else None
                has_eval_source = heldout.unseen(dataset) is not None
            except Exception:
                has_eval_source = False
        if not has_eval_source:
            raise ActuatorRefusal(
                "--max-kld requires unseen evaluation rows to measure KL divergence: pass "
                "--eval-data FILE, or export a training run with a held-out split (without "
                "--no-judge). Nothing was exported.",
                code="eval_data_missing",
                facts={"max_kld": max_kld},
                remedies=({"choose": "data"},),
            )
    _calibration.assert_disjoint_files(calibration_data, eval_data)
    if calibration_data is None and judge_run is not None and eval_data is not None:
        if (judge_run / "receipt.json").is_file():
            _calibration.assert_disjoint_files(training_rows(judge_run), eval_data)
        elif (judge_run / "data" / "train.jsonl").is_file():
            _calibration.assert_disjoint_files(judge_run / "data" / "train.jsonl", eval_data)

    _refuse_unconvertible(model)

    provided_imatrix: Path | None = None
    if imatrix_path is not None:
        provided_imatrix = Path(imatrix_path).expanduser()
        if not provided_imatrix.is_file():
            raise ActuatorRefusal(
                f"Precomputed importance matrix not found at {provided_imatrix}. "
                f"Pass a readable imatrix_path file or omit it to build one. Nothing was exported.",
                code="calibration_data_missing",
                facts={"imatrix_path": str(provided_imatrix)},
            )

    has_imatrix_input = bool(
        provided_imatrix is not None
        or calibration is not None
        or calibration_data is not None
        or cal_norm != "full"
    )
    compat_report, loaded_mask = _validate_gguf_options(
        model,
        types,
        has_imatrix=has_imatrix_input,
        target_vram=target_vram,
        max_kld=max_kld,
        alloc_mode=alloc_mode,
        allocation=allocation,
        calibration_mode=cal_norm,
        calibration_mix=calibration_mix,
        context_length=context,
        kv_quant=kv_quant or "f16",
        prune_experts=prune_experts,
        trim_vocab=trim_vocab,
        allow_custom_runtime=allow_custom_runtime,
    )
    for warning in compat_report.warnings:
        print(f"  warning: {warning.message}", file=sys.stderr)
    if loaded_mask is not None and str(loaded_mask.calibration_mode).strip().lower() != cal_norm:
        print(
            f"  warning: the allocation mask was made with --calibration-mode "
            f"{loaded_mask.calibration_mode}, this export calibrates with {cal_norm}: "
            f"its importance matrix differs, so the file will not be byte-identical.",
            file=sys.stderr,
        )

    parsed_trim = _parse_trim_vocab_spec(trim_vocab)
    effective_calibration: Sequence[str] | None = None
    masked_rows_source: str | Path | None = None
    if provided_imatrix is not None:
        effective_calibration = None
        masked_rows_source = None
    elif cal_norm == "assistant-masked":
        masked_rows_source = calibration_data or (
            training_rows(judge_run)
            if judge_run is not None and (judge_run / "receipt.json").is_file()
            else (
                judge_run / "data" / "train.jsonl"
                if judge_run is not None and (judge_run / "data" / "train.jsonl").is_file()
                else None
            )
        )
        if masked_rows_source is None:
            raise ActuatorRefusal(
                "--calibration-mode assistant-masked needs --calibration-data FILE (or a run's "
                "local training rows). Nothing was exported.",
                code="calibration_data_missing",
                facts={"calibration_mode": calibration_mode},
                remedies=({"choose": "data"},),
            )
    elif cal_norm == "assistant-only":
        from actuator.actuators import dynamic_gguf

        raw_rows: Sequence[Any]
        if calibration is not None:
            raw_rows = calibration
        else:
            src_rows: Path | None = None
            if calibration_data is not None:
                cand = Path(calibration_data).expanduser()
                if cand.is_file():
                    src_rows = cand
            elif judge_run is not None:
                if (judge_run / "receipt.json").is_file():
                    src_rows = training_rows(judge_run)
                elif (judge_run / "data" / "train.jsonl").is_file():
                    src_rows = judge_run / "data" / "train.jsonl"
            if src_rows is not None:
                from actuator.data.rows import validate as validate_rows

                raw_rows = list(validate_rows(src_rows).rows[:CALIBRATION_ROWS])
            else:
                raw_rows = ()
        effective_calibration = dynamic_gguf.prepare_calibration_texts(
            raw_rows,
            mode="assistant-only",
            mix_ratio=float(calibration_mix),
        )
    elif calibration is not None:
        if all(isinstance(item, str) for item in calibration):
            effective_calibration = list(calibration)
        else:
            from actuator.actuators import dynamic_gguf

            effective_calibration = dynamic_gguf.prepare_calibration_texts(
                calibration,
                mode="full",
                mix_ratio=0.0,
            )
    elif calibration_data is not None:
        chat_framing: bool | None = (
            trained_as_chat(judge_run, calibration_data)
            if judge_run is not None and (judge_run / "receipt.json").is_file()
            else None
        )
        bundle = _calibration.prepare_calibration_texts(
            calibration_data,
            model_dir=model,
            mode=cal_norm,
            mix=calibration_mix,
            chat=chat_framing,
        )
        effective_calibration = bundle.texts
    elif cal_norm == "assistant-dense":
        raise ActuatorRefusal(
            "--calibration-mode assistant-dense requires --calibration-data FILE (or a run's "
            "local training rows with --imatrix). Nothing was exported.",
            code="calibration_data_missing",
            facts={"calibration_mode": calibration_mode},
            remedies=({"choose": "data"},),
        )

    dynamic_mode = target_vram is not None or max_kld is not None
    has_mask_or_structural = any(
        x is not None for x in (loaded_mask, prune_experts, parsed_trim)
    )
    use_masked_imatrix = (provided_imatrix is None) and (cal_norm == "assistant-masked")
    direct, _need_quantize, need_llama_imatrix = _gguf_tool_needs(
        types,
        dynamic=dynamic_mode,
        imatrix=(effective_calibration is not None),
        masked_imatrix=use_masked_imatrix,
        has_imatrix_file=(provided_imatrix is not None),
        force_quantize=has_mask_or_structural,
    )
    if converter is None:
        refuse_dropped_output(model)
    _preflight(
        model,
        out,
        types,
        direct,
        dynamic=bool(dynamic_mode or loaded_mask is not None),
        max_kld=(max_kld is not None),
    )

    def say(named: str, plain: str) -> None:
        """The line that announces a step: naming its program when its output follows here,
        in plain words when that output goes to ``log``."""
        print(named if log is None else plain, flush=True)

    need_ppl = (
        max_kld is not None
        or (target_vram is not None and cpu_moe in (None, 0) and kv_quant_v is None)
        or (prune_experts is not None and not allow_unverified)
    )
    tools, quantize, imatrix, (command, converter_name, needs) = gguf_tools(
        types,
        converter=converter,
        imatrix=need_llama_imatrix,
        masked_imatrix=use_masked_imatrix,
        has_imatrix_file=(provided_imatrix is not None),
        dynamic=dynamic_mode,
        verbose=log is None,
        force_quantize=has_mask_or_structural,
        need_perplexity=need_ppl,
    )

    converter_extra_flags: list[str] = []
    if no_nextn or mtp:
        from actuator.actuators import dynamic_gguf

        conv_script: Path | None = None
        if converter is not None:
            cand = Path(converter)
            if cand.is_file():
                conv_script = cand
            elif command and Path(command[-1]).is_file():
                conv_script = Path(command[-1])
        if not dynamic_gguf.supports_mtp_flag(model, conv_script, tools_dir=tools):
            flag_name = "--mtp" if mtp else "--no-nextn"
            raise ActuatorRefusal(
                f"{flag_name} is not supported for {model}: either the model declares no "
                f"NextN/MTP layers (num_nextn_predict_layers) or the GGUF converter does not "
                f"support MTP export for this architecture. Leave out {flag_name}. Nothing was "
                f"exported.",
                facts={"flag": flag_name, "model": str(model)},
            )
        converter_extra_flags.append("--mtp" if mtp else "--no-nextn")

    if making is not None:
        print(making, flush=True)
    made = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    if log is not None:
        log.write_text("", encoding="utf-8")  # this export's output alone
    one = dynamic_mode or loaded_mask is not None or len(types) == 1
    written: list[tuple[str, ExportArtifact, Path]] = []
    trim_keep_ids: list[int] | None = None
    trim_texts: list[str] | None = None
    trim_result: Any | None = None

    def publish(
        kind: str,
        convert_fn: Callable[..., None],
        exporter: str,
        *,
        tensor_types: dict[str, str] | None = None,
    ) -> None:
        name = "model.gguf" if one else f"model-{kind}.gguf"
        artifact = export_gguf(
            model,
            out / name,
            converter=convert_fn,
            tensor_types=tensor_types if tensor_types is not None else {"*": kind},
            converter_name=exporter,
        )
        modelfile = out / ("Modelfile" if one else f"Modelfile-{kind}")
        lines = f"FROM ./{name}\n" + (f'SYSTEM """{system}"""\n' if system else "")
        modelfile.write_text(lines, encoding="utf-8")
        written.append((kind, artifact, modelfile))
        if (
            parsed_trim is not None
            and trim_result is not None
            and trim_keep_ids is not None
        ):
            orig_v_meta = int(trim_result.original_vocab_size)
            new_v_meta = int(trim_result.new_vocab_size)
            dropped_meta = orig_v_meta - new_v_meta
            meta_doc = {
                "spec": parsed_trim,
                "original_vocab_size": orig_v_meta,
                "trimmed_vocab_size": new_v_meta,
                "tokens_dropped": dropped_meta,
                "tokens_dropped_fraction": round(dropped_meta / max(orig_v_meta, 1), 6),
                "merges_before": int(trim_result.merges_before),
                "merges_after": int(trim_result.merges_after),
                "tensors_trimmed": list(trim_result.tensors_trimmed),
                "parity_gate": trim_result.parity_gate,
                "tokenizer_family": trim_result.tokenizer_family,
                "kept_token_ids": [int(i) for i in trim_keep_ids],
            }
            meta_dir = Path(artifact.path).parent
            meta_target = meta_dir / "vocab_trim_meta.json"
            meta_tmp = meta_dir / f".vocab_trim_meta.{os.getpid()}.tmp"
            try:
                meta_tmp.write_text(
                    json.dumps(meta_doc, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(meta_tmp, meta_target)
            finally:
                meta_tmp.unlink(missing_ok=True)

    def convert(path: Path, outtype: str) -> None:
        say(f"  converting {model} to GGUF ({converter_name})", "Converting your model to GGUF ...")
        extra = list(converter_extra_flags)
        if converter is None and not mtp and "--no-mtp" not in extra and _needs_no_mtp(model):
            extra.append("--no-mtp")
        _start(
            [*command, str(model), "--outfile", str(path), "--outtype", outtype, *extra],
            log,
        )
        _strip_zero_qwen35_output_biases(path)

    try:
        if direct:
            publish(GGUF_DIRECT, lambda _src, path, **_: convert(path, GGUF_DIRECT), converter_name)
            return written
        with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=out) as work:
            staging = Path(work).absolute()
            base, matrix = staging / "16-bit.gguf", None
            convert(base, "auto")
            if provided_imatrix is not None:
                matrix = staging / "imatrix.gguf"
                shutil.copy2(provided_imatrix, matrix)
            elif use_masked_imatrix:
                from actuator.actuators import dynamic_gguf

                matrix = staging / "imatrix.gguf"
                _, base_tensors = dynamic_gguf.inspect_gguf_tensors(base, tools_dir=tools)
                say(
                    "  building assistant-masked importance matrix (PyTorch forward hooks)",
                    "Measuring assistant-token importance ...",
                )
                assert masked_rows_source is not None
                masked_chat = (
                    trained_as_chat(judge_run, masked_rows_source)
                    if judge_run is not None and (judge_run / "receipt.json").is_file()
                    else None
                )
                _calibration.write_masked_imatrix(
                    model,
                    masked_rows_source,
                    matrix,
                    gguf_tensor_names={t.name for t in base_tensors},
                    tools_dir=tools,
                    chat=masked_chat,
                )
            elif effective_calibration is not None:
                text, matrix = staging / "calibration.txt", staging / "imatrix.gguf"
                text.write_text("\n".join(effective_calibration), encoding="utf-8")
                say(
                    f"  building an importance matrix from {len(effective_calibration)} "
                    f"calibration rows (llama-imatrix)",
                    f"Measuring which parts of your model matter most, on "
                    f"{len(effective_calibration)} examples ...",
                )
                imatrix_cmd = [
                    str(imatrix),
                    "-m",
                    str(base),
                    "-f",
                    text.name,
                    "-o",
                    matrix.name,
                    "--chunks",
                    "32",
                    "--parse-special",
                ]
                if mtp:
                    imatrix_cmd += ["--nextn"]
                _start(imatrix_cmd, log, staging)

            # Stage 4c: Physical MoE expert pruning + companion imatrix subsetting before PTQ.
            unpruned_base = base
            prune_experts_info: dict[str, Any] | None = None
            if prune_experts is not None:
                from actuator.compress import structural_judge
                from actuator.compress.moe_prune import prune_moe_experts

                pruned_base = staging / "16-bit-pruned.gguf"
                pruned_matrix = staging / "imatrix-pruned.gguf" if matrix is not None else None
                say(
                    f"  pruning MoE experts to {prune_experts} per layer (moe_prune)",
                    f"Pruning MoE experts to {prune_experts} per layer ...",
                )
                prune_res = prune_moe_experts(
                    unpruned_base,
                    pruned_base,
                    keep_experts=int(prune_experts),
                    imatrix_src=matrix,
                    imatrix_dst=pruned_matrix,
                )
                prune_experts_info = {
                    "requested_keep_experts": int(prune_experts),
                    "original_expert_count": int(prune_res.original_expert_count),
                    "kept_expert_counts": {
                        str(k): int(v) for k, v in sorted(prune_res.kept_expert_counts.items())
                    },
                    "imatrix_guided": matrix is not None,
                    "src_bytes": int(prune_res.src_bytes),
                    "dst_bytes": int(prune_res.dst_bytes),
                }
                if not allow_unverified:
                    say(
                        "  judging pruned 16-bit model against unpruned 16-bit (llama-perplexity)",
                        "Checking how much expert pruning changed the 16-bit model ...",
                    )
                    cut_log = log if log is not None else (staging / "prune-judge.log")
                    measured_cut = structural_judge.measure_cut(
                        unpruned_base,
                        pruned_base,
                        structural_judge.default_judge_text(),
                        work_dir=staging,
                        log=cut_log,
                        say=(lambda line: print(f"  {line}", file=sys.stderr, flush=True))
                        if log is None
                        else None,
                        tools_dir=tools,
                    )
                    cut_max_kld = (
                        min(float(max_kld), structural_judge.WRECK_KLD)
                        if max_kld is not None
                        else structural_judge.OK_KLD
                    )
                    cut_state = structural_judge.classify_cut(measured_cut, max_kld=cut_max_kld)
                    prune_experts_info["structural_verdict"] = {
                        "state": cut_state,
                        "max_kld": cut_max_kld,
                        "wreck_kld": structural_judge.WRECK_KLD,
                        "measured": measured_cut,
                        "summary": structural_judge.describe_cut(measured_cut),
                    }
                    if cut_state == "wrecked" or (max_kld is not None and cut_state != "ok"):
                        raise structural_judge.refuse_cut(
                            measured_cut,
                            state=cut_state,
                            max_kld=cut_max_kld,
                            has_imatrix=matrix is not None,
                        )
                    if cut_state == "damaged":
                        print(
                            f"  warning: MoE expert pruning measurably changed the model "
                            f"({structural_judge.describe_cut(measured_cut)}).",
                            file=sys.stderr,
                        )
                else:
                    prune_experts_info["structural_verdict"] = {
                        "state": "unverified",
                        "max_kld": None,
                        "wreck_kld": structural_judge.WRECK_KLD,
                        "measured": None,
                        "summary": "Structural cut judge bypassed via --allow-unverified.",
                    }
                base = pruned_base
                if pruned_matrix is not None:
                    matrix = pruned_matrix

            exporter = f"{converter_name}; {quantize}" + (
                f" --imatrix ({'assistant-masked' if use_masked_imatrix else imatrix})"
                if matrix
                else ""
            )
            flags = ["--imatrix", matrix.name] if matrix is not None else []
            allocation_dict: dict[str, Any] | None = None
            mask_to_save: Any | None = None
            resolved_cpu_moe: int | None = cpu_moe if isinstance(cpu_moe, int) else None

            def _run_quantize_with_optional_trim(
                kind: str,
                dst: Path,
                *,
                extra_flags: Sequence[str] = (),
                prebuilt: Path | None = None,
                say_named: str | None = None,
                say_plain: str | None = None,
            ) -> None:
                nonlocal trim_keep_ids, trim_texts, trim_result
                dst_abs = Path(dst).absolute()
                if parsed_trim is None:
                    if prebuilt is not None and prebuilt.is_file():
                        shutil.copy2(prebuilt, dst_abs)
                        return
                    if say_named and say_plain:
                        say(say_named, say_plain)
                    _start(
                        [
                            str(quantize),
                            *flags,
                            *extra_flags,
                            str(base),
                            str(dst_abs),
                            kind.upper(),
                        ],
                        log,
                        staging,
                    )
                    return

                from actuator.compress import vocab_trim

                pre_trim = staging / f"pre-trim-{kind}.gguf"
                try:
                    if prebuilt is not None and prebuilt.is_file():
                        shutil.copy2(prebuilt, pre_trim)
                    else:
                        if say_named and say_plain:
                            say(say_named, say_plain)
                        _start(
                            [
                                str(quantize),
                                *flags,
                                *extra_flags,
                                str(base),
                                str(pre_trim),
                                kind.upper(),
                            ],
                            log,
                            staging,
                        )
                    say(
                        f"  trimming vocabulary ({parsed_trim}) without requantizing "
                        f"kept rows (vocab_trim)",
                        f"Trimming unused vocabulary tokens ({parsed_trim}) ...",
                    )
                    if trim_keep_ids is None:
                        trim_texts = _load_trim_calibration_texts(
                            model,
                            judge_run,
                            effective_calibration,
                            calibration_data=calibration_data,
                            calibration_mode=cal_norm,
                            calibration_mix=float(calibration_mix),
                        )
                        trim_keep_ids = _resolve_trim_keep_ids(
                            pre_trim,
                            parsed_trim,
                            trim_texts,
                            tools_dir=tools,
                        )
                    res = vocab_trim.trim_gguf_vocab(
                        pre_trim,
                        dst_abs,
                        trim_keep_ids,
                        calibration_texts=trim_texts,
                        tools_dir=tools,
                    )
                    if trim_result is None:
                        dropped = res.original_vocab_size - res.new_vocab_size
                        dropped_pct = (
                            100.0 * dropped / res.original_vocab_size
                            if res.original_vocab_size > 0
                            else 0.0
                        )
                        print(
                            f"  trimmed vocabulary: {res.original_vocab_size:,} -> "
                            f"{res.new_vocab_size:,} tokens ({dropped:,} dropped, "
                            f"{dropped_pct:.1f}%; dropped tokens cannot be produced on "
                            f"off-domain text).",
                            flush=True,
                        )
                    trim_result = res
                finally:
                    pre_trim.unlink(missing_ok=True)

            if loaded_mask is not None:
                from actuator.actuators import dynamic_gguf

                _verify_loaded_allocation_mask(
                    loaded_mask,
                    base,
                    pruned=(prune_experts is not None),
                )
                mask_overrides = _mask_overrides_for_file(loaded_mask)
                extra_mask_flags: list[str] = []
                if mask_overrides:
                    tt_file = dynamic_gguf.write_tensor_type_file(
                        mask_overrides, staging / "tensor_types.txt"
                    )
                    extra_mask_flags = ["--tensor-type-file", tt_file.name]
                allocation_dict = loaded_mask.as_dict()

                def _quantized_mask(_src: object, path: Path, **_: object) -> None:
                    _run_quantize_with_optional_trim(
                        loaded_mask.base_quant,
                        path,
                        extra_flags=extra_mask_flags,
                        say_named=(
                            f"  quantizing mixed-precision layers "
                            f"(base {loaded_mask.base_quant}, llama-quantize)"
                        ),
                        say_plain="Quantizing mixed-precision layers ...",
                    )

                publish(
                    loaded_mask.base_quant,
                    _quantized_mask,
                    exporter,
                    tensor_types=dict(loaded_mask.tensor_types),
                )
            elif dynamic_mode:
                from actuator.actuators import dynamic_gguf
                from actuator.eval.quantized import judge_export
                from actuator.recipes import hardware

                gguf_meta, base_tensors = dynamic_gguf.inspect_gguf_tensors(base, tools_dir=tools)
                eff_kv = kv_quant or "f16"
                host_ram_bytes = hardware.host_memory()
                use_water_fill_anchor = (
                    target_vram is not None
                    and max_kld is None
                    and cpu_moe in (None, 0)
                    and kv_quant_v is None
                )
                if use_water_fill_anchor:
                    active_mask = _dynamic_plan(
                        base=base,
                        matrix=matrix,
                        staging=staging,
                        tools=tools,
                        quantize=quantize,
                        prepared_calibration=effective_calibration,
                        target_vram=target_vram,
                        max_kld=None,
                        alloc_mode=alloc_mode,
                        calibration_mode=cal_norm,
                        context_length=context,
                        kv_quant=eff_kv,
                        log=log,
                        say=say,
                    )
                    wf_overrides = _mask_overrides_for_file(active_mask)
                    extra_wf_flags: list[str] = []
                    if wf_overrides:
                        tt_file = dynamic_gguf.write_tensor_type_file(
                            wf_overrides, staging / "tensor_types.txt"
                        )
                        extra_wf_flags = ["--tensor-type-file", tt_file.name]
                    allocation_dict = {
                        **active_mask.as_dict(),
                        "llama_server_command": dynamic_gguf.build_llama_server_command(
                            "model.gguf",
                            context=context,
                            kv_quant=eff_kv,
                            cpu_moe_layers=0,
                        ),
                    }

                    def _quantized_wf(_src: object, path: Path, **_: object) -> None:
                        _run_quantize_with_optional_trim(
                            active_mask.base_quant,
                            path,
                            extra_flags=extra_wf_flags,
                            say_named=(
                                f"  quantizing mixed-precision layers "
                                f"(base {active_mask.base_quant}, llama-quantize)"
                            ),
                            say_plain="Quantizing mixed-precision layers ...",
                        )

                    publish(
                        active_mask.base_quant,
                        _quantized_wf,
                        exporter,
                        tensor_types=dict(active_mask.tensor_types),
                    )
                    mask_to_save = active_mask
                else:
                    plan: dynamic_gguf.AllocationPlan | None = None
                    if target_vram is not None:
                        plan = dynamic_gguf.plan_dynamic_allocation(
                            gguf_meta,
                            base_tensors,
                            target_vram=target_vram,
                            context=context,
                            kv_quant=eff_kv,
                            kv_quant_v=kv_quant_v,
                            cpu_moe=cpu_moe,
                            has_imatrix=matrix is not None,
                            system_ram_bytes=host_ram_bytes,
                            quantize_bin=quantize,
                            base_gguf=base,
                            imatrix_path=matrix,
                            model_filename="model.gguf",
                            alloc_mode=alloc_mode,
                            calibration_mode=cal_norm,
                        )
                        resolved_cpu_moe = plan.cpu_moe_layers
                        allocation_dict = plan.as_dict()

                    if max_kld is not None:
                        search_tiers = dynamic_gguf.DYNAMIC_TIERS
                        if plan is not None:
                            tier_names = [t.name for t in search_tiers]
                            if plan.tier_name in tier_names:
                                start_idx = tier_names.index(plan.tier_name)
                                search_tiers = search_tiers[start_idx:]

                        trial_files: dict[tuple[str, tuple[tuple[str, str], ...]], Path] = {}
                        best_passing_key: tuple[str, tuple[tuple[str, str], ...]] | None = None
                        trial_idx = 0

                        def _judge_tier(base_type: str, overrides: dict[str, str]) -> float:
                            nonlocal trial_idx, best_passing_key
                            trial_idx += 1
                            trial_dir = staging / f"kld-trial-{trial_idx}"
                            trial_dir.mkdir(parents=True, exist_ok=True)
                            tt_path = dynamic_gguf.write_tensor_type_file(
                                overrides, trial_dir / "tensor_types.txt"
                            )
                            trial_gguf = trial_dir / f"trial-{base_type}.gguf"
                            say(
                                f"  quantizing KLD trial {trial_idx} ({base_type}, llama-quantize)",
                                f"Testing dynamic tier {trial_idx} ({base_type}) ...",
                            )
                            _start(
                                [
                                    str(quantize),
                                    *flags,
                                    "--tensor-type-file",
                                    str(tt_path),
                                    str(base),
                                    str(trial_gguf),
                                    base_type.upper(),
                                ],
                                log,
                                staging,
                            )
                            doc = judge_export(
                                judge_run,
                                [trial_gguf],
                                base=unpruned_base,
                                speed=False,
                                verbose=log is None,
                                tools_dir=tools,
                                log=log,
                                data_file=eval_data,
                                calibration_file=calibration_data,
                                kv_quant=kv_quant,
                                context=context,
                                cpu_moe=resolved_cpu_moe,
                                reference_model=model,
                                out_dir=trial_dir,
                            )
                            kld_val = float(doc["files"][0]["kld_mean"])
                            trial_key = (base_type, tuple(sorted(overrides.items())))
                            if kld_val <= max_kld:
                                if (
                                    best_passing_key is not None
                                    and best_passing_key != trial_key
                                    and best_passing_key in trial_files
                                ):
                                    old_path = trial_files.pop(best_passing_key)
                                    old_path.unlink(missing_ok=True)
                                trial_files[trial_key] = trial_gguf
                                best_passing_key = trial_key
                            else:
                                trial_gguf.unlink(missing_ok=True)
                            return kld_val

                        kld_result = dynamic_gguf.select_by_max_kld(
                            base_tensors,
                            gguf_meta,
                            max_kld=max_kld,
                            judge_fn=_judge_tier,
                            has_imatrix=matrix is not None,
                            tiers=search_tiers,
                        )
                        chosen = kld_result.selected
                        chosen_overrides = dict(chosen.tensor_overrides)
                        chosen_kind = chosen.base_type
                        chosen_key = (chosen_kind, tuple(sorted(chosen_overrides.items())))
                        cached_trial = trial_files.get(chosen_key)
                        actual_bytes = (
                            cached_trial.stat().st_size
                            if cached_trial is not None and cached_trial.is_file()
                            else None
                        )
                        chosen_plan = dynamic_gguf.summarize_tier_allocation(
                            gguf_meta,
                            base_tensors,
                            tier_name=chosen.tier_name,
                            base_type=chosen.base_type,
                            tensor_overrides=chosen_overrides,
                            target_vram=target_vram,
                            context=context,
                            kv_quant=eff_kv,
                            kv_quant_v=kv_quant_v,
                            cpu_moe=cpu_moe,
                            system_ram_bytes=host_ram_bytes,
                            actual_total_bytes=actual_bytes,
                            model_filename="model.gguf",
                        )
                        resolved_cpu_moe = chosen_plan.cpu_moe_layers
                        allocation_dict = {
                            **chosen_plan.as_dict(),
                            "tensor_overrides": chosen_overrides,
                            "max_kld": max_kld,
                            "selected_kld_mean": chosen.kld_mean,
                            "kld_trials": [
                                {
                                    "tier_name": t.tier_name,
                                    "base_type": t.base_type,
                                    "kld_mean": t.kld_mean,
                                    "estimated_bytes": t.estimated_bytes,
                                }
                                for t in kld_result.trials
                            ],
                        }

                        def _publish_kld_winner(_src: object, path: Path, **_: object) -> None:
                            tt_file = dynamic_gguf.write_tensor_type_file(
                                chosen_overrides, staging / "tensor_types.txt"
                            )
                            _run_quantize_with_optional_trim(
                                chosen_kind,
                                path,
                                extra_flags=["--tensor-type-file", tt_file.name],
                                prebuilt=cached_trial,
                            )

                        publish(
                            chosen_kind,
                            _publish_kld_winner,
                            exporter,
                            tensor_types=chosen_overrides,
                        )
                        mask_to_save = chosen_plan
                    else:
                        assert plan is not None
                        tt_file = dynamic_gguf.write_tensor_type_file(
                            plan.tensor_overrides, staging / "tensor_types.txt"
                        )

                        def _quantized_dynamic(_src: object, path: Path, **_: object) -> None:
                            _run_quantize_with_optional_trim(
                                plan.base_type,
                                path,
                                extra_flags=["--tensor-type-file", tt_file.name],
                                say_named=(
                                    f"  quantizing {plan.tier_name} "
                                    f"({plan.base_type}, llama-quantize)"
                                ),
                                say_plain=f"Shrinking it to {plan.tier_name} ...",
                            )

                        publish(
                            plan.base_type,
                            _quantized_dynamic,
                            exporter,
                            tensor_types=plan.tensor_overrides,
                        )
                        mask_to_save = plan
            else:
                for kind in types:

                    def quantized(_src: object, path: Path, *, kind: str = kind, **_: object) -> None:
                        _run_quantize_with_optional_trim(
                            kind,
                            path,
                            say_named=f"  quantizing to {kind} (llama-quantize)",
                            say_plain=f"Shrinking it to {kind} ...",
                        )

                    publish(kind, quantized, exporter)

            if mask_to_save is not None:
                from actuator.actuators import dynamic_gguf

                dynamic_gguf.save_allocation_mask(mask_to_save, out / "allocation-mask.json")

            judged = [Path(a.path) for kind, a, _ in written if kind not in GGUF_UNQUANTIZED]
            effective_judge_run = (
                judge_run
                if judge_run is not None and (Path(judge_run) / "receipt.json").is_file()
                else None
            )
            if (
                not skip_final_judge
                and not no_judge
                and (effective_judge_run is not None or eval_data is not None)
                and judged
            ):
                # Against this 16-bit file, so the model is converted once; the judgement
                # converts only when it is given none.
                from actuator.eval.quantized import judge_export

                # Always compare against the unpruned 16-bit model so MoE expert-pruning KLD
                # is never hidden behind a pruned reference.
                judge_source = unpruned_base
                judge_base = judge_source
                vocab_trim_info: dict[str, Any] | None = None
                if parsed_trim is not None and trim_keep_ids is not None:
                    from actuator.compress import vocab_trim

                    trimmed_base = staging / "16-bit-trimmed.gguf"
                    base_trim_res = vocab_trim.trim_gguf_vocab(
                        judge_source,
                        trimmed_base,
                        trim_keep_ids,
                        calibration_texts=trim_texts,
                        tools_dir=tools,
                    )
                    judge_base = trimmed_base
                    summary_res = trim_result if trim_result is not None else base_trim_res
                    orig_vocab = int(summary_res.original_vocab_size)
                    new_vocab = int(summary_res.new_vocab_size)
                    dropped = orig_vocab - new_vocab
                    vocab_trim_info = {
                        "spec": parsed_trim,
                        "original_vocab_size": orig_vocab,
                        "trimmed_vocab_size": new_vocab,
                        "tokens_dropped": dropped,
                        "tokens_dropped_fraction": round(dropped / max(orig_vocab, 1), 6),
                        "merges_before": int(summary_res.merges_before),
                        "merges_after": int(summary_res.merges_after),
                        "tensors_trimmed": list(summary_res.tensors_trimmed),
                        "parity_gate": summary_res.parity_gate,
                        "tokenizer_family": summary_res.tokenizer_family,
                    }

                rows_named, rows_plain = (
                    ("the run's unseen rows", "the examples the run held back")
                    if eval_data is None
                    else (f"the rows of {Path(eval_data).name}", f"the examples in {Path(eval_data).name}")
                )
                if vocab_trim_info is not None:
                    ref_label = (
                        "vocabulary-trimmed unpruned 16-bit model"
                        if prune_experts_info is not None
                        else "vocabulary-trimmed 16-bit model"
                    )
                    say(
                        f"  judging {len(judged)} vocabulary-trimmed quantized file(s) against "
                        f"the {ref_label} on {rows_named} (reduced vocabulary only)",
                        f"Comparing the smaller file{'s' if len(judged) > 1 else ''} with the "
                        f"{ref_label} on {rows_plain} (reduced vocabulary only) ...",
                    )
                elif prune_experts_info is not None:
                    say(
                        f"  judging {len(judged)} expert-pruned quantized file(s) against the "
                        f"unpruned 16-bit model on {rows_named}",
                        f"Comparing the smaller file{'s' if len(judged) > 1 else ''} with the "
                        f"unpruned full-size model on {rows_plain} ...",
                    )
                else:
                    say(
                        f"  judging {len(judged)} quantized file(s) against the 16-bit model on "
                        f"{rows_named}",
                        f"Comparing the smaller file{'s' if len(judged) > 1 else ''} with the "
                        f"full-size model on {rows_plain} ...",
                    )
                extra_judge: dict[str, Any] = {}
                if allocation_dict is not None:
                    extra_judge["allocation"] = allocation_dict
                if kv_quant is not None:
                    extra_judge["kv_quant"] = kv_quant
                if judge_context is not None:
                    extra_judge["context"] = judge_context
                if resolved_cpu_moe is not None:
                    extra_judge["cpu_moe"] = resolved_cpu_moe
                if eval_data is not None:
                    extra_judge["data_file"] = eval_data
                if calibration_data is not None:
                    extra_judge["calibration_file"] = calibration_data
                if effective_judge_run is None:
                    extra_judge["reference_model"] = model
                if vocab_trim_info is not None:
                    extra_judge["vocab_trim"] = vocab_trim_info
                    extra_judge["untrimmed_base"] = judge_source
                    extra_judge["kept_token_ids"] = trim_keep_ids
                if prune_experts_info is not None:
                    extra_judge["prune_experts"] = prune_experts_info
                try:
                    judged_doc = judge_export(
                        effective_judge_run,
                        judged,
                        base=judge_base,
                        verbose=log is None,
                        tools_dir=tools,
                        log=log,
                        **extra_judge,
                    )
                    if vocab_trim_info is not None:
                        vt = judged_doc.get("vocab_trim") or {}
                        cov = vt.get("unseen_token_coverage")
                        drp = vt.get("unseen_dropped_token_rate")
                        cov_note = (
                            f" (unseen-row token coverage {cov * 100:.1f}%, "
                            f"dropped-token rate {drp * 100:.1f}%)"
                            if isinstance(cov, (int, float)) and isinstance(drp, (int, float))
                            else ""
                        )
                        print(
                            f"  note: quantized.json KLD measures quantization error within the "
                            f"reduced vocabulary only{cov_note}; dropped tokens cannot be "
                            f"generated on off-domain text.",
                            flush=True,
                        )
                except ActuatorRefusal as exc:  # the files stand; only their judgement is missing
                    if eval_data is not None:
                        names = ", ".join(Path(a.path).name for _, a, _ in written)
                        verb = "is" if len(written) == 1 else "are"
                        why = str(exc)
                        raise ActuatorRefusal(
                            f"{names} {verb} written in {out}, but {why[:1].lower()}{why[1:]}",
                            code=exc.code,
                            facts={**exc.facts, "written": [str(a.path) for _, a, _ in written]},
                            remedies=exc.remedies,
                        ) from exc
                    print(f"{'  ' if log is None else ''}{exc}", file=sys.stderr)
    except ExportRefused as exc:  # most often a program exited 0 without a valid GGUF
        if log is None:
            raise ActuatorRefusal(f"{_kept(written, out)}{exc}") from exc
        _show_tail(log)
        raise ActuatorRefusal(f"{_kept(written, out)}{exc} (its output is above)") from exc
    except subprocess.CalledProcessError as exc:
        program = Path(str(exc.cmd[0])).name
        if program == quantize.name:
            what = (
                f"llama-quantize exited {exc.returncode} (its output is above). If it says the "
                f"type needs an importance matrix, add --imatrix; --quant f16 without --imatrix "
                f"writes the model unquantized, without llama-quantize."
            )
        elif program == imatrix.name:
            what = (
                f"llama-imatrix exited {exc.returncode} (its output is above). It needs at least "
                f"1,024 tokens of training rows; leave out --imatrix to export without it."
            )
        else:
            what = f"the converter {converter_name} exited {exc.returncode} (its output is above)."
            what = f"{what} {needs}".rstrip()
        raise ActuatorRefusal(f"{_kept(written, out)}{what}") from exc
    finally:
        if made and not any(out.iterdir()):  # nothing written: no folder left behind
            out.rmdir()
    return written


def _kept(written: Sequence[tuple[str, ExportArtifact, Path]], out: Path) -> str:
    """The start of a GGUF refusal: what is already written, or that nothing was."""
    if not written:
        return "nothing was exported: "
    files = ", ".join(Path(artifact.path).name for _, artifact, _ in written)
    return f"{files} {'is' if len(written) == 1 else 'are'} written in {out}; the rest are not: "


def torchao_ready(model_dir: str | Path, scheme: str, *, as_trained: bool = False) -> None:
    """The checks of a torchao export (:func:`torchao`) that need none of the model's weights:
    the scheme, torchao installed, and a model it can write (from its configuration; a LoRA
    adapter kept alone: its original's). ``actuator export`` makes them before it merges such an
    adapter, so no refusal comes after the merge's work."""
    _refuse_reward_model(Path(model_dir), "torchao's checkpoint")
    if scheme in TORCHAO_UNSUPPORTED:
        own = " (the scheme this run trained for, training.qat_scheme)" if as_trained else ""
        raise ActuatorRefusal(
            f"--torchao {scheme}{own} cannot be written on this install: "
            f"{TORCHAO_UNSUPPORTED[scheme]}. Export another scheme "
            f"({', '.join(TORCHAO_SCHEMES)}), or --gguf. Nothing was exported."
        )
    if scheme not in TORCHAO_SCHEMES:
        raise ActuatorRefusal(
            f"--torchao {scheme} is not one of training.qat_scheme's schemes (Unsloth's names). "
            f"This install writes {', '.join(TORCHAO_SCHEMES)}. Nothing was exported."
        )
    if importlib.util.find_spec("torchao") is None:
        raise ActuatorRefusal(
            "--torchao needs torchao, which Actuator's installer adds on Linux with an NVIDIA "
            "GPU. On a Mac, --mlx --q-bits 4 writes a quantized model for Apple Silicon; "
            "anywhere, --gguf writes one for Ollama and LM Studio. Nothing was exported."
        )
    _refuse_images(
        Path(model_dir),
        "torchao's checkpoint of it would answer without seeing them: this export loads it as a "
        "causal language model and saves its tokenizer, not the processor that turns a picture "
        "into the model's input",
    )


def vllm_ready(model_dir: str | Path) -> Path:
    """The checks of an llm-compressor export (:func:`vllm`) that need none of the model's
    weights, as :func:`torchao_ready`; the Python of llm-compressor's environment."""
    _refuse_reward_model(Path(model_dir), "vLLM's checkpoint")
    from actuator.adapters.llmcompressor import python as environment

    python = environment()
    if not python.is_file():
        raise ActuatorRefusal(
            f"--vllm runs llm-compressor in its own environment beside Actuator, which is not "
            f"installed (looked for {python}). Install vLLM Quantization from the app, or make "
            f"an Actuator environment that has it with Actuator's installer "
            f"({installer_command('--with-llmcompressor')}) and export with the actuator in "
            f"actuator/actuator-env/bin. --torchao writes a quantized checkpoint vLLM also "
            f"serves. Nothing was exported.",
            code="export_tools_missing",
            facts={"tool": "llm-compressor", "path": str(python)},
            remedies=(
                {"addon": "vllm-export"},
                {"command": installer_command("--with-llmcompressor")},
            ),
        )
    _refuse_images(
        Path(model_dir),
        "llm-compressor's checkpoint is written here with its one-shot recipe for a language "
        "model, which is not made for the part that reads images",
    )
    return python


def _unwrap_local_model_dir(model_dir: str | Path, *, export_anyway: bool = False) -> Path:
    """Resolve a local Actuator run or conversion directory to its kept model directory,
    enforcing export-gate holds unless ``export_anyway`` is True; non-directory paths (such as
    Hub IDs) are returned unchanged without triggering Hub downloads."""
    local = Path(model_dir).expanduser()
    if not local.is_dir():
        return Path(model_dir)
    is_convert_dir = (local / "convert_manifest.json").is_file() or (local / "gates.json").is_file()
    if ((local / "receipt.json").is_file() or is_convert_dir) and not _holds_model(local):
        found = kept_model(local)
        if found is None:
            if is_convert_dir:
                raise ActuatorRefusal(
                    f"The conversion in {local} kept no model to export (expected "
                    f"{local / 'model' / 'config.json'}). Nothing was exported."
                )
            raise ActuatorRefusal(
                f"The run in {local} kept no model to export (`actuator explain {local}` "
                f"says how it ended). Nothing was exported."
            )
        model_path, held = found
        if held or (is_convert_dir and _conversion_blocked(local)):
            refuse_held(local, model_path, export_anyway=export_anyway)
        return model_path
    blocked = held_back_by(local)
    if blocked is not None:
        refuse_held(blocked, local, export_anyway=export_anyway)
    return local


def mlx_ready(model_dir: str | Path, *, export_anyway: bool = False) -> None:
    """The checks of an MLX export (:func:`mlx`) that need none of the model's weights, as
    :func:`torchao_ready`."""
    resolved = _unwrap_local_model_dir(model_dir, export_anyway=export_anyway)
    _refuse_reward_model(resolved, "MLX")
    if importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            f"--mlx needs mlx-lm, which Actuator installs on Apple Silicon Macs: "
            f"{install_command('mlx')}. Elsewhere, --gguf writes a model for Ollama and LM "
            f"Studio. Nothing was exported."
        )
    # mlx-lm's own model of an image-text family drops those parts when it converts (0.32.2
    # models/gemma4.py:60-69, models/qwen3_5.py:432-433).
    _refuse_images(
        resolved,
        "an MLX model of it would answer without seeing them: mlx-lm converts the language model "
        "and leaves the part that reads images behind",
    )
    _refuse_mlx_unloadable(resolved)


def torchao(
    model_dir: str | Path, out: str | Path, scheme: str, *, as_trained: bool = False
) -> ExportArtifact:
    """``model_dir`` quantized in ``training.qat_scheme``'s ``scheme`` (:data:`TORCHAO_SCHEMES`)
    as a Hugging Face checkpoint at the new directory ``out``, which transformers reloads with
    ``from_pretrained(out)`` and vLLM serves. Keeps transformers' default
    ``modules_to_not_convert`` (leaving the output head in 16 bits) for both QAT-trained
    (``as_trained=True``) and post-training exports so prepare, loss, and export match."""
    torchao_ready(model_dir, scheme, as_trained=as_trained)
    from importlib.metadata import version

    def write(source: Path, path: Path) -> None:
        import torch
        from torchao.prototype.mx_formats import (
            MXDynamicActivationMXWeightConfig,
            NVFP4DynamicActivationNVFP4WeightConfig,
        )
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Int4WeightOnlyConfig,
            IntxWeightOnlyConfig,
            PerAxis,
            PerGroup,
            PerRow,
        )
        from transformers import AutoConfig, TorchAoConfig

        from actuator.adapters.loading import loaders

        # Build the torchao quantization config for each named scheme. int4 uses torch's built-in
        # tile_packed_to_4d (tinygemm) layout so no external mslk package is required, matching
        # QAT's 0..15 int4 fake-quantization scale and zero point.
        config = {
            "int4": lambda: Int4WeightOnlyConfig(
                group_size=128, int4_packing_format="tile_packed_to_4d"
            ),
            "int8": lambda: IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
            "fp8-fp8": lambda: Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
            "nvfp4": lambda: NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False),
            "mxfp8": lambda: MXDynamicActivationMXWeightConfig(
                activation_dtype=torch.float8_e4m3fn, weight_dtype=torch.float8_e4m3fn
            ),
            "cactus": lambda: IntxWeightOnlyConfig(
                weight_dtype=torch.int8, granularity=PerGroup(32)
            ),
        }[scheme]()
        # Keep modules_to_not_convert=None for both QAT-trained (as_trained=True) and PTQ exports
        # so transformers always preserves the output head (lm_head / get_output_embeddings()) in
        # 16 bits, matching _qat_prepare, prepare_ste_qat, and fused/chunked losses.
        quantization = TorchAoConfig(config, modules_to_not_convert=None)
        # The classes loaders gives a load that belongs to no run and is given no images: a
        # model that reads images was refused above (_refuse_images).
        model_class, tokenizer_class = loaders(None, AutoConfig.from_pretrained(source))
        print(f"  quantizing {source} with torchao ({scheme})", flush=True)
        # Load in bfloat16 for torchao quantization.
        model = model_class.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=quantization,
        )
        model.save_pretrained(path)
        tokenizer_class.from_pretrained(source).save_pretrained(path)

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"torchao-{scheme}",
        exporter_name=f"transformers TorchAoConfig, torchao {version('torchao')}",
        quantized=True,
    )


def _resolve_backend_calibration(
    model_dir: str | Path,
    *,
    calibration: Sequence[str] | None,
    calibration_data: str | Path | None,
    calibration_mode: str,
    calibration_mix: float,
    backend_name: str,
    limit: int | None = None,
    chat: bool | None = None,
) -> Sequence[str] | None:
    if calibration_mode == "assistant-masked":
        raise ActuatorRefusal(
            f"--calibration-mode assistant-masked writes a GGUF importance matrix and is only "
            f"supported for --gguf, not {backend_name}. Use --calibration-mode assistant-dense "
            f"or full instead. Nothing was exported."
        )
    if calibration is not None:
        return calibration[:limit] if limit is not None else calibration
    if calibration_data is None:
        return None
    from actuator.actuators import _calibration

    kwargs: dict[str, Any] = {
        "model_dir": model_dir,
        "mode": calibration_mode,
        "mix": calibration_mix,
        "chat": chat,
    }
    if limit is not None:
        kwargs["limit"] = limit
    bundle = _calibration.prepare_calibration_texts(calibration_data, **kwargs)
    return bundle.texts


def vllm(
    model_dir: str | Path,
    out: str | Path,
    scheme: str,
    *,
    calibration: Sequence[str] | None = None,
    pre_transform: str = "none",
    algorithm: str = "rtn",
    kv_quant: str = "none",
    block_size: int | None = None,
    ignore_extra: Sequence[str] | None = None,
    calibration_mode: str = "full",
    calibration_data: str | Path | None = None,
    calibration_mix: float = 0.3,
) -> ExportArtifact:
    """``model_dir`` quantized by llm-compressor's ``scheme`` (W4A16, W8A8, FP8_DYNAMIC,
    FP8_BLOCK, NVFP4, MXFP4, ...) as the checkpoint vLLM serves, at the new directory ``out``,
    through the llm-compressor environment the installer makes. Supports upstream-verified
    ``pre_transform`` + ``algorithm`` modifier chains and optional FP8 KV-cache quantization."""
    from actuator.adapters.llmcompressor import runner

    norm_kv_quant = kv_quant.strip().lower() if isinstance(kv_quant, str) else "none"
    if norm_kv_quant in ("", "f16", "bf16"):
        norm_kv_quant = "none"

    err = runner.validate_quantize_options(
        scheme,
        pre_transform=pre_transform,
        algorithm=algorithm,
        kv_quant=norm_kv_quant,
        block_size=block_size,
    )
    if err is not None:
        raise ActuatorRefusal(err)

    python = vllm_ready(model_dir)
    effective_calibration = _resolve_backend_calibration(
        model_dir,
        calibration=calibration,
        calibration_data=calibration_data,
        calibration_mode=calibration_mode,
        calibration_mix=calibration_mix,
        backend_name="--vllm",
    )

    def write(source: Path, path: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="actuator-calibration-") as work:
            rows = None
            if effective_calibration is not None:
                rows = Path(work) / "calibration.jsonl"
                lines = (json.dumps({"text": text}) + "\n" for text in effective_calibration)
                rows.write_text("".join(lines), encoding="utf-8")
            print(f"  quantizing {source} with llm-compressor ({scheme})", flush=True)
            cmd = runner.command(
                python,
                source,
                scheme,
                path,
                rows,
                action="quantize",
                pre_transform=pre_transform,
                algorithm=algorithm,
                kv_quant=norm_kv_quant,
                block_size=block_size,
                ignore_extra=ignore_extra,
            )
            done = subprocess.run(cmd, check=False)
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal(f"llm-compressor refused {scheme}: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llm-compressor exited {done.returncode} (its output is above). Nothing was "
                f"exported."
            )

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"compressed-tensors-{scheme.lower()}",
        exporter_name=f"llm-compressor ({python})",
        quantized=True,
    )


def rotate(
    model_dir: str | Path,
    out: str | Path,
    *,
    rotations: Sequence[str] | str = ("r1", "r2"),
    block_size: int | None = None,
) -> ExportArtifact:
    """Apply offline orthogonal SpinQuant weight rotations (``r1``, ``r2``) via
    ``llm-compressor``'s ``SpinQuantConverter``, emitting a standard 16-bit HF checkpoint at
    ``out``."""
    from actuator.adapters.llmcompressor import runner

    if block_size is not None and block_size <= 0:
        raise ActuatorRefusal(
            f"--block-size must be a positive integer, got {block_size}. Nothing was written."
        )
    rot_str = rotations if isinstance(rotations, str) else ",".join(rotations)
    rot_items = [part.strip().lower() for part in rot_str.split(",") if part.strip()]
    if not rot_items or not set(rot_items) <= {"r1", "r2"}:
        raise ActuatorRefusal(
            f"--rotations must be a comma-separated subset of r1,r2; got {rotations!r}. "
            f"Nothing was written."
        )
    python = vllm_ready(model_dir)

    def write(source: Path, path: Path) -> None:
        print(f"  rotating {source} with llm-compressor SpinQuant ({','.join(rot_items)})", flush=True)
        cmd = runner.command(
            python,
            source,
            out=path,
            action="rotate",
            rotations=rot_items,
            block_size=block_size,
        )
        done = subprocess.run(cmd, check=False)
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal("llm-compressor refused SpinQuant rotation: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llm-compressor rotate exited {done.returncode} (its output is above). Nothing "
                f"was written."
            )

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name="rotated-16bit",
        exporter_name=f"llm-compressor spinquant ({python})",
        quantized=False,
    )


def prune(
    model_dir: str | Path,
    out: str | Path,
    *,
    method: str = "reap",
    keep_ratio: float = 0.75,
    calibration: Sequence[str] | None = None,
    calibration_data: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    calibration_samples: int | None = None,
    ignore_extra: Sequence[str] | None = None,
) -> ExportArtifact:
    """Apply structural MoE expert pruning (``reap`` via ``llm-compressor``'s
    ``REAPPruningModifier``), emitting a smaller 16-bit HF MoE checkpoint at ``out``."""
    from actuator.adapters.llmcompressor import runner

    if method != "reap":
        raise ActuatorRefusal(
            f"Unknown pruning method {method!r}; supported method is 'reap'. Nothing was written."
        )
    if not (0.0 < float(keep_ratio) < 1.0):
        raise ActuatorRefusal(
            f"--keep-ratio must be strictly between 0 and 1 (e.g. 0.75), got {keep_ratio}. "
            f"Nothing was written."
        )
    python = vllm_ready(model_dir)
    effective_calibration = _resolve_backend_calibration(
        model_dir,
        calibration=calibration,
        calibration_data=calibration_data,
        calibration_mode=calibration_mode,
        calibration_mix=calibration_mix,
        backend_name="compress prune",
        limit=calibration_samples,
    )
    if not effective_calibration:
        raise ActuatorRefusal(
            "REAP MoE expert pruning requires calibration rows (--calibration-data FILE). "
            "Nothing was written."
        )

    def write(source: Path, path: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="actuator-prune-cal-") as work:
            rows = Path(work) / "calibration.jsonl"
            lines = (json.dumps({"text": text}) + "\n" for text in effective_calibration)
            rows.write_text("".join(lines), encoding="utf-8")
            print(
                f"  pruning {source} with llm-compressor REAP (keep_ratio={keep_ratio})",
                flush=True,
            )
            cmd = runner.command(
                python,
                source,
                out=path,
                calibration=rows,
                action="prune",
                keep_ratio=keep_ratio,
                ignore_extra=ignore_extra,
            )
            done = subprocess.run(cmd, check=False)
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal("llm-compressor refused REAP pruning: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llm-compressor prune exited {done.returncode} (its output is above). Nothing "
                f"was written."
            )

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"pruned-{method}",
        exporter_name=f"llm-compressor reap ({python})",
        quantized=False,
    )


def mlx(
    model_dir: str | Path,
    out: str | Path,
    q_bits: int | None = None,
    *,
    method: str = "convert",
    q_mode: str = "affine",
    q_group_size: int | None = None,
    quant_predicate: str | None = None,
    target_bpw: float | None = None,
    dwq_cache_targets: bool = True,
    calibration: Sequence[str] | None = None,
    calibration_data: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    export_anyway: bool = False,
) -> ExportArtifact:
    """``model_dir`` in MLX's format at the new directory ``out``, wrapping all five
    ``mlx-lm 0.32.2`` tools (``convert``, ``dynamic-quant``, ``gptq``, ``dwq``, ``awq``).
    Calling ``mlx(model_dir, out, q_bits=4)`` preserves the classic ``mlx_lm convert`` behavior."""
    from actuator.actuators import _mlx_compress

    resolved_model = _unwrap_local_model_dir(model_dir, export_anyway=export_anyway)
    mlx_ready(resolved_model, export_anyway=export_anyway)
    effective_calibration = _resolve_backend_calibration(
        resolved_model,
        calibration=calibration,
        calibration_data=calibration_data,
        calibration_mode=calibration_mode,
        calibration_mix=calibration_mix,
        backend_name="--mlx",
    )
    offline = _env_offline()
    resolved = _mlx_compress.validate_mlx_options(
        resolved_model,
        method=method,
        q_bits=q_bits,
        q_mode=q_mode,
        q_group_size=q_group_size,
        quant_predicate=quant_predicate,
        target_bpw=target_bpw,
        calibration_texts=effective_calibration,
        offline=offline,
    )

    mlx_meta: dict[str, Any] = {}

    def write(source: Path, path: Path) -> None:
        _mlx_compress.run_mlx_compress(
            source,
            path,
            method=method,
            q_bits=q_bits,
            q_mode=q_mode,
            q_group_size=q_group_size,
            quant_predicate=quant_predicate,
            target_bpw=target_bpw,
            dwq_cache_targets=dwq_cache_targets,
            calibration_texts=effective_calibration,
            offline=offline,
            result_metadata=mlx_meta,
        )

    is_quantized = (
        resolved.q_bits is not None
        or resolved.method != "convert"
        or resolved.q_mode != "affine"
        or resolved.quant_predicate is not None
    )
    artifact = export_mlx(resolved_model, out, converter=write, quantized=is_quantized)
    if mlx_meta:
        artifact = replace(artifact, metadata={**artifact.metadata, **mlx_meta})
    return artifact


def _copy(source: Path, path: Path) -> None:
    shutil.copytree(source, path)


def adapter(
    run_dir: str | Path | None, out: str | Path, source: str | Path | None = None
) -> ExportArtifact:
    """A copy of the LoRA adapter the run kept at the new directory ``out``: ``source`` where the
    run kept the adapter alone as its model (:func:`run_adapter`), or for an adapter of no run
    (``run_dir`` ``None``), else ``<run>/adapter`` (PEFT's ``save_pretrained``, written before the
    merge): what PEFT's ``PeftModel.from_pretrained`` and vLLM's LoRA serving load beside the
    original model; where :func:`adapter_takes_template`, what PEFT loads once the run's chat
    template is copied onto the original model."""
    if source is None and run_dir is None:
        raise ValueError("adapter() needs the run's folder or the adapter's")
    source = Path(source) if source is not None else Path(str(run_dir)) / "adapter"
    if not (source / "adapter_config.json").is_file():
        raise ActuatorRefusal(
            f"The run in {run_dir} kept no LoRA adapter (looked in {source}): a full fine-tune has "
            f"none, and the Mac engine fuses its adapter away. Export the trained model instead: "
            f"--gguf, --torchao, --vllm or --mlx. Nothing was exported."
        )
    return export_backend_native(source, out, exporter=_copy)


def adapter_takes_template(run_dir: str | Path, model_dir: str | Path) -> bool:
    """Whether the run's adapter goes onto the original model only once the run's chat template is
    copied there, as training copied it: the run's receipt records a ``training.chat_template``
    (``adapters/trl/readback.py``), and the adapter holds an embedding layer, with the rows that
    copy left the matrix with, so PEFT's ``PeftModel.from_pretrained`` onto an original of another
    size fails. TRL's ``clone_chat_template`` of the adapter's own folder, which holds the run's
    tokenizer, copies it: the template, its end token and the rows.

    An embedding layer is told by its tensors' sizes, since its name is each model's own: one as
    long, either way, as the matrix of the trained model in ``model_dir`` (``vocab_size``, where
    transformers' resize writes it), or PEFT's token rows (``trainable_tokens_delta``). Where the
    matrix's length cannot be read (``model_dir`` is the adapter kept alone, which holds no
    matrix's length), or no adapter's weights are found, yes: with the template copied, every
    adapter of such a run loads."""
    from actuator.audit.receipt import read_receipt

    if not (read_receipt(run_dir).get("training") or {}).get("chat_template"):
        return False
    rows: int | None = None
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        rows = {**config, **(config.get("text_config") or {})}.get("vocab_size")
    weights_candidates = (
        Path(model_dir) / "adapter_model.safetensors",
        Path(run_dir) / "export-adapter" / "adapter_model.safetensors",
        Path(run_dir) / "adapter" / "adapter_model.safetensors",
    )
    weights = next((p for p in weights_candidates if p.is_file()), None)
    if weights is None:
        return True
    # The safetensors header, as adapters/mlx reads one: an 8-byte little-endian length, then JSON.
    with weights.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return rows is None or any(
        "trainable_tokens_delta" in name or rows in tensor["shape"]
        for name, tensor in header.items()
    )
