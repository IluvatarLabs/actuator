"""Every way ``actuator export`` writes a model smaller or elsewhere.

Actuator quantizes nothing itself. Each format is its owner's tool, run the way that tool's users
run it, and published through :mod:`actuator.actuators.export`'s seam (staged, checked, then
renamed into place, never over an existing file):

* **GGUF** (:func:`gguf`): llama.cpp's converter writes one 16-bit file, then ``llama-quantize``
  writes each asked type from it, Axolotl's two phases (``utils/gguf.py:149-197``, 0.21.0). With
  ``calibration`` texts, ``llama-imatrix`` first builds an importance matrix from them and every
  type is quantized with it (``tools/imatrix/README.md``, llama.cpp b11669). Before converting,
  the checks Axolotl's ``preflight`` makes (``utils/gguf.py:89-139``): the tokenizer against the
  model's vocabulary, a missing chat template (a warning), and the disk. A run's quantized types
  are judged against that 16-bit file before it is deleted, and a run's system prompt goes into
  each Ollama ``Modelfile``.
* **torchao** (:func:`torchao`): transformers' ``TorchAoConfig`` quantizes at load and
  ``save_pretrained`` writes the safetensors checkpoint transformers and vLLM reload
  (transformers 5.15.1 ``docs/source/en/quantization/torchao.md``, "Serialization"); Unsloth's
  ``save_pretrained_torchao`` is the same route. The schemes are
  ``training.qat_scheme``'s, each built as Unsloth builds it (:data:`TORCHAO_SCHEMES`).
* **vLLM's formats** (:func:`vllm`): llm-compressor in its own environment
  (:mod:`actuator.adapters.llmcompressor.runner`).
* **MLX** (:func:`mlx`): ``mlx_lm convert`` as a child process (mlx-lm 0.32.2 ``convert.py``).
* **the LoRA adapter** (:func:`adapter`): a copy of the one a run keeps (``<run>/adapter``).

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

import contextlib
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
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from actuator.actuators.export import (
    ExportArtifact,
    ExportRefused,
    export_backend_native,
    export_checkpoint,
    export_gguf,
    export_mlx,
    inspect_artifact,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "CALIBRATION_ROWS",
    "EXPORT_LOG",
    "GGUF_DEFAULT",
    "GGUF_NOTES",
    "GGUF_TYPES",
    "TORCHAO_SCHEMES",
    "TORCHAO_UNSUPPORTED",
    "adapter",
    "adapter_takes_template",
    "calibration_texts",
    "gguf",
    "is_adapter_dir",
    "is_blocked_export",
    "is_model_dir",
    "materialized_model",
    "merged",
    "mlx",
    "ollama_names",
    "qat_scheme",
    "refuse_dropped_output",
    "run_export",
    "run_of",
    "system_prompt",
    "torchao",
    "training_rows",
    "vllm",
]

GGUF_TYPES: tuple[str, ...] = (
    "q1_0", "q2_0", "q4_0", "q4_1", "mxfp4_moe", "q5_0", "q5_1", "iq2_xxs", "iq2_xs", "iq2_s",
    "iq2_m", "iq1_s", "iq1_m", "tq1_0", "tq2_0", "q2_k", "q2_k_s", "iq3_xxs", "iq3_s", "iq3_m",
    "q3_k", "iq3_xs", "q3_k_s", "q3_k_m", "q3_k_l", "iq4_nl", "iq4_xs", "q4_k", "q4_k_s",
    "q4_k_m", "q5_k", "q5_k_s", "q5_k_m", "q6_k", "q8_0", "f16", "bf16", "f32",
)
"""Every type the pinned ``llama-quantize`` writes, by the name it takes, in the order of its own
type table (``tools/quantize/quantize.cpp:34-74`` at b11669, the release ``scripts/install.sh``
places; ``COPY``, which quantizes nothing, is left out). ``llama-quantize`` reads a name in any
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
b11669, commit 620d222, the pin in ``scripts/install.sh``. For every other it leaves the output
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
"""``--torchao``'s schemes this install writes, by ``training.qat_scheme``'s names: Unsloth's,
one vocabulary for training and export (the full list is ``adapters/trl/appliance.py``'s
``QAT_SCHEMES``, which the parser cannot import: its package imports TRL). Each is the torchao
config Unsloth 2026.10.8 builds for the name, the one its ``save_pretrained_torchao``
quantizes the saved model with. Each writes tensors transformers
5.15.1 saves and loads (torchao 0.18.0 ``prototype/safetensors/safetensors_utils.py:30-60``)."""

TORCHAO_UNSUPPORTED: dict[str, str] = {
    "fp8-int4": (
        "it needs Meta's mslk kernels, which no Actuator install carries, and this install's "
        "torchao (0.18) cannot save its 4-bit weights into a checkpoint"
    ),
    "int8-int4": (
        "it is Unsloth's scheme for phones (ExecuTorch), which also quantizes the embeddings and "
        "separates the output layer from them; Unsloth does that to the model it trained, and "
        "this export quantizes the saved model as transformers loads it"
    ),
    "phone-deployment": (
        "it is int8-int4, Unsloth's scheme for phones (ExecuTorch), which also quantizes the "
        "embeddings and separates the output layer from them; Unsloth does that to the model it "
        "trained, and this export quantizes the saved model as transformers loads it"
    ),
}
"""The rest of ``training.qat_scheme``'s names, each with why ``--torchao`` refuses it here.
fp8-int4 stores its weights as torchao's ``Int4PreshuffledTensor``, which needs mslk (torchao
0.18.0 ``quantize_/workflows/int4/int4_preshuffled_tensor.py:25-30,138``) and which torchao's
safetensors writer, the only writer transformers 5.15.1 has, refuses
(``prototype/safetensors/safetensors_support.py:170,195``). Unsloth's int8-int4
(``phone-deployment``, its alias) puts a second config on the embeddings and unties the
output layer first, on the trained model and its merged checkpoint."""

CALIBRATION_ROWS = 512
"""At most this many training rows calibrate an importance matrix or an llm-compressor scheme:
llm-compressor's own default sample count (``oneshot(num_calibration_samples=512)``,
``entrypoints/oneshot.py``, 0.14.0.1), which Unsloth's runner keeps."""

INSTALLER = (
    "Actuator normally downloads llama.cpp's pinned GGUF converter, llama-quantize and "
    "llama-imatrix automatically on first --gguf export when online; offline or on unsupported "
    "platforms, install via sh scripts/install.sh or pass your own converter with --converter"
)
_INSTALL = ({"command": "actuator export <model> --gguf --converter /path/to/convert_hf_to_gguf.py"},)
"""The fallback command :data:`INSTALLER` names as a refusal's remedy."""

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


def _tools() -> Path:
    """Where llama.cpp's export tools live: ``<sys.prefix>/llama.cpp`` (``scripts/install.sh``),
    or ``~/.cache/actuator/llama.cpp`` when auto-installed under a read-only Python prefix."""
    from actuator.actuators._gguf_tools import locate_tools

    return locate_tools()


def is_adapter_dir(path: str | Path) -> bool:
    """Whether ``path`` is a LoRA adapter directory (holds ``adapter_config.json``, no ``config.json``)."""
    folder = Path(path)
    return (folder / "adapter_config.json").is_file() and not (folder / "config.json").is_file()


def is_model_dir(path: str | Path) -> bool:
    """Whether ``path`` holds either a full model (``config.json``) or a LoRA adapter."""
    folder = Path(path)
    return (folder / "config.json").is_file() or (folder / "adapter_config.json").is_file()


def _refuse_reward_model(model_dir: Path, form: str) -> None:
    """Refuse a chat-model format for a sequence classifier, read from the artifact's own
    ``config.json`` ``architectures`` or ``adapter_config.json`` ``task_type``."""
    if is_adapter_dir(model_dir):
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

    config, _ = model_config(str(model_dir))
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


def is_blocked_export(run_dir: str | Path, model_dir: str | Path) -> bool:
    """Whether ``model_dir`` is a gate-blocked kept artifact of ``run_dir``."""
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.flows import ADAPTER_DIR, SCORED_EXPORT

    name = Path(model_dir).name
    if name == SCORED_EXPORT:
        return True
    if name == ADAPTER_DIR:
        exported = read_receipt(run_dir).get("export") or {}
        return bool(exported.get("blocked")) and not bool(exported.get("performed"))
    return False


def run_export(path: str | Path, *, export_anyway: bool = False) -> tuple[Path, Path] | None:
    """The ``(run, model)`` association for a run or its model: its ``export-native`` or
    ``export-adapter``, or, with ``export_anyway``, the weights/adapter a run whose gate blocked
    the export kept (``export-native.scoring`` or ``adapter``), verified against the receipt's
    recorded digest. Without ``export_anyway`` a blocked run's artifact is refused, naming
    ``--export-anyway``."""
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.flows import ADAPTER_DIR, EXPORT_ADAPTER_DIR, SCORED_EXPORT

    # Keep the spelling long enough to recognize ``RUN/export-native`` (or ``export-adapter``)
    # even when that directory is replaced by a symlink; ``inspect_artifact`` hashes target bytes.
    candidate = Path(path).expanduser().absolute()
    if (candidate / "receipt.json").is_file():
        run = candidate
        exported = read_receipt(run).get("export") or {}
        gate_blocked = bool(exported.get("blocked")) and not bool(exported.get("performed"))
        model: Path | None = None
        if not gate_blocked:
            recorded_path = exported.get("path")
            if recorded_path:
                rec_name = Path(str(recorded_path)).name
                if rec_name in ("export-native", EXPORT_ADAPTER_DIR) and (run / rec_name).is_dir():
                    model = run / rec_name
            if model is None:
                for name in ("export-native", EXPORT_ADAPTER_DIR, SCORED_EXPORT, ADAPTER_DIR):
                    if (run / name).is_dir():
                        model = run / name
                        break
        else:
            kept_path = (exported.get("kept") or {}).get("path")
            if kept_path:
                kept_name = Path(str(kept_path)).name
                if kept_name in (SCORED_EXPORT, ADAPTER_DIR) and (run / kept_name).is_dir():
                    model = run / kept_name
            if model is None:
                for name in (SCORED_EXPORT, ADAPTER_DIR):
                    if (run / name).is_dir():
                        model = run / name
                        break
        if model is None:
            raise ActuatorRefusal(
                f"{run} holds no export-native or export-adapter: the run's gate blocked its "
                f"export, or no model artifact is kept there (`actuator explain {run}` says why)."
            )
    elif candidate.name in ("export-native", EXPORT_ADAPTER_DIR, SCORED_EXPORT, ADAPTER_DIR) and (
        candidate.parent / "receipt.json"
    ).is_file():
        run, model = candidate.parent, candidate
        exported = read_receipt(run).get("export") or {}
    else:
        return None

    blocked = is_blocked_export(run, model)
    if blocked and not export_anyway:
        raise ActuatorRefusal(
            f"The gate of the run in {run} blocked its export, so its model, kept in {model}, is "
            f"not exported unless you ask: `actuator explain {run}` says why it was blocked, and "
            f"`actuator export {model} --export-anyway` (or `actuator push {model} --export-anyway`) "
            f"exports it anyway, marked as blocked. Nothing was done."
        )
    try:
        current = inspect_artifact(model).digest
    except ExportRefused as exc:
        raise ActuatorRefusal(
            f"{model} is recognized as {run}'s {model.name}, but its current bytes cannot be "
            f"identified ({exc}). Refusing to use them with that run's metadata."
        ) from exc

    if blocked:
        kept = exported.get("kept") or {}
        kept_path = kept.get("path")
        kept_name = Path(str(kept_path)).name if kept_path else None
        if model.name == SCORED_EXPORT or kept_name == model.name:
            recorded = kept.get("digest")
            if not isinstance(recorded, str) or recorded != current:
                expected = recorded if isinstance(recorded, str) else "no recorded export digest"
                raise ActuatorRefusal(
                    f"{model} is recognized as {run}'s {model.name}, but its current identity "
                    f"{current} does not match the receipt ({expected}). Refusing to use these "
                    f"bytes with that run's gate, training, calibration, or model-card metadata."
                )
    elif model.name == ADAPTER_DIR and exported.get("performed"):
        # Unmerged adapter kept beside a passed export-native: verify it's a real adapter dir
        # rather than comparing its bytes against export-native's digest.
        if not (model / "adapter_config.json").is_file():
            raise ActuatorRefusal(
                f"{model} is recognized as {run}'s {model.name}, but holds no adapter_config.json."
            )
    else:
        recorded = exported.get("digest")
        if not isinstance(recorded, str) or recorded != current:
            expected = recorded if isinstance(recorded, str) else "no recorded export digest"
            raise ActuatorRefusal(
                f"{model} is recognized as {run}'s {model.name}, but its current identity {current} "
                f"does not match the receipt ({expected}). Refusing to use these bytes with that "
                f"run's gate, training, calibration, or model-card metadata."
            )
    return run, model


def run_of(model_dir: str | Path, *, export_anyway: bool = False) -> Path | None:
    """The verified run associated with ``model_dir``, or ``None`` for an arbitrary model.

    Both a run directory and its ``export-native`` resolve through :func:`run_export`; export's
    public ARTIFACT argument accepts only the latter, while Hub push accepts both forms.
    ``export_anyway``: as :func:`run_export` takes it.
    """
    associated = run_export(model_dir, export_anyway=export_anyway)
    return associated[0] if associated is not None else None


def training_rows(run_dir: str | Path) -> Path | None:
    """The file the run trained on (``run.dataset`` in its receipt: ``actuator train``'s split,
    ``<run>/data/train.jsonl``), or ``None`` when that is not a file on this computer (a Hub
    dataset a recipe named)."""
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
    from actuator.audit.receipt import read_receipt

    scheme = (read_receipt(run_dir).get("training") or {}).get("qat_scheme")
    return str(scheme) if scheme else None


def calibration_texts(
    model_dir: str | Path, rows_file: str | Path, limit: int = CALIBRATION_ROWS
) -> list[str]:
    """Up to ``limit`` of the training rows in ``rows_file`` (:func:`training_rows`), each as the
    run trained it, the form the data step wrote it in, as TRL reads it (TRL 1.14.2
    ``sft_trainer.py:1552-1615``): a conversation rendered by the trained model's chat template
    when it has one, as Ollama and LM Studio frame a chat, and its turns one per line without
    one; a ``text`` row as its text, and a text prompt followed by its answer (the answer the run
    trained toward), each ended by the end-of-sequence token TRL appends to a text row and a text
    answer (``sft_trainer.py:1520-1531``, ``dpo_trainer.py:1042-1055``, ``kto_trainer.py:1061-1066``).
    The tokenizer is the one :func:`~actuator.adapters.loading.loaders` gives a
    load that belongs to no run and is given no images: the rows are rendered as text."""
    from actuator.adapters.inference.transformers import adapter_base, model_config
    from actuator.adapters.loading import loaders
    from actuator.data.rows import validate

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
                f"name. Nothing was exported."
            )
    return names


def _converter(converter: str | None, *, tools: Path | None = None) -> tuple[list[str], str, str]:
    """The command that runs a GGUF converter, its name for the record, and what a ``--converter``
    needs, said with its refusals."""
    if converter is None:
        # Under this interpreter, as unsloth_zoo 2026.10.8 and Axolotl
        # v0.21.0 (src/axolotl/utils/gguf.py:179-180) run it: a transformers 4.57 reader cannot
        # read the list-valued extra_special_tokens transformers 5 writes. The script puts its
        # own gguf-py first on sys.path (convert_hf_to_gguf.py:14-15); [trl] installs the rest.
        root = tools if tools is not None else _tools()
        script = root / "convert" / "convert_hf_to_gguf.py"
        if not script.is_file():
            raise ActuatorRefusal(
                f"nothing was exported: llama.cpp's GGUF converter is not installed beside this "
                f"Actuator (looked in {root}). {INSTALLER}; or give your own with --converter.",
                code="export_tools_missing",
                facts={"tool": "convert_hf_to_gguf.py", "path": str(root)},
                remedies=_INSTALL,
            )
        return [sys.executable, str(script)], f"{sys.executable} {script}", ""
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
    or one past the highest added token's id when that is more (the vocabulary check of Axolotl's
    GGUF preflight). ``None`` when the file cannot be read, which skips the check."""
    try:
        spec = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        size = len(spec["model"]["vocab"])
        for added in spec.get("added_tokens", []):
            size = max(size, added["id"] + 1)
        return size
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _has_chat_template(model_dir: Path) -> bool:
    """Whether a chat template was saved with the model, in either place transformers keeps one:
    ``chat_template.jinja`` (transformers 5) or ``tokenizer_config.json``'s ``chat_template`` (an
    older save). The template check of Axolotl's GGUF preflight; an unreadable config is none."""
    if (model_dir / "chat_template.jinja").is_file():
        return True
    try:
        saved = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        return bool(saved["chat_template"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _gguf_share(kind: str) -> float:
    """One output's size as a share of the 16-bit file's, rounded up, as Unsloth's GGUF save
    estimates it at its upper bound: its own width for an
    unquantized type, the nominal bits plus 1.5 for block scales for a quantized one, a whole copy
    for a type whose name says neither."""
    if kind in GGUF_UNQUANTIZED:
        return 2.0 if kind == "f32" else 1.0
    nominal = _NOMINAL_BITS.match(kind)
    return (int(nominal.group(1)) + 1.5) / 16 if nominal else 1.0


def _preflight(model_dir: Path, out: Path, types: Sequence[str], direct: bool) -> None:
    """Axolotl's GGUF preflight (``utils/gguf.py:89-139``), before minutes of conversion."""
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
    # The 16-bit file (in the staging directory until every type is written) and each output,
    # as Unsloth estimates the disk a GGUF save needs; the weights' size stands in for the
    # 16-bit file's.
    weights = sum(
        path.stat().st_size
        for path in model_dir.iterdir()
        if path.suffix in (".safetensors", ".bin") and path.is_file()
    )
    need = weights if direct else weights + sum(weights * _gguf_share(kind) for kind in types)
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
that holds the converter's, ``llama-imatrix``'s and ``llama-quantize``'s own output, each after
its command line, when :func:`gguf` is given a log (``actuator export --gguf`` without ``-v``).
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


def _merge_kwargs(adapter_dir: Path, run: Path | None) -> dict[str, object]:
    """Gather base-model/receipt metadata needed to merge ``adapter_dir`` onto its 16-bit base."""
    if run is None or not (run / "receipt.json").is_file():
        return {}
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.schema import hub_source

    receipt = read_receipt(run)
    training = receipt.get("training") or {}
    sources = (receipt.get("provenance") or {}).get("original_sources") or {}
    bound = {role: (sources.get(role) or {}).get("effective") for role in sources}
    kw: dict[str, object] = {
        "model_args": dict(training.get("model_args") or {}),
        "dtype": training.get("dtype"),
        "kind": (receipt.get("run") or {}).get("transform"),
        "chat_template": bound.get("chat_template"),
        "tokenizer": bound.get("tokenizer"),
    }
    orig_model = bound.get("model") or (receipt.get("run") or {}).get("model")
    if orig_model:
        orig_name, orig_rev = hub_source(str(orig_model))
        try:
            adp_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
            base_name, base_rev = hub_source(str(adp_cfg.get("base_model_name_or_path", "")))
        except (OSError, ValueError):
            base_name, base_rev = "", None
        if base_rev is None and orig_rev is not None and base_name == orig_name:
            kw["revision"] = orig_rev
    return kw


@contextlib.contextmanager
def materialized_model(
    model_dir: str | Path,
    *,
    run: Path | None = None,
    work_parent: Path | None = None,
) -> Iterator[Path]:
    """Yield a full-weights Hugging Face checkpoint directory for ``model_dir``.

    When ``model_dir`` already holds ``config.json``, yields it directly with zero copy. When
    ``model_dir`` is a LoRA adapter directory (``adapter_config.json``, no ``config.json``),
    auto-merges it onto its 16-bit base model in a temporary directory (beside ``work_parent``
    when given) and removes the staging directory on exit.
    """
    model = Path(model_dir)
    if not is_adapter_dir(model):
        yield model
        return
    from actuator.adapters.trl.methods import merge_adapter_to_dir

    parent = work_parent if work_parent is not None and work_parent.exists() else None
    with tempfile.TemporaryDirectory(prefix=".actuator-merge-", dir=parent) as scratch:
        staged = Path(scratch) / "merged"
        print(f"  merging LoRA adapter {model} onto its 16-bit base model ...", flush=True)
        merge_adapter_to_dir(model, staged, **_merge_kwargs(model, run))
        yield staged


def merged(
    model_dir: str | Path, out: str | Path, *, run: Path | None = None
) -> ExportArtifact:
    """Write a standalone 16-bit merged Hugging Face checkpoint at ``out`` from a LoRA adapter
    directory (auto-merging onto its base model) or copy an already-merged model directory."""
    model = Path(model_dir)
    if not is_adapter_dir(model):
        return export_backend_native(model, out, exporter=_copy)

    from actuator.adapters.trl.methods import merge_adapter_to_dir

    kw = _merge_kwargs(model, run)

    def write(source: Path, path: Path) -> None:
        print(f"  merging LoRA adapter {source} onto its 16-bit base model ...", flush=True)
        merge_adapter_to_dir(source, path, **kw)

    return export_backend_native(model, out, exporter=write)


def gguf(
    model_dir: str | Path,
    out: str | Path,
    types: Sequence[str] = (GGUF_DEFAULT,),
    *,
    converter: str | None = None,
    calibration: Sequence[str] | None = None,
    system: str | None = None,
    judge_run: Path | None = None,
    log: Path | None = None,
    making: str | None = None,
    run: Path | None = None,
) -> list[tuple[str, ExportArtifact, Path]]:
    """Write ``model_dir`` into the directory ``out`` as a GGUF file of each type in ``types``
    (:data:`GGUF_TYPES`), each with an Ollama ``Modelfile``: ``model.gguf`` and ``Modelfile`` for
    one type, ``model-<type>.gguf`` and ``Modelfile-<type>`` for several. When ``model_dir`` is a
    LoRA adapter directory, it is auto-merged onto its 16-bit base model before conversion."""
    model, out = Path(model_dir), Path(out)
    _refuse_reward_model(model, "GGUF (and Ollama)")
    # The converter is asked for the language model (no --mmproj, below), and llama.cpp's
    # converter keeps no tensor of the image or audio parts in that file (b11669
    # conversion/base.py:1555-1570, TextModel.filter_tensors). Check before downloading tools.
    _refuse_images(
        model,
        "a GGUF of it (and Ollama's model) would answer without seeing them: this export asks "
        "the converter for the language model alone, and llama.cpp's converter leaves the part "
        "that reads images out of that file",
    )
    direct = list(types) == [GGUF_DIRECT] and calibration is None
    need_quantize = not direct
    need_imatrix = calibration is not None
    need_converter = converter is None
    tools: Path | None = None
    if need_converter or need_quantize or need_imatrix:
        from actuator.actuators._gguf_tools import ensure_tools, locate_tools

        try:
            tools = ensure_tools(
                need_quantize=need_quantize,
                need_imatrix=need_imatrix,
                need_converter=need_converter,
            )
        except OSError as exc:
            raise ActuatorRefusal(
                f"nothing was exported: failed to download llama.cpp's GGUF export tools ({exc}). "
                f"Check your internet connection, or pass your own converter with --converter.",
                code="export_tools_missing",
                facts={"tool": "llama.cpp", "error": str(exc)},
                remedies=_INSTALL,
            ) from exc
        if tools is None:
            tools = locate_tools(
                need_converter=need_converter,
                need_quantize=need_quantize,
                need_imatrix=need_imatrix,
            )
    else:
        tools = _tools()
    exe = ".exe" if os.name == "nt" else ""
    quantize = tools / "bin" / f"llama-quantize{exe}"
    imatrix = tools / "bin" / f"llama-imatrix{exe}"
    command, converter_name, needs = _converter(converter, tools=tools)
    if not direct and not quantize.is_file():
        raise ActuatorRefusal(
            f"nothing was exported: {', '.join(types)} needs llama.cpp's llama-quantize, which is "
            f"not installed beside this Actuator (looked for {quantize}). {INSTALLER}; or pass "
            f"--quant f16, without --imatrix, for the model unquantized.",
            code="export_tools_missing",
            facts={"tool": "llama-quantize", "path": str(quantize)},
            remedies=_INSTALL,
        )
    if calibration is not None and not imatrix.is_file():
        raise ActuatorRefusal(
            f"nothing was exported: --imatrix needs llama.cpp's llama-imatrix, which is not "
            f"installed beside this Actuator (looked for {imatrix}). {INSTALLER}; or leave out "
            f"--imatrix.",
            code="export_tools_missing",
            facts={"tool": "llama-imatrix", "path": str(imatrix)},
            remedies=_INSTALL,
        )
    work_parent = next((p for p in (out.parent, *out.parents) if p.exists()), None)
    with materialized_model(model, run=run or judge_run, work_parent=work_parent) as source_model:
        _refuse_reward_model(source_model, "GGUF (and Ollama)")
        if converter is None:
            refuse_dropped_output(source_model)
        _preflight(source_model, out, types, direct)
        if making is not None:
            print(making, flush=True)
        made = not out.exists()
        out.mkdir(parents=True, exist_ok=True)
        if log is not None:
            log.write_text("", encoding="utf-8")  # this export's output alone
        one = len(types) == 1
        written: list[tuple[str, ExportArtifact, Path]] = []

        def publish(kind: str, convert: Callable[..., None], exporter: str) -> None:
            name = "model.gguf" if one else f"model-{kind}.gguf"
            artifact = export_gguf(
                source_model,
                out / name,
                converter=convert,
                tensor_types={"*": kind},
                converter_name=exporter,
            )
            modelfile = out / ("Modelfile" if one else f"Modelfile-{kind}")
            lines = f"FROM ./{name}\n" + (f'SYSTEM """{system}"""\n' if system else "")
            modelfile.write_text(lines, encoding="utf-8")
            written.append((kind, artifact, modelfile))

        def say(named: str, plain: str) -> None:
            """The line that announces a step: naming its program when its output follows here,
            in plain words when that output goes to ``log``."""
            print(named if log is None else plain, flush=True)

        def convert(path: Path, outtype: str) -> None:
            say(
                f"  converting {source_model} to GGUF ({converter_name})",
                "Converting your model to GGUF ...",
            )
            _start([*command, str(source_model), "--outfile", str(path), "--outtype", outtype], log)

        try:
            if direct:
                publish(
                    GGUF_DIRECT,
                    lambda _src, path, **_: convert(path, GGUF_DIRECT),
                    converter_name,
                )
                return written
            with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=out) as work:
                staging = Path(work).absolute()
                base, matrix = staging / "16-bit.gguf", None
                convert(base, "auto")
                if calibration is not None:
                    text, matrix = staging / "calibration.txt", staging / "imatrix.gguf"
                    text.write_text("\n".join(calibration), encoding="utf-8")
                    say(
                        f"  building an importance matrix from {len(calibration)} of the run's "
                        f"training rows (llama-imatrix)",
                        f"Measuring which parts of your model matter most, on {len(calibration)} "
                        f"of your training examples ...",
                    )
                    _start(
                        [str(imatrix), "-m", str(base), "-f", text.name, "-o", matrix.name]
                        + ["--parse-special"],
                        log,
                        staging,
                    )
                exporter = f"{converter_name}; {quantize}" + (
                    f" --imatrix ({imatrix})" if matrix else ""
                )
                flags = ["--imatrix", matrix.name] if matrix is not None else []
                for kind in types:

                    def quantized(
                        _src: object, path: Path, *, kind: str = kind, **_: object
                    ) -> None:
                        say(
                            f"  quantizing to {kind} (llama-quantize)",
                            f"Shrinking it to {kind} ...",
                        )
                        line = [str(quantize), *flags, str(base), str(Path(path).absolute())]
                        _start([*line, kind.upper()], log, staging)

                    publish(kind, quantized, exporter)
                judged = [Path(a.path) for kind, a, _ in written if kind not in GGUF_UNQUANTIZED]
                if judge_run is not None and judged:
                    from actuator.eval.quantized import judge_export

                    say(
                        f"  judging {len(judged)} quantized file(s) against the 16-bit model on "
                        f"the run's unseen rows",
                        f"Comparing the smaller file{'s' if len(judged) > 1 else ''} with the "
                        f"full-size model on the examples the run held back ...",
                    )
                    try:
                        judge_export(
                            judge_run, judged, base=base, verbose=log is None, tools_dir=tools
                        )
                    except ActuatorRefusal as exc:
                        print(f"  the files are written. {exc}", file=sys.stderr)
        except ExportRefused as exc:
            if log is None:
                raise ActuatorRefusal(f"{_kept(written, out)}{exc}") from exc
            _show_tail(log)
            raise ActuatorRefusal(f"{_kept(written, out)}{exc} (its output is above)") from exc
        except subprocess.CalledProcessError as exc:
            program = Path(str(exc.cmd[0])).name
            if program == quantize.name:
                what = (
                    f"llama-quantize exited {exc.returncode} (its output is above). If it says "
                    f"the type needs an importance matrix, add --imatrix; --quant f16 without "
                    f"--imatrix writes the model unquantized, without llama-quantize."
                )
            elif program == imatrix.name:
                what = (
                    f"llama-imatrix exited {exc.returncode} (its output is above). It needs at "
                    f"least 1,024 tokens of training rows; leave out --imatrix to export without "
                    f"it."
                )
            else:
                what = (
                    f"the converter {converter_name} exited {exc.returncode} (its output is above)."
                )
                what = f"{what} {needs}".rstrip()
            raise ActuatorRefusal(f"{_kept(written, out)}{what}") from exc
        finally:
            if made and not any(out.iterdir()):
                out.rmdir()
        return written


def _kept(written: Sequence[tuple[str, ExportArtifact, Path]], out: Path) -> str:
    """The start of a GGUF refusal: what is already written, or that nothing was."""
    if not written:
        return "nothing was exported: "
    files = ", ".join(Path(artifact.path).name for _, artifact, _ in written)
    return f"{files} {'is' if len(written) == 1 else 'are'} written in {out}; the rest are not: "


def torchao(
    model_dir: str | Path,
    out: str | Path,
    scheme: str,
    *,
    as_trained: bool = False,
    run: Path | None = None,
) -> ExportArtifact:
    """``model_dir`` quantized in ``training.qat_scheme``'s ``scheme`` (:data:`TORCHAO_SCHEMES`)
    as a Hugging Face checkpoint at the new directory ``out``, auto-merging LoRA adapters first."""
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
        quantization = TorchAoConfig(config, modules_to_not_convert=[] if as_trained else None)
        model_class, tokenizer_class = loaders(None, AutoConfig.from_pretrained(source))
        print(f"  quantizing {source} with torchao ({scheme})", flush=True)
        model = model_class.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=quantization,
        )
        model.save_pretrained(path)
        tokenizer_class.from_pretrained(source).save_pretrained(path)

    out_path = Path(out)
    work_parent = next((p for p in (out_path.parent, *out_path.parents) if p.exists()), None)
    with materialized_model(model_dir, run=run, work_parent=work_parent) as source_model:
        _refuse_reward_model(source_model, "torchao's checkpoint")
        return export_checkpoint(
            source_model,
            out_path,
            converter=write,
            format_name=f"torchao-{scheme}",
            exporter_name=f"transformers TorchAoConfig, torchao {version('torchao')}",
            quantized=True,
        )


def vllm(
    model_dir: str | Path,
    out: str | Path,
    scheme: str,
    *,
    calibration: Sequence[str] | None = None,
    run: Path | None = None,
) -> ExportArtifact:
    """``model_dir`` quantized by llm-compressor's ``scheme`` (a compressed-tensors scheme name:
    W4A16, W8A8, FP8_DYNAMIC, NVFP4, ...) as the checkpoint vLLM serves, at the new directory
    ``out``, auto-merging LoRA adapters first."""
    from actuator.adapters.llmcompressor import python as llmcompressor_python
    from actuator.adapters.llmcompressor import runner

    _refuse_reward_model(Path(model_dir), "vLLM's checkpoint")
    python = llmcompressor_python()
    if not python.is_file():
        raise ActuatorRefusal(
            f"--vllm runs llm-compressor in its own environment beside Actuator, which is not "
            f"installed (looked for {python}). Actuator's installer installs it when asked: from "
            f"the folder you cloned, run sh scripts/install.sh --source . --with-llmcompressor, "
            f"giving it a new folder with --dir or deleting actuator-env first. --torchao writes "
            f"a quantized checkpoint vLLM also serves. Nothing was exported.",
            code="export_tools_missing",
            facts={"tool": "llm-compressor", "path": str(python)},
            remedies=(
                {
                    "command": "sh scripts/install.sh --source . --with-llmcompressor "
                    "--dir actuator-env-llmcompressor"
                },
            ),
        )
    _refuse_images(
        Path(model_dir),
        "llm-compressor's checkpoint is written here with its one-shot recipe for a language "
        "model, which is not made for the part that reads images",
    )

    def write(source: Path, path: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="actuator-calibration-") as work:
            rows = None
            if calibration is not None:
                rows = Path(work) / "calibration.jsonl"
                lines = (json.dumps({"text": text}) + "\n" for text in calibration)
                rows.write_text("".join(lines), encoding="utf-8")
            print(f"  quantizing {source} with llm-compressor ({scheme})", flush=True)
            done = subprocess.run(runner.command(python, source, scheme, path, rows), check=False)
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal(f"llm-compressor refused {scheme}: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llm-compressor exited {done.returncode} (its output is above). Nothing was "
                f"exported."
            )

    out_path = Path(out)
    work_parent = next((p for p in (out_path.parent, *out_path.parents) if p.exists()), None)
    with materialized_model(model_dir, run=run, work_parent=work_parent) as source_model:
        _refuse_reward_model(source_model, "vLLM's checkpoint")
        return export_checkpoint(
            source_model,
            out_path,
            converter=write,
            format_name=f"compressed-tensors-{scheme.lower()}",
            exporter_name=f"llm-compressor ({python})",
            quantized=True,
        )


def mlx(
    model_dir: str | Path,
    out: str | Path,
    q_bits: int | None = None,
    *,
    run: Path | None = None,
) -> ExportArtifact:
    """``model_dir`` in MLX's format at the new directory ``out``, auto-merging LoRA adapters
    first."""
    _refuse_reward_model(Path(model_dir), "MLX")
    if importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            "--mlx needs mlx-lm, which Actuator installs on Apple Silicon Macs: pip install "
            "'actuator-train[mlx]'. Elsewhere, --gguf writes a model for Ollama and LM Studio. Nothing "
            "was exported."
        )
    # mlx-lm's own model of an image-text family drops those parts when it converts (0.32.2
    # models/gemma4.py:60-69, models/qwen3_5.py:432-433).
    _refuse_images(
        Path(model_dir),
        "an MLX model of it would answer without seeing them: mlx-lm converts the language model "
        "and leaves the part that reads images behind",
    )

    def write(source: Path, path: Path) -> None:
        # mlx-lm's documented spelling, `python -m mlx_lm convert` (convert.py:263-268).
        line = [sys.executable, "-m", "mlx_lm", "convert", "--hf-path", str(source)]
        line += ["--mlx-path", str(path)]
        line += ["-q", "--q-bits", str(q_bits)] if q_bits is not None else []
        done = subprocess.run(line, check=False)
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"mlx_lm convert exited {done.returncode} (its output is above). Nothing was "
                f"exported."
            )

    out_path = Path(out)
    work_parent = next((p for p in (out_path.parent, *out_path.parents) if p.exists()), None)
    with materialized_model(model_dir, run=run, work_parent=work_parent) as source_model:
        _refuse_reward_model(source_model, "MLX")
        return export_mlx(source_model, out_path, converter=write, quantized=q_bits is not None)


def _copy(source: Path, path: Path) -> None:
    shutil.copytree(source, path)


def adapter(run_or_adapter: str | Path, out: str | Path) -> ExportArtifact:
    """A copy of a LoRA adapter directory (``<run>/export-adapter``, ``<run>/adapter``, or any
    PEFT adapter directory) at the new directory ``out``."""
    path = Path(run_or_adapter)
    if (path / "adapter_config.json").is_file():
        source = path
    elif (path / "export-adapter" / "adapter_config.json").is_file():
        source = path / "export-adapter"
    elif (path / "adapter" / "adapter_config.json").is_file():
        source = path / "adapter"
    else:
        raise ActuatorRefusal(
            f"{run_or_adapter} kept no LoRA adapter (looked for adapter_config.json in {path}, "
            f"{path / 'export-adapter'}, and {path / 'adapter'}): a full fine-tune has none, and "
            f"the Mac engine fuses its adapter away. Export the trained model instead: --gguf, "
            f"--torchao, --vllm or --mlx. Nothing was exported."
        )
    return export_backend_native(source, out, exporter=_copy)


def adapter_takes_template(run_dir: str | Path, model_dir: str | Path) -> bool:
    """Whether the run's adapter goes onto the original model only once the run's chat template is
    copied there, as training copied it."""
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
