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

import importlib.util
import json
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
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
    "Actuator's installer puts llama.cpp's converter, llama-quantize and llama-imatrix beside "
    "Actuator: from the folder you cloned, run sh scripts/install.sh --source ., giving it a new "
    "folder with --dir or deleting actuator-env first"
)
_INSTALL = ({"command": "sh scripts/install.sh --source . --dir actuator-env-gguf"},)
"""The command :data:`INSTALLER` names, as a refusal's remedy (``errors.refusal_record``), with
the new folder it is given, so that it runs as copied beside an install."""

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
    """Where ``scripts/install.sh`` put llama.cpp: the install's environment directory, which is
    this interpreter's prefix."""
    return Path(sys.prefix) / "llama.cpp"


def _refuse_reward_model(model_dir: Path, form: str) -> None:
    """Refuse a chat-model format for a sequence classifier, read from the artifact's own
    ``config.json`` ``architectures``: a ``transform.kind: reward`` run's
    export is ``AutoModelForSequenceClassification`` with one label, which scores answers and
    writes none, so llama.cpp, mlx-lm, torchao's and llm-compressor's chat checkpoints do not fit
    it."""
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
    from actuator.adapters.loading import holds_processor, loaders

    if not holds_processor(model_dir):
        return
    from transformers import AutoConfig

    model, encoder = loaders(None, AutoConfig.from_pretrained(model_dir), images=True)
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
    from actuator.recipes.flows import SCORED_EXPORT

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
    if blocked and not export_anyway:
        raise ActuatorRefusal(
            f"The gate of the run in {run} blocked its export, so its model, kept in {model}, is "
            f"not exported unless you ask: `actuator explain {run}` says why it was blocked, and "
            f"`actuator export {model} --export-anyway` with a format exports it anyway, marked as "
            f"blocked. Nothing was done."
        )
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
    from transformers import AutoConfig

    from actuator.adapters.loading import loaders
    from actuator.data.rows import validate

    rows = validate(rows_file)  # a split part is read by the shape its split.json records
    _, tokenizer_class = loaders(None, AutoConfig.from_pretrained(model_dir))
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


def _converter(converter: str | None) -> tuple[list[str], str, str]:
    """The command that runs a GGUF converter, its name for the record, and what a ``--converter``
    needs, said with its refusals."""
    if converter is None:
        # Under this interpreter, as unsloth_zoo 2026.10.8 and Axolotl
        # v0.21.0 (src/axolotl/utils/gguf.py:179-180) run it: a transformers 4.57 reader cannot
        # read the list-valued extra_special_tokens transformers 5 writes. The script puts its
        # own gguf-py first on sys.path (convert_hf_to_gguf.py:14-15); [trl] installs the rest.
        script = _tools() / "convert" / "convert_hf_to_gguf.py"
        if not script.is_file():
            raise ActuatorRefusal(
                f"nothing was exported: llama.cpp's GGUF converter is not installed beside this "
                f"Actuator (looked in {_tools()}). {INSTALLER}; or give your own with --converter.",
                code="export_tools_missing",
                facts={"tool": "convert_hf_to_gguf.py", "path": str(_tools())},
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
) -> list[tuple[str, ExportArtifact, Path]]:
    """Write ``model_dir`` into the directory ``out`` as a GGUF file of each type in ``types``
    (:data:`GGUF_TYPES`), each with an Ollama ``Modelfile``: ``model.gguf`` and ``Modelfile`` for
    one type, ``model-<type>.gguf`` and ``Modelfile-<type>`` for several. One conversion feeds every
    type. ``calibration`` (texts, :func:`calibration_texts`) builds an importance matrix that every
    type is quantized with. ``converter`` names another converter (a file, or the command that
    runs it). ``system`` (a run's :func:`system_prompt`) is each Modelfile's ``SYSTEM``.
    ``judge_run``: the quantized types are judged on that run's unseen rows against the 16-bit
    file they were quantized from, before it is deleted (``actuator.eval.quantized.judge_export``);
    a refusal there is printed, and the files stand. ``log``: the programs' own output goes to
    that file (:func:`_start`), which each export replaces, and each step is announced in one
    plain line; without it their output streams here, after a line naming each program.
    ``making``: a line saying what is being made, printed once every check before converting
    has passed. A failure leaves ``out`` as it found it: a directory this call made, and that
    holds nothing, is removed, so the same export can run again. Returns ``(type, artifact,
    Modelfile)`` for each file written."""
    model, out = Path(model_dir), Path(out)
    _refuse_reward_model(model, "GGUF (and Ollama)")
    tools = _tools()
    quantize, imatrix = tools / "bin" / "llama-quantize", tools / "bin" / "llama-imatrix"
    command, converter_name, needs = _converter(converter)
    direct = list(types) == [GGUF_DIRECT] and calibration is None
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
    # The converter is asked for the language model (no --mmproj, below), and llama.cpp's
    # converter keeps no tensor of the image or audio parts in that file (b11669
    # conversion/base.py:1555-1570, TextModel.filter_tensors).
    _refuse_images(
        model,
        "a GGUF of it (and Ollama's model) would answer without seeing them: this export asks "
        "the converter for the language model alone, and llama.cpp's converter leaves the part "
        "that reads images out of that file",
    )
    if converter is None:
        refuse_dropped_output(model)
    _preflight(model, out, types, direct)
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
            model, out / name, converter=convert, tensor_types={"*": kind}, converter_name=exporter
        )
        # Ollama's import needs only FROM (its docs/import.mdx), relative to the Modelfile
        # (docs/modelfile.mdx); Ollama applies the chat template the GGUF carries
        # (tokenizer.chat_template, which the converter copies from chat_template.jinja). The
        # system prompt every training row began with is Ollama's SYSTEM, in its documented
        # triple-quoted form (docs/modelfile.mdx:181-187, v0.40.10), which its parser reads back
        # whole, newlines and quotes included (parser/parser.go:689-695).
        modelfile = out / ("Modelfile" if one else f"Modelfile-{kind}")
        lines = f"FROM ./{name}\n" + (f'SYSTEM """{system}"""\n' if system else "")
        modelfile.write_text(lines, encoding="utf-8")
        written.append((kind, artifact, modelfile))

    def say(named: str, plain: str) -> None:
        """The line that announces a step: naming its program when its output follows here,
        in plain words when that output goes to ``log``."""
        print(named if log is None else plain, flush=True)

    def convert(path: Path, outtype: str) -> None:
        say(f"  converting {model} to GGUF ({converter_name})", "Converting your model to GGUF ...")
        _start([*command, str(model), "--outfile", str(path), "--outtype", outtype], log)

    try:
        if direct:
            publish(GGUF_DIRECT, lambda _src, path, **_: convert(path, GGUF_DIRECT), converter_name)
            return written
        # One conversion for every type, at the weights' own 16-bit type (--outtype auto, the
        # converter's default: bf16 stays bf16), the high-precision input llama-quantize expects
        # (its tools/quantize/README.md) and the judgement's reference; it lives in a staging
        # directory deleted at the end.
        with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=out) as work:
            # Absolute, so a program started inside it (below) finds every other file.
            staging = Path(work).absolute()
            base, matrix = staging / "16-bit.gguf", None
            convert(base, "auto")
            if calibration is not None:
                text, matrix = staging / "calibration.txt", staging / "imatrix.gguf"
                text.write_text("\n".join(calibration), encoding="utf-8")
                say(
                    f"  building an importance matrix from {len(calibration)} of the run's "
                    f"training rows (llama-imatrix)",
                    f"Measuring which parts of your model matter most, on {len(calibration)} of "
                    f"your training examples ...",
                )
                # --parse-special reads the chat template's special tokens as the tokenizer does
                # (tools/imatrix/README.md); llama.cpp offloads to a GPU by itself (-ngl auto).
                # The text and the matrix are given by name, from inside the staging folder:
                # llama-imatrix records its text file as given, and llama-quantize writes that
                # and its --imatrix argument into every GGUF it makes (quantize.imatrix.dataset
                # and quantize.imatrix.file; llama.cpp's tools/imatrix/imatrix.cpp and
                # tools/quantize/quantize.cpp), so no folder of this computer is in it.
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

                def quantized(_src: object, path: Path, *, kind: str = kind, **_: object) -> None:
                    say(f"  quantizing to {kind} (llama-quantize)", f"Shrinking it to {kind} ...")
                    line = [str(quantize), *flags, str(base), str(Path(path).absolute())]
                    _start([*line, kind.upper()], log, staging)

                publish(kind, quantized, exporter)
            judged = [Path(a.path) for kind, a, _ in written if kind not in GGUF_UNQUANTIZED]
            if judge_run is not None and judged:
                # Against this 16-bit file, so the model is converted once; the judgement
                # converts only when it is given none.
                from actuator.eval.quantized import judge_export

                say(
                    f"  judging {len(judged)} quantized file(s) against the 16-bit model on the "
                    f"run's unseen rows",
                    f"Comparing the smaller file{'s' if len(judged) > 1 else ''} with the "
                    f"full-size model on the examples the run held back ...",
                )
                try:
                    judge_export(judge_run, judged, base=base, verbose=log is None)
                except ActuatorRefusal as exc:  # the files stand; only their judgement is missing
                    # Its sentence says they were not judged, and why (eval/quantized.py).
                    print(f"  the files are written. {exc}", file=sys.stderr)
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


def torchao(
    model_dir: str | Path, out: str | Path, scheme: str, *, as_trained: bool = False
) -> ExportArtifact:
    """``model_dir`` quantized in ``training.qat_scheme``'s ``scheme`` (:data:`TORCHAO_SCHEMES`)
    as a Hugging Face checkpoint at the new directory ``out``, which transformers reloads with
    ``from_pretrained(out)`` and vLLM serves. ``as_trained``: ``scheme`` is the one the run
    trained for, so the checkpoint is quantized as Unsloth saves a model trained with
    ``qat_scheme``; else as Unsloth saves a model with a config it is given."""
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

        # Unsloth 2026.10.8's config for each name. int4 alone is stored in torch's own
        # tinygemm layout: torchao 0.18's default int4 layout needs the separate mslk package
        # (quantize_/workflows/int4/int4_tensor.py:139-140), which no Actuator install carries.
        # The 4-bit values are the ones QAT trained against: tinygemm's scale and zero point
        # (quant_primitives.py:1333-1339, 0 to 15) are QAT's int4 fake quantization's
        # (qat/fake_quantizer.py:178-183).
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
        # The scheme the run trained for is saved as Unsloth saves a QAT model: every linear
        # layer training quantized, the output layer too, since modules_to_not_convert names only
        # what its filter left out, and torchao itself skips a layer whose width the group does
        # not divide (quant_api.py:575-579). Another scheme is saved as Unsloth saves a given
        # config, TorchAoConfig(config), where transformers keeps the output layer in 16 bits
        # (quantizers/base.py:38-62, 240-241).
        quantization = TorchAoConfig(config, modules_to_not_convert=[] if as_trained else None)
        # The classes loaders gives a load that belongs to no run and is given no images: a
        # model that reads images was refused above (_refuse_images).
        model_class, tokenizer_class = loaders(None, AutoConfig.from_pretrained(source))
        print(f"  quantizing {source} with torchao ({scheme})", flush=True)
        # bfloat16: Unsloth's rule, which loads a model for torchao in bfloat16 only.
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


def vllm(
    model_dir: str | Path, out: str | Path, scheme: str, *, calibration: Sequence[str] | None = None
) -> ExportArtifact:
    """``model_dir`` quantized by llm-compressor's ``scheme`` (a compressed-tensors scheme name:
    W4A16, W8A8, FP8_DYNAMIC, NVFP4, ...) as the checkpoint vLLM serves, at the new directory
    ``out``, through the llm-compressor environment the installer makes. ``calibration`` texts
    calibrate a scheme with static activation scales; llm-compressor decides which need them."""
    from actuator.adapters.llmcompressor import runner

    _refuse_reward_model(Path(model_dir), "vLLM's checkpoint")
    python = Path(sys.prefix) / "llm-compressor" / "bin" / "python"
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

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"compressed-tensors-{scheme.lower()}",
        exporter_name=f"llm-compressor ({python})",
        quantized=True,
    )


def mlx(model_dir: str | Path, out: str | Path, q_bits: int | None = None) -> ExportArtifact:
    """``model_dir`` in MLX's format at the new directory ``out``, which ``mlx_lm.generate`` and
    LM Studio load on a Mac: ``mlx_lm convert``, quantized to ``q_bits`` (4 or 8) when given, else
    at the weights' own type (``convert.py:85-176``)."""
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

    return export_mlx(Path(model_dir), out, converter=write, quantized=q_bits is not None)


def _copy(source: Path, path: Path) -> None:
    shutil.copytree(source, path)


def adapter(run_dir: str | Path, out: str | Path) -> ExportArtifact:
    """A copy of the LoRA adapter the run kept (``<run>/adapter``, PEFT's ``save_pretrained``,
    written before the merge) at the new directory ``out``: what PEFT's
    ``PeftModel.from_pretrained`` and vLLM's LoRA serving load beside the original model; where
    :func:`adapter_takes_template`, what PEFT loads once the run's chat template is copied onto
    the original model."""
    source = Path(run_dir) / "adapter"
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
    matrix's length cannot be read, yes: with the template copied, every adapter of such a run
    loads."""
    from actuator.audit.receipt import read_receipt

    if not (read_receipt(run_dir).get("training") or {}).get("chat_template"):
        return False
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    rows = {**config, **(config.get("text_config") or {})}.get("vocab_size")
    # The safetensors header, as adapters/mlx reads one: an 8-byte little-endian length, then JSON.
    with (Path(run_dir) / "adapter" / "adapter_model.safetensors").open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return rows is None or any(
        "trainable_tokens_delta" in name or rows in tensor["shape"]
        for name, tensor in header.items()
    )
