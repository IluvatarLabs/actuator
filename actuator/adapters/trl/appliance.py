"""The appliance's TRL backend: build the trainer, and generate probe completions.

**Why this lives in ``adapters/`` and not in ``recipes/``.** The dependency tier
``tests/test_import_purity.py`` enforces says ``recipes`` and ``cli`` may import pydantic,
pyyaml and huggingface_hub and nothing else, because ``actuator validate`` and ``actuator explain``
have to work on a machine with no trainer stack. A lazy, inside-a-function
``import torch`` does not save that property -- the AST scan sees it, and more to
the point a reader of ``recipes/`` would no longer be able to tell. So everything
that touches torch is here, behind the wall ``adapters/`` is, and
``actuator.recipes.flows`` reaches it through one lazy import of *this* module.

Everything here is assembly: the anchor and distillation subclasses only add the
plant seams a callback cannot provide, and SFT keeps the stock SFT loss, beside the anchor's
term where its recipe declares the anchor tier. Nothing in
this module controls anything — the control system is the compiled AHC recipe, and
``attach()`` is what joins them.

**Datasets are a hub id or a local path** (``transform.dataset``). The shipped
example recipes use local JSONL so the demo runs offline inside its wall-clock
budget; a hub id is loaded through ``datasets.load_dataset`` as any other TRL script
would, by the data step's one Hub loader (``actuator.data.rows.load_hub``). Both are
file-backed, so a rerun on the same rows reads them back from disk (:func:`_dataset`). The
tokenized data may be made again on the unsloth engine, and whether TRL's engine reuses it across
processes is unverified.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import logging
import os
import shutil
import tempfile
import traceback
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect, plain_error
from actuator.eval.runtime import RuntimeProfile
from actuator.probes import ProbePack
from actuator.recipes.compile import CompiledRecipe
from actuator.recipes.schema import APPLIANCE_DPO_BETA, APPLIANCE_MAX_LENGTH, ApplianceRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "CHECKPOINTS_DIR",
    "QAT_SCHEMES",
    "build_trainer",
    "discard_scratch",
    "experts_held",
    "gather_adapter",
    "gather_sharded",
    "generate_all",
    "generate_with",
    "has_chat_template",
    "load_dataset_for",
    "passthrough_problem",
    "saved_dir",
    "template_source",
    "train_kwargs",
]

CHECKPOINTS_DIR = "checkpoints"
"""Where a run with ``training.save_steps`` keeps its checkpoints, inside its run directory;
``actuator resume`` reads the last one there."""

MAX_NEW_TOKENS = 24
"""Decoding length for probe scoring. Enough for a number or a small JSON object,
short enough to keep the shipped demo inside its wall-clock budget. It is part of
the reference cache key, because a score is only comparable against another score
generated the same way."""

MAX_LENGTH = APPLIANCE_MAX_LENGTH
"""Sequence length for the shipped demos. On this fixture the sequence length, not the
parameter count, sets the step time."""

PADDING_FREE_ATTENTION = "kernels-community/flash-attn2@7179d444e21b2879ebb36d9b6b711dfc1f2d2a25"
"""The attention a ``training.padding_free`` run on the trl engine loads its model with: the
Hub's prebuilt FlashAttention 2 kernel through transformers' ``kernels`` integration (no
compiler, no ``flash-attn`` wheel), the variant TRL batches padding-free with
(``sft_trainer.py:394-400``),
pinned to the commit of its version 3 (a stable-ABI build for torch >= 2.10). Unpinned,
transformers 5.15 loads version 1, which has no torch 2.13 build; TRL's check compares the
bare name and so warns about the pinned one, which batches the same way."""

LIGER_KERNELS_OFF = dict.fromkeys(
    (
        "rope",
        "cross_entropy",
        "fused_linear_cross_entropy",
        "rms_norm",
        "swiglu",
        "geglu",
        "layer_norm",
        "relu_squared",
    ),
    False,
)
"""transformers' ``liger_kernel_config`` for DPO with ``training.use_liger_kernel`` on the
unsloth engine: every Liger kernel off, so Unsloth's own kernels stay, while TRL 1.14.2's
switch still selects its chunked log-probabilities, which never build the full-vocabulary
logits (``base_config.py:43-46``, ``dpo_trainer.py:812-857``, ``:1229-1279``). The keys are
every flag liger-kernel 0.8.5's per-model patches take, each patch under its flag
(``apply_liger_kernel_to_qwen2``, ``monkey_patch.py:1750-1814``); a model's patch keeps only
the keys it takes (``:4015-4018``). transformers hands the dict to that patch on the unwrapped
model when training starts (5.15.1 ``trainer.py:1391-1392``, ``integrations/liger.py:28-53``,
``training_args.py:330-333``). TRL 1.15.0's own DPO forces Liger's fused cross-entropy off the
same way, so the forward it patches is kept (its ``dpo_trainer.py:913-928``); Axolotl, on TRL
1.14.1, passes ``dpo_use_liger_kernel`` straight to ``DPOConfig.use_liger_kernel``
(``core/trainers/dpo/__init__.py:41-42``)."""


def load_dataset_for(recipe: ApplianceRecipe, tokenizer: Any = None) -> Any:
    """``transform.dataset`` as a Hub id or a path to a local JSONL file.

    Which of the two it is, is decided by
    :func:`actuator.recipes.flows.local_dataset_path`: a path-shaped spec that
    does not exist is refused there and never reaches the Hub lookup below. A Hub dataset is
    the data step's one Hub loader's (``actuator.data.rows.load_hub``: Arrow on disk as
    ``datasets`` keeps it, at the configuration, split and revision of the one documented data
    string, a read that fails refused in the data step's plain words). A local file's rows are a
    dataset by :func:`_dataset`; the data step's split is read in TRL's conversational form when
    ``tokenizer`` has a chat template (:func:`_rows`), any other file as written.
    ``training.enable_thinking`` reaches the rows' chat template (:func:`_thinking`). The image
    files rows name are read as images (:func:`_decoded`).
    """
    from actuator.data.rows import split_parts
    from actuator.recipes.flows import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is not None:
        rows = _rows(path, tokenizer, split=split_parts(path) is not None)
        if not rows:
            raise ValueError(
                f"transform.dataset: {path} contains no rows. A run with an empty "
                f"dataset trains on nothing and produces a receipt about nothing."
            )
        return _decoded(_thinking(recipe, _dataset(rows)))
    from actuator.data.rows import load_hub

    return _decoded(_thinking(recipe, load_hub(recipe.transform.dataset)))


def _dataset(rows: list[Any]) -> Any:
    """``rows`` as a ``datasets.Dataset`` by TRL's documented route for tool-calling rows (TRL
    v1.14.2 ``docs/source/dataset_formats.md:182-192``): ``on_mixed_types="use_json"``, which keeps
    a field whose rows disagree in keys or types (a tool call's ``arguments``, a ``tools``
    schema) as each row's own JSON, where Arrow's typing would give every row the others' keys
    as ``null`` or raise on a type conflict; a row with no such field is stored as without it
    (datasets 4.8.5 and 5.0.1 ``arrow_dataset.py:1163,1182-1190``, ``arrow_writer.py:331-345``).
    ``from_list`` takes its columns from the first row alone (``arrow_dataset.py:1287``), so the
    columns are taken from every row, as its own body builds them; a row without one holds
    ``None`` there, what TRL reads as absent (``example.get("tools")``,
    ``sft_trainer.py:1545-1546``).

    The dataset is then file-backed, as Axolotl's and LLaMA-Factory's prepared datasets are, so
    that ``datasets`` can cache the tokenizing ``map`` of each trainer's dataset preparation: it
    caches a ``map`` only on a dataset with cache files, keyed by the dataset's fingerprint and
    the transform's hash (datasets 4.8.5 ``arrow_dataset.py`` ``map``,
    ``fingerprint.py:235-272``). An in-memory dataset's fingerprint is the hash of its contents
    (``fingerprint.py:235-246``), so the rows are written once with ``save_to_disk`` under
    ``datasets``' own cache, in a folder named by that fingerprint, and memory-mapped back with
    ``load_from_disk``. The folder is written beside its final name and renamed into place, so
    processes that prepare the same rows at once (a launch's ranks, parallel trials) each read
    one complete copy. A second run on the same rows reuses the saved rows. The tokenized data
    may be made again on the unsloth engine, whose tokenizing ``map`` is Unsloth's own and can get a
    new cache name in a new process (unsloth_zoo 2026.10.8);
    on TRL's engine, reuse across processes is unverified."""
    from datasets import Dataset, config, load_from_disk

    columns = dict.fromkeys(key for row in rows for key in row)
    dataset = Dataset.from_dict(
        {key: [row.get(key) for row in rows] for key in columns}, on_mixed_types="use_json"
    )
    folder = Path(config.HF_DATASETS_CACHE) / "actuator" / dataset._fingerprint
    if not folder.is_dir():
        folder.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
        dataset.save_to_disk(str(staged))
        try:
            os.replace(staged, folder)
        except OSError:  # another process put its complete copy there first
            shutil.rmtree(staged, ignore_errors=True)
    return load_from_disk(str(folder))


def _thinking(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """``training.enable_thinking`` as TRL's per-row ``chat_template_kwargs``, the field SFT,
    DPO, KTO, ORPO and reward training hand to the chat template with each row (TRL 1.14.2
    ``sft_trainer.py:1547-1551``, ``dpo_trainer.py:1064``, ``kto_trainer.py:1075``,
    ``reward_trainer.py:683``, ``data_utils.py:225-233``), a row's own value kept. GRPO and
    on-policy distillation read one for every row from their config instead
    (``grpo_trainer.py:769``, ``distillation_trainer.py:765``), which :func:`trainer_arguments`
    sets. Undeclared, the template's own default."""
    value = recipe.trainer_settings.enable_thinking
    if value is None or "chat_template_kwargs" in _config_fields(recipe):
        return dataset

    def add(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "chat_template_kwargs": {
                "enable_thinking": value,
                **(row.get("chat_template_kwargs") or {}),
            }
        }

    return dataset.map(add)


def _jsonl(path: Path) -> list[Any]:
    lines = path.read_text(encoding="utf-8").split("\n")  # JSON Lines: "\n" only
    return [json.loads(line) for line in lines if line.strip()]


def _rows(path: Path, tokenizer: Any, *, split: bool) -> list[Any]:
    """A local file's rows; a data-step split's in TRL's conversational form
    (``actuator.data.rows.conversational``) when the tokenizer has a chat template, so the
    model trains on the framing chat, the export and the held-out scorer give it. The test is
    mlx-lm's (``tokenizer.chat_template is not None``, mlx-lm 0.32.2
    ``tokenizer_utils.py:373-376``), so every engine decides alike. A model with no template
    keeps the text form, as does a file the data step did not split (its rows are already in
    the form their author chose)."""
    if not split or tokenizer is None or tokenizer.chat_template is None:
        return _jsonl(path)
    from actuator.data.rows import conversational, validate

    read = validate(path)  # the data step's own reading of its split, which names the shape
    return [conversational(row, read.shape) for row in read.rows]


def dev_dataset_for(recipe: ApplianceRecipe, tokenizer: Any = None) -> Any:
    """The development rows the data step held out beside ``transform.dataset``
    (``actuator.data.rows.split_parts``), which ``training.select_best`` evaluates each
    epoch's checkpoint on, in the form the training rows take (:func:`_rows`, :func:`_dataset`,
    :func:`_thinking`, :func:`_decoded`).
    A dataset with none is refused before anything is spent (``flows.refuse_before_spending``)."""
    from actuator.data.rows import split_parts

    parts = split_parts(recipe.transform.dataset)
    rows = _rows(parts["dev"], tokenizer, split=True) if parts and "dev" in parts else []
    if not rows:  # pragma: no cover - refused before spending
        raise ActuatorDefect(
            f"training.select_best reached the trainer with no development rows beside "
            f"{recipe.transform.dataset}; flows.refuse_before_spending refuses that first"
        )
    return _decoded(_thinking(recipe, _dataset(rows)))


def appliance_device(recipe: ApplianceRecipe) -> str:
    """The one device a run trains on (and, without an ``evaluation:`` profile, both
    measurements are scored on; a profile names its own).

    The declared device lane's (``training.device``, or ``sft.device``, also accepted, as
    ``ApplianceRecipe.trainer_settings`` resolves them) when the recipe declares one;
    otherwise CUDA when present, else the
    CPU. MPS is the declared lane (``training: {device: mps, dtype: float32}``), not a
    default: the appliance's default precision does not reproduce on MPS.
    The ``mlx`` engine trains outside torch and takes
    no device lane (the schema refuses one beside it), so its measurements run on this
    Mac's GPU when torch sees it, else on the CPU; the precision they are scored in is the
    measurement's own (``flows._scoring_numerics``), not decided here.
    """
    import torch

    settings = recipe.trainer_settings
    if settings.device is not None:
        return settings.device
    if settings.engine == "mlx":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def launched_processes(recipe: ApplianceRecipe) -> tuple[int, int]:
    """``(processes, this process's index)`` as accelerate reads the launcher, before any
    model is loaded.

    accelerate's ``PartialState`` is the state the trainer's ``Accelerator`` is built on;
    taken here with the CPU flag :func:`trainer_arguments` gives the trainer and the run's
    ``ddp_timeout`` (``trainer_args.ddp_timeout``, else transformers' default), it joins the
    process group the trainer then uses and sets this process's device, so a model placed on
    ``cuda`` before the trainer exists lands on this rank's card. The state is one shared
    object that takes its arguments only when first made (accelerate 1.14.0
    ``state.py:177-179``), so the trainer's own ``ddp_timeout`` would be ignored if this one
    were not the run's; Axolotl creates it first with the configured timeout for the same
    reason (Axolotl v0.21.0 ``utils/distributed.py:70-81``). A launcher accelerate does not
    recognise leaves it one process; one whose state it cannot complete (no ``MASTER_ADDR``, a
    peer that never joins within the timeout) is refused by name."""
    from datetime import timedelta

    from accelerate import PartialState
    from transformers import TrainingArguments

    from actuator.recipes.flows import FlowError

    try:
        state = PartialState(
            cpu=appliance_device(recipe) == "cpu",
            timeout=timedelta(
                seconds=recipe.trainer_args.get("ddp_timeout", TrainingArguments.ddp_timeout)
            ),
        )
    except (ValueError, RuntimeError) as exc:  # torch's store timeout is a RuntimeError
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise FlowError(
            f"accelerate could not read this launch: {reason}. Run it again as `actuator run "
            f"RECIPE --gpus N`, which starts the processes itself, or on one GPU (leave out "
            f"`--gpus`). Nothing was trained."
        ) from exc
    return int(state.num_processes), int(state.process_index)


def launch_engine() -> str | None:
    """The engine accelerate's launcher chose for this process, ``"FSDP1"``, ``"FSDP2"``,
    ``"DEEPSPEED"`` or ``None``, from its launch flags read by its own parser, before any
    model or trainer exists. accelerate's state takes FSDP only on a GPU distributed type and
    DeepSpeed only off the CPU (``state.py:972``, ``:1008``), and compares the flag with
    ``"true"`` where this parser takes any truthy value: the refusals that read this err
    toward refusing. The FSDP version is read as accelerate's FSDP plugin reads it, the
    launcher's ``FSDP_VERSION`` defaulting to 1 (``utils/dataclasses.py:1820-1821``)."""
    import os

    from accelerate.utils import parse_flag_from_env

    if parse_flag_from_env("ACCELERATE_USE_FSDP"):
        return f"FSDP{int(os.environ.get('FSDP_VERSION', '1'))}"
    if parse_flag_from_env("ACCELERATE_USE_DEEPSPEED"):
        return "DEEPSPEED"
    return None


def fsdp_offloaded() -> bool:
    """Whether this process keeps its parameters in CPU memory under FSDP2 (``--fsdp-offload``),
    from the flag accelerate's launcher exports and its FSDP plugin reads
    (``utils/dataclasses.py:1887``)."""
    from accelerate.utils import parse_flag_from_env

    return launch_engine() == "FSDP2" and parse_flag_from_env("FSDP_OFFLOAD_PARAMS")


def rank0_loading() -> bool:
    """transformers' FSDP rank-0 loading condition, its own ``is_fsdp_enabled``
    (``transformers/distributed/fsdp.py:41-47``): under it every process but each node's
    first loads a model as zeros (``modeling_utils.py:4744-4751``). Its third term is an
    initialised process group, so it is read after :func:`launched_processes`."""
    from transformers.integrations import is_fsdp_enabled

    return is_fsdp_enabled()


def launch_read_back(trainer: Any) -> dict[str, Any]:
    """How the trainer was launched, read off its accelerator: ``world_size`` (the processes
    that trained it) and ``distributed_type`` (accelerate's own name and value: ``NO`` for one
    process, ``MULTI_CPU``, ``MULTI_GPU``, ``FSDP``, ``DEEPSPEED``), with ``fsdp_version`` under
    FSDP. The engine that trained is ``training_engine`` (``readback.read_back``); named
    ``engine``, this value would read ``NO`` on every one-process receipt."""
    accelerator = trainer.accelerator
    out: dict[str, Any] = {
        "world_size": int(accelerator.num_processes),
        "distributed_type": str(accelerator.distributed_type.value),
    }
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if plugin is not None:
        out["fsdp_version"] = int(plugin.fsdp_version)
    return out


def liger_unavailable(model: str, **shared: Any) -> str | None:
    """Why Liger cannot run for ``model`` here, or ``None``: torch sees no CUDA device,
    liger-kernel is not importable (TRL's own check, floor 0.8.2, ``trl/import_utils.py:24``;
    transformers' floor of 0.3.0 would pass an install TRL's DPO and GRPO then refuse), or
    the model's type, read from its config (never its weights), is outside Liger's own
    table, where Liger logs at INFO and patches nothing (liger-kernel 0.8.4
    ``monkey_patch.py:3888-3890``) while a receipt would read the toggle as on. The one
    answer for the run's refusal and for ``actuator train``'s presets. ``shared`` is
    ``model_args``' ``trust_remote_code`` when the recipe gives it, which the config read
    takes as :func:`_tokenizer`'s load does."""
    import torch
    from transformers import AutoConfig
    from trl.import_utils import is_liger_kernel_available

    from actuator.recipes.schema import hub_source

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if not is_liger_kernel_available():
        return "liger-kernel >= 0.8.2 cannot be imported here: pip install 'actuator[cuda]'"
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    source, revision = hub_source(model)
    try:
        model_type = AutoConfig.from_pretrained(source, revision=revision, **shared).model_type
    except OSError as exc:
        return f"the model's config cannot be read here ({exc})"
    if model_type not in MODEL_TYPE_TO_APPLY_LIGER_FN:
        return (
            f"Liger has no kernels for model type {model_type!r} (liger-kernel's "
            f"MODEL_TYPE_TO_APPLY_LIGER_FN), so it would apply nothing while the receipt read "
            f"the toggle as on"
        )
    return None


def padding_free_unavailable(
    *, model: str, engine: str | None = None, **shared: Any
) -> str | None:
    """Why ``training.padding_free`` cannot run here, or ``None``: torch sees no CUDA device,
    or transformers' Hub-kernel loader cannot load :data:`PADDING_FREE_ATTENTION` (kernels
    not installed or outside transformers' window; the kernel not cached while offline,
    where ``docs/usage.md``'s ``LOCAL_KERNELS`` note applies), in the loader's own words. It
    fetches the attention kernel, never the model. The one answer for the run's refusal and
    for ``actuator train``'s presets.

    With ``engine="actuator"``, Actuator's own engine, which never loads the Hub's kernel: the
    attention function's own reason it cannot run here (``fastpath.attention.unavailable``: no
    CUDA device, or a torch without variable-length attention), or a ``model`` it is not built
    for, read from its config with ``shared`` (``model_args``' ``trust_remote_code``;
    ``fastpath.attention_model_problem``, the answer the load takes too). Asked whether or not the
    function is loaded: where it is not (``engine_args.fast_attention: false``, a sharded launch,
    ``fastpath._why_not``), a model it is built for is batched on transformers' own attention and
    mask (``fastpath.attention_implementation``), and any other is not batched padding-free on
    this engine.

    One cause gets its own sentence: Hugging Face telemetry off (``DO_NOT_TRACK=1``) and
    the publisher-trust request refused before it was sent. kernels 0.16.2 then gives the Hub
    client an empty user agent (``kernels/utils.py:887``, ``:926``), the header ends in a space,
    and h11 refuses it (an ``httpx.LocalProtocolError``, which the trust check's ``ValueError``
    carries as its context, ``utils.py:87-93``). kernels 0.18.0 fixes it (kernels issue #926,
    PR #939); transformers 5.15 accepts kernels < 0.17 only (``import_utils.py:154-155``). The
    exception class is the one huggingface_hub re-exports for catching its client's errors
    (``huggingface_hub.utils.httpx``, its utilities reference, "The httpx module")."""
    if engine == "actuator":
        from actuator.adapters.trl.fastpath import attention, attention_model_problem

        why_not = attention.unavailable()
        if why_not is not None:
            return (
                f"padding-free batching on the actuator engine is offered only where Actuator's "
                f"attention function can run, and it cannot run here: {why_not.rstrip('.')}."
            )
        problem = attention_model_problem(model, **shared)
        if problem is not None:
            return (
                f"padding-free batching on the actuator engine is offered only for a model "
                f"Actuator's attention function is built for; {problem}."
            )
        return None
    import torch
    from huggingface_hub import constants
    from huggingface_hub.utils import httpx
    from transformers.integrations.hub_kernels import load_and_register_attn_kernel

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    try:
        load_and_register_attn_kernel(PADDING_FREE_ATTENTION)
    except (ImportError, ValueError) as exc:
        if constants.HF_HUB_DISABLE_TELEMETRY and isinstance(
            exc.__context__, httpx.LocalProtocolError
        ):
            return (
                "padding-free batching needs the Hub's FlashAttention kernel, and with Hugging "
                "Face telemetry off (DO_NOT_TRACK=1, Actuator's default) kernels 0.16 cannot "
                "check that kernel's publisher (kernels issue #926, fixed in kernels 0.18, which "
                "transformers 5.15 does not accept yet). Set DO_NOT_TRACK=0 for the run to turn "
                "telemetry on and let it load; the unsloth engine's own padding-free batching is "
                "unaffected."
            )
        return f"FlashAttention ({PADDING_FREE_ATTENTION}) cannot be loaded here: {exc}"
    return None


def cuda_levers_unavailable(
    *,
    liger: bool,
    bitsandbytes: bool,
    model: str,
    padding_free: bool = False,
    engine: str | None = None,
    **shared: Any,
) -> str | None:
    """Why the CUDA levers ``actuator train``'s flags would write cannot run here, or
    ``None``: for ``bitsandbytes`` (the 4-bit base, the 8-bit optimizer), torch sees no
    CUDA device or bitsandbytes cannot be imported
    (transformers' check); for ``liger``, :func:`liger_unavailable` on ``model`` with
    ``shared``; for ``padding_free``, :func:`padding_free_unavailable` for ``engine`` (the
    recipe's ``training.engine``) on ``model`` with ``shared``. Asked by the CLI, which may not
    import torch; this module loads none at import."""
    import torch
    from transformers.utils import is_bitsandbytes_available

    if bitsandbytes:
        if not torch.cuda.is_available():
            return "torch sees no CUDA device here"
        if not is_bitsandbytes_available():
            return "bitsandbytes cannot be imported here: pip install 'actuator[cuda]'"
    if padding_free:
        why_not = padding_free_unavailable(engine=engine, model=model, **shared)
        if why_not:
            return why_not
    return liger_unavailable(model, **shared) if liger else None


def refuse_unavailable(recipe: ApplianceRecipe) -> None:
    """What this machine or the declared artifacts cannot honour, refused before anything
    is spent (exit 2): a declared device the machine lacks, no C compiler for Triton on CUDA
    (``errors._NO_COMPILER``; a launcher it built before needs none), rows with images where they cannot
    train (:func:`_refuse_image_rows`), a base model transformers cannot read or that is already
    quantized (:func:`_refuse_quantized_base`), conversation rows on a model with no chat
    template (:func:`_refuse_untemplated_conversations`), a container task set that cannot be
    played here or is not the one its split was made from (``environments.task_set_unavailable``),
    a model that cannot play the run's tools or whose tool calls TRL cannot read
    (``environments.tools_unavailable``), a chat template whose new tokens LoRA does not train
    (``methods.template_tokens_problem``), weights vLLM cannot be given
    (``methods.vllm_weights_unavailable``), an engine, a toggle or a
    ``trainer_args`` key that cannot run here or as written (:func:`_refuse_unavailable_levers`),
    a reward model transformers cannot read or has no classifier for (left to its load where the Hub
    cannot be reached), a teacher it cannot read (one it has no class for is refused as it loads),
    and a distillation teacher whose vocabulary is not the student's (token-level KL compares
    coordinates, so a different tokenizer or ``vocab_size`` would compare unrelated tokens).
    Tokenizers, processors, configs and rows, no weights.

    First, the CUDA allocator setting ``training.expandable_segments``
    (:func:`_set_expandable_segments`), before the levers' checks load bitsandbytes and
    attention kernels and before the model loads; then the run's distributed state
    (:func:`launched_processes`, with the run's ``ddp_timeout``), before any check below builds
    an object that makes one at transformers' default: the ``training.optim`` check's
    ``TrainingArguments`` resets accelerate's state and makes its own at 1800 s
    (``training_args.py:1826``, ``:1844-1845``), and the process group keeps the timeout of the
    state that created it (accelerate 1.14.0 ``state.py:221-224``). Axolotl makes the state first
    for the same reason (v0.21.0 ``utils/distributed.py:70-81``)."""
    import torch
    from transformers import AutoConfig

    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.environments import task_set_unavailable, tools_unavailable
    from actuator.adapters.trl.methods import template_tokens_problem, vllm_weights_unavailable
    from actuator.probes.reward import _entries
    from actuator.recipes.flows import FlowError
    from actuator.recipes.schema import hub_source

    if recipe.trainer_settings.expandable_segments is not None:
        _set_expandable_segments(recipe.trainer_settings.expandable_segments)
    launched_processes(recipe)
    present = {"cpu": True, "mps": torch.backends.mps.is_available(),
               "cuda": torch.cuda.is_available()}
    lane = "sft" if recipe.sft is not None else "training"
    for key, device in (
        (f"{lane}.device", recipe.trainer_settings.device),
        ("evaluation.device", getattr(recipe.evaluation, "device", None)),
    ):
        if device is not None and not present[device]:
            raise FlowError(
                f"{key}: {device!r} is not available on this machine; declare a device it "
                f"has. Nothing was run."
            )
    devices = {appliance_device(recipe), getattr(recipe.evaluation, "device", None)}
    compiler = "CC" in os.environ or shutil.which("gcc") or shutil.which("clang")  # Triton's rule
    if "cuda" in devices and not compiler and importlib.util.find_spec("triton") is not None:
        from triton.backends.nvidia.driver import CudaUtils

        CudaUtils()  # raises in Triton's own words, unless the launcher is in its cache
    _refuse_image_rows(recipe)
    _refuse_quantized_base(recipe)
    for entry, _ in _entries(recipe.transform.reward) if recipe.transform.reward else ():
        if entry.startswith("rm:"):  # a reward model, a LoRA adapter's too, as its load reads it
            source, revision = hub_source(entry.removeprefix("rm:").strip())
            try:
                config, _ = model_config(source, revision=revision)
            except OSError as exc:  # as _refuse_quantized_base tells them apart
                if isinstance(exc.__cause__ or exc.__context__, ValueError):
                    raise
                continue
            cls = loaders("reward", config)[0]
            if type(config) not in cls._model_mapping:  # its name (RewardModel) is in no auto_map
                cls.from_pretrained(source, config=config)
    _refuse_untemplated_conversations(recipe)
    problem = (
        task_set_unavailable(recipe)
        or tools_unavailable(recipe)
        or template_tokens_problem(recipe)
        or vllm_weights_unavailable(recipe)
    )
    if problem:
        raise FlowError(f"{problem} Nothing was run.")
    _refuse_unavailable_levers(recipe)
    teacher = recipe.transform.teacher_model
    if recipe.transform.kind != "distill" or teacher is None:
        return
    def vocabulary(
        key: str, tokenizer_id: str, model_id: str, **shared: Any
    ) -> tuple[dict[str, int], int]:
        (tok, tok_rev), (cfg, cfg_rev) = hub_source(tokenizer_id), hub_source(model_id)
        tokenizers = loaders("distill", None)[1]  # text: rows with images are not distilled
        try:  # a typo, or a model not cached while offline: the library's reason, by name
            config = AutoConfig.from_pretrained(cfg, revision=cfg_rev, **shared).get_text_config()
            vocab = tokenizers.from_pretrained(tok, revision=tok_rev, **shared).get_vocab()
        except OSError as exc:
            reason = " ".join(str(exc).split())
            raise FlowError(f"{key}: {model_id!r} cannot be read here ({reason}). Nothing was "
                            f"run.") from None
        return vocab, config.vocab_size

    # The student's loads take model_args' trust_remote_code, as _tokenizer's does; the
    # teacher's do not, since model_args describe the trained model.
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    student = vocabulary("model", recipe.tokenizer or recipe.model, recipe.model, **shared)
    if student != vocabulary("transform.teacher_model", teacher, teacher):
        raise FlowError(
            f"transform.teacher_model: {teacher!r} has a different tokenizer vocabulary or "
            f"vocab_size from the student {recipe.model!r}. Distillation here is token-level "
            f"KL and does not implement cross-tokenizer distillation. Nothing was run."
        )


def _refuse_image_rows(recipe: ApplianceRecipe) -> None:
    """Rows with images (:func:`_images`), refused before anything is spent where they cannot
    train, each in one plain sentence naming the key and the fix, never by TRL's exception after
    the spend: a method other than SFT and a model with no image-text class (the refusals of
    ``loading.loaders``, which every load asks); the unsloth engine, whose loader this engine
    calls is its text one (``FastLanguageModel``, ``unsloth.load``; the mlx engine says so in its
    own check, ``adapters.mlx.mlx_unavailable``); ``training.chat_template``, which TRL's
    ``clone_chat_template`` clones onto a tokenizer, not a processor (``chat_template_utils.py``
    ``clone_chat_template``: ``add_tokens``, ``vocab``); and the four settings TRL's vision path
    refuses (``sft_trainer.py:1060-1082``): packing, padding-free batching, assistant-only loss,
    and truncation that keeps the end, which TRL refuses only where a length is set. Undeclared,
    assistant-only loss stays off for such rows (:func:`_sft`). And the anchor tier
    (``compiled.needs_anchor_tier``), whose probes are text the run's tokenizer encodes, where
    on these rows that tokenizer is the model's processor."""
    if not _images(recipe):
        return
    from actuator.recipes.compile import compile_recipe
    from actuator.recipes.flows import FlowError

    _classes(recipe, images=True)  # loaders' refusals: not SFT, or no image-text class
    if compile_recipe(recipe).needs_anchor_tier:
        raise FlowError(
            "controllers: the anchor tier (a loop on anchor.lambda, and its frozen-probe "
            "sensor) measures the model on its probe pack's prompts encoded as text, and these "
            "rows carry images, which train an image-text model through its processor. Train "
            "these rows without the anchor tier, or train it on rows without images. Nothing "
            "was run."
        )
    settings = recipe.trainer_settings
    if settings.engine == "unsloth":
        raise FlowError(
            "training.engine: unsloth: the unsloth engine loads models with Unsloth's text "
            "loader, and these rows carry images. Train them on Actuator's own engine "
            "(training.engine: actuator) or on trl. Nothing was run."
        )
    if settings.chat_template is not None:
        raise FlowError(
            f"training.chat_template: {settings.chat_template} is cloned onto the model's "
            f"tokenizer, and rows with images are encoded by the model's processor, which TRL "
            f"does not clone a template onto. Remove training.chat_template and train on the "
            f"model's own template. Nothing was run."
        )
    declared = [
        key
        for key, on in (
            ("training.packing", settings.packing),
            ("training.padding_free", settings.padding_free),
            ("training.assistant_only_loss: true", settings.assistant_only_loss is True),
            (
                "trainer_args.truncation_mode: keep_end",
                recipe.trainer_args.get("truncation_mode") == "keep_end"
                and settings.max_length is not None,
            ),
        )
        if on
    ]
    if declared:
        raise FlowError(
            f"{', '.join(declared)}: these rows carry images, and TRL's vision path, which trains "
            f"them, does not take {'this setting' if len(declared) == 1 else 'these settings'}. "
            f"Remove {'it' if len(declared) == 1 else 'them'} from the recipe, or train on rows "
            f"without images. Nothing was run."
        )


def _refuse_quantized_base(recipe: ApplianceRecipe) -> None:
    """A base model whose checkpoint is already quantized (its ``config.json`` carries a
    ``quantization_config``, as a Hub FP8 or GPTQ repository's does), refused before anything is
    spent, whether or not ``quantization:`` is declared, but for the two stored forms Actuator
    trains from: transformers loads such a checkpoint quantized from its own config, and what is
    merged, scored and exported must be a full-precision model, which only those two give. The
    config is read at the pinned revision, as the model's load reads it, never the weights; one
    transformers cannot read as a model's is refused in ``errors.plain_error``'s sentence, whatever
    the engine, since every run measures the untouched model with transformers, and so is one it has
    no class of the run's kind for, by the auto class's own test (``auto_factory.py:355-356``), or
    finds under no such name; one this machine cannot fetch is left to the first load, which names
    why.

    **MXFP4** (a gpt-oss checkpoint's). The actuator and trl engines load it unpacked to full
    precision, transformers' own route and Axolotl's for it (``loading.dequantized``); under
    ``quantization: nf4`` its expert weights are then held in 4 bits as they load
    (:func:`_experts_in_4bit`), since transformers takes no second quantization config beside the
    checkpoint's (5.15.1 ``quantizers/auto.py:251-258``), and its other layers train in 16 bits.
    The unsloth engine trains it in 4 bits, as Unsloth's own gpt-oss notebook loads it
    (``load_in_4bit = True``), so there ``quantization: nf4`` is required: Unsloth's
    documentation names a 16-bit checkpoint of its own for 16-bit LoRA, which Actuator does not
    guess by name. The mlx engine does not load it.

    **bitsandbytes 4-bit** (``loading.stored_in_4bit``, a Hub ``-bnb-4bit`` repository's, which
    Unsloth's notebooks start from): trained as QLoRA trains, a LoRA adapter on its 4-bit layers,
    and merged into the base dequantized by transformers' own route (``loading.full_precision``,
    ``methods.merge_onto_base``), so the export is a full-precision model with no quantization
    config, as Axolotl adopts such a base as it is and merges it. Refused beside it: no ``lora:``
    (4-bit weights do not train themselves); a declared ``quantization: nf4`` its own config
    disagrees with (the checkpoint's own quantization governs, as in Axolotl, and the recipe would
    misstate it); ``training.qat_scheme`` (it trains full-precision weights); the mlx engine; a
    run or a measurement on a device other than CUDA, or without bitsandbytes (transformers' own
    check of its quantizer's environment): the untouched model's measurement is the first load of
    such a checkpoint, before training, so this is where it is refused before anything is spent.
    Every other stored quantization, bitsandbytes 8-bit included, stays refused.

    **``evaluation.vllm`` beside either stored form**, where an lm-eval check runs on it: lm-eval's
    vLLM backend loads the untouched model by its name, and vLLM takes a pre-quantized
    checkpoint's quantization from its config (its documentation at 0.30.0,
    ``docs/features/quantization/bnb.md:22``), so the original would be scored in its stored 4
    bits against a full-precision trained model. Refused, not switched: ``evaluation.vllm`` is the
    user's choice (off by default, ``eval/harness.py:110``); off, the transformers measurement
    scores it in full precision (``loading.dequantized``, ``loading.full_precision``)."""
    from transformers import AutoConfig

    from actuator.adapters.loading import MXFP4, loaders, stored_in_4bit
    from actuator.eval.spec import lm_eval_task
    from actuator.recipes.flows import FlowError
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    try:
        config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    except OSError as exc:  # unreadable here (the network): the load says
        if isinstance(exc.__cause__ or exc.__context__, ValueError):  # no such folder, or no JSON
            raise
        return
    cls = loaders(recipe.transform.kind, config)[0]
    if not (type(config) in cls._model_mapping or cls.__name__ in getattr(config, "auto_map", {})
            or _images(recipe)):  # image rows, read last: their class was asked for above
        cls.from_pretrained(source, config=config)  # it has no class for it: raises, loading nothing
    quantized = getattr(config, "quantization_config", None)
    if not quantized:
        return
    method = quantized.get("quant_method") if isinstance(quantized, dict) else None
    engine = recipe.trainer_settings.engine
    if engine == "mlx" and (method == MXFP4 or stored_in_4bit(config)):
        raise FlowError(
            f"model: {recipe.model} is stored quantized ({method or 'bitsandbytes 4-bit'}), "
            f"which training.engine: mlx does not load. Train it with training.engine: actuator, "
            f"trl or unsloth, on a CUDA machine. Nothing was run."
        )
    stored = "MXFP4" if method == MXFP4 else "bitsandbytes 4-bit" if stored_in_4bit(config) else None
    if (
        stored is not None
        and recipe.evaluation is not None
        and recipe.evaluation.vllm
        and any(lm_eval_task(entry.probe) is not None for entry in recipe.preserve)
    ):
        raise FlowError(
            f"evaluation.vllm: model: {recipe.model} is stored in {stored}, and lm-eval's vLLM "
            f"backend loads it as it is stored, so the original would be scored in 4 bits "
            f"against a full-precision trained model. Switch evaluation.vllm off: the "
            f"transformers measurement scores it in full precision. Nothing was run."
        )
    if method == MXFP4:
        if engine == "unsloth" and recipe.quantization is None:
            raise FlowError(
                f"model: {recipe.model} is stored in MXFP4, which training.engine: unsloth trains "
                f"in 4 bits, as Unsloth's own notebook loads it. Add quantization: nf4, or train "
                f"it in 16 bits with training.engine: actuator or trl. Nothing was run."
            )
        return
    if stored_in_4bit(config):
        # BitsAndBytesConfig's own default type, where the stored config names none
        stored_type = (
            quantized.get("bnb_4bit_quant_type", "fp4")
            if isinstance(quantized, dict)
            else getattr(quantized, "bnb_4bit_quant_type", "fp4")
        )
        scheme = recipe.trainer_settings.qat_scheme
        problem = None
        if recipe.lora is None:
            problem = (
                "lora: a model stored in 4 bits trains a LoRA adapter on its 4-bit layers, and "
                "this recipe trains no adapter. Add lora: {}"
            )
        elif recipe.quantization is not None and recipe.quantization != stored_type:
            problem = (
                f"quantization: {recipe.quantization}: the checkpoint's own 4-bit quantization "
                f"is {stored_type}, and it governs. Remove quantization: {recipe.quantization}"
            )
        elif scheme is not None:
            problem = (
                f"training.qat_scheme: {scheme} trains full-precision weights against a "
                f"quantization, and this checkpoint is stored in 4 bits. Train the original, "
                f"unquantized model, or remove the QAT scheme"
            )
        else:
            devices = {appliance_device(recipe), getattr(recipe.evaluation, "device", None)}
            elsewhere = sorted(device for device in devices - {None, "cuda"})
            if elsewhere:
                problem = (
                    f"bitsandbytes' 4-bit layers load on CUDA only, and this run trains or "
                    f"measures on {' and '.join(map(repr, elsewhere))}. Run on a CUDA machine, "
                    f"or train the original, unquantized model"
                )
            else:
                from transformers.quantizers import AutoHfQuantizer

                try:  # bitsandbytes installed and able to run here, by transformers' own check
                    AutoHfQuantizer.from_config(_nf4(recipe)).validate_environment(device_map=None)
                except (ImportError, RuntimeError, ValueError) as exc:
                    problem = (
                        f"{str(exc).rstrip('.')}. The cuda extra installs bitsandbytes on "
                        f"Linux: pip install 'actuator[cuda]'"
                    )
        if problem:
            raise FlowError(
                f"{problem}; model: {recipe.model} is stored in bitsandbytes 4-bit. Nothing was "
                f"run."
            )
        return
    how = f"{method} quantization" if method else "a quantization_config in its config.json"
    raise FlowError(
        f"model: {recipe.model} is stored already quantized ({how}), and Actuator merges the "
        f"trained adapter into full-precision weights for the model it checks and exports, "
        f"which a quantized checkpoint cannot give. Train the original, unquantized model, and "
        f"add quantization: nf4 to hold it in 4 bits while it trains. Nothing was run."
    )


def _refuse_untemplated_conversations(recipe: ApplianceRecipe) -> None:
    """Conversation rows on a model whose tokenizer has no chat template
    (:func:`has_chat_template`), refused before anything is spent: their turns have no text
    form, and transformers raises without a template (``tokenization_utils_base.py:3270-3275``),
    first in the reference measurement or the trainer's build, after the spend. Conversation rows
    are TRL's own two tests of the dataset's first row, as the trainer gets it on such a model:
    ``is_conversational`` (``trl/data_utils.py:160-198``: chat and ChatML rows, and the Alpaca,
    Dolly and ShareGPT rows the data step turns into turns) and ``is_conversational_from_value``
    (``:961-998``: ShareGPT's ``from``/``value`` turns, which TRL's SFT turns into turns itself,
    ``sft_trainer.py:1510-1517``). The first row is a local JSON Lines file's, or a Hub dataset's
    through the data step's one Hub loader (``actuator.data.rows.load_hub``, which downloads it
    now, as the trainer would, and refuses a failed read in its own words). Prompt/completion and
    text rows keep their text form there (:func:`_rows`) and need none. A local file that is not
    JSON Lines, and a tokenizer this machine cannot read, are left to the first load."""
    from trl.data_utils import is_conversational, is_conversational_from_value

    from actuator.recipes.flows import FlowError, local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None:
        from actuator.data.rows import load_hub

        hub = load_hub(recipe.transform.dataset)
        first = hub[0] if len(hub) else None
    elif path.is_file():
        try:
            with path.open(encoding="utf-8") as stream:
                first = json.loads(next((line for line in stream if line.strip()), "null"))
        except (OSError, ValueError):
            return
    else:
        return
    if not isinstance(first, dict) or not (
        is_conversational(first) or is_conversational_from_value(first)
    ):
        return
    try:
        if has_chat_template(recipe):
            return
    except (OSError, ValueError):
        return
    raise FlowError(
        f"transform.dataset: the rows are conversations (the turns of a chat), and "
        f"{recipe.tokenizer or recipe.model} has no chat template to lay their turns out with "
        f"(a base model rather than a chat one). Choose an instruct (chat) model, or give the "
        f"rows as prompt and completion or as plain text. Nothing was run.",
        code="no_chat_template",
        facts={"model": recipe.tokenizer or recipe.model},
        remedies=({"choose": "model"}, {"choose": "data"}),
    )


def _refuse_unavailable_levers(recipe: ApplianceRecipe) -> None:
    """The memory and speed toggles, each refused by name with
    its component's own reason where it cannot run: a run that does not train on CUDA, or a
    component that is not installed, or (Liger) a model type its table does not patch, or
    (activation offloading) an installed TRL below 1.14.0, whose offloading corrupts the
    gradients (fixed upstream by TRL PR #7195), checked first since no device
    escapes it (the CUDA refusal would send the user to CUDA). Each check is the
    component's: transformers' own quantizer and optimizer resolution, TRL's Liger check and
    Liger's own model-type table (read from the model's config, never its weights),
    transformers' Hub-kernel loader (which fetches the small attention kernel, never the
    model; on the actuator engine, Actuator's attention function's own check and the model's
    type, read from its config, :func:`padding_free_unavailable`), the installed TRL's version.
    The actuator engine's fast path refuses nothing here: a part that cannot run reports why in
    the receipt and the run trains without it (``fastpath.install``).

    Then the engine and generation choices, each with its own module's answer
    (``unsloth.unsloth_unavailable`` on the recipe, ``methods.vllm_unavailable`` on this
    machine); ``transform.merge_back`` without mergekit installed, which would fail only after
    training; ``trainer_args`` names the method's
    installed TRL config does not have
    (``recipes.compile.trainer_args_problem``, which also refuses the keys the recipe owns:
    the one list of them, ``recipes.compile.OWNED_TRAINER_ARGS``); the other passthroughs:
    ``lora_args`` against PEFT's ``LoraConfig`` (``methods.lora_args_problem``), ``model_args``
    and ``engine_args`` (:func:`passthrough_problem`); ``training.qat_scheme`` where it cannot
    run (:func:`_qat_problem`); ``training.assistant_only_loss: true`` where TRL cannot mask the
    assistant's turns; and
    ``training.lr_scheduler_type`` against transformers' own schedules, beside
    ``training.optim``. What the document alone refuses (an engine's methods, ``select_best``
    on a method that keeps its last step) is the schema's."""
    from actuator.adapters.trl.methods import lora_args_problem
    from actuator.recipes.flows import FlowError

    settings = recipe.trainer_settings
    if settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import unsloth_unavailable

        why_not = unsloth_unavailable(recipe)
        if why_not:
            raise FlowError(f"training.engine: unsloth: {why_not} Nothing was run.")
    if settings.use_vllm:
        from actuator.adapters.trl.methods import vllm_unavailable

        # This machine only: the recipe's own vLLM check (server mode's second GPU) runs in
        # the launching process, before the launcher hides the server's GPU from this one.
        why_not = vllm_unavailable()
        if why_not:
            raise FlowError(f"training.use_vllm: {why_not} Nothing was run.")
    if recipe.transform.merge_back is not None and importlib.util.find_spec("mergekit") is None:
        raise FlowError(
            "transform.merge_back: merging needs the [merge] extra (mergekit is not installed): "
            'pip install "actuator[merge]". Nothing was run.'
        )
    if recipe.trainer_args:
        from dataclasses import fields

        from actuator.recipes.compile import trainer_args_problem

        # The names against the installed config (the recipe tier imports no TRL), and the
        # keys the recipe owns (compile's OWNED_TRAINER_ARGS, the one list of them).
        config = _config_class(recipe)
        problem = trainer_args_problem(
            recipe, {f.name for f in fields(config)}, config=config.__name__
        )
        if problem:
            raise FlowError(f"{problem}. Nothing was run.")
    for problem in (lora_args_problem(recipe), passthrough_problem(recipe), _qat_problem(recipe)):
        if problem:
            raise FlowError(f"{problem.rstrip('.')}. Nothing was run.")
    if settings.assistant_only_loss:
        # Text rows: beside rows with images the setting was refused (_refuse_image_rows).
        tokenizer = _tokenizer(recipe, images=False)
        dataset = load_dataset_for(recipe, tokenizer)  # the rows as the trainer gets them
        _assistant_only_loss(recipe, tokenizer, dataset, refusal="Nothing was run.")
    if settings.activation_offloading:
        from importlib.metadata import version

        from actuator.adapters.trl._seams import _minor_of

        installed = version("trl")
        minor = _minor_of(installed)
        if minor is None or minor < (1, 14):
            raise FlowError(
                f"training.activation_offloading: TRL {installed}'s activation offloading "
                f"corrupts the gradients. Its OffloadActivations "
                f"(trl/models/activation_offloading.py) copies a saved tensor that is a view on "
                f"a second CUDA stream and frees the copy while the backward pass may still "
                f"read it (with TRL's default chunked loss, every loss chunk after the first), "
                f"a stream race TRL fixed in 1.14.0 (huggingface/trl PR #7195). "
                f"Switch it off; TRL 1.14.0 "
                f"or later admits it. Nothing was run."
            )
    cuda_only = [
        name
        for name, on in (
            ("quantization: nf4", recipe.quantization is not None),
            ("training.use_liger_kernel", settings.use_liger_kernel),
            ("training.padding_free", settings.padding_free),
            ("training.activation_offloading", settings.activation_offloading),
            ("training.expandable_segments", settings.expandable_segments),
        )
        if on
    ]
    device = appliance_device(recipe)
    if cuda_only and device != "cuda":
        raise FlowError(
            f"{', '.join(cuda_only)}: CUDA only (bitsandbytes' 4-bit layers, Liger's Triton "
            f"kernels, FlashAttention, TRL's offloading streams, the CUDA allocator's "
            f"expandable segments), and this run trains on {device!r}. Switch it off, or run "
            f"on a CUDA machine. Nothing was run."
        )
    extra = "The cuda extra installs it on Linux: pip install 'actuator[cuda]'."
    if recipe.quantization is not None:
        from transformers.quantizers import AutoHfQuantizer

        try:
            AutoHfQuantizer.from_config(_nf4(recipe)).validate_environment(device_map=None)
        except (ImportError, RuntimeError, ValueError) as exc:
            raise FlowError(f"quantization: nf4: {exc} {extra} Nothing was run.") from None
    # The model's config reads take model_args' trust_remote_code, as _tokenizer's load does.
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if settings.use_liger_kernel:
        why_not = liger_unavailable(recipe.model, **shared)
        if why_not:
            raise FlowError(
                f"training.use_liger_kernel: {why_not}. Switch it off, or run where it can. "
                f"Nothing was run."
            )
    if settings.padding_free and settings.engine != "unsloth":  # Unsloth brings its attention
        why_not = padding_free_unavailable(engine=settings.engine, model=recipe.model, **shared)
        if why_not:
            raise FlowError(f"training.padding_free: {why_not} Nothing was run.")
    if settings.optim is not None:
        from transformers import Trainer, TrainingArguments

        try:  # an unknown name is refused with transformers' list of valid ones; a known
            # one is resolved as the trainer will, to its missing package or setting
            Trainer.get_optimizer_cls_and_kwargs(
                TrainingArguments(optim=settings.optim, report_to=[])
            )
        except (ImportError, ValueError) as exc:
            raise FlowError(f"training.optim: {exc} Nothing was run.") from None
    if settings.lr_scheduler_type is not None:
        from transformers import SchedulerType

        names = [schedule.value for schedule in SchedulerType]  # trainer_utils.py:561
        if settings.lr_scheduler_type not in names:
            raise FlowError(
                f"training.lr_scheduler_type: {settings.lr_scheduler_type!r} is not a schedule "
                f"transformers has; it has {', '.join(names)}. Nothing was run."
            )


_CONFIGS = {
    "sft": ("trl", "SFTConfig"),
    "distill": ("trl", "SFTConfig"),
    "dpo": ("trl", "DPOConfig"),
    "kto": ("trl", "KTOConfig"),
    "orpo": ("trl.experimental.orpo", "ORPOConfig"),
    "grpo": ("trl", "GRPOConfig"),
    "reward": ("trl", "RewardConfig"),
}
"""The TRL config class each method's trainer is built with (the off-policy distillation tier's
is ``SFTConfig``; on-policy distillation's is ``DistillationConfig``, :func:`_config_class`)."""


def _config_class(recipe: ApplianceRecipe) -> Any:
    import importlib

    kind = recipe.transform.kind
    on_policy = kind == "distill" and recipe.trainer_settings.distill_on_policy
    module, name = ("trl", "DistillationConfig") if on_policy else _CONFIGS[kind]
    return getattr(importlib.import_module(module), name)


def _config_fields(recipe: ApplianceRecipe) -> set[str]:
    from dataclasses import fields

    return {f.name for f in fields(_config_class(recipe))}


def passthrough_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``model_args`` or ``engine_args`` cannot be passed as written, or ``None``;
    ``lora_args`` is ``methods.lora_args_problem``'s.

    ``model_args`` go to the model's ``from_pretrained`` as TRL's ``model_init_kwargs`` do
    (TRL 1.14.2 ``trainer/utils.py`` ``create_model_from_path``, ``**model_init_kwargs``),
    every one of this run's loads of the model (:func:`_model_options`). transformers takes
    nearly all of them through ``**kwargs`` (``modeling_utils.py:4101-4127``, then the config's
    own fields), so, as in TRL, only the keys Actuator passes itself are refused, by name, with
    the recipe key that sets each (:func:`_owned_loading`). ``engine_args`` are Unsloth's
    loader's on the unsloth engine (``unsloth.engine_args_problem``: the engine, a key also in
    ``lora_args`` or ``model_args``, PEFT's module-selecting keys, which belong in ``lora_args``, a
    key the engine passes, a name the loader does not take)
    and the fast path's switches on the actuator engine, which the recipe's schema checks."""
    from actuator.adapters.trl.unsloth import engine_args_problem

    owned = _owned_loading(recipe)
    problems = [
        f"model_args.{key}: set by {owned[key]}; set it there (each setting has one home in a "
        f"recipe)"
        for key in recipe.model_args
        if key in owned
    ]
    problem = engine_args_problem(recipe)
    if problem:
        problems.append(problem)
    return "; ".join(problems) or None


def _owned_loading(recipe: ApplianceRecipe) -> dict[str, str]:
    """The ``from_pretrained`` keys Actuator passes for this recipe, each with the recipe key that
    decides it: the pinned revision, the precision, the 4-bit base and the placement always (the
    homes the recipe gives them, whether or not this run passes them); the attention, which on
    the actuator engine ``engine_args.fast_attention`` decides while it is on (Actuator's own for
    the model types it is built for, else transformers' default), as the recipe's schema has it,
    and elsewhere FlashAttention under ``training.padding_free``; one score per row for a reward
    model; and on the unsloth engine every argument the engine passes to Unsloth's loader."""
    owned = {
        "revision": "model: (owner/repo@revision)",
        "dtype": "training.dtype",
        "torch_dtype": "training.dtype",
        "quantization_config": "quantization:",
        "device_map": "Actuator, which places the model on the device it trains on",
    }
    if recipe.trainer_settings.engine == "actuator":
        if recipe.engine_args.get("fast_attention", True):
            owned["attn_implementation"] = (
                "engine_args.fast_attention (Actuator's attention where it applies; set it to "
                "false to choose another)"
            )
    elif recipe.trainer_settings.padding_free:
        owned["attn_implementation"] = "training.padding_free (FlashAttention 2)"
    if recipe.transform.kind == "reward":  # methods.model_class loads one score per row
        owned["num_labels"] = "transform.kind: reward (one score per row)"
    if recipe.trainer_settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import _arguments

        loading, _adapting = _arguments(recipe)
        owned.update({key: "the unsloth engine's loader" for key in loading if key not in owned})
    return owned


QAT_SCHEMES = (
    "int4",
    "int8",
    "fp8-int4",
    "fp8-fp8",
    "int8-int4",
    "phone-deployment",
    "nvfp4",
    "mxfp8",
    "cactus",
)
"""``training.qat_scheme``: Unsloth's names, the one vocabulary on the actuator, trl and unsloth
engines (the mlx engine refuses the setting), every scheme unsloth 2026.10.8's QAT builds
(``phone-deployment`` is its name for ``int8-int4``)."""

_QAT_ON_TRL = {"int4": 128, "int8": None, "fp8-int4": 128, "fp8-fp8": None}
"""The schemes the TRL engine builds itself, each with the group size its linear layers'
``in_features`` must divide (``None``: every linear layer), as Unsloth builds each (one torchao
base config on the linear layers). The rest quantize
embeddings or untie them (``int8-int4``, ``cactus``) or need Blackwell's tensor cores
(``nvfp4``, ``mxfp8``), and train on the unsloth engine."""


def _qat_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``training.qat_scheme`` cannot run, or ``None``: a name outside Unsloth's vocabulary
    (:data:`QAT_SCHEMES`); a 4-bit base (QAT simulates the target quantization on full-precision
    weights, and bitsandbytes' 4-bit layers hold none, while torchao would take them for linear
    layers); a scheme the TRL engine does not build (:data:`_QAT_ON_TRL`); torchao not
    installed (unsloth_zoo requires it, so the unsloth engine has it)."""
    scheme = recipe.trainer_settings.qat_scheme
    if scheme is None:
        return None
    if scheme not in QAT_SCHEMES:
        return f"training.qat_scheme: {scheme!r} is not a scheme; the schemes are " + ", ".join(
            QAT_SCHEMES
        )
    if recipe.quantization is not None:
        return (
            f"training.qat_scheme: {scheme} trains the model against the quantization it will be "
            f"served in, on full-precision weights, and quantization: nf4 holds the base in 4 "
            f"bits already. Drop quantization: nf4, or drop the QAT scheme"
        )
    engine = recipe.trainer_settings.engine or "trl"
    if engine != "unsloth" and scheme not in _QAT_ON_TRL:
        this = "the TRL engine" if engine == "trl" else f"the {engine} engine"
        return (
            f"training.qat_scheme: {scheme} runs on the unsloth engine (training.engine: "
            f"unsloth); {this} builds {', '.join(_QAT_ON_TRL)}"
        )
    if importlib.util.find_spec("torchao") is None:
        return (
            "training.qat_scheme: quantization-aware training needs torchao, which is not "
            "installed here. The cuda extra installs it on Linux x86_64: "
            "pip install 'actuator[cuda]'"
        )
    return None


def _qat_prepare(model: Any, scheme: str) -> None:
    """torchao's QAT prepare step on the TRL engine (torchao 0.18.0
    ``quantization/qat/api.py:43-72``): each linear layer of the frozen base (before the LoRA
    adapter is applied, so the adapter trains at full precision, as Unsloth's QAT leaves it)
    computes with its weights fake-quantized
    in the scheme's base config, the configs Unsloth builds for the same names
    (:data:`_QAT_ON_TRL`). Tied weights stay tied: the swapped layer keeps the same parameter
    (``qat/linear.py:134-155``)."""
    import torch
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8DynamicActivationInt4WeightConfig,
        Int4WeightOnlyConfig,
        IntxWeightOnlyConfig,
        PerRow,
        quantize_,
    )
    from torchao.quantization.granularity import PerAxis
    from torchao.quantization.qat import QATConfig

    base = {
        "int4": lambda: Int4WeightOnlyConfig(group_size=128),
        "int8": lambda: IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
        "fp8-int4": lambda: Float8DynamicActivationInt4WeightConfig(),
        "fp8-fp8": lambda: Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
    }[scheme]()
    group = _QAT_ON_TRL[scheme]

    def linear(module: Any, _name: str) -> bool:
        return isinstance(module, torch.nn.Linear) and (
            group is None or module.in_features % group == 0
        )

    quantize_(model, QATConfig(base, step="prepare"), filter_fn=linear)


def _qat_convert() -> Any:
    """torchao's QAT convert step when training ends, on the trl, actuator and unsloth engines:
    every fake-quantized layer
    back to the plain layer with its trained weights (``QATConfig(step="convert")`` with no base
    config swaps the modules and quantizes nothing, torchao 0.18.0 ``qat/api.py:280-306``), so
    the merge, the scored export and the gate see an ordinary model. Quantizing it in the
    scheme is the export's step."""
    from transformers import TrainerCallback

    class _QATConvert(TrainerCallback):
        def on_train_end(self, args, state, control, model=None, **kwargs):
            from torchao.quantization import quantize_
            from torchao.quantization.qat import QATConfig

            quantize_(model, QATConfig(step="convert"))
            return control

    return _QATConvert()


def _loaded_router_config(model: Any) -> Callable[[Any], None]:
    """Reads the router settings ``model``'s config was loaded with, before any trainer is built on
    it, and returns what keeps them on that trainer, on every engine: a generation on the live
    model while it trains, and every whole-model export (the one-process merge, a full fine-tune's,
    ``gather_sharded``), see the switch as the checkpoint gave it. The merge in its own process
    loads its base fresh, with the same values.

    TRL 1.14.2's SFT trainer, and every trainer built on it, writes its load-balancing switch and
    coefficient onto the live model's text config at init (``sft_trainer.py:1440-1445``):
    ``output_router_logits`` True wherever the coefficient is not zero. A forward that is given no
    switch reads the config's, so ``generate`` then computes the load-balancing loss against a
    cached attention mask of another length and fails. TRL's own fix, from v1.18.0 (pull request
    8103), leaves both as loaded. At the pin:

    - **The switch, where TRL turned it on, goes off again once the trainer is built.** Training
      does not read it: TRL asks for router logits on each training and evaluation forward
      (``:1809-1810``; ``fastpath.step`` in the actuator engine's), and a forward's argument wins
      over the config, in transformers' forwards and in TRL's chunked one (``:296-297``). Where
      TRL turned it *off* (a coefficient of 0 the user typed, on a checkpoint that has it on) it
      stays off while the run trains: no forward is then given the argument, and transformers'
      own loss would add the checkpoint's coefficient.
    - **The coefficient stays TRL's while the run trains**, because the chunked loss reads it off
      the config (``:363``), so a ``trainer_args.router_aux_loss_coef`` the user typed trains as
      typed.
    - **Both are put back when training ends**, before any export is written.

    Only the keys the config has are kept."""
    from transformers import TrainerCallback

    text = model.config.get_text_config()
    switch = "output_router_logits"
    loaded = {k: getattr(text, k) for k in (switch, "router_aux_loss_coef") if hasattr(text, k)}

    class _LoadedRouterConfig(TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            for key, value in loaded.items():
                setattr(text, key, value)
            return control

    def keep(trainer: Any) -> None:
        if switch in loaded and not loaded[switch]:
            setattr(text, switch, loaded[switch])
        trainer.add_callback(_LoadedRouterConfig())

    return keep


_ALLOCATOR_VARIABLES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
"""The allocator variables PyTorch 2.13 reads, in its order: it parses the first one set and
ignores the rest (``c10/core/AllocatorConfig.cpp:42-58``; the header's comment calling the
first "lower priority", ``AllocatorConfig.h:157-159``, is not what the code does)."""


def expandable_segments_on() -> bool:
    """Whether the allocator in force in this process uses expandable segments: PyTorch's own
    record of the settings it parsed (``torch._C._accelerator_getAllocatorSettings``,
    ``c10/core/AllocatorConfig.h:240-243,376-378``), whose last ``expandable_segments`` entry
    wins, as in its parser (``AllocatorConfig.cpp:265-339``). A setting written after the
    allocator started, and so never applied, reads as what it is."""
    import torch

    asked = [
        s.replace(" ", "")
        for s in torch._C._accelerator_getAllocatorSettings().split(",")
        if s.strip().startswith("expandable_segments")
    ]
    return bool(asked) and asked[-1] == "expandable_segments:True"


def _set_expandable_segments(on: bool) -> None:
    """``training.expandable_segments`` into ``PYTORCH_CUDA_ALLOC_CONF``:
    the variable PyTorch 2.13 reads first (:data:`_ALLOCATOR_VARIABLES`) and the one vLLM
    0.30's sleep-mode pool inspects (``vllm/device_allocator/cumem.py:376-382``), merged with
    the settings in force (the first of those variables that is set), so each other setting
    holds. A process inherits it: the unsloth engine's, which Unsloth's import moves into
    ``PYTORCH_ALLOC_CONF`` (unsloth_zoo 2026.10.8), and the launched
    and measurement processes.

    PyTorch fixes its settings when CUDA starts: its lazy initialisation builds each device's
    allocator (``aten/src/ATen/cuda/detail/CUDAHooks.cpp:86-90``,
    ``c10/cuda/CUDACachingAllocator.cpp:4578-4584``), whose constructor reads the
    configuration (``:1551-1561``). ``actuator train`` starts CUDA before this runs (the
    FlashAttention kernel's architecture check asks the device's capability, kernels 0.16.2
    ``archs.py:85-87``), as does Unsloth's import, so where CUDA has started the same settings
    are applied in place through PyTorch's own setter (``torch/cuda/memory.py:1191-1197`` names
    it), as vLLM switches expandable segments while it runs; nothing is allocated yet."""
    import torch

    current = next((os.environ[name] for name in _ALLOCATOR_VARIABLES if name in os.environ), "")
    kept = [s for s in current.split(",") if s.strip() and not s.strip().startswith("expandable")]
    value = ",".join([*kept, f"expandable_segments:{on}"])
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = value
    if torch.cuda.is_initialized():
        torch._C._accelerator_setAllocatorSettings(value)


def _nf4(recipe: ApplianceRecipe) -> Any:
    """transformers' ``BitsAndBytesConfig`` for ``quantization: nf4``: the object TRL's QLoRA
    example builds (4-bit NormalFloat, double quantization), computing in the declared
    ``training.dtype`` (or ``sft.dtype``), else bfloat16. Under FSDP the 4-bit weights are
    stored in that dtype: accelerate 1.14 leaves bitsandbytes' default ``uint8`` storage out
    of the shards ("Default uint8 quant_storage cannot survive fully_shard's DTensor
    conversion", ``utils/fsdp_utils.py:691-704``), so each process would hold the whole base."""
    import torch
    from transformers import BitsAndBytesConfig
    from transformers.integrations import is_fsdp_enabled

    dtype = recipe.trainer_settings.dtype
    compute = getattr(torch, dtype) if dtype is not None else torch.bfloat16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute,
        **({"bnb_4bit_quant_storage": compute} if is_fsdp_enabled() else {}),
    )


def _model_options(recipe: ApplianceRecipe) -> dict[str, Any]:
    """``from_pretrained``'s dtype for the run's weights: ``training.dtype`` (or ``sft.dtype``,
    also accepted) when declared; else
    float32 when the run trains full weights (no ``lora:``, so no ``quantization:``), TRL's
    own default for a model it loads (``trl/trainer/utils.py:1292``), the master copy its
    bf16 autocast computes from (``base_config.py:105``): in the checkpoint's bf16 an update
    below half a weight's ulp is rounded away; else the checkpoint's own (PEFT
    keeps a LoRA adapter in float32; TRL casts a QLoRA adapter to bfloat16,
    ``sft_trainer.py:1162-1169``). One rule for the model trained, a full-weight
    run's frozen reference (DPO, KTO) and the 16-bit base a 4-bit or sharded LoRA run's adapter
    is merged into (``methods.merge_onto_base``, in a process of its own, which
    ``flows.after_training`` hands this rule's LoRA case: the declared dtype, else the
    checkpoint's own).

    With them, ``model_args``: every load of the model is the same model, so a RoPE scaling, an
    attention or remote code the trained model loads with, its reference and its merge base
    load with too. A key Actuator sets wins over ``model_args``, which
    :func:`passthrough_problem` refuses before anything is spent."""
    import torch

    options: dict[str, Any] = dict(recipe.model_args)
    dtype = recipe.trainer_settings.dtype
    if dtype is not None:
        options["dtype"] = getattr(torch, dtype)
    elif recipe.lora is None:
        options["dtype"] = torch.float32
    return options


def _dequantized(recipe: ApplianceRecipe) -> dict[str, Any]:
    """``loading.dequantized`` for the run's model: the option that loads a checkpoint stored in
    MXFP4 unpacked to full precision, empty for any other, its configuration read at the pinned
    revision (with ``model_args``' ``trust_remote_code``, as the model's load takes it). Passed
    beside :func:`_model_options` by every load of the run's original checkpoint: the model
    trained (:func:`_load_model`), a full-weight run's frozen reference (:func:`_dpo`,
    ``methods.build_method_trainer``'s KTO); the merge's base reads it off the base's own
    configuration (``methods.merge_onto_base``). Not by :func:`gather_sharded`, whose folder was
    written from the loaded, full-precision model."""
    from transformers import AutoConfig

    from actuator.adapters.loading import dequantized
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    return dequantized(AutoConfig.from_pretrained(source, revision=revision, **shared))


def _stored_4bit(recipe: ApplianceRecipe) -> bool:
    """``loading.stored_in_4bit`` for the run's model, its configuration read at the pinned
    revision as :func:`_dequantized` reads it: its base trains held in 4 bits whether or not
    ``quantization:`` is declared. ``False`` where the configuration cannot be read here (the
    network, remote code), which the model's load then names."""
    from transformers import AutoConfig

    from actuator.adapters.loading import stored_in_4bit
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    try:
        return stored_in_4bit(AutoConfig.from_pretrained(source, revision=revision, **shared))
    except (OSError, ValueError):
        return False


def _expert(name: str, tensor: Any) -> bool:
    """Whether the parameter ``name`` is a mixture-of-experts model's expert weight that
    bitsandbytes' loader leaves in 16 bits: three or more dimensions (transformers 5 holds each
    layer's experts as one stacked parameter, ``models/gpt_oss/modeling_gpt_oss.py:75-78``, and
    likewise in every fused-expert model's own file), where bitsandbytes replaces only
    ``nn.Linear`` and ``Conv1D`` (``integrations/bitsandbytes.py:189``), on a module whose path
    names its experts, transformers' convention (``mlp.experts``). Axolotl's rule for the same
    pass; the shape and the module decide, never the model's name. A value that is no tensor
    (a module's extra state, which transformers' loader sets too) is not one."""
    return "expert" in name.lower() and getattr(tensor, "ndim", 0) >= 3


@contextlib.contextmanager
def _experts_in_4bit() -> Iterator[None]:
    """For the load inside it, every expert parameter (:func:`_expert`) held in 4-bit NF4 from
    the moment transformers sets it, and dequantized where it is used: Axolotl's
    ``quantize_moe_experts`` method (its ``docs/expert_quantization.qmd``), on bitsandbytes' own
    component for it. transformers holds those parameters in 16 bits whatever its quantization
    config says, so ``quantization: nf4`` alone leaves most of such a model's weights in 16 bits.

    transformers' loader sets each loaded tensor on its module one at a time, after any
    conversion (a checkpoint stored in MXFP4 arrives already unpacked, transformers 5.15.1
    ``quantizers/quantizer_mxfp4.py:289-303``, ``integrations/mxfp4.py:101-124``), through
    ``core_model_loading.set_param_for_module`` (``core_model_loading.py:1712-1737``). For this
    load that function is wrapped: once the tensor is set, an expert parameter is replaced by
    bitsandbytes' ``replace_parameter_4bit`` (0.50.2 ``nn/parametrize.py:62-126``: NF4 with the
    statistics compressed, as :func:`_nf4` sets ``bnb_4bit_use_double_quant``; the module reads
    the dequantized weight through a parametrization, cached for the module's own forward), and
    the 16-bit tensor's storage is freed at once, so no more than one expert parameter is held in
    16 bits at a time. transformers' allocator warmup (``modeling_utils.py:4426-4428``,
    ``:5017``) reserves every parameter's loaded size on the GPU before any loads, counting an
    expert parameter at 16 bits (``quantizer_bnb_4bit.py:83-89``, ``quantizers/base.py:123-124``),
    which would hold the whole 16-bit size as reserved memory; for a model with expert parameters
    it is skipped, as Axolotl skips it, and a model with none is warmed up as transformers does
    it. Both functions are checked at the pin (``_seams.load_hooks``) and put back when the load
    ends.

    The adapter stays on the linear layers (the experts are not adapted), the merge folds it into
    the 16-bit checkpoint (``methods.merge_onto_base``), and the receipt counts the expert
    parameters held (:func:`experts_held`). Not under FSDP2 (:func:`_load_model`)."""
    import torch
    import transformers.core_model_loading as core_loading
    import transformers.modeling_utils as modeling
    from bitsandbytes.nn.parametrize import replace_parameter_4bit

    from actuator.adapters.trl._seams import load_hooks

    set_param, warmup = load_hooks()

    def held(model: Any, target_name: str, param_value: Any, *args: Any, **kwargs: Any) -> None:
        set_param(model, target_name, param_value, *args, **kwargs)
        if not _expert(target_name, param_value):
            return
        path, _, name = target_name.rpartition(".")
        replace_parameter_4bit(
            model.get_submodule(path) if path else model,
            name,
            compress_statistics=True,
            quant_type="nf4",
        )
        param_value.data = torch.empty(0, device="cpu")  # the 16-bit storage, freed now
        torch.cuda.empty_cache()

    def warm(model: Any, *args: Any, **kwargs: Any) -> None:
        if not any(_expert(name, value) for name, value in model.named_parameters()):
            warmup(model, *args, **kwargs)

    core_loading.set_param_for_module, modeling.caching_allocator_warmup = held, warm
    try:
        yield
    finally:
        core_loading.set_param_for_module, modeling.caching_allocator_warmup = set_param, warmup


def experts_held(model: Any) -> tuple[int, int]:
    """``(expert parameters held in 4 bits, expert parameters)`` on the loaded ``model``, counted
    on its modules: one held by :func:`_experts_in_4bit` is a parametrization of bitsandbytes'
    ``Bnb4bitParametrization`` on an expert's name, one that is not is a plain parameter
    :func:`_expert` takes. ``(0, 0)`` for a model with no expert parameters; held is 0 where
    bitsandbytes is not installed, since nothing can then be held."""
    try:
        from bitsandbytes.nn.parametrize import Bnb4bitParametrization

        holding: tuple[type, ...] = (Bnb4bitParametrization,)
    except ImportError:
        holding = ()
    held = total = 0
    for path, module in model.named_modules():
        parametrized = getattr(module, "parametrizations", None) or {}
        for name, steps in parametrized.items():
            if "expert" in f"{path}.{name}".lower() and any(
                isinstance(step, holding) for step in steps
            ):
                held += 1
                total += 1
        for name, value in module.named_parameters(recurse=False):
            if _expert(f"{path}.{name}", value):
                total += 1
    return held, total


def build_trainer(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    *,
    steps: int | None = None,
    anchor_lambda_override: float | None = None,
    distill_weight_override: float | None = None,
    run_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Return ``(trainer, tokenizer)`` for this recipe's transform.

    ``steps`` overrides the recipe's budget, for the WARM window. It is passed
    rather than left to the contract's own budget reconciliation because that
    reconciliation is *loud* by design (``host.py``: "the recipe's StepBudget
    overrides this trainer's max_steps"), and a warning the flow itself provoked
    would train an operator to ignore the one that matters.

    ``anchor_lambda_override`` and ``distill_weight_override`` are WARM-only
    internal seams. The reference measurement observes the plant with a controlled
    preservation term held at zero even when the steered run's declared lower bound is
    positive; a fixed (uncontrolled) distillation weight stays as declared. Ordinary callers
    leave them unset and therefore start from the compiled physical KnobSpecs.

    ``run_dir`` is the run directory, given to the process that writes the run's record.
    With it the run keeps its checkpoints in
    ``<run>/checkpoints/`` under ``training.save_steps`` (:func:`_output_dir`, one folder for
    every process of a launch), stops and keeps its model when ``<run>/stop`` appears
    (``progress.StopFileCallback``, which every process of a launch reads), and writes TRL's
    sampled completions to ``<run>/completions.jsonl`` (``progress.CompletionsCallback``).
    Without it the trainer works in a scratch directory that lives as long as the trainer, or
    until :func:`discard_scratch`; one that fails or is stopped while it is built removes it
    before the exception leaves.

    **Rows with images** (:func:`_images`) load the model as an image-text model with its
    processor (``loading.loaders``), and the processor is what this returns as the tokenizer: the
    run's export saves it beside the weights by its own ``save_pretrained``, so the export loads
    again with the same classes (``loading.holds_processor``). **A container task set**
    (``transform.environment: harbor:...``) loads no rows here: its tasks become the dataset where
    GRPO's trainer is built (``methods.build_method_trainer``).

    **The engine** (``training.engine``): ``unsloth`` loads the model through Unsloth with
    its LoRA adapter already applied (:func:`actuator.adapters.trl.unsloth.load`), and the
    method's TRL trainer gets it with no ``peft_config`` (``methods.peft_config_for`` answers
    ``None`` there), the route TRL documents; undeclared or ``trl``, transformers loads it
    (:func:`_load_model`) and TRL applies the adapter. ``actuator``, Actuator's own engine, loads
    and builds as ``trl`` does, with Actuator's attention as the model's attention where it is
    installed (:func:`_load_model`) and SFT's two differences (:func:`_sft`), and once the
    method's trainer exists installs the fast path on it (``fastpath.install``, which stamps
    each part's report as ``actuator_fast_path``); Unsloth is never imported on it. The
    tokenizer is the same on every engine, so each tokenizes the rows alike, and
    ``training.chat_template`` is cloned onto it and the model at the load on each.
    ``training.qat_scheme`` fake-quantizes the frozen base while it
    trains (Unsloth's ``qat_scheme``, or :func:`_qat_prepare`), and the fake quantization is
    taken off when training ends (:func:`_qat_convert`).

    **The method** (``transform.kind``): SFT, DPO and the off-policy distillation tier are
    built here; KTO, ORPO, GRPO, reward models and on-policy distillation
    (``training.distill_on_policy``) by ``methods.build_method_trainer``, with the
    development rows when ``training.select_best`` keeps the best
    checkpoint, and ``training.early_stopping_patience`` adds transformers'
    ``EarlyStoppingCallback`` (``trainer_callback.py:711-770``), which stops when the
    development score has not improved for that many evaluations; ``max_steps`` stays the one
    budget, and the receipt records the step it stopped at (``readback.read_back``).

    What the receipt reads back and no trainer object holds is stamped on the trainer: the
    engine, the ``trainer_args`` keys, the ``lora_args`` keys, the ``model_args`` and
    ``engine_args`` passed, the QAT scheme, the chat template, the thinking switch, and
    ``train()``'s arguments (``actuator_train_kwargs``, :func:`train_kwargs`, which
    ``host.TRLHost.advance`` passes on the attached path).

    ``run.seed`` seeds the process first (transformers' ``set_seed``), so the adapter's
    initial weights follow it: TRL 1.14.2 applies ``peft_config`` (``sft_trainer.py:1136``,
    ``dpo_trainer.py:652``, ``grpo_trainer.py:460``) before the ``Trainer.__init__`` that
    seeds (``:1378``, ``:882``, ``:960``; transformers 5.15 ``trainer.py:408``).
    """
    from peft import PeftModel, get_peft_model
    from transformers import EarlyStoppingCallback, PrinterCallback, set_seed

    from actuator.adapters.trl.environments import trains_on_tasks
    from actuator.adapters.trl.progress import (
        COMPLETIONS_FILE,
        STOP_FILE,
        CompletionsCallback,
        StopFileCallback,
    )

    set_seed(recipe.run.seed)
    settings = recipe.trainer_settings
    engine = settings.engine or "trl"
    kind = recipe.transform.kind
    images = _images(recipe)
    tokenizer = _tokenizer(recipe, images=images)
    if engine == "unsloth":
        from actuator.adapters.trl.unsloth import load

        model = load(recipe, tokenizer)
    else:
        model = _load_model(recipe, tokenizer, images=images)
    keep_router = _loaded_router_config(model)  # read before any trainer's init writes over it
    # A container task set's tasks are read where GRPO's trainer is built, from the one spec
    # that also gives its environment and its reward (methods.build_method_trainer).
    tasks = trains_on_tasks(recipe)
    dataset = None if tasks else load_dataset_for(recipe, tokenizer)
    # Removed from cleanup paths that run while another exception ends the run (the except
    # below, discard_scratch in callers' finally blocks): a folder that cannot be removed is left
    # in the system's temporary folder rather than raised over that exception.
    workdir = tempfile.TemporaryDirectory(
        prefix=f"actuator-{recipe.run.id}-", ignore_cleanup_errors=True
    )
    try:
        output_dir = _output_dir(recipe, run_dir, workdir.name)
        budget = recipe.budget.steps if steps is None else steps

        on_policy = kind == "distill" and bool(settings.distill_on_policy)
        if kind == "dpo":
            trainer = _dpo(
                recipe,
                compiled,
                model,
                tokenizer,
                dataset,
                output_dir,
                budget,
                anchor_lambda_override=anchor_lambda_override,
            )
        elif kind in ("kto", "orpo", "grpo", "reward") or on_policy:
            from actuator.adapters.trl.methods import build_method_trainer

            select = settings.select_best and not tasks
            trainer = build_method_trainer(
                recipe,
                model,
                tokenizer,
                dataset,
                output_dir,
                budget,
                eval_dataset=dev_dataset_for(recipe, tokenizer) if select else None,
            )
        elif kind == "distill":
            trainer = _distill(
                recipe,
                compiled,
                model,
                tokenizer,
                dataset,
                output_dir,
                budget,
                distill_weight_override=distill_weight_override,
            )
        elif kind == "sft":
            trainer = _sft(
                recipe,
                compiled,
                model,
                tokenizer,
                dataset,
                output_dir,
                budget,
                images=images,
                anchor_lambda_override=anchor_lambda_override,
            )
        else:  # pragma: no cover - the schema's kinds are the branches above
            raise ActuatorDefect(f"build_trainer has no trainer for transform.kind {kind!r}")
        # The reloads by name are done: the model, and every adapter the run saves, is named as
        # the recipe names it, not by the snapshot folder a load read it from.
        from actuator.adapters.trl.methods import name_as_recipe

        name_as_recipe(recipe, trainer.model)
        if isinstance(trainer.model, PeftModel):
            # No adapter the run saves writes an embedding layer nothing trained: each checkpoint
            # (Trainer._save calls this model's save_pretrained, transformers 5.15.1
            # trainer.py:3857-3876) and the sharded save (gather_adapter), as the final adapter/
            # (flows). What trains is what the recipe's own adapter names, in the adapter's own
            # state (a layer trained whole is there by PEFT's wrapper), and a row a cloned template
            # added that nothing trained is drawn again at merge and resume by the same mean
            # resize (transformers 5.15.1 modeling_utils.py:3098-3121). Said outright, so PEFT's
            # "auto" never runs: it writes both layers whole wherever the clone resized them, and
            # reads the base's config.json from the Hub at no revision to see
            # (peft 0.21.2 utils/save_and_load.py:295-332).
            trainer.model.save_pretrained = functools.partial(
                trainer.model.save_pretrained, save_embedding_layers=False
            )
            from actuator.adapters.trl.methods import embedding_layers_problem

            problem = embedding_layers_problem(recipe, trainer)
            if problem:
                from actuator.recipes.flows import FlowError

                raise FlowError(f"{problem} Nothing was trained.")
        # `disable_tqdm=True` swaps the progress bar for PrinterCallback, which prints
        # every log dict to stdout. The appliance is quiet by default and the receipt is
        # the output; a metrics dict interleaved with it is not a second opinion.
        trainer.remove_callback(PrinterCallback)
        if settings.early_stopping_patience is not None:
            trainer.add_callback(
                EarlyStoppingCallback(early_stopping_patience=settings.early_stopping_patience)
            )
        if run_dir is not None or trainer.accelerator.num_processes > 1:
            stop = None if run_dir is None else Path(run_dir) / STOP_FILE
            trainer.add_callback(StopFileCallback(stop, trainer.accelerator))
        if run_dir is not None:
            trainer.add_callback(CompletionsCallback(trainer, Path(run_dir) / COMPLETIONS_FILE))
        if settings.qat_scheme is not None:
            trainer.add_callback(_qat_convert())
        keep_router(trainer)
        trainer.actuator_engine = engine
        trainer.actuator_trainer_args = tuple(recipe.trainer_args)
        trainer.actuator_lora_args = tuple(recipe.lora_args)
        trainer.actuator_loaded = {
            "model_args": dict(recipe.model_args),
            "engine_args": dict(recipe.engine_args),
            "qat_scheme": settings.qat_scheme,
            "chat_template": settings.chat_template,
            "enable_thinking": settings.enable_thinking,
        }
        trainer.actuator_train_kwargs = train_kwargs(recipe)
        trainer.actuator_scratch = workdir.name
        if engine == "actuator":
            from actuator.adapters.trl.fastpath import install

            install(trainer, recipe)
    except Exception as exc:
        workdir.cleanup()
        # PEFT failing to apply the run's own adapter: TRL's trainers do it with get_peft_model, and
        # nothing else here calls that. A judge's adapter folder, which can raise the same, does not.
        # What has a sentence of its own (out of memory, a full disk, the network) keeps it.
        frames = traceback.walk_tb(exc.__traceback__)
        own = any(frame.f_code is get_peft_model.__code__ for frame, _ in frames)
        if not own or plain_error(exc) is not None:
            raise
        from actuator.recipes.flows import FlowError

        raise FlowError(
            f"PEFT cannot put this run's LoRA on {recipe.model}. The layers are named in lora.targets "
            f"(--lora-targets; all-linear takes every linear layer but the output layer) and in "
            f"lora_args (--lora-args). Nothing was trained. PEFT's words: {' '.join(str(exc).split())}"
        ) from exc
    except BaseException:
        # Ctrl-C (KeyboardInterrupt) or a failure while the trainer is built: the folder goes
        # before the exception leaves, since a run stopped by Ctrl-C ends by the signal itself,
        # which runs no finalizer.
        workdir.cleanup()
        raise
    # The trainer's scratch directory lives exactly as long as the trainer (the
    # weakref.finalize pattern of the `weakref` docs): removed when it is collected or the
    # interpreter exits, or at once by :func:`discard_scratch`, which calls this finalizer (a
    # finalizer runs its callback once at most). With training.select_best it holds the
    # epochs' checkpoints until train() loads the best.
    trainer.actuator_scratch_finalizer = weakref.finalize(trainer, workdir.cleanup)
    return trainer, tokenizer


def train_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """The keyword arguments of the run's ``trainer.train()``: ``resume_from_checkpoint``, a
    checkpoint directory (``training.resume_from_checkpoint``, which ``actuator resume`` writes),
    when the run continues an earlier one. transformers reads resume from ``train()`` only;
    ``TrainingArguments.resume_from_checkpoint`` is not used by the ``Trainer``
    (``training_args.py:744-747``). The checkpoint restores the weights, the optimizer, the
    schedule, the step and the data order (``trainer.py`` ``train``), and the new run writes
    its own directory: the earlier one is only read."""
    path = recipe.trainer_settings.resume_from_checkpoint
    return {"resume_from_checkpoint": str(path)} if path else {}


def _load_model(recipe: ApplianceRecipe, tokenizer: Any, *, images: bool) -> Any:
    """The TRL and actuator engines' model: the class ``loading.loaders`` gives the run
    (:func:`_classes`: a reward model's one-score head, else the causal language model, with
    ``images`` the image-text class, and for a model synced to vLLM the class its checkpoint
    declares, :func:`synced_to_vllm`) from the pinned revision with :func:`_model_options`,
    the 4-bit base under ``quantization: nf4``, a checkpoint stored in MXFP4 unpacked
    (:func:`_dequantized`) and so saved whole as the plain model (``loading.unquantized``); the
    attention: on the actuator engine Actuator's own where ``fast_attention`` is installed
    (``fastpath.attention_implementation``, else
    transformers' default), elsewhere FlashAttention under ``training.padding_free``; placed on
    the declared device; ``training.chat_template`` cloned onto it and ``tokenizer`` (TRL
    1.14.2's ``clone_chat_template``, ``chat_template_utils.py:45-130``: the template, the
    source's added tokens and end-of-sequence token, the embeddings resized to the new
    vocabulary), the route TRL's own scripts take for a base model, refused first where it brings
    new tokens that the adapter does not train (``methods.refuse_new_tokens``);
    then the QAT prepare step under ``training.qat_scheme`` (:func:`_qat_prepare`), before TRL
    applies the adapter.

    **Held in 4 bits.** Under ``quantization: nf4`` the linear layers take transformers'
    ``BitsAndBytesConfig`` (:func:`_nf4`) and the expert parameters of a mixture-of-experts model
    are held in 4 bits as they load (:func:`_experts_in_4bit`). A checkpoint stored in MXFP4 keeps
    its own config, unpacked (:func:`_dequantized`; transformers takes no second one,
    ``quantizers/auto.py:251-258``), so only its experts are held in 4 bits, the load placed on
    the current CUDA device as bitsandbytes' quantizer places its own
    (``quantizer_bnb_4bit.py:102-119``), so each expert reaches the GPU and is held there one at a
    time. A checkpoint stored in bitsandbytes 4-bit (:func:`_stored_4bit`) loads 4-bit from its
    own config, which governs, with nothing added. Under FSDP2 the experts are not held, and stay
    in 16 bits, sharded with the other parameters: accelerate's FSDP2 preparation keeps only
    bitsandbytes' own 4-bit weights out of the shards (a non-floating ``Params4bit``, accelerate 1.14.0
    ``utils/fsdp_utils.py:683-704``), and otherwise moves the model to ``meta`` and loads its
    state dict back (``:724-738``, ``:776-785``), whose keys a held expert changes; Axolotl
    patches FSDP2 itself for these weights. Where a model's expert parameters stay in 16 bits on
    a 4-bit base, a warning says how many and why; the receipt counts them (``readback``) where
    the loaded model keeps a quantization config or holds an expert in 4 bits, and an MXFP4
    checkpoint under FSDP2 does neither, so there the warning alone says it."""
    import torch
    from transformers.integrations import is_fsdp_enabled

    from actuator.recipes.schema import hub_source

    settings = recipe.trainer_settings
    unpack = _dequantized(recipe)
    options = {**_model_options(recipe), **unpack}
    stored_4bit = _stored_4bit(recipe)
    experts = recipe.quantization is not None and not stored_4bit and not is_fsdp_enabled()
    if recipe.quantization is not None and not stored_4bit:
        if "quantization_config" not in options:
            # No device_map: transformers' bitsandbytes quantizer then places the whole model
            # on the current CUDA device (quantizer_bnb_4bit.py `update_device_map`), the one
            # device the appliance trains on.
            options["quantization_config"] = _nf4(recipe)
        elif experts:  # MXFP4, unpacked: its experts held in 4 bits on the training device
            options["device_map"] = {"": torch.cuda.current_device()}
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import attention_implementation

        attention = attention_implementation(recipe)
        if attention is not None:
            options["attn_implementation"] = attention
    elif settings.padding_free:
        options["attn_implementation"] = PADDING_FREE_ATTENTION
    source, revision = hub_source(recipe.model)
    loader, _ = _classes(recipe, images=images)
    with _experts_in_4bit() if experts else contextlib.nullcontext():
        model = loader.from_pretrained(source, revision=revision, **options)
    if unpack:  # saved whole by a full fine-tune's writers and a one-process merge's export
        from actuator.adapters.loading import unquantized

        model = unquantized(model)
    if recipe.quantization is not None or stored_4bit:
        held, total = experts_held(model)
        if held < total:
            if stored_4bit:
                why = (
                    "the checkpoint is stored in bitsandbytes 4-bit, whose quantization does not "
                    "reach them; its 16-bit original with quantization: nf4 holds them in 4 bits"
                )
            elif is_fsdp_enabled():
                why = "the GPUs share the model (FSDP2), which shards no 4-bit expert parameter"
            else:
                why = "transformers set them by a route other than the one the 4-bit pass wraps"
            logger.warning(
                "%d of %d expert parameters of %s stay in 16 bits: %s.",
                total - held,
                total,
                recipe.model,
                why,
            )
    # A 4-bit model stays where bitsandbytes put it. Under FSDP's rank-0 loading
    # (transformers' `is_fsdp_enabled`) the model stays on the CPU for the engine to
    # shard and place, as accelerate's FSDP preparation expects.
    held_4bit = recipe.quantization is not None or stored_4bit
    if settings.device is not None and not held_4bit and not is_fsdp_enabled():
        model.to(settings.device)
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl.methods import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model, _, _ = clone_chat_template(model, tokenizer, template)
    if settings.qat_scheme is not None:
        _qat_prepare(model, settings.qat_scheme)
    return model


def _output_dir(recipe: ApplianceRecipe, run_dir: Path | None, scratch: str) -> str:
    """Where the trainer writes: ``<run>/checkpoints/`` (:data:`CHECKPOINTS_DIR`) when
    ``training.save_steps`` keeps checkpoints and the run has a run directory, else the scratch
    directory. Every process of a launch writes its share of a checkpoint (its random state, a
    shard) into the one folder ``train(resume_from_checkpoint=...)`` reads back, and only the
    writer is given the run directory, so the writer's folder is broadcast to the others
    (accelerate's ``broadcast_object_list``, ``utils/operations.py:675-695``); every process
    builds its trainer at the same point, so each takes part."""
    if not recipe.trainer_settings.save_steps:
        return scratch
    folder = None if run_dir is None else str(Path(run_dir) / CHECKPOINTS_DIR)
    processes, _ = launched_processes(recipe)
    if processes > 1:
        from accelerate.utils import broadcast_object_list

        folder = broadcast_object_list([folder])[0]
    return folder or scratch


def _tokenizer(recipe: ApplianceRecipe, *, images: bool) -> Any:
    """The run's tokenizer (``tokenizer:``, else the model's, at its pinned revision), its pad
    token the end-of-sequence token where the checkpoint names none; with ``images``
    (:func:`_images`) the processor that encodes the model's images and text, in its place
    (:func:`_classes`), the pad token set on the tokenizer it holds, as TRL reads it there
    (``sft_trainer.py:1011-1013``). ``model_args``'
    ``trust_remote_code``, when given, loads it too: the one load option a tokenizer shares
    with its model, as TRL 1.14.2 passes its one ``trust_remote_code`` to the model's load and
    the tokenizer's (``sft_trainer.py:986``, ``:1006-1007``; ``dpo_config.py:169-175``). Under
    ``training.chat_template`` it carries that template from the start, so every check before
    anything is spent reads the rows as the run will lay them out; the load then clones the
    rest (:func:`_load_model`, ``unsloth.load``). A source with no chat template to copy is
    refused here, before anything is spent (and the setting beside rows with images, by
    :func:`_refuse_image_rows`)."""
    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.tokenizer or recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    _, encoder = _classes(recipe, images=images)
    tokenizer = encoder.from_pretrained(source, revision=revision, **shared)
    text = tokenizer.tokenizer if images else tokenizer
    if text.pad_token is None:
        text.pad_token = text.eos_token
    template = template_source(recipe)
    if template is not None:
        cloned = loaders(None, None)[1].from_pretrained(template).chat_template
        if cloned is None:
            from actuator.recipes.flows import FlowError

            raise FlowError(
                f"training.chat_template: {recipe.trainer_settings.chat_template} has no chat "
                f"template to copy. Name a chat (instruct) model's repository, whose tokenizer "
                f"has one. Nothing was run."
            )
        tokenizer.chat_template = cloned
    return tokenizer


def synced_to_vllm(recipe: ApplianceRecipe) -> bool:
    """Whether the model this run loads is the one vLLM's copy is synced from while it trains, so
    it loads as the class its checkpoint declares (``loading.loaders``' ``declared``): GRPO, or
    on-policy distillation (``training.distill_on_policy``), with ``training.use_vllm``, on the
    trl and actuator engines. The unsloth engine loads its model and builds its vLLM itself
    (:func:`actuator.adapters.trl.unsloth.load`). Asked by :func:`_classes` and by the merge in a
    process of its own (``methods.merge_onto_base``), whose base loads as the run's model did."""
    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    samples = kind == "grpo" or (kind == "distill" and bool(settings.distill_on_policy))
    return samples and bool(settings.use_vllm) and settings.engine != "unsloth"


def _classes(recipe: ApplianceRecipe, *, images: bool) -> tuple[type, type]:
    """``loading.loaders`` for the run's model and method: the model's configuration is read at
    its pinned revision (with ``model_args``' ``trust_remote_code``, as the model's load takes
    it) only where ``images`` asks for the image-text class or the model is synced to vLLM
    (:func:`synced_to_vllm`), the two cases ``loaders`` reads it; every other run's load reads no
    configuration here."""
    from actuator.adapters.loading import loaders

    config = None
    declared = synced_to_vllm(recipe)
    if images or declared:
        from transformers import AutoConfig

        from actuator.recipes.schema import hub_source

        source, revision = hub_source(recipe.model)
        shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    return loaders(recipe.transform.kind, config, images=images, declared=declared)


_IMAGE_COLUMNS = frozenset({"image", "images"})
"""The columns that make TRL take a dataset for a vision one (``sft_trainer.py:1052-1053``)."""


def _images(recipe: ApplianceRecipe) -> bool:
    """Whether the run's rows carry images, which loads the model as an image-text model with its
    processor (``loading.loaders``): for a split the data step wrote, its own count of the rows
    that carry them (``actuator.data.rows.Validated.images``); for any other dataset, TRL's own
    test of the rows the trainer is given, an ``image`` or ``images`` column
    (``sft_trainer.py:1052-1053``): a Hub dataset's columns (the data step's one Hub loader,
    ``actuator.data.rows.load_hub``), a local JSON Lines file's rows, which :func:`_dataset`
    gives every row's columns."""
    from actuator.data.rows import split_parts, validate
    from actuator.recipes.flows import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None:
        from actuator.data.rows import load_hub

        return bool(_IMAGE_COLUMNS & set(load_hub(recipe.transform.dataset).column_names))
    if split_parts(path) is not None:
        return validate(path).images > 0
    return any(isinstance(row, dict) and _IMAGE_COLUMNS & row.keys() for row in _jsonl(path))


def _decoded(dataset: Any) -> Any:
    """``dataset`` with the images its rows name read as images, by the ``datasets`` library's own
    image feature (``datasets.Image``, decoded with Pillow when a row is read, datasets 4.8.5
    ``features/image.py``): an ``image`` column of file paths as ``Image()``, an ``images`` column
    of lists of them (the data step's split) as ``List(Image())``, so TRL's vision collator is
    handed the images its processor takes (``sft_trainer.py:655-694``). A column that already
    holds images (a Hub dataset's) is kept, and a dataset with neither column is returned as it
    is."""
    from datasets import Image, List

    for name, feature in (("image", Image()), ("images", List(Image()))):
        if name in dataset.column_names and dataset.features[name] != feature:
            dataset = dataset.cast_column(name, feature)
    return dataset


def template_source(recipe: ApplianceRecipe) -> str | None:
    """``training.chat_template`` as the path or Hub id TRL's ``clone_chat_template`` loads
    (it takes no revision, ``chat_template_utils.py:91-92``): a pinned ``owner/repo@revision``
    becomes that revision's tokenizer files in the Hub cache (``huggingface_hub``'s
    ``snapshot_download`` of ``methods.LOADER_FILES``, cache only when offline), so the template
    cloned is the pinned one; a path or an unpinned id is passed as written. ``None``
    undeclared."""
    spec = recipe.trainer_settings.chat_template
    if spec is None:
        return None
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(spec)
    if revision is None:
        return source
    from huggingface_hub import is_offline_mode, snapshot_download

    from actuator.adapters.trl.methods import LOADER_FILES

    return snapshot_download(
        source,
        revision=revision,
        allow_patterns=list(LOADER_FILES),
        local_files_only=is_offline_mode(),
    )


def has_chat_template(recipe: ApplianceRecipe) -> bool:
    """Whether the run's tokenizer (:func:`_tokenizer`, at its pinned revision) has a chat
    template: ``chat_template is not None``, the test mlx-lm makes on the same transformers
    tokenizer (mlx-lm 0.32.2 ``tokenizer_utils.py:373-376``, ``:718-720``) and :func:`_rows`
    makes here, so every engine decides alike; with ``training.chat_template``, the template it
    clones; on rows with images, the processor's, which lays out the run's rows. Asked by the
    TRL engine's and the mlx engine's checks before anything is spent."""
    return _tokenizer(recipe, images=_images(recipe)).chat_template is not None


def _saving(recipe: ApplianceRecipe) -> dict[str, Any]:
    """When the trainer evaluates and saves.

    Neither ``training.select_best`` nor ``training.save_steps``: nothing is saved while it
    trains. ``training.select_best``: evaluate and save at the end of each epoch (transformers
    requires the two strategies to match, ``training_args.py:1702-1707``) and load the
    checkpoint with the best development score when training ends (``trainer.py:1865-1866``),
    the score ``methods.best_metric`` names (the development loss; the mean reward on GRPO),
    better being higher unless its name ends in ``loss``, transformers' own rule
    (``training_args.py:1545-1546``). With a best checkpoint and ``save_total_limit`` 1,
    transformers keeps the best and the latest while training and deletes all but the best at
    the end (``trainer.py:1872-1877``).

    ``training.save_steps``: a checkpoint every that many optimizer steps, for ``actuator
    resume`` (TRL's and Axolotl's ``save_steps``); beside ``select_best`` the evaluation moves
    to the same steps, since transformers requires the save steps to be a multiple of the
    evaluation steps (``training_args.py:1709-1727``), and early stopping then reads a score
    at each checkpoint. ``training.save_total_limit`` keeps that many (transformers'
    ``save_total_limit``; the best is always kept)."""
    settings = recipe.trainer_settings
    if not settings.select_best and not settings.save_steps:
        return {"save_strategy": "no"}
    saving: dict[str, Any] = {}
    if settings.select_best:
        from actuator.adapters.trl.methods import best_metric

        saving = {
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": best_metric(recipe.transform.kind),
            "save_total_limit": 1,
        }
    if settings.save_steps:
        saving.update(save_strategy="steps", save_steps=settings.save_steps)
        if settings.select_best:
            saving.update(eval_strategy="steps", eval_steps=settings.save_steps)
    if settings.save_total_limit is not None:
        saving["save_total_limit"] = settings.save_total_limit
    return saving


_STOCK = ("optim", "weight_decay", "warmup_steps", "lr_scheduler_type", "logging_steps")
"""Arguments every appliance trainer passes explicitly at TRL's own default when the recipe
declares none, because importing Unsloth replaces TRL's config classes with ones whose
defaults differ (``adamw_8bit``, weight decay 0.001, a 10% warmup, logging every step, in
unsloth 2026.10.8): the engine changes the speed, never the
recipe. ``logging_steps`` is TRL's 10 (``base_config.py:54-60``), the cadence live progress
reads."""


def _trl_defaults() -> dict[str, Any]:
    """:data:`_STOCK` at the installed TRL's defaults, read off ``SFTConfig``'s dataclass
    fields (every method's config shares them). Under Unsloth the fields keep TRL's
    defaults: its replacement class subclasses TRL's and changes only its ``__init__``
    signature."""
    from dataclasses import fields

    from trl import SFTConfig

    return {f.name: f.default for f in fields(SFTConfig) if f.name in _STOCK}


def trainer_arguments(recipe: ApplianceRecipe, output_dir: str, budget: int) -> dict[str, Any]:
    """The arguments every appliance trainer's TRL config shares.

    The recipe's resolved training settings (``ApplianceRecipe.trainer_settings``:
    ``training:``, else ``sft:``'s keys, else the fixture values) and the appliance's
    run shape: logging at TRL's own cadence, so callbacks' ``on_log`` sees the run while it
    trains (the progress bar off and its printer removed in :func:`build_trainer`: the
    receipt is the console output), saving as :func:`_saving` says, seeded, on
    :func:`appliance_device` (MPS has no pinned memory). On CUDA each batch goes to the card
    without blocking, as Unsloth's does (2026.11.7 ``models/_utils.py:416-435``, since
    2026.10.9): transformers hands ``accelerator_config``'s ``non_blocking`` to accelerate
    (``trainer.py:806-812``), whose prepared loader copies each batch with it
    (1.15.0 ``data_loader.py:596``), from the pinned memory transformers' default keeps on there.
    It is set inside a recipe's own ``trainer_args.accelerator_config`` (a mapping, or a JSON
    file read as transformers reads one, ``training_args.py:1594-1606``), never in place of it,
    and whatever that holds, an explicit ``false`` included, as Unsloth sets it (``:428-435``).
    ``max_length`` is the caller's: GRPO's config names the completion bound differently. On
    the declared precision lane (``training.dtype``, or ``sft:``) no autocast, TRL's bf16
    default off, so the declared arithmetic is the one trained in, for every method.

    The memory and speed toggles pass through when declared or switched on, so an
    undeclared one is the trainer's own default; the schema refuses one a method's config
    does not take (``TOGGLE_KINDS``), so each reaches only configs that define it. Beside the
    unsloth engine ``training.use_liger_kernel`` comes with :data:`LIGER_KERNELS_OFF`: TRL's
    chunked log-probabilities with none of Liger's kernels (DPO, the one method the engine
    admits it on). The
    schedule (``training.warmup_ratio`` as transformers 5's ``warmup_steps``, which reads a
    value below 1 as a fraction of the steps, ``training_args.py:220-223``;
    ``training.lr_scheduler_type``), ``training.weight_decay`` and ``training.optim`` are
    always explicit (:data:`_STOCK`). Saving and evaluating follow :func:`_saving`.

    ``training.report_to`` sends the logged metrics to the trackers it names, by
    transformers' integration names (``trackio``, ``tensorboard``, ``wandb``, ``mlflow``,
    ``integrations/integration_utils.py``), under the run's id as the tracked run's name; the
    default ``[]`` sends nothing. ``training.enable_thinking`` reaches the chat template through
    the config where the method's config has ``chat_template_kwargs`` (GRPO, on-policy
    distillation; the others read it per row, :func:`_thinking`). A LoRA adapter trained by
    several processes is wrapped in DDP with ``find_unused_parameters`` off: transformers turns
    it on for any model that is not a ``PreTrainedModel``, a PEFT model included
    (``trainer.py:720-729``), while every adapter weight takes part in each step, so the search
    finds nothing and costs a pass over the graph (PyTorch warns of it on every rank); Axolotl
    sets it off under DDP (v0.21.0 ``core/builders/causal.py:265-271``) and Unsloth 2026.10.8
    for a LoRA model. ``trainer_args`` are merged last; compile refuses a key
    Actuator sets here or in a method's builder (``recipes.compile.OWNED_TRAINER_ARGS``, the
    one list of them), so none replaces one of these; ``accelerator_config`` is the recipe's own,
    with ``non_blocking`` set inside it on CUDA (above); ``ddp_find_unused_parameters`` and
    ``run_name`` are defaults a ``trainer_args`` value replaces, as is
    ``logging_nan_inf_filter=False``, which the actuator engine passes beside ``lean_step`` on SFT
    and DPO, the methods whose trainers that part covers (``fastpath.lean_step_arguments``): with
    it off, one non-finite micro-batch loss makes every later logged ``loss`` and the final
    ``train_loss`` non-finite, since transformers empties its running total with
    ``tr_loss -= tr_loss``. On the
    actuator engine ``training.use_liger_kernel`` passes through here as on the TRL engine; SFT
    takes it out, and the fast path applies Liger's kernels on SFT itself (:func:`_sft`).
    """
    settings = recipe.trainer_settings
    device = appliance_device(recipe)
    toggles = {
        "gradient_checkpointing": settings.gradient_checkpointing,
        "use_liger_kernel": settings.use_liger_kernel or None,
        # DPO alone reaches it beside the unsloth engine (unsloth.unsloth_unavailable).
        "liger_kernel_config": (
            dict(LIGER_KERNELS_OFF)
            if settings.use_liger_kernel and settings.engine == "unsloth"
            else None
        ),
        "padding_free": settings.padding_free or None,
        "activation_offloading": settings.activation_offloading or None,
    }
    declared = {
        "optim": settings.optim,
        "weight_decay": settings.weight_decay,
        "warmup_steps": settings.warmup_ratio,
        "lr_scheduler_type": settings.lr_scheduler_type,
    }
    report_to = list(settings.report_to)
    thinking = settings.enable_thinking is not None and (
        "chat_template_kwargs" in _config_fields(recipe)
    )
    # WORLD_SIZE: the process count accelerate's launcher and torchrun export.
    lora_ddp = recipe.lora is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1
    cuda = device == "cuda"
    accelerate = recipe.trainer_args.get("accelerator_config")
    if cuda and isinstance(accelerate, str):  # a JSON file, read as transformers reads it
        from transformers.trainer_pt_utils import AcceleratorConfig

        accelerate = AcceleratorConfig.from_json_file(accelerate).to_dict()
    lean: dict[str, Any] = {}
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import lean_step_arguments

        lean = lean_step_arguments(recipe)
    return {
        **{key: value for key, value in toggles.items() if value is not None},
        **_trl_defaults(),
        **{key: value for key, value in declared.items() if value is not None},
        "output_dir": output_dir,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "max_steps": budget,
        "learning_rate": settings.learning_rate,
        "disable_tqdm": True,
        **_saving(recipe),
        "report_to": report_to,
        **({"run_name": recipe.run.id} if report_to else {}),
        "use_cpu": device == "cpu",
        "seed": recipe.run.seed,
        **({"dataloader_pin_memory": False} if device == "mps" else {}),
        **({"bf16": False, "fp16": False} if settings.dtype is not None else {}),
        **(
            {"chat_template_kwargs": {"enable_thinking": settings.enable_thinking}}
            if thinking
            else {}
        ),
        **({"ddp_find_unused_parameters": False} if lora_ddp else {}),
        **lean,
        **recipe.trainer_args,
        **({"accelerator_config": {**(accelerate or {}), "non_blocking": True}} if cuda else {}),
    }


def _assistant_only_loss(
    recipe: ApplianceRecipe, tokenizer: Any, dataset: Any, *, refusal: str = "Nothing was trained."
) -> bool:
    """``training.assistant_only_loss`` resolved for TRL's ``SFTConfig``: ``false`` off;
    ``true`` on, refused where TRL cannot mask the assistant's turns; undeclared, on wherever
    TRL can (conversation rows and a chat template TRL can mark), off otherwise. TRL's own
    tests, in the order ``SFTTrainer`` applies them: its ``is_conversational`` on a row
    (``sft_trainer.py:1259-1263``), then a template with ``{% generation %}`` markers or one
    ``get_training_chat_template`` can supply, which raises for the rest
    (``sft_trainer.py:1267-1270``, ``chat_template_utils.py:1032-1199``)."""
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers
    from trl.data_utils import is_conversational

    declared = recipe.trainer_settings.assistant_only_loss
    if declared is False:
        return False
    why_not = None
    template = tokenizer.chat_template
    if not is_conversational(dataset[0]):
        why_not = (
            "the rows are not conversations (messages), and TRL masks the assistant's turns "
            "in conversations only"
        )
    elif not isinstance(template, str):
        why_not = "the tokenizer has no chat template"
    elif not has_generation_markers(template):
        try:
            get_training_chat_template(tokenizer)
        except ValueError:
            why_not = (
                "TRL has no training version of this model's chat template to mark the "
                "assistant's turns with"
            )
    if declared and why_not:
        from actuator.recipes.flows import FlowError

        raise FlowError(
            f"training.assistant_only_loss: true, but {why_not}. Set it to false to train on "
            f"every token, or leave it out to use it wherever TRL can. {refusal}"
        )
    return why_not is None


SFT_LIGER_KERNELS = {"cross_entropy": False, "fused_linear_cross_entropy": False}
"""transformers' ``liger_kernel_config`` for SFT with ``training.use_liger_kernel`` on the actuator
engine: it names only what must be off, Liger's two loss kernels, since the loss is the engine's
or TRL's, never Liger's (TRL's SFT switch would make it the full-logits ``nll``, :func:`_sft`).
Every other kernel (rotary, RMSNorm, SwiGLU, GeGLU, ...) is left to Liger's own default for the
model's family, as Axolotl leaves Liger's kernel set to any model type Liger knows: transformers
hands the dict to Liger (5.15.1 ``integrations/liger.py:28-53``), which calls the family's patch
with only the keys its signature takes, its defaults for the rest (``_apply_liger_kernel_to_instance``,
liger-kernel ``transformers/monkey_patch.py:3893-3901`` in the reference copy). Those defaults
are the family's own: Qwen3.5's patch raises with ``rope`` on (``:3255-3256``), Gemma 4's
defaults it off (``:1546``) and gpt-oss's defaults ``swiglu`` off (``:1941-1947``), so naming any
of them here would break or override a family. :func:`_sft` stamps it on the trainer; the fast
path applies it after every part, switching off the kernels its own parts replaced (RMSNorm where
the engine's norm runs, the MLP's activation kernel where its fused LoRA runs,
``fastpath.install``)."""


def _sft(
    recipe,
    compiled,
    model,
    tokenizer,
    dataset,
    output_dir,
    budget,
    *,
    images=False,
    anchor_lambda_override=None,
):
    """TRL's ``SFTTrainer`` for the recipe; on the actuator engine, two differences.

    **The anchor tier.** Where the compiled recipe needs it (``compiled.needs_anchor_tier``:
    a frozen-probe sensor or ``anchor.lambda``), the trainer is ``ActuatorSFTTrainer``, built
    with the same arguments and the anchor's (:func:`_anchor_arguments`, which the anchored DPO
    trainer takes too). Compile admits it only beside ``lora:``: its reference is the model
    with the adapter disabled (``trainers.AnchorTier``). Everything below holds for it as for
    TRL's own trainer, which every other SFT recipe gets.

    **Rows with images** (``images``: the model loaded as an image-text model and ``tokenizer`` its
    processor, :func:`_images`) train through TRL's own vision path, which TRL takes when it is
    handed a processor (``sft_trainer.py:1009-1016``), with its own collator
    (``DataCollatorForVisionLanguageModeling``, ``:655-694``). Assistant-only loss stays off for
    them where the recipe leaves it undeclared, since that path refuses it (``:1070-1074``); the
    settings it refuses, declared, were refused before anything was spent
    (:func:`_refuse_image_rows`).

    **Padding-free with a length bound.** TRL refuses ``max_length`` beside ``padding_free``
    without packing (``sft_trainer.py:1286-1291``), so on the TRL engine no row is truncated. On
    the actuator engine the trainer is built with padded batches and the ``training.max_length``
    the recipe declares, so TRL's own preparation cuts every example to that many tokens: it
    first folds the completion and assistant masks into ``labels`` (``:1637-1664``), then cuts
    ``input_ids`` and ``labels`` with the one slice (``:1666-1684``) and leaves out an example
    left with no labelled token (``:1686-1693``), so every mask stays aligned with the tokens it
    covers. A recipe that declares no length is built with none, as on TRL's route, and no row
    is truncated: the fixture's default length is not a declaration. Then the collator, the only
    place that reads it, is switched to padding-free before any batch is made
    (``DataCollatorForLanguageModeling.padding_free``, read per batch, ``:477-526``), with the
    trainer's and the arguments' flags beside it (each read in ``__init__`` alone,
    ``:1182-1248``), for the receipt, which reads back the trainer's flag and ``max_length``. A
    dataset TRL gives its vision collator (which cuts its own rows to ``max_length``) keeps
    padded batches, and the receipt reads ``padding_free`` back as off.

    **Liger.** ``training.use_liger_kernel`` is taken out of the trainer's arguments, since TRL's
    SFT switch changes its loss to the full-logits ``nll`` (``sft_config.py:332-334``) and refuses
    ``chunked_nll`` beside it (``sft_trainer.py:1367-1368``); Liger's kernels in
    :data:`SFT_LIGER_KERNELS` are stamped instead as ``actuator_liger_kernel_config``, and the fast
    path applies them at the end of its install, with transformers' own ``apply_liger_kernel``,
    the function ``Trainer.train`` calls with ``liger_kernel_config`` (transformers 5.15.1
    ``integrations/liger.py:28-53``, ``trainer.py:1391-1392``): the loss kernels off, every other
    kernel Liger's default for the family, less what the engine's own parts replaced
    (``fastpath.install``)."""
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    from actuator.adapters.trl.methods import peft_config_for

    settings = recipe.trainer_settings
    own = settings.engine == "actuator"
    # Padding-free batching without packing is TRL's own route, max_length=None, on the TRL
    # engine: TRL refuses a max_length beside it (sft_trainer.py:1286-1291) and truncates on that
    # length alone (:1669), so no row is truncated; the receipt reads max_length back as null,
    # with why. The actuator engine switches the collator itself (switched, the docstring above)
    # and keeps a declared length: a value in training: or sft:, whose default is None, the
    # schema's own test (ApplianceRecipe._training_settings_are_meaningful).
    route = settings.padding_free and not settings.packing
    switched = route and own
    declared = any(
        getattr(block, "max_length", None) is not None for block in (recipe.training, recipe.sft)
    )
    arguments = trainer_arguments(recipe, output_dir, budget)
    liger = own and bool(arguments.pop("use_liger_kernel", False))
    if switched:
        arguments.pop("padding_free", None)
    if fsdp_offloaded() and arguments.get("loss_type") is None:
        # The offload keeps the output head's weight in CPU memory until a hook of its FSDP group
        # runs, and TRL resolves an absent or null loss to chunked_nll, which reads the weight
        # without calling the head
        # (sft_trainer.py:319-330). Beside PEFT, accelerate cannot find the final norm that shares
        # the group, so nothing else runs the hook (TRL 1.14.2 utils.py:1712-1716, accelerate
        # 1.15.0 fsdp_utils.py:733-748, :868-879). TRL's plain nll calls the head; explicit safe
        # choices such as dft stay the user's. Drop this once accelerate's lookup handles PEFT.
        arguments["loss_type"] = "nll"
    args = SFTConfig(
        **arguments,
        max_length=None if route and not (switched and declared) else settings.max_length,
        packing=settings.packing,
        assistant_only_loss=False if images else _assistant_only_loss(recipe, tokenizer, dataset),
    )
    built = {
        "model": model,
        "args": args,
        "train_dataset": dataset,
        "eval_dataset": dev_dataset_for(recipe, tokenizer) if settings.select_best else None,
        "processing_class": tokenizer,
        "peft_config": peft_config_for(recipe, model),
    }
    if compiled.needs_anchor_tier:
        from actuator.adapters.trl.trainers import ActuatorSFTTrainer

        trainer = ActuatorSFTTrainer(
            **built, **_anchor_arguments(compiled, tokenizer, anchor_lambda_override)
        )
    else:
        trainer = SFTTrainer(**built)
    if switched and isinstance(trainer.data_collator, DataCollatorForLanguageModeling):
        trainer.data_collator.padding_free = True
        trainer.padding_free = trainer.args.padding_free = True
    if liger:
        trainer.actuator_liger_kernel_config = dict(SFT_LIGER_KERNELS)
    return trainer


def _distill(
    recipe,
    compiled,
    model,
    tokenizer,
    dataset,
    output_dir,
    budget,
    *,
    distill_weight_override=None,
):
    """Stock SFT plus the explicit frozen-teacher KL loss channel."""
    from trl import SFTConfig

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.distill import ActuatorDistillTrainer
    from actuator.adapters.trl.trainers import AnchorProbes

    teacher_source = recipe.transform.teacher_model
    temperature = recipe.transform.temperature
    if teacher_source is None or temperature is None:  # pragma: no cover - schema gate
        raise ActuatorDefect(
            "a distillation trainer was requested without the teacher_model and "
            "temperature the recipe schema requires"
        )
    from actuator.recipes.schema import hub_source

    teacher_repo, teacher_revision = hub_source(teacher_source)
    # Its vocabulary is the student's: `refuse_unavailable` checked it before any spend. A
    # causal language model, as the student: rows with images are not distilled (loaders).
    teacher = loaders("distill", None)[0].from_pretrained(teacher_repo, revision=teacher_revision)
    args = SFTConfig(
        **trainer_arguments(recipe, output_dir, budget),
        max_length=recipe.trainer_settings.max_length,
        # The distillation tier needs ordinary logits from the one student forward.
        use_liger_kernel=False,
        loss_type="nll",
    )
    probes, policy = None, None
    if compiled.regulated_probe is not None:  # a loop reads the frozen-probe KL
        texts, ids = _anchor_texts(compiled, count=KL_PROBE_COUNT)
        probes = AnchorProbes.from_texts(texts, tokenizer, max_length=KL_PROBE_LENGTH, ids=ids)
        policy = _regulated_pack(compiled).mask_policy
    if "distill.weight" in compiled.config.get("knobs", {}):  # a controller owns it
        weight = (_knob_default(compiled, "distill.weight") if distill_weight_override is None
                  else float(distill_weight_override))
    else:  # no controller: the fixed weight the recipe declares, WARM included
        weight = recipe.trainer_settings.distill_weight
    return ActuatorDistillTrainer(
        model=model,
        teacher_model=teacher,
        teacher_source=teacher_source,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        distill_probes=probes,
        probe_mask_policy=policy,
        distill_weight=weight,
        distill_temperature=float(temperature),
    )


KL_PROBE_COUNT = 4
"""How many of the regulated pack's prompts the preservation KL is measured over.

Fewer than the anchor tier's eight, and the reason is memory rather than taste: a
KL needs the **whole** ``(probes, seq, vocab)`` logits tensor on both sides, and
the frozen reference is held for the life of the run. On the test fixture
``trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`` at ``4b10ebe`` (vocab 151665) four probes
at :data:`KL_PROBE_LENGTH` tokens is ~58 MB of fp32
cache; eight at ``MAX_LENGTH`` would be ~310 MB. The cost scales with the
vocabulary, not with the parameter count, so it does not shrink on a small model
— which is exactly the sort of thing that has to be measured on the fixture and
re-decided at GPU scale."""

KL_PROBE_LENGTH = 24
"""Sequence length for those probes, for the same reason."""


def _dpo(
    recipe,
    compiled,
    model,
    tokenizer,
    dataset,
    output_dir,
    budget,
    *,
    anchor_lambda_override=None,
):
    from trl import DPOConfig

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.methods import peft_config_for
    from actuator.adapters.trl.trainers import ActuatorDPOTrainer
    from actuator.recipes.schema import hub_source

    settings = recipe.trainer_settings
    if "loss.beta" in compiled.config.get("knobs", {}):
        beta = _knob_default(compiled, "loss.beta")
    else:
        beta = APPLIANCE_DPO_BETA if settings.beta is None else settings.beta
    args = DPOConfig(
        **trainer_arguments(recipe, output_dir, budget),
        max_length=settings.max_length,
        beta=beta,
    )
    peft_config = peft_config_for(recipe, model)
    eval_dataset = dev_dataset_for(recipe, tokenizer) if settings.select_best else None
    # The frozen reference is constructed here and passed in, rather than left to
    # DPOTrainer's auto-instantiation from the policy's config path
    # (`dpo_trainer.py:919-935`). Loading both models up front is the shape
    # `examples/anchored_dpo.py` runs, and passing the reference explicitly is
    # what lets the anchor name its reference honestly instead of inferring one.
    # Under LoRA, TRL uses the adapter-disabled policy and nothing is loaded; on the unsloth
    # engine the model arrives with its adapter (no peft_config), and TRL references a frozen
    # copy of that freshly initialised adapter (dpo_trainer.py:654-680).
    reference = None
    if recipe.lora is None:
        reference_source, reference_revision = hub_source(recipe.model)
        # The policy's class: DPO trains text rows (loaders refuses it beside images).
        reference = loaders("dpo", None)[0].from_pretrained(
            reference_source,
            revision=reference_revision,
            **_model_options(recipe),
            **_dequantized(recipe),
        )
        template = template_source(recipe)
        if template is not None:  # the policy's vocabulary, which the clone resized
            from trl import clone_chat_template

            reference, _, _ = clone_chat_template(reference, tokenizer, template)
    if not compiled.needs_anchor_tier:
        # Nothing declared needs the anchor tier (no frozen-probe signal, no
        # anchor.lambda): TRL's own trainer, as the recipe
        # declares it (control omitted, or guardrails alone).
        from trl import DPOTrainer

        return DPOTrainer(
            model=model,
            ref_model=reference,
            args=args,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    return ActuatorDPOTrainer(
        model=model,
        ref_model=reference,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        **_anchor_arguments(compiled, tokenizer, anchor_lambda_override),
    )


def _anchor_arguments(
    compiled: CompiledRecipe, tokenizer: Any, anchor_lambda_override: float | None
) -> dict[str, Any]:
    """The anchor tier's keyword arguments, for either anchored trainer
    (``trainers.AnchorTier``): the probes, the drift variant, the starting lambda and which
    readings ride the probe forward, all from the compiled recipe."""
    from actuator.adapters.trl.trainers import AnchorProbes

    texts, ids = _anchor_texts(compiled)
    variant = _anchor_variant(compiled)
    return {
        "anchor_probes": AnchorProbes.from_texts(
            texts, tokenizer, max_length=MAX_LENGTH, ids=ids
        ),
        "anchor_metric": variant,
        # The knob's DECLARED default, not this module's idea of one. AnchorState
        # starts `lam` at 0.0 on its own, so without this `bounds: [0.5, 2.0]`
        # would give `lam_in_force: 0.0` for the whole run -- below the declared
        # minimum, with no warning. Bounds are the one quantity about the actuated
        # scalar a recipe MAY state, and schema.py calls a silently-ignored key "a
        # setting its author believes is switched on".
        "anchor_lambda": (
            _knob_default(compiled, "anchor.lambda")
            if anchor_lambda_override is None
            else float(anchor_lambda_override)
        ),
        # Only when the compiled recipe declared it. A softmax over the probe
        # batch is cheap, but a measurement nobody consumes is still a number in
        # the record that no controller ever read.
        "measure_entropy": "policy/entropy" in compiled.config.get("signals", {}),
        # The probes' own loss, on the same rule and from the same forward.
        "measure_loss": "probe/loss" in compiled.config.get("signals", {}),
    }


def _knob_default(compiled: CompiledRecipe, knob: str) -> float:
    """The declared starting value for one knob, from the compiled KnobSpec."""
    spec = dict(compiled.config.get("knobs", {})).get(knob) or {}
    return float(spec.get("default", spec.get("min", 0.0)))


def _validate_mask_policy(pack: Any) -> None:
    """Check a pack's ``mask_policy`` against the one masked-KL kernel's ``MaskPolicy``.

    The pack declares the policy as a string, because a probe pack has to be
    loadable with no trainer stack; this is the point of use, where the enum
    exists, so it is where the declaration is checked. That keeps the six policies
    declared in exactly one place (``actuator.sensors.kl.MaskPolicy``) instead of
    copied into the pack format where the two could drift apart.

    **The distillation tier consumes it.** The policy binds the *KL* kernel, and
    the distillation tier produces ``probe.kl``:
    ``actuator.adapters.trl.distill.ActuatorDistillTrainer`` hands this exact
    string to its probe-KL sensor as its ``mask_policy``, so
    which positions the preservation term is computed over is the pack's
    declaration rather than a caller's default. On a ``dpo`` transform it is
    validated-and-not-consumed: hidden-state drift is pooled at the last
    real token and takes no mask policy at all.
    """
    from actuator.sensors.kl import MaskPolicy

    try:
        MaskPolicy(pack.mask_policy)
    except ValueError:
        raise ValueError(
            f"probe pack {pack.name!r} declares mask_policy={pack.mask_policy!r}, "
            f"which is not one of {[p.value for p in MaskPolicy]}. Masking is one kernel "
            f"taking an explicit policy; a pack naming a policy that does not exist would "
            f"be scored in whatever frame the caller happened to pass."
        ) from None


ANCHOR_PROBE_COUNT = 8
"""How many of the pack's prompts the fast drift PV is computed over.

A subset, not the whole pack: the anchor forward runs inside ``compute_loss`` on
**every** step, so its cost is the run's cost. The slow-loop score still uses the
whole pack -- these are the fast PV, and the slow task metric is never a fast PV."""


def _anchor_texts(
    compiled: CompiledRecipe, *, count: int = ANCHOR_PROBE_COUNT
) -> tuple[list[str], list[str]]:
    """The probe texts a frozen-probe sensor measures on, and their ids.

    Taken from the pack the controller regulates, so the property being *measured*
    and the property being *preserved* are the same prompts rather than two sets
    that happen to share a name. The ids ride into the audit record, which is what
    lets a receipt say which probes a number came from.

    ``count`` is the tier's own subset size — eight for the anchor's drift,
    :data:`KL_PROBE_COUNT` for the distillation tier's KL — because the two pay
    different per-probe costs. One function, because "which pack does this run
    measure on" is one fact.
    """
    pack = _regulated_pack(compiled)
    chosen = pack.prompts[:count]
    return [p.text for p in chosen], [p.id for p in chosen]


def _regulated_pack(compiled: CompiledRecipe) -> Any:
    """The probe pack the compiled recipe says a loop regulates, loaded and checked."""
    from actuator.probes import load_pack

    name = compiled.regulated_probe
    if name is None:
        raise ActuatorDefect(
            "the anchor tier was built for a recipe whose compiled form regulates "
            "no probe pack. `compile_recipe` resolves that once, over the assembled "
            "controllers, and `build_trainer` reads it, so reaching here means the "
            "two disagree. That is a defect in Actuator -- but note that a RECIPE "
            "selects this path, so the run has already been paid for: whatever "
            "shape reached here should have been refused at compile, and the "
            "missing refusal is the bug to fix, not this raise."
        )
    pack = load_pack(name)
    _validate_mask_policy(pack)
    return pack


def _anchor_variant(compiled: CompiledRecipe) -> str:
    """``mse`` or ``cosine``, for the pack the compiled recipe says is regulated.

    Reads :meth:`CompiledRecipe.anchor_binding`, which walks the recorded
    ``regulates`` linkage — the same one ``_anchor_texts`` above uses. Walking
    ``recipe.preserve`` itself, matching by probe name, would be another
    derivation of "which entry does this loop regulate". It could not diverge
    today, because it starts from ``regulated_probe`` and one wire carries one
    entry — but "cannot diverge today" holds only until something moves.
    """
    binding = compiled.anchor_binding()
    return (binding.variant or "mse") if binding is not None else "mse"


def run_profile(model: Any, seed: int = 0) -> RuntimeProfile:
    """A run's own measurement when its recipe declares no ``evaluation:`` profile.

    The model's device and dtype as it stands, greedy, :data:`MAX_NEW_TOKENS`, the probe
    text as written. ``actuator eval`` with the same device and dtype reproduces it from
    the run's export: one generation path for every measurement."""
    from importlib.metadata import version

    dtype = str(model.dtype).removeprefix("torch.")
    return RuntimeProfile(
        version("transformers"), model.device.type, dtype, MAX_NEW_TOKENS,
        apply_chat_template=False, seed=seed,
    )


def generate_all(
    model_id: str, packs: Mapping[str, ProbePack], *, seed: int, device: str,
    dtype: str | None, profile: RuntimeProfile | None = None, tokenizer_id: str | None = None,
) -> tuple[dict[str, list[str]], tuple[str, str]]:
    """One model load, every pack, scored by :func:`generate_with`.

    The model is loaded in ``dtype`` (``None``: the checkpoint's own) on ``device`` and
    scored under ``profile`` or its :func:`run_profile`. Returns the completions and the
    device and dtype read off the model that produced them."""
    import torch
    from transformers import set_seed

    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    set_seed(seed)
    models, tokenizers = loaders(None, None)  # probe packs are text
    tokenizer_source, tokenizer_revision = hub_source(tokenizer_id or model_id)
    tokenizer = tokenizers.from_pretrained(tokenizer_source, revision=tokenizer_revision)
    options = {"dtype": getattr(torch, dtype)} if dtype else {}
    model_source, model_revision = hub_source(model_id)
    model = models.from_pretrained(model_source, revision=model_revision, **options)
    model.to(device)
    reading = run_profile(model, seed)
    return generate_with(model, tokenizer, packs, profile=profile or reading), (
        reading.device, reading.dtype)


def saved_dir(trainer: Any) -> Path:
    """The folder :func:`gather_sharded` and :func:`gather_adapter` save the trained model into:
    the trainer's scratch directory (``actuator_scratch``, which :func:`build_trainer` sets),
    never the run's checkpoints folder, which is the trainer's ``output_dir`` under
    ``training.save_steps`` (:func:`_output_dir`). A sharded LoRA run's adapter is copied from
    here."""
    return Path(getattr(trainer, "actuator_scratch", trainer.args.output_dir))


def discard_scratch(trainer: Any) -> None:
    """Remove ``trainer``'s scratch folder now (``actuator_scratch``, which :func:`build_trainer`
    sets), instead of when the trainer is collected or the interpreter exits; then wait until the
    progress rows it queued are written (``progress.ROWS``): a run ended by Ctrl-C or SIGTERM ends
    its process with no exit handler, and this runs however the training ends. Calling it twice,
    or after that finalizer has run, does nothing. It never raises over the exception a caller's
    ``finally`` is handling: a folder already gone is no error, and one that cannot be removed is
    left where it is.

    It calls the finalizer :func:`build_trainer` registers for the folder
    (``actuator_scratch_finalizer``): a ``weakref.finalize`` runs its callback at most once, and
    calling it again, or after it ran, returns ``None`` and does nothing (the ``weakref``
    documentation, "finalize"). The callback is ``tempfile.TemporaryDirectory.cleanup``, which
    removes the folder with the standard library's own handling of what cannot be removed at
    first (a read-only file is made writable and removed), passes over a folder already gone
    (CPython 3.12 ``tempfile.py``, its ``_rmtree``'s ``FileNotFoundError`` branch), and, made
    with ``ignore_cleanup_errors``, ignores any other failure to remove it. The rows are written
    in a ``finally`` of that removal, so a second Ctrl-C during it leaves them written.

    A container task set's task containers are not stopped here: the launcher removes them once
    the training stage has ended, however it ended (``cli/launch.after_playing``)."""
    from actuator.adapters.trl.progress import ROWS

    try:
        trainer.actuator_scratch_finalizer()
    finally:
        ROWS.flush()  # a failure to write them is raised at the end of training, never over another


def gather_sharded(trainer: Any, recipe: ApplianceRecipe, *, writer: bool) -> Any:
    """Under FSDP, a full fine-tune's trained model whole on the writer rank's CPU; ``None`` on
    every other rank.

    Every rank calls transformers' own FSDP save (``Trainer.save_model``, transformers 5.15.1
    ``trainer.py:3815-3819``: accelerate gathers the whole model's state dict into the writer's
    CPU memory, ``accelerator.py:4055-4059``, and the main process writes it) into
    :func:`saved_dir`, and the writer loads it back with the class it trained as
    (:func:`_classes`). Axolotl's ``merge-sharded-fsdp-weights`` does the same for a
    full fine-tune: it loads the whole state dict too
    (``cli/merge_sharded_fsdp_weights.py:55-67`` at 0ffa4cc). A LoRA
    run gathers its adapter alone (:func:`gather_adapter`)."""
    saved = str(saved_dir(trainer))  # save_model takes a str
    trainer.save_model(saved)
    if not writer:
        return None
    loader, _ = _classes(recipe, images=_images(recipe))
    return loader.from_pretrained(saved, **_model_options(recipe))


def gather_adapter(trainer: Any, *, writer: bool) -> None:
    """Under FSDP, a LoRA run's trained adapter written into :func:`saved_dir` by the writer rank,
    with no whole model gathered: ``Trainer.save_model`` gathers the whole model, base included,
    into the writer's CPU memory and then writes the adapter alone (``trainer.py:3815-3819`` ->
    ``accelerator.py:4055-4059``). Every rank takes part, since each gather is a
    collective.

    torch's own gather of the trained parameters only, ``get_model_state_dict`` with
    ``StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)``
    (torch 2.13 ``distributed/checkpoint/state_dict.py:106-108``: frozen parameters are dropped,
    ``:549-555``, before the full gather to rank 0's CPU, ``:475-486``): the LoRA weights,
    ``modules_to_save`` (a reward model's score head, a layer trained whole) and trainable tokens,
    all trainable: every key PEFT's save takes, since it adds no embedding layer of its own
    (``save_embedding_layers`` is ``False``, set on the model by :func:`build_trainer`). Written by
    PEFT's own ``save_pretrained`` with that state dict, the call transformers' FSDP save ends in
    (``trainer.py:3852-3876``), so the adapter holds what it held under the whole gather. This is
    the method of Axolotl's ``save_fsdp2_lora_adapter`` (``train.py:332-341``,
    ``integrations/expert_parallel/shard.py:700-760`` at 0ffa4cc, which gathers the ``lora_``
    parameters alone) and prime-rl's adapter-only save, through torch's option."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    model = trainer.model  # sharded in place by FSDP2; transformers' FSDP save passes the same
    trained = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    state = get_model_state_dict(model, options=trained)
    if writer:
        model.save_pretrained(str(saved_dir(trainer)), state_dict=state)


def place(model: Any, device: str, dtype: str | None) -> Any:
    """``model`` on ``device`` in ``dtype`` (``None`` keeps its own): the trained model put
    under the numerics the untouched one was scored in."""
    import torch

    return model.to(device=device, dtype=getattr(torch, dtype) if dtype else None)


def generate_with(
    model: Any, tokenizer: Any, packs: Mapping[str, ProbePack], *, profile: RuntimeProfile | None = None,
) -> dict[str, list[str]]:
    """Score an already-loaded model through ``generate_rows``: greedy, in batches of the
    profile's ``evaluation.batch_size`` prompts (a pack with a grammar one at a time),
    untruncated, under ``profile`` or the model's :func:`run_profile`. The one path for
    the reference, the final measurement, the mid-run samples and ``actuator eval``.

    Probe packs are text, so a run on rows with images, whose tokenizer is the processor it
    trains with (:func:`build_trainer`), scores them through the tokenizer that processor holds,
    the text part TRL reads from it too (``sft_trainer.py:1011-1013``)."""
    from dataclasses import replace

    from transformers import ProcessorMixin

    from actuator.adapters.inference.transformers import generate_rows

    if isinstance(tokenizer, ProcessorMixin):
        tokenizer = tokenizer.tokenizer
    profile = profile or run_profile(model)
    # Stage probes can be a subset of the workflow workload. Keep the exact
    # generation settings and only omit grammars for requests not being made.
    selected = replace(profile, grammar_schemas={k: v for k, v in profile.grammar_schemas.items() if k in packs})
    rows, _timing = generate_rows(model, tokenizer, packs, selected)
    return {name: [r["completion"] for r in rows if r["pack"] == name] for name in packs}


def sampling_callback(host: Any, samples: dict[str, list[float]]) -> Any:
    """Record the declared fast PVs once per optimizer step, off the **host's own** readers.

    Used by the WARM window: SETPOINT_CAL resolves a setpoint inside the range the
    fast PV actually reaches, so something has to observe that range while nothing
    is steering. ``nan`` readings are dropped rather than recorded as zero — a
    non-finite reading is a measurement that did not happen, and averaging it in
    as 0.0 would widen the range with a number nobody measured.

    **It reads ``host.signal_fns``, which is the same map the controllers read.**
    Reaching into ``trainer.actuator_anchor.last_drift`` and recording it under the
    literal key ``probe/drift`` instead would be a second derivation of "which wire
    does WARM sample", and a narrower one: a recipe whose fast PV was ``entropy`` or
    ``probe.kl`` (both legal ``SENSOR_GRAMMAR`` entries) would compile, pay for the
    reference measurement and the whole WARM window, and then find a range with ``n: 0``.
    That is not "the plant did not move"; it is "nothing samples this wire".
    Reading the producer table means the two cannot disagree — if a controller can
    see a signal, WARM can sample it.
    """
    import math

    from transformers import TrainerCallback

    class _Sample(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # `global_step` has already been incremented for the step that just
            # finished, and the adapter's own control point makes the index
            # 0-based again; the sample only needs a step to hand the reader, and
            # the reader is a closure over the trainer either way.
            step = max(0, int(state.global_step) - 1)
            for wire, series in samples.items():
                reader = host.signal_fns.get(wire)
                if reader is None:
                    continue
                value = float(reader(host, step))
                if not math.isnan(value):
                    series.append(value)
            return control

    return _Sample()


def probe_score_callback(
    trainer: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    items: Mapping[str, Sequence[int]],
    *,
    every: int,
    path: Path | None,
    profile: RuntimeProfile | None = None,
) -> Any:
    """Every ``every`` optimizer steps, score each pack on its declared items.

    Every rank scores (generation through a sharded model needs each one); only a
    ``path`` is written to, and the run gives one to its writer rank alone.
    One row per pack per scoring is appended to ``path``, newline-terminated, as the
    scoring finishes, by the progress rows' own thread (``progress.ROWS``): ``step``
    (optimizer steps done), ``probe``, ``items`` (the declared indices), ``per_probe`` (the
    pack's own score per item, in that order) and ``wall_seconds`` (since training began).
    The instrument is the final measurement's, :func:`generate_with` and
    ``ProbePack.score`` on the model as it is training.
    """
    import time
    from dataclasses import replace

    from actuator.adapters.trl.progress import ROWS, RowsCallback

    subsets = {
        name: replace(packs[name], prompts=tuple(packs[name].prompts[i] for i in indices))
        for name, indices in items.items()
    }
    options = {"profile": profile} if profile is not None else {}

    class _ProbeScores(RowsCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % every:
                return control
            seconds = time.perf_counter() - self.started
            completions = generate_with(trainer.model, tokenizer, subsets, **options)
            if path is None:
                return control
            rows = [
                {"step": state.global_step, "probe": name, "items": list(items[name]),
                 "per_probe": list(pack.score(completions[name]).per_probe),
                 "wall_seconds": seconds}
                for name, pack in subsets.items()
            ]
            ROWS.put(path, "".join(json.dumps(row) + "\n" for row in rows))
            return control

    return _ProbeScores()


def qualification_sampling_callback(
    host: Any,
    trainer: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    pairs: Sequence[tuple[str, str, str]],
    *,
    every: int,
    rows: list[dict[str, Any]],
    profile: RuntimeProfile | None = None,
) -> Any:
    """One checkpoint of paired qualification evidence every ``every`` steps.

    The transport half of the qualification-sampling producer; the policy half —
    which pairs, what cadence, the artifact, the refusals — lives in
    ``actuator.recipes.flows``, which owns the run loop. It lives here beside
    :func:`sampling_callback` for the same reason that does: a ``TrainerCallback``
    subclass is trainer-stack code, and the recipes package needs only the base
    dependencies (pydantic+pyyaml).

    Per pair ``(wire, probe, registry)``: the fast PV is read off
    ``host.signal_fns`` — the exact producer table the controllers read, the
    seam :func:`sampling_callback` already uses for WARM — and the slow ground
    truth is the pack's greedy score on the model through the same
    :func:`generate_with` the final measurement uses (it restores train mode), on
    the model as it trains: the final measurement first places the model under the
    scoring numerics, a mid-run sample cannot without changing what trains.

    **The two halves are measured on the same parameters, and that took two
    events** (the convention is stated once, in
    :data:`actuator.recipes.flows.QUALIFICATION_ALIGNMENT`, and written into the
    artifact). Every fast PV in this adapter is a reading the step's own forward
    pass produced: ``anchor_drift_signal`` hands over the value cached in
    ``compute_loss``, and gradient-domain sensors are read at
    ``on_pre_optimizer_step``. Both describe the parameters that entered the
    step. ``trainer.model`` at ``on_step_end``, however, has already been
    updated by ``optimizer.step()`` (transformers 5.15.0
    ``trainer.py:1785-1799``), so scoring the probe there would pair ``PV(theta_k)``
    with ``truth(theta_k+1)`` — the series offset by one interval, a genuinely
    tracking sensor measured at lag 1 and attenuated toward refusal.

    So the ground truth is scored at ``on_step_begin`` — the parameters that are
    about to be used for this step's forward pass, ``state.global_step`` still
    naming it (``trainer.py:1746-1747``, incremented only at ``:1797``) — and
    the row is completed at ``on_step_end`` with the PV that same step produced.
    Pairing ``rows[k]["truth"]`` with ``rows[k+1]["pv"]`` instead would align
    only at cadence 1, and reading the PV *after* the update is not something
    any host offers. The generation stays at a point where ``model.zero_grad()``
    has already run, so it costs no gradient-resident memory and sits outside
    the sense/prevent/actuate window.
    """
    from transformers import TrainerCallback

    probes = sorted({probe for _, probe, _ in pairs})
    options = {"profile": profile} if profile is not None else {}

    class _QualificationSample(TrainerCallback):
        def __init__(self) -> None:
            super().__init__()
            self._pending: dict[str, Any] | None = None

        def on_step_begin(self, args, state, control, **kwargs):
            step = int(state.global_step)
            if step % every:
                return control
            completions = generate_with(
                trainer.model, tokenizer, {p: packs[p] for p in probes}, **options
            )
            self._pending = {
                "step": step,
                "truth": {p: packs[p].score(completions[p]).fraction for p in probes},
            }
            return control

        def on_step_end(self, args, state, control, **kwargs):
            # The pending half is always THIS optimizer step's. `on_step_begin`
            # opens a gradient-accumulation group and `on_step_end` closes the
            # same one (transformers `trainer.py:1746` / `:1799`), no parameter
            # update happens between them, and the loop cannot open a second
            # group without closing the first — so a pending measurement can
            # never meet a later step's PV. A run that stops mid-group (a halt,
            # an epoch break with accumulation outstanding) simply never
            # completes the row: a missing checkpoint, which the gate handles as
            # one fewer innovation, rather than a wrongly paired one.
            pending, self._pending = self._pending, None
            if pending is None:
                return control
            step = int(pending["step"])
            pv: dict[str, float] = {}
            for wire, _probe, _registry in pairs:
                reader = host.signal_fns.get(wire)
                pv[wire] = float(reader(host, step)) if reader else float("nan")
            rows.append({"step": step, "pv": pv, "truth": pending["truth"]})
            return control

    return _QualificationSample()


def quiet_backend_logging() -> None:
    """Silence transformers' own narration. Actuator's warnings are untouched."""
    import transformers

    transformers.utils.logging.set_verbosity_error()
