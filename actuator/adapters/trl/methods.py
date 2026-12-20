"""KTO, ORPO, GRPO, reward models and on-policy distillation for the appliance, and LoRA:
TRL's own trainers, built from a recipe.

Nothing here is a training algorithm. Each builder hands TRL's trainer the model,
tokenizer, dataset, development rows, output directory and step budget that
:func:`actuator.adapters.trl.appliance.build_trainer` already prepared (the model loaded as
:func:`model_class` says), with the
recipe's resolved training settings (``ApplianceRecipe.trainer_settings``: ``training:``,
else the appliance's fixture values) and, when ``lora:`` is declared, PEFT's
``LoraConfig`` through TRL's own ``peft_config`` (:func:`peft_config_for`; ``lora:`` and every
``lora_args`` key, :func:`lora_kwargs`). A coefficient
the recipe does not declare is TRL's own default (``beta`` 0.1 on KTO and ORPO, 0.0 on
GRPO).

**A reward model** (``transform.kind: reward``) is TRL's ``RewardTrainer`` on preference
pairs: a sequence classifier with one output, the reward (:func:`model_class`). Trained, it is
merged and exported like any run, and ``rm:<its directory>`` rewards GRPO with it
(:func:`model_reward`). **On-policy distillation** (``distill`` with
``training.distill_on_policy``) is TRL's ``DistillationTrainer``: the student writes the
answers, with vLLM when ``training.use_vllm`` is on, and learns the teacher's next-token
distribution on them; the off-policy tier is ``appliance._distill``.

**ORPO's pairs are bounded to ``max_length``** before its trainer is built
(:func:`pairs_within`, the stand-in for fixes TRL 1.14.2 lacks), and the receipt counts the
pairs cut and left out.

**KTO gets its reference model explicitly**, as ``_dpo`` does, unless LoRA trains it
(``lora:``, on any engine): KTOTrainer's automatic reference (``kto_trainer.py:922-938``)
reloads the policy's ``config._name_or_path``, which would load the Hub's ``main`` rather than
the revision the recipe pins. Under LoRA TRL loads nothing: on the trl and actuator engines it
applies the adapter itself and scores the reference with the adapter disabled (``:1348-1352``);
on the unsloth engine the model arrives with its adapter (no ``peft_config``,
:func:`peft_config_for`), and TRL references a frozen copy of that freshly initialised adapter
(``:705-733``), as DPO's does (``dpo_trainer.py:654-680``).

**A LoRA run trained under FSDP2 or on a 4-bit base is merged after its training stage**, in a
process of its own that the launching process starts (:func:`merged_export`): the stage writes
the adapter and what the merge reads off the trained model (:func:`trained_config`) and exits,
and the base is loaded on the run's GPUs first and the remainder in this computer's memory
(:func:`merge_onto_base`). So the final export of a LoRA run under FSDP2 does not gather the
whole model into host memory (``appliance.gather_adapter``), and a 4-bit run's merge does not
reload it whole there; four loads still hold the whole model in host memory: FSDP2's own load
of an unquantized base, a zeroed copy on every process but the first (TRL's ``fsdp2.yaml``,
``fsdp_cpu_ram_efficient_loading``; transformers 5.15.1 ``modeling_utils.py:4744-4751``), each
checkpoint a LoRA run under FSDP2 saves
(``training.select_best``, ``training.save_steps``: transformers' ``Trainer.save_model`` gathers
the whole model to the writer's CPU, 5.15.1 ``trainer.py:3093``, ``:3815-3818``),
``--fsdp-offload``, whose ``CPUOffloadPolicy`` keeps every rank's shard in host
memory while it trains (torch 2.13 ``fsdp/_fully_shard/_fsdp_api.py:183-189``), and a merge base
with a cloned chat template whose placement spills past the GPUs (``measure._spread`` resizes it
whole in host memory before placing it). A one-process
16-bit run merges its live model on its GPU (:func:`merge_lora`).

**GRPO is rewarded by ``transform.reward``** (:mod:`actuator.probes.reward`): probe
packs' deterministic rubrics, built-in RL environments (``env:<name>``), LLM-as-a-judge
graders (``judge:<model_or_spec>``), TRL's reward functions, reward models (``rm:``) and
the user's own functions, weighted through TRL's ``reward_weights``. **It generates with
vLLM** when ``training.use_vllm`` is on, in TRL's colocate mode (vLLM inside the training
process, on its GPUs), server mode (``trl vllm-serve`` on a GPU of its own, which the
launcher starts), or ``async``: the decoupled asynchronous rollout orchestrator
(``async_grpo.AsyncAgenticGRPOTrainer``, supporting multi-GPU DDP/FSDP2, multi-turn
environments, ``AdvRangeGate`` zero-variance oversampling, token-level trajectory stitching,
and off-policy IcePop/IPO/PPO/CISPO loss); :func:`vllm_unavailable` says why a machine
cannot. On the actuator engine, except for ``async``, the trainer is
``async_grpo.ActuatorGRPOTrainer``: TRL's, with single-GPU GRPO optimizations (chunked fp32
adapter fold into colocated vLLM's weights, no redundant old-policy forward, and
zero-advantage row dropping with exact rescaling). Each prompt gets TRL's default
``num_generations`` answers unless ``trainer_args`` sets it, whatever the batch;
:func:`group_size_problem` says, before anything is spent, when a step's answers would not
fill whole groups. Environments come from built-in zero-config RL environments
(``transform.environment: env:<name>``), Prime Intellect ``verifiers`` packages
(``transform.environment: vf:<name>``), Harbor container task sets
(``transform.environment: harbor:...``), or the user's own files (``transform.tools``,
``transform.environment``; :mod:`actuator.adapters.trl.environments`). With
``training.select_best`` it scores the development rows (or tasks) each epoch and keeps the
checkpoint with the highest mean reward (:func:`best_metric`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import functools
import inspect
import itertools
import json
import logging
import math
import os
import re
import sys
import urllib.parse
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command
from actuator.recipes.memory import (
    _is_linear_like_module,
    _matches_exclude_modules,
    is_shared_backbone_targets,
    resolve_shared_backbone_modules,
    validate_init_adapter_envelope,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source

logger = logging.getLogger(__name__)

__all__ = [
    "HF_WEIGHTS",
    "InitAdapterRefModelProxy",
    "LOADER_FILES",
    "abort_fetch",
    "apply_antidoom_to_dataset",
    "apply_boost_weighting_to_dataset",
    "apply_graceful_abstention_to_rewards",
    "best_metric",
    "build_graft_sft_trainer",
    "build_method_trainer",
    "dpo_loss_type_kwargs",
    "drop_page_cache",
    "embedding_layers_problem",
    "group_size_problem",
    "install_packed_gguf_loss",
    "load_init_adapter",
    "lora_args_problem",
    "lora_kwargs",
    "merge_lora",
    "merge_onto_base",
    "merged_export",
    "model_class",
    "model_reward",
    "name_as_recipe",
    "names_embeddings",
    "pairs_within",
    "peft_config_for",
    "pinned_snapshot",
    "refuse_new_tokens",
    "source_binding",
    "template_tokens_problem",
    "trained_config",
    "trl_reward",
    "uses_harness_sleep_wake",
    "validate_init_adapter_envelope",
    "vllm_unavailable",
    "vllm_weights_unavailable",
]

LOADER_FILES = (
    "*.json",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
)
"""The config and tokenizer files a model loader reads beside the weights: mlx-lm's own
``DEFAULT_ALLOW_PATTERNS`` (mlx-lm 0.32.2 ``mlx_lm/utils.py:250-260``) less its weight files,
which each loader names for itself (:func:`pinned_snapshot`)."""

HF_WEIGHTS = ("model*.safetensors", "pytorch_model*.bin")
"""A transformers checkpoint's weights, as transformers names them and their shards
(``SAFE_WEIGHTS_NAME``, ``WEIGHTS_NAME``, transformers 5.15 ``utils/__init__.py:279-282``):
safetensors first, then ``.bin``, the two forms vLLM's loader takes, in its order (vLLM 0.30.0
``model_executor/model_loader/default_loader.py:167``). For vLLM and TRL's reloads by name; a
repository's other copies of the weights (``consolidated.safetensors``, a Llama repository's
``original/*.pth``) stay on the Hub."""


def pinned_snapshot(
    model: str,
    weights: Sequence[str],
    *,
    on_bytes: Callable[[int, int], None] | None = None,
    gguf_file: str | None = None,
) -> Path:
    """The model's files at its pinned revision as a local directory, for the loaders that take
    no revision or drop it: mlx-lm (``lora.py:347-351``), Unsloth's vLLM route
    and TRL's reloads by name (:func:`_name_by_snapshot`), and the run's
    download step (``flows.download``). A local path is returned as it is. A Hub id's snapshot is
    the Hub cache's, with the :data:`LOADER_FILES` and the caller's ``weights`` that are missing
    fetched (``huggingface_hub.snapshot_download``, 1.27.0 and the lock's 1.32.0
    ``_snapshot_download.py``); ``weights`` are tried in order and the first the snapshot holds is
    used, as vLLM tries its own (``model_loader/weight_utils.py:533-550``). Offline, only the
    cache is read (``local_files_only``): ``snapshot_download`` does not follow offline mode
    itself for a commit-hash revision, which skips the cache-only branch (1.32.0 ``:269-273``,
    ``:310``) and lists the repository's files when no listing is cached (``:393-405``).

    The folder ``snapshot_download`` returns is not the Hub's listing when the Hub could not be
    asked (an unpinned revision falls back to the cached folder as it is, ``:283-300``,
    ``:310-340``, ``:566-571``), so when it holds none of ``weights`` the Hub's own answer
    decides: ``HfApi().model_info`` at that revision, whose ``siblings`` are the files the
    revision holds (``hf_api.py:3250-3322``, parsed at ``:1068-1090``; by name,
    ``RepoSibling.rfilename``, ``:749-758``, their metadata left out by default, ``:3278-3280``),
    matched by the library's own pattern rule (``utils/_paths.py:67-170``, the one
    ``snapshot_download`` filters with). A failure of that call is the fetch's, left to the
    download step's one rule (``flows.download``): ``errors.plain_error`` names its offline
    (``OfflineModeIsEnabled``, ``utils/_http.py:283-285``), network (httpx's ``TransportError``)
    and access errors (``RepositoryNotFoundError`` and ``GatedRepoError``, ``:858``,
    ``:903-923``). Then: the Hub lists the weights and the copy here lacks them, so the download
    did not complete; or the Hub lists ``.bin`` weights only and the caller reads safetensors
    only (the mlx engine); or the revision holds no weights a loader reads (a repository of GGUF
    files, for one). Each is one plain refusal.

    ``on_bytes(done, total)``: called with the bytes written so far and the bytes to write, as
    ``snapshot_download`` reports them (:func:`_byte_bars`), for a caller that shows them
    (``flows.download``); ``None``, the library's own bars alone."""
    from huggingface_hub import HfApi, is_offline_mode, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    from actuator.recipes.pipeline import FlowError

    source, revision = hub_source(model)
    local = Path(source).expanduser()
    if local.exists():
        return local
    if gguf_file:
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        weights = expand_gguf_shard_patterns(gguf_file)
    bars = None if on_bytes is None else _byte_bars(on_bytes)

    def fetched(patterns: list[str]) -> Path:
        # A Hub that cannot be reached leaves the cache to answer, by the library's own rule for
        # an unpinned revision (httpx's ConnectError and TimeoutException, 1.33.0 ``:283-286``),
        # which a commit-hash revision skips: it lists the repository's files when no listing is
        # cached (``:393-405``) and that error is not caught. From the cache, a snapshot its
        # cached listing shows incomplete, or none, is the library's LocalEntryNotFoundError.
        # httpx is the Hub client's, read from ``sys.modules`` as ``errors`` reads it.
        asked = {"revision": revision, "allow_patterns": patterns, "tqdm_class": bars}
        if not is_offline_mode():
            import sys

            try:
                return Path(snapshot_download(source, **asked))
            except Exception as exc:
                httpx = sys.modules.get("httpx")
                cut = () if httpx is None else (httpx.ConnectError, httpx.TimeoutException)
                if not isinstance(exc, cut):
                    raise
        return Path(snapshot_download(source, local_files_only=True, **asked))

    if not weights:
        return fetched(list(LOADER_FILES))
    is_gguf_weights = any(str(pat).lower().endswith(".gguf") for pat in weights)
    if is_gguf_weights:
        patterns = [*weights, "tokenizer*.json", "tokenizer.model", "special_tokens_map.json", "chat_template*.jinja"]
        folder = fetched(patterns)
        if any(any(folder.glob(pattern)) for pattern in weights):
            return folder
    else:
        for pattern in weights:
            folder = fetched([*LOADER_FILES, pattern])
            if any(folder.glob(pattern)):
                return folder
    info = HfApi().model_info(source, revision=revision)  # its failure is the fetch's: not caught
    listed = [sibling.rfilename for sibling in info.siblings or ()]

    def holds(patterns: Sequence[str]) -> bool:
        matched = filter_repo_objects(items=listed, allow_patterns=list(patterns))
        return next(matched, None) is not None

    files = " or ".join(weights)
    if holds(weights):
        raise FlowError(
            f"The download of {model} did not complete: the Hub lists its weights ({files} "
            f"files), and this computer's copy does not hold them. Check the network and the free "
            f"disk, then run again. Nothing was run."
        )
    if holds(("pytorch_model*.bin",)) and "pytorch_model*.bin" not in weights:
        raise FlowError(
            f"{model} keeps its weights as .bin files (pytorch_model*.bin), and the Mac engine "
            f"(training.engine: mlx) reads safetensors weights only. Train it on the TRL engine, "
            f"which reads them: training.engine: trl in the recipe, or actuator train --engine "
            f"trl. Nothing was run."
        )
    if is_gguf_weights:
        raise FlowError(
            f"{model} holds no GGUF files matching {files} at that revision. Check --gguf-file "
            "against the repository's file list. Nothing was run."
        )
    if holds(("*.gguf", "*/*.gguf")):
        raise FlowError(
            f"{model} is a GGUF repository (holds .gguf files rather than safetensors weights). "
            "Pass --gguf-file <quant/model.gguf> to train a packed GGUF directly, or name the "
            "original 16-bit model repository. Nothing was run."
        )
    raise FlowError(
        f"{model} holds no transformers weights ({files} files) at that revision, so there is "
        f"no model to load. Name a Hugging Face transformers repository or pass --gguf-file for "
        f"a GGUF repository. Nothing was run."
    )


_NO_ABORT: list[bool] = []
"""Non-empty once :func:`abort_fetch` has said that it cannot end a transfer (a stop calls it again
and again, and says so once)."""


def abort_fetch() -> None:
    """End the file transfers :func:`pinned_snapshot` has under way in this process, for a stop
    that must not wait for them. ``snapshot_download`` fetches on threads of its own and, when
    the thread that called it is interrupted, waits for every file already started
    (huggingface_hub 1.32.0 ``utils/tqdm.py:434-448``: the thread pool is left only once its
    workers end). The library ends a transfer itself only on Ctrl-C in the thread that fetches
    (``file_download.py:597-599``, ``abort_xet_session``), which a snapshot's fetching threads
    never see; this makes the same call. A transfer under way then fails where it is, and the
    library removes the file it was writing (``file_download.py:2035-2039``; a file is fetched
    under a name of its own and never continued, so one left behind is only lost space). The
    call ends the transfers open when it is made: a file whose transfer opens after it gets a
    new session (``utils/_xet.py:267-300``), so a stop makes this call again until the download
    has been left (``cli/launch.first_on_sigterm``).

    Measured on an 8 GB model, SIGTERM 12 s in (huggingface_hub 1.33.0, hf_xet 1.8.0): with this
    call the stop left ``snapshot_download`` 3.5 s later and no part-written file remained;
    without it the download was still running 33 s later, and killed there it left 2.7 GB in two
    part-written files.

    What it does not end, which is waited for as before: a file coming over plain HTTP (the Hub
    serves weight files over Xet; plain HTTP is ``HF_HUB_DISABLE_XET``, no ``hf_xet``, or an
    endpoint without Xet), and every transfer where the installed library has no such call
    (1.10.0 has none, 1.20.0 has it), which is said once."""
    try:
        from huggingface_hub.utils._xet import abort_xet_session
    except ImportError:
        if not _NO_ABORT:
            _NO_ABORT.append(True)
            import huggingface_hub

            logger.warning(
                "The installed huggingface_hub (%s) cannot end a download under way, so this "
                "stop waits for the files already downloading. huggingface_hub 1.20 or later "
                "can end them.",
                huggingface_hub.__version__,
            )
        return
    try:
        abort_xet_session()
    except Exception as exc:  # noqa: BLE001 - the stop goes on either way, by waiting
        if not _NO_ABORT:
            _NO_ABORT.append(True)
            logger.warning("could not end the model download under way: %s", exc)


def snapshot_bytes(model: str, weights: Sequence[str]) -> int | None:
    """The bytes :func:`pinned_snapshot` will fetch for ``model`` with these ``weights``, told
    before it starts: ``snapshot_download``'s ``dry_run`` with the same patterns (there from
    1.0.0; 1.33.0 ``_snapshot_download.py:310-316``, ``:393-405``, ``:540-542``) lists each file
    without fetching it, and the sizes of those not in the cache (``will_download``) are summed,
    for the first of ``weights`` the listing holds, the one :func:`pinned_snapshot` then keeps. 0
    for a local folder and offline, where nothing is fetched and nothing is asked. ``None`` where
    it cannot be told: a library without ``dry_run``, a size the listing leaves out, none of
    ``weights`` listed, or the Hub not answering (the fetch itself then reads the cache or says
    why)."""
    from huggingface_hub import is_offline_mode, snapshot_download
    from huggingface_hub.utils import filter_repo_objects
    from huggingface_hub.utils import tqdm as hub_tqdm

    source, revision = hub_source(model)
    if Path(source).expanduser().exists() or is_offline_mode():
        return 0
    if "dry_run" not in inspect.signature(snapshot_download).parameters:
        return None

    class Silent(hub_tqdm):  # the listing draws no bars
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **{**kwargs, "disable": True})

    for pattern in weights:
        try:
            listed = snapshot_download(
                source,
                revision=revision,
                allow_patterns=[*LOADER_FILES, pattern],
                dry_run=True,
                tqdm_class=Silent,
            )
        except Exception:  # noqa: BLE001 - only the size is lost; the fetch says why it failed
            return None
        names = [entry.filename for entry in listed]
        if next(filter_repo_objects(items=names, allow_patterns=[pattern]), None) is not None:
            sizes = [entry.file_size for entry in listed if entry.will_download]
            return None if None in sizes else sum(sizes)
    return None


def _byte_bars(on_bytes: Callable[[int, int], None]) -> Any:
    """The progress bar class :func:`pinned_snapshot` hands ``snapshot_download``, which calls
    ``on_bytes(done, total)`` as the bytes arrive. huggingface_hub (1.32.0 and 1.33.0) makes two
    byte bars of it per snapshot (``_snapshot_download.py:439-463``), and each file's download
    adds its size to both: ``huggingface_hub.snapshot_download.transfer``, advanced by the bytes
    received from the network, and ``huggingface_hub.snapshot_download``, by the bytes written to
    disk (``:465-505``). Over HTTP both advance with each chunk; over Xet the written bar moves
    only as buffered chunks are flushed (``utils/_xet_progress_reporting.py:63-67``): measured on
    a 1.52 GB file, 15 updates with gaps up to 10 s and the last 1.1 GB at once, against the
    received bar's 250 updates, no gap above 0.7 s. ``total`` is the files' sizes (the written
    bars' totals); ``done`` the larger of the bytes written and received, at most ``total``:
    Xet sends compressed bytes (1.27 GB received for that file), so the received count never
    overstates, and the written count reaches ``total`` at the end. Both summed over this call's
    snapshots. The library's own class, subclassed, so it draws exactly what it drew
    (``utils/tqdm.py:233-244``, ``:337-343``: a bar on a terminal, none in a log); the bar
    ``hf_thread_map`` makes for the file count has no name and is not counted. tqdm keeps no
    count on a bar it does not draw (``tqdm/std.py:990-999``, and ``update``'s early return), so
    this one counts there itself."""
    from huggingface_hub.utils import tqdm as hub_tqdm

    written: list[Any] = []  # the bytes-written bar of each snapshot
    received: list[Any] = []  # the bytes-received bar of each snapshot

    class Bars(hub_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.counted = {
                "huggingface_hub.snapshot_download": written,
                "huggingface_hub.snapshot_download.transfer": received,
            }.get(kwargs.get("name"))
            super().__init__(*args, **kwargs)
            if self.counted is not None:
                self.counted.append(self)

        def update(self, n: float | None = 1) -> bool | None:
            shown = super().update(n)
            if self.disable:
                self.n += n or 0
            if self.counted is not None:
                total = sum(int(bar.total or 0) for bar in written)
                done = max(sum(int(bar.n) for bar in written), sum(int(bar.n) for bar in received))
                on_bytes(min(done, total), total)
            return shown

    return Bars


def source_binding(
    spec: str, weights: Sequence[str], *, gguf_file: str | None = None
) -> dict[str, str]:
    """Bind one declared model/tokenizer/template/teacher source to preparation's bytes.

    Hub locations reuse :func:`pinned_snapshot` and carry its resolved commit as both the
    identity and the effective load revision. Existing local locations keep the operator's
    path as the load location and use the export boundary's existing byte identity. This is
    deliberately a small record, not another artifact format: the caller carries it across the
    training-stage process boundary so no rank re-downloads or re-hashes the original.

    ``weights`` is empty for a tokenizer or chat-template source, where only
    :data:`LOADER_FILES` are needed. A local file uses the evidence layer's existing file
    digest; a directory uses :func:`actuator.actuators.export.inspect_artifact`, whose digest
    already binds relative names and bytes.
    """
    source, revision = hub_source(spec)
    local = Path(source).expanduser()
    if local.exists():
        from actuator.actuators.export import inspect_artifact
        from actuator.audit.evidence import digest_file

        resolved = local.resolve()
        if resolved.is_file():
            if resolved.suffix.lower() == ".gguf" and resolved.stat().st_size > 64 * 1024 * 1024:
                import hashlib

                size = resolved.stat().st_size
                h = hashlib.sha256()
                h.update(f"gguf:{size}:".encode("ascii"))
                chunk = 4 * 1024 * 1024
                with resolved.open("rb") as fh:
                    h.update(fh.read(chunk))
                    fh.seek(max(0, size - chunk))
                    h.update(fh.read(chunk))
                identity = f"sha256:{h.hexdigest()}"
            else:
                identity = digest_file(resolved)
        else:
            identity = inspect_artifact(resolved).digest
        return {
            "declared": spec,
            "effective": spec,
            "identity": identity,
            "kind": "local",
            "path": str(resolved),
        }

    snapshot = pinned_snapshot(spec, weights, gguf_file=gguf_file)
    commit = snapshot.name
    # Keep an already content-pinned Hub spelling intact. A branch, tag or unpinned id becomes
    # the exact commit preparation resolved, so every later loader in this run asks for the
    # same bytes even if the mutable ref moves between the reference and training stages.
    effective = spec if revision == commit and len(commit) == 40 else f"{source}@{commit}"
    return {
        "declared": spec,
        "effective": effective,
        "identity": f"hub:{source}@{commit}",
        "kind": "hub",
        "revision": commit,
    }


_LORA_OWNED = {
    "r": "lora.r",
    "lora_alpha": "lora.alpha",
    "lora_dropout": "lora.dropout",
    "target_modules": "lora.targets",
    "task_type": "transform.kind (the method decides what the adapter's model predicts)",
}
"""PEFT ``LoraConfig`` fields a recipe already sets, each with the key that sets it: ``lora:``'s
four, and the task type, which :func:`peft_config_for` takes from the method."""


def lora_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """PEFT ``LoraConfig``'s keyword arguments for the recipe's adapter: ``lora:``'s rank, alpha,
    dropout and targets, then every ``lora_args`` key as written (DoRA, rsLoRA, an
    initialisation, ``modules_to_save``, rank patterns: any field of the installed PEFT's
    ``LoraConfig``, :func:`lora_args_problem`). Empty without ``lora:``. Used for PEFT's
    ``LoraConfig`` on the TRL engine (:func:`peft_config_for`) and for Unsloth's
    ``get_peft_model`` on the unsloth engine (``unsloth.load``), so both engines train the
    adapter the recipe declares."""
    lora = recipe.lora
    if lora is None:
        return {}
    return {
        "r": lora.r,
        "lora_alpha": lora.alpha,
        "lora_dropout": lora.dropout,
        "target_modules": lora.targets if isinstance(lora.targets, str) else list(lora.targets),
        **recipe.lora_args,
    }


def lora_args_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``lora_args`` cannot reach PEFT's ``LoraConfig`` as written, or ``None``. Asked before
    anything is spent (``appliance._refuse_unavailable_levers``).

    ``lora_args`` without ``lora:`` (no adapter to configure); a key the recipe already sets
    (:data:`_LORA_OWNED`), naming the key that sets it; a name the installed PEFT's
    ``LoraConfig`` does not have (``dataclasses.fields``, PEFT 0.21.2 ``tuners/lora/config.py``),
    with the closest names it does (``difflib.get_close_matches``); then PEFT's own checks of the values
    and their combinations, by building the config (its ``__post_init__``), which loads no
    model. Each part reads as ``trainer_args_problem``'s do; the caller ends the sentence."""
    if not recipe.lora_args:
        return None
    if recipe.lora is None:
        return (
            "lora_args configures a LoRA adapter, and this recipe trains none (it has no "
            "lora:). Add lora: {} to train one, or remove lora_args"
        )
    from peft import LoraConfig

    known = {field.name for field in dataclasses.fields(LoraConfig)}
    problems = []
    for key in recipe.lora_args:
        if key in _LORA_OWNED:
            problems.append(
                f"lora_args.{key}: set by {_LORA_OWNED[key]}; set it there (each setting has "
                f"one home in a recipe)"
            )
        elif key not in known:
            close = difflib.get_close_matches(key, sorted(known), n=3)
            hint = f"; did you mean {' or '.join(close)}?" if close else ""
            problems.append(f"lora_args.{key}: PEFT's LoraConfig has no setting of that name{hint}")
    if problems:
        return "; ".join(problems)
    try:
        _lora_config(recipe)
    except (TypeError, ValueError) as exc:
        return f"lora_args: PEFT refuses these settings: {exc}"
    return None


PARAMETRIZED = r".*\.parametrizations\..*"
"""PEFT ``exclude_modules`` (a pattern PEFT matches whole against each module's name, 0.21.2
``tuners/tuners_utils.py:2350-2353``) for the modules torch adds to a parametrized weight:
``<module>.parametrizations.<weight>`` and its steps. A model whose expert weights are held in 4
bits (``appliance._experts_in_4bit``) has them, and PEFT matches a target by its name's last part
(``:2376``), so ``down_proj`` would take ``experts.parametrizations.down_proj`` for a layer to
adapt and refuse it as unsupported (``tuners/lora/model.py:556-560``). Axolotl leaves the same
names out of PEFT's matching for the same pass; this is PEFT's own setting for it."""


def _all_linear(model: Any, config: Any, *, exclude_moe_router: bool = False) -> set[str]:
    """``all-linear`` as Unsloth selects it (``memory.all_linear``, the one rule this run's
    adapter and the memory estimate share) out of the layers PEFT's ``all-linear`` takes on
    ``model`` (every linear layer — including packed ``ActuatorGGUFLinear`` — but the output
    head, PEFT 0.21.2 ``tuners/tuners_utils.py:2430-2490``). A list of names in ``lora.targets``
    still reaches any layer."""
    import copy

    from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

    from actuator.recipes.memory import all_linear

    every = set(_maybe_include_all_linear_layers(copy.copy(config), model).target_modules or ())
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import (
            is_gguf_linear,
            is_gguf_output_head,
        )
    except ImportError:
        is_gguf_linear = None
        is_gguf_output_head = None

    if is_gguf_linear is not None:
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        for name, module in model.named_modules():
            if not name or module is out_emb:
                continue
            if is_gguf_output_head is not None and is_gguf_output_head(module):
                continue
            if is_gguf_linear(module):
                leaf = name.rsplit(".", 1)[-1]
                if leaf != "lm_head":
                    every.add(name)
    settings = getattr(model, "config", None)
    kind = str(getattr(settings, "model_type", "") or "")
    built = " ".join(getattr(settings, "architectures", None) or [])
    return all_linear(every, kind, built, exclude_moe_router=exclude_moe_router)


def _inner_linear(model: Any, config: Any) -> set[str] | None:
    """The layers a list of names in ``lora.targets`` takes by PEFT's own matching
    (``check_target_module_exists``, PEFT 0.21.2 ``tuners/tuners_utils.py:2337``), with each of
    Gemma 4's clippable linear layers replaced by the linear layer it holds, as Unsloth has PEFT
    do (``models/vision.py:6073-6090``): PEFT cannot adapt the wrapper and refuses it
    (``tuners/lora/model.py:556-561``), and Gemma 4's image and audio towers name their
    projections ``q_proj`` to ``down_proj`` with it. ``None`` where no such layer is taken, so
    PEFT matches the names as written (and where Gemma 4's model file was never imported, so the
    model holds none)."""
    import sys

    clippable = getattr(
        sys.modules.get("transformers.models.gemma4.modeling_gemma4"), "Gemma4ClippableLinear", None
    )
    if clippable is None:
        return None
    from peft.tuners.tuners_utils import check_target_module_exists

    names, clipped = set(), False
    for name, module in model.named_modules():
        if name and check_target_module_exists(config, name):
            if isinstance(module, clippable):
                name, clipped = f"{name}.linear", True
            names.add(name)
    return names if clipped else None


def _expert_parameters(model: Any, targets: Any, *, packed: bool = True) -> set[str]:
    """The expert weights a mixture of experts holds as single parameters (``experts.gate_up_proj``
    and ``experts.down_proj``, or unfused ``gate_proj`` and ``up_proj``), named in full for PEFT's
    ``target_parameters``, that ``targets`` asks for: Unsloth's ``get_moe_target_parameters``
    (``models/_utils.py:12464-12560``, called at ``models/vision.py:5975-5982``), which adapts
    gpt-oss's experts beside its attention for the same names, where PEFT's matching of names
    takes the attention alone (no expert weight is a layer). Gate and up go together on a fused
    weight, down alone. Asked where ``memory.experts_adapted`` says the adapter takes them.

    None where the expert weights are held in 4 bits (``appliance._experts_in_4bit``): a held
    weight is no parameter of its module's own, so it is not found. PEFT matches a parametrized
    weight by its module's whole name alone and merges into the dequantized copy, so Axolotl
    patches PEFT for it (``monkeypatch/moe_quant.py:192-300``); such a run adapts what it did
    before. A stack kept in MXFP4 as stored (``loading.packed_mxfp4``) is taken as Unsloth takes
    its own (:func:`_packed_param_wrapper`), but not where ``packed`` is false: a run that
    generates with vLLM, which holds such a checkpoint in MXFP4 and cannot take a merged 16-bit
    expert weight from the sync, keeps its adapter on the attention, as before."""
    from actuator.compress._gguf_contracts import is_packed_expert_param
    from actuator.recipes.memory import MLP_NAMES, is_excluded_lora_target_name

    if is_shared_backbone_targets(targets):
        return set()
    wanted = set(MLP_NAMES) if targets == "all-linear" else MLP_NAMES & set(targets)
    names = set()
    for path, module in model.named_modules():
        if path.rpartition(".")[2] != "experts":
            continue
        if is_excluded_lora_target_name(path, freeze_moe_router=False):
            continue
        own = {
            name
            for name, value in module.named_parameters(recurse=False)
            if value.ndim == 3 or (packed and is_packed_expert_param(value))
        }
        if wanted - {"down_proj"}:
            if "gate_up_proj" in own:
                names.add(f"{path}.gate_up_proj")
            else:
                names.update(
                    f"{path}.{leaf}"
                    for leaf in ("gate_proj", "up_proj")
                    if leaf in own and wanted & {leaf, "gate_up_proj"}
                )
        if "down_proj" in wanted and "down_proj" in own:
            names.add(f"{path}.down_proj")
    return names


_OWN_SETUP = ("modules_to_save", "trainable_token_indices", "target_parameters")
"""The ``lora_args`` keys by which a recipe decides itself what trains beside a cloned template
(:func:`names_embeddings`)."""


_EVERY_WEIGHT = "train every weight (--full-finetuning, or a recipe without lora:)"
"""Full fine-tuning, as the sentences that offer it name it."""


def names_embeddings(model: Any, recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's own adapter decides what trains beside a cloned chat template, so a
    template that brings new tokens is not refused (:func:`template_tokens_problem`) and the
    user's PEFT setup runs exactly as written:
    1. its ``lora_args`` has any of the keys ``modules_to_save``, ``trainable_token_indices`` or
       ``target_parameters`` (:data:`_OWN_SETUP`), with any value: the layers that train are the
       ones the user names, Axolotl's convention where tokens are added (``modules_to_save:
       [embed_tokens, lm_head]``); which modules PEFT then wraps is PEFT's own matching, not
       restated here;
    2. otherwise, ``lora.targets`` names ``model``'s input or output embedding layer (found by
       identity, on the names PEFT matches: ``model`` unwrapped), by PEFT 0.21.2's own
       ``check_target_module_exists`` (``tuners/tuners_utils.py:2337``), where an excluded module
       is not a match (``:2350-2364``); ``all-linear`` never takes either layer (an embedding is
       no linear layer, and the output layer is left out, ``:2464-2469``). LoRA on that layer
       trains every row."""
    if getattr(recipe, "vocab_adapt", None) is not None:
        return True
    if any(key in recipe.lora_args for key in _OWN_SETUP):
        return True
    if recipe.lora is not None and is_shared_backbone_targets(recipe.lora.targets):
        return False
    from peft.tuners.tuners_utils import check_target_module_exists

    config = _lora_config(recipe)
    layers = (model.get_input_embeddings(), model.get_output_embeddings())
    names = [name for name, module in model.named_modules() if any(module is x for x in layers)]
    return any(check_target_module_exists(config, name) for name in names)


def _template_tokens(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[list[str], int]:
    """What cloning ``training.chat_template`` does to the vocabulary, read from the two tokenizers
    alone, before the model loads: the tokens it brings that the run's tokenizer lacks, by TRL's
    own test (``clone_chat_template``, ``chat_template_utils.py:98-100``), and the rows it gives
    the embeddings, rounded up to the multiple in TRL's own signature (``:110-116``). The filler
    tokens that name the rounding's rows (``:118-128``) are not among the first: they are never in
    the data, so nothing needs to train them. No token and no rows without the setting."""
    from transformers import AutoTokenizer
    from trl import clone_chat_template

    from actuator.adapters.trl.appliance import _tokenizer, template_source

    source = template_source(recipe) if read_hub else template_source(recipe, read_hub=False)
    if source is None:
        return [], 0
    local_only = {"local_files_only": True} if not read_hub else {}
    vocabulary = _tokenizer(recipe, images=False, read_hub=read_hub).vocab
    new = [
        token.content
        for token in AutoTokenizer.from_pretrained(source, **local_only).added_tokens_decoder.values()
        if token.content not in vocabulary
    ]
    rows = len(vocabulary) + len(new)
    multiple = inspect.signature(clone_chat_template).parameters["resize_to_multiple_of"].default
    return new, rows if multiple is None else -(-rows // multiple) * multiple


def _layer_names(model: Any) -> list[str]:
    """The names of ``model``'s input and output embedding layers, in that order, as
    ``modules_to_save`` takes them (a module name's last part), found by identity; a reward model
    has no output layer."""
    names = {id(module): name for name, module in model.named_modules()}
    layers = (model.get_input_embeddings(), model.get_output_embeddings())
    return [names[id(layer)].rpartition(".")[2] for layer in layers if layer is not None]


def template_tokens_problem(
    recipe: ApplianceRecipe, model: Any = None, *, read_hub: bool = True
) -> str | None:
    """Why this LoRA run cannot learn the tokens its chat template brings, or ``None``: without
    LoRA or ``training.chat_template``, where the template brings no new token
    (:func:`_template_tokens`), and where the recipe's own adapter decides what trains
    (:func:`names_embeddings`). An adapter's layers do not reach the new tokens' rows, which stay
    as the clone's mean resize drew them, the template's end token among them, so the model could
    not learn to stop. Axolotl's rule for tokens added beside an adapter: the user names the
    embedding layers to train (``modules_to_save``), or the run is refused.

    Asked twice: before anything is spent, where every answer comes but one, and as the model
    loads (``model``), since whether an explicit ``lora.targets`` list names an embedding layer
    is the model's own module names' to say. The caller ends the sentence."""
    if recipe.lora is None or recipe.trainer_settings.chat_template is None:
        return None
    if any(key in recipe.lora_args for key in _OWN_SETUP):
        return None
    if model is None and recipe.lora.targets not in ("all-linear", "shared-backbone"):
        return None  # the loaded model's to say
    if model is not None and names_embeddings(model, recipe):
        return None
    try:
        new, _ = _template_tokens(recipe, read_hub=read_hub)
    except OSError:
        from actuator.adapters.trl.appliance import _is_packed_gguf_recipe

        if not read_hub or (
            _is_packed_gguf_recipe(recipe)
            and recipe.gguf_file
            and not Path(hub_source(recipe.model)[0]).expanduser().exists()
        ):
            return None
        raise
    if not new:
        return None
    if model is not None:
        layers = f"lora_args.modules_to_save: [{', '.join(_layer_names(model))}]"
    elif recipe.transform.kind == "reward":  # its head is the score, which trains already
        layers = (
            "the input embedding layer in lora_args.modules_to_save ([embed_tokens] on most models)"
        )
    else:
        layers = (
            "the input and output embedding layers in lora_args.modules_to_save ([embed_tokens, "
            "lm_head] on most models)"
        )
    settings = recipe.trainer_settings
    whole = recipe.quantization is None and settings.engine != "unsloth"  # each trains LoRA alone
    every = f" {_EVERY_WEIGHT}," if whole else ""
    return (
        f"training.chat_template: the template of {settings.chat_template} brings "
        f"{len(new)} token{'' if len(new) == 1 else 's'} that {recipe.model} does not have "
        f"({new[0]!r}{', for one' if len(new) > 1 else ''}), and a LoRA adapter does not train "
        f"them. Train the model's embeddings whole beside the adapter, with {layers},{every} or "
        f"use the chat (instruct) version of the model."
    )


def refuse_new_tokens(recipe: ApplianceRecipe, model: Any) -> None:
    """:func:`template_tokens_problem` as ``model`` loads, before the template is cloned onto it
    (``appliance._load_model``, ``unsloth.load``): the one refusal that needs its module names."""
    problem = template_tokens_problem(recipe, model)
    if problem:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(f"{problem} Nothing was trained.")


def _liger_loss(model: Any, args: Any) -> bool:
    """Whether Liger's loss takes ``model``'s forward over as it trains: Liger's own switch for the
    model's type, ``fused_linear_cross_entropy``, as its patch for that type defaults it. The patch
    itself comes in ``Trainer.train`` (transformers 5.15.1 ``trainer.py:1391-1392``), after the
    trainer is built. On for every type that has the switch (liger-kernel 0.8.4
    ``monkey_patch.py:261`` Llama, ``:1755`` Qwen2) but Granite's (``:186``, ``:233-234``), whose
    forward stays its own."""
    if not args.use_liger_kernel:
        return False
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    patch = inspect.signature(MODEL_TYPE_TO_APPLY_LIGER_FN[model.config.model_type])
    return patch.parameters["fused_linear_cross_entropy"].default


def embedding_layers_problem(recipe: ApplianceRecipe, trainer: Any) -> str | None:
    """Why the adapter on ``trainer``'s model would not train its embedding layers as it was set,
    or not export what it trained, or ``None``. Read from the model PEFT built, never by a name:
    the parts PEFT put on each layer, outermost first (``BaseTunerLayer`` is LoRA,
    ``ModulesToSaveWrapper`` a layer trained whole, ``TrainableTokensWrapper`` token rows), and
    the layer under them. A reward model has no output layer. What PEFT or TRL refuses as it
    builds the trainer never reaches here (``appliance.build_trainer``, ``errors.plain_error``).
    The caller ends the sentence.

    1. One weight under both layers, neither trained whole: a merge writes each layer's parts into
       it, so the export is the model that trained only where both layers add the same. Rows PEFT
       ties do (one token adapter under both). LoRA does not (``ensure_weight_tying`` ties no
       LoRA), nor do rows of one layer, or different rows of each.
    2. One weight under both layers, where the run cannot hold two. FSDP2: accelerate ties the
       model again as it prepares it, which PEFT's wrapper refuses (1.15.0
       ``utils/fsdp_utils.py:846-848``), and torch refuses one parameter in two of its groups.
       vLLM: its copy of the model keeps one, so a layer trained apart from it is raised on,
       skipped, or answered with as both (0.30.0 ``model_executor/models/utils.py:453-473``); layers
       ``ensure_weight_tying`` trains as one are sent as one and run. The unsloth engine builds
       vLLM itself, and its weight sync was not read.
    3. LoRA on the output layer under SFT with Liger's loss (:func:`_liger_loss`), which takes the
       layer's weight and never calls it (0.8.2 ``transformers/model/qwen2.py:96-110``), so the
       adapter there would never train, as TRL says of its own route (``dpo_trainer.py:829-842``).
       TRL refuses the same of its own losses, and has no refusal for Liger's.
    4. Token rows PEFT's layer cannot run as the run needs: over another part of the adapter
       (``tuners/trainable_tokens/layer.py:250-274``, at the first step); on an output layer with
       a bias, which its forward leaves out; or under a loss that takes that layer's bias, which
       it does not give (``utils/other.py:870-884``): SFT's ``chunked_nll``
       (``sft_trainer.py:319-320``), the route DPO and GRPO take with ``use_liger_kernel``
       (``dpo_trainer.py:1256-1257``, ``grpo_trainer.py:1459-1460``) and GRPO's
       ``cast_lm_head_to_fp32`` (``:1019-1025``), but not on the unsloth engine, whose own losses
       were not read."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import AuxiliaryTrainingWrapper, ModulesToSaveWrapper, TrainableTokensWrapper
    from transformers.integrations import is_fsdp_enabled

    from actuator.errors import OUTPUT_LAYER

    model = trainer.model.get_base_model()
    both = (model.get_input_embeddings(), model.get_output_embeddings())
    layers = [layer for layer in both if layer is not None]
    parts: list[list[Any]] = []
    under = []
    for layer in layers:
        found = []
        while isinstance(layer, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
            found.append(layer)
            wrapper = isinstance(layer, AuxiliaryTrainingWrapper)
            layer = layer.original_module if wrapper else layer.base_layer
        parts.append(found)
        under.append(layer)
    if not any(parts):  # a run whose adapter touches neither layer
        return None

    def has(found: Iterable[Any], kind: type) -> bool:
        return any(isinstance(part, kind) for part in found)

    def adds(found: list[Any]) -> set[int]:
        """What a merge writes for a layer's parts; rows PEFT ties are one token adapter."""
        rows = [getattr(part, "token_adapter", part) for part in found]
        return {id(getattr(row, "tied_adapter", None) or row) for row in rows}

    names, settings, args = _layer_names(model), recipe.trainer_settings, trainer.args
    out, own = list(itertools.chain(*parts[1:])), settings.engine != "unsloth"
    whole = f"lora_args.modules_to_save: [{', '.join(names)}]"
    shared = " and ".join(names) + " share one weight in this model, and"
    if under[0] is not under[-1] and under[0].weight is under[-1].weight:
        fsdp, vllm = is_fsdp_enabled(), own and settings.use_vllm
        kept = has(itertools.chain(*parts), ModulesToSaveWrapper)
        if not kept and adds(parts[0]) != adds(parts[1]):
            return (
                f"lora: {shared} the adapter does not train both alike, so merging it would change "
                f"both, and the export would not be the model that trained. Leave both out of "
                f"lora.targets and lora_args, or "
                f"{_EVERY_WEIGHT if fsdp or vllm else f'train both whole with {whole}'}."
            )
        apart = vllm and layers[0].weight is not layers[1].weight
        cannot = [
            ("a run that splits the model across its GPUs (FSDP2)", "train on one GPU", fsdp),
            ("vLLM's copy of the model", "switch training.use_vllm off (--no-use-vllm)", apart),
        ]
        here = [(who, way) for who, way, holds in cannot if holds]
        if here:
            who, way = (" and ".join(column) for column in zip(*here, strict=True))
            return (
                f"lora_args: {shared} {who} cannot hold two weights, so they cannot train apart here. "
                f"Use a model whose two layers do not share one, {_EVERY_WEIGHT}, or {way}."
            )
    if recipe.transform.kind == "sft" and has(out, BaseTunerLayer) and _liger_loss(model, args):
        return OUTPUT_LAYER.format(
            beside="SFT's `use_liger_kernel`, whose loss never calls it",
            way="switch that off (`--no-use-liger-kernel`, or `training.use_liger_kernel: false` "
            "in the recipe) and choose `loss_type: nll` (`--trainer-args`, or `trainer_args`)",
        )
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    fwd = getattr(base_model, "forward", None)
    fwd_code = getattr(getattr(fwd, "__func__", fwd), "__code__", None)
    fwd_params = (
        fwd_code.co_varnames[: fwd_code.co_argcount + fwd_code.co_kwonlyargcount]
        if fwd_code is not None
        else ()
    )
    chunked = getattr(args, "loss_type", None) == "chunked_nll" or "fused_lm_head" in fwd_params
    own_route = getattr(trainer, "use_liger_kernel", False)
    cast = getattr(args, "cast_lm_head_to_fp32", False)
    takes_bias = own and (chunked or own_route or cast)
    has_bias = getattr(under[-1], "bias", None) is not None
    if any(has(found[:-1], TrainableTokensWrapper) for found in parts):
        why = "runs over no layer the adapter trains another way too"
    elif has(out, TrainableTokensWrapper) and (has_bias or takes_bias):
        why = "leaves out the output layer's bias, which the model or this run's loss takes"
    else:
        return None
    return (
        f"lora_args.trainable_token_indices: PEFT's layer for token rows, which it puts on both "
        f"layers where they share one weight, {why}. Remove it; {whole} trains whole layers "
        f"instead."
    )


def _merge_exclude_modules(existing: Any, pattern: str) -> str:
    """Merge ``pattern`` (a PEFT regex) with any user-supplied ``exclude_modules``.

    PEFT matches a string ``exclude_modules`` with ``re.fullmatch`` and a list/set of strings by
    exact or dotted-suffix match (``key == name or key.endswith('.' + name)``). Converting suffix
    lists to an equivalent suffix regex preserves both exclusions without dropping either.
    """
    if existing is None:
        return pattern
    if isinstance(existing, str):
        if not existing:
            return pattern
        return existing if pattern in existing else f"(?:{existing})|(?:{pattern})"
    names = [str(item) for item in existing if str(item)]
    if not names:
        return pattern
    escaped = "|".join(re.escape(name) for name in names)
    suffix_re = rf"(?:^|.*\.)(?:{escaped})"
    return f"(?:{suffix_re})|(?:{pattern})"


def peft_config_for(recipe: ApplianceRecipe, model: Any = None) -> Any:
    """PEFT's ``LoraConfig`` for the recipe's adapter (:func:`_lora_config`); ``None`` without
    ``lora:``, and on the unsloth engine, whose loader has already applied the adapter
    (``FastLanguageModel.get_peft_model``), so every builder hands its trainer a PEFT model
    and no ``peft_config``. The loaded ``model``, where given: one whose expert weights are held
    in 4 bits merges :data:`PARAMETRIZED` into ``exclude_modules`` (preserving any user
    ``lora_args.exclude_modules``; set on every other model, PEFT would warn that it excluded
    nothing, ``:1088-1093``); and the adapter's layers are those Unsloth's ``get_peft_model``
    adapts for the same ``lora.targets``, named in full: ``all-linear`` as :func:`_all_linear`
    takes it, a list of names as :func:`_inner_linear` does, and the expert weights
    :func:`_expert_parameters` finds where ``memory.experts_adapted`` says the adapter takes them
    (never where ``lora_args`` names its own ``target_parameters``)."""
    if recipe.trainer_settings.engine == "unsloth":
        if recipe.transform.init_adapter_path is not None:
            raise ActuatorRefusal(
                "transform.init_adapter_path is not supported on training.engine: unsloth; "
                "use training.engine: actuator or trl.",
                code="compat_conflict",
            )
        if recipe.lora is not None and is_shared_backbone_targets(recipe.lora.targets):
            raise ActuatorRefusal(
                "lora.targets: 'shared-backbone' is not supported on training.engine: unsloth "
                "(Unsloth adapts routed MoE experts via leaf matching); use training.engine: "
                "actuator or trl.",
                code="compat_conflict",
            )
        return None
    if recipe.lora is None:
        return None
    config = _lora_config(recipe)
    if model is None:
        return config
    from actuator.adapters.trl.appliance import experts_held
    from actuator.recipes.memory import experts_adapted, freezes_moe_router

    try:
        from actuator.adapters.trl.fastpath.gguf_packed import (
            is_gguf_linear,
            register_peft_gguf_dispatch,
        )

        if any(is_gguf_linear(m) for m in model.modules()):
            register_peft_gguf_dispatch()
    except ImportError:
        pass
    if experts_held(model)[0] and any(
        getattr(module, "parametrizations", None) for module in model.modules()
    ):
        config.exclude_modules = _merge_exclude_modules(config.exclude_modules, PARAMETRIZED)
    if is_shared_backbone_targets(recipe.lora.targets):
        # Single canonical resolver: exact full module paths, never bare leaf names,
        # excluding routed MoE experts, MoE routers, and always-excluded leaves.
        resolved = resolve_shared_backbone_modules(model, exclude_modules=config.exclude_modules)
        if not resolved:
            from actuator.recipes.pipeline import FlowError

            raise FlowError(
                f"lora.targets: 'shared-backbone' matched zero non-routed linear modules on "
                f"{recipe.model}. Nothing was trained."
            )
        config.target_modules = sorted(resolved)
        if "target_parameters" not in recipe.lora_args:
            config.target_parameters = None
    elif recipe.lora.targets == "all-linear":
        # An RL run keeps an MoE model's routers frozen (rl_stability.freeze_moe_routers), so
        # out of its adapter, unless training.moe_router: train (memory.freezes_moe_router).
        config.target_modules = _all_linear(
            model, config, exclude_moe_router=freezes_moe_router(recipe)
        )
    else:
        config.target_modules = _inner_linear(model, config) or config.target_modules
    if experts_adapted(recipe.lora.targets, recipe.lora.dropout, recipe.lora_args):
        vllm = bool(recipe.trainer_settings.use_vllm)
        found = _expert_parameters(model, recipe.lora.targets, packed=not vllm)
        config.target_parameters = sorted(found) or None
        if found:
            _packed_param_wrapper()
    if getattr(recipe, "vocab_adapt", None) is not None:
        embed_names = _layer_names(model)
        if embed_names:
            existing_mts = list(getattr(config, "modules_to_save", None) or ())
            config.modules_to_save = list(dict.fromkeys([*existing_mts, *embed_names]))
        if hasattr(config, "trainable_token_indices"):
            config.trainable_token_indices = None
    return config


class InitAdapterRefModelProxy:
    """Zero-duplication reference-model proxy backed by a frozen PEFT adapter on ``model``.

    Used when a Stage-2 run (GRPO with ``beta > 0``, or ``control.preserve`` KL anchoring)
    continues from ``transform.init_adapter_path`` and the installed TRL trainer lacks a native
    ``ref_adapter_name`` switch: calling the proxy switches the shared ``PeftModel`` to the
    frozen ``ref_adapter_name`` (Stage-1 weights), executes forward under ``no_grad``, and
    unconditionally restores ``active_adapter_name`` in ``finally``.
    """

    def __init__(
        self,
        model: Any,
        *,
        ref_adapter_name: str = "reference",
        active_adapter_name: str = "default",
    ) -> None:
        self._model = model
        self._ref_adapter_name = ref_adapter_name
        self._active_adapter_name = active_adapter_name

    def _peft_target(self) -> Any:
        return getattr(self._model, "module", self._model)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        peft_mod = self._peft_target()
        prev = getattr(peft_mod, "active_adapter", self._active_adapter_name)
        peft_mod.set_adapter(self._ref_adapter_name)
        try:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                with torch_mod.no_grad():
                    return self._model(*args, **kwargs)
            return self._model(*args, **kwargs)
        finally:
            restore = prev if isinstance(prev, str) and prev else self._active_adapter_name
            peft_mod.set_adapter(restore)

    def modules(self) -> Any:
        return self._model.modules()

    def eval(self) -> InitAdapterRefModelProxy:
        if hasattr(self._model, "eval"):
            self._model.eval()
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _freeze_named_adapter_parameters(peft_model: Any, adapter_name: str) -> int:
    """Force ``requires_grad = False`` on every parameter belonging to ``adapter_name``."""
    token = f".{adapter_name}."
    suffix = f".{adapter_name}"
    frozen = 0
    for pname, param in peft_model.named_parameters():
        if token in pname or pname.endswith(suffix):
            if getattr(param, "requires_grad", False):
                param.requires_grad = False
            frozen += 1
    return frozen


def load_init_adapter(
    model: Any,
    recipe: ApplianceRecipe,
    *,
    tokenizer: Any = None,
    attach_reference: bool = False,
    ref_adapter_name: str = "reference",
) -> tuple[Any, dict[str, Any]]:
    """Load ``recipe.transform.init_adapter_path`` onto ``model`` for zero-merge continuation.

    Validates Stage-1/Stage-2 envelope parity (:func:`validate_init_adapter_envelope`),
    preserves packed-GGUF PEFT dispatch, packed 3D MoE ``ParamWrapper`` dispatch, and 4-bit
    expert ``PARAMETRIZED`` exclusions, then loads via ``PeftModel.from_pretrained(..., is_trainable=True)``.
    When ``attach_reference=True``, also loads a frozen copy under ``ref_adapter_name`` so DPO,
    KTO, GRPO (``beta > 0``), and preserve-KL anchor to the Stage-1 policy rather than raw base weights.
    """
    init_raw = getattr(recipe.transform, "init_adapter_path", None)
    if not init_raw:
        raise ActuatorDefect("load_init_adapter called without transform.init_adapter_path")
    if recipe.trainer_settings.engine == "unsloth":
        raise ActuatorRefusal(
            "transform.init_adapter_path is not supported on training.engine: unsloth; "
            "use training.engine: actuator or trl.",
            code="compat_conflict",
        )

    cfg = getattr(model, "config", None)
    model_meta: dict[str, Any] = {
        "model_id": recipe.model,
        "revision": hub_source(recipe.model)[1],
    }
    if hasattr(model, "_actuator_gguf_manifest"):
        model_meta["quantization"] = "gguf_packed"
    elif getattr(model, "is_loaded_in_4bit", False):
        model_meta["quantization"] = "nf4"
    elif recipe.quantization is not None:
        model_meta["quantization"] = recipe.quantization
    else:
        model_meta["quantization"] = "none"
    vocab_size = getattr(cfg, "vocab_size", None)
    if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0:
        model_meta["vocab_size"] = vocab_size
    elif tokenizer is not None:
        try:
            tok_len = len(tokenizer)
            if isinstance(tok_len, int) and tok_len > 0:
                model_meta["vocab_size"] = tok_len
        except TypeError:
            pass
    if recipe.trainer_settings.enable_thinking is not None:
        model_meta["enable_thinking"] = recipe.trainer_settings.enable_thinking
    if recipe.trainer_settings.chat_template is not None:
        model_meta["chat_template"] = recipe.trainer_settings.chat_template
    if recipe.trainer_settings.assistant_only_loss is not None:
        model_meta["assistant_only_loss"] = recipe.trainer_settings.assistant_only_loss
    from actuator.adapters.trl.appliance import experts_held

    has_4bit_param_experts = bool(
        experts_held(model)[0]
        and any(getattr(module, "parametrizations", None) for module in model.modules())
    )
    exclude_modules: Any = (
        recipe.lora_args.get("exclude_modules") if isinstance(recipe.lora_args, Mapping) else None
    )
    if has_4bit_param_experts:
        exclude_modules = _merge_exclude_modules(exclude_modules, PARAMETRIZED)

    if recipe.lora is not None and is_shared_backbone_targets(recipe.lora.targets):
        model_meta["resolved_targets"] = sorted(
            resolve_shared_backbone_modules(model, exclude_modules=exclude_modules)
        )
        model_meta["resolved_target_parameters"] = []
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        model_meta["model_module_names"] = sorted(
            name
            for name, mod in model.named_modules()
            if name
            and mod is not out_emb
            and not _matches_exclude_modules(exclude_modules, name)
            and _is_linear_like_module(mod)
        )

    envelope = validate_init_adapter_envelope(init_raw, recipe, model_meta=model_meta)
    if envelope.get("overridden"):
        logger.warning(
            "Continuing from init_adapter_path=%s with allow_init_adapter_mismatch=True (%d mismatch(es)).",
            envelope["path"],
            len(envelope.get("mismatches") or ()),
        )
    init_path = Path(envelope["path"])
    adapter_cfg = envelope["adapter_config"]

    # Preserve packed-GGUF linear dispatch before PEFT attaches layers.
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import (
            is_gguf_linear,
            register_peft_gguf_dispatch,
        )

        if any(is_gguf_linear(m) for m in model.modules()):
            register_peft_gguf_dispatch()
    except ImportError:
        pass

    # Preserve packed 3D MoE expert ParamWrapper when adapter targets parameters.
    if adapter_cfg.get("target_parameters"):
        _packed_param_wrapper()

    # Preserve 4-bit expert PARAMETRIZED exclusion when base experts are held in 4-bit.
    from peft import LoraConfig, PeftModel

    loaded_cfg: Any = None
    if has_4bit_param_experts:
        loaded_cfg = LoraConfig.from_pretrained(str(init_path))
        loaded_cfg.exclude_modules = _merge_exclude_modules(
            getattr(loaded_cfg, "exclude_modules", None), PARAMETRIZED
        )

    from_pretrained_kwargs: dict[str, Any] = {"is_trainable": True}
    if loaded_cfg is not None:
        from_pretrained_kwargs["config"] = loaded_cfg
    peft_model = PeftModel.from_pretrained(model, str(init_path), **from_pretrained_kwargs)

    from actuator.adapters.trl.vllm_shared import (
        check_shared_vllm_alias,
        get_shared_vllm_handle,
        validate_shared_vllm_peft_model,
    )

    if get_shared_vllm_handle(peft_model) is not None:
        check_shared_vllm_alias(peft_model)
        validate_shared_vllm_peft_model(peft_model)

    frozen_ref_params = 0
    if attach_reference:
        peft_model.load_adapter(
            str(init_path),
            adapter_name=ref_adapter_name,
            is_trainable=False,
        )
        peft_model.set_adapter("default")
        frozen_ref_params = _freeze_named_adapter_parameters(peft_model, ref_adapter_name)

    meta: dict[str, Any] = {
        "init_adapter_path": str(init_path),
        "envelope_overridden": bool(envelope.get("overridden")),
        "envelope_mismatches": list(envelope.get("mismatches") or ()),
        "reference_adapter_attached": bool(attach_reference),
        "ref_adapter_name": ref_adapter_name if attach_reference else None,
        "frozen_ref_params": frozen_ref_params,
    }
    return peft_model, meta


def _packed_param_wrapper() -> None:
    """Adapt PEFT's ``ParamWrapper`` to operate on packed 3D MoE expert stacks (both MXFP4
    ``PackedMxfp4`` and packed GGUF ``ActuatorGGUFExpertParam`` via
    :func:`actuator.compress._gguf_contracts.is_packed_expert_param`); wrappers of any other
    parameter run PEFT's own methods. Installed once, before the adapter is applied.

    - ``get_param``: reports the stack's logical ``(experts, in, out)`` shape and unpacked dtype,
      so PEFT sizes the adapter as on the unpacked weight.
    - ``forward``: avoids mutating packed storage by attaching ``<parameter>_lora = (lhs, rhs,
      scaling)`` via PEFT's ``get_delta_factors`` (or ``None`` when disabled/merged), applied
      inside the packed expert matmul kernel.
    - ``merge`` and ``unmerge``: the merged weight is the stack unpacked plus the update, a
      16-bit parameter in its place, and unmerging puts the packed stack back."""
    import torch
    from peft.tuners.lora.layer import ParamWrapper, check_adapters_to_merge

    from actuator.compress._gguf_contracts import (
        is_packed_expert_param,
        packed_expert_compute_dtype,
        packed_expert_logical_shape,
    )

    if getattr(ParamWrapper, "_actuator_packed", False):
        return
    get_param, forward = ParamWrapper.get_param, ParamWrapper.forward
    merge, unmerge = ParamWrapper.merge, ParamWrapper.unmerge
    move_adapter = ParamWrapper._move_adapter_to_device_of_base_layer
    try:
        from peft.tuners._buffer_dict import BufferDict

        adapter_dict_types: tuple[type, ...] = (
            torch.nn.ModuleDict,
            torch.nn.ParameterDict,
            BufferDict,
        )
    except ImportError:
        adapter_dict_types = (torch.nn.ModuleDict, torch.nn.ParameterDict)

    class _Logical:
        """A packed stack as PEFT reads a weight: its logical shape and its unpacked dtype."""

        def __init__(self, param: Any) -> None:
            self._param = param
            logical = packed_expert_logical_shape(param)
            if logical is None:
                logical = tuple(int(x) for x in param.logical_shape)
            self.shape = torch.Size(logical)
            self.ndim = len(self.shape)
            self.dtype = packed_expert_compute_dtype(param, torch.bfloat16)

        def size(self, dim: int | None = None) -> Any:
            return self.shape if dim is None else self.shape[dim]

        def __getattr__(self, name: str) -> Any:
            return getattr(self._param, name)

    def packed_get_param(self: Any) -> Any:
        param = get_param(self)
        return _Logical(param) if is_packed_expert_param(param) else param

    def packed_forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        experts = self.get_base_layer()
        if not is_packed_expert_param(getattr(experts, self.parameter_name, None)):
            return forward(self, x, *args, **kwargs)
        self._check_forward_args(x, *args, **kwargs)
        kwargs.pop("adapter_names", None)
        if self.disable_adapters and self.merged:
            self.unmerge()
        active = [a for a in self.active_adapters if a in self.lora_A]
        if len(active) > 1:
            raise ValueError("a packed expert stack takes one active adapter")
        on = active and not self.disable_adapters and not self.merged
        slot = f"{self.parameter_name}_lora"
        setattr(experts, slot, self.get_delta_factors(active[0]) if on else None)
        try:
            return self.base_layer(x, *args, **kwargs)
        finally:
            setattr(experts, slot, None)

    def packed_merge(self: Any, safe_merge: bool = False, adapter_names: Any = None) -> None:
        base = self.get_base_layer()
        param = getattr(base, self.parameter_name, None)
        if not is_packed_expert_param(param):
            return merge(self, safe_merge=safe_merge, adapter_names=adapter_names)
        names = [a for a in check_adapters_to_merge(self, adapter_names) if a in self.lora_A]
        if not names:
            return None
        merged = param.dequantize()
        for name in names:
            merged = merged + self.get_delta_weight(name).to(merged.device, merged.dtype)
        if safe_merge and not torch.isfinite(merged).all():
            raise ValueError(
                f"NaNs detected in the merged weights. The adapters {names} seem to be broken"
            )
        self.__dict__.setdefault("_actuator_packed_stacks", {})[self.parameter_name] = param
        setattr(base, self.parameter_name, torch.nn.Parameter(merged, requires_grad=False))
        self.merged_adapters.extend(names)
        return None

    def packed_unmerge(self: Any) -> None:
        param = self.__dict__.get("_actuator_packed_stacks", {}).pop(self.parameter_name, None)
        if param is None:
            return unmerge(self)
        setattr(self.get_base_layer(), self.parameter_name, param)
        self.merged_adapters.clear()
        return None

    def packed_move_adapter(
        self: Any, adapter_name: str, device: Any = None
    ) -> None:
        raw = get_param(self)
        if not is_packed_expert_param(raw):
            return move_adapter(self, adapter_name, device=device)
        target_dev = torch.device(device) if device is not None else raw.device
        if target_dev.type == "meta":
            # Never move initialized trainable LoRA adapters onto meta (Tier-3 SSD params);
            # keep them on an active non-meta device (or CPU) so layer_stream moves them cleanly.
            base_dev = getattr(self.get_base_layer(), "target_device", None)
            if base_dev is not None and torch.device(base_dev).type != "meta":
                target_dev = torch.device(base_dev)
            else:
                target_dev = None
        compute_dtype = packed_expert_compute_dtype(raw, torch.bfloat16)
        # Keep trainable expert LoRA parameters in float32 under float16 mixed precision
        # so AMP GradScaler never sees FP16 trainable gradients.
        target_dtype = torch.float32 if compute_dtype == torch.float16 else compute_dtype
        for adapter_layer_name in self.adapter_layer_names + self.other_param_names:
            adapter_layer = getattr(self, adapter_layer_name, None)
            if not isinstance(adapter_layer, adapter_dict_types):
                continue
            if adapter_name not in adapter_layer:
                continue
            if any(p.device.type == "meta" for p in adapter_layer.parameters()):
                continue
            dev = target_dev
            if dev is None:
                entry = adapter_layer[adapter_name]
                first_p = (
                    next(iter(entry.parameters()), None)
                    if hasattr(entry, "parameters")
                    else entry
                )
                first_dev = getattr(first_p, "device", None)
                dev = (
                    first_dev
                    if (first_dev is not None and first_dev.type != "meta")
                    else torch.device("cpu")
                )
            if target_dtype.is_floating_point or target_dtype.is_complex:
                adapter_layer[adapter_name] = adapter_layer[adapter_name].to(
                    device=dev, dtype=target_dtype
                )
            else:
                adapter_layer[adapter_name] = adapter_layer[adapter_name].to(device=dev)

    ParamWrapper.get_param, ParamWrapper.forward = packed_get_param, packed_forward
    ParamWrapper.merge, ParamWrapper.unmerge = packed_merge, packed_unmerge
    ParamWrapper._move_adapter_to_device_of_base_layer = packed_move_adapter
    ParamWrapper._actuator_packed = True


def install_packed_gguf_loss(
    trainer: Any, model: Any = None, *, chunk_size: int = 256
) -> bool:
    """Wire chunked packed-GGUF loss onto a trainer whose ``lm_head`` is an
    ``ActuatorGGUFOutputHead``.

    - On TRL 1.19+ ``SFTTrainer`` and ``DPOTrainer`` (``add_fused_lm_head`` / ``_fused_forward``):
      replaces TRL's ``_fused_forward`` (which calls ``F.linear`` on uint8 packed bytes) with a
      packed-chunked forward backed by :func:`packed_chunked_fused_outputs` returning TRL's
      ``FusedCausalLMOutput`` (exact ``log_probs``, ``entropy``, ``is_top1``, ``mean_logits``,
      ``label_mask``, ``aux_loss``, and ``num_items_in_batch`` / ``grad_accum`` scaling across
      ``_LeanSFT``, ``SFTTrainer`` eval, ``_LeanDPO``, and ``DPOTrainer``).
    - On older TRL (<1.19) ``SFTTrainer`` (``loss_type="chunked_nll"``) and ``DPOTrainer``
      (``_get_per_token_logps_and_entropies``): preserves the ``_ChunkedCELMHeadOutput``
      and ``_get_per_token_logps_and_entropies`` hooks.

    Returns True if installed, False otherwise.
    """
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head
        from actuator.adapters.trl.fastpath.loss import (
            _divisor,
            _has_fused_forward,
            _logit_scale_of,
            _moe_aux_loss,
            _softcap_of,
            packed_chunked_causal_lm_loss,
            packed_chunked_fused_outputs,
        )
    except ImportError:
        return False

    if model is None:
        model = getattr(trainer, "model", None)
    if model is None:
        return False

    def _unwrap_causal(candidate: Any) -> Any:
        acc = getattr(trainer, "accelerator", None)
        if acc is not None and hasattr(acc, "unwrap_model"):
            with contextlib.suppress(Exception):
                candidate = acc.unwrap_model(candidate)
        return candidate.get_base_model() if hasattr(candidate, "get_base_model") else candidate

    target = _unwrap_causal(model)
    head = target.get_output_embeddings() if hasattr(target, "get_output_embeddings") else None
    if head is None or not is_gguf_output_head(head):
        return False

    import types

    try:
        from trl.trainer.utils import FusedCausalLMOutput
    except ImportError:
        FusedCausalLMOutput = None  # type: ignore[assignment,misc]

    def _is_trl_fused_forward(mod: Any) -> bool:
        return bool(_has_fused_forward(mod))

    def _attach_packed_forward(
        causal: Any,
        causal_head: Any,
        *,
        compact_dpo: bool = False,
        compact_grpo: bool = False,
        ref_only: bool = False,
        trainer_ref: Any = None,
    ) -> bool:
        backbone = getattr(causal, "base_model", None)
        if backbone is None or backbone is causal:
            backbone = getattr(causal, "model", None)
        if backbone is None or backbone is causal:
            return False
        if getattr(causal, "_actuator_packed_gguf_loss", False):
            return True

        try:
            from trl.trainer.sft_trainer import _ChunkedCELMHeadOutput
        except ImportError:
            from dataclasses import dataclass

            from transformers.modeling_outputs import CausalLMOutputWithPast

            @dataclass
            class _ChunkedCELMHeadOutput(CausalLMOutputWithPast):  # type: ignore[no-redef]
                num_correct_tokens: Any = None
                entropy_sum: Any = None
                num_valid_tokens: Any = None
                aux_loss: Any = None

        previous = vars(causal).get("forward")
        orig_forward = causal.forward
        forward_sig: inspect.Signature | None = None
        prev_func = getattr(previous, "__func__", None)
        prev_code = getattr(prev_func, "__code__", None)
        prev_code_name = getattr(prev_code, "co_name", None)
        if (
            prev_code_name in ("_chunked_ce_forward", "_fused_forward")
            or _has_fused_forward(causal)
        ):
            with contextlib.suppress(Exception):
                closure_orig = inspect.getclosurevars(prev_func).nonlocals.get(
                    "original_forward"
                )
                if callable(closure_orig):
                    orig_forward = closure_orig
            try:
                forward_sig = inspect.signature(prev_func)
            except (TypeError, ValueError):
                forward_sig = None
        else:
            try:
                raw_forward = getattr(causal.forward, "__func__", causal.forward)
                sig = inspect.signature(raw_forward)
                if raw_forward is causal.forward and (
                    not sig.parameters or next(iter(sig.parameters)) != "self"
                ):
                    sig = sig.replace(
                        parameters=[
                            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                            *sig.parameters.values(),
                        ]
                    )
                forward_sig = sig
            except (TypeError, ValueError):
                forward_sig = None

        config = getattr(causal, "config", None)
        text_config = (
            config.get_text_config()
            if config is not None and hasattr(config, "get_text_config")
            else config
        )
        softcap = _softcap_of(causal)
        logit_scale = _logit_scale_of(causal)

        _TRL_ONLY_KWARGS = (
            "fused_lm_head",
            "use_token_scaling",
            "return_token_metrics",
            "support_ids",
            "score_ids",
            "router_aux_loss_coef",
        )

        def _packed_gguf_forward(
            self: Any,
            input_ids: Any = None,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_values: Any = None,
            inputs_embeds: Any = None,
            labels: Any = None,
            use_cache: Any = None,
            output_attentions: Any = None,
            output_hidden_states: Any = None,
            return_dict: Any = None,
            num_items_in_batch: Any = None,
            shift_labels: Any = None,
            output_router_logits: Any = None,
            fused_lm_head: bool = False,
            router_aux_loss_coef: Any = None,
            **kwargs: Any,
        ) -> Any:
            if (
                (labels is None and shift_labels is None)
                or kwargs.get("output_logits", False)
                or past_key_values is not None
                or kwargs.get("cache") is not None
            ):
                call_kwargs = {k: v for k, v in kwargs.items() if k not in _TRL_ONLY_KWARGS}
                if past_key_values is not None:
                    call_kwargs["past_key_values"] = past_key_values
                if output_router_logits is not None:
                    call_kwargs["output_router_logits"] = output_router_logits
                if num_items_in_batch is not None:
                    call_kwargs["num_items_in_batch"] = num_items_in_batch
                if shift_labels is not None:
                    call_kwargs["shift_labels"] = shift_labels
                return orig_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    **call_kwargs,
                )
            if output_router_logits is None:
                output_router_logits = getattr(text_config, "output_router_logits", False)
            bb_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("logits_to_keep", "use_cache", *_TRL_ONLY_KWARGS)
            }
            if position_ids is not None:
                bb_kwargs["position_ids"] = position_ids
            if inputs_embeds is not None:
                bb_kwargs["inputs_embeds"] = inputs_embeds
            if output_attentions is not None:
                bb_kwargs["output_attentions"] = output_attentions
            if output_hidden_states is not None:
                bb_kwargs["output_hidden_states"] = output_hidden_states
            if output_router_logits:
                bb_kwargs["output_router_logits"] = True
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=None,
                use_cache=False,
                return_dict=True,
                **bb_kwargs,
            )
            hidden_states = (
                outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
            )

            if fused_lm_head and FusedCausalLMOutput is not None:
                import torch

                if shift_labels is None:
                    if hidden_states.ndim >= 3 and labels.ndim >= 2:
                        h_shift = hidden_states[..., :-1, :].contiguous()
                        targets_2d = labels[..., 1:].contiguous()
                    else:
                        h_shift = hidden_states
                        targets_2d = labels
                else:
                    h_shift = hidden_states
                    targets_2d = shift_labels
                targets_2d = targets_2d.to(device=h_shift.device, dtype=torch.long)
                mask = targets_2d != -100

                if compact_grpo:
                    if kwargs.get("support_ids") is not None:
                        raise ActuatorRefusal(
                            "Packed-GGUF GRPO does not support truncated support_ids "
                            "normalization.",
                            code="compat_conflict",
                        )
                    t_owner = trainer_ref() if trainer_ref is not None else None
                    eff_temp = float(getattr(t_owner, "temperature", 1.0) or 1.0)
                    # Pre-projection slicing via mask selects ONLY valid completion hidden states
                    # (a strict subset of hidden_states[:, -logits_to_keep-1:-1, :]): prompt and
                    # padding tokens are never projected through the packed lm_head.
                    if (not ref_only) and (torch.is_grad_enabled() or not self.training):
                        hidden_kept = h_shift[mask]
                        targets_kept = targets_2d[mask]
                        if hidden_kept.size(0) == 0:
                            zero_anchor = (h_shift.sum() * 0.0).to(torch.float32)
                            log_probs = h_shift.new_zeros(mask.shape, dtype=torch.float32) + zero_anchor
                            entropy = h_shift.new_zeros(mask.shape, dtype=torch.float32) + zero_anchor
                        else:
                            lp_k, ent_k, _, _ = packed_chunked_fused_outputs(
                                causal_head,
                                hidden_kept,
                                targets_kept,
                                softcap=softcap or None,
                                temperature=eff_temp,
                                logit_scale=logit_scale,
                                chunk_size=chunk_size,
                                compute_entropy=True,
                                compute_top1=False,
                                compute_mean_logits=False,
                                differentiable_entropy=True,
                            )
                            log_probs = lp_k.new_zeros(mask.shape).masked_scatter(mask, lp_k)
                            entropy = (
                                None
                                if ent_k is None
                                else ent_k.new_zeros(mask.shape).masked_scatter(mask, ent_k)
                            )
                    else:
                        flat_kept = mask.reshape(-1)
                        idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
                        if idx.numel() == 0:
                            log_probs = h_shift.new_zeros(mask.shape, dtype=torch.float32)
                            entropy = h_shift.new_zeros(mask.shape, dtype=torch.float32)
                        else:
                            hidden_kept = h_shift.reshape(-1, h_shift.size(-1)).index_select(0, idx)
                            targets_kept = targets_2d.reshape(-1).index_select(0, idx)
                            lp_k, ent_k, _, _ = packed_chunked_fused_outputs(
                                causal_head,
                                hidden_kept,
                                targets_kept,
                                softcap=softcap or None,
                                temperature=eff_temp,
                                logit_scale=logit_scale,
                                chunk_size=chunk_size,
                                compute_entropy=True,
                                compute_top1=False,
                                compute_mean_logits=False,
                                differentiable_entropy=False,
                            )
                            log_probs = (
                                lp_k.new_zeros(flat_kept.shape).index_copy_(0, idx, lp_k).view(mask.shape)
                            )
                            entropy = (
                                None
                                if ent_k is None
                                else ent_k.new_zeros(flat_kept.shape)
                                .index_copy_(0, idx, ent_k)
                                .view(mask.shape)
                            )
                    is_top1 = None
                    mean_logits = None
                elif compact_dpo:
                    if (not ref_only) and (torch.is_grad_enabled() or not self.training):
                        hidden_kept = h_shift[mask]
                        targets_kept = targets_2d[mask]
                        if hidden_kept.size(0) == 0:
                            z_f = h_shift.new_zeros(mask.shape, dtype=torch.float32)
                            log_probs = z_f
                            entropy: Any = z_f.clone()
                            is_top1: Any = h_shift.new_zeros(mask.shape, dtype=torch.bool)
                            mean_logits: Any = z_f.clone()
                        else:
                            lp_k, ent_k, top1_k, mean_k = packed_chunked_fused_outputs(
                                causal_head,
                                hidden_kept,
                                targets_kept,
                                softcap=softcap or None,
                                logit_scale=logit_scale,
                                chunk_size=chunk_size,
                                compute_entropy=True,
                                compute_top1=True,
                                compute_mean_logits=True,
                            )
                            log_probs = lp_k.new_zeros(mask.shape).masked_scatter(mask, lp_k)
                            entropy = (
                                None
                                if ent_k is None
                                else ent_k.new_zeros(mask.shape).masked_scatter(mask, ent_k)
                            )
                            is_top1 = (
                                None
                                if top1_k is None
                                else top1_k.new_zeros(mask.shape, dtype=torch.bool).masked_scatter(
                                    mask, top1_k
                                )
                            )
                            mean_logits = (
                                None
                                if mean_k is None
                                else mean_k.new_zeros(mask.shape).masked_scatter(mask, mean_k)
                            )
                    else:
                        flat_kept = mask.reshape(-1)
                        idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
                        if idx.numel() == 0:
                            log_probs = h_shift.new_zeros(mask.shape, dtype=torch.float32)
                        else:
                            hidden_kept = h_shift.reshape(-1, h_shift.size(-1)).index_select(0, idx)
                            targets_kept = targets_2d.reshape(-1).index_select(0, idx)
                            lp_k, _, _, _ = packed_chunked_fused_outputs(
                                causal_head,
                                hidden_kept,
                                targets_kept,
                                softcap=softcap or None,
                                logit_scale=logit_scale,
                                chunk_size=chunk_size,
                                compute_entropy=False,
                                compute_top1=False,
                                compute_mean_logits=False,
                            )
                            log_probs = (
                                lp_k.new_zeros(flat_kept.shape).index_copy_(0, idx, lp_k).view(mask.shape)
                            )
                        entropy = None
                        is_top1 = None
                        mean_logits = None
                else:
                    log_probs, entropy, is_top1, mean_logits = packed_chunked_fused_outputs(
                        causal_head,
                        h_shift,
                        targets_2d,
                        softcap=softcap or None,
                        logit_scale=logit_scale,
                        chunk_size=chunk_size,
                        compute_entropy=True,
                        compute_top1=True,
                        compute_mean_logits=False,
                    )

                loss = -log_probs.sum() / _divisor(mask, num_items_in_batch)
                aux_loss = None
                if output_router_logits:
                    loss, aux_loss = _moe_aux_loss(
                        outputs,
                        text_config,
                        attention_mask,
                        router_aux_loss_coef,
                        loss,
                    )
                return FusedCausalLMOutput(
                    loss=loss,
                    log_probs=log_probs,
                    entropy=entropy,
                    log_sum_sq_probs=None,
                    mean_logits=mean_logits,
                    is_top1=is_top1,
                    score_log_probs=None,
                    label_mask=mask,
                    aux_loss=aux_loss,
                )

            loss, num_correct_tokens, entropy_sum, num_valid_tokens = packed_chunked_causal_lm_loss(
                causal_head,
                hidden_states,
                labels,
                shift_labels=shift_labels,
                num_items_in_batch=num_items_in_batch,
                softcap=softcap or None,
                chunk_size=chunk_size,
                return_metrics=True,
            )
            aux_loss = getattr(outputs, "aux_loss", None)
            if (
                aux_loss is None
                and output_router_logits
                and getattr(outputs, "router_logits", None) is not None
            ):
                from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

                num_experts = (
                    getattr(self, "num_experts", None)
                    or getattr(text_config, "num_experts", None)
                    or getattr(text_config, "num_local_experts", None)
                    or getattr(text_config, "n_routed_experts", None)
                )
                top_k = getattr(text_config, "num_experts_per_tok", None)
                if num_experts and top_k:
                    aux_loss = load_balancing_loss_func(
                        outputs.router_logits,
                        num_experts,
                        top_k,
                        attention_mask,
                    )
            if aux_loss is not None and output_router_logits:
                coef = float(getattr(text_config, "router_aux_loss_coef", 0.0) or 0.0)
                if coef > 0.0:
                    loss = loss + coef * aux_loss.to(loss.device, loss.dtype)
            return _ChunkedCELMHeadOutput(
                loss=loss,
                logits=None,
                past_key_values=getattr(outputs, "past_key_values", None),
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
                num_correct_tokens=num_correct_tokens,
                entropy_sum=entropy_sum,
                num_valid_tokens=num_valid_tokens,
                aux_loss=aux_loss,
            )

        if forward_sig is not None:
            _packed_gguf_forward.__signature__ = forward_sig
        _packed_gguf_forward._actuator_original_forward = orig_forward
        causal.forward = types.MethodType(_packed_gguf_forward, causal)
        causal._actuator_packed_gguf_loss = True
        return True

    try:
        from trl import DPOTrainer
    except ImportError:
        DPOTrainer = None  # type: ignore[assignment,misc]

    if DPOTrainer is not None and isinstance(trainer, DPOTrainer):
        if getattr(trainer, "_actuator_packed_gguf_dpo", False):
            return True
        if getattr(trainer, "use_weighting", False) or getattr(trainer, "compute_metrics", None) is not None:
            return False

        # TRL 1.19+ DPOTrainer uses add_fused_lm_head (_fused_forward -> FusedCausalLMOutput).
        if FusedCausalLMOutput is not None and (
            _is_trl_fused_forward(target)
            or not hasattr(trainer, "_get_per_token_logps_and_entropies")
        ):
            ref_model = getattr(trainer, "ref_model", None)
            models: list[tuple[Any, Any, bool]] = [(target, head, False)]
            if ref_model is not None:
                ref_target = _unwrap_causal(ref_model)
                ref_head = (
                    ref_target.get_output_embeddings()
                    if hasattr(ref_target, "get_output_embeddings")
                    else None
                )
                if ref_head is not None and is_gguf_output_head(ref_head):
                    models.append((ref_target, ref_head, True))
            installed_any = False
            for causal_m, head_m, is_ref in models:
                if _attach_packed_forward(
                    causal_m, head_m, compact_dpo=True, ref_only=is_ref
                ):
                    installed_any = True
            if installed_any:
                trainer._actuator_packed_gguf_dpo = True
            return installed_any

        # Older TRL (<1.19) DPOTrainer fallback using _get_per_token_logps_and_entropies.
        import torch
        from trl.trainer.dpo_trainer import _ForwardRedirection

        from actuator.adapters.trl.fastpath.loss import packed_chunked_per_token_logps

        def _packed_gguf_dpo_logps(
            self: Any,
            dpo_model: Any,
            model_kwargs: Any,
            input_ids: Any,
            completion_mask: Any,
            *,
            compute_entropy: bool = True,
        ) -> tuple[Any, Any, Any]:
            unwrapped = self.accelerator.unwrap_model(dpo_model)
            causal = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
            dpo_backbone = getattr(causal, "base_model", None)
            if dpo_backbone is None or dpo_backbone is causal:
                dpo_backbone = getattr(causal, "model", None)
            with self.accelerator.autocast():
                outputs = dpo_backbone(**model_kwargs)
            kept = completion_mask[:, 1:].bool()
            dpo_head = (
                causal.get_output_embeddings()
                if hasattr(causal, "get_output_embeddings")
                else getattr(causal, "lm_head", None)
            )
            softcap = _softcap_of(causal)
            dpo_scale = _logit_scale_of(causal)
            if torch.is_grad_enabled():
                hidden = outputs.last_hidden_state[:, :-1][kept]
                targets = input_ids[:, 1:][kept]
                if hidden.size(0) == 0:
                    zeros = outputs.last_hidden_state.new_zeros(kept.shape, dtype=torch.float32)
                    return zeros, (zeros.clone() if compute_entropy else None), outputs
                with self.accelerator.autocast():
                    res = packed_chunked_per_token_logps(
                        dpo_head,
                        hidden,
                        targets,
                        softcap=softcap or None,
                        logit_scale=dpo_scale,
                        chunk_size=chunk_size,
                        compute_entropy=compute_entropy,
                    )
                logps, entropies = res if isinstance(res, tuple) else (res, None)
                per_token_logps = logps.new_zeros(kept.shape).masked_scatter(kept, logps)
                per_token_entropies = (
                    None
                    if entropies is None
                    else entropies.new_zeros(kept.shape).masked_scatter(kept, entropies)
                )
                return per_token_logps, per_token_entropies, outputs
            flat_kept = kept.reshape(-1)
            idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                zeros = outputs.last_hidden_state.new_zeros(kept.shape, dtype=torch.float32)
                return zeros, (zeros.clone() if compute_entropy else None), outputs
            last_hidden = outputs.last_hidden_state[:, :-1]
            hidden = last_hidden.reshape(-1, last_hidden.size(-1)).index_select(0, idx)
            targets = input_ids[:, 1:].reshape(-1).index_select(0, idx)
            with self.accelerator.autocast():
                res = packed_chunked_per_token_logps(
                    dpo_head,
                    hidden,
                    targets,
                    softcap=softcap or None,
                    logit_scale=dpo_scale,
                    chunk_size=chunk_size,
                    compute_entropy=compute_entropy,
                )
            logps, entropies = res if isinstance(res, tuple) else (res, None)
            per_token_logps = (
                logps.new_zeros(flat_kept.shape).index_copy_(0, idx, logps).view(kept.shape)
            )
            per_token_entropies = (
                None
                if entropies is None
                else entropies.new_zeros(flat_kept.shape)
                .index_copy_(0, idx, entropies)
                .view(kept.shape)
            )
            return per_token_logps, per_token_entropies, outputs

        if not hasattr(trainer, "_forward_redirection"):
            trainer._forward_redirection = _ForwardRedirection()
        trainer.use_liger_kernel = True
        trainer._actuator_fused_dpo = True
        trainer._actuator_packed_gguf_dpo = True
        trainer._get_per_token_logps_and_entropies = types.MethodType(
            _packed_gguf_dpo_logps, trainer
        )
        return True

    try:
        from trl import GRPOTrainer
    except ImportError:
        GRPOTrainer = None  # type: ignore[assignment,misc]

    if GRPOTrainer is not None and isinstance(trainer, GRPOTrainer):
        if getattr(getattr(trainer, "args", None), "cast_lm_head_to_fp32", False):
            raise ActuatorRefusal(
                "trainer_args.cast_lm_head_to_fp32: true is incompatible with packed GGUF output "
                "heads (TRL replaces ActuatorGGUFOutputHead.forward with dense F.linear on packed "
                "bytes). Remove trainer_args.cast_lm_head_to_fp32 (packed-GGUF chunked loss "
                "already computes logits and log-probs in FP32).",
                code="compat_conflict",
            )
        if getattr(trainer, "_actuator_packed_gguf_grpo", False):
            return True

        # TRL 1.19+ GRPOTrainer uses add_fused_lm_head (_fused_forward -> FusedCausalLMOutput),
        # invoked by GRPOTrainer._get_per_token_logps_and_entropies (keeping ActuatorGRPOTrainer's
        # _sampling_weights() and use_adapter/disable_adapter() ref-logprob hooks 100% intact).
        if FusedCausalLMOutput is not None and _is_trl_fused_forward(target):
            ref_model = getattr(trainer, "ref_model", None)
            grpo_models: list[tuple[Any, Any, bool]] = [(target, head, False)]
            if ref_model is not None:
                ref_target = _unwrap_causal(ref_model)
                ref_head = (
                    ref_target.get_output_embeddings()
                    if hasattr(ref_target, "get_output_embeddings")
                    else None
                )
                if ref_head is not None and is_gguf_output_head(ref_head):
                    grpo_models.append((ref_target, ref_head, True))
            installed_any = False
            trainer_wref = weakref.ref(trainer)
            for causal_m, head_m, is_ref in grpo_models:
                if _attach_packed_forward(
                    causal_m,
                    head_m,
                    compact_grpo=True,
                    ref_only=is_ref,
                    trainer_ref=trainer_wref,
                ):
                    installed_any = True
            if installed_any:
                trainer._actuator_packed_gguf_grpo = True
            return installed_any

        # Pre-1.19 TRL GRPOTrainer fallback without add_fused_lm_head: slice hidden_states to
        # [:, -logits_to_keep-1:-1, :] before packed lm_head projection and chain with
        # ActuatorGRPOTrainer._get_per_token_logps_and_entropies so _sampling_weights() stays intact.
        import torch

        from actuator.adapters.trl.fastpath.loss import packed_chunked_per_token_logps

        base_sig_params = set()
        with contextlib.suppress(TypeError, ValueError):
            base_sig_params = set(
                inspect.signature(GRPOTrainer._get_per_token_logps_and_entropies).parameters
            )
        returns_aux = "compute_aux_loss" in base_sig_params

        def _packed_gguf_grpo_logps(
            self: Any,
            grpo_model: Any,
            input_ids: Any,
            attention_mask: Any,
            logits_to_keep: int,
            batch_size: int | None = None,
            compute_entropy: bool = False,
            compute_aux_loss: bool = False,
            **extra_inputs: Any,
        ) -> Any:
            if extra_inputs.get("sampling_mask") is not None:
                raise ActuatorRefusal(
                    "Packed-GGUF GRPO does not support truncated sampling_mask normalization.",
                    code="compat_conflict",
                )
            bs = int(batch_size or input_ids.size(0))
            eff_temp = float(getattr(self, "temperature", 1.0) or 1.0)
            unwrapped = self.accelerator.unwrap_model(grpo_model)
            causal = (
                unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
            )
            grpo_backbone = getattr(causal, "base_model", None)
            if grpo_backbone is None or grpo_backbone is causal:
                grpo_backbone = getattr(causal, "model", None)
            grpo_head = (
                causal.get_output_embeddings()
                if hasattr(causal, "get_output_embeddings")
                else getattr(causal, "lm_head", None)
            )
            grpo_softcap = _softcap_of(causal)
            grpo_scale = _logit_scale_of(causal)
            cfg = getattr(causal, "config", None)
            t_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg

            all_logps: list[torch.Tensor] = []
            all_entropies: list[torch.Tensor] = []
            all_aux: list[torch.Tensor] = []
            for start in range(0, input_ids.size(0), bs):
                end = min(start + bs, input_ids.size(0))
                ids_b = input_ids[start:end]
                mask_b = attention_mask[start:end]
                bb_in: dict[str, Any] = {
                    "input_ids": ids_b,
                    "attention_mask": mask_b,
                    "use_cache": False,
                    "return_dict": True,
                }
                if compute_aux_loss:
                    bb_in["output_router_logits"] = True
                with self.accelerator.autocast():
                    outputs = grpo_backbone(**bb_in)
                last_hidden = (
                    outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
                )
                # Pre-projection slice: never project prompt tokens through packed lm_head.
                keep = int(logits_to_keep)
                if keep <= 0:
                    zero_anchor = (last_hidden.sum() * 0.0).to(torch.float32)
                    empty_shape = (ids_b.size(0), 0)
                    lp = last_hidden.new_zeros(empty_shape, dtype=torch.float32) + zero_anchor
                    ent = (
                        (last_hidden.new_zeros(empty_shape, dtype=torch.float32) + zero_anchor)
                        if compute_entropy
                        else None
                    )
                else:
                    h_slice = last_hidden[:, -keep - 1 : -1, :].contiguous()
                    target_slice = ids_b[:, -keep:].contiguous()
                    mask_slice = mask_b[:, -keep:]
                    labels_slice = target_slice.masked_fill(mask_slice == 0, -100)
                    with self.accelerator.autocast():
                        lp, ent = packed_chunked_per_token_logps(
                            grpo_head,
                            h_slice,
                            labels_slice,
                            softcap=grpo_softcap or None,
                            temperature=eff_temp,
                            logit_scale=grpo_scale,
                            chunk_size=chunk_size,
                            compute_entropy=bool(compute_entropy),
                            differentiable_entropy=True,
                        )
                all_logps.append(lp)
                if compute_entropy and ent is not None:
                    all_entropies.append(ent)
                if compute_aux_loss:
                    _, aux_val = _moe_aux_loss(
                        outputs,
                        t_cfg,
                        mask_b,
                        None,
                        lp.new_zeros(()),
                    )
                    all_aux.append(lp.new_zeros(()) if aux_val is None else aux_val)

            logps_cat = torch.cat(all_logps, dim=0)
            ent_cat = torch.cat(all_entropies, dim=0) if compute_entropy else None
            if returns_aux:
                aux_out = torch.stack(all_aux).mean() if compute_aux_loss and all_aux else None
                return logps_cat, ent_cat, aux_out
            return logps_cat, ent_cat

        trainer._actuator_packed_gguf_grpo = True
        if hasattr(trainer, "_sampling_weights"):
            trainer._actuator_packed_gguf_logps_fn = types.MethodType(
                _packed_gguf_grpo_logps, trainer
            )
        else:
            trainer._get_per_token_logps_and_entropies = types.MethodType(
                _packed_gguf_grpo_logps, trainer
            )
        return True

    try:
        from trl import SFTTrainer
    except ImportError:
        SFTTrainer = None  # type: ignore[assignment,misc]

    trainer_args = getattr(trainer, "args", None)
    loss_type = getattr(trainer_args, "loss_type", None)
    trl_fused_head = _is_trl_fused_forward(target)
    if (
        SFTTrainer is None
        or not isinstance(trainer, SFTTrainer)
        or any(cls.__name__ == "ActuatorDistillTrainer" for cls in type(trainer).__mro__)
        or getattr(trainer, "compute_loss_func", None) is not None
        or getattr(trainer, "label_smoother", None) is not None
        or (
            loss_type != "chunked_nll"
            and not (loss_type in ("nll", "dft") and trl_fused_head)
        )
        or bool(getattr(trainer_args, "use_liger_kernel", False))
    ):
        return False

    return _attach_packed_forward(target, head, compact_dpo=False, ref_only=False)


def _lora_config(recipe: ApplianceRecipe) -> Any:
    """``LoraConfig(**lora_kwargs(recipe))`` with the method's task type: ``SEQ_CLS`` for a
    reward model, which makes PEFT train and save the new reward head beside the adapter
    (``modules_to_save`` gains ``classifier`` and ``score``, PEFT 0.21.2
    ``peft_model.py:1830-1836``); ``CAUSAL_LM`` otherwise."""
    try:
        from peft import LoraConfig
    except ImportError:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            "lora: training an adapter needs PEFT, which is not installed; it comes with "
            f"the trl extra: {install_command('trl')}. Nothing was trained."
        ) from None

    task = "SEQ_CLS" if recipe.transform.kind == "reward" else "CAUSAL_LM"
    return LoraConfig(**lora_kwargs(recipe), task_type=task)


def model_class(kind: str) -> type:
    """The transformers class a run of ``transform.kind`` loads its model with:
    :func:`_reward_model` for ``reward``, the causal language model otherwise. Asked by
    ``actuator.adapters.loading.loaders``, the one choice every load makes (a reward model's
    head there)."""
    if kind == "reward":
        return _reward_model()
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM


@functools.cache
def _reward_model() -> type:
    """``AutoModelForSequenceClassification`` loading one output, the reward
    (``num_labels=1``), as TRL loads a reward model by name, both to train one
    (``reward_trainer.py:394``) and to reward GRPO with one (``grpo_trainer.py:540-542``);
    ``RewardTrainer`` refuses any other head (``reward_trainer.py:412-417``). A ``num_labels``
    the caller passes is kept."""
    from transformers import AutoModelForSequenceClassification

    class RewardModel(AutoModelForSequenceClassification):
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            return super().from_pretrained(*args, **{"num_labels": 1, **kwargs})

    return RewardModel


_SPECIAL_TOKENS = ("bos_token_id", "eos_token_id", "pad_token_id")


def trained_config(model: Any) -> dict[str, Any]:
    """What :func:`merge_onto_base` reads off the trained model, as JSON, for the merge's own
    process (:func:`merged_export`) once the training stage has exited: the special-token ids, which
    transformers aligns with the tokenizer at train start on the trained model only
    (trainer_utils.py:1172, trainer.py:1407), and the generation config, as the text
    ``generation_config.json`` would hold (``GenerationConfig.save_pretrained`` writes
    ``to_json_string(use_diff=True, keys_to_pop=["compile_config"])``, 5.15.1
    ``generation/configuration_utils.py:872-919``), ``None`` for a model that does not generate
    (a reward model, ``modeling_utils.py:1357``). ``model`` is the trained PEFT model. Carried in
    the stage's record (``flows.TRAINED_FILE``), not beside the adapter: ``export --adapter``
    copies ``adapter/`` whole (``actuators/quantize.adapter``), so a file added there would
    change that export."""
    trained = model.get_base_model()
    generation = trained.generation_config if trained.can_generate() else None
    return {
        **{name: getattr(trained.config, name, None) for name in _SPECIAL_TOKENS},
        "generation_config": None
        if generation is None
        else json.loads(generation.to_json_string(keys_to_pop=["compile_config"])),
    }


def merge_onto_base(spec: Mapping[str, Any]) -> Any:
    """The adapter the training stage wrote merged into the base loaded as an unquantized run
    loads it, ``(model, tokenizer)``: one rule for a 4-bit run's merge and a sharded run's, made
    in the merge's own process once the stage has exited (:func:`merged_export`). ``spec`` is
    that process's (``measure``'s module docstring): the run's ``model``, ``tokenizer``,
    ``model_args`` and ``chat_template`` (``appliance.template_source``'s path or id), as the
    measurement takes them, ``dtype`` (the run's declared one, else the checkpoint's own, as a
    graphics-card LoRA run loads it, ``appliance._model_options``; never the processor's
    float32), and under ``merge`` the run's ``kind``, the
    ``adapter`` directory (the run's ``adapter/``: PEFT's ``save_pretrained`` with the run's
    tokenizer) and ``trained``, the stage's :func:`trained_config`: the export carries the
    trained model's special tokens and generation config, as a 16-bit, one-process run's does
    (``None`` for an adapter merged after its run, ``quantize.merged``, which kept no such record:
    then transformers' own alignment of them with the run's tokenizer, as its trainer made it).
    An adapter key that does not land is refused: merged without it, the export would be the
    untouched base.

    **The base's placement** on a computer without an NVIDIA GPU (an adapter exported after its
    run, ``quantize.merged``) is whole in its memory, as PEFT and Axolotl merge on a CPU; with
    one, it is the measurement's (``measure._spread``): the run's GPUs first,
    the remainder in this computer's memory, never the disk, a tenth of each GPU kept for the
    merge's temporaries, in place of reading it whole into host memory (``disable_mmap``, which
    would hold the whole base in host memory for every merge). The merge runs no forward,
    so accelerate's hooks are taken off once it is placed (``remove_hook_from_submodules``, which
    puts each tensor accelerate held for this computer's memory back there, accelerate 1.14.0
    ``hooks.py:433-440``), as PEFT's own loader takes them off a base placed partly in this
    computer's memory before it adds an adapter (PEFT 0.21.2 ``peft_model.py:550-553``): every
    layer then holds real tensors where it was placed, and PEFT puts each layer's adapter beside
    its base weight (``tuners_utils.py:2149-2212``) and merges it there. The stale
    ``hf_device_map`` goes with the hooks, so transformers writes the merged model as the plain
    model it now is (``modeling_utils.py:3460-3468``, ``:3497-3498``), and a base unpacked from
    MXFP4 drops the weight conversions its load kept (``loading.unquantized``). Once merged, the
    base's and the adapter's files leave the page cache before the export is written, where they and
    the export would not fit in memory together (:func:`drop_page_cache`).

    **The merge base is the 16-bit checkpoint**, in the dtype an unquantized LoRA run loads it in
    (``appliance._model_options``; a checkpoint stored in MXFP4 unpacked to full precision as the
    run's load unpacked it, ``loading.dequantized``), for a 4-bit run too. A checkpoint stored in
    bitsandbytes 4-bit has no 16-bit weights: it loads 4-bit from its own config, into this
    computer's memory, and is dequantized there by transformers' own route before it is placed
    (``measure._spread``, ``loading.full_precision``), the base the untouched model was scored on,
    as Axolotl merges such a base. Either way the artifact scored
    and exported is a
    full-precision model, scored in the numerics the untouched model was; PEFT's merge into
    bitsandbytes' layers would re-quantize the sum, and transformers refuses to cast a
    bitsandbytes model to the scoring dtype. Unsloth's public
    merged save (``save_pretrained_merged``) takes the same route: it folds the adapter into
    the original 16-bit weights, not into the 4-bit layers it trained on. Axolotl's default
    ``memory_efficient`` merge instead quantizes and
    dequantizes the base for a QLoRA adapter (``cli/merge_lora.py:37``, ``:134-142``;
    ``cli/utils/lora_merge.py:442``).

    The base loads as the run's model class (``loading.loaders`` for the run's ``kind``, and, where
    the run's model was synced to vLLM, ``merge["vllm"]``, ``appliance.synced_to_vllm``, the class
    its checkpoint declares, so the adapter's keys are the base's); a reward
    model's adapter is rebuilt as PEFT rebuilds a saved one, through the class its task type maps
    to (``PeftModel.from_pretrained``, PEFT 0.21.2 ``peft_model.py:584-599``), which wraps the
    reward head so its trained weights land. A run on rows with images saved its processor
    beside its adapter (the training stage saves the run's tokenizer there, and on such rows that
    is the processor, ``appliance.build_trainer``), so ``loading.holds_processor`` on the adapter
    folder says it: the base then loads as the image-text class, read off the base's
    configuration, and the processor is what is returned, so the export holds it as a
    one-process run's does.

    Under ``training.chat_template`` the base gets the template as the trained model got it at
    its load (``appliance._load_model``): TRL's ``clone_chat_template`` from
    ``appliance.template_source`` (the pinned revision's files; TRL takes no revision,
    ``chat_template_utils.py:91-92``) with the run's tokenizer, which resizes the embeddings to
    the trained vocabulary (``:110-133``), where ``measure._spread`` says (after placing the base
    on the GPUs, before placing it where it spills). The tokenizer is loaded as the measurement
    of the untouched model loads it for the same clone (``measure.measure``): the resize reads
    only its vocabulary (``len(tokenizer.vocab)``, ``:114``), which ``appliance._tokenizer``'s
    two further steps leave as it is (an end token made the pad token adds none; the template
    it sets, the clone sets again, ``:95``). What trained is what the recipe's own adapter names,
    in the adapter's own state (an embedding layer trained whole among it, :func:`names_embeddings`);
    a row the clone added that nothing trained, its padding for one, is drawn again here by the
    same resize as at training, at the old rows' mean with the covariance scaled by 1e-9
    (transformers 5.15.1 ``modeling_utils.py:3098-3121``), so no untrained layer is saved. The
    tokenizer returned is the trained one, as the stage saved it beside the adapter."""
    import torch
    from accelerate.hooks import remove_hook_from_submodules
    from peft import (
        MODEL_TYPE_TO_PEFT_MODEL_MAPPING,
        PeftConfig,
        PeftModel,
        set_peft_model_state_dict,
    )
    from peft.utils import SAFETENSORS_WEIGHTS_NAME, TrainableTokensWrapper, load_peft_weights
    from transformers import AutoConfig, GenerationConfig

    from actuator.adapters.loading import dequantized, holds_processor, unquantized
    from actuator.adapters.trl.appliance import resolve_vlm_loaders
    from actuator.adapters.trl.measure import _spread
    from actuator.recipes.pipeline import FlowError

    merge = spec["merge"]
    saved, trained = Path(merge["adapter"]), merge["trained"]
    # The one load option a tokenizer shares with its model (appliance._tokenizer).
    shared = {key: value for key, value in spec["model_args"].items() if key == "trust_remote_code"}
    options = dict(spec["model_args"])  # the dtype, which Actuator sets, wins (_model_options)
    if spec["dtype"]:
        options["dtype"] = getattr(torch, spec["dtype"])
    else:  # none recorded (an adapter merged after its run): the checkpoint's own, never float32
        options.setdefault("dtype", "auto")
    source, revision = hub_source(spec["model"])
    config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    unpack = dequantized(config)  # a base stored in MXFP4, unpacked as the run loaded it
    options.update(unpack)
    loader, encoder = resolve_vlm_loaders(
        merge["kind"], config, images=holds_processor(saved), declared=merge["vllm"]
    )
    template, tokenizer = spec["chat_template"], None
    if template is not None:  # a text run's (the setting is refused beside rows with images)
        tokenizer_source, tokenizer_revision = hub_source(spec["tokenizer"] or spec["model"])
        tokenizer = encoder.from_pretrained(tokenizer_source, revision=tokenizer_revision, **shared)
    if torch.cuda.is_available():
        base = _spread(loader, source, revision, options, template=template, tokenizer=tokenizer)
        if base is None:
            raise FlowError(
                f"{spec['model']} in 16 bits does not fit the GPUs this run uses and this "
                f"computer's memory together. Run on a computer with more memory; the adapter is "
                f"kept in adapter/. Nothing was exported."
            )
        remove_hook_from_submodules(base)
        base.__dict__.pop("hf_device_map", None)
    else:
        # No NVIDIA GPU (a Mac, a computer with none; only an adapter exported after its run
        # merges here): the base whole in this computer's memory, as PEFT and Axolotl merge on a
        # CPU. The merge runs no forward, so no accelerator is asked for.
        from actuator.adapters.loading import full_precision
        from actuator.adapters.trl.measure import _cloned

        base = full_precision(loader.from_pretrained(source, revision=revision, **options))
        if template is not None:
            base = _cloned(base, tokenizer, template)
    if unpack:  # saved as the plain model, not under the unpacking's keys
        base = unquantized(base)
    # A base stored in bitsandbytes 4-bit arrives in full precision: _spread dequantizes it in
    # this computer's memory before placing it (loading.full_precision).
    if trained is not None:
        for name in _SPECIAL_TOKENS:
            setattr(base.config, name, trained[name])
        if base.can_generate():  # a reward model has no generation config (modeling_utils.py:1357)
            base.generation_config = GenerationConfig.from_dict(trained["generation_config"])
    config = PeftConfig.from_pretrained(str(saved))
    rebuild = (
        MODEL_TYPE_TO_PEFT_MODEL_MAPPING["SEQ_CLS"] if config.task_type == "SEQ_CLS" else PeftModel
    )
    adapted = rebuild(base, config)
    loaded = set_peft_model_state_dict(adapted, load_peft_weights(str(saved), device="cpu"))
    # Non-strict by design (peft/utils/save_and_load.py:649); a trained key that did not land is
    # dropped: PEFT's own definition of a missing one (peft_model.py:1521-1539), and the layers
    # trained whole and the token rows the recipe's lora_args names. An output layer tied to the
    # input embeddings holds the input's rows under a second name (PEFT registers the one delta
    # under both layers, tuners/trainable_tokens/layer.py:66-69), which no saved key fills, so
    # that name is not missing.
    tied = tuple(
        f"{name}.token_adapter."
        for name, module in adapted.named_modules()
        if isinstance(module, TrainableTokensWrapper)
        and module.token_adapter.tied_adapter is not None
    )
    weights = ("lora_", "trainable_tokens_delta", "modules_to_save")  # what training changed
    dropped = [
        k for k in loaded.missing_keys if any(w in k for w in weights) and not k.startswith(tied)
    ] + list(loaded.unexpected_keys)
    if dropped:
        raise ActuatorDefect(
            f"the trained LoRA adapter did not load onto the unquantized base for the merge: "
            f"{len(dropped)} key(s) dropped, first {dropped[:3]}"
        )
    merged = _merged(adapted)
    drop_page_cache(spec["model"], spec["model_args"], saved / SAFETENSORS_WEIGHTS_NAME)
    tokenizer = encoder.from_pretrained(str(saved), **shared)
    if trained is None:
        # A run that kept no record of its trained model (an adapter exported after the run,
        # quantize.merged): transformers' own alignment of the special tokens with the run's
        # tokenizer, the one its trainer made on the trained model at train start (trainer.py:1407).
        from transformers.trainer_utils import align_special_tokens

        align_special_tokens(merged, tokenizer)
    return merged, tokenizer


def drop_page_cache(model: str, model_args: Mapping[str, Any], adapter: Path | None = None) -> None:
    """The page cache of the files a scored export's process has read for the last time, given
    back before it writes the export: the base's weights and, where one was read, the adapter's.
    Both writers call it: the training stage (``flows.steer_and_guard``) and the merge's process
    (:func:`merge_onto_base`). The base's files are :data:`HF_WEIGHTS` in its folder: a local
    one, or the Hub-cache snapshot holding its ``config.json``, found by huggingface_hub's
    cache-only ``try_to_load_from_cache`` with ``model_args``' ``cache_dir``, as the load found
    them. Each file gets ``posix_fadvise(POSIX_FADV_DONTNEED)``, as vLLM
    (``drop_checkpoint_cache``, ``model_executor/model_loader/weight_utils.py:896-927`` at
    9c778e9) and SGLang ("used to avoid CPU OOM in RL", ``srt/model_loader/
    weight_utils.py:1128-1142`` at b234b5c) release a checkpoint once its weights are copied
    out. The kernel drops only clean pages no mapping holds (SGLang's notes,
    ``multimodal_gen/test/server/ascend/conftest.py:68-69``, ``srt/models/
    qwen4_exp_ple_table.py:152-153``): a later reader gets the same bytes, from disk.
    transformers, safetensors and huggingface_hub never release what they read, so without the
    call the base's pages stay beside the export's written ones. The export's pages stay: its
    hash reads them back at once and the
    final measurement loads them next.

    **Only when they would not fit together.** The drop exists because the process's own pages
    and the base's, read beside the export being written, can push its memory to where reclaim
    has to act, and reclaim under pressure is systemd-oomd's kill condition on Ubuntu. Where the
    base's files and the export fit in the memory reclaim
    acts on (:func:`_fit_together`), nothing is dropped, so the next run on this base reads it
    warm, as Unsloth's does (it drops no page cache); otherwise everything above is dropped.

    Advice only, so it never fails the export: without the call (macOS, Windows) nothing is
    done; a base folder the lookup does not find is skipped; an error of the lookup or of a
    file is named in a warning, and those pages stay."""
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return
    from huggingface_hub import try_to_load_from_cache

    base: list[Path] = []
    try:
        source, revision = hub_source(model)
        folder: Path | None = Path(source).expanduser()
        if not folder.is_dir():  # a Hub id (hub_source returns an existing local path as it is)
            config = try_to_load_from_cache(
                source, "config.json", cache_dir=model_args.get("cache_dir"), revision=revision
            )
            folder = Path(config).parent if isinstance(config, str) else None
        if folder is not None:
            base = [path for pattern in HF_WEIGHTS for path in folder.glob(pattern)]
    except (OSError, ValueError) as exc:  # ValueError: the lookup's own (HFValidationError)
        logger.warning("the files of %s keep their page cache: %s", model, exc)
    if base and _fit_together(base):
        return
    for path in ([] if adapter is None else [adapter]) + base:
        try:
            with path.open("rb") as stream:
                advise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            logger.warning("%s keeps its page cache: %s", path, exc)


def _fit_together(base: Sequence[Path]) -> bool:
    """Whether the base's weight files ``base`` and the export written from them fit, together,
    in the memory reclaim acts on (:func:`_reclaimable_room`); ``False`` where either side
    cannot be read, so the pages are dropped.

    The base's side is its files' bytes, the most of it the page cache can hold. The export's is
    bounded from above without its model: every weight in 32 bits, the widest dtype a scored
    export is written in, over the weights the checkpoint's safetensors headers list, each
    header read without the tensors' data by huggingface_hub's own reader
    (``parse_local_safetensors_file_metadata``, its weights counted by dtype, huggingface_hub
    1.32.0 ``hf_api.py:15180-15229``, ``utils/_safetensors.py:64-70``). A byte of an 8-bit
    unsigned tensor, the storage of a packed 4-bit form (bitsandbytes 4-bit, MXFP4),
    counts as two weights. A ``.bin`` checkpoint has no header to read, so it is not bounded."""
    from huggingface_hub import parse_local_safetensors_file_metadata
    from huggingface_hub.errors import SafetensorsParsingError

    room = _reclaimable_room()
    if room is None:
        return False
    weights = 0
    try:
        for path in base:
            if path.suffix != ".safetensors":
                return False
            counts = parse_local_safetensors_file_metadata(path).parameter_count
            weights += sum(n * (2 if dtype == "U8" else 1) for dtype, n in counts.items())
        stored = sum(path.stat().st_size for path in base)
    except (OSError, SafetensorsParsingError) as exc:
        logger.warning("the base's size could not be read, so its page cache is dropped: %s", exc)
        return False
    return stored + 4 * weights <= room


def _reclaimable_room() -> int | None:
    """The bytes the kernel can give this process's pages before reclaim has to act (the scope's
    own memory, its page cache and the rest), not this computer's total: ``MemAvailable``
    (``/proc/meminfo``, the kernel's own estimate of memory
    available without swapping, free memory and the page cache it can drop), and, under a cgroup
    v2 limit on this process's group or a group above it (``memory.max``, or ``memory.high``,
    where the kernel starts reclaiming), that limit less what the group holds that is not page
    cache (``memory.current`` less ``memory.stat``'s ``file``), the smaller of the two. ``None``
    where ``/proc/meminfo`` or a limited group's counters cannot be read."""
    try:
        fields = dict(
            line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
        )
        room = int(fields["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None
    try:  # cgroup v2: the one line "0::<path>"
        lines = Path("/proc/self/cgroup").read_text().splitlines()
        group = next(line[3:] for line in lines if line.startswith("0::"))
    except (OSError, StopIteration):
        return room
    root = Path("/sys/fs/cgroup")
    folder = root / group.strip("/")
    while True:
        try:
            values = [
                (folder / name).read_text().strip()
                for name in ("memory.max", "memory.high")
                if (folder / name).is_file()  # the root group has neither
            ]
            limits = [int(value) for value in values if value != "max"]
            if limits:
                held = int((folder / "memory.current").read_text())
                stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
                room = min(room, min(limits) - held + int(stat["file"]))
        except (OSError, KeyError, ValueError):
            return None
        if folder == root or root not in folder.parents:
            return room
        folder = folder.parent


def merged_export(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The merge's process (``python -m actuator.adapters.trl.measure`` with a ``merge`` spec,
    which ``flows.after_training`` starts through ``flows.run_measurement``, the measurements' own
    mechanism, once the training stage has exited): :func:`merge_onto_base`'s model written to
    ``spec["merge"]["export"]`` by the backend-native exporter with its 5 GB shards
    (``flows.save_model_and_tokenizer`` through ``export_backend_native``, the bytes a one-process
    run's scored export has, published unhashed as that one is: the final measurement hashes them
    as it reads them (``flows._final_measurement``)). Returns, as JSON, ``staged`` (the export's
    ``ExportArtifact.as_dict()``) and ``placement``, where the base sat while it merged
    (``measure._placement``). Its GPU memory, CUDA context included, goes when the process
    exits, before the final measurement starts."""
    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl.measure import _placement
    from actuator.recipes.pipeline import save_model_and_tokenizer

    model, tokenizer = merge_onto_base(spec)
    exported = export_backend_native(
        (model, tokenizer),
        Path(spec["merge"]["export"]),
        exporter=save_model_and_tokenizer,
        hashed=False,
    )
    return {"staged": exported.as_dict(), "placement": _placement(model)}


def _merged(model: Any) -> Any:
    """PEFT's merge with its own check kept (``safe_merge=True``: each merged weight is tested
    with ``torch.isfinite`` before it is written, PEFT 0.21.2 ``tuners/lora/layer.py:984-987``).
    The ``ValueError`` it raises for a weight that is not a number means training diverged; it
    is refused in a plain sentence (exit 2: in the training stage, through the launched writer's
    ``refused.txt``; in the merge's process, :func:`merged_export`, as its ``refused``, which the
    launching process prints), never left to end as an internal error. Nothing is exported: the
    merge comes before the final measurement."""
    from actuator.recipes.pipeline import FlowError

    try:
        return model.merge_and_unload(safe_merge=True)
    except ValueError as exc:
        if not str(exc).startswith("NaNs detected in the merged"):
            raise
        raise FlowError(
            "Training diverged: the trained weights hold NaN or inf (values that are not "
            "numbers), so nothing was exported. Run it again with a lower "
            "training.learning_rate."
        ) from None


def merge_lora(model: Any, dtype: Any = None) -> Any:
    """A one-process 16-bit run's trained adapter merged into the weights it adapted, on the
    GPU it trained on (PEFT's ``merge_and_unload``, :func:`_merged`). A 4-bit run's and a sharded
    run's are merged after the training stage (:func:`merged_export`), by the same rule.
    ``dtype``, where not ``None``, is what the merged weights are cast to before they are written
    (and, where the final measurement reads the written files, scored):
    ``appliance.merged_dtype``, the checkpoint's own for a LoRA run the processor trained in
    float32, so its export is stored as a graphics-card run's is.

    Called once training ends and before the final measurement, so the ship-gate scores
    and the export writes one model. Merging after scoring is not the same artifact: float
    rounding between ``W·x + s·B·(A·x)`` and ``(W + s·B·A)·x``, amplified by near-tied logits,
    can change the merged export's greedy completions from the scored adapter model's, where
    a full-weight export reproduces its scored completions exactly.
    """
    from accelerate.utils.memory import clear_device_cache

    clear_device_cache()  # training's free blocks are in pieces: the merge's are mapped afresh
    merged = _merged(model)
    return merged if dtype is None else merged.to(dtype)


def _env_dataset(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Build an HF ``Dataset`` from heterogeneous environment rows without Arrow loss.

    ``Dataset.from_list`` infers columns from row 0 alone, dropping optional keys that
    appear only in later rows and padding absent keys with ``None``. In addition,
    ``datasets.features.Json`` serializes floats via ``ujson`` at 10-digit precision,
    truncating tiny scientific tolerances (e.g. ``1e-11`` -> ``0.0``). We build the
    full union of columns across all rows and attach exact per-row metadata JSON in
    :data:`~actuator.probes.envs.base.ROW_META_JSON_COL` via stdlib ``json.dumps``.
    """
    from datasets import Dataset

    from actuator.probes.envs.base import ROW_META_JSON_COL

    if not rows:
        return Dataset.from_dict({})
    enriched: list[dict[str, Any]] = []
    for raw in rows:
        item = dict(raw)
        if ROW_META_JSON_COL not in item:
            meta = {k: v for k, v in item.items() if k != "prompt"}
            item[ROW_META_JSON_COL] = json.dumps(meta, default=str)
        enriched.append(item)
    columns = dict.fromkeys(key for row in enriched for key in row)
    columnar = {key: [row.get(key) for row in enriched] for key in columns}
    try:
        return Dataset.from_dict(columnar, on_mixed_types="use_json")
    except TypeError:
        import pyarrow as pa

        safe: dict[str, list[Any]] = {}
        for key, vals in columnar.items():
            try:
                Dataset.from_dict({key: vals})
                safe[key] = vals
            except (TypeError, ValueError, pa.ArrowInvalid, pa.ArrowTypeError):
                safe[key] = [None if v is None else json.dumps(v, default=str) for v in vals]
        return Dataset.from_dict(safe)


def dpo_loss_type_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Forward typed ``training.dpo_loss_type`` into TRL ``DPOConfig(loss_type=...)``."""
    if recipe.transform.kind != "dpo":
        return {}
    loss_type = recipe.trainer_settings.dpo_loss_type
    return {"loss_type": str(loss_type)} if loss_type is not None else {}


def uses_harness_sleep_wake(recipe: ApplianceRecipe) -> bool:
    """Whether an opt-in external-harness GRPO recipe runs on the 1-GPU sleep/wake path."""
    from actuator.adapters.trl.environments import (
        resolve_harness_runtime_options,
        trains_on_harness,
    )

    if recipe.transform.kind != "grpo" or not trains_on_harness(recipe):
        return False
    opts = resolve_harness_runtime_options(recipe)
    exec_mode = opts["execution_mode"]
    if exec_mode == "sleep_wake_1gpu":
        return True
    if os.environ.get("ACTUATOR_VLLM_SLEEP_MODE") == "1":
        return True
    if exec_mode == "shared_vllm_async":
        return False
    if recipe.trainer_args.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER"):
        return False
    import torch

    return (not torch.cuda.is_available()) or torch.cuda.device_count() <= 1


def _resolve_async_grpo_dtype(
    recipe: ApplianceRecipe,
    common: Mapping[str, Any],
    *,
    cuda_available: bool | None = None,
    bf16_supported: bool | None = None,
) -> str:
    """Resolve ``AsyncGRPOConfig.dtype`` without falling into TRL's ``'float32'`` default on CUDA.

    TRL's ``AsyncGRPOConfig.dtype`` defaults to ``'float32'``, which ``AsyncGRPOTrainer.__init__``
    propagates into ``model_init_kwargs.setdefault('dtype', args.dtype)``. On recipes that omit
    ``training.dtype``, ``trainer_arguments`` leaves ``bf16``/``fp16`` unset so TRL enables bf16
    autocast, while ``AsyncGRPOConfig.dtype`` would otherwise stay ``'float32'`` (2x VRAM and
    FlashAttention/tree_fa3 dtype assertion failure).
    """
    settings = recipe.trainer_settings
    explicit_dtype = (recipe.trainer_args or {}).get("dtype") or settings.dtype
    if explicit_dtype is not None:
        return str(explicit_dtype)
    if common.get("bf16") is True:
        return "bfloat16"
    if common.get("fp16") is True:
        return "float16"
    if common.get("bf16") is False or common.get("use_cpu") is True:
        return "float32"
    if cuda_available is None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if bf16_supported is None and cuda_available:
                bf16_supported = bool(torch.cuda.is_bf16_supported())
        except ImportError:
            cuda_available = False
    if cuda_available:
        if bf16_supported is None:
            try:
                import torch

                bf16_supported = bool(torch.cuda.is_bf16_supported())
            except ImportError:
                bf16_supported = False
        return "bfloat16" if bf16_supported else "float16"
    return "float32"


def _build_harness_grpo_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    *,
    common: dict[str, Any],
    peft_config: Any,
) -> Any:
    """Build the opt-in loop-owning external-harness GRPO trainer (1-GPU sleep/wake or
    2+ GPU non-pausing multi-LoRA ``HarnessAsyncGRPOTrainer``)."""
    from actuator.adapters.trl.async_grpo import (
        HarnessHealthCallback,
        SingleGpuHarnessGRPOTrainer,
    )
    from actuator.adapters.trl.environments import (
        HarborOpenEnvRolloutWorker,
        build_harness_targets,
        resolve_harbor_task_dirs,
        resolve_harness_runtime_options,
    )
    from actuator.adapters.trl.grpo_health import GrpoHealthMonitor
    from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge
    from actuator.adapters.trl.harness_grpo import (
        EfficiencyShaperConfig,
        build_harness_async_grpo_trainer,
    )

    settings = recipe.trainer_settings
    opts = resolve_harness_runtime_options(recipe)
    targets = build_harness_targets(recipe)
    task_dirs = resolve_harbor_task_dirs(recipe)
    health_monitor = GrpoHealthMonitor()
    shaper = EfficiencyShaperConfig(
        enabled=opts["efficiency_shaping"],
        weight=opts["efficiency_weight"],
        default_tool_budget=opts["default_tool_budget"],
    )
    raw_concurrency = opts["max_concurrent_containers"]
    concurrency = max(1, int(raw_concurrency)) if raw_concurrency is not None else 1
    bridge = HarborOpenEnvBridge(
        run_id=opts["run_id"],
        max_output_tokens=int(settings.max_length or 8192),
        max_concurrent_containers=concurrency,
    )
    num_generations = max(2, int(recipe.trainer_args.get("num_generations") or 4))
    vllm_url = recipe.trainer_args.get("vllm_server_base_url") or os.environ.get(
        "ACTUATOR_VLLM_SERVER"
    )
    init_adapter_path = opts["init_adapter_path"]
    graceful_abstention = bool(getattr(recipe.transform, "graceful_abstention", False))

    if uses_harness_sleep_wake(recipe):
        from trl import GRPOConfig

        raw_grpo = {
            **common,
            "max_completion_length": settings.max_length,
            **_vllm_arguments(recipe, model=model),
        }
        valid_grpo = {f.name for f in dataclasses.fields(GRPOConfig)}
        filtered_grpo = {k: v for k, v in raw_grpo.items() if k in valid_grpo}
        if (
            "generation_batch_size" not in filtered_grpo
            and "steps_per_generation" not in filtered_grpo
        ):
            per_dev = max(1, int(filtered_grpo.get("per_device_train_batch_size") or 1))
            gas = max(1, int(filtered_grpo.get("gradient_accumulation_steps") or 1))
            if (per_dev * gas) % num_generations != 0:
                filtered_grpo["generation_batch_size"] = math.lcm(per_dev, num_generations)
        grpo_cfg = GRPOConfig(**filtered_grpo)
        init_rank = 0
        if init_adapter_path is not None and (init_adapter_path / "adapter_config.json").is_file():
            try:
                cfg_doc = json.loads(
                    (init_adapter_path / "adapter_config.json").read_text(encoding="utf-8")
                )
                if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("r"), int):
                    init_rank = int(cfg_doc["r"])
            except (OSError, ValueError):
                init_rank = 0
        max_lora_rank = max(
            32,
            init_rank,
            int(getattr(recipe.lora, "r", 16) or 16) if recipe.lora is not None else 32,
        )
        trainer = SingleGpuHarnessGRPOTrainer(
            model=model,
            args=grpo_cfg,
            processing_class=tokenizer,
            bridge=bridge,
            task_dirs=task_dirs,
            targets=targets,
            base_model_name=str(recipe.model),
            vllm_base_url=vllm_url,
            vllm_lora_name=opts["vllm_lora_name"],
            sleep_level=opts["vllm_sleep_level"],
            num_generations=num_generations,
            beta=float(settings.beta or 0.0),
            token_weight_mode=opts["token_weight_mode"],
            efficiency_shaper=shaper,
            family_tool_budgets=opts["family_tool_budgets"],
            guard_enabled=opts["guard"],
            guard_plugins=opts["guard_plugins"],
            health_monitor=health_monitor,
            harness_patch_dir=opts["harness_patch_dir"],
            init_adapter_path=init_adapter_path,
            peft_config=peft_config,
            max_model_len=int(
                recipe.trainer_args.get("vllm_max_model_length") or settings.max_length or 16384
            ),
            max_lora_rank=max_lora_rank,
            gpu_memory_utilization=float(
                recipe.trainer_args.get("vllm_gpu_memory_utilization") or 0.85
            ),
            graceful_abstention=graceful_abstention,
        )
        trainer.actuator_graceful_abstention = graceful_abstention
        return trainer

    from datasets import Dataset

    try:
        from trl.trainer import async_grpo_trainer as _trl_async_mod
        from trl.trainer.async_grpo_config import AsyncGRPOConfig
    except ImportError:
        from trl.experimental.async_grpo import AsyncGRPOConfig
        from trl.experimental.async_grpo import async_grpo_trainer as _trl_async_mod

    has_tree_attention = hasattr(_trl_async_mod, "TREE_ATTENTION")

    source, revision = hub_source(recipe.model)
    model_init_kwargs = dict(recipe.model_args or {})
    if model_init_kwargs.get("dtype") is None:
        model_init_kwargs.pop("dtype", None)
    if revision is not None:
        model_init_kwargs.setdefault("revision", revision)
    if (
        not has_tree_attention
        and "attn_implementation" not in model_init_kwargs
        and settings.engine == "actuator"
    ):
        from actuator.adapters.trl.fastpath import attention_implementation

        fast_attn = attention_implementation(recipe)
        if fast_attn is not None:
            model_init_kwargs["attn_implementation"] = fast_attn
    if isinstance(model, str):
        model_ref = model
    elif model is not None:
        model_ref = str(getattr(getattr(model, "config", None), "_name_or_path", None) or source)
    else:
        model_ref = source

    agent_timeout_sec = float(opts["agent_timeout_sec"])
    heartbeat_stale_after_s = max(
        300.0,
        agent_timeout_sec * math.ceil(num_generations / max(1, concurrency)) + 120.0,
    )
    raw_async = {
        **common,
        "output_dir": output_dir,
        "max_completion_length": settings.max_length,
        "num_generations": num_generations,
        "vllm_server_base_url": vllm_url or "http://127.0.0.1:8000",
        "model_init_kwargs": model_init_kwargs or None,
        "heartbeat_stale_after_s": heartbeat_stale_after_s,
        "rollout_worker_timeout": heartbeat_stale_after_s,
        "score_centering": False,
    }
    raw_async["dtype"] = _resolve_async_grpo_dtype(recipe, common)
    valid_async = {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
    async_cfg = AsyncGRPOConfig(**{k: v for k, v in raw_async.items() if k in valid_async})

    if dataset is None or len(dataset) == 0:
        dataset = Dataset.from_list(
            [{"prompt": [{"role": "user", "content": p.name}], "task_dir": str(p)} for p in task_dirs]
        )

    worker = HarborOpenEnvRolloutWorker(
        bridge=bridge,
        task_dirs=task_dirs,
        targets=targets,
        llm_url=async_cfg.vllm_server_base_url,
        base_model_name=str(recipe.model),
        num_generations=num_generations,
        seed=int(recipe.run.seed),
        vllm_lora_name=opts["vllm_lora_name"],
        token_weight_mode=opts["token_weight_mode"],
        efficiency_shaper=shaper,
        family_tool_budgets=opts["family_tool_budgets"],
        guard_enabled=opts["guard"],
        guard_plugins=opts["guard_plugins"],
        health_monitor=health_monitor,
        harness_patch_dir=opts["harness_patch_dir"],
        max_concurrent_containers=concurrency,
        queue_maxsize=int(getattr(async_cfg, "queue_maxsize", 64)),
        fork_threshold_tokens=int(getattr(async_cfg, "fork_threshold_tokens", 8)),
        graceful_abstention=graceful_abstention,
    )
    trainer = build_harness_async_grpo_trainer(
        model=model_ref,
        args=async_cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        rollout_worker=worker,
        vllm_lora_name=opts["vllm_lora_name"],
        health_monitor=health_monitor,
        init_adapter_path=init_adapter_path,
    )
    trainer.add_callback(HarnessHealthCallback(health_monitor, rollout_worker=worker))
    trainer.guard_proxy_stats = worker.guard_stats
    trainer.actuator_graceful_abstention = graceful_abstention
    return trainer


def _needs_preserve_kl_reference(recipe: ApplianceRecipe) -> bool:
    """Whether ``control.preserve`` or ``control.adaptive_kl`` requires a KL reference policy."""
    ctrl = recipe.control_config()
    if not ctrl.enabled:
        return False
    if ctrl.adaptive_kl is not None:
        return True
    return ctrl.preserve is not None and float(ctrl.preserve.kl_coef or 0.0) > 0.0


def _prepare_self_distill_init_adapter(
    recipe: ApplianceRecipe,
    common: dict[str, Any],
) -> tuple[ApplianceRecipe, dict[str, Any], str, str]:
    """Resolve ``teacher_model_kind`` semantics for SDFT/SDPO when ``init_adapter_path`` is set.

    Returns ``(effective_recipe, effective_common, declared_teacher_kind, reference_mode)``.
    - ``"ema"`` (default): TRL initializes the EMA teacher adapter from the loaded ``init_adapter_path``
      weights and tracks an exponential moving average of the student.
    - ``"init_adapter"``: maps to TRL ``teacher_model_kind="ema"`` with ``teacher_update_rate=0.0``
      so the teacher remains strictly frozen at the Stage-1 ``init_adapter_path`` weights.
    - ``"base"``: TRL disables the adapter to score with raw base weights (explicitly logged).
    - ``"live"``: live student policy acts as its own teacher.
    """
    declared = getattr(recipe.transform, "teacher_model_kind", None) or "ema"
    if declared == "init_adapter":
        explicit_rate = recipe.trainer_args.get("teacher_update_rate")
        if explicit_rate is not None and float(explicit_rate) != 0.0:
            raise ActuatorRefusal(
                "transform.teacher_model_kind: 'init_adapter' freezes the Stage-1 adapter as "
                f"teacher (teacher_update_rate=0.0) and conflicts with trainer_args.teacher_update_rate={explicit_rate}.",
                code="compat_conflict",
            )
        new_transform = recipe.transform.model_copy(update={"teacher_model_kind": "ema"})
        eff_recipe = recipe.model_copy(update={"transform": new_transform})
        eff_common = {**common, "teacher_update_rate": 0.0}
        return eff_recipe, eff_common, declared, "frozen_init_adapter_ema"
    if declared == "ema":
        return recipe, common, declared, "ema_initialized_from_init_adapter"
    if declared == "base":
        logger.info(
            "init_adapter_path active on %s with teacher_model_kind='base': teacher will score "
            "with raw adapter-disabled base weights (use teacher_model_kind='init_adapter' to "
            "anchor to the frozen Stage-1 adapter or 'ema' for an EMA starting from it).",
            recipe.transform.kind,
        )
        return recipe, common, declared, "raw_base_via_disable_adapter"
    return recipe, common, declared, "live_student"


def _seed_init_adapter_ema_teacher(trainer: Any, recipe: ApplianceRecipe) -> Any | None:
    """Register a callback AFTER TRL's ``PEFTAdapterEMACallback`` that seeds both
    ``shadow_weights`` and the ``"teacher"`` adapter from the loaded Stage-1 student adapter.

    TRL 1.19's ``PEFTAdapterEMACallback._initialize_teacher_adapter`` zero-initializes the
    ``"teacher"`` adapter and ``shadow_weights`` in ``on_train_begin``. Without seeding from the
    loaded student adapter, ``teacher_model_kind='init_adapter'`` (``teacher_update_rate=0.0``)
    would score against raw base weights and ``teacher_model_kind='ema'`` would start at zero
    rather than the Stage-1 adapter.
    """
    from actuator.adapters.trl.self_distill import EMA_FILE, _find_peft_ema_callback

    callbacks = getattr(getattr(trainer, "callback_handler", None), "callbacks", None) or ()
    ema = _find_peft_ema_callback(callbacks)
    if ema is None:
        return None

    base_cls: type = object
    if "transformers" in sys.modules:
        try:
            from transformers import TrainerCallback

            base_cls = TrainerCallback
        except (ImportError, ValueError):
            base_cls = object

    resume_path = recipe.trainer_settings.resume_from_checkpoint

    class _SeedInitAdapterTeacherCallback(base_cls):  # type: ignore[misc,valid-type]
        """Copies the loaded Stage-1 student adapter weights into TRL's EMA teacher on train begin."""

        def __init__(self, ema_cb: Any, resume: str | None) -> None:
            self.ema = ema_cb
            self.resume = resume
            self.seeded = False

        def _unwrap(self) -> Any:
            model = self.ema.model
            acc = getattr(self.ema, "accelerator", None)
            return model if acc is None else acc.unwrap_model(model)

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            # Do not overwrite an EMA teacher already restored from a resumed checkpoint.
            if self.resume is not None and (Path(self.resume) / EMA_FILE).is_file():
                return
            if not getattr(self.ema, "_initialized", False) and callable(
                getattr(self.ema, "_initialize_teacher_adapter", None)
            ):
                self.ema._initialize_teacher_adapter()

            from peft import get_peft_model_state_dict, set_peft_model_state_dict

            model = self._unwrap()
            student_adapter = getattr(model, "active_adapter", None) or "default"
            teacher_adapter = getattr(self.ema, "teacher_adapter_name", "teacher")
            if callable(getattr(self.ema, "_get_student_state_dict", None)):
                student_state = self.ema._get_student_state_dict()
            else:
                student_state = get_peft_model_state_dict(model, adapter_name=student_adapter)

            shadow = getattr(self.ema, "shadow_weights", None)
            if shadow is None:
                self.ema.shadow_weights = {
                    k: (v.detach().clone() if hasattr(v, "detach") else v)
                    for k, v in student_state.items()
                }
            else:
                for key, val in student_state.items():
                    if key in shadow and hasattr(shadow[key], "copy_"):
                        src = val.detach() if hasattr(val, "detach") else val
                        if hasattr(src, "to") and hasattr(shadow[key], "device"):
                            src = src.to(device=shadow[key].device, dtype=shadow[key].dtype)
                        shadow[key].copy_(src)
                    else:
                        shadow[key] = val.detach().clone() if hasattr(val, "detach") else val

            model.set_adapter(teacher_adapter)
            try:
                set_peft_model_state_dict(
                    model, self.ema.shadow_weights, adapter_name=teacher_adapter
                )
            finally:
                model.set_adapter(student_adapter)
            if hasattr(model, "named_parameters"):
                _freeze_named_adapter_parameters(model, teacher_adapter)
            self.seeded = True

    cb = _SeedInitAdapterTeacherCallback(ema, resume_path)
    trainer.add_callback(cb)
    return cb


def _extract_row_field_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list) and val and isinstance(val[-1], Mapping):
        for msg in reversed(val):
            if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                return str(msg.get("content", ""))
        return str(val[-1].get("content", ""))
    if isinstance(val, Mapping) and "content" in val:
        return str(val.get("content", ""))
    return str(val or "")


def _replace_completion_text(val: Any, new_text: str) -> Any:
    """Return ``val`` with its completion text replaced by ``new_text``, preserving chat-message structure."""
    if isinstance(val, str):
        return new_text
    if isinstance(val, list):
        copied = [dict(m) if isinstance(m, Mapping) else m for m in val]
        for msg in reversed(copied):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                msg["content"] = new_text
                return copied
        if copied and isinstance(copied[-1], dict):
            copied[-1]["content"] = new_text
            return copied
        return [{"role": "assistant", "content": new_text}]
    if isinstance(val, Mapping) and "content" in val:
        copied_m = dict(val)
        copied_m["content"] = new_text
        return copied_m
    return new_text


def _format_mined_field(val: Any, *, as_chat: bool, role: str) -> Any:
    """Format a mined prompt/completion to match the dataset's string-vs-chat Arrow schema."""
    if as_chat:
        if isinstance(val, list) and all(isinstance(m, Mapping) for m in val):
            return [dict(m) for m in val]
        return [{"role": role, "content": _extract_row_field_text(val)}]
    return _extract_row_field_text(val)


def _rebuild_dataset_like(original: Any, rows: list[dict[str, Any]]) -> Any:
    if hasattr(original, "column_names"):
        from datasets import Dataset

        return Dataset.from_list(rows)
    return rows


def apply_antidoom_to_dataset(
    recipe: ApplianceRecipe,
    dataset: Any,
) -> tuple[Any, dict[str, Any] | None]:
    """Apply opt-in Antidoom / FTPO doom-loop filtering or preference-pair augmentation.

    - For paired preference kinds (``dpo``, ``simpo``, ``orpo``, paired ``kto``): runs
      :func:`actuator.adapters.trl.antidoom.build_antidoom_pairs` and
      :func:`actuator.adapters.trl.antidoom.detect_doom_loop` to mine clean-vs-looping pairs
      and sanitize looping ``chosen`` completions in both string-form and chat-form schemas.
    - For unpaired ``kto`` rows (``{prompt, completion, label}``): sanitizes/filters looping
      desirable completions and emits mined pairs as valid ``(label=True, label=False)`` rows
      matching the input dataset's string-vs-chat schema.
    - For ``sft`` (including lowered ``trace_sft``): runs :func:`detect_doom_loop` to filter
      doom-looping completions out of the training set (refusing if every row loops).
    """
    if not getattr(recipe.transform, "antidoom_enabled", False) or dataset is None:
        return dataset, None

    from actuator.adapters.trl.antidoom import build_antidoom_pairs, detect_doom_loop

    kind = recipe.transform.kind
    rows = [dict(r) for r in dataset]
    rows_before = len(rows)

    if kind in ("dpo", "simpo", "orpo", "kto"):
        is_unpaired_kto = bool(rows) and (
            any("completion" in r and "label" in r for r in rows)
            and not any("chosen" in r and "rejected" in r for r in rows)
        )
        if is_unpaired_kto:
            prompt_is_chat = any(isinstance(r.get("prompt"), list) for r in rows)
            completion_is_chat = any(isinstance(r.get("completion"), list) for r in rows)
            traj_views: list[dict[str, Any]] = []
            loops_detected = 0
            out_rows: list[dict[str, Any]] = []
            seen_kto: set[tuple[str, str, bool]] = set()

            for row in rows:
                prompt = row.get("prompt", "")
                comp_raw = row.get("completion")
                label = bool(row.get("label"))
                row_copy = dict(row)
                keep_row = True

                if comp_raw is not None:
                    comp_text = _extract_row_field_text(comp_raw)
                    det = detect_doom_loop(comp_text)
                    if det.detected:
                        loops_detected += 1
                        if label:
                            # Mine anti-loop pairs ONLY from desirable (label=True) completions so
                            # an undesirable (label=False) answer prefix is never promoted to label=True.
                            traj_views.append({"prompt": prompt, "completion": comp_text})
                            clean_prefix = (
                                comp_text[: det.onset_char_index].rstrip()
                                if det.onset_char_index is not None
                                else ""
                            )
                            if clean_prefix:
                                row_copy["completion"] = _replace_completion_text(
                                    comp_raw, clean_prefix
                                )
                            else:
                                keep_row = False
                    elif label:
                        traj_views.append({"prompt": prompt, "completion": comp_text})

                if keep_row:
                    out_rows.append(row_copy)
                    seen_kto.add(
                        (
                            repr(row_copy.get("prompt")),
                            repr(row_copy.get("completion")),
                            bool(row_copy.get("label")),
                        )
                    )

            mined_pairs = build_antidoom_pairs(traj_views) if traj_views else []
            pairs_added = 0
            for pair in mined_pairs:
                if not str(pair.chosen or "").strip():
                    continue
                mined_prompt = _format_mined_field(
                    pair.prompt, as_chat=prompt_is_chat, role="user"
                )
                mined_chosen = _format_mined_field(
                    pair.chosen, as_chat=completion_is_chat, role="assistant"
                )
                mined_rejected = _format_mined_field(
                    pair.rejected, as_chat=completion_is_chat, role="assistant"
                )
                added_any = False
                for comp_val, lbl_val in ((mined_chosen, True), (mined_rejected, False)):
                    kto_key = (repr(mined_prompt), repr(comp_val), lbl_val)
                    if kto_key in seen_kto:
                        continue
                    seen_kto.add(kto_key)
                    out_rows.append(
                        {
                            "prompt": mined_prompt,
                            "completion": comp_val,
                            "label": lbl_val,
                        }
                    )
                    added_any = True
                if added_any:
                    pairs_added += 1

            if rows_before > 0 and not out_rows:
                raise ActuatorRefusal(
                    "transform.antidoom_enabled=True filtered every KTO training row as a doom loop; "
                    "provide clean non-looping training examples.",
                    code="refused",
                    facts={"rows_before": rows_before, "loops_detected": loops_detected},
                )

            meta = {
                "enabled": True,
                "kind": kind,
                "schema": "unpaired_kto",
                "rows_before": rows_before,
                "rows_after": len(out_rows),
                "loops_detected": loops_detected,
                "pairs_mined": len(mined_pairs),
                "pairs_added": pairs_added,
            }
            return _rebuild_dataset_like(dataset, out_rows), meta

        prompt_is_chat = any(isinstance(r.get("prompt"), list) for r in rows)
        completion_is_chat = any(
            isinstance(r.get("chosen"), list) or isinstance(r.get("rejected"), list) for r in rows
        )
        traj_views = []
        loops_detected = 0
        out_rows = []
        seen_pairs: set[tuple[str, str, str]] = set()

        for row in rows:
            prompt = row.get("prompt", "")
            chosen_raw = row.get("chosen")
            rejected_raw = row.get("rejected")
            row_copy = dict(row)

            if chosen_raw is not None:
                chosen_text = _extract_row_field_text(chosen_raw)
                det_c = detect_doom_loop(chosen_text)
                if det_c.detected and det_c.onset_char_index is not None:
                    loops_detected += 1
                    traj_views.append({"prompt": prompt, "completion": chosen_text})
                    clean_prefix = chosen_text[: det_c.onset_char_index].rstrip()
                    if clean_prefix:
                        row_copy["chosen"] = _replace_completion_text(chosen_raw, clean_prefix)

            if rejected_raw is not None:
                rej_text = _extract_row_field_text(rejected_raw)
                det_r = detect_doom_loop(rej_text)
                if det_r.detected:
                    loops_detected += 1
                    traj_views.append(
                        {
                            "prompt": prompt,
                            "completion": rej_text,
                            "chosen": _extract_row_field_text(row_copy.get("chosen"))
                            if row_copy.get("chosen") is not None
                            else None,
                        }
                    )

            for key in ("completion", "response", "text", "output"):
                if key in row and row[key] is not None:
                    txt = _extract_row_field_text(row[key])
                    det_k = detect_doom_loop(txt)
                    if det_k.detected:
                        loops_detected += 1
                    traj_views.append(
                        {
                            "prompt": prompt,
                            "completion": txt,
                            "chosen": _extract_row_field_text(row_copy.get("chosen"))
                            if row_copy.get("chosen") is not None
                            else None,
                        }
                    )
                    break

            out_rows.append(row_copy)
            seen_pairs.add(
                (
                    repr(prompt),
                    repr(row_copy.get("chosen")),
                    repr(row_copy.get("rejected")),
                )
            )

        mined_pairs = build_antidoom_pairs(traj_views) if traj_views else []
        pairs_added = 0
        for pair in mined_pairs:
            mined_prompt = _format_mined_field(
                pair.prompt, as_chat=prompt_is_chat, role="user"
            )
            mined_chosen = _format_mined_field(
                pair.chosen, as_chat=completion_is_chat, role="assistant"
            )
            mined_rejected = _format_mined_field(
                pair.rejected, as_chat=completion_is_chat, role="assistant"
            )
            key_t = (repr(mined_prompt), repr(mined_chosen), repr(mined_rejected))
            if key_t in seen_pairs:
                continue
            seen_pairs.add(key_t)
            out_rows.append(
                {
                    "prompt": mined_prompt,
                    "chosen": mined_chosen,
                    "rejected": mined_rejected,
                }
            )
            pairs_added += 1

        meta = {
            "enabled": True,
            "kind": kind,
            "schema": "paired",
            "rows_before": rows_before,
            "rows_after": len(out_rows),
            "loops_detected": loops_detected,
            "pairs_mined": len(mined_pairs),
            "pairs_added": pairs_added,
        }
        return _rebuild_dataset_like(dataset, out_rows), meta

    if kind == "sft":
        kept_rows: list[dict[str, Any]] = []
        loops_filtered = 0
        for row in rows:
            text = _extract_sft_row_text(row)
            det = detect_doom_loop(text)
            if det.detected:
                loops_filtered += 1
                continue
            kept_rows.append(row)
        if rows_before > 0 and not kept_rows:
            raise ActuatorRefusal(
                "transform.antidoom_enabled=True filtered every SFT training row as a doom loop; "
                "provide clean non-looping training examples.",
                code="refused",
                facts={"rows_before": rows_before, "loops_filtered": loops_filtered},
            )
        meta = {
            "enabled": True,
            "kind": kind,
            "rows_before": rows_before,
            "rows_after": len(kept_rows),
            "loops_filtered": loops_filtered,
        }
        return _rebuild_dataset_like(dataset, kept_rows), meta

    raise ActuatorRefusal(
        f"transform.antidoom_enabled=True is not supported on transform.kind: {kind!r}.",
        code="refused",
        facts={"kind": kind},
    )


def apply_boost_weighting_to_dataset(
    recipe: ApplianceRecipe,
    dataset: Any,
    *,
    eval_dataset: Any = None,
    skip_if_weighted: bool = False,
) -> tuple[Any, dict[str, Any] | None]:
    """Apply opt-in BOOST validation-guided weighting via ``fit_boost_weights`` + ``apply_boost_weights``.

    Refuses cleanly via :class:`ActuatorRefusal` if no validation rows are available.
    """
    if not getattr(recipe.transform, "boost_weighting_enabled", False):
        return dataset, None
    if dataset is None or len(dataset) == 0:
        raise ActuatorRefusal(
            "transform.boost_weighting_enabled=True requires a non-empty training dataset.",
            code="refused",
        )

    train_rows = [dict(r) for r in dataset]
    if skip_if_weighted and all("sample_weight" in r for r in train_rows):
        return dataset, {"enabled": True, "already_weighted": True, "num_synthetic": len(train_rows)}

    val_rows: list[dict[str, Any]] = []
    if eval_dataset is not None:
        val_rows = [dict(r) for r in eval_dataset]
    elif recipe.transform.dataset:
        from actuator.data.rows import split_parts

        parts = split_parts(recipe.transform.dataset)
        dev_path = parts.get("dev") if parts else None
        if dev_path is not None and Path(dev_path).is_file():
            from actuator.data.jsonl import iter_jsonl_lines

            for line in iter_jsonl_lines(Path(dev_path).read_text(encoding="utf-8")):
                parsed = json.loads(line.strip())
                if isinstance(parsed, Mapping):
                    val_rows.append(dict(parsed))

    if not val_rows:
        raise ActuatorRefusal(
            "transform.boost_weighting_enabled=True requires validation rows "
            "(eval_dataset or a dev split beside transform.dataset); refusing to run "
            "BOOST weighting without validation alignment targets.",
            code="refused",
            facts={"dataset": recipe.transform.dataset},
        )

    from actuator.data.boost_weighting import (
        fit_boost_weights,
        resample_boost_weighted_rows,
    )

    boost_res = fit_boost_weights(train_rows, val_rows)
    resampled_rows, resample_stats = resample_boost_weighted_rows(
        train_rows,
        boost_res.weights,
        seed=int(recipe.run.seed),
    )
    meta = {**boost_res.to_dict(), **resample_stats}
    return _rebuild_dataset_like(dataset, resampled_rows), meta


def apply_graceful_abstention_to_rewards(
    recipe: ApplianceRecipe,
    funcs: Sequence[Any],
) -> list[Any]:
    """Wrap GRPO reward callables in :class:`GracefulRewardWrapper` when ``graceful_abstention=True``."""
    if not getattr(recipe.transform, "graceful_abstention", False):
        return list(funcs)
    if recipe.transform.kind != "grpo":
        raise ActuatorRefusal(
            f"transform.graceful_abstention applies only to grpo, not {recipe.transform.kind!r}.",
            code="refused",
        )

    from actuator.probes.abstention import GracefulRewardWrapper

    raw_num_gen = (recipe.trainer_args or {}).get("num_generations")
    group_size = int(raw_num_gen) if isinstance(raw_num_gen, int) and raw_num_gen > 0 else None
    wrapped: list[Any] = []
    for fn in funcs:
        if isinstance(fn, GracefulRewardWrapper):
            wrapped.append(fn)
        else:
            wrapped.append(GracefulRewardWrapper(fn, group_size=group_size))
    return wrapped


def build_method_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    eval_dataset: Any = None,
    images: bool = False,
) -> Any:
    """TRL's trainer for ``transform.kind`` in ``kto | orpo | simpo | grpo | reward | self_distill |
    sdpo | mopd`` and for ``distill`` with ``training.distill_on_policy``.
    ``trainer_args`` reach each config through
    :func:`actuator.adapters.trl.appliance.trainer_arguments`. ``eval_dataset``: the
    development rows ``training.select_best`` scores each epoch (``appliance.dev_dataset_for``),
    else ``None``, passed to every trainer as ``_sft`` and ``_dpo`` pass theirs; on GRPO they
    are scored by the run's reward (:func:`best_metric`).

    When ``images`` is true (or image columns / an ``AutoProcessor`` are detected), ``tokenizer``
    is preserved intact as ``processing_class`` for TRL's VLM ``KTOTrainer`` and ``GRPOTrainer``.
    """
    from actuator.adapters.trl.appliance import (
        _classes,
        _normalize_vlm_image_columns,
        has_image_columns,
        trainer_arguments,
    )

    settings = recipe.trainer_settings
    common = {
        **trainer_arguments(recipe, output_dir, budget),
        **({"beta": settings.beta} if settings.beta is not None else {}),
    }
    kind = recipe.transform.kind
    has_init_adapter = getattr(recipe.transform, "init_adapter_path", None) is not None
    is_harness_grpo = False
    if kind == "grpo":
        from actuator.adapters.trl.environments import trains_on_harness

        is_harness_grpo = trains_on_harness(recipe)
    peft_config = (
        None
        if (has_init_adapter and not is_harness_grpo)
        else peft_config_for(recipe, model)
    )
    is_vlm = bool(images or has_image_columns(dataset) or hasattr(tokenizer, "image_processor"))
    antidoom_meta: dict[str, Any] | None = None
    boost_meta: dict[str, Any] | None = None
    if dataset is not None and kind in ("kto", "orpo", "simpo"):
        dataset, antidoom_meta = apply_antidoom_to_dataset(recipe, dataset)
    if dataset is not None and kind != "grpo":
        dataset, boost_meta = apply_boost_weighting_to_dataset(
            recipe, dataset, eval_dataset=eval_dataset, skip_if_weighted=True
        )
    if kind == "kto":
        from trl import KTOConfig, KTOTrainer

        from actuator.adapters.loading import loaders

        if is_vlm:
            dataset = _normalize_vlm_image_columns(dataset, kind="kto")
            if eval_dataset is not None:
                eval_dataset = _normalize_vlm_image_columns(eval_dataset, kind="kto")
        if {"chosen", "rejected"} <= set(dataset.column_names):
            from trl.data_utils import unpair_preference_dataset

            # TRL's unpairing emits each batch as all its chosen rows, then all its
            # rejected ones, and the kto loss reads in order: shuffled, a batch mixes the
            # two labels. Unpaired here, TRL skips its own pass.
            dataset = unpair_preference_dataset(dataset).shuffle(seed=recipe.run.seed)
        reference = None
        kto_common = dict(common)
        init_meta: dict[str, Any] | None = None
        if has_init_adapter:
            # TRL 1.19's KTOTrainer rejects a PeftModel ref_model; when ref_model=None and model
            # is already a PeftModel, TRL automatically adds a frozen "ref" copy of "default".
            model, init_meta = load_init_adapter(
                model,
                recipe,
                tokenizer=tokenizer,
                attach_reference=False,
            )
            init_meta["reference_mode"] = "trl_auto_ref_adapter"
        elif recipe.lora is None:
            # Full fine-tuning only: under fresh LoRA TRL references the adapter-disabled policy.
            from actuator.adapters.trl.appliance import (
                _dequantized,
                _model_options,
                template_source,
            )

            source, revision = hub_source(recipe.model)
            ref_loader = _classes(recipe, images=True)[0] if is_vlm else loaders("kto", None)[0]
            reference = ref_loader.from_pretrained(
                source, revision=revision, **_model_options(recipe), **_dequantized(recipe)
            )
            template = template_source(recipe)
            if template is not None:  # the policy's vocabulary, which the clone resized
                from trl import clone_chat_template

                reference, _, _ = clone_chat_template(reference, tokenizer, template)
        trainer = KTOTrainer(
            model=model,
            ref_model=reference,
            args=KTOConfig(max_length=settings.max_length, **kto_common),
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        if init_meta is not None:
            peft_cfgs = getattr(trainer.model, "peft_config", None)
            if isinstance(peft_cfgs, Mapping) and "ref" in peft_cfgs:
                _freeze_named_adapter_parameters(trainer.model, "ref")
                init_meta["reference_adapter_attached"] = True
                init_meta["ref_adapter_name"] = "ref"
            trainer.actuator_init_adapter = init_meta
        if antidoom_meta is not None:
            trainer.actuator_antidoom = antidoom_meta
        if boost_meta is not None:
            trainer.actuator_boost = boost_meta
        return trainer
    if kind == "orpo":
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer

        init_meta = None
        preserve_ref = has_init_adapter and _needs_preserve_kl_reference(recipe)
        if has_init_adapter:
            model, init_meta = load_init_adapter(
                model,
                recipe,
                tokenizer=tokenizer,
                attach_reference=preserve_ref,
                ref_adapter_name="reference",
            )
        config = ORPOConfig(max_length=settings.max_length, **common)
        # TRL 1.14.2's own length when none is set (orpo_trainer.py:297-304).
        limit = 512 if config.max_length is None else config.max_length
        pairs = len(dataset)
        # Pinned-version stand-in for TRL #6588 and #7913: remove when the pin carries both.
        dataset, shortened, dropped = pairs_within(
            dataset, tokenizer, limit, config.dataset_num_proc
        )
        if eval_dataset is not None:
            eval_dataset = pairs_within(eval_dataset, tokenizer, limit, config.dataset_num_proc)[0]
        from actuator.recipes.optimizers import is_actgra_optimizer

        orpo_cls: type = ORPOTrainer
        actgra_cfg = None
        orpo_extra: dict[str, Any] = {}
        if is_actgra_optimizer(settings.optim):
            from actuator.adapters.trl.appliance import _actgra_config_for
            from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

            orpo_cls = make_actgra_trainer_class(orpo_cls)
            actgra_cfg = _actgra_config_for(recipe)
            orpo_extra["actgra_config"] = actgra_cfg
        trainer = orpo_cls(
            model=model,
            args=config,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
            **orpo_extra,
        )
        if actgra_cfg is not None:
            trainer._actuator_actgra_config = actgra_cfg
            trainer.actuator_custom_optim = "actgra"
        if init_meta is not None:
            if preserve_ref and getattr(trainer, "ref_model", None) is None:
                trainer.ref_model = InitAdapterRefModelProxy(
                    trainer.model, ref_adapter_name="reference", active_adapter_name="default"
                )
                init_meta["reference_mode"] = "preserve_kl_proxy_ref_adapter"
            else:
                init_meta["reference_mode"] = "reference_free"
            trainer.actuator_init_adapter = init_meta
        trainer.actuator_pairs = {"pairs_shortened": shortened, "pairs_dropped": dropped}
        if antidoom_meta is not None:
            trainer.actuator_antidoom = antidoom_meta
        if boost_meta is not None:
            trainer.actuator_boost = boost_meta
        if (shortened or dropped) and trainer.accelerator.is_main_process:
            print(
                f"ORPO trains on pairs that fit training.max_length ({limit} tokens): {shortened} "
                f"of the {pairs} pairs had an answer shortened to fit, and {dropped} were left "
                f"out because their prompt alone fills it.",
                flush=True,
            )
        return trainer
    if kind == "simpo":
        import warnings

        from actuator.recipes.schema import (
            DEFAULT_SIMPO_BETA,
            DEFAULT_SIMPO_CPO_ALPHA,
            DEFAULT_SIMPO_GAMMA,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*trl\.experimental.*")
            try:
                from trl.experimental.cpo import CPOConfig, CPOTrainer
            except ImportError:
                from trl import CPOConfig, CPOTrainer  # type: ignore[attr-defined]

        init_meta = None
        preserve_ref = has_init_adapter and _needs_preserve_kl_reference(recipe)
        if has_init_adapter:
            model, init_meta = load_init_adapter(
                model,
                recipe,
                tokenizer=tokenizer,
                attach_reference=preserve_ref,
                ref_adapter_name="reference",
            )
        simpo_args = dict(common)
        simpo_args["beta"] = (
            float(settings.beta) if settings.beta is not None else DEFAULT_SIMPO_BETA
        )
        simpo_args["loss_type"] = "simpo"
        simpo_args["simpo_gamma"] = (
            float(settings.simpo_gamma)
            if settings.simpo_gamma is not None
            else DEFAULT_SIMPO_GAMMA
        )
        simpo_args["cpo_alpha"] = (
            float(settings.cpo_alpha)
            if settings.cpo_alpha is not None
            else DEFAULT_SIMPO_CPO_ALPHA
        )
        config = CPOConfig(max_length=settings.max_length, **simpo_args)
        trainer = CPOTrainer(
            model=model,
            args=config,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        if init_meta is not None:
            if preserve_ref and getattr(trainer, "ref_model", None) is None:
                trainer.ref_model = InitAdapterRefModelProxy(
                    trainer.model, ref_adapter_name="reference", active_adapter_name="default"
                )
                init_meta["reference_mode"] = "preserve_kl_proxy_ref_adapter"
            else:
                init_meta["reference_mode"] = "reference_free"
            trainer.actuator_init_adapter = init_meta
        if antidoom_meta is not None:
            trainer.actuator_antidoom = antidoom_meta
        if boost_meta is not None:
            trainer.actuator_boost = boost_meta
        return trainer
    if kind == "grpo":
        if is_harness_grpo:
            return _build_harness_grpo_trainer(
                recipe,
                model,
                tokenizer,
                dataset,
                output_dir,
                common=common,
                peft_config=peft_config,
            )

        from trl import GRPOConfig, GRPOTrainer

        from actuator.adapters.trl.environments import (
            HarborEnvironmentAdapter,
            resolve_environment,
            train_tasks,
            trainer_kwargs,
            trains_on_builtin_env,
            trains_on_openenv,
            trains_on_tasks,
            trains_on_verifiers,
            unscored_follows_environment,
        )
        from actuator.probes.reward import reward_functions

        if is_vlm:
            dataset = _normalize_vlm_image_columns(dataset, kind="grpo")
            if eval_dataset is not None:
                eval_dataset = _normalize_vlm_image_columns(eval_dataset, kind="grpo")
        arguments = {
            **common,
            "max_completion_length": settings.max_length,
            **_vllm_arguments(recipe, model=model),
        }
        ctrl_cfg = recipe.control_config()
        if ctrl_cfg.enabled and ctrl_cfg.preserve is not None and ctrl_cfg.preserve.project_conflicts:
            raise ActuatorRefusal(
                "A-GEM gradient conflict projection (--agem / control.preserve.project_conflicts) "
                "is not supported on GRPO because TRL's GRPOTrainer computes per-token KL natively "
                "via `beta` without exposing separate logits. Remove --agem or use SFT/DPO.",
                code="compat_conflict",
            )
        effective_beta = float(recipe.effective_grpo_beta())
        arg_beta = float(arguments.get("beta") or 0.0)
        if effective_beta > 0.0 and (
            arg_beta <= 0.0 or (ctrl_cfg.enabled and ctrl_cfg.adaptive_kl is not None)
        ):
            arguments["beta"] = effective_beta
        extra = trainer_kwargs(recipe, tokenizer)
        rollout_env = None
        agent = recipe.transform.external_agent
        if agent is not None:
            # An agent program on task.md tasks: its tasks are the data, each task's check the
            # reward; the async trainer runs the episodes (environments.ExternalAgentEnvironment).
            from datasets import Dataset

            from actuator.adapters.trl.environments import ExternalAgentEnvironment

            rollout_env = ExternalAgentEnvironment(agent.tasks, agent.command, timeout=agent.timeout)
            dataset = Dataset.from_list(rollout_env.dataset_rows())
            funcs = [rollout_env.reward_func()]
        elif trains_on_tasks(recipe):
            # A container task set: one spec's dataset, environment and reward via Actuator's native
            # Harbor integration (harbor_native.py); the tasks' tests are the reward.
            spec, eval_dataset = train_tasks(recipe)
            dataset, funcs = spec.train_dataset, spec.reward_funcs
            extra["environment_factory"] = spec.environment_factory
            if settings.vllm_mode == "async":
                rollout_env = HarborEnvironmentAdapter(
                    spec, name=str(recipe.transform.environment)
                )
        elif (
            trains_on_builtin_env(recipe)
            or trains_on_verifiers(recipe)
            or trains_on_openenv(recipe)
        ):
            # Zero-config built-in RL environment (env:<name>), Prime Intellect verifiers
            # environment (vf:<name>), or OpenEnv target (openenv:...): supplies tasks,
            # multi-turn stepping, and scoring.
            rollout_env = resolve_environment(str(recipe.transform.environment))
            bind_runtime = getattr(rollout_env, "bind_runtime", None)
            if callable(bind_runtime):
                bind_runtime(
                    tokenizer=getattr(tokenizer, "tokenizer", tokenizer) if is_vlm else tokenizer,
                    disable_thinking=(settings.enable_thinking is False),
                )
            if dataset is None or len(dataset) == 0:
                env_rows = rollout_env.dataset_rows()
                raw_task_ids = getattr(recipe.transform, "task_ids", None)
                if raw_task_ids:
                    allowed_ids = {str(t).strip() for t in raw_task_ids if str(t).strip()}
                    env_rows = [
                        row for row in env_rows
                        if str(row.get("task_id") or "").strip() in allowed_ids
                    ]
                    if not env_rows:
                        raise ActuatorRefusal(
                            f"transform.task_ids matched zero tasks in {recipe.transform.environment!r}."
                        )
                dataset = _env_dataset(env_rows)
            funcs = [rollout_env.reward_func()]
            if recipe.transform.reward:
                extra_funcs, extra_weights = reward_functions(
                    str(recipe.transform.reward), dataset, training=True
                )
                # An answer the environment could not score stays unscored (environments.py).
                funcs = unscored_follows_environment(funcs[0], extra_funcs)
                if extra_weights is not None:
                    arguments["reward_weights"] = [1.0, *extra_weights]
            if settings.vllm_mode != "async":
                env_factory = rollout_env.trl_environment_factory()
                if env_factory is not None:
                    extra["environment_factory"] = env_factory
        else:
            # The group arithmetic was refused before anything was spent (group_size_problem).
            funcs, weights = reward_functions(str(recipe.transform.reward), dataset, training=True)
            if weights is not None:
                arguments["reward_weights"] = weights
        funcs, comb_weights = _apply_reward_combinator(recipe, funcs, dataset)
        funcs = apply_graceful_abstention_to_rewards(recipe, funcs)
        if getattr(recipe.transform, "boost_weighting_enabled", False):
            dataset, boost_meta = apply_boost_weighting_to_dataset(
                recipe, dataset, eval_dataset=eval_dataset, skip_if_weighted=True
            )
        if comb_weights is not None:
            arguments["reward_weights"] = comb_weights
        elif "reward_weights" in arguments and len(arguments["reward_weights"]) != len(funcs):
            if len(funcs) == 1:
                arguments.pop("reward_weights", None)
            else:
                arguments["reward_weights"] = list(arguments["reward_weights"][: len(funcs)])
        _apply_reward_normalization(recipe, arguments)
        trainer_ref: list[Any] = [None]
        if recipe.transform.teacher_model and (recipe.transform.teacher_weight or 0.0) > 0.0:
            teacher_fn = _build_grpo_teacher_guidance_reward(
                recipe,
                model,
                tokenizer,
                teacher_weight=float(recipe.transform.teacher_weight),
                trainer_ref=trainer_ref,
            )
            if "reward_weights" in arguments and arguments["reward_weights"] is not None:
                arguments["reward_weights"] = [*list(arguments["reward_weights"]), 1.0]
            funcs = [*funcs, teacher_fn]
        from actuator.adapters.trl.vllm_placement import is_colocated_vllm, is_sequential_vllm

        colocated = is_colocated_vllm(settings.use_vllm, settings.vllm_mode)
        effective_beta = float(arguments.get("beta") or settings.beta or 0.0)
        reference = recipe.lora is None and effective_beta > 0.0
        if reference:
            from actuator.adapters.trl.appliance import _model_options

            ref_opts = _model_options(recipe)
            if ref_opts:
                existing_init = arguments.get("model_init_kwargs")
                arguments["model_init_kwargs"] = {
                    **ref_opts,
                    **(dict(existing_init) if isinstance(existing_init, Mapping) else {}),
                }
        init_meta = None
        need_init_ref = has_init_adapter and (effective_beta > 0.0 or _needs_preserve_kl_reference(recipe))
        use_grpo_ref_proxy = False
        if has_init_adapter:
            model, init_meta = load_init_adapter(
                model,
                recipe,
                tokenizer=tokenizer,
                attach_reference=need_init_ref,
                ref_adapter_name="reference",
            )
            if need_init_ref:
                valid_grpo_fields = {f.name for f in dataclasses.fields(GRPOConfig)}
                if "ref_adapter_name" in valid_grpo_fields:
                    arguments["ref_adapter_name"] = "reference"
                    if "model_adapter_name" in valid_grpo_fields:
                        arguments["model_adapter_name"] = "default"
                    init_meta["reference_mode"] = "frozen_ref_adapter"
                else:
                    use_grpo_ref_proxy = True
                    init_meta["reference_mode"] = "proxy_frozen_ref_adapter"
            else:
                init_meta["reference_mode"] = "beta_zero_no_ref"
        if settings.engine != "unsloth" and (colocated or reference):
            # TRL reloads the policy by name only here; Unsloth's own vLLM loads the pinned
            # snapshot itself (unsloth.load).
            _name_by_snapshot(recipe, model)
        from actuator.adapters.trl.vllm_shared import (
            get_shared_vllm_handle,
            intercept_shared_vllm_generation,
            make_shared_vllm_trainer_cls,
        )
        from actuator.recipes.optimizers import is_actgra_optimizer
        from actuator.recipes.schema import (
            is_gguf_source,
            offload_layers_active,
            rollout_kv_cache_mode,
        )

        shared_handle = get_shared_vllm_handle(model)
        rollout_kv_mode = rollout_kv_cache_mode(settings.rollout_kv_cache)
        trainer_class = GRPOTrainer
        is_actuator_grpo = False
        if settings.vllm_mode == "async":
            # Decoupled async agentic RL orchestrator + off-policy clipped IS / IcePop / IPO trainer.
            from actuator.adapters.trl.async_grpo import AsyncAgenticGRPOTrainer as trainer_class
            from actuator.recipes.schema import _TRL_GRPO_LOSSES, ASYNC_DEFAULT_LOSS

            if rollout_env is not None:
                extra["rollout_environment"] = rollout_env
            if settings.microbatch_tokens is not None:
                extra["microbatch_tokens"] = settings.microbatch_tokens
            if settings.vllm_sync is not None:
                extra["vllm_sync"] = settings.vllm_sync
            # The loss the recipe names, else the async trainer's own (IcePop), as _vllm_arguments
            # takes a key from trainer_args or Actuator's value: TRL's GRPOConfig cannot tell a
            # loss_type left out from its default, dapo. A name the trainer does not run was
            # refused with the recipe (schema.async_loss_problem). Keep GRPOConfig on a lowercase
            # TRL loss (omitting async-only names icepop/ipo/ppo so GRPOConfig uses its default dapo)
            # so TRL's super()._compute_loss does not crash during evaluation.
            named_loss = str(arguments.pop("loss_type", ASYNC_DEFAULT_LOSS)).strip().lower()
            extra["async_loss_type"] = named_loss
            if named_loss in _TRL_GRPO_LOSSES:
                arguments["loss_type"] = named_loss
        elif is_sequential_vllm(settings.vllm_mode, use_vllm=settings.use_vllm):
            # Single-GPU stop-and-swap sequential GRPO (vllm_mode: sequential).
            from actuator.adapters.trl.sequential_grpo import (
                SequentialGRPOConfig,
                get_sequential_grpo_trainer_class,
            )
            from actuator.recipes.hardware import vram_limit_gib
            from actuator.recipes.optimizers import get_custom_optimizer
            from actuator.recipes.schema import (
                _TRL_GRPO_LOSSES,
                ASYNC_DEFAULT_LOSS,
            )

            seq_custom_opt = get_custom_optimizer(settings.optim)
            if seq_custom_opt is not None and seq_custom_opt.uses_linear_hooks:
                raise ActuatorRefusal(
                    f"training.optim: {seq_custom_opt.name} uses linear autograd hooks and cannot "
                    "combine with training.vllm_mode: sequential. Use training.vllm_mode: colocate "
                    "with training.vllm_weight_sharing: shared, or switch training.optim to "
                    "adamw_torch.",
                    code="compat_conflict",
                )
            if offload_layers_active(settings.offload_layers):
                raise ActuatorRefusal(
                    "training.vllm_mode: sequential cannot combine with training.offload_layers. "
                    "Set training.offload_layers: none or disable vLLM (training.use_vllm: false).",
                    code="compat_conflict",
                )
            if (
                extra.get("environment_factory") is not None
                or extra.get("tools") is not None
                or trains_on_tasks(recipe)
                or trains_on_openenv(recipe)
                or (recipe.transform.harness is not None and str(recipe.transform.harness).strip())
            ):
                raise ActuatorRefusal(
                    "training.vllm_mode: sequential does not support multi-turn "
                    "environment_factory, harbor:, openenv:, tool-calling, or external harness "
                    "recipes. Use training.vllm_mode: async or training.vllm_mode: colocate.",
                    code="compat_conflict",
                )
            if (
                settings.select_best
                or settings.early_stopping_patience is not None
                or arguments.get("load_best_model_at_end") is True
                or recipe.trainer_args.get("load_best_model_at_end") is True
            ):
                raise ActuatorRefusal(
                    "training.vllm_mode: sequential does not support training.select_best, "
                    "training.early_stopping_patience, or trainer_args.load_best_model_at_end. "
                    "Remove them or switch to training.vllm_mode: colocate or server.",
                    code="compat_conflict",
                )
            if (
                arguments.get("use_adaptive_entropy") is True
                or recipe.trainer_args.get("use_adaptive_entropy") is True
                or recipe.trainer_args.get("adaptive_entropy") is True
            ):
                raise ActuatorRefusal(
                    "training.vllm_mode: sequential does not support adaptive entropy "
                    "(trainer_args.use_adaptive_entropy). Use fixed trainer_args.entropy_coef "
                    "or switch to training.vllm_mode: colocate or server.",
                    code="compat_conflict",
                )
            if settings.route_flagged is not None:
                raise ActuatorRefusal(
                    "training.vllm_mode: sequential cannot combine with training.route_flagged "
                    "(GRAFT). Disable vLLM (training.use_vllm: false) to run GRAFT.",
                    code="compat_conflict",
                )

            trainer_class = get_sequential_grpo_trainer_class()
            named_loss = str(arguments.pop("loss_type", ASYNC_DEFAULT_LOSS)).strip().lower()
            if named_loss in _TRL_GRPO_LOSSES:
                arguments["loss_type"] = named_loss
            # Preserve pinned revisions cleanly: propagate snapshot resolution / offline errors
            # rather than stripping @revision and serving unpinned Hub main.
            base_snapshot = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
            _, base_revision = hub_source(recipe.model)
            seq_judge_raw = settings.sequential_judge_model
            seq_judge_resolved: str | None = None
            seq_judge_revision: str | None = None
            if seq_judge_raw:
                seq_judge_resolved = str(pinned_snapshot(seq_judge_raw, HF_WEIGHTS))
                _, seq_judge_revision = hub_source(seq_judge_raw)
            max_imp_ratio = recipe.trainer_args.get(
                "vllm_importance_sampling_clip_max",
                recipe.trainer_args.get("vllm_importance_sampling_cap", 10.0),
            )
            seq_max_comp = int(
                arguments.get("max_completion_length") or settings.max_length or 512
            )
            seq_max_prompt = int(
                recipe.trainer_args.get("max_prompt_length")
                or arguments.get("max_prompt_length")
                or 0
            )
            seq_vllm_max_len = (
                int(recipe.trainer_args["vllm_max_model_length"])
                if recipe.trainer_args.get("vllm_max_model_length") is not None
                else max(
                    2048,
                    seq_max_comp * 2 + 1024,
                    int(settings.max_length or 0),
                    seq_max_prompt + seq_max_comp,
                )
            )
            extra["sequential_config"] = SequentialGRPOConfig(
                base_model=base_snapshot,
                base_revision=base_revision,
                policy_model_id=str(recipe.model),
                stop_after_round=settings.stop_after_round,
                sequential_judge_model=seq_judge_resolved,
                sequential_judge_model_id=seq_judge_raw,
                sequential_judge_revision=seq_judge_revision,
                sequential_judge_reasoning_effort=settings.sequential_judge_reasoning_effort,
                vllm_gpu_memory_utilization=float(
                    recipe.trainer_args.get("vllm_gpu_memory_utilization", 0.85)
                ),
                vllm_max_model_len=seq_vllm_max_len,
                max_length=settings.max_length,
                cudagraph_mode="PIECEWISE",
                enforce_eager=bool(recipe.trainer_args.get("vllm_enforce_eager", False)),
                lora_r=recipe.lora.r if recipe.lora is not None else None,
                trust_remote_code=bool(recipe.model_args.get("trust_remote_code", False)),
                enable_thinking=settings.enable_thinking,
                vram_limit_gb=vram_limit_gib(settings.vram_limit_gb),
                loss_type=named_loss,
                max_importance_ratio=float(max_imp_ratio) if max_imp_ratio is not None else 10.0,
            )
            # Strip sequential-only vLLM keys that GRPOConfig rejects if passed with use_vllm=False.
            arguments.pop("vllm_mode", None)
            arguments["use_vllm"] = False
        elif (
            not settings.use_vllm
            and settings.gguf_packed is not False
            and is_gguf_source(recipe.model, recipe.gguf_file)
            and offload_layers_active(settings.offload_layers)
        ):
            # Streamed packed-GGUF GRPO (35B+ MoE on 12-24 GB GPUs): stop-and-swap via
            # SequentialGRPOTrainer + LlamaServerRolloutBackend (zero duplicate loop;
            # keeps install_packed_gguf_loss() active for GPU backward).
            from actuator.adapters.trl.sequential_grpo import (
                LlamaServerRolloutBackend,
                SequentialGRPOConfig,
                get_sequential_grpo_trainer_class,
                resolve_physical_gpu_identity,
            )
            from actuator.recipes.hardware import vram_limit_gib
            from actuator.recipes.optimizers import get_custom_optimizer
            from actuator.recipes.schema import (
                _TRL_GRPO_LOSSES,
                ASYNC_DEFAULT_LOSS,
            )

            seq_custom_opt = get_custom_optimizer(settings.optim)
            if seq_custom_opt is not None and seq_custom_opt.uses_linear_hooks:
                raise ActuatorRefusal(
                    f"training.optim: {seq_custom_opt.name} uses linear autograd hooks and cannot "
                    "combine with streamed packed-GGUF GRPO. Switch training.optim to "
                    "adamw_torch or paged_adamw_8bit.",
                    code="compat_conflict",
                )
            if rollout_kv_mode is not None:
                raise ActuatorRefusal(
                    f"training.rollout_kv_cache: {rollout_kv_mode} applies to Hugging Face "
                    "generate() rollouts and cannot combine with streamed packed-GGUF GRPO "
                    "(which uses llama-server stop-and-swap rollouts). Set "
                    "training.rollout_kv_cache: none.",
                    code="compat_conflict",
                )
            if (
                extra.get("environment_factory") is not None
                or extra.get("tools") is not None
                or trains_on_tasks(recipe)
                or trains_on_openenv(recipe)
                or (recipe.transform.harness is not None and str(recipe.transform.harness).strip())
            ):
                raise ActuatorRefusal(
                    "Streamed packed-GGUF GRPO does not support multi-turn "
                    "environment_factory, harbor:, openenv:, tool-calling, or external harness "
                    "recipes. Use resident packed-GGUF GRPO (offload_layers: none) or "
                    "training.vllm_mode: async on a 16-bit HF model.",
                    code="compat_conflict",
                )
            if (
                settings.select_best
                or settings.early_stopping_patience is not None
                or arguments.get("load_best_model_at_end") is True
                or recipe.trainer_args.get("load_best_model_at_end") is True
            ):
                raise ActuatorRefusal(
                    "Streamed packed-GGUF GRPO does not support training.select_best, "
                    "training.early_stopping_patience, or trainer_args.load_best_model_at_end.",
                    code="compat_conflict",
                )
            if (
                arguments.get("use_adaptive_entropy") is True
                or recipe.trainer_args.get("use_adaptive_entropy") is True
                or recipe.trainer_args.get("adaptive_entropy") is True
            ):
                raise ActuatorRefusal(
                    "Streamed packed-GGUF GRPO does not support adaptive entropy "
                    "(trainer_args.use_adaptive_entropy). Use fixed trainer_args.entropy_coef.",
                    code="compat_conflict",
                )
            if settings.route_flagged is not None:
                raise ActuatorRefusal(
                    "Streamed packed-GGUF GRPO cannot combine with training.route_flagged (GRAFT).",
                    code="compat_conflict",
                )

            from actuator.eval.quantized import resolve_complete_gguf_shards

            base_for_gguf = model.get_base_model() if hasattr(model, "get_base_model") else model
            gguf_manifest = getattr(base_for_gguf, "_actuator_gguf_manifest", None) or getattr(
                model, "_actuator_gguf_manifest", None
            )
            manifest_paths = (
                tuple(gguf_manifest.base_gguf_paths)
                if gguf_manifest is not None and getattr(gguf_manifest, "base_gguf_paths", None)
                else ()
            )
            base_gguf_path: Path | None = None
            if manifest_paths:
                # Preserve logical snapshot filenames (never .resolve() symlinks into hash blobs).
                base_gguf_path = Path(os.path.abspath(os.path.expanduser(str(manifest_paths[0]))))
            else:
                cand = Path(os.path.abspath(os.path.expanduser(str(recipe.model))))
                if cand.is_file() and cand.suffix.lower() == ".gguf":
                    base_gguf_path = cand
                elif cand.is_dir() and recipe.gguf_file:
                    sub = Path(os.path.abspath(str(cand / str(recipe.gguf_file))))
                    if sub.is_file():
                        base_gguf_path = sub
            if base_gguf_path is None or not base_gguf_path.is_file():
                raise ActuatorRefusal(
                    "Streamed packed-GGUF GRPO could not locate the base .gguf file "
                    "on disk for llama-server rollouts.",
                    code="incompatible_block",
                )
            verified_shards = resolve_complete_gguf_shards(
                base_gguf_path, manifest_paths=manifest_paths, check_header=True
            )
            base_gguf_path = verified_shards[0]

            trainer_class = get_sequential_grpo_trainer_class()
            named_loss = str(arguments.pop("loss_type", ASYNC_DEFAULT_LOSS)).strip().lower()
            if named_loss in _TRL_GRPO_LOSSES:
                arguments["loss_type"] = named_loss

            max_imp_ratio = recipe.trainer_args.get(
                "vllm_importance_sampling_clip_max",
                recipe.trainer_args.get("vllm_importance_sampling_cap", 10.0),
            )
            seq_max_comp = int(
                arguments.get("max_completion_length") or settings.max_length or 512
            )
            seq_max_prompt = int(
                recipe.trainer_args.get("max_prompt_length")
                or arguments.get("max_prompt_length")
                or 0
            )
            seq_ctx = max(
                2048,
                seq_max_comp * 2 + 1024,
                int(settings.max_length or 0),
                seq_max_prompt + seq_max_comp,
            )
            eff_vram_limit = vram_limit_gib(settings.vram_limit_gb)
            exec_dev = getattr(base_for_gguf, "_actuator_execution_device", None)
            logical_idx = 0
            if exec_dev is not None and ":" in str(exec_dev):
                with contextlib.suppress(ValueError):
                    logical_idx = int(str(exec_dev).split(":", 1)[1])
            phys_idx, phys_uuid = resolve_physical_gpu_identity(logical_idx)
            work_dir = Path(str(arguments.get("output_dir") or ".")) / "_sequential_work"

            extra["rollout_backend"] = LlamaServerRolloutBackend(
                base_gguf=base_gguf_path,
                tokenizer=tokenizer,
                work_dir=work_dir,
                gguf_manifest=gguf_manifest,
                gpu_index=phys_idx,
                gpu_uuid=phys_uuid,
                max_model_len=seq_ctx,
                vram_limit_gb=eff_vram_limit,
                lora_dtype="f16",
                seed=int(arguments.get("seed", recipe.run.seed) or 42),
            )
            extra["sequential_config"] = SequentialGRPOConfig(
                base_model=str(base_gguf_path),
                policy_model_id=str(recipe.model),
                stop_after_round=settings.stop_after_round,
                vllm_max_model_len=seq_ctx,
                max_length=settings.max_length,
                lora_r=recipe.lora.r if recipe.lora is not None else None,
                trust_remote_code=bool(recipe.model_args.get("trust_remote_code", False)),
                enable_thinking=settings.enable_thinking,
                vram_limit_gb=eff_vram_limit,
                loss_type=named_loss,
                max_importance_ratio=float(max_imp_ratio) if max_imp_ratio is not None else 10.0,
                rollout_backend_kind="llama_server",
            )
            arguments.pop("vllm_mode", None)
            arguments["use_vllm"] = False
        elif settings.engine == "actuator" or rollout_kv_mode is not None:
            # Single-GPU colocated / HF compressed-KV rollout fast path (async_grpo.ActuatorGRPOTrainer).
            from actuator.adapters.trl.async_grpo import ActuatorGRPOTrainer as trainer_class

            is_actuator_grpo = True
        if rollout_kv_mode is not None and is_actuator_grpo:
            extra["rollout_kv_cache"] = rollout_kv_mode
        if arguments.get("cast_lm_head_to_fp32") is True or (
            recipe.trainer_args.get("cast_lm_head_to_fp32") is True
        ):
            from actuator.recipes.schema import is_gguf_source

            has_packed_head = False
            try:
                from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head

                base_for_head = (
                    model.get_base_model() if hasattr(model, "get_base_model") else model
                )
                out_head = (
                    base_for_head.get_output_embeddings()
                    if hasattr(base_for_head, "get_output_embeddings")
                    else getattr(base_for_head, "lm_head", None)
                )
                has_packed_head = out_head is not None and is_gguf_output_head(out_head)
            except ImportError:
                has_packed_head = False
            if (
                has_packed_head
                or settings.gguf_packed is True
                or (
                    settings.gguf_packed is not False
                    and is_gguf_source(recipe.model, recipe.gguf_file)
                )
            ):
                raise ActuatorRefusal(
                    "trainer_args.cast_lm_head_to_fp32: true is incompatible with packed GGUF "
                    "output heads (TRL replaces ActuatorGGUFOutputHead.forward with dense "
                    "F.linear on packed bytes). Remove trainer_args.cast_lm_head_to_fp32 "
                    "(packed-GGUF chunked loss already computes logits and log-probs in FP32).",
                    code="compat_conflict",
                )
        try:
            grpo_args = GRPOConfig(**arguments)
            if settings.route_flagged is not None:
                from actuator.adapters.trl.async_grpo import ActuatorGRPOTrainer as trainer_class
                from actuator.adapters.trl.graft import (
                    attach_graft_branches,
                    load_graft_anchor_batches,
                    resolve_graft_checker,
                    validate_graft_runtime,
                )

                is_actuator_grpo = True
                graft_cfg = validate_graft_runtime(recipe, model=model, args=grpo_args)
                fp16_amp = bool(
                    getattr(grpo_args, "fp16", False)
                    or (getattr(recipe, "trainer_args", None) or {}).get("fp16", False)
                )
                attach_graft_branches(model, branch_width=graft_cfg.branch_width, fp16=fp16_amp)
                extra["graft_config"] = graft_cfg
                extra["graft_checker"] = resolve_graft_checker(graft_cfg.checker)
                if graft_cfg.anchor_weight > 0.0:
                    assert graft_cfg.anchor_dataset is not None
                    extra["graft_anchor_batches"] = load_graft_anchor_batches(
                        graft_cfg.anchor_dataset,
                        tokenizer,
                        batch_size=int(grpo_args.per_device_train_batch_size),
                        max_length=int(settings.max_length or 512),
                    )
            if shared_handle is not None and not is_actuator_grpo:
                trainer_class = make_shared_vllm_trainer_cls(trainer_class)
            actgra_cfg = None
            if is_actgra_optimizer(settings.optim):
                from actuator.adapters.trl.appliance import _actgra_config_for
                from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

                trainer_class = make_actgra_trainer_class(trainer_class)
                actgra_cfg = _actgra_config_for(recipe)
                extra["actgra_config"] = actgra_cfg
            with intercept_shared_vllm_generation(shared_handle):
                trainer = trainer_class(
                    model=model,
                    reward_funcs=funcs,
                    args=grpo_args,
                    train_dataset=dataset,
                    eval_dataset=eval_dataset,
                    processing_class=tokenizer,
                    peft_config=peft_config,
                    **extra,
                )
            if actgra_cfg is not None:
                trainer._actuator_actgra_config = actgra_cfg
                trainer.actuator_custom_optim = "actgra"
            if init_meta is not None:
                if use_grpo_ref_proxy and getattr(trainer, "ref_model", None) is None:
                    trainer.ref_model = InitAdapterRefModelProxy(
                        trainer.model,
                        ref_adapter_name="reference",
                        active_adapter_name="default",
                    )
                trainer.actuator_init_adapter = init_meta
        except BaseException:
            if rollout_env is not None and callable(getattr(rollout_env, "close", None)):
                try:
                    rollout_env.close()
                except Exception:  # noqa: BLE001
                    pass
            raise
        trainer_ref[0] = trainer
        if rollout_env is not None and callable(getattr(rollout_env, "close", None)):
            weakref.finalize(trainer, rollout_env.close)
        from actuator.adapters.trl.rl_stability import (
            freeze_moe_routers,
            install_fp32_router_guard,
            install_lora_merge_aware_bf16,
            is_moe_model,
        )

        if is_moe_model(trainer.model) and settings.moe_router != "train":
            frozen = freeze_moe_routers(trainer.model)
            guarded, handles = install_fp32_router_guard(trainer.model)
            trainer._actuator_moe_router_handles = handles
            if (frozen or guarded) and getattr(
                getattr(trainer, "accelerator", None), "is_main_process", True
            ):
                logger.info(
                    "MoE RL stability active: froze %d router module(s) and guarded %d router "
                    "projection(s) in FP32.",
                    len(frozen),
                    len(guarded),
                )
        if settings.lora_merge_aware == "bf16":
            ctx = install_lora_merge_aware_bf16(trainer.model)
            trainer._actuator_merge_aware_ctx = ctx
            trainer.model._actuator_merge_aware_ctx = ctx
            if getattr(getattr(trainer, "accelerator", None), "is_main_process", True):
                logger.info(
                    "Merge-aware BF16 LoRA active on %d adapted layer(s).",
                    len(ctx.wrapped_modules),
                )
        if boost_meta is not None:
            trainer.actuator_boost = boost_meta
        return trainer
    if kind == "reward":
        # TRL 1.14.2's RewardTrainer (reward_trainer.py:334-353): the Bradley-Terry loss on
        # preference pairs, the model the sequence classifier `model_class` loaded. RewardConfig
        # drops a pair longer than max_length rather than truncating it (reward_config.py:143-149).
        from trl import RewardConfig, RewardTrainer

        return RewardTrainer(
            model=model,
            args=RewardConfig(max_length=settings.max_length, **common),
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    if kind == "distill":
        from actuator.adapters.trl.distill import build_on_policy_distill_trainer

        return build_on_policy_distill_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
        )
    if kind == "self_distill":
        from actuator.adapters.trl.self_distill import build_trainer

        init_meta = None
        eff_recipe, eff_common = recipe, common
        if has_init_adapter:
            model, init_meta = load_init_adapter(
                model, recipe, tokenizer=tokenizer, attach_reference=False
            )
            eff_recipe, eff_common, declared_tmk, ref_mode = _prepare_self_distill_init_adapter(
                recipe, common
            )
            init_meta["teacher_model_kind"] = declared_tmk
            init_meta["reference_mode"] = ref_mode
        trainer = build_trainer(
            eff_recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=eff_common,
            peft_config=peft_config,
            ssd_jsd_threshold=getattr(eff_recipe.transform, "ssd_jsd_threshold", None),
        )
        if init_meta is not None:
            if init_meta.get("teacher_model_kind") in ("init_adapter", "ema"):
                _seed_init_adapter_ema_teacher(trainer, eff_recipe)
            trainer.actuator_init_adapter = init_meta
        return trainer
    if kind == "sdpo":
        from actuator.adapters.trl.distill import build_sdpo_trainer

        init_meta = None
        eff_recipe, eff_common = recipe, common
        if has_init_adapter:
            model, init_meta = load_init_adapter(
                model, recipe, tokenizer=tokenizer, attach_reference=False
            )
            eff_recipe, eff_common, declared_tmk, ref_mode = _prepare_self_distill_init_adapter(
                recipe, common
            )
            init_meta["teacher_model_kind"] = declared_tmk
            init_meta["reference_mode"] = ref_mode
        trainer = build_sdpo_trainer(
            eff_recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=eff_common,
            peft_config=peft_config,
        )
        if init_meta is not None:
            if init_meta.get("teacher_model_kind") in ("init_adapter", "ema"):
                _seed_init_adapter_ema_teacher(trainer, eff_recipe)
            trainer.actuator_init_adapter = init_meta
        return trainer
    if kind == "mopd":
        from actuator.adapters.trl.distill import build_mopd_trainer

        return build_mopd_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            common=common,
            peft_config=peft_config,
        )
    raise ActuatorDefect(f"build_method_trainer was called for transform.kind {kind!r}")


def _extract_sft_row_text(row: Mapping[str, Any]) -> str:
    """Extract the assistant completion text from an SFT dataset row for GRAFT flagging."""
    if "messages" in row and isinstance(row["messages"], list):
        for msg in reversed(row["messages"]):
            if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                return str(msg.get("content", ""))
    if "completion" in row:
        val = row["completion"]
        if isinstance(val, list) and val and isinstance(val[-1], Mapping):
            return str(val[-1].get("content", ""))
        return str(val or "")
    return str(row.get("text", ""))


def build_graft_sft_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    args: Any,
    *,
    eval_dataset: Any = None,
    anchor_dataset: Any = None,
) -> Any:
    """Build an ``SFTTrainer`` wrapped with opt-in GRAFT gradient routing and ``SplitMomentAdamW``.

    Precomputes per-row ``graft_flagged`` labels via ``resolve_graft_checker(route_flagged)``,
    preserves them 1-to-1 across collation without forwarding the flag key into ``model(**inputs)``,
    routes unflagged rows ``(1.0, 1.0)`` and flagged rows ``(0.0, (w_r + w_f) / w_f)`` with
    unscaled pre-routing second-moment conditioning in ``SplitMomentAdamW``, evaluates strictly
    under ``retain_only`` mode, and runs a retain-only anchor objective when ``graft_anchor_weight > 0``.
    """
    import torch
    from trl import SFTTrainer

    from actuator.adapters.trl.graft import (
        GRAFT_BRANCHES_FILE,
        SplitMomentAdamW,
        _slice_batch,
        attach_graft_branches,
        clip_graft_gradients,
        graft_branch_parameters,
        graft_mode,
        graft_routed_backward,
        load_graft_anchor_batches,
        load_graft_checkpoint,
        prepare_graft_anchor_batches,
        resolve_graft_checker,
        save_graft_checkpoint,
        unscale_graft_pre_grads,
        validate_graft_runtime,
    )

    graft_cfg = validate_graft_runtime(
        recipe,
        model=model,
        args=args,
        has_explicit_anchor=(anchor_dataset is not None),
    )

    anchor_batches: list[dict[str, torch.Tensor]] = []
    if float(graft_cfg.anchor_weight) > 0.0:
        anchor_bs = max(1, int(getattr(args, "per_device_train_batch_size", 1) or 1))
        anchor_max_len = int(
            getattr(args, "max_length", None) or recipe.trainer_settings.max_length or 512
        )
        if anchor_dataset is not None:
            anchor_batches = prepare_graft_anchor_batches(
                anchor_dataset,
                tokenizer,
                batch_size=anchor_bs,
                max_length=anchor_max_len,
            )
        elif graft_cfg.anchor_dataset:
            anchor_batches = load_graft_anchor_batches(
                graft_cfg.anchor_dataset,
                tokenizer,
                batch_size=anchor_bs,
                max_length=anchor_max_len,
            )
        else:
            raise ActuatorRefusal(
                "GRAFT graft_anchor_weight > 0 requires training.graft_anchor_dataset or an "
                "explicit anchor_dataset.",
                code="missing_anchor_data",
            )

    fp16_amp = bool(
        getattr(args, "fp16", False)
        or (getattr(recipe, "trainer_args", None) or {}).get("fp16", False)
    )
    attach_graft_branches(model, branch_width=graft_cfg.branch_width, fp16=fp16_amp)
    checker = resolve_graft_checker(graft_cfg.checker)

    # Evaluate checker once on dataset rows before TRL tokenization drops text/metadata columns.
    raw_rows = [dataset[i] for i in range(len(dataset))]
    completions = [_extract_sft_row_text(r) for r in raw_rows]
    prompts = [r.get("prompt") for r in raw_rows]
    col_names = dict.fromkeys(k for r in raw_rows for k in r if k != "prompt")
    columns = {k: [r.get(k) for r in raw_rows] for k in col_names}
    row_flags = [bool(f) for f in checker(completions, prompts=prompts, **columns)]
    if len(row_flags) != len(raw_rows):
        raise ActuatorRefusal(
            f"GRAFT route_flagged checker returned {len(row_flags)} flag(s) for {len(raw_rows)} SFT row(s)."
        )
    if "_graft_flagged" in dataset.column_names:
        dataset = dataset.remove_columns(["_graft_flagged"])
    dataset = dataset.add_column("_graft_flagged", row_flags)

    # Keep `_graft_flagged` through transformers DataLoader column pruning.
    args.remove_unused_columns = False

    class _GraftCollator:
        def __init__(self, base_collator: Any) -> None:
            self.base = base_collator
            self.allow_missing_flags = False

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            if not features:
                raise ActuatorRefusal("GRAFT SFT collator received an empty feature batch.")
            present = ["_graft_flagged" in f for f in features]
            if not all(present):
                if any(present) or not self.allow_missing_flags:
                    raise ActuatorRefusal(
                        "GRAFT SFT batch arrived without per-row '_graft_flagged' metadata; "
                        "refusing to default missing flags to False. Ensure packing, padding_free, "
                        "and use_liger_kernel are disabled and remove_unused_columns=False."
                    )
                return self.base(features)

            flags = [bool(f["_graft_flagged"]) for f in features]
            cleaned = [
                {k: v for k, v in f.items() if k != "_graft_flagged"} for f in features
            ]
            batch = self.base(cleaned)
            input_ids = batch.get("input_ids")
            if isinstance(input_ids, torch.Tensor) and int(input_ids.shape[0]) != len(flags):
                raise ActuatorRefusal(
                    f"GRAFT SFT batch row mismatch after collation: input_ids has "
                    f"{int(input_ids.shape[0])} row(s) but {len(flags)} '_graft_flagged' flag(s). "
                    "Packing and padding_free flattening are incompatible with GRAFT."
                )
            batch["graft_flagged"] = torch.tensor(flags, dtype=torch.bool)
            return batch

    class _GraftSFTTrainer(SFTTrainer):
        def __init__(self, *t_args: Any, **t_kwargs: Any) -> None:
            super().__init__(*t_args, **t_kwargs)
            self._graft_config = graft_cfg
            self.data_collator = _GraftCollator(self.data_collator)
            self._graft_anchor_batches = list(anchor_batches)
            self._graft_anchor_cursor = 0

        def create_optimizer(self) -> Any:
            if self.optimizer is None:
                retain_params, forget_params = graft_branch_parameters(self.model)
                self.optimizer = SplitMomentAdamW(
                    retain_params + forget_params,
                    lr=float(self.args.learning_rate),
                    betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
                    eps=float(self.args.adam_epsilon),
                    weight_decay=float(self.args.weight_decay),
                )
            return self.optimizer

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            clean_inputs = {k: v for k, v in inputs.items() if k != "graft_flagged"}
            return super().compute_loss(
                model,
                clean_inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        def _next_anchor_loss_fn(self, model: Any) -> Callable[[], torch.Tensor] | None:
            if float(self._graft_config.anchor_weight) <= 0.0:
                return None
            if not self._graft_anchor_batches:
                raise ActuatorRefusal(
                    "GRAFT graft_anchor_weight > 0 but no anchor batches are loaded.",
                    code="missing_anchor_data",
                )
            raw_batch = self._graft_anchor_batches[
                self._graft_anchor_cursor % len(self._graft_anchor_batches)
            ]
            self._graft_anchor_cursor += 1
            prepared_anchor = self._prepare_inputs(dict(raw_batch))
            return lambda: self.compute_loss(model, prepared_anchor, num_items_in_batch=None)

        def _compute_graft_masked_loss(
            self,
            model: Any,
            prepared: Mapping[str, Any],
            row_mask: torch.Tensor,
            num_items_in_batch: Any,
        ) -> torch.Tensor:
            current_gas = float(
                max(
                    1,
                    int(
                        getattr(self, "current_gradient_accumulation_steps", None)
                        or self.args.gradient_accumulation_steps
                        or 1
                    ),
                )
            )
            uses_num_items = bool(
                getattr(self, "model_accepts_loss_kwargs", False)
                and num_items_in_batch is not None
                and getattr(self, "compute_loss_func", None) is None
            )
            if bool(row_mask.all()):
                if uses_num_items:
                    return self.compute_loss(
                        model, dict(prepared), num_items_in_batch=num_items_in_batch
                    )
                return self.compute_loss(model, dict(prepared), num_items_in_batch=None) / current_gas

            batch_size = int(row_mask.numel())
            active_idx = row_mask.nonzero(as_tuple=False).squeeze(1)
            sub = _slice_batch(prepared, active_idx, batch_size)
            if uses_num_items:
                return self.compute_loss(model, sub, num_items_in_batch=num_items_in_batch)

            sub_loss = self.compute_loss(model, sub, num_items_in_batch=None)
            full_labels = prepared.get("shift_labels", prepared.get("labels"))
            sub_labels = sub.get("shift_labels", sub.get("labels"))
            if isinstance(full_labels, torch.Tensor) and isinstance(sub_labels, torch.Tensor):
                if "shift_labels" in prepared:
                    full_valid = (full_labels != -100).sum().float()
                    sub_valid = (sub_labels != -100).sum().float()
                else:
                    full_valid = (full_labels[:, 1:] != -100).sum().float()
                    sub_valid = (sub_labels[:, 1:] != -100).sum().float()
                if float(full_valid.item()) > 0.0:
                    return sub_loss * ((sub_valid / full_valid) / current_gas)
            return sub_loss * ((float(active_idx.numel()) / float(batch_size)) / current_gas)

        def _clip_grad_norm(self, model: Any) -> Any:
            return clip_graft_gradients(
                model,
                self.args.max_grad_norm,
                accelerator=self.accelerator,
                optimizer=self.optimizer,
            )

        def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
            if grad_norm is None:
                unscale_graft_pre_grads(
                    model,
                    scaler=getattr(self.accelerator, "scaler", None),
                    optimizer=self.optimizer,
                )
            return super()._get_grad_norm(model, grad_norm=grad_norm)

        def evaluate(self, *eval_args: Any, **eval_kwargs: Any) -> dict[str, float]:
            prev_allow = getattr(self.data_collator, "allow_missing_flags", False)
            if hasattr(self.data_collator, "allow_missing_flags"):
                self.data_collator.allow_missing_flags = True
            try:
                with graft_mode(self.model, "retain_only"):
                    return super().evaluate(*eval_args, **eval_kwargs)
            finally:
                if hasattr(self.data_collator, "allow_missing_flags"):
                    self.data_collator.allow_missing_flags = prev_allow

        def prediction_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            prediction_loss_only: bool,
            ignore_keys: list[str] | None = None,
        ) -> Any:
            clean_inputs = {k: v for k, v in inputs.items() if k != "graft_flagged"}
            with graft_mode(model, "retain_only"):
                return super().prediction_step(
                    model,
                    clean_inputs,
                    prediction_loss_only,
                    ignore_keys=ignore_keys,
                )

        def training_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            num_items_in_batch: Any = None,
        ) -> torch.Tensor:
            model.train()
            prepared = self._prepare_inputs(inputs)
            flagged = prepared.get("graft_flagged")
            if flagged is None:
                raise ActuatorRefusal(
                    "GRAFT SFT training_step received a batch without 'graft_flagged' flags; "
                    "refusing to default missing flags to False."
                )
            input_ids = prepared.get("input_ids")
            if isinstance(input_ids, torch.Tensor) and int(flagged.numel()) != int(input_ids.shape[0]):
                raise ActuatorRefusal(
                    f"GRAFT SFT training_step flag mismatch: {int(flagged.numel())} flag(s) for "
                    f"{int(input_ids.shape[0])} batch row(s)."
                )
            current_gas = float(
                max(
                    1,
                    int(
                        getattr(self, "current_gradient_accumulation_steps", None)
                        or self.args.gradient_accumulation_steps
                        or 1
                    ),
                )
            )
            anchor_fn = self._next_anchor_loss_fn(model)
            anchor_weight = float(self._graft_config.anchor_weight) / current_gas
            with self.compute_loss_context_manager():
                loss = graft_routed_backward(
                    model,
                    None,
                    prepared,
                    flagged,
                    backward_fn=self.accelerator.backward,
                    grad_scaler=getattr(self.accelerator, "scaler", None),
                    compute_masked_loss_fn=lambda full_in, rmask: self._compute_graft_masked_loss(
                        model, full_in, rmask, num_items_in_batch
                    ),
                    anchor_loss_fn=anchor_fn,
                    anchor_weight=anchor_weight,
                )
            return loss.detach()

        def _save_checkpoint(self, model: Any, trial: Any, metrics: Any = None) -> None:
            super()._save_checkpoint(model, trial)
            ckpt_dir = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            if ckpt_dir.is_dir():
                save_graft_checkpoint(self.model, self.optimizer, ckpt_dir)

        def train(self, resume_from_checkpoint: Any = None, *t_args: Any, **t_kwargs: Any) -> Any:
            if isinstance(resume_from_checkpoint, str):
                ckpt = Path(resume_from_checkpoint)
                if (ckpt / GRAFT_BRANCHES_FILE).is_file():
                    self.create_optimizer()
                    load_graft_checkpoint(self.model, self.optimizer, ckpt)
            return super().train(*t_args, resume_from_checkpoint=resume_from_checkpoint, **t_kwargs)

    return _GraftSFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=None,
    )


def _peek_rubric_file_model(path_like: str | Path) -> str | None:
    """Return top-level ``model`` or ``judge_model`` declared inside a YAML/JSON rubric file."""
    path = Path(path_like).expanduser()
    if not path.is_file():
        return None
    try:
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(raw_text)
        else:
            try:
                data = json.loads(raw_text)
            except ValueError:
                import yaml

                data = yaml.safe_load(raw_text)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(data, Mapping):
        val = data.get("judge_model") or data.get("model")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _is_judge_or_rubric_callable(fn: Any) -> bool:
    """Return ``True`` if ``fn`` is an LLM judge or rubric reward callable."""
    if hasattr(fn, "judge") or hasattr(fn, "rubric_judge"):
        return True
    name = str(getattr(fn, "__name__", "") or "").strip().lower()
    return name.startswith(("judge_", "judge:", "rubric_", "rubric:"))


def _build_rubric_judge(
    spec_obj: Any,
    *,
    mode: str | None = "veto",
    model: str | None = None,
) -> Any:
    """Build a :class:`actuator.probes.rubrics.RubricJudge` from a dict, file path, or ``judge:`` spec."""
    from actuator.probes.rubrics import (
        RubricCriterion,
        RubricJudge,
        RubricSpec,
        load_rubric_spec,
    )
    from actuator.recipes.pipeline import FlowError

    if isinstance(spec_obj, str) and spec_obj.strip().startswith("judge:"):
        from actuator.probes.judge import parse_judge_spec

        cleaned = spec_obj.strip()
        parsed = parse_judge_spec(cleaned)
        rubric_mode = "score" if mode == "score" else "veto"
        rubric_spec = RubricSpec(
            name=f"veto:{parsed.model}",
            mode=rubric_mode,
            criteria=(
                RubricCriterion(
                    name="rubric",
                    description=parsed.rubric,
                    weight=1.0,
                    blocker=(rubric_mode == "veto"),
                ),
            ),
        )
        return RubricJudge(rubric_spec, model=cleaned)

    loaded = load_rubric_spec(spec_obj)
    if mode in ("veto", "score") and loaded.mode != mode:
        loaded = dataclasses.replace(loaded, mode=mode)
    resolved_model = model
    if not resolved_model and isinstance(spec_obj, Mapping):
        resolved_model = spec_obj.get("judge_model") or spec_obj.get("model")
    if not resolved_model and isinstance(spec_obj, (str, Path)):
        resolved_model = _peek_rubric_file_model(spec_obj)
    if not isinstance(resolved_model, str) or not resolved_model.strip():
        raise FlowError(
            "transform.reward_combinator specifies a rubric without a judge model. "
            "Set judge_model in transform.reward_combinator, 'model' in the rubric spec, "
            "or top-level judge: <model>."
        )
    return RubricJudge(loaded, model=resolved_model.strip())


def _reward_weights(recipe: ApplianceRecipe, funcs: Sequence[Any]) -> list[float]:
    """The weight TRL gives each of ``funcs`` as the GRPO builder assembled them: an
    environment's reward first at 1.0, then ``transform.reward``'s entries at their declared
    weights (1.0 where none is declared, ``probes.reward.reward_functions``' rule)."""
    from actuator.probes.reward import _entries

    spec = recipe.transform.reward
    declared = [1.0 if w is None else float(w) for _e, w in _entries(str(spec))] if spec else []
    if len(declared) == len(funcs):
        return declared
    if len(declared) + 1 == len(funcs):
        return [1.0, *declared]
    return [1.0] * len(funcs)


def _apply_reward_combinator(
    recipe: ApplianceRecipe,
    funcs: list[Any],
    dataset: Any,
) -> tuple[list[Any], list[float] | None]:
    """Wrap GRPO's reward callables as ``transform.reward_combinator`` and
    ``transform.rubric_mode`` say; ``(funcs, weights)``, the weights explicit where the funcs
    changed (``None`` where they did not).

    Where a judge may only take points away (``compat.veto_requested``: ``rubric_mode: veto``,
    or a ``gate`` combinator by default) no judge's own score ever counts: every judge, from
    ``transform.reward`` or the combinator's ``veto_rubric``, gates the primary checker
    (``GateReward`` veto: 0 where the checker fails, never above its score), and a
    ``sequential`` or ``weighted_sum`` combinator holding a judge is refused. The primary is the
    combinator's ``primary`` where named (the environment, or a ``transform.reward`` entry, by
    its spec; else built from it), else the first reward that is not a judge; the other
    rewards that are not judges keep their weights beside it."""
    from actuator.probes.reward import _entries, reward_functions
    from actuator.probes.rubrics import (
        GateReward,
        RewardStage,
        SequentialReward,
        WeightedSumReward,
    )
    from actuator.recipes.compat import veto_requested
    from actuator.recipes.pipeline import FlowError

    combinator = recipe.transform.reward_combinator
    explicit_rubric_mode = (
        recipe.transform.rubric_mode.strip().lower()
        if isinstance(recipe.transform.rubric_mode, str) and recipe.transform.rubric_mode.strip()
        else None
    )
    has_combinator = isinstance(combinator, Mapping) and bool(combinator)
    mode = str(combinator.get("mode") or "gate").strip().lower() if has_combinator else None
    veto = veto_requested(recipe.transform)
    judged = [_is_judge_or_rubric_callable(fn) for fn in funcs]

    def _refuse_adding_judge() -> None:
        raise FlowError(
            f"transform.reward_combinator mode: {mode} lets a judge's own score count toward "
            f"the reward, and here a judge may only take points away (transform.rubric_mode: "
            f"veto). Use mode: gate with veto_rubric, or set transform.rubric_mode: score. "
            f"Nothing was trained."
        )

    comb: Mapping[str, Any] = combinator if has_combinator else {}

    def _resolve_judge_model(entry_spec: Any, entry_map: Mapping[str, Any] | None = None) -> str | None:
        for candidate in (
            entry_map.get("judge_model") if isinstance(entry_map, Mapping) else None,
            entry_map.get("model") if isinstance(entry_map, Mapping) else None,
            comb.get("judge_model"),
            comb.get("model"),
            entry_spec.get("judge_model") if isinstance(entry_spec, Mapping) else None,
            entry_spec.get("model") if isinstance(entry_spec, Mapping) else None,
            recipe.judge,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return None

    if mode is None:
        if not veto or not any(judged):
            return funcs, None
        weights = _reward_weights(recipe, funcs)
        primaries = [(fn, w) for fn, j, w in zip(funcs, judged, weights, strict=True) if not j]
        if not primaries:
            raise FlowError(
                "transform.rubric_mode: veto lets a judge only take points away from what a "
                "checker gives, and every reward here is a judge. Add a checker (an environment, "
                "or a transform.reward such as env:math-verify or file.py:function), or set "
                "transform.rubric_mode: score. Nothing was trained."
            )
        gated: Any = (
            primaries[0][0]
            if len(primaries) == 1
            else WeightedSumReward(primaries, normalize_weights=True)
        )
        for judge_fn in (fn for fn, j in zip(funcs, judged, strict=True) if j):
            gated = GateReward(gated, judge_fn, threshold=0.5, mode="veto")
        return [gated], [1.0]

    if mode == "gate":
        weights = _reward_weights(recipe, funcs)
        primary_spec = comb.get("primary")
        primary_index: int | None = None
        primary_fn: Any = None
        if isinstance(primary_spec, str) and primary_spec.strip():
            named = primary_spec.strip()
            entries = (
                [entry for entry, _w in _entries(str(recipe.transform.reward))]
                if recipe.transform.reward
                else []
            )
            offset = len(funcs) - len(entries)
            if offset == 1 and named == str(recipe.transform.environment or "").strip():
                primary_index = 0
            elif offset >= 0 and named in entries:
                primary_index = offset + entries.index(named)
            else:
                p_funcs, _ = reward_functions(named, dataset, training=True)
                primary_fn = p_funcs[0]
        else:
            primary_index = next((i for i, j in enumerate(judged) if not j), None)
        if primary_index is not None:
            primary_fn = funcs[primary_index]
        rest = [i for i in range(len(funcs)) if i != primary_index]
        veto_spec = comb.get("veto_rubric") or comb.get("secondary")
        if primary_fn is None:
            if veto and (any(judged) or veto_spec is not None):
                raise FlowError(
                    "transform.reward_combinator gates a judge behind a checker, and no reward "
                    "here is a checker. Name one as reward_combinator.primary (an environment, "
                    "or a reward such as env:math-verify or file.py:function), or set "
                    "transform.rubric_mode: score. Nothing was trained."
                )
            return funcs, None
        if veto and _is_judge_or_rubric_callable(primary_fn):
            raise FlowError(
                f"transform.reward_combinator.primary ({primary_spec}) is a judge, and here a "
                f"judge may only take points away from what a checker gives. Name a checker as "
                f"primary, or set transform.rubric_mode: score. Nothing was trained."
            )
        gates: list[Any] = []
        if veto_spec is not None:
            gates.append(
                _build_rubric_judge(
                    veto_spec,
                    mode="veto" if veto else "score",
                    model=_resolve_judge_model(veto_spec),
                ).as_reward_func()
            )
        kept = rest
        if veto:  # every judge gates the checker; none is summed beside it
            gates.extend(funcs[i] for i in rest if judged[i])
            kept = [i for i in rest if not judged[i]]
        if not gates:
            return funcs, None
        gated = primary_fn
        for gate in gates:
            gated = GateReward(
                gated,
                gate,
                threshold=float(comb.get("threshold", 0.5)),
                mode="veto" if veto else "bonus",
                veto_threshold=float(comb.get("veto_threshold", 0.0)),
                bonus_weight=float(comb.get("bonus_weight", 0.1)),
            )
        primary_weight = weights[primary_index] if primary_index is not None else 1.0
        return [gated, *(funcs[i] for i in kept)], [primary_weight, *(weights[i] for i in kept)]

    if mode == "sequential":
        stages_raw = combinator.get("stages")
        if not isinstance(stages_raw, Sequence) or isinstance(stages_raw, (str, bytes)):
            return funcs, None
        stages: list[RewardStage] = []
        for idx, entry in enumerate(stages_raw):
            if isinstance(entry, Mapping):
                fn_spec = entry.get("reward") or entry.get("rubric")
                thr = float(entry.get("threshold", 0.5))
                stage_name = str(entry.get("name") or "")
                stage_fn: Any = None
                if fn_spec is None and idx < len(funcs):
                    if veto and judged[idx]:
                        _refuse_adding_judge()
                    stage_fn = funcs[idx]
                elif isinstance(fn_spec, Mapping) or (
                    isinstance(fn_spec, str) and fn_spec.strip().startswith("judge:")
                ):
                    if veto:
                        _refuse_adding_judge()
                    stage_fn = _build_rubric_judge(
                        fn_spec,
                        mode=explicit_rubric_mode,
                        model=_resolve_judge_model(fn_spec, entry),
                    ).as_reward_func()
                elif fn_spec is not None:
                    s_funcs, _ = reward_functions(str(fn_spec), dataset, training=True)
                    stage_fn = s_funcs[0]
                    if veto and _is_judge_or_rubric_callable(stage_fn):
                        _refuse_adding_judge()
                if stage_fn is not None:
                    stages.append(RewardStage(func=stage_fn, name=stage_name, fail_threshold=thr))
        if stages:
            return [SequentialReward(stages)], None
        return funcs, None

    if mode == "weighted_sum":
        items_raw = combinator.get("rewards")
        if isinstance(items_raw, Sequence) and not isinstance(items_raw, (str, bytes)):
            weighted_items: list[tuple[Any, float]] = []
            for entry in items_raw:
                if isinstance(entry, Mapping) and (
                    entry.get("reward") is not None or entry.get("rubric") is not None
                ):
                    r_spec = entry.get("reward") if entry.get("reward") is not None else entry.get("rubric")
                    w = float(entry.get("weight", 1.0))
                    if isinstance(r_spec, Mapping) or (
                        isinstance(r_spec, str) and r_spec.strip().startswith("judge:")
                    ):
                        if veto:
                            _refuse_adding_judge()
                        weighted_items.append(
                            (
                                _build_rubric_judge(
                                    r_spec,
                                    mode=explicit_rubric_mode,
                                    model=_resolve_judge_model(r_spec, entry),
                                ).as_reward_func(),
                                w,
                            )
                        )
                    else:
                        r_funcs, _ = reward_functions(str(r_spec), dataset, training=True)
                        if veto and _is_judge_or_rubric_callable(r_funcs[0]):
                            _refuse_adding_judge()
                        weighted_items.append((r_funcs[0], w))
            if weighted_items:
                return [WeightedSumReward(weighted_items)], None
    return funcs, None


def _apply_reward_normalization(recipe: ApplianceRecipe, arguments: dict[str, Any]) -> None:
    """``transform.reward_normalization`` as TRL's ``GRPOConfig`` takes it: ``group``, ``batch``
    and ``none`` are its ``scale_rewards`` (a ``trainer_args.scale_rewards`` the recipe sets
    stays), and ``per_reward`` is its ``multi_objective_aggregation: normalize_then_sum``, the
    GDPO aggregation TRL 1.19 runs itself (``grpo_trainer.py`` ``_generate_and_score_completions``):
    each reward function standardized within its prompt's group over every process's completions,
    the weighted sum then standardized over the batch. TRL reads no ``scale_rewards`` on that
    route, and still logs ``reward`` as the weighted sum of the raw rewards, the number
    ``training.select_best`` reads. The asynchronous trainer scores its own groups and is refused
    beside ``per_reward`` before anything is spent (``recipes.compat``, rule 20)."""
    norm = recipe.transform.reward_normalization
    if norm in ("group", "batch", "none"):
        arguments.setdefault("scale_rewards", norm)
    elif norm == "per_reward":
        arguments["multi_objective_aggregation"] = "normalize_then_sum"


def _teacher_guidance_bonus(
    teacher_logps: Any, student_logps: Any, mask: Any, weight: float
) -> list[float]:
    """Each answer's teacher-guidance reward: the mean, over its own tokens, of the teacher's
    log-probability minus the policy's, standardized across the answers scored together (zero
    mean, unit spread), held within five standard deviations and multiplied by ``weight``.
    Standardizing gives the bonus a known scale beside the recipe's reward whatever the two
    models' likelihoods are; an answer with no scored token, or a batch whose gaps do not
    differ, gets 0."""
    import torch

    valid = mask & torch.isfinite(teacher_logps) & torch.isfinite(student_logps)
    counts = valid.sum(dim=-1)
    gaps = torch.where(valid, teacher_logps.float() - student_logps.float(), 0.0).sum(dim=-1)
    gaps = gaps / counts.clamp(min=1)
    scored = counts > 0
    values = gaps[scored]
    if values.numel() < 2 or float(values.std(unbiased=False)) <= 1e-8:
        return [0.0] * int(gaps.numel())
    z = (gaps - values.mean()) / (values.std(unbiased=False) + 1e-8)
    bonus = torch.where(scored, z.clamp(-5.0, 5.0) * float(weight), 0.0)
    return [float(v) for v in bonus.cpu().tolist()]


def _build_grpo_teacher_guidance_reward(
    recipe: ApplianceRecipe,
    policy_model: Any,
    tokenizer: Any,
    *,
    teacher_weight: float,
    teacher_model_obj: Any = None,
    trainer_ref: list[Any] | None = None,
) -> Callable[..., list[float]]:
    """GRPO's teacher guidance: one more reward, beside the recipe's, that scores each sampled
    answer by how much likelier the frozen ``transform.teacher_model`` finds its tokens than the
    policy does (:func:`_teacher_guidance_bonus`), weighted by ``transform.teacher_weight``. The
    teacher loads at the first scoring, in the policy's dtype and on its device. GRPO then
    normalizes the summed rewards within each prompt's group as it does any reward."""
    from actuator.probes.envs.base import completion_text

    teacher_ref = str(recipe.transform.teacher_model)
    max_total_len = int(recipe.trainer_settings.max_length or 2048)
    enable_thinking = recipe.trainer_settings.enable_thinking
    cached_teacher: list[Any] = [teacher_model_obj]

    def _get_teacher(target_device: Any, target_dtype: Any) -> Any:
        if cached_teacher[0] is not None:
            return cached_teacher[0]
        from actuator.adapters.loading import loaders

        teacher_source, teacher_revision = hub_source(teacher_ref)
        load_kwargs: dict[str, Any] = {}
        if target_dtype is not None:
            load_kwargs["dtype"] = target_dtype
        try:
            loaded = loaders("distill", None)[0].from_pretrained(
                teacher_source, revision=teacher_revision, **load_kwargs
            )
        except TypeError:
            load_kwargs.pop("dtype", None)
            if target_dtype is not None:
                load_kwargs["torch_dtype"] = target_dtype
            loaded = loaders("distill", None)[0].from_pretrained(
                teacher_source, revision=teacher_revision, **load_kwargs
            )
        loaded.eval()
        loaded.requires_grad_(False)
        if target_device is not None:
            loaded = loaded.to(target_device)
        cached_teacher[0] = loaded
        return loaded

    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def _encode_prompt(prompt: Any) -> list[int]:
        if (
            isinstance(prompt, Sequence)
            and not isinstance(prompt, (str, bytes))
            and prompt
            and isinstance(prompt[0], Mapping)
            and (
                getattr(tokenizer, "chat_template", None)
                or getattr(text_tokenizer, "chat_template", None)
            )
        ):
            chat_tok = (
                tokenizer if getattr(tokenizer, "chat_template", None) else text_tokenizer
            )
            kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if enable_thinking is not None:
                kw["enable_thinking"] = enable_thinking
            try:
                encoded = chat_tok.apply_chat_template(list(prompt), **kw)
            except TypeError:
                kw.pop("enable_thinking", None)
                encoded = chat_tok.apply_chat_template(list(prompt), **kw)
            if isinstance(encoded, Mapping):
                encoded = encoded.get("input_ids", [])
            elif hasattr(encoded, "input_ids"):
                encoded = encoded.input_ids
            return [int(t) for t in encoded]
        text = str(prompt or "")
        return [int(t) for t in text_tokenizer.encode(text, add_special_tokens=True)]

    def _completion_logps(
        m: Any,
        prompt_lists: Sequence[list[int]],
        comp_lists: Sequence[list[int]],
        *,
        pad_id: int,
        device: Any,
        torch_mod: Any,
    ) -> tuple[Any, Any]:
        """Each answer token's log-probability under ``m`` and the mask of real tokens, ``(B, C)``.
        Prompts are padded on the left and answers on the right, so every answer starts at the
        same position and the model returns logits for the answer positions only
        (``logits_to_keep``), as TRL scores completions (``grpo_trainer`` and
        ``sdft_trainer._forward_logits``): never the whole sequence's vocabulary."""
        kept = [
            c[: max(0, max_total_len - len(p))]
            for p, c in zip(prompt_lists, comp_lists, strict=True)
        ]
        batch_size, width = len(kept), max((len(c) for c in kept), default=0)
        if width == 0 or batch_size == 0:
            zeros = torch_mod.zeros((batch_size, 1), dtype=torch_mod.float32, device=device)
            return zeros, torch_mod.zeros((batch_size, 1), dtype=torch_mod.bool, device=device)
        lead = max(len(p) for p in prompt_lists)
        shape = (batch_size, lead + width)
        ids = torch_mod.full(shape, int(pad_id), dtype=torch_mod.long, device=device)
        attention = torch_mod.zeros(shape, dtype=torch_mod.long, device=device)
        mask = torch_mod.zeros((batch_size, width), dtype=torch_mod.bool, device=device)
        for row, (p_ids, c_ids) in enumerate(zip(prompt_lists, kept, strict=True)):
            if p_ids:
                ids[row, lead - len(p_ids) : lead] = torch_mod.tensor(p_ids, device=device)
                attention[row, lead - len(p_ids) : lead] = 1
            if c_ids:
                ids[row, lead : lead + len(c_ids)] = torch_mod.tensor(c_ids, device=device)
                attention[row, lead : lead + len(c_ids)] = 1
                mask[row, : len(c_ids)] = bool(p_ids)  # a first token with no prompt has no logit
        was_training = bool(getattr(m, "training", False))
        if was_training:
            m.eval()
        try:
            with torch_mod.no_grad():
                unwrapped = m
                while hasattr(unwrapped, "module") and unwrapped.module is not unwrapped:
                    unwrapped = unwrapped.module
                base = (
                    unwrapped.get_base_model()
                    if hasattr(unwrapped, "get_base_model")
                    else unwrapped
                )
                keep = "logits_to_keep" in inspect.signature(base.forward).parameters
                logits = m(
                    input_ids=ids,
                    attention_mask=attention,
                    use_cache=False,
                    **({"logits_to_keep": width + 1} if keep else {}),
                ).logits[:, -(width + 1) : -1, :]
                logps = torch_mod.log_softmax(logits.float(), dim=-1)
                taken = logps.gather(-1, ids[:, lead:].unsqueeze(-1)).squeeze(-1)
        finally:
            if was_training:
                m.train()
        return torch_mod.where(mask, taken, torch_mod.zeros_like(taken)), mask

    def teacher_guidance_reward(
        completions: Sequence[Any],
        prompts: Sequence[Any] | None = None,
        completion_ids: Sequence[Sequence[int]] | None = None,
        **_columns: Any,
    ) -> list[float]:
        import torch

        n_items = len(completions)
        if n_items == 0:
            return []
        prompt_seq = list(prompts) if prompts is not None else [""] * n_items
        prompt_lists = [_encode_prompt(p) for p in prompt_seq]
        # The answer's own token IDs where TRL passes them (grpo_trainer._calculate_rewards),
        # else its text encoded again.
        comp_lists = (
            [[int(t) for t in ids] for ids in completion_ids]
            if completion_ids is not None
            else [
                [int(t) for t in text_tokenizer.encode(completion_text(c), add_special_tokens=False)]
                for c in completions
            ]
        )
        pad_id = getattr(text_tokenizer, "pad_token_id", None)
        if pad_id is None:
            eos_id = getattr(text_tokenizer, "eos_token_id", 0)
            pad_id = int(eos_id[0]) if isinstance(eos_id, Sequence) and eos_id else int(eos_id or 0)

        active_policy = (
            trainer_ref[0].model
            if trainer_ref is not None and trainer_ref[0] is not None
            else policy_model
        )
        first_param = next(active_policy.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        dtype = first_param.dtype if first_param is not None else None
        teacher = _get_teacher(device, dtype)

        scoring = {"pad_id": int(pad_id), "device": device, "torch_mod": torch}
        student_lps, comp_mask = _completion_logps(active_policy, prompt_lists, comp_lists, **scoring)
        teacher_lps, _ = _completion_logps(teacher, prompt_lists, comp_lists, **scoring)
        return _teacher_guidance_bonus(teacher_lps, student_lps, comp_mask, teacher_weight)

    teacher_guidance_reward.__name__ = "teacher_guidance_reward"
    return teacher_guidance_reward


def pairs_within(
    dataset: Any, tokenizer: Any, limit: int, num_proc: int | None = None
) -> tuple[Any, int, int]:
    """``dataset``'s preference pairs bounded to ``limit`` tokens for ORPO's trainer, with how
    many pairs had an answer shortened and how many were left out.

    The pinned-version stand-in for TRL #6588 (each answer cut to the room its own prompt leaves)
    and #7913 (a pair left with no answer token is dropped: all its labels would be masked and
    the loss NaN), released in TRL 1.15.0 and 1.17.0; remove it once the TRL pin carries both.
    TRL 1.14.2's ORPO never cuts the prompt and cuts each answer by the longer answer's length
    (``orpo_trainer.py:534-538``), so a long prompt leaves a row its whole prompt plus up to
    ``max_length`` answer tokens.

    The rows are first put in the text form the trainer makes of them (TRL's own
    ``maybe_extract_prompt`` and ``maybe_apply_chat_template``, as ``orpo_trainer.py:355-361``
    calls them, which then leave them as they are) and counted with the run's tokenizer as the
    trainer counts them (``add_special_tokens=False``), with a token to spare for each the
    trainer may add or move: a BOS before the prompt where the tokenizer has one, the EOS after
    each answer, and a prompt token merged into the answer at the seam
    (``build_tokenized_answer``). So no pair reaches TRL's cut. An answer is cut at a token,
    decoded and counted again until it fits, since a cut text can tokenize longer. A dataset
    whose every pair would be left out is refused."""
    from trl.data_utils import maybe_apply_chat_template, maybe_extract_prompt

    from actuator.recipes.pipeline import FlowError

    spare = 2 + (tokenizer.bos_token_id is not None)

    def tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"]) + spare

    def fit(row: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"__shortened": False, "__dropped": False}
        for key in ("chosen", "rejected"):
            answer = row[key]
            over = tokens(row["prompt"] + answer) - limit
            if over <= 0:
                continue
            ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            while over > 0 and ids:
                ids = ids[:-over]
                answer = tokenizer.decode(ids)
                over = tokens(row["prompt"] + answer) - limit
            out[key], out["__shortened"] = answer, True
            out["__dropped"] = out["__dropped"] or not ids
        return out

    pairs = len(dataset)
    dataset = dataset.map(maybe_extract_prompt, num_proc=num_proc)
    dataset = dataset.map(
        maybe_apply_chat_template, fn_kwargs={"processing_class": tokenizer}, num_proc=num_proc
    )
    dataset = dataset.map(fit, num_proc=num_proc)
    marks = list(zip(dataset["__shortened"], dataset["__dropped"], strict=True))
    dropped = sum(left_out for _, left_out in marks)
    if dropped == pairs:
        raise FlowError(
            f"Every one of the {pairs} pairs has a prompt that fills training.max_length "
            f"({limit} tokens) by itself, so ORPO would have no answer to learn from. Raise "
            f"training.max_length, or use pairs with shorter prompts. Nothing was trained."
        )
    shortened = sum(cut and not left_out for cut, left_out in marks)
    kept = dataset.filter(lambda row: not row["__dropped"], num_proc=num_proc)
    return kept.remove_columns(["__shortened", "__dropped"]), shortened, dropped


def _vllm_arguments(recipe: ApplianceRecipe, *, model: Any = None) -> dict[str, Any]:
    """The generation settings GRPO's and on-policy distillation's configs share, TRL's same
    field names on both (``grpo_config.py:582-634``, ``distillation_config.py:296-353``).

    In colocate mode TRL's own memory share and sleep mode apply unless ``trainer_args`` sets
    them. In server mode the launcher binds ``trl vllm-serve`` to loopback at TRL's default
    port (dev-mode vLLM on 0.0.0.0 exposes its development routes), so the client's host,
    TRL's ``vllm_server_host`` (default 0.0.0.0, ``grpo_config.py:627-630``), is 127.0.0.1
    unless ``trainer_args`` sets it. ``async`` is that server mode for TRL's config, which knows
    ``server`` and ``colocate`` only (``generation/vllm_generation.py:300-366``): the same
    server, which the launcher starts the same way, driven by Actuator's decoupled async
    orchestrator (``async_grpo.AsyncAgenticGRPOTrainer``)."""
    from actuator.adapters.trl.vllm_placement import (
        is_colocated_vllm,
        is_dedicated_vllm_server,
        trl_vllm_config_kwargs,
    )

    settings = recipe.trainer_settings
    if not settings.use_vllm:
        return {}
    arguments: dict[str, Any] = trl_vllm_config_kwargs(settings.use_vllm, settings.vllm_mode)
    served = is_dedicated_vllm_server(settings.vllm_mode, use_vllm=True)
    if served:
        arguments["vllm_server_host"] = recipe.trainer_args.get("vllm_server_host", "127.0.0.1")
        env_server = os.environ.get("ACTUATOR_VLLM_SERVER")
        if env_server and not recipe.trainer_args.get("vllm_server_base_url"):
            from actuator.adapters.trl.environments import trains_on_harness

            parsed_env = urllib.parse.urlparse(env_server)
            if parsed_env.port and (parsed_env.port != 8000 or trains_on_harness(recipe)):
                arguments["vllm_server_base_url"] = env_server
    elif is_colocated_vllm(settings.use_vllm, settings.vllm_mode):
        from actuator.adapters.trl.appliance import resolve_vllm_weight_sharing
        from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

        if model is not None and get_shared_vllm_handle(model) is not None:
            sharing = "shared"
        else:
            model_cfg = getattr(model, "config", None) if model is not None else None
            sharing = resolve_vllm_weight_sharing(recipe, config=model_cfg, read_hub=False)
        if sharing == "sleep":
            arguments.setdefault("vllm_enable_sleep_mode", True)
            if "vllm_gpu_memory_utilization" not in recipe.trainer_args:
                from actuator.recipes.hardware import vram_limit_gib

                limit_gib = vram_limit_gib(getattr(settings, "vram_limit_gb", None))
                if limit_gib is not None:
                    try:
                        import torch

                        if torch.cuda.is_available():
                            _, total_b = torch.cuda.mem_get_info()
                            limit_b = limit_gib * (1024**3)
                            if total_b > 0 and limit_b < total_b:
                                used_b = max(
                                    torch.cuda.memory_allocated(),
                                    torch.cuda.memory_reserved(),
                                )
                                model_b = 0
                                if model is not None and hasattr(model, "parameters"):
                                    model_b = sum(
                                        int(p.numel()) * int(p.element_size())
                                        for p in model.parameters()
                                    )
                                trainer_b = max(used_b, model_b)
                                avail_b = max(0.0, limit_b - trainer_b - (2.0 * (1024**3)))
                                capped = min(0.3, max(0.05, avail_b / float(total_b)))
                                arguments["vllm_gpu_memory_utilization"] = round(capped, 4)
                    except Exception:  # noqa: BLE001
                        pass
        elif sharing == "shared":
            arguments["vllm_enable_sleep_mode"] = False
    return arguments


def best_metric(kind: str) -> str:
    """The development-row score ``training.select_best`` keeps the best checkpoint by
    (transformers' ``metric_for_best_model``): on GRPO the mean reward of the answers sampled
    to the development prompts, ``eval_reward`` (TRL 1.14.2 records ``reward``,
    ``grpo_trainer.py:2894``, and its ``log`` adds it to the evaluation's metrics with the
    ``eval_`` prefix, in place, ``:3385-3390``, the dict transformers reads the best metric
    from, ``trainer.py:2642``, ``:3158-3164``); on every other method the development loss,
    ``eval_loss``. transformers' own rule then fits each: higher is better unless the name
    ends in ``loss`` (``training_args.py:1545-1546``)."""
    return "eval_reward" if kind == "grpo" else "eval_loss"


def vllm_unavailable(recipe: ApplianceRecipe | None = None) -> str | None:
    """Why GRPO or on-policy distillation cannot generate with vLLM here, or ``None``.

    Without a recipe, this machine's facts: vLLM is not installed (``find_spec``; nothing
    is imported), its version is outside the range TRL supports (TRL's own check,
    ``trl/import_utils.py:97-111``, which only warns), or torch sees no CUDA device. With a
    recipe that does not switch ``training.use_vllm`` on, ``None``; with one that does,
    those facts and the recipe's own: vLLM on a method that samples no answers (only GRPO and
    on-policy distillation do); server mode, or ``async``, which generates from the same
    server, with fewer than two visible GPUs, since the launcher starts ``trl vllm-serve`` on
    the last and trains on the others. Either beside the unsloth engine is that engine's own
    refusal (``unsloth.unsloth_unavailable``), asked wherever the engine is.
    """
    import importlib.util

    server = False
    if recipe is not None:
        settings = recipe.trainer_settings
        if not settings.use_vllm:
            return None
        kind = recipe.transform.kind
        samples = kind in ("grpo", "self_distill", "sdpo", "mopd") or (
            kind == "distill" and settings.distill_on_policy
        )
        if not samples:
            return (
                f"training.use_vllm: vLLM generates the answers GRPO, self-distillation, SDPO, "
                f"MOPD, and on-policy distillation (training.distill_on_policy) sample, and this "
                f"recipe trains {kind!r}, which samples none. Switch it off."
            )
        from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

        server = is_dedicated_vllm_server(settings.vllm_mode, use_vllm=settings.use_vllm)
    if importlib.util.find_spec("vllm") is None:
        return (
            "vLLM is not installed here. It runs on Linux with an NVIDIA GPU: install it there "
            f"with {install_command('vllm')}, or switch training.use_vllm off and transformers "
            "generates the answers."
        )
    import warnings

    from trl.import_utils import is_vllm_available

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        is_vllm_available()
    outside = [str(warning.message) for warning in caught if "vLLM" in str(warning.message)]
    if outside:
        return f"{outside[0]} {install_command('vllm')} installs the version TRL supports."
    import torch

    if not torch.cuda.is_available():
        return (
            "torch sees no CUDA device here, and vLLM generates on NVIDIA GPUs. Switch "
            "training.use_vllm off, and transformers generates the answers."
        )
    gpus = torch.cuda.device_count()
    external_url = (
        bool(recipe.trainer_args.get("vllm_server_base_url")) if recipe is not None else False
    )
    harness_1gpu = False
    if recipe is not None:
        from actuator.adapters.trl.environments import (
            resolve_harness_runtime_options,
            trains_on_harness,
        )

        if trains_on_harness(recipe):
            exec_mode = resolve_harness_runtime_options(recipe)["execution_mode"]
            harness_1gpu = exec_mode != "shared_vllm_async"
    if server and not external_url and not harness_1gpu and gpus < 2:
        return (
            f"training.vllm_mode: {recipe.trainer_settings.vllm_mode} runs vLLM on a GPU of its "
            f"own and trains on the others, and this machine shows {gpus}. Use vllm_mode: "
            f"colocate or vllm_mode: sequential on a single GPU, or point "
            f"trainer_args.vllm_server_base_url at an external vLLM server."
        )
    return None


def vllm_weights_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Why vLLM cannot be given the weights this run trains, before anything is spent, or ``None``
    (and ``None`` without vLLM, and on the unsloth engine, which builds vLLM itself
    (``unsloth.load``) and whose weight sync was not read here).

    TRL's weight sync, in every mode, sends each parameter, the adapter merged into it, under the
    name vLLM's copy of the checkpoint holds (``vllm_generation.py:435-470``), and vLLM loads it
    into that copy:

    - Token rows the user's ``lora_args.trainable_token_indices`` trains: for PEFT TRL strips
      ``.base_layer``, ``original_module`` and ``modules_to_save.default.`` and skips names
      holding the LoRA prefix, so a layer PEFT wraps as trainable tokens leaves as
      ``embed_tokens.token_adapter.weight``, which vLLM refuses by name (vLLM 0.30.0
      ``model_executor/models/utils.py:395-417``). No later TRL read (1.15.0, 1.16.0, 1.17.0,
      1.18.2) carries those rows otherwise.
    - A matrix of another size: cloning a chat template resizes the embeddings
      (:func:`_template_tokens`), however the model trains, and vLLM's copy keeps the rows the
      checkpoint's config declares, which its loader requires of a weight it is given
      (``model_executor/layers/vocab_parallel_embedding.py:503``). A template whose clone leaves
      the size as it was runs.

    - A base held in bitsandbytes 4-bit (``quantization: nf4`` on any checkpoint but one stored in
      MXFP4, or a checkpoint stored in bitsandbytes 4-bit, ``appliance._stored_4bit``) where vLLM
      cannot take one
      (``recipes.hardware.vllm_4bit_unavailable``, Unsloth's test colocated and Axolotl's refusal
      in server mode and ``async``): colocated, TRL builds its vLLM with vLLM's ``bitsandbytes``
      quantization (``vllm_generation.py:337-362``), which vLLM 0.30.0 refuses by name inside TRL's
      constructor; ``train`` writes no vLLM beside such a base (``vllm_fits``).

    A tied model whose embedding layers train apart is the last, which the model PEFT built says
    (:func:`embedding_layers_problem`)."""
    settings = recipe.trainer_settings
    if not settings.use_vllm or settings.engine == "unsloth":
        return None
    four_bit = _four_bit_problem(recipe, read_hub=read_hub)
    if four_bit is not None:
        cause, other = four_bit
    elif recipe.lora is not None and recipe.lora_args.get("trainable_token_indices"):
        cause = (
            "lora_args.trainable_token_indices trains token rows, and TRL sends them under a name "
            "vLLM's copy of the model does not have"
        )
        other = "remove lora_args.trainable_token_indices"
    elif settings.chat_template is not None:
        from transformers import AutoConfig

        local_only = {"local_files_only": True} if not read_hub else {}
        try:
            _, rows = _template_tokens(recipe, read_hub=read_hub)
            source, revision = hub_source(recipe.model)
            shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
            config = AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
        except OSError:
            if not read_hub:
                return None
            raise
        size = config.get_text_config().vocab_size
        if rows == size:
            return None
        cause = (
            f"training.chat_template resizes the model's embeddings to {rows} rows, and vLLM's "
            f"copy of the model keeps the checkpoint's {size}, so it cannot take them"
        )
        other = "train a model that has its own chat template and remove training.chat_template"
    else:
        return None
    return (
        f"training.use_vllm: {cause}. Switch training.use_vllm off (--no-use-vllm), and "
        f"transformers generates the answers, or {other}."
    )


def _four_bit_problem(
    recipe: ApplianceRecipe, *, read_hub: bool = True
) -> tuple[str, str] | None:
    """The cause and the other remedy of :func:`vllm_weights_unavailable`'s refusal of a base held
    in bitsandbytes 4-bit, or ``None`` where the base is not, or where colocated vLLM has
    bitsandbytes. A checkpoint stored in MXFP4 is not: under ``quantization: nf4`` its own config
    governs the load, the run builds no bitsandbytes layer on it (``appliance._load_model``), and
    so TRL asks vLLM for no quantization (``vllm_generation.py:337-342``, which looks for a
    ``Linear4bit``)."""
    from actuator.adapters.trl.appliance import _dequantized, _stored_4bit
    from actuator.recipes.hardware import vllm_4bit_unavailable

    if recipe.trainer_settings.experts_in_4bit is True:
        return (
            (
                "training.experts_in_4bit holds 3D MoE expert weights in 4-bit parametrized form "
                "(*.parametrizations.*.original), which TRL's vLLM weight sync cannot stream into vLLM"
            ),
            "set training.experts_in_4bit: false (--no-experts-in-4bit)",
        )
    declared = recipe.quantization == "nf4"
    stored = _stored_4bit(recipe) if read_hub else _stored_4bit(recipe, read_hub=False)
    if not declared and not stored:
        return None
    if not stored:
        try:
            if _dequantized(recipe) if read_hub else _dequantized(recipe, read_hub=False):  # stored in MXFP4
                return None
        except (OSError, ValueError):
            pass  # the configuration cannot be read here, which the model's load then names
    from actuator.adapters.trl.vllm_placement import (
        is_dedicated_vllm_server,
        is_sequential_vllm,
    )

    is_server = is_dedicated_vllm_server(recipe.trainer_settings.vllm_mode, use_vllm=True)
    is_sequential = is_sequential_vllm(recipe.trainer_settings.vllm_mode, use_vllm=True)
    if recipe.lora is not None and is_server:
        from actuator.adapters.trl.environments import trains_on_harness

        if trains_on_harness(recipe):
            # External harness mode syncs LoRA adapters from disk via /v1/load_lora_adapter
            # rather than NCCL full-weight streaming, so a 4-bit NF4 base + LoRA is valid.
            return None
    if recipe.lora is not None and is_sequential and not stored:
        # Sequential mode serves the 16-bit base + disk LoRA adapter during rollouts and
        # trains QLoRA NF4 on the paused-and-resumed GPU without NCCL full-weight sync.
        return None
    cannot = vllm_4bit_unavailable(
        server=(is_server or is_sequential),
        disk_lora_sync=(is_sequential and recipe.lora is not None and not stored),
    )
    if cannot is None:
        return None
    other = "remove quantization: nf4" if declared else "train a checkpoint stored in 16 bits"
    return f"the base is held in 4 bits, and {cannot}", other


def trl_reward(name: str) -> Any:
    """TRL's reward function ``trl.rewards.<name>`` for
    :func:`actuator.probes.reward.reward_functions` (the probes package imports no TRL),
    reading text completions too.

    TRL's rewards read each completion as a message list (``completion[0]["content"]``,
    ``trl/rewards/accuracy_rewards.py:67``, ``format_rewards.py:48``), which TRL passes for
    conversational prompts only; for text prompts it passes the text
    (``grpo_trainer.py:2297-2309``). A text completion is handed over as the one assistant
    message TRL makes of a conversational one (``:2308``), so the reward reads both row
    formats; ``functools.wraps`` keeps the name TRL logs it under.
    """
    import functools

    import trl.rewards

    func = getattr(trl.rewards, name)

    @functools.wraps(func)
    def reward(completions: list[Any], **kwargs: Any) -> list[float | None]:
        messages = [
            [{"role": "assistant", "content": c}] if isinstance(c, str) else c for c in completions
        ]
        return func(messages, **kwargs)

    return reward


def model_reward(spec: str, *, training: bool = False) -> Any:
    """A reward model (``rm:<id>@<revision>``, or ``rm:<directory>``, such as a reward run's
    ``export-native``) as a GRPO reward function, for
    :func:`actuator.probes.reward.reward_functions`: the sequence classifier at the pinned
    revision (:func:`model_class`) and its tokenizer, scoring each prompt and completion
    exactly as TRL 1.14.2 scores a reward model it is given (``grpo_trainer.py:1700-1715``):
    conversational rows through the reward model's chat template (TRL's
    ``apply_chat_template``), text rows joined, padded on the right without added special
    tokens, the first logit as the reward, under ``inference_mode``; its pad token is the end
    of sequence where it names none, written into its config (``:571-586``).

    A function rather than the model itself, because the gate grades the held-out answers with
    the same reward functions outside any trainer (``measure.grade``) and calls each with TRL's
    reward-function signature; so training and the gate score with one rule. The model moves
    to the device the run computes on (accelerate's ``PartialState``, the trainer's
    ``accelerator.device``, as TRL places a reward model, ``:1169-1176``) at its first call.
    For a trainer (``training``: the GRPO builder, whose trainer calls it every step) it stays
    there, as TRL keeps a reward model it is given. Otherwise (the held-out reward score, which
    the launching process runs before the training stage starts) each call gives the device
    back once it has scored: the model's copy there is dropped, moved back to the CPU, and its
    memory freed as the measurement frees a model's (``measure._release``: ``gc``, then the
    device's ``empty_cache``), so the launching process holds no reward model on the GPU while
    the training stage trains. Logged under the repository's name, as TRL names a reward model
    (``:543-544``)."""
    import torch
    from accelerate import PartialState
    from trl.data_utils import apply_chat_template, is_conversational

    from actuator.adapters.loading import loaders

    source, revision = hub_source(spec)
    models, tokenizers = loaders("reward", None)  # a reward model scores text
    model = models.from_pretrained(source, revision=revision).eval()
    tokenizer = tokenizers.from_pretrained(source, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.get_text_config().pad_token_id = tokenizer.pad_token_id

    def reward(prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        if is_conversational({"prompt": prompts[0]}):
            texts = [
                apply_chat_template({"messages": p + c}, tokenizer)["text"]
                for p, c in zip(prompts, completions, strict=True)
            ]
        else:
            texts = [p + c for p, c in zip(prompts, completions, strict=True)]
        device = PartialState().device
        if model.device != device:
            model.to(device)
        inputs = tokenizer(
            text=texts,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            scores = model(**inputs).logits[:, 0].float().tolist()
        if not training:
            from actuator.adapters.trl.measure import _release

            del inputs
            model.to("cpu")
            _release(str(device))
        return scores

    reward.__name__ = Path(source).name or source
    return reward


def group_size_problem(recipe: ApplianceRecipe, processes: int) -> str | None:
    """Why a GRPO step on ``processes`` processes would not sample whole groups of answers, or
    ``None`` (and ``None`` for every other method). Asked before anything is spent: by the
    launcher with ``--gpus`` as the count, by the run with its own.

    TRL 1.14.2's own rules for one step's answers (``GRPOConfig.__post_init__``,
    ``grpo_config.py:1083-1128``), each refused here rather than raised from inside the config,
    which is built after the untouched model was measured: ``trainer_args`` may set
    ``generation_batch_size`` or ``steps_per_generation``, not both (``:1100-1103``); a
    ``generation_batch_size`` is whole global batches (per-device batch × processes,
    ``:1088-1097``); otherwise a step samples per-device batch × processes × steps per
    generation, the gradient accumulation unless set (``:1085-1087``, ``:1098-1099``); TRL
    samples ``num_generations`` answers to each prompt (8 unless ``trainer_args`` sets it,
    ``:479-485``), at least 2 (``:1124-1128``), and the answers a step samples are whole groups
    of them (``:1116-1122``); with ``training.select_best``, an evaluation batch holds whole
    groups too (``:1105-1114``). Each sentence names the numbers and the key that fixes them, and
    ends as a refusal before spending does (its caller, ``flows.refuse_before_spending``, raises
    it as it is)."""
    if recipe.transform.kind not in ("grpo", "sdpo"):
        return None
    import math

    from trl import GRPOConfig

    is_sdpo = recipe.transform.kind == "sdpo"
    settings, extra = recipe.trainer_settings, recipe.trainer_args
    default_group = 4 if is_sdpo else GRPOConfig.num_generations
    group = extra.get("num_generations", default_group)
    per_device = settings.per_device_train_batch_size
    generation, steps = extra.get("generation_batch_size"), extra.get("steps_per_generation")
    if generation is not None and steps is not None:
        return (
            "trainer_args sets both generation_batch_size and steps_per_generation, two ways of "
            "saying how many answers one step samples, and TRL takes one of them. Keep one. "
            "Nothing was run."
        )
    if not is_sdpo and group < 2:
        return (
            f"trainer_args.num_generations is {group}: GRPO compares at least 2 answers to each "
            f"prompt to learn which is better. Set it to 2 or more. Nothing was run."
        )
    if is_sdpo and group < 1:
        return (
            f"trainer_args.num_generations is {group}: SDPO needs at least 1 generation per "
            f"prompt. Set it to 1 or more. Nothing was run."
        )
    if settings.select_best:
        # TRL's rule for the development rows (grpo_config.py:1105-1114): an evaluation batch
        # holds whole groups of num_generations_eval answers, else num_generations.
        scored = extra.get("num_generations_eval") or group
        per_eval = extra.get("per_device_eval_batch_size", GRPOConfig.per_device_eval_batch_size)
        if per_eval * processes % scored:
            return (
                f"training.select_best scores {scored} answers to each development prompt "
                f"(TRL's num_generations_eval, else num_generations), so one evaluation batch "
                f"must hold whole groups of {scored}, and this run evaluates {per_eval * processes} "
                f"at a time ({per_eval} per device × {processes} process(es)). Set trainer_args: "
                f"{{per_device_eval_batch_size: N}} with N × {processes} a multiple of {scored}. "
                f"Nothing was run."
            )
    whole = per_device * processes
    if generation is not None:
        if generation % whole == 0 and generation % group == 0:
            return None
        return (
            f"trainer_args.generation_batch_size is {generation}, and the answers one step samples "
            f"must be whole batches of {whole} ({per_device} per device × {processes} "
            f"process(es)) and whole groups of {group} (TRL's num_generations). Set it to a "
            f"multiple of {math.lcm(whole, group)}. Nothing was run."
        )
    steps, per = (
        (steps, "steps_per_generation")
        if steps is not None
        else (settings.gradient_accumulation_steps, "gradient accumulation steps")
    )
    batch = whole * steps
    if batch % group == 0:
        return None
    other = (
        f", or trainer_args: {{num_generations: N}} with N at least 2 that divides {batch}"
        if batch >= 2
        else ""
    )
    return (
        f"GRPO compares {group} answers to each prompt (TRL's num_generations), so the answers "
        f"one step samples must be a multiple of {group}, and this run samples {batch} "
        f"({per_device} per device × {processes} process(es) × {steps} {per}). Set "
        f"training.per_device_train_batch_size to {group}{other}. Nothing was run."
    )


def _name_by_snapshot(recipe: ApplianceRecipe, model: Any) -> None:
    """Name the model by its pinned snapshot (:func:`pinned_snapshot`), so that TRL's reloads
    by name load the pinned bytes.

    TRL reloads a GRPO policy by name twice: colocated vLLM is built on
    ``model.name_or_path`` with no revision (``trl/generation/vllm_generation.py:347-361``),
    and a full-weight run's reference, when ``beta`` is above 0, on
    ``config._name_or_path`` (``grpo_trainer.py:986-995``). For a Hub model transformers
    sets both to the repo id without its revision (``modeling_utils.py:4279``, ``:1339``),
    so each would load the Hub's ``main``, not the revision the recipe pins. The snapshot is
    the Hub cache's directory for that revision, where transformers already put the files it
    loaded (:data:`HF_WEIGHTS`, what vLLM and transformers load). Asked only where TRL reloads
    by name (server mode's vLLM loads the revision the launcher passes it). TRL reloads in its
    trainer's constructor, after PEFT has recorded the folder as the adapter's base
    (``grpo_trainer.py:460``, ``distillation_trainer.py:591``; peft 0.21.2
    ``mapping_func.py:139-142``), so once the trainer is built :func:`name_as_recipe` names the
    model and its adapter as the recipe does. transformers leaves the name out of a saved
    model's ``config.json`` (``configuration_utils.py:1058-1059``).
    """
    snapshot = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
    model.config.name_or_path = snapshot
    model.name_or_path = snapshot


def name_as_recipe(recipe: ApplianceRecipe, model: Any) -> None:
    """Name the built trainer's ``model`` as the recipe names it (on the actuator, trl and unsloth
    engines; the mlx engine builds no trainer and keeps no adapter): the name transformers gives a
    model loaded by the recipe's location (a Hub model's repository id
    without its revision, transformers 5.15.1 ``modeling_utils.py:4279``, ``:1339``; a local
    folder as written), set on the model, its config and every adapter PEFT holds on it. Called
    by ``appliance.build_trainer`` once the method's trainer exists.

    Two loads name the model by its pinned snapshot folder, so that the pinned bytes are the ones
    loaded: :func:`_name_by_snapshot`, for TRL's reloads by name, which are done once the trainer
    exists (TRL 1.14.2: colocated vLLM, ``generation/vllm_generation.py:287``, ``:347-361``, built
    at ``trainer/grpo_trainer.py:1080`` and ``trainer/distillation_trainer.py:827``; a
    full-weight reference, ``grpo_trainer.py:995``), and ``unsloth.load``, whose vLLM loads that
    folder in Unsloth's loader. PEFT records the model's name as the adapter's base where the
    adapter is applied (peft 0.21.2 ``mapping_func.py:139-142``) and writes it to
    ``adapter_config.json``, and the card it writes beside an adapter takes ``base_model:`` and a
    ``base_model:adapter:`` tag from the names set here (``peft_model.py:1697-1698``,
    ``:1731-1734``). So every adapter the run saves (its checkpoints, ``adapter/``, the sharded
    save's ``adapter_config.json``) names its base as the recipe does, never by a folder of the
    Hub cache. PEFT's save would read the name back to ask the Hub whether the vocabulary was
    resized (``utils/save_and_load.py:298-332``); every save the run makes is told to write no
    embedding layer whole instead (``appliance.build_trainer``)."""
    name, _ = hub_source(recipe.model)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.config.name_or_path = name
    base.name_or_path = name
    for adapter in getattr(model, "peft_config", {}).values():
        adapter.base_model_name_or_path = name
