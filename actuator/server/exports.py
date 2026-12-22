# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The ways a finished run's model can be exported here (``GET /v0/jobs/{id}/export/options``):
whether it may be (``ready``; ``held`` by its gate; ``blocked``, a conversion whose checks held
its model back, which offers no way out; ``unverified`` when its record does not verify;
``no_model``), the design's three ways out first (Add to Ollama, Save the File small and
full), then every other type ``actuator export`` writes on this machine, each with the request
that starts it and its size worked out from the model.

A GGUF file's size is worked out tensor by tensor, by llama.cpp's own rules for the type
(``server.gguf_size``), with the file's metadata. Any other size is the model's parameter count
(its safetensors headers) times the type's bits per weight: MLX's quantization takes mlx-lm's own
default, groups of 64 with a 16-bit scale and bias each (0.5 bits more per weight;
``mlx_lm/utils.py`` ``quantize_model``). torchao's and llm-compressor's schemes quantize only some
layers, which the count alone cannot tell, so their size is ``None``.

Once made, :func:`export_quality` reads how a GGUF export's files compare with the full-size model
(``quantized.json``, which ``actuator export`` writes, with its digest) and, for a file sized to
fit, the memory it was sized to (the allocation that record holds).
"""

from __future__ import annotations

import contextlib
import json
import math
import platform
import re
import shutil
import threading
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from actuator.server.gguf_size import load_layout, tensors, weight_totals

__all__ = ["export_command", "export_options", "export_quality", "parameters"]

QUANTIZED_FILE = "quantized.json"
"""What ``actuator export`` writes beside the GGUF files it judged (``eval.quantized.judge_export``),
with ``quantized.json.sha256`` beside it."""
QUANTIZED_SCHEMA = "actuator.quantized/v1"
MASK_SCHEMA = "actuator.allocation/v1"
RUN_GGUF = "export-gguf"
"""Where a recipe's own GGUF export goes inside its run (``recipes.pipeline._maybe_export_recipe_gguf``)."""
_SCORES = (
    "type",
    "kld_mean",
    "delta_ppl",
    "top_token_agreement",
    "rows",
    "prompt_tokens_per_second",
    "generated_tokens_per_second",
    "long_context_recall",
    "agent_verdict",
)
"""Each judged file's figures, as ``quantized.json`` names them."""
_digests: dict[tuple[Any, ...], str] = {}
_digests_lock = threading.Lock()

_ALIASES = ("q3_k", "q4_k", "q5_k")
"""Names ``llama-quantize`` takes for another listed type (``quantize.GGUF_NOTES``)."""
_MLX_GROUP_BITS = 32 / 64
"""mlx-lm's affine quantization: a 16-bit scale and bias for each group of 64 weights."""
VLLM_SCHEMES = ("W4A16", "W8A8", "FP8_DYNAMIC", "FP8_BLOCK", "NVFP4")
"""The llm-compressor schemes ``actuator export --vllm``'s help names, offered where its
environment is installed (``quantize.vllm`` runs its Python, ``llmcompressor.python``)."""


def _dynamic_vram_target() -> str:
    """Target VRAM budget offered for dynamic GGUF export (detected GPU memory, else ``8GB``)."""
    from actuator.recipes import hardware

    try:
        machine = hardware.detect()
    except Exception:  # noqa: BLE001
        return "8GB"
    if machine.gpu_memory_gib:
        smallest = int(min(machine.gpu_memory_gib))
        if smallest >= 4:
            return f"{smallest}GB"
    return "8GB"


def parameters(model: Path) -> tuple[int, int] | None:
    """``(parameters, bytes)`` of the weights in ``model``'s safetensors files, read from their
    headers (``gguf_size.tensors``); ``None`` where there are none or one cannot be read."""
    return weight_totals(tensors(model))


def _bytes(count: int | None, bits: float) -> int | None:
    return None if count is None else math.ceil(count * bits / 8)


def _ollama_name(project: str | None, number: int | None, job_id: str, held: list[str]) -> str:
    """The name Add to Ollama offers for one run, a name ``ollama create`` takes
    (``quantize._OLLAMA_NAME``'s rule): the project's name and the run's number, which it was
    given when it was created and keeps (``run_number``: ``sample-3``), so no two runs of a
    project are offered one name and a removed run's name never passes to another;
    ``actuator-`` and the job id's first 8 characters where the project's name has no letter or
    digit Ollama takes, or the job has no number. Never a name Ollama already has (``held``,
    compared as Ollama compares names, ``quantize._ollama_key``): then the next free number
    after it (``sample-3-2``)."""
    from actuator.actuators.quantize import _ollama_key

    taken = {_ollama_key(name) for name in held}
    slug = re.sub(r"[^a-z0-9_.-]+", "-", (project or "").lower()).strip("-._")
    again = 1
    while True:
        suffix = (f"-{number}" if number is not None else "") + (f"-{again}" if again > 1 else "")
        if slug and number is not None:
            name = f"{slug[: 80 - len(suffix)].rstrip('-._')}{suffix}"
        else:
            name = f"actuator-{job_id[:8]}" + (f"-{again}" if again > 1 else "")
        if _ollama_key(name) not in taken:
            return name
        again += 1


def _tools_not_fetched() -> str:
    """Why adding to Ollama and saving the one file are not offered on this computer: Actuator
    fetches llama.cpp's export tools only where it pins a build (``_gguf_tools.tools_published``:
    Linux x86_64/arm64, Apple Silicon Macs, and Windows x64/arm64)."""
    return (
        "Actuator does not fetch the export tools on this computer yet (it does on Linux, "
        "Apple Silicon Macs, and Windows x64/arm64), so adding to Ollama and saving the one "
        "file are not offered here."
    )


def _not_mlx(folder: Path | None) -> bool:
    """Whether ``folder`` holds a converted ``qwen3_5_text`` model whose custom full-attention
    layer placement is not a fixed interval that ``mlx-lm`` can load (fixed-interval conversions
    are staged to ``qwen3_5`` and offered for MLX export)."""
    from actuator.actuators._mlx_compress import is_mlx_stageable_qwen35_text
    from actuator.doors.convert import CONVERT_BLOCK_SPEC

    if folder is None:
        return False
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(config, dict)
        and config.get("model_type") == CONVERT_BLOCK_SPEC["output_model_type"]
        and not is_mlx_stageable_qwen35_text(config)
    )


def _gguf_here() -> bool:
    from actuator import engine

    return engine.tools_installed() or engine.tools_missing()


def export_command(request: dict[str, Any]) -> str:
    """The ``actuator export`` line an export job of ``request`` runs (``jobs.command_words``,
    the model, ``jobs.option_argv``), but its ``--out``, which the job is given when it starts."""
    import shlex

    from actuator.server.jobs import command_words, option_argv

    words = ["actuator", *command_words("export", request), str(request["artifact"])]
    return shlex.join([*words, *option_argv("export", request)])


def _file_digest(path: Path) -> str | None:
    """``path``'s name-and-byte identity as ``actuator export`` recorded it
    (``actuators.export.inspect_artifact``), worked out once for each state of the file (its
    size, time and inode); ``None`` where it cannot be read."""
    try:
        found = path.stat()
    except OSError:
        return None
    key = (str(path), found.st_size, found.st_mtime_ns, found.st_ino)
    with _digests_lock:
        known = _digests.get(key)
    if known is not None:
        return known
    from actuator.actuators.export import ExportRefused, inspect_artifact

    try:
        digest = inspect_artifact(path, format_name="gguf").digest
    except (OSError, ExportRefused):  # gone, or unreadable, since it was listed
        return None
    with _digests_lock:
        _digests[key] = digest
    return digest


def _fit_record(allocation: Any) -> dict[str, Any] | None:
    """The memory a file sized to fit was made for, from its allocation: ``target_bytes`` (the
    memory asked for), ``total_bytes`` (what the file, its conversations and llama.cpp's working
    memory come to, as worked out before it was written), ``file_bytes``, ``kv_bytes`` (the
    conversations'), ``context``, ``kv_quant``, ``alloc_mode``, ``calibration_mode`` and
    ``measured_kld``; ``None`` where there is none."""
    if not isinstance(allocation, dict):
        return None
    is_mask = allocation.get("schema") == MASK_SCHEMA
    is_plan = "total_vram_bytes" in allocation or "total_model_bytes" in allocation
    if not is_mask and not is_plan:
        return None

    def number(*keys: str) -> int | None:
        for key in keys:
            value = allocation.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        return None

    def text(*keys: str) -> str | None:
        for key in keys:
            value = allocation.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    measured: Any = allocation.get("measured_kld")
    if not (isinstance(measured, (int, float)) and not isinstance(measured, bool)):
        measured = allocation.get("selected_kld_mean")
    if not (isinstance(measured, (int, float)) and not isinstance(measured, bool)):
        measured = None

    return {
        "target_bytes": number("target_vram_bytes"),
        "total_bytes": number("estimated_total_vram_bytes", "total_vram_bytes"),
        "file_bytes": number("estimated_file_bytes", "total_model_bytes"),
        "kv_bytes": number("estimated_kv_bytes", "kv_bytes"),
        "context": number("context_length", "context"),
        "kv_quant": text("kv_quant"),
        "alloc_mode": text("alloc_mode"),
        "calibration_mode": text("calibration_mode"),
        "measured_kld": measured,
    }


def _verified_section(document: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    """Return a non-empty structured section (such as ``long_context_recall`` or
    ``agent_verdict``) from a verified ``quantized.json`` document or its first judged file
    entry; ``None`` when absent."""
    if document is None:
        return None
    top = document.get(key)
    if isinstance(top, dict) and top:
        return dict(top)
    for entry in document.get("files") or ():
        if isinstance(entry, dict):
            nested = entry.get(key)
            if isinstance(nested, dict) and nested:
                return dict(nested)
    return None


def export_quality(folder: Path | None, *, trimmed: bool = False) -> dict[str, Any]:
    """``GET /v0/jobs/{id}/quality`` for the GGUF files in ``folder`` (an export's own folder, or a
    recipe run's ``export-gguf``): ``{"state", "reason", "files", "fit", "rows", "vocab_trimmed",
    "long_context_recall", "agent_verdict"}``.

    ``state`` is ``judged`` (``quantized.json`` is there, its digest holds, and every file it
    judged is there with the bytes it judged); ``not_judged`` (no comparison was written: the run
    held back too little text, it was skipped, or the export was not of a run); ``unverified``
    (the comparison's record, or a file it judged, changed after it was written: no figure is
    given); ``none`` (no GGUF file here). ``files`` is each GGUF file, ``{"file", "path",
    "size_bytes"}``, with the comparison's own figures where judged (``type``, ``kld_mean``,
    ``delta_ppl``, ``top_token_agreement``, ``rows``, ``prompt_tokens_per_second``,
    ``generated_tokens_per_second``, ``long_context_recall``, ``agent_verdict``, each ``null``
    where it was not measured). ``fit`` is the memory a file sized to fit was made for
    (:func:`_fit_record`), from the judged record's allocation, which its digest seals; ``null``
    for any other file, and wherever no comparison was written (``allocation-mask.json`` beside
    the files carries no digest, so its figures are not shown as the file's). ``rows`` is how many
    held-back examples it was compared on. ``vocab_trimmed`` is ``true`` when vocabulary trimming
    (``--trim-vocab``) was applied, so removed words cannot be generated on unrelated topics and
    any comparison covers only the kept vocabulary. ``long_context_recall`` (per-length recall and
    throughput) and ``agent_verdict`` (tool-call JSON validity and paired environment McNemar
    results) are populated from the verified ``quantized.json`` when present, else ``null``."""
    from actuator.audit.evidence import digest_problems

    found = sorted(folder.glob("*.gguf")) if folder is not None and folder.is_dir() else []
    listed = []
    for path in found:
        with contextlib.suppress(OSError):
            listed.append({"file": path.name, "path": str(path), "size_bytes": path.stat().st_size})
    if not listed:
        return {
            "state": "none",
            "reason": None,
            "files": [],
            "fit": None,
            "rows": None,
            "vocab_trimmed": False,
            "long_context_recall": None,
            "agent_verdict": None,
        }
    assert folder is not None
    judged = folder / QUANTIZED_FILE
    document: dict[str, Any] | None = None
    if judged.is_file():
        unverified = {
            "state": "unverified",
            "reason": (
                "The comparison with the full-size model no longer matches the files it was "
                "made from, so none of its figures are shown."
            ),
            "files": listed,
            "fit": None,
            "rows": None,
            "vocab_trimmed": bool(trimmed),
            "long_context_recall": None,
            "agent_verdict": None,
        }
        try:
            problems = digest_problems(judged)
            read = json.loads(judged.read_text(encoding="utf-8")) if not problems else None
        except (OSError, ValueError):
            return unverified
        if not isinstance(read, dict) or read.get("schema") != QUANTIZED_SCHEMA:
            return unverified
        scores = {}
        for entry in read.get("files") or []:
            name = entry.get("file") if isinstance(entry, dict) else None
            artifact = entry.get("artifact") if isinstance(entry, dict) else None
            recorded = artifact.get("digest") if isinstance(artifact, dict) else None
            # A file beside the record and nothing else: no folder, no "..", no other kind of file.
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".gguf")
                or not (folder / name).is_file()
                or not isinstance(recorded, str)
            ):
                return unverified
            if _file_digest(folder / name) != recorded:
                return unverified
            scores[name] = {key: entry.get(key) for key in _SCORES}
        if not scores:
            return unverified
        document = read
        for item in listed:
            item.update(scores.get(item["file"], {}))
    allocation = document.get("allocation") if document is not None else None
    rows = document.get("rows") if document is not None else None
    ref = document.get("reference") if document is not None else None
    ref_made = ref.get("made") if isinstance(ref, dict) else None
    vocab_trim_block = document.get("vocab_trim") if document is not None else None
    top_reduced = document is not None and document.get("kld_scope") == "reduced_vocabulary_only"
    files_trimmed = document is not None and any(
        isinstance(entry, dict) and entry.get("kld_scope") == "reduced_vocabulary_only"
        for entry in (document.get("files") or [])
    )
    doc_trimmed = bool(
        vocab_trim_block
        or top_reduced
        or files_trimmed
        or (isinstance(ref_made, str) and "trimmed" in ref_made.lower())
    )
    return {
        "state": "judged" if document is not None else "not_judged",
        "reason": None,
        "files": listed,
        "fit": _fit_record(allocation),
        "rows": rows if isinstance(rows, int) and not isinstance(rows, bool) else None,
        "vocab_trimmed": bool(trimmed or doc_trimmed),
        "long_context_recall": _verified_section(document, "long_context_recall"),
        "agent_verdict": _verified_section(document, "agent_verdict"),
    }


def _is_gguf_base(model: Path, adapter: Path, job: dict[str, Any]) -> bool:
    """Whether ``model``/``adapter`` was trained on a packed ``.gguf`` base model (so there is no
    16-bit base checkpoint to merge into, and direct ``lora-gguf`` is the primary export)."""
    from actuator.compress._gguf_contracts import GGUF_BASE_MANIFEST

    for candidate in (adapter, model):
        if (candidate / GGUF_BASE_MANIFEST).is_file():
            return True
    try:
        cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        base_name = str(cfg.get("base_model_name_or_path") or "").strip().lower()
        if base_name.endswith(".gguf"):
            return True
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    req = job.get("request")
    if isinstance(req, dict):
        if isinstance(req.get("gguf_file"), str) and req["gguf_file"].strip():
            return True
        req_model = str(req.get("model") or "").strip().lower()
        if req_model.endswith(".gguf"):
            return True
    recipe_path = model.parent / "recipe.yaml"
    if recipe_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            import yaml

            doc = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                if isinstance(doc.get("gguf_file"), str) and doc["gguf_file"].strip():
                    return True
                if str(doc.get("model") or "").strip().lower().endswith(".gguf"):
                    return True
    return False


def _base_folder(adapter: Path) -> Path | None:
    """The folder of the model a LoRA adapter goes onto (its configuration's
    ``base_model_name_or_path``: a folder, or a Hub model in this computer's Hugging Face cache),
    whose weights its export merges and writes; ``None`` where that is not on this computer."""
    try:
        base = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        name = str(base["base_model_name_or_path"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if Path(name).expanduser().is_dir():
        return Path(name).expanduser()
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        rev = base.get("revision")
        cached = try_to_load_from_cache(
            name, "config.json", revision=str(rev) if isinstance(rev, str) and rev else None
        )
    except Exception:  # noqa: BLE001 - a name the cache cannot read has no size here
        return None
    return Path(cached).parent if isinstance(cached, str) else None


def ship_gate_blocks_export(report: Path) -> bool:
    """Return True when ``<report>/receipt.json`` records a blocking ship-gate or blocked export.

    Advisory regressions (``status == "regressed"`` with ``blocks_export == False``) allow
    export and archive download; strict or explicitly blocked gates refuse.
    """
    receipt_path = report / "receipt.json"
    if not receipt_path.is_file():
        return False
    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(doc, dict):
        return True
    export_sec = doc.get("export")
    if isinstance(export_sec, dict) and export_sec.get("blocked") is True:
        return True
    gate = doc.get("ship_gate")
    if isinstance(gate, dict):
        blocks = gate.get("blocks_export")
        if blocks is True:
            return True
        status = str(gate.get("status") or "").strip().lower()
        if status in ("blocked", "failed"):
            return True
        if blocks is None and status == "regressed":
            return True
    return False


def _public_harness_artifact(info: dict[str, Any]) -> dict[str, Any]:
    """Return client-facing harness/bundle metadata including verification and archive-seal state."""
    verified_flag = bool(info.get("verified", True))
    return {
        **info,
        "verified": verified_flag,
        "archive_sealed": bool(info.get("archive_sealed", verified_flag)),
        "integrity_problems": [
            str(p) for p in (info.get("integrity_problems") or ()) if isinstance(p, str)
        ],
    }


def export_options(
    job: dict[str, Any],
    *,
    kept: tuple[Path, bool] | None,
    verified: dict[str, Any] | None,
) -> dict[str, Any]:
    """``GET /v0/jobs/{id}/export/options`` for ``job`` (its summary, ``server.summary``):
    ``kept`` is the model it kept and whether its gate held it back (``JobStore.run_model``),
    ``verified`` the check of the record beside that model (its run's), ``None`` where it has
    none. Also recognizes frozen-weight ``harness_patch`` and co-optimization ``bundle``
    artifacts so Studio displays their diff and bundle export cleanly instead of ``no_model``.
    The name Add to Ollama offers carries the run's number in its project (its summary's
    ``run_number``, :func:`_ollama_name`). ``ollama`` says whether Ollama is installed here and the
    models it already has (``quantize.ollama_listed``; none where it is not installed or does
    not answer). A LoRA adapter kept alone is offered as itself and, where the training engine is
    installed to merge it onto the model it started from (``quantize.merges_here``,
    ``quantize.merged``), as every other way out, the merged 16-bit Hugging Face model
    (``--merged``) among them."""
    from actuator.actuators.quantize import is_adapter, merges_here, ollama_listed
    from actuator.server.summary import harness_artifact_info

    ollama = shutil.which("ollama") is not None
    listed = {"installed": ollama, "names": (ollama_listed() or []) if ollama else []}
    report = (
        Path(job["report"])
        if job.get("report")
        else (kept[0].parent if kept is not None else Path())
    )
    state = "ready"
    reason = None
    model = None
    artifact_kind: str | None = None
    harness_artifact: dict[str, Any] | None = None
    ended = job.get("ended")
    if ended not in ("completed", "stopped"):
        state = "no_model"
        reason = (
            "This run has not finished, so there is no model to export yet."
            if ended is None
            else f"This run ended without a model to export ({ended})."
        )
    elif kept is not None and job.get("kind") == "convert" and job.get("outcome") == "unverified":
        state = "unverified"
        reason = (
            "This conversion's record does not verify: files it rests on changed after the run "
            "wrote them, so it is not exported."
        )
    elif kept is not None and job.get("kind") == "convert" and job.get("outcome") != "passed":
        # A conversion's checks are the gate, and none can be passed over here. Its checks are
        # named as its result page names them (the app's words for `blocked_by`).
        names = {
            "chat": "the chat check",
            "long_context": "the long-text check",
            "verdict": "the comparison with the original",
        }
        which = [names.get(b, b) for b in job.get("blocked_by") or []]
        state = "blocked"
        named = (
            ", ".join(which[:-1]) + " and " + which[-1] if len(which) > 2 else " and ".join(which)
        )
        reason = (
            f"{named[:1].upper()}{named[1:]} held this model back, so it is not exported."
            if which
            else "This conversion's checks did not all pass, so its model is not exported."
        )
    else:
        receipt_path = (
            kept[0].parent / "receipt.json"
            if kept is not None and (kept[0].parent / "receipt.json").is_file()
            else report / "receipt.json"
        )
        receipt_unverified = receipt_path.is_file() and (verified is None or not verified.get("ok"))
        h_info = harness_artifact_info(
            report,
            verified_ok=False if receipt_unverified else (verified.get("ok") if verified else None),
            has_model=kept is not None,
            receipt_artifact_kind=job.get("artifact_kind"),
        )
        if receipt_unverified:
            state = "unverified"
            model = None
            reason = (
                "This run's record does not verify: files it rests on changed after the run "
                "wrote them, so it is not exported."
            )
        elif h_info is not None and h_info.get("verified") is False:
            state = "unverified"
            model = None
            artifact_kind = h_info["kind"]
            harness_artifact = _public_harness_artifact(h_info)
            reason = (
                "This run's harness patch does not verify: files it rests on changed or lack "
                "recorded SHA-256 digests, so it is not exported."
                if artifact_kind == "harness_patch"
                else "This run's bundle manifest does not verify: files it rests on changed after "
                "the run wrote them, so it is not exported."
            )
        elif kept is None and h_info is not None:
            harness_artifact = _public_harness_artifact(h_info)
            artifact_kind = h_info["kind"]
            held_patch = ship_gate_blocks_export(report)
            if held_patch:
                from actuator.audit.narrate import plain_gate_reason

                state = "held"
                reason = "This run's check held its harness patch back."
                with contextlib.suppress(OSError, ValueError, AttributeError):
                    reason = plain_gate_reason(json.loads(receipt_path.read_text(encoding="utf-8")))
            else:
                state = "ready"
                reason = (
                    "This run refined the agent harness while keeping model weights frozen. "
                    "Inspect the patch diff below or open its folder."
                    if artifact_kind == "harness_patch"
                    else "This run produced a verified harness bundle ready to inspect or copy."
                )
        elif kept is None:
            state = "no_model"
            reason = "This run kept no model to export."
        else:
            model, held = kept
            if h_info is not None:
                harness_artifact = _public_harness_artifact(h_info)
                artifact_kind = h_info["kind"]
            else:
                artifact_kind = "model"
            if held:
                from actuator.audit.narrate import plain_gate_reason

                state = "held"
                reason = (
                    "This run's check held its export back; Export Anyway exports the model "
                    "it scored."
                )
                with contextlib.suppress(OSError, ValueError, AttributeError):
                    # What the check found and what it means for exporting, in plain words.
                    reason = plain_gate_reason(json.loads(receipt_path.read_text(encoding="utf-8")))

    main: list[dict[str, Any]] = []
    more: list[dict[str, Any]] = []
    if model is not None and state in ("ready", "held"):
        adapter_alone = is_adapter(model)
        # The weights the export writes: the model's own, or an adapter's original's, onto which
        # it is merged (with the run's tokenizer, which the adapter's folder holds).
        folder = _base_folder(model) if adapter_alone else model
        layout = load_layout(folder) if folder is not None else None
        found = None if layout is None else layout.parameters
        count, weights = (None, None) if found is None else found
        base = {"kind": "export", "artifact": str(model), "project": job.get("project")}

        def entry(ident: str, label: str, size: int | None, **fields: Any) -> dict[str, Any]:
            request = {**base, **fields}
            # On a held run the line shown is the one Export Anyway runs, which the request
            # leaves to the person's choice (export_anyway is sent only then).
            shown = {**request, "export_anyway": True} if state == "held" else request
            return {
                "id": ident,
                "label": label,
                "request": request,
                "size_bytes": size,
                "command": export_command(shown),
            }

        adapter = model if adapter_alone else model.parent / "adapter"
        has_adapter = adapter_alone or (
            adapter.is_dir() and (adapter / "adapter_config.json").is_file()
        )
        gguf_base = adapter_alone and _is_gguf_base(model, adapter, job)
        if adapter.is_dir() and (
            (model.parent / "receipt.json").is_file() or (report / "receipt.json").is_file()
        ):
            kept_bytes = sum(path.stat().st_size for path in adapter.rglob("*") if path.is_file())
        else:
            kept_bytes = None
        lora_gguf_entry = (
            entry(
                "lora-gguf",
                "GGUF LoRA Adapter (llama.cpp --lora)",
                None,
                artifact=str(adapter),
                lora_gguf=True,
                lora_dtype="q8_0",
            )
            if has_adapter
            else None
        )
        # Every way out but the adapter / direct GGUF LoRA merges an adapter kept alone first,
        # which takes a 16-bit base and the training engine. Runs trained on a packed .gguf base
        # have no 16-bit base to merge into, so GGUF LoRA Adapter is promoted as the primary export.
        mergeable = False if gguf_base else (not adapter_alone or merges_here())
        if gguf_base and lora_gguf_entry is not None:
            main.append(lora_gguf_entry)
        if mergeable and _gguf_here():
            from actuator.actuators.quantize import GGUF_DEFAULT, GGUF_DIRECT, GGUF_TYPES

            other_kinds = [
                kind for kind in GGUF_TYPES if kind not in (GGUF_DEFAULT, GGUF_DIRECT, *_ALIASES)
            ]
            gguf_sizes_map = (
                layout.gguf_sizes((GGUF_DEFAULT, GGUF_DIRECT, *other_kinds), tokenizer=model)
                if layout is not None
                else {}
            )
            small = gguf_sizes_map.get(GGUF_DEFAULT)
            # Adding to Ollama is offered only where Ollama is installed (the reason says so).
            main += (
                [
                    entry(
                        "ollama",
                        "Add to Ollama",
                        small,
                        gguf=True,
                        quant=GGUF_DEFAULT,
                        ollama=_ollama_name(
                            job.get("project"), job.get("run_number"), job["id"], listed["names"]
                        ),
                    ),
                ]
                if ollama
                else []
            )
            main += [
                entry(
                    f"gguf-{GGUF_DEFAULT}",
                    "Save the File, small",
                    small,
                    gguf=True,
                    quant=GGUF_DEFAULT,
                ),
                entry(
                    f"gguf-{GGUF_DIRECT}",
                    "Save the File, full",
                    gguf_sizes_map.get(GGUF_DIRECT),
                    gguf=True,
                    quant=GGUF_DIRECT,
                ),
            ]
            target_vram = _dynamic_vram_target()
            more.append(
                entry(
                    "gguf-dynamic",
                    f"GGUF, sized to fit {target_vram}",
                    None,
                    gguf=True,
                    target_vram=target_vram,
                    imatrix=True,
                    calibration_mode="assistant-dense",
                )
            )
            more += [
                entry(
                    f"gguf-{kind}",
                    f"GGUF {kind.upper()}",
                    gguf_sizes_map.get(kind),
                    gguf=True,
                    quant=kind,
                )
                for kind in other_kinds
            ]
        mlx_here = mergeable and platform.system() == "Darwin" and platform.machine() == "arm64"
        if mlx_here and _not_mlx(folder):
            why = (
                "MLX is not offered for this model: its custom full-attention layer placement "
                "is not a fixed interval that Apple's MLX can load."
            )
            reason = why if reason is None else f"{reason} {why}"
        elif mlx_here:
            more += [
                entry("mlx", "MLX", weights, mlx=True),
                entry(
                    "mlx-4bit", "MLX, 4-bit", _bytes(count, 4 + _MLX_GROUP_BITS), mlx=True, q_bits=4
                ),
                entry(
                    "mlx-8bit", "MLX, 8-bit", _bytes(count, 8 + _MLX_GROUP_BITS), mlx=True, q_bits=8
                ),
            ]
            if find_spec("mlx_lm") is not None:
                more += [
                    entry(
                        "mlx-mixed-4-6",
                        "MLX, Mixed 4/6-bit",
                        _bytes(count, 4.5 + _MLX_GROUP_BITS),
                        mlx=True,
                        q_mode="affine",
                        quant_predicate="mixed_4_6",
                    ),
                    entry(
                        "mlx-mxfp4",
                        "MLX, MXFP4",
                        _bytes(count, 4 + 8 / 32),
                        mlx=True,
                        q_mode="mxfp4",
                        q_bits=4,
                        q_group_size=32,
                    ),
                ]
        if adapter_alone and mergeable:
            # A whole model kept is already the Hugging Face model; an adapter kept alone becomes
            # one merged onto its original, in the original's own precision.
            more.append(entry("merged", "Hugging Face model, merged", weights, merged=True))
        if not gguf_base and lora_gguf_entry is not None:
            more.append(lora_gguf_entry)
        if kept_bytes is not None:
            more.append(entry("adapter", "LoRA adapter", kept_bytes, adapter=True))
        if mergeable and find_spec("torchao") is not None:
            from actuator.actuators.quantize import TORCHAO_SCHEMES

            more += [
                entry(f"torchao-{scheme}", f"torchao {scheme}", None, torchao=scheme)
                for scheme in TORCHAO_SCHEMES
            ]
        from actuator.server.addons import ADDONS_BY_NAME, ready_beside

        if mergeable and ready_beside(ADDONS_BY_NAME["vllm-export"]):
            more += [
                entry(f"vllm-{scheme}", f"vLLM {scheme}", None, vllm=scheme)
                for scheme in VLLM_SCHEMES
            ]
            more.append(
                entry(
                    "vllm-autoround-w4a16",
                    "vLLM AutoRound W4A16",
                    None,
                    vllm="W4A16",
                    algorithm="autoround",
                )
            )
        if main and mergeable and _gguf_here() and not ollama:
            why = (
                "Ollama is not installed on this computer, so the model cannot be added to it "
                "here; the saved file opens in Ollama once it is installed, and in LM Studio."
            )
            reason = why if reason is None else f"{reason} {why}"
        if not main:
            # The design's ways out are not offered here: why, in one sentence, after the gate's
            # on a held run.
            why = (
                "This run kept what training changed as an adapter on the model it started from, "
                "and making one model of the two, which Ollama and the other formats need, takes "
                "the Training Engine, which is not installed on this computer yet. The adapter "
                "itself can be exported here."
                if not mergeable
                else _tools_not_fetched()
            )
            reason = why if reason is None else f"{reason} {why}"
    return {
        "state": state,
        "reason": reason,
        "main": main,
        "more": more,
        "ollama": listed,
        "artifact_kind": artifact_kind,
        "harness_artifact": harness_artifact,
    }
