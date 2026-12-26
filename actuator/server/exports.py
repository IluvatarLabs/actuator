# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What a finished job's model can be exported as, and how well the GGUF files it wrote compare."""

from __future__ import annotations

import itertools
import math
import platform
import re
import shlex
import shutil
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.actuators import quantize
from actuator.actuators._mlx_compress import is_mlx_stageable_qwen35_text
from actuator.actuators.export import inspect_artifact
from actuator.actuators.gguf_size import ModelLayout, load_layout
from actuator.audit.evidence import digest_problems
from actuator.audit.narrate import plain_gate_reason
from actuator.audit.report import read_pipeline_receipt
from actuator.compress._gguf_contracts import GGUF_BASE_MANIFEST
from actuator.doors.convert import CONVERT_BLOCK_SPEC
from actuator.recipes import hardware
from actuator.recipes.gguf_header import cached_file
from actuator.server.addons import ADDONS_BY_NAME, ready_beside
from actuator.server.jobs.guards import conversion_words, recipe_document
from actuator.server.jobs.kinds import command_words, option_argv
from actuator.server.summary import harness_artifact_info, part, pipeline_steps, read_json

QUANTIZED_FILE = "quantized.json"
RUN_GGUF = "export-gguf"
COMPARISON_STALE = (
    "The comparison with the full-size model no longer matches the files it was "
    "made from, so none of its figures are shown."
)
VLLM_SCHEMES = ("W4A16", "W8A8", "FP8_DYNAMIC", "FP8_BLOCK", "NVFP4")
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
_FIT = {
    "target_bytes": "target_vram_bytes",
    "total_bytes": "estimated_total_vram_bytes",
    "file_bytes": "estimated_file_bytes",
    "kv_bytes": "estimated_kv_bytes",
    "context": "context_length",
    "kv_quant": "kv_quant",
    "alloc_mode": "alloc_mode",
    "calibration_mode": "calibration_mode",
    "measured_kld": "measured_kld",
}
_NOT_COMPARED = {
    "reason": None,
    "files": [],
    "fit": None,
    "rows": None,
    "vocab_trimmed": False,
    "long_context_recall": None,
    "agent_verdict": None,
}


@dataclass
class _Format:
    """One way to export a model: what the app calls it, its size, and what it asks for."""

    id: str
    label: str
    size: int | None
    asks: dict[str, Any]


@lru_cache(maxsize=256)
def _digest(path: Path, _size: int, _changed_ns: int, _inode: int) -> str:
    return inspect_artifact(path, format_name="gguf").digest


def _is_recorded(path: Path, recorded: str | None) -> bool:
    try:
        now = path.stat()
        return recorded == _digest(path, now.st_size, now.st_mtime_ns, now.st_ino)
    except (OSError, RuntimeError):
        return False


def gguf_folders(report: Path) -> list[Path]:
    """Every folder where a pipeline may have left GGUF files, the newest step's first."""
    places: list[Path] = []
    steps = [(s, "artifact_path", "step_id", "steps") for s in pipeline_steps(report) or ()][::-1]
    stages = (read_pipeline_receipt(report) or {}).get("stages") or ()
    steps += [(s, "output_artifact", "stage_id", "") for s in reversed(stages)]
    for step, made, name, under in steps:
        places += [report / Path(str(step[made])).expanduser()] if step.get(made) else []
        places += [report / under / str(step[name]) / leaf for leaf in ("gguf", "")]
    places += [report / RUN_GGUF, report]
    folders = [(p if p.is_dir() else p.parent).resolve() for p in places]
    root = report.resolve()
    return [f for f in dict.fromkeys(folders) if f.is_dir() and f.is_relative_to(root)]


def _judged(record: Path, folder: Path, files: list[dict[str, Any]]) -> dict[str, Any] | None:
    """What a comparison found; None unless every file is still the one that was compared."""
    found = {} if digest_problems(record) else read_json(record)
    rows = {str(row.get("file")): row for row in found.get("files") or ()}
    if not rows or not all(
        Path(name).name == name and _is_recorded(folder / name, part(row, "artifact").get("digest"))
        for name, row in rows.items()
    ):
        return None
    told = [found, *rows.values()]
    fit = part(found, "allocation")
    scores = {name: {key: row.get(key) for key in _SCORES} for name, row in rows.items()}
    return {
        "state": "judged",
        "files": [{**file, **scores.get(file["file"], {})} for file in files],
        "fit": {name: fit.get(key) for name, key in _FIT.items()} if fit else None,
        "rows": found.get("rows"),
        "vocab_trimmed": bool(found.get("vocab_trim"))
        or any(record.get("kld_scope") == "reduced_vocabulary_only" for record in told),
        **{
            key: next((part(record, key) for record in told if part(record, key)), None)
            for key in ("long_context_recall", "agent_verdict")
        },
    }


def gguf_quality(folders: list[Path], *, trimmed: bool = False) -> dict[str, Any]:
    """How the GGUF files in the first of ``folders`` that holds any compare with the full model."""
    holding = [f for f in folders if any(f.glob("*.gguf"))]
    if not holding:
        return {"state": "none", **_NOT_COMPARED}
    compared = [f for f in folders if (f / QUANTIZED_FILE).is_file()]
    folder = next((f for f in holding if f in compared), holding[0])
    files = [
        {"file": p.name, "path": str(p), "size_bytes": p.stat().st_size}
        for p in sorted(folder.glob("*.gguf"))
        if p.is_file()
    ]
    answer = {**_NOT_COMPARED, "state": "not_judged", "files": files, "vocab_trimmed": trimmed}
    if not compared:
        return answer
    judged = folder if folder in compared else compared[0]
    if judged != folder and read_json(judged / QUANTIZED_FILE).get("runtime") != "gguf":
        return answer
    found = _judged(judged / QUANTIZED_FILE, folder, files)
    if found is None:
        return {**answer, "state": "unverified", "reason": COMPARISON_STALE}
    return {**answer, **found, "vocab_trimmed": trimmed or found["vocab_trimmed"]}


def held_back(report: Path) -> bool:
    """Whether the folder's receipt keeps its result from being exported; an unreadable one does."""
    path = report / "receipt.json"
    if not path.is_file():
        return False
    receipt = read_json(path)
    gate = part(receipt, "ship_gate")
    blocked = part(receipt, "export").get("blocked") or gate.get("blocks_export")
    return not receipt or bool(blocked) or gate.get("status") in ("blocked", "failed")


def _state(
    job: dict[str, Any],
    kept: tuple[Path, bool] | None,
    verified: dict[str, Any] | None,
    report: Path,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Whether a job's result can be exported, why not, and the agent harness it changed."""
    ended = job["ended"]
    if ended is None:
        return "no_model", "This run has not finished, so there is no model to export yet.", None
    if ended not in ("completed", "stopped"):
        return "no_model", f"This run ended without a model to export ({ended}).", None
    if kept and job["kind"] == "convert" and job["outcome"] != "passed":
        state = "unverified" if job["outcome"] == "unverified" else "blocked"
        why = conversion_words(job["outcome"], job.get("blocked_by"))
        return state, f"{why}, so it is not exported.", None
    beside = kept[0].parent / "receipt.json" if kept else report / "receipt.json"
    receipt = beside if beside.is_file() else report / "receipt.json"
    changed = "does not verify: files changed, so it is not exported."
    if receipt.is_file() and not (verified and verified["ok"]):
        return "unverified", f"This run's record {changed}", None
    harness = harness_artifact_info(
        report,
        verified_ok=verified["ok"] if verified else None,
        has_model=kept is not None,
        receipt_artifact_kind=job.get("artifact_kind"),
    )
    patch = harness is not None and harness["kind"] == "harness_patch"
    if harness is not None and not harness["verified"]:
        what = "harness patch" if patch else "bundle manifest"
        return "unverified", f"This run's {what} {changed}", harness
    gate = read_json(receipt)
    if kept and kept[1]:
        said = "This run's check held its export back; Export Anyway exports the model it scored."
        return "held", plain_gate_reason(gate) if gate else said, harness
    if kept:
        return "ready", None, harness
    if harness is None:
        return "no_model", "This run kept no model to export.", None
    if held_back(report):
        said = "This run's check held its harness patch back."
        return "held", plain_gate_reason(gate) if gate else said, harness
    said = "This run produced a verified harness bundle ready to inspect or copy."
    if patch:
        said = "This run refined the agent harness while keeping model weights frozen."
    return "ready", said, harness


def _not_mlx(folder: Path | None) -> bool:
    """Whether Apple's MLX cannot load this model: a conversion with its own attention layout."""
    config = read_json(folder / "config.json") if folder is not None else {}
    converted = config.get("model_type") == CONVERT_BLOCK_SPEC["output_model_type"]
    return converted and not is_mlx_stageable_qwen35_text(config)


def _base_folder(adapter: Path) -> Path | None:
    """Where the model an adapter was trained on is on this computer."""
    config = read_json(adapter / "adapter_config.json")
    name = str(config.get("base_model_name_or_path") or "")
    if not name or Path(name).expanduser().is_dir():
        return Path(name).expanduser() if name else None
    with suppress(OSError, ValueError):
        cached = cached_file(name, "config.json", config.get("revision") or None)
        return cached.parent if cached is not None else None
    return None


def _on_gguf(adapter: Path) -> bool:
    """Whether an adapter was trained on a packed GGUF, so nothing here can merge the two."""
    recipe = recipe_document(adapter.parent / "recipe.yaml") or {}
    config = read_json(adapter / "adapter_config.json")
    bases = (config.get("base_model_name_or_path"), recipe.get("model"))
    packed = any(str(base).lower().endswith(".gguf") for base in bases)
    return packed or bool(recipe.get("gguf_file")) or (adapter / GGUF_BASE_MANIFEST).is_file()


def _ollama_name(job: dict[str, Any], held: list[str]) -> str:
    """A name for the model in Ollama that it does not have yet."""
    taken = {quantize._ollama_key(name) for name in held}
    slug = re.sub(r"[^a-z0-9_.-]+", "-", (job.get("project") or "").lower()).strip("-._")
    number = job.get("run_number")
    if not slug or number is None:
        slug = "actuator"
        number = job["id"][:8]
    tails = itertools.chain((f"-{number}",), (f"-{number}-{n}" for n in itertools.count(2)))
    names = (f"{slug[: 80 - len(tail)].rstrip('-._')}{tail}" for tail in tails)
    return next(name for name in names if quantize._ollama_key(name) not in taken)


def _smallest_card() -> str:
    try:
        smallest = int(min(hardware.detect().gpu_memory_gib, default=0))
    except (OSError, ValueError, RuntimeError):
        smallest = 0
    return f"{smallest}GB" if smallest >= 4 else "8GB"


def _gguf_formats(
    model: Path, layout: ModelLayout | None, ollama: str | None
) -> tuple[list[_Format], list[_Format]]:

    first = {
        quantize.GGUF_DEFAULT: "Save the File, small",
        quantize.GGUF_DIRECT: "Save the File, full",
    }
    kinds = [*first, *(k for k in quantize.GGUF_TYPES if k not in (*first, "q3_k", "q4_k", "q5_k"))]
    sizes = layout.gguf_sizes(kinds, tokenizer=model) if layout else {}
    formats = [
        _Format(
            f"gguf-{kind}",
            first.get(kind, f"GGUF {kind.upper()}"),
            sizes.get(kind),
            {"gguf": True, "quant": kind},
        )
        for kind in kinds
    ]
    main = formats[:2]
    if ollama is not None:
        asks = {**main[0].asks, "ollama": ollama}
        main.insert(0, _Format("ollama", "Add to Ollama", main[0].size, asks))
    card = _smallest_card()
    asks = {
        "gguf": True,
        "target_vram": card,
        "imatrix": True,
        "calibration_mode": "assistant-dense",
    }
    fitted = _Format("gguf-dynamic", f"GGUF, sized to fit {card}", None, asks)
    return main, [fitted, *formats[2:]]


def _mlx_formats(layout: ModelLayout | None) -> Iterator[_Format]:
    count, weights = (layout.parameters if layout else None) or (None, None)

    def packed(name: str, label: str, bits: float, **asks: Any) -> _Format:
        size = None if count is None else math.ceil(count * bits / 8)
        return _Format(f"mlx-{name}", f"MLX, {label}", size, {"mlx": True, **asks})

    yield _Format("mlx", "MLX", weights, {"mlx": True})
    yield packed("4bit", "4-bit", 4.5, q_bits=4)
    yield packed("8bit", "8-bit", 8.5, q_bits=8)
    if find_spec("mlx_lm") is not None:
        mixed = {"q_mode": "affine", "quant_predicate": "mixed_4_6"}
        yield packed("mixed-4-6", "Mixed 4/6-bit", 5, **mixed)
        yield packed("mxfp4", "MXFP4", 4.25, q_mode="mxfp4", q_bits=4, q_group_size=32)


def _server_formats() -> Iterator[_Format]:
    if find_spec("torchao") is not None:
        for scheme in quantize.TORCHAO_SCHEMES:
            yield _Format(f"torchao-{scheme}", f"torchao {scheme}", None, {"torchao": scheme})
    if ready_beside(ADDONS_BY_NAME["vllm-export"]):
        for scheme in VLLM_SCHEMES:
            yield _Format(f"vllm-{scheme}", f"vLLM {scheme}", None, {"vllm": scheme})
        asks = {"vllm": "W4A16", "algorithm": "autoround"}
        yield _Format("vllm-autoround-w4a16", "vLLM AutoRound W4A16", None, asks)


def _formats(
    model: Path, job: dict[str, Any], report: Path, ollama: dict[str, Any]
) -> tuple[list[_Format], list[_Format], list[str]]:
    """What ``model`` can be exported as: first choices, the rest, and what to say about them."""
    alone = quantize.is_adapter(model)
    adapter = model if alone else model.parent / "adapter"
    asks = {"artifact": str(adapter), "lora_gguf": True, "lora_dtype": "q8_0"}
    lora = _Format("lora-gguf", "GGUF LoRA Adapter (llama.cpp --lora)", None, asks)
    loras = [lora] if (adapter / "adapter_config.json").is_file() else []
    on_gguf = alone and _on_gguf(adapter)
    main: list[_Format] = loras if on_gguf else []
    more: list[_Format] = []
    notes = []
    merges = not on_gguf and (not alone or quantize.merges_here())
    if merges:
        folder = _base_folder(model) if alone else model
        layout = load_layout(folder) if folder is not None else None
        if engine.tools_installed() or engine.tools_missing():
            name = _ollama_name(job, ollama["names"]) if ollama["installed"] else None
            main, more = _gguf_formats(model, layout, name)
        on_apple = (platform.system(), platform.machine()) == ("Darwin", "arm64")
        if on_apple and _not_mlx(folder):
            notes.append(
                "MLX is not offered for this model: its custom full-attention layer placement "
                "is not a fixed interval that Apple's MLX can load."
            )
        elif on_apple:
            more += _mlx_formats(layout)
        if alone:
            weights = layout.parameters[1] if layout and layout.parameters else None
            more.append(_Format("merged", "Hugging Face model, merged", weights, {"merged": True}))
        if main and not ollama["installed"]:
            notes.append(
                "Ollama is not installed here; the saved file opens in Ollama once installed, "
                "and in LM Studio."
            )
    if not on_gguf:
        more += loras
    recorded = any((f / "receipt.json").is_file() for f in (model.parent, report))
    if adapter.is_dir() and recorded:
        size = sum(p.stat().st_size for p in adapter.rglob("*") if p.is_file())
        more.append(_Format("adapter", "LoRA adapter", size, {"adapter": True}))
    if merges:
        more += _server_formats()
    if not main:
        notes.append(
            "Actuator does not fetch GGUF export tools on this platform yet "
            "(supported on Linux, Apple Silicon Macs, and Windows x64/arm64)."
            if merges
            else "This run kept an adapter on its base model; merging for Ollama or GGUF requires "
            "the Training Engine. The adapter itself can be exported here."
        )
    return main, more, notes


def export_options(
    job: dict[str, Any], *, kept: tuple[Path, bool] | None, verified: dict[str, Any] | None
) -> dict[str, Any]:
    installed = shutil.which("ollama") is not None
    ollama = {
        "installed": installed,
        "names": (quantize.ollama_listed() or []) if installed else [],
    }
    report = Path(job["report"])
    state, reason, harness = _state(job, kept, verified, report)
    model = kept[0] if kept and state in ("ready", "held") else None
    main, more, notes = _formats(model, job, report, ollama) if model else ([], [], [])

    def shown(entry: _Format) -> dict[str, Any]:
        request = {"kind": "export", "artifact": str(model), "project": job.get("project")}
        request |= entry.asks
        asked = {**request, "export_anyway": True} if state == "held" else request
        words = ["actuator", *command_words("export", asked), request["artifact"]]
        return {
            "id": entry.id,
            "label": entry.label,
            "request": request,
            "size_bytes": entry.size,
            "command": shlex.join([*words, *option_argv("export", asked)]),
        }

    return {
        "state": state,
        "reason": " ".join(filter(None, (reason, *notes))) or None,
        "main": [shown(entry) for entry in main],
        "more": [shown(entry) for entry in more],
        "ollama": ollama,
        "artifact_kind": harness["kind"] if harness else ("model" if model else None),
        "harness_artifact": harness,
    }
