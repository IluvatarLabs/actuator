"""``actuator doctor`` and backend/hardware readiness checks."""

from __future__ import annotations

import contextlib
import importlib.metadata
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from actuator import engine, version as own
from actuator.actuators._gguf_tools import locate_tools
from actuator.adapters.embed import refuse_unavailable_embed
from actuator.adapters.mlx import mlx_missing, mlx_unavailable
from actuator.adapters.specialist import refuse_unavailable_specialist
from actuator.adapters.trl.unsloth import (
    REPAIR,
    environment_problem,
    installed_version,
    unsloth_unavailable as _unsloth_problem,
)
from actuator.cli._render import show
from actuator.engine import refusal
from actuator.errors import ActuatorRefusal
from actuator.eval.providers import detect_local_clis
from actuator.harness.contracts import container_runs_refusal, container_runtime_refusal
from actuator.recipes import hardware, named
from actuator.recipes.schema import HEADS, flags

logger = logging.getLogger(__name__)
PROCESSOR_NOTE = (
    "Training runs on the processor: Actuator found no supported GPU it can train on. It works "
    "but is slow, and it is not recommended for more than the built-in sample or the smallest "
    "model; for real training, use a computer with an NVIDIA graphics card, an Apple silicon Mac, "
    "or another supported GPU."
)
_MAC_PROCESSOR_NOTE = (
    "On this Mac this recipe runs on the processor, not the Mac's graphics, because it names no "
    "device. It works but is slow, and it is not recommended for more than the built-in sample or "
    "the smallest model. To use the Mac's graphics, add `device: mps` and `dtype: float32` under "
    "`training:`, or use the Mac's own engine (`engine: mlx`) where the recipe allows it; "
    "`actuator train` chooses one of these by itself."
)
_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
    "huggingface_hub",
    "bitsandbytes",
    "liger-kernel",
    "vllm",
    "unsloth",
    "torchao",
    "mlx",
    "mlx-lm",
    "mlx-lm-lora",
    "lm-eval",
    "mergekit",
    "markitdown",
    "trackio",
    "fastapi",
    "uvicorn",
)
_FIT_WORDS = {
    "fits": "fits",
    "fits_low_memory": "fits with --low-memory",
    "too_big": "too big for this computer",
    "not_checked": "fit not checked",
}
_TOLD = (
    "actuator",
    "python",
    "platform",
    "device",
    "agent_tasks",
    "agent_tasks_runtime",
    "gpus",
    "packages",
    "engines",
    "tools",
    "hugging_face",
    "telemetry",
    "local_clis",
    "disk",
    "models_for_this_computer",
)


def unsloth_unavailable() -> str | None:
    if engine.machine() != "cuda":
        return (
            "it trains on an NVIDIA GPU, and this computer has none; use training.engine: actuator"
        )
    missing = engine.trl_missing("trl")
    return f"{missing}; then {REPAIR}" if missing else _unsloth_problem()


def processor_note(recipe: Any) -> list[str]:
    s = recipe.trainer_settings
    if s.engine in ("mlx", "unsloth") or s.device in ("mps", "cuda", "xpu"):
        return []
    kind = hardware.detect().kind
    if kind == "cpu":
        return [] if hardware.other_gpu_accelerator() else [PROCESSOR_NOTE]
    return [_MAC_PROCESSOR_NOTE] if kind == "mps" and s.device is None else []


@contextlib.contextmanager
def nothing_written() -> Iterator[None]:
    try:
        yield
    except ActuatorRefusal as exc:
        exc.args = (str(exc).replace("Nothing was run.", "Nothing was written."),)
        raise


def refuse_unavailable(recipe: Any, *, runs: bool = True, read_hub: bool = True) -> None:
    """Refuse a recipe this computer cannot run, naming the presets/flags responsible."""
    try:
        kind = recipe.transform.kind
        named_engine = recipe.trainer_settings.engine
        if kind in ("embed", "rerank"):
            if runs:
                refuse_unavailable_embed(recipe)
            return
        if kind in HEADS:
            if runs:
                refuse_unavailable_specialist(recipe)
            return
        if named_engine == "mlx":
            problem = mlx_unavailable(recipe, read_hub=read_hub)
            if problem:
                raise mlx_missing(recipe) or ActuatorRefusal(problem)
        if engine.trl_missing():
            if named_engine == "mlx" or not runs:
                return
            raise refusal(named_engine)
        from actuator.adapters.trl.appliance import refuse_unavailable as refuse_trl

        refuse_trl(recipe, read_hub=read_hub)
    except ActuatorRefusal as exc:
        text = str(exc)
        composed = recipe.named_recipes
        presets, typed = (composed.names, composed.overrides) if composed else ((), {})
        asked = [
            f"named recipe {n} (--{n})" for n in presets if any(k in text for k in named.read(n))
        ] + [flags.flagged()[k].flag for k in typed if k in text and k in flags.flagged()]
        if asked:
            exc.args = (
                f"{' and '.join(asked)} {'sets' if len(asked) == 1 else 'set'} what follows: {text}",
            )
        raise


def _gpu_names() -> dict[str, str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split(", ", 1) for line in out.splitlines() if ", " in line)


def _doctor_models(machine: Any) -> dict[str, Any]:
    entry = None
    why = "model fit check unavailable"
    fits: list[Any] = []
    try:
        entry, why = hardware.default_model(machine)
        fits = hardware.fits(machine)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ActuatorRefusal) as exc:
        logger.debug("doctor's model check failed: %s", exc)
    default = {k: entry[k] if entry else None for k in ("id", "revision")}
    return {"models": fits, "default_model": default | {"reason": why}}


def _pkg_ver(name: str) -> str | None:
    if name == "actuator":
        return own()
    if name == "unsloth":
        return installed_version()
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _disk(path: Path) -> dict[str, Any]:
    where = path.expanduser()
    while not where.exists() and where != where.parent:
        where = where.parent
    u = shutil.disk_usage(where)
    return {
        "path": str(path),
        "free_gib": round(u.free / 2**30, 1),
        "total_gib": round(u.total / 2**30, 1),
    }


def _doctor(*, models: bool = True) -> dict[str, Any]:
    machine = hardware.detect()
    trl_missing = engine.trl_missing("trl")
    if find_spec("huggingface_hub") is None:
        hub: dict[str, Any] = {"installed": False}
    else:
        from huggingface_hub import constants, get_token

        hub = {
            "installed": True,
            "token_saved": get_token() is not None,
            "cache": str(constants.HF_HUB_CACHE),
            "offline": bool(constants.HF_HUB_OFFLINE),
        }
    names = _gpu_names() if machine.kind == "cuda" else {}
    tools = locate_tools()
    needed = {
        "GGUF converter": tools / "convert" / "convert_hf_to_gguf.py",
        "llama-quantize": engine.program(tools, "llama-quantize"),
    }
    missing = [f"llama.cpp's {n} (looked for {p})" for n, p in needed.items() if not p.is_file()]
    gguf_msg = (
        f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed yet "
        "(downloaded automatically on first `actuator export --gguf` when online)."
        if missing
        else None
    )
    home_disk = _disk(hardware.home())
    cache_disk = _disk(Path(hub["cache"])) if hub["installed"] else None
    host = hardware.host_memory()
    return {
        "schema": "actuator.doctor/v1",
        "actuator": _pkg_ver("actuator"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "os": {k: getattr(platform, k)() for k in ("system", "release", "machine")},
        "device": machine.kind,
        "agent_tasks": container_runs_refusal(),
        "agent_tasks_runtime": container_runtime_refusal(),
        "other_gpu": hardware.other_gpu_accelerator() if machine.kind == "cpu" else None,
        "gpus": [
            {"id": card, "name": names.get(card), "memory_gib": size}
            for card, size in zip(machine.gpu_ids, machine.card_memory_gib, strict=True)
        ],
        "memory_gib": list(machine.gpu_memory_gib),
        "host_memory_gib": None if host is None else round(host / 2**30, 1),
        "packages": {name: _pkg_ver(name) for name in _PACKAGES},
        "engines": {
            "actuator": trl_missing,
            "trl": trl_missing,
            "unsloth": unsloth_unavailable(),
            "mlx": mlx_unavailable(),
            "vllm": engine.vllm_unavailable(),
        },
        "tools": {
            "llama.cpp": str(tools) if tools.is_dir() else None,
            "ollama": shutil.which("ollama"),
            **{
                n: str(Path(sys.prefix) / n) if (Path(sys.prefix) / n).is_dir() else None
                for n in ("llm-compressor", "heretic")
            },
            "gguf": gguf_msg,
        },
        "local_clis": detect_local_clis(),
        "hugging_face": hub,
        "hub": {"signed_in": hub.get("token_saved"), "offline": hub.get("offline")},
        "telemetry": {"DO_NOT_TRACK": os.environ.get("DO_NOT_TRACK")},
        "disk": [home_disk, _disk(Path.cwd()), *([cache_disk] if cache_disk else ())],
        "disk_free_gib": {
            "root": home_disk["free_gib"],
            "hf_home": cache_disk["free_gib"] if cache_disk else None,
        },
        **(_doctor_models(machine) if models else {"models": None, "default_model": None}),
        "home": str(hardware.home()),
    }


def _engine_plain(name: str, report: Mapping[str, Any]) -> str:
    packages = report["packages"]
    trains = None not in (packages.get("torch"), packages.get("trl"))
    installed = packages.get(name) is not None
    if name == "mlx" and (report["os"]["system"], report["os"]["machine"]) != ("Darwin", "arm64"):
        return "Trains only on a Mac with Apple silicon, and this computer is not one."
    if name not in ("unsloth", "vllm"):
        return "Comes with the Training Engine, which is not installed on this computer yet."
    if report["device"] != "cuda":
        return (
            "Trains only on an NVIDIA graphics card, and this computer has none."
            if name == "unsloth"
            else "Runs only on an NVIDIA graphics card, which this computer does not have; training works without it."
        )
    if name == "vllm" and not installed:
        return "Not installed on this computer; training works without it."
    if not trains and installed:
        return "Needs the Training Engine, which is not installed on this computer yet."
    if name == "vllm":
        return (
            "Installed, but the training libraries here cannot use it; training works without it."
        )
    if not installed:
        return (
            "The Unsloth add-on is not installed on this computer yet."
            if trains
            else "Needs the Training Engine and the Unsloth add-on, neither installed on this computer yet."
        )
    if environment_problem() is not None:
        return "The Unsloth add-on needs installing again for this version of Actuator."
    return "Installed, but it cannot use this computer's NVIDIA graphics card."


def _doctor_plain(report: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    tools = {}
    if report["tools"].get("gguf") is not None:
        tools["gguf"] = (
            "The tools that make a model file are not on this computer yet. They are downloaded "
            "the first time a model file is made, and come with the Training Engine."
            if engine.tools_published()
            else "The tools that make a model file are not made for this kind of computer."
        )
    return {
        "engines": {
            n: _engine_plain(n, report) for n, why in report["engines"].items() if why is not None
        },
        "tools": tools,
    }


def cmd_doctor(args: Any) -> int:
    report = _doctor()
    if args.as_json:
        show(report, as_json=True)
        return 0
    for section, absent in (
        ("packages", "not installed"),
        ("engines", "ready"),
        ("tools", "not found"),
    ):
        report[section] = {k: v or absent for k, v in report[section].items()}
    report["tools"]["gguf"] = report["tools"]["gguf"].replace("not found", "ready")
    here = (
        {True: "downloaded", False: "not downloaded"} if report["hugging_face"]["installed"] else {}
    )
    told = []
    for m in report["models"]:
        fit = _FIT_WORDS.get(m["fit"], m["fit"])
        peak = m.get("peak_gib")
        if isinstance(peak, (int, float)):
            fit += f", about {peak:.1f} GiB{' without it' * (m['fit'] == 'fits_low_memory')}"
        told.append(
            f"{m['id']}: {fit}, {here.get(m['downloaded'], 'whether it is downloaded is not known')} ({m['reason']})"
        )
    report["models_for_this_computer"] = told
    print("Copy-paste the following information when reporting an issue:\n")
    show(report, *_TOLD)
    return 0
