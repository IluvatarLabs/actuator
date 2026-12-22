"""``actuator doctor`` — hardware, libraries, engines, tools, disk space, and model fit report."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.cli.commands.parser import EXIT_OK
from actuator.errors import ActuatorRefusal, install_command

logger = logging.getLogger(__name__)

_DOCTOR_PACKAGES = (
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
_JOINS = "Comes with the Training Engine, which is not installed on this computer yet."
_FIT_WORDS = {
    "fits": "fits",
    "fits_low_memory": "fits with --low-memory",
    "too_big": "too big for this computer",
    "not_checked": "fit not checked",
}


def _gpu_names() -> dict[str, str]:
    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split(", ", 1) for line in listed.splitlines() if ", " in line)


def _doctor_models(machine: Any) -> dict[str, Any]:
    from actuator.recipes import hardware

    try:
        entry, why = hardware.default_model(machine)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ActuatorRefusal) as exc:
        logger.debug("doctor default_model probe failed: %s", exc)
        entry = None
        why = "model fit check unavailable"
    try:
        model_fits = hardware.fits(machine)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ActuatorRefusal) as exc:
        logger.debug("doctor hardware.fits probe failed: %s", exc)
        model_fits = []
    return {
        "models": model_fits,
        "default_model": {
            "id": entry["id"] if entry else None,
            "revision": entry["revision"] if entry else None,
            "reason": why,
        },
    }


def _doctor(*, models: bool = True) -> dict[str, Any]:
    from actuator.actuators._gguf_tools import locate_tools
    from actuator.adapters.mlx import mlx_unavailable
    from actuator.cli.commands.run import unsloth_unavailable, vllm_unavailable
    from actuator.eval.providers import detect_local_clis
    from actuator.harness.contracts import container_runs_refusal, container_runtime_refusal
    from actuator.recipes import hardware

    def pkg_ver(name: str) -> str | None:
        if name == "actuator":
            from actuator import version as own

            return own()
        if name == "unsloth":
            from actuator.adapters.trl.unsloth import installed_version

            return installed_version()
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def disk(path: Path) -> dict[str, Any]:
        where = path.expanduser()
        while not where.exists() and where != where.parent:
            where = where.parent
        usage = shutil.disk_usage(where)
        return {
            "path": str(path),
            "free_gib": round(usage.free / 2**30, 1),
            "total_gib": round(usage.total / 2**30, 1),
        }

    machine = hardware.detect()
    trl_missing = (
        None
        if (importlib.util.find_spec("torch") and importlib.util.find_spec("trl"))
        else f"the trl extra is not installed here: {install_command('trl')}"
    )
    beside = Path(sys.prefix)
    hub: dict[str, Any] = {"installed": importlib.util.find_spec("huggingface_hub") is not None}
    places = [hardware.home(), Path.cwd()]
    if hub["installed"]:
        from huggingface_hub import constants, get_token

        hub.update(
            token_saved=get_token() is not None,
            cache=str(constants.HF_HUB_CACHE),
            offline=bool(constants.HF_HUB_OFFLINE),
        )
        places.append(Path(constants.HF_HUB_CACHE))
    names = _gpu_names() if machine.kind == "cuda" else {}
    tools = locate_tools()
    exe = ".exe" if os.name == "nt" else ""
    missing = [
        f"llama.cpp's {what} (looked for {path})"
        for what, path in (
            ("GGUF converter", tools / "convert" / "convert_hf_to_gguf.py"),
            ("llama-quantize", tools / "bin" / f"llama-quantize{exe}"),
        )
        if not path.is_file()
    ]
    gguf = (
        (
            f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed "
            "yet (downloaded automatically on first `actuator export --gguf` when online)."
        )
        if missing
        else None
    )
    listed = _doctor_models(machine) if models else {"models": None, "default_model": None}
    host = hardware.host_memory()
    return {
        "schema": "actuator.doctor/v1",
        "actuator": pkg_ver("actuator"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "device": machine.kind,
        "agent_tasks": container_runs_refusal(),
        "agent_tasks_runtime": container_runtime_refusal(),
        "other_gpu": hardware.other_gpu_accelerator() if machine.kind == "cpu" else None,
        "gpus": [
            {"id": card, "name": names.get(card), "memory_gib": gib}
            for card, gib in zip(machine.gpu_ids, machine.card_memory_gib, strict=True)
        ],
        "memory_gib": list(machine.gpu_memory_gib),
        "host_memory_gib": None if host is None else round(host / 2**30, 1),
        "packages": {name: pkg_ver(name) for name in _DOCTOR_PACKAGES},
        "engines": {
            "actuator": trl_missing,
            "trl": trl_missing,
            "unsloth": unsloth_unavailable(),
            "mlx": mlx_unavailable(),
            "vllm": vllm_unavailable(),
        },
        "tools": {
            "llama.cpp": str(tools) if tools.is_dir() else None,
            "ollama": shutil.which("ollama"),
            "llm-compressor": str(beside / "llm-compressor")
            if (beside / "llm-compressor").is_dir()
            else None,
            "heretic": str(beside / "heretic") if (beside / "heretic").is_dir() else None,
            "gguf": gguf,
        },
        "local_clis": detect_local_clis(),
        "hugging_face": hub,
        "hub": {"signed_in": hub.get("token_saved"), "offline": hub.get("offline")},
        "telemetry": {"DO_NOT_TRACK": os.environ.get("DO_NOT_TRACK")},
        "disk": [disk(place) for place in places],
        "disk_free_gib": {
            "root": disk(hardware.home())["free_gib"],
            "hf_home": disk(Path(hub["cache"]))["free_gib"] if hub["installed"] else None,
        },
        **listed,
        "home": str(hardware.home()),
    }


def _doctor_plain(report: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    from actuator import engine

    packages = report["packages"]
    device = report["device"]
    trains = packages.get("torch") is not None and packages.get("trl") is not None
    apple = report["os"]["system"] == "Darwin" and report["os"]["machine"] == "arm64"
    nvidia = "Trains only on an NVIDIA graphics card, and this computer has none."

    def unsloth() -> str:
        missing = packages.get("unsloth") is None
        if device != "cuda":
            return nvidia
        if not trains:
            return (
                (
                    "Needs the Training Engine and the Unsloth add-on, neither installed on "
                    "this computer yet."
                )
                if missing
                else "Needs the Training Engine, which is not installed on this computer yet."
            )
        if missing:
            return "The Unsloth add-on is not installed on this computer yet."
        from actuator.adapters.trl.unsloth import environment_problem

        return (
            "The Unsloth add-on needs installing again for this version of Actuator."
            if environment_problem() is not None
            else "Installed, but it cannot use this computer's NVIDIA graphics card."
        )

    def vllm() -> str:
        if device != "cuda":
            return (
                "Runs only on an NVIDIA graphics card, which this computer does not have; "
                "training works without it."
            )
        if packages.get("vllm") is None:
            return "Not installed on this computer; training works without it."
        return (
            "Needs the Training Engine, which is not installed on this computer yet."
            if not trains
            else (
                "Installed, but the training libraries here cannot use it; training works "
                "without it."
            )
        )

    said = {
        "actuator": lambda: _JOINS,
        "trl": lambda: _JOINS,
        "unsloth": unsloth,
        "mlx": lambda: (
            _JOINS
            if apple
            else "Trains only on a Mac with Apple silicon, and this computer is not one."
        ),
        "vllm": vllm,
    }
    engines = {
        name: said[name]()
        for name, why in report["engines"].items()
        if why is not None and name in said
    }
    tools = {}
    if report["tools"].get("gguf") is not None:
        tools["gguf"] = (
            (
                "The tools that make a model file are not on this computer yet. They are "
                "downloaded the first time a model file is made, and come with the Training "
                "Engine."
            )
            if engine.tools_published()
            else "The tools that make a model file are not made for this kind of computer."
        )
    return {"engines": engines, "tools": tools}


def cmd_doctor(args: Any) -> int:
    report = _doctor()
    if args.as_json:
        print(json.dumps(report, indent=2))
        return EXIT_OK
    shown = lambda v: "none" if v is None else str(v)
    print("Copy-paste the following information when reporting an issue:\n")
    for key in ("actuator", "python", "platform", "device"):
        print(f"- {key}: {shown(report[key])}")
    if report.get("agent_tasks") or report.get("agent_tasks_runtime"):
        print(f"- agent tasks: {report.get('agent_tasks') or report.get('agent_tasks_runtime')}")
    for card in report["gpus"]:
        print(f"- GPU {card['id']}: {shown(card['memory_gib'])} GiB")
    for section in ("packages", "engines", "tools", "hugging_face", "telemetry"):
        print(f"- {section.replace('_', ' ')}:")
        for name, val in report[section].items():
            if section == "packages":
                val = val or "not installed"
            elif section == "engines":
                val = val or "ready"
            elif section == "tools":
                val = val or ("ready" if name == "gguf" else "not found")
            elif section == "hugging_face":
                name = name.replace("_", " ")
            print(f"  - {name}: {shown(val)}")
    print("- local CLIs:")
    for c in report.get("local_clis") or ():
        ver = c.get("version")
        info = f"{c['command']}{f' ({ver})' if ver else ''}" if c.get("installed") else "not found"
        print(f"  - {c['name']} [{c['spec_prefix']}]: {info}")
    print("- disk:")
    for place in report["disk"]:
        print(f"  - {place['path']}: {place['free_gib']} GiB free of {place['total_gib']} GiB")
    print("- models for this computer:")
    for e in report["models"]:
        peak = e.get("peak_gib")
        about = (
            f", about {peak:.1f} GiB" + (" without it" if e["fit"] == "fits_low_memory" else "")
            if isinstance(peak, (int, float))
            else ""
        )
        here = (
            "downloaded"
            if e["downloaded"]
            else (
                "not downloaded"
                if report["hugging_face"]["installed"]
                else "whether it is downloaded is not known"
            )
        )
        print(f"  - {e['id']}: {_FIT_WORDS.get(e['fit'], e['fit'])}{about}, {here} ({e['reason']})")
    return EXIT_OK
