"""Training engine detection, extras metadata, llama.cpp tools, and missing-engine refusals."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import sys
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from actuator import DISTRIBUTION, source_project
from actuator.errors import ActuatorRefusal, install_command

ADDON = "engine"
_EXTRA = re.compile(r"^(?:(?P<marker>.+?)\s+and\s+)?extra\s*==\s*[\"'](?P<extra>[^\"']+)[\"']$")
_SELF_EXTRA = re.compile(r"^actuator-train\[(?P<extras>[^\]]+)\]$", re.IGNORECASE)
_RUNS_ON = {"mlx": "mps", "unsloth": "cuda"}


def _gguf_tools() -> Any:
    from actuator.actuators import _gguf_tools

    return _gguf_tools


def program(environment: Path, name: str) -> Path:
    return (
        (environment / "Scripts" / f"{name}.exe")
        if os.name == "nt"
        else (environment / "bin" / name)
    )


def machine() -> str:
    from actuator.recipes.hardware import detect

    return detect().kind


def extras(kind: str | None = None) -> tuple[str, ...]:
    return (
        "trl",
        "eval",
        "search",
        *{"mps": ("mlx",), "cuda": ("cuda",)}.get(kind or machine(), ()),
    )


def for_words() -> str:
    from actuator.recipes.hardware import detect

    found = detect()
    if found.kind == "mps":
        return "this Mac with Apple silicon"
    if found.kind != "cuda":
        return "this computer's processor"
    cards = len(found.gpu_ids)
    return (
        f"this computer's {f'{cards} ' if cards > 1 else ''}NVIDIA graphics card{'s' * (cards > 1)}"
    )


def command(kind: str | None = None) -> str:
    return install_command(*extras(kind))


def requirements(kind: str | None = None, *, extra: str | None = None) -> list[str] | None:
    found = [extra_requirements(n) for n in ((extra,) if extra is not None else extras(kind))]
    return None if None in found else sorted({ln for lines in found if lines for ln in lines})


def _source_requirements(extra: str, seen: frozenset[str] = frozenset()) -> list[str]:
    listed = source_project().get("optional-dependencies", {}).get(extra, ())
    found: list[str] = []
    for line in () if extra in seen else listed:
        inner = _SELF_EXTRA.match(line)
        if inner:
            for name in inner["extras"].split(","):
                found += _source_requirements(name.strip(), seen | {extra})
        else:
            found.append(" ; ".join(part.strip() for part in line.split(";", 1)))
    return list(dict.fromkeys(found))


def extra_requirements(extra: str, *, source: bool = False) -> list[str] | None:
    try:
        lines = importlib.metadata.requires(DISTRIBUTION) or []
    except importlib.metadata.PackageNotFoundError:
        return _source_requirements(extra) if source else None
    found = []
    for line in lines:
        req, _, marker = line.partition(";")
        named = _EXTRA.match(marker.strip())
        if named and named["extra"] == extra:
            only = f" ; {named['marker']}" if named["marker"] else ""
            found.append(f"{req.strip()}{only}")
    return _source_requirements(extra) if source and not found else list(dict.fromkeys(found))


def unavailable(engine: str | None = None) -> ActuatorRefusal | None:
    if engine in _RUNS_ON and machine() != _RUNS_ON[engine]:
        return unrunnable(engine)
    has_mlx = find_spec("mlx_lm") is not None
    ready = all(find_spec(n) is not None for n in ("torch", "trl"))
    if engine == "mlx" or (engine is None and machine() == "mps"):
        ready = has_mlx or (engine is None and ready)
    return None if ready else refusal(engine)


def unrunnable(engine: str) -> ActuatorRefusal:
    said = (
        f"The Mac engine (training.engine: mlx) runs on Apple Silicon Macs only, and this "
        f"machine is {platform.system()} on {platform.machine()}."
        if engine == "mlx"
        else "The unsloth engine trains on an NVIDIA GPU, and this computer has none."
    )
    return ActuatorRefusal(
        f"{said} Train on Actuator's own engine (training.engine: actuator). Nothing was run.",
        code="engine_unavailable",
        facts={"engine": engine},
        remedies=({"set": {"training.engine": "actuator"}},),
    )


def trl_missing(*extras_names: str) -> str | None:
    if find_spec("torch") and find_spec("trl"):
        return None
    return f"the trl extra is not installed here: {install_command(*extras_names)}"


def vllm_unavailable(engine: str = "actuator") -> str | None:
    from actuator.adapters.trl import unsloth

    if engine == "unsloth" and unsloth.python().is_file():
        return unsloth.vllm_problem()
    missing_trl = trl_missing("trl", "rl")
    if missing_trl:
        return missing_trl
    from actuator.adapters.trl.methods import vllm_unavailable as problem

    return problem()


def lever_unavailable(part: str, **about: Any) -> str | None:
    missing_cuda = trl_missing("cuda")
    if missing_cuda:
        return missing_cuda
    from actuator.adapters.trl.appliance import cuda_lever_unavailable

    return cuda_lever_unavailable(part, **about)


def tracker_unavailable(name: str, engine: str | None = None) -> str | None:
    from actuator.adapters.trl import unsloth

    if name not in ("wandb", "tensorboard", "trackio"):
        return None
    if engine == "unsloth" and unsloth.python().is_file():
        return (
            None
            if unsloth.installed_version(name) is not None
            else f"{name} is not installed ({unsloth.python()} -m pip install {name})"
        )
    if find_spec(name) is not None:
        return None
    return f"{name} is not installed ({'pip install wandb' if name == 'wandb' else install_command('track')})"


def mps_available() -> bool | None:
    loaded = sys.modules.get("torch")
    return None if loaded is None else bool(loaded.backends.mps.is_available())


def _not_installed(said: str, **facts: Any) -> ActuatorRefusal:
    return ActuatorRefusal(
        said,
        code="engine_missing",
        facts={"engine": None, "for": for_words()} | facts,
        remedies=({"addon": ADDON}, {"command": command()}),
    )


def refusal(engine: str | None = None) -> ActuatorRefusal:
    needs = "mlx-lm" if engine == "mlx" else "torch, transformers and TRL"
    return _not_installed(
        f"The training engine is not installed here: this needs {needs}. Install the training "
        f"engine for {for_words()} from the app, or run {command()}. Nothing was run.",
        engine=engine,
    )


def missing(what: str, *extras_names: str, **facts: Any) -> ActuatorRefusal:
    return _not_installed(
        f"{what}: {install_command(*(extras_names or ('trl',)))}", part=True, **facts
    )


def tools_dir() -> Path:
    return _gguf_tools().locate_tools("convert", "llama-quantize")


def tools_installed() -> bool:
    tools = tools_dir()
    return (tools / "convert" / "convert_hf_to_gguf.py").is_file() and _gguf_tools().program(
        tools, "llama-quantize"
    ).is_file()


def tools_published() -> bool:
    return bool(_gguf_tools().tools_published())


def tools_missing() -> bool:
    return tools_published() and not tools_installed()


def tools_download() -> int | None:
    return _gguf_tools().download_size()


def install_tools(say: Callable[[str], None]) -> None:
    fetch = _gguf_tools()
    if not tools_published():
        return say(f"{fetch.unpublished()}, so GGUF export here needs your own --converter.")
    if tools_installed():
        return say(f"llama.cpp's export tools are already in {tools_dir()}.")
    tools = fetch.ensure_tools("convert", "llama-quantize", say=say, asked=True)
    if tools is None:
        raise OSError(
            "offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE), "
            "so llama.cpp's export tools were not downloaded"
        )
    say(f"llama.cpp's export tools are in {tools}.")
