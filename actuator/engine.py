"""The training engine of this computer: what installs it, whether a run's engine is installed,
and the refusal when it is not.

The engine is what ``scripts/install.sh`` installs beside Actuator (its ``EXTRAS``): the ``trl``
extra (torch, transformers, TRL and PEFT: training, chat, the held-back verdict, and what llama.cpp's
GGUF converter imports), ``eval`` (lm-eval, for ``--eval lm-eval:<task>``) and ``search`` (Optuna,
for ``actuator search``) on every computer; ``mlx`` (mlx-lm, the Mac engine) on an Apple Silicon
Mac; ``cuda`` (Liger, the Hub's FlashAttention kernels, bitsandbytes, flash-linear-attention,
torchao) where the run sees an NVIDIA GPU; and llama.cpp's GGUF converter and ``llama-quantize``
at Actuator's pinned release, for ``actuator export --gguf`` and Ollama, installed by the one
rule an export that finds none fetches them by (``actuators/_gguf_tools``). The installer's
other two are left out: ``app`` serves the screens, so it is installed wherever this is asked,
and ``vllm`` only speeds up GRPO's generation, which TRL does without it.

The requirements are read from the installed distribution's own metadata, so they are those of
the code that runs; the machine is :func:`actuator.recipes.hardware.detect`'s, the one rule every
surface trains by. Stdlib at import.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import re
from collections.abc import Callable
from pathlib import Path

from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "ADDON",
    "command",
    "extras",
    "for_words",
    "install_tools",
    "machine",
    "program",
    "refusal",
    "requirements",
    "tools_dir",
    "tools_download",
    "tools_installed",
    "tools_missing",
    "tools_published",
    "unavailable",
    "unrunnable",
]

ADDON = "engine"
"""The add-on of ``actuator serve`` that installs the engine (``POST /v0/addons/engine/install``)."""


def program(environment: Path, name: str) -> Path:
    """Where the Python environment in the folder ``environment`` keeps its program ``name``:
    ``Scripts\\<name>.exe`` on Windows, ``bin/<name>`` elsewhere, the layout Python's ``venv``
    and uv make. The one place that knows it, for this environment (``sys.prefix``) and the
    add-ons' own environments beside it."""
    if os.name == "nt":
        return environment / "Scripts" / f"{name}.exe"
    return environment / "bin" / name

_DISTRIBUTIONS = ("actuator-train",)
_EXTRA = re.compile(r"^(?:(?P<marker>.+?)\s+and\s+)?extra\s*==\s*[\"'](?P<extra>[^\"']+)[\"']$")
"""A requirement's marker as the build writes it for an extra: ``extra == 'trl'``, or
``(platform_system == 'Linux') and extra == 'cuda'`` (hatchling; setuptools leaves out the
parentheses)."""



def machine() -> str:
    """``mps``, ``cuda`` or ``cpu``: the device class a run trains on here."""
    from actuator.recipes.hardware import detect

    return detect().kind


def extras(kind: str | None = None) -> tuple[str, ...]:
    """The extras the engine installs on a ``kind`` machine (this one by default)."""
    kind = kind or machine()
    return ("trl", "eval", "search", *{"mps": ("mlx",), "cuda": ("cuda",)}.get(kind, ()))


def for_words(kind: str | None = None) -> str:
    """The machine the engine is chosen for, in plain words."""
    kind = kind or machine()
    if kind == "mps":
        return "this Mac with Apple silicon"
    if kind == "cuda":
        from actuator.recipes.hardware import detect

        cards = len(detect().gpu_ids)
        return (
            f"this computer's {cards} NVIDIA graphics cards"
            if cards > 1
            else "this computer's NVIDIA graphics card"
        )
    return "this computer's processor"


def command(kind: str | None = None) -> str:
    """The terminal command that installs the engine's packages (``errors.install_command``)."""
    return install_command(*extras(kind))


def requirements(kind: str | None = None, *, extra: str | None = None) -> list[str] | None:
    """Each requirement of the engine's extras (of the one ``extra`` instead, where given) as pip
    and uv take it, its platform marker kept, from the installed distribution's metadata;
    ``None`` where Actuator is not installed as a distribution (a checkout run in place has no
    metadata to read)."""
    wanted = {extra} if extra is not None else set(extras(kind))
    for name in _DISTRIBUTIONS:
        try:
            lines = importlib.metadata.requires(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        found: set[str] = set()
        for line in lines or ():
            requirement, _, marker = line.partition(";")
            extra = _EXTRA.match(marker.strip())
            if extra and extra["extra"] in wanted:
                rest = extra["marker"]
                found.add(f"{requirement.strip()} ; {rest}" if rest else requirement.strip())
        return sorted(found)
    return None


def unavailable(engine: str | None = None) -> ActuatorRefusal | None:
    """The refusal of a run on ``engine`` (a recipe's ``training.engine``; ``None``: the one
    ``actuator train`` chooses) when that engine is not installed here, else ``None``. The mlx
    engine is mlx-lm; every other trains on torch and TRL. ``None`` is satisfied by either on an
    Apple Silicon Mac, where train picks mlx-lm when it is installed, and by torch and TRL
    elsewhere. An engine that cannot run on this computer at all (mlx-lm off an Apple Silicon Mac,
    Unsloth without an NVIDIA GPU) is refused as such (:func:`unrunnable`): installing the engine
    would not make it run."""
    if engine in _RUNS_ON and machine() != _RUNS_ON[engine]:
        return unrunnable(engine)
    has_mlx = importlib.util.find_spec("mlx_lm") is not None
    has_trl = all(importlib.util.find_spec(module) is not None for module in ("torch", "trl"))
    if engine == "mlx":
        ready = has_mlx
    elif engine is None:
        ready = has_trl or (has_mlx and machine() == "mps")
    else:
        ready = has_trl
    return None if ready else refusal(engine)


_RUNS_ON = {"mlx": "mps", "unsloth": "cuda"}
"""The machine each engine that runs on one kind alone needs (:func:`machine`'s words): mlx-lm, an
Apple Silicon Mac; Unsloth, an NVIDIA GPU (``adapters/trl/unsloth.unsloth_unavailable``)."""


def unrunnable(engine: str) -> ActuatorRefusal:
    """The refusal of a run on ``engine`` where this computer cannot run it at all: code
    ``engine_unavailable``, its remedy Actuator's own engine, which trains on every machine."""
    if engine == "mlx":
        said = (
            f"The Mac engine (training.engine: mlx) runs on Apple Silicon Macs only, and this "
            f"machine is {platform.system()} on {platform.machine()}."
        )
    else:
        said = "The unsloth engine trains on an NVIDIA GPU, and this computer has none."
    return ActuatorRefusal(
        f"{said} Train on Actuator's own engine (training.engine: actuator). Nothing was run.",
        code="engine_unavailable",
        facts={"engine": engine},
        remedies=({"set": {"training.engine": "actuator"}},),
    )


def refusal(engine: str | None = None) -> ActuatorRefusal:
    """The refusal of a run whose engine is not installed: code ``engine_missing``, its remedy
    the engine add-on, then the terminal command."""
    needs = "mlx-lm" if engine == "mlx" else "torch, transformers and TRL"
    return ActuatorRefusal(
        f"The training engine is not installed here: this needs {needs}. Install the "
        f"training engine for {for_words()} from the app, or run {command()}. Nothing was run.",
        code="engine_missing",
        facts={"engine": engine, "for": for_words()},
        remedies=({"addon": ADDON}, {"command": command()}),
    )


def tools_dir() -> Path:
    """Where llama.cpp's tools are (``actuators/_gguf_tools.locate_tools``: beside this
    environment's Python, the installer's place, else the cache an export fetched them into)."""
    from actuator.actuators._gguf_tools import locate_tools

    return locate_tools(need_converter=True, need_quantize=True)


def tools_installed() -> bool:
    """Whether llama.cpp's converter and ``llama-quantize`` are where the export looks."""
    tools = tools_dir()
    quantize = program(tools, "llama-quantize").name  # llama-quantize.exe on Windows
    return (tools / "convert" / "convert_hf_to_gguf.py").is_file() and (
        tools / "bin" / quantize
    ).is_file()


def tools_published() -> bool:
    """Whether Actuator pins llama.cpp's prebuilt tools for this platform, so the engine add-on
    installs them here (``_gguf_tools.tools_published``)."""
    from actuator.actuators._gguf_tools import tools_published as published

    return published()


def tools_missing() -> bool:
    """Whether Actuator pins llama.cpp's prebuilt tools for this platform and they are not
    installed: what the engine add-on would install for ``actuator export --gguf``."""
    return tools_published() and not tools_installed()


def tools_download() -> int | None:
    """The bytes the tools' install downloads (``_gguf_tools.download_size``)."""
    from actuator.actuators._gguf_tools import download_size

    return download_size()


def install_tools(say: Callable[[str], None]) -> None:
    """Install llama.cpp's tools where the export looks, by the one install an export that finds
    none makes (``_gguf_tools.ensure_tools``: the release's CPU build of ``llama-quantize``,
    checked against the sha256 its release publishes, and the converter's parts of the pinned
    commit, each file checked against its git hash). Raises :class:`OSError` with the reason on
    any failure, offline mode included; a platform Actuator pins no build for is said and
    skipped."""
    from actuator.actuators._gguf_tools import ensure_tools

    if not tools_published():
        from actuator.actuators._gguf_tools import unpublished

        say(f"{unpublished()}, so GGUF export here needs your own converter (--converter).")
        return
    if tools_installed():
        say(f"llama.cpp's export tools are already in {tools_dir()}.")
        return
    tools = ensure_tools(need_quantize=True, need_converter=True, say=say, asked=True)
    if tools is None:
        raise OSError(
            "offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE), so llama.cpp's export tools "
            "were not downloaded"
        )
    say(f"llama.cpp's export tools are in {tools}.")
