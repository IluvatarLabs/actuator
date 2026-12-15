# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""1-Click In-App Add-On status detection and on-demand installation via ``uv``/``pip``.

Desktop and web users never need to run terminal commands or clone repositories to unlock
optional features like document conversion, model merging, refusal removal, vLLM export,
Unsloth backend, RL environments, or experiment tracking; and the training engine itself
(:mod:`actuator.engine`), the add-on named ``engine``, whose entry also says the machine it is
chosen for (``for``) and what installing it downloads (``download_bytes``).

The installer is ``uv`` (on ``PATH``, or beside this environment's Python), else this Python's
``pip``, which ``ensurepip`` puts in an environment made without it. Refusal removal goes in an
environment of its own, where ``scripts/install.sh --with-heretic`` puts it and the door runs it
(``doors/heretic.program``): heretic holds Optuna below 5, and the engine's search needs 5.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.adapters import llmcompressor
from actuator.adapters.trl import unsloth as unsloth_adapter
from actuator.compress import draft_head
from actuator.doors import heretic
from actuator.errors import ActuatorRefusal, installer_command
from actuator.server.jobs import EventBus, ShutdownSignal, Stopping
from actuator.server.learned import Learned


@dataclass(frozen=True)
class AddonSpec:
    name: str
    title: str
    description: str
    category: str
    modules: tuple[str, ...]
    packages: tuple[str, ...] = ()
    linux_modules: tuple[str, ...] = ()
    unavailable: Callable[[], str | None] | None = None
    locked: Callable[[], str | None] | None = None
    program: Callable[[], Path] | None = None
    """A program in an environment of its own (``engine.program``), which the add-on makes
    and fills from ``packages`` or Actuator's extra named as the add-on, as ``scripts/install.sh``
    does; it is installed when the program is there."""
    pin_host_torch: bool = True
    """Whether an isolated-environment add-on pins the host environment's ``torch`` build;
    set ``False`` for tools like SpecForge that carry their own pinned PyTorch stack."""
    extra: str | None = None
    """Optional extra name in ``actuator-train`` metadata / ``pyproject.toml`` to resolve
    package specs from dynamically so Studio never drifts from ``pyproject.toml``."""


_EXTRA_SUFFIX = re.compile(
    r"^(?:(?P<marker>.+?)\s+and\s+)?extra\s*==\s*[\"'](?P<extra>[^\"']+)[\"']$"
)
_EXTRA_PREFIX = re.compile(
    r"^extra\s*==\s*[\"'](?P<extra>[^\"']+)[\"']\s+and\s+(?P<marker>.+)$"
)
_SELF_EXTRA = re.compile(r"^actuator-train\[([^\]]+)\]$", re.IGNORECASE)


def _strip_extra_marker(raw_marker: str, wanted: str) -> tuple[bool, str]:
    """Match ``extra == wanted`` inside a PEP 508 marker and return ``(matched, remainder)``."""
    marker = raw_marker.strip()
    if not marker:
        return False, ""
    for pattern in (_EXTRA_SUFFIX, _EXTRA_PREFIX):
        match = pattern.match(marker)
        if match and match.group("extra") == wanted:
            rest = (match.group("marker") or "").strip()
            return True, rest
    return False, ""


def _metadata_extra_specs(extra: str) -> list[str] | None:
    """Read requirement strings for ``extra`` from installed ``actuator-train`` metadata."""
    try:
        lines = importlib.metadata.requires("actuator-train")
    except importlib.metadata.PackageNotFoundError:
        return None
    found: list[str] = []
    for line in lines or ():
        requirement, _, raw_marker = line.partition(";")
        matched, rest = _strip_extra_marker(raw_marker, extra)
        if not matched:
            continue
        req = requirement.strip()
        if req:
            found.append(f"{req}; {rest}" if rest else req)
    return found


def _pyproject_extras() -> dict[str, list[str]]:
    """Fallback reader for ``[project.optional-dependencies]`` when running from source."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        doc = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    opt = (doc.get("project") or {}).get("optional-dependencies")
    if not isinstance(opt, dict):
        return {}
    return {
        str(name): [str(item).strip() for item in items if isinstance(item, str) and item.strip()]
        for name, items in opt.items()
        if isinstance(items, list)
    }


def extra_packages(extra: str, *, _seen: frozenset[str] = frozenset()) -> list[str]:
    """Resolve package requirement specs for an ``actuator-train`` optional extra.

    Reads ``importlib.metadata.requires("actuator-train")`` first and falls back to the
    repository root ``pyproject.toml`` when running directly from a source checkout (or when
    installed metadata does not list the extra). Self-references such as
    ``actuator-train[harbor,safeagents,optimize]`` are expanded recursively into concrete
    package specs so 1-click installs work identically in editable/source and wheel installs.
    """
    if extra in _seen:
        return []
    seen = _seen | {extra}
    raw_lines = _metadata_extra_specs(extra)
    if not raw_lines:
        raw_lines = _pyproject_extras().get(extra) or []
    resolved: list[str] = []
    seen_specs: set[str] = set()
    for line in raw_lines:
        req_part, _, marker_part = line.partition(";")
        req = req_part.strip()
        marker = marker_part.strip()
        self_ref = _SELF_EXTRA.match(req)
        if self_ref:
            sub_extras = [part.strip() for part in self_ref.group(1).split(",") if part.strip()]
            for sub in sub_extras:
                for child in extra_packages(sub, _seen=seen):
                    c_req, _, c_marker = child.partition(";")
                    c_req = c_req.strip()
                    c_marker = c_marker.strip()
                    if marker and c_marker:
                        combined = f"{c_req}; ({c_marker}) and ({marker})"
                    elif marker:
                        combined = f"{c_req}; {marker}"
                    elif c_marker:
                        combined = f"{c_req}; {c_marker}"
                    else:
                        combined = c_req
                    if combined not in seen_specs:
                        seen_specs.add(combined)
                        resolved.append(combined)
            continue
        spec_str = f"{req}; {marker}" if marker else req
        if spec_str and spec_str not in seen_specs:
            seen_specs.add(spec_str)
            resolved.append(spec_str)
    return resolved


def spec_packages(spec: AddonSpec) -> list[str]:
    """Return the live package specs for ``spec``, preferring distribution metadata / pyproject."""
    if spec is ENGINE:
        return engine.requirements() or []
    if spec.extra is not None:
        dynamic = extra_packages(spec.extra)
        if dynamic:
            return dynamic
    return list(spec.packages)


def _linux_x86_64_only(title: str) -> Callable[[], str | None]:
    """Return a platform guard restricting an add-on to x86_64 Linux."""

    def _check() -> str | None:
        if platform.system() == "Linux" and platform.machine().lower() in ("x86_64", "amd64"):
            return None
        return (
            f"{title} trains on NVIDIA GPUs and installs on x86_64 Linux only "
            f"(this computer is {platform.system()} {platform.machine()})."
        )

    return _check


def _linux_only(title: str) -> Callable[[], str | None]:
    """Return a platform guard restricting an add-on to Linux, where its packages install."""

    def _check() -> str | None:
        if platform.system() == "Linux":
            return None
        return (
            f"{title} runs on Linux with an NVIDIA graphics card "
            f"(this computer is {platform.system()} {platform.machine()})."
        )

    return _check


def _python_312_only(title: str) -> Callable[[], str | None]:
    """Return a runtime guard for add-ons whose packages require Python 3.12 or newer."""

    def _check() -> str | None:
        if sys.version_info >= (3, 12):
            return None
        ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        return f"{title} requires Python 3.12 or newer (this environment runs Python {ver})."

    return _check


def _linux_cuda_only(title: str) -> Callable[[], str | None]:
    """Return a platform guard restricting an add-on to Linux with an NVIDIA CUDA GPU."""

    def _check() -> str | None:
        if platform.system() != "Linux":
            return (
                f"{title} runs on Linux with an NVIDIA graphics card "
                f"(this computer is {platform.system()} {platform.machine()})."
            )
        from actuator.recipes import hardware

        if hardware.detect().kind != "cuda":
            return f"{title} requires an NVIDIA CUDA graphics card, and none was detected here."
        return None

    return _check


def _all_guards(*checks: Callable[[], str | None]) -> Callable[[], str | None]:
    """Combine multiple availability guards, returning the first non-None reason."""

    def _check() -> str | None:
        for check in checks:
            reason = check()
            if reason is not None:
                return reason
        return None

    return _check


def speculative_python() -> Path:
    """The Python of SpecForge's isolated environment beside Actuator
    (``<sys.prefix>/speculative``, or ``ACTUATOR_SPECULATIVE_ENV`` when set), where the
    ``speculative`` add-on installs it."""
    return engine.program(draft_head.env_dir(), "python")


_UNSLOTH_SAFEAGENTS_DETAIL = (
    "unsloth caps transformers<=5.17.0 while atif-scan requires huggingface-hub>=2.0"
)


def _conflict_unsloth_vs_guard(title: str, *, target: str) -> Callable[[], str | None]:
    """Enforce mutual exclusion between ``unsloth`` and ``atif_scan`` (``safeagents`` /
    ``harness``) in the shared Python environment."""

    def _check() -> str | None:
        if target == "unsloth":
            if importlib.util.find_spec("atif_scan") is not None:
                return (
                    f"{title} cannot be installed in the same environment as Tool-Call Safety "
                    f"Guard or Agent Harness Suite ({_UNSLOTH_SAFEAGENTS_DETAIL}). Uninstall "
                    "atif-scan or use a separate Python environment to install Unsloth Engine."
                )
            return None
        if importlib.util.find_spec("unsloth") is not None:
            return (
                f"{title} cannot be installed in the same environment as Unsloth Engine "
                f"({_UNSLOTH_SAFEAGENTS_DETAIL}). Uninstall unsloth or use a separate Python "
                f"environment to install {title}."
            )
        return None

    return _check


_CONFLICTING_ADDONS: dict[str, tuple[str, ...]] = {
    "unsloth": ("safeagents", "harness"),
    "safeagents": ("unsloth",),
    "harness": ("unsloth",),
}


def _active_install_conflict(spec: AddonSpec, records: dict[str, InstallRecord]) -> str | None:
    """Refuse concurrent installs of mutually incompatible add-ons into the shared environment."""
    for other_name in _CONFLICTING_ADDONS.get(spec.name, ()):
        rec = records.get(other_name)
        if rec is not None and rec.status == "installing":
            other = ADDONS_BY_NAME[other_name]
            return (
                f"{spec.title} cannot be installed alongside {other.title} "
                f"({_UNSLOTH_SAFEAGENTS_DETAIL}). Wait for {other.title} or use a separate "
                "Python environment."
            )
    return None


def _abliteration_locked() -> str | None:
    """Lock ``heretic`` behind ``allow_abliteration`` in Settings."""
    from actuator.server import settings

    if settings.abliteration_allowed():
        return None
    return settings.ABLITERATION_LOCKED_REASON


ADDON_CATALOG: tuple[AddonSpec, ...] = (
    AddonSpec(
        name="documents",
        title="Documents Reader",
        description="Convert PDF, Word (.docx), Markdown (.md, .markdown), and plain text (.txt) files into training examples.",
        category="Data",
        modules=("markitdown",),
        extra="documents",
    ),
    AddonSpec(
        name="merge",
        title="Model Merging",
        description="Combine multiple checkpoints using SLERP, TIES, DARE, and linear recipes via mergekit.",
        category="Transforms",
        modules=("mergekit",),
        extra="merge",
    ),
    AddonSpec(
        name="heretic",
        title="Refusal Removal",
        description="Directional refusal removal (abliteration) for open models.",
        category="Transforms",
        modules=(),
        packages=(heretic.INSTALL_SPEC,),
        locked=_abliteration_locked,
        # Its own environment: heretic holds Optuna below 5 and the engine's search needs 5.
        program=heretic.program,
    ),
    AddonSpec(
        name="vllm-export",
        title="vLLM Quantization",
        description="Quantize trained models for vLLM serving (FP8, AWQ, 4-bit) via llm-compressor.",
        category="Export",
        modules=(),
        extra="vllm-export",
        # Its own environment, where `actuator export --vllm` runs it: its pins cannot share ours.
        program=llmcompressor.python,
    ),
    AddonSpec(
        name="vllm",
        title="vLLM",
        description=(
            "Checks a copy made for a vLLM server in vLLM itself: how close it stays to the full "
            "model, and how fast it answers."
        ),
        category="Export",
        # Actuator's `vllm` extra, which the check of a vLLM copy names (eval/quantized.py).
        modules=("vllm",),
        packages=("vllm>=0.15,<=0.30.0; platform_system == 'Linux'",),
        extra="vllm",
        unavailable=_linux_only("vLLM"),
    ),
    AddonSpec(
        name="speculative",
        title="Speculative Draft Head (SpecForge)",
        description=(
            "Train EAGLE-3 and MTP speculative decoding draft heads in an isolated "
            "Linux CUDA environment via SpecForge (MIT)."
        ),
        category="Export",
        modules=("specforge",),
        packages=(draft_head.INSTALL_SPEC,),
        unavailable=_linux_cuda_only("Speculative Draft Head (SpecForge)"),
        # Its own environment without host-torch pinning: SpecForge pins its own PyTorch stack.
        program=speculative_python,
        pin_host_torch=False,
    ),
    AddonSpec(
        name="unsloth",
        title="Unsloth Engine",
        description="Optional alternative training engine for text and vision models, in an environment of its own (x86_64 Linux with NVIDIA GPU).",
        category="Engines",
        modules=(),
        packages=(),
        unavailable=_linux_x86_64_only("Unsloth Engine"),
        # Its own environment: Unsloth caps TRL and Transformers below Actuator's own engine's.
        program=unsloth_adapter.python,
    ),
    AddonSpec(
        name="rl",
        title="Agentic RL & Verifiers",
        description="Multi-turn RL environments, verifiers & OpenEnv adapters, math verification, and vLLM rollout engine (vLLM on Linux).",
        category="Training",
        modules=("verifiers", "math_verify", "websockets", "httpx"),
        linux_modules=("vllm",),
        packages=(
            "vllm>=0.23,<0.35; platform_system == 'Linux'",
            "math-verify>=0.5.2",
            "verifiers>=0.5.0,<0.6",
            "websockets>=15",
            "httpx>=0.27",
        ),
    ),
    AddonSpec(
        name="harness",
        title="Agent Harness Suite (All-in-One)",
        description="Everything agent tasks use, in one install: Harbor Agent Tasks, the Tool-Call Safety Guard and the Harness Optimizers.",
        category="Agent Harness",
        modules=("harbor", "openenv", "atif_scan", "starlette", "uvicorn", "httpx", "gepa", "skillopt"),
        extra="harness",
        unavailable=_all_guards(
            _conflict_unsloth_vs_guard("Agent Harness Suite", target="harness"),
            _python_312_only("Agent Harness Suite"),
        ),
    ),
    AddonSpec(
        name="science",
        title="Science Verifiers",
        description="Symbolic math, unit conversion, chemistry, and scientific computation verifiers (SymPy, Pint, RDKit, SciPy).",
        category="Training",
        modules=("sympy", "pint", "rdkit", "scipy"),
        extra="science",
        packages=(
            "sympy>=1.13,<2",
            "pint>=0.24,<1",
            "rdkit>=2024.9",
            "scipy>=1.14,<2",
        ),
    ),
    AddonSpec(
        name="embed",
        title="Embeddings & Rerankers",
        description="Fine-tune bi-encoder text embedding models (with Matryoshka dimensions) and cross-encoder search rerankers via SentenceTransformers.",
        category="Training",
        modules=("sentence_transformers",),
        extra="embed",
        packages=(
            "sentence-transformers>=6.0,<7",
        ),
    ),
    AddonSpec(
        name="harbor",
        title="Harbor Agent Tasks",
        description="Runs agent tasks with automatic pass/fail checks inside Docker containers, and records every step the agent takes (Harbor and OpenEnv). Needs Docker 28 or newer on Linux.",
        category="Agent Harness",
        modules=("harbor", "openenv"),
        extra="harbor",
        unavailable=_python_312_only("Harbor Agent Tasks"),
    ),
    AddonSpec(
        name="safeagents",
        title="Tool-Call Safety Guard",
        description="Checks every command an agent is about to run, on this computer, and blocks unsafe ones.",
        category="Agent Harness",
        modules=("atif_scan", "starlette", "uvicorn", "httpx"),
        extra="safeagents",
        unavailable=_conflict_unsloth_vs_guard("Tool-Call Safety Guard", target="safeagents"),
    ),
    AddonSpec(
        name="optimize",
        title="Harness Optimizers (GEPA & SkillOpt)",
        description="Improve an agent's instructions and skills from its mistakes, without training the model (GEPA and SkillOpt; Linux with Docker).",
        category="Agent Harness",
        modules=("gepa", "skillopt"),
        extra="optimize",
    ),
    AddonSpec(
        name="track",
        title="Experiment Tracking",
        description="Log live runs to Trackio and TensorBoard.",
        category="Observability",
        modules=("trackio", "tensorboard"),
        extra="track",
    ),
)

ENGINE = AddonSpec(
    name=engine.ADDON,
    title="Training Engine",
    description=(
        "What this computer needs to train models, judge them, chat with them and export them: "
        "PyTorch, Transformers and TRL, the engine for this computer, and llama.cpp's export "
        "tools."
    ),
    category="Engines",
    modules=(),
    packages=(),
)
"""The training engine, whose packages are this machine's (:func:`actuator.engine.requirements`)
and whose installed state is :func:`engine_missing`'s."""

ADDONS_BY_NAME: dict[str, AddonSpec] = {spec.name: spec for spec in (ENGINE, *ADDON_CATALOG)}

SIZE_TIMEOUT = 120.0
"""The longest the package index's resolution is waited for before the size is ``None``."""
HEAD_TIMEOUT = 15.0
"""The longest a file's server is waited for when asked its size (:func:`_sizes`)."""


def uv_command() -> str | None:
    """``uv``: on ``PATH``, else beside this environment's Python (where ``pip install uv`` and
    an installer that keeps it with the environment put it), else in the folders uv's own
    installer and Homebrew put it, which a terminal's ``PATH`` may not hold."""
    found = shutil.which("uv")
    if found:
        return found
    beside = engine.program(Path(sys.prefix), "uv")
    if beside.is_file():
        return str(beside)
    program = "uv.exe" if os.name == "nt" else "uv"
    for folder in (
        Path.home() / ".local" / "bin",
        Path.home() / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ):
        if (folder / program).is_file():
            return str(folder / program)
    return None


def _torch_backend() -> list[str]:
    """uv's ``--torch-backend auto`` (the CUDA build for this machine's driver, as the installer
    picks it), except on a Mac, where PyPI's default build is the one (``scripts/install.sh``)."""
    return [] if platform.system() == "Darwin" else ["--torch-backend", "auto"]


def _wheel_rank(url: str, order: dict[Any, int]) -> int | None:
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    # The address spells a build's "+" as %2B (PyTorch's index: torch-2.13.0%2Bcu132-...whl).
    name = urllib.parse.unquote(url.rsplit("/", 1)[-1].split("#", 1)[0])
    try:
        tags = parse_wheel_filename(name)[3]
    except InvalidWheelFilename:
        return None
    ranks = [order[tag] for tag in tags if tag in order]
    return min(ranks) if ranks else None


def _sizes(urls: list[str]) -> list[int | None]:
    """Each file's size as its server answers a HEAD request (``Content-Length``), asked together,
    each within :data:`HEAD_TIMEOUT`; ``None`` for one whose size cannot be had."""
    from concurrent.futures import ThreadPoolExecutor

    def size(url: str) -> int | None:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "actuator"})
        try:
            with urllib.request.urlopen(request, timeout=HEAD_TIMEOUT) as answer:
                length = answer.headers.get("Content-Length")
        except (OSError, ValueError):
            return None
        return int(length) if length is not None and str(length).isdigit() else None

    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(len(urls), 8)) as pool:
        return list(pool.map(size, urls))


def _tools_failure(exc: OSError) -> str:
    """What the engine's install says where its packages are in and only llama.cpp's export
    tools are not: that this computer trains, which part is missing and why, and what installs
    it. Offline mode is said as the app's own switch, with turning it off as the first step; an
    error the release's server answered with, as that; a failure to reach it (``urllib``'s, a
    timeout, a dropped connection), as that; any other keeps its own words (a checksum that
    does not match, a folder that cannot be written)."""
    from actuator.actuators._gguf_tools import offline

    then = "Try Again installs them."
    if offline(asked=True):
        why = "Actuator is set to work offline"
        then = "Turn Offline off in Settings, then choose Try Again."
    elif isinstance(exc, urllib.error.HTTPError):
        why = f"github.com answered the download with an error ({exc.code})"
    elif isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        why = "this computer could not reach github.com to download them"
    else:
        why = str(exc).rstrip(".")
    return (
        "This computer can train now. One part of the engine was not installed: llama.cpp's "
        f"export tools, which saving a model as one file needs. The reason: {why}. {then}"
    )


def packages_download(requirements: list[str]) -> int | None:
    """The bytes installing ``requirements`` here downloads, from the package index: uv resolves
    them for this Python (``uv pip compile --format pylock.toml``, which lists each file with its
    size, PEP 751), and each package not installed at that version counts the wheel pip would
    take for this interpreter (the best of ``packaging.tags.sys_tags``), or its source archive
    where no wheel fits. A file the lock lists with its address and no size (PyTorch's own index
    lists none, for torch, torchvision, torchao and triton's CUDA builds) is sized as its server
    answers for it (:func:`_sizes`), as the engine's llama.cpp tools are
    (``engine.tools_download``). ``None`` where uv or ``packaging`` is not here, the resolution
    fails, or a file's size cannot be had either way."""
    uv = uv_command()
    if uv is None:
        return None
    try:
        import tomllib

        from packaging.markers import Marker
        from packaging.tags import sys_tags
    except ImportError:
        return None
    with tempfile.TemporaryDirectory(prefix="actuator-engine-size-") as scratch:
        listed, lock = Path(scratch) / "requirements.txt", Path(scratch) / "pylock.toml"
        listed.write_text("\n".join(requirements) + "\n", encoding="utf-8")
        try:
            subprocess.run(
                [uv, "pip", "compile", str(listed), "--format", "pylock.toml", "--python",
                 sys.executable, "--quiet", "-o", str(lock), *_torch_backend()],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=SIZE_TIMEOUT,
            )
            document = tomllib.loads(lock.read_text(encoding="utf-8"))
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    order = {tag: rank for rank, tag in enumerate(sys_tags())}
    total = 0
    unsized: list[str] = []
    for package in document.get("packages", ()):
        marker = package.get("marker")
        if marker and not Marker(marker).evaluate():
            continue
        try:
            if importlib.metadata.version(package["name"]) == package.get("version"):
                continue
        except importlib.metadata.PackageNotFoundError:
            pass
        ranked = [
            (rank, wheel)
            for wheel in package.get("wheels", ())
            if (rank := _wheel_rank(str(wheel.get("url") or wheel.get("name") or ""), order))
            is not None
        ]
        chosen = min(ranked, key=lambda pair: pair[0])[1] if ranked else package.get("sdist")
        size = (chosen or {}).get("size")
        if isinstance(size, int):
            total += size
        elif isinstance((chosen or {}).get("url"), str):
            unsized.append(chosen["url"])
        else:
            return None
    asked = _sizes(unsized)
    if any(size is None for size in asked):
        return None
    return total + sum(size for size in asked if size is not None)


_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _applies(requirement: str) -> bool | None:
    """Whether ``requirement``'s marker holds here (``True`` without one); ``None`` where it has
    one and ``packaging`` is not installed to read it."""
    _, _, raw_marker = requirement.partition(";")
    marker = raw_marker.strip()
    if not marker:
        return True
    try:
        from packaging.markers import Marker
    except ImportError:
        return None
    return Marker(marker).evaluate()


def _takes(requirement: str, installed: str) -> bool:
    """Whether ``requirement``'s versions take the ``installed`` one; ``True`` where
    ``packaging`` is not here to read it."""
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        return True
    try:
        return Requirement(requirement).specifier.contains(installed, prereleases=True)
    except InvalidRequirement:
        return True


def engine_missing() -> list[str] | None:
    """The distributions the engine installs here that are not installed, or not at a version
    this Actuator takes (``[]`` when all are): an update of Actuator that needs a newer TRL than
    the one installed asks for the engine again, which installs it. llama.cpp's tools are named
    ``llama.cpp`` among them; ``None`` where the requirements cannot be read
    (:func:`actuator.engine.requirements`). A requirement whose marker cannot be read is not
    counted: the training engine itself has none."""
    wanted = engine.requirements()
    if wanted is None:
        return None
    absent = []
    for requirement in wanted:
        if not _applies(requirement):
            continue
        name = _NAME.match(requirement)
        if name is None:
            continue
        try:
            installed = importlib.metadata.version(name.group(1))
        except importlib.metadata.PackageNotFoundError:
            absent.append(name.group(1))
            continue
        if not _takes(requirement, installed):
            absent.append(name.group(1))
    if engine.tools_missing():
        absent.append("llama.cpp")
    return absent


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def ready_beside(spec: AddonSpec) -> bool:
    """Whether an add-on in an environment of its own is installed: its program is there and,
    where that program is the environment's Python (llm-compressor's), so are the distributions
    the add-on installs. An environment made but never filled (an install that failed or was
    stopped after making it) reads not installed, so it is installed again rather than taken as
    done. Where what the add-on installs cannot be read (Actuator run from its source), the
    program alone says."""
    assert spec.program is not None
    program = spec.program()
    if not program.is_file():
        return False
    if program.stem.lower() not in ("python", "python3"):
        return True
    folder = program.parent.parent
    sites = [
        str(site)
        for site in (*folder.glob("lib/python*/site-packages"), *folder.glob("Lib/site-packages"))
    ]
    wanted = list(spec.packages) if spec.packages else (engine.requirements(extra=spec.name) or [])
    names = set()
    for requirement in wanted:
        match = _NAME.match(requirement)
        if match and _applies(requirement) is not False and _normal(match.group(1)) != "torch":
            names.add(_normal(match.group(1)))
    if not names:
        return True
    found = {
        _normal(dist.metadata["Name"] or "") for dist in importlib.metadata.distributions(path=sites)
    }
    return names <= found


def _check_installed(spec: AddonSpec) -> tuple[bool, str | None]:
    """Return ``(installed, version_or_path)`` using fast metadata/spec checks."""
    if spec.program is not None:
        if spec.name == "unsloth":
            # Installed where the engine has an environment to train in: its own, made for this
            # Actuator, or one an earlier release made beside it whose TRL Unsloth still takes.
            ready = unsloth_adapter.environment_problem() is None
            return ready, unsloth_adapter.installed_version() if ready else None
        return ready_beside(spec), None
    required = spec.modules + (spec.linux_modules if platform.system() == "Linux" else ())
    pkgs = spec_packages(spec)
    found_versions: list[str] = []
    for mod in required:
        if importlib.util.find_spec(mod) is not None:
            ver = None
            for dist_name in (mod, mod.replace("_", "-"), *pkgs):
                pkg = (
                    dist_name.partition(";")[0]
                    .split("[")[0]
                    .split(">")[0]
                    .split("<")[0]
                    .split("=")[0]
                    .strip()
                )
                if not pkg:
                    continue
                try:
                    ver = importlib.metadata.version(pkg)
                    break
                except importlib.metadata.PackageNotFoundError:
                    continue
            found_versions.append(ver or "installed")
    if len(found_versions) == len(required):
        return True, found_versions[0] if found_versions else None
    return False, None


def _own_environment(spec: AddonSpec) -> list[list[str]]:
    """The commands that install an add-on in an environment of its own, as
    ``scripts/install.sh`` installs heretic: a virtual environment where its program goes, made
    from this Python; Actuator's extra named as the add-on, read from Actuator's own metadata;
    and this environment's torch where it has one, so both run one build (``--torch-backend``
    as the engine's)."""
    assert spec.program is not None
    packages = spec_packages(spec) or (engine.requirements(extra=spec.name) or [])
    if spec.name == "unsloth" and packages:
        packages = _unsloth_packages()
    if not packages:
        flag = f"--with-{'llmcompressor' if spec.name == 'vllm-export' else spec.name}"
        raise ActuatorRefusal(
            f"Actuator is not installed as a package here (it runs from its source), so what "
            f"{spec.title} installs cannot be read from it; make an Actuator environment that "
            f"has it with Actuator's installer: {installer_command(flag)}."
        )
    index: list[str] = []
    if spec.pin_host_torch:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            torch = importlib.metadata.version("torch")
            packages.append(f"torch=={torch}")
            build = torch.partition("+")[2]  # cu128, cpu, rocm6.4: a build PyTorch's index alone has
            if build:  # pip finds it there (uv's --torch-backend picks that index itself)
                index = ["--extra-index-url", f"https://download.pytorch.org/whl/{build}"]
    folder = spec.program().parent.parent
    python = engine.program(folder, "python")
    # An Unsloth an earlier release installed in this environment goes once its own is made:
    # the engine no longer runs it, and its TRL cap no longer holds here.
    leftovers = (
        [name for name in ("unsloth", "unsloth_zoo") if _installed_here(name)]
        if spec.name == "unsloth"
        else []
    )
    uv = uv_command()
    if uv:
        torch_backend = _torch_backend() if spec.pin_host_torch else []
        return [
            [uv, "venv", "--allow-existing", "--python", sys.executable, str(folder)],
            [uv, "pip", "install", "--python", str(python), *torch_backend, *packages],
            *([[uv, "pip", "uninstall", "--python", sys.executable, *leftovers]] if leftovers else []),
        ]
    return [
        [sys.executable, "-m", "venv", str(folder)],
        [str(python), "-m", "pip", "install", *index, *packages],
        *([[sys.executable, "-m", "pip", "uninstall", "-y", *leftovers]] if leftovers else []),
    ]


def _installed_here(name: str) -> bool:
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _unsloth_packages() -> list[str]:
    """What the Unsloth Engine add-on installs in Unsloth's environment, as the installer's
    ``--with-unsloth`` does: Actuator's ``[unsloth]`` extra (the training stage's libraries,
    with the TRL and Transformers versions Unsloth takes) of this very Actuator, so the training
    runs the code that checks and judges it (``unsloth.environment_problem``): from the folder,
    file or address it was installed from where it came from one (PEP 610's
    ``direct_url.json``: a checkout, a built wheel), else from the package index at its version;
    with ``harbor``, which plays container task sets in the training, where this environment
    has it. No vLLM: the TRL Unsloth takes supports vLLM up to 0.30.0, below what this torch
    runs. There is no lock in an installed package, so the rest resolve to the newest releases
    those requirements and Unsloth's own take, beside this environment's torch
    (:func:`_own_environment`)."""
    version = importlib.metadata.version("actuator-train")
    extras = ["unsloth", *(["harbor"] if importlib.util.find_spec("harbor") is not None else [])]
    named = f"actuator-train[{','.join(extras)}]"
    source = None
    with contextlib.suppress(importlib.metadata.PackageNotFoundError, OSError, ValueError):
        recorded = importlib.metadata.distribution("actuator-train").read_text("direct_url.json")
        source = json.loads(recorded).get("url") if recorded else None
    return [f"{named} @ {source}" if isinstance(source, str) and source else f"{named}=={version}"]


@dataclass
class InstallRecord:
    install_id: str
    addon: str
    status: str = "installing"  # installing | installed | failed
    exit_code: int | None = None
    error: str | None = None
    lines: list[str] = field(default_factory=list)


class AddonManager:
    """Tracks add-on availability and executes background installations with SSE progress."""

    def __init__(
        self,
        events: EventBus | None = None,
        *,
        command_builder: Any | None = None,
        download_size: Any | None = None,
    ) -> None:
        self._events = events or EventBus()
        self._lock = threading.Lock()
        self._installs: dict[str, InstallRecord] = {}
        self._command_builder = command_builder
        self._download_size = download_size  # () -> bytes or None, in place of the index's
        # Learned off the request (``server.learned``): asking the package index and llama.cpp's
        # releases takes the network's time, which no screen waits for.
        self._size = Learned(
            self._learn_size, changed=lambda: self._events.publish("addons.changed", {})
        )

    def _engine_installed(self) -> bool:
        missing = engine_missing()
        if missing is None:  # no metadata to read: the engine's own modules decide
            return engine.unavailable("trl") is None and not engine.tools_missing()
        return not missing

    def download_bytes(self) -> int | None:
        """What installing the engine downloads now (:func:`packages_download` and the llama.cpp
        tools' :func:`actuator.engine.tools_download`); ``0`` when it is installed; ``None``
        where either cannot be worked out, while it is being worked out, and with Offline on,
        when the network is not asked. Learned as :class:`~actuator.server.learned.Learned`
        learns: kept until an install, an unknown one asked again after a minute."""
        from actuator.server.settings import offline_now

        if self._engine_installed():
            return 0
        if offline_now():
            return None
        return self._size.get("engine")

    def _learn_size(self, _key: str) -> int | None:
        if self._download_size is not None:
            return self._download_size()
        requirements = engine.requirements()
        if requirements is None:
            return None
        packages, tools = packages_download(requirements), engine.tools_download()
        return None if packages is None or tools is None else packages + tools

    def _engine_entry(self, record: InstallRecord | None, *, sized: bool) -> dict[str, Any]:
        installed = self._engine_installed()
        status = "installed" if installed else (record.status if record else "not_installed")
        entry = {
            "name": ENGINE.name,
            "title": ENGINE.title,
            "description": ENGINE.description,
            "category": ENGINE.category,
            "installed": installed,
            # This computer trains with what it has, even where a part (llama.cpp's export tools,
            # the judge's or search's libraries) is still to install.
            "ready": installed or engine.unavailable() is None,
            "version": None,
            "status": status,
            "available": True,
            "unavailable_reason": None,
            "locked": False,
            "locked_reason": None,
            "packages": engine.requirements() or [],
            "install_id": record.install_id if record else None,
            "error": record.error if record and not installed else None,
            "for": engine.for_words(),
        }
        if sized:
            entry["download_bytes"] = 0 if installed else self.download_bytes()
        return entry

    def list_addons(self, *, sized: bool = True) -> list[dict[str, Any]]:
        """Every add-on, the engine first; ``sized=False`` leaves out the engine's
        ``download_bytes``, which asks the package index (the doctor's list)."""
        result = []
        with self._lock:
            records = dict(self._installs)
        result.append(self._engine_entry(records.get(ENGINE.name), sized=sized))
        for spec in ADDON_CATALOG:
            installed, version = _check_installed(spec)
            rec = records.get(spec.name)
            status = "installed" if installed else (rec.status if rec else "not_installed")
            reason = spec.unavailable() if spec.unavailable is not None else None
            if reason is None:
                reason = _active_install_conflict(spec, records)
            locked_reason = spec.locked() if spec.locked is not None else None
            result.append(
                {
                    "name": spec.name,
                    "title": spec.title,
                    "description": spec.description,
                    "category": spec.category,
                    "installed": installed,
                    "version": version,
                    "status": status,
                    "available": reason is None,
                    "unavailable_reason": reason,
                    "locked": locked_reason is not None,
                    "locked_reason": locked_reason,
                    "packages": spec_packages(spec),
                    "install_id": rec.install_id if rec else None,
                    "error": rec.error if rec and not installed else None,
                }
            )
        return result

    def get_addon(self, name: str) -> dict[str, Any]:
        if name not in ADDONS_BY_NAME:
            raise ActuatorRefusal(
                f"Unknown add-on {name!r}; available add-ons are {sorted(ADDONS_BY_NAME)}"
            )
        return next(item for item in self.list_addons(sized=False) if item["name"] == name)

    def _commands(self, spec: AddonSpec) -> list[list[str]]:
        """The commands that install ``spec``: uv's, else pip's (after ``ensurepip`` where this
        environment has no pip)."""
        if self._command_builder is not None:
            return [list(self._command_builder(spec))]
        if spec.program is not None:
            return _own_environment(spec)
        raw_packages = spec_packages(spec)
        packages = [
            pkg.partition(";")[0].strip() if _applies(pkg) is True else pkg
            for pkg in raw_packages
            if _applies(pkg) is not False
        ]
        backend: list[str] = []
        if spec is ENGINE:
            requirements = engine.requirements()
            if requirements is None:
                raise ActuatorRefusal(
                    f"Actuator is not installed as a package here (it runs from its source), so "
                    f"the engine's requirements cannot be read from it; install them with "
                    f"{engine.command()}."
                )
            packages, backend = requirements, _torch_backend()
        elif not packages:
            raise ActuatorRefusal(
                f"No installable packages were resolved for {spec.title} on this platform."
            )
        uv = uv_command()
        if uv:
            return [[uv, "pip", "install", "--python", sys.executable, *backend, *packages]]
        install = [sys.executable, "-m", "pip", "install", *packages]
        if importlib.util.find_spec("pip") is None:
            return [[sys.executable, "-m", "ensurepip", "--upgrade"], install]
        return [install]

    def start_install(self, name: str) -> dict[str, Any]:
        spec = ADDONS_BY_NAME.get(name)
        if spec is None:
            raise ActuatorRefusal(
                f"Unknown add-on {name!r}; available add-ons are {sorted(ADDONS_BY_NAME)}"
            )
        if spec.locked is not None:
            locked_reason = spec.locked()
            if locked_reason is not None:
                raise ActuatorRefusal(locked_reason, code="addon_locked")
        if spec.unavailable is not None:
            reason = spec.unavailable()
            if reason is not None:
                raise ActuatorRefusal(reason, code="addon_unavailable")
        if spec is ENGINE:
            installed, version = self._engine_installed(), None
        else:
            installed, version = _check_installed(spec)
        if installed:
            return {
                "addon": name,
                "status": "installed",
                "already_installed": True,
                "version": version,
                "install_id": None,
            }
        with self._lock:
            conflict = _active_install_conflict(spec, self._installs)
            if conflict is not None:
                raise ActuatorRefusal(conflict, code="addon_unavailable")
            existing = self._installs.get(name)
            if existing is not None and existing.status == "installing":
                return {
                    "addon": name,
                    "status": "installing",
                    "already_installed": False,
                    "install_id": existing.install_id,
                }
            record = InstallRecord(install_id=str(uuid.uuid4()), addon=name)
            self._installs[name] = record

        thread = threading.Thread(
            target=self._run_install, args=(spec, record), daemon=True, name=f"addon-{name}"
        )
        thread.start()
        return {
            "addon": name,
            "status": "installing",
            "already_installed": False,
            "install_id": record.install_id,
        }

    def _run_install(self, spec: AddonSpec, record: InstallRecord) -> None:
        self._emit(record, f"Installing {spec.title}...")
        try:
            code = 0
            for cmd in self._commands(spec):
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line:
                        self._emit(record, line)
                code = proc.wait()
                if code != 0:
                    break
            if code == 0 and spec is ENGINE and self._command_builder is None:
                try:
                    engine.install_tools(lambda line: self._emit(record, line))
                except OSError as exc:
                    raise OSError(_tools_failure(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - every failure ends the install, said plainly
            with self._lock:
                record.status = "failed"
                record.exit_code = -1
                record.error = str(exc) if isinstance(exc, (OSError, ActuatorRefusal)) else (
                    f"{type(exc).__name__}: {exc}"
                )
            self._emit(record, str(exc))
            self._finished(spec)
            self._events.publish(
                "addon.done",
                {"addon": spec.name, "status": "failed", "exit_code": -1, "error": record.error},
            )
            return

        self._finished(spec)
        with self._lock:
            record.exit_code = code
            if code == 0:
                record.status = "installed"
                record.error = None
            else:
                record.status = "failed"
                record.error = record.lines[-1] if record.lines else f"installer exited {code}"
        self._events.publish(
            "addon.done",
            {
                "addon": spec.name,
                "status": record.status,
                "exit_code": code,
                "error": record.error,
            },
        )

    def _finished(self, spec: AddonSpec) -> None:
        """What an install changed is read afresh: the import system's view of the
        environment, and the engine's download size."""
        importlib.invalidate_caches()
        self._size.forget()

    def _emit(self, record: InstallRecord, line: str) -> None:
        with self._lock:
            record.lines.append(line)
            if len(record.lines) > 500:
                record.lines = record.lines[-500:]
        self._events.publish(
            "addon.log",
            {"addon": record.addon, "install_id": record.install_id, "line": line},
        )

    def get_record(self, name: str) -> InstallRecord | None:
        with self._lock:
            return self._installs.get(name)

    async def stream_install(self, name: str, *, stopping: ShutdownSignal | None = None):
        """Async generator of SSE dicts for an add-on install; it ends when ``stopping`` is set (the
        server is stopping)."""
        if name not in ADDONS_BY_NAME:
            raise ActuatorRefusal(f"Unknown add-on {name!r}")
        stopping = stopping or ShutdownSignal()
        sub = self._events.subscribe()
        try:
            rec = self.get_record(name)
            sent = 0
            if rec is not None:
                for line in list(rec.lines):
                    sent += 1
                    yield {"event": "log", "data": {"addon": name, "line": line}}
                if rec.status in ("installed", "failed"):
                    yield {
                        "event": "done",
                        "data": {
                            "addon": name,
                            "status": rec.status,
                            "exit_code": rec.exit_code,
                            "error": rec.error,
                        },
                    }
                    return
            else:
                info = await asyncio.to_thread(self.get_addon, name)
                if info["installed"]:
                    yield {"event": "done", "data": {"addon": name, "status": "installed"}}
                    return
            _, queue = sub
            while True:
                try:
                    msg = await stopping.wait(queue.get(), timeout=15.0)
                except Stopping:
                    return
                except TimeoutError:
                    yield {"event": "ping", "data": {"addon": name}}
                    continue
                if msg.get("addon") != name:
                    continue
                if msg["type"] == "addon.log":
                    yield {"event": "log", "data": {"addon": name, "line": msg["line"]}}
                elif msg["type"] == "addon.done":
                    yield {"event": "done", "data": msg}
                    return
        finally:
            self._events.unsubscribe(sub)
