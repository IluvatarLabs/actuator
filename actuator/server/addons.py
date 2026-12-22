# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""1-Click In-App Add-On status detection and on-demand installation via ``uv``/``pip``."""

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
    pin_host_torch: bool = True
    extra: str | None = None


_EXTRA_SUFFIX = re.compile(
    r"^(?:(?P<marker>.+?)\s+and\s+)?extra\s*==\s*[\"'](?P<extra>[^\"']+)[\"']$"
)
_EXTRA_PREFIX = re.compile(r"^extra\s*==\s*[\"'](?P<extra>[^\"']+)[\"']\s+and\s+(?P<marker>.+)$")
_SELF_EXTRA = re.compile(r"^actuator-train\[([^\]]+)\]$", re.IGNORECASE)
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_UNSLOTH_SAFEAGENTS_DETAIL = (
    "unsloth caps transformers<=5.17.0 while atif-scan requires huggingface-hub>=2.0"
)
SIZE_TIMEOUT = 120.0
HEAD_TIMEOUT = 15.0


def _strip_extra_marker(raw_marker: str, wanted: str) -> tuple[bool, str]:
    marker = raw_marker.strip()
    if not marker:
        return False, ""
    for pattern in (_EXTRA_SUFFIX, _EXTRA_PREFIX):
        match = pattern.match(marker)
        if match and match.group("extra") == wanted:
            return True, (match.group("marker") or "").strip()
    return False, ""


def _metadata_extra_specs(extra: str) -> list[str] | None:
    try:
        lines = importlib.metadata.requires("actuator-train")
    except importlib.metadata.PackageNotFoundError:
        return None
    found: list[str] = []
    for line in lines or ():
        requirement, _, raw_marker = line.partition(";")
        matched, rest = _strip_extra_marker(raw_marker, extra)
        if matched:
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
    """Resolve requirement specs for an ``actuator-train`` extra recursively."""
    if extra in _seen:
        return []
    seen = _seen | {extra}
    raw_lines = _metadata_extra_specs(extra) or _pyproject_extras().get(extra) or []
    resolved: list[str] = []
    seen_specs: set[str] = set()
    for line in raw_lines:
        req_part, _, marker_part = line.partition(";")
        req = req_part.strip()
        marker = marker_part.strip()
        self_ref = _SELF_EXTRA.match(req)
        if self_ref:
            for sub in (part.strip() for part in self_ref.group(1).split(",") if part.strip()):
                for child in extra_packages(sub, _seen=seen):
                    c_req, _, c_marker = child.partition(";")
                    c_req = c_req.strip()
                    c_marker = c_marker.strip()
                    if marker and c_marker:
                        combined = f"{c_req}; ({c_marker}) and ({marker})"
                    elif marker or c_marker:
                        combined = f"{c_req}; {marker or c_marker}"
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
    """Return live package specs for ``spec``, preferring distribution metadata / pyproject."""
    if spec is ENGINE:
        return engine.requirements() or []
    if spec.extra is not None:
        dynamic = extra_packages(spec.extra)
        if dynamic:
            return dynamic
    return list(spec.packages)


def _linux_x86_64_only(title: str) -> Callable[[], str | None]:
    return lambda: (
        None
        if (platform.system() == "Linux" and platform.machine().lower() in ("x86_64", "amd64"))
        else (
            f"{title} trains on NVIDIA GPUs and installs on x86_64 Linux only (this computer "
            f"is {platform.system()} {platform.machine()})."
        )
    )


def _linux_only(title: str) -> Callable[[], str | None]:
    return lambda: (
        None
        if platform.system() == "Linux"
        else (
            f"{title} runs on Linux with an NVIDIA graphics card (this computer is "
            f"{platform.system()} {platform.machine()})."
        )
    )


def _python_312_only(title: str) -> Callable[[], str | None]:
    return lambda: (
        None
        if sys.version_info >= (3, 12)
        else (
            f"{title} requires Python 3.12 or newer (this environment runs Python "
            f"{sys.version_info.major}.{sys.version_info.minor})."
        )
    )


def _all_guards(*checks: Callable[[], str | None]) -> Callable[[], str | None]:
    return lambda: next((r for c in checks if (r := c()) is not None), None)


def _conflict_host_unsloth(title: str) -> Callable[[], str | None]:
    return lambda: (
        (
            f"{title} cannot be installed in the same environment as Unsloth Engine ("
            f"{_UNSLOTH_SAFEAGENTS_DETAIL}). Uninstall unsloth or use a separate Python "
            f"environment to install {title}."
        )
        if importlib.util.find_spec("unsloth") is not None
        else None
    )


def _abliteration_locked() -> str | None:
    from actuator.server import settings

    return None if settings.abliteration_allowed() else settings.ABLITERATION_LOCKED_REASON


ADDON_CATALOG: tuple[AddonSpec, ...] = (
    AddonSpec(
        name="documents",
        title="Documents Reader",
        description=(
            "Convert PDF, Word (.docx), Markdown (.md, .markdown), and plain text (.txt) "
            "files into training examples."
        ),
        category="Data",
        modules=("markitdown",),
        extra="documents",
    ),
    AddonSpec(
        name="merge",
        title="Model Merging",
        description=(
            "Combine multiple checkpoints using SLERP, TIES, DARE, and linear recipes via mergekit."
        ),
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
        program=heretic.program,
    ),
    AddonSpec(
        name="vllm-export",
        title="vLLM Quantization",
        description="Quantize trained models for vLLM serving (FP8, AWQ, 4-bit) via llm-compressor.",
        category="Export",
        modules=(),
        extra="vllm-export",
        program=llmcompressor.python,
    ),
    AddonSpec(
        name="vllm",
        title="vLLM",
        category="Export",
        modules=("vllm",),
        extra="vllm",
        description=(
            "Checks a copy made for a vLLM server in vLLM itself: how close it stays to the "
            "full model, and how fast it answers."
        ),
        packages=("vllm>=0.15,<=0.30.0; platform_system == 'Linux'",),
        unavailable=_linux_only("vLLM"),
    ),
    AddonSpec(
        name="unsloth",
        title="Unsloth Engine",
        category="Engines",
        modules=(),
        packages=(),
        description=(
            "Optional alternative training engine for text and vision models, in an "
            "environment of its own (x86_64 Linux with NVIDIA GPU)."
        ),
        unavailable=_linux_x86_64_only("Unsloth Engine"),
        program=unsloth_adapter.python,
    ),
    AddonSpec(
        name="rl",
        title="Agentic RL & Verifiers",
        category="Training",
        description=(
            "Multi-turn RL environments, verifiers & OpenEnv adapters, math verification, "
            "and vLLM rollout engine (vLLM on Linux)."
        ),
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
        category="Agent Harness",
        extra="harness",
        description=(
            "Everything agent tasks use, in one install: Harbor Agent Tasks, the Tool-Call "
            "Safety Guard and the Harness Optimizers."
        ),
        modules=(
            "harbor",
            "openenv",
            "atif_scan",
            "starlette",
            "uvicorn",
            "httpx",
            "gepa",
            "skillopt",
        ),
        unavailable=_all_guards(
            _conflict_host_unsloth("Agent Harness Suite"), _python_312_only("Agent Harness Suite")
        ),
    ),
    AddonSpec(
        name="science",
        title="Science Verifiers",
        description=(
            "Symbolic math, unit conversion, chemistry, and scientific computation verifiers "
            "(SymPy, Pint, RDKit, SciPy)."
        ),
        category="Training",
        modules=("sympy", "pint", "rdkit", "scipy"),
        extra="science",
        packages=("sympy>=1.13,<2", "pint>=0.24,<1", "rdkit>=2024.9", "scipy>=1.14,<2"),
    ),
    AddonSpec(
        name="embed",
        title="Embeddings & Rerankers",
        description=(
            "Fine-tune bi-encoder text embedding models (with Matryoshka dimensions) and "
            "cross-encoder search rerankers via SentenceTransformers."
        ),
        category="Training",
        modules=("sentence_transformers",),
        extra="embed",
        packages=("sentence-transformers>=6.0,<7",),
    ),
    AddonSpec(
        name="harbor",
        title="Harbor Agent Tasks",
        description=(
            "Runs agent tasks with automatic pass/fail checks inside Docker containers, and "
            "records every step the agent takes (Harbor and OpenEnv). Needs Docker 28 or "
            "newer on Linux."
        ),
        category="Agent Harness",
        modules=("harbor", "openenv"),
        extra="harbor",
        unavailable=_python_312_only("Harbor Agent Tasks"),
    ),
    AddonSpec(
        name="safeagents",
        title="Tool-Call Safety Guard",
        description=(
            "Checks every command an agent is about to run, on this computer, and blocks "
            "unsafe ones."
        ),
        category="Agent Harness",
        modules=("atif_scan", "starlette", "uvicorn", "httpx"),
        extra="safeagents",
        unavailable=_conflict_host_unsloth("Tool-Call Safety Guard"),
    ),
    AddonSpec(
        name="optimize",
        title="Harness Optimizers (GEPA & SkillOpt)",
        description=(
            "Improve an agent's instructions and skills from its mistakes, without training "
            "the model (GEPA and SkillOpt; Linux with Docker)."
        ),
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
        "PyTorch, Transformers and TRL, the engine for this computer, and llama.cpp's export tools."
    ),
    category="Engines",
    modules=(),
    packages=(),
)

ADDONS_BY_NAME: dict[str, AddonSpec] = {spec.name: spec for spec in (ENGINE, *ADDON_CATALOG)}


def uv_command() -> str | None:
    """Locate ``uv`` on PATH, beside this Python, or in standard user/Homebrew bin folders."""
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
    return [] if platform.system() == "Darwin" else ["--torch-backend", "auto"]


def _wheel_rank(url: str, order: dict[Any, int]) -> int | None:
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    name = urllib.parse.unquote(url.rsplit("/", 1)[-1].split("#", 1)[0])
    try:
        tags = parse_wheel_filename(name)[3]
    except InvalidWheelFilename:
        return None
    ranks = [order[tag] for tag in tags if tag in order]
    return min(ranks) if ranks else None


def _sizes(urls: list[str]) -> list[int | None]:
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
    """Estimate bytes to download for ``requirements`` via ``uv pip compile --format pylock.toml``."""
    uv = uv_command()
    if uv is None:
        return None
    try:
        from packaging.markers import Marker
        from packaging.tags import sys_tags
    except ImportError:
        return None
    with tempfile.TemporaryDirectory(prefix="actuator-engine-size-") as scratch:
        listed = Path(scratch) / "requirements.txt"
        lock = Path(scratch) / "pylock.toml"
        listed.write_text("\n".join(requirements) + "\n", encoding="utf-8")
        try:
            subprocess.run(
                [
                    uv,
                    "pip",
                    "compile",
                    str(listed),
                    "--format",
                    "pylock.toml",
                    "--python",
                    sys.executable,
                    "--quiet",
                    "-o",
                    str(lock),
                    *_torch_backend(),
                ],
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
    unsized = []
    for package in document.get("packages", ()):
        marker = package.get("marker")
        if marker and not Marker(marker).evaluate():
            continue
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            if importlib.metadata.version(package["name"]) == package.get("version"):
                continue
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


def _applies(requirement: str) -> bool | None:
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
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        return True
    try:
        return Requirement(requirement).specifier.contains(installed, prereleases=True)
    except InvalidRequirement:
        return True


def engine_missing() -> list[str] | None:
    """Distributions required by the training engine that are missing or out-of-spec."""
    wanted = engine.requirements()
    if wanted is None:
        return None
    absent: list[str] = []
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
    """Whether an isolated-environment add-on's program and required packages are installed."""
    assert spec.program is not None
    program = spec.program()
    if not program.is_file():
        return False
    if program.stem.lower() not in ("python", "python3"):
        return True
    folder = program.parent.parent
    sites = [
        str(s)
        for s in (*folder.glob("lib/python*/site-packages"), *folder.glob("Lib/site-packages"))
    ]
    wanted = list(spec.packages) if spec.packages else (engine.requirements(extra=spec.name) or [])
    names = {
        _normal(match.group(1))
        for requirement in wanted
        if (match := _NAME.match(requirement))
        and _applies(requirement) is not False
        and _normal(match.group(1)) != "torch"
    }
    if not names:
        return True
    found = {
        _normal(dist.metadata["Name"] or "")
        for dist in importlib.metadata.distributions(path=sites)
    }
    return names <= found


def _check_installed(spec: AddonSpec) -> tuple[bool, str | None]:
    """Return ``(installed, version_or_path)`` using fast metadata/spec checks."""
    if spec.program is not None:
        if spec.name == "unsloth":
            ready = unsloth_adapter.environment_problem() is None
            return ready, unsloth_adapter.installed_version() if ready else None
        return ready_beside(spec), None
    required = spec.modules + (spec.linux_modules if platform.system() == "Linux" else ())
    pkgs = spec_packages(spec)
    found_versions: list[str] = []
    for mod in required:
        if importlib.util.find_spec(mod) is None:
            continue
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


def _installed_here(name: str) -> bool:
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _unsloth_packages() -> list[str]:
    """Package spec for installing Actuator's ``[unsloth]`` extra in Unsloth's own venv."""
    version = importlib.metadata.version("actuator-train")
    extras = ["unsloth", *(["harbor"] if importlib.util.find_spec("harbor") is not None else [])]
    named = f"actuator-train[{','.join(extras)}]"
    source = None
    with contextlib.suppress(importlib.metadata.PackageNotFoundError, OSError, ValueError):
        recorded = importlib.metadata.distribution("actuator-train").read_text("direct_url.json")
        source = json.loads(recorded).get("url") if recorded else None
    return [f"{named} @ {source}" if isinstance(source, str) and source else f"{named}=={version}"]


def _own_environment(spec: AddonSpec) -> list[list[str]]:
    """Commands to create and populate an isolated virtual environment for ``spec``."""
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
            build = torch.partition("+")[2]
            if build:
                index = ["--extra-index-url", f"https://download.pytorch.org/whl/{build}"]
    folder = spec.program().parent.parent
    python = engine.program(folder, "python")
    leftovers = (
        [n for n in ("unsloth", "unsloth_zoo") if _installed_here(n)]
        if spec.name == "unsloth"
        else []
    )
    uv = uv_command()
    if uv:
        torch_backend = _torch_backend() if spec.pin_host_torch else []
        return [
            [uv, "venv", "--allow-existing", "--python", sys.executable, str(folder)],
            [uv, "pip", "install", "--python", str(python), *torch_backend, *packages],
            *(
                [[uv, "pip", "uninstall", "--python", sys.executable, *leftovers]]
                if leftovers
                else []
            ),
        ]
    return [
        [sys.executable, "-m", "venv", str(folder)],
        [str(python), "-m", "pip", "install", *index, *packages],
        *([[sys.executable, "-m", "pip", "uninstall", "-y", *leftovers]] if leftovers else []),
    ]


@dataclass
class InstallRecord:
    install_id: str
    addon: str
    status: str = "installing"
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
        self._installs = {}
        self._command_builder = command_builder
        self._download_size = download_size
        self._size = Learned(
            self._learn_size, changed=lambda: self._events.publish("addons.changed", {})
        )

    def _engine_installed(self) -> bool:
        missing = engine_missing()
        if missing is None:
            return engine.unavailable("trl") is None and not engine.tools_missing()
        return not missing

    def download_bytes(self) -> int | None:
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
        packages = packages_download(requirements)
        tools = engine.tools_download()
        return None if packages is None or tools is None else packages + tools

    def _engine_entry(self, record: InstallRecord | None, *, sized: bool) -> dict[str, Any]:
        installed = self._engine_installed()
        status = "installed" if installed else (record.status if record else "not_installed")
        entry: dict[str, Any] = {
            "name": ENGINE.name,
            "title": ENGINE.title,
            "description": ENGINE.description,
            "category": ENGINE.category,
            "installed": installed,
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
        """List every add-on with the training engine first."""
        with self._lock:
            records = dict(self._installs)
        result = [self._engine_entry(records.get(ENGINE.name), sized=sized)]
        for spec in ADDON_CATALOG:
            installed, version = _check_installed(spec)
            rec = records.get(spec.name)
            status = "installed" if installed else (rec.status if rec else "not_installed")
            reason = spec.unavailable() if spec.unavailable is not None else None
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
            packages = requirements
            backend = _torch_backend()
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
        installed, version = (
            (self._engine_installed(), None) if spec is ENGINE else _check_installed(spec)
        )
        if installed:
            return {
                "addon": name,
                "status": "installed",
                "already_installed": True,
                "version": version,
                "install_id": None,
            }
        with self._lock:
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
        threading.Thread(
            target=self._run_install, args=(spec, record), daemon=True, name=f"addon-{name}"
        ).start()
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
        except Exception as exc:
            with self._lock:
                record.status = "failed"
                record.exit_code = -1
                record.error = (
                    str(exc)
                    if isinstance(exc, (OSError, ActuatorRefusal))
                    else f"{type(exc).__name__}: {exc}"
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
            record.status = "installed" if code == 0 else "failed"
            record.error = (
                None
                if code == 0
                else (record.lines[-1] if record.lines else f"installer exited {code}")
            )
        self._events.publish(
            "addon.done",
            {"addon": spec.name, "status": record.status, "exit_code": code, "error": record.error},
        )

    def _finished(self, spec: AddonSpec) -> None:
        importlib.invalidate_caches()
        self._size.forget()

    def _emit(self, record: InstallRecord, line: str) -> None:
        with self._lock:
            record.lines.append(line)
            if len(record.lines) > 500:
                record.lines = record.lines[-500:]
        self._events.publish(
            "addon.log", {"addon": record.addon, "install_id": record.install_id, "line": line}
        )

    def get_record(self, name: str) -> InstallRecord | None:
        with self._lock:
            return self._installs.get(name)

    async def stream_install(self, name: str, *, stopping: ShutdownSignal | None = None):
        if name not in ADDONS_BY_NAME:
            raise ActuatorRefusal(f"Unknown add-on {name!r}")
        stopping = stopping or ShutdownSignal()
        sub = self._events.subscribe()
        try:
            rec = self.get_record(name)
            if rec is not None:
                for line in list(rec.lines):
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
