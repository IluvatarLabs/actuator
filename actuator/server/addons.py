# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Studio add-ons: installation status and background uv/pip installer."""

from __future__ import annotations

import asyncio
import http.client
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
import urllib.parse
import urllib.request
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.adapters import llmcompressor
from actuator.adapters.trl import unsloth
from actuator.doors import heretic
from actuator.errors import ActuatorRefusal, install_command, installer_command
from actuator.server import settings
from actuator.server.web import EventBus, Learned, ShutdownSignal

_CATALOG = json.loads(Path(__file__).with_name("studio_catalog.json").read_text(encoding="utf-8"))
SIZE_TIMEOUT = 120.0
HEAD_TIMEOUT = 15.0


@dataclass(frozen=True)
class AddonSpec:
    name: str
    title: str
    description: str
    category: str
    modules: tuple[str, ...] = ()
    linux_modules: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    program: Callable[[], Path] | None = None
    packages: tuple[str, ...] | None = None


_OWN_ENV: dict[str, dict[str, Any]] = {
    "heretic": {"program": heretic.program, "packages": (heretic.INSTALL_SPEC,)},
    "vllm-export": {"program": llmcompressor.python},
    "unsloth": {"program": unsloth.python, "packages": ()},
}
ENGINE = AddonSpec(
    engine.ADDON,
    "Training Engine",
    "PyTorch, Transformers, TRL, the platform training engine, and llama.cpp export tools.",
    "Engines",
    packages=(),
)
ADDON_CATALOG = tuple(
    AddonSpec(
        row["name"],
        row["title"],
        row["description"],
        row["category"],
        tuple(row.get("modules", ())),
        tuple(row.get("linux_modules", ())),
        tuple(row.get("needs", ())),
        **_OWN_ENV.get(row["name"], {}),
    )
    for row in _CATALOG["addons"]
)
ADDONS_BY_NAME = {spec.name: spec for spec in (ENGINE, *ADDON_CATALOG)}


def addon(name: str) -> AddonSpec:
    if name not in ADDONS_BY_NAME:
        known = ", ".join(sorted(ADDONS_BY_NAME))
        raise ActuatorRefusal(f"Unknown add-on {name!r}; the add-ons are {known}")
    return ADDONS_BY_NAME[name]


def unavailable(spec: AddonSpec) -> str | None:
    system = platform.system()
    machine = platform.machine()
    title = spec.title.partition(" (")[0]
    here = f"(this is {system} {machine})"
    if "no unsloth" in spec.needs and importlib.util.find_spec("unsloth") is not None:
        return (
            f"{title} conflicts with Unsloth (unsloth caps transformers<=5.18.0 while atif-scan "
            "requires huggingface-hub>=2.0); use a separate venv."
        )
    if "x86_64 linux" in spec.needs and (
        system != "Linux" or machine.lower() not in ("x86_64", "amd64")
    ):
        return f"{title} requires x86_64 Linux with an NVIDIA GPU {here}."
    if "linux" in spec.needs and system != "Linux":
        return f"{title} requires Linux with an NVIDIA GPU {here}."
    if "python 3.12" in spec.needs and sys.version_info < (3, 12):
        return f"{title} requires Python 3.12+ (found {sys.version_info.major}.{sys.version_info.minor})."
    return None


def _locked(spec: AddonSpec) -> str | None:
    return (
        settings.ABLITERATION_LOCKED_REASON
        if spec.name == "heretic" and not settings.abliteration_allowed()
        else None
    )


def _packages(spec: AddonSpec) -> list[str]:
    if spec is ENGINE:
        return engine.requirements() or []
    if spec.packages is not None:
        return list(spec.packages)
    return engine.extra_requirements(spec.name, source=True) or []


def _version(name: str) -> str | None:
    with suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version(name)
    return None


def ready_beside(spec: AddonSpec) -> bool:
    assert spec.program is not None
    folder = spec.program().parent.parent
    sites = (*folder.glob("lib/python*/site-packages"), *folder.glob("Lib/site-packages"))
    return spec.program().is_file() and all(
        any((s / n).is_dir() for s in sites) for n in spec.modules
    )


def _installed(spec: AddonSpec) -> tuple[bool, str | None]:
    if spec is ENGINE:
        if engine.unavailable("trl") is not None or engine.tools_missing():
            return False, None
        from packaging.requirements import Requirement

        for need in map(Requirement, engine.requirements() or ()):
            if need.marker is not None and not need.marker.evaluate():
                continue
            found = _version(need.name)
            if not found or not need.specifier.contains(found, prereleases=True):
                return False, None
        return True, None
    if spec.name == "unsloth":
        ready = unsloth.environment_problem() is None
        return ready, unsloth.installed_version() if ready else None
    if spec.program is not None:
        return ready_beside(spec), None
    modules = spec.modules + (spec.linux_modules if platform.system() == "Linux" else ())
    if any(importlib.util.find_spec(m) is None for m in modules):
        return False, None
    return True, _version(modules[0]) or "installed"


def uv_command() -> str | None:
    home = Path.home()
    places = [
        engine.program(Path(sys.prefix), "uv").parent,
        home / ".local/bin",
        home / ".cargo/bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]
    return shutil.which("uv") or shutil.which("uv", path=os.pathsep.join(map(str, places)))


def _pip(
    python: str,
    action: str,
    packages: Sequence[str],
    *,
    uv: Sequence[str] = (),
    pip: Sequence[str] = (),
) -> list[str]:
    program = uv_command()
    if program:
        return [program, "pip", action, "--python", python, *uv, *packages]
    return [python, "-m", "pip", action, *pip, *packages]


def _unsloth_package() -> str:
    extras = ["unsloth", *(["harbor"] if importlib.util.find_spec("harbor") else [])]
    named = f"actuator-train[{','.join(extras)}]"
    dist = importlib.metadata.distribution("actuator-train")
    with suppress(OSError, ValueError, AttributeError):
        src = json.loads(dist.read_text("direct_url.json") or "{}").get("url")
        if src and isinstance(src, str):
            return f"{named} @ {src}"
    return f"{named}=={dist.version}"


def _torch_backend() -> tuple[str, ...]:
    return () if platform.system() == "Darwin" else ("--torch-backend", "auto")


def _wheel_rank(url: str, order: dict[Any, int]) -> int | None:
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    name = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
    try:
        tags = parse_wheel_filename(name)[3]
    except InvalidWheelFilename:
        return None
    ranks = [order[tag] for tag in tags if tag in order]
    return min(ranks) if ranks else None


def _pick_artifact(package: dict[str, Any], order: dict[Any, int]) -> dict[str, Any] | None:
    best_rank: int | None = None
    best_wheel: dict[str, Any] | None = None
    for wheel in package.get("wheels", ()):
        ref = str(wheel.get("url") or wheel.get("name") or "")
        rank = _wheel_rank(ref, order)
        if rank is not None and (best_rank is None or rank < best_rank):
            best_rank = rank
            best_wheel = wheel
    return best_wheel if best_wheel is not None else package.get("sdist")


def _sizes(urls: list[str]) -> list[int | None]:
    if not urls:
        return []

    def head_size(url: str) -> int | None:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "actuator"})
        try:
            with urllib.request.urlopen(req, timeout=HEAD_TIMEOUT) as answer:
                length = answer.headers.get("Content-Length")
        except (OSError, ValueError, EOFError, http.client.HTTPException):
            return None
        return int(length) if length is not None and str(length).isdigit() else None

    with ThreadPoolExecutor(max_workers=min(len(urls), 8)) as pool:
        return list(pool.map(head_size, urls))


def packages_download(requirements: list[str]) -> int | None:
    """Estimate bytes to download for ``requirements`` via ``uv pip compile --format pylock.toml``."""
    if not requirements:
        return 0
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
        cmd = [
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
        ]
        try:
            subprocess.run(
                cmd,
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
        pkg_name = package.get("name")
        installed_ver = _version(pkg_name) if isinstance(pkg_name, str) else None
        if installed_ver is not None and installed_ver == package.get("version"):
            continue
        chosen = _pick_artifact(package, order) or {}
        size = chosen.get("size")
        if isinstance(size, int):
            total += size
        elif isinstance(chosen.get("url"), str):
            unsized.append(chosen["url"])
        else:
            return None
    asked = _sizes(unsized)
    if any(size is None for size in asked):
        return None
    return total + sum(size for size in asked if size is not None)


def _commands(spec: AddonSpec) -> list[list[str]]:
    backend = _torch_backend()
    if spec.program is None:
        pkgs = _packages(spec)
        if not pkgs:
            cmd = engine.command() if spec is ENGINE else install_command(spec.name)
            raise ActuatorRefusal(
                f"Actuator runs from source here; install {spec.title} with {cmd}."
            )
        install = _pip(sys.executable, "install", pkgs, uv=backend if spec is ENGINE else ())
        return (
            [install]
            if uv_command() or importlib.util.find_spec("pip")
            else [[sys.executable, "-m", "ensurepip", "--upgrade"], install]
        )
    pkgs = _packages(spec) or engine.requirements(extra=spec.name) or []
    if not pkgs:
        flag = "llmcompressor" if spec.name == "vllm-export" else spec.name
        raise ActuatorRefusal(
            f"Actuator runs from source here; install {spec.title} with {installer_command(f'--with-{flag}')}."
        )
    if spec.name == "unsloth":
        pkgs = [_unsloth_package()]
    index: tuple[str, ...] = ()
    torch_ver = _version("torch")
    if torch_ver:
        pkgs.append(f"torch=={torch_ver}")
        build = torch_ver.partition("+")[2]
        if build:
            index = ("--extra-index-url", f"https://download.pytorch.org/whl/{build}")
    folder = spec.program().parent.parent
    uv = uv_command()
    make = (
        [uv, "venv", "--allow-existing", "--python", sys.executable, str(folder)]
        if uv
        else [sys.executable, "-m", "venv", str(folder)]
    )
    cmds = [
        make,
        _pip(str(engine.program(folder, "python")), "install", pkgs, uv=backend, pip=index),
    ]
    if spec.name == "unsloth":
        here = [n for n in ("unsloth", "unsloth_zoo") if importlib.util.find_spec(n)]
        if here:
            cmds.append(_pip(sys.executable, "uninstall", here, pip=("-y",)))
    return cmds


@dataclass
class Install:
    addon: str
    install_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "installing"
    exit_code: int | None = None
    error: str | None = None
    lines: list[str] = field(default_factory=list)

    def ended(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("addon", "status", "exit_code", "error")}


class AddonManager:
    """Installed add-on registry and per-addon background installers."""

    def __init__(
        self,
        events: EventBus | None = None,
        *,
        download_size: Callable[[], int | None] | None = None,
        stopping: threading.Event | None = None,
    ) -> None:
        self._events = events or EventBus()
        self._lock = threading.Lock()
        self._installs: dict[str, Install] = {}
        self._download_size = download_size
        self._size = Learned(
            self._learn_size,
            lambda: self._events.publish("addons.changed", {}),
            stopping or threading.Event(),
            preload=False,
        )

    def download_bytes(self) -> int | None:
        if _installed(ENGINE)[0]:
            return 0
        if settings.offline_now():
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

    def list_addons(self, *, sized: bool = True) -> list[dict[str, Any]]:
        out = []
        for spec in ADDONS_BY_NAME.values():
            inst = self._installs.get(spec.name)
            installed, version = _installed(spec)
            reason = unavailable(spec)
            locked = _locked(spec)
            entry = {
                "name": spec.name,
                "title": spec.title,
                "description": spec.description,
                "category": spec.category,
                "installed": installed,
                "version": version,
                "status": "installed" if installed else (inst.status if inst else "not_installed"),
                "available": reason is None,
                "unavailable_reason": reason,
                "locked": locked is not None,
                "locked_reason": locked,
                "packages": _packages(spec),
                "install_id": inst.install_id if inst else None,
                "error": inst.error if inst and not installed else None,
            }
            if spec is ENGINE:
                entry |= {
                    "ready": installed or engine.unavailable() is None,
                    "for": engine.for_words(),
                }
                if sized:
                    entry["download_bytes"] = 0 if installed else self.download_bytes()
            out.append(entry)
        return out

    def start_install(self, name: str) -> dict[str, Any]:
        spec = addon(name)
        locked = _locked(spec)
        if locked is not None:
            raise ActuatorRefusal(locked, code="addon_locked")
        reason = unavailable(spec)
        if reason is not None:
            raise ActuatorRefusal(reason, code="addon_unavailable")
        installed, version = _installed(spec)
        if installed:
            return {
                "addon": name,
                "status": "installed",
                "already_installed": True,
                "version": version,
                "install_id": None,
            }
        with self._lock:
            inst = self._installs.get(name)
            if inst is None or inst.status != "installing":
                inst = self._installs[name] = Install(name)
                threading.Thread(
                    target=self._run, args=(spec, inst), daemon=True, name=f"addon-{name}"
                ).start()
        return {
            "addon": name,
            "status": "installing",
            "already_installed": False,
            "install_id": inst.install_id,
        }

    def _run(self, spec: AddonSpec, install: Install) -> None:
        install.lines.append(f"Installing {spec.title}...")
        code = 0
        error = None
        try:
            for cmd in _commands(spec):
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                for raw in proc.stdout or ():
                    line = raw.rstrip("\r\n")
                    if line:
                        install.lines.append(line)
                code = proc.wait()
                if code:
                    error = install.lines[-1]
                    break
            if not code and spec is ENGINE:
                try:
                    engine.install_tools(install.lines.append)
                except OSError as exc:
                    raise OSError(
                        f"Engine installed, but llama.cpp export tools failed ({exc}). Try Again installs them."
                    ) from exc
        except Exception as exc:
            code = -1
            error = (
                str(exc)
                if isinstance(exc, (OSError, ActuatorRefusal))
                else f"{type(exc).__name__}: {exc}"
            )
            install.lines.append(str(exc))
        importlib.invalidate_caches()
        self._size.forget()
        with self._lock:
            install.exit_code = code
            install.status = "failed" if code else "installed"
            install.error = error
        self._events.publish("addon.done", install.ended())

    async def stream_install(
        self, name: str, stopping: ShutdownSignal
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        if name not in self._installs and (await asyncio.to_thread(_installed, addon(name)))[0]:
            yield "done", {"addon": name, "status": "installed"}
            return
        seen = 0
        quiet = 0
        while True:
            inst = self._installs.get(name)
            lines = inst.lines[seen:] if inst else []
            for line in lines:
                yield "log", {"addon": name, "line": line}
            if inst and inst.status != "installing":
                yield "done", inst.ended()
                return
            seen += len(lines)
            quiet = 0 if lines else quiet + 1
            if quiet and quiet % 60 == 0:
                yield "ping", {"addon": name}
            await stopping.wait(timeout=0.25)
