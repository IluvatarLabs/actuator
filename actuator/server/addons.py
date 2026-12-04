"""1-Click In-App Add-On status detection and on-demand installation via ``uv``/``pip``.

Desktop and web users never need to run terminal commands or clone repositories to unlock
optional features like document conversion, model merging, refusal removal, vLLM export,
Unsloth backend, RL environments, or experiment tracking.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import platform
import shutil
import subprocess
import sys
import threading
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.server.jobs import EventBus, _now

_IS_APPLE_SILICON = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


@dataclass(frozen=True)
class AddonSpec:
    name: str
    title: str
    description: str
    category: str
    modules: tuple[str, ...]
    packages: tuple[str, ...]
    tool_dir: str | None = None
    bundled_desktop: bool = False


ADDON_CATALOG: tuple[AddonSpec, ...] = (
    AddonSpec(
        name="documents",
        title="Documents Reader",
        description="Convert PDF, Word (.docx), PowerPoint (.pptx), and Excel (.xlsx) files into training examples.",
        category="Data",
        modules=("markitdown",),
        packages=("markitdown[docx,pdf]>=0.1.9,<0.2",),
        bundled_desktop=True,
    ),
    AddonSpec(
        name="mlx",
        title="Apple Silicon MLX Trainer",
        description="Native Apple Silicon training and evaluation via mlx-lm and mlx-lm-lora.",
        category="Engines",
        modules=("mlx_lm", "mlx_lm_lora"),
        packages=("mlx-lm", "mlx-lm-lora"),
        bundled_desktop=_IS_APPLE_SILICON,
    ),
    AddonSpec(
        name="cuda",
        title="NVIDIA CUDA Fast-Path",
        description="PyTorch, Transformers, TRL, PEFT, bitsandbytes 4-bit QLoRA, and datasets for NVIDIA GPUs.",
        category="Engines",
        modules=("torch", "transformers", "trl", "peft", "bitsandbytes", "datasets"),
        packages=("torch", "transformers", "trl", "peft", "bitsandbytes", "datasets"),
    ),
    AddonSpec(
        name="trl",
        title="PyTorch / TRL Trainer",
        description="Core PyTorch, Transformers, TRL, PEFT, and datasets training engine (CUDA, MPS, or CPU).",
        category="Engines",
        modules=("torch", "transformers", "trl", "peft", "datasets"),
        packages=("torch", "transformers", "trl", "peft", "datasets"),
        bundled_desktop=not _IS_APPLE_SILICON,
    ),
    AddonSpec(
        name="merge",
        title="Model Merging",
        description="Combine multiple checkpoints using SLERP, TIES, DARE, and linear recipes via mergekit.",
        category="Transforms",
        modules=("mergekit",),
        packages=("mergekit>=0.1.5,<0.2",),
    ),
    AddonSpec(
        name="heretic",
        title="Refusal Removal",
        description="Directional refusal removal (abliteration) for open models.",
        category="Transforms",
        modules=("heretic",),
        packages=("heretic-llm",),
        tool_dir="heretic",
    ),
    AddonSpec(
        name="vllm-export",
        title="vLLM Quantization",
        description="Quantize trained models for vLLM serving (FP8, AWQ, 4-bit) via llm-compressor.",
        category="Export",
        modules=("llmcompressor",),
        packages=("llmcompressor",),
        tool_dir="llm-compressor",
    ),
    AddonSpec(
        name="unsloth",
        title="Unsloth Engine",
        description="Optional alternative training engine for text and vision models.",
        category="Engines",
        modules=("unsloth",),
        packages=("unsloth>=2026.11",),
    ),
    AddonSpec(
        name="rl",
        title="Agentic RL & Verifiers",
        description="Multi-turn RL environments, verifiers adapter, and vLLM rollout engine.",
        category="Training",
        modules=("verifiers",),
        packages=("verifiers",),
    ),
    AddonSpec(
        name="track",
        title="Experiment Tracking",
        description="Log live runs to Trackio and TensorBoard.",
        category="Observability",
        modules=("trackio", "tensorboard"),
        packages=("trackio>=0.44,<0.45", "tensorboard>=2.21,<3"),
    ),
)

ADDONS_BY_NAME: dict[str, AddonSpec] = {spec.name: spec for spec in ADDON_CATALOG}


def _check_installed(spec: AddonSpec) -> tuple[bool, str | None]:
    """Return ``(installed, version_or_path)`` using fast metadata/spec checks."""
    found_versions: list[str] = []
    for mod in spec.modules:
        if importlib.util.find_spec(mod) is not None:
            ver = None
            for dist_name in (mod, mod.replace("_", "-"), *spec.packages):
                pkg = dist_name.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip()
                if not pkg:
                    continue
                try:
                    ver = importlib.metadata.version(pkg)
                    break
                except importlib.metadata.PackageNotFoundError:
                    continue
            found_versions.append(ver or "installed")
    if len(found_versions) == len(spec.modules):
        return True, found_versions[0]

    if spec.tool_dir:
        beside = Path(sys.prefix).parent / spec.tool_dir
        if beside.is_dir():
            return True, str(beside)
    return False, None


@dataclass
class InstallRecord:
    install_id: str
    addon: str
    status: str = "installing"  # installing | installed | failed
    started_at: str = field(default_factory=_now)
    finished_at: str | None = None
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
    ) -> None:
        self._events = events or EventBus()
        self._lock = threading.Lock()
        self._installs: dict[str, InstallRecord] = {}
        self._command_builder = command_builder

    def list_addons(self) -> list[dict[str, Any]]:
        result = []
        with self._lock:
            records = dict(self._installs)
        for spec in ADDON_CATALOG:
            installed, version = _check_installed(spec)
            rec = records.get(spec.name)
            status = "installed" if installed else (rec.status if rec else "not_installed")
            result.append(
                {
                    "name": spec.name,
                    "title": spec.title,
                    "description": spec.description,
                    "category": spec.category,
                    "installed": installed,
                    "version": version,
                    "status": status,
                    "bundled_desktop": spec.bundled_desktop,
                    "packages": list(spec.packages),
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
        return next(item for item in self.list_addons() if item["name"] == name)

    def _build_command(self, spec: AddonSpec) -> list[str]:
        if self._command_builder is not None:
            return list(self._command_builder(spec))
        uv = shutil.which("uv")
        if uv is None:
            for candidate in (
                Path.home() / ".local" / "bin" / "uv",
                Path.home() / ".cargo" / "bin" / "uv",
                Path("/opt/homebrew/bin/uv"),
                Path("/usr/local/bin/uv"),
            ):
                if candidate.is_file():
                    uv = str(candidate)
                    break
        if uv:
            return [uv, "pip", "install", "--python", sys.executable, *spec.packages]
        return [sys.executable, "-m", "pip", "install", *spec.packages]

    def start_install(self, name: str) -> dict[str, Any]:
        spec = ADDONS_BY_NAME.get(name)
        if spec is None:
            raise ActuatorRefusal(
                f"Unknown add-on {name!r}; available add-ons are {sorted(ADDONS_BY_NAME)}"
            )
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
        cmd = self._build_command(spec)
        self._emit(record, f"Installing {spec.title}...")
        try:
            proc = subprocess.Popen(
                cmd,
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
        except OSError as exc:
            with self._lock:
                record.status = "failed"
                record.exit_code = -1
                record.error = str(exc)
                record.finished_at = _now()
            self._events.publish(
                "addon.done",
                {"addon": spec.name, "status": "failed", "error": record.error},
            )
            return

        with self._lock:
            record.exit_code = code
            record.finished_at = _now()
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

    async def stream_install(self, name: str, *, shutdown_signal: Any | None = None):
        """Async generator of SSE dicts for an add-on install."""
        if name not in ADDONS_BY_NAME:
            raise ActuatorRefusal(f"Unknown add-on {name!r}")
        sub = self._events.subscribe()
        stop_sub = shutdown_signal.subscribe() if shutdown_signal is not None else None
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
                info = self.get_addon(name)
                if info["installed"]:
                    yield {"event": "done", "data": {"addon": name, "status": "installed"}}
                    return
            _, queue = sub
            stop_ev = stop_sub[1] if stop_sub is not None else None
            while True:
                if shutdown_signal is not None and shutdown_signal.is_set:
                    return
                if stop_ev is not None:
                    get_task = asyncio.create_task(queue.get())
                    stop_task = asyncio.create_task(stop_ev.wait())
                    try:
                        done, pending = await asyncio.wait(
                            (get_task, stop_task),
                            timeout=15.0,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                            with suppress(asyncio.CancelledError):
                                await task
                        if not done:
                            yield {"event": "ping", "data": {"addon": name}}
                            continue
                        if stop_task in done:
                            return
                        msg = get_task.result()
                    except asyncio.CancelledError:
                        for task in (get_task, stop_task):
                            if not task.done():
                                task.cancel()
                        raise
                else:
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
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
            if shutdown_signal is not None and stop_sub is not None:
                shutdown_signal.unsubscribe(stop_sub)
