"""Speculative draft-head training block (EAGLE-3 and MTP) wrapping MIT SpecForge.

Runs ``specforge train`` and ``specforge export`` inside Actuator's isolated
Linux-CUDA ``speculative`` add-on virtual environment (``<sys.prefix>/speculative``),
failing loudly with an actionable install hint on non-Linux-CUDA hosts or when
the ``speculative`` add-on is absent.

Optionally converts exported EAGLE-3 draft checkpoints to GGUF via bundled
``llama.cpp`` ``convert_hf_to_gguf.py --target-model-dir <hf_dir>`` strictly for
``llama.cpp``'s four supported EAGLE-3 architectures, refusing unsupported
architectures upfront.

Pure stdlib at import time (zero ``torch`` imports).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml

from actuator.audit.evidence import digest_file, write_with_digest
from actuator.errors import ActuatorRefusal

__all__ = [
    "ADDON_NAME",
    "DEFAULT_MOONCAKE_MASTER_PORT",
    "DEFAULT_MOONCAKE_URL",
    "DEFAULT_SGLANG_URL",
    "DRAFT_HEAD_RECEIPT_FILE",
    "DRAFT_HEAD_SCHEMA",
    "EAGLE3_GGUF_ARCHITECTURES",
    "INSTALL_SPEC",
    "SERVICE_PREFLIGHT_TIMEOUT",
    "SUPPORTED_METHODS",
    "DraftHeadResult",
    "build_export_command",
    "build_launch_commands",
    "build_specforge_config",
    "convert_eagle3_to_gguf",
    "env_dir",
    "find_completed_checkpoint",
    "manual_install_command",
    "preflight_specforge_services",
    "program",
    "resolve_service_endpoints",
    "train_draft_head",
]

DRAFT_HEAD_SCHEMA = "actuator.draft_head/v1"
DRAFT_HEAD_RECEIPT_FILE = "draft_head_receipt.json"
ADDON_NAME = "speculative"
INSTALL_SPEC = "specforge==0.2.0"
"""MIT-licensed sgl-project/SpecForge pinned to PyPI 0.2.0 (aligned with the `speculative` add-on)."""

DEFAULT_SGLANG_URL = "http://127.0.0.1:30000"
DEFAULT_MOONCAKE_URL = "http://127.0.0.1:35880/metadata"
DEFAULT_MOONCAKE_MASTER_PORT = 35551
SERVICE_PREFLIGHT_TIMEOUT = 3.0

SUPPORTED_METHODS: tuple[str, ...] = ("eagle3", "mtp")

EAGLE3_GGUF_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "LlamaForCausalLMEagle3",
        "Eagle3LlamaForCausalLM",
        "Eagle3Speculator",
        "Eagle3DraftModel",
    }
)
"""Exact four EAGLE-3 draft architectures registered in bundled llama.cpp convert_hf_to_gguf.py."""


@dataclass(frozen=True)
class DraftHeadResult:
    """Summary returned by :func:`train_draft_head`."""

    draft_dir: Path
    receipt_path: Path
    method: str
    target_model: str
    target_digest: str | None
    gguf_path: Path | None
    launch_commands: dict[str, str]


def env_dir() -> Path:
    """Directory holding the isolated Linux-CUDA ``speculative`` (SpecForge) venv."""
    override = os.environ.get("ACTUATOR_SPECULATIVE_ENV", "").strip()
    if override:
        return Path(override).expanduser()
    return Path(sys.prefix) / ADDON_NAME


def program() -> Path:
    """Path to the ``specforge`` executable inside the isolated ``speculative`` venv."""
    from actuator.engine import program as in_environment

    return in_environment(env_dir(), "specforge")


def manual_install_command() -> str:
    """Valid CLI command to create the isolated ``speculative`` venv and install SpecForge."""
    from actuator.engine import program as in_environment

    target_env = env_dir()
    target_py = in_environment(target_env, "python")
    return (
        f"uv venv {shlex.quote(str(target_env))} && "
        f"uv pip install --python {shlex.quote(str(target_py))} {shlex.quote(INSTALL_SPEC)}"
    )


def _digest_target(path: Path) -> str | None:
    if not path.exists():
        return None
    if path.is_file():
        return digest_file(path)
    from actuator.actuators.export import inspect_artifact

    return inspect_artifact(path).digest


_STEP_DIR_RE = re.compile(r"-step(\d+)$")


def find_completed_checkpoint(
    checkpoints_dir: str | Path,
    *,
    run_id: str | None = None,
) -> Path:
    """Locate the latest completed SpecForge checkpoint directory under ``checkpoints_dir``.

    Mirrors ``specforge.export.checkpoint_io.resolve_training_state`` and
    ``specforge.checkpoint.resolve.resolve_run_directory``: checks ``{run_id}-latest``
    (or any single ``*-latest``), then the highest ``*-step<N>`` directory containing
    ``training_state.pt`` or model weights, then ``checkpoints_dir`` itself.
    """
    root = Path(checkpoints_dir).expanduser()
    if not root.is_dir():
        raise ActuatorRefusal(
            f"SpecForge checkpoint directory does not exist: {root}.",
            code="runtime_failed",
            facts={"checkpoints_dir": str(root)},
        )

    def _has_checkpoint_payload(candidate: Path) -> bool:
        if not candidate.is_dir():
            return False
        if (candidate / "training_state.pt").is_file():
            return True
        if (candidate / "model.safetensors").is_file() or (candidate / "pytorch_model.bin").is_file():
            return True
        return any(candidate.glob("*.safetensors"))

    if run_id:
        preferred = root / f"{run_id}-latest"
        if preferred.exists():
            resolved = preferred.resolve()
            if _has_checkpoint_payload(resolved):
                return resolved

    latest_dirs: list[Path] = []
    for child in sorted(root.glob("*-latest")):
        resolved = child.resolve()
        if _has_checkpoint_payload(resolved) and resolved not in latest_dirs:
            latest_dirs.append(resolved)
    if len(latest_dirs) == 1:
        return latest_dirs[0]

    step_candidates: list[tuple[int, Path]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        match = _STEP_DIR_RE.search(child.name)
        if match and _has_checkpoint_payload(child):
            if run_id and not child.name.startswith(f"{run_id}-step"):
                continue
            step_candidates.append((int(match.group(1)), child.resolve()))
    if not step_candidates and run_id:
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            match = _STEP_DIR_RE.search(child.name)
            if match and _has_checkpoint_payload(child):
                step_candidates.append((int(match.group(1)), child.resolve()))
    if step_candidates:
        step_candidates.sort(key=lambda item: item[0])
        return step_candidates[-1][1]

    if _has_checkpoint_payload(root):
        return root.resolve()

    raise ActuatorRefusal(
        f"SpecForge training finished without writing a completed checkpoint under {root}.",
        code="runtime_failed",
        facts={"checkpoints_dir": str(root), "run_id": run_id},
    )


def _find_draft_config(
    checkpoint_dir: Path,
    checkpoints_dir: Path,
    target_model_dir: Path,
) -> Path:
    """Locate the draft config JSON for ``specforge export --draft-config``."""
    for candidate in (
        checkpoint_dir / "draft_config.json",
        checkpoint_dir / "config.json",
        checkpoints_dir / "draft_config.json",
        checkpoints_dir / "config.json",
        target_model_dir / "config.json",
    ):
        if candidate.is_file():
            return candidate.resolve()
    return (target_model_dir / "config.json").resolve()


def _detect_export_cli_style(specforge_bin: Path) -> str:
    """Detect whether ``specforge export`` uses the 0.2.0 ``--to`` CLI or newer ``--converter`` CLI."""
    try:
        proc = subprocess.run(
            [str(specforge_bin), "export", "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=15,
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "--converter" in help_text and "--to" not in help_text:
            return "converter"
    except Exception:
        pass
    return "to"


def build_export_command(
    specforge_bin: str | Path,
    *,
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    target_model: str | Path,
    draft_config: str | Path | None = None,
    converter: str = "sglang",
    cli_style: str = "to",
) -> list[str]:
    """Build the real ``specforge export`` CLI command for a completed checkpoint directory.

    Supports pinned ``specforge==0.2.0`` (``--to sglang --checkpoint ... --draft-config ...``)
    as well as newer SpecForge ``--converter sglang --checkpoint ... --target-model ...``.
    """
    if cli_style == "converter":
        return [
            str(specforge_bin),
            "export",
            "--checkpoint",
            str(checkpoint_dir),
            "--target-model",
            str(target_model),
            "--converter",
            converter,
            "--output-dir",
            str(output_dir),
        ]
    draft_cfg_path = (
        str(draft_config)
        if draft_config is not None
        else str(Path(target_model) / "config.json")
    )
    return [
        str(specforge_bin),
        "export",
        "--to",
        converter,
        "--checkpoint",
        str(checkpoint_dir),
        "--draft-config",
        draft_cfg_path,
        "--output-dir",
        str(output_dir),
    ]


def _normalize_http_url(raw: str, *, default_path: str = "") -> str:
    text = str(raw).strip()
    if not text:
        return text
    if "://" not in text:
        text = f"http://{text}"
    parsed = urlsplit(text)
    path = parsed.path
    if default_path and path in ("", "/"):
        path = default_path
    elif not default_path and path == "/":
        path = ""
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def _parse_host_port(addr: str, *, default_port: int) -> tuple[str, int]:
    text = str(addr).strip()
    if "://" in text:
        parsed = urlsplit(text)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port if parsed.port is not None else default_port
        return host, int(port)
    parsed = urlsplit(f"tcp://{text}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port if parsed.port is not None else default_port
    return host, int(port)


def resolve_service_endpoints(
    *,
    sglang_url: str | None = None,
    mooncake_url: str | None = None,
    mooncake_master: str | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Resolve SpecForge ``0.2.0`` service mode and external SGLang/Mooncake endpoints.

    SpecForge ``0.2.0`` supports standalone ``local_colocated`` training ONLY for offline
    precomputed hidden-states directories (``data.hidden_states_path``). Online training
    (``data.train_data_path``) requires ``deployment.mode=disaggregated`` backed by an SGLang
    capture server and Mooncake metadata/master services.
    """
    if offline:
        return {
            "mode": "offline_colocated",
            "sglang_url": None,
            "mooncake_url": None,
            "mooncake_master": None,
            "preflight_verified": True,
        }

    env_sglang = (
        os.environ.get("ACTUATOR_SPECFORGE_SGLANG_URL", "").strip()
        or os.environ.get("DISAGG_SERVER_URLS", "").split(",")[0].strip()
    )
    raw_sglang = (sglang_url or "").strip() or env_sglang or DEFAULT_SGLANG_URL
    resolved_sglang = _normalize_http_url(raw_sglang).rstrip("/")

    env_mooncake = (
        os.environ.get("ACTUATOR_SPECFORGE_MOONCAKE_URL", "").strip()
        or os.environ.get("MOONCAKE_METADATA_SERVER", "").strip()
    )
    raw_mooncake = (mooncake_url or "").strip() or env_mooncake or DEFAULT_MOONCAKE_URL
    resolved_mooncake = _normalize_http_url(raw_mooncake, default_path="/metadata")

    env_master = (
        os.environ.get("ACTUATOR_SPECFORGE_MOONCAKE_MASTER", "").strip()
        or os.environ.get("MOONCAKE_MASTER_SERVER_ADDR", "").strip()
    )
    raw_master = (mooncake_master or "").strip() or env_master
    if raw_master:
        m_host, m_port = _parse_host_port(raw_master, default_port=DEFAULT_MOONCAKE_MASTER_PORT)
        resolved_master = f"{m_host}:{m_port}"
    else:
        mc_host, _ = _parse_host_port(resolved_mooncake, default_port=35880)
        resolved_master = f"{mc_host}:{DEFAULT_MOONCAKE_MASTER_PORT}"

    return {
        "mode": "disaggregated_external",
        "sglang_url": resolved_sglang,
        "mooncake_url": resolved_mooncake,
        "mooncake_master": resolved_master,
        "preflight_verified": False,
    }


def _probe_http_endpoint(url: str, *, allow_4xx: bool, timeout: float) -> tuple[bool, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            if 200 <= status < 300 or (allow_4xx and 200 <= status < 500):
                return True, f"HTTP {status}"
            return False, f"HTTP {status}"
    except urllib.error.HTTPError as exc:
        if allow_4xx and 400 <= exc.code < 500:
            return True, f"HTTP {exc.code}"
        return False, f"HTTP {exc.code} ({exc.reason})"
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        return False, str(exc)


def _probe_tcp_endpoint(addr: str, *, default_port: int, timeout: float) -> tuple[bool, str]:
    host, port = _parse_host_port(addr, default_port=default_port)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, "TCP connected"
    except OSError as exc:
        return False, str(exc)


def preflight_specforge_services(
    services: Mapping[str, Any],
    *,
    target_model: str,
    method: str = "eagle3",
    timeout: float = SERVICE_PREFLIGHT_TIMEOUT,
) -> dict[str, Any]:
    """Verify every configured external SpecForge service endpoint before launching training.

    Raises :class:`ActuatorRefusal` with ``code="service_unavailable"`` naming the exact
    unreachable URLs and startup commands if any required endpoint is unreachable or unhealthy.
    """
    if services.get("mode") == "offline_colocated":
        return {**dict(services), "preflight_verified": True}

    sglang_url = str(services.get("sglang_url") or DEFAULT_SGLANG_URL).rstrip("/")
    mooncake_url = str(services.get("mooncake_url") or DEFAULT_MOONCAKE_URL)
    mooncake_master = str(
        services.get("mooncake_master") or f"127.0.0.1:{DEFAULT_MOONCAKE_MASTER_PORT}"
    )

    sglang_health = f"{sglang_url}/health"
    mc_probe = (
        mooncake_url
        if "?" in mooncake_url
        else f"{mooncake_url}?key=specforge-health-check"
    )

    failures: list[dict[str, str]] = []
    sg_ok, sg_detail = _probe_http_endpoint(sglang_health, allow_4xx=False, timeout=timeout)
    if not sg_ok:
        failures.append(
            {"service": "sglang", "url": sglang_health, "error": sg_detail}
        )

    mc_ok, mc_detail = _probe_http_endpoint(mc_probe, allow_4xx=True, timeout=timeout)
    if not mc_ok:
        failures.append(
            {"service": "mooncake_metadata", "url": mooncake_url, "error": mc_detail}
        )

    master_ok, master_detail = _probe_tcp_endpoint(
        mooncake_master, default_port=DEFAULT_MOONCAKE_MASTER_PORT, timeout=timeout
    )
    if not master_ok:
        failures.append(
            {"service": "mooncake_master", "url": mooncake_master, "error": master_detail}
        )

    if failures:
        sg_host, sg_port = _parse_host_port(sglang_url, default_port=30000)
        mc_host, mc_meta_port = _parse_host_port(mooncake_url, default_port=35880)
        _, mc_rpc_port = _parse_host_port(mooncake_master, default_port=DEFAULT_MOONCAKE_MASTER_PORT)
        target_q = shlex.quote(str(target_model))
        startup_commands = {
            "mooncake": (
                f"mooncake_master --enable_http_metadata_server=true "
                f"--http_metadata_server_host={mc_host} "
                f"--rpc_port={mc_rpc_port} "
                f"--http_metadata_server_port={mc_meta_port}"
            ),
            "sglang": (
                f"python -m sglang.launch_server --model-path {target_q} "
                f"--enable-spec-capture --spec-capture-method {method} "
                f"--host {sg_host} --port {sg_port}"
            ),
        }
        failed_desc = "; ".join(
            f"{item['service']} ({item['url']}): {item['error']}" for item in failures
        )
        raise ActuatorRefusal(
            f"SpecForge 0.2.0 online draft-head training requires reachable SGLang capture "
            f"and Mooncake services, but preflight failed: {failed_desc}. "
            f"Start Mooncake (`{startup_commands['mooncake']}`) and SGLang "
            f"(`{startup_commands['sglang']}`), pass --sglang-url / --mooncake-url "
            f"(or set ACTUATOR_SPECFORGE_SGLANG_URL / ACTUATOR_SPECFORGE_MOONCAKE_URL), "
            f"or pass a precomputed offline hidden-states directory to --data for standalone "
            f"local_colocated training. Nothing was written.",
            code="service_unavailable",
            facts={
                "mode": "disaggregated_external",
                "sglang_url": sglang_url,
                "mooncake_url": mooncake_url,
                "mooncake_master": mooncake_master,
                "failures": failures,
                "startup_commands": startup_commands,
            },
        )

    return {
        "mode": "disaggregated_external",
        "sglang_url": sglang_url,
        "mooncake_url": mooncake_url,
        "mooncake_master": mooncake_master,
        "preflight_verified": True,
    }


def build_specforge_config(
    *,
    target_model: str | Path,
    data_path: str | Path | None,
    method: str,
    work_dir: str | Path,
    steps: int | None = None,
    epochs: int | None = None,
    max_length: int = 2048,
    quantized_target: str | Path | None = None,
    draft_model_config: str | Path | None = None,
    server_url: str | None = None,
    sglang_url: str | None = None,
    mooncake_url: str | None = None,
    mooncake_master: str | None = None,
) -> dict[str, Any]:
    """Build a typed SpecForge ``Config`` mapping matching upstream ``specforge/config/schema.py``.

    Emits strictly validated sections (``model``, ``data``, ``training``, ``tracking``,
    ``deployment``, ``run_id``, ``output_dir``) with zero unknown top-level keys.
    ``quantized_target`` is retained for Actuator's receipt and launch commands, not written
    into SpecForge's strict schema.
    """
    del quantized_target  # Used by Actuator launch commands/receipt, never an unknown SpecForge key.
    work_root = Path(work_dir)
    checkpoints_dir = work_root / "checkpoints"
    cache_dir = work_root / "cache"
    offline = data_path is not None and Path(data_path).expanduser().is_dir()
    services = resolve_service_endpoints(
        sglang_url=sglang_url if sglang_url is not None else server_url,
        mooncake_url=mooncake_url,
        mooncake_master=mooncake_master,
        offline=offline,
    )

    model_cfg: dict[str, Any] = {
        "target_model_path": str(target_model),
        "target_backend": "sglang",
        "torch_dtype": "bfloat16",
        "embedding_key": "model.embed_tokens.weight",
    }
    if draft_model_config is not None:
        model_cfg["draft_model_config"] = str(draft_model_config)

    data_cfg: dict[str, Any] = {
        "max_length": int(max_length),
        "cache_dir": str(cache_dir),
    }
    if offline:
        data_cfg["hidden_states_path"] = str(data_path)
    else:
        data_cfg["train_data_path"] = str(data_path) if data_path is not None else ""

    training_cfg: dict[str, Any] = {
        "strategy": str(method),
        "num_epochs": int(epochs) if epochs is not None else 1,
        "batch_size": 1,
        "learning_rate": 1.0e-4,
        "role": "all" if offline else "auto",
    }
    if steps is not None:
        training_cfg["max_steps"] = int(steps)

    if offline:
        deployment_cfg: dict[str, Any] = {
            "mode": "local_colocated",
            "trainer": {
                "nnodes": 1,
                "nproc_per_node": 1,
            },
        }
    else:
        deployment_cfg = {
            "mode": "disaggregated",
            "trainer": {
                "nnodes": 1,
                "nproc_per_node": 1,
            },
            "disaggregated": {
                "control_dir": str(work_root / "control"),
                "backend": "mooncake",
                "server_urls": [str(services["sglang_url"])],
                "mooncake_metadata_server": str(services["mooncake_url"]),
                "mooncake_master_server_addr": str(services["mooncake_master"]),
            },
        }

    return {
        "model": model_cfg,
        "data": data_cfg,
        "training": training_cfg,
        "tracking": {"report_to": "none"},
        "deployment": deployment_cfg,
        "run_id": f"actuator-{method}",
        "output_dir": str(checkpoints_dir),
    }


def build_launch_commands(
    *,
    target_model: str | Path,
    draft_dir: str | Path,
    method: str,
    gguf_path: str | Path | None = None,
    quantized_target: str | Path | None = None,
) -> dict[str, str]:
    """Build ready-to-paste SGLang, vLLM, and ``llama-server`` speculative serving commands."""
    serve_target = str(quantized_target or target_model)
    target_q = shlex.quote(serve_target)
    draft_q = shlex.quote(str(draft_dir))

    if method == "eagle3":
        sglang_cmd = (
            f"python -m sglang.launch_server --model-path {target_q} "
            f"--speculative-algorithm EAGLE3 --speculative-draft-model-path {draft_q} "
            "--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
        )
        vllm_spec = json.dumps(
            {
                "method": "eagle3",
                "model": str(draft_dir),
                "num_speculative_tokens": 3,
            },
            separators=(",", ":"),
        )
        vllm_cmd = f"vllm serve {target_q} --speculative-config {shlex.quote(vllm_spec)}"
        draft_gguf = shlex.quote(str(gguf_path)) if gguf_path is not None else "<draft-eagle3.gguf>"
        llama_cmd = (
            f"llama-server -m <target.gguf> -md {draft_gguf} "
            "--spec-type draft-eagle3 --draft-max 8"
        )
        return {
            "sglang": sglang_cmd,
            "vllm": vllm_cmd,
            "llama_server": llama_cmd,
        }

    # MTP launch cards
    sglang_cmd = (
        f"python -m sglang.launch_server --model-path {target_q} "
        f"--speculative-algorithm NEXTN --speculative-draft-model-path {draft_q} "
        "--speculative-num-steps 3"
    )
    vllm_spec = json.dumps(
        {
            "method": "mtp",
            "model": str(draft_dir),
            "num_speculative_tokens": 3,
        },
        separators=(",", ":"),
    )
    vllm_cmd = f"vllm serve {target_q} --speculative-config {shlex.quote(vllm_spec)}"
    return {
        "sglang": sglang_cmd,
        "vllm": vllm_cmd,
    }


def _read_config_architectures(model_dir: Path) -> tuple[str, ...]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return ()
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if not isinstance(doc, Mapping):
        return ()
    archs = doc.get("architectures")
    if isinstance(archs, list):
        return tuple(str(a) for a in archs if isinstance(a, str))
    return ()


def convert_eagle3_to_gguf(
    draft_dir: str | Path,
    *,
    target_hf_dir: str | Path,
    gguf_out: str | Path,
) -> Path:
    """Convert an exported EAGLE-3 draft checkpoint to GGUF via bundled ``llama.cpp``.

    Refuses any draft checkpoint whose ``config.json`` architecture is not one of
    ``llama.cpp``'s four supported EAGLE-3 architectures (:data:`EAGLE3_GGUF_ARCHITECTURES`).
    """
    from actuator.actuators import _gguf_tools

    draft_path = Path(draft_dir).expanduser().resolve()
    target_path = Path(target_hf_dir).expanduser().resolve()
    out_target = Path(gguf_out).expanduser()

    if not (target_path / "config.json").is_file():
        raise ActuatorRefusal(
            f"EAGLE-3 GGUF conversion requires --target-model-dir pointing to a 16-bit HF "
            f"directory with config.json, but none was found in {target_path}. Nothing was written.",
            code="compat_conflict",
            facts={"target_hf_dir": str(target_path)},
        )

    draft_archs = _read_config_architectures(draft_path)
    if not draft_archs or not any(a in EAGLE3_GGUF_ARCHITECTURES for a in draft_archs):
        supported = ", ".join(sorted(EAGLE3_GGUF_ARCHITECTURES))
        raise ActuatorRefusal(
            f"Exported draft head in {draft_path} declares architectures {list(draft_archs)!r}, "
            f"which is not among llama.cpp's 4 supported EAGLE-3 GGUF architectures "
            f"({supported}). Nothing was written to {out_target}.",
            code="compat_conflict",
            facts={
                "draft_architectures": list(draft_archs),
                "supported_architectures": sorted(EAGLE3_GGUF_ARCHITECTURES),
            },
        )

    tools = _gguf_tools.ensure_tools()
    converter = tools / "convert" / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ActuatorRefusal(
            f"Bundled llama.cpp converter not found at {converter}. Nothing was written.",
            code="export_tools_missing",
            facts={"tool": "convert_hf_to_gguf.py", "path": str(converter)},
        )

    if out_target.suffix.lower() == ".gguf":
        outfile = out_target
        outfile.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_target.mkdir(parents=True, exist_ok=True)
        outfile = out_target / "draft-eagle3.gguf"

    cmd = [
        sys.executable,
        str(converter),
        str(draft_path),
        "--target-model-dir",
        str(target_path),
        "--outfile",
        str(outfile),
        "--outtype",
        "f16",
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0 or not outfile.is_file():
        raise ActuatorRefusal(
            f"llama.cpp EAGLE-3 GGUF conversion failed (exit {proc.returncode}).",
            code="runtime_failed",
            facts={"returncode": proc.returncode, "outfile": str(outfile)},
        )
    return outfile


def train_draft_head(
    target_model: str | Path,
    *,
    data: str | Path | None = None,
    out: str | Path,
    method: str = "eagle3",
    steps: int | None = None,
    epochs: int | None = None,
    gguf_out: str | Path | None = None,
    draft_arch: str | None = None,
    quantized_target: str | Path | None = None,
    max_length: int = 2048,
    sglang_url: str | None = None,
    mooncake_url: str | None = None,
    mooncake_master: str | None = None,
    export_anyway: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Train and export a speculative draft head (``eagle3`` or ``mtp``) via MIT SpecForge.

    Refuses non-Linux-CUDA hosts and missing ``speculative`` add-on installations loudly
    on live execution. Supports strictly read-only ``dry_run=True`` returning the planned
    SpecForge configuration, compatibility status, and launch commands.
    """
    from actuator.actuators import quantize
    from actuator.recipes import compat

    norm_method = str(method or "eagle3").strip().lower()
    if norm_method not in SUPPORTED_METHODS:
        raise ActuatorRefusal(
            f"Unsupported draft-head method {method!r}; choose one of {', '.join(SUPPORTED_METHODS)}. "
            "Nothing was written.",
            code="compat_conflict",
            facts={"method": method, "supported": list(SUPPORTED_METHODS)},
        )
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0):
        raise ActuatorRefusal(
            f"--steps must be a positive integer, got {steps!r}. Nothing was written.",
            code="compat_conflict",
            facts={"steps": steps},
        )
    if epochs is not None and (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0):
        raise ActuatorRefusal(
            f"--epochs must be a positive integer, got {epochs!r}. Nothing was written.",
            code="compat_conflict",
            facts={"epochs": epochs},
        )
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ActuatorRefusal(
            f"max_length must be a positive integer, got {max_length!r}. Nothing was written.",
            code="compat_conflict",
            facts={"max_length": max_length},
        )

    target_str = str(target_model)
    out_path = Path(out).expanduser()
    data_str = str(data) if data is not None else None
    gguf_out_str = str(gguf_out) if gguf_out is not None else None

    traits = compat.inspect_model_traits(target_str, allow_hub=not dry_run)
    report = compat.validate_block(
        "draft-head",
        traits,
        options={
            "method": norm_method,
            "data": data_str,
            "gguf_out": gguf_out_str,
            "draft_arch": draft_arch,
            "steps": steps,
            "epochs": epochs,
        },
        has_reference_16bit=(traits.artifact_kind == "hf-16bit"),
        export_anyway=export_anyway,
    )

    # Always refuse non-host model/option conflicts immediately (even on --dry-run).
    non_host_blocking = [
        issue
        for issue in report.issues
        if issue.state == "incompatible" and issue.code != "engine_unavailable"
    ]
    if non_host_blocking:
        compat.CompatReport(state="incompatible", issues=tuple(non_host_blocking)).raise_if_incompatible()

    specforge_bin = program()
    draft_dir = out_path / "draft"
    planned_gguf = (
        (Path(gguf_out_str) if Path(gguf_out_str).suffix.lower() == ".gguf" else Path(gguf_out_str) / "draft-eagle3.gguf")
        if gguf_out_str is not None
        else None
    )
    offline_mode = data_str is not None and Path(data_str).expanduser().is_dir()
    services = resolve_service_endpoints(
        sglang_url=sglang_url,
        mooncake_url=mooncake_url,
        mooncake_master=mooncake_master,
        offline=offline_mode,
    )
    sf_config = build_specforge_config(
        target_model=target_str,
        data_path=data_str,
        method=norm_method,
        work_dir=out_path,
        steps=steps,
        epochs=epochs,
        max_length=max_length,
        quantized_target=quantized_target,
        sglang_url=sglang_url,
        mooncake_url=mooncake_url,
        mooncake_master=mooncake_master,
    )
    launch_cmds = build_launch_commands(
        target_model=target_str,
        draft_dir=draft_dir,
        method=norm_method,
        gguf_path=planned_gguf,
        quantized_target=quantized_target,
    )

    plan: dict[str, Any] = {
        "schema": DRAFT_HEAD_SCHEMA,
        "dry_run": bool(dry_run),
        "method": norm_method,
        "target_model": target_str,
        "data": data_str,
        "out": str(out_path),
        "draft_dir": str(draft_dir),
        "gguf_out": gguf_out_str,
        "steps": steps,
        "epochs": epochs,
        "service_mode": services["mode"],
        "services": services,
        "compatible": report.ok,
        "compatibility": report.as_dict(),
        "addon_installed": specforge_bin.is_file(),
        "specforge_program": str(specforge_bin),
        "specforge_config": sf_config,
        "supported_gguf_architectures": sorted(EAGLE3_GGUF_ARCHITECTURES),
        "launch_commands": launch_cmds,
    }
    if dry_run:
        return plan

    # Live run: strictly enforce Linux-CUDA host gate first!
    report.raise_if_incompatible()

    if out_path.exists() and (not out_path.is_dir() or any(out_path.iterdir())):
        raise ActuatorRefusal(
            f"--out {out_path} already exists and is not an empty directory; pass a new --out. "
            "Nothing was written.",
            code="refused",
            facts={"out": str(out_path)},
        )

    if data_str is None:
        raise ActuatorRefusal(
            "Speculative draft-head training requires a dataset (--data FILE). Nothing was written.",
            code="calibration_data_missing",
            facts={"block": "draft-head"},
            remedies=({"choose": "data"},),
        )
    data_path = Path(data_str).expanduser()
    if not data_path.exists():
        raise ActuatorRefusal(
            f"--data path not found: {data_path}. Nothing was written.",
            code="calibration_data_missing",
            facts={"data": str(data_path)},
        )

    if not specforge_bin.is_file():
        install_cmd = manual_install_command()
        raise ActuatorRefusal(
            f"actuator compress draft-head runs SpecForge inside the isolated Linux-CUDA "
            f"`{ADDON_NAME}` add-on environment, which is not installed (looked for {specforge_bin}). "
            f"Install the `{ADDON_NAME}` add-on from Studio, or create the isolated environment and "
            f"install SpecForge with: {install_cmd}. Nothing was written.",
            code="addon_missing",
            facts={"addon": ADDON_NAME, "tool": "specforge", "path": str(specforge_bin)},
            remedies=(
                {"addon": ADDON_NAME},
                {"command": install_cmd},
            ),
        )

    verified_services = preflight_specforge_services(
        services,
        target_model=target_str,
        method=norm_method,
    )

    target_resolved = quantize.resolve_model_source(target_str, export_anyway=export_anyway)
    if not (target_resolved / "config.json").is_file():
        raise ActuatorRefusal(
            f"{target_resolved} is not a 16-bit Hugging Face model directory (missing config.json). "
            "Nothing was written.",
            code="compat_conflict",
            facts={"target_model": str(target_resolved)},
        )
    target_digest = _digest_target(target_resolved)

    out_path.mkdir(parents=True, exist_ok=True)
    draft_dir = out_path / "draft"
    sf_config = build_specforge_config(
        target_model=target_resolved,
        data_path=data_path.resolve(),
        method=norm_method,
        work_dir=out_path.resolve(),
        steps=steps,
        epochs=epochs,
        max_length=max_length,
        quantized_target=quantized_target,
        sglang_url=verified_services.get("sglang_url"),
        mooncake_url=verified_services.get("mooncake_url"),
        mooncake_master=verified_services.get("mooncake_master"),
    )
    config_file = out_path / "specforge_config.yaml"
    config_file.write_text(yaml.safe_dump(sf_config, sort_keys=False), encoding="utf-8")

    train_cmd = [str(specforge_bin), "train", "--config", str(config_file)]
    print(f"  training {norm_method} draft head via SpecForge ({config_file})", file=sys.stderr, flush=True)
    train_res = subprocess.run(train_cmd, check=False)
    if train_res.returncode != 0:
        raise ActuatorRefusal(
            f"SpecForge training exited {train_res.returncode} (see output above).",
            code="runtime_failed",
            facts={"returncode": train_res.returncode, "config": str(config_file)},
        )

    checkpoints_dir = Path(str(sf_config["output_dir"]))
    checkpoint_dir = find_completed_checkpoint(
        checkpoints_dir,
        run_id=str(sf_config.get("run_id") or ""),
    )
    draft_cfg_file = _find_draft_config(checkpoint_dir, checkpoints_dir, target_resolved)
    export_style = _detect_export_cli_style(specforge_bin)
    export_cmd = build_export_command(
        specforge_bin,
        checkpoint_dir=checkpoint_dir,
        output_dir=draft_dir,
        target_model=target_resolved,
        draft_config=draft_cfg_file,
        converter="sglang",
        cli_style=export_style,
    )
    print(
        f"  exporting {norm_method} draft head from {checkpoint_dir} to {draft_dir}",
        file=sys.stderr,
        flush=True,
    )
    export_res = subprocess.run(export_cmd, check=False)
    if export_res.returncode != 0 or not (draft_dir / "config.json").is_file():
        raise ActuatorRefusal(
            f"SpecForge export failed (exit {export_res.returncode}) or did not write {draft_dir / 'config.json'}.",
            code="runtime_failed",
            facts={
                "returncode": export_res.returncode,
                "checkpoint_dir": str(checkpoint_dir),
                "draft_dir": str(draft_dir),
                "export_command": export_cmd,
            },
        )

    gguf_file: Path | None = None
    if gguf_out_str is not None:
        gguf_file = convert_eagle3_to_gguf(
            draft_dir,
            target_hf_dir=target_resolved,
            gguf_out=gguf_out_str,
        )

    final_launch = build_launch_commands(
        target_model=target_resolved,
        draft_dir=draft_dir.resolve(),
        method=norm_method,
        gguf_path=gguf_file.resolve() if gguf_file is not None else None,
        quantized_target=quantized_target,
    )
    receipt: dict[str, Any] = {
        "schema": DRAFT_HEAD_SCHEMA,
        "dry_run": False,
        "created_at": datetime.now(UTC).isoformat(),
        "method": norm_method,
        "target_model": str(target_resolved),
        "target_digest": target_digest,
        "quantized_target": str(quantized_target) if quantized_target is not None else None,
        "data": str(data_path.resolve()),
        "steps": steps,
        "epochs": epochs,
        "service_mode": verified_services["mode"],
        "services": verified_services,
        "specforge_config_path": str(config_file.resolve()),
        "specforge_config": sf_config,
        "draft_dir": str(draft_dir.resolve()),
        "draft_digest": _digest_target(draft_dir),
        "gguf_path": str(gguf_file.resolve()) if gguf_file is not None else None,
        "launch_commands": final_launch,
        "receipt_path": str((out_path / DRAFT_HEAD_RECEIPT_FILE).resolve()),
    }
    write_with_digest(
        out_path / DRAFT_HEAD_RECEIPT_FILE,
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return receipt
