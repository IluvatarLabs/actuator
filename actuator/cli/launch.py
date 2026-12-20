"""How ``actuator run`` (and ``train``) executes training: 1-process fast path by default,
with subprocess isolation ONLY when genuinely needed.

Single-GPU ``--eval fast`` and ``--eval none`` runs execute directly in one Python/CUDA
process via :func:`actuator.recipes.pipeline.run_pipeline` — zero cold subprocesses, zero
16-bit reload spike.

Subprocess isolation (:func:`needs_subprocess`) is kept ONLY for:

- ``--gpus N`` above 1: ``accelerate launch`` with DDP or FSDP2.
- Dedicated vLLM rollout server GPU (``training.vllm_mode`` in ``server`` / ``async``).
- ``training.engine: unsloth``: a process whose first import is ``unsloth``
  (:data:`UNSLOTH_FIRST`) so its patches apply before ``trl``, ``transformers``, and ``peft``.
- ``--eval strict`` / ``--verify-export``: fresh-process verification of serialized export bytes.

No supervisor: ``subprocess`` and ``try``/``finally``. Nothing here imports torch, accelerate or
trl at module level (``actuator/cli`` stays in the base tier).
"""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import ipaddress
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from actuator.adapters.trl.unsloth import REPAIR as UNSLOTH_REPAIR
from actuator.audit.spend import (
    SPEND_LEDGER_PATH_ENV,
    SpendLedger,
    active_spend_ledger,
    use_spend_ledger,
)
from actuator.cli._render import labelled, render_refusal
from actuator.errors import ActuatorRefusal, install_command, stalled_collective, write_refusal

__all__ = [
    "CHECKPOINTS_DIR",
    "COMPLETIONS_FILE",
    "RUN_ID_ENV",
    "SLEEP_MODE_ENV",
    "STOP_FILE",
    "TEACHER_SERVERS_ENV",
    "TRAINING_LOG",
    "UNSLOTH_FIRST",
    "VLLM_URL",
    "LoggedRefusal",
    "allocate_ephemeral_loopback_port",
    "build_mopd_student_server_command",
    "build_mopd_teacher_server_command",
    "build_vllm_server_command",
    "check",
    "check_before_download",
    "check_gpus",
    "ensure_persistent_compile_caches",
    "first_on_sigterm",
    "inside_launch",
    "managed_vllm_server",
    "needs_subprocess",
    "pin_one_card",
    "plan_mopd_gpu_partition",
    "probe_teacher_server_url",
    "register_lora_adapter",
    "relaunch",
    "remove_task_containers",
    "report_dir",
    "request_stop",
    "run_training_step_with_launch",
    "saying",
    "serialize_step_recipe_yaml",
    "stops_on_sigterm",
    "trains_to_end",
    "unload_lora_adapter",
    "visible_gpus",
    "wake_vllm_server",
    "writes_to",
]

UNSLOTH_FIRST = f"""\
import sys
try:
    import unsloth
except Exception:
    import traceback
    traceback.print_exc()
    print(
        "actuator: Unsloth failed to import (the error above), so the unsloth engine cannot "
        "train here; nothing was trained and this run's verdict is unknown. To repair it, "
        + {UNSLOTH_REPAIR!r}
        + "; or train on Actuator's own engine (training.engine: actuator).",
        file=sys.stderr,
    )
    sys.exit(3)
from actuator.cli import main
sys.exit(main())
"""
"""The program of the unsloth engine's training stage (``python -c``, a child of the stock CLI
process, run by the Python of Unsloth's environment, ``unsloth.interpreter``): ``unsloth`` before
anything else, then the CLI, with the same ``run`` command line. The parent's pre-spend checks
refuse an Unsloth that is not installed or has no GPU (exit 2); one that is installed and still
fails to import is a crash under the CLI's contract, exit 3 (``_main.EXIT_CRASH``), not Python's
1. What to do then is written into the program by this process (``unsloth.REPAIR``): the program
imports nothing of Actuator's before ``unsloth``."""

VLLM_HOST, VLLM_PORT = "127.0.0.1", 8000
"""Loopback only, as ``actuator serve`` binds: dev mode exposes
vLLM's development routes, which TRL's docs say to keep on a trusted network
(``vllm_integration.md:139``), so no other machine may reach them. The port is TRL 1.14.2's
default on both sides (``scripts/vllm_serve.py:107-110``; ``trainer/grpo_config.py:631-634``);
the RL adapter points TRL's client at this host in server mode."""
VLLM_URL = f"http://{VLLM_HOST}:{VLLM_PORT}"

# The run directory's files the training writes or reads, mirrored from the TRL adapter, which
# imports torch at module level (`actuator/cli` may not), as `flows.DECODE_LENGTH` mirrors the
# backends' decoding length.
STOP_FILE = "stop"
"""``<run>/stop`` (``adapters/trl/progress.STOP_FILE``): the training looks for it every second
and ends training when the step under way then ends, saves the model and goes on to judge it, as
a finished run does (stop and keep). :func:`request_stop` writes it."""
CHECKPOINTS_DIR = "checkpoints"
"""``<run>/checkpoints/`` (``adapters/trl/appliance.CHECKPOINTS_DIR``), where the trainer saves
``checkpoint-<step>`` every ``training.save_steps`` steps; ``actuator resume`` reads it."""
COMPLETIONS_FILE = "completions.jsonl"
"""``<run>/completions.jsonl`` (``adapters/trl/progress.COMPLETIONS_FILE``): the answers an RL run
logged while it trained, with their rewards; the Job API serves it."""

TRAINING_LOG = "training.log"
"""``<run>/training.log``: without ``-v``, what the programs the run starts write to their output
(the libraries' messages, warnings and progress bars): the training stage, with what it starts
that shares its output (a launch's processes, vLLM; the Mac engine reads mlx-lm's output itself,
and says why it failed in the stage's error); a server-mode vLLM server; the processes that
measure the original and the trained model and merge an adapter. And what the libraries in this
process wrote while it downloaded and measured the original model and measured and exported the
trained one, and for ``train`` while it read the data and checked the run (``_main._cmd_train``);
the terminal shows none of it. When one of those programs ends badly the terminal shows the file's
last lines and its path (:func:`_crashed`, :func:`_wait_until_up`). Not written under ``-v``,
where the training stage's output reaches the terminal and a server-mode vLLM server's is held in
a temporary file. Appended to, never replaced. Not in ``flows.RUN_ARTIFACTS``: it is no record, so
a later run into a folder that a refused run left is not refused for it. ``train`` and ``resume``
remove it with the rest of a run refused before training began, unless the refusal points at it
(:class:`LoggedRefusal`); Ctrl-C leaves it in the run's folder, except during ``train``'s data
step, which removes the folder."""

STOP_GRACE = 60
"""Seconds the training stage gets to end after its stop signal (SIGINT on Ctrl-C, SIGTERM
otherwise) before it is killed (:func:`_call`). The Job API gives a cancelled job the same before
it kills the job's process group (``server/jobs.py`` ``_stop``)."""

RECORDER_SIZE = ("TORCH_FR_BUFFER_SIZE", "TORCH_NCCL_TRACE_BUFFER_SIZE")
"""PyTorch's NCCL flight recorder size, by its name and its older one. torch 2.13.0, 2.14.x and
2.15.0 (all ``pyproject.toml`` allows) read them alike, from the same source
(``torch/csrc/distributed/c10d/FlightRecorder.hpp`` ``:109-110`` with ``Utils.hpp``
``getCvarInt``; the first name is in the Linux CUDA wheels' ``libtorch_cuda.so`` of 2.13.0 and
2.14.1): the first wins where both are set, and the second, where set, prints in every process
that it is deprecated. ``ProcessGroupNCCL``'s own reading of the older name only decides
whether the recorder's entries are written out on a timeout (``dumpDebuggingInfo``), and with
the recorder off it holds none. So a launch on several GPUs (:func:`_relaunch`) sets the first
to 0 where neither is set, which turns the recorder off on each of them. On a collective one
process waited in past the timeout, the watchdog first prints that collective's Python stack
from the recorder;
where the process's main thread was waiting on the GPU at the batch's token count, which every
step gathers (transformers 5.17.0 ``trainer.py:2268``), the watchdog stopped there and the run
never ended (3 stalls of 3 on two RTX PRO 6000, one waited 12 minutes before it was killed by
hand); with the recorder off, the same stall ended in 2.5 minutes, the watchdog ending the
process as it is made to, and the run's refusal said why (``errors.stalled_collective``)."""

SERVER_ENV = "ACTUATOR_VLLM_SERVER"
"""Set, to the active loopback vLLM URL (default :data:`VLLM_URL`, or an ephemeral loopback port
for multi-LoRA / harness runs), in the environment of the training a server-mode launch starts:
that process runs the same recipe and must train against this server, not start another."""

TEACHER_SERVERS_ENV = "ACTUATOR_TEACHER_SERVERS"
"""JSON mapping ``{teacher_id: base_url}`` exported to a MOPD training child process so it reads
the managed (or probed external) teacher vLLM server endpoints started by the launcher."""

RUN_ID_ENV = "ACTUATOR_RUN_ID"
"""Sanitized run identifier exported to child processes so external-harness Docker containers and
``--internal`` networks carry a consistent ``actuator.run_id`` label for cleanup."""

SLEEP_MODE_ENV = "ACTUATOR_VLLM_SLEEP_MODE"
"""Set to ``"1"`` when the launcher starts a loopback ``--enable-sleep-mode`` vLLM server on the
training GPU (1-GPU sleep/wake harness mode)."""

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
_SAFE_DOCKER_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_RUN_ID_MARKER = ".actuator-run-id"

TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"
"""Where set, the folder a run that plays a container task set makes its task folder in
(:func:`task_folder`); else this computer's temporary folder. The Job API sets it for each job to
a folder of the job's own (``server/jobs.py``), and once the job's process has ended it removes
every task container a run of the job left there (:func:`remove_task_containers`): one whose
launcher was killed with SIGKILL, which removes nothing, included."""

COMPOSE_FILES_LABEL = "com.docker.compose.project.config_files"
"""The label Docker Compose puts on every container it makes: the compose files it was made from,
by their absolute paths, comma-separated (Compose's ``api.ConfigFilesLabel``)."""

OPENENV_RUN_ENV = "ACTUATOR_RUN_ID"
"""Environment variable tagging Docker containers launched for ``openenv:docker://`` runs."""

OPENENV_RUN_LABEL = "actuator.openenv.run"
"""Docker label placed on ``openenv:docker://`` containers so teardown can reap orphans."""

RUN_ID_LABEL = "actuator.run_id"
"""The label Actuator puts on every external-harness Docker container so killed/interrupted runs
never leak containers or ``--internal`` networks (:func:`remove_task_containers`)."""

_TASKS: list[Path] = []
"""The task folder of the run this process launches (:func:`task_folder`), while it runs."""
_RUN_IDS: list[str] = []
"""Sanitized run identifiers paired with :data:`_TASKS` for container/network cleanup."""


def _sanitize_run_id(raw: str | None) -> str:
    """Normalize a run identifier to match ``TrajectoryAuthManager`` and Docker label rules."""
    import secrets

    text = re.sub(r"[^A-Za-z0-9_-]", "-", str(raw or "").strip()).strip("-_")
    if not text or not text[0].isalnum():
        return f"run-{secrets.token_hex(8)}"
    return text[:64]


def _harness_list(recipe: Any) -> tuple[str, ...]:
    """Return configured external harness name(s) on ``recipe`` defensively (empty when unset)."""
    transform = getattr(recipe, "transform", None)
    names: list[str] = []
    for raw in (
        getattr(transform, "harnesses", None),
        getattr(transform, "harness", None),
        getattr(recipe, "harness", None),
    ):
        if isinstance(raw, str):
            item = raw.strip()
            if item and item not in names:
                names.append(item)
        elif isinstance(raw, (list, tuple, set)):
            for entry in raw:
                item = str(entry).strip()
                if item and item not in names:
                    names.append(item)
    return tuple(names)


def _has_harness(recipe: Any) -> bool:
    """Whether ``recipe`` opts into loop-owning external harness mode (``transform.harness``)."""
    return bool(_harness_list(recipe))


def _uses_sleep_wake_1gpu(
    recipe: Any, cards: list[tuple[str, int | None]], gpus: int
) -> bool:
    """Whether an external-harness vLLM run shares one GPU via HTTP sleep/wake coordination."""
    if not (_has_harness(recipe) and _generates_with_vllm(recipe)):
        return False
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    if trainer_args.get("vllm_server_base_url"):
        return False
    transform = getattr(recipe, "transform", None)
    exec_mode = str(
        getattr(transform, "execution_mode", None)
        or getattr(recipe, "execution_mode", None)
        or ""
    ).strip().lower()
    if exec_mode == "sleep_wake_1gpu":
        return True
    if exec_mode == "shared_vllm_async":
        return False
    return gpus == 1 and len(cards) <= 1


def allocate_ephemeral_loopback_port() -> int:
    """Allocate an ephemeral free TCP port bound strictly to loopback ``127.0.0.1``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((VLLM_HOST, 0))
        return int(sock.getsockname()[1])


def _round_vllm_lora_rank(rank: int) -> int:
    """Round an adapter rank up to the smallest ``max_lora_rank`` accepted by vLLM."""
    target = max(1, int(rank))
    for candidate in _VLLM_LORA_RANKS:
        if candidate >= target:
            return candidate
    return _VLLM_LORA_RANKS[-1]


def _resolve_vllm_port(
    recipe: Any,
    vllm_port: int | str | None = None,
    *,
    enable_lora: bool = False,
    enable_sleep_mode: bool = False,
) -> int:
    """Resolve the vLLM loopback port: ephemeral for ``0``/``"auto"`` or LoRA/harness/sleep modes,
    preserving default :data:`VLLM_PORT` (8000) for existing non-harness callers."""
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    settings = getattr(recipe, "trainer_settings", None)
    raw = vllm_port
    if raw is None:
        raw = trainer_args.get("vllm_port")
    if raw is None:
        raw = trainer_args.get("vllm_server_port")
    if raw is None and settings is not None:
        raw = getattr(settings, "vllm_port", None)

    if isinstance(raw, bool):
        raise ActuatorRefusal(
            f"vLLM port must be an integer (0..65535) or 'auto', got {raw!r}. Nothing was run."
        )
    if raw is None:
        if enable_lora or enable_sleep_mode or _has_harness(recipe):
            return allocate_ephemeral_loopback_port()
        return VLLM_PORT
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in ("", "auto", "0"):
            return allocate_ephemeral_loopback_port()
        try:
            parsed = int(cleaned)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"vLLM port must be an integer (0..65535) or 'auto', got {raw!r}. Nothing was run."
            ) from exc
    else:
        parsed = int(raw)
    if parsed == 0:
        return allocate_ephemeral_loopback_port()
    if not (1 <= parsed <= 65535):
        raise ActuatorRefusal(
            f"vLLM port must be between 1 and 65535 (or 0/'auto'), got {parsed}. Nothing was run."
        )
    return parsed

_OPENENV_RUNS: list[str] = []
"""Active ``ACTUATOR_RUN_ID`` tags for OpenEnv runs launched by this process."""


@contextlib.contextmanager
def task_folder(recipe: Any) -> Iterator[Path | None]:
    """A temporary folder the run owns, for a recipe that plays a container task set
    (``transform.environment: harbor:...`` or external ``transform.harness``), else ``None``;
    removed on the way out. Also scopes OpenEnv run container cleanup (``actuator.openenv.run``)
    when ``transform.environment`` is ``openenv:...`` or ``ACTUATOR_RUN_ID`` is set.

    The processes that play the run's tasks, the training stage (:func:`relaunch`) and each
    measurement of the task set (``flows.run_measurement``), get it as their ``TMPDIR``
    (:func:`playing`), and once each has ended the task containers it left are removed
    (:func:`after_playing`). Harbor writes a task's compose files into the temporary folder of
    the process that plays it (0.25.0 ``environments/docker/docker.py``,
    ``TemporaryDirectory()`` at ``:509``, ``:521``, ``:528-531``, ``:573``), the mounts' and the
    environment's on every start before any compose command (``:1040-1041``; Actuator's native
    Harbor trial folder too, ``actuator/adapters/trl/harbor_native.py``), and Docker records those
    paths on every container made from them (:data:`COMPOSE_FILES_LABEL`), so Docker's own record
    tells this run's containers from another's: the compose project's name is drawn at random for
    each play (``harbor_native.py``) and its other labels are shared. A short name in the temporary
    folder, not a folder inside the run's: Python's ``multiprocessing`` puts its sockets in
    ``TMPDIR`` (``multiprocessing.util.get_temp_dir``), and a socket's path is held to 108 bytes on
    Linux (``unix(7)``). What else keeps a cache there starts afresh on such a run (torch
    inductor's, ``<tmp>/torchinductor_<user>``)."""
    try:
        from actuator.recipes.schema import HARBOR, OPENENV
    except ImportError:
        HARBOR, OPENENV = "harbor:", "openenv:"

    env_spec = str(getattr(getattr(recipe, "transform", None), "environment", None) or "")
    is_harbor = env_spec.startswith(HARBOR) or _has_harness(recipe)
    is_openenv = env_spec.startswith(OPENENV)
    preset_run_id = os.environ.get(OPENENV_RUN_ENV)
    openenv_tag: str | None = None
    set_env = False
    if is_openenv or preset_run_id:
        openenv_tag = preset_run_id or f"actuator-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        _OPENENV_RUNS.append(openenv_tag)
        if not preset_run_id:
            os.environ[OPENENV_RUN_ENV] = openenv_tag
            set_env = True

    folder: Path | None = None
    run_id: str | None = None
    if is_harbor:
        parent = os.environ.get(TASKS_PARENT_ENV)
        if parent:
            Path(parent).mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="actuator-tasks-", dir=parent or None))
        run_id = _sanitize_run_id(
            os.environ.get(RUN_ID_ENV) or getattr(getattr(recipe, "run", None), "id", None)
        )
        marker = folder / _RUN_ID_MARKER
        with contextlib.suppress(OSError):
            marker.write_text(run_id + "\n", encoding="utf-8")
            os.chmod(marker, 0o600)
        _TASKS.append(folder)
        _RUN_IDS.append(run_id)
    try:
        if is_harbor:
            parent = os.environ.get(TASKS_PARENT_ENV)
            if parent:
                Path(parent).mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(prefix="actuator-tasks-", dir=parent or None))
            _TASKS.append(folder)
        yield folder
    finally:
        if folder is not None:
            _TASKS.remove(folder)
            if run_id is not None:
                _RUN_IDS.remove(run_id)
            _discard_scored(folder)
        if openenv_tag is not None:
            _OPENENV_RUNS.remove(openenv_tag)
            if set_env and os.environ.get(OPENENV_RUN_ENV) == openenv_tag:
                os.environ.pop(OPENENV_RUN_ENV, None)
            remove_openenv_containers(openenv_tag)


def ensure_persistent_compile_caches() -> dict[str, str]:
    """Set persistent ``TORCHINDUCTOR_CACHE_DIR`` and ``TRITON_CACHE_DIR`` via ``setdefault``
    before ``import torch`` so Inductor and Triton artifacts survive across runs and across
    Harbor/harness ``TMPDIR`` overrides."""
    from actuator.adapters.trl.fastpath.compile_cache import ensure_persistent_cache_env

    return ensure_persistent_cache_env(os.environ)


def playing() -> dict[str, str]:
    """What a process that plays the run's tasks takes beside this process's environment:
    ``TMPDIR``, the run's task folder (:func:`task_folder`), persistent
    ``TORCHINDUCTOR_CACHE_DIR`` / ``TRITON_CACHE_DIR`` preserved across the ``TMPDIR`` override,
    and ``ACTUATOR_RUN_ID`` when a Harbor/harness or OpenEnv run is active; nothing where this
    process launches no run that plays them."""
    extra: dict[str, str] = {}
    if _TASKS:
        extra["TMPDIR"] = str(_TASKS[-1])
        extra.update(ensure_persistent_compile_caches())
    if _RUN_IDS:
        extra[RUN_ID_ENV] = _RUN_IDS[-1]
    elif _OPENENV_RUNS:
        extra[OPENENV_RUN_ENV] = _OPENENV_RUNS[-1]
    return extra


def after_playing() -> None:
    """Once a process that played the run's tasks has ended, however it ended, remove the task
    containers it left (:func:`remove_task_containers` on the run's task folder and
    :func:`remove_openenv_containers` for any labeled ``actuator.openenv.run`` containers);
    nothing where this process launches no run that plays them."""
    if _TASKS:
        remove_task_containers(_TASKS[-1], run_id=_RUN_IDS[-1] if _RUN_IDS else None)
    if _OPENENV_RUNS:
        remove_openenv_containers(_OPENENV_RUNS[-1])
    elif os.environ.get(OPENENV_RUN_ENV):
        remove_openenv_containers(os.environ[OPENENV_RUN_ENV])


def remove_openenv_containers(run_tag: str) -> None:
    """Forcibly remove any Docker containers labeled ``actuator.openenv.run=<run_tag>``."""
    import shutil

    if not run_tag:
        return
    docker = shutil.which("docker")
    if docker is None:
        return
    interrupted: list[BaseException] = []
    listing = [
        docker,
        "ps",
        "-aq",
        "--filter",
        f"label={OPENENV_RUN_LABEL}={run_tag}",
    ]
    ((code, listed, said),) = _ended([listing], interrupted)
    if code != 0:
        print(
            f"actuator: OpenEnv containers for run {run_tag} could not be listed (docker ps "
            f"{said}); docker ps -a lists any that are left.",
            file=sys.stderr,
        )
    else:
        cids = [cid.strip() for cid in listed.splitlines() if cid.strip()]
        if cids:
            ((rm_code, _, rm_said),) = _ended([[docker, "rm", "-f", *cids]], interrupted)
            if rm_code != 0:
                print(
                    f"actuator: OpenEnv containers for run {run_tag} could not be removed "
                    f"(docker rm -f {rm_said}); docker ps -a lists them.",
                    file=sys.stderr,
                )
    if interrupted:
        raise interrupted[0]


def _discover_run_labels_and_networks(
    folder: Path | None, explicit_run_id: str | None
) -> tuple[list[str], list[str]]:
    """Collect safe ``actuator.run_id`` values and the Docker networks their trials share."""
    run_ids: set[str] = set()
    networks: set[str] = set()
    if explicit_run_id and _SAFE_DOCKER_IDENT_RE.fullmatch(explicit_run_id.strip()):
        run_ids.add(explicit_run_id.strip())
    if folder is None or not folder.is_dir():
        return sorted(run_ids), sorted(networks)

    marker = folder / _RUN_ID_MARKER
    if marker.is_file():
        with contextlib.suppress(OSError):
            for line in marker.read_text(encoding="utf-8").splitlines():
                cand = line.strip()
                if cand and _SAFE_DOCKER_IDENT_RE.fullmatch(cand):
                    run_ids.add(cand)

    with contextlib.suppress(OSError):
        for overlay in folder.rglob("actuator-hardening-*.json"):
            if not overlay.is_file() or overlay.is_symlink():
                continue
            try:
                doc = json.loads(overlay.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            services = doc.get("services")
            if isinstance(services, dict):
                for svc in services.values():
                    if not isinstance(svc, dict):
                        continue
                    labels = svc.get("labels")
                    if isinstance(labels, dict):
                        cand = str(labels.get(RUN_ID_LABEL) or "").strip()
                        if cand and _SAFE_DOCKER_IDENT_RE.fullmatch(cand):
                            run_ids.add(cand)
            nets = doc.get("networks")
            if isinstance(nets, dict):
                for net_cfg in nets.values():
                    if isinstance(net_cfg, dict):
                        net_name = str(net_cfg.get("name") or "").strip()
                        if net_name and _SAFE_DOCKER_IDENT_RE.fullmatch(net_name):
                            networks.add(net_name)
    return sorted(run_ids), sorted(networks)


def remove_task_containers(folder: Path | None = None, *, run_id: str | None = None) -> None:
    """Remove every Docker Compose project with a container whose compose files lie in
    ``folder`` (:data:`COMPOSE_FILES_LABEL`, read with ``docker ps``), AND every container and
    Docker network labelled with ``actuator.run_id=<id>`` for ``run_id`` and every id the
    trials' Compose overlays in ``folder`` carry (``actuator-hardening-*.json``, written by
    ``harbor_openenv.build_hardened_compose_overlay``), plus the networks those overlays name, so
    killed or interrupted external-harness runs never leak containers or networks.

    Compose projects are removed via ``docker compose --project-name NAME down --rmi local
    --volumes --remove-orphans``; run-ID labelled containers are force-removed with their
    volumes via ``docker rm --force --volumes``; and those networks are removed via ``docker
    network rm``. All commands run in sessions of their own so Ctrl-C or
    SIGTERM raised while they run is raised once cleanup finishes. Nothing without ``docker``."""
    import shutil

    docker = shutil.which("docker")
    if docker is None:
        return
    interrupted: list[BaseException] = []

    if folder is not None:
        shown = '{{.Label "com.docker.compose.project"}}\t{{.Label "' + COMPOSE_FILES_LABEL + '"}}'
        listing = [docker, "ps", "--all", "--filter", "label=com.docker.compose.project"]
        ((code, listed, said),) = _ended([[*listing, "--format", shown]], interrupted)
        if code != 0:
            print(
                f"actuator: the task containers made in {folder} could not be listed (docker ps "
                f"{said}); docker ps -a lists any that are left.",
                file=sys.stderr,
            )
        root = folder.resolve()
        projects = sorted(
            {
                project
                for project, _, files in (line.partition("\t") for line in listed.splitlines())
                if project
                and any(
                    Path(name).resolve().is_relative_to(root)
                    for name in files.split(",")
                    if name
                )
            }
        )
        downs = [
            [
                docker,
                "compose",
                "--project-name",
                project,
                "down",
                "--rmi",
                "local",
                "--volumes",
                "--remove-orphans",
            ]
            for project in projects
        ]
        for project, (code, _, said) in zip(projects, _ended(downs, interrupted)):
            if code != 0:
                print(
                    f"actuator: the task containers of compose project {project} could not be "
                    f"removed (docker compose down {said}); docker ps -a lists them.",
                    file=sys.stderr,
                )

    run_ids, candidate_networks = _discover_run_labels_and_networks(folder, run_id)
    if run_ids:
        ps_cmds = [
            [docker, "ps", "--all", "--quiet", "--filter", f"label={RUN_ID_LABEL}={rid}"]
            for rid in run_ids
        ]
        container_ids: list[str] = []
        seen_cids: set[str] = set()
        for rid, (code, out, said) in zip(run_ids, _ended(ps_cmds, interrupted)):
            if code != 0:
                print(
                    f"actuator: task containers labelled {RUN_ID_LABEL}={rid} could not be "
                    f"listed (docker ps {said}); docker ps -a lists any that are left.",
                    file=sys.stderr,
                )
                continue
            for line in out.splitlines():
                cid = line.strip()
                if cid and cid not in seen_cids:
                    seen_cids.add(cid)
                    container_ids.append(cid)
        if container_ids:
            ((code, _, said),) = _ended(
                [[docker, "rm", "--force", "--volumes", *container_ids]],
                interrupted,
            )
            if code != 0:
                print(
                    f"actuator: task containers ({', '.join(container_ids[:5])}) could not be "
                    f"removed (docker rm {said}); docker ps -a lists any that are left.",
                    file=sys.stderr,
                )

        # Remove the networks these run IDs' trials shared.
        net_list_cmds: list[list[str]] = []
        for rid in run_ids:
            net_list_cmds.append(
                [docker, "network", "ls", "--quiet", "--filter", f"label={RUN_ID_LABEL}={rid}"]
            )
        for net_name in candidate_networks:
            net_list_cmds.append(
                [docker, "network", "ls", "--quiet", "--filter", f"name=^{re.escape(net_name)}$"]
            )
        net_ids: list[str] = []
        seen_nets: set[str] = set()
        for code, out, _said in _ended(net_list_cmds, interrupted):
            if code != 0:
                continue
            for line in out.splitlines():
                nid = line.strip()
                if nid and nid not in seen_nets:
                    seen_nets.add(nid)
                    net_ids.append(nid)
        if net_ids:
            rm_cmds = [[docker, "network", "rm", nid] for nid in net_ids]
            for nid, (code, _, said) in zip(net_ids, _ended(rm_cmds, interrupted)):
                if code != 0 and "not found" not in said.lower():
                    print(
                        f"actuator: task Docker network {nid} could not be removed "
                        f"(docker network rm {said}); docker network ls lists any that are left.",
                        file=sys.stderr,
                    )

    if interrupted:
        raise interrupted[0]


def _ended(
    commands: list[list[str]], interrupted: list[BaseException]
) -> list[tuple[int, str, str]]:
    """Run ``commands`` at once, each in a session of its own, with no compose file named to
    Compose (``COMPOSE_FILE`` left out), and wait for every one to end: a Ctrl-C or SIGTERM raised
    while they run is added to ``interrupted`` and the wait goes on (``Popen.communicate`` may be
    called again after one, and loses no output). Each gives its exit status, its output and, in
    a few words, how it ended: ``exited N`` and its error's last line, or why it did not start."""
    environment = {key: value for key, value in os.environ.items() if key != "COMPOSE_FILE"}
    started: list[subprocess.Popen | OSError] = []
    for command in commands:
        try:
            started.append(
                subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, start_new_session=True, env=environment,
                )
            )
        except OSError as exc:
            started.append(exc)
    ended = []
    for process in started:
        if isinstance(process, OSError):
            ended.append((-1, "", f"did not start: {process}"))
            continue
        while True:
            try:
                out, err = process.communicate()
                break
            except (KeyboardInterrupt, _Stopped) as exc:
                interrupted.append(exc)
        said = f"exited {process.returncode}"
        lines = err.strip().splitlines()
        ended.append((process.returncode, out, f"{said}: {lines[-1]}" if lines else said))
    return ended


def report_dir(args: Any, recipe: Any) -> Path:
    """The run's directory, as ``flows.claim_run_dir`` names it: ``--out`` (else the recipe's
    ``report:``), then ``--new-run-id``."""
    new_run_id = getattr(args, "new_run_id", None)
    if new_run_id is not None:
        if new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id:
            raise ActuatorRefusal(
                f"--new-run-id {new_run_id!r} must be a single directory name with no path "
                f"separators or parent references."
            )
        return Path(args.out or recipe.report) / new_run_id
    return Path(args.out or recipe.report)


def _mlx_run_kind(run_dir: str | Path) -> str | None:
    """Return ``transform.kind`` (lowercased, defaulting to ``"sft"`` when omitted) if
    ``run_dir``'s recipe uses ``training.engine: mlx``, else ``None``."""
    import yaml

    try:
        from actuator.recipes.train import RECIPE_FILENAME
    except ImportError:
        RECIPE_FILENAME = "recipe.yaml"

    written = Path(run_dir) / RECIPE_FILENAME
    if not written.is_file():
        return None
    document = yaml.safe_load(written.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        return None
    if (document.get("training") or {}).get("engine") != "mlx":
        return None
    transform = document.get("transform") or {}
    if not isinstance(transform, dict):
        return "sft"
    return str(transform.get("kind") or "sft").strip().lower() or "sft"


def trains_to_end(run_dir: str | Path) -> bool:
    """Whether the run in ``run_dir`` trains a non-SFT/non-ES method on the mlx engine (DPO, ORPO,
    GRPO), which never reads :data:`STOP_FILE` (TRL/Actuator engines, MLX SFT, and MLX ES runs all
    read ``<run>/stop``), so it trains to its end: its ``recipe.yaml``, which ``actuator train``
    writes there and ``actuator resume`` reads, names ``training.engine: mlx`` with a method other
    than ``sft`` or ``es``. The web app offers no stop and keep for such a run."""
    kind = _mlx_run_kind(run_dir)
    if kind is None:
        return False
    return kind not in ("sft", "es")


def request_stop(run_dir: str | Path) -> Path:
    """Ask the run training in ``run_dir`` to stop and keep its model (``actuator stop``, and the
    web app's Stop and keep): write :data:`STOP_FILE` there and return its path. Training looks
    for it and stops at the end of the current step, saves the model, and judges it as a finished
    run is judged, so the run ends with a receipt. Supported on TRL/Actuator/Unsloth engines and
    on Mac MLX SFT and ES runs; refused when ``run_dir`` is not a directory, when the run has
    already ended (its receipt is written, or the refusal that ended it, ``pipeline.REFUSED_FILE``),
    or when it trains a non-SFT/non-ES method (DPO/ORPO/GRPO) on the mlx engine
    (:func:`trains_to_end`): nothing would read the file."""
    from actuator.recipes.pipeline import REFUSED_FILE

    run = Path(run_dir)
    if not run.is_dir():
        raise ActuatorRefusal(
            f"{run} is not a directory. Give the run's directory: the --out given to `actuator "
            f"train` or `actuator run` (train prints it as it starts). Nothing was stopped."
        )
    receipt, refused = run / "receipt.json", run / REFUSED_FILE
    if receipt.is_file():
        raise ActuatorRefusal(
            f"The run in {run} has already ended (its receipt is written), so there is nothing "
            f"to stop: `actuator explain {run} --plain` says how it did. Nothing was stopped."
        )
    if refused.is_file():
        try:
            reason = refused.read_text(encoding="utf-8").strip()
        except OSError:
            reason = ""
        if reason:
            raise ActuatorRefusal(
                f"The run in {run} has already ended (the refusal that ended it is in "
                f"{refused}): {reason} Nothing was stopped."
            )
        raise ActuatorRefusal(
            f"The run in {run} has already ended (the refusal that ended it is in {refused}), "
            f"so there is nothing to stop: that file says why. Nothing was stopped."
        )
    if trains_to_end(run):
        kind = _mlx_run_kind(run) or ""
        what = f"{kind.upper()} on this Mac's engine (mlx)" if kind else "this Mac's engine (mlx)"
        raise ActuatorRefusal(
            f"The run in {run} trains {what}, which cannot be stopped and kept (MLX Stop and Keep "
            f"supports SFT and ES runs only): it trains to its end and is then judged, and "
            f"`actuator explain {run} --plain` says how it did once it ends. Ctrl-C in its window "
            f"ends it without keeping a model. Nothing was stopped."
        )
    stop = run / STOP_FILE
    stop.touch()
    return stop


def check_gpus(gpus: int | None, *, fsdp_offload: bool = False) -> None:
    """The refusals of ``--gpus`` and ``--fsdp-offload`` alone, which need no recipe: fewer than
    1, more than are visible, an offload with nothing to share the model between. ``train`` makes
    them before it compiles anything, which can already write."""
    count = 1 if gpus is None else gpus
    if count < 1:
        raise ActuatorRefusal(
            f"--gpus {gpus}: give the number of GPUs to train on, 1 or more. Nothing was run."
        )
    if fsdp_offload and count == 1:
        raise ActuatorRefusal(
            "--fsdp-offload keeps the model's parameters in CPU memory while several GPUs share "
            "it (FSDP2), so it needs --gpus 2 or more. Add --gpus N, or leave out --fsdp-offload "
            "(on one GPU, the low-memory recipe, --low-memory, lowers memory instead). Nothing "
            "was run."
        )
    if count > 1:
        _refuse_count(count, f"--gpus {count}", visible_gpus())


def _validate_vllm_gpu_memory_utilization(recipe: Any) -> float | None:
    """Validate optional ``trainer_args.vllm_gpu_memory_utilization`` before spending."""
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    gpu_util = trainer_args.get("vllm_gpu_memory_utilization")
    if gpu_util is None:
        return None
    if (
        isinstance(gpu_util, bool)
        or not isinstance(gpu_util, (int, float))
        or not math.isfinite(gpu_util)
        or not (0.0 < float(gpu_util) <= 1.0)
    ):
        raise ActuatorRefusal(
            "trainer_args.vllm_gpu_memory_utilization must be a finite number in (0, 1], "
            f"got {gpu_util!r}. Nothing was run."
        )
    return float(gpu_util)


def _check_es_gpu_budget(recipe: Any, gpus: int) -> tuple[int, int]:
    """Validate ES ``num_workers * tp_size`` against ``--gpus`` and return ``(workers, needed)``."""
    from actuator.recipes.schema import ESSection

    es_cfg = getattr(getattr(recipe, "transform", None), "es", None) or ESSection()
    tp = int(es_cfg.tp_size)
    if es_cfg.num_workers is not None:
        workers = int(es_cfg.num_workers)
        needed = workers * tp
        if needed > gpus:
            raise ActuatorRefusal(
                f"transform.es.num_workers * tp_size = {workers} * {tp} = {needed} exceeds "
                f"--gpus {gpus}. Pass --gpus {needed} or lower transform.es.num_workers / tp_size. "
                "Nothing was run."
            )
        return workers, needed
    needed = tp
    if needed > gpus:
        raise ActuatorRefusal(
            f"transform.es.num_workers * tp_size = 1 * {tp} = {needed} exceeds --gpus {gpus} "
            f"(transform.es.tp_size={tp}). Pass --gpus {needed} or lower transform.es.tp_size. "
            "Nothing was run."
        )
    return max(1, gpus // tp), needed


def _restrict_es_cuda_visibility(gpus: int, *, plain: bool) -> None:
    """Restrict ``CUDA_VISIBLE_DEVICES`` to the exact first ``gpus`` visible cards for ES."""
    if inside_launch():
        return
    cards = visible_gpus()
    if not cards:
        return
    if gpus == 1:
        pinned = pin_one_card(plain=plain)
        if pinned:
            print(pinned, flush=True)
        elif os.environ.get("CUDA_VISIBLE_DEVICES") != cards[0][0]:
            os.environ["CUDA_VISIBLE_DEVICES"] = cards[0][0]
        return
    allowed = cards[:gpus]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(card for card, _ in allowed)


def check(
    recipe: Any,
    gpus: int | None,
    *,
    fsdp_offload: bool = False,
    check_fit: bool = True,
    read_hub: bool = True,
) -> list[tuple[str, int | None]]:
    """Refuse a launch this machine cannot make, before anything is spent, and return the GPUs
    it uses (none listed: the run is one process, as it is). ``training.vllm_mode: async`` trains
    across ``gpus`` processes (1..M DDP/FSDP2) beside 1 dedicated vLLM server GPU.

    When ``check_fit`` is true (default), also runs :func:`check_before_download` so both
    ``actuator train --dry-run`` and live ``actuator train`` refuse an unrunnable memory plan
    before writing or naming a recipe file."""
    check_gpus(gpus, fsdp_offload=fsdp_offload)
    _validate_vllm_gpu_memory_utilization(recipe)
    count = 1 if gpus is None else gpus
    from actuator.recipes.optimizers import get_custom_optimizer
    from actuator.recipes.schema import offload_layers_active

    settings_obj = getattr(recipe, "trainer_settings", None)
    if count > 1 and offload_layers_active(getattr(settings_obj, "offload_layers", None)):
        raise ActuatorRefusal(
            "training.offload_layers is single-GPU 3-tier layer streaming and cannot combine with "
            f"--gpus {count} (FSDP2/DDP). Use --gpus 1 with --offload-layers auto, or use "
            "--fsdp-offload for multi-GPU sharded CPU offload. Nothing was run.",
            code="compat_conflict",
        )
    custom_opt = get_custom_optimizer(getattr(settings_obj, "optim", None))
    if count > 1 and custom_opt is not None and not custom_opt.ddp_safe:
        raise ActuatorRefusal(
            f"training.optim: {custom_opt.name} is single-GPU only and cannot combine with "
            f"--gpus {count} (FSDP2/DDP). Use --gpus 1 with training.optim: {custom_opt.name}, "
            "or switch to a multi-GPU optimizer such as adamw_torch. Nothing was run.",
            code="compat_conflict",
        )
    vllm_sharing = getattr(settings_obj, "vllm_weight_sharing", None)
    if count > 1 and vllm_sharing in ("shared", "sleep"):
        raise ActuatorRefusal(
            f"training.vllm_weight_sharing: {vllm_sharing} applies to single-GPU colocated vLLM "
            f"and cannot combine with --gpus {count}. Use --gpus 1 with "
            f"training.vllm_weight_sharing: {vllm_sharing}, or use training.vllm_mode: async "
            "across multiple GPUs. Nothing was run.",
            code="compat_conflict",
        )
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    if count > 1 and is_sequential_vllm(
        getattr(settings_obj, "vllm_mode", None),
        use_vllm=getattr(settings_obj, "use_vllm", False),
    ):
        raise ActuatorRefusal(
            f"training.vllm_mode: sequential is single-GPU stop-and-swap GRPO and cannot combine "
            f"with --gpus {count}. Use --gpus 1 for vllm_mode: sequential, or use "
            "training.vllm_mode: async across multiple GPUs. Nothing was run.",
            code="compat_conflict",
        )
    if getattr(getattr(recipe, "transform", None), "kind", None) == "es":
        _check_es_gpu_budget(recipe, count)
    _refuse_vllm(recipe)
    server = _serves(recipe)
    cards: list[tuple[str, int | None]] = []
    if count > 1 or server:
        problem = _offload_problem(recipe, count) if fsdp_offload else None
        if problem:
            raise ActuatorRefusal(problem)
        cards = visible_gpus()
        if server:
            if getattr(getattr(recipe, "transform", None), "kind", None) == "mopd":
                needed = max(2, count + 1)
                asked = (
                    f"{count} to train on and at least 1 for MOPD student/teacher vLLM servers "
                    f"(transform.kind: mopd)"
                )
                _refuse_count(needed, asked, cards)
            elif _uses_sleep_wake_1gpu(recipe, cards, count):
                _refuse_count(
                    count,
                    "1 GPU shared by the trainer and sleep-mode vLLM (sleep/wake harness mode)",
                    cards,
                )
            else:
                asked = (
                    f"{count} to train on and 1 for the vLLM server that writes the model's answers "
                    f"(training.vllm_mode: {recipe.trainer_settings.vllm_mode})"
                )
                _refuse_count(count + 1, asked, cards)
    if check_fit:
        # Skip fit only if a caller mocked implausible sub-1 MiB stub byte counts for GPU counting.
        plausible = all(size is None or size >= 1024 * 1024 for _, size in cards)
        if plausible:
            check_before_download(
                recipe,
                cards,
                count,
                offload=fsdp_offload,
                eval_mode=getattr(recipe, "eval_mode", "fast"),
                **({} if read_hub else {"read_hub": False}),
            )
    return cards


def _offload_problem(recipe: Any, count: int) -> str | None:
    """Why ``--fsdp-offload`` cannot train this recipe on ``count`` GPUs, or ``None``: the unsloth
    engine (DDP only), and a loss that reads the output head's weight without calling the head
    (Liger's, and SFT's ``chunked_nll``), which the offload keeps in CPU memory until the head's
    forward runs. :func:`check` refuses on it; :func:`_check_fit` names the offload as a remedy only
    where it is ``None``."""
    if recipe.trainer_settings.engine == "unsloth":
        return (
            f"--fsdp-offload shares the model between the GPUs (FSDP2), which runs on the "
            f"actuator and trl engines; the unsloth engine (training.engine: unsloth) trains on "
            f"{count} GPUs with the whole model on each (DDP). Leave out --fsdp-offload, or train "
            f"on Actuator's own engine (training.engine: actuator). Nothing was run."
        )
    if recipe.transform.kind == "sft" and recipe.trainer_args.get("loss_type") == "chunked_nll":
        return (
            "--fsdp-offload keeps the output head's weight in CPU memory until the head's forward "
            "runs, and trainer_args.loss_type: chunked_nll reads that weight without calling the "
            "head, so the first step would fail. Remove loss_type to use the offload's nll default, "
            "choose the safe explicit nll or dft loss, or leave out --fsdp-offload. Nothing was run."
        )
    if recipe.trainer_settings.use_liger_kernel:
        return (
            "--fsdp-offload keeps the output head's weight in CPU memory until the head's forward "
            "runs, and training.use_liger_kernel reads that weight without calling the head, so "
            "the first step would fail. Switch it off, or leave out --fsdp-offload. Nothing was "
            "run."
        )
    from actuator.recipes.optimizers import get_custom_optimizer

    custom_opt = get_custom_optimizer(recipe.trainer_settings.optim)
    if custom_opt is not None and not custom_opt.fsdp2_safe:
        return (
            f"--fsdp-offload shares the model between the GPUs as PyTorch DTensors (FSDP2), "
            f"and training.optim: {custom_opt.name} does not support FSDP2. Set "
            f"training.optim: adamw_torch, or train with DDP without --fsdp-offload. "
            f"Nothing was run."
        )
    optim = str(recipe.trainer_settings.optim or "").strip().lower()
    if optim and ("bnb" in optim or "8bit" in optim or optim.startswith("paged_")):
        return (
            f"--fsdp-offload shares the model between the GPUs as PyTorch DTensors (FSDP2), "
            f"and training.optim: {recipe.trainer_settings.optim} is a bitsandbytes optimizer "
            f"that fails on DTensors on the first step. Set training.optim: adamw_torch, or "
            f"leave out --fsdp-offload. Nothing was run."
        )
    return None


def _refuse_count(needed: int, asked: str, cards: list[tuple[str, int | None]]) -> None:
    if needed > len(cards):
        seen = {0: "none is", 1: "1 is"}.get(len(cards), f"{len(cards)} are")
        raise ActuatorRefusal(
            f"This run needs {needed} GPUs ({asked}), but {seen} visible here. Ask for fewer, "
            f"or make more visible (CUDA_VISIBLE_DEVICES). Nothing was run."
        )


def _eval_mode_of(recipe: Any, args: Any = None) -> str:
    """Resolve effective eval mode (``fast`` | ``strict`` | ``none``) from CLI args and recipe."""
    if args is not None:
        if getattr(args, "no_eval", False):
            return "none"
        if getattr(args, "verify_export", False):
            return "strict"
        explicit = getattr(args, "eval_mode", None)
        if explicit in ("fast", "strict", "none"):
            return str(explicit)
    recipe_mode = getattr(recipe, "eval_mode", None)
    if recipe_mode in ("fast", "strict", "none"):
        return str(recipe_mode)
    return "fast"


def needs_subprocess(recipe: Any, args: Any) -> bool:
    """Return True ONLY when subprocess isolation is genuinely required.

    Subprocess isolation is kept for:
    - Explicit subprocess isolation (``args.force_subprocess``, e.g. narrowing
      ``CUDA_VISIBLE_DEVICES`` beside a shared pipeline vLLM server after CUDA init)
    - Multi-GPU distributed runs (``--gpus >= 2`` via ``accelerate launch``)
    - Dedicated vLLM rollout servers (``vllm_mode`` in ``server`` / ``async``)
    - ``--engine unsloth`` (requires ``import unsloth`` before ``transformers``/``trl``)
    - ``--eval strict`` / ``--verify-export`` (fresh-process verification of serialized bytes)

    Single-GPU ``--eval fast`` and ``--eval none`` runs execute directly in one Python/CUDA
    process via :func:`actuator.recipes.pipeline.run_pipeline`.
    """
    if bool(getattr(args, "force_subprocess", False)):
        return True
    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if kind == "es":
        # ES manages its own multi-GPU inference worker pool (no accelerate DDP/FSDP2).
        return _eval_mode_of(recipe, args) == "strict"
    if gpus >= 2:
        return True
    if _serves(recipe):
        return True
    engine = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
    if engine == "unsloth":
        return True
    from actuator.recipes.schema import is_gguf_source

    if (
        is_gguf_source(getattr(recipe, "model", None), getattr(recipe, "gguf_file", None))
        and getattr(getattr(recipe, "trainer_settings", None), "gguf_packed", "auto") is not False
    ):
        return False
    return _eval_mode_of(recipe, args) == "strict"


def _pipeline_runner() -> Any:
    try:
        from actuator.recipes.pipeline import run_pipeline

        return run_pipeline
    except ImportError:
        return None


def _result_exit_code(result: Any) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    if isinstance(result, int):
        return result
    code = getattr(result, "exit_code", None)
    if isinstance(code, int):
        return code
    if getattr(result, "blocked", False):
        return EXIT_BLOCKED
    gate = getattr(result, "ship_gate", None) or getattr(result, "verdict", None)
    if isinstance(gate, dict) and gate.get("blocks_export"):
        return EXIT_BLOCKED
    if getattr(gate, "blocks_export", False):
        return EXIT_BLOCKED
    return EXIT_OK


def _canary_suites(recipe: Any, args: Any) -> tuple[str, ...]:
    """The retention canary suites a launch makes, kept as suites: those the command line names
    (``--canary science``, ``--canary general,science``; a bare ``--canary`` is the general one),
    else the recipe's own ``canary`` as written. Read as on/off, ``science`` would run the general
    suite in its place and the run could be marked not certified on a check nobody asked for."""
    from actuator.eval.spec import normalize_canary_suites

    asked = getattr(args, "canary", None)
    return normalize_canary_suites(asked if asked else getattr(recipe, "canary", False))


def _run_single_process(args: Any, recipe: Any) -> int:
    """1-process fast path for single-GPU ``--eval fast`` and ``--eval none`` runs."""
    plain = not getattr(args, "verbose", False)
    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    offload = bool(getattr(args, "fsdp_offload", False))
    check_gpus(raw_gpus, fsdp_offload=offload)
    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if kind == "es":
        # ES spawns its own inference worker pool across the exact requested GPUs.
        from actuator.recipes.schema import ESSection

        resolved_workers, _ = _check_es_gpu_budget(recipe, gpus)
        es_cfg = recipe.transform.es or ESSection()
        if es_cfg.num_workers is None:
            es_cfg = es_cfg.model_copy(update={"num_workers": resolved_workers})
            recipe = recipe.model_copy(
                update={"transform": recipe.transform.model_copy(update={"es": es_cfg})}
            )
        _restrict_es_cuda_visibility(gpus, plain=plain)
    else:
        pinned = pin_one_card(plain=plain)
        if pinned:
            print(pinned, flush=True)

    # The refusals that need only the recipe and the model's config first (the memory check
    # reads no example), then those that read the examples (rows with images, a chat template's
    # turns), then the plan, which reads and cuts them all; the model is downloaded after.
    with writes_to(Path(os.devnull) if plain else None):
        cards = check(recipe, gpus, fsdp_offload=offload, check_fit=False)
        check_before_download(
            recipe, cards, gpus, offload=offload, eval_mode=_eval_mode_of(recipe, args)
        )
        _refuse_before_spending(recipe, args)
    _plan_run(args)

    run_dir = report_dir(args, recipe)
    overwrite = bool(getattr(args, "overwrite", False))
    eval_mode = _eval_mode_of(recipe, args)
    strict_gate = (
        True
        if getattr(args, "strict_gate", False)
        else bool(getattr(recipe, "strict_gate", False))
    )
    export_mode = getattr(args, "export_mode", None) or getattr(recipe, "export_mode", "adapter")
    canary_suites = _canary_suites(recipe, args)
    # As ``train`` writes it into the recipe it runs: on for the general suite, else the suites.
    canary: bool | str | None = None
    if canary_suites:
        canary = True if canary_suites == ("general",) else ",".join(canary_suites)
    judge = getattr(args, "judge", None) or getattr(recipe, "judge", None)

    if not bool(getattr(args, "dry_run", False)):
        from actuator.recipes.pipeline import refuse_claimed

        refuse_claimed(run_dir, overwrite=overwrite)
        args.claimed = run_dir
    runner = _pipeline_runner()
    if runner is not None:
        result = runner(
            recipe,
            out_dir=run_dir,
            overwrite=overwrite,
            dry_run=bool(getattr(args, "dry_run", False)),
            eval_mode=eval_mode,
            strict_gate=strict_gate,
            export_mode=export_mode,
            canary=canary,
            judge=judge,
            **({"held": args.held_out} if hasattr(args, "held_out") else {}),
        )
        return _result_exit_code(result)

    from actuator.recipes.pipeline import run_recipe

    return run_recipe(args)


def _plan_run(args: Any) -> None:
    """The run's plan (``_main._cmd_run``'s ``plan_run``: what it holds back, read and cut, and
    the plan said), made after the refusals that need only the recipe and the model's config and
    before anything is downloaded; nothing where the caller made it already (``held_out``)."""
    hook = getattr(args, "plan_run", None)
    if hook is not None and not hasattr(args, "held_out"):
        hook()


def relaunch(args: Any, recipe: Any) -> int:
    """Execute ``args`` via the 1-process fast path or isolated subprocess when needed."""
    ensure_persistent_compile_caches()
    with task_folder(recipe) as folder:
        if not needs_subprocess(recipe, args):
            extra_env = playing()
            prev_env = {k: os.environ.get(k) for k in extra_env}
            os.environ.update(extra_env)
            try:
                with _playing_here(folder):
                    return _run_single_process(args, recipe)
            finally:
                for key, old in prev_env.items():
                    if old is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old
                if folder is None:
                    after_playing()
        return _relaunch(args, recipe)


@contextlib.contextmanager
def _playing_here(folder: Path | None) -> Iterator[None]:
    """For a run that plays its tasks in this process: what :func:`playing` gives a child, the
    run's task folder as the temporary folder (``TMPDIR`` and :data:`tempfile.tempdir`, where
    Harbor writes each task's compose files), and on the way out, however the run ended (Ctrl-C
    and SIGTERM included, which end the process without exit handlers), the task containers it
    left removed (:func:`after_playing`). Seen without it: a run stopped by Ctrl-C left 7
    containers running."""
    if folder is None:
        yield
        return
    ensure_persistent_compile_caches()
    saved_env, saved_dir = os.environ.get("TMPDIR"), tempfile.tempdir
    os.environ["TMPDIR"] = tempfile.tempdir = str(folder)
    try:
        yield
    finally:
        if saved_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = saved_env
        tempfile.tempdir = saved_dir
        after_playing()


@contextlib.contextmanager
def _launch_spend_scope(recipe: Any, run_dir: Path, *, pipeline_mod: Any = None) -> Any:
    """Open or reuse a shared file-backed :class:`SpendLedger` spanning reference eval,
    launched training children, and ``after_training`` via ``ACTUATOR_SPEND_LEDGER_PATH``."""
    scope_fn = getattr(pipeline_mod, "_pipeline_spend_scope", None) if pipeline_mod is not None else None
    if callable(scope_fn):
        with scope_fn(recipe, run_dir) as ledger:
            yield ledger
        return
    existing = active_spend_ledger()
    if existing is not None:
        yield existing
        return
    budget = getattr(recipe, "budget", None) if recipe is not None else None
    max_cost = getattr(budget, "max_cost_usd", None) if budget is not None else None
    gpu_hourly = getattr(budget, "gpu_hourly_usd", None) if budget is not None else None
    env_path = os.environ.get(SPEND_LEDGER_PATH_ENV, "").strip()
    if max_cost is None and gpu_hourly is None and not env_path:
        yield None
        return
    target_path = Path(env_path) if env_path else (run_dir / "spend.json")
    ledger = SpendLedger.from_env_or_create(
        max_cost_usd=max_cost,
        gpu_hourly_usd=gpu_hourly,
        ledger_path=target_path,
    )
    prev_env = os.environ.get(SPEND_LEDGER_PATH_ENV)
    os.environ[SPEND_LEDGER_PATH_ENV] = str(target_path)
    entry_gpu_s = ledger.gpu_seconds
    t0 = time.perf_counter()
    with use_spend_ledger(ledger):
        try:
            yield ledger
        finally:
            elapsed = max(0.0, time.perf_counter() - t0)
            eff_rate = gpu_hourly if gpu_hourly is not None else ledger.gpu_hourly_usd
            if eff_rate is not None and elapsed > 0.0:
                unmetered = max(0.0, elapsed - max(0.0, ledger.gpu_seconds - entry_gpu_s))
                if unmetered > 0.0:
                    ledger.record_gpu_seconds(
                        unmetered, gpu_hourly_usd=eff_rate, raise_on_exceed=False
                    )
            try:
                if target_path.parent.is_dir():
                    ledger.write_json(target_path)
                if run_dir.is_dir() and (run_dir / "spend.json") != target_path:
                    ledger.write_json(run_dir / "spend.json")
            finally:
                if prev_env is None:
                    os.environ.pop(SPEND_LEDGER_PATH_ENV, None)
                else:
                    os.environ[SPEND_LEDGER_PATH_ENV] = prev_env


def _relaunch(args: Any, recipe: Any) -> int:
    """Subprocess-isolated execution for multi-GPU, Unsloth, vLLM server, or ``--eval strict``."""
    ensure_persistent_compile_caches()
    from actuator.audit.receipt import RECEIPT_FILENAME
    from actuator.cli._main import EXIT_OK
    from actuator.cli.live import progress
    from actuator.recipes import pipeline

    plain = not getattr(args, "verbose", False)
    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus  # `check` refuses fewer than 1
    offload = bool(getattr(args, "fsdp_offload", False))
    check_gpus(raw_gpus, fsdp_offload=offload)
    overwrite = bool(getattr(args, "overwrite", False))
    eval_mode = _eval_mode_of(recipe, args)
    is_es = getattr(getattr(recipe, "transform", None), "kind", None) == "es"
    es_resolved_workers: int | None = None
    if is_es:
        from actuator.recipes.schema import ESSection

        es_resolved_workers, _ = _check_es_gpu_budget(recipe, gpus)
        es_cfg = recipe.transform.es or ESSection()
        if es_cfg.num_workers is None:
            es_cfg = es_cfg.model_copy(update={"num_workers": es_resolved_workers})
            recipe = recipe.model_copy(
                update={"transform": recipe.transform.model_copy(update={"es": es_cfg})}
            )
    server = _serves(recipe)
    if is_es:
        _restrict_es_cuda_visibility(gpus, plain=plain)
    elif gpus == 1 and not server:
        # Before `check`, whose vLLM check may be the first to start CUDA.
        pinned = pin_one_card(plain=plain)
        if pinned:
            print(pinned, flush=True)
    with writes_to(Path(os.devnull) if plain else None):
        cards = check(recipe, gpus, fsdp_offload=offload, check_fit=False)
    # As on one process: the memory check (the model's config alone) before the refusals that
    # read the examples, then the plan, then the download.
    check_before_download(recipe, cards, gpus, offload=offload, eval_mode=eval_mode)
    with writes_to(Path(os.devnull) if plain else None):
        _refuse_before_spending(recipe, args)
    _plan_run(args)
    is_mopd = getattr(getattr(recipe, "transform", None), "kind", None) == "mopd"
    sleep_mode = server and (not is_mopd) and _uses_sleep_wake_1gpu(recipe, cards, gpus)
    use_lora_server = server and (not is_mopd) and _has_harness(recipe)
    server_port = (
        _resolve_vllm_port(
            recipe,
            enable_lora=use_lora_server,
            enable_sleep_mode=sleep_mode,
        )
        if (server and not is_mopd)
        else VLLM_PORT
    )
    server_url = f"http://{VLLM_HOST}:{server_port}"
    if server and not is_mopd:
        _refuse_taken_port(server_url)
    if server and is_mopd:
        mopd_managed_ids = list(_mopd_managed_teachers(recipe))
        mopd_plan = plan_mopd_gpu_partition(
            cards,
            trainer_gpus=gpus,
            teacher_ids=mopd_managed_ids,
        )
        train_on = mopd_plan["train_cards"]
    else:
        train_on = (cards[:gpus] if sleep_mode else (cards[:-1] if server else cards))[:gpus]
    if train_on and (len(train_on) < len(cards) or is_es):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(card for card, _ in train_on)

    target_root = Path(args.out or recipe.report)
    if overwrite:
        target_dir = target_root / (getattr(args, "new_run_id", None) or "")
        if target_dir.is_dir():
            for artifact in getattr(pipeline, "RUN_ARTIFACTS", ()):
                victim = target_dir / artifact
                if victim.is_dir() and not victim.is_symlink():
                    _discard_scored(victim)
                elif victim.exists():
                    victim.unlink(missing_ok=True)
    run_dir = pipeline.claim_run_dir(
        target_root, new_run_id=getattr(args, "new_run_id", None)
    )
    args.claimed = run_dir
    with _launch_spend_scope(recipe, run_dir, pipeline_mod=pipeline) as spend_ledger:
        # The split every kind of run trains from and is judged on, written here, by the process
        # that measures and judges, and handed to the training it launches (SPLIT_ENV).
        held = args.held_out if hasattr(args, "held_out") else pipeline.plan_held_out(recipe)
        named = recipe.transform.dataset
        recipe, advisory = pipeline.write_held_out(recipe, held, run_dir, processes=gpus)
        pipeline._ADVISED[:] = [advisory]  # for the receipt after_training writes
        handed = recipe.transform.dataset if recipe.transform.dataset != named else None
        refused_file = getattr(pipeline, "REFUSED_FILE", "refused.txt")
        (run_dir / refused_file).unlink(missing_ok=True)
        log = run_dir / TRAINING_LOG if plain else None
        config = (
            _accelerate_config(recipe, train_on, offload=offload, plain=plain)
            if (gpus > 1 and not is_es)
            else None
        )

        if eval_mode != "none" and hasattr(pipeline, "measure_reference"):
            doing = "getting its scores first, to compare yours against (downloading it if needed) ..."
            try:
                with saying(labelled("Original", [doing])[0] if plain else None, log) as ending:
                    recipe = pipeline.measure_reference(
                        recipe,
                        target_root,
                        use_cache=not getattr(args, "no_cache", False),
                        verbose=bool(getattr(args, "verbose", False)),
                        log=log,
                    )
                    if pipeline.reference_was_cached():
                        ending[0] = " already measured"
            except pipeline.ChildFailed as failed:
                return _crashed(failed.log, failed.ended)
        else:
            # Nothing to measure first, so the model is fetched here alone: once, before the
            # training processes start, which then read it from the cache.
            (run_dir / pipeline.PHASES_FILE).write_text("", encoding="utf-8")
            getting = "the model (downloading it if needed) ..."
            with saying(labelled("Getting", [getting])[0] if plain else None, log):
                pipeline.download_phase(recipe, run_dir)
        argv = _run_argv(args, recipe)
        unsloth = recipe.trainer_settings.engine == "unsloth"
        unsloth_py = sys.executable
        if unsloth:
            from actuator.adapters.trl.unsloth import interpreter as unsloth_interpreter

            unsloth_py = unsloth_interpreter() or sys.executable
        if gpus > 1 and not is_es:
            launcher_py = unsloth_py if unsloth else sys.executable
            command = [launcher_py, "-m", "accelerate.commands.launch", "--num_processes"]
            command += [str(gpus), "--config_file", str(config)]
            if recipe.trainer_settings.dtype is not None:
                command += ["--mixed_precision", "no"]
            if offload:
                command += ["--fsdp_offload_params", "true"]
            if unsloth:
                command += ["--no_python", unsloth_py, "-c", UNSLOTH_FIRST, *argv]
            else:
                command += ["-m", "actuator.cli", *argv]
        elif unsloth:
            command = [unsloth_py, "-c", UNSLOTH_FIRST, *argv]
        else:
            command = [sys.executable, "-m", "actuator.cli", *argv]
        original_sources = getattr(recipe, "original_sources", None)
        active_ledger = spend_ledger or active_spend_ledger()
        spend_ledger_env: dict[str, str] = {}
        if active_ledger is not None and active_ledger.ledger_path is not None:
            spend_ledger_env[SPEND_LEDGER_PATH_ENV] = str(active_ledger.ledger_path)
        env = {
            **os.environ,
            **spend_ledger_env,
            getattr(pipeline, "TRAINING_STAGE_ENV", "ACTUATOR_TRAINING_STAGE"): str(run_dir),
            **(
                {
                    getattr(pipeline, "ES_NUM_WORKERS_ENV", "ACTUATOR_ES_NUM_WORKERS"): str(
                        es_resolved_workers
                    )
                }
                if is_es and es_resolved_workers is not None
                else {}
            ),
            **(
                {
                    getattr(pipeline, "ORIGINAL_SOURCES_ENV", "ACTUATOR_ORIGINAL_SOURCES"): json.dumps(
                        original_sources, sort_keys=True
                    )
                }
                if original_sources
                else {}
            ),
            **playing(),
            **({pipeline.SPLIT_ENV: str(handed)} if handed else {}),
        }
        if log is not None:
            env.setdefault("PYTHONUNBUFFERED", "1")
        if gpus > 1 and not is_es and not any(name in env for name in RECORDER_SIZE):
            env[RECORDER_SIZE[0]] = "0"
        if unsloth:
            from actuator.adapters.trl.unsloth import standby

            if standby(recipe):
                env.setdefault("UNSLOTH_VLLM_STANDBY", "1")
        if _resolve_launch_vllm_weight_sharing(recipe, gpus=gpus) == "sleep":
            _disable_expandable_segments_in_env(env)
        if server and not is_mopd:
            env[SERVER_ENV] = server_url
            env["VLLM_HOST_IP"] = VLLM_HOST
            if sleep_mode:
                env[SLEEP_MODE_ENV] = "1"
        vllm_card = (cards[0][0] if sleep_mode else cards[-1][0]) if (server and not is_mopd) else ""
        around = (
            _vllm_server(
                recipe,
                vllm_card,
                plain=plain,
                log=log,
                vllm_port=server_port,
                enable_lora=use_lora_server,
                enable_sleep_mode=sleep_mode,
            )
            if (server and not is_mopd)
            else None
        )
        progress_file = getattr(pipeline, "PROGRESS_FILE", "metrics.jsonl")
        shown = progress(
            run_dir / progress_file, out=sys.stdout, tty=sys.stdout.isatty(), plain=plain
        )
        stopping = "the training ..." if gpus == 1 else (
            f"the training on {gpus} GPUs; this can take up to a minute ..."
        )
        scored_export = getattr(pipeline, "SCORED_EXPORT", "export-native.scoring")
        since = log.stat().st_size if log is not None and log.is_file() else 0
        # With -v on several GPUs, what the stage writes to stderr passes through here, so an NCCL
        # watchdog timeout in it is read as it is from the log without -v (_exit_code).
        said = bytearray() if log is None and gpus > 1 and os.name == "posix" else None
        try:
            try:
                if server and is_mopd:
                    with (
                        _ensure_sigterm_unwinds(),
                        _mopd_servers(
                            recipe,
                            cards,
                            gpus,
                            plain=plain,
                            log=log,
                        ) as (mopd_student_url, mopd_teacher_urls),
                    ):
                        env[SERVER_ENV] = mopd_student_url
                        env[TEACHER_SERVERS_ENV] = json.dumps(mopd_teacher_urls, sort_keys=True)
                        env["VLLM_HOST_IP"] = VLLM_HOST
                        code = _call(
                            command,
                            env=env,
                            log=log,
                            alone=gpus > 1 and not is_es,
                            showing=shown,
                            stopping=labelled("Stopping", [stopping])[0],
                            said=said,
                        )
                        tail = _last_lines(log) if log is not None and code != 0 else None
                else:
                    with around or contextlib.nullcontext():
                        code = _call(
                            command,
                            env=env,
                            log=log,
                            alone=gpus > 1 and not is_es,
                            showing=shown,
                            stopping=labelled("Stopping", [stopping])[0],
                            said=said,
                        )
                        tail = _last_lines(log) if log is not None and code != 0 else None
            finally:
                after_playing()
            code = _exit_code(code, run_dir, gpus, log, tail=tail, since=since, said=said)
            if code != EXIT_OK:
                return code
            if hasattr(pipeline, "after_training"):
                if plain and eval_mode != "none":
                    print("Measuring your model the same way ...", flush=True)
                try:
                    with writes_to(log):
                        return pipeline.after_training(recipe, run_dir, args, log=log)
                except pipeline.ChildFailed as failed:
                    return _crashed(failed.log, failed.ended)
            return code
        finally:
            if not (run_dir / RECEIPT_FILENAME).is_file():
                _discard_scored(run_dir / scored_export)


def _discard_scored(folder: Path) -> None:
    """Remove ``folder``, the run's scored export or its task folder (:func:`task_folder`), when it
    is there. A removal that fails is said on stderr and never raised, so it cannot replace the
    reason the run ended."""
    import shutil

    try:
        if folder.is_dir():
            shutil.rmtree(folder)
    except OSError as exc:
        print(
            f"Could not remove {folder} ({exc.strerror or exc}); it holds no result, so delete "
            f"it to free its space.",
            file=sys.stderr,
        )


def pin_one_card(*, plain: bool = False, apply: bool = True) -> str | None:
    """One process trains on one GPU: on a machine with several visible, the first of them
    (``CUDA_VISIBLE_DEVICES``'s first entry when it is set) becomes the only one this process
    and its children see, before CUDA starts here. Otherwise transformers wraps the model in
    ``nn.DataParallel`` over every visible card and multiplies the batch by their number
    while the receipt records one process.
    Inside a launch the launcher chose the cards. Returns the line
    that says so (``plain``: without the card's id), or ``None`` when nothing changed.
    ``apply=False`` (a dry run, the app's preview, which runs in the server's own process)
    returns the line and changes nothing: only the process that trains is pinned, so a preview
    never narrows what the jobs a server starts afterwards can see."""
    if inside_launch():
        return None
    cards = visible_gpus()
    if len(cards) < 2 or os.environ.get("CUDA_VISIBLE_DEVICES") == cards[0][0]:
        return None  # one card, or pinned already (``detect`` is read once per process)
    if apply:
        os.environ["CUDA_VISIBLE_DEVICES"] = cards[0][0]
    which = "" if plain else f" ({cards[0][0]})"
    return (
        f"Training on one of the {len(cards)} GPUs visible here{which}; --gpus "
        f"{len(cards)} trains on all of them."
    )


def visible_gpus() -> list[tuple[str, int | None]]:
    """``(id, total memory in bytes, or None)`` for each NVIDIA GPU this process may use, in the
    order the run sees them: ``recipes.hardware.detect``'s ``gpu_ids`` and the parallel
    ``card_memory_gib`` (``None`` where the driver reports no memory: a MIG slice, an ``[N/A]``
    board; the launch then takes DDP with that reason), the one reading of ``nvidia-smi`` and of
    ``CUDA_VISIBLE_DEVICES`` (torch's rule). Read once per process: ``detect`` is cached.

    Each id is the card's UUID (``GPU-…``; a MIG slice's own id), and it is what this module
    writes into ``CUDA_VISIBLE_DEVICES``, because an index means two cards to two readers:
    nvidia-smi numbers cards by PCI bus, CUDA and torch by default fastest first. A UUID is one
    card to every reader: CUDA; torch 2.13, which reads a ``GPU-`` list
    (``cuda/__init__.py:913-914``) and matches it to NVML's UUIDs (``:1000-1030``,
    ``:1032-1060``, ``:1092-1110``); vLLM 0.30.0, which looks it up in NVML
    (``platforms/cuda.py:783-788``); and ``hardware.detect``."""
    from actuator.recipes import hardware

    machine = hardware.detect()
    if machine.kind != "cuda":
        return []
    return [
        (card, None if gib is None else round(gib * 1024**3))
        for card, gib in zip(machine.gpu_ids, machine.card_memory_gib, strict=True)
    ]


def _refuse_before_spending(recipe: Any, args: Any) -> None:
    """Pre-spend recipe and machine checks before launching or downloading."""
    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    try:
        from actuator.recipes import pipeline as _mod
    except ImportError:
        _mod = None
    if _mod is not None:
        validate_fn = getattr(_mod, "validate_document", None)
        if validate_fn is not None:
            validate_fn(recipe, processes=gpus)
        refuse_engine = getattr(_mod, "refuse_unavailable_engine", None)
        if refuse_engine is not None:
            refuse_engine(recipe)
    _kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if _kind == "es":
        return  # ES uses its own inference workers; refuse_unavailable_engine checked it above
    if _kind in ("embed", "rerank"):
        from actuator.adapters.embed import refuse_unavailable_embed

        refuse_unavailable_embed(recipe)
        return
    if getattr(getattr(recipe, "transform", None), "backend", "trl") != "trl":
        return
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        engine = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
        if engine == "mlx":
            return  # mlx-lm trains without torch; refuse_unavailable_engine checked it above
        from actuator.engine import refusal

        raise refusal(engine)
    from actuator.adapters.trl.appliance import refuse_unavailable

    refuse_unavailable(recipe)


def _refuse_vllm(recipe: Any) -> None:
    """The RL adapter's refusals of this recipe's vLLM generation (``vllm_unavailable(recipe)``),
    asked in the process that launches, before the GPUs are split: inside the training a launch
    starts, the server's GPU is already hidden, so there only the adapter's machine check runs.
    Asked through the adapter (``actuator/cli`` may not import torch); without the trl extra
    nothing here can run the recipe, and a dry run still prints it."""
    if not _generates_with_vllm(recipe):
        return
    if inside_launch():  # asked before it
        return
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return
    from actuator.adapters.trl.methods import vllm_unavailable

    reason = vllm_unavailable(recipe)
    if reason:
        raise ActuatorRefusal(reason)


def inside_launch() -> bool:
    """Whether this process is a training stage a launcher started."""
    from actuator.recipes.pipeline import TRAINING_STAGE_ENV

    return any(name in os.environ for name in (TRAINING_STAGE_ENV, SERVER_ENV, "RANK"))


def _generates_with_vllm(recipe: Any) -> bool:
    """Whether the model writes its answers with vLLM while it trains (``training.use_vllm``):
    GRPO, SDPO (when ``use_vllm=True``), MOPD (always), and on-policy distillation."""
    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    if kind == "mopd":
        return True
    on_policy = kind == "distill" and bool(settings.distill_on_policy)
    return (kind in ("grpo", "sdpo") or on_policy) and bool(settings.use_vllm)


def _serves(recipe: Any) -> bool:
    """Whether this launch starts the vLLM server(s): a recipe that generates with vLLM
    (:func:`_generates_with_vllm`) in ``server`` or ``async`` mode, and not already inside the
    training such a launch started or pointed at an external vLLM server."""
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    external_url = str(trainer_args.get("vllm_server_base_url") or "").strip()
    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if kind == "mopd":
        if SERVER_ENV in os.environ:
            return False
        if external_url:
            if _mopd_managed_teachers(recipe):
                raise ActuatorRefusal(
                    "MOPD specifies an external student vLLM server "
                    "(trainer_args.vllm_server_base_url) together with transform.teacher_models "
                    "/ transform.teacher_model, but no transform.teacher_server_urls. Supply "
                    "transform.teacher_server_urls pointing to your running teacher vLLM "
                    "server(s), or omit trainer_args.vllm_server_base_url so Actuator launches "
                    "managed student and teacher servers together. Nothing was run."
                )
            return False
        return True
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    return (
        _generates_with_vllm(recipe)
        and is_dedicated_vllm_server(recipe.trainer_settings.vllm_mode, use_vllm=True)
        and SERVER_ENV not in os.environ
        and not external_url
    )


def _run_argv(args: Any, recipe: Any) -> list[str]:
    """``args`` as the ``actuator run`` command line the isolated training stage executes."""
    argv = ["run", str(args.recipe), "--out", str(args.out or recipe.report)]
    if getattr(args, "new_run_id", None):
        argv += ["--new-run-id", args.new_run_id]
    eval_mode = _eval_mode_of(recipe, args)
    if eval_mode:
        argv += ["--eval", eval_mode]
    judge = getattr(args, "judge", None) or getattr(recipe, "judge", None)
    if judge and eval_mode != "none":
        argv += ["--judge", str(judge)]
    if getattr(args, "strict_gate", False):
        argv.append("--strict-gate")
    export_mode = getattr(args, "export_mode", None)
    if export_mode:
        argv += ["--export", str(export_mode)]
    canary_suites = _canary_suites(recipe, args)
    if canary_suites:
        # With its suites: a bare ``--canary`` names the general one, which would stand in for
        # ``science`` on the stage's own command line.
        argv.append(f"--canary={','.join(canary_suites)}")
    # The controls and early stop typed beside the recipe, which the training reads again from
    # its file (``train`` writes its own into the recipe it runs).
    for name in ("preserve_kl", "replay_mix", "adaptive_kl"):
        value = getattr(args, name, None)
        if value is not None:
            argv += [f"--{name.replace('_', '-')}", str(value)]
    if getattr(args, "early_stop", False):
        argv.append("--early-stop")
    stop_after = getattr(args, "stop_after_round", None)
    if stop_after is not None:
        argv += ["--stop-after-round", str(int(stop_after))]
    fast_tok = getattr(args, "fast_tokenizer", None)
    if fast_tok is not None:
        argv += ["--fast-tokenizer", str(fast_tok)]
    if getattr(args, "overwrite", False):
        argv.append("--overwrite")
    if getattr(args, "verbose", False):
        argv.append("--verbose")
    return argv


def _accelerate_config(
    recipe: Any, cards: list[tuple[str, int | None]], *, offload: bool = False, plain: bool
) -> Path:
    """TRL's packaged config for this launch, and one line saying which and why (``plain``: why,
    without the config's name): FSDP2 under
    ``--fsdp-offload``; else DDP when the memory estimate's training term fits the smallest GPU,
    FSDP2 when it does not, DDP when either number is unavailable. FSDP2 runs on the actuator
    and trl engines: the unsloth engine's launch that needs it is refused here, before anything
    is spent."""
    trl = importlib.util.find_spec("trl")  # found on disk, not imported (see the module doc)
    if (
        trl is None
        or not trl.submodule_search_locations
        or not importlib.util.find_spec("accelerate")
    ):
        from actuator import engine

        raise ActuatorRefusal(
            "--gpus needs the trl extra (accelerate and TRL's launch configs): "
            f"{install_command('trl', 'cuda')}. Nothing was run.",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        )
    configs = Path(next(iter(trl.submodule_search_locations))) / "accelerate_configs"
    count = len(cards)
    if offload:  # asked for: no estimate decides it
        name = "fsdp2"
        line = (
            "the GPUs share the model and keep its parameters in CPU memory (--fsdp-offload); "
            "the loss goes through the output head, so long rows take more GPU memory"
        )
    else:
        name, line = _shared_or_whole(recipe, cards)
    engine = "DDP" if name == "multi_gpu" else "FSDP2"
    _refuse_unsloth_fsdp2(recipe, count, name, line)
    _refuse_custom_optim_fsdp2(recipe, count, name, line)
    if plain:
        print(f"Training on {count} GPUs: {line}.", flush=True)
    else:
        print(f"Training on {count} GPUs with {engine} (TRL's {name}.yaml): {line}.", flush=True)
    return configs / f"{name}.yaml"


def _refuse_unsloth_fsdp2(recipe: Any, count: int, name: str, line: str) -> None:
    """Refuse an Unsloth multi-GPU launch that requires FSDP2 sharding (Unsloth supports DDP only)."""
    if name == "fsdp2" and recipe.trainer_settings.engine == "unsloth":
        raise ActuatorRefusal(
            f"On {count} GPUs, {line}, and the unsloth engine (training.engine: unsloth) trains "
            f"with the whole model on each GPU (DDP); sharing it (FSDP2) runs on the actuator and "
            f"trl engines. Train on Actuator's own engine (training.engine: actuator), or a "
            f"smaller model. Nothing was run."
        )


def _refuse_custom_optim_fsdp2(recipe: Any, count: int, name: str, line: str) -> None:
    """Refuse a multi-GPU launch that falls back to FSDP2 for a DDP-only custom optimizer."""
    if name != "fsdp2":
        return
    from actuator.recipes.optimizers import get_custom_optimizer

    custom_opt = get_custom_optimizer(getattr(recipe.trainer_settings, "optim", None))
    if custom_opt is not None and not custom_opt.fsdp2_safe:
        raise ActuatorRefusal(
            f"On {count} GPUs, {line}, and training.optim: {custom_opt.name} trains with the "
            f"whole model on each GPU (DDP) rather than FSDP2 sharding. Lower batch size or "
            f"max_length so each GPU fits DDP, or switch training.optim to adamw_torch for FSDP2. "
            f"Nothing was run.",
            code="compat_conflict",
        )


def _resumes_fsdp(recipe: Any) -> Path | None:
    """Return the checkpoint path when ``recipe.trainer_settings.resume_from_checkpoint``
    points to an FSDP checkpoint, else ``None``."""
    settings = getattr(recipe, "trainer_settings", None)
    ckpt = getattr(settings, "resume_from_checkpoint", None)
    if not ckpt:
        return None
    from actuator.recipes.pipeline import is_fsdp_checkpoint

    path = Path(str(ckpt))
    return path if is_fsdp_checkpoint(path) else None


def check_before_download(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    gpus: int,
    *,
    offload: bool,
    eval_mode: str = "fast",
    read_hub: bool = True,
) -> dict[str, Any]:
    """Pre-download memory fit and whole-load checks on the cards the run trains on (on an Apple
    Silicon Mac, its unified memory); returns the fit's verdict (:func:`_check_fit`), which the
    plan preview shows."""
    fsdp_ckpt = _resumes_fsdp(recipe)
    if fsdp_ckpt is not None and gpus < 2:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {fsdp_ckpt} is an FSDP checkpoint, which can "
            f"only resume under FSDP on 2 or more GPUs (--gpus 2 or more). Pass --gpus 2 "
            f"(or more), or remove resume_from_checkpoint to start fresh. Nothing was run."
        )
    dedicated_server = _serves(recipe) and not _uses_sleep_wake_1gpu(recipe, cards, gpus)
    train_on = (cards[:-1] if dedicated_server else cards)[:gpus]
    used = train_on or visible_gpus()[:1]  # one process: the card `pin_one_card` left it
    route = (
        _shared_or_whole(recipe, train_on, read_hub=read_hub) if gpus > 1 and not offload else None
    )
    sharded = gpus > 1 and (offload or (route is not None and route[0] == "fsdp2"))
    verdict = _check_fit(recipe, used, offload=offload, read_hub=read_hub)
    _refuse_whole_loads(
        recipe,
        used,
        sharded=sharded,
        offload=offload,
        quantization=getattr(recipe, "quantization", None),
        eval_mode=eval_mode,
        read_hub=read_hub,
    )
    if route is not None:
        _refuse_unsloth_fsdp2(recipe, len(train_on), route[0], route[1])
        _refuse_custom_optim_fsdp2(recipe, len(train_on), route[0], route[1])
    return verdict


def _shared_or_whole(
    recipe: Any, cards: list[tuple[str, int | None]], *, read_hub: bool = True
) -> tuple[str, str]:
    """``(TRL's config name, the reason)`` from the memory estimate, the route of
    ``memory.share``: DDP (``multi_gpu``) when the training term fits the smallest GPU, FSDP2 when
    it does not, DDP when either number is unavailable; under FSDP2 the reason adds each GPU's
    share. Where the estimate has no activation term (a layer it does not inventory), the
    training with no activations decides it, and the reason says so."""
    from actuator.recipes import memory

    fsdp_ckpt = _resumes_fsdp(recipe)
    if fsdp_ckpt is not None:
        return (
            "fsdp2",
            f"resuming FSDP checkpoint {fsdp_ckpt.name}, so the GPUs share the model with FSDP2",
        )

    sizes = [size for _, size in cards]
    smallest = min(sizes) if sizes and None not in sizes else None
    try:
        gguf_file = getattr(recipe, "gguf_file", None)
        config = (
            memory.read_config(recipe.model, gguf_file=gguf_file)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False, gguf_file=gguf_file)
        )
        settings = (
            memory.settings_of(recipe)
            if read_hub
            else memory.settings_of(recipe, read_hub=False)
        )
        need = memory.estimate(config, settings)
    except memory.Unavailable as why:  # it says why; the run proceeds as written
        return "multi_gpu", f"each GPU holds the whole model (no memory estimate: {why})"
    if smallest is None:
        return (
            "multi_gpu",
            "each GPU holds the whole model (nvidia-smi did not report the GPUs' memory)",
        )
    each = memory.share(need, len(cards), smallest)
    takes = (
        f"about {need.training / memory.GIB:.1f} GiB"
        if need.training is not None
        else f"at least {need.floor / memory.GIB:.1f} GiB before its activations"
    )
    if each.route == "ddp":
        return "multi_gpu", (
            f"training takes {takes}, which fits the smallest GPU's "
            f"{smallest / memory.GIB:.1f} GiB, so each GPU holds the whole model"
        )
    on_each = each.floor if each.need is None else each.need
    return "fsdp2", (
        f"training takes {takes}, more than the smallest GPU's {smallest / memory.GIB:.1f} GiB, "
        f"so the GPUs share the model, {'at least' if each.need is None else 'about'} "
        f"{on_each / memory.GIB:.1f} GiB on each"
    )


_FIT_WARNED: set[tuple[Any, ...]] = set()
"""Deduplicates non-refusal fit advisory lines when both ``launch.check`` and a later
``check_before_download`` run on the same recipe in one process."""


def _resolve_launch_vllm_weight_sharing(
    recipe: Any,
    *,
    gpus: int = 1,
    config: Any = None,
) -> str:
    """Resolve ``training.vllm_weight_sharing`` before spawning the training subprocess."""
    settings = getattr(recipe, "trainer_settings", None)
    if settings is None or not getattr(settings, "use_vllm", False):
        return "none"
    raw = getattr(settings, "vllm_weight_sharing", None)
    if raw in (None, "none", "off", False):
        return "none"
    if gpus > 1:
        return "none"
    if raw in ("shared", "sleep"):
        return str(raw)
    if raw != "auto":
        return "none"
    cfg = config
    if cfg is None:
        try:
            from actuator.recipes import memory

            cfg = memory.read_config(
                recipe.model,
                read_hub=False,
                gguf_file=getattr(recipe, "gguf_file", None),
            )
        except Exception:  # noqa: BLE001
            cfg = None
    from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

    return resolve_vllm_weight_sharing_auto(cfg, recipe, gpus=gpus)


def _disable_expandable_segments_in_env(env: dict[str, str]) -> None:
    """Strip ``expandable_segments:True`` from CUDA allocator env vars for vLLM sleep mode."""
    for var in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        raw = env.get(var)
        if not raw:
            continue
        parts = []
        changed = False
        for token in raw.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            key, sep, val = stripped.partition(":")
            if key.strip().lower() == "expandable_segments" and sep and val.strip().lower() == "true":
                parts.append("expandable_segments:False")
                changed = True
            else:
                parts.append(stripped)
        if changed:
            env[var] = ",".join(parts)


def _warn_fit_once(key: tuple[Any, ...], message: str) -> None:
    if key not in _FIT_WARNED:
        _FIT_WARNED.add(key)
        print(message, flush=True)


def _check_fit(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    *,
    offload: bool,
    read_hub: bool = True,
) -> dict[str, Any]:
    """Before the download, each GPU's share of the training (``memory.share``) against the
    smallest of ``cards``, the GPUs the run trains on, less a colocated vLLM's share
    (``hardware.colocated_share``, as ``hardware.fits`` sets it aside); on an Apple Silicon Mac
    (no ``cards``, the run on the mlx engine or ``training.device: mps``), the plan's share
    against the memory the Mac lets its graphics use (``hardware.mac_room``, Metal's
    recommended working set, the wired limit mlx-lm trains in). The verdict is
    ``hardware.judge``'s, the one rule a plan is judged by. Within it, nothing is said. Above it,
    a value the user declared (``actuator run``'s recipe, or one typed to ``train``; what
    ``train`` chose, it fitted already on CUDA) runs as declared after one line: the share and the
    card, the per-device batch and accumulation that keep the rows per optimizer step and fit
    (``memory.fit_batch``), as flags to paste, the ``--low-memory`` share, and ``--fsdp-offload``
    by name, warning that the model may not fit while proceeding with the user's explicit choice.
    Refused, exit 2, only where no batch can fit: the share with no activations
    (``Share.floor``) above the card, the least a step needs, as :func:`_refuse_whole_loads`
    refuses on the least a write needs. The refusal names ``--low-memory``, ``--fsdp-offload`` or
    more GPUs only where the run each leads to on this machine passes this rule and
    :func:`_refuse_whole_loads` (:func:`_admitted`). No line prints a figure for
    ``--fsdp-offload``: not these lines where it is named, nor these lines or the route line
    (:func:`_accelerate_config`) under a typed ``--fsdp-offload``, where they say whether the run
    fits and not by how much. Its estimated share is far below what two runs used, cause unknown:
    one run each of a 10-step LoRA (r 16) SFT, ``actuator train --gpus 2 --fsdp-offload`` on two
    RTX 3090s, of ``Qwen/Qwen2.5-7B-Instruct`` unquantized and ``Qwen/Qwen2.5-14B-Instruct`` in
    nf4, whose first process peaked at 16.60 and 19.50 GiB of torch allocation against estimates
    of 7.58 and 8.13 GiB. Where the estimate has no activation term (a model whose layer it does
    not inventory) the floor alone is checked, so the refusal holds for every model; above the
    floor one line says the batch's fit is found when training starts, naming the method's least
    per-device batch with the accumulation that keeps the rows per optimizer step, the rung
    ``train`` writes for such a model (``recipes/train._floor_batch``), where the batch is above it;
    nothing where the recipe sets ``trainer_args.auto_find_batch_size`` itself. Where the estimate
    cannot be made it says why on one process (the route line says it on several) and the run
    proceeds as written. Nothing to check against without the GPUs' memory, on the CPU, or off
    the TRL backend.

    Returns the verdict, which the plan preview shows as it is (``_main._estimate``):
    ``{"fit", "peak_gib", "memory_gib", "reason", "basis"}``, ``fit`` as ``hardware.judge``
    gives it (``not_checked`` where nothing was checked), ``peak_gib`` the figure compared (each
    GPU's share at the plan's batch, the least a batch needs where the estimate counts no
    activations; ``None`` under ``--fsdp-offload`` or where nothing was compared), ``memory_gib``
    the memory it was compared with (the smallest card, or the Mac's), ``reason`` what the figure
    is and the verdict, in words, and ``basis`` ``"estimated"`` where a figure was compared
    (the estimate of this plan; no measurement is catalogued for a plan's settings), else
    ``None``."""
    from actuator.recipes import hardware, memory

    gib = memory.GIB
    settings = recipe.trainer_settings
    mac = not cards and hardware.detect().kind == "mps"
    vram_cap_gib = hardware.vram_limit_gib(getattr(settings, "vram_limit_gb", None))
    vram_cap_bytes = int(vram_cap_gib * gib) if vram_cap_gib is not None else None
    sizes: list[int | None] = [
        (min(size, vram_cap_bytes) if (size is not None and vram_cap_bytes is not None) else size)
        for _, size in cards
    ]
    if mac and (settings.engine == "mlx" or settings.device == "mps"):
        sizes = [hardware.mac_room()]

    def verdict(
        fit: str, figure: int | None, reason: str, card_bytes: int | None = None
    ) -> dict[str, Any]:
        shown = None if offload or figure is None else round(figure / gib, 1)
        return {
            "fit": fit,
            "peak_gib": shown,
            "memory_gib": None if card_bytes is None else round(card_bytes / gib, 1),
            "reason": reason,
            "basis": None if shown is None else "estimated",
        }

    if recipe.transform.backend != "trl":
        return verdict("not_checked", None, "this run's backend is not checked for memory")
    if not sizes:
        return verdict(
            "not_checked", None, "this run trains on the processor, whose memory is not checked"
        )
    if None in sizes:
        return verdict(
            "not_checked",
            None,
            "this Mac did not say how much of its memory its graphics may use"
            if mac
            else "the graphics card did not report its memory",
        )
    if not mac and settings.device not in (None, "cuda"):
        return verdict(
            "not_checked", None, f"this run trains on {settings.device}, whose memory is not checked"
        )
    processes, card = len(sizes), min(size for size in sizes if size is not None)
    colocated_doc = {
        "model": getattr(recipe, "model", None),
        "gguf_file": getattr(recipe, "gguf_file", None),
        "lora": getattr(recipe, "lora", None),
        "quantization": getattr(recipe, "quantization", None),
        "transform": {
            "kind": getattr(getattr(recipe, "transform", None), "kind", None),
            "harness": getattr(getattr(recipe, "transform", None), "harness", None),
        },
        "training": {
            "use_vllm": settings.use_vllm,
            "vllm_mode": settings.vllm_mode,
            "vllm_weight_sharing": getattr(settings, "vllm_weight_sharing", None),
            "engine": settings.engine,
            "dtype": settings.dtype,
            "optim": settings.optim,
            "distill_on_policy": getattr(settings, "distill_on_policy", False),
            "gguf_packed": getattr(settings, "gguf_packed", "auto"),
            "experts_in_4bit": getattr(settings, "experts_in_4bit", None),
            "engram_offload": getattr(settings, "engram_offload", None),
            "ple_cpu_offload": getattr(settings, "ple_cpu_offload", None),
            "chat_template": getattr(settings, "chat_template", None),
            "qat_scheme": getattr(settings, "qat_scheme", None),
            "fp8_training": getattr(settings, "fp8_training", None),
        },
        "trainer_args": dict(recipe.trainer_args),
    }
    try:
        gguf_file = getattr(recipe, "gguf_file", None)
        config = (
            memory.read_config(recipe.model, gguf_file=gguf_file)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False, gguf_file=gguf_file)
        )
        vllm, whose = hardware.colocated_share(colocated_doc, config=config)
        room = int(card * (1 - vllm))
        s = memory.as_loaded(
            config,
            memory.settings_of(recipe)
            if read_hub
            else memory.settings_of(recipe, read_hub=False),
        )
        # The estimate raises Unavailable only from the model's config and its count, which this
        # first call reads; the later calls, on the same config, cannot.
        judged = hardware.judge(config, s, card, room, processes, offload=offload)
    except memory.Unavailable as why:
        if processes == 1:
            print(
                f"No memory check before the download: no memory estimate ({why}); the run "
                f"proceeds as written.",
                flush=True,
            )
        return verdict("not_checked", None, f"there is no memory estimate for it ({why})", card)
    e = memory.estimate(config, s)
    here, low = judged.here, judged.low
    where = "in this Mac's unified memory" if mac else here.where
    # The plan's figure and what it is, in words, for the verdict's reason.
    figure = here.floor if here.need is None else here.need
    takes = (
        "is held "
        if offload
        else f"takes {'at least' if here.need is None else 'about'} {figure / gib:.1f} GiB "
    )
    said = f"By the memory estimate, this plan ({memory.basis(s)}) {takes}{where}" + (
        " before its activations, which the estimate does not count for this model"
        if here.need is None
        else ""
    )
    if mac:
        against = f"the {card / gib:.1f} GiB of memory this Mac lets its graphics use"
    else:
        smallest = "the GPU's" if processes == 1 else "the smallest GPU's"
        against = f"{smallest} {card / gib:.1f} GiB" + (
            f" less the {vllm:g} of it {whose}" if vllm else ""
        )
    if judged.fit == "fits":
        return verdict("fits", here.need, f"{said}, within {against}.", card)
    off = (
        memory.share(e, processes, card, offload=True)
        if processes > 1 and not offload and _offload_problem(recipe, processes) is None
        else None
    )

    # Under a typed --fsdp-offload every share below is the offload figure, which is not printed
    # (the docstring says why): the lines then say whether it fits, not how much.
    def at(share: int, lead: str) -> str:
        return "" if offload else f"{lead}{share / gib:.1f} GiB"

    if here.floor > room:
        from dataclasses import replace as _dc_replace

        from actuator.recipes.schema import offload_layers_active

        named = []
        quantized = recipe.quantization or memory.stored_quantization(config)
        lowered = memory.low_keys(s).get("quantization", quantized)
        if low and low.floor <= room and _admitted(
            recipe, cards, low, offload, lowered, read_hub=read_hub
        ):
            named.append(f"--low-memory{at(low.floor, ' needs at least ')}")
        suggest_offload_layers = False
        if (
            processes == 1
            and not mac
            and not offload_layers_active(settings.offload_layers)
            and settings.engine != "unsloth"
            and recipe.lora is not None
        ):
            try:
                streamed_s = _dc_replace(s, offload_layers="auto", gradient_checkpointing=True)
                streamed_e = memory.estimate(config, streamed_s)
                streamed_share = memory.share(streamed_e, 1, card)
                if streamed_share.floor <= room:
                    suggest_offload_layers = True
                    named.append(
                        f"--offload-layers auto{at(streamed_share.floor, ' streams layers in about ')}"
                    )
            except memory.Unavailable:
                pass
        if off and off.floor <= room and _admitted(
            recipe, cards, off, True, quantized, read_hub=read_hub
        ):
            named.append("--fsdp-offload keeps the parameters in CPU memory")
        # Every GPU this machine lets the run train on (`visible_gpus` reads them once, before
        # the launch narrows them), less the vLLM server's.
        every = [] if mac else visible_gpus()[: -1 if _serves(recipe) else None]
        wide = [size for _, size in every]
        if not offload and len(every) > processes and None not in wide:
            more = memory.share(e, len(every), min(wide))
            if more.floor <= int(min(wide) * (1 - vllm)) and _admitted(
                recipe, every, more, False, quantized, read_hub=read_hub
            ):
                named.append("more GPUs share the model's weights and states (--gpus N, FSDP2)")
        held = (
            "the layers FSDP2 gathers whole and the GPU runtime; --fsdp-offload keeps the rest "
            "in CPU memory"
            if offload
            else "each GPU's shard of the weights, any frozen copy, the optimizer state and the "
            "gradients, the layers FSDP2 gathers whole and the GPU runtime"
            if here.route == "fsdp2"
            else "the weights, any frozen copy, the optimizer state, the gradients and the GPU "
            "runtime"
        )
        remedies = (
            "; ".join([*named, "or train a smaller model"]) if named else "Train a smaller model"
        )
        figures = {"memory_gib": round(card / gib, 1)} if mac else {"gpu_gib": round(card / gib, 1)}
        # On a Mac a step outside training may be what does not fit (`memory.Estimate.after`):
        # the Mac engine's fuse and scoring in 16 bits, the general engine's load.
        step = memory.outside(s) if processes == 1 and e.after > e.floor else None
        said_step = (
            f"training takes{at(here.floor, ' at least ')} {where} before any batch is counted "
            f"({held}), more than {against}, so no per-device batch fits and the run would fail "
            f"after the download"
            if step is None
            else f"{step} takes{at(here.floor, ' at least ')} {where}, more than {against}, so "
            + (
                "the run would stop after training, before its result is saved and judged"
                if s.engine == "mlx"
                else "the run would fail as it loads the model, after the download"
            )
        )
        raise ActuatorRefusal(
            f"By the memory estimate, {said_step}. {remedies}. Nothing was run.",
            code="out_of_memory",
            # The figures the sentence prints (none under --fsdp-offload, `at`).
            facts={"device": "mps" if mac else "cuda"}
            | figures
            | ({} if offload else {"need_gib": round(here.floor / gib, 1)}),
            remedies=(
                [{"recipe": "low-memory"}] if any(n.startswith("--low-memory") for n in named)
                else []
            )
            + (
                [{"set": {"training.offload_layers": "auto"}}]
                if suggest_offload_layers
                else []
            )
            + [{"choose": "model"}],
        )
    if here.need is None:  # no activation term: the floor fits; the batch's fit is found by training
        if not recipe.trainer_args.get("auto_find_batch_size"):  # the recipe's own search
            least = memory.least_batch(s.kind)
            floor = next((b for b in range(least, s.batch + 1) if s.batch % b == 0), s.batch)
            steps = (settings.gradient_accumulation_steps or 1) * (s.batch // floor)
            rung = (
                f"; --per-device-train-batch-size {floor} --gradient-accumulation-steps {steps} "
                f"(training.per_device_train_batch_size: {floor}, "
                f"training.gradient_accumulation_steps: {steps} in a recipe) keeps the "
                f"{floor * steps * processes} rows per optimizer step at the method's least batch"
                if floor < s.batch and memory.refittable(s.kind, recipe.trainer_args)
                else ""
            )
            _warn_fit_once(
                ("no_act", recipe.run.id, recipe.model, s.batch, card, room, processes, offload),
                f"The memory estimate counts no activations for this model's layers, so whether "
                f"{s.batch} {'example at a time fits' if s.batch == 1 else 'examples at a time fit'} "
                f"{where} is found when training starts{rung}. Proceeding as written.",
            )
        return verdict(
            "not_checked",
            here.floor,
            f"{said}, within {against}; whether {s.batch} "
            f"{'example at a time fits' if s.batch == 1 else 'examples at a time fit'} is found "
            f"when training starts.",
            card,
        )
    steps = settings.gradient_accumulation_steps or 1
    rows = s.batch * steps * processes
    found = (
        memory.fit_batch(config, s, processes, card, room, offload=offload)
        if memory.refittable(s.kind, recipe.trainer_args)
        else None
    )
    if not memory.refittable(s.kind, recipe.trainer_args):
        pair = (
            "the per-device batch is not lowered here: trainer_args.steps_per_generation fixes "
            "GRPO's generation batch to it"
        )
    elif found is None:
        pair = (
            f"no per-device batch that divides {s.batch}, down to {memory.least_batch(s.kind)}, "
            f"fits"
        )
    else:
        batch, factor = found[0].batch, s.batch // found[0].batch
        pair = (
            f"--per-device-train-batch-size {batch} --gradient-accumulation-steps "
            f"{steps * factor} (training.per_device_train_batch_size: {batch}, "
            f"training.gradient_accumulation_steps: {steps * factor} in a recipe) keeps the "
            f"{rows} rows per optimizer step{at(found[2].need, ' in about ') or ' and fits'}"
        )
    named = [pair]
    if low:
        named.append(f"--low-memory{at(low.need, ': about ')}")
    from actuator.recipes.schema import offload_layers_active

    if (
        processes == 1
        and not mac
        and not offload_layers_active(settings.offload_layers)
        and settings.engine != "unsloth"
        and recipe.lora is not None
    ):
        named.append("--offload-layers auto streams decoder layers from RAM/SSD to fit in VRAM")
    if off:
        named.append("--fsdp-offload keeps the parameters in CPU memory")
    _warn_fit_once(
        ("over", recipe.run.id, recipe.model, s.batch, card, room, processes, offload),
        f"By the memory estimate, training needs{at(here.need, ' about ')} {where} "
        f"({memory.basis(s)}), more than {against}, so it may run out of "
        f"{'memory' if mac else 'GPU memory'} once training starts, after the download and the "
        f"original model's measurement. {'; '.join(named)}. Proceeding as written.",
    )
    ways = []
    if found is not None:
        batch, factor = found[0].batch, s.batch // found[0].batch
        ways.append(
            f"{batch} {'example' if batch == 1 else 'examples'} at a time with "
            f"{steps * factor} steps of accumulation{at(found[2].need, ' take about ')}"
            + (", which fits" if not offload else " fits")
        )
    if judged.fit == "fits_low_memory" and low is not None and low.need is not None:
        ways.append(f"with Low Memory it takes{at(low.need, ' about ')}, which fits")
    return verdict(
        judged.fit,
        here.need,
        f"{said}, more than {against}, so it may run out of memory once training starts"
        + (f"; {'; '.join(ways)}" if ways else "")
        + ".",
        card,
    )


def _admitted(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    run: Any,
    offload: bool,
    quantization: str | None,
    *,
    read_hub: bool = True,
) -> bool:
    """Whether :func:`_refuse_whole_loads` admits the run a remedy in :func:`_check_fit`'s refusal
    leads to: on ``cards``, on ``run``'s route (a ``memory.Share``; FSDP2 under ``offload``), with
    the base in ``quantization``. The check itself is asked, so a refusal never names a remedy
    whose run the next check refuses."""
    try:
        _refuse_whole_loads(
            recipe,
            cards,
            sharded=offload or run.route == "fsdp2",
            offload=offload,
            quantization=quantization,
            quiet=True,
            read_hub=read_hub,
        )
    except ActuatorRefusal:
        return False
    return True


def _refuse_whole_loads(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    *,
    sharded: bool,
    offload: bool,
    quantization: str | None,
    quiet: bool = False,
    eval_mode: str = "fast",
    read_hub: bool = True,
) -> None:
    """Refuse, before the download, a run whose model this machine cannot hold whole where the
    run holds it whole: the measurements before and after training load it in their precision
    (``flows._scoring_numerics``) on the GPUs the run uses first and the remainder in this
    computer's memory, never on disk (``adapters/trl/measure._spread``), so they are
    refused only where that placement cannot hold it by its own reading
    (``hardware.placement_memory``: transformers' ``get_max_memory``, 90% of each GPU's free
    memory, the working room ``_spread`` keeps, and 90% of this computer's available memory), and
    past ``hardware.spill_bound`` (the first GPU whole, where ``measure._load`` first puts it, or 90%
    of all of them, ``_spread``'s room), where the placement starts spilling, one line says part of
    the model sits in this computer's memory and the measurements run slower. An actual
    ``evaluation.vllm`` lm-eval measurement instead reloads on the first selected GPU through
    lm-eval's single-GPU default, refused past that GPU.

    Four things hold the model whole in this computer's memory, and each is checked against
    the computer's whole memory (``hardware.host_memory``), since each asks
    whether the computer can hold the model at all, which no placement rule apportions; the
    refusal names which:

    - a launch under FSDP2 on an unquantized base: every process but the first fills a copy of
      the whole model here with zeros until the first one's weights reach the GPUs (TRL's
      ``fsdp2.yaml``, ``fsdp_cpu_ram_efficient_loading: true``; transformers 5.15.1
      ``modeling_utils.py:4744-4751``; accelerate 1.14.0 ``utils/fsdp_utils.py:776-782``), and the
      first, which reads its weights from the mapped files, holds its own copy too where its load
      converts them (``base`` other than the checkpoint's precision: a full fine-tuning's float32).
      Measured on one run, a 10-step LoRA (r 32) DPO of ``Qwen/Qwen2.5-14B-Instruct`` under FSDP2
      on two RTX 3090s: the second process held 28.9 GiB of anonymous memory. The count is a
      floor, the copies the load certainly holds, not every hold summed: ``--fsdp-offload``'s
      shards, one more whole copy across the processes (torch 2.13
      ``fsdp/_fully_shard/_fsdp_api.py:183-189``), arrive while the zeroed copies are still
      referenced (accelerate ``fsdp_utils.py:722``, ``:554-555``), a checkpoint's gather
      (``training.select_best``, ``training.save_steps``: the trainer's FSDP full state dict,
      transformers ``trainer.py:3093``, ``:3815-3818``) or a full fine-tuning's gather for its
      export (``appliance.gather_sharded``) comes on top of those shards, and a full fine-tuning's
      ``--fsdp-offload`` keeps its gradients and optimizer state there too; none of these is
      counted (derived from the libraries' code, not run).
    - a launch under FSDP2 on a ``quantization: nf4`` base: its load stays on the GPUs
      (transformers skips the zeros for a quantized model, ``:4744``; accelerate skips the
      broadcast for ``Params4bit``, ``fsdp_utils.py:683-690``, ``:776``), so only the 4-bit model
      a checkpoint gathers or ``--fsdp-offload`` pins is held here, a mixture's experts in the
      load dtype, since FSDP2 holds none of them in 4 bits (``memory.weights``' ``sharded``).
    - a run with ``training.chat_template`` whose measurements spill past the GPUs: the
      placement then loads the whole model here to resize its embeddings before placing it
      (``adapters/trl/measure._spread``), in the measurements' precision, and the merge of a
      LoRA run under FSDP2 or of a ``quantization: nf4`` run places its base by the same rule.
    - a checkpoint stored in bitsandbytes 4-bit (``memory.stored_quantization``): the
      measurements load it whole here and dequantize it to full precision before placing it
      (``adapters/trl/measure._spread``), and the merge places its base by the same rule, so
      the full-precision model is counted, whatever the GPUs hold.

    The weights alone, by the memory estimate's count (``memory.weights``): a whole load holds at
    least that much. Where a number is unavailable the run proceeds as written, the estimate's
    own rule. ``quantization`` is the base's (the recipe's, or ``--low-memory``'s for the run it
    leads to); ``quiet`` leaves out the spill line, for :func:`_admitted`."""
    if recipe.transform.backend != "trl" or importlib.util.find_spec("torch") is None:
        return  # nothing here measures it; the run says what to install
    from actuator.eval.spec import lm_eval_task
    from actuator.recipes import hardware, memory
    from actuator.recipes.pipeline import _scoring_numerics
    from actuator.recipes.schema import is_gguf_source, offload_layers_active

    settings = recipe.trainer_settings
    gguf_file = getattr(recipe, "gguf_file", None)
    packed_gguf = is_gguf_source(recipe.model, gguf_file) and settings.gguf_packed is not False
    streamed = offload_layers_active(settings.offload_layers)
    engram_offloaded = settings.engram_offload in ("auto", "ram", "ssd")
    if packed_gguf or streamed:
        # Packed GGUF and 3-tier layer streaming never materialize a full 16-bit copy of the model
        # in host RAM or VRAM (eval runs in-process on the packed/streamed model or via
        # llama-server --lora under --eval strict; overflow layers stream directly from SSD).
        return
    try:
        config = (
            memory.read_config(recipe.model, gguf_file=gguf_file)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False, gguf_file=gguf_file)
        )
        quantization = quantization or memory.stored_quantization(config)
        device, dtype = _scoring_numerics(recipe)
        loaded = memory.weights(config, dtype=dtype)
        base = settings.dtype or (None if recipe.lora is not None else "float32")
        built = memory.weights(config, dtype=base, quantization=quantization, sharded=sharded)
        if engram_offloaded and isinstance(config.get(memory._GGUF_META), dict):
            frozen_bytes = int(config[memory._GGUF_META].get("frozen_table_bytes", 0))
            loaded = max(0, loaded - frozen_bytes)
            built = max(0, built - frozen_bytes)
    except memory.Unavailable:
        return
    measured = loaded + memory.OVERHEAD
    sizes = [size for _, size in cards]
    strict_reload = eval_mode == "strict"
    vllm_lm_eval = (
        strict_reload
        and getattr(recipe, "evaluation", None) is not None
        and recipe.evaluation.vllm
        and any(lm_eval_task(entry.probe) is not None for entry in getattr(recipe, "preserve", ()))
    )
    first = sizes[0] if sizes else None  # lm-eval's vLLM backend: the first GPU, whole
    if vllm_lm_eval and first is not None and measured > first:
        raise ActuatorRefusal(
            "evaluation.vllm runs the lm-eval checks on the first selected GPU alone "
            "(lm-eval's vLLM backend defaults to tensor parallelism 1), but measuring this "
            f"model takes about {measured / memory.GIB:.1f} GiB and that GPU has "
            f"{first / memory.GIB:.1f} GiB. Use a smaller model or a larger first GPU, or "
            "switch evaluation.vllm off so the Transformers measurement can spread across "
            "the selected GPUs. Adding GPUs alone does not change this vLLM limit. Nothing "
            "was run.",
            code="out_of_memory",
            facts={
                "device": "cuda",
                "need_gib": round(measured / memory.GIB, 1),
                "gpu_gib": round(first / memory.GIB, 1),
            },
            remedies=({"choose": "model"}, {"set": {"evaluation.vllm": False}}),
        )
    bound = hardware.spill_bound(sizes) if sizes and None not in sizes else None
    spills = strict_reload and device == "cuda" and bound is not None and measured > bound
    if spills:
        held = "the GPU" if len(sizes) == 1 else f"the {len(sizes)} GPUs"
        hold = "holds" if len(sizes) == 1 else "hold"
        room = hardware.placement_memory([card for card, _ in cards])
        precision = dtype or "its checkpoint precision"
        if room is not None and measured > sum(room):
            free, host = room
            raise ActuatorRefusal(
                f"Measuring the model before and after training loads it whole in {precision}, "
                f"about {measured / memory.GIB:.1f} GiB, more than the {free / memory.GIB:.1f} "
                f"GiB free on {held} this run uses and the {host / memory.GIB:.1f} GiB of this "
                f"computer's memory the measurements may fill (90% of what is free) together, so "
                f"the run could not be judged. Train a smaller model, or run on more GPUs or "
                f"larger ones (--gpus N measures the model across them), or free some of this "
                f"computer's memory, or run on one with more. Nothing was run.",
                code="out_of_memory",
                facts={
                    "need_gib": round(measured / memory.GIB, 1),
                    "gpu_free_gib": round(free / memory.GIB, 1),
                    "host_gib": round(host / memory.GIB, 1),
                },
                remedies=({"choose": "model"},),
            )
        if not quiet:
            print(
                f"Measuring the model before and after training loads it whole in {precision}, "
                f"about {measured / memory.GIB:.1f} GiB, more than the {bound / memory.GIB:.1f} "
                f"GiB {held} this run uses {hold} for it, so the rest sits in this computer's "
                f"memory and the measurements run slower.",
                flush=True,
            )
    whole: list[tuple[int, str, str]] = []  # (bytes, what holds it whole here, the remedy)
    if sharded and quantization is None:
        casts = base is not None and base != memory.checkpoint_dtype(config)
        copies = max(1, len(cards) - 1 + casts)
        what = (
            "under FSDP2 every process but the first fills a copy of the whole model here with "
            "zeros until the first one's weights reach the GPUs"
            + (f", and the first converts its own to {base}" if casts else "")
            + f" ({copies} whole {'copy' if copies == 1 else 'copies'})"
        )
        remedy = (
            "train a LoRA adapter on a 4-bit base (lora: {} with quantization: nf4), whose FSDP2 "
            "load stays on the GPUs"
        )
        whole.append((built * copies, what, remedy))
    elif sharded:
        held = [
            key
            for key, on in (
                ("training.select_best", settings.select_best),
                ("training.save_steps", settings.save_steps),
                ("--fsdp-offload", offload),
            )
            if on
        ]
        if held:
            what = f"under quantization: nf4, {' and '.join(held)} hold the 4-bit model here"
            whole.append((built, what, f"leave out {' and '.join(held)}"))
    if settings.chat_template is not None and spills:
        what = (
            "training.chat_template has the measurements, and a merge where one runs, load the "
            "whole model here to resize its embeddings before placing it, since the GPUs cannot "
            "hold it"
        )
        remedy = (
            "leave out training.chat_template, run on more GPUs or larger ones that hold the "
            "model (--gpus N)"
        )
        whole.append((loaded, what, remedy))
    if memory.stored_quantization(config) is not None:
        what = (
            "the checkpoint is stored in 4 bits, so the measurements, and the merge after "
            "training, load it whole here and dequantize it to full precision before placing it"
        )
        remedy = "train from the model's 16-bit checkpoint (--low-memory holds it in 4 bits)"
        whole.append((loaded, what, remedy))
    host = hardware.host_memory()
    over = [load for load in whole if host is not None and load[0] > host]
    if over:
        loads = "; ".join(f"{what}, about {size / memory.GIB:.1f} GiB" for size, what, _ in over)
        remedies = ", ".join(remedy for _, _, remedy in over)
        raise ActuatorRefusal(
            f"This run would hold the whole model in this computer's memory, more than its "
            f"{host / memory.GIB:.1f} GiB: {loads}. Train a smaller model, {remedies}, or run on "
            f"a computer with more memory. Nothing was run.",
            code="out_of_memory",
            facts={
                "need_gib": round(max(size for size, _, _ in over) / memory.GIB, 1),
                "host_gib": round(host / memory.GIB, 1),
            },
            remedies=({"choose": "model"},),
        )


def _exit_code(
    code: int,
    run_dir: Path,
    gpus: int,
    log: Path | None = None,
    *,
    tail: str | None = None,
    since: int = 0,
    said: bytes | bytearray | None = None,
) -> int:
    """The training stage's exit, under the CLI's contract (``_main.main``): 0, it trained, and
    the parent goes on to ``pipeline.after_training``. One process returns its own refusal (2, which
    it printed) or crash (3). ``accelerate launch`` exits 1 whenever any process exits otherwise
    than 0 (torch elastic's ``ChildFailedError``) and does not say which process or how; the
    refusal the writer recorded (``pipeline.REFUSED_FILE``) decides, and without one the verdict
    is unknown. A stage ended by a signal has no verdict (exit 3); the training stage writes no
    receipt, so no blocked gate can be read here.

    On several GPUs, a process the NCCL watchdog ended after waiting for the others past the
    timeout, which no process can record (``errors.stalled_collective``), is a refusal too,
    recorded here (``errors.write_refusal``), read from what the stage wrote: with ``log`` (no
    ``-v``), to the log from byte ``since`` on; with ``-v``, to its stderr, which reached the
    terminal through this process (``said``, its last 4 MiB, :func:`_passed_through`).

    With ``log``, what the stage printed is in that file, not on the terminal: a refusal, one
    process or many, is the sentence the stage recorded, rendered as the stage renders one
    (``_render.render_refusal``); any other end is :func:`_crashed`'s, with the log's last lines
    as ``tail`` read them, when given."""
    from actuator.cli._main import EXIT_CRASH, EXIT_REFUSED
    from actuator.recipes.pipeline import REFUSED_FILE, write_run_refused

    if log is not None and code != 0:
        try:
            refused = (run_dir / REFUSED_FILE).read_text(encoding="utf-8").strip()
        except OSError:  # none written: not a refusal
            refused = ""
        if refused:
            for line in render_refusal(ActuatorRefusal(refused)):
                print(line, file=sys.stderr)
            return EXIT_REFUSED
        stalled = _stalled(log, since) if gpus > 1 else None
        if stalled is not None:
            refusal = ActuatorRefusal(stalled)
            for line in render_refusal(refusal):
                print(line, file=sys.stderr)
            write_refusal(refusal)
            write_run_refused(run_dir, str(refusal))
            return EXIT_REFUSED
        if code < 0:
            what = f"the training process was stopped from outside it (signal {-code})"
        elif gpus == 1:
            what = "training ended with an error"
        else:
            what = f"the run on {gpus} GPUs ended with an error in one of its processes"
        return _crashed(log, what, tail)
    if code < 0:
        print(
            f"actuator: the training process was stopped by signal {-code}, so this run's "
            f"verdict is unknown.",
            file=sys.stderr,
        )
        return EXIT_CRASH
    if gpus == 1 or code == 0:
        return code
    try:
        refused = (run_dir / REFUSED_FILE).read_text(encoding="utf-8").strip()
    except OSError:  # none written: not a refusal
        refused = ""
    if refused:
        print(f"error: {refused}", file=sys.stderr)
        return EXIT_REFUSED
    stalled = None if said is None else stalled_collective(bytes(said).decode("utf-8", "replace"))
    if stalled is not None:
        refusal = ActuatorRefusal(stalled)
        for line in render_refusal(refusal):
            print(line, file=sys.stderr)
        write_refusal(refusal)
        write_run_refused(run_dir, str(refusal))
        return EXIT_REFUSED
    print(
        f"actuator: the run on {gpus} GPUs ended with an error in one of its processes, so its "
        f"verdict is unknown; what they printed above says what happened.",
        file=sys.stderr,
    )
    return EXIT_CRASH


def _extract_chat_template_text(raw: Any) -> str:
    """Extract concatenated chat template text from a tokenizer config value."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, Mapping) and isinstance(item.get("template"), str):
                parts.append(item["template"])
        return "\n".join(parts)
    return ""


def _read_cached_chat_template(repo: str, revision: str | None) -> str:
    """Read a model's locally cached chat template with zero network I/O."""
    local_dir = Path(repo).expanduser()
    if local_dir.is_dir():
        jinja_path = local_dir / "chat_template.jinja"
        if jinja_path.is_file():
            with contextlib.suppress(OSError, UnicodeDecodeError):
                text = jinja_path.read_text(encoding="utf-8")
                if text.strip():
                    return text
        tok_cfg = local_dir / "tokenizer_config.json"
        if tok_cfg.is_file():
            with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
                loaded = json.loads(tok_cfg.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    extracted = _extract_chat_template_text(loaded.get("chat_template"))
                    if extracted.strip():
                        return extracted
        return ""

    with contextlib.suppress(Exception):
        from huggingface_hub import try_to_load_from_cache

        cached_jinja = try_to_load_from_cache(repo, "chat_template.jinja", revision=revision)
        if isinstance(cached_jinja, (str, Path)):
            jinja_file = Path(cached_jinja)
            if jinja_file.is_file():
                text = jinja_file.read_text(encoding="utf-8")
                if text.strip():
                    return text

        cached_tok = try_to_load_from_cache(repo, "tokenizer_config.json", revision=revision)
        if isinstance(cached_tok, (str, Path)):
            tok_file = Path(cached_tok)
            if tok_file.is_file():
                loaded = json.loads(tok_file.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    extracted = _extract_chat_template_text(loaded.get("chat_template"))
                    if extracted.strip():
                        return extracted
    return ""


def _resolve_vllm_tool_call_parser(
    repo: str,
    revision: str | None,
    trainer_args: Mapping[str, Any],
    *,
    enable_auto_tool_choice: bool,
) -> str | None:
    """Resolve the vLLM ``--tool-call-parser`` name from explicit overrides or local chat template.

    Returns ``None`` when tool calling is not enabled or explicitly opted out via
    ``trainer_args["vllm_tool_call_parser"]`` set to ``False``, ``""``, ``"none"``, or ``"off"``.
    Performs zero network I/O, inspecting only local files or the local Hugging Face cache.
    """
    explicit = trainer_args.get("vllm_tool_call_parser")
    if explicit is not None:
        if explicit is False:
            return None
        if not isinstance(explicit, bool):
            cleaned = str(explicit).strip()
            if cleaned.lower() in ("", "none", "off", "false"):
                return None
            return cleaned
    elif not enable_auto_tool_choice:
        return None

    template = _read_cached_chat_template(repo, revision)
    if "<function=" in template and "<parameter=" in template:
        return "qwen3_xml" if "<tool_call>" in template else "qwen3_coder"
    if "<tool_call>" in template and "</tool_call>" in template:
        return "hermes"
    if "<|python_tag|>" in template:
        return "llama3_json"
    if "[TOOL_CALLS]" in template:
        return "mistral"
    if "<\uff5ctool\u2581calls\u2581begin\uff5c>" in template:
        return "deepseek_v3"
    return "hermes"


def build_vllm_server_command(
    recipe: Any,
    *,
    vllm_port: int | str | None = None,
    enable_lora: bool | None = None,
    max_loras: int | None = None,
    max_lora_rank: int | None = None,
    enable_sleep_mode: bool = False,
    enable_auto_tool_choice: bool | None = None,
    host: str = VLLM_HOST,
) -> tuple[list[str], dict[str, str], str]:
    """Build the loopback-only ``vllm serve`` command, env overrides, and base URL.

    Never binds ``0.0.0.0``: refuses any non-loopback ``host``. When ``enable_lora`` is active
    (or ``recipe.transform.harness`` is set), passes ``--enable-lora --max-loras <N>
    --max-lora-rank <R>``, sets ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=1``, and omits
    ``--weight-transfer-config {"backend": "nccl"}`` because versioned LoRA hot-reload uses
    ``/v1/load_lora_adapter`` from disk rather than NCCL full-weight sync. When
    ``enable_sleep_mode`` is true (1-GPU sleep/wake harness mode), passes ``--enable-sleep-mode``.
    """
    from actuator.recipes.hardware import SERVER_VLLM_SHARE
    from actuator.recipes.schema import hub_source

    bind_host = str(host).strip()
    if bind_host.lower() not in _LOOPBACK_HOSTS:
        raise ActuatorRefusal(
            f"vLLM server must bind strictly to loopback ({VLLM_HOST}), refused host "
            f"{host!r}. Nothing was run."
        )
    if bind_host.lower() == "localhost":
        bind_host = VLLM_HOST

    gpu_util = _validate_vllm_gpu_memory_utilization(recipe)
    use_lora = bool(enable_lora) if enable_lora is not None else _has_harness(recipe)
    resolved_port = _resolve_vllm_port(
        recipe,
        vllm_port,
        enable_lora=use_lora,
        enable_sleep_mode=enable_sleep_mode,
    )
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    repo, revision = hub_source(recipe.model)
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", repo]
    command += ["--host", bind_host, "--port", str(resolved_port)]
    if revision is not None:
        command += ["--revision", revision]

    env_overrides: dict[str, str] = {"VLLM_SERVER_DEV_MODE": "1"}
    if use_lora:
        # Disk-based versioned LoRA hot-reload uses /v1/load_lora_adapter instead of NCCL sync.
        raw_rank = max_lora_rank if max_lora_rank is not None else trainer_args.get("max_lora_rank")
        if raw_rank is None:
            lora_cfg = getattr(recipe, "lora", None)
            lora_args = getattr(recipe, "lora_args", None) or {}
            rank_pattern = lora_args.get("rank_pattern") if isinstance(lora_args, dict) else None
            pattern_ranks = (
                [int(v) for v in rank_pattern.values()]
                if isinstance(rank_pattern, dict) and rank_pattern
                else []
            )
            adapter_rank = max(
                [int(getattr(lora_cfg, "r", 16) or 16), *pattern_ranks]
                if lora_cfg is not None
                else [32]
            )
            resolved_rank = _round_vllm_lora_rank(max(32, adapter_rank))
        else:
            resolved_rank = _round_vllm_lora_rank(int(raw_rank))

        raw_max_loras = max_loras if max_loras is not None else trainer_args.get("max_loras")
        if raw_max_loras is None:
            max_staleness = int(trainer_args.get("max_staleness", 4) or 4)
            n_harnesses = max(1, len(_harness_list(recipe)))
            resolved_max_loras = max(6, (max_staleness + 2) * n_harnesses)
        else:
            resolved_max_loras = max(1, int(raw_max_loras))

        command += [
            "--enable-lora",
            "--max-loras",
            str(resolved_max_loras),
            "--max-lora-rank",
            str(resolved_rank),
        ]
        env_overrides["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    else:
        command += ["--weight-transfer-config", json.dumps({"backend": "nccl"})]

    if enable_sleep_mode:
        command += ["--enable-sleep-mode"]

    command += ["--logprobs-mode", "processed_logprobs", "--max-logprobs", "-1"]
    if getattr(recipe.trainer_settings, "vllm_sync", None) == "adapter":
        # training.vllm_sync: adapter: each update loads the LoRA as a runtime adapter
        # (async_grpo.AsyncAgenticGRPOTrainer._sync_adapter), as TRL 1.19 asks its server to start.
        from actuator.recipes.schema import VLLM_ADAPTER_SLOTS, vllm_lora_rank

        if "--enable-lora" not in command:
            command += ["--enable-lora", "--max-lora-rank", str(vllm_lora_rank(recipe.lora.r))]
            command += ["--max-loras", str(VLLM_ADAPTER_SLOTS)]
        env_overrides["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    # The context the server holds a KV cache for: TRL's own key when the recipe sets it
    # (`trainer_args.vllm_max_model_length`, grpo_config.py:659-664), else vLLM's auto-fit, -1,
    # the longest context the card's memory holds (vLLM 0.30.0 utils/argparse_utils.py:75-91,
    # config/model.py:2497-2512, v1/core/kv_cache_utils.py:2730-2731), so a long-context model
    # starts within its card rather than refusing at its config's full length.
    length = trainer_args.get("vllm_max_model_length")
    command += ["--max-model-len", "-1" if length is None else str(length)]
    # Cap vLLM concurrency to a multiple of the trainer's rollout batch instead of vLLM's
    # default 256: hybrid linear-attention/Mamba architectures (e.g. Qwen3.5, Nemotron-H)
    # allocate one recurrent state block per sequence and crash on 24 GB GPUs at 256.
    num_gens = max(1, int(trainer_args.get("num_generations") or 8))
    settings = getattr(recipe, "trainer_settings", None)
    raw_bs = getattr(settings, "per_device_train_batch_size", None)
    if raw_bs is None:
        raw_bs = getattr(getattr(recipe, "training", None), "per_device_train_batch_size", None)
    per_dev_bs = max(1, int(raw_bs or 1))
    max_num_seqs = min(128, max(32, per_dev_bs * num_gens * 4))
    command += ["--max-num-seqs", str(max_num_seqs)]
    # Leave headroom below vLLM's 0.90 default so weight updates can materialize large-vocab
    # embedding/lm_head tensors (~1.2 GiB on 248K-vocab models) without OOMing on 24 GB GPUs.
    command += [
        "--gpu-memory-utilization",
        str(SERVER_VLLM_SHARE if gpu_util is None else gpu_util),
    ]
    use_auto_tool_choice = (
        bool(enable_auto_tool_choice)
        if enable_auto_tool_choice is not None
        else bool(_harness_list(recipe))
    )
    tool_call_parser = _resolve_vllm_tool_call_parser(
        repo,
        revision,
        trainer_args,
        enable_auto_tool_choice=use_auto_tool_choice,
    )
    if tool_call_parser is not None:
        command += ["--enable-auto-tool-choice", "--tool-call-parser", tool_call_parser]
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return command, env_overrides, f"http://{url_host}:{resolved_port}"


def _replace_cli_flag(command: list[str], flag: str, value: str) -> list[str]:
    """Return a copy of ``command`` with ``flag`` replaced or appended cleanly."""
    out = list(command)
    try:
        idx = out.index(flag)
    except ValueError:
        out.extend([flag, value])
        return out
    if idx + 1 < len(out):
        out[idx + 1] = value
    else:
        out.append(value)
    return out


def _mopd_student_max_model_len(recipe: Any) -> int:
    """Effective student context length for MOPD student/teacher server alignment.

    When ``trainer_args.vllm_max_model_length`` is explicitly declared, honors it.
    Otherwise reserves prompt headroom above ``max_completion_length``
    (``max(4096, completion_len * 2)``) so ``POST /v1/completions`` requests with
    ``prompt_len + max_completion_length`` never fail with HTTP 400.
    """
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    explicit = trainer_args.get("vllm_max_model_length")
    if explicit is not None:
        try:
            return max(64, int(explicit))
        except (TypeError, ValueError):
            pass
    settings = getattr(recipe, "trainer_settings", None)
    raw = getattr(settings, "max_length", None)
    try:
        completion_len = int(raw) if raw is not None else 1024
    except (TypeError, ValueError):
        completion_len = 1024
    return max(4096, max(64, completion_len) * 2)


def _mopd_managed_teachers(recipe: Any) -> dict[str, str]:
    """Return managed ``{teacher_id: model_spec}`` when ``teacher_server_urls`` is unset."""
    transform = getattr(recipe, "transform", None)
    if getattr(transform, "teacher_server_urls", None):
        return {}
    t_models = getattr(transform, "teacher_models", None)
    if t_models:
        return {str(k): str(v) for k, v in dict(t_models).items()}
    t_single = getattr(transform, "teacher_model", None)
    if t_single:
        return {"default": str(t_single)}
    return {}


_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {"metadata.google.internal", "metadata.goog", "instance-data"}
)
_BLOCKED_METADATA_IPS: frozenset[str] = frozenset(
    {"169.254.169.254", "fd00:ec2::254", "100.100.100.200"}
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise ActuatorRefusal(
            f"External MOPD teacher server {req.full_url!r} attempted an HTTP {code} redirect to "
            f"{newurl!r}; redirects are refused for teacher server probes. Nothing was trained."
        )


def _validate_teacher_probe_url(root: str) -> None:
    """Enforce http/https scheme and refuse link-local / cloud metadata addresses before connecting."""
    parsed = urllib.parse.urlparse(root)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ActuatorRefusal(
            f"External MOPD teacher server URL {root!r} must use http:// or https:// scheme "
            f"(got {parsed.scheme!r}). Nothing was trained."
        )
    hostname = (parsed.hostname or "").strip()
    if not hostname:
        raise ActuatorRefusal(
            f"External MOPD teacher server URL {root!r} is missing a host. Nothing was trained."
        )
    if hostname.lower().rstrip(".") in _BLOCKED_METADATA_HOSTS:
        raise ActuatorRefusal(
            f"External MOPD teacher server URL {root!r} targets a blocked metadata host "
            f"({hostname!r}). Nothing was trained."
        )

    def _check_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [addr]
        mapped = getattr(addr, "ipv4_mapped", None)
        if mapped is not None:
            candidates.append(mapped)
        for cand in candidates:
            if cand.is_link_local or cand.is_multicast or str(cand) in _BLOCKED_METADATA_IPS:
                raise ActuatorRefusal(
                    f"External MOPD teacher server URL {root!r} resolves to blocked "
                    f"link-local/metadata address {cand}. Nothing was trained."
                )

    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        _check_ip(literal_ip)
        return

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ActuatorRefusal(
            f"External MOPD teacher server {root!r} host {hostname!r} could not be resolved "
            f"({exc}). Start the teacher vLLM server or omit transform.teacher_server_urls. "
            "Nothing was trained."
        ) from None
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            _check_ip(ipaddress.ip_address(raw_ip))
        except ValueError:
            continue


def probe_teacher_server_url(
    url: str,
    *,
    student_max_model_len: int,
    timeout: float = 5.0,
) -> int:
    """Verify an external MOPD teacher vLLM server is reachable and has ``max_model_len > student``.

    Raises :class:`~actuator.errors.ActuatorRefusal` before training starts when the URL scheme
    or target address is disallowed, when unreachable, when ``/v1/models`` returns no model with
    a positive integer ``max_model_len``, or when ``max_model_len <= student_max_model_len``.
    """
    root = str(url).strip().rstrip("/")
    _validate_teacher_probe_url(root)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(f"{root}/health", timeout=timeout) as resp:
            if resp.status != 200:
                raise ActuatorRefusal(
                    f"External MOPD teacher server {root!r} returned HTTP {resp.status} on /health. "
                    "Start the teacher vLLM server before running MOPD. Nothing was trained."
                )
    except ActuatorRefusal:
        raise
    except OSError as exc:
        raise ActuatorRefusal(
            f"External MOPD teacher server {root!r} is unreachable ({exc}). "
            "Start the teacher vLLM server or omit transform.teacher_server_urls so Actuator "
            "launches managed teacher server(s). Nothing was trained."
        ) from None

    try:
        with opener.open(f"{root}/v1/models", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except ActuatorRefusal:
        raise
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"External MOPD teacher server {root!r} failed on GET /v1/models ({exc}). "
            "Nothing was trained."
        ) from None

    models_data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models_data, list) or not models_data:
        raise ActuatorRefusal(
            f"External MOPD teacher server {root!r} returned an empty or invalid 'data' list "
            "on GET /v1/models. Start the teacher vLLM server with a served model before running "
            "MOPD. Nothing was trained."
        )
    found_max: int | None = None
    for entry in models_data:
        if not isinstance(entry, dict):
            continue
        raw_len = entry.get("max_model_len")
        if isinstance(raw_len, int) and not isinstance(raw_len, bool) and raw_len > 0:
            found_max = raw_len if found_max is None else min(found_max, raw_len)
            if raw_len <= student_max_model_len:
                raise ActuatorRefusal(
                    f"External MOPD teacher server {root!r} reports max_model_len={raw_len}, "
                    f"which must be strictly greater than the student's context length "
                    f"({student_max_model_len}). Restart the teacher server with "
                    f"--max-model-len {student_max_model_len + 16} (or higher). Nothing was trained."
                )
    if found_max is None:
        raise ActuatorRefusal(
            f"External MOPD teacher server {root!r} did not report a positive integer "
            f"max_model_len in GET /v1/models; cannot verify teacher context exceeds student "
            f"({student_max_model_len}). Nothing was trained."
        )
    return found_max


def build_mopd_teacher_server_command(
    model_spec: str,
    *,
    port: int,
    student_max_model_len: int,
    gpu_memory_utilization: float,
    host: str = VLLM_HOST,
    max_model_len: int | None = None,
) -> tuple[list[str], dict[str, str], str]:
    """Build a loopback-only ``vllm serve`` command for a managed MOPD teacher server."""
    from actuator.recipes.schema import hub_source

    bind_host = str(host).strip()
    if bind_host.lower() not in _LOOPBACK_HOSTS:
        raise ActuatorRefusal(
            f"MOPD teacher vLLM server must bind strictly to loopback ({VLLM_HOST}), refused host "
            f"{host!r}. Nothing was run."
        )
    if bind_host.lower() == "localhost":
        bind_host = VLLM_HOST

    teacher_max_len = (
        int(max_model_len)
        if (max_model_len is not None and int(max_model_len) > student_max_model_len)
        else (int(student_max_model_len) + 16)
    )
    repo, revision = hub_source(model_spec)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        repo,
        "--host",
        bind_host,
        "--port",
        str(int(port)),
    ]
    if revision is not None:
        command += ["--revision", revision]
    command += [
        "--logprobs-mode",
        "processed_logprobs",
        "--max-logprobs",
        "-1",
        "--max-model-len",
        str(teacher_max_len),
        "--gpu-memory-utilization",
        str(round(float(gpu_memory_utilization), 3)),
    ]
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return command, {}, f"http://{url_host}:{int(port)}"


def build_mopd_student_server_command(
    recipe: Any,
    *,
    port: int,
    gpu_memory_utilization: float,
    max_model_len: int | None = None,
    host: str = VLLM_HOST,
) -> tuple[list[str], dict[str, str], str]:
    """Build the managed MOPD student ``vllm serve`` command reusing :func:`build_vllm_server_command`.

    Uses runtime LoRA updating (``--enable-lora``, ``--max-lora-rank``, ``--max-loras >= 6``,
    ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=1``) for LoRA recipes (unless ``vllm_sync == "merged"``),
    and ``VLLM_SERVER_DEV_MODE=1`` + ``--weight-transfer-config '{"backend": "nccl"}'`` for
    full-weight sync.
    """
    trainer_args = getattr(recipe, "trainer_args", None) or {}
    lora_cfg = getattr(recipe, "lora", None)
    vllm_sync = getattr(getattr(recipe, "trainer_settings", None), "vllm_sync", None)
    is_lora_sync = lora_cfg is not None and vllm_sync != "merged"
    max_staleness = int(trainer_args.get("max_staleness", 4) or 4)
    student_max_loras = max(6, max_staleness + 2) if is_lora_sync else None
    student_lora_rank: int | None = None
    if is_lora_sync:
        candidate_ranks: list[int] = [int(getattr(lora_cfg, "r", 16) or 16)]
        lora_args = getattr(recipe, "lora_args", None) or {}
        if isinstance(lora_args, Mapping):
            rank_pattern = lora_args.get("rank_pattern")
            if isinstance(rank_pattern, Mapping):
                for raw_val in rank_pattern.values():
                    try:
                        candidate_ranks.append(int(raw_val))
                    except (TypeError, ValueError):
                        pass
        transform = getattr(recipe, "transform", None)
        uni_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
        if uni_adapters:
            uni_method = str(
                getattr(transform, "uni_mopd_merge_method", "svd") or "svd"
            ).strip().lower()
            if uni_method == "svd":
                uni_rank = getattr(transform, "uni_mopd_target_rank", None)
                if uni_rank is not None:
                    candidate_ranks.append(int(uni_rank))
            elif uni_method == "cat":
                from actuator.doors.adapters import AdapterCompositionError, inspect_adapter

                cat_rank = 0
                for raw_path in uni_adapters:
                    adapter_dir = Path(str(raw_path)).expanduser()
                    if adapter_dir.exists():
                        try:
                            cat_rank += int(inspect_adapter(adapter_dir).r)
                        except AdapterCompositionError:
                            pass
                if cat_rank > 0:
                    candidate_ranks.append(cat_rank)
        effective_rank = max(candidate_ranks)
        if effective_rank > _VLLM_LORA_RANKS[-1]:
            raise ActuatorRefusal(
                f"Effective MOPD LoRA rank ({effective_rank}) exceeds vLLM's maximum "
                f"--max-lora-rank ({_VLLM_LORA_RANKS[-1]}). Lower lora.r / rank_pattern / "
                "uni_mopd_target_rank, or set training.vllm_sync: merged. Nothing was run."
            )
        student_lora_rank = _round_vllm_lora_rank(effective_rank)
    command, env_overrides, url = build_vllm_server_command(
        recipe,
        vllm_port=int(port),
        enable_lora=is_lora_sync,
        max_loras=student_max_loras,
        max_lora_rank=student_lora_rank,
        enable_sleep_mode=False,
        enable_auto_tool_choice=False,
        host=host,
    )
    command = _replace_cli_flag(
        command,
        "--gpu-memory-utilization",
        str(round(float(gpu_memory_utilization), 3)),
    )
    if max_model_len is not None:
        command = _replace_cli_flag(command, "--max-model-len", str(int(max_model_len)))
    env_overrides["VLLM_SERVER_DEV_MODE"] = "1"
    if is_lora_sync:
        env_overrides["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    return command, env_overrides, url


def plan_mopd_gpu_partition(
    cards: Sequence[tuple[str, int | None]],
    *,
    trainer_gpus: int = 1,
    teacher_ids: Sequence[str] = (),
    shared_gpu_budget: float = 0.85,
    dedicated_gpu_util: float | None = None,
) -> dict[str, Any]:
    """Partition CUDA GPUs across the MOPD trainer, student vLLM server, and managed teachers.

    - 2 GPUs: GPU 0 = trainer; GPU 1 = student vLLM + all managed teacher vLLM server(s) sharing
      ``shared_gpu_budget / (1 + n_teachers)``.
    - >=3 GPUs: dedicated GPUs for student and teacher(s) whenever enough serving GPUs exist,
      falling back to round-robin sharing on teacher GPUs if ``n_teachers`` exceeds available GPUs.
    """
    from actuator.recipes.hardware import SERVER_VLLM_SHARE

    card_list = list(cards)
    if len(card_list) < 2:
        raise ActuatorRefusal(
            f"MOPD requires at least 2 NVIDIA CUDA GPUs, found {len(card_list)}. Nothing was run."
        )
    ded_util = round(float(dedicated_gpu_util if dedicated_gpu_util is not None else SERVER_VLLM_SHARE), 3)
    teachers = list(teacher_ids)
    n_teachers = len(teachers)

    if len(card_list) == 2:
        train_cards = [card_list[0]]
        serving_card = card_list[1][0]
        shared_util = round(float(shared_gpu_budget) / (1 + n_teachers), 3) if n_teachers > 0 else ded_util
        return {
            "train_cards": train_cards,
            "student_card": serving_card,
            "student_gpu_util": shared_util,
            "teacher_cards": {tid: serving_card for tid in teachers},
            "teacher_gpu_utils": {tid: shared_util for tid in teachers},
        }

    t_count = max(1, min(int(trainer_gpus), len(card_list) - 1))
    train_cards = card_list[:t_count]
    serving_cards = [card for card, _ in card_list[t_count:]]

    if len(serving_cards) == 1:
        shared_util = round(float(shared_gpu_budget) / (1 + n_teachers), 3) if n_teachers > 0 else ded_util
        return {
            "train_cards": train_cards,
            "student_card": serving_cards[0],
            "student_gpu_util": shared_util,
            "teacher_cards": {tid: serving_cards[0] for tid in teachers},
            "teacher_gpu_utils": {tid: shared_util for tid in teachers},
        }

    student_card = serving_cards[0]
    teacher_pool = serving_cards[1:]
    teacher_cards: dict[str, str] = {}
    per_card_count: dict[str, int] = {}
    for idx, tid in enumerate(teachers):
        card = teacher_pool[idx % len(teacher_pool)]
        teacher_cards[tid] = card
        per_card_count[card] = per_card_count.get(card, 0) + 1
    teacher_gpu_utils = {
        tid: (
            ded_util
            if per_card_count[teacher_cards[tid]] == 1
            else round(float(shared_gpu_budget) / per_card_count[teacher_cards[tid]], 3)
        )
        for tid in teachers
    }
    return {
        "train_cards": train_cards,
        "student_card": student_card,
        "student_gpu_util": ded_util,
        "teacher_cards": teacher_cards,
        "teacher_gpu_utils": teacher_gpu_utils,
    }


@contextlib.contextmanager
def _spawn_managed_vllm(
    command: list[str],
    env_overrides: Mapping[str, str],
    server_url: str,
    card: str,
    *,
    role_label: str,
    plain: bool,
    log: Path | None = None,
) -> Iterator[str]:
    """Start one loopback vLLM server on ``card``, wait for ``/health``, and stop cleanly on exit."""
    _refuse_taken_port(server_url)
    where = "a serving GPU" if plain else f"GPU {card} ({server_url})"
    print(f"Starting MOPD {role_label} vLLM server on {where}.", flush=True)
    vllm_env = {**os.environ, "CUDA_VISIBLE_DEVICES": card, **dict(env_overrides)}
    if sys.prefix != sys.base_prefix:
        vllm_env.setdefault("VIRTUAL_ENV", sys.prefix)
    venv_bin = str(Path(os.path.abspath(sys.executable)).parent)
    cur_path = vllm_env.get("PATH", "")
    if venv_bin not in cur_path.split(os.pathsep):
        vllm_env["PATH"] = f"{venv_bin}{os.pathsep}{cur_path}" if cur_path else venv_bin
    use_pgroup = os.name == "posix"
    with log.open("a+b") if log is not None else tempfile.TemporaryFile("w+b") as output:
        proc = subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=vllm_env,
            start_new_session=use_pgroup,
        )
        interrupted = False
        try:
            _wait_until_up(proc, output, log, url=server_url)
            yield server_url
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            stopping = (
                labelled("Stopping", [f"MOPD {role_label} vLLM server ..."])[0]
                if interrupted
                else None
            )
            _stop(proc, timeout=30, saying=stopping, process_group=use_pgroup)


@contextlib.contextmanager
def _mopd_servers(
    recipe: Any,
    cards: Sequence[tuple[str, int | None]],
    gpus: int,
    *,
    plain: bool,
    log: Path | None = None,
) -> Iterator[tuple[str, dict[str, str]]]:
    """``ExitStack``-managed MOPD student + teacher vLLM server topology with guaranteed cleanup."""
    student_max_len = _mopd_student_max_model_len(recipe)
    external_teachers = dict(getattr(recipe.transform, "teacher_server_urls", None) or {})
    if external_teachers:
        for _tid, url in sorted(external_teachers.items()):
            probe_teacher_server_url(url, student_max_model_len=student_max_len)
        managed_teachers: dict[str, str] = {}
    else:
        managed_teachers = _mopd_managed_teachers(recipe)

    plan = plan_mopd_gpu_partition(
        cards,
        trainer_gpus=gpus,
        teacher_ids=list(managed_teachers),
    )

    used_ports: set[int] = set()

    def _next_port() -> int:
        for _ in range(32):
            candidate = allocate_ephemeral_loopback_port()
            if candidate not in used_ports:
                used_ports.add(candidate)
                return candidate
        raise ActuatorRefusal("Could not allocate distinct loopback ports for MOPD vLLM servers.")

    with contextlib.ExitStack() as stack:
        resolved_teacher_urls: dict[str, str] = dict(external_teachers)
        for tid, model_spec in sorted(managed_teachers.items()):
            t_port = _next_port()
            t_cmd, t_env, t_url = build_mopd_teacher_server_command(
                model_spec,
                port=t_port,
                student_max_model_len=student_max_len,
                gpu_memory_utilization=plan["teacher_gpu_utils"][tid],
            )
            stack.enter_context(
                _spawn_managed_vllm(
                    t_cmd,
                    t_env,
                    t_url,
                    plan["teacher_cards"][tid],
                    role_label=f"teacher ({tid})",
                    plain=plain,
                    log=log,
                )
            )
            resolved_teacher_urls[tid] = t_url

        s_port = _next_port()
        s_cmd, s_env, s_url = build_mopd_student_server_command(
            recipe,
            port=s_port,
            gpu_memory_utilization=plan["student_gpu_util"],
            max_model_len=student_max_len,
        )
        stack.enter_context(
            _spawn_managed_vllm(
                s_cmd,
                s_env,
                s_url,
                plan["student_card"],
                role_label="student",
                plain=plain,
                log=log,
            )
        )
        yield s_url, resolved_teacher_urls


@contextlib.contextmanager
def _vllm_server(
    recipe: Any,
    card: str,
    *,
    plain: bool,
    log: Path | None = None,
    vllm_port: int | str | None = None,
    enable_lora: bool | None = None,
    max_loras: int | None = None,
    max_lora_rank: int | None = None,
    enable_sleep_mode: bool = False,
    start_awake: bool = False,
    enable_auto_tool_choice: bool | None = None,
) -> Iterator[str]:
    """vLLM's server for the recipe's model at its pinned revision on GPU ``card``, up (its
    health route answers) for the block and stopped after it: terminate, wait up to 30 s, kill.
    Yields the server's loopback URL.

    Its output is appended to ``log`` (the run's :data:`TRAINING_LOG`, without ``-v``), else held
    in a temporary file. When it stops before it is ready its last lines are shown, with the log's
    path without ``-v`` (:func:`_wait_until_up`); when it stops on its own during the run, its last
    lines, where without ``-v`` the log's path is named instead: the training stage writes to that
    file too, and its own end shows the file's last lines. When Ctrl-C stopped it (it is in this
    terminal's process group, so the Ctrl-C reached it too) nothing more is said of it, but a line
    that it is stopping while that takes. ``plain``: its two lines without the card's id and the
    server's address.

    The command is built by :func:`build_vllm_server_command`, keeping loopback-only binding,
    default port 8000 + NCCL transfer for existing callers, and ephemeral loopback port +
    ``--enable-lora`` (without NCCL) / ``--enable-sleep-mode`` for opt-in harness runs."""
    from actuator.recipes.schema import hub_source

    command, env_overrides, server_url = build_vllm_server_command(
        recipe,
        vllm_port=vllm_port,
        enable_lora=enable_lora,
        max_loras=max_loras,
        max_lora_rank=max_lora_rank,
        enable_sleep_mode=enable_sleep_mode,
        enable_auto_tool_choice=enable_auto_tool_choice,
    )
    _refuse_taken_port(server_url)  # again as the server starts: download/reference took time
    repo, _ = hub_source(recipe.model)
    where = (
        ("this GPU (sleep/wake mode)" if enable_sleep_mode else "a GPU of its own")
        if plain
        else (f"GPU {card} (sleep/wake mode)" if enable_sleep_mode else f"GPU {card}")
    )
    print(
        f"Starting the vLLM server that writes the model's answers, on {where}; it loads "
        f"{repo} first.",
        flush=True,
    )
    vllm_env = {**os.environ, "CUDA_VISIBLE_DEVICES": card, **env_overrides}
    if sys.prefix != sys.base_prefix:
        vllm_env.setdefault("VIRTUAL_ENV", sys.prefix)
    venv_bin = str(Path(os.path.abspath(sys.executable)).parent)
    cur_path = vllm_env.get("PATH", "")
    if venv_bin not in cur_path.split(os.pathsep):
        vllm_env["PATH"] = f"{venv_bin}{os.pathsep}{cur_path}" if cur_path else venv_bin
    with log.open("a+b") if log is not None else tempfile.TemporaryFile("w+b") as output:
        server = subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            # Dev mode exposes the control/weight-transfer routes on loopback only.
            env=vllm_env,
        )
        up = interrupted = False
        try:
            _wait_until_up(server, output, log, url=server_url)
            up = True
            if enable_sleep_mode:
                if not start_awake:
                    # Release GPU weights/KV pages before the training child loads its model on GPU 0;
                    # SingleGpuSleepWakeCoordinator wakes the server at the start of each rollout cycle.
                    _put_vllm_to_sleep(server_url)
                ready_msg = (
                    "The sleep-mode vLLM server is up; sharing this GPU for rollouts and training."
                    if plain
                    else f"Sleep-mode vLLM server is up at {server_url} on GPU {card}."
                )
            else:
                ready_msg = (
                    "The vLLM server is up on a GPU of its own; training on the others."
                    if plain
                    else f"vLLM server is up at {server_url} on GPU {card}; training on the others."
                )
            print(ready_msg, flush=True)
            yield server_url
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            ended = server.poll()
            stopping = labelled("Stopping", ["the vLLM server ..."])[0] if interrupted else None
            _stop(server, timeout=30, saying=stopping)
            if up and ended is not None and not interrupted:
                said = (
                    f"; its output is in {log}" if log is not None
                    else f". Its last lines:\n{_tail(output)}"
                )
                print(
                    f"actuator: the vLLM server stopped during the run (exit code {ended}){said}",
                    file=sys.stderr,
                )


def _wait_until_up(
    server: subprocess.Popen,
    output: IO[bytes],
    log: Path | None = None,
    *,
    url: str = VLLM_URL,
) -> None:
    """Until ``GET /health`` answers 200, the route TRL's own client polls before generating
    (``generation/vllm_client.py:272-305``), every 2 s as it does; refused if the server
    exits first, after its last lines (``output``, the file it writes). With ``log`` (no ``-v``),
    that file is the run's log: its last lines and its path are printed first
    (:func:`_show_tail`), and the refusal, which says its output is above, keeps the run's folder
    (:class:`LoggedRefusal`), so that file is still there once the command has ended."""
    while True:
        code = server.poll()
        if code is not None:
            if log is not None:
                _show_tail(log)
                raise LoggedRefusal(
                    f"The vLLM server that writes the model's answers stopped before it was "
                    f"ready (exit code {code}; its output is above). Nothing was trained."
                )
            raise ActuatorRefusal(
                f"The vLLM server that writes the model's answers stopped before it was ready "
                f"(exit code {code}). Its last lines:\n{_tail(output)}\nNothing was trained."
            )
        if _healthy(url):
            return
        time.sleep(2)


def _refuse_taken_port(url: str = VLLM_URL) -> None:
    """Refused when a server already answers at ``url``: ours could not bind the port,
    and the health check would pass on that one instead."""
    if _healthy(url):
        raise ActuatorRefusal(
            f"A server already answers at {url}, where the vLLM server this run starts "
            f"listens. Stop it (an earlier run's server, or one started by "
            f"hand) and run again. Nothing was trained."
        )


def _healthy(url: str = VLLM_URL) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=5) as response:
            return response.status == 200
    except OSError:  # nothing listening, or still loading
        return False


def _stalled(log: Path, since: int) -> str | None:
    """``errors.stalled_collective``'s sentence for what the training stage wrote to ``log`` from
    byte ``since`` on (its last :data:`_SAID` bytes at most: the watchdog's report comes as the
    stage ends), naming the log; ``None`` where that holds no NCCL watchdog timeout."""
    try:
        with log.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(since, size - _SAID))
            text = stream.read().decode("utf-8", "replace")
    except OSError:
        return None
    return stalled_collective(text, str(log))


_SAID = 4 << 20
"""How much of the end of what the training stage wrote is read for the NCCL watchdog's report
(:func:`_stalled`, :func:`_passed_through`)."""


@contextlib.contextmanager
def _passed_through(said: bytearray) -> Iterator[int]:
    """A descriptor to give a child as its stderr, whose every byte this process writes to its
    own stderr as it comes, keeping the last :data:`_SAID` in ``said``, while the block runs and
    after it until the child's side is closed (5 s at most). Where this stderr is a terminal the
    descriptor is a pseudo-terminal's (``pty.openpty``), the terminal's size given and output
    passed as written (``OPOST`` off), so the child draws as it did on the terminal itself;
    elsewhere a pipe. POSIX only (``pty``, ``termios``): the one caller, ``-v`` on several GPUs,
    is NCCL's, Linux's."""
    import fcntl
    import pty
    import termios

    target = sys.stderr
    if target.isatty():
        reading, writing = pty.openpty()
        mode = termios.tcgetattr(writing)
        mode[1] &= ~termios.OPOST
        termios.tcsetattr(writing, termios.TCSANOW, mode)
        with contextlib.suppress(OSError):
            size = fcntl.ioctl(target.fileno(), termios.TIOCGWINSZ, bytes(8))
            fcntl.ioctl(writing, termios.TIOCSWINSZ, size)
    else:
        reading, writing = os.pipe()
    raw = getattr(target, "buffer", None)

    def copy() -> None:
        while True:
            try:
                chunk = os.read(reading, 1 << 16)
            except OSError:  # EIO: the pseudo-terminal's last writer closed it (Linux)
                return
            if not chunk:
                return
            with contextlib.suppress(OSError, ValueError):
                target.flush()
                if raw is not None:
                    raw.write(chunk)
                    raw.flush()
                else:
                    target.write(chunk.decode("utf-8", "replace"))
                    target.flush()
            said.extend(chunk)
            del said[: max(0, len(said) - _SAID)]

    copying = threading.Thread(target=copy, name="stage-stderr", daemon=True)
    copying.start()
    try:
        yield writing
    finally:
        os.close(writing)
        copying.join(timeout=5)
        if not copying.is_alive():  # else a process the child started holds it open still
            os.close(reading)


def _put_vllm_to_sleep(url: str, *, level: int = 1) -> None:
    """Put a newly started loopback sleep-mode vLLM server to sleep before training loads."""
    req = urllib.request.Request(
        f"{url.rstrip('/')}/sleep?level={int(level)}",
        data=b"",
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()
    except OSError:
        # Leave startup non-fatal if the server does not accept early sleep; coordinator retries.
        pass


def wake_vllm_server(
    vllm_base_url: str,
    *,
    sleep_level: int = 1,
    timeout: float = 60.0,
) -> None:
    """Best-effort wake of a sleep-mode vLLM server via ``POST /wake_up``.

    When ``sleep_level >= 2``, also posts ``/collective_rpc {"method": "reload_weights"}``
    immediately after ``/wake_up`` so discarded base weights are reloaded before rollouts
    or LoRA registration. Safely acts as a no-op if the server does not expose sleep routes.
    """
    try:
        base = _normalize_vllm_root_url(vllm_base_url)
    except ValueError:
        return
    wake_req = urllib.request.Request(
        f"{base}/wake_up",
        data=b"",
        method="POST",
    )
    try:
        with urllib.request.urlopen(wake_req, timeout=float(timeout)) as resp:
            resp.read()
            status = int(resp.status)
    except (urllib.error.HTTPError, OSError):
        return
    if status < 200 or status >= 300:
        return
    if int(sleep_level) >= 2:
        reload_req = urllib.request.Request(
            f"{base}/collective_rpc",
            data=json.dumps({"method": "reload_weights"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with (
            contextlib.suppress(urllib.error.HTTPError, OSError),
            urllib.request.urlopen(reload_req, timeout=float(timeout)) as resp,
        ):
            resp.read()


def _normalize_vllm_root_url(vllm_base_url: str) -> str:
    """Normalize a vLLM base URL by stripping trailing slashes and any trailing ``/v1``."""
    cleaned = str(vllm_base_url or "").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"invalid vllm_base_url {vllm_base_url!r}; expected http:// or https:// URL"
        )
    return cleaned


def register_lora_adapter(
    vllm_base_url: str,
    lora_name: str,
    lora_path: Path | str,
    *,
    timeout: float = 60.0,
) -> str:
    """Register a LoRA adapter directory on a running vLLM server via ``/v1/load_lora_adapter``."""
    base = _normalize_vllm_root_url(vllm_base_url)
    cleaned_name = str(lora_name or "").strip()
    if not cleaned_name:
        raise ValueError("lora_name must be a non-empty string")
    resolved_path = Path(lora_path).expanduser().resolve()
    if not resolved_path.is_dir():
        raise RuntimeError(
            f"LoRA adapter directory does not exist for {cleaned_name!r}: {resolved_path}"
        )

    payload = json.dumps(
        {
            "lora_name": cleaned_name,
            "lora_path": str(resolved_path),
            "load_inplace": False,
        }
    ).encode("utf-8")

    def _post_load() -> tuple[int, str]:
        req = urllib.request.Request(
            f"{base}/v1/load_lora_adapter",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            return int(err.code), err.read().decode("utf-8", errors="replace")
        except OSError as exc:
            raise RuntimeError(
                f"vLLM POST /v1/load_lora_adapter for {cleaned_name!r} failed: {exc}"
            ) from exc

    status, body = _post_load()
    if status == 400 and (
        "already been loaded" in body.lower() or "already loaded" in body.lower()
    ):
        unload_lora_adapter(base, cleaned_name, timeout=min(30.0, float(timeout)))
        status, body = _post_load()
    if status < 200 or status >= 300:
        raise RuntimeError(
            f"vLLM POST /v1/load_lora_adapter for {cleaned_name!r} failed with HTTP "
            f"{status}: {body[:400]}"
        )
    return cleaned_name


def unload_lora_adapter(
    vllm_base_url: str,
    lora_name: str,
    *,
    timeout: float = 30.0,
) -> None:
    """Best-effort unload of a registered LoRA adapter via ``/v1/unload_lora_adapter``."""
    cleaned_name = str(lora_name or "").strip()
    if not cleaned_name:
        return
    try:
        base = _normalize_vllm_root_url(vllm_base_url)
    except ValueError:
        return
    payload = json.dumps({"lora_name": cleaned_name}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/unload_lora_adapter",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with (
        contextlib.suppress(urllib.error.HTTPError, OSError),
        urllib.request.urlopen(req, timeout=float(timeout)) as resp,
    ):
        resp.read()


@contextlib.contextmanager
def managed_vllm_server(
    model: str,
    *,
    enable_lora: bool = True,
    max_loras: int = 6,
    max_lora_rank: int = 64,
    enable_sleep_mode: bool = False,
    start_awake: bool = True,
    gpu_index: int | None = None,
    port: int = 0,
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    tool_call_parser: str | None = None,
    enable_auto_tool_choice: bool = True,
) -> Iterator[str]:
    """Start a loopback vLLM server on an ephemeral port, yield its URL, and stop it on exit."""
    raw_gpu_util: Any = gpu_memory_utilization
    if raw_gpu_util is None:
        env_gpu_util = os.environ.get("ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION")
        if env_gpu_util is not None and env_gpu_util.strip():
            try:
                raw_gpu_util = float(env_gpu_util.strip())
            except ValueError as exc:
                raise ActuatorRefusal(
                    "ACTUATOR_VLLM_GPU_MEMORY_UTILIZATION must be a finite number in (0, 0.98], "
                    f"got {env_gpu_util!r}. Nothing was run."
                ) from exc
    if raw_gpu_util is not None and (
        isinstance(raw_gpu_util, bool)
        or not isinstance(raw_gpu_util, (int, float))
        or not math.isfinite(float(raw_gpu_util))
        or not (0.0 < float(raw_gpu_util) <= 0.98)
    ):
        raise ActuatorRefusal(
            "gpu_memory_utilization must be a finite number in (0, 0.98], "
            f"got {raw_gpu_util!r}. Nothing was run."
        )
    if max_model_len is not None and (
        isinstance(max_model_len, bool)
        or not isinstance(max_model_len, int)
        or max_model_len <= 0
    ):
        raise ActuatorRefusal(
            f"max_model_len must be a positive integer, got {max_model_len!r}. Nothing was run."
        )

    cards = visible_gpus()
    if gpu_index is not None:
        if cards and -len(cards) <= gpu_index < len(cards):
            card = cards[gpu_index][0]
        else:
            card = str(gpu_index)
    else:
        if not cards:
            raise ActuatorRefusal(
                "Starting a managed local vLLM server requires at least one visible CUDA GPU, "
                "and none is visible here. Nothing was run."
            )
        card = cards[-1][0]

    trainer_args: dict[str, Any] = {}
    if raw_gpu_util is not None:
        trainer_args["vllm_gpu_memory_utilization"] = float(raw_gpu_util)
    if max_model_len is not None:
        trainer_args["vllm_max_model_length"] = int(max_model_len)
    if tool_call_parser is not None:
        trainer_args["vllm_tool_call_parser"] = tool_call_parser

    stub_recipe = types.SimpleNamespace(
        model=str(model),
        trainer_args=trainer_args,
        trainer_settings=None,
        training=None,
        transform=None,
        lora=None,
        lora_args={},
    )
    resolved_port = int(port) if int(port) > 0 else allocate_ephemeral_loopback_port()
    with _vllm_server(
        stub_recipe,
        card,
        plain=False,
        log=None,
        vllm_port=resolved_port,
        enable_lora=bool(enable_lora),
        max_loras=max(1, int(max_loras)),
        max_lora_rank=max(8, int(max_lora_rank)),
        enable_sleep_mode=bool(enable_sleep_mode),
        start_awake=bool(start_awake),
        enable_auto_tool_choice=bool(enable_auto_tool_choice),
    ) as server_url:
        yield server_url


def serialize_step_recipe_yaml(recipe: Any, *, source: str = "<step-recipe>") -> str:
    """Dump a compiled ``ApplianceRecipe`` to YAML preserving unset-field semantics and round-trip validate."""
    import yaml

    from actuator.recipes.schema import parse_recipe

    dumped = recipe.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    dumped.pop("source", None)
    if "model" not in dumped and getattr(recipe, "model", None) is not None:
        dumped["model"] = recipe.model
    if "report" not in dumped and getattr(recipe, "report", None) is not None:
        dumped["report"] = recipe.report
    if "run" not in dumped and getattr(recipe, "run", None) is not None:
        run_obj = recipe.run
        dumped["run"] = (
            run_obj.model_dump(mode="json", exclude_none=True)
            if hasattr(run_obj, "model_dump")
            else dict(run_obj)
        )
    if "transform" not in dumped and getattr(recipe, "transform", None) is not None:
        tr_obj = recipe.transform
        dumped["transform"] = (
            tr_obj.model_dump(mode="json", exclude_none=True, exclude_unset=True)
            if hasattr(tr_obj, "model_dump")
            else dict(tr_obj)
        )
    rendered = yaml.safe_dump(dumped, sort_keys=False)
    reloaded = yaml.safe_load(rendered)
    parse_recipe(reloaded, source=source)
    return rendered


def run_training_step_with_launch(
    recipe: Any,
    out_dir: Path,
    *,
    gpus: int | None = None,
    shared_vllm_url: str | None = None,
) -> int:
    """Run one compiled training step through ``launch``'s GPU-split, vLLM, and container cleanup.

    Reuses ``shared_vllm_url`` via ``ACTUATOR_VLLM_SERVER`` when a shared vLLM server is
    already running; otherwise starts ``_vllm_server`` (with ``--enable-lora`` for harness
    recipes) and partitions ``CUDA_VISIBLE_DEVICES`` when ``vllm_mode`` is ``"async"`` or
    ``"server"``. Always runs inside :func:`task_folder` and restores parent env vars on exit.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    recipe_file = out_path / "step-recipe.yaml"

    if hasattr(recipe, "model_dump"):
        rendered = serialize_step_recipe_yaml(recipe, source=str(recipe_file))
        recipe_file.write_text(rendered, encoding="utf-8")

    step_args = types.SimpleNamespace(
        recipe=str(recipe_file),
        out=str(out_path),
        gpus=gpus,
        force_subprocess=False,
        fsdp_offload=False,
        overwrite=True,
        dry_run=False,
        verbose=False,
        eval_mode=getattr(recipe, "eval_mode", "fast"),
        no_eval=False,
        verify_export=False,
        strict_gate=bool(getattr(recipe, "strict_gate", False)),
        export_mode=getattr(recipe, "export_mode", "adapter"),
        canary=getattr(recipe, "canary", False),
        judge=getattr(recipe, "judge", None),
        new_run_id=None,
        no_cache=False,
    )

    watched_keys = (
        SERVER_ENV,
        TEACHER_SERVERS_ENV,
        "CUDA_VISIBLE_DEVICES",
        SLEEP_MODE_ENV,
        "VLLM_HOST_IP",
    )
    prev_env = {k: os.environ.get(k) for k in watched_keys}
    try:
        if shared_vllm_url:
            vllm_root = _normalize_vllm_root_url(shared_vllm_url)
            os.environ[SERVER_ENV] = vllm_root
            os.environ["VLLM_HOST_IP"] = VLLM_HOST
            if getattr(getattr(recipe, "transform", None), "execution_mode", None) == "sleep_wake_1gpu":
                os.environ[SLEEP_MODE_ENV] = "1"
            # When sharing an external/pipeline vLLM server hosted on the last visible GPU,
            # partition training onto the remaining GPU(s) in an isolated subprocess so training
            # does not collide with vLLM or wrap all GPUs in DataParallel if CUDA is initialized.
            cards = visible_gpus()
            if len(cards) >= 2:
                requested = 1 if gpus is None else max(1, int(gpus))
                train_cards = cards[:-1][:requested]
                if train_cards:
                    if gpus is not None and len(train_cards) < requested:
                        print(
                            f"[actuator] Reserving 1 of {len(cards)} visible GPUs for the shared "
                            f"vLLM server; training on {len(train_cards)} GPU(s) instead of "
                            f"{requested}.",
                            file=sys.stderr,
                            flush=True,
                        )
                    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(c for c, _ in train_cards)
                    step_args.gpus = len(train_cards)
                    step_args.force_subprocess = True

        with task_folder(recipe) as folder:
            try:
                return int(relaunch(step_args, recipe))
            finally:
                if folder is not None:
                    remove_task_containers(folder, run_id=_RUN_IDS[-1] if _RUN_IDS else None)
    finally:
        for key, old in prev_env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _tail(log: IO[bytes], lines: int = 30) -> str:
    log.seek(0)
    kept = collections.deque(log, maxlen=lines)
    return b"".join(kept).decode("utf-8", "replace").rstrip()


def _last_lines(log: Path) -> str:
    """The last lines of the file ``log`` (:func:`_tail`)."""
    with log.open("rb") as stream:
        return _tail(stream)


def _show_tail(log: Path, tail: str | None = None) -> None:
    """The last lines of ``log`` (``tail``, when they were read before), then its path, here, so
    the sentence that follows can say that a program's output is above: ``export --gguf``'s form
    for a failed tool (``actuators/quantize._show_tail``)."""
    tail = _last_lines(log) if tail is None else tail
    print("\n".join([*([tail] if tail else []), f"(the whole output is in {log})"]), file=sys.stderr)


def _crashed(log: Path, what: str, tail: str | None = None) -> int:
    """A program of the run that ended badly, without ``-v``: :func:`_show_tail`, then one sentence
    saying ``what`` ended and that the run's verdict is unknown, the contract's 3
    (``_main.EXIT_CRASH``)."""
    from actuator.cli._main import EXIT_CRASH

    _show_tail(log, tail)
    print(
        f"actuator: {what} (its output is above), so this run's verdict is unknown.",
        file=sys.stderr,
    )
    return EXIT_CRASH


class LoggedRefusal(ActuatorRefusal):
    """A refusal printed under a program's last lines and the path of the run's log
    (:data:`TRAINING_LOG`), which it says hold the program's output: the run's folder, and so that
    file, stays where ``train`` and ``resume`` remove a refused run's (``_main._cmd_run``)."""


@contextlib.contextmanager
def saying(line: str | None, log: Path | None) -> Iterator[list[str]]:
    """``line``, the short account's line for a step that can take minutes (``None``: none), while
    the block runs that step, with what the libraries print meanwhile going to ``log``
    (:func:`writes_to`). On a terminal the line stays open and ends once the block has run with
    what happened: `` done``, or the words the block put in the list it is given (``ending[0]``)
    once it knows the step went another way; it ends bare before a refusal, an error or Ctrl-C
    prints its own line. Off one (a job's log, a pipe) it is written whole at once, so a reader
    that takes whole lines shows it while the step runs."""
    tty = line is not None and sys.stdout.isatty()
    if line is not None:
        print(line, end="" if tty else "\n", flush=True)
    ending = [" done"]
    try:
        with writes_to(log):
            yield ending
    except BaseException:
        if tty:
            print(flush=True)
        raise
    if tty:
        print(ending[0], flush=True)


def _call(
    command: list[str],
    env: dict[str, str] | None = None,
    log: Path | None = None,
    *,
    alone: bool = False,
    showing: contextlib.AbstractContextManager[Any] | None = None,
    stopping: str | None = None,
    said: bytearray | None = None,
) -> int:
    """``subprocess.call`` of the training stage, with ``showing`` (the progress) while it runs,
    and a stop that leaves none of its processes running. With ``log``, the child's output, and
    everything it starts, is appended to that file instead of reaching this terminal. Without
    ``log``, with ``said``: the child's stderr reaches this one's through this process, which
    keeps its last 4 MiB in ``said`` (:func:`_passed_through`).

    Ctrl-C, from the moment the child starts: the press is kept (a signal handler that records
    it, never an exception raised wherever this process happens to be), the progress ends, the
    child is sent SIGINT and ``stopping`` printed, and it is killed if it still runs after 60 s;
    then the handler it replaced is back and ``KeyboardInterrupt`` is raised. The press is read
    once that handler is back, so one that comes as the child ends on its own (the Ctrl-C reached
    it too and it ended first) ends in ``KeyboardInterrupt`` as well, never in the child's exit
    code read as a crash. One process (``alone`` false) shares this terminal's process group with
    what it starts, so the Ctrl-C reached them too, and Ctrl-C again kills the child at once.
    ``alone``: the child is ``accelerate launch``, whose torch elastic agent alone stops the
    workers, each in a session of its own: on its first signal it signals them, waits up to 30 s
    and kills the rest, and a second signal starts that again, but a third during that wait ends
    the agent with workers still running (torch 2.13
    ``distributed/elastic/agent/server/api.py:741-761``, ``multiprocessing/api.py:76-86``,
    ``:1023-1053``; ``subprocess_handler/subprocess_handler.py:66``). So it runs in a session of
    its own, which the terminal's Ctrl-C does not reach, gets this process's one SIGINT, and is
    killed only once 60 s have passed, whatever Ctrl-C does meanwhile; a hang-up or Ctrl-\\ not
    ignored here reaches it too (:func:`_passes_on`). Any other way out of the wait (SIGTERM,
    :func:`stops_on_sigterm`) sends the child SIGTERM, waits up to 60 s and kills it: the agent
    stops its workers on SIGTERM too. Where this process ignores Ctrl-C (a background job), it is
    left so."""
    pressed: list[int] = []
    previous = signal.getsignal(signal.SIGINT)
    if previous is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, lambda signum, frame: pressed.append(signum))
    try:
        with (
            log.open("ab") if log is not None else contextlib.nullcontext() as output,
            _passed_through(said)
            if said is not None and log is None
            else contextlib.nullcontext() as errors,
        ):
            child = subprocess.Popen(
                command,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT if output is not None else errors,
                start_new_session=alone,
            )
            try:
                with _passes_on(child) if alone else contextlib.nullcontext():
                    with showing or contextlib.nullcontext():
                        while not pressed and child.poll() is None:
                            with contextlib.suppress(subprocess.TimeoutExpired):
                                child.wait(timeout=0.25)
                    if pressed:
                        child.send_signal(signal.SIGINT)  # nothing, once it has ended
                if pressed and child.poll() is None:
                    if stopping:
                        print(stopping, flush=True)
                    deadline = time.monotonic() + STOP_GRACE
                    while child.poll() is None:
                        if time.monotonic() > deadline or (len(pressed) > 1 and not alone):
                            child.kill()
                            child.wait()
                        else:
                            time.sleep(0.1)
            finally:
                # Any other way out; nothing to do once it has ended.
                _stop(child, timeout=STOP_GRACE)
    finally:
        # Back before the press is read: a press still pending is recorded first, as
        # `signal.signal` runs pending handlers before it swaps, and one after it is Python's.
        signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)
    if pressed:  # while the child ran, or as it ended on its own
        raise KeyboardInterrupt
    return child.returncode


@contextlib.contextmanager
def _passes_on(child: subprocess.Popen) -> Iterator[None]:
    """While the block runs, a hang-up (SIGHUP) or Ctrl-\\ (SIGQUIT) is sent on to ``child``, in a
    session of its own (:func:`_call`), as the terminal sent it to every process of its group
    before; then this process ends by that signal's default action. A signal it was started
    ignoring (``nohup``'s SIGHUP) stays ignored and sent on to nobody: the run goes on."""

    def pass_on(signum: int, frame: object) -> None:
        child.send_signal(signum)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    kept = [s for s in (signal.SIGHUP, signal.SIGQUIT) if signal.getsignal(s) is not signal.SIG_IGN]
    previous = {sig: signal.signal(sig, pass_on) for sig in kept}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)


def _stop(
    process: subprocess.Popen,
    *,
    timeout: float,
    saying: str | None = None,
    process_group: bool = False,
) -> None:
    """Terminate ``process`` if it still runs, print ``saying`` (that it is stopping), wait up to
    ``timeout`` seconds, then kill it. When ``process_group`` is true on POSIX (a child started
    with ``start_new_session=True``), signals go to the entire process group so worker children
    such as vLLM ``EngineCore`` processes cannot leak GPU memory."""
    pg_mode = process_group and os.name == "posix"

    def _send(sig: int) -> None:
        if pg_mode:
            try:
                os.killpg(process.pid, sig)
                return
            except ProcessLookupError:
                return
            except PermissionError:
                pass
        if sig == signal.SIGKILL:
            process.kill()
        else:
            process.terminate()

    def _sweep_group() -> None:
        if not pg_mode:
            return
        try:
            os.killpg(process.pid, 0)
        except OSError:
            return
        _send(signal.SIGTERM)
        deadline = time.monotonic() + min(2.0, max(0.1, timeout))
        while time.monotonic() < deadline:
            try:
                os.killpg(process.pid, 0)
            except OSError:
                return
            time.sleep(0.05)
        _send(signal.SIGKILL)

    try:
        if process.poll() is not None:
            _sweep_group()
            return
        _send(signal.SIGTERM)
        if saying:
            print(saying, flush=True)
        process.wait(timeout=timeout)
        _sweep_group()
        return
    except subprocess.TimeoutExpired:
        pass
    except KeyboardInterrupt:
        _send(signal.SIGKILL)
        process.wait()
        raise
    _send(signal.SIGKILL)
    process.wait()


@contextlib.contextmanager
def writes_to(log: Path | None) -> Iterator[None]:
    """While the block runs, what this process writes to ``sys.stdout`` and ``sys.stderr`` is
    appended to ``log``; ``None`` leaves both as they are (``-v``). The block is library work
    in which Actuator prints nothing of its own (the checks, the download and the original
    model's measurement, the stages after training), so a library's print or progress bar there
    goes to the run's :data:`TRAINING_LOG`, or nowhere (``os.devnull``) before the run's folder
    is claimed. The standard library's ``contextlib.redirect_stdout`` and ``redirect_stderr``,
    no list of libraries: a progress bar drawn only on a terminal (huggingface_hub's downloads)
    sees a file and draws nothing. Exceptions leave the block with both restored, so a refusal or
    an error is printed where it always is."""
    if log is None:
        yield
        return
    with (
        log.open("a", encoding="utf-8") as stream,
        contextlib.redirect_stdout(stream),
        contextlib.redirect_stderr(stream),
    ):
        yield


STOP_AGAIN = 0.2
"""Seconds between the calls :func:`first_on_sigterm` makes once a stop has come."""


class _Stopped(BaseException):
    """SIGTERM, raised in this process so that the ``finally`` blocks stopping what it started
    run (Python's default SIGTERM ends the process without them)."""


def _raise_stopped(signum: int, frame: object) -> None:
    raise _Stopped(signum)


@contextlib.contextmanager
def _ensure_sigterm_unwinds() -> Iterator[None]:
    """Ensure SIGTERM raises :class:`_Stopped` so ``ExitStack`` tears down managed servers even
    when called outside ``_main.py``'s outer :func:`stops_on_sigterm`."""
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is _raise_stopped
    ):
        yield
        return
    with stops_on_sigterm():
        yield


@contextlib.contextmanager
def stops_on_sigterm() -> Iterator[None]:
    """For the block, SIGTERM is raised in this process as Ctrl-C's ``KeyboardInterrupt`` is, so
    what the block started is stopped on the way out: ``_call``'s and the vLLM server's
    ``finally`` blocks; ``subprocess.run``, which kills its child when interrupted (the stock
    measurement process, mlx-lm's fuse); the mlx engine's training child, which it kills on any
    exception (``adapters/mlx``). Then this process ends by SIGTERM itself, the default action
    restored and the signal sent again, so whoever sent it reads a signal death (-15), as the Job
    API's cancel expects (``server/jobs.py``: cancelled when stopped and the code is below 0).
    The training stage installs its own (it runs ``actuator run`` too)."""
    previous = signal.signal(signal.SIGTERM, _raise_stopped)
    try:
        yield
    except _Stopped:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
        raise SystemExit(128 + signal.SIGTERM) from None  # if the signal has not ended it yet
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


@contextlib.contextmanager
def first_on_sigterm(call: Callable[[], None]) -> Iterator[None]:
    """For the block, inside :func:`stops_on_sigterm`: a SIGTERM starts a thread that calls
    ``call`` at once and again every :data:`STOP_AGAIN` seconds until the block is left, and is
    then raised here as before. For a block that waits on threads an exception raised here
    cannot end, where ``call`` ends what they are doing: a model download
    (``recipes/pipeline.download_phase`` with ``adapters/trl/methods.abort_fetch``), which
    otherwise kept the process downloading until the files under way were whole or the sender's
    patience ran out (the Job API's cancel kills after :data:`STOP_GRACE`: 59 s from the app's
    Cancel to the job's end, measured). Again and again, because one of those threads may only
    begin what ``call`` ends after ``call`` has run (a file whose transfer opens a moment after
    the stop). The stop itself is unchanged: the same exception, the same ``finally`` blocks, the
    same signal death. On a thread of its own, so that ``call`` may wait for a lock this thread
    holds.

    Nothing changes where SIGTERM is not :func:`stops_on_sigterm`'s to raise, nor off the main
    thread, where Python lets no handler be set."""
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is not _raise_stopped
    ):
        yield
        return
    left = threading.Event()

    def until_left() -> None:
        call()
        while not left.wait(STOP_AGAIN):
            call()

    def stop(signum: int, frame: object) -> None:
        try:
            threading.Thread(target=until_left, name="actuator-stop", daemon=True).start()
        finally:
            _raise_stopped(signum, frame)

    signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        left.set()
        signal.signal(signal.SIGTERM, _raise_stopped)
