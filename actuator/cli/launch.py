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
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from actuator.cli._render import labelled, render_refusal
from actuator.errors import ActuatorRefusal, install_command, stalled_collective, write_refusal

__all__ = [
    "CHECKPOINTS_DIR",
    "COMPLETIONS_FILE",
    "STOP_FILE",
    "TRAINING_LOG",
    "UNSLOTH_FIRST",
    "VLLM_URL",
    "LoggedRefusal",
    "check",
    "check_before_download",
    "check_gpus",
    "first_on_sigterm",
    "inside_launch",
    "needs_subprocess",
    "pin_one_card",
    "relaunch",
    "report_dir",
    "request_stop",
    "saying",
    "stops_on_sigterm",
    "trains_to_end",
    "visible_gpus",
    "writes_to",
]

UNSLOTH_FIRST = """\
import sys
try:
    import unsloth
except Exception:
    import traceback
    traceback.print_exc()
    print(
        "actuator: Unsloth failed to import (the error above), so the unsloth engine cannot "
        "train here; nothing was trained and this run's verdict is unknown. Install or repair "
        f"Unsloth with: {install_command('unsloth')}, or train on Actuator's own engine "
        "(training.engine: actuator).",
        file=sys.stderr,
    )
    sys.exit(3)
from actuator.cli import main
sys.exit(main())
"""
"""The program of the unsloth engine's training stage (``python -c``, a child of the stock CLI
process): ``unsloth`` before anything else, then the CLI, with the same ``run`` command line. The
parent's pre-spend checks refuse an Unsloth that is not installed or has no GPU (exit 2); one that
is installed and still fails to import is a crash under the CLI's contract, exit 3
(``_main.EXIT_CRASH``), not Python's 1."""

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
"""Set, to :data:`VLLM_URL`, in the environment of the training a server-mode launch starts:
that process runs the same recipe and must train against this server, not start another."""

TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"
"""Where set, the folder a run that plays a container task set makes its task folder in
(:func:`task_folder`); else this computer's temporary folder. The Job API sets it for each job to
a folder of the job's own (``server/jobs.py``), and once the job's process has ended it removes
every task container a run of the job left there (:func:`remove_task_containers`): one whose
launcher was killed with SIGKILL, which removes nothing, included."""

COMPOSE_FILES_LABEL = "com.docker.compose.project.config_files"
"""The label Docker Compose puts on every container it makes: the compose files it was made from,
by their absolute paths, comma-separated (Compose's ``api.ConfigFilesLabel``)."""

_TASKS: list[Path] = []
"""The task folder of the run this process launches (:func:`task_folder`), while it runs."""


@contextlib.contextmanager
def task_folder(recipe: Any) -> Iterator[Path | None]:
    """A temporary folder the run owns, for a recipe that plays a container task set
    (``transform.environment: harbor:...``), else ``None``; removed on the way out.

    The processes that play the run's tasks, the training stage (:func:`relaunch`) and each
    measurement of the task set (``flows.run_measurement``), get it as their ``TMPDIR``
    (:func:`playing`), and once each has ended the task containers it left are removed
    (:func:`after_playing`). Harbor writes a task's compose files into the temporary folder of
    the process that plays it (0.25.0 ``environments/docker/docker.py``,
    ``TemporaryDirectory()`` at ``:509``, ``:521``, ``:528-531``, ``:573``), the mounts' and the
    environment's on every start before any compose command (``:1040-1041``; TRL's trial folder
    too, ``trl/experimental/harbor/_env.py:109``), and Docker records those paths on every
    container made from them (:data:`COMPOSE_FILES_LABEL`), so Docker's own record tells this
    run's containers from another's: the compose project's name is drawn at random for each play
    (``_env.py:114``) and its other labels are shared. A short name in the temporary folder, not
    a folder inside the run's: Python's ``multiprocessing`` puts its sockets in ``TMPDIR``
    (``multiprocessing.util.get_temp_dir``), and a socket's path is held to 108 bytes on Linux
    (``unix(7)``). What else keeps a cache there starts afresh on such a run (torch inductor's,
    ``<tmp>/torchinductor_<user>``)."""
    try:
        from actuator.recipes.schema import HARBOR
    except ImportError:
        HARBOR = "harbor:"

    if not str(recipe.transform.environment or "").startswith(HARBOR):
        yield None
        return
    parent = os.environ.get(TASKS_PARENT_ENV)
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="actuator-tasks-", dir=parent or None))
    _TASKS.append(folder)
    try:
        yield folder
    finally:
        _TASKS.remove(folder)
        _discard_scored(folder)


def playing() -> dict[str, str]:
    """What a process that plays the run's tasks takes beside this process's environment:
    ``TMPDIR``, the run's task folder (:func:`task_folder`); nothing where this process launches
    no run that plays them."""
    return {"TMPDIR": str(_TASKS[-1])} if _TASKS else {}


def after_playing() -> None:
    """Once a process that played the run's tasks has ended, however it ended, remove the task
    containers it left (:func:`remove_task_containers` on the run's task folder); nothing where
    this process launches no run that plays them."""
    if _TASKS:
        remove_task_containers(_TASKS[-1])


def remove_task_containers(folder: Path) -> None:
    """Remove every Docker Compose project with a container whose compose files lie in
    ``folder`` (:data:`COMPOSE_FILES_LABEL`, read with ``docker ps``), as Harbor removes a task's
    environment it stops with ``delete`` (0.25.0 ``environments/docker/docker.py:1187-1215``),
    but by Compose from the project's own labels, so no compose file is needed:
    ``docker compose --project-name NAME down --rmi local --volumes --remove-orphans`` takes the
    project's containers, its networks and volumes, and the images it built (Compose rebuilds
    the project from its containers and the engine's labelled volumes and networks,
    ``pkg/compose/down.go``, ``projectOrFromResources``; with ``--project-name`` and no compose
    file named, by ``--file`` or ``COMPOSE_FILE``, Compose loads none, ``cmd/compose/compose.go``,
    ``projectOrName``). A label's path is compared resolved, as the folder is (macOS's ``/var``
    is ``/private/var``). The projects are removed at once, each command in a session of its
    own, so the terminal's Ctrl-C does not reach them, and a Ctrl-C or SIGTERM
    (:func:`stops_on_sigterm`) raised while they run is raised once they have all ended. Nothing
    without ``docker``. A project that cannot be removed is said on stderr and never raised over
    the reason the run ended."""
    import shutil

    docker = shutil.which("docker")
    if docker is None:
        return
    interrupted: list[BaseException] = []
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
            and any(Path(name).resolve().is_relative_to(root) for name in files.split(",") if name)
        }
    )
    downs = [
        [docker, "compose", "--project-name", project, "down", "--rmi", "local", "--volumes",
         "--remove-orphans"]
        for project in projects
    ]
    for project, (code, _, said) in zip(projects, _ended(downs, interrupted)):
        if code != 0:
            print(
                f"actuator: the task containers of compose project {project} could not be "
                f"removed (docker compose down {said}); docker ps -a lists them.",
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
    return Path(args.out or recipe.report) / (getattr(args, "new_run_id", None) or "")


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
    if receipt.is_file() or refused.is_file():
        record, then = (
            ("its receipt is written", f"`actuator explain {run} --plain` says how it did")
            if receipt.is_file()
            else (f"the refusal that ended it is in {refused}", "that file says why")
        )
        raise ActuatorRefusal(
            f"The run in {run} has already ended ({record}), so there is nothing to stop: "
            f"{then}. Nothing was stopped."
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
    - Multi-GPU distributed runs (``--gpus >= 2`` via ``accelerate launch``)
    - Dedicated vLLM rollout servers (``vllm_mode`` in ``server`` / ``async``)
    - ``--engine unsloth`` (requires ``import unsloth`` before ``transformers``/``trl``)
    - ``--eval strict`` / ``--verify-export`` (fresh-process verification of serialized bytes)

    Single-GPU ``--eval fast`` and ``--eval none`` runs execute directly in one Python/CUDA
    process via :func:`actuator.recipes.pipeline.run_pipeline`.
    """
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
    with task_folder(recipe):
        if not needs_subprocess(recipe, args):
            return _run_single_process(args, recipe)
        return _relaunch(args, recipe)


def _relaunch(args: Any, recipe: Any) -> int:
    """Subprocess-isolated execution for multi-GPU, Unsloth, vLLM server, or ``--eval strict``."""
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
    if server:
        _refuse_taken_port()
    train_on = (cards[:-1] if server else cards)[:gpus]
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
    if gpus > 1 and not is_es:
        command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes"]
        command += [str(gpus), "--config_file", str(config)]
        if recipe.trainer_settings.dtype is not None:
            command += ["--mixed_precision", "no"]
        if offload:
            command += ["--fsdp_offload_params", "true"]
        if unsloth:
            command += ["--no_python", sys.executable, "-c", UNSLOTH_FIRST, *argv]
        else:
            command += ["-m", "actuator.cli", *argv]
    elif unsloth:
        command = [sys.executable, "-c", UNSLOTH_FIRST, *argv]
    else:
        command = [sys.executable, "-m", "actuator.cli", *argv]
    original_sources = getattr(recipe, "original_sources", None)
    env = {
        **os.environ,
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
    if server:
        env[SERVER_ENV] = VLLM_URL
        env["VLLM_HOST_IP"] = VLLM_HOST
    around = _vllm_server(recipe, cards[-1][0], plain=plain, log=log) if server else None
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
    if getattr(getattr(recipe, "transform", None), "kind", None) == "es":
        return  # ES uses its own inference workers; refuse_unavailable_engine checked it above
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
    GRPO, and on-policy distillation (``training.distill_on_policy``, TRL's
    ``DistillationTrainer``, whose student generates as GRPO's policy does)."""
    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    on_policy = kind == "distill" and bool(settings.distill_on_policy)
    return (kind == "grpo" or on_policy) and bool(settings.use_vllm)


def _serves(recipe: Any) -> bool:
    """Whether this launch starts the vLLM server: a recipe that generates with vLLM
    (:func:`_generates_with_vllm`) in ``server`` mode, or ``async``, whose trainer generates from
    the same server, started the same way (``adapters/trl/methods._vllm_arguments``), and not
    already inside the training such a launch started."""
    return (
        _generates_with_vllm(recipe)
        and recipe.trainer_settings.vllm_mode in ("server", "async")
        and SERVER_ENV not in os.environ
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
    train_on = (cards[:-1] if _serves(recipe) else cards)[:gpus]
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

    sizes = [size for _, size in cards]
    smallest = min(sizes) if sizes and None not in sizes else None
    try:
        config = (
            memory.read_config(recipe.model)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False)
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
    sizes: list[int | None] = [size for _, size in cards]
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
    vllm, whose = hardware.colocated_share(
        {
            "training": {
                "use_vllm": settings.use_vllm,
                "vllm_mode": settings.vllm_mode,
                "engine": settings.engine,
            },
            "trainer_args": dict(recipe.trainer_args),
        }
    )
    room = int(card * (1 - vllm))
    try:
        config = (
            memory.read_config(recipe.model)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False)
        )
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
        named = []
        quantized = recipe.quantization or memory.stored_quantization(config)
        lowered = memory.low_keys(s).get("quantization", quantized)
        if low and low.floor <= room and _admitted(
            recipe, cards, low, offload, lowered, read_hub=read_hub
        ):
            named.append(f"--low-memory{at(low.floor, ' needs at least ')}")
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

    settings = recipe.trainer_settings
    try:
        config = (
            memory.read_config(recipe.model)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False)
        )
        quantization = quantization or memory.stored_quantization(config)
        device, dtype = _scoring_numerics(recipe)
        loaded = memory.weights(config, dtype=dtype)
        base = settings.dtype or (None if recipe.lora is not None else "float32")
        built = memory.weights(config, dtype=base, quantization=quantization, sharded=sharded)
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
    from actuator.recipes.pipeline import REFUSED_FILE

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
        return EXIT_REFUSED
    print(
        f"actuator: the run on {gpus} GPUs ended with an error in one of its processes, so its "
        f"verdict is unknown; what they printed above says what happened.",
        file=sys.stderr,
    )
    return EXIT_CRASH


@contextlib.contextmanager
def _vllm_server(
    recipe: Any, card: str, *, plain: bool, log: Path | None = None
) -> Iterator[None]:
    """vLLM's server for the recipe's model at its pinned revision on GPU ``card``, up (its
    health route answers) for the block and stopped after it: terminate, wait up to 30 s, kill.
    Its output is appended to ``log`` (the run's :data:`TRAINING_LOG`, without ``-v``), else held
    in a temporary file. When it stops before it is ready its last lines are shown, with the log's
    path without ``-v`` (:func:`_wait_until_up`); when it stops on its own during the run, its last
    lines, where without ``-v`` the log's path is named instead: the training stage writes to that
    file too, and its own end shows the file's last lines. When Ctrl-C stopped it (it is in this
    terminal's process group, so the Ctrl-C reached it too) nothing more is said of it, but a line
    that it is stopping while that takes. ``plain``: its two lines without the card's id and the
    server's address.

    The command is the one TRL v1.14.2 documents (its docs, ``vllm_integration.md:32-35``) with
    the settings it lists as required (``:135-144``), run as ``trl vllm-serve`` runs it, through
    this interpreter (``scripts/vllm_serve.py:224-262``), which is deprecated and runs nothing
    else (``:279-297``). ``--enable-scale-out`` is left out: the docs require it for multimodal
    prompts only."""
    from actuator.recipes.hardware import SERVER_VLLM_SHARE
    from actuator.recipes.schema import hub_source

    gpu_util = _validate_vllm_gpu_memory_utilization(recipe)
    _refuse_taken_port()  # again as the server starts: the download (and reference) took time
    repo, revision = hub_source(recipe.model)
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", repo]
    command += ["--host", VLLM_HOST, "--port", str(VLLM_PORT)]
    if revision is not None:
        command += ["--revision", revision]
    command += ["--weight-transfer-config", json.dumps({"backend": "nccl"})]
    command += ["--logprobs-mode", "processed_logprobs", "--max-logprobs", "-1"]
    # The context the server holds a KV cache for: TRL's own key when the recipe sets it
    # (`trainer_args.vllm_max_model_length`, grpo_config.py:659-664), else vLLM's auto-fit, -1,
    # the longest context the card's memory holds (vLLM 0.30.0 utils/argparse_utils.py:75-91,
    # config/model.py:2497-2512, v1/core/kv_cache_utils.py:2730-2731), so a long-context model
    # starts within its card rather than refusing at its config's full length.
    trainer_args = getattr(recipe, "trainer_args", None) or {}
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
    # Leave headroom below vLLM's 0.90 default so NCCL weight updates can materialize large-vocab
    # embedding/lm_head tensors (~1.2 GiB on 248K-vocab models) without OOMing on 24 GB GPUs.
    command += [
        "--gpu-memory-utilization",
        str(SERVER_VLLM_SHARE if gpu_util is None else gpu_util),
    ]
    where = "a GPU of its own" if plain else f"GPU {card}"
    print(
        f"Starting the vLLM server that writes the model's answers, on {where}; it loads "
        f"{repo} first.",
        flush=True,
    )
    with log.open("a+b") if log is not None else tempfile.TemporaryFile("w+b") as output:
        server = subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            # Dev mode exposes the weight-transfer routes the trainer pushes its weights into.
            env={**os.environ, "CUDA_VISIBLE_DEVICES": card, "VLLM_SERVER_DEV_MODE": "1"},
        )
        up = interrupted = False
        try:
            _wait_until_up(server, output, log)
            up = True
            print(
                "The vLLM server is up on a GPU of its own; training on the others."
                if plain
                else f"vLLM server is up at {VLLM_URL} on GPU {card}; training on the others.",
                flush=True,
            )
            yield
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
    server: subprocess.Popen, output: IO[bytes], log: Path | None = None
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
        if _healthy():
            return
        time.sleep(2)


def _refuse_taken_port() -> None:
    """Refused when a server already answers at :data:`VLLM_URL`: ours could not bind the port,
    and the health check would pass on that one instead."""
    if _healthy():
        raise ActuatorRefusal(
            f"A server already answers at {VLLM_URL}, where the vLLM server this run starts "
            f"listens (TRL's default port). Stop it (an earlier run's server, or one started by "
            f"hand) and run again. Nothing was trained."
        )


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{VLLM_URL}/health", timeout=5) as response:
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


def _stop(process: subprocess.Popen, *, timeout: float, saying: str | None = None) -> None:
    """Terminate ``process`` if it still runs, print ``saying`` (that it is stopping), wait up to
    ``timeout`` seconds, then kill it. A Ctrl-C raised here while it waits kills it at once (one
    in this terminal's process group, whose own children received that Ctrl-C too)."""
    try:
        if process.poll() is not None:
            return
        process.terminate()
        if saying:
            print(saying, flush=True)
        process.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    except KeyboardInterrupt:
        process.kill()
        process.wait()
        raise
    process.kill()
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
