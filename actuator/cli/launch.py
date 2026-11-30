"""How ``actuator run`` (and ``train``, which ends in it) trains: always in a process of its own,
the training stage, which exits before the final measurement. This process, the stock CLI process,
never trains and never imports unsloth (:func:`relaunch`): the pre-spend checks, the run
directory's claim, the reference measurement (``flows.measure_reference``, which downloads first),
the training stage as a child under ``flows.TRAINING_STAGE_ENV``, then ``flows.after_training``.
The training stage is one of:

- One process: ``python -m actuator.cli run``, seeing one GPU (:func:`pin_one_card`), so
  transformers does not spread it over every visible card with DataParallel.
- ``training.engine: unsloth``: a process whose first import is ``unsloth``
  (:data:`UNSLOTH_FIRST`), which applies its patches to ``trl``, ``transformers`` and ``peft``
  only when it is imported before them (unsloth 2026.10.8),
  with ``UNSLOTH_VLLM_STANDBY=1`` set before it when the recipe asks for GRPO Standby
  (``adapters/trl/unsloth.standby``).
- ``--gpus N`` above 1: ``accelerate launch`` with TRL's own packaged configs, DDP
  (``multi_gpu.yaml``) when the model's training memory fits the smallest GPU it uses, FSDP2
  (``fsdp2.yaml``) when it does not or when ``--fsdp-offload`` asks for its parameters in CPU
  memory (accelerate's ``--fsdp_offload_params``). accelerate and the trainers run the
  distributed job; ``flows.run_recipe`` runs under such a launch (``HANDLED_LAUNCHES``), and its
  refusals stay the authority on what a launch may train. The unsloth engine runs under DDP
  only, each process starting with ``unsloth`` (accelerate's ``--no_python`` runs this
  interpreter on :data:`UNSLOTH_FIRST`), as Unsloth documents ``torchrun --nproc_per_node=N``;
  FSDP2 runs on the actuator and trl engines.

GRPO, or on-policy distillation, with ``training.vllm_mode: server`` (or GRPO with ``async``,
which generates the next batch from the same server while the current one trains) runs vLLM's
server (of the model being trained, which writes the answers) around the training stage only,
started as TRL 1.14.2 documents it (``trl vllm-serve`` is deprecated and only runs the same
command), on the last visible GPU, on this computer's loopback address at TRL's default port, and
the training on ``--gpus`` of the others; the server is stopped when the stage ends, however it
ends, and before the final measurement.

The checks a one-process run makes before it spends anything are made here first, so their
refusals exit 2 from this process, and so are those that need the GPUs the run uses: each GPU's
share of the training (:func:`_check_fit`: a line where a declared value may not fit, a refusal
only where no batch can), and a model the GPUs and this computer's memory together cannot hold
whole where the run must (:func:`_refuse_whole_loads`). A
training stage that refuses writes its sentence to
``<run>/refused.txt`` (``flows.REFUSED_FILE``); after a failed ``accelerate launch`` this process
prints it and exits 2, since the launch only says that a process failed. Under
:func:`stops_on_sigterm` (``actuator run``, and ``train``, which ends in it), a SIGTERM to this
process stops what it started too (the training stage, and a launch's workers, which torch
elastic's agent stops on SIGTERM; the vLLM server; the measurement and mlx children, which their
callers kill when this process is interrupted) and then ends this process as SIGTERM would have,
so a caller reads the signal (the Job API's cancel).

Without ``-v`` this process prints the short account and connects no other program to the terminal:
the programs the run starts (the training stage, with what it starts that shares its output, a
launch's processes and vLLM; a server-mode vLLM server; the processes that measure the original and
the trained model and merge an adapter) write their output to one file in the run folder,
:data:`TRAINING_LOG`; what the libraries in this process write while it downloads, measures and
exports goes there too (:func:`writes_to`); the progress is this process's own (``live.progress``,
read from the rows training writes); and a program that ends badly shows that file's last lines,
its path and one sentence (:func:`_crashed`). ``-v`` connects the training stage to the terminal
instead. What Ctrl-C stops, and in what time, is :func:`_call`'s.

No supervisor: ``subprocess`` and ``try``/``finally``. Nothing here imports torch, accelerate or
trl itself (``actuator/cli`` is base tier, ``tests/test_import_purity.py``); the pre-spend checks
ask the adapters, lazily. The GPUs are the ones ``recipes.hardware.detect`` reads from
``nvidia-smi`` (as accelerate counts them where it must not initialize CUDA,
``accelerate/utils/environment.py:166-181``, 1.14.0), and TRL's configs are found on disk.
"""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from actuator.cli._render import labelled, render_refusal
from actuator.errors import ActuatorRefusal

__all__ = [
    "CHECKPOINTS_DIR",
    "COMPLETIONS_FILE",
    "STOP_FILE",
    "TRAINING_LOG",
    "UNSLOTH_FIRST",
    "VLLM_URL",
    "LoggedRefusal",
    "check",
    "check_gpus",
    "inside_launch",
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
        "train here; nothing was trained and this run's verdict is unknown. Repair the install "
        "(from the folder you cloned, run sh scripts/install.sh --source . --with-unsloth, giving "
        "it a new folder with --dir or deleting actuator-env first), or train on Actuator's own "
        "engine (training.engine: actuator).",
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
    from actuator.recipes.schema import HARBOR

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


def trains_to_end(run_dir: str | Path) -> bool:
    """Whether the run in ``run_dir`` trains on the mlx engine, which never reads
    :data:`STOP_FILE` (every other engine does, ``progress.StopFileCallback``), so it
    trains to its end: its ``recipe.yaml``, which ``actuator train`` writes there and ``actuator
    resume`` reads, names ``training.engine: mlx``. The web app offers no stop and keep for such
    a run."""
    import yaml

    from actuator.recipes.train import RECIPE_FILENAME

    written = Path(run_dir) / RECIPE_FILENAME
    if not written.is_file():
        return False
    document = yaml.safe_load(written.read_text(encoding="utf-8")) or {}
    return (document.get("training") or {}).get("engine") == "mlx"


def request_stop(run_dir: str | Path) -> Path:
    """Ask the run training in ``run_dir`` to stop and keep its model (``actuator stop``, and the
    web app's Stop and keep): write :data:`STOP_FILE` there and return its path. The training
    looks for it every second and stops at the end of the first step that ends once it has seen
    it (``adapters/trl/progress.STOP_POLL_SECONDS``), saves the model and judges it as a finished
    run is judged, so the run ends with a receipt. Refused when ``run_dir`` is not a directory,
    when the run has already ended (its receipt is written, or the refusal that ended it,
    ``flows.REFUSED_FILE``), or when it trains on the mlx engine (:func:`trains_to_end`):
    nothing would read the file."""
    from actuator.recipes.flows import REFUSED_FILE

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
        raise ActuatorRefusal(
            f"The run in {run} trains on the mlx engine, which cannot stop early: stop and keep "
            f"works on every other engine. This run trains to its end and is then "
            f"judged; `actuator explain {run} --plain` says how it did once it ends. Nothing was "
            f"stopped."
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


def check(
    recipe: Any, gpus: int | None, *, fsdp_offload: bool = False
) -> list[tuple[str, int | None]]:
    """Refuse a launch this machine cannot make, before anything is spent, and return the GPUs
    it uses (none listed: the run is one process, as it is). ``training.vllm_mode: async`` trains
    in one process beside the server's card, so it is refused with ``--gpus`` above 1."""
    check_gpus(gpus, fsdp_offload=fsdp_offload)
    count = 1 if gpus is None else gpus
    _refuse_vllm(recipe)
    server = _serves(recipe)
    if server and count > 1 and recipe.trainer_settings.vllm_mode == "async":
        # The trainer refuses any distributed launch (TRL's generation runs collectives a
        # background thread cannot share, async_grpo.PrefetchGRPOTrainer), only once it is built.
        raise ActuatorRefusal(
            f"--gpus {count}: training.vllm_mode: async generates the next batch in the "
            f"background of one training process, which a launch on several GPUs cannot share. "
            f"Use --gpus 1, which trains on one GPU and serves vLLM from another, or vllm_mode: "
            f"server to train on several. Nothing was run."
        )
    if count == 1 and not server:
        return []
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


def relaunch(args: Any, recipe: Any) -> int:
    """Run ``args`` (an ``actuator run``) as the parent of its training stage, and return the
    run's exit code. This process never trains and never imports
    unsloth: it makes the pre-spend checks, claims the run directory, measures the reference
    (``flows.measure_reference``, which downloads first), starts the training stage as a child
    with ``flows.TRAINING_STAGE_ENV`` set to the run directory, waits for it, and then runs
    ``flows.after_training`` (the final measurement, the gate, the export, the receipt).

    A training process that stays alive cannot reliably give the card back (Unsloth 2026.10.8's
    trainer keeps a reference to the model), so the stage exits before the final measurement, as
    Axolotl's train, merge-lora and evaluate are separate commands and TRL's ``sft.py`` trains,
    saves and exits.

    Without ``-v`` its lines are the short account's (``_main._cmd_run``): what it decided, in
    plain words, a line for the original model that ends once its scores are in, the progress,
    and a line for the trained model, each printed once nothing can refuse before that work; the
    libraries' output and every program's the run starts go to :data:`TRAINING_LOG` (the module
    doc). ``-v`` prints every line with its detail, and connects the training stage to the
    terminal. ``args.claimed`` is set to the run directory once it is claimed, for the lines Ctrl-C
    prints (``_main._stopped``). Once the training stage has started, however this ends, the
    scored export it may have written (``flows.SCORED_EXPORT``) does not outlive a run that wrote
    no receipt (:func:`_discard_scored`): the final stages promote it, or keep it where the gate
    blocked the export and the receipt names it (``flows.export_stage``).

    A run that plays a container task set runs in its task folder (:func:`task_folder`): the
    task containers the training stage left are removed once it has ended, and those a
    measurement left once it has ended (``flows.run_measurement``), however each ended
    (:func:`after_playing`); after a SIGKILL of this process they are removed only under the Job
    API, once the job's process has ended (:data:`TASKS_PARENT_ENV`)."""
    with task_folder(recipe):
        return _relaunch(args, recipe)


def _relaunch(args: Any, recipe: Any) -> int:
    """:func:`relaunch`, inside the run's task folder."""
    from actuator.audit.receipt import RECEIPT_FILENAME
    from actuator.cli._main import EXIT_OK
    from actuator.cli.live import progress
    from actuator.recipes import flows

    plain = not getattr(args, "verbose", False)
    gpus = getattr(args, "gpus", None)
    gpus = 1 if gpus is None else gpus  # `check` refuses fewer than 1
    offload = bool(getattr(args, "fsdp_offload", False))
    server = _serves(recipe)
    if gpus == 1 and not server:
        # Before `check`, whose vLLM check may be the first to start CUDA.
        pinned = pin_one_card(plain=plain)
        if pinned:
            print(pinned, flush=True)
    # The checks read the model's config and tokenizer, which a first run downloads. They come
    # before the run directory is claimed (`claim_run_dir`, below), which may yet refuse an
    # `actuator run`'s folder, so what the libraries print meanwhile is not kept.
    with writes_to(Path(os.devnull) if plain else None):
        cards = check(recipe, gpus, fsdp_offload=offload)
        _refuse_before_spending(recipe, args)  # before processes or a server are started
    if server:
        # A taken port is a pre-spend fact of every server-mode launch: refused here, before the
        # parent's first download, `measure_reference`'s.
        _refuse_taken_port()
    train_on = (cards[:-1] if server else cards)[:gpus]  # exactly --gpus to train on
    if len(train_on) < len(cards):
        # This process, and all it starts, sees only the cards the run trains on (the vLLM
        # server is given its own below), so the reference measured here, the training and the
        # final measurement run on one list of cards, not CUDA's first ones.
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(card for card, _ in train_on)
    # The run's own claim, made here so that a directory holding an earlier record is refused
    # at once (an old hand-off, `TRAINED_FILE`, is one of `RUN_ARTIFACTS`), and a refusal found
    # after the training stage is this run's: an old `REFUSED_FILE`, which is no record, goes.
    run_dir = flows.claim_run_dir(
        Path(args.out or recipe.report), new_run_id=getattr(args, "new_run_id", None)
    )
    args.claimed = run_dir
    (run_dir / flows.REFUSED_FILE).unlink(missing_ok=True)
    log = run_dir / TRAINING_LOG if plain else None
    config = (
        _accelerate_config(recipe, train_on, offload=offload, plain=plain) if gpus > 1 else None
    )
    # Before the download: each GPU's share of the training (a line, or a refusal where no batch
    # can fit), then the measurements' whole load and the host's.
    check_before_download(recipe, cards, gpus, offload=offload)
    # The one-process step before the training stage (Axolotl's preprocess-before-launch rule,
    # docs/getting-started.qmd:147-155): the download, then the reference measured into its
    # cache at the report root (again, once, under --no-cache, which is not passed on). The
    # training stage and `after_training` read it there; under --gpus N the writer rank starts
    # with its peers rather than measuring while they wait. In server mode this
    # is before the vLLM server starts, which would otherwise fetch the model itself.
    # Its scores may be read from the cache: on a terminal the line then ends saying they were
    # measured before, not " done" as after a measurement; the account at the run's end says where
    # they came from and how to measure them again.
    doing = "getting its scores first, to compare yours against (downloading it if needed) ..."
    try:
        with saying(labelled("Original", [doing])[0] if plain else None, log) as ending:
            recipe = flows.measure_reference(
                recipe,
                Path(args.out or recipe.report),
                use_cache=not getattr(args, "no_cache", False),
                verbose=bool(getattr(args, "verbose", False)),  # its download: and baseline: lines
                log=log,
            )
            if flows.reference_was_cached():
                ending[0] = " already measured"
    except flows.ChildFailed as failed:  # its output is in the log (only without -v)
        return _crashed(failed.log, failed.ended)
    argv = _run_argv(args, recipe)
    unsloth = recipe.trainer_settings.engine == "unsloth"
    if gpus > 1:
        command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes"]
        command += [str(gpus), "--config_file", str(config)]
        if recipe.trainer_settings.dtype is not None:
            # A declared dtype lane trains without autocast (bf16 and fp16 off); TRL's configs
            # say `mixed_precision: bf16`, which accelerate exports and transformers adopts when
            # both are off (accelerate 1.14.0 utils/launch.py:284; transformers 5.15.0
            # training_args.py:1568-1572). The command line's value wins over the config's
            # (commands/launch.py:1281-1287).
            command += ["--mixed_precision", "no"]
        if offload:
            # A typed flag wins over the config's `fsdp_offload_params: false` (accelerate 1.14.0
            # commands/utils.py:33-37 records it, commands/launch.py:1263-1270 keeps it), and
            # reaches the FSDP2 plugin as FSDP_OFFLOAD_PARAMS (utils/launch.py:316).
            command += ["--fsdp_offload_params", "true"]
        if unsloth:
            # Each process's first import is unsloth: accelerate runs this interpreter on
            # UNSLOTH_FIRST (`--no_python`: the script is the program, its arguments follow;
            # accelerate 1.14.0 commands/launch.py:356-360, torch 2.13
            # distributed/run.py:944-967).
            command += ["--no_python", sys.executable, "-c", UNSLOTH_FIRST, *argv]
        else:
            command += ["-m", "actuator.cli", *argv]
    elif unsloth:
        command = [sys.executable, "-c", UNSLOTH_FIRST, *argv]
    else:
        command = [sys.executable, "-m", "actuator.cli", *argv]
    env = {
        **os.environ,
        flows.TRAINING_STAGE_ENV: str(run_dir),
        flows.ORIGINAL_SOURCES_ENV: json.dumps(recipe.original_sources, sort_keys=True),
        **playing(),  # a container task set's run: its task folder (task_folder)
    }
    if log is not None:
        # Python holds a file's output in a buffer until it fills: the log is written as it
        # goes, so a crash's last lines are in it (as the Job API runs its jobs); a value the
        # user set stands.
        env.setdefault("PYTHONUNBUFFERED", "1")
    if unsloth:
        from actuator.adapters.trl.unsloth import standby

        if standby(recipe):
            # Unsloth reads it as it is first imported, which is the child's first line (GRPO
            # Standby: vLLM and training share the GPU's memory in turn); a value the user set
            # stands.
            env.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    if server:
        env[SERVER_ENV] = VLLM_URL
        # TRL gives vLLM this process's address for the weight-sync rendezvous
        # (vllm_client.py:719, vLLM's get_ip); loopback, as the server is bound.
        env["VLLM_HOST_IP"] = VLLM_HOST
    # The vLLM server around the training stage only, and the progress around the stage itself,
    # so its row ends before the server's or the stage's own last word, or Ctrl-C's.
    around = _vllm_server(recipe, cards[-1][0], plain=plain, log=log) if server else None
    shown = progress(
        run_dir / flows.PROGRESS_FILE, out=sys.stdout, tty=sys.stdout.isatty(), plain=plain
    )
    stopping = "the training ..." if gpus == 1 else (
        f"the training on {gpus} GPUs; this can take up to a minute ..."
    )
    try:
        try:
            with around or contextlib.nullcontext():
                code = _call(
                    command,
                    env=env,
                    log=log,
                    alone=gpus > 1,
                    showing=shown,
                    stopping=labelled("Stopping", [stopping])[0],
                )
                # The stage's own last lines, read before a vLLM server's shutdown lines join the
                # file.
                tail = _last_lines(log) if log is not None and code != 0 else None
        finally:
            after_playing()  # the stage has ended, however it ended (_call)
        code = _exit_code(code, run_dir, gpus, log, tail=tail, args=args)
        if code != EXIT_OK:
            return code
        if plain:
            print("Measuring your model the same way ...", flush=True)
        try:
            with writes_to(log):
                return flows.after_training(recipe, run_dir, args, log=log)
        except flows.ChildFailed as failed:  # its output is in the log (only without -v)
            return _crashed(failed.log, failed.ended)
    finally:
        # The trained model's scored bytes, left where nothing will read them: by a stage a
        # signal ended before its own handlers ran, or by this process ending between the stage
        # and the final stages. After those stages, which end with the receipt, they are
        # promoted, or kept where the gate blocked the export (flows.export_stage).
        if not (run_dir / RECEIPT_FILENAME).is_file():
            _discard_scored(run_dir / flows.SCORED_EXPORT)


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


def pin_one_card(*, plain: bool = False) -> str | None:
    """One process trains on one GPU: on a machine with several visible, the first of them
    (``CUDA_VISIBLE_DEVICES``'s first entry when it is set) becomes the only one this process
    and its children see, before CUDA starts here. Otherwise transformers wraps the model in
    ``nn.DataParallel`` over every visible card and multiplies the batch by their number
    (5.15.0 ``training_args.py:1778``, ``:1898-1904``; ``trainer.py:2459-2465``) while the
    receipt records one process; Unsloth 2026.10.8 forces one card for the same reason.
    Inside a launch the launcher chose the cards. Returns the line
    that says so (``plain``: without the card's id), or ``None`` when nothing changed."""
    if inside_launch():
        return None
    cards = visible_gpus()
    if len(cards) < 2 or os.environ.get("CUDA_VISIBLE_DEVICES") == cards[0][0]:
        return None  # one card, or pinned already (``detect`` is read once per process)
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
    """The checks a one-process ``run`` makes before it measures anything
    (``flows.run_recipe``), made in the process that launches, so that their refusals exit 2
    from it rather than inside ``accelerate launch``, whose exit says only that a process
    failed: the document's own (``validate_document``: compile, ``refuse_before_spending``, the
    packs' bytes), the ``--qualify-every`` request's, and what this machine lacks: the engine's
    own check (``flows.refuse_unavailable_engine``, the mlx engine's machine and model), asked
    before the parent downloads and measures, and the appliance's
    ``refuse_unavailable``, asked through the adapter, as ``train`` asks it. The
    launch's own refusals (``flows._writes_the_record``) need the launched processes' state and
    stay with them; they reach this process through ``flows.REFUSED_FILE``. The document's checks
    count the processes this launch starts (``--gpus``; GRPO's group rule), since
    ``WORLD_SIZE`` is unset here."""
    from actuator.recipes.flows import (
        refuse_sampling_request,
        refuse_unavailable_engine,
        validate_document,
    )

    gpus = getattr(args, "gpus", None) or 1
    # Its report is the contract's; `run` reads it there.
    compiled, _ = validate_document(recipe, processes=gpus)
    refuse_sampling_request(compiled, getattr(args, "qualify_every", None))
    refuse_unavailable_engine(recipe)  # before the early returns: the mlx engine needs no torch
    if recipe.transform.backend != "trl":
        return
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return  # nothing here can train it; `_accelerate_config` says what to install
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
    """Whether this process is a training stage a launcher started: the child :func:`relaunch`
    starts (``flows.TRAINING_STAGE_ENV``; a server-mode run's also carries :data:`SERVER_ENV`),
    or a rank of ``accelerate launch`` (``RANK``). The launching process checked for it."""
    from actuator.recipes.flows import TRAINING_STAGE_ENV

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
    """``args`` as the ``actuator run`` command line the training stage runs: the recipe and
    every option ``run`` reads but ``--gpus`` and ``--live``, which this launch has handled, and
    ``--no-cache``, which this process honoured when it measured the reference."""
    argv = ["run", str(args.recipe), "--out", str(args.out or recipe.report)]
    if getattr(args, "new_run_id", None):
        argv += ["--new-run-id", args.new_run_id]
    if getattr(args, "qualify_every", None) is not None:
        argv += ["--qualify-every", str(args.qualify_every)]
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
        raise ActuatorRefusal(
            "--gpus needs the trl extra (accelerate and TRL's launch configs): pip install "
            "'actuator[trl,cuda]'. Nothing was run."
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
    if name == "fsdp2" and recipe.trainer_settings.engine == "unsloth":
        raise ActuatorRefusal(
            f"On {count} GPUs, {line}, and the unsloth engine (training.engine: unsloth) trains "
            f"with the whole model on each GPU (DDP); sharing it (FSDP2) runs on the actuator and "
            f"trl engines. Train on Actuator's own engine (training.engine: actuator), or a "
            f"smaller model. Nothing was run."
        )
    if plain:
        print(f"Training on {count} GPUs: {line}.", flush=True)
    else:
        print(f"Training on {count} GPUs with {engine} (TRL's {name}.yaml): {line}.", flush=True)
    return configs / f"{name}.yaml"


def check_before_download(
    recipe: Any, cards: list[tuple[str, int | None]], gpus: int, *, offload: bool
) -> None:
    """The checks a run makes before its download, on the GPUs it trains on: of ``cards``
    (:func:`check`'s list) the first ``gpus``, less the vLLM server's card, the last; with none
    listed, the one card this process sees. Each GPU's share of the training (:func:`_check_fit`:
    a line, or a refusal where no batch can fit), then the measurements' whole load and the
    host's (:func:`_refuse_whole_loads`), sharded on the route the launch takes, FSDP2 under
    ``--fsdp-offload`` or where the training does not fit one GPU (:func:`_accelerate_config`'s
    rule). The launch calls it, and so does ``actuator train --dry-run --json`` for its preview,
    so the preview's ``refused`` is the refusal the run gives before its download, from the one
    check on the same cards."""
    train_on = (cards[:-1] if _serves(recipe) else cards)[:gpus]
    used = train_on or visible_gpus()[:1]  # one process: the card `pin_one_card` left it
    sharded = gpus > 1 and (offload or _shared_or_whole(recipe, train_on)[0] == "fsdp2")
    _check_fit(recipe, used, offload=offload)
    _refuse_whole_loads(
        recipe, used, sharded=sharded, offload=offload, quantization=recipe.quantization
    )


def _shared_or_whole(recipe: Any, cards: list[tuple[str, int | None]]) -> tuple[str, str]:
    """``(TRL's config name, the reason)`` from the memory estimate, the route of
    ``memory.share``: DDP (``multi_gpu``) when the training term fits the smallest GPU, FSDP2 when
    it does not, DDP when either number is unavailable; under FSDP2 the reason adds each GPU's
    share. Where the estimate has no activation term (a layer it does not inventory), the
    training with no activations decides it, and the reason says so."""
    from actuator.recipes import memory

    sizes = [size for _, size in cards]
    smallest = min(sizes) if sizes and None not in sizes else None
    try:
        need = memory.estimate(memory.read_config(recipe.model), memory.settings_of(recipe))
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


def _check_fit(recipe: Any, cards: list[tuple[str, int | None]], *, offload: bool) -> None:
    """Before the download, each GPU's share of the training (``memory.share``, the one figure
    ``hardware.fits`` reads) against the smallest of ``cards``, the
    GPUs the run trains on, less a colocated vLLM's share (``hardware.colocated_share``, as
    ``hardware.fits`` sets it aside). Within it, nothing is said. Above it, a value
    the user declared (``actuator run``'s recipe, or one typed to ``train``; what ``train`` chose,
    it fitted already) runs as declared after one line: the share and the card, the per-device
    batch and accumulation that keep the rows per optimizer step and fit (``memory.fit_batch``),
    as flags to paste, the ``--low-memory`` share, and ``--fsdp-offload`` by name; Unsloth Studio's
    rule for a choice the user made, which warns that the model may not fit and proceeds.
    Refused, exit 2, only where no batch can fit: the share with no activations
    (``Share.floor``) above the card, the least a step needs, as :func:`_refuse_whole_loads`
    refuses on the least a write needs. The refusal names ``--low-memory``, ``--fsdp-offload`` or
    more GPUs only where the run each leads to on this machine passes this rule and
    :func:`_refuse_whole_loads` (:func:`_admitted`). No line prints a figure for ``--fsdp-offload``:
    not these lines where it is named, nor these lines or the route line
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
    proceeds as written. Nothing to check against
    without the GPUs' memory, on a declared non-CUDA device, or off the TRL backend."""
    from actuator.recipes import hardware, memory

    sizes = [size for _, size in cards]
    settings = recipe.trainer_settings
    if (
        recipe.transform.backend != "trl"
        or not sizes
        or None in sizes
        or settings.device not in (None, "cuda")
    ):
        return
    processes, card = len(sizes), min(sizes)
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
        config = memory.read_config(recipe.model)
        s = memory.as_loaded(config, memory.settings_of(recipe))
        # The estimate raises Unavailable only from the model's config and its count, which this
        # first call reads; the later calls, on the same config, cannot.
        e = memory.estimate(config, s)
    except memory.Unavailable as why:
        if processes == 1:
            print(
                f"No memory check before the download: no memory estimate ({why}); the run "
                f"proceeds as written.",
                flush=True,
            )
        return
    here = memory.share(e, processes, card, offload=offload)
    if here.need is not None and here.need <= room:
        return
    gib = memory.GIB
    smallest = "the GPU's" if processes == 1 else "the smallest GPU's"
    against = f"{smallest} {card / gib:.1f} GiB" + (
        f" less the {vllm:g} of it {whose}" if vllm else ""
    )
    low = (
        memory.share(
            memory.estimate(config, memory.low_memory(s)), processes, card, offload=offload
        )
        if memory.low_keys(s)
        else None
    )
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
        if low and low.floor <= room and _admitted(recipe, cards, low, offload, lowered):
            named.append(f"--low-memory{at(low.floor, ' needs at least ')}")
        if off and off.floor <= room and _admitted(recipe, cards, off, True, quantized):
            named.append("--fsdp-offload keeps the parameters in CPU memory")
        # Every GPU this machine lets the run train on (`visible_gpus` reads them once, before
        # the launch narrows them), less the vLLM server's.
        every = visible_gpus()[: -1 if _serves(recipe) else None]
        wide = [size for _, size in every]
        if not offload and len(every) > processes and None not in wide:
            more = memory.share(e, len(every), min(wide))
            if more.floor <= int(min(wide) * (1 - vllm)) and _admitted(
                recipe, every, more, False, quantized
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
        raise ActuatorRefusal(
            f"By the memory estimate, training takes{at(here.floor, ' at least ')} "
            f"{here.where} before any batch is counted ({held}), more than {against}, so no "
            f"per-device batch fits and the run would fail after the download. {remedies}. "
            f"Nothing was run.",
            code="out_of_memory",
            # The figures the sentence prints (none under --fsdp-offload, `at`).
            facts={"device": "cuda", "gpu_gib": round(card / gib, 1)}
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
            print(
                f"The memory estimate counts no activations for this model's layers, so whether "
                f"{s.batch} {'example at a time fits' if s.batch == 1 else 'examples at a time fit'} "
                f"{here.where} is found when training starts{rung}. Proceeding as written.",
                flush=True,
            )
        return
    steps = settings.gradient_accumulation_steps or 1
    rows = s.batch * steps * processes
    if not memory.refittable(s.kind, recipe.trainer_args):
        pair = (
            "the per-device batch is not lowered here: trainer_args.steps_per_generation fixes "
            "GRPO's generation batch to it"
        )
    elif (found := memory.fit_batch(config, s, processes, card, room, offload=offload)) is None:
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
    print(
        f"By the memory estimate, training needs{at(here.need, ' about ')} {here.where} "
        f"({memory.basis(s)}), more than {against}, so it may run out of GPU memory once training "
        f"starts, after the download and the original model's measurement. {'; '.join(named)}. "
        f"Proceeding as written.",
        flush=True,
    )


def _admitted(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    run: Any,
    offload: bool,
    quantization: str | None,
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
    from actuator.recipes.flows import _scoring_numerics

    settings = recipe.trainer_settings
    try:
        config = memory.read_config(recipe.model)
        # A checkpoint stored in 4 bits loads in 4 bits to train, and dequantized to be measured.
        quantization = quantization or memory.stored_quantization(config)
        device, dtype = _scoring_numerics(recipe)
        loaded = memory.weights(config, dtype=dtype)
        base = settings.dtype or (None if recipe.lora is not None else "float32")
        built = memory.weights(config, dtype=base, quantization=quantization, sharded=sharded)
    except memory.Unavailable:
        return
    measured = loaded + memory.OVERHEAD
    sizes = [size for _, size in cards]
    vllm_lm_eval = (
        recipe.evaluation is not None
        and recipe.evaluation.vllm
        and any(lm_eval_task(entry.probe) is not None for entry in recipe.preserve)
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
    spills = device == "cuda" and bound is not None and measured > bound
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
    args: Any = None,
) -> int:
    """The training stage's exit, under the CLI's contract (``_main.main``): 0, it trained, and
    the parent goes on to ``flows.after_training``. One process returns its own refusal (2, which
    it printed) or crash (3). ``accelerate launch`` exits 1 whenever any process exits otherwise
    than 0 (torch elastic's ``ChildFailedError``, ``accelerate/commands/launch.py:1021-1030``) and
    does not say which process or how; the refusal the writer recorded (``flows.REFUSED_FILE``)
    decides, and without one the verdict is unknown. A stage ended by a signal has no verdict
    (the contract's 3, as ``run --live`` maps it); the training stage writes no receipt, so no
    blocked gate can be read here.

    With ``log`` (no ``-v``), what the stage printed is in that file, not on the terminal: a
    refusal, one process or many, is the sentence the stage recorded, rendered as the stage
    renders one (``_render.render_refusal`` with the recipe's origin map, ``_main._origin_map(args)``:
    each compiled symbol with the recipe key it came from), and any other end is :func:`_crashed`'s,
    with the log's last lines as ``tail`` read them, when given."""
    from actuator.cli._main import EXIT_CRASH, EXIT_REFUSED, _origin_map
    from actuator.recipes.flows import REFUSED_FILE

    if log is not None and code != 0:
        try:
            refused = (run_dir / REFUSED_FILE).read_text(encoding="utf-8").strip()
        except OSError:  # none written: not a refusal
            refused = ""
        if refused:
            for line in render_refusal(ActuatorRefusal(refused), _origin_map(args)):
                print(line, file=sys.stderr)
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
    from actuator.recipes.schema import hub_source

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
    length = recipe.trainer_args.get("vllm_max_model_length")
    command += ["--max-model-len", "-1" if length is None else str(length)]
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
) -> int:
    """``subprocess.call`` of the training stage, with ``showing`` (the progress) while it runs,
    and a stop that leaves none of its processes running. With ``log``, the child's output, and
    everything it starts, is appended to that file instead of reaching this terminal.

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
        with log.open("ab") if log is not None else contextlib.nullcontext() as output:
            child = subprocess.Popen(
                command,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT if output is not None else None,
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
