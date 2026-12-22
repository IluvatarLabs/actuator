"""Subprocess lifecycle, signal handling, task container cleanup, and GPU visibility."""

from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from actuator.adapters.trl.unsloth import REPAIR as UNSLOTH_REPAIR
from actuator.errors import ActuatorRefusal, stalled_collective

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

VLLM_HOST = "127.0.0.1"
VLLM_PORT = 8000
VLLM_URL = f"http://{VLLM_HOST}:{VLLM_PORT}"
STOP_FILE = "stop"
CHECKPOINTS_DIR = "checkpoints"
COMPLETIONS_FILE = "completions.jsonl"
TRAINING_LOG = "training.log"
STOP_GRACE = 60
STOP_AGAIN = 0.2
RECORDER_SIZE = ("TORCH_FR_BUFFER_SIZE", "TORCH_NCCL_TRACE_BUFFER_SIZE")
SERVER_ENV = "ACTUATOR_VLLM_SERVER"
TEACHER_SERVERS_ENV = "ACTUATOR_TEACHER_SERVERS"
RUN_ID_ENV = "ACTUATOR_RUN_ID"
SLEEP_MODE_ENV = "ACTUATOR_VLLM_SLEEP_MODE"
TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"
COMPOSE_FILES_LABEL = "com.docker.compose.project.config_files"
OPENENV_RUN_ENV = "ACTUATOR_RUN_ID"
OPENENV_RUN_LABEL = "actuator.openenv.run"
RUN_ID_LABEL = "actuator.run_id"
_SAFE_DOCKER_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_RUN_ID_MARKER = ".actuator-run-id"
_SAID = 4 << 20

_TASKS: list[Path] = []
_RUN_IDS: list[str] = []
_OPENENV_RUNS: list[str] = []


class LoggedRefusal(ActuatorRefusal):
    """Refusal printed under a failed child's log tail; preserves the run folder and log."""


class _Stopped(BaseException):
    """Raised on SIGTERM so ``finally`` cleanup blocks unwind before re-raising SIGTERM."""


def _raise_stopped(signum: int, frame: object) -> None:
    raise _Stopped(signum)


def _sanitize_run_id(raw: str | None) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]", "-", str(raw or "").strip()).strip("-_")
    return f"run-{secrets.token_hex(8)}" if (not text or not text[0].isalnum()) else text[:64]


def harness_list(recipe: Any) -> tuple[str, ...]:
    transform = getattr(recipe, "transform", None)
    names: list[str] = []
    for raw in (
        getattr(transform, "harnesses", None),
        getattr(transform, "harness", None),
        getattr(recipe, "harness", None),
    ):
        items = (
            [raw]
            if isinstance(raw, str)
            else (list(raw) if isinstance(raw, (list, tuple, set)) else [])
        )
        for entry in items:
            item = str(entry).strip()
            if item and item not in names:
                names.append(item)
    return tuple(names)


def has_harness(recipe: Any) -> bool:
    return bool(harness_list(recipe))


def ensure_persistent_compile_caches() -> dict[str, str]:
    """Pin persistent Inductor/Triton cache directories before ``import torch``."""
    from actuator.adapters.trl.fastpath.compile_cache import ensure_persistent_cache_env

    return ensure_persistent_cache_env(os.environ)


def inside_launch() -> bool:
    from actuator.recipes.pipeline import TRAINING_STAGE_ENV

    return any(name in os.environ for name in (TRAINING_STAGE_ENV, SERVER_ENV, "RANK"))


def visible_gpus() -> list[tuple[str, int | None]]:
    """Return ``[(gpu_uuid, total_bytes_or_none), ...]`` for visible NVIDIA GPUs."""
    from actuator.recipes import hardware

    machine = hardware.detect()
    if machine.kind != "cuda":
        return []
    return [
        (card, None if gib is None else round(gib * 1024**3))
        for card, gib in zip(machine.gpu_ids, machine.card_memory_gib, strict=True)
    ]


def pin_one_card(*, plain: bool = False, apply: bool = True) -> str | None:
    """Pin single-process training to the first visible GPU to avoid implicit DataParallel."""
    if inside_launch():
        return None
    cards = visible_gpus()
    if len(cards) < 2 or os.environ.get("CUDA_VISIBLE_DEVICES") == cards[0][0]:
        return None
    if apply:
        os.environ["CUDA_VISIBLE_DEVICES"] = cards[0][0]
    which = "" if plain else f" ({cards[0][0]})"
    return (
        f"Training on one of the {len(cards)} GPUs visible here{which}; --gpus {len(cards)} "
        "trains on all of them."
    )


def report_dir(args: Any, recipe: Any) -> Path:
    new_run_id = getattr(args, "new_run_id", None)
    if new_run_id is not None:
        if new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id:
            raise ActuatorRefusal(
                (
                    f"--new-run-id {new_run_id!r} must be a single directory name with no "
                    "path separators or parent references."
                )
            )
        return Path(args.out or recipe.report) / new_run_id
    return Path(args.out or recipe.report)


def _mlx_run_kind(run_dir: str | Path) -> str | None:
    import yaml

    try:
        from actuator.recipes.train import RECIPE_FILENAME
    except ImportError:
        RECIPE_FILENAME = "recipe.yaml"
    written = Path(run_dir) / RECIPE_FILENAME
    if not written.is_file():
        return None
    document = yaml.safe_load(written.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict) or (document.get("training") or {}).get("engine") != "mlx":
        return None
    transform = document.get("transform") or {}
    if not isinstance(transform, dict):
        return "sft"
    return str(transform.get("kind") or "sft").strip().lower() or "sft"


def trains_to_end(run_dir: str | Path) -> bool:
    kind = _mlx_run_kind(run_dir)
    return kind is not None and kind != "sft"


def request_stop(run_dir: str | Path) -> Path:
    """Create ``<run_dir>/stop`` so training ends after the current step and keeps its model."""
    from actuator.recipes.pipeline import REFUSED_FILE

    run = Path(run_dir)
    if not run.is_dir():
        raise ActuatorRefusal(
            (
                f"{run} is not a directory. Give the run's directory: the --out given to "
                "`actuator train` or `actuator run` (train prints it as it starts). Nothing "
                "was stopped."
            )
        )
    receipt = run / "receipt.json"
    refused = run / REFUSED_FILE
    if receipt.is_file():
        raise ActuatorRefusal(
            (
                f"The run in {run} has already ended (its receipt is written), so there is "
                f"nothing to stop: `actuator explain {run} --plain` says how it did. Nothing "
                "was stopped."
            )
        )
    if refused.is_file():
        try:
            reason = refused.read_text(encoding="utf-8").strip()
        except OSError:
            reason = ""
        if reason:
            raise ActuatorRefusal(
                (
                    f"The run in {run} has already ended (the refusal that ended it is in "
                    f"{refused}): {reason} Nothing was stopped."
                )
            )
        raise ActuatorRefusal(
            (
                f"The run in {run} has already ended (the refusal that ended it is in "
                f"{refused}), so there is nothing to stop: that file says why. Nothing was "
                "stopped."
            )
        )
    if trains_to_end(run):
        kind = _mlx_run_kind(run) or ""
        what = f"{kind.upper()} on this Mac's engine (mlx)" if kind else "this Mac's engine (mlx)"
        raise ActuatorRefusal(
            (
                f"The run in {run} trains {what}, which cannot be stopped and kept (MLX Stop "
                "and Keep supports SFT and ES runs only): it trains to its end and is then "
                f"judged, and `actuator explain {run} --plain` says how it did once it ends. "
                "Ctrl-C in its window ends it without keeping a model. Nothing was stopped."
            )
        )
    stop = run / STOP_FILE
    stop.touch()
    return stop


def _discard_scored(folder: Path) -> None:
    try:
        if folder.is_dir():
            shutil.rmtree(folder)
    except OSError as exc:
        print(
            (
                f"Could not remove {folder} ({exc.strerror or exc}); it holds no result, so "
                "delete it to free its space."
            ),
            file=sys.stderr,
        )


@contextlib.contextmanager
def task_folder(recipe: Any) -> Iterator[Path | None]:
    """Allocate a scoped temporary task folder and reap Harbor/OpenEnv containers on exit."""
    try:
        from actuator.recipes.schema import HARBOR, OPENENV
    except ImportError:
        HARBOR = "harbor:"
        OPENENV = "openenv:"
    env_spec = str(getattr(getattr(recipe, "transform", None), "environment", None) or "")
    is_harbor = env_spec.startswith(HARBOR) or has_harness(recipe)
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
    try:
        if is_harbor:
            parent = os.environ.get(TASKS_PARENT_ENV)
            if parent:
                Path(parent).mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(prefix="actuator-tasks-", dir=parent or None))
            _TASKS.append(folder)
            run_id = _sanitize_run_id(
                os.environ.get(RUN_ID_ENV) or getattr(getattr(recipe, "run", None), "id", None)
            )
            _RUN_IDS.append(run_id)
            marker = folder / _RUN_ID_MARKER
            with contextlib.suppress(OSError):
                marker.write_text(run_id + "\n", encoding="utf-8")
                os.chmod(marker, 0o600)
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


def playing() -> dict[str, str]:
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
    if _TASKS:
        remove_task_containers(_TASKS[-1], run_id=_RUN_IDS[-1] if _RUN_IDS else None)
    if _OPENENV_RUNS:
        remove_openenv_containers(_OPENENV_RUNS[-1])
    elif os.environ.get(OPENENV_RUN_ENV):
        remove_openenv_containers(os.environ[OPENENV_RUN_ENV])


def _ended(
    commands: list[list[str]], interrupted: list[BaseException]
) -> list[tuple[int, str, str]]:
    environment = {k: v for k, v in os.environ.items() if k != "COMPOSE_FILE"}
    started: list[subprocess.Popen[str] | OSError] = []
    for cmd in commands:
        try:
            started.append(
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                    env=environment,
                )
            )
        except OSError as exc:
            started.append(exc)
    ended: list[tuple[int, str, str]] = []
    for proc in started:
        if isinstance(proc, OSError):
            ended.append((-1, "", f"did not start: {proc}"))
            continue
        while True:
            try:
                out, err = proc.communicate()
                break
            except (KeyboardInterrupt, _Stopped) as exc:
                interrupted.append(exc)
        lines = err.strip().splitlines()
        said = f"exited {proc.returncode}"
        ended.append((proc.returncode, out, f"{said}: {lines[-1]}" if lines else said))
    return ended


def remove_openenv_containers(run_tag: str) -> None:
    if not run_tag:
        return
    docker = shutil.which("docker")
    if docker is None:
        return
    interrupted: list[BaseException] = []
    ((code, listed, said),) = _ended(
        [[docker, "ps", "-aq", "--filter", f"label={OPENENV_RUN_LABEL}={run_tag}"]], interrupted
    )
    if code != 0:
        print(
            (
                f"actuator: OpenEnv containers for run {run_tag} could not be listed (docker "
                f"ps {said}); docker ps -a lists any that are left."
            ),
            file=sys.stderr,
        )
    else:
        cids = [c.strip() for c in listed.splitlines() if c.strip()]
        if cids:
            ((rm_code, _, rm_said),) = _ended([[docker, "rm", "-f", *cids]], interrupted)
            if rm_code != 0:
                print(
                    (
                        f"actuator: OpenEnv containers for run {run_tag} could not be removed "
                        f"(docker rm -f {rm_said}); docker ps -a lists them."
                    ),
                    file=sys.stderr,
                )
    if interrupted:
        raise interrupted[0]


def _discover_run_labels_and_networks(
    folder: Path | None, explicit_run_id: str | None
) -> tuple[list[str], list[str]]:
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
            for svc in (
                (doc.get("services") or {}).values()
                if isinstance(doc.get("services"), dict)
                else ()
            ):
                if isinstance(svc, dict) and isinstance(svc.get("labels"), dict):
                    cand = str(svc["labels"].get(RUN_ID_LABEL) or "").strip()
                    if cand and _SAFE_DOCKER_IDENT_RE.fullmatch(cand):
                        run_ids.add(cand)
            for net_cfg in (
                (doc.get("networks") or {}).values()
                if isinstance(doc.get("networks"), dict)
                else ()
            ):
                if isinstance(net_cfg, dict):
                    net_name = str(net_cfg.get("name") or "").strip()
                    if net_name and (_SAFE_DOCKER_IDENT_RE.fullmatch(net_name)):
                        networks.add(net_name)
    return sorted(run_ids), sorted(networks)


def _remove_compose_projects(docker: str, folder: Path, interrupted: list[BaseException]) -> None:
    shown = '{{.Label "com.docker.compose.project"}}\t{{.Label "' + COMPOSE_FILES_LABEL + '"}}'
    ((code, listed, said),) = _ended(
        [
            [
                docker,
                "ps",
                "--all",
                "--filter",
                "label=com.docker.compose.project",
                "--format",
                shown,
            ]
        ],
        interrupted,
    )
    if code != 0:
        print(
            (
                f"actuator: the task containers made in {folder} could not be listed (docker "
                f"ps {said}); docker ps -a lists any that are left."
            ),
            file=sys.stderr,
        )
    root = folder.resolve()
    projects = sorted(
        {
            proj
            for proj, _, files in (ln.partition("\t") for ln in listed.splitlines())
            if proj
            and any(Path(name).resolve().is_relative_to(root) for name in files.split(",") if name)
        }
    )
    downs = [
        [
            docker,
            "compose",
            "--project-name",
            p,
            "down",
            "--rmi",
            "local",
            "--volumes",
            "--remove-orphans",
        ]
        for p in projects
    ]
    for project, (dcode, _, dsaid) in zip(projects, _ended(downs, interrupted)):
        if dcode != 0:
            print(
                (
                    f"actuator: the task containers of compose project {project} could not be "
                    f"removed (docker compose down {dsaid}); docker ps -a lists them."
                ),
                file=sys.stderr,
            )


def remove_task_containers(folder: Path | None = None, *, run_id: str | None = None) -> None:
    """Remove Docker Compose projects in ``folder`` and containers/networks labeled with ``actuator.run_id``."""
    docker = shutil.which("docker")
    if docker is None:
        return
    interrupted: list[BaseException] = []
    if folder is not None:
        _remove_compose_projects(docker, folder, interrupted)
    run_ids, candidate_networks = _discover_run_labels_and_networks(folder, run_id)
    if run_ids:
        ps_cmds = [
            [docker, "ps", "--all", "--quiet", "--filter", f"label={RUN_ID_LABEL}={rid}"]
            for rid in run_ids
        ]
        cids: list[str] = []
        for rid, (code, out, said) in zip(run_ids, _ended(ps_cmds, interrupted)):
            if code != 0:
                print(
                    (
                        f"actuator: task containers labelled {RUN_ID_LABEL}={rid} could not "
                        f"be listed (docker ps {said}); docker ps -a lists any that are left."
                    ),
                    file=sys.stderr,
                )
            else:
                cids.extend(c for line in out.splitlines() if (c := line.strip()) and c not in cids)
        if cids:
            ((code, _, said),) = _ended(
                [[docker, "rm", "--force", "--volumes", *cids]], interrupted
            )
            if code != 0:
                print(
                    (
                        f"actuator: task containers ({', '.join(cids[:5])}) could not be "
                        f"removed (docker rm {said}); docker ps -a lists any that are left."
                    ),
                    file=sys.stderr,
                )
        net_cmds = [
            [docker, "network", "ls", "--quiet", "--filter", f"label={RUN_ID_LABEL}={rid}"]
            for rid in run_ids
        ]
        net_cmds += [
            [docker, "network", "ls", "--quiet", "--filter", f"name=^{re.escape(n)}$"]
            for n in candidate_networks
        ]
        nids: list[str] = []
        for code, out, _ in _ended(net_cmds, interrupted):
            if code == 0:
                nids.extend(n for line in out.splitlines() if (n := line.strip()) and n not in nids)
        for nid, (code, _, said) in zip(
            nids, _ended([[docker, "network", "rm", n] for n in nids], interrupted)
        ):
            if code != 0 and "not found" not in said.lower():
                print(
                    (
                        f"actuator: task Docker network {nid} could not be removed (docker "
                        f"network rm {said}); docker network ls lists any that are left."
                    ),
                    file=sys.stderr,
                )
    if interrupted:
        raise interrupted[0]


def _tail(log: IO[bytes], lines: int = 30) -> str:
    log.seek(0)
    return b"".join(collections.deque(log, maxlen=lines)).decode("utf-8", "replace").rstrip()


def _last_lines(log: Path) -> str:
    with log.open("rb") as stream:
        return _tail(stream)


def _show_tail(log: Path, tail: str | None = None) -> None:
    text = _last_lines(log) if tail is None else tail
    print(
        "\n".join([*([text] if text else []), f"(the whole output is in {log})"]), file=sys.stderr
    )


def _crashed(log: Path, what: str, tail: str | None = None) -> int:
    from actuator.cli._main import EXIT_CRASH

    _show_tail(log, tail)
    print(
        f"actuator: {what} (its output is above), so this run's verdict is unknown.",
        file=sys.stderr,
    )
    return EXIT_CRASH


def _stalled(log: Path, since: int) -> str | None:
    try:
        with log.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(since, size - _SAID))
            text = stream.read().decode("utf-8", "replace")
    except OSError:
        return None
    return stalled_collective(text, str(log))


@contextlib.contextmanager
def _passed_through(said: bytearray) -> Iterator[int]:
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
            except OSError:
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
        if not copying.is_alive():
            os.close(reading)


@contextlib.contextmanager
def writes_to(log: Path | None) -> Iterator[None]:
    if log is None:
        yield
        return
    with (
        log.open("a", encoding="utf-8") as stream,
        contextlib.redirect_stdout(stream),
        contextlib.redirect_stderr(stream),
    ):
        yield


@contextlib.contextmanager
def saying(line: str | None, log: Path | None) -> Iterator[list[str]]:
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


@contextlib.contextmanager
def _passes_on(child: subprocess.Popen[Any]) -> Iterator[None]:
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
    process: subprocess.Popen[Any],
    *,
    timeout: float,
    saying: str | None = None,
    process_group: bool = False,
) -> None:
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
        process.kill() if sig == signal.SIGKILL else process.terminate()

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


def _wait_child_loop(
    child: subprocess.Popen[Any],
    pressed: list[int],
    *,
    alone: bool,
    showing: Any,
    stopping: str | None,
) -> None:
    with _passes_on(child) if alone else contextlib.nullcontext():
        with showing or contextlib.nullcontext():
            while not pressed and child.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=0.25)
        if pressed:
            child.send_signal(signal.SIGINT)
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
                _wait_child_loop(child, pressed, alone=alone, showing=showing, stopping=stopping)
            finally:
                _stop(child, timeout=STOP_GRACE)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)
    if pressed:
        raise KeyboardInterrupt
    return child.returncode


@contextlib.contextmanager
def _ensure_sigterm_unwinds() -> Iterator[None]:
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
    previous = signal.signal(signal.SIGTERM, _raise_stopped)
    try:
        yield
    except _Stopped:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
        raise SystemExit(128 + signal.SIGTERM) from None
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


@contextlib.contextmanager
def first_on_sigterm(call: Callable[[], None]) -> Iterator[None]:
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
