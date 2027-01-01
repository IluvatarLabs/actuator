"""Child processes, managed loopback servers, GPU memory queries, and task containers."""

from __future__ import annotations

import codecs
import contextlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from actuator.errors import (
    REFUSAL_FILE,
    ActuatorDefect,
    ActuatorRefusal,
    as_refusal,
    refusal_record,
    write_refusal,
)
from actuator.io.atomic import read_json
from actuator.net.http import LoopbackHTTPClient
from actuator.net.ssrf import is_loopback_host
from actuator.runtime import docker as _docker

logger = logging.getLogger(__name__)
_TEE_BYTES = 4 << 20
_LOG_READ_MAX = 512 << 10
_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
_LAUNCHER = re.compile(
    r"(LOCAL_)?(RANK|WORLD_SIZE)|(GROUP|ROLE|MASTER|TORCHELASTIC|ACCELERATE|FSDP)_"
)
_ROOT_CAUSE_HINT = re.compile(
    r"see root cause above|engine core initialization failed|failed core proc", re.IGNORECASE
)
_TRAILER_START = re.compile(
    r"^\(APIServer pid=\d+\)\s+Traceback|Engine core initialization failed|EngineDeadError|"
    r"See root cause above|torch/distributed/elastic/multiprocessing/api\.py|actuator: INTERNAL ERROR",
    re.IGNORECASE,
)
_CAUSE_LINE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:RuntimeError|ValueError|OSError|ImportError|"
    r"AssertionError|OutOfMemoryError|ModuleNotFoundError|FileNotFoundError):|"
    r"CUDA error|CUDA compiler and CUDA toolkit headers are incompatible|INTERNAL ERROR",
    re.IGNORECASE,
)

CHECKPOINTS_DIR = "checkpoints"
COMPLETIONS_FILE = "completions.jsonl"
TRAINING_LOG = "training.log"
STOP_GRACE = 60
SERVER_ENV = "ACTUATOR_VLLM_SERVER"
TEACHER_SERVERS_ENV = "ACTUATOR_TEACHER_SERVERS"
SLEEP_MODE_ENV = "ACTUATOR_VLLM_SLEEP_MODE"
TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"
RUN_ID_ENV = "ACTUATOR_RUN_ID"
RUN_ID_LABEL = "actuator.run_id"
OPENENV_RUN_LABEL = "actuator.openenv.run"
_RUN_ID_FILE = ".actuator-run-id"
_TASKS: list[Path] = []
_RUN_IDS: list[str] = []


@dataclass
class ManagedServerHandle:
    proc: subprocess.Popen[Any]
    pgid: int | None
    port: int
    host: str
    base_url: str
    cmd: tuple[str, ...]
    label: str = "Managed server"
    log_path: Path | None = None
    log_start: int = 0
    card: str | None = None
    startup_s: float | None = None
    stopped: bool = False

    def __enter__(self) -> ManagedServerHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self.stopped:
            stop_managed_server(self)


def assert_loopback_host(host: str, *, label: str = "Local server") -> str:
    cleaned = str(host or "").strip()
    if not is_loopback_host(cleaned, strict=True):
        raise ActuatorRefusal(
            f"{label} must bind strictly to loopback (127.0.0.1/localhost/::1), refused {host!r}.",
            facts={"host": host},
        )
    return "127.0.0.1" if cleaned.lower() == "localhost" else cleaned


def assert_loopback_url(url: str, *, label: str = "Local server") -> str:
    cleaned = str(url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not is_loopback_host(
        parsed.hostname or "", strict=True
    ):
        raise ActuatorRefusal(
            f"{label} requires a loopback HTTP(S) URL, refused {url!r}.", facts={"url": url}
        )
    return cleaned


def local_url(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def find_free_local_port(host: str = "127.0.0.1") -> int:
    address = assert_loopback_host(host, label="Ephemeral port bind")
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((address, 0))
        return int(sock.getsockname()[1])


def server_health(base_url: str, *, timeout_s: float = 3.0) -> bool:
    try:
        resp = LoopbackHTTPClient(base_url, timeout=timeout_s, max_retries=0).get(
            "/health", raise_for_status=False
        )
        return resp.status == 200
    except ActuatorRefusal:
        return False


def _read_log_lines(log_path: Path | None, *, since: int = 0) -> list[str] | None:
    if log_path is None:
        return None
    try:
        return (
            log_path.read_bytes()[since:][-_LOG_READ_MAX:].decode("utf-8", "replace").splitlines()
        )
    except OSError:
        return None


def tail_log_file(log_path: Path | None, *, lines: int = 40, since: int = 0) -> str:
    found = _read_log_lines(log_path, since=since)
    return "<log unavailable>" if found is None else "\n".join(found[-lines:])


def extract_failure_log(log_path: Path | None, *, lines: int = 40, since: int = 0) -> str:
    """Return root-cause traceback/error lines when log tail ends in 'See root cause above'."""
    all_lines = _read_log_lines(log_path, since=since)
    if all_lines is None:
        return "<log unavailable>"
    tail = all_lines[-lines:]
    if not _ROOT_CAUSE_HINT.search("\n".join(tail)):
        return "\n".join(tail)
    trailer = next(
        (i for i, ln in enumerate(all_lines) if _TRAILER_START.search(ln)), len(all_lines)
    )
    prefix = all_lines[:trailer] if trailer > 0 else all_lines[:-1]
    hits = [i for i, ln in enumerate(prefix) if _CAUSE_LINE.search(ln)]
    if not hits:
        return "\n".join(all_lines[-min(len(all_lines), lines * 3) :])
    tbs = [i for i in hits if "traceback (most recent call last):" in prefix[i].lower()]
    start = tbs[-1] if tbs else max(0, hits[-1] - 3)
    cause = prefix[start : min(len(prefix), max(hits[-1] + 6, start + lines))][-lines:]
    summary = next((ln for ln in reversed(tail) if ln.strip() and _ROOT_CAUSE_HINT.search(ln)), "")
    if summary and summary not in cause:
        cause = [*cause[: max(1, lines - 2)], "---", summary]
    return "\n".join(cause)


def show_tail(log: Path, since: int = 0) -> None:
    print(
        f"{extract_failure_log(log, lines=35, since=since)}\n(the whole output is in {log})",
        file=sys.stderr,
    )


def pgid_alive(pgid: int) -> bool:
    if not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _own_group(proc: subprocess.Popen[Any]) -> int | None:
    if not hasattr(os, "getpgid"):
        return None
    try:
        group = os.getpgid(proc.pid)
    except OSError:
        group = proc.pid if pgid_alive(proc.pid) else None
    return None if group == os.getpgrp() else group


def _signal(proc: subprocess.Popen[Any] | None, pgid: int | None, number: int) -> None:
    same = proc is not None and pgid is not None and _own_group(proc) == pgid
    if pgid is not None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, number)
    if proc is not None and not same:
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(number)


def _wait_exit(proc: subprocess.Popen[Any] | None, pgid: int | None, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while (proc is not None and proc.poll() is None) or (pgid and pgid_alive(pgid)):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def terminate_process_group(
    proc: subprocess.Popen[Any] | None,
    pgid: int | None = None,
    *,
    grace_s: float = 15.0,
    label: str = "Managed server",
    sig: int = signal.SIGTERM,
) -> None:
    if pgid is None and proc is not None:
        pgid = _own_group(proc)
    try:
        _signal(proc, pgid, sig)
        if _wait_exit(proc, pgid, grace_s):
            return
        logger.warning("%s did not exit within %.1fs; sending SIGKILL.", label, grace_s)
        _signal(proc, pgid, _KILL)
        ended = _wait_exit(proc, pgid, 10.0)
    except (KeyboardInterrupt, _Stopped):
        _signal(proc, pgid, _KILL)
        if proc is not None:
            proc.wait()
        raise
    if not ended:
        raise RuntimeError(
            f"{label} process group {pgid} survived SIGKILL; refusing to continue with orphans."
        )


def spawn_managed_server(
    cmd: Sequence[str],
    *,
    port: int,
    host: str = "127.0.0.1",
    env: Mapping[str, str] | None = None,
    cuda_visible_devices: str | None = None,
    cwd: Path | None = None,
    log_path: Path | None = None,
    label: str = "Managed server",
) -> ManagedServerHandle:
    address = assert_loopback_host(host, label=label)
    cards = {} if cuda_visible_devices is None else {"CUDA_VISIBLE_DEVICES": cuda_visible_devices}
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path or os.devnull, "ab") as log:
        start = log.tell()
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=os.environ | cards | dict(env or {}),
            start_new_session=True,
        )
    return ManagedServerHandle(
        proc,
        _own_group(proc),
        port,
        address,
        local_url(address, port),
        tuple(cmd),
        label,
        log_path,
        start,
        cuda_visible_devices,
    )


def wait_managed_ready(
    handle: ManagedServerHandle,
    *,
    timeout_s: float,
    poll_interval_s: float,
    request_timeout_s: float,
    on_poll: Callable[[], None] | None = None,
) -> float:
    began = time.monotonic()
    while True:
        if on_poll is not None:
            on_poll()
        code = handle.proc.poll()
        if code is not None:
            log = extract_failure_log(handle.log_path, since=handle.log_start)
            raise RuntimeError(
                f"{handle.label} exited prematurely with code {code}.\n"
                f"Log tail ({handle.log_path}):\n{log}"
            )
        if server_health(handle.base_url, timeout_s=request_timeout_s):
            handle.startup_s = round(time.monotonic() - began, 3)
            return handle.startup_s
        if time.monotonic() - began >= timeout_s:
            log = extract_failure_log(handle.log_path, since=handle.log_start)
            raise TimeoutError(
                f"{handle.label} did not become healthy at {handle.base_url}/health "
                f"within {timeout_s:.0f}s.\nLog tail ({handle.log_path}):\n{log}"
            )
        time.sleep(poll_interval_s)


def stop_managed_server(handle: ManagedServerHandle, *, grace_s: float = 15.0) -> None:
    handle.stopped = True
    terminate_process_group(handle.proc, handle.pgid, grace_s=grace_s, label=handle.label)


def nvidia_card(card: str | None = None) -> tuple[str, int, int] | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    wanted = (card or "0").split(",")[0].strip().lower().removeprefix("gpu-")
    try:
        told = subprocess.check_output(cmd, stderr=subprocess.PIPE, text=True, timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in told.splitlines():
        with contextlib.suppress(ValueError):
            idx, gid, free, total = (p.strip() for p in line.split(","))
            if wanted in (idx, gid.lower().removeprefix("gpu-")) and float(total) > 0:
                return idx, int(float(free) * 1024**2), int(float(total) * 1024**2)
    return None


def query_gpu_mem_bytes_nvidia_smi(card: str | None = None) -> tuple[int, int] | None:
    found = nvidia_card(card)
    return None if found is None else (found[1], found[2])


@dataclass(frozen=True)
class GroupRun:
    returncode: int
    timed_out: bool
    stopped: bool
    seconds: float


@dataclass(frozen=True)
class Foreground:
    grace_s: float
    stopping: str | None = None
    tee: bytearray | None = None
    waiting: contextlib.AbstractContextManager[Any] | None = None
    keeps: Sequence[int] = ()


def run_group(
    cmd: Sequence[str],
    *,
    timeout: float | None = None,
    on_stop: Callable[[], bool] | None = None,
    stdout: IO[Any] | int | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    grace_s: float = 5.0,
    label: str = "Child process",
    session: bool = True,
    foreground: Foreground | None = None,
) -> GroupRun:
    own = session and os.name == "posix"
    pressed: list[int] = []
    timed_out = False
    stopped = False
    began = time.monotonic()
    deadline = math.inf if timeout is None else began + timeout
    with contextlib.ExitStack() as stack:
        errors = None
        if foreground is not None:
            stack.enter_context(handled(lambda n, _: pressed.append(n), "SIGINT"))
            if foreground.tee is not None:
                errors = stack.enter_context(_stderr_tee(foreground.tee))
        proc = subprocess.Popen(
            [str(p) for p in cmd],
            stdin=subprocess.DEVNULL if foreground is None else None,
            stdout=stdout,
            stderr=errors if stdout is None else subprocess.STDOUT,
            env=env,
            cwd=cwd,
            start_new_session=own,
            pass_fds=foreground.keeps if foreground is not None else (),
        )
        pgid = proc.pid if own else None
        forwarded: int | None = None

        def pass_on(num: int, _f: object) -> None:
            nonlocal forwarded
            forwarded = num
            raise _Stopped(num)

        try:
            with contextlib.ExitStack() as shown:
                if foreground is not None and own:
                    forward = tuple(n for n in ("SIGHUP", "SIGQUIT") if hasattr(signal, n))
                    if forward:
                        shown.enter_context(handled(pass_on, *forward))
                if foreground is not None and foreground.waiting is not None:
                    shown.enter_context(foreground.waiting)
                while proc.poll() is None and not pressed:
                    timed_out = time.monotonic() >= deadline
                    stopped = not timed_out and on_stop is not None and on_stop()
                    if timed_out or stopped:
                        break
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=max(0.0, min(0.25, deadline - time.monotonic())))
                if pressed:
                    proc.send_signal(signal.SIGINT)
            if pressed and foreground is not None and proc.poll() is None:
                if foreground.stopping:
                    print(foreground.stopping, flush=True)
                end_at = time.monotonic() + foreground.grace_s
                while proc.poll() is None:
                    if time.monotonic() > end_at or (len(pressed) > 1 and pgid is None):
                        _signal(proc, pgid, _KILL)
                        proc.wait()
                    time.sleep(0.1)
        finally:
            if proc.poll() is None or (pgid is not None and pgid_alive(pgid)):
                terminate_process_group(
                    proc,
                    pgid,
                    grace_s=grace_s,
                    label=label,
                    sig=forwarded or signal.SIGTERM,
                )
    if pressed:
        raise KeyboardInterrupt
    return GroupRun(proc.wait(), timed_out, stopped, time.monotonic() - began)


def _is_main() -> bool:
    return threading.current_thread() is threading.main_thread()


@contextlib.contextmanager
def handled(handler: Callable[[int, Any], None], *names: str) -> Iterator[None]:
    before: dict[int, Any] = {}
    if _is_main():
        for name in names:
            number = getattr(signal, name)
            kept = signal.getsignal(number)
            if kept is not signal.SIG_IGN:
                before[number] = signal.SIG_DFL if kept is None else kept
                signal.signal(number, handler)
    try:
        yield
    finally:
        for number, kept in before.items():
            signal.signal(number, kept)


@contextlib.contextmanager
def _uninterrupted() -> Iterator[None]:
    held: list[int] = []
    try:
        with handled(lambda n, _: held.append(n), "SIGINT", "SIGTERM"):
            yield
    finally:
        if held:
            signal.raise_signal(held[0])


@contextlib.contextmanager
def stoppable(stop: Callable[[int], None]) -> Iterator[None]:
    asked = False

    def handle(number: int, _frame: Any) -> None:
        nonlocal asked
        if asked:
            raise KeyboardInterrupt
        asked = True
        stop(number)

    with handled(handle, "SIGINT", "SIGTERM"):
        yield


class _Stopped(BaseException):
    pass


def _raise_stopped(signum: int, _frame: object) -> None:
    raise _Stopped(signum)


@contextlib.contextmanager
def stops_on_sigterm() -> Iterator[None]:
    if not _is_main():
        yield
        return
    names = tuple(
        name
        for name in ("SIGTERM", "SIGHUP")
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) is signal.SIG_DFL
    )
    if not names:
        yield
        return
    try:
        with handled(_raise_stopped, *names):
            yield
    except _Stopped as exc:
        signum = exc.args[0] if exc.args else signal.SIGTERM
        os.kill(os.getpid(), signum)
        raise SystemExit(128 + signum) from None


@contextlib.contextmanager
def first_on_sigterm(call: Callable[[], None]) -> Iterator[None]:
    if not _is_main():
        yield
        return
    names = tuple(
        name
        for name in ("SIGTERM", "SIGHUP")
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) is _raise_stopped
    )
    if not names:
        yield
        return
    left = threading.Event()

    def _loop() -> None:
        call()
        while not left.wait(0.2):
            call()

    def _on_sigterm(signum: int, frame: object) -> None:
        try:
            threading.Thread(target=_loop, name="actuator-stop", daemon=True).start()
        finally:
            _raise_stopped(signum, frame)

    try:
        with handled(_on_sigterm, *names):
            yield
    finally:
        left.set()


class ChildFailed(ActuatorDefect):
    def __init__(self, doing: str, code: int, log: Path) -> None:
        self.log = log
        self.ended = f"{doing} stopped (signal {-code})" if code < 0 else f"{doing} failed"
        super().__init__(f"{self.ended}; its output is in {log}")


def run_module(
    module: str,
    *arguments: object,
    doing: str,
    refusal: str = "{doing}: {why}",
    env: Mapping[str, str] | None = None,
    log: Path | None = None,
    shown: bool = False,
    on_line: Callable[[str], None] | None = None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="actuator-child-") as scratch:
        record = Path(scratch) / "refusal.json"
        output = log or Path(scratch) / "output"
        ours = {k: v for k, v in os.environ.items() if not _LAUNCHER.match(k)}
        theirs = {REFUSAL_FILE: str(record), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        sys.stdout.flush()
        sys.stderr.flush()
        with output.open("ab") as kept:
            errors = None if shown else kept
            with subprocess.Popen(
                [sys.executable, "-m", module, *map(str, arguments)],
                stdin=subprocess.DEVNULL,
                stdout=errors if on_line is None else subprocess.PIPE,
                stderr=errors,
                encoding="utf-8",
                errors="replace",
                env={**ours, **(env or {}), **theirs},
            ) as child:
                try:
                    for line in child.stdout or ():
                        on_line(line)
                    child.wait()
                finally:
                    if child.poll() is None:
                        terminate_process_group(child, grace_s=60, label="Child process")
        if child.returncode == 0:
            return
        said = "" if log else output.read_text(encoding="utf-8", errors="replace")
        why = read_json(record)
        if why is None:
            known = as_refusal(RuntimeError(said))
            if known is not None:
                why = refusal_record(known)
    if why is not None:
        raise ActuatorRefusal(
            refusal.format(doing=doing, why=why["message"]),
            code=why["code"],
            facts=why["facts"],
            remedies=tuple(why["remedies"]),
        )
    if log is not None:
        raise ChildFailed(doing, child.returncode, log)
    raise ActuatorDefect(f"{doing}: exited {child.returncode}\n{said[-6000:]}")


def as_module(work: Callable[[], None]) -> None:
    try:
        work()
    except Exception as exc:
        if as_refusal(exc) is None:
            raise
        write_refusal(exc)
        sys.exit(2)


def ask_module(module: str, question: Mapping[str, Any], **how: Any) -> Any:
    with tempfile.TemporaryDirectory(prefix="actuator-asked-") as scratch:
        asked = Path(scratch) / "question.json"
        answer = Path(scratch) / "answer.json"
        asked.write_text(json.dumps(question), encoding="utf-8")
        run_module(module, asked, answer, **how)
        return json.loads(answer.read_text(encoding="utf-8"))


def answer_module(work: Callable[[dict[str, Any]], Any]) -> None:
    as_module(
        lambda: Path(sys.argv[2]).write_text(
            json.dumps(work(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))),
            encoding="utf-8",
        )
    )


@contextlib.contextmanager
def _stderr_tee(said: bytearray) -> Iterator[int]:
    reading, writing = os.pipe()
    text = codecs.getincrementaldecoder("utf-8")("replace")

    def copy() -> None:
        for chunk in iter(lambda: os.read(reading, 1 << 16), b""):
            said.extend(chunk)
            del said[:-_TEE_BYTES]
            with contextlib.suppress(OSError, ValueError):
                sys.stderr.write(text.decode(chunk))
                sys.stderr.flush()

    copying = threading.Thread(target=copy, name="stage-stderr", daemon=True)
    copying.start()
    try:
        yield writing
    finally:
        os.close(writing)
        copying.join(timeout=5)
        if not copying.is_alive():
            os.close(reading)


def inside_launch() -> bool:
    from actuator.recipes.pipeline import TRAINING_STAGE_ENV

    return any(name in os.environ for name in (TRAINING_STAGE_ENV, SERVER_ENV, "RANK"))


def ensure_persistent_compile_caches() -> dict[str, str]:
    from actuator.adapters.trl.fastpath.compile_cache import ensure_persistent_cache_env

    return ensure_persistent_cache_env(os.environ)


def visible_gpus() -> list[tuple[str, int | None]]:
    from actuator.recipes import hardware

    m = hardware.detect()
    if m.kind != "cuda":
        return []
    return [
        (g, None if s is None else round(s * 1024**3))
        for g, s in zip(m.gpu_ids, m.card_memory_gib, strict=True)
    ]


def pin_one_card(*, plain: bool = False, apply: bool = True) -> str | None:
    cards = [] if inside_launch() else visible_gpus()
    if len(cards) < 2 or os.environ.get("CUDA_VISIBLE_DEVICES") == cards[0][0]:
        return None
    if apply:
        os.environ["CUDA_VISIBLE_DEVICES"] = cards[0][0]
    card = "" if plain else f" ({cards[0][0]})"
    return f"Training on one of the {len(cards)} GPUs{card}; pass --gpus {len(cards)} for all."


def _kind_on_mlx(run: Path) -> str | None:
    from actuator.recipes.schema import read_document

    recipe = run / "recipe.yaml"
    with contextlib.suppress(ActuatorRefusal):
        doc = read_document(recipe) if recipe.is_file() else {}
        if (doc.get("training") or {}).get("engine") == "mlx":
            return str((doc.get("transform") or {}).get("kind") or "sft").strip().lower()
    return None


def trains_to_end(run_dir: str | Path) -> bool:
    return _kind_on_mlx(Path(run_dir)) not in (None, "sft")


def request_stop(run_dir: str | Path) -> Path:
    from actuator.recipes.pipeline import REFUSED_FILE, STOP_FILE

    run = Path(run_dir)
    if not run.is_dir():
        raise ActuatorRefusal(
            f"{run} is not a run's directory. Give the --out of `actuator train` or `actuator "
            "run` (train prints it as it starts). Nothing was stopped."
        )
    if (run / "receipt.json").is_file():
        raise ActuatorRefusal(
            f"The run in {run} has already ended: `actuator explain {run} --plain` says how it did."
        )
    refused = run / REFUSED_FILE
    if refused.is_file():
        said = refused.read_text(encoding="utf-8", errors="replace").strip()
        raise ActuatorRefusal(
            f"The run in {run} has already ended (see {refused}): {said} Nothing was stopped."
        )
    kind = _kind_on_mlx(run)
    if kind not in (None, "sft"):
        raise ActuatorRefusal(
            f"The run in {run} trains {kind.upper()} on this Mac's engine (mlx), which cannot stop "
            "early and keep the model (SFT can). Let it end, or press Ctrl-C where it runs to end "
            "it without a model. Nothing was stopped."
        )
    for tried in (*(run / "steps").glob("[!.]*/"), *(run / "steps").glob("[!.]*/resume-*/")):
        if not (tried / "receipt.json").is_file():
            (tried / STOP_FILE).touch()
    stop = run / STOP_FILE
    stop.touch()
    return stop


def discard_folder(folder: Path) -> None:
    try:
        if folder.is_dir():
            shutil.rmtree(folder)
    except OSError as exc:
        print(f"Could not remove {folder} ({exc.strerror or exc}).", file=sys.stderr)


@contextlib.contextmanager
def task_folder(recipe: Any) -> Iterator[Path | None]:
    from actuator.recipes.pipeline import scoped_env

    plays = recipe.transform.environment or ""
    asked = os.environ.get(RUN_ID_ENV)
    if not plays.startswith("harbor:") and not recipe.transform.harnesses:
        patch = (
            {RUN_ID_ENV: f"actuator-{os.getpid()}-{uuid.uuid4().hex[:8]}"}
            if plays.startswith("openenv:") and not asked
            else {}
        )
        with scoped_env(**patch):
            try:
                yield None
            finally:
                after_playing()
        return
    parent = os.environ.get(TASKS_PARENT_ENV)
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="actuator-tasks-", dir=parent or None))
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", (asked or recipe.run.id or "").strip()).strip("-_")
    run_id = cleaned[:64] or f"run-{secrets.token_hex(8)}"
    _TASKS.append(folder)
    _RUN_IDS.append(run_id)
    try:
        (folder / _RUN_ID_FILE).write_text(f"{run_id}\n", encoding="utf-8")
        yield folder
    finally:
        try:
            after_playing()
        finally:
            _TASKS.remove(folder)
            _RUN_IDS.remove(run_id)
            discard_folder(folder)


def playing() -> dict[str, str]:
    extra = {"TMPDIR": str(_TASKS[-1]), **ensure_persistent_compile_caches()} if _TASKS else {}
    if _RUN_IDS:
        extra[RUN_ID_ENV] = _RUN_IDS[-1]
    return extra


def after_playing() -> None:
    if _TASKS:
        remove_task_containers(_TASKS[-1], run_id=_RUN_IDS[-1])
    tag = os.environ.get(RUN_ID_ENV)
    if tag and shutil.which("docker"):
        with _uninterrupted():
            _docker.remove_labelled([f"{OPENENV_RUN_LABEL}={tag}"])


def remove_task_containers(folder: Path | None = None, *, run_id: str | None = None) -> None:
    if shutil.which("docker") is None:
        return
    run_ids = {run_id} if run_id else set()
    if folder is not None:
        for marker in folder.rglob(_RUN_ID_FILE):
            run_ids.add(marker.read_text(encoding="utf-8").strip())
        pat = rf'"{re.escape(RUN_ID_LABEL)}":\s*"([\w.-]+)"'
        for overlay in folder.rglob("actuator-hardening-*.json"):
            run_ids.update(re.findall(pat, overlay.read_text(encoding="utf-8", errors="replace")))
    with _uninterrupted():
        if folder is not None:
            _compose_down(folder.resolve())
        _docker.remove_labelled(f"{RUN_ID_LABEL}={name}" for name in sorted(run_ids))


def _compose_down(folder: Path) -> None:
    label = "com.docker.compose.project"
    fmt = f'{{{{.Label "{label}"}}}}\t{{{{.Label "{label}.config_files"}}}}'
    listed = _docker.docker("ps", "-a", "--filter", f"label={label}", "--format", fmt)
    said = _docker.failure(listed)
    if said:
        print(f"actuator: could not list the containers in {folder} ({said}).", file=sys.stderr)
        return
    projects: set[str] = set()
    for line in listed.stdout.splitlines():
        proj, _, files = line.partition("\t")
        if any(Path(name).resolve().is_relative_to(folder) for name in files.split(",") if name):
            projects.add(proj)

    def down(project: str) -> None:
        res = _docker.docker(
            "compose",
            "-p",
            project,
            "down",
            "--rmi",
            "local",
            "--volumes",
            "--remove-orphans",
            timeout=None,
        )
        err = _docker.failure(res)
        if err:
            print(f"actuator: compose down {project} failed ({err}).", file=sys.stderr)

    with ThreadPoolExecutor() as pool:
        list(pool.map(down, sorted(projects)))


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
        ending = [""]
        raise
    finally:
        if tty:
            print(ending[0], flush=True)
