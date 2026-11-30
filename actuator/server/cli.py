"""``actuator serve`` — the subcommand seam.

``COMMAND``, ``HELP``, ``add_arguments`` and ``run`` are what ``actuator/cli``
registers. Everything heavier than ``argparse`` is imported inside ``run``, so
this module imports on the base install and can be imported from
``actuator/cli/_main.py`` at module scope without an import cycle.

The server's token follows Jupyter Server's layout (``serverapp.py`` v2.21.1, jupyter_core
``paths.py`` v5.9.1). While it runs, a per-user runtime directory on this computer's disk
(:func:`runtime_dir`, created 0700) holds two files only its user can read:
``serve-<pid>.json`` (``url``, ``port``, ``pid``, ``token``, and ``root``, the jobs folder it
serves, as Jupyter's file names its ``root_dir``) for a program, and
``serve-<pid>-open.html``, a page that takes a browser to the server with the token, so the
token is never on a command line or in the process list (Jupyter's ``jpserver-<pid>.json`` and
``jpserver-<pid>-open.html``). Both are removed when the server stops. The start-up message
gives the owning user's terminal the open file and, on one line, the address with the token,
as Jupyter's does ("To access the server, open this file in a browser: … Or copy and paste one
of these URLs: …"), for a browser that cannot open the file. The jobs root (``--root``, by
default ``recipes.hardware.home()``: ``~/Actuator``, or ``ACTUATOR_HOME``) holds the job data
only, wherever it is, a network drive included. A second ``serve`` or ``ui`` on a root a running
server holds starts nothing: it prints that server's address and ``ui`` opens it as a first
start does (:func:`_browse`), the running server found as Jupyter Server finds its own
(``list_running_servers``, a runtime file whose process is alive; v2.21.1
``serverapp.py:3289-3324``).
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

COMMAND = "serve"
HELP = "serve the local Job API and web app (loopback only)"
#: The browser-open page: a refresh to the server's first-visit address (Jupyter Server's
#: ``templates/browser-open.html`` does the same, a one-second refresh and a link).
_OPEN_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="1;url={url}">
<title>Opening Actuator</title>
</head>
<body>
<p>This page takes you to Actuator. If it does not, <a href="{url}">open Actuator</a>.</p>
</body>
</html>
"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="loopback address to bind (default: 127.0.0.1); the server is single-user and "
             "refuses any address another machine could reach",
    )
    parser.add_argument("--port", type=int, default=8765, help="port to bind (default: 8765)")
    parser.add_argument(
        "--root", default=None,
        help="directory each job's own directory is created in (default: ~/Actuator, or "
             "ACTUATOR_HOME when it is set); a server already running on it is opened instead",
    )
    parser.add_argument(
        "--max-jobs", type=int, default=1,
        help="jobs that run at once; later ones wait as 'queued' (default: 1)",
    )
    parser.add_argument(
        "--open", action="store_true",
        help="open the web app in your default browser once the server listens "
             "(`actuator ui` is `actuator serve --open`)",
    )


def run(args: argparse.Namespace) -> int:
    import json
    import os
    import threading
    from html import escape
    from urllib.parse import urlencode

    # DO_NOT_TRACK, as the CLI's entry sets it: before this server or any job it starts imports
    # huggingface_hub, which reads it once (`actuator.cli._main.main`).
    os.environ.setdefault("DO_NOT_TRACK", "1")

    from actuator.cli._main import EXIT_OK, EXIT_REFUSED
    from actuator.recipes.hardware import home
    from actuator.server.api import JobAPIServer, _is_loopback
    from actuator.server.jobs import JobStore, RootInUse

    # Every line this prints begins with the command the person typed: `actuator ui` is
    # `actuator serve --open`, and says so in its own name.
    name = f"actuator {args.command}"
    if not _is_loopback(args.host):
        # Jobs run local commands as this user, and the per-start token is the server's
        # only lock: an address another machine can reach would expose it.
        print(f"error: --host {args.host} is not a loopback address; the server is "
              f"single-user and binds a loopback address only (default 127.0.0.1)", file=sys.stderr)
        return EXIT_REFUSED
    if args.max_jobs < 1:
        print(f"error: --max-jobs {args.max_jobs} would never start a job; give 1 or more",
              file=sys.stderr)
        return EXIT_REFUSED
    root = (home() if args.root is None else Path(args.root)).expanduser()
    try:
        store = JobStore(root, max_jobs=args.max_jobs)
    except RootInUse:  # another server holds the root: open that one, else the refusal
        running = _running(root.resolve())
        if running is None:
            raise
        info, opener = running
        print(
            f"{name}: {info['url']} is already serving the jobs in {info['root']} "
            f"(process {info['pid']}), so no second server was started.",
            flush=True,
        )
        _addresses(name, opener, f"{info['url']}?{urlencode({'token': info['token']})}")
        if args.open:
            _browse(name, opener, info["url"])
        return EXIT_OK
    try:
        server = JobAPIServer((args.host, args.port), store)
    except OSError as exc:
        print(f"error: cannot listen on {args.host}:{args.port} ({exc}); pass a free --port",
              file=sys.stderr)
        return EXIT_REFUSED
    # Ctrl-C (SIGINT), `kill` (SIGTERM) and a closed terminal (SIGHUP) stop the
    # server through the cleanup below, never by orphaning jobs. The handler does
    # not raise (Python's `signal` docs, "Note on Signal Handlers and Exceptions"):
    # it asks the serve loop to stop from another thread, so a second signal during
    # the cleanup has nothing to interrupt. A signal the parent left ignored
    # (`nohup` ignores SIGHUP) stays ignored.
    def stop(signum: int, frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signum) != signal.SIG_IGN:
            signal.signal(signum, stop)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    runtime = runtime_dir()
    info = runtime / f"serve-{os.getpid()}.json"
    opener = runtime / f"serve-{os.getpid()}-open.html"
    try:
        # jupyter_core's runtime directory: `ensure_dir_exists(rd, mode=0o700)`
        # (application.py), which is `Path.mkdir(parents=True, mode=...)` (utils/__init__.py).
        runtime.mkdir(parents=True, mode=0o700, exist_ok=True)
        record = {
            "url": url,
            "port": port,
            "pid": os.getpid(),
            "token": server.token,
            "root": str(store.root),
        }
        _private(info, json.dumps(record, indent=2) + "\n")
        first = f"{url}?{urlencode({'token': server.token})}"
        _private(opener, _OPEN_PAGE.format(url=escape(first, quote=True)))
        # The 401 sentences name them: the open file to a browser, the record to a program.
        server.open_file, server.info_file = opener, info
        # Jupyter's start-up message (serverapp.py `start_app`): the open file, then the address
        # with the token, for a browser that cannot open the file (another machine's, a snap
        # browser's for a hidden folder). The owning user's terminal is neither the process
        # list nor a log. The first line's form is fixed (scripts/clean_install_check.sh reads
        # the URL `actuator serve` prints on it); the token is on exactly one line, which does
        # not begin with that URL (the same script takes the token from the line holding
        # `/?token=`).
        print(f"{name}: {url}  jobs in {store.root}  (Ctrl-C stops)", flush=True)
        _addresses(name, opener, first)
        # The socket already listens (the server binds and listens when it is made), so the
        # page's first request waits in the backlog until the loop below answers it. As
        # Jupyter Server does (serverapp.py `launch_browser`, called before its loop starts),
        # the browser is opened from a thread, so a browser that does not return at once never
        # holds the loop; it is given the file, never the token (`use_redirect_file`).
        if args.open:
            threading.Thread(target=_browse, args=(name, opener, url), daemon=True).start()
        server.serve_forever()
    finally:
        for path in (info, opener):  # the token leaves the disk with the server
            path.unlink(missing_ok=True)
        store.close()  # running jobs are cancelled and recorded, not orphaned
        server.server_close()  # and the commands and the chat model it started are stopped
    return EXIT_OK


def _addresses(name: str, opener: Path, first: str) -> None:
    """Jupyter's start-up lines: the open file, then the address with the token."""
    print(f"{name}: to open it in a browser, open this file: {opener.as_uri()}", flush=True)
    print(
        f"{name}: or paste this address into a browser on this computer (it holds "
        f"this server's key, so keep it to yourself): {first}",
        flush=True,
    )


def _browse(name: str, opener: Path, url: str) -> None:
    """``--open``: the open file in a browser; where none opens it, one line saying how to reach
    ``url`` instead, from this computer or from another one.

    A command in ``BROWSER`` is the user's choice, so ``webbrowser.open`` is left to do all it
    does with it, its fallback to the other browsers it registered included, in this terminal
    (one that runs in the terminal needs it). With no ``BROWSER``, :func:`_open_first` opens
    the page, in a process of its own whose standard streams lead nowhere, so the browser it
    starts writes nothing to this terminal: ``webbrowser`` starts ``xdg-open``, ``gio`` and
    ``x-www-browser`` (``webbrowser.py:414-435``, Python 3.12) as a ``BackgroundBrowser``, with
    the streams of the process that asks (``:202-203``), so a browser's own diagnostics (GTK's
    ``Gtk-Message`` lines) would reach the server's output, while a browser it knows by name and
    starts in the background gets none of them (``:236-243``). That process ends once the
    browser is started; what it exits with says whether one was."""
    import os
    import subprocess
    import webbrowser
    from urllib.parse import urlsplit

    page = opener.as_uri()
    if any(os.environ.get("BROWSER", "").split(os.pathsep)):  # as webbrowser reads BROWSER
        opened = webbrowser.open(page)
    else:
        # This interpreter, this environment and this folder, as the server starts every process
        # of its own (`server/jobs.py`), so it imports Actuator wherever the server does; in a
        # session of its own, as webbrowser starts a browser (:202-203), so a Ctrl-C that stops
        # the server does not cut the opening short.
        code = ("import sys; from actuator.server.cli import _open_first; "
                "sys.exit(0 if _open_first(sys.argv[1]) else 1)")
        done = subprocess.run(
            [sys.executable, "-c", code, page], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            check=False,
        )
        opened = done.returncode == 0
    if opened:
        return
    where = urlsplit(url)
    print(
        f"{name}: the web app did not open in a browser here; paste the address above "
        f"that holds the key into a browser on this computer, or connect from your own computer "
        f"with the port forwarded (ssh -L {where.port}:{where.hostname}:{where.port} you@machine) "
        f"and paste it into its browser",
        flush=True,
    )


def _open_first(page: str) -> bool:
    """Whether the browser ``webbrowser.get`` puts first opened ``page``; it is tried only when
    it does not run in a terminal, and if it fails, no other browser is tried, so a failure
    cannot fall through to one that does. Whenever ``TERM`` is set on Linux, WSL or macOS,
    ``webbrowser`` also registers the text browsers it finds, after every graphical one:
    ``www-browser``, ``links``, ``lynx`` and ``w3m`` as a ``GenericBrowser`` and ``elinks`` as an
    ``Elinks``, each run in the terminal, where the page it draws shows the server's address
    with its key. Where no graphical browser is registered (on Linux, none is without
    ``DISPLAY`` or ``WAYLAND_DISPLAY``), one of them comes first. The test rests on what Python
    registers with no ``BROWSER``: in Python 3.11 to 3.14 those five are the only browsers it
    makes as an exact ``GenericBrowser`` or an ``Elinks``, and otherwise it makes a
    ``GenericBrowser`` only of a ``BROWSER`` command. Run by :func:`_browse` in a process of its
    own."""
    import webbrowser

    try:
        browser = webbrowser.get()
    except webbrowser.Error:  # no browser of any kind is registered here
        return False
    in_terminal = type(browser) in (webbrowser.GenericBrowser, webbrowser.Elinks)
    return not in_terminal and browser.open(page)


def _running(root: Path) -> tuple[dict, Path] | None:
    """The running server whose jobs root is ``root``, and its open file: the runtime file
    (``serve-<pid>.json``) that names ``root`` and whose process is alive, read as Jupyter
    Server's ``list_running_servers`` reads its ``jpserver-<pid>.json`` (v2.21.1
    ``serverapp.py:3305-3317``: a file being written is passed over, and one whose process has
    ended). A file left by a server that is gone is passed over, not removed; the root's
    ``flock`` stays the authority on whether a server holds it. ``None`` when there is none."""
    import json
    import os

    for path in sorted(runtime_dir().glob("serve-*.json")):
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            pid = int(info["pid"])
            os.kill(pid, 0)  # jupyter_core's check_pid: signal 0 asks without sending
        except PermissionError:  # alive, but not ours to signal: still a running server
            pass
        except (OSError, ValueError, KeyError, TypeError):
            continue  # unreadable, half written, or its process has ended
        if info.get("root") == str(root) and {"url", "token"} <= set(info):
            return info, path.with_name(f"serve-{pid}-open.html")
    return None


def runtime_dir() -> Path:
    """Where ``actuator serve`` keeps its per-start files: Jupyter's layout, its data
    directory's ``runtime`` (jupyter_core ``jupyter_runtime_dir`` and ``jupyter_data_dir``,
    ``paths.py:164-209``), under Actuator's own name, on this computer's disk whatever
    ``--root`` is. macOS: ``~/Library/Application Support/Actuator/runtime``. Linux and every
    other system: ``${XDG_DATA_HOME:-~/.local/share}/actuator/runtime``, an empty
    ``XDG_DATA_HOME`` read as unset, as jupyter_core reads it."""
    import os

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Actuator" / "runtime"
    data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data) / "actuator" / "runtime"


def _private(path: Path, text: str) -> None:
    """``text`` in a new file at ``path`` that only this user can read, written as
    jupyter_core's ``secure_write`` writes Jupyter Server's files (``paths.py:1022-1095``):
    any file there removed, the new one created 0600 (``os.open(fname, O_CREAT | O_WRONLY |
    O_TRUNC, 0o600)``), and its mode checked before anything is written (``get_file_mode``:
    ``S_IMODE(st_mode) & 0o6677``, which tolerates the owner's execute bit and the sticky bit
    some filesystems add, CIFS for one). A disk that does not keep the mode is refused; there is
    no counterpart of Jupyter's ``JUPYTER_ALLOW_INSECURE_WRITES``. A refused file is empty, and
    the caller removes it on its way out."""
    import os
    import stat

    from actuator.errors import ActuatorRefusal

    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w",
                   encoding="utf-8") as out:
        mode = stat.S_IMODE(os.fstat(out.fileno()).st_mode) & 0o6677
        if mode != 0o600:
            where = ("start it from an account whose home folder is on this computer's own "
                     "disk" if sys.platform == "darwin" else "set XDG_DATA_HOME to a folder "
                     "on this computer's own disk and start it again")
            raise ActuatorRefusal(
                f"The server did not start: {path.parent} is on a disk that cannot keep a "
                f"file private to you (it gave {path.name} mode {oct(mode)}, not 0o600), and "
                f"that file holds the server's key. To serve, {where}."
            )
        out.write(text)
