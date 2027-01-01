# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``actuator serve`` and ``actuator ui``: start the Studio server, or find the one running."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

COMMAND = "serve"
HELP = "serve the Actuator Studio web app and FastAPI + SSE Job API"
_OPEN_PAGE = (
    '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
    '<meta http-equiv="refresh" content="1;url={url}"><title>Opening Actuator</title></head>'
    '<body><p>This page takes you to Actuator. If it does not, <a href="{url}">open Actuator</a>.'
    "</p></body></html>\n"
)
_OPEN_IN_ITS_OWN_PROCESS = (
    "import sys; from actuator.server.cli import open_page; sys.exit(not open_page(sys.argv[1]))"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add = parser.add_argument
    add("--host", default="127.0.0.1", help="address to bind (non-loopback needs --allow-remote)")
    add("--port", type=int, default=8765, help="port to bind (default: 8765)")
    add("--root", default=None, help="jobs and uploads directory (default: ~/Actuator)")
    add("--max-jobs", type=int, default=1, help="concurrent GPU jobs (default: 1)")
    add("--allow-remote", action="store_true", help="opt in to non-loopback bearer-token access")
    add("--public-host", default=None, help="public HTTPS host(s) (or ACTUATOR_PUBLIC_HOST)")
    add("--token", default=None, help="explicit bearer token (or ACTUATOR_SERVER_TOKEN)")
    add("--open", action="store_true", help="open Studio in the default browser once listening")
    add("--mcp", action="store_true", default=False, help="allow local AI assistants via MCP")


def _first_address(url: str, token: str) -> str:
    return f"{url}?{urlencode({'token': token})}"


def _open_store(root: Path, max_jobs: int) -> tuple[Any, dict[str, Any] | None]:
    """The jobs in ``root``, or the record of the server that already holds them."""
    from actuator.server.jobs.store import JobStore, RootInUse

    try:
        return JobStore(root, max_jobs=max_jobs), None
    except RootInUse:
        held = str(root.resolve())
        running = next((r for r in running_servers() if r["root"] == held), None)
        if running:
            return None, running
    time.sleep(0.25)  # the server that held it may be on its way out
    return JobStore(root, max_jobs=max_jobs), None


def run(args: argparse.Namespace) -> int:
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from actuator.server import settings

    settings.apply(args.root)
    from actuator.cli._main import EXIT_OK, EXIT_REFUSED
    from actuator.net.ssrf import is_loopback_host
    from actuator.recipes.hardware import home
    from actuator.server.api import JobAPIServer

    def refuse(said: object) -> int:
        print(f"error: {said}", file=sys.stderr)
        return EXIT_REFUSED

    name = f"actuator {args.command}"
    given = os.environ.get("ACTUATOR_SERVER_TOKEN") if args.token is None else args.token
    token = (given or "").strip() or secrets.token_urlsafe(32)
    if args.mcp and not is_loopback_host(args.host):
        wants = {"--allow-remote": args.allow_remote, "a token (--token)": token.strip()}
        missing = [name for name, given in wants.items() if not given]
        if missing:
            return refuse(
                f"--mcp on {args.host} lets other computers run jobs here, and that needs "
                f"{' and '.join(missing)}. Without --host it answers this computer only."
            )
    if not is_loopback_host(args.host) and not args.allow_remote:
        said = f"--host {args.host} is not a loopback address; pass --allow-remote to opt in"
        return refuse(said)
    if args.max_jobs < 1:
        return refuse(f"--max-jobs {args.max_jobs} must be 1 or more")

    root = home() if args.root is None else Path(args.root)
    desktop = os.environ.get("ACTUATOR_DESKTOP_MANAGED") == "1"
    store, running = _open_store(root.expanduser(), args.max_jobs)
    if running is not None:
        url = running["url"]
        page = Path(running["page"])
        print(
            f"{name}: {url} is already serving the jobs in {running['root']} "
            f"(process {running['pid']}), so no second server was started.",
            flush=True,
        )
        if desktop:
            return EXIT_REFUSED
        _addresses(name, page, _first_address(url, running["token"]))
        if args.open:
            _browse(name, page, url)
        return EXIT_OK
    try:
        server = JobAPIServer(
            (args.host, args.port),
            store,
            token=token,
            allow_remote=args.allow_remote,
            enable_mcp=args.mcp,
            public_hosts=getattr(args, "public_host", None),
        )
    except OSError as exc:
        store.close()
        return refuse(f"cannot listen on {args.host}:{args.port} ({exc}); pass a free --port")

    def stop(_signum: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (getattr(signal, n, None) for n in ("SIGINT", "SIGTERM", "SIGHUP")):
        if sig is not None and signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, stop)

    host, port = server.server_address
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    record = runtime_dir() / f"serve-{os.getpid()}.json"
    page = _page_of(record)
    first = _first_address(url, server.ctx.token)
    described = {
        "url": url,
        "bind": f"{host}:{port}",
        "port": port,
        "pid": os.getpid(),
        "token": server.ctx.token,
        "root": str(store.root),
        "remote": args.allow_remote,
        "mcp": args.mcp,
    }
    try:
        record.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with contextlib.suppress(OSError):
            record.parent.chmod(0o700)
        _write_private(record, json.dumps(described, indent=2) + "\n")
        _write_private(page, _OPEN_PAGE.format(url=escape(first, quote=True)))
        running_servers()  # removes the files, and with them the key, of one that crashed
        server.ctx.info_file = record
        server.ctx.open_file = page
        print(f"{name}: {url}  jobs in {store.root}  (Ctrl-C stops)", flush=True)
        if args.mcp:
            said = "local AI coding assistants enabled via MCP (`actuator mcp`)."
            print(f"{name}: {said}", flush=True)
        if args.allow_remote:
            said = f"remote attach enabled on {host}:{port}; keep the bearer token private."
            print(f"{name}: {said}", flush=True)
        if not desktop:
            if server.ctx.public_hosts:
                pub = _first_address(f"https://{server.ctx.public_hosts[0]}/", server.ctx.token)
                print(f"{name}: public HTTPS address (keep the key private): {pub}", flush=True)
            _addresses(name, page, first)
        if args.open:
            threading.Thread(target=_browse, args=(name, page, url), daemon=True).start()
        server.serve_forever()
    finally:
        record.unlink(missing_ok=True)
        page.unlink(missing_ok=True)
        store.close()
        server.server_close()
    return EXIT_OK


def _addresses(name: str, page: Path, first: str) -> None:
    print(f"{name}: to open it in a browser, open this file: {page.as_uri()}", flush=True)
    said = "or paste this address into a browser (keep the key private)"
    print(f"{name}: {said}: {first}", flush=True)


def _browse(name: str, page: Path, url: str) -> None:
    """Open the page that holds the key; its address, unlike the server's, is safe to show."""
    import webbrowser

    if any(os.environ.get("BROWSER", "").split(os.pathsep)):
        opened = webbrowser.open(page.as_uri())
    else:
        quiet = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.DEVNULL)
        command = [sys.executable, "-c", _OPEN_IN_ITS_OWN_PROCESS, page.as_uri()]
        apart = os.name == "posix"
        opened = subprocess.run(command, **quiet, start_new_session=apart).returncode == 0
    if not opened:
        at = urlsplit(url)
        print(
            f"{name}: browser did not open; paste the keyed address above or forward via "
            f"ssh -L {at.port}:{at.hostname}:{at.port} you@machine.",
            flush=True,
        )


def open_page(address: str) -> bool:
    """Open ``address`` in a graphical browser, never in one that takes over the terminal."""
    import webbrowser

    try:
        browser = webbrowser.get()
    except webbrowser.Error:
        return False
    in_terminal = type(browser) in (webbrowser.GenericBrowser, webbrowser.Elinks)
    return not in_terminal and browser.open(address)


def runtime_dir() -> Path:
    """Where each running server writes how to reach it, readable only by its owner."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Actuator" / "runtime"
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(local) / "Actuator" / "runtime"
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "actuator" / "runtime"


def _page_of(record: Path) -> Path:
    return record.with_name(f"{record.stem}-open.html")


def running_servers() -> list[dict[str, Any]]:
    """The servers running on this computer, latest first. Files of ended ones are removed."""
    from actuator.server.runner import SERVE_LOCK, held
    from actuator.server.summary import read_json

    found: dict[str, dict[str, Any]] = {}
    records = [path for path in runtime_dir().glob("serve-*.json") if path.is_file()]
    for path in sorted(records, key=os.path.getmtime, reverse=True):
        record = read_json(path)
        root = str(record.get("root") or "")
        if root in found or not held(Path(root) / SERVE_LOCK):
            path.unlink(missing_ok=True)
            _page_of(path).unlink(missing_ok=True)
        elif {"url", "port", "token"} <= record.keys():
            found[root] = {**record, "page": str(_page_of(path))}
    return list(found.values())


def _write_private(path: Path, text: str) -> None:
    """Write a file that holds the key, refusing where its owner cannot keep it from others."""
    from actuator.errors import ActuatorRefusal

    path.unlink(missing_ok=True)
    opened = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(opened, "w", encoding="utf-8") as out:
        mode = stat.S_IMODE(os.fstat(out.fileno()).st_mode) & 0o6677
        if os.name == "posix" and mode != 0o600:
            where = (
                "start it from an account whose home folder is on this computer's own disk"
                if sys.platform == "darwin"
                else "set XDG_DATA_HOME to a folder on this computer's own disk and start it again"
            )
            raise ActuatorRefusal(
                f"The server did not start: {path.parent} cannot keep {path.name} private "
                f"(mode {oct(mode)}, not 0o600). To serve, {where}."
            )
        out.write(text)
