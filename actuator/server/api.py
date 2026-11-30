"""Job API v0 on the standard library's ``http.server``, with
a run's progress rows, the data preview, and chat on a model kept loaded.

JSON routes plus a static mount, loopback, polled — the standard
library satisfies all of it, so no framework. Every route reads
through an existing reader: ``read_receipt`` with ``verify_receipt``,
``explain_workflow_dir``, ``read_search``, ``read_audit_log``, a run's
``metrics.jsonl`` as its progress writer appends it (and ``completions.jsonl``, the answers an
RL run logged with their rewards, and ``phases.jsonl``, its stages as they start and end), a
refused job's refusal record as the CLI wrote it, a run's ``recipe.yaml`` as ``actuator train``
wrote it, each finished run's verdict word as ``explain
--json`` gives it (``audit/narrate.heldout_outcome``), the data step's ``preview`` and its list
of a Hub dataset's configurations and splits (``rows.dataset_parts``), the
committed ``actuator/ui/models.json`` (and, beside it, ``recipes/memory.py``'s estimate, and
this machine and its default model as ``actuator train`` decides them, ``recipes/hardware.py``),
the named recipes and their keys' schema (``recipes/named``), ``actuator explain``, ``actuator
train --dry-run --json``, ``actuator doctor --json`` and ``actuator chat --compare --json`` (a
turn compared with the model the run started from) run as subprocesses, and the inference
adapter's ``ChatServer``, one model loaded at a time, each turn at the temperature, longest
reply and thinking setting it is given and the model's own for any it is not, refused
while a job is queued or running, closed when a job starts and with the server; whether a model
reads images is ``adapters/loading.holds_processor`` on its directory, and whether it takes
the thinking switch, with its run's setting of it, the inference adapter's ``thinking_of``.
Routes also reach the Hugging Face Hub through ``huggingface_hub``'s own functions (model and
dataset search, ``list_models`` and ``list_datasets``; the
token, ``get_token``, ``whoami``, ``login`` and ``logout``; the downloaded models, ``scan_cache_dir`` and its
``delete_revisions``, each revision's weight files by ``recipes/memory.downloaded``), free disk space
(``shutil.disk_usage``), stop and keep (``actuator stop``'s ``cli/launch.request_stop``), and
removing a finished job's folder (``JobStore.remove``). Errors are
``{"error": {"code", "reason"}}``: 400 ``refused`` (a body that is not a JSON object, or that
leaves out a key its route needs, among them), 401 ``unauthorized`` for a request without
the server's token, 403 ``refused`` for a foreign request, 404 ``not_found``, 409 ``refused`` for
removing a job while any job is queued or running, and 500
``defect`` (the traceback on stderr) for anything else, a value of another type than a route
takes or an answer JSON cannot hold included — a job that exited 2 or 3 is a ``finished`` job
with that code.

Single-user and loopback-only (``actuator serve`` refuses any other
``--host``). Every request, the page and its files included, carries the token the server
made when it started, Jupyter Server's protection for the same shape of server (a local
process that runs code as the user who started it; ``jupyter_server/auth/identity.py``
``get_token``/``get_user_token``, v2.21.1): as ``Authorization: Bearer <token>``, or as the
cookie ``actuator-token-<port>`` a browser is given on its first visit to ``/?token=<token>``.
``actuator serve`` keeps the token where Jupyter keeps its own: in files only its user can read,
in a per-user runtime directory on this computer's disk (``server/cli.py``), and on the owning
user's terminal at start-up. So another account on a shared machine cannot drive the server.
A request without the token is told the way in that fits the one asking (:func:`unauthorized`).
"""

from __future__ import annotations

import hmac
import importlib.metadata
import ipaddress
import json
import math
import mimetypes
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import suppress
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from actuator.errors import ActuatorRefusal, plain_error
from actuator.server.jobs import (
    COMMANDS,
    EXIT_WAIT,
    JobStore,
    NotFinished,
    job_request,
    train_suffix,
)

#: The identifiers of the documents the routes return, as their writers write
#: them: ``audit/receipt.py`` RECEIPT_SCHEMA, ``run_workflow``'s result in ``recipes/workflow.py``,
#: ``search/document.py`` SEARCH_SCHEMA (``search.json``), ``audit/narrate.py`` BRIEF_SCHEMA, and
#: ``errors.refusal_record`` (a job's ``refusal.json``, and a train preview's ``refused``).
DOCUMENTS = (
    "actuator.receipt/v1",
    "actuator.workflow-qualification.v1",
    "actuator.search/v1",
    "actuator.brief/v1",
    "actuator.refusal/v1",
)
#: Every answer's policy (the browser's ``Content-Security-Policy``, as Electron's security
#: checklist asks of a page it loads): the page's own files and requests only, so no injected
#: script, style or other origin runs or is reached; and images also from a file the user chose,
#: which a page shows as a ``data:`` URL (a chat turn's image, ``FileReader.readAsDataURL``) or
#: a ``blob:`` one (``URL.createObjectURL``).
CONTENT_SECURITY_POLICY = "default-src 'self'; img-src 'self' data: blob:"


class _NotFound(Exception):
    pass


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def unauthorized(open_file: Path | None, info_file: Path | None, *, browser: bool) -> str:
    """Why a request without the token is refused, and the way in, said to the one asking, as
    Jupyter Server sends a browser at its pages to its login page and answers a request to its
    API with a bare refusal, never the login page (``base/handlers.py:640-643``, ``:777-784``,
    v2.14.1). To a ``browser``, the ways that work while this server runs, in that order: the
    address the server printed when it started, the open file (its absolute path, when the
    server wrote one), and last ``actuator ui``, which needs this server stopped first (it would
    refuse the same jobs folder and port). To a program, the header that carries the key and
    the file that holds it (``info_file``, when the server wrote one)."""
    if not browser:
        held = "" if info_file is None else f": the `token` in {info_file}, which only you can read"
        return (
            f"This needs the key the server made when it started, sent as `Authorization: "
            f"Bearer <key>`{held}."
        )
    where = f", or open the file {open_file}," if open_file is not None else ""
    return (
        f"This page needs the key the server made when it started. Paste the address the "
        f"server printed then (it ends in ?token= and the key) into a browser on this "
        f"computer{where} or stop the server and start it again with `actuator ui`."
    )


class JobAPIServer(ThreadingHTTPServer):
    def __init__(
        self, address: tuple[str, int], store: JobStore, *, token: str | None = None
    ) -> None:
        super().__init__(address, JobAPIHandler)
        # Made per start unless given, as Jupyter Server's `IdentityProvider._token_default`
        # does (a fresh random token; `secrets` is the standard library's source for one).
        self.token = token or secrets.token_urlsafe(32)
        # One name per port, as Jupyter names its login cookie after the host and port
        # (`get_cookie_name`), so two servers on one machine do not share a cookie.
        self.cookie_name = f"actuator-token-{self.server_address[1]}"
        # Set by `actuator serve` once it writes them: the page that opens the server in a
        # browser, and the record that holds its key for a program (the 401 sentences name them).
        self.open_file: Path | None = None
        self.info_file: Path | None = None
        self.store = store
        # The model a chat turn last named, kept loaded for the next turn: one at a time, so
        # chatting with another model frees the first one's memory for it.
        self._chat: tuple[str, Any] | None = None  # (artifact, its ChatServer)
        # The store takes this before its job-state lock at admission. Chat, cache deletion and
        # job creation therefore share one model-resource critical section and one lock order.
        self._chat_lock = store.admission_lock  # one turn at a time; held while a model loads
        # The commands running for a request (:meth:`cli`), each the leader of a process group of
        # its own, and the thread answering that request.
        self._commands: dict[subprocess.Popen, threading.Thread] = {}
        self._commands_lock = threading.Lock()  # held to start one and to say none starts
        self._closed = False
        store.before_start = self._free_for_job

    def cli(
        self, *words: str, stdin: str | None = None, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess:
        """``actuator <words>`` as a subprocess of the installed CLI, as a job runs one
        (``server/jobs.py``), in a process group of its own so that a stop of this server ends it
        and all it started (:meth:`_stop_commands`), with ``stdin`` as its input, ``env`` as its
        environment (this server's when ``None``), and its stdout and stderr captured as text.
        One running as the server stops is stopped, and so is refused, and never answered as one
        that ended by itself; none starts after that."""
        command = [sys.executable, "-m", "actuator.cli", *words]
        with self._commands_lock:
            if self._closed:
                raise ActuatorRefusal(_STOPPING)
            child = subprocess.Popen(
                command, stdin=None if stdin is None else subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, env=env, start_new_session=True,
            )
            self._commands[child] = threading.current_thread()
        try:
            out, err = child.communicate(stdin)
        except BaseException:
            child.kill()  # as subprocess.run does
            raise
        finally:
            with self._commands_lock:
                del self._commands[child]
        if self._closed:
            raise ActuatorRefusal(_STOPPING)
        return subprocess.CompletedProcess(command, child.returncode, out, err)

    def _stop_commands(self) -> None:
        """End every command running for a request, as ``server/jobs.py``'s ``_stop`` ends a job's
        process: SIGTERM to its group, ``EXIT_WAIT`` seconds for the group to finish, SIGKILL to
        the group, so nothing in it outlives the server, then at most as long again for the thread
        answering its request, which removes what it made for the command (a dry run's folder).
        All are ended together and share the seconds. Jupyter Server ends its kernels so when it
        stops (``serverapp.py`` ``cleanup_kernels``, v2.21.1; jupyter_client signals a kernel's
        process group, and kills it after ``shutdown_wait_time``)."""
        with self._commands_lock:
            self._closed = True
            running = dict(self._commands)
        left = _signalled([child.pid for child in running], signal.SIGTERM)
        deadline = time.monotonic() + EXIT_WAIT
        while left and time.monotonic() < deadline:
            time.sleep(0.05)
            left = _signalled(left, 0)  # asks, without sending
        _signalled(left, signal.SIGKILL)
        deadline = time.monotonic() + EXIT_WAIT
        for thread in running.values():
            thread.join(max(0.0, deadline - time.monotonic()))

    def chat(
        self,
        artifact: str,
        messages: Any,
        *,
        switch: tuple[bool, bool | None],
        compare: bool = False,
        original_messages: Any = None,
        thinking: bool | None = None,
        **settings: Any,
    ) -> Any:
        """One turn on ``artifact``'s ``ChatServer`` (``adapters/inference/chat.py``), started
        on the first turn that names it and reused by the next ones (with ``compare``, the turn
        is put to the model the run started from too, :meth:`_compared`, which answers
        ``original_messages``, its own history, when given); ``settings``, the turn's
        ``temperature`` and ``max_tokens``, and ``thinking`` go to ``ChatServer.reply`` as given,
        which answers with the model's own for any not given (its generation settings; for
        thinking, its run's setting, else its chat template's). ``settings`` are checked first,
        by the check ``actuator chat`` makes (``require_settings``), so a value no model should
        be asked with is refused before any model loads and never fails a turn. So is a
        ``thinking`` given for a model whose chat template has no thinking switch, by the rule
        both doors use (``chosen_thinking``, as ``actuator chat`` asks it before it loads a
        model), on ``switch``, the model's ``(offered, trained)`` the route read with the folder
        (:func:`_chat_model`): it spares the loaded model, which a refusal from
        ``ChatServer.reply`` would stop. A turn that fails stops it,
        so the next turn starts a fresh one rather than talking to a dead process. Refused while
        any job is queued or running: a job may need all of the GPU's memory, and a model
        loaded beside it could run it out (the other half is ``_free_for_job``). Checked under
        the chat lock, which a starting job's ``_free_for_job`` also takes, so no turn loads a
        model between a job's start and its process; the folder of a model to load is read
        before the lock is taken (``ChatServer``'s constructor; :meth:`ChatServer.start` loads it
        under the lock), so a read that hangs holds this request alone. A turn that carries an
        image is refused for a model that reads text only (:func:`_reads_images`), before any
        model is loaded: ``transformers serve`` would answer it without the image, without a
        word, since it reads image parts only for a model it loaded with a processor and keeps
        only a text model's words (transformers 5.15.1 ``cli/serving/utils.py:1220``,
        ``:1244-1245``; ``cli/serving/model_manager.py:427-428``)."""
        from actuator.adapters.inference.chat import chosen_thinking, require_settings

        # Both outside the try below, which stops the model on a failure; on either path, since a
        # compared turn stops the loaded model before its command refuses the same setting.
        require_settings(**settings)
        if thinking is not None:
            chosen_thinking(artifact, thinking, *switch)
        if compare and (_carries_image(messages) or _carries_image(original_messages)):
            raise ActuatorRefusal(
                "A turn is compared with the model this one started from by `actuator chat "
                "--compare`, which shows a model a picture from a file, not from a message, so a "
                "turn with an image is not compared; send it without the comparison, or without "
                "the image."
            )
        if _carries_image(messages) and not _reads_images(artifact):
            raise ActuatorRefusal(
                f"{artifact} reads text only (its folder holds no processor for images), so a "
                f"message with an image cannot be sent to it; send the message without the "
                f"image. A model Actuator trained on rows with images reads them."
            )
        # The folder of a model not loaded yet is read here, outside the chat lock, which job
        # admission shares, so a read that hangs holds this request alone; the model is loaded
        # under the lock (start), so no job starts while it loads.
        reader = None
        while True:
            warm = self._chat is not None and self._chat[0] == artifact  # checked again below
            if not compare and reader is None and not warm:
                from actuator.adapters.inference.chat import ChatServer

                reader = ChatServer(artifact)
            with self._chat_lock:
                if self._closed:
                    raise ActuatorRefusal("the server is stopping; start it again to chat")
                if any(job["status"] != "finished" for job in self.store.jobs()):
                    raise ActuatorRefusal(
                        "Chat is paused while a job runs or waits to run on this computer, so the "
                        "job has all the memory it needs. Chat again when it ends."
                    )
                if compare:
                    return self._compared(artifact, messages, original_messages, settings, thinking)
                if self._chat is None or self._chat[0] != artifact:
                    if reader is None:  # another turn changed the model meanwhile: read it unlocked
                        continue
                    self._close_chat()
                    reader.start()
                    self._chat = (artifact, reader)
                from actuator.adapters.inference.transformers import NoRoom

                try:
                    return self._chat[1].reply(messages, thinking=thinking, **settings)
                except NoRoom:  # refused before the model server was asked: the model stays loaded
                    raise
                except BaseException:
                    self._close_chat()
                    raise

    def _compared(
        self, artifact: str, messages: Any, original_messages: Any, settings: dict[str, Any],
        thinking: bool | None,
    ) -> dict[str, Any]:
        """A turn put to the model and to the model its run started from, as ``actuator chat
        ARTIFACT --compare --json`` answers it, run as a subprocess (:meth:`cli`): that
        command's own code path, which reads the original model from the run's receipt and
        answers with both at the turn's settings given as its flags (``--temperature``,
        ``--max-tokens``, ``--thinking`` or ``--no-thinking``), its own for any not given; the
        original answers ``original_messages``, its own history, given to the command as its
        ``compared_messages``, else ``messages`` as the model does. Memory, as the terminal's
        compare holds it: that process loads both models at once, so the warm model is closed
        first and the memory holds those two and no third; the process ends with the turn and
        frees both, and the next turn without the comparison loads the warm model again. The
        caller holds the chat lock, so a job does not start while the two load, as it does not
        while the warm model loads. The command's refusal (no receipt beside the model, say) is
        refused here in its words."""
        self._close_chat()
        flags = [f"--{key.replace('_', '-')}={value}" for key, value in settings.items()]
        if thinking is not None:  # an on-off flag of its own, either way (BooleanOptionalAction)
            flags.append("--thinking" if thinking else "--no-thinking")
        turn = {"messages": messages}
        if original_messages is not None:
            turn["compared_messages"] = original_messages
        out = _printed(
            self, "chat", artifact, "--json", *flags, "--compare", stdin=json.dumps(turn)
        )
        return {"message": out["message"], "original_reply": out["compared"]["message"]["content"]}

    def delete_cached(self, model: Any) -> dict[str, Any]:
        """Every downloaded revision of ``model`` removed from the Hugging Face cache (``hf cache
        rm model/<id>``: ``scan_cache_dir().delete_revisions(...).execute()``), then the cache as
        :func:`_cache` reads it. Refused while a job is queued or running because it may be
        reading that model; waits for an active chat turn, then unloads its retained model."""
        hub = _hub()
        if not isinstance(model, str) or not model:
            raise ActuatorRefusal("give id, the downloaded model to remove (owner/name)")
        # Lock order is model-resource admission -> JobStore's job-state lock (inside jobs()).
        # Holding admission through the delete closes the check-to-delete window: create and
        # chat cannot enter after these checks and before the cache mutation completes.
        with self._chat_lock:
            if any(job["status"] != "finished" for job in self.store.jobs()):
                raise ActuatorRefusal(
                    "Downloaded models are not removed while a job runs or waits to run on "
                    "this computer, which may be using one. Remove it when the job ends."
                )
            info = _hub_call(hub.scan_cache_dir)
            repos = [r for r in info.repos if r.repo_type == "model" and r.repo_id == model]
            if not repos:
                raise ActuatorRefusal(f"{model} is not among the downloaded models.")
            revisions = [revision.commit_hash for repo in repos for revision in repo.revisions]
            # Acquiring admission waited for any active turn. A retained warm chat has no
            # independent work in flight, so use the same unload lifecycle as a starting job
            # immediately before mutation rather than requiring a server restart. A request for
            # an unknown model above leaves the warm chat alone.
            self._close_chat()
            info.delete_revisions(*revisions).execute()
            return _cache(self.store.root)

    def _free_for_job(self) -> str | None:
        """As a job starts (``JobStore.before_start``): close the loaded chat model, whose
        memory the job may need (a 7B model holds most of a 24 GB card while training would
        need it all), and say so in the job's log. Chat is refused until the job ends."""
        with self._chat_lock:
            if self._chat is None:
                return None
            self._close_chat()
        return ("Closed the chat with your model to free its memory for this job; you can chat "
                "with it again when the job ends.")

    def _close_chat(self) -> None:  # caller holds the chat lock
        if self._chat is not None:
            chat, self._chat = self._chat[1], None
            chat.close()

    def server_close(self) -> None:
        """Also stop what the server started for a request: the commands it is running
        (:meth:`_stop_commands`, first, since a compared turn holds the chat lock for as long as
        its command runs) and the loaded chat model, which is a process of its own. Every way the
        server is stopped (``actuator serve``'s signal handling, a test's teardown) ends here."""
        super().server_close()
        self._stop_commands()
        with self._chat_lock:  # waits for a turn in progress; none starts after this
            self._close_chat()


class JobAPIHandler(BaseHTTPRequestHandler):
    server: JobAPIServer

    def do_GET(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def do_DELETE(self) -> None:
        self._dispatch()

    def _dispatch(self) -> None:
        url = urlsplit(self.path)
        parts = [unquote(part) for part in url.path.split("/") if part]
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        headers: list[tuple[str, str]] = []
        try:
            # A browser's first visit, `/?token=<token>` (actuator serve's redirect file): the
            # token becomes the cookie and the address bar loses it.
            first_visit = (self.command == "GET" and not parts
                           and self._matches(query.get("token", "")))
            foreign = self._foreign()
            if foreign:
                status, body, content_type = 403, _error("refused", foreign), None
            elif first_visit:
                status, body, content_type = 303, b"", "text/plain; charset=utf-8"
                headers += [("Set-Cookie", self._cookie()), ("Location", "/")]
            elif not self._authorized():
                # A browser asks for the page or its files, or is the page asking with the
                # cookie a first visit gave it (the page shows this sentence); anything else
                # is a program, which sends the key in a header.
                page = self.command == "GET" and (not parts or parts[0] == "static")
                reason = unauthorized(self.server.open_file, self.server.info_file,
                                      browser=page or bool(self._own_cookies()))
                status, body, content_type = 401, _error("unauthorized", reason), None
                # RFC 9110 section 11.6.1: a 401 names its scheme.
                headers.append(("WWW-Authenticate", "Bearer"))
            elif self.command == "GET" and (not parts or parts[0] == "static"):
                status, body, content_type = 200, *_static("/".join(parts[1:]) or "index.html")
                # Asked again on every load, so a browser never shows the page an upgraded
                # server no longer serves (RFC 9111 section 5.2.2.4: stored, but revalidated).
                headers.append(("Cache-Control", "no-cache"))
            else:
                status, body, content_type = *self._route(parts, query), None
            # Inside the try: an answer JSON cannot hold is a 500 defect.
            if content_type is None and status != 204:
                body, content_type = _json(body), "application/json"
        except NotFinished as exc:  # before its base class: a conflict with the job's state
            status, body, content_type = 409, _error("refused", str(exc)), None
        except ActuatorRefusal as exc:
            status, body, content_type = 400, _error("refused", str(exc)), None
        except _NotFound as exc:
            status, body, content_type = 404, _error("not_found", str(exc)), None
        except Exception as exc:  # noqa: BLE001 - a fault in this server, never a job outcome
            traceback.print_exc()
            status, body, content_type = 500, _error("defect", f"{type(exc).__name__}: {exc}"), None
        if status == 204:  # No Content: no body, so neither header that describes one
            body = b""
        elif content_type is None:  # an error envelope, which JSON always holds
            body, content_type = _json(body), "application/json"
        self.send_response(status)
        if status != 204:
            self.send_header("Content-Type", content_type)
        self.send_header("X-Frame-Options", "DENY")  # no other site may frame the page
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        for name, value in headers:
            self.send_header(name, value)
        if status != 204:  # RFC 9110 section 8.6: never on a 204
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        """Nothing. ``BaseHTTPRequestHandler.log_request`` prints a line for every answer
        (``send_response`` calls it), a log for a program; the person who started the server
        reads its start-up lines and its errors. Errors still print on stderr: a request
        http.server refuses before it reaches the routes (``log_error``, which its
        ``send_error`` calls), a defect's traceback (``_dispatch``), and an exception that
        escapes a request (socketserver's ``handle_error``)."""

    def _authorized(self) -> bool:
        """Whether the request carries the server's token: in the ``Authorization`` header as
        ``Bearer <token>``, or in the cookie the first visit set (Jupyter Server's two ways in,
        ``IdentityProvider.get_token`` and its login cookie; either one is enough).

        The ``Cookie`` header is read pair by pair, as Tornado reads it for Jupyter Server
        (``httputil.parse_cookie``, 6.4.1: split on ``;``, each piece on its first ``=``,
        stripped), because another local app's cookie on 127.0.0.1 may hold a space, JSON or
        no ``=``, and ``SimpleCookie`` stops at the first piece it cannot parse. The token is
        ``token_urlsafe`` text, never quoted, so no unquoting is needed."""
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        if scheme.lower() == "bearer" and self._matches(given.strip()):
            return True
        return any(self._matches(value) for value in self._own_cookies())

    def _own_cookies(self) -> list[str]:
        """The values the request's ``Cookie`` header gives this server's cookie (its name, the
        port's), read pair by pair as :meth:`_authorized` says."""
        pairs = (piece.partition("=") for piece in self.headers.get("Cookie", "").split(";"))
        own = self.server.cookie_name
        return [value.strip() for name, _, value in pairs if name.strip() == own]

    def _matches(self, given: str) -> bool:
        # In constant time, so the answer's timing says nothing about the token (hmac's docs).
        return hmac.compare_digest(given.encode(), self.server.token.encode())

    def _cookie(self) -> str:
        """The token as the browser keeps it: HttpOnly (no script reads it), on every path of
        this server, and SameSite=Lax. Lax because the first visit comes from
        ``serve-<pid>-open.html``, a ``file://`` page, so the redirected ``GET /`` is a
        navigation another site started and a Strict cookie is withheld from it (RFC 6265bis
        section 5.6.7.1); Lax still keeps the cookie off other sites' POSTs, DELETEs, fetches and
        subresources, every route that changes state is a POST or a DELETE, and Lax is what
        browsers apply to Jupyter Server's cookie, which names no SameSite."""
        jar = cookies.SimpleCookie()
        jar[self.server.cookie_name] = self.server.token
        kept = jar[self.server.cookie_name]
        kept["httponly"] = True
        kept["samesite"] = "Lax"
        kept["path"] = "/"
        return kept.OutputString()

    def _foreign(self) -> str | None:
        """Why a request is refused as foreign, else ``None``.

        A job runs local commands, so a web page the user has open must not
        create, cancel or remove one. The checks are Jupyter Server's
        (``base/handlers.py`` ``check_host``/``check_origin``): the server
        answers only requests addressed to a loopback name (DNS rebinding), and
        a POST or DELETE carrying an ``Origin`` must come from a page this server
        served (cross-site requests). Checked before the token (``_authorized``), which
        is what stops a request that carries neither header, such as one from
        another account's ``curl``.
        """
        host = self.headers.get("Host", "")
        if not _is_loopback(urlsplit(f"//{host}").hostname):
            return f"Host {host!r} is not a loopback name and this server is bound to loopback"
        origin = self.headers.get("Origin")
        if self.command != "GET" and origin is not None and urlsplit(origin).netloc != host:
            return f"a {self.command} from another origin ({origin}) is refused"
        return None

    def _route(self, parts: list[str], query: dict[str, str]) -> tuple[int, Any]:
        store = self.server.store
        match self.command, parts:
            case "GET", ["v0", "version"]:
                version = importlib.metadata.version("actuator")
                return 200, {"actuator": version, "api": "v0", "documents": list(DOCUMENTS)}
            case "GET", ["v0", "jobs"]:
                return 200, {"jobs": [_shown_job(job) for job in store.jobs()]}
            case "POST", ["v0", "jobs"]:
                return 201, _shown_job(store.create(self._body()))
            case "GET", ["v0", "jobs", job_id]:
                return 200, _shown_job(self._job(job_id))
            case "DELETE", ["v0", "jobs", job_id]:
                if not store.remove(job_id):
                    raise _NotFound(f"no job {job_id}")
                return 204, None
            case "GET", ["v0", "jobs", job_id, "log"]:
                return 200, _log(self._job(job_id), store.log_path(job_id), _after(query))
            case "GET", ["v0", "jobs", job_id, "events"]:
                return 200, _events(Path(self._job(job_id)["report"]), _after(query))
            case "GET", ["v0", "jobs", job_id, "metrics"]:
                return 200, _metrics(Path(self._job(job_id)["report"]), _after(query))
            case "GET", ["v0", "jobs", job_id, "phases"]:
                return 200, _phases(Path(self._job(job_id)["report"]), _after(query))
            case "GET", ["v0", "jobs", job_id, "documents"]:
                return 200, _documents(self._job(job_id), store.refusal_path(job_id))
            case "GET", ["v0", "jobs", job_id, "explain"]:
                return 200, _explain(self.server, Path(self._job(job_id)["report"]))
            case "POST", ["v0", "jobs", job_id, "cancel"]:
                self._job(job_id)
                return 200, _shown_job(store.cancel(job_id), job_id)
            case "POST", ["v0", "jobs", job_id, "stop"]:
                self._job(job_id)
                return 200, _shown_job(store.stop(job_id), job_id)
            case "GET", ["v0", "jobs", job_id, "completions"]:
                report = Path(self._job(job_id)["report"])
                return 200, _completions(report, _after(query))
            case "GET", ["v0", "models"]:
                # As committed (it ships in the wheel), with this machine and the model
                # `actuator train` picks for it, both decided by `recipes/hardware.py` (the one
                # rule train applies with no --model); the page displays them and decides
                # nothing. Before any rows are read there is no recipe, so the document is None:
                # LoRA SFT at train's defaults, the train job the page sends without a model.
                # No entry when the list names none for this machine's class: the reason says
                # so, and `id` and `revision` are null. `processes=1`: a train job the page sends
                # is one process, sized for the card it trains on (the first in `gpu_ids`, the
                # one `pin_one_card` pins), as `train` sizes it, not for the smallest visible.
                from actuator.recipes import hardware

                models = Path(str(resources.files("actuator.ui") / "models.json"))
                machine = hardware.detect()
                entry, reason = hardware.default_model(machine, None, processes=1)
                pick = {"id": None, "revision": None} if entry is None else {
                    "id": entry["id"], "revision": entry["revision"]}
                return 200, {
                    **json.loads(models.read_text()),
                    "device": machine.kind,
                    "gpu_memory_gib": list(machine.gpu_memory_gib),
                    "default": {**pick, "reason": reason},
                }
            case "GET", ["v0", "models", "memory"]:
                # The memory estimate per listed model, beside the committed
                # measurements rather than inside them: each model's config.json from the
                # Hugging Face cache, or that one file downloaded when online (absent under
                # HF_HUB_OFFLINE), never its weights; absent on Apple Silicon's GPU lane. With
                # `id` and `revision`, that one model instead (a model the Hub search found).
                from actuator.recipes.memory import model_list

                if query.get("id"):
                    if not query.get("revision"):
                        raise ActuatorRefusal("give revision, the commit of id to estimate")
                    one = [{"id": query["id"], "revision": query["revision"]}]
                    return 200, {"models": model_list(one)}
                models = Path(str(resources.files("actuator.ui") / "models.json"))
                return 200, {"models": model_list(json.loads(models.read_text())["models"])}
            case "GET", ["v0", "export", "types"]:
                # The GGUF types `actuator export --gguf --quant` takes (GGUF_TYPES, in order), each
                # labelled with Actuator's own note on it (GGUF_NOTES; empty where it has none), and
                # export's default, as the export package states them.
                from actuator.actuators.quantize import GGUF_DEFAULT, GGUF_NOTES, GGUF_TYPES

                types = [{"type": kind, "label": GGUF_NOTES.get(kind, "")} for kind in GGUF_TYPES]
                return 200, {"default": GGUF_DEFAULT, "gguf": types}
            case "GET", ["v0", "hub", "models"]:
                return 200, _hub_models(query.get("search", ""), query.get("filter"))
            case "GET", ["v0", "hub", "datasets"]:
                return 200, _hub_datasets(query.get("search", ""))
            case "GET", ["v0", "hub", "datasets", "parts"]:
                return 200, _hub_dataset_parts(query.get("id", ""), query.get("revision") or None)
            case "GET", ["v0", "hub", "token"]:
                return 200, _hub_token()
            case "POST", ["v0", "hub", "token"]:
                return 200, _hub_login(self._body().get("token"))
            case "DELETE", ["v0", "hub", "token"]:
                _hub_logout()
                return 204, None
            case "GET", ["v0", "cache"]:
                return 200, _cache(store.root)
            case "POST", ["v0", "cache", "delete"]:
                return 200, self.server.delete_cached(self._body().get("id"))
            case "GET", ["v0", "recipes"]:
                # The named recipes and each recipe key's JSON schema: the train
                # form's choices and its Advanced fields, from the files and the schema; with
                # each key's `actuator train` flag, so the page can say which of its controls a
                # flag a refusal names is.
                from actuator.recipes.named import flag, listing

                listed = listing()
                for entry in listed["keys"]:
                    entry["flag"] = flag(entry["key"])
                return 200, listed
            case "POST", ["v0", "data", "preview"]:
                return 200, _preview(self._body())
            case "POST", ["v0", "train", "preview"]:
                return 200, _train_preview(self.server, self._body())
            case "GET", ["v0", "doctor"]:
                # This computer as `actuator doctor` reports it, in a process of its own, with
                # ACTUATOR_HOME, the CLI's own variable for the runs folder, set to the folder
                # this server serves, so the report's `home` and the free space of its root are
                # this server's, whatever --root it was given.
                home = {**os.environ, "ACTUATOR_HOME": str(store.root)}
                return 200, _printed(self.server, "doctor", "--json", env=home)
            case "GET", ["v0", "chat"]:
                # What a chat turn may carry for this model: an image only when it reads images,
                # and the thinking switch only when its chat template reads one, starting from
                # the setting its run trained with (`thinking_of`), so the page offers each
                # control for exactly the models that take it. No model is loaded.
                if not query.get("artifact"):
                    raise ActuatorRefusal("give artifact, the model directory to chat with")
                model, (offered, trained) = _chat_model(query["artifact"])
                return 200, {"images": _reads_images(model),
                             "thinking": {"offered": offered, "trained": trained}}
            case "POST", ["v0", "chat"]:
                # `temperature`, `max_tokens` and `thinking` as `actuator chat --temperature
                # --max-tokens --thinking/--no-thinking` take them; absent (or null), the model's
                # own, which ChatServer.reply decides. A missing required key is refused here, as
                # the route above refuses one, before any model loads.
                body = self._body()
                turn = "the conversation so far, oldest first, ending with the user's turn"
                for key, what in (("artifact", "the model directory to chat with"),
                                  ("messages", turn)):
                    if not body.get(key):
                        raise ActuatorRefusal(f"give {key}, {what}")
                for key in ("compare", "thinking"):
                    if body.get(key) not in (None, True, False):
                        raise ActuatorRefusal(f"{key} is true or false, not {body[key]!r}")
                settings = {key: body[key] for key in ("temperature", "max_tokens")
                            if body.get(key) is not None}
                thinking = None if body.get("thinking") is None else bool(body["thinking"])
                model, switch = _chat_model(body["artifact"])
                return 200, self.server.chat(
                    model, body["messages"], switch=switch,
                    compare=bool(body.get("compare")), thinking=thinking,
                    original_messages=body.get("original_messages"), **settings,
                )
        raise _NotFound(f"no route {self.command} {self.path}")

    def _job(self, job_id: str) -> dict[str, Any]:
        summary = self.server.store.get(job_id)
        if summary is None:
            raise _NotFound(f"no job {job_id}")
        return summary

    def _body(self) -> dict[str, Any]:
        """The request's JSON object: every route that reads a body reads its keys from one, so
        a body that is not JSON, or is JSON but not an object, is refused here for all of them."""
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw)
        except ValueError as exc:
            raise ActuatorRefusal(f"the request body is not JSON: {exc}") from None
        if not isinstance(body, dict):
            raise ActuatorRefusal(
                "the request body is JSON but not an object; send this route's keys in one JSON "
                "object"
            )
        return body


def _json(value: Any) -> bytes:
    return json.dumps(_finite(value), allow_nan=False).encode()


def _finite(value: Any) -> Any:
    """``value`` with every non-finite float as ``None``.

    JSON has no ``NaN`` or ``Infinity`` and a browser's ``JSON.parse`` rejects
    both, yet real receipts carry them (``contract.grad_clip.last_raw_norm``
    before any clip). Sent as ``null``; the bytes on disk are unchanged.
    ``allow_nan=False`` at the encoder makes anything this misses fail loudly
    in the server rather than reach the web app as JSON it cannot parse.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _error(code: str, reason: str) -> dict[str, Any]:
    return {"error": {"code": code, "reason": reason}}


def _static(relative: str) -> tuple[bytes, str]:
    """A file from the ``actuator.ui`` package's ``static/`` directory (same wheel)."""
    root = Path(str(resources.files("actuator.ui") / "static")).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise _NotFound(f"no web app file {relative!r}")
    return target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream"


def _after(query: dict[str, str]) -> int:
    """A paged route's ``after``: the row to read from, the ``next`` the previous read answered
    (0, its default, reads from the start); anything but a whole number, 0 or more, is refused."""
    given = query.get("after", "0")
    if not given.isdecimal():
        raise ActuatorRefusal(
            f"after is a row number, 0 or more (the `next` the previous read answered), not "
            f"{given!r}"
        )
    return int(given)


def _log(job: dict[str, Any], path: Path, after: int) -> dict[str, Any]:
    finished = job["status"] == "finished"  # read before the file: then a finished log is final
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    lines = text.split("\n")
    tail = lines.pop()  # "" after a complete line; else a line still being written
    if tail and finished:
        lines.append(tail)
    # A carriage return redraws the line, as a terminal shows it (a converter's progress bar).
    return {"lines": [line.rstrip("\r").rsplit("\r", 1)[-1] for line in lines[after:]],
            "next": len(lines)}


def _events(report: Path, after: int) -> dict[str, Any]:
    # The contract's reader: it reads rollover parts in causal order, leaves a
    # torn last line out until it is complete, and reads no file as no rows.
    from actuator.contract.records import read_audit_log

    rows = read_audit_log(report / "audit.jsonl").rows
    return {"events": list(rows[after:]), "next": len(rows)}


def _shown_job(job: dict[str, Any] | None, job_id: str | None = None) -> dict[str, Any]:
    """A job as the API shows it: its summary (``JobStore``) with ``outcome`` (:func:`_outcome`),
    read from its run on each request and never recorded. ``None``, a job removed since the route
    found it, is the 404 the other job routes give."""
    if job is None:
        raise _NotFound(f"no job {job_id}")
    return {**job, "outcome": _outcome(job)}


def _outcome(job: dict[str, Any]) -> str | None:
    """The run's verdict as one word, as ``actuator explain --json`` gives it in its brief's
    ``heldout.outcome``: ``narrate.heldout_outcome`` on the receipt's held-out block at its
    gate's alpha, called as ``narrate.compile_brief`` calls it (``audit/narrate.py:524-531``).
    The receipt alone is read; the brief's evidence digests are not computed, which would hash a
    run's model files on every listing. ``None`` for a job not finished, or with no receipt or
    no held-out check, and for a receipt this build cannot read (another schema, or not JSON:
    ``GET /v0/jobs/{id}/documents`` refuses it with the reason), so one unreadable record never
    keeps the other jobs from being listed."""
    report = Path(job["report"])
    if job["status"] != "finished" or not (report / "receipt.json").is_file():
        return None  # a receipt is written as its run ends: a finished job's is whole
    from actuator.audit.narrate import heldout_outcome
    from actuator.audit.receipt import read_receipt
    from actuator.eval.stats import ALPHA

    try:
        document = read_receipt(report)
    except (OSError, ValueError):  # unreadable, not JSON, or another schema (ReceiptError)
        return None
    block = document.get("heldout")
    if not block:
        return None  # no held-out check, so explain's brief has no word either
    return heldout_outcome(block, alpha=dict(document.get("ship_gate") or {}).get("alpha", ALPHA))


def _documents(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    """Each document the job's report holds, its refusal record and its recipe, or null. A job
    that never started never wrote its report (the server chose a fresh path for it), so all five
    are null.

    ``recipe`` is the text of the run's ``recipe.yaml``, the recipe ``actuator train`` (and
    ``actuator resume``) writes into its run folder before it runs it, as written; a report with
    none (a recipe, workflow, search, generate or export job's) has null. ``refusal`` is what the job's CLI wrote to ``ACTUATOR_REFUSAL_FILE`` (``refusal_file``,
    ``errors.refusal_record``) as it ended on a refusal or a failure it names, read only for a job
    whose process ended with a non-zero exit: then it has finished, and its process wrote the
    file as it exited, so the file is whole; a job that succeeded shows none, whatever a process
    it started left there. A job with no exit code (never run, or lost) shows none. A file that is
    not one JSON object is refused, as the other documents' readers refuse theirs."""
    report = Path(job["report"])
    refusal = None
    if job["exit_code"] not in (None, 0) and refusal_file.is_file():
        try:
            refusal = json.loads(refusal_file.read_text(encoding="utf-8"))
        except ValueError as exc:  # not UTF-8, or not JSON
            raise ActuatorRefusal(f"{refusal_file} is not a refusal record: {exc}") from None
        if not isinstance(refusal, dict):
            raise ActuatorRefusal(f"{refusal_file} is not a refusal record: it holds no object")
    receipt = qualification = search = None
    if (report / "receipt.json").is_file():
        from actuator.audit.receipt import read_receipt, verify_receipt

        receipt = read_receipt(report)
        # Integrity travels inside the document, as the other two readers carry
        # it: the checks `explain` prints as MISMATCH and exits 2 on.
        receipt["integrity_problems"] = verify_receipt(report, receipt)[1]
    if (report / "qualification.json").is_file():
        from actuator.recipes.workflow import explain_workflow_dir

        qualification = explain_workflow_dir(report)[1]
    if (report / "search.json").is_file():
        from actuator.search.document import read_search

        search = read_search(report)
    from actuator.recipes.train import RECIPE_FILENAME

    written = report / RECIPE_FILENAME
    recipe = written.read_text(encoding="utf-8") if written.is_file() else None
    return {"receipt": receipt, "qualification": qualification, "search": search,
            "refusal": refusal, "recipe": recipe}


def _metrics(report: Path, after: int) -> dict[str, Any]:
    """The rows of the run's ``metrics.jsonl`` (one JSON object per trainer log event; every
    further number TRL logs under ``extra``) from row ``after`` on (:func:`_rows`)."""
    return _rows(report / "metrics.jsonl", after)


def _phases(report: Path, after: int) -> dict[str, Any]:
    """The rows of the run's ``phases.jsonl`` (one JSON object as each of its stages starts and
    ends, written by ``recipes/flows.py``: ``phase``, ``state``, ``at``, and a download's bytes)
    from row ``after`` on (:func:`_rows`), as the metrics are paged."""
    return _rows(report / "phases.jsonl", after)


def _completions(report: Path, after: int) -> dict[str, Any]:
    """The rows of the run's ``completions.jsonl`` (the answers TRL logged while an RL run
    trained, with their rewards) from row ``after`` on (:func:`_rows`)."""
    from actuator.cli.launch import COMPLETIONS_FILE

    return _rows(report / COMPLETIONS_FILE, after)


def _rows(path: Path, after: int) -> dict[str, Any]:
    """A JSON-lines file's rows from row ``after`` on, as ``_log`` reads lines: a last line not
    yet ended by its newline is a row still being written, left out until it is complete. No
    file (a run that has not started training, or a job that writes none) is no rows."""
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    complete = text.split("\n")[:-1]  # the last piece is "" after a complete row
    return {"rows": [json.loads(line) for line in complete[after:]], "next": len(complete)}


def _hub() -> Any:
    """``huggingface_hub``, which the [trl] extra installs; refused by name when absent."""
    try:
        import huggingface_hub
    except ModuleNotFoundError:
        raise ActuatorRefusal(
            "This needs huggingface_hub, which the trl extra installs: pip install 'actuator[trl]'"
        ) from None
    return huggingface_hub


def _hub_call(function: Any, *args: Any, **kwargs: Any) -> Any:
    """``function(...)``, its failure in plain words where the user can act on it (no network,
    a gated model, a full disk: ``errors.plain_error``), else raised as it is."""
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        plain = plain_error(exc)
        if plain is None:
            raise
        raise ActuatorRefusal(plain) from exc


#: Bytes per value of each safetensors dtype (the safetensors format's dtypes), for a model's
#: download size from the parameter counts the Hub lists by dtype.
_DTYPE_BYTES = dict.fromkeys(("F64", "I64", "U64"), 8) | dict.fromkeys(("F32", "I32", "U32"), 4)
_DTYPE_BYTES |= dict.fromkeys(("F16", "BF16", "I16", "U16"), 2)
_DTYPE_BYTES |= dict.fromkeys(("F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL"), 1)


#: The Hub's pipeline tags the model search looks in: a model that writes text, and one that
#: reads images and writes text, as the Hub tags the vision families a run on image rows trains.
_SEARCHED_TAGS = ("text-generation", "image-text-to-text")


def _hub_models(search: str, filter_: str | None = None) -> dict[str, Any]:
    """Hub model search (``hf models ls --search``): ``list_models`` for the models of each tag
    of :data:`_SEARCHED_TAGS` whose name holds ``search``, most downloaded first, twenty at most,
    and which carry the tag ``filter_`` when given (``list_models``'s ``filter``: the page's
    search for a model to train sends ``safetensors``, the Hub's tag for a repository that holds
    such files, as ``hf models ls --filter safetensors`` does; the lookup of one model by its id
    sends none).
    ``list_models`` takes one ``pipeline_tag`` (huggingface_hub 1.32.0 ``hf_api.py:2420``, sent
    as one query value, ``:2562-2563``), so it is asked once a tag, each answer the Hub's own
    twenty most downloaded, and the two are ranked together by downloads: the twenty most
    downloaded of both are among them. Each with its current
    commit (``sha``, to pin as a train job's ``model``), whether it is gated, and its size from
    the parameters its safetensors files hold (``safetensors``: per dtype), which the page
    compares with the free disk before anything is downloaded; null where the Hub lists no
    safetensors or a dtype not in :data:`_DTYPE_BYTES`."""
    hub = _hub()
    if not search.strip():
        raise ActuatorRefusal("give search, words in the name of the model to look for")
    found = _hub_call(
        lambda: sorted(
            (
                model
                for tag in _SEARCHED_TAGS
                for model in hub.list_models(
                    search=search.strip(),
                    filter=filter_ or None,
                    pipeline_tag=tag,
                    sort="downloads",
                    limit=20,
                    expand=["downloads", "likes", "gated", "sha", "safetensors"],
                )
            ),
            # A count the Hub does not give (null in the answer, as the contract allows) ranks last.
            key=lambda model: (model.downloads is not None, model.downloads or 0),
            reverse=True,
        )[:20]
    )
    models = []
    for model in found:
        counts = dict(getattr(model.safetensors, "parameters", None) or {})
        size = (
            sum(n * _DTYPE_BYTES[dtype] for dtype, n in counts.items())
            if counts and set(counts) <= set(_DTYPE_BYTES)
            else None
        )
        models.append(
            {
                "id": model.id,
                "revision": model.sha,
                "downloads": model.downloads,
                "likes": model.likes,
                "gated": bool(model.gated),
                "parameters": getattr(model.safetensors, "total", None),
                "size_bytes": size,
            }
        )
    return {"models": models}


def _hub_datasets(search: str) -> dict[str, Any]:
    """Hub dataset search (``hf datasets ls --search``), as :func:`_hub_models` searches models:
    ``list_datasets`` for datasets whose name holds ``search``, most downloaded first, twenty at
    most, each with its current commit (``sha``, to pin as ``owner/name@revision``) and whether
    it is gated."""
    hub = _hub()
    if not search.strip():
        raise ActuatorRefusal("give search, words in the name of the dataset to look for")
    found = _hub_call(
        lambda: list(
            hub.list_datasets(
                search=search.strip(),
                sort="downloads",
                limit=20,
                expand=["downloads", "likes", "gated", "sha"],
            )
        )
    )
    return {
        "datasets": [
            {
                "id": dataset.id,
                "revision": dataset.sha,
                "downloads": dataset.downloads,
                "likes": dataset.likes,
                "gated": bool(dataset.gated),
            }
            for dataset in found
        ]
    }


def _hub_dataset_parts(dataset: str, revision: str | None) -> dict[str, Any]:
    """The configurations of the Hub dataset ``dataset`` at ``revision`` (its default branch when
    absent), each with its splits, as the data step lists them (``rows.dataset_parts``), so a
    train job can name one as ``owner/name/config/split@revision``, the form it reads
    (``rows.hub_parts``). The data step asks the Hub for access first and refuses a gated,
    missing or unreachable dataset in the words ``actuator train`` uses for it
    (``ActuatorRefusal``, a 400 here, as the models route's refusals are)."""
    if not dataset.strip():
        raise ActuatorRefusal("give id, the Hub dataset (owner/name) whose parts to list")
    from actuator.data.rows import dataset_parts

    return {"configs": dataset_parts(dataset.strip(), revision=revision)}


def _hub_token() -> dict[str, Any]:
    """Whether a Hugging Face token is saved on this computer (``get_token``: ``HF_TOKEN``, else
    the token file ``hf auth login`` writes), and whose it is (``whoami``; null when the Hub
    cannot be asked or no longer takes it). The token itself is never sent back."""
    hub = _hub()
    token = hub.get_token()
    if token is None:
        return {"saved": False, "name": None}
    try:  # cached per token: the Hub limits this route strictly (hf_api.py:2378-2383, 1.32.0)
        name = hub.whoami(token=token, cache=True).get("name")
    except Exception:  # noqa: BLE001 - offline, or a token the Hub no longer takes: unconfirmed
        name = None
    return {"saved": True, "name": name}


def _hub_login(token: Any) -> dict[str, Any]:
    """``hf auth login`` with the token given (``huggingface_hub.login``, which checks it with
    the Hub and saves it where every job on this computer reads it), then :func:`_hub_token`."""
    hub = _hub()
    from huggingface_hub.errors import HfHubHTTPError

    if not isinstance(token, str) or not token.strip():
        raise ActuatorRefusal(
            "give token, an access token from https://huggingface.co/settings/tokens"
        )
    try:
        hub.login(token=token.strip(), add_to_git_credential=False)
    except ValueError as exc:  # login's own refusal: an organization's token (_login.py:426-427)
        raise ActuatorRefusal(f"The Hugging Face Hub did not take this token: {exc}") from None
    except Exception as exc:
        # A token the Hub does not know: whoami's 401 (hf_api.py:2361-2377, 1.32.0), which
        # plain_error would read as a model it may not fetch.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(exc, HfHubHTTPError) and status == 401:
            raise ActuatorRefusal(
                "The Hugging Face Hub did not take this token: it is not a valid token. Copy one "
                "from https://huggingface.co/settings/tokens and enter it again."
            ) from None
        plain = plain_error(exc)
        if plain is None:
            raise
        raise ActuatorRefusal(plain) from exc
    return _hub_token()


def _hub_logout() -> None:
    """``hf auth logout``: huggingface_hub's ``logout``, which deletes every token saved on this
    computer (the token file and the stored tokens) and then erases the Hub's entry from git's
    credential helper; with nothing saved, it does nothing (1.32.0 ``_login.py:120-159``). Judged
    by what it leaves: a token still found (``get_token``: ``HF_TOKEN`` in the environment, a
    Colab secret, or a file it could not delete) is refused in ``logout``'s own words; none is
    signed out, even when the git step after the deletion failed (no git here)."""
    hub = _hub()
    try:
        hub.logout()
    except OSError as exc:
        if hub.get_token() is not None:
            raise ActuatorRefusal(" ".join(str(exc).split())) from None


def _disk(path: Path) -> dict[str, Any]:
    """Free and total bytes of the disk ``path`` is on (or would be made on)."""
    where = path
    while not where.exists() and where != where.parent:
        where = where.parent
    usage = shutil.disk_usage(where)
    return {"path": str(path), "free_bytes": usage.free, "total_bytes": usage.total}


def _cache(root: Path) -> dict[str, Any]:
    """The downloaded models (``hf cache ls``: ``scan_cache_dir``), largest first, each with its
    size on disk and cached revisions (newest first), and the free space of the disks downloads
    and jobs are written to. Each model's ``downloaded``: those of its revisions whose weight
    files are all in the cache, so on this computer and ready to load, by the model list's own
    test (:func:`actuator.recipes.memory.downloaded`: huggingface_hub's ``try_to_load_from_cache``
    of the checkpoint's index and of each file it lists). A model whose cache holds only other
    files (the ``config.json`` and index the memory estimate reads, or a download that stopped
    part way) has none."""
    hub = _hub()
    from huggingface_hub import constants

    from actuator.recipes.memory import downloaded

    cache = Path(constants.HF_HUB_CACHE)
    try:
        info = _hub_call(hub.scan_cache_dir)
    except hub.CacheNotFound:  # nothing downloaded yet
        repos, size = [], 0
    else:
        repos, size = [r for r in info.repos if r.repo_type == "model"], info.size_on_disk
    models = []
    for repo in sorted(repos, key=lambda r: r.size_on_disk, reverse=True):
        revisions = [  # newest first
            revision.commit_hash
            for revision in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
        ]
        models.append(
            {
                "id": repo.repo_id,
                "size_bytes": repo.size_on_disk,
                "revisions": revisions,
                # newest first: the one a model picked from here is pinned to
                "downloaded": [
                    commit for commit in revisions if downloaded(f"{repo.repo_id}@{commit}")
                ],
            }
        )
    return {
        "cache": str(cache),
        "size_bytes": size,
        "models": models,
        "disks": {"downloads": _disk(cache), "jobs": _disk(root)},
    }


def _preview(body: dict[str, Any]) -> Any:
    """The data step's ``preview`` (``actuator/data/rows.py``) of what a train job would read,
    with the ``columns`` mapping it would carry: ``source``, a file on this computer or a Hub
    dataset id; or ``source_text``, the page's pasted or chosen rows, saved for the read under
    their ``source_name`` as a train job saves them (the name, not a temporary one, is what a
    refusal then names). ``goal``, a train job's goal, is passed as the preview's ``method``, so
    the rows are read by that goal's fields as the job will read them (absent: the default
    order). The answer carries ``targets``, every name a mapping may give a column
    (``rows.TARGETS``), which the page's mapping offers. Its refusals are the data step's own
    words."""
    from actuator.data.rows import TARGETS, preview

    columns, method = body.get("columns") or None, body.get("goal")

    def read(source: str | Path) -> Any:
        return _shown({**preview(source, columns=columns, method=method), "targets": list(TARGETS)})

    if body.get("source_text") is None:
        if not body.get("source"):
            raise ActuatorRefusal("give source (a file on this computer or a Hub dataset id) "
                                  "or source_text (the rows themselves)")
        return read(str(body["source"]))
    name = Path(body.get("source_name") or "source.jsonl").name or "source.jsonl"  # never a path
    train_suffix(name)  # a name whose suffix the data step does not read is refused
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_text(body["source_text"], encoding="utf-8")
        try:
            return read(path)
        except ActuatorRefusal as exc:  # it names the file; the temporary folder means nothing
            raise ActuatorRefusal(str(exc).replace(folder + os.sep, "")) from None


def _shown(answer: dict[str, Any]) -> Any:
    """A preview as JSON holds it. The raw rows of a column set no shape matches (``preview``'s
    ``sample`` then) can carry values JSON has no type for, a Hub dataset's date or bytes
    column: each is shown as its text, the rule the data step itself applies to the Hub rows
    it records (``rows.hub_rows``, ``json.dumps(..., default=str)``). The rows train reads are
    the data step's, untouched by this."""
    return json.loads(json.dumps(answer, default=str))


def _chat_model(artifact: Any) -> tuple[str, tuple[bool, bool | None]]:
    """``artifact`` resolved, when it holds a model chat can load, and its thinking switch,
    ``(offered, trained)`` as the inference adapter's ``thinking_of`` reads them; else the refusal.
    The one place both chat routes read the folder: a folder without ``config.json`` is refused
    as ``actuator chat`` refuses it, and one whose configuration, tokenizer or processor cannot
    be read (``thinking_of`` reads them, and raises ``OSError`` where none loads) is refused
    naming it, as ``actuator chat`` refuses that one (``cli/chat.py`` ``_loading``); one whose
    configuration transformers does not know (its ``ValueError``), in the CLI's words for it
    (``errors.plain_error``). A model that loads afterwards (``ChatServer``) reads those same
    files through the same reader."""
    model = Path(str(artifact)).expanduser().resolve()
    if not (model / "config.json").is_file():
        raise ActuatorRefusal(
            f"{artifact} is not a model directory (no config.json). Give a run's "
            f"export-native directory, or any save_pretrained model directory."
        )
    from actuator.adapters.inference.chat import thinking_of

    try:
        switch = thinking_of(model)
    except OSError as exc:
        raise ActuatorRefusal(
            f"{artifact} holds no model chat can load ({' '.join(str(exc).split())}). Give a "
            f"run's export-native directory, or any save_pretrained model directory."
        ) from None
    except ValueError as exc:
        plain = plain_error(exc)
        if plain is None:
            raise
        raise ActuatorRefusal(plain) from None
    return str(model), switch


def _reads_images(model: str) -> bool:
    """Whether the model directory ``model`` reads images: it holds a saved processor
    (``adapters/loading.holds_processor``), which Actuator's export of a run on rows with images
    holds and a text export does not. ``transformers serve``, which ``ChatServer`` runs, loads a
    directory's processor with ``AutoProcessor`` and gives a turn's images to a model loaded with
    one (transformers 5.15.1 ``cli/serving/model_manager.py:225-234``, ``:427-428``)."""
    from actuator.adapters.loading import holds_processor

    return holds_processor(model)


#: The content parts ``transformers serve`` reads as an image in a chat turn: the chat
#: completions part and the Responses API part (transformers 5.15.1 ``cli/serving/utils.py:1220``).
_IMAGE_PARTS = ("image_url", "input_image")


def _carries_image(messages: Any) -> bool:
    """Whether a turn's ``messages`` hold an image: a content part of :data:`_IMAGE_PARTS`."""
    if not isinstance(messages, list):
        return False  # not a conversation: the chat server's own refusal says so
    return any(
        isinstance(part, dict) and part.get("type") in _IMAGE_PARTS
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


#: Why a request is refused once the server is stopping.
_STOPPING = "the server is stopping; start it again"


def _signalled(groups: list[int], signum: int) -> list[int]:
    """``signum`` to each process group of ``groups``; the ones that still had a process to
    signal (``jobs._stop``'s rule for a group that is gone, or holds only zombies)."""
    left = []
    for pgid in groups:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signum)
            left.append(pgid)
    return left


def _printed(
    server: JobAPIServer, *words: str, stdin: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The one JSON object ``actuator <words>`` printed (``server.cli``), passed through as printed,
    when it exited 0, or 2, the CLI's code for a refusal (a dry run prints its refusal inside its
    object). An exit of 2 with no object is refused before the command began, with the last line
    it printed (argparse's sentence for a value it does not take); any other end is a defect,
    the command's stderr on this server's stderr."""
    done = server.cli(*words, stdin=stdin, env=env)
    try:
        printed = json.loads(done.stdout)
    except ValueError:
        printed = None
    if isinstance(printed, dict) and done.returncode in (0, 2):
        return printed
    said = done.stderr.strip().splitlines()
    last = said[-1].strip() if said else ""
    if done.returncode == 2:
        raise ActuatorRefusal(last or f"actuator {words[0]} refused and printed no reason")
    sys.stderr.write(done.stderr)
    raise RuntimeError(f"actuator {words[0]} exited {done.returncode} without printing its JSON "
                       f"object{f': {last}' if last else ''}")


def _train_preview(server: JobAPIServer, body: Any) -> dict[str, Any]:
    """What a train job would run, before anything trains: ``actuator train ... --dry-run --json``
    with the flags ``POST /v0/jobs`` builds for the same request (``jobs.job_request``; its
    ``kind`` and ``out`` are not read), as a subprocess (``server.cli``), as the explain route
    runs ``explain``. A dry run writes the data split its recipe names under its ``--out``, so
    that folder, and a pasted body saved as a train job saves it, are in a temporary folder that
    is removed before this answers: the paths in the answer name it and no longer exist. Its
    object, passed through: ``recipe``, ``command``, ``out``, ``estimate`` and ``refused``, the
    refusal record of what ``actuator train`` would refuse (exit 2), else null."""
    with tempfile.TemporaryDirectory() as folder:
        source, text, flags = job_request("train", body, Path(folder))
        if text is not None:
            Path(source).write_text(text)
        out = str(Path(folder) / "out")
        return _printed(
            server, *COMMANDS["train"], source, *flags, "--dry-run", "--json", "--out", out
        )


def _explain(server: JobAPIServer, report: Path) -> dict[str, Any]:
    """``actuator explain`` run as subprocesses (``server.cli``), twice: the text form gives
    ``lines`` (its stdout then stderr, what a terminal shows) and
    ``exit_code``; ``--json`` gives ``document``. For a report not written yet
    (a job that never started, or has not got that far) that is exit 2 and the
    path ``explain`` found no report at; for a run a refusal ended, exit 2 and that
    refusal."""
    text = server.cli("explain", str(report))
    as_json = server.cli("explain", str(report), "--json")
    try:
        document = json.loads(as_json.stdout)
    except ValueError:
        document = None
    return {
        "exit_code": text.returncode,
        "lines": text.stdout.splitlines() + text.stderr.splitlines(),
        "document": document if isinstance(document, dict) else None,
    }
