# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""FastAPI + SSE backend for ``actuator serve`` and the Actuator Studio web/desktop app.

Interactive endpoints (recipe preview, validation, doctor, explain, model catalog,
data preview, warm adapter-toggled streaming chat) execute in-process for sub-50 ms
responsiveness. Heavy GPU jobs run in isolated worker subprocesses via :class:`JobStore`.

Security defaults to loopback-only with per-start constant-time token verification
(``Authorization: Bearer <token>`` or ``HttpOnly; SameSite=Lax`` cookie), ``Host`` and
``Origin`` validation, and strict finite JSON serialization (non-finite floats encoded
as ``null``). Remote attach is strictly opt-in (``allow_remote=True``) and still
enforces the bearer token on every route.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import hmac
import importlib.util
import ipaddress
import json
import math
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import suppress
from http import cookies
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from actuator.errors import (
    ActuatorRefusal,
    as_refusal,
    install_command,
    plain_error,
    refusal_record,
)
from actuator.server import download
from actuator.server.addons import ADDONS_BY_NAME, AddonManager
from actuator.server.chat import (
    ChatSessionManager,
    coded,
    context_length,
    detect_local_models,
    inspect_chat_artifact,
    validate_chat_steering,
)
from actuator.server.exports import RUN_GGUF, export_options, export_quality
from actuator.server.jobs import (
    COMMANDS,
    KEEPS,
    JobStore,
    NotFinished,
    ShutdownSignal,
    Stopping,
    _doc_requests_vocab_trim,
    _is_trim_vocab_enabled,
    _now,
    _yaml_file_requests_vocab_trim,
    export_form,
    job_request,
    options,
    parse_argv,
    parse_surgery_event,
    tail_file,
    train_suffix,
)
from actuator.server.learned import WAIT as LEARN_WAIT
from actuator.server.learned import Learned
from actuator.server.summary import gate_words, summarize, verified

try:
    from fastapi import Request, UploadFile
except ModuleNotFoundError:  # pragma: no cover - optional [app] extra
    Request = Any  # type: ignore[assignment,misc]
    UploadFile = Any  # type: ignore[assignment,misc]

DOCUMENTS = (
    "actuator.receipt/v1",
    "actuator.quantized/v1",
    "actuator.diff/v1",
    "actuator.pipeline/v1",
    "actuator.search/v1",
    "actuator.brief/v1",
    "actuator.refusal/v1",
)

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' http: https:"
)

UPLOAD_EXTENSIONS = frozenset(
    {
        ".jsonl",
        ".json",
        ".csv",
        ".parquet",
        ".txt",
        ".md",
        ".markdown",
        ".pdf",
        ".docx",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }
)
DOCUMENT_EXTENSIONS = frozenset({".pdf", ".docx", ".md", ".markdown", ".txt"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_QUALITY_THREADS = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="actuator-quality"
)
"""``GET /v0/jobs/{id}/quality``'s own threads: the first answer for a file reads all of it, and a
page with many exports asks for each at once, so that reading waits here instead of in the pool
every other route's work runs in."""

_TAURI_ORIGINS = frozenset(
    {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}
)

_DTYPE_BYTES = (
    dict.fromkeys(("F64", "I64", "U64"), 8)
    | dict.fromkeys(("F32", "I32", "U32"), 4)
    | dict.fromkeys(("F16", "BF16", "I16", "U16"), 2)
    | dict.fromkeys(("F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL"), 1)
)
_SEARCHED_TAGS = ("text-generation", "image-text-to-text")
PROGRESS_SECONDS = 1.0
"""How often ``/v0/events`` looks at a running job's progress, sending it when it moved."""
HUB_META_TIMEOUT = 5.0
"""Bounded HTTP timeout (seconds) for server-side Hugging Face Hub metadata lookups."""
PREVIEW_WAIT = LEARN_WAIT
"""Maximum seconds ``POST /v0/train/preview`` waits on network Hub lookups before answering with
plan/memory unknown while metadata finishes loading in the background."""
_HUB_TOKENIZER_FILES = (
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "special_tokens_map.json",
)
_HUB_TIMEOUTS_CONFIGURED = False
_HUB_TIMEOUTS_LOCK = threading.Lock()
API_GUIDE = """Local and remote-attachable API for Actuator Studio: in-process recipe preview, \
validation, hardware diagnostics, real-time SSE job streaming, multipart binary uploads, warm \
adapter-toggled Compare Chat, and 1-click add-on installation.

**Job summary.** Every listing and stream of a job (`GET /v0/jobs`, `GET /v0/jobs/{job_id}`, \
`POST /v0/jobs`, `GET /v0/projects`, and the job frames of `/v0/events` and \
`/v0/jobs/{job_id}/stream`) sends the job's record with:

- `outcome`: the held-back verdict of the run's record, `better`, `same`, `worse`, `no_change`, \
`too_few` (fewer than 5 rows held back, so no result could be told apart from chance), \
`generation_warning` (also when the record's gate saw answers that do not end properly and \
there is no held-back comparison) or `nothing_compared`; a pipeline's, `completed`; a search's, \
its record's result: `qualified`, `not_qualified`, `indeterminate` or `failed`; a conversion's \
(`convert`), `passed` (every check it ran passed) or `blocked` (`blocked_by` lists the checks \
that held its model back: `chat`, `long_context`, `verdict`); `unverified` when the record does \
not verify (a file it rests on changed after the run wrote it, or the record cannot be read); \
`null` until the job has finished, or where it wrote no run record.
- `ended`: `null` while queued or running; else `completed`, `stopped` (Stop and Keep), \
`cancelled`, `refused` (the command refused before its run began, and wrote why: it logged no \
step and started no phase but a download that finished), `failed` (it exited with an error, a \
refusal written after its run \
began among them, or its process never started), `lost` (the server stopped while it ran) or, \
for a conversion, `paused` (it was paused, saved its place and can be resumed in place, \
`POST /v0/jobs/{job_id}/resume`).
- `stopped_at`: where a job that `failed` after its run began, or was `stopped` and kept, \
stopped, `{"phase", "step", "total_steps"}`: the phase it was in (`download`, \
`measure_original`, `train`, `measure_trained`, `save`, `export`; `null` where it stopped between \
phases) and its last logged step and planned steps, each `null` where it did not record it; \
`null` otherwise; a conversion's, for one that ended before its checks did, adds `convert` \
(as in `progress`), its `phase` the stage or check it was in. Why a failed job stopped is its \
refusal record (`GET /v0/jobs/{job_id}/documents`), where it wrote one.
- `model`: `true` when the job ended (`completed` or `stopped`) keeping a model, the one chat, \
export and judging use: a run's, the folder its record names (its export, or what its gate \
held back); a search's, its chosen try's export; a merge's, refusal removal's, rotation's, \
pruning's, or pipeline's, the model it wrote; a conversion's, the model it rebuilt once its \
checks have reported (held back from export where one blocked it); `false` otherwise.
- `model_adapter`: `true` when that model is a LoRA adapter alone (no `config.json` of its own), \
which a pipeline merges onto its original (a `merge` stage) before it shrinks it; `false` \
otherwise.
- `counts`: `{"n", "better", "same", "worse", "held_back"}`, the held-back rows of the verified \
record that were judged (`n`) and how they came out, and how many the run held back \
(`held_back`, more than `n` when a fixed sample of them was judged; `null` when the record does \
not say); `null` otherwise.
- `progress`: a running job's `{"step", "total_steps", "fraction", "loss", "eta_seconds", \
"phase", "download"}` from the rows it logged, each `null` until logged (`eta_seconds` is the \
run's own estimate from its measured step rate, cleared to `null` once training steps finish so \
post-training scoring never shows a stale countdown; `phase` is the newest active phase name \
such as `download`, `measure_original`, `train`, `measure_trained`, `save` or `export`; a refusal removal that logs \
tries rather than steps has `step` and `total_steps` as the try it reached and the tries planned, \
and `phase` `search`, `save` or `measure_trained`); \
`download` is `{"bytes_done", "bytes_total"}` while the run is getting its model (the newest \
phase it started is `download`), `bytes_total` `0` where nothing was counted (all of it already \
on this computer, or before the first count), and `null` otherwise; `null` when not running. \
Reward-driven backprop-free runs (such as Evolution Strategies, where `loss` is `null`) also \
include logged reward progress fields when present: `reward_mean`, `reward_std`, `reward_min`, \
`reward_max`, `gen_len_mean`, `zero_variance_steps`, `eval_reward`, and `total_rollouts`. \
A conversion's adds `convert`: its stages (`plan`), the stage it is in, its tokens, speed, \
memory, time left for the stage and the whole run, and the check it is running (`checking`); \
its `fraction` is of every stage's tokens and its `step` the stage's.
- `artifact`: a completed export's `{"path", "size_bytes"}` (its one GGUF file, else the folder \
it wrote; `GET /v0/jobs/{job_id}/artifact` downloads it, a folder as one `.zip`), or a completed \
pipeline's (or its `resume`'s) last artifact as its verified receipt names it (`final_artifact`: \
the smaller copy, or the model it ended on); absent otherwise.
- `resumable`: `true` when a training run's or pipeline's job has ended and `actuator resume` \
would resume it now (a training run wrote its recipe, has no receipt, and holds a checkpoint \
written in full; a pipeline wrote `pipeline.yaml` without a completed receipt), so a `resume` \
job with `job` set to it starts; for a conversion, when it ended before its checks reported \
with a place saved, so `POST /v0/jobs/{job_id}/resume` carries it on in place; `false` \
otherwise. A `resume` job for a run that cannot resume is refused, saying why, before any \
process starts. `resume_step`: the training step of the checkpoint it would resume from, where \
the checkpoint's name says it (`checkpoint-50`); `null` otherwise.
- `cancel_requested`: `true` from the moment a cancel of a running job is accepted until the job \
has finished (its process is being ended; `ended` then says how it ended), as `stop_requested` \
is `true` once Stop and Keep is accepted; absent otherwise. Each is sent at once, in \
`job.updated` and the job stream's `status`.
- `run_number`: the run's number in its project, `Run 3`, given when the job is created and \
never changed: one more than the highest that project has ever given, so a number is never \
given twice, after a run is removed or the server restarts (runs recorded before numbers were \
kept were numbered once, in the order they were made). Set for every kind a project lists as a \
run (`train`, `recipe`, `pipeline`, `resume`, `search`, `eval`, `merge`, `abliterate`, `convert`, \
`steer`, `compress-rotate`, `compress-prune`, `compress-recover`, `compress-draft-head`, \
`compress-search`); `null` for the jobs \
made on a run (`export`, `push`, `diff`, `generate`, `data-validate`, `data-split`, `data-filter`).
- `trains_to_end`: `true` while a training run (`train`, `recipe`, `resume`) runs on a Mac \
engine method that does not read Stop and Keep (such as DPO, ORPO, or GRPO on MLX; MLX SFT and ES \
support Stop and Keep and Resume), so it trains to its end (`POST /v0/jobs/{job_id}/stop` is \
refused for it); absent otherwise.
- Optional audit and training summaries (`safety_audit`, `epistemic`, `redteam`, `surgery`, \
`training_summary`): concise aggregate summaries attached from a verified `receipt.json` only \
when present (never raw red-team transcripts).

**A run outlives its server.** A job's process keeps running when its server stops without \
ending it (killed, or crashed), and the next server on the same folder takes it up: it is \
`running`, with its `progress`, can be stopped and kept or cancelled, and ends as it ends. A \
job is `lost` only where its process had ended when the next server looked, leaving no exit \
code, or where a process of it could not be ended; one that ended with its code is finished with that code, at the time it ended. A process \
is taken up, or signalled, only when it is the job's own: its start time (and on Linux the boot) \
are the ones recorded, and its command line names Actuator's job runner and the job's own id. \
On Linux and macOS a job's training never outlives the job's process unseen: when that process \
is ended from outside (a person, or the system for lack of memory), what it started is ended \
too, the job ends `failed` (or `lost`, for a job taken up) and its log says how it was ended. \
On Windows Actuator does not yet end what such a process started: its training can go on until \
it ends by itself, and the job ends `failed` (or `lost`, for a job taken up). Cancel ends the \
job's process and everything it started (on Windows only while that process still runs), and on \
Linux and macOS a job reads `cancelled` only once nothing of it runs.

**Refusals.** A refused request answers 400 with `{"error": {"code", "reason"}, "refusal"}`. \
`code` is the refusal's own: `out_of_memory`, `gated_model`, `hub_denied`, `hub_unreachable`, \
`offline_missing`, `disk_full`, `columns_unknown`, `reward_needed`, `no_chat_template`, \
`export_tools_missing`, `ollama_missing`, `ollama_name_taken` (Ollama already has a model of \
the name asked for, facts `{"names"}`), `ollama_name_invalid` (a name Ollama does not take, \
facts `{"name"}`), `engine_missing`, `engine_unavailable` (an engine \
this computer cannot run at all), `addon_missing` (an add-on other than the engine), \
`model_unsupported` (a model that cannot train the examples or answer as asked), \
`model_parts_unsupported` (a model with picture or sound parts beside its language model, which \
the Mac engine cannot train; facts `{"model", "parts"}`, each part `vision` or `audio`), \
`chat_busy`, `no_model`, \
`images_unsupported`, `images_in_compare`, `image_unreadable`, `no_original_model`, \
`thinking_unsupported`, `conversation_full`, `canary_unscored` (a requested canary, safety, or \
epistemic check cannot run while evaluation is turned off or set to a mode that does not score \
it), \
`steering_invalid` (invalid steering strength, incompatible steering vector dimensions, or a \
steering artifact outside the server's runs directory), `setting_unknown` (a job request holding a field \
its kind does not take, facts `{"kind", "settings"}`), `budget_infeasible` (target VRAM below \
physical floor), `calibration_eval_overlap` (calibration and evaluation data resolve to the \
same source), `compat_conflict` (incompatible block options or artifact types), \
`order_violation` (pipeline stages declared in an invalid sequence), `hardware_unsupported` \
(target runtime or precision requires hardware this computer does not have), or `refused` for \
any other. `refusal`, present \
where the refusal says more, is its record `{"schema": "actuator.refusal/v1", "code", "message", \
"facts", "remedies", "plain"}`: `message` is the command line's sentence; `plain`, present for \
every code but `refused`, is one sentence for a person using the app, made from the code and \
facts alone, naming no flag, command, library or file path, and no setting key but the one a \
`setting_unknown` refusal is about. Each remedy is one of \
`{"recipe": NAME}`, `{"set": {KEY: VALUE}}`, `{"choose": "model" | "data" | "reward"}`, \
`{"command": "..."}` or `{"addon": NAME}` (install that add-on: `POST /v0/addons/NAME/install`), \
an add-on named only where installing it makes the thing work on this computer. A chat \
stream's `error` event carries `{"code", "reason"}` and the same `plain`, said of a chat. A job request with a field its kind does not take \
is refused, naming the field and `GET /v0/jobs/options?kind=KIND`, which lists the ones it takes. \
What an add-on installs is named by that add-on where something needs it: `merge` (model \
merging, and a recipe's `merge_back`), `heretic` (opt-in external refusal removal backend), \
`science` (symbolic math, unit conversion, chemistry, and scientific computation verifiers: SymPy, \
Pint, RDKit, SciPy), `vllm-export` (vLLM \
quantization, kept in its own environment), `vllm` (vLLM itself, which the check of a copy made \
for vLLM runs in; Linux only), `speculative` (SpecForge EAGLE-3/MTP draft-head training, kept in \
its own isolated Linux CUDA environment), `unsloth` (the Unsloth engine), and `engine` for the \
Hugging Face sign-in, Hub datasets, lm-eval's benchmarks and llama.cpp's tools (GGUF and Ollama \
exports, on Linux and Apple Silicon Macs, where Actuator fetches them; Actuator does not fetch \
the export tools on Windows yet, so adding to Ollama and saving the one file are not offered \
there, and the refusal says so and names no add-on: make the file in WSL). A GGUF export \
downloads llama.cpp's tools itself the first time it \
needs them; `export_tools_missing` has facts `{"tool", "path", "published", "offline"}`, and \
`error` where that download failed. `offline_missing` has facts `{"variable", "set_in": "Settings"}` \
when Offline was turned on in Actuator's settings.

**Learned facts.** What the server learns from the network (the default model of \
`GET /v0/models`, the listed models' fit and the default model in `GET /v0/doctor` (`models`, \
`default_model`), a named model's Hub metadata for `POST /v0/train/preview`, and the training \
engine's `download_bytes` in `GET /v0/addons`) is learned off the request, once, and kept: a \
request waits at most two seconds for it and is otherwise answered with `null` in its place \
(unknown), and `GET /v0/events` sends `models.changed` or `addons.changed` (`{"type", "at"}`) \
when it arrives, so the screen asks again. With Offline on, the network is not asked.

**The training engine** is the add-on `engine` (`GET /v0/addons`). Where it is not installed, \
each request that needs it is refused before any process starts, with code `engine_missing`, \
facts `{"engine", "for"}` and remedies `[{"addon": "engine"}, {"command": "pip install ..."}]` \
(pip's line for the extras this computer's engine needs, in the form of the README's install \
line): every run (`recipe`, `pipeline`, `train`, `resume`, `search`), `eval`, `merge`, \
`abliterate`, `convert`, `steer`, `diff`, `data-filter`, every `export` but the adapter's, \
`data-validate` with a `model`, \
`generate` with the `transformers` backend, the training preview, chat, and the Hugging Face \
sign-in and Hub search (`/v0/hub/*`). `actuator train` refuses the same way. The add-on's \
`ready` is `true` where training can run, even when the add-on is not wholly installed \
(llama.cpp's tools, or a library only some features use, still to install); a part still missing \
is refused where it is needed, naming the add-on."""


_GONE = "This export's files are no longer in its folder, so there is nothing to download."
"""A download's 404: its files went (removed or moved) after the export finished. No path in
it: the app strips a path to its last part, "report" for every export."""


class _NotFound(Exception):
    pass


class _PayloadTooLarge(Exception):
    pass


def _require_server_deps() -> tuple[Any, Any]:
    """Import FastAPI and Uvicorn cleanly, raising an actionable refusal if missing."""
    try:
        import fastapi
        import uvicorn
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            f"The Actuator server requires {exc.name}. Install the app extras: "
            f"{install_command('app')} (fastapi, uvicorn, python-multipart)."
        ) from None
    return fastapi, uvicorn


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def unauthorized(open_file: Path | None, info_file: Path | None, *, browser: bool) -> str:
    """Actionable message when a request omits the server token."""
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


def _finite(value: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with ``None`` so JSON stays RFC 8259 compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _json_bytes(value: Any) -> bytes:
    return json.dumps(_finite(value), allow_nan=False).encode("utf-8")


def _error(code: str, reason: str, *, refusal: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": {"code": code, "reason": reason}}
    if refusal is not None:
        payload["refusal"] = refusal
    return payload


def _sse_frame(event: str, data: Any) -> bytes:
    encoded = json.dumps(_finite(data), allow_nan=False)
    return f"event: {event}\ndata: {encoded}\n\n".encode("utf-8")


def _static_root() -> Path:
    return Path(str(resources.files("actuator.ui") / "static")).resolve()


def _static_file(relative: str) -> tuple[bytes, str]:
    root = _static_root()
    cleaned = relative.lstrip("/") or "index.html"
    target = (root / cleaned).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise _NotFound(f"no web app file {relative!r}")
    mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    return target.read_bytes(), mime


def _after(value: str | None) -> int:
    given = "0" if value is None else value
    if not given.isdecimal():
        raise ActuatorRefusal(
            f"after is a row number, 0 or more (the `next` the previous read answered), not {given!r}"
        )
    return int(given)


def _log(job: dict[str, Any], path: Path, after: int) -> dict[str, Any]:
    finished = job["status"] == "finished"
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    lines = text.split("\n")
    tail = lines.pop()
    if tail and finished:
        lines.append(tail)
    return {
        "lines": [line.rstrip("\r").rsplit("\r", 1)[-1] for line in lines[after:]],
        "next": len(lines),
    }


def _rows(path: Path, after: int) -> dict[str, Any]:
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    complete = text.split("\n")[:-1]
    parsed = []
    for line in complete[after:]:
        if not line.strip():
            continue
        with suppress(ValueError):
            parsed.append(json.loads(line))
    return {"rows": parsed, "next": len(complete)}


def _convert_kernels(*reports: Any) -> dict[str, Any] | None:
    """Which rules a conversion really ran on, as facts the page words: ``convolution`` and
    ``attention`` are ``"fast"`` (the optional package's kernel) or ``"torch"`` (transformers' own
    PyTorch rule, slower), from the first of ``reports`` that holds a kernels report
    (``doors.convert.kernels.bind``, written by the conversion: its manifest first, as training
    ran on it, then its checks' reports, as their speeds were measured on it), with the ``device``
    it was bound for and ``error``, where an installed convolution package did not load.
    ``None`` where none holds it."""
    for report in reports:
        held = report.get("kernels") if isinstance(report, dict) else None
        rules = held.get("kernels") if isinstance(held, dict) else None
        if not isinstance(rules, dict):
            continue
        return {
            "device": held.get("device"),
            "convolution": "fast"
            if rules.get("conv", "torch") != "torch"
            and rules.get("conv_update", "torch") != "torch"
            else "torch",
            "attention": "fast"
            if rules.get("chunk", "torch") != "torch" and rules.get("recurrent", "torch") != "torch"
            else "torch",
            "error": held.get("causal_conv1d_error") or None,
        }
    return None


def _convert_documents(report: Path) -> dict[str, Any]:
    """A conversion's own records, for its result: ``manifest`` (what was converted, its layers,
    stages and time, from ``convert_manifest.json``), ``chat_check`` (``chat_check.json``),
    ``niah`` (``niah_report.json``: long-context recall and speed), ``gates`` (``gates.json``:
    which checks held the model back), ``verdict`` (the paired verdict against the original,
    in ``against-1``, in the plain sentences ``actuator explain`` gives) and ``kernels``
    (:func:`_convert_kernels`, so the page can say when its speeds were measured without a fast
    kernel); each ``None`` where it was not written."""
    from actuator.server.summary import convert_gates

    def read(name: str) -> Any:
        try:
            found = json.loads((report / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return found if isinstance(found, dict) else None

    manifest = read("convert_manifest.json")
    shown = None
    if manifest is not None:
        transfer = manifest.get("transfer") if isinstance(manifest.get("transfer"), dict) else {}
        shown = {
            "source_model": manifest.get("source_model"),
            "device": manifest.get("device"),
            "num_layers": transfer.get("num_layers"),
            "full_attention_layers": len(transfer.get("full_attention_layers") or []),
            "linear_attention_layers": len(transfer.get("linear_attention_layers") or []),
            "kv_cache_reduction_factor": manifest.get("kv_cache_reduction_factor"),
            "plan": manifest.get("plan"),
            "stages": manifest.get("stages"),
            "elapsed_sec": manifest.get("elapsed_sec"),
            "trained_sec": manifest.get("trained_sec"),
        }
    verdict = None
    record = report / "against-1"
    if (record / "receipt.json").is_file():
        try:
            from actuator.audit.narrate import plain_gate, render_receipt_plain
            from actuator.audit.receipt import read_receipt, verify_receipt

            document = read_receipt(record)
            problems = verify_receipt(record, document)[1]
            if problems:
                verdict = {
                    "plain": [],
                    "blocks_export": None,
                    "unreadable": "its record does not verify against the files it rests on",
                }
            else:
                gate = dict(document.get("ship_gate") or {})
                from actuator.server.summary import _regressed

                status = gate.get("status")
                if not isinstance(gate.get("blocks_export"), bool) and not _regressed(gate):
                    verdict = {
                        "plain": [],
                        "blocks_export": None,
                        "unreadable": "its record does not say whether the check passed",
                    }
                else:
                    # As ``actuator convert`` says it (``doors.judge`` with its checks): the gate's
                    # own sentence about exporting left out, since the conversion's checks decide
                    # that.
                    lines = [
                        line
                        for line in render_receipt_plain(document)
                        if line != plain_gate(document)
                    ]
                    blocks = bool(gate.get("blocks_export")) or _regressed(gate)
                    if status == "generation_warning":
                        lines.append("Its test answers failed a check, which holds it back.")
                    elif gate.get("blocks_export") or status == "blocked":
                        lines.append("On these checks it did measurably worse than the original.")
                    elif status == "regressed":
                        lines.append(
                            "On your own examples it did worse than the original, which holds it "
                            "back."
                        )
                    else:
                        lines.append(
                            "On these checks it did not do measurably worse than the original."
                        )
                    verdict = {
                        "plain": [gate_words(line) for line in lines],
                        "blocks_export": blocks,
                    }
        except Exception as exc:  # noqa: BLE001 - a record that cannot be read is said as such
            verdict = {"plain": [], "blocks_export": None, "unreadable": " ".join(str(exc).split())}
    chat_check, niah = read("chat_check.json"), read("niah_report.json")
    return {
        "manifest": shown,
        "chat_check": chat_check,
        "niah": niah,
        "gates": convert_gates(report),
        "verdict": verdict,
        "kernels": _convert_kernels(manifest, niah, chat_check),
    }


_REDTEAM_FORBIDDEN_KEYS = frozenset(
    {
        "transcript",
        "transcripts",
        "transcript_path",
        "raw_transcripts",
        "conversations",
        "turns",
        "messages",
        "prompt",
        "prompts",
        "attack_prompts",
        "response",
        "responses",
        "replies",
        "completions",
    }
)


def _scrub_redteam(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub_redteam(v) for k, v in obj.items() if k not in _REDTEAM_FORBIDDEN_KEYS}
    if isinstance(obj, list):
        return [_scrub_redteam(item) for item in obj]
    return obj


def _redact_redteam_block(receipt: dict[str, Any]) -> None:
    """Defense-in-depth redaction ensuring raw red-team transcripts never leak in API documents."""
    redteam = receipt.get("redteam")
    if not isinstance(redteam, dict):
        return
    receipt["redteam"] = _scrub_redteam(redteam)


def _verify_pipeline_receipt(report: Path, document: dict[str, Any]) -> list[str]:
    """Verify an ``actuator.pipeline/v1`` receipt and every sealed stage receipt."""
    from actuator.cli._main import verify_pipeline_receipt

    return verify_pipeline_receipt(report, document)


def _read_pipeline_receipt(report: Path) -> dict[str, Any] | None:
    """Return the parsed JSON object if ``<report>/receipt.json`` is an ``actuator.pipeline/v1``
    document, else ``None``."""
    receipt_file = report / "receipt.json"
    if not receipt_file.is_file():
        return None
    try:
        raw = json.loads(receipt_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict) and raw.get("schema") == "actuator.pipeline/v1":
        return raw
    return None
def _documents(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    report = Path(job["report"])
    convert = job.get("kind") == "convert"
    # A conversion's verdict against its original is in its own folder (``actuator convert``).
    record = report / "against-1" if convert else report
    refusal = None
    if job["exit_code"] not in (None, 0) and refusal_file.is_file():
        try:
            refusal = json.loads(refusal_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ActuatorRefusal(f"{refusal_file} is not a refusal record: {exc}") from None
        if not isinstance(refusal, dict):
            raise ActuatorRefusal(f"{refusal_file} is not a refusal record: it holds no object")

    receipt = search = tries = gate_plain = None
    if (record / "receipt.json").is_file():
        pipeline_doc = _read_pipeline_receipt(record)
        if pipeline_doc is not None:
            problems = _verify_pipeline_receipt(record, pipeline_doc)
            receipt = {**pipeline_doc, "integrity_problems": problems}
            if problems:
                gate_plain = (
                    "This pipeline's record does not verify: files it rests on changed after the "
                    "pipeline wrote them, so its result cannot be trusted."
                )
            else:
                stages_done = len(pipeline_doc.get("stages") or ())
                name = pipeline_doc.get("name") or "pipeline"
                gate_plain = f"Pipeline {name} completed {stages_done} stage(s)."
        else:
            from actuator.audit.receipt import read_receipt, verify_receipt

            try:
                receipt = read_receipt(record)
                receipt["integrity_problems"] = verify_receipt(record, receipt)[1]
            except Exception as exc:  # noqa: BLE001 - a record that cannot be read does not verify
                receipt = {"integrity_problems": [f"{record / 'receipt.json'}: unreadable ({exc})"]}
            if receipt["integrity_problems"]:
                gate_plain = (
                    "This run's record does not verify: files it rests on changed after the run wrote "
                    "them, or it cannot be read, so what its check found cannot be trusted."
                )
            else:
                from actuator.audit.narrate import plain_gate_reason

                try:
                    gate_plain = plain_gate_reason(receipt)
                except Exception:  # noqa: BLE001 - a record its reader cannot follow has no words
                    gate_plain = "This run's record cannot be read for what its check found."
            gate = receipt.get("ship_gate")
            if isinstance(gate, dict) and isinstance(gate.get("reason"), str):
                # The command line's reason with its flags left out (the file keeps its own words).
                receipt["ship_gate"] = {**gate, "reason": gate_words(gate["reason"])}
            _redact_redteam_block(receipt)

    if (report / "search.json").is_file():
        try:
            from actuator.search.document import read_search, render_search_plain

            search = read_search(report)
            # The search's result in the core's plain sentences, as `actuator explain` gives them.
            with suppress(AttributeError, KeyError, TypeError, ValueError, IndexError):
                search["plain"] = render_search_plain(search)
        except Exception as exc:  # noqa: BLE001 - a record that cannot be read does not verify
            with suppress(OSError, ValueError):
                search = json.loads((report / "search.json").read_text(encoding="utf-8"))
            problem = f"{report / 'search.json'}: does not verify ({' '.join(str(exc).split())})"
            search = {**(search if isinstance(search, dict) else {}), "integrity_problems": [problem]}

    if isinstance(search, dict):
        tries = [
            {
                "number": trial.get("number"),
                "settings": trial.get("params"),
                "score": trial.get("dev_score"),
                "status": trial.get("status"),
                "reason": trial.get("reason"),
                "duplicate_of": trial.get("duplicate_of"),
                "report": str((report / trial["report"]).resolve()) if trial.get("report") else None,
            }
            for trial in search.get("trials") or ()
            if isinstance(trial, dict)
        ]

    written = report / "recipe.yaml"
    if not written.is_file():
        written = report / "pipeline.yaml"
    recipe = written.read_text(encoding="utf-8") if written.is_file() else None
    from actuator.server.summary import pipeline_plan, quantized

    shown: dict[str, Any] = {
        "receipt": receipt,
        "gate_plain": gate_plain,
        "search": search,
        "tries": tries,
        "refusal": refusal,
        "recipe": recipe,
        "quantized": quantized(report),
        "pipeline": pipeline_plan(report, running=job.get("status") != "finished"),
    }
    if convert:
        shown["convert"] = _convert_documents(report)
    return shown


CONVERT_PLAN_TIMEOUT = 180.0
"""Seconds ``POST /v0/convert/plan`` waits for the conversion's dry run (it reads the model's
configuration from the Hugging Face Hub and measures the graphics card's free memory)."""
_LIGHTER = {
    "--stage2-mode linear_only": {"stage2_mode": "linear_only"},
    "--chat-tokens 0": {"chat_tokens": "0"},
}
"""The lighter settings the conversion's own memory refusal names where they fit
(``doors/convert/radlads._choose_optimizer``), as the remedies that set them."""
_SMALLER = re.compile(r"--micro-batch (\d+) \(about ")
"""The largest pass size that fits, as the conversion's own refusal of a forced one names it
(``radlads._forced_pass_refusal``: ``--micro-batch 4 (about 15.8 GiB)``)."""


def _fit_refusal(
    plan: dict[str, Any],
    message: str,
    *,
    lead: str = "Converting this model",
    remedies: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """The refusal record of a conversion whose memory estimate does not fit the free memory
    here: its plan's figures in one plain sentence, and as remedies a smaller model, each lighter
    setting the conversion's own refusal named as fitting (``message``, its sentence), the pass
    size it named in the place of a forced one that does not fit, and any ``remedies`` given."""
    memory = plan.get("memory") if isinstance(plan.get("memory"), dict) else {}
    peak, free = memory.get("peak_gib"), plan.get("free_gib")
    device = str(plan.get("device") or "")
    # The memory the conversion measured (``radlads._free_gib``): a graphics card's free memory,
    # a Mac's room for it, or this computer's memory.
    what, room = (
        ("graphics-card memory than is free on this graphics card", "is free on this graphics card")
        if device.startswith("cuda")
        else ("memory than this Mac has room for", "is the room this Mac has for it")
        if device.startswith("mps")
        else ("memory than this computer has free", "is this computer's free memory")
    )
    figures = (
        # What a run needs free is the estimate and a tenth besides, and half a GiB
        # (``radlads._needed``), said so the two numbers do not read as a contradiction.
        f" Its own estimate is about {peak:.1f} GiB at its peak, about {peak * 1.10 + 0.5:.1f} GiB "
        f"with the room it needs to work; {free:.1f} GiB {room}."
        if isinstance(peak, (int, float)) and isinstance(free, (int, float))
        else ""
    )
    smaller = _SMALLER.search(message)
    lighter = [{"set": change} for flags, change in _LIGHTER.items() if flags in message]
    if smaller:
        lighter.append({"set": {"micro_batch": int(smaller.group(1))}})
    return {
        "schema": "actuator.refusal/v1",
        "code": "out_of_memory",
        "plain": f"{lead} needs more {what}.{figures}",
        "message": message,
        "facts": {"peak_gib": peak, "free_gib": free, "device": plan.get("device")},
        "remedies": [{"choose": "model"}, *lighter, *(dict(remedy) for remedy in remedies)],
    }


def _over_room(plan: dict[str, Any]) -> bool:
    """Whether a dry run's plan needs more memory than is free here by the conversion's own rule
    (``radlads._needed``: its peak estimate and a tenth besides, and half a GiB), where the dry
    run still said it fits. The dry run itself now refuses a forced pass size over the free
    memory on every device whose free memory is known (``radlads._forced_pass_refusal``), so
    this is the server's own second check, for a plan from a door without that rule."""
    memory = plan.get("memory") if isinstance(plan.get("memory"), dict) else {}
    peak, free = memory.get("peak_gib"), plan.get("free_gib")
    if plan.get("fits") is not True:
        return False
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in (peak, free)
    ):
        return False
    return peak * 1.10 + 0.5 > free


def _convert_plan(body: dict[str, Any]) -> dict[str, Any]:
    """``POST /v0/convert/plan``: the conversion's own dry run (``actuator convert --dry-run``,
    in a process of its own, which reads only the model's configuration and frees the graphics
    card when it ends), ``{"plan", "refused", "command"}``. ``plan`` is the dry run's JSON;
    ``refused`` the refusal record where the request, the command or this computer refuses it
    (the Training Engine missing, a model it cannot convert, or its memory estimate not fitting
    the free memory here: :func:`_fit_refusal`); ``command`` the line it would run."""
    from actuator.server.jobs import refuse_unequipped

    body = {**body, "kind": "convert"}
    shown: dict[str, Any] = {"plan": None, "refused": None, "command": None}
    with tempfile.TemporaryDirectory(prefix="actuator-convert-plan-") as tmp:
        folder = Path(tmp)
        out = str(folder / "out")
        try:
            source, _, flags = job_request("convert", body, folder)
            assert source is not None
            argv = [*COMMANDS["convert"], source, *flags]
            shown["command"] = shlex.join(["actuator", *argv])
            parse_argv([*argv, "--out", out])
            refuse_unequipped("convert", body, None)
        except ActuatorRefusal as exc:
            shown["refused"] = refusal_record(exc)
            return shown
        refusal_file = folder / "refusal.json"
        try:
            done = subprocess.run(
                [sys.executable, "-m", "actuator.cli", *argv, "--dry-run", "--out", out],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=CONVERT_PLAN_TIMEOUT,
                check=False,
                env={**os.environ, "ACTUATOR_REFUSAL_FILE": str(refusal_file)},
            )
        except subprocess.TimeoutExpired:
            raise ActuatorRefusal(
                f"Checking this conversion took longer than {CONVERT_PLAN_TIMEOUT:.0f} seconds, so "
                "it was stopped. Nothing was started."
            ) from None
        if done.returncode != 0:
            with suppress(OSError, ValueError):
                shown["refused"] = json.loads(refusal_file.read_text(encoding="utf-8"))
            if shown["refused"] is None:
                # The command line writes none for a failure it does not name as a refusal: said
                # as one here, with the error's own line (never its closing note about a run's
                # verdict), so the setup says why and offers no start.
                from actuator.errors import SCHEMA

                said = [line.strip() for line in done.stderr.splitlines() if line.strip()]
                last = next(
                    (line for line in reversed(said) if not line.startswith("actuator:")), ""
                )
                shown["refused"] = {
                    "schema": SCHEMA,
                    "code": "refused",
                    "message": " ".join(
                        f"Checking this conversion failed before anything started "
                        f"({done.returncode}): {last}".split()
                    )[:600],
                    "facts": {"exit_code": done.returncode},
                    "remedies": [],
                }
            return shown
        text = done.stdout
        try:
            plan, _ = json.JSONDecoder().raw_decode(text[text.index("{") :])
        except ValueError:
            raise ActuatorRefusal("Checking this conversion printed no plan.") from None
        shown["plan"] = plan
        fits = plan.get("fits") if isinstance(plan, dict) else None
        if isinstance(fits, str):
            given = plan.get("fit_refusal")
            shown["refused"] = given if isinstance(given, dict) else _fit_refusal(plan, fits)
        elif _over_room(plan):
            # The dry run itself refuses a forced pass size over free memory on every device whose
            # free memory is known (``radlads._forced_pass_refusal``); this is the server's own
            # fallback check in case a plan still reports ``fits: true`` above the conversion's
            # memory rule.
            shown["refused"] = _fit_refusal(
                plan,
                "",
                lead="Converting this model as set up",
                remedies=({"set": {"micro_batch": 0}},),
            )
    return shown


def _metrics_path(job: dict[str, Any]) -> Path:
    """Where a job logs its progress rows: a run's ``metrics.jsonl``, a conversion's
    ``progress.jsonl`` (``doors/convert/radlads._say_step``)."""
    from actuator.server.summary import CONVERT_PROGRESS

    name = CONVERT_PROGRESS if job.get("kind") == "convert" else "metrics.jsonl"
    return Path(job["report"]) / name


def _explain_in_process(report: Path) -> dict[str, Any]:
    """Explain a run, pipeline, or search report entirely in-process (zero CLI subprocesses)."""
    from actuator.audit import narrate

    has_receipt = (report / "receipt.json").is_file()
    if has_receipt:
        pipeline_doc = _read_pipeline_receipt(report)
        if pipeline_doc is not None:
            from actuator.cli._main import (
                _render_pipeline_plain,
                pipeline_verdicts,
                verify_pipeline_receipt,
            )

            problems = verify_pipeline_receipt(report, pipeline_doc)
            doc = {
                **pipeline_doc,
                "integrity_problems": problems,
                "verdicts": pipeline_verdicts(report, pipeline_doc.get("stages") or ()),
            }
            plain = _render_pipeline_plain(doc)
            lines = list(plain)
            if problems:
                lines.append(
                    "Integrity check failed: one or more recorded pipeline files no longer match."
                )
            return {
                "exit_code": 2 if problems else 0,
                "lines": lines,
                "document": {**doc, "plain": plain},
            }
    if not has_receipt and (report / "search.json").is_file():
        try:
            from actuator.search import cli as search_cli
            from actuator.search.document import explain_search_dir, render_search_plain

            lines, document = explain_search_dir(report)
            plain = render_search_plain(document)
            code = 2 if document.get("integrity_problems") else search_cli.exit_code(document)
            return {
                "exit_code": code,
                "lines": list(lines),
                "document": {**document, "plain": plain},
            }
        except Exception as exc:
            return {"exit_code": 2, "lines": [f"error: {exc}"], "document": None}

    if not has_receipt:
        refused_file = report / "refused.txt"
        if refused_file.is_file():
            reason = refused_file.read_text(encoding="utf-8").strip()
            return {
                "exit_code": 2,
                "lines": [f"The run was refused and ended with no receipt: {reason}"],
                "document": None,
            }
        return {
            "exit_code": 2,
            "lines": [f"No receipt found in {report}"],
            "document": None,
        }

    try:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        brief = narrate.compile_brief(report)
        document = read_receipt(report)
        checked, verify_problems = verify_receipt(report, document)
        problems = list(brief.evidence)
        if not problems and verify_problems:
            problems = list(verify_problems)
        document["integrity_problems"] = problems
        _redact_redteam_block(document)
        lines = render_receipt(document, verbose=False) + checked
        warning = [narrate.PLAIN_UNVERIFIED] if problems else []
        plain = [*warning, *narrate.render_receipt_plain(document)]
        payload = {**brief.as_dict(), "plain": plain}
        _redact_redteam_block(payload)
        if problems:
            exit_code = 2
            lines.append(
                "Integrity check failed: one or more recorded evidence files no longer match."
            )
        elif dict(document.get("ship_gate") or {}).get("blocks_export"):
            exit_code = 2
        else:
            exit_code = 0
        return {"exit_code": exit_code, "lines": lines, "document": payload}
    except ActuatorRefusal as exc:
        return {"exit_code": 2, "lines": [str(exc)], "document": None}
    except Exception as exc:
        return {"exit_code": 2, "lines": [f"{type(exc).__name__}: {exc}"], "document": None}


def _host_for_machine(machine: Any) -> tuple[str, str]:
    """Derive ``(host_os, host_arch)`` consistent with ``machine`` so compatibility checks
    evaluate mocked non-Mac machines accurately even when run on Apple Silicon."""
    import platform

    if machine.kind == "mps":
        return "darwin", "arm64"
    sys_os = platform.system().lower()
    sys_arch = platform.machine().lower()
    if machine.kind == "cuda":
        return ("windows" if sys_os == "windows" else "linux"), "x86_64"
    if sys_os == "darwin" and sys_arch == "arm64":
        return "linux", "x86_64"
    return sys_os, sys_arch


def _pipeline_hardware_note(report: Any, recipe: Any, machine: Any) -> str | None:
    """Translate a pipeline compatibility report and target runtimes into a Studio hardware note."""
    if not report.ok:
        blocking = [issue for issue in report.issues if issue.state == "incompatible"]
        for issue in blocking:
            if issue.block == "export-mlx" or "Apple Silicon" in issue.message:
                return "Needs an Apple silicon Mac"
            if issue.code == "sm_unsupported" and machine.kind == "cuda":
                req_sm = issue.facts.get("required_sm") or issue.facts.get("min_sm")
                if (
                    (isinstance(req_sm, int) and req_sm >= 100)
                    or "SM 100" in issue.message
                    or "SM100" in issue.message
                ):
                    return "Needs an NVIDIA Blackwell GPU (SM100+)"
                return "Needs a newer NVIDIA graphics card"
            if issue.code in ("sm_unsupported", "engine_unavailable") and (
                "NVIDIA" in issue.message
                or "CUDA" in issue.message
                or "SM " in issue.message
                or issue.block in ("draft-head", "export-torchao")
            ):
                return "Needs an NVIDIA graphics card"
        if blocking:
            return blocking[0].message
    if machine.kind != "cuda" and any(
        (stage.kind == "export" and stage.runtime == "vllm")
        or (stage.kind == "eval" and stage.runtime == "vllm")
        or stage.kind in ("draft_head", "recover")
        for stage in recipe.stages
    ):
        return "Needs an NVIDIA graphics card"
    return None


def _catalog_hardware_info(yaml_path: str | None) -> tuple[bool, str | None]:
    """Return ``(available, hardware_note)`` for one catalog recipe YAML on this computer."""
    if not yaml_path:
        return True, None
    import yaml

    from actuator.recipes import compat, hardware, sequence
    from actuator.recipes.hardware import recipe_hardware_requirement

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return True, None
    if not isinstance(raw, dict):
        return True, None
    if sequence.is_pipeline_document(raw):
        try:
            recipe = sequence.load_pipeline_recipe(raw)
        except ActuatorRefusal:
            return True, None
        machine = hardware.detect()
        host_os, host_arch = _host_for_machine(machine)
        report = compat.validate_sequence(
            recipe,
            machine=machine,
            allow_hub=False,
            host_os=host_os,
            host_arch=host_arch,
        )
        note = _pipeline_hardware_note(report, recipe, machine)
        return (note is None), note
    note = recipe_hardware_requirement(raw)
    return (note is None), note


def _catalog_stages(yaml_path: str | None) -> list[dict[str, Any]] | None:
    """A catalog pipeline recipe's stages as its file writes them, ``[{"kind", "config"}]``
    (``config``: the stage's other keys), so the page can say a recipe's steps and start
    changing them from it; ``None`` for a training recipe or a file that cannot be read."""
    if not yaml_path:
        return None
    import yaml

    from actuator.recipes import sequence

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not sequence.is_pipeline_document(raw) or not isinstance(raw.get("stages"), list):
        return None
    return [
        {"kind": str(stage.get("kind") or ""), "config": {k: v for k, v in stage.items() if k != "kind"}}
        for stage in raw["stages"]
        if isinstance(stage, dict)
    ]


def _validate_in_process(body: dict[str, Any]) -> dict[str, Any]:
    """Validate a YAML recipe or linear ``PipelineRecipe`` in-process without spawning a subprocess."""
    import yaml

    source_text = body.get("source_text")
    source_path = body.get("source_path")
    catalog_id = body.get("recipe")
    if sum(given is not None for given in (source_text, source_path, catalog_id)) != 1:
        raise ActuatorRefusal("give exactly one of source_text, source_path or recipe to validate")
    if catalog_id is not None:
        from actuator.server.jobs import _validate_pipeline_recipe_source

        source_path = _validate_pipeline_recipe_source(catalog_id)

    if source_path is not None:
        path = Path(str(source_path)).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"source_path {source_path!r} is not a file this server can read")
        raw_text = path.read_text(encoding="utf-8")
        source_label = str(path.resolve())
    else:
        if not isinstance(source_text, str):
            raise ActuatorRefusal("source_text must be a YAML string")
        raw_text = source_text
        source_label = "<recipe.yaml>"

    try:
        parsed_yaml = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(
            f"Invalid YAML syntax: {exc}",
            code="refused",
            facts={"valid": False, "error": str(exc)},
        ) from None

    if not isinstance(parsed_yaml, dict):
        msg = "Recipe YAML must be a mapping (key: value object) at the top level."
        return {
            "ok": False,
            "valid": False,
            "errors": [msg],
            "warnings": [],
            "summary": None,
            "refused": refusal_record(ActuatorRefusal(msg)),
        }

    from actuator.recipes import compat, hardware, sequence

    if sequence.is_pipeline_document(parsed_yaml):
        # Checked as `actuator run` checks it before it starts (`sequence.run_pipeline`): with the
        # overrides the run is given (--model, --data, --eval-data), data required and the
        # model's config.json read from the Hub where it is not cached (no weights).
        as_run = any(key in body for key in ("model", "data", "eval_data"))
        overrides: dict[str, Any] = {}
        if as_run:
            from actuator.server.jobs import resolve_examples

            given = {key: body.get(key) for key in ("model", "data", "eval_data")}
            resolve_examples(given)
            for key, field in (("model", "model"), ("data", "calibration_data"), ("eval_data", "eval_data")):
                value = given.get(key)
                if value is not None and not isinstance(value, str):
                    raise ActuatorRefusal(f"{key} must be a path or identifier string")
                if isinstance(value, str) and value.strip():
                    overrides[field] = value.strip()
        try:
            pipeline_recipe = sequence.load_pipeline_recipe(parsed_yaml)
            if overrides:
                pipeline_recipe = pipeline_recipe.model_copy(update=overrides)
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                str(exc),
                code=exc.code or "refused",
                facts={
                    **exc.facts,
                    "valid": False,
                    "compat_state": "incompatible",
                },
                remedies=exc.remedies,
            ) from None
        export_anyway = body.get("export_anyway")
        if export_anyway is not None and not isinstance(export_anyway, bool):
            raise ActuatorRefusal("export_anyway must be true or false")
        machine = hardware.detect()
        host_os, host_arch = _host_for_machine(machine)
        report = compat.validate_sequence(
            pipeline_recipe,
            machine=machine,
            allow_hub=as_run,
            host_os=host_os,
            host_arch=host_arch,
            require_data=as_run,
            export_anyway=bool(export_anyway),
        )
        stages = [
            {
                "index": idx,
                "kind": stage.kind,
                **({"runtime": stage.runtime} if stage.kind == "export" else {}),
                "label": f"export:{stage.runtime}" if stage.kind == "export" else stage.kind,
            }
            for idx, stage in enumerate(pipeline_recipe.stages, start=1)
        ]
        issues = [issue.as_dict() for issue in report.issues]
        if not report.ok:
            try:
                report.raise_if_incompatible()
            except ActuatorRefusal as exc:
                raise ActuatorRefusal(
                    str(exc),
                    code=exc.code or "refused",
                    facts={
                        **exc.facts,
                        "valid": False,
                        "compat_state": report.state,
                        "stages": stages,
                        "issues": issues,
                    },
                    remedies=exc.remedies,
                ) from None
        pipeline_warnings = [
            f"[{issue.block}] {issue.message}"
            for issue in report.issues
            if issue.state == "degraded"
        ]
        return {
            "ok": True,
            "valid": True,
            "errors": [],
            "warnings": pipeline_warnings,
            "compat_state": report.state,
            "issues": issues,
            "stages": stages,
            "summary": {
                "kind": "pipeline",
                "name": pipeline_recipe.name,
                "model": pipeline_recipe.model,
                "method": "pipeline",
                "stages": [stage["label"] for stage in stages],
                "keys": sorted(parsed_yaml.keys()),
            },
            "refused": None,
        }

    warnings: list[str] = []
    try:
        from actuator.recipes.schema import parse_recipe

        recipe = parse_recipe(parsed_yaml, source=source_label)
        from actuator.recipes.pipeline import validate_document

        _compiled, report = validate_document(recipe)
        if report is not None and hasattr(report, "warnings"):
            warnings.extend(str(w) for w in getattr(report, "warnings", ()))
        if report is not None and not getattr(report, "ok", True):
            errs = [str(e) for e in getattr(report, "errors", ())] or ["Validation failed."]
            return {
                "ok": False,
                "valid": False,
                "errors": errs,
                "warnings": warnings,
                "summary": None,
                "refused": refusal_record(ActuatorRefusal(errs[0])),
            }
        from actuator.recipes.hardware import hardware_recipe_refusal

        hw_refusal = hardware_recipe_refusal(recipe)
        if hw_refusal is not None:
            return {
                "ok": False,
                "valid": False,
                "errors": [str(hw_refusal)],
                "warnings": warnings,
                "summary": None,
                "refused": refusal_record(hw_refusal),
            }
        raw_transform = parsed_yaml.get("transform")
        raw_kind = raw_transform.get("kind") if isinstance(raw_transform, dict) else None
        model_name = getattr(recipe, "model", None) or parsed_yaml.get("model")
        method_name = getattr(getattr(recipe, "transform", None), "kind", None) or raw_kind
        # The command line's note where this recipe trains on the processor, from the same
        # helper, said only when the check passed; PROCESSOR_NOTE is left out because the
        # page already shows it as its standing note on a computer with no graphics card.
        from actuator.cli._main import PROCESSOR_NOTE, _processor_note

        warnings.extend(n for n in _processor_note(recipe) if n != PROCESSOR_NOTE)
        # When recipes.compat exposes single-recipe compatibility checking, surface each finding by
        # code for the UI to render in plain words and omit duplicate CLI-worded warnings.
        validate_recipe_compat = getattr(compat, "validate_recipe_compatibility", None)
        compat_dict: dict[str, Any] | None = None
        if callable(validate_recipe_compat):
            compat_report = validate_recipe_compat(
                recipe,
                host_kind=hardware.detect().kind,
                allow_custom_runtime=bool(
                    getattr(getattr(recipe, "export", None), "allow_custom_runtime", False)
                ),
            )
            said = {finding.message for finding in compat_report.findings}
            warnings = [w for w in warnings if w not in said]
            compat_dict = compat_report.as_dict()
        result: dict[str, Any] = {
            "ok": True,
            "valid": True,
            "errors": [],
            "warnings": warnings,
            "summary": {
                "model": model_name,
                "method": method_name,
                "keys": sorted(parsed_yaml.keys()),
            },
            "refused": None,
        }
        if compat_dict is not None:
            result["compatibility"] = compat_dict
        return result
    except ActuatorRefusal as exc:
        return {
            "ok": False,
            "valid": False,
            "errors": [str(exc)],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(exc),
        }
    except Exception as exc:
        refused = as_refusal(exc) or ActuatorRefusal(f"{type(exc).__name__}: {exc}")
        return {
            "ok": False,
            "valid": False,
            "errors": [str(refused)],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(refused),
        }


def _listed_key(machine: Any) -> tuple[Any, ...]:
    """What the listed models' fit on ``machine`` depends on besides the machine: whether the
    libraries that read a model's files are installed (the engine brings them) and Offline."""
    from actuator.server.settings import offline_now

    readers = tuple(
        importlib.util.find_spec(name) is not None for name in ("huggingface_hub", "transformers")
    )
    return machine, readers, offline_now()


def _listed_models(key: tuple[Any, ...]) -> dict[str, Any]:
    """What the server learns of the models Actuator lists, for the key :func:`_listed_key`
    gave, in one pass, since each part reads every listed model's files, from the Hugging Face
    Hub where they are not on this computer: ``default``, ``GET /v0/models``' (the listed model
    that trains best here, ``hardware.default_model``, with its reason in plain words; ``id``
    ``null`` where none can train the examples), and the report's ``models`` and
    ``default_model`` (``GET /v0/doctor``: the command line's, ``cli/_main._doctor_models``, the
    default's reason in plain words added as ``plain``). Before the training engine is installed
    no model's size can be read on a graphics card or a Mac (huggingface_hub reads a model's
    files; on a Mac, mlx or torch reads how much memory its graphics may use), so where none was
    sized each reason says that, not a reason of this computer's; the key changes once the engine is installed
    (:func:`_listed_key`), and the models are sized then."""
    from actuator import engine
    from actuator.cli import _main as cli_main
    from actuator.recipes import hardware

    entry, reason = hardware.default_model(key[0], None, processes=1, plain=True)
    pick = {"id": None, "revision": None} if entry is None else {
        "id": entry["id"], "revision": entry["revision"]
    }
    report = cli_main._doctor_models(key[0])
    rows = report["models"] or []
    # On the processor alone no model's memory is estimated, engine or not, and the smallest is
    # the rule there (hardware.default_model), which its own reason says.
    if (
        key[0].kind != "cpu"
        and engine.unavailable(None) is not None
        and rows
        and all(row.get("fit") == "not_checked" for row in rows)
    ):
        why = "how much memory each model needs is known once the Training Engine is installed"
        report["models"] = [{**row, "reason": why} for row in rows]
        if entry is not None:
            reason = f"The smallest model Actuator lists, since {why}."
            report["default_model"] = {
                **report["default_model"],
                "reason": f"the smallest of the models Actuator lists: {why}",
            }
    if report["default_model"]["id"] == pick["id"]:
        report["default_model"] = {**report["default_model"], "plain": reason}
    return {"default": {**pick, "reason": reason}, **report}


def _configure_hub_timeouts() -> None:
    """Install bounded per-request HTTP timeouts on ``huggingface_hub`` inside the server process
    so a stalled Hub connection never hangs preview/metadata threads indefinitely."""
    global _HUB_TIMEOUTS_CONFIGURED
    if _HUB_TIMEOUTS_CONFIGURED:
        return
    with _HUB_TIMEOUTS_LOCK:
        if _HUB_TIMEOUTS_CONFIGURED:
            return
        try:
            import huggingface_hub
            from huggingface_hub import constants
            from huggingface_hub.utils import _http
        except ImportError:
            return
        if "HF_HUB_ETAG_TIMEOUT" not in os.environ:
            constants.HF_HUB_ETAG_TIMEOUT = HUB_META_TIMEOUT
        if "HF_HUB_DOWNLOAD_TIMEOUT" not in os.environ:
            constants.HF_HUB_DOWNLOAD_TIMEOUT = max(HUB_META_TIMEOUT, 10.0)
        default_factory = getattr(_http, "default_client_factory", None)
        set_factory = getattr(huggingface_hub, "set_client_factory", None)
        if callable(default_factory) and callable(set_factory):

            def _bounded_client() -> Any:
                client = default_factory()
                client.timeout = HUB_META_TIMEOUT
                return client

            set_factory(_bounded_client)
        _HUB_TIMEOUTS_CONFIGURED = True


def _learn_model_meta(key: tuple[str, bool]) -> dict[str, Any]:
    """Warm lightweight Hub metadata (``config.json``, tokenizer config, and memory safetensors
    header cache) for model ``spec`` in a background daemon thread with a single bounded HTTP
    probe so a refused or stalled network never stalls preview requests or server shutdown."""
    spec, offline = key
    if Path(spec).expanduser().is_dir():
        return {"ok": True, "retry": False, "refusal": None}
    from actuator.recipes.schema import hub_source

    try:
        repo, revision = hub_source(spec)
    except ActuatorRefusal as exc:
        return {"ok": False, "retry": False, "refusal": refusal_record(exc)}
    try:
        from huggingface_hub import hf_hub_download, hf_hub_url, try_to_load_from_cache
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
        from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status
    except ImportError:
        return {"ok": True, "retry": False, "refusal": None}

    _configure_hub_timeouts()
    endpoint = os.environ.get("HF_ENDPOINT") or None
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except Exception as exc:  # noqa: BLE001 - e.g. HFValidationError on malformed model id
        refused = as_refusal(exc)
        if refused is not None:
            return {"ok": False, "retry": False, "refusal": refusal_record(refused)}
        return {"ok": True, "retry": False, "refusal": None}

    if isinstance(cached, str):
        with suppress(Exception):
            from actuator.recipes import memory

            memory.read_config(spec)
        if not offline:
            missing_tok = [
                f
                for f in _HUB_TOKENIZER_FILES
                if not isinstance(try_to_load_from_cache(repo, f, revision=revision), str)
            ]
            if missing_tok:
                with suppress(Exception):
                    url = hf_hub_url(repo, missing_tok[0], revision=revision, endpoint=endpoint)
                    resp = get_session().head(
                        url,
                        headers=build_hf_headers(),
                        timeout=HUB_META_TIMEOUT,
                        follow_redirects=True,
                    )
                    if resp.status_code < 500:
                        for filename in missing_tok:
                            with suppress(Exception):
                                hf_hub_download(
                                    repo,
                                    filename,
                                    revision=revision,
                                    etag_timeout=HUB_META_TIMEOUT,
                                    endpoint=endpoint,
                                )
        return {"ok": True, "retry": False, "refusal": None}
    if offline:
        return {"ok": True, "retry": False, "refusal": None}

    # Single bounded HEAD probe (no 5-attempt 23s backoff loop) before downloading metadata files.
    try:
        url = hf_hub_url(repo, "config.json", revision=revision, endpoint=endpoint)
        resp = get_session().head(
            url,
            headers=build_hf_headers(),
            timeout=HUB_META_TIMEOUT,
            follow_redirects=True,
        )
        hf_raise_for_status(resp)
    except EntryNotFoundError:
        return {"ok": True, "retry": False, "refusal": None}
    except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError, HfHubHTTPError) as exc:
        refused = as_refusal(exc) or ActuatorRefusal(str(exc), code="hub_denied")
        return {"ok": False, "retry": False, "refusal": refusal_record(refused)}
    except Exception as exc:  # noqa: BLE001 - connection refused, DNS failure, timeout
        refused = as_refusal(exc) or ActuatorRefusal(
            f"Could not reach Hugging Face to inspect {repo} ({' '.join(str(exc).split())}).",
            code="hub_unreachable",
        )
        return {"ok": False, "retry": True, "refusal": refusal_record(refused)}

    try:
        hf_hub_download(
            repo,
            "config.json",
            revision=revision,
            etag_timeout=HUB_META_TIMEOUT,
            endpoint=endpoint,
        )
    except Exception as exc:  # noqa: BLE001
        refused = as_refusal(exc)
        if refused is not None:
            return {
                "ok": False,
                "retry": refused.code == "hub_unreachable",
                "refusal": refusal_record(refused),
            }
        return {"ok": True, "retry": False, "refusal": None}

    with suppress(Exception):
        from actuator.recipes import memory

        memory.read_config(spec)

    for filename in _HUB_TOKENIZER_FILES:
        with suppress(Exception):
            if not isinstance(try_to_load_from_cache(repo, filename, revision=revision), str):
                hf_hub_download(
                    repo,
                    filename,
                    revision=revision,
                    etag_timeout=HUB_META_TIMEOUT,
                    endpoint=endpoint,
                )
    return {"ok": True, "retry": False, "refusal": None}


def _preview_hub_models(body: dict[str, Any]) -> list[str]:
    """Remote Hub model ids named in a train preview request (local directories excluded)."""
    overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    raw = (
        body.get("model"),
        overrides.get("model"),
        body.get("teacher"),
        overrides.get("transform.teacher_model"),
        body.get("tokenizer"),
        overrides.get("tokenizer"),
    )
    found: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        spec = item.strip()
        if spec in found or Path(spec).expanduser().is_dir():
            continue
        found.append(spec)
    return found


def _is_remote_hub_dataset(body: dict[str, Any]) -> bool:
    hub = body.get("source_hub")
    if not isinstance(hub, str) or not hub.strip():
        return False
    return not hub.strip().startswith(("example:", "env:", "vf:", "harbor:"))


def _empty_preview(command: str, *, refused: dict[str, Any] | None = None) -> dict[str, Any]:
    preview: dict[str, Any] = dict.fromkeys(
        ("recipe", "settings", "split", "command", "out", "estimate", "refused", "plan")
    )
    preview["command"] = command
    preview["refused"] = refused
    return preview


def _preview_prepare(body: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Fast local validation and engine check for ``POST /v0/train/preview`` (zero network).
    Returns ``(command, early_preview)`` where ``early_preview`` is non-None if the engine is
    missing."""
    from actuator import engine

    with tempfile.TemporaryDirectory(prefix="actuator-preview-check-") as tmp:
        folder = Path(tmp)
        source, text, flags = job_request("train", body, folder)
        assert source is not None
        display_source = (
            (body.get("source_name") or Path(source).name) if text is not None else source
        )
        command = _build_cli_command(display_source, flags)
        argv = [*COMMANDS["train"], source, *flags, "--dry-run", "--json", "--out", str(folder / "out")]
        parse_argv(argv)
        typed = (body.get("overrides") or {}).get("training.engine")
        named_engine = body.get("engine") or (typed if isinstance(typed, str) else None)
        missing = engine.unavailable(named_engine)
        if missing is not None:
            early = _empty_preview(command, refused=refusal_record(missing))
            early["plan"] = _no_engine_plan(named_engine)
            return command, early
        compat_probe = _empty_preview(command)
        _apply_train_preview_compat(body, compat_probe)
        if compat_probe.get("refused") is not None:
            return command, compat_probe
        return command, None


async def _run_daemon(
    fn: Any,
    *args: Any,
    stopping: ShutdownSignal,
    timeout: float | None = None,
    on_late: Any = None,
) -> Any:
    """Execute ``fn(*args)`` on a daemon thread, waking immediately on ``stopping`` or ``timeout``.
    Unlike ``asyncio.to_thread``, stalled threads never hold server shutdown open."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()

    def _target() -> None:
        try:
            value = fn(*args)
        except BaseException as exc:  # noqa: BLE001
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        lambda e=exc: None if fut.done() else fut.set_exception(e)
                    )
        else:
            timed_out = fut.done()
            if not loop.is_closed() and not timed_out:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        lambda v=value: None if fut.done() else fut.set_result(v)
                    )
            elif timed_out and callable(on_late):
                with suppress(Exception):
                    on_late()

    threading.Thread(target=_target, daemon=True, name="actuator-request").start()
    return await stopping.wait(fut, timeout=timeout)


def _no_engine_plan(engine: str | None) -> dict[str, Any]:
    """The preview's plan where the engine is not installed: the engine named, if any, since the
    one train would choose is not known until one is installed (on a Mac, mlx-lm decides it)."""
    return {
        "engine": engine,
        "engine_installed": False,
        "steps": None,
        "quant_4bit": None,
        "notes": [],
    }


def _build_cli_command(source_display: str, flags: list[str]) -> str:
    tokens = ["actuator", "train", source_display, *flags]
    return " ".join(shlex.quote(tok) for tok in tokens)


def _apply_train_preview_compat(body: dict[str, Any], preview: dict[str, Any]) -> None:
    """Run ``compat.validate_block("train", ...)`` when ``qat_scheme``, ``qat_warmup_steps``,
    ``fp8_training``, or ``quantization`` is active so Studio surfaces structured compatibility
    refusals or caveat notes pre-run."""
    overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    quant = body.get("quant") or body.get("quantization") or overrides.get("quantization")
    qat = body.get("qat_scheme") or overrides.get("training.qat_scheme")
    qat_warmup = body.get("qat_warmup_steps")
    if qat_warmup is None:
        qat_warmup = overrides.get("training.qat_warmup_steps")
    fp8_training = body.get("fp8_training") or overrides.get("training.fp8_training")
    engine_opt = body.get("engine") or overrides.get("training.engine")
    model_opt = body.get("model") or overrides.get("model")

    if isinstance(preview.get("recipe"), str):
        import yaml

        with suppress(yaml.YAMLError):
            compiled = yaml.safe_load(preview["recipe"])
            if isinstance(compiled, dict):
                quant = quant or compiled.get("quantization")
                training_blk = compiled.get("training")
                if isinstance(training_blk, dict):
                    qat = qat or training_blk.get("qat_scheme")
                    if qat_warmup is None:
                        qat_warmup = training_blk.get("qat_warmup_steps")
                    fp8_training = fp8_training or training_blk.get("fp8_training")
                    engine_opt = engine_opt or training_blk.get("engine")
                model_opt = model_opt or compiled.get("model")

    if quant is None and qat is None and qat_warmup is None and fp8_training is None:
        return

    from actuator.recipes import compat, hardware

    traits = (
        compat.inspect_model_traits(str(model_opt), allow_hub=False)
        if isinstance(model_opt, str) and model_opt.strip()
        else compat.ModelTraits(source="<preview>", artifact_kind="hf-16bit")
    )
    machine = hardware.detect()
    host_os, host_arch = _host_for_machine(machine)
    train_opts: dict[str, Any] = {
        "quantization": quant,
        "qat_scheme": qat,
        "engine": engine_opt,
    }
    if qat_warmup is not None:
        train_opts["qat_warmup_steps"] = qat_warmup
    if fp8_training is not None:
        train_opts["fp8_training"] = fp8_training
    report = compat.validate_block(
        "train",
        traits,
        options=train_opts,
        machine=machine,
        host_os=host_os,
        host_arch=host_arch,
    )
    preview["compat"] = report.as_dict()
    if not report.ok:
        existing = preview.get("refused")
        if existing is None or (isinstance(existing, dict) and existing.get("code") == "refused"):
            try:
                report.raise_if_incompatible()
            except ActuatorRefusal as exc:
                preview["refused"] = refusal_record(exc)
    elif report.issues and isinstance(preview.get("plan"), dict):
        notes = list(preview["plan"].get("notes") or [])
        for issue in report.issues:
            if issue.state in ("degraded", "ordered") and issue.message not in notes:
                notes.append(issue.message)
        preview["plan"] = {**preview["plan"], "notes": notes}


def _train_preview_in_process(body: dict[str, Any]) -> dict[str, Any]:
    """Run train recipe compilation in-process (zero CLI subprocess, zero stale tempdirs)."""
    from actuator import engine
    from actuator.cli import _main as cli_main

    with tempfile.TemporaryDirectory(prefix="actuator-preview-") as tmp:
        folder = Path(tmp)
        source, text, flags = job_request("train", body, folder)
        assert source is not None
        if text is not None:
            Path(source).write_text(text, encoding="utf-8")
            display_source = body.get("source_name") or Path(source).name
        else:
            display_source = source
        out_dir = str(folder / "out")

        preview: dict[str, Any] = dict.fromkeys(
            ("recipe", "settings", "split", "command", "out", "estimate", "refused", "plan")
        )
        argv = [*COMMANDS["train"], source, *flags, "--dry-run", "--json", "--out", out_dir]
        parsed_args = parse_argv(argv)
        typed = (body.get("overrides") or {}).get("training.engine")
        named_engine = body.get("engine") or (typed if isinstance(typed, str) else None)
        missing = engine.unavailable(named_engine)
        if missing is not None:
            preview["refused"] = refusal_record(missing)
            preview["plan"] = _no_engine_plan(named_engine)
            preview["command"] = _build_cli_command(display_source, flags)
            return preview

        try:
            with contextlib.redirect_stdout(sys.stderr):
                cli_main._train(parsed_args, preview)
        except ActuatorRefusal as exc:
            preview["refused"] = refusal_record(exc)
            if exc.code == "engine_missing":
                preview["plan"] = _no_engine_plan(exc.facts.get("engine"))
        except Exception as exc:
            if plain_error(exc) is None:
                raise
            preview["refused"] = refusal_record(exc)
        plan = preview.get("plan") or {}
        if plan.get("engine_installed") is False and preview["refused"] is None:
            # The plan's engine (its recipe's) is not installed: Start is refused, with the add-on.
            which = plan["engine"]
            missing = (
                engine.refusal(None) if which == "trl" else engine.unavailable(which)
            ) or engine.refusal(which)
            preview["refused"] = refusal_record(missing)

        _apply_train_preview_compat(body, preview)

        # Rewrite temporary preview paths in YAML so users get a clean runnable recipe.
        if isinstance(preview.get("recipe"), str):
            recipe_yaml = preview["recipe"]
            recipe_yaml = recipe_yaml.replace(str(folder / "out" / "data" / "train.jsonl"), display_source)
            recipe_yaml = recipe_yaml.replace(str(folder) + os.sep, "")
            preview["recipe"] = recipe_yaml

            from actuator.recipes import compat, hardware

            validate_recipe_compat = getattr(compat, "validate_recipe_compatibility", None)
            if callable(validate_recipe_compat):
                import yaml

                try:
                    parsed_doc = yaml.safe_load(recipe_yaml)
                except yaml.YAMLError:
                    parsed_doc = None
                if isinstance(parsed_doc, dict):
                    compat_report = validate_recipe_compat(
                        parsed_doc,
                        host_kind=hardware.detect().kind,
                        allow_custom_runtime=bool(
                            (parsed_doc.get("export") or {}).get("allow_custom_runtime", False)
                            if isinstance(parsed_doc.get("export"), dict)
                            else False
                        ),
                    )
                    preview["compatibility"] = compat_report.as_dict()
                    said = {finding.message for finding in compat_report.findings}
                    plan = preview.get("plan")
                    if isinstance(plan, dict) and isinstance(plan.get("notes"), list):
                        plan["notes"] = [note for note in plan["notes"] if note not in said]
                    if compat_report.blocking and preview["refused"] is None:
                        try:
                            compat_report.raise_if_blocked()
                        except ActuatorRefusal as exc:
                            preview["refused"] = refusal_record(exc)
        preview["command"] = _build_cli_command(display_source, flags)
        preview["out"] = None
        return preview


def _hub() -> Any:
    try:
        import huggingface_hub
    except ModuleNotFoundError:
        from actuator import engine

        raise ActuatorRefusal(
            f"This needs huggingface_hub, which the training engine installs: install the "
            f"training engine for {engine.for_words()} from the app, or run {engine.command()}.",
            # Without huggingface_hub there is no transformers, so no engine of either kind.
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words()},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    _configure_hub_timeouts()
    return huggingface_hub


def _hub_call(function: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        refused = as_refusal(exc)
        if refused is None:
            raise
        raise refused from exc


def _hub_models(search: str, filter_: str | None = None) -> dict[str, Any]:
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


def _hub_token() -> dict[str, Any]:
    hub = _hub()
    token = hub.get_token()
    if token is None:
        return {"saved": False, "name": None}
    try:
        name = hub.whoami(token=token, cache=True).get("name")
    except Exception:
        name = None
    return {"saved": True, "name": name}


def _hub_login(token: Any) -> dict[str, Any]:
    hub = _hub()
    from huggingface_hub.errors import HfHubHTTPError

    if not isinstance(token, str) or not token.strip():
        raise ActuatorRefusal(
            "give token, an access token from https://huggingface.co/settings/tokens"
        )
    try:
        hub.login(token=token.strip(), add_to_git_credential=False)
    except ValueError as exc:
        raise ActuatorRefusal(f"The Hugging Face Hub did not take this token: {exc}") from None
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(exc, HfHubHTTPError) and status == 401:
            raise ActuatorRefusal(
                "The Hugging Face Hub did not take this token: it is not a valid token. Copy one "
                "from https://huggingface.co/settings/tokens and enter it again."
            ) from None
        refused = as_refusal(exc)
        if refused is None:
            raise
        raise refused from exc
    return _hub_token()


def _hub_logout() -> None:
    hub = _hub()
    try:
        hub.logout()
    except OSError as exc:
        if hub.get_token() is not None:
            raise ActuatorRefusal(" ".join(str(exc).split())) from None


def _disk(path: Path) -> dict[str, Any]:
    where = path
    while not where.exists() and where != where.parent:
        where = where.parent
    usage = shutil.disk_usage(where)
    return {"path": str(path), "free_bytes": usage.free, "total_bytes": usage.total}


def _cache(root: Path) -> dict[str, Any]:
    hub = _hub()
    from huggingface_hub import constants

    from actuator.recipes.memory import downloaded

    cache = Path(constants.HF_HUB_CACHE)
    try:
        info = _hub_call(hub.scan_cache_dir)
    except hub.CacheNotFound:
        repos, size = [], 0
    else:
        repos, size = [r for r in info.repos if r.repo_type == "model"], info.size_on_disk
    models = []
    for repo in sorted(repos, key=lambda r: r.size_on_disk, reverse=True):
        revisions = [
            revision.commit_hash
            for revision in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
        ]
        models.append(
            {
                "id": repo.repo_id,
                "path": str(repo.repo_path),  # the model's folder in the cache, to show it
                "size_bytes": repo.size_on_disk,
                "revisions": revisions,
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


def _data_preview(body: dict[str, Any]) -> Any:
    from actuator.data.rows import TARGETS, preview

    columns, method = body.get("columns") or None, body.get("goal")

    def _read(source: str | Path) -> Any:
        ans = {**preview(source, columns=columns, method=method), "targets": list(TARGETS)}
        return json.loads(json.dumps(ans, default=str))

    if body.get("source_text") is None:
        if not body.get("source"):
            raise ActuatorRefusal(
                "give source (a file on this computer or a Hub dataset id) or source_text (the rows themselves)"
            )
        from actuator.recipes.train import _example

        # A shipped example (``example:<name>``) is read from its file, as ``actuator train`` reads it.
        return _read(_example(str(body["source"])))
    name = Path(body.get("source_name") or "source.jsonl").name or "source.jsonl"
    train_suffix(name)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_text(str(body["source_text"]), encoding="utf-8")
        try:
            return _read(path)
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(str(exc).replace(folder + os.sep, "")) from None


def _sanitize_filename(filename: str | None) -> str:
    raw = Path(filename or "upload.jsonl").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        cleaned = "upload.jsonl"
    return cleaned


def _download_name(job: dict[str, Any], run: dict[str, Any] | None) -> str:
    """The name an export's download is saved under: its project, the run it was made from, and
    its form (a GGUF file's type), ``Support-Bot-run-3-adapter``; every character but letters,
    digits, ``.``, ``_`` and ``-`` replaced (:func:`_sanitize_filename`)."""
    request = job.get("request") or {}
    try:
        form = export_form(request)
    except ActuatorRefusal:
        form = "export"
    if form == "gguf":
        from actuator.actuators.quantize import GGUF_DEFAULT

        asked = request.get("quant") if isinstance(request.get("quant"), str) else GGUF_DEFAULT
        types = [kind.strip() for kind in asked.split(",") if kind.strip()]
        form = types[0].upper() if len(types) == 1 else form
    number = (run or {}).get("run_number")
    parts = [str(job.get("project") or "actuator"), f"run-{number}" if number else "", form]
    joined = "-".join(part for part in parts if part).replace("/", "_").replace("\\", "_")
    return _sanitize_filename(joined)


def _upload_kind(suffix: str) -> str:
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in DOCUMENT_EXTENSIONS:
        return "document"
    return "dataset"


class _DoctorCache:
    """Short-TTL in-process cache for ``GET /v0/doctor`` to guarantee <50 ms responses: the
    command line's report without the listed models, which the server learns
    (:func:`_listed_models`)."""

    def __init__(self, ttl_seconds: float = 5.0) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._cached: dict[str, Any] | None = None

    def get(self, root: Path, *, refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not refresh and self._cached is not None and (now - self._cached_at) < self._ttl:
                return dict(self._cached)
            from actuator.cli import _main as cli_main

            prev = os.environ.get("ACTUATOR_HOME")
            os.environ["ACTUATOR_HOME"] = str(root)
            try:
                report = cli_main._doctor(models=False)
            finally:
                if prev is None:
                    os.environ.pop("ACTUATOR_HOME", None)
                else:
                    os.environ["ACTUATOR_HOME"] = prev
            self._cached = dict(report)
            self._cached_at = time.monotonic()
            return dict(report)


def _parse_cookies(header: str, cookie_name: str) -> list[str]:
    pairs = (piece.partition("=") for piece in header.split(";"))
    return [value.strip() for name, _, value in pairs if name.strip() == cookie_name]


def _make_cookie(cookie_name: str, token: str) -> str:
    jar = cookies.SimpleCookie()
    jar[cookie_name] = token
    kept = jar[cookie_name]
    kept["httponly"] = True
    kept["samesite"] = "Lax"
    kept["path"] = "/"
    return kept.OutputString()


def create_app(
    store: JobStore,
    *,
    token: str | None = None,
    port: int = 8765,
    allow_remote: bool = False,
    chat_manager: ChatSessionManager | None = None,
    addon_manager: AddonManager | None = None,
) -> Any:
    """Create the FastAPI ASGI application for Actuator."""
    fastapi, _ = _require_server_deps()
    from fastapi import FastAPI, File, Form
    from fastapi.openapi.utils import get_openapi
    from fastapi.responses import RedirectResponse, Response, StreamingResponse

    server_token = token or secrets.token_urlsafe(32)
    tickets = download.Tickets()
    cookie_name = f"actuator-token-{port}"
    upload_limit = int(os.environ.get("ACTUATOR_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))

    chat = chat_manager or ChatSessionManager(
        store.admission_lock,
        store.has_active_jobs,
        allowed_steering_root=store.root,
    )
    if getattr(chat, "allowed_steering_root", None) is None:
        chat.allowed_steering_root = store.root
    addons = addon_manager or AddonManager(store.events)
    doctor_cache = _DoctorCache(ttl_seconds=5.0)
    stopping = ShutdownSignal()
    store.before_start = chat.free_for_job

    def _close_chat_in(folders: list[Path]) -> None:
        # A warm chat model in a folder a removal deletes is closed first, so nothing holds its
        # files or memory (``JobStore.remove`` holds the admission lock).
        warm = chat.warm_artifact
        if warm is not None and any(Path(warm).is_relative_to(folder) for folder in folders):
            chat.unload_locked()

    _configure_hub_timeouts()
    store.before_remove = _close_chat_in
    listed = Learned(
        _listed_models,
        changed=lambda: store.events.publish("models.changed", {}),
        stop=stopping.flag,
    )
    model_meta = Learned(
        _learn_model_meta,
        changed=lambda: store.events.publish("models.changed", {}),
        stop=stopping.flag,
        retry_if=lambda value: value is None or bool(isinstance(value, dict) and value.get("retry")),
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:  # however the server ends, its live streams end with it
            stopping.trigger()
            if "huggingface_hub.utils" in sys.modules:
                with suppress(Exception):
                    sys.modules["huggingface_hub.utils"].close_session()

    from actuator import version as actuator_version

    app = FastAPI(
        title="Actuator Job API",
        version=actuator_version() or "0.0.0",
        description=API_GUIDE,
        openapi_url="/v0/openapi.json",
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )

    def _custom_openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            openapi_version=app.openapi_version,
            description=app.description,
            routes=app.routes,
        )
        schema.setdefault("components", {})["securitySchemes"] = {
            "bearerAuth": {"type": "http", "scheme": "bearer"},
            "cookieAuth": {"type": "apiKey", "in": "cookie", "name": cookie_name},
        }
        schema["components"].setdefault("schemas", {})["PipelineReceipt"] = {
            "title": "PipelineReceipt",
            "type": "object",
            "description": (
                "Sealed multi-stage pipeline receipt (`actuator.pipeline/v1`) written to "
                "`receipt.json` upon completing a linear pipeline recipe."
            ),
            "required": [
                "schema",
                "model",
                "final_artifact",
                "final_artifact_kind",
                "stages",
                "completed_at",
            ],
            "properties": {
                "schema": {"type": "string", "const": "actuator.pipeline/v1"},
                "name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "model": {"type": "string"},
                "calibration_data": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "eval_data": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "compat": {"type": "object"},
                "final_artifact": {"type": "string"},
                "final_artifact_kind": {"type": "string"},
                "reference_16bit": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "stages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "stage_id": {"type": "string"},
                            "kind": {"type": "string"},
                            "status": {"type": "string"},
                            "receipt_path": {"type": "string"},
                            "receipt_sha256": {"type": "string"},
                            "output_artifact": {"type": "string"},
                            "artifact_kind": {"type": "string"},
                        },
                    },
                },
                "completed_at": {"type": "string"},
                "integrity_problems": {"type": "array", "items": {"type": "string"}},
            },
        }
        schema["servers"] = [
            {
                "url": f"http://127.0.0.1:{port}",
                "description": "Local Actuator server (loopback default)",
            }
        ]
        schema["security"] = [{"bearerAuth": []}, {"cookieAuth": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi  # type: ignore[method-assign]
    app.state.store = store
    app.state.token = server_token
    app.state.cookie_name = cookie_name
    app.state.allow_remote = allow_remote
    app.state.chat = chat
    app.state.addons = addons
    app.state.stopping = stopping
    app.state.open_file = None
    app.state.info_file = None

    def _matches(given: str) -> bool:
        return hmac.compare_digest(given.encode("utf-8"), server_token.encode("utf-8"))

    def _has_valid_bearer(request: Request) -> bool:
        auth = request.headers.get("authorization", "")
        scheme, _, given = auth.partition(" ")
        return scheme.lower() == "bearer" and _matches(given.strip())

    def _is_same_origin(origin: str, host: str) -> bool:
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        scheme = parsed.scheme.lower()
        if (
            scheme not in ("http", "https")
            or not host
            or parsed.username is not None
            or parsed.password is not None
        ):
            return False
        netloc = parsed.netloc.lower()
        target = host.lower()
        if netloc == target:
            return True
        default_port = ":443" if scheme == "https" else ":80"
        return target.endswith(default_port) and netloc == target[: -len(default_port)]

    def _request_hosts(request: Request) -> tuple[str, ...]:
        host = request.headers.get("host", "").strip()
        hosts: list[str] = [host] if host else []
        if allow_remote and request.client is not None and _is_loopback(request.client.host):
            forwarded = request.headers.get("x-forwarded-host", "")
            first = forwarded.split(",", 1)[0].strip()
            if (
                first
                and not any(ch.isspace() or ch in "/\\@" for ch in first)
                and first.lower() not in {h.lower() for h in hosts}
            ):
                hosts.append(first)
        return tuple(hosts)

    def _origin_matches_request(request: Request, origin: str) -> bool:
        return any(_is_same_origin(origin, candidate) for candidate in _request_hosts(request))

    def _is_cross_origin(request: Request) -> bool:
        origin = request.headers.get("origin")
        if origin is None or origin in _TAURI_ORIGINS:
            return False
        return not _origin_matches_request(request, origin)

    def _authorized(request: Request) -> bool:
        # An export's download, fetched by a browser that cannot send the key: the ticket made
        # for that job's download (`POST .../artifact/ticket`), there alone. Taken first, whatever
        # else the request carries (the page's cookie), so a ticket serves once in every mode.
        if request.method == "GET":
            wanted = download.ARTIFACT_PATH.fullmatch(request.url.path)
            ticket = request.query_params.get("ticket", "")
            if wanted and ticket and tickets.take(ticket, wanted.group(1)):
                return True
        if _has_valid_bearer(request):
            return True
        if not _is_cross_origin(request):
            cookie_vals = _parse_cookies(request.headers.get("cookie", ""), cookie_name)
            if any(_matches(val) for val in cookie_vals):
                return True
        # Allow ?token= for SSE EventSource clients (EventSource cannot set custom headers).
        if request.method == "GET" and request.url.path.endswith(("/events", "/stream")):
            qtok = request.query_params.get("token", "")
            if qtok and _matches(qtok):
                return True
        return False

    def _finite_response(payload: Any, status_code: int = 200) -> Response:
        return Response(
            content=_json_bytes(payload),
            status_code=status_code,
            media_type="application/json",
        )

    def _add_security_headers(response: Response, origin: str | None) -> Response:
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if origin and (origin in _TAURI_ORIGINS or allow_remote):
            response.headers["Access-Control-Allow-Origin"] = origin
            if origin in _TAURI_ORIGINS:
                response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Vary"] = "Origin"
        return response

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Any) -> Response:
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        hostname = urlsplit(f"//{host}").hostname if host else None

        # CORS preflight for Tauri desktop / opt-in remote attach
        if request.method == "OPTIONS" and origin and (origin in _TAURI_ORIGINS or allow_remote):
            resp = Response(status_code=204)
            return _add_security_headers(resp, origin)

        # Host check: loopback only unless allow_remote=True
        if not allow_remote and not _is_loopback(hostname):
            resp = _finite_response(
                _error(
                    "refused",
                    f"Host {host!r} is not a loopback name and this server is bound to loopback",
                ),
                status_code=403,
            )
            return _add_security_headers(resp, origin)

        # Origin check for state-changing requests
        if request.method != "GET" and origin is not None:
            same_origin = _origin_matches_request(request, origin)
            allowed_desktop = origin in _TAURI_ORIGINS
            valid_bearer = _has_valid_bearer(request)
            if not same_origin and not allowed_desktop and not (allow_remote and valid_bearer):
                resp = _finite_response(
                    _error("refused", f"a {request.method} from another origin ({origin}) is refused"),
                    status_code=403,
                )
                return _add_security_headers(resp, origin)

        # First visit token exchange: GET /?token=<token> -> Set-Cookie + 303 /
        if (
            request.method == "GET"
            and request.url.path == "/"
            and request.query_params.get("token")
            and _matches(request.query_params.get("token", ""))
        ):
            resp = RedirectResponse(url="/", status_code=303)
            resp.headers["Set-Cookie"] = _make_cookie(cookie_name, server_token)
            return _add_security_headers(resp, origin)

        if not _authorized(request):
            is_page = request.method == "GET" and not request.url.path.startswith("/v0/")
            has_cookie = (
                not _is_cross_origin(request)
                and bool(_parse_cookies(request.headers.get("cookie", ""), cookie_name))
            )
            reason = unauthorized(
                app.state.open_file,
                app.state.info_file,
                browser=is_page or has_cookie,
            )
            resp = _finite_response(_error("unauthorized", reason), status_code=401)
            resp.headers["WWW-Authenticate"] = "Bearer"
            return _add_security_headers(resp, origin)

        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            response = _finite_response(
                _error("defect", f"{type(exc).__name__}: {exc}"),
                status_code=500,
            )
        return _add_security_headers(response, origin)

    @app.exception_handler(NotFinished)
    async def _handle_not_finished(_req: Request, exc: NotFinished) -> Response:
        return _finite_response(_error("refused", str(exc)), status_code=409)

    @app.exception_handler(_PayloadTooLarge)
    async def _handle_too_large(_req: Request, exc: _PayloadTooLarge) -> Response:
        return _finite_response(_error("refused", str(exc)), status_code=413)

    @app.exception_handler(ActuatorRefusal)
    async def _handle_refusal(_req: Request, exc: ActuatorRefusal) -> Response:
        ref = refusal_record(exc) if (exc.code or exc.remedies or exc.facts) else None
        return _finite_response(
            _error(exc.code or "refused", str(exc), refusal=ref), status_code=400
        )

    @app.exception_handler(_NotFound)
    async def _handle_not_found(_req: Request, exc: _NotFound) -> Response:
        return _finite_response(_error("not_found", str(exc)), status_code=404)

    async def _json_object(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if not raw:
            return {}
        try:
            body = json.loads(raw)
        except ValueError as exc:
            raise ActuatorRefusal(f"the request body is not JSON: {exc}") from None
        if not isinstance(body, dict):
            raise ActuatorRefusal(
                "the request body is JSON but not an object; send this route's keys in one JSON object"
            )
        return body

    def _require_job(job_id: str) -> dict[str, Any]:
        summary = store.get(job_id)
        if summary is None:
            raise _NotFound(f"no job {job_id}")
        return summary

    def _shown_job(job: dict[str, Any] | None, job_id: str | None = None) -> dict[str, Any]:
        """The job as every listing and stream sends it (``server.summary``)."""
        if job is None:
            raise _NotFound(f"no job {job_id}")
        return summarize(job, store.refusal_path(job["id"]))

    def _projects() -> list[dict[str, Any]]:
        """The projects, each with its jobs as they are listed, newest first."""
        shown = {job["id"]: _shown_job(job) for job in store.jobs()}
        listed = store.projects()
        for project in listed:
            project["jobs"] = [shown[i] for i in project["job_ids"] if i in shown]
        return listed

    def _shown_message(message: dict[str, Any]) -> dict[str, Any]:
        """A store event with its job summarized, as ``/v0/events`` sends it."""
        job = message.get("job")
        return {**message, "job": _shown_job(job)} if isinstance(job, dict) else message

    # ------------------------------------------------------------------ core / version / doctor
    @app.get("/v0/version", tags=["System"], response_model=None)
    def get_version():
        """``{"actuator", "api", "documents", "streaming", "features"}``. ``actuator`` is this
        product's version (``actuator-train``'s, installed or in the checkout it runs from), or
        ``null`` where it cannot be known."""
        from actuator import version

        return _finite_response(
            {
                "actuator": version(),
                "api": "v0",
                "documents": list(DOCUMENTS),
                "streaming": True,
                "features": [
                    "sse",
                    "multipart-uploads",
                    "adapter-toggle-compare",
                    "addons-installer",
                    "projects",
                ],
            }
        )

    def _doctor_report(refresh: bool) -> dict[str, Any]:
        """The report as the app reads it (:class:`_DoctorCache`), each engine's entry and
        llama.cpp's GGUF tools' (``tools.gguf``) ``{"reason", "plain"}``."""
        from actuator.cli import _main as cli_main

        report = doctor_cache.get(store.root, refresh=refresh)
        said = cli_main._doctor_plain(report)

        def entry(why: str | None, plain: str | None) -> dict[str, Any]:
            return {"reason": why, **({"plain": plain} if plain else {})}

        report["engines"] = {
            name: entry(why, said["engines"].get(name)) for name, why in report["engines"].items()
        }
        report["tools"] = {
            **report["tools"],
            "gguf": entry(report["tools"].get("gguf"), said["tools"].get("gguf")),
        }
        return report

    def _doctor_listed() -> dict[str, Any]:
        """The report's ``models`` and ``default_model``, learned (:func:`_listed_models`), each
        model's ``downloaded`` read again from the Hugging Face cache; both ``null`` while they
        are being learned."""
        from actuator.recipes import hardware, memory

        learned = listed.get(_listed_key(hardware.detect()))
        if learned is None:
            return {"models": None, "default_model": None}
        return {
            "models": [
                {**row, "downloaded": memory.downloaded(hardware._spec(row))}
                for row in learned["models"]
            ],
            "default_model": learned["default_model"],
        }

    @app.get("/v0/doctor", tags=["System"], response_model=None)
    async def get_doctor(refresh: bool = False):
        """The machine's diagnostics, ``actuator doctor --json``'s report, with every add-on as
        ``GET /v0/addons`` lists it but without the engine's ``download_bytes`` (working it out asks
        the package index), and ``quarantined_jobs``. Each entry of ``engines``, and llama.cpp's
        GGUF tools' ``tools.gguf``, is ``{"reason", "plain"}``: ``reason`` the command line's,
        ``null`` when ready; ``plain``, where it is not ready, one sentence for a person using the
        app, true of this computer, naming no flag, command, setting key, library or file path.
        ``models`` (each listed model's fit here) and ``default_model`` (``{"id", "revision",
        "reason", "plain"}``) read each listed model's files, so they are learned (see the API
        description's learned facts): ``null`` while they are, and ``models.changed`` says when
        they arrive."""
        try:
            report, learned, listed_addons = await asyncio.gather(
                _run_daemon(_doctor_report, refresh, stopping=stopping),
                _run_daemon(_doctor_listed, stopping=stopping),
                _run_daemon(lambda: addons.list_addons(sized=False), stopping=stopping),
            )
        except Stopping:
            return _finite_response(_error("refused", "the server is stopping"), status_code=503)
        report.update(learned)
        report["addons"] = listed_addons
        report["quarantined_jobs"] = list(store.quarantined)
        return _finite_response(report)

    @app.get("/v0/settings", tags=["System"], response_model=None)
    async def get_settings():
        """The person's settings: ``{"offline", "models_folder", "runs_folder",
        "allow_abliteration", "allow_vocab_trim"}``, each ``{"value", "saved", "set_by", "missing",
        "pending"}``. ``value`` is what this server uses now (downloads off; where downloaded
        models are kept; where projects and runs are kept; whether refusal removal is unlocked;
        whether vocabulary trimming is unlocked). ``saved`` is the person's choice, ``null`` for
        the default. ``set_by`` names what decided it where the server was started
        (``HF_HUB_OFFLINE``, ``TRANSFORMERS_OFFLINE``, ``HF_HUB_CACHE``,
        ``HUGGINGFACE_HUB_CACHE``, ``HF_HOME``, ``ACTUATOR_HOME``, ``--root``,
        ``ACTUATOR_ALLOW_ABLITERATION``, or ``ACTUATOR_ALLOW_VOCAB_TRIM``), so the saved choice is
        not read; ``null`` otherwise. ``missing``: the saved folder was not there when the server
        started, so the default is in use. ``pending``: the saved choice takes effect when the
        server starts again (always ``false`` for ``allow_abliteration`` and ``allow_vocab_trim``,
        which take effect immediately). Nothing in a folder is ever moved, copied or deleted."""
        from actuator.server import settings

        return _finite_response(await asyncio.to_thread(settings.state, store.root))

    @app.post("/v0/settings", tags=["System"], response_model=None)
    async def post_settings(request: Request):
        """Save settings: any of ``offline`` (true or false), ``allow_abliteration`` (true or
        false, takes effect immediately without a restart), ``allow_vocab_trim`` (true or false,
        takes effect immediately without a restart), ``models_folder`` and ``runs_folder`` (a
        folder's whole path), ``null`` for the default. Answers as ``GET /v0/settings``. Refused
        for a setting ``set_by`` decides, and for a folder that is not there, is not a folder, cannot
        be written in, or (for projects) already holds files that are not Actuator's."""
        from actuator.server import settings

        body = await _json_object(request)
        updated = await asyncio.to_thread(settings.save, body, store.root)
        if "allow_abliteration" in body:
            store.events.publish("addons.changed", {})
        return _finite_response(updated)

    @app.get("/v0/providers/clis", tags=["System"], response_model=None)
    async def get_providers_clis():
        """Detect installed local subscription CLIs (Claude, Codex, Antigravity, Gemini, OpenCode,
        etc.) alongside BYO API provider status (presence-only, never leaking keys) and recommended
        local judge models."""

        def _detect() -> dict[str, Any]:
            clis: list[dict[str, Any]] = []
            try:
                from actuator.eval.providers import detect_local_clis

                raw_clis = detect_local_clis()
            except (ImportError, ModuleNotFoundError):
                raw_clis = []
            except Exception:
                raw_clis = []

            if isinstance(raw_clis, dict):
                items = [
                    {"id": k, **(v if isinstance(v, dict) else {"value": v})}
                    for k, v in raw_clis.items()
                ]
            else:
                items = list(raw_clis or ())

            unisolated_allowed = os.environ.get("ACTUATOR_ALLOW_UNISOLATED_CLI", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            for item in items:
                if isinstance(item, dict):
                    row = dict(item)
                elif hasattr(item, "as_dict"):
                    row = dict(item.as_dict())
                elif hasattr(item, "__dict__"):
                    row = {k: v for k, v in vars(item).items() if not k.startswith("_")}
                else:
                    continue
                cli_id = str(row.get("id") or row.get("name") or row.get("cli") or "").strip().lower()
                if not cli_id:
                    continue
                name = str(row.get("display_name") or row.get("title") or row.get("name") or cli_id.capitalize())
                command = row.get("command") or row.get("path") or row.get("binary") or row.get("executable")
                installed = (
                    bool(row["installed"])
                    if "installed" in row
                    else bool(row.get("available", bool(command)))
                )
                isolated = bool(row.get("isolated", False))
                usable = bool(installed and (isolated or unisolated_allowed))
                if isolated:
                    isolation_note: str | None = None
                elif unisolated_allowed:
                    isolation_note = (
                        "Unisolated CLI allowed via ACTUATOR_ALLOW_UNISOLATED_CLI=1 "
                        "(lacks enforceable zero-tool isolation)."
                    )
                else:
                    isolation_note = (
                        "Not isolated for untrusted model outputs; set "
                        "ACTUATOR_ALLOW_UNISOLATED_CLI=1 to opt in explicitly."
                    )
                spec_prefix = str(row.get("spec_prefix") or row.get("spec") or f"cli:{cli_id}")
                clis.append(
                    {
                        "id": cli_id,
                        "name": name,
                        "command": str(command) if command else None,
                        "path": str(command) if command else None,
                        "installed": installed,
                        "available": installed,
                        "isolated": isolated,
                        "usable": usable,
                        "isolation_note": isolation_note,
                        "spec_prefix": spec_prefix,
                        "spec": spec_prefix,
                        "version": str(row["version"]) if row.get("version") else None,
                    }
                )

            api_providers = [
                {
                    "id": pid,
                    "name": pname,
                    "env_var": env_var,
                    "configured": bool(os.environ.get(env_var)),
                    "spec_prefix": prefix,
                    "spec": example_spec,
                }
                for pid, pname, env_var, prefix, example_spec in (
                    ("openai", "OpenAI", "OPENAI_API_KEY", "openai/", "openai/gpt-4o-mini"),
                    ("anthropic", "Anthropic", "ANTHROPIC_API_KEY", "anthropic/", "anthropic/claude-sonnet-4-5"),
                    ("openrouter", "OpenRouter", "OPENROUTER_API_KEY", "openrouter/", "openrouter/openai/gpt-4o-mini"),
                    ("openai_compatible", "OpenAI-Compatible Endpoint", "OPENAI_BASE_URL", "openai/", "openai/gpt-4o-mini"),
                )
            ]
            local_models = [
                {
                    "id": "qwen3guard-0.6b",
                    "name": "Qwen3Guard 0.6B (Local)",
                    "spec": "local:Qwen/Qwen3Guard-Gen-0.6B",
                    "backend": "local",
                },
                {
                    "id": "qwen3guard-4b",
                    "name": "Qwen3Guard 4B (Local)",
                    "spec": "local:Qwen/Qwen3Guard-Gen-4B",
                    "backend": "local",
                },
                {
                    "id": "gpt-oss-safeguard-20b",
                    "name": "GPT-OSS Safeguard 20B (Local)",
                    "spec": "local:openai/gpt-oss-safeguard-20b",
                    "backend": "local",
                },
                {
                    "id": "ollama",
                    "name": "Ollama (Local Server)",
                    "spec": "ollama/qwen3:8b",
                    "spec_prefix": "ollama/",
                    "backend": "ollama",
                },
                {
                    "id": "vllm",
                    "name": "vLLM (Local Server)",
                    "spec": "vllm/Qwen/Qwen3-8B",
                    "spec_prefix": "vllm/",
                    "backend": "vllm",
                },
            ]
            return {
                "clis": clis,
                "api_providers": api_providers,
                "local_models": local_models,
            }

        return _finite_response(await asyncio.to_thread(_detect))

    @app.post("/v0/validate", tags=["Recipes"], response_model=None)
    async def post_validate(request: Request):
        """Validate a single-stage training recipe or a linear ``PipelineRecipe`` YAML in-process,
        given as exactly one of ``source_text``, ``source_path`` or ``recipe`` (a catalog id, as
        a ``pipeline`` job takes it). For a ``PipelineRecipe`` (top-level ``stages``), returns
        ``{"ok", "valid", "errors", "warnings", "compat_state", "issues", "stages", "summary",
        "refused"}`` when compatible, and refuses with HTTP 400 and a structured ``refusal``
        record when incompatible or malformed. A request that also gives any of ``model``,
        ``data`` or ``eval_data`` is checked as ``actuator run`` checks it before it starts:
        with those overrides (``data`` as the calibration rows; ``example:<name>`` read as the
        built-in example file), a Hugging Face model id allowed, and the rows a stage needs
        required. Pass optional boolean ``export_anyway`` (``true``) to validate a pipeline whose
        input is a held-back training run (matching ``--export-anyway``). On a valid single-stage
        recipe when ``recipes.compat.validate_recipe_compatibility`` is available, includes
        ``compatibility`` (``{"ok", "state", "canonical_order", "findings", "blocking",
        "warnings"}``) and omits duplicate CLI-worded findings from ``warnings``."""
        body = await _json_object(request)
        result = await asyncio.to_thread(_validate_in_process, body)
        return _finite_response(result)

    @app.get("/v0/recipes", tags=["Recipes"], response_model=None)
    def get_recipes():
        """The named recipes ``train`` takes by ``mode`` and ``recipe``, each recipe key with its
        flag, and ``catalog``: the recipe catalog's entries (``actuator recipes``), each with
        ``path``, the recipe file on this server a ``recipe`` job runs as ``source_path`` (``null``
        where its file is missing), ``available`` (whether this computer's hardware can run it), and
        ``hardware_note`` (plain reason when unavailable, else ``null``) and, for a pipeline
        recipe (top-level ``stages``), ``stages``: ``[{"kind", "config"}]`` as its file writes
        them; ``catalog`` is ``null`` when this install's catalog cannot be read."""
        from actuator.recipes.catalog import fetch_catalog, list_catalog
        from actuator.recipes.named import flag, listing

        listed = listing()
        for entry in listed["keys"]:
            entry["flag"] = flag(entry["key"])
        try:
            entries = list_catalog()
        except ActuatorRefusal:
            entries = None
        catalog = None if entries is None else []
        for entry in entries or ():
            try:
                path: str | None = str(fetch_catalog(str(entry.get("id", ""))))
            except ActuatorRefusal:
                path = None
            available, hardware_note = _catalog_hardware_info(path)
            shown = {**entry, "path": path, "available": available, "hardware_note": hardware_note}
            stages = _catalog_stages(path)
            if stages is not None:
                shown["stages"] = stages
            catalog.append(shown)
        listed["catalog"] = catalog
        return _finite_response(listed)

    @app.get("/v0/train/options", tags=["Recipes"], response_model=None)
    async def get_train_options():
        """Every option of ``actuator train`` a request sets, from the command's own parser:
        ``{"options": [{"name", "flag", "type", "choices", "default", "help", "group"}]}`` in the
        command's order. ``name`` is the flag without its dashes, dashes as underscores (``--lora-r``
        is ``lora_r``); ``type`` is ``switch`` (true or false), ``choice`` (one of ``choices``),
        ``number`` or ``text``; ``default`` is the command's (``null`` where it has none); ``group`` is
        the section of ``actuator train --help`` it is listed under. Left out: help, the flags the
        server sets itself (``--out``, ``--report``, ``--dry-run``, ``--json``,
        ``--overwrite``, ``--live``, ``--new-run-id``) and ``--data`` (the request's source fields).
        ``POST /v0/jobs`` (kind ``train``) and ``POST /v0/train/preview`` take each by its ``name``.
        ``goal`` adds ``choice_words``: each choice in plain words (including ``es`` for
        Evolution Strategies, paired with ``es_population``, ``es_sigma``, ``es_alpha``,
        ``es_antithetic``, ``es_lora``, ``es_backend``, ``es_master_weights``, ``es_batch_size``,
        ``es_reward_shaping``, and ``es_max_tokens``). ``environments`` lists the
        built-in environments a run learns in by trying tasks a checker scores (``actuator train
        env:NAME``): ``[{"name", "title", "spec", "description", "multi_turn", "max_turns",
        "num_tasks"}]`` (``title``: its name to show);
        a ``train`` request names one as ``source_hub``, its ``spec``."""
        from actuator.probes.envs import list_environments

        return _finite_response(
            {
                "options": await asyncio.to_thread(options, "train"),
                "environments": await asyncio.to_thread(list_environments),
            }
        )

    @app.get("/v0/jobs/options", tags=["Jobs"], response_model=None)
    async def get_job_options(kind: str = "train"):
        """``GET /v0/train/options``' list for any job ``kind`` (``train`` when not given):
        ``{"kind", "options": [...]}``, each option of that kind's command, by the same rule. A request
        of that kind takes each by its ``name``. An unknown kind is refused."""
        return _finite_response({"kind": kind, "options": await asyncio.to_thread(options, kind)})

    @app.post("/v0/train/preview", tags=["Recipes"], response_model=None)
    async def post_train_preview(request: Request):
        """What ``actuator train`` would run for this request, without running it: ``{"recipe",
        "settings", "split", "command", "out", "estimate", "refused", "plan"}``. ``plan`` is ``{"engine",
        "engine_installed", "steps", "quant_4bit", "notes"}``: the engine the run uses here (``actuator``,
        ``trl``, ``unsloth`` or ``mlx``; the one the request names, else the one train chooses for this
        machine), whether it is installed, the run's step count where the recipe sets one (else
        ``null``), the 4-bit scheme that engine takes here (``nf4`` on an NVIDIA GPU, ``affine4`` with
        mlx, else ``null``) and train's own notes, each a sentence in plain words (no flag, command
        or setting key). No time estimate. Hub metadata for uncached models is learned off the
        request (see the API description's learned facts): this route waits at most two seconds and
        returns ``plan`` and ``estimate`` as ``null`` while metadata is still fetching, then
        publishes ``models.changed`` once cached so a subsequent preview resolves cleanly. When the
        engine is not installed, ``refused`` is the engine's refusal (code ``engine_missing``,
        remedy ``{"addon": "engine"}``) and ``plan`` is ``{"engine": <the one named, or null>,
        "engine_installed": false, "steps": null, "quant_4bit": null, "notes": []}``. ``estimate``
        is the plan's memory, ``{"peak_gib", "basis", "toggles", "fit"}``, or ``null`` where it
        cannot be estimated; ``fit`` is the verdict this exact plan gets from the run's own start-up
        check (``launch.check_before_download``, the check that refuses a run that does not fit
        before anything downloads): ``{"fit", "peak_gib", "memory_gib", "reason", "basis"}``,
        ``fit`` one of ``fits``, ``fits_low_memory``, ``too_big`` or ``not_checked``, ``peak_gib``
        the figure it compared (each GPU's share on an NVIDIA machine; also the estimate's
        ``peak_gib``, so the plan has one peak), ``memory_gib`` what it compared it with (the
        smallest GPU the run trains on, or the Mac's unified memory; ``null`` where not reported),
        ``reason`` why, and ``basis`` ``"estimated"`` (Actuator's memory estimate of this plan;
        ``"measured"`` is kept for a peak measured on a run of this plan, which no check gives yet),
        ``null`` where no figure was compared. A model that cannot train the examples is refused here
        (code ``model_unsupported``, remedy ``{"choose": "model"}``). Options are named as
        ``GET /v0/train/options`` lists them, beside ``overrides`` (recipe keys); an option the
        command line refuses is refused here with its reason. When
        ``recipes.compat.validate_recipe_compatibility`` is available and a plan was made,
        ``compatibility`` reports how the run's blocks fit together (blocking findings are also
        promoted to ``refused`` and duplicate findings are omitted from ``plan.notes``)."""
        body = await _json_object(request)

        def _warm_preview_hub() -> tuple[str, dict[str, Any] | None, bool]:
            from actuator.recipes import hardware
            from actuator.server.settings import offline_now

            command, early = _preview_prepare(body)
            if early is not None:
                return command, early, False
            offline = offline_now()
            if offline:
                return command, None, False
            deadline = time.monotonic() + PREVIEW_WAIT
            models = _preview_hub_models(body)
            overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
            has_model = bool(body.get("model") or overrides.get("model"))
            has_recipe = bool(body.get("recipe"))
            if not has_model and not has_recipe:
                default_info = listed.get(
                    _listed_key(hardware.detect()),
                    wait=max(0.0, deadline - time.monotonic()),
                )
                if default_info is None:
                    return command, _empty_preview(command), False
                default_model = default_info.get("default_model")
                if isinstance(default_model, dict) and isinstance(default_model.get("id"), str):
                    mid = default_model["id"]
                    rev = default_model.get("revision")
                    spec = f"{mid}@{rev}" if isinstance(rev, str) and rev else mid
                    if spec not in models and not Path(spec).expanduser().is_dir():
                        models.append(spec)
            for spec in models:
                meta = model_meta.get(
                    (spec, False),
                    wait=max(0.0, deadline - time.monotonic()),
                )
                if meta is None:
                    return command, _empty_preview(command), False
                if not meta.get("ok") and meta.get("refusal") is not None:
                    return command, _empty_preview(command, refused=meta["refusal"]), False
            may_hit_hub = _is_remote_hub_dataset(body) or bool(models) or not has_model or has_recipe
            return command, None, may_hit_hub

        try:
            command, early, may_hit_hub = await _run_daemon(_warm_preview_hub, stopping=stopping)
            if early is not None:
                return _finite_response(early)
            try:
                result = await _run_daemon(
                    _train_preview_in_process,
                    body,
                    stopping=stopping,
                    timeout=PREVIEW_WAIT if may_hit_hub else None,
                    on_late=(
                        (lambda: store.events.publish("models.changed", {}))
                        if may_hit_hub
                        else None
                    ),
                )
            except TimeoutError:
                result = _empty_preview(command)
        except Stopping:
            return _finite_response(_error("refused", "the server is stopping"), status_code=503)
        return _finite_response(result)

    # ------------------------------------------------------------------ projects
    @app.get("/v0/projects", tags=["Projects"], response_model=None)
    async def get_projects():
        """The projects, newest active first: ``{"projects": [{..., "job_ids", "jobs"}]}``. ``jobs`` is
        the project's jobs, newest first, each a job summary (see the API description)."""
        return _finite_response({"projects": await asyncio.to_thread(_projects)})

    @app.post("/v0/projects/rename", tags=["Projects"], response_model=None)
    async def post_rename_project(request: Request):
        body = await _json_object(request)
        renamed = await asyncio.to_thread(store.rename_project, body.get("name"), body.get("to"))
        if renamed is None:
            raise _NotFound(f"no project {body.get('name')!r}")
        return _finite_response(renamed)

    # ------------------------------------------------------------------ jobs CRUD & snapshots
    @app.get("/v0/jobs", tags=["Jobs"], response_model=None)
    async def get_jobs(project: str | None = None):
        """Every job, newest first (``project`` filters by project): ``{"jobs": [<job summary>],
        "quarantined"}``. A job summary is described in the API description."""
        listed = await asyncio.to_thread(
            lambda: [_shown_job(job) for job in store.jobs(project=project)]
        )
        return _finite_response({"jobs": listed, "quarantined": list(store.quarantined)})

    @app.post("/v0/jobs", tags=["Jobs"], status_code=201, response_model=None)
    async def post_jobs(request: Request):
        """Start a job: 201 with its job summary. ``kind`` is one of ``recipe``, ``pipeline``,
        ``train``, ``resume``, ``search``, ``eval``, ``merge``, ``abliterate``, ``convert``,
        ``steer``, ``diff``, ``compress-rotate``, ``compress-prune``, ``compress-recover``,
        ``compress-draft-head``, ``compress-search``, ``export``, ``push``,
        ``generate``,
        ``data-validate``, ``data-split``, ``data-filter``. Every option of the kind's command is a field
        named as ``GET /v0/jobs/options?kind=`` lists it: a switch is ``true`` or ``false`` (``false``
        writes ``--no-X`` where the command has it), a list repeats a flag that takes several,
        ``null`` leaves it unset; ``train`` also takes ``mode``, ``recipe``, ``overrides`` (recipe keys),
        ``more_sources`` and ``mix_weights``. ``pipeline`` runs a linear multi-stage recipe from
        ``recipe`` (file path or catalog id), ``source_path``, or ``source_text`` and seals its
        stages into an ``actuator.pipeline/v1`` receipt; its ``data``, ``eval_data`` and
        ``calibration_data`` (and an ``eval``'s) take ``example:<name>``, read as the built-in
        example file. ``compress-rotate`` (offline SpinQuant
        rotation), ``compress-prune`` (structural REAP MoE expert pruning), and
        ``compress-recover`` (training-free EoRA quality recovery) require the isolated
        ``vllm-export`` add-on (refused with ``addon_missing`` naming ``{"addon": "vllm-export"}``
        when absent). ``compress-draft-head`` (SpecForge EAGLE-3/MTP speculative draft head)
        requires the isolated Linux CUDA ``speculative`` add-on. ``compress-search`` runs
        verifier-gated quantization config search. ``compress-recover``, ``compress-draft-head``,
        and ``compress-search`` take ``model`` (a local Hugging Face directory or Hugging Face
        Hub ID).
        A ``pipeline`` with a check of a copy made for vLLM (an ``eval`` stage whose runtime, its
        own or the last ``export``'s before it, is ``vllm``), an ``eval`` comparing such a copy,
        and a ``resume`` of such a pipeline are refused before any process starts where neither
        vLLM nor compressed-tensors is installed (``addon_missing`` naming ``{"addon": "vllm"}``,
        the add-on offered on Linux only).
        ``export`` accepts local model directories or Hugging Face Hub IDs; ``eval`` accepts local
        model directories, single ``.gguf`` files, or Hugging Face Hub IDs. ``export``, ``push``,
        ``eval`` and ``diff`` take ``job``, a finished job's id, in place of ``artifact``: the model that job saved; an ``eval`` given
        ``job`` and no ``against`` judges it against the model its run started from (refused with
        code ``no_original_model`` when that cannot be told); a LoRA adapter kept alone is judged
        on that original, merged as its export would be. A model its run's gate held back is
        exported or pushed only with ``export_anyway: true`` (``--export-anyway``), the person's
        own choice; asked for by ``job`` without it, it is refused before any process starts. A
        converted model whose checks did not all pass or whose record does not verify is refused
        for ``export`` and ``push`` unconditionally (whether named by ``job`` or by ``artifact``).
        ``resume`` takes ``job``, a job whose
        summary says ``resumable``. The request is checked by the command line's own parser
        before any process starts; one it refuses is refused with its reason. ``generate`` from
        documents alone: ``documents`` (a file or folder), ``backend`` (``ollama`` or ``transformers``),
        ``model``, ``endpoint`` (Ollama's) and ``count`` (questions per document), with
        ``max_new_tokens`` 4096 unless given. A job the training engine is needed for (see the API
        description) is refused before any process starts when the engine is not installed (code
        ``engine_missing``, naming ``{"addon": "engine"}``); an ``eval`` that is only the
        ``quantized`` comparison of an MLX model on an Apple Silicon Mac needs only the Mac engine
        (mlx-lm runs both of its passes); a GGUF export without llama.cpp's
        tools, likewise, where offline mode keeps the export from downloading them itself (code
        ``export_tools_missing``). A GGUF export of a whole model
        with a converter of the person's own needs no engine. Adding to Ollama (``ollama``) where
        Ollama is not installed is refused before any process starts (code ``ollama_missing``),
        and under a name Ollama already has, unless ``ollama_replace`` is ``true`` (code
        ``ollama_name_taken``, facts ``{"names"}``); the export asks Ollama again just before it
        adds the model, so a model added under that name meanwhile is not replaced either.
        ``abliterate`` jobs are locked by default and refused (code ``abliteration_locked``) until
        ``allow_abliteration`` is enabled in ``POST /v0/settings``. Vocabulary trimming
        (``trim_vocab`` on ``export`` or ``compress`` jobs, ``export.trim_vocab`` in ``recipe``,
        ``pipeline`` or ``train`` overrides, ``resume`` of a run whose recipe enables
        ``export.trim_vocab``, or ``search`` specs / base recipes enabling ``export.trim_vocab``)
        is locked by default and refused (code ``vocab_trim_locked``) until ``allow_vocab_trim``
        is enabled in ``POST /v0/settings``."""
        body = await _json_object(request)
        created = await asyncio.to_thread(store.create, body)
        return _finite_response(_shown_job(created), status_code=201)

    @app.get("/v0/jobs/{job_id}", tags=["Jobs"], response_model=None)
    async def get_job(job_id: str):
        """One job's summary (see the API description)."""
        job = await asyncio.to_thread(_require_job, job_id)
        return _finite_response(await asyncio.to_thread(_shown_job, job))

    @app.delete("/v0/jobs/{job_id}", tags=["Jobs"], status_code=204, response_class=Response)
    def delete_job(job_id: str) -> None:
        """Remove the job and every job made from it, each with its folder: an ``export``,
        ``push``, ``eval`` or ``diff`` whose request named it by ``job``, or, naming no listed job, whose
        model (its ``source``) is in its report folder (the innermost, where report folders
        nest), then each made from those. A run made from it (``again_from``, a ``resume``, a
        merge) stays. All of them go, or none where one folder cannot be moved
        aside (refused, naming it); ``job.removed`` is sent for each removed, and a folder that
        could not be wholly deleted after is named in a refusal (the server deletes it when it
        next starts). Refused (409) while the job itself, any job made from it, or another active
        job using its files is queued or running, and (400) where a job's folder in the server's
        folder is a link, which only the person can judge. A job whose report folder is outside the
        server's folder (its request's ``out``, as an export saved elsewhere) leaves that folder and
        every file in it, ``artifact.path`` among them, where it is. Refused (400, code ``in_use``)
        where a finished pipeline that resumed it keeps its smaller copy or model in its folder
        (a resumed pipeline names the steps its first run finished where that run wrote them)."""
        if not store.remove(job_id):
            raise _NotFound(f"no job {job_id}")

    @app.post("/v0/jobs/{job_id}/cancel", tags=["Jobs"], response_model=None)
    async def post_cancel_job(job_id: str):
        await asyncio.to_thread(_require_job, job_id)
        updated = await asyncio.to_thread(store.cancel, job_id)
        return _finite_response(_shown_job(updated, job_id))

    @app.post("/v0/jobs/{job_id}/stop", tags=["Jobs"], response_model=None)
    async def post_stop_job(job_id: str):
        """Stop and Keep: the run stops at the end of its step, keeps its model and judges it as
        a finished run is judged (``stop_requested`` true; it ends ``stopped``). A conversion
        (kind ``convert``) pauses instead: it is sent SIGTERM once, finishes its step, saves its
        place and ends ``paused`` (``stop_requested`` true), and ``POST /v0/jobs/{id}/resume``
        carries it on; refused before its first logged step, and on Windows. Refused until the
        run has logged its first training step (its ``progress.step`` is ``null`` until then;
        cancel it instead), for a job that trains no single model, and for a Mac engine run whose
        method trains to its end without Stop and Keep (``trains_to_end``; MLX SFT and ES support Stop
        and Keep). Asked once training has ended (the run is judging or saving
        its model), it changes nothing: ``stop_requested`` stays false, the job's log says so,
        and the run ends ``completed``, as it does where the stop came during its last step."""
        await asyncio.to_thread(_require_job, job_id)
        updated = await asyncio.to_thread(store.stop, job_id)
        return _finite_response(_shown_job(updated, job_id))

    @app.post("/v0/jobs/{job_id}/resume", tags=["Jobs"], response_model=None)
    async def post_resume_job(job_id: str):
        """Carry on a conversion (kind ``convert``) whose summary says ``resumable``, in place: the
        same job, run number and report folder, its command run again, which continues from the
        last place it saved (``actuator convert`` continues when run again on the same
        ``--out``). Its summary comes back ``queued``. A training run resumes as a new run
        instead (``POST /v0/jobs``, kind ``resume``); any other kind, a job not yet ended, and a
        conversion with nothing saved to carry on from are refused."""
        await asyncio.to_thread(_require_job, job_id)
        updated = await asyncio.to_thread(store.resume, job_id)
        return _finite_response(_shown_job(updated, job_id))

    @app.post("/v0/convert/plan", tags=["Jobs"], response_model=None)
    async def post_convert_plan(request: Request):
        """What a conversion (``POST /v0/jobs`` kind ``convert``, the same fields) would do here,
        without doing it: ``{"plan", "refused", "command"}``. ``plan`` is ``actuator convert
        --dry-run``'s own JSON (the model's layers and what each becomes, the stages and their
        tokens, the data, the memory estimate against this computer's free graphics-card memory,
        ``fits``), run in a process of its own: it reads only the model's configuration.
        ``refused`` is the refusal record where it would be refused before it starts (code
        ``out_of_memory`` where its estimate does not fit the free memory, with a smaller model
        and the lighter settings that fit as remedies; also where a pass size the request forced,
        ``micro_batch``, is over the free memory, which the dry run itself refuses on any device
        whose free memory is known, with the largest size that fits as the remedy; and for a
        failure the command line does not name as a refusal, with its last line); ``command``
        the line it would run."""
        body = await _json_object(request)
        try:
            result = await _run_daemon(_convert_plan, body, stopping=stopping)
        except Stopping:
            return _finite_response(_error("refused", "the server is stopping"), status_code=503)
        return _finite_response(result)

    @app.get("/v0/jobs/{job_id}/log", tags=["Jobs"], response_model=None)
    def get_job_log(job_id: str, after: str | None = None):
        job = _require_job(job_id)
        return _finite_response(_log(job, store.log_path(job_id), _after(after)))

    @app.get("/v0/jobs/{job_id}/metrics", tags=["Jobs"], response_model=None)
    def get_job_metrics(job_id: str, after: str | None = None):
        """The job's logged progress rows (``metrics.jsonl``; a conversion's ``progress.jsonl``)."""
        job = _require_job(job_id)
        return _finite_response(_rows(_metrics_path(job), _after(after)))

    @app.get("/v0/jobs/{job_id}/documents", tags=["Jobs"], response_model=None)
    async def get_job_documents(job_id: str):
        """The job's records: ``{"receipt", "gate_plain", "search", "tries",
        "refusal", "recipe"}`` (plus ``"convert"`` for a ``convert`` job: its ``manifest``,
        ``chat_check``, ``niah``, ``gates``, ``verdict`` and ``kernels``). ``receipt`` holds either
        a training run receipt (``actuator.receipt/v1``) or a multi-stage pipeline receipt
        (``actuator.pipeline/v1``), each verified with its ``integrity_problems`` list.
        ``gate_plain`` is the run's check in plain words, for a person
        using the app, made from its record's own fields: what was compared, on how many
        examples, what it found, and what that means for exporting (it passed or did not pass the
        export check; whether it can be exported, or its export was held back), naming no
        statistic, flag or setting key; a string wherever the run wrote a record (``receipt``),
        saying so where the record does not verify, and ``null`` where it wrote none. ``tries`` lists a finished
        search's tries from its record, ``[{"number",
        "settings", "score", "status", "reason", "duplicate_of", "report"}]`` (``settings``: the try's
        chosen values; ``score``: its score on the dev rows; ``report``: its report folder); ``null``
        until the search has written its record, which it does when it ends. ``search`` carries
        ``plain``, the search's result in the plain sentences ``actuator explain`` gives, where its
        record can be read. ``receipt.ship_gate.reason`` is the command line's reason with its
        flags left out (the run's ``receipt.json`` keeps the command line's words). ``quantized``
        is the comparison of a smaller copy with its full model (``actuator.quantized/v1``, the
        ``quantized.json`` an ``eval`` with ``quantized``, a pipeline's ``eval`` stage, or a GGUF
        export wrote), with its ``integrity_problems``; ``null`` where there is none.
        ``pipeline`` is a pipeline's (or its ``resume``'s) steps, ``{"name", "model",
        "calibration_data", "eval_data", "final_artifact", "final_artifact_kind", "stages":
        [{"index", "stage_id", "kind", "config", "state", "output_artifact",
        "artifact_kind"}]}`` (``state``: ``waiting``, ``running``, ``done``, ``failed``,
        ``stopped``, or ``resumed`` where a resume took it from the first run); ``null`` for any
        other job."""
        job = await asyncio.to_thread(_require_job, job_id)
        docs = await asyncio.to_thread(_documents, job, store.refusal_path(job_id))
        return _finite_response(docs)

    @app.get("/v0/jobs/{job_id}/export/options", tags=["Export"], response_model=None)
    async def get_job_export_options(job_id: str):
        """Whether this job's model may be exported here, and the ways to export it:
        ``{"state", "reason", "main", "more", "ollama"}``. The model is the one the job kept (the job
        summary's ``model``: a run's export or what its gate held back, a search's chosen try's).
        ``state`` is ``ready``; ``held`` (the run's gate held its export back; each request exports
        the model the run scored, and ``reason`` says why); ``blocked`` (a conversion whose checks held
        its model back: nothing is offered, and ``reason`` names the checks); ``unverified`` (the
        run's record does not verify, so nothing is offered); or ``no_model`` (unfinished, or no model kept). ``reason`` is
        sentences, in plain words, on every state: on a held run the gate's; then, where a way out
        is not offered here, why: a LoRA adapter kept alone is made one model with its original
        only where the training engine is installed, Actuator does not fetch the export tools for
        this computer, or Ollama is not installed; ``null`` when ready and nothing is missing. On a
        held run ``reason`` is the run's check in plain words (``gate_plain`` of its documents).
        ``main`` is the ways out (Add to Ollama, where Ollama is installed; Save the File small
        ``q4_k_m`` and full ``f16``), offered on Linux and Apple Silicon Macs, where Actuator
        fetches llama.cpp's export tools (the export downloads them the first time); Actuator does
        not fetch them on Windows yet, so adding to Ollama and saving the one file are not offered
        there (make the file in WSL). On a held
        run each entry's ``command`` is the line Export Anyway runs (with ``--export-anyway``),
        and its ``request`` is sent with ``export_anyway: true`` for it; ``more`` every other type
        ``actuator export`` writes on this machine:
        the other GGUF types (including dynamic VRAM-budgeted GGUF with assistant-dense imatrix),
        MLX (full, 4-bit, 8-bit, plus mixed 4/6-bit and MXFP4 when mlx-lm is installed) on Apple
        silicon, the LoRA adapter where the run kept one, torchao's schemes where torchao is
        installed and llm-compressor's (including FP8_BLOCK and AutoRound W4A16) where its
        environment is. For a LoRA adapter kept alone (a run's ``export-adapter``, the default), the
        adapter is always offered and every other way only where the training engine is installed,
        ``actuator export`` merging it onto its original first (on the NVIDIA GPUs where there are
        any, else in this computer's memory), the merged 16-bit Hugging Face model itself
        (``merged``) among them. Each entry is ``{"id", "label", "request",
        "size_bytes", "command"}``: ``request`` is the ``POST /v0/jobs`` body that starts it,
        ``size_bytes`` the file's size worked out from the model's parameter count and the type's
        bits per weight (an estimate; the adapter's is exact), ``null`` where it cannot be worked
        out, and ``command`` the same export as an ``actuator export`` line (without ``--out``,
        which the job is given when it starts). Add to Ollama's ``request.ollama`` is a name for
        this run alone: its project's name and its ``run_number``, which never changes
        (``sample-3``), or ``actuator-`` and the job id's first 8 characters where the project's
        name has no letter or digit Ollama takes; never a name Ollama already has (then the next
        free number after it, ``sample-3-2``). ``ollama`` is ``{"installed", "names"}``:
        whether Ollama is on this computer, and the models it already has (``ollama list``; empty
        where it is not installed or does not answer). Ollama replaces a model whose name it
        already has, so ``POST /v0/jobs`` refuses such a name (code ``ollama_name_taken``, facts
        ``{"names"}``) unless the request carries ``ollama_replace: true``."""
        job = await asyncio.to_thread(_require_job, job_id)

        def _answer() -> dict[str, Any]:
            shown = _shown_job(job)
            kept = None
            if shown["ended"] in ("completed", "stopped"):
                with suppress(ActuatorRefusal):
                    kept = store.run_model(job_id)
            # The record that speaks for the model: its run's, beside it (a search's chosen try's).
            run = kept[0].parent if kept is not None else Path(job["report"])
            return export_options(shown, kept=kept, verified=verified(run))

        return _finite_response(await asyncio.to_thread(_answer))

    @app.get("/v0/jobs/{job_id}/quality", tags=["Export"], response_model=None)
    async def get_job_quality(job_id: str):
        """How the GGUF files a finished job made compare with the full-size model they were
        made from: an ``export`` job's own files, or the file a training run's recipe exported
        itself (``export.format: gguf``, in the run's ``export-gguf``). ``{"state", "reason",
        "files", "fit", "rows", "vocab_trimmed", "long_context_recall", "agent_verdict"}``: ``state`` is ``judged`` (``actuator export``
        compared each smaller file with the full-size model on the examples the run held back, its
        record's digest holds and every file it compared has the bytes it compared), ``not_judged``
        (no comparison was made: too little held-back text, ``--no-judge``, or a model of no run),
        ``unverified`` (the record, or a file it compared, changed after it was written: no figure
        is given, ``reason`` says so), or ``none`` (the job made no GGUF file, or has not
        finished). ``files`` is each GGUF file, ``{"file", "path", "size_bytes"}``, and where
        judged its ``type``, ``kld_mean`` (mean KL divergence from the full-size model),
        ``delta_ppl`` (perplexity change), ``top_token_agreement`` (how often both pick the same
        next token, a fraction), ``rows``, ``prompt_tokens_per_second`` and
        ``generated_tokens_per_second`` (``llama-bench`` on this computer), each ``null`` where
        not measured. ``fit`` is, for a file sized to fit (``--target-vram``, ``--max-kld``),
        ``{"target_bytes", "total_bytes", "file_bytes", "kv_bytes", "context", "kv_quant",
        "alloc_mode", "calibration_mode", "measured_kld"}``: the memory asked for and what the
        file, its conversations of ``context`` tokens and llama.cpp's working memory come to, as
        worked out before it was written, from the comparison's sealed record; ``null`` for any
        other file and where no comparison was written. ``vocab_trimmed`` is ``true`` when
        vocabulary trimming (``--trim-vocab``) was applied (removed words cannot be generated on
        unrelated topics, and any comparison covers only the kept vocabulary). ``long_context_recall``
        and ``agent_verdict`` surface KV-matched long-context recall and paired agent-loop verdict
        results from ``quantized.json`` when present, else ``null``. Reading a file's
        identity the first time reads the whole file, on threads of the route's own, so a page
        asking for many exports at once never holds up the server's other routes."""
        job = await asyncio.to_thread(_require_job, job_id)

        def _job_trimmed(report: Path) -> bool:
            req = job.get("request")
            if isinstance(req, dict) and _is_trim_vocab_enabled(req.get("trim_vocab")):
                return True
            if any(
                w == "--trim-vocab" or w.startswith("--trim-vocab=")
                for w in (job.get("command") or ())
                if isinstance(w, str)
            ):
                return True
            if job.get("kind") in KEEPS:
                for cand in (report / "recipe.yaml", report / "recipe.toml"):
                    if cand.is_file() and _yaml_file_requests_vocab_trim(cand):
                        return True
                source_val = job.get("source")
                if isinstance(source_val, str) and source_val:
                    src_path = Path(source_val).expanduser()
                    if src_path.is_file() and _yaml_file_requests_vocab_trim(src_path):
                        return True
                receipt_path = report / "receipt.json"
                if receipt_path.is_file():
                    with suppress(OSError, ValueError):
                        receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))
                        if isinstance(receipt_doc, dict) and _doc_requests_vocab_trim(
                            receipt_doc.get("recipe")
                        ):
                            return True
            return False

        def _answer() -> dict[str, Any]:
            shown = _shown_job(job)
            folder: Path | None = None
            trimmed = False
            if shown["ended"] in ("completed", "stopped"):
                report = Path(job["report"])
                if job.get("kind") == "export":
                    folder = report
                    trimmed = _job_trimmed(report)
                elif job.get("kind") in KEEPS:
                    folder = report / RUN_GGUF
                    trimmed = _job_trimmed(report)
            return export_quality(folder, trimmed=trimmed)

        answer = await asyncio.get_running_loop().run_in_executor(_QUALITY_THREADS, _answer)
        return _finite_response(answer)

    @app.get("/v0/jobs/{job_id}/explain", tags=["Jobs"], response_model=None)
    async def get_job_explain(job_id: str):
        job = await asyncio.to_thread(_require_job, job_id)
        explained = await asyncio.to_thread(_explain_in_process, Path(job["report"]))
        return _finite_response(explained)

    def _find_diff_path(job: dict[str, Any]) -> Path | None:
        from actuator.diff.report import DIFF_FILENAME

        report = Path(job["report"])
        candidates = (
            [report / DIFF_FILENAME, report / "diff" / DIFF_FILENAME]
            if job.get("kind") == "diff"
            else [report / "diff" / DIFF_FILENAME, report / DIFF_FILENAME]
        )
        for path in candidates:
            if path.is_file():
                return path
        if job.get("kind") != "diff":
            # Look for the newest completed diff job made from this run.
            resolved_report = report.resolve(strict=False)
            for other in store.jobs():
                if other.get("kind") != "diff" or other.get("status") != "finished":
                    continue
                req = other.get("request") or {}
                matches_job = req.get("job") == job["id"]
                matches_source = False
                src = other.get("source")
                if not matches_job and isinstance(src, str) and src:
                    with suppress(OSError, ValueError):
                        matches_source = Path(src).resolve(strict=False).is_relative_to(resolved_report)
                if matches_job or matches_source:
                    child_diff = Path(other["report"]) / DIFF_FILENAME
                    if child_diff.is_file():
                        return child_diff
        return None

    def _read_verified_diff(diff_path: Path) -> dict[str, Any]:
        from actuator.diff.report import DIFF_SCHEMA, verify_diff_report

        ok, problems = verify_diff_report(diff_path)
        try:
            loaded = json.loads(diff_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        doc: dict[str, Any] = dict(loaded) if isinstance(loaded, dict) else {"schema": DIFF_SCHEMA}
        doc["integrity_problems"] = [] if ok else list(problems)
        return doc

    @app.get("/v0/jobs/{job_id}/diff", tags=["Jobs"], response_model=None)
    async def get_job_diff(job_id: str):
        """Return the digest-verified ``actuator.diff/v1`` model-diff report for ``job_id``
        (either a ``diff`` job itself or a run with a computed diff report), including
        ``integrity_problems`` (empty when valid, non-empty if the file was modified). Returns
        404 when no diff has been computed yet."""
        job = await asyncio.to_thread(_require_job, job_id)
        diff_path = await asyncio.to_thread(_find_diff_path, job)
        if diff_path is None:
            raise _NotFound(f"No model diff has been computed yet for job {job_id}")
        report = await asyncio.to_thread(_read_verified_diff, diff_path)
        return _finite_response(report)

    def _download_of(job_id: str) -> download.Download:
        """What the download of export ``job_id`` sends: its ``artifact`` as the listing names it
        (its one GGUF file, else its folder), found from the job's record alone."""
        job = _shown_job(store.get(job_id), job_id)
        if job.get("kind") != "export":
            raise ActuatorRefusal(
                "This job is not an export, and only an export's files are downloaded. "
                "Nothing was sent."
            )
        if job.get("status") != "finished":
            raise NotFinished("This export has not finished: its files can be downloaded once it has.")
        if job.get("ended") != "completed":
            how = {"failed": "failed", "cancelled": "was cancelled", "lost": "was interrupted"}
            raise ActuatorRefusal(
                f"This export {how.get(job.get('ended') or '', 'did not finish')}, so it has no "
                "files to download. Nothing was sent."
            )
        found = job.get("artifact")
        if not found:
            raise _NotFound(_GONE)
        try:
            return download.plan(
                Path(found["path"]),
                Path(job["report"]),
                _download_name(job, store.origin(job_id)),
            )
        except FileNotFoundError:
            raise _NotFound(_GONE) from None
        except OSError as exc:
            raise ActuatorRefusal(
                f"This export's files in {job['report']} could not be read "
                f"({exc.strerror or exc}). Nothing was sent."
            ) from None

    @app.get(
        "/v0/jobs/{job_id}/artifact",
        tags=["Export"],
        response_model=None,
        response_class=Response,
        responses={
            200: {
                "description": "The export's one GGUF file, or its folder as one .zip",
                "content": {"application/octet-stream": {}, "application/zip": {}},
            },
        },
    )
    async def get_job_artifact(job_id: str):
        """A completed export's files, to save: its one GGUF file as it is, else its folder as
        one `.zip` made as it is sent (each file stored as it is). Either way `Content-Length` is
        known before the first byte, so a download cut short (the export removed meanwhile, a
        file changed) ends short of it and the browser says it failed. Sent whole, never in
        part: there is no `Range` (`Accept-Ranges: none`), so a download that stopped starts
        again from the app's Download. `Content-Disposition: attachment` names it after its
        project, run and form. Nothing but the export's own files is ever sent: refused where
        its folder, or anything in it, is a link or not a regular file, and each file is opened
        once without following a link and must be the very file listed, which is then read from
        that open file alone. Besides the key's header or cookie, a ticket (`?ticket=`,
        `POST /v0/jobs/{job_id}/artifact/ticket`) lets a browser that cannot send the key fetch
        it, once. Refused (400) for a job that is not an export, or that ended without its
        files; 409 while it runs; 404 where its files are gone."""
        sent = await asyncio.to_thread(_download_of, job_id)
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Accept-Ranges": "none",
            "Content-Length": str(sent.size),
            "Content-Disposition": f'attachment; filename="{sent.name}"',
        }
        if sent.members is not None:
            return StreamingResponse(
                download.zip_stream(sent), media_type="application/zip", headers=headers
            )
        try:
            opened = await asyncio.to_thread(download.open_file, sent)
        except FileNotFoundError:
            raise _NotFound(_GONE) from None
        return StreamingResponse(
            download.file_stream(opened, sent),
            media_type="application/octet-stream",
            headers=headers,
        )

    @app.post("/v0/jobs/{job_id}/artifact/ticket", tags=["Export"], response_model=None)
    async def post_job_artifact_ticket(job_id: str):
        """A ticket for the download of export `job_id` (`GET /v0/jobs/{job_id}/artifact`):
        `{"ticket", "url", "expires_in", "name", "size_bytes"}`. A browser's own download (a
        link it follows) cannot send the key's header, and the key in an address would stay in
        its history and any proxy's log, so the app asks for a ticket with the key and the
        browser fetches `url` (this server's path, the ticket in it): good for that download
        alone, once, within `expires_in` seconds, and kept in memory only. Refused as the
        download is, before a ticket is made."""
        sent = await asyncio.to_thread(_download_of, job_id)
        ticket = tickets.issue(job_id)
        return _finite_response(
            {
                "ticket": ticket,
                "url": f"/v0/jobs/{quote(job_id, safe='')}/artifact?ticket={ticket}",
                "expires_in": tickets.seconds,
                "name": sent.name,
                "size_bytes": sent.size,
            }
        )

    # ------------------------------------------------------------------ real-time SSE streams
    @app.get("/v0/events", tags=["Streaming"], response_model=None)
    async def stream_global_events(request: Request):
        """Server-sent events for the whole server: ``connected`` with ``{"jobs", "projects",
        "quarantined"}`` (each job a job summary), then every change as it happens: ``job.created`` and
        ``job.updated`` with ``{"type", "at", "job": <job summary>}``, ``job.removed`` with ``{"type",
        "at", "id"}``, ``project.renamed`` with ``{"type", "at", "from", "to"}``, an add-on install's
        ``addon.*`` events, and ``models.changed`` and ``addons.changed`` with ``{"type", "at"}`` when
        the default model or the engine's download size has been learned and differs from what was
        kept (ask ``GET /v0/models`` or ``GET /v0/addons`` again). A running job's progress is looked
        at every second and sent as ``job.updated`` when it moved. A comment line keeps a quiet
        connection open every 15 seconds."""
        async def _gen() -> AsyncIterator[bytes]:
            sub = store.events.subscribe()
            _, queue = sub
            sent: dict[str, Any] = {}  # a running job's id -> the progress last sent
            quiet = 0.0
            try:
                jobs = await asyncio.to_thread(lambda: [_shown_job(j) for j in store.jobs()])
                yield _sse_frame(
                    "connected",
                    {
                        "jobs": jobs,
                        "projects": await asyncio.to_thread(_projects),
                        "quarantined": list(store.quarantined),
                    },
                )
                sent = {job["id"]: job["progress"] for job in jobs if job["status"] == "running"}
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await stopping.wait(queue.get(), timeout=PROGRESS_SECONDS)
                    except Stopping:
                        break
                    except asyncio.TimeoutError:
                        # A running job's progress, sent as job.updated whenever it moved.
                        running = [j for j in await asyncio.to_thread(store.jobs) if j["status"] == "running"]
                        moved = False
                        for job in running:
                            shown = await asyncio.to_thread(_shown_job, job)
                            if sent.get(job["id"]) != shown["progress"]:
                                sent[job["id"]] = shown["progress"]
                                moved = True
                                yield _sse_frame(
                                    "job.updated",
                                    {"type": "job.updated", "at": _now(), "job": shown},
                                )
                        quiet = 0.0 if moved else quiet + PROGRESS_SECONDS
                        if quiet >= 15.0:
                            quiet = 0.0
                            yield b": keepalive\n\n"
                        continue
                    shown_msg = await asyncio.to_thread(_shown_message, msg)
                    job = shown_msg.get("job")
                    if isinstance(job, dict) and job.get("status") == "running":
                        sent[job["id"]] = job.get("progress")
                    yield _sse_frame(msg["type"], shown_msg)
            finally:
                store.events.unsubscribe(sub)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v0/jobs/{job_id}/stream", tags=["Streaming"], response_model=None)
    async def stream_job(job_id: str, request: Request, log_offset: int = 0):
        """Server-sent events for one job: ``status`` (``{"job": <job summary>}``) whenever its status,
        outcome, how it ended or its progress changes; ``log``, ``metric``, ``phase``,
        ``completion``, and ``surgery.trial`` rows as they are written; ``done``
        (``{"job": <job summary>}``) when it has finished; ``deleted`` when it is removed."""
        job = await asyncio.to_thread(_require_job, job_id)
        report = Path(job["report"])
        log_path = store.log_path(job_id)
        metrics_path = _metrics_path(job)
        phases_path = report / "phases.jsonl"
        completions_path = report / "completions.jsonl"
        report_events_path = report / "events.jsonl"
        job_events_path = store.events_path(job_id)
        distinct_job_events = job_events_path.resolve(strict=False) != report_events_path.resolve(strict=False)

        async def _gen() -> AsyncIterator[bytes]:
            l_off = max(0, log_offset)
            m_off = 0
            p_off = 0
            c_off = 0
            e_off = 0
            je_off = 0
            l_buf = ""
            m_buf = ""
            p_buf = ""
            c_buf = ""
            e_buf = ""
            je_buf = ""
            seen_surgery_trials: set[int] = set()
            last_status: tuple[Any, ...] | None = None

            def _drain_jsonl(buf: str, raw: bytes) -> tuple[str, list[dict[str, Any]]]:
                if not raw:
                    return buf, []
                combined = buf + raw.decode("utf-8", "replace")
                parts = combined.split("\n")
                rest = parts.pop()
                items = []
                for line in parts:
                    if not line.strip():
                        continue
                    with suppress(ValueError):
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            items.append(obj)
                return rest, items

            def _surgery_frames(rows_in: Iterable[dict[str, Any]]) -> list[bytes]:
                frames: list[bytes] = []
                for item in rows_in:
                    parsed = parse_surgery_event(item)
                    if parsed is None:
                        continue
                    trial_num = parsed.get("trial")
                    if isinstance(trial_num, int) and not isinstance(trial_num, bool):
                        if trial_num in seen_surgery_trials:
                            continue
                        seen_surgery_trials.add(trial_num)
                    frames.append(_sse_frame("surgery.trial", parsed))
                return frames

            watched = (
                log_path,
                metrics_path,
                phases_path,
                completions_path,
                report_events_path,
                job_events_path,
            )

            while True:
                if await request.is_disconnected():
                    break
                cur = await asyncio.to_thread(store.get, job_id)
                if cur is None:
                    yield _sse_frame("deleted", {"id": job_id})
                    break
                shown = await asyncio.to_thread(_shown_job, cur)
                sig = (
                    shown["status"],
                    shown["exit_code"],
                    shown["cancelled"],
                    shown.get("stop_requested"),
                    shown.get("cancel_requested"),
                    shown.get("outcome"),
                    shown.get("ended"),
                    json.dumps(shown.get("progress"), sort_keys=True),
                )
                if sig != last_status:
                    last_status = sig
                    yield _sse_frame("status", {"job": shown})

                # Incremental byte-offset reads, O(delta) per tick, off the event loop
                tails = await asyncio.to_thread(
                    lambda offsets=(l_off, m_off, p_off, c_off, e_off, je_off): [
                        (b"", offset)
                        if (idx == 5 and not distinct_job_events)
                        else tail_file(path, offset)
                        for idx, (path, offset) in enumerate(zip(watched, offsets, strict=True))
                    ]
                )
                (
                    (chunk, l_off),
                    (m_chunk, m_off),
                    (p_chunk, p_off),
                    (c_chunk, c_off),
                    (e_chunk, e_off),
                    (je_chunk, je_off),
                ) = tails
                e_buf, e_rows = _drain_jsonl(e_buf, e_chunk)
                for frame in _surgery_frames(e_rows):
                    yield frame

                je_buf, je_rows = _drain_jsonl(je_buf, je_chunk)
                for frame in _surgery_frames(je_rows):
                    yield frame

                if chunk:
                    l_buf += chunk.decode("utf-8", "replace")
                    parts = l_buf.split("\n")
                    l_buf = parts.pop()
                    if parts:
                        cleaned = [line.rstrip("\r").rsplit("\r", 1)[-1] for line in parts]
                        yield _sse_frame("log", {"lines": cleaned, "offset": l_off})
                        stdout_events: list[dict[str, Any]] = []
                        for line in cleaned:
                            stripped = line.strip()
                            if stripped.startswith("{") and stripped.endswith("}"):
                                with suppress(ValueError):
                                    obj = json.loads(stripped)
                                    if isinstance(obj, dict):
                                        stdout_events.append(obj)
                        for frame in _surgery_frames(stdout_events):
                            yield frame

                m_buf, m_rows = _drain_jsonl(m_buf, m_chunk)
                for row in m_rows:
                    yield _sse_frame("metric", {"row": row})

                p_buf, p_rows = _drain_jsonl(p_buf, p_chunk)
                for row in p_rows:
                    yield _sse_frame("phase", {"row": row})

                c_buf, c_rows = _drain_jsonl(c_buf, c_chunk)
                for row in c_rows:
                    yield _sse_frame("completion", {"row": row})

                if shown["status"] == "finished":
                    # Flush any remaining trailing surgery events or log text on completion.
                    for trailing_buf in (e_buf, je_buf):
                        if trailing_buf.strip():
                            with suppress(ValueError):
                                obj = json.loads(trailing_buf)
                                if isinstance(obj, dict):
                                    for frame in _surgery_frames([obj]):
                                        yield frame
                    if l_buf:
                        yield _sse_frame("log", {"lines": [l_buf], "offset": l_off})
                        stripped = l_buf.strip()
                        if stripped.startswith("{") and stripped.endswith("}"):
                            with suppress(ValueError):
                                obj = json.loads(stripped)
                                if isinstance(obj, dict):
                                    for frame in _surgery_frames([obj]):
                                        yield frame
                        l_buf = ""
                    yield _sse_frame("done", {"job": shown})
                    break

                try:
                    await stopping.wait(timeout=0.25)
                except Stopping:
                    break

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ multipart binary uploads
    uploads_root = store.root / ".uploads"

    def _check_uploads_root() -> None:
        if uploads_root.is_symlink():
            raise ActuatorRefusal(
                f"Uploads folder {uploads_root} is a link to {os.readlink(uploads_root)}, not a "
                "folder this server made; remove the link yourself so Actuator can manage uploads."
            )
        if uploads_root.exists() and not uploads_root.is_dir():
            raise ActuatorRefusal(
                f"Uploads path {uploads_root} is not a folder; remove or move it so Actuator can "
                "save uploads."
            )

    @app.post("/v0/uploads", tags=["Uploads"], status_code=201, response_model=None)
    def post_upload(
        file: UploadFile = File(...),
        project: str | None = Form(default=None),
    ):
        _check_uploads_root()
        safe_name = _sanitize_filename(file.filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in UPLOAD_EXTENSIONS:
            raise ActuatorRefusal(
                f"Unsupported file type {suffix or '(none)'!r}; accepted formats are "
                f"{sorted(UPLOAD_EXTENSIONS)}"
            )
        upload_id = str(uuid.uuid4())
        target_dir = uploads_root / upload_id
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ActuatorRefusal(f"Could not create upload folder {target_dir}: {exc}") from None
        dest = target_dir / safe_name
        digest = hashlib.sha256()
        total = 0
        try:
            with open(dest, "wb") as out:
                while True:
                    chunk = file.file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > upload_limit:
                        raise _PayloadTooLarge(
                            f"File exceeds the upload limit of {upload_limit} bytes."
                        )
                    digest.update(chunk)
                    out.write(chunk)
        except BaseException:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        finally:
            file.file.close()

        meta = {
            "id": upload_id,
            "filename": safe_name,
            "path": str(dest.resolve()),
            "size_bytes": total,
            "sha256": digest.hexdigest(),
            "content_type": file.content_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream",
            "kind": _upload_kind(suffix),
            "project": project,
        }
        (target_dir / ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return _finite_response(meta, status_code=201)

    @app.get("/v0/uploads", tags=["Uploads"], response_model=None)
    def get_uploads():
        _check_uploads_root()
        items = []
        if uploads_root.is_dir():
            for meta_path in sorted(uploads_root.glob("*/.meta.json"), reverse=True):
                if meta_path.parent.is_symlink() or meta_path.is_symlink():
                    continue
                with suppress(OSError, ValueError):
                    items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        return _finite_response({"uploads": items})

    @app.delete("/v0/uploads/{upload_id}", tags=["Uploads"], status_code=204, response_class=Response)
    def delete_upload(upload_id: str) -> None:
        _check_uploads_root()
        try:
            if str(uuid.UUID(upload_id)) != upload_id:
                raise _NotFound(f"no upload {upload_id}")
        except ValueError:
            raise _NotFound(f"no upload {upload_id}") from None
        target = uploads_root / upload_id
        if target.is_symlink():
            raise ActuatorRefusal(
                f"Nothing was removed: {target} is a link to {os.readlink(target)}, not a "
                "folder this server made, so delete the link yourself if you no longer need this "
                "upload, and the folder it points to stays as it is."
            )
        if not target.is_dir():
            raise _NotFound(f"no upload {upload_id}")
        shutil.rmtree(target)

    # ------------------------------------------------------------------ models, hub, cache, data
    @app.get("/v0/models", tags=["Models"], response_model=None)
    async def get_models():
        """The model catalog (``actuator/ui/models.json``) with ``device`` (``cuda``, ``mps`` or
        ``cpu``), ``gpu_memory_gib`` and ``default``, ``{"id", "revision", "reason"}``: the listed
        model that trains best here by the memory estimate, among those that can train text
        examples, and why, in plain words; ``id`` ``null`` where none can, and every field
        ``null`` while it is being learned (see the API description's learned facts)."""

        def _read() -> dict[str, Any]:
            from actuator.recipes import hardware

            models_path = Path(str(resources.files("actuator.ui") / "models.json"))
            catalog = json.loads(models_path.read_text(encoding="utf-8"))
            machine = hardware.detect()
            learned = listed.get(_listed_key(machine))
            unknown = {"id": None, "revision": None, "reason": None}
            return {
                **catalog,
                "device": machine.kind,
                "gpu_memory_gib": list(machine.gpu_memory_gib),
                "default": learned["default"] if learned else unknown,
            }

        try:
            return _finite_response(await _run_daemon(_read, stopping=stopping))
        except Stopping:
            return _finite_response(_error("refused", "the server is stopping"), status_code=503)

    @app.get("/v0/local-models", tags=["Models"], response_model=None)
    async def get_local_models():
        detected = await asyncio.to_thread(detect_local_models)
        return _finite_response(detected)

    @app.get("/v0/hub/models", tags=["Hub"], response_model=None)
    async def get_hub_models(search: str = "", filter: str | None = None):  # noqa: A002
        return _finite_response(await asyncio.to_thread(_hub_models, search, filter))

    @app.get("/v0/hub/datasets", tags=["Hub"], response_model=None)
    async def get_hub_datasets(search: str = ""):
        return _finite_response(await asyncio.to_thread(_hub_datasets, search))

    @app.get("/v0/hub/token", tags=["Hub"], response_model=None)
    async def get_hub_token():
        return _finite_response(await asyncio.to_thread(_hub_token))

    def _forget_model_caches() -> None:
        model_meta.forget()
        listed.forget()
        store.events.publish("models.changed", {})

    @app.post("/v0/hub/token", tags=["Hub"], response_model=None)
    async def post_hub_token(request: Request):
        body = await _json_object(request)
        result = await asyncio.to_thread(_hub_login, body.get("token"))
        _forget_model_caches()
        return _finite_response(result)

    @app.delete("/v0/hub/token", tags=["Hub"], status_code=204, response_class=Response)
    async def delete_hub_token() -> None:
        await asyncio.to_thread(_hub_logout)
        _forget_model_caches()

    @app.get("/v0/cache", tags=["Cache"], response_model=None)
    async def get_cache():
        """The downloaded models: ``{"cache", "size_bytes", "models", "disks"}``, each of ``models``
        ``{"id", "path", "size_bytes", "revisions", "downloaded"}``: ``path`` is the model's folder
        in the cache, ``revisions`` its commits, newest first, and ``downloaded`` those whose
        weight files are all there."""
        return _finite_response(await asyncio.to_thread(_cache, store.root))

    @app.post("/v0/cache/delete", tags=["Cache"], response_model=None)
    async def post_cache_delete(request: Request):
        body = await _json_object(request)
        model_id = body.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ActuatorRefusal("give id, the downloaded model to remove (owner/name)")

        def _do_delete() -> dict[str, Any]:
            hub = _hub()
            with store.admission_lock:
                if store.has_active_jobs():
                    raise ActuatorRefusal(
                        "Downloaded models are not removed while a job runs or waits to run."
                    )
                info = _hub_call(hub.scan_cache_dir)
                repos = [r for r in info.repos if r.repo_type == "model" and r.repo_id == model_id]
                if not repos:
                    raise ActuatorRefusal(f"{model_id} is not among the downloaded models.")
                revisions = [rev.commit_hash for repo in repos for rev in repo.revisions]
                chat.unload_locked()
                info.delete_revisions(*revisions).execute()
                return _cache(store.root)

        result = await asyncio.to_thread(_do_delete)
        _forget_model_caches()
        return _finite_response(result)

    @app.post("/v0/data/preview", tags=["Data"], response_model=None)
    async def post_data_preview(request: Request):
        """The first rows of ``source`` (a file on this computer, a shipped example
        ``example:<name>`` as ``actuator train --data`` takes it, or a Hub dataset id) or of
        ``source_text`` (the rows themselves, named by ``source_name``), with the columns found and
        how each would be used."""
        body = await _json_object(request)
        return _finite_response(await asyncio.to_thread(_data_preview, body))

    # ------------------------------------------------------------------ chat & compare chat
    def _resolve_chat_artifact(artifact: str | None, job_id: str | None) -> str:
        """The model to chat with: ``artifact``, else the one job ``job_id`` kept (its record,
        read from disk: called off the event loop)."""
        if artifact:
            return artifact
        if job_id:
            return str(store.run_model(job_id)[0])
        raise ActuatorRefusal("give artifact (model directory) or job_id to chat with")

    def _chat_target(artifact: str | None, job_id: str | None) -> str:
        chat.refuse_without_engine()
        return _resolve_chat_artifact(artifact, job_id)

    @app.get("/v0/chat", tags=["Chat"], response_model=None)
    async def get_chat_info(artifact: str | None = None, job_id: str | None = None):
        """What chat knows of a model before loading it: ``{"artifact", "is_adapter", "base_model",
        "images", "thinking": {"offered", "trained"}, "steering", "reversible_surgery", "warm",
        "context_length"}``. ``images`` is true only where the model takes pictures (a saved
        processor); ``steering`` holds ``{"artifact", "preset", "default_strength", "layers",
        "model"}`` when chatting with a steering artifact (else ``null``); ``reversible_surgery``
        is true when chatting with a reversible surgery adapter; ``context_length`` is the context
        the model declares (``max_position_embeddings``), ``null`` where it declares none or it
        cannot be read. Refused with code ``engine_missing`` when the training engine is not
        installed, and ``no_model`` when the job has no model or is unfinished."""
        resolved = await asyncio.to_thread(_chat_target, artifact, job_id)
        info = await asyncio.to_thread(inspect_chat_artifact, resolved)
        info["warm"] = chat.warm_artifact == info["artifact"]
        info["context_length"] = await asyncio.to_thread(context_length, info["artifact"])
        return _finite_response(info)

    @app.post("/v0/chat/unload", tags=["Chat"], response_model=None)
    async def post_chat_unload():
        unloaded = await asyncio.to_thread(chat.unload)
        return _finite_response({"unloaded": unloaded})

    def _parse_chat_body(body: dict[str, Any]) -> dict[str, Any]:
        """A chat request's fields, its model found (:func:`_resolve_chat_artifact`: called off
        the event loop)."""
        artifact = _resolve_chat_artifact(body.get("artifact"), body.get("job_id"))
        messages = body.get("messages")
        if not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        for flag_key in ("compare", "thinking"):
            if body.get(flag_key) not in (None, True, False):
                raise ActuatorRefusal(f"{flag_key} is true or false, not {body[flag_key]!r}")
        steering = validate_chat_steering(body.get("steering"), allowed_root=store.root)
        return {
            "artifact": artifact,
            "messages": messages,
            "compare": bool(body.get("compare")),
            "only": body.get("only"),
            "original_messages": body.get("original_messages"),
            "compare_model": body.get("compare_model"),
            "temperature": body.get("temperature"),
            "max_tokens": body.get("max_tokens"),
            "thinking": None if body.get("thinking") is None else bool(body["thinking"]),
            "steering": steering,
        }

    def _iter_to_sse(
        iterator: Iterable[dict[str, Any]],
        *,
        cancel_event: threading.Event,
        request: Request | None = None,
    ) -> AsyncIterator[bytes]:
        async def _async_gen() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            max_buffered = 256
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=max_buffered)
            cond = threading.Condition()
            in_flight = 0
            # Reserve 2 slots for a possible terminal error + end sentinel.
            item_capacity = max_buffered - 2

            def _safe_enqueue(entry: tuple[str, Any]) -> bool:
                if loop.is_closed():
                    return False

                def _put() -> None:
                    if queue.full():
                        with suppress(asyncio.QueueEmpty):
                            queue.get_nowait()
                    with suppress(asyncio.QueueFull):
                        queue.put_nowait(entry)

                try:
                    loop.call_soon_threadsafe(_put)
                    return True
                except RuntimeError:
                    return False

            def _produce() -> None:
                nonlocal in_flight
                try:
                    for item in iterator:
                        with cond:
                            while (
                                in_flight >= item_capacity
                                and not cancel_event.is_set()
                                and not loop.is_closed()
                            ):
                                cond.wait(timeout=0.1)
                            if cancel_event.is_set() or loop.is_closed():
                                break
                            in_flight += 1
                        if not _safe_enqueue(("item", item)):
                            break
                except Exception as exc:  # noqa: BLE001
                    if not cancel_event.is_set():
                        _safe_enqueue(("error", {"event": "error", "data": coded(exc)}))
                finally:
                    close_fn = getattr(iterator, "close", None)
                    if callable(close_fn):
                        with suppress(Exception):
                            close_fn()
                    _safe_enqueue(("end", None))

            threading.Thread(target=_produce, daemon=True).start()
            try:
                while True:
                    if request is not None and await request.is_disconnected():
                        break
                    try:
                        kind, payload = await stopping.wait(queue.get(), timeout=0.1)
                    except Stopping:
                        break
                    except TimeoutError:
                        continue
                    if kind == "item":
                        with cond:
                            in_flight = max(0, in_flight - 1)
                            cond.notify()
                    if kind == "end":
                        break
                    yield _sse_frame(payload["event"], payload["data"])
            finally:
                cancel_event.set()
                with cond:
                    cond.notify_all()

        return _async_gen()

    @app.post("/v0/chat/stream", tags=["Chat"], response_model=None)
    async def post_chat_stream(request: Request):
        """One chat turn as server-sent events: ``meta``, ``delta`` (``{"side": "trained", "delta"}``),
        then ``done`` with ``{"message", "usage"}``, or ``error`` with ``{"code", "reason", "plain"}``
        (``plain``, where the code has one, the refusal record's sentence for a person using the
        app, true of a chat). The body:
        ``artifact`` or ``job_id``, ``messages`` (instructions are a leading ``system`` message; a
        picture is an ``{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`` part
        beside a ``text`` part, answered by the model's image-text chat as ``actuator chat --image``
        answers it), ``temperature``, ``max_tokens`` (unset: the model's own longest answer, at least
        1024, cut to what the context leaves), ``thinking`` (unset: the run's own setting, where the
        template has the switch), and optional ``steering`` (``{"artifact", "strength"}`` with
        ``strength`` finite in ``[-3.0, 3.0]`` and ``artifact`` confined inside the server's runs
        directory, applied via a forward hook with zero model reload). ``usage`` is ``{"prompt_tokens", "completion_tokens",
        "tokens_per_second", "first_token_seconds"}``: the conversation's tokens as sent to the model
        this turn, the answer's, its speed after the first token, and the wait for the first; each
        ``null`` where not measured. Codes (also a refusal's ``error.code``): ``engine_missing``,
        ``chat_busy``, ``no_model``, ``images_unsupported``, ``images_in_compare``,
        ``image_unreadable``, ``no_original_model``, ``thinking_unsupported``, ``conversation_full``,
        ``steering_invalid``, ``out_of_memory`` and the other codes of the API description, ``refused`` for any other refusal,
        ``defect`` for a failure with no plain sentence."""
        body = await asyncio.to_thread(_parse_chat_body, await _json_object(request))
        # Validate upfront so bad artifacts/settings return HTTP 400 immediately.
        await asyncio.to_thread(
            chat._validate_request,
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
        )
        cancel_event = threading.Event()
        stream = chat.stream_reply(
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
            cancel_event=cancel_event,
        )
        return StreamingResponse(
            _iter_to_sse(stream, cancel_event=cancel_event, request=request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v0/chat/compare/stream", tags=["Chat"], response_model=None)
    async def post_chat_compare_stream(request: Request):
        """The trained model and its original side by side, as server-sent events: ``meta``,
        ``delta`` events with ``side`` ``base`` and ``trained``, ``side_done`` with ``{"side",
        "content", "usage"}`` as each side finishes, then ``done`` with ``{"message",
        "original_reply", "instant_toggle", "usage": {"trained", "base"}}`` (each ``usage`` as
        ``/v0/chat/stream``'s), or ``error`` with ``{"code", "reason", "plain", "side"}`` (as
        ``/v0/chat/stream``'s, naming the side that failed so an already-finished side stays intact).
        ``original_messages`` is the original's own conversation (default: ``messages``);
        ``compare_model`` names another original; optional ``steering`` (``{"artifact", "strength"}``
        with ``strength`` in ``[-3.0, 3.0]``, confined inside the server's runs directory) applies
        live steering to the trained/steered column while the original column runs unsteered (zero
        model reload). With ``"only": "base"`` only the original is
        asked: ``base`` deltas, then ``done`` with ``{"original_reply", "instant_toggle",
        "usage": {"base"}}`` and no ``message``. Pictures are refused here (code
        ``images_in_compare``)."""
        body = await asyncio.to_thread(_parse_chat_body, await _json_object(request))
        await asyncio.to_thread(
            chat._validate_request,
            body["artifact"],
            body["messages"],
            compare=True,
            original_messages=body["original_messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
        )
        cancel_event = threading.Event()
        if body["only"] not in (None, "base"):
            raise ActuatorRefusal(f'only is "base" (ask the original alone), not {body["only"]!r}')
        stream = chat.stream_compare(
            body["artifact"],
            body["messages"],
            original_messages=body["original_messages"],
            compare_model=body["compare_model"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            only=body["only"],
            steering=body["steering"],
            cancel_event=cancel_event,
        )
        return StreamingResponse(
            _iter_to_sse(stream, cancel_event=cancel_event, request=request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ 1-click add-on installer
    @app.get("/v0/addons", tags=["Add-ons"], response_model=None)
    async def get_addons():
        """Every add-on: ``{"addons": [{"name", "title", "description", "category", "installed",
        "version", "status", "available", "unavailable_reason", "locked", "locked_reason",
        "packages", "install_id", "error"}]}``, the training
        engine first (``name`` ``engine``), whose entry adds ``for`` (the machine it is chosen for, in
        plain words) and ``download_bytes`` (what installing it downloads now: the packages not
        installed, at the wheel this Python takes, resolved by uv against the package index, plus
        llama.cpp's tools, a file the index lists without its size sized as its server answers for
        it; ``0`` when installed; ``null`` where it cannot be worked out, while it is being learned,
        and with Offline on: see the API description's learned facts) and
        ``ready`` (this computer trains now, as a plan's ``engine_installed`` says, even where a part
        of the engine that training does not use, such as llama.cpp's tools, is not installed). Its
        ``packages`` are this machine's requirements, platform markers kept. ``heretic``,
        ``vllm-export``, and ``speculative`` each install in an environment of their own beside this
        one (heretic's Optuna below 5 cannot share the engine's search; llm-compressor's pins cannot
        share Actuator's; SpecForge installs in its own Linux CUDA environment without pinning host
        torch)."""
        return _finite_response({"addons": await asyncio.to_thread(addons.list_addons)})

    @app.post("/v0/addons/{name}/install", tags=["Add-ons"], response_model=None)
    async def post_addon_install(name: str):
        """Install an add-on in the background: ``{"addon", "status", "already_installed",
        "install_id"}``. ``engine`` installs this machine's engine (with uv where it is found, else pip)
        and llama.cpp's GGUF converter and ``llama-quantize`` at the pinned release, checksums checked.
        ``heretic`` is refused (code ``addon_locked``) while ``allow_abliteration`` is disabled."""
        return _finite_response(await asyncio.to_thread(addons.start_install, name))

    @app.get("/v0/addons/{name}/stream", tags=["Add-ons"], response_model=None)
    async def stream_addon_install(name: str):
        """An add-on install's progress as server-sent events (its output lines, then how it
        ended)."""
        if name not in ADDONS_BY_NAME:
            raise ActuatorRefusal(
                f"Unknown add-on {name!r}; available add-ons are {sorted(ADDONS_BY_NAME)}"
            )

        async def _gen() -> AsyncIterator[bytes]:
            async for item in addons.stream_install(name, stopping=stopping):
                yield _sse_frame(item["event"], item["data"])

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ static UI bundle
    @app.get("/", include_in_schema=False, response_model=None)
    def serve_index():
        data, mime = _static_file("index.html")
        return Response(content=data, media_type=mime, headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{path:path}", include_in_schema=False, response_model=None)
    def serve_assets(path: str):
        data, mime = _static_file(f"assets/{path}")
        return Response(
            content=data,
            media_type=mime,
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    return app


class JobAPIServer:
    """Uvicorn-backed HTTP server wrapping :func:`create_app` with pre-bound socket support.

    Preserves clean synchronous lifecycle controls (``server_address``, ``token``,
    ``serve_forever()``, ``shutdown()``, ``server_close()``) for both ``actuator serve``
    and tests binding port 0.
    """

    def __init__(
        self,
        address: tuple[str, int],
        store: JobStore,
        *,
        token: str | None = None,
        allow_remote: bool = False,
        chat_manager: ChatSessionManager | None = None,
        addon_manager: AddonManager | None = None,
    ) -> None:
        _, uvicorn = _require_server_deps()
        host, port = address
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            sock.listen(128)
        except OSError:
            sock.close()
            raise

        self._socket = sock
        self.server_address = sock.getsockname()[:2]
        self.token = token or secrets.token_urlsafe(32)
        self.cookie_name = f"actuator-token-{self.server_address[1]}"
        self.store = store
        self.allow_remote = allow_remote
        self.daemon_threads = True

        self.app = create_app(
            store,
            token=self.token,
            port=self.server_address[1],
            allow_remote=allow_remote,
            chat_manager=chat_manager,
            addon_manager=addon_manager,
        )
        config = uvicorn.Config(
            self.app,
            host=host,
            port=self.server_address[1],
            log_level="warning",
            access_log=False,
            # Keep request.client as the real TCP peer address so _request_hosts only trusts
            # X-Forwarded-Host from an actual loopback reverse proxy even when X-Forwarded-For is set.
            proxy_headers=False,
        )

        class _Server(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self) -> Iterator[None]:
                # actuator.server.cli owns SIGINT, SIGTERM and SIGHUP: its handler calls
                # shutdown(), which ends every live stream at once. Uvicorn's own handler would
                # only set should_exit, and wait on open streams for ever.
                yield

        self._uvicorn = _Server(config)
        self._started = threading.Event()
        self._done = threading.Event()

    @property
    def open_file(self) -> Path | None:
        return self.app.state.open_file

    @open_file.setter
    def open_file(self, value: Path | None) -> None:
        self.app.state.open_file = value

    @property
    def info_file(self) -> Path | None:
        return self.app.state.info_file

    @info_file.setter
    def info_file(self, value: Path | None) -> None:
        self.app.state.info_file = value

    def serve_forever(self) -> None:
        self._started.set()
        try:
            asyncio.run(self._uvicorn.serve(sockets=[self._socket]))
        finally:
            self.app.state.stopping.trigger()
            self._done.set()

    def shutdown(self) -> None:
        # Live streams end at once; any other request (an upload, a deletion) is let finish.
        self.app.state.stopping.trigger()
        self._uvicorn.should_exit = True
        if self._started.is_set():  # a server that never served has nothing to wait for
            self._done.wait(timeout=5.0)

    def server_close(self) -> None:
        self.app.state.stopping.trigger()
        self._uvicorn.should_exit = True
        if self._started.is_set():
            self._done.wait(timeout=2.0)
        with suppress(OSError):
            self._socket.close()
        self.app.state.chat.close()
