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
import heapq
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
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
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
    ChatThreadStore,
    coded,
    context_length,
    detect_local_models,
    inspect_chat_artifact,
    inspect_external_backend,
    is_external_chat_backend,
    validate_chat_steering,
    validate_thread_id,
)
from actuator.server.corpus import (
    collect_secret_values,
    draft_vibe_corpus,
    normalize_corpus_pull_request,
    preview_vibe_corpus,
    sanitize_secret_text,
    validate_concept_spec_yaml,
)
from actuator.server.describe import draft_vibe_recipe, save_template_yaml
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
    is_frozen_harness_opt,
    job_request,
    options,
    parse_argv,
    parse_surgery_event,
    tail_file,
    train_suffix,
)
from actuator.server.learned import WAIT as LEARN_WAIT
from actuator.server.learned import Learned
from actuator.server.summary import gate_words, summarize, verified, verify_harness_patch_dir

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
- `has_diff`: `true` when this job's report directory holds a computed model-diff report \
(`diff.json`); `false` otherwise.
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
- Optional audit and training summaries (`safety_audit`, `behavioral_audit`, `rl_integrity`, \
`epistemic`, `redteam`, `surgery`, `training_summary`): concise aggregate summaries attached from \
a verified `receipt.json` only when present (never raw red-team transcripts).
- `pipeline_steps`: ordered list of step outcomes (`step_id`, `kind`, `status`, `artifact_kind`, \
`artifact_path`, `receipt_path`, `metrics`, `elapsed_s`) for multi-step pipeline runs; `null` \
otherwise.
- `harness_verdict`: verified paired agent-harness evaluation report (`primary_metric`, \
`k_attempts`, `n_test`, `base_avg_at_k`, `candidate_avg_at_k`, `delta_avg_at_k`, `ci_95_low`, \
`ci_95_high`, `p_value`, `verdict`, `efficiency`, `sanity`, optional `attribution`, and, where \
the run recorded them, `trained_reasoning` (`{"effort", "thinking"}`, plus `mixed` for a \
combined adapter: the reasoning setting the adapter was trained with), `evaluated_reasoning` (the \
setting the verdict was judged at) and `reasoning_warning` (a plain warning when the two differ, \
or `null`)); `null` otherwise.
- `split_digests`: SHA-256 digests of the `train`, `dev`, and untouched `test` task splits when \
recorded by a verified receipt; `null` otherwise.
- `test_reads`: count of times the untouched `test` split was read (`1` for a valid one-shot \
final verdict); `null` otherwise.
- `artifact_kind`: delivery artifact kind for a completed or stopped job: `model`, \
`harness_patch` (frozen-weight harness optimization), or `bundle` (coupled adapter and harness \
patch); `null` otherwise.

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
it), `agent_tasks_need_linux` (agent-task containers run only on Linux with Docker in this \
release), `docker_unavailable` (Linux host missing a reachable Docker Engine 28 or newer), \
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
its own isolated Linux CUDA environment), `unsloth` (the Unsloth engine), `harbor` (Harbor agent \
task containers and OpenEnv), `safeagents` (local tool-call safety guard proxy), `optimize` \
(GEPA and SkillOpt harness optimizers), `harness` (all-in-one bundle installing `harbor`, \
`safeagents`, and `optimize`), and `engine` for the \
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
`abliterate`, `convert`, `steer`, `diff`, `data-filter`, every `export` but the adapter's and direct GGUF LoRA's, \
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
    return f"event: {event}\ndata: {encoded}\n\n".encode()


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
    if not written.is_file() and job.get("kind") in ("recipe", "pipeline"):
        job_dir = refusal_file.parent
        pasted = job_dir / "source.yaml"
        if (
            not pasted.is_symlink()
            and pasted.is_file()
            and pasted.resolve().parent == job_dir.resolve()
            and pasted.stat().st_size <= _MAX_VALIDATE_SOURCE_YAML_BYTES
        ):
            written = pasted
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
        except Exception as exc:  # noqa: BLE001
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
    except Exception as exc:  # noqa: BLE001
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
    """Return ``(available, hardware_note)`` for one catalog recipe YAML on this computer.

    Supports both single-stage ``ApplianceRecipe`` documents and multi-step ``PipelineRecipe``
    documents (``steps:``), running :func:`actuator.recipes.compat.check_compatibility` against
    detected local hardware so CUDA-only harness and co-optimization recipes are marked
    unavailable on macOS/CPU while frozen-weight harness recipes remain available.
    """
    if not yaml_path:
        return True, None
    import yaml

    from actuator.recipes import compat, hardware, sequence
    from actuator.recipes.hardware import recipe_hardware_requirement
    from actuator.recipes.stages import (
        is_pipeline_document as is_steps_pipeline_document,
    )
    from actuator.recipes.stages import parse_pipeline_recipe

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
    if is_steps_pipeline_document(raw):
        from actuator.recipes.stages import agent_tasks_refusal

        if agent_tasks_refusal(raw) is not None:
            return False, "Needs a Linux computer with Docker"
        machine = hardware.detect()
        target: Any = raw
        with suppress(Exception):
            target = parse_pipeline_recipe(raw, source=yaml_path)
        report = compat.check_compatibility(target, hardware=machine)
        if not report.ok:
            cuda_codes = frozenset(
                {
                    "cuda_harness_grpo_requires_cuda",
                    "hardware_kernel_unsupported",
                    "multi_gpu_distill_requires_two_gpus",
                }
            )
            if machine.kind != "cuda" and any(f.code in cuda_codes for f in report.incompatible):
                return False, "Needs an NVIDIA graphics card"
            first = report.incompatible[0].message.rstrip(".")
            return False, first or "Not compatible with this computer's hardware"
        for step in raw.get("steps") or ():
            if not isinstance(step, dict) or step.get("enabled") is False:
                continue
            body = step.get("recipe")
            if isinstance(body, dict):
                note = recipe_hardware_requirement(body)
                if note is not None:
                    return False, note
        return True, None
    note = recipe_hardware_requirement(raw)
    return (note is None), note


def _extract_pipeline_doc(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the structured ``steps:`` pipeline payload returned by ``GET /v0/recipes`` and
    ``POST /v0/validate`` (preserving ``step.recipe`` and ``step.inputs`` cleanly)."""
    raw_steps = raw.get("steps")
    steps_out: list[dict[str, Any]] = []
    if isinstance(raw_steps, list):
        for item in raw_steps:
            if not isinstance(item, Mapping):
                continue
            step_dict: dict[str, Any] = {
                "id": str(item.get("id") or ""),
                "kind": str(item.get("kind") or ""),
                "enabled": item.get("enabled") is not False,
                "inputs": dict(item["inputs"]) if isinstance(item.get("inputs"), Mapping) else {},
                "config": dict(item["config"]) if isinstance(item.get("config"), Mapping) else {},
            }
            if isinstance(item.get("recipe"), Mapping):
                step_dict["recipe"] = dict(item["recipe"])
            if item.get("allow_degraded") is True:
                step_dict["allow_degraded"] = True
            if isinstance(item.get("acl_scope"), str) and item["acl_scope"].strip():
                step_dict["acl_scope"] = item["acl_scope"].strip()
            steps_out.append(step_dict)
    raw_hv = raw.get("harness_versions")
    harness_versions = (
        {str(k): str(v) for k, v in raw_hv.items()}
        if isinstance(raw_hv, Mapping) and raw_hv
        else {}
    )
    out: dict[str, Any] = {
        "model": raw.get("model") if isinstance(raw.get("model"), str) else None,
        "harness": raw.get("harness") if isinstance(raw.get("harness"), str) else None,
        "harness_versions": harness_versions,
        "acl_scope": str(raw.get("acl_scope") or "org"),
        "deliver": raw.get("deliver") if isinstance(raw.get("deliver"), str) else None,
        "steps": steps_out,
    }
    raw_run = raw.get("run")
    if isinstance(raw_run, Mapping) and raw_run:
        out["run"] = dict(raw_run)
    raw_report = raw.get("report")
    if isinstance(raw_report, str) and raw_report.strip():
        out["report"] = raw_report.strip()
    return out


def _catalog_steps(yaml_path: str | None) -> dict[str, Any] | None:
    """Hydrated modular ``steps:`` pipeline payload for a catalog recipe YAML, or ``None`` for
    single-stage training recipes and linear ``stages:`` recipes."""
    if not yaml_path:
        return None
    import yaml

    from actuator.recipes import sequence

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if (
        not isinstance(raw, Mapping)
        or sequence.is_pipeline_document(raw)
        or not isinstance(raw.get("steps"), list)
    ):
        return None
    return _extract_pipeline_doc(raw)


_STANDALONE_ONLY_PIPELINE_KINDS: frozenset[str] = frozenset(
    {"eval_heldout", "merge_base", "mergekit"}
)

_PIPELINE_STAGE_META: dict[int, tuple[str, str]] = {
    0: (
        "Prep & Data",
        "Task synthesis, verifier hygiene, ACL filtering, company knowledge, and split qualification.",
    ),
    1: (
        "Train & Refine",
        "Model training, self-distillation, trace repair, and harness optimization.",
    ),
    2: (
        "Behavioral Surgery",
        "Directional refusal or topic surgery (locked behind Settings -> For Experts).",
    ),
    3: (
        "Compose",
        "Combine multiple trained LoRA adapters into one adapter.",
    ),
    7: (
        "Verify & Deliver",
        "Paired held-back evaluation, artifact export, and coupled delivery bundling.",
    ),
}

_PIPELINE_BLOCK_ORDER: dict[str, int] = {
    "task_synth": 0,
    "verifier_hygiene": 1,
    "qualify": 2,
    "acl_filter": 3,
    "company_brain": 4,
    "swarm_rollout": 5,
    "swarm_filter": 6,
    "sft": 10,
    "dpo": 11,
    "kto": 12,
    "orpo": 13,
    "grpo": 14,
    "reward": 15,
    "distill": 16,
    "sdft": 17,
    "sdpo": 18,
    "mopd": 19,
    "harness_adapter": 20,
    "harness_refine": 21,
    "coopt": 22,
    "trace_repair": 23,
    "trace_sft": 24,
    "skillopt_sleep": 25,
    "cartridge": 26,
    "reward_head": 27,
    "forge": 28,
    "kernel_opt": 29,
    "abliterate": 30,
    "lora_soup": 40,
    "super_adapter": 41,
    "eval_harness": 70,
    "eval_swarm": 71,
    "export": 72,
    "bundle": 73,
}

_PIPELINE_BLOCK_META: dict[str, dict[str, Any]] = {
    "task_synth": {
        "label": "Task Synthesis",
        "description": "Turn operational agent traces into self-contained Harbor tasks with anti-cheat verification.",
        "default_config": {
            "verify_mode": "static",
            "families": ["repair", "build", "extend"],
            "max_mutants": 12,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["traces"],
        "outputs_hint": ["synthesized_tasks ($task_synth)"],
    },
    "verifier_hygiene": {
        "label": "Verifier Hygiene",
        "description": "Screen task verifiers with reference and negative controls, quarantining broken checks.",
        "default_config": {"sandbox": "docker", "timeout_sec": 120},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["harbor dataset or $task_synth"],
        "outputs_hint": ["quarantine_report"],
    },
    "qualify": {
        "label": "Qualify Split",
        "description": "Probe the starting model and build family-stratified train, tuning, and untouched test splits.",
        "default_config": {
            "k_attempts": 3,
            "train_fraction": 0.6,
            "dev_fraction": 0.2,
            "test_fraction": 0.2,
            "sandbox": "docker",
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["quarantine_report"],
        "outputs_hint": ["qualified_split"],
    },
    "acl_filter": {
        "label": "ACL Filter",
        "description": "Enforce access-control scopes and weight-eligibility rules before training data enters weights.",
        "default_config": {"target_acl_scope": "org", "mode": "brightendata"},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["acl_filtered_dataset ($acl_filter)"],
    },
    "company_brain": {
        "label": "Company Brain",
        "description": "Keep volatile or restricted facts in retrieval while exporting cleared workflows and skill cards.",
        "default_config": {
            "mode": "brightendata",
            "target_acl_scope": "org:public",
            "scrub_secrets": True,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["source"],
        "outputs_hint": ["company_brain_dataset ($company_brain)", "skill_cards ($company_brain_skills)"],
    },
    "swarm_rollout": {
        "label": "Swarm Rollout",
        "description": "Run leaderless peer instances on a shared message board over verifiable tasks.",
        "default_config": {
            "tasks": "env:math-verify",
            "k_agents": 4,
            "max_rounds": 3,
            "split": "train",
            "eval_fraction": 0.3,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["tasks (env:* or .jsonl)"],
        "outputs_hint": ["swarm_rollouts ($swarm_rollout)"],
    },
    "swarm_filter": {
        "label": "Swarm Trace Filter",
        "description": "Filter passing collaborative swarm transcripts into own-turn masked per-agent training rows.",
        "default_config": {
            "min_reward": 1.0,
            "min_active_agents": 2,
            "min_board_messages": 2,
            "redact_secrets": True,
            "strip_reasoning_blobs": True,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["swarm_rollouts ($swarm_rollout)"],
        "outputs_hint": ["swarm_dataset ($swarm_filter)"],
    },
    "sft": {
        "label": "Supervised Fine-Tuning (SFT)",
        "description": "Train a LoRA or full model on prompt-response examples.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset ($company_brain or $acl_filter)"],
        "outputs_hint": ["adapter"],
    },
    "dpo": {
        "label": "Preference Tuning (DPO)",
        "description": "Optimize model preferences from chosen and rejected answer pairs.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["adapter"],
    },
    "kto": {
        "label": "Binary Preference (KTO)",
        "description": "Train from thumbs-up and thumbs-down binary feedback examples.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["adapter"],
    },
    "orpo": {
        "label": "Odds-Ratio Tuning (ORPO)",
        "description": "Single-pass preference alignment without a separate reference model.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["adapter"],
    },
    "grpo": {
        "label": "Reinforcement Learning (GRPO)",
        "description": "Train with group-relative rewards against verifiable environments or rubrics.",
        "default_config": {},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["dataset or qualified_split"],
        "outputs_hint": ["adapter"],
    },
    "reward": {
        "label": "Reward Model",
        "description": "Train a scalar reward model from preference pairs.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["adapter"],
    },
    "distill": {
        "label": "Teacher Distillation",
        "description": "Transfer knowledge from a larger teacher model into a smaller student.",
        "default_config": {"temperature": 1.0},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["adapter"],
    },
    "sdft": {
        "label": "Self-Distillation (SDFT)",
        "description": "On-policy self-distillation using the frozen base model and optional SKALD skill cards.",
        "default_config": {"teacher_model_kind": "base", "skald_enabled": False},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["dataset ($company_brain)", "skill_cards ($company_brain_skills)"],
        "outputs_hint": ["adapter"],
    },
    "sdpo": {
        "label": "Self-Distilled RL (SDPO)",
        "description": "Combine verified rollouts with on-policy self-distillation from environment feedback.",
        "default_config": {"teacher_model_kind": "base", "include_environment_feedback": True},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["qualified_split or dataset"],
        "outputs_hint": ["adapter"],
    },
    "mopd": {
        "label": "Multi-Teacher Distillation (MOPD)",
        "description": "On-policy distillation across multiple specialist teacher models.",
        "default_config": {"teacher_temperature": 1.0, "async_distill": True},
        "requires_cuda_gpus": 2,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["adapter"],
    },
    "decision": {
        "label": "Decision Classifier",
        "description": "Train a calibrated binary or multi-class decision head over a frozen model.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["decision_model"],
    },
    "router": {
        "label": "Model Router",
        "description": "Train a cost-quality router head that picks the best candidate model per prompt.",
        "default_config": {},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["router_model"],
    },
    "cartridge": {
        "label": "Context Cartridge",
        "description": "Distill a long reusable context document into trainable soft-prompt prefix embeddings.",
        "default_config": {"num_prefix_tokens": 64, "top_k": 20},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset", "context_file"],
        "outputs_hint": ["cartridge_bundle"],
    },
    "reward_head": {
        "label": "Reward Head Specialist",
        "description": "Train a calibrated frozen-backbone scalar reward head from pairwise and rubric rows.",
        "default_config": {"epochs": 60},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["dataset"],
        "outputs_hint": ["reward_head_bundle"],
    },
    "forge": {
        "label": "Generational RSI Forge",
        "description": "Run gated multi-generation recursive self-improvement with disjoint confirmation slices and rollback.",
        "default_config": {"max_generations": 3, "training_mode": "sft_then_dpo", "strict_gate": True},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["qualified_split or traces"],
        "outputs_hint": ["adapter"],
    },
    "kernel_opt": {
        "label": "GPU Kernel Optimization",
        "description": "Profile hotspots, verify custom Triton/CUDA kernels with 5-stage anti-cheat checks, and synthesize serving-kits.",
        "default_config": {"isolation": "auto"},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["model", "candidate (optional)"],
        "outputs_hint": ["serving_kit"],
    },
    "harness_adapter": {
        "label": "Harness Adapter RL",
        "description": "Train a LoRA adapter inside a pinned agent harness (or locally on Apple Silicon MLX).",
        "default_config": {"harness": "pi", "sandbox": "docker", "token_weight_mode": "uniform"},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["qualified_split", "harness_patch (optional)"],
        "outputs_hint": ["adapter"],
    },
    "harness_refine": {
        "label": "Harness Refinement",
        "description": "Improve agent prompts, skills, and tool rules with GEPA or SkillOpt while weights stay frozen.",
        "default_config": {
            "engine": "gepa",
            "harness": "pi",
            "weights_frozen": True,
            "rollout_budget": 280,
            "k_dev_attempts": 2,
            "baseline_noise_repeats": 2,
            "max_dev_tasks": 20,
            "max_wall_seconds": 3600,
            "sandbox": "docker",
            "semantic_floor": True,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["qualified_split"],
        "outputs_hint": ["harness_patch"],
    },
    "coopt": {
        "label": "Alternating Co-Optimization",
        "description": "Alternate between training model weights and improving the agent harness with matched-budget attribution.",
        "default_config": {
            "schedule": "alternating",
            "harness_engine": "gepa",
            "harness": "pi",
            "cycles": 2,
            "harness_rollout_budget_per_cycle": 280,
            "k_dev_attempts": 2,
            "baseline_noise_repeats": 2,
            "max_dev_tasks": 20,
            "max_wall_seconds": 3600,
            "sandbox": "docker",
            "run_matched_budget_arm": True,
            "semantic_floor": True,
        },
        "requires_cuda_gpus": 1,
        "inputs_hint": ["qualified_split"],
        "outputs_hint": ["adapter", "harness_patch"],
    },
    "trace_repair": {
        "label": "Trace Repair",
        "description": "Rewrite failed operational agent traces into clean, weight-eligible training trajectories.",
        "default_config": {
            "trace_format": "auto",
            "verification_mode": "unverified_offline",
            "require_weight_eligible": True,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["traces"],
        "outputs_hint": ["traces"],
    },
    "trace_sft": {
        "label": "Trace SFT",
        "description": "Fine-tune a LoRA adapter directly on cleaned operational or repaired agent traces.",
        "default_config": {"require_weight_eligible": True},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["traces"],
        "outputs_hint": ["adapter"],
    },
    "skillopt_sleep": {
        "label": "Offline SkillOpt-Sleep",
        "description": "Cluster offline agent failure traces into bounded reusable markdown skills without Docker.",
        "default_config": {
            "trace_format": "auto",
            "proposal_only": True,
            "semantic_floor": True,
            "editable_paths": ["skills"],
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["traces", "qualified_split (optional)"],
        "outputs_hint": ["harness_patch"],
    },
    "abliterate": {
        "label": "Refusal / Topic Surgery",
        "description": "Apply directional refusal or topic surgery to model weights (requires Settings -> For Experts unlock).",
        "default_config": {},
        "requires_cuda_gpus": 1,
        "inputs_hint": ["model or adapter"],
        "outputs_hint": ["merged"],
    },
    "lora_soup": {
        "label": "LoRA Soup",
        "description": "Combine multiple compatible LoRA adapters via exact concatenation (cat) or SVD projection (svd).",
        "default_config": {"method": "cat"},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["adapter_a", "adapter_b"],
        "outputs_hint": ["adapter"],
    },
    "super_adapter": {
        "label": "Super-Adapter",
        "description": "Compose per-harness LoRA adapters into one shared multi-harness adapter.",
        "default_config": {"method": "cat", "tune_weights_on_dev": False},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["adapter_a", "adapter_b", "qualified_split (optional)"],
        "outputs_hint": ["adapter"],
    },
    "eval_harness": {
        "label": "Paired Harness Evaluation",
        "description": "Score the base and candidate model/harness side by side on untouched held-back tasks.",
        "default_config": {"k_attempts": 3, "sandbox": "docker", "effort_frontier": "off"},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["qualified_split", "adapter (optional)", "harness_patch (optional)"],
        "outputs_hint": ["verdict"],
    },
    "eval_swarm": {
        "label": "Paired Swarm Evaluation",
        "description": "Measure paired Team@k vs. token-matched Solo accuracy, silent-agent rate, and anchoring on held-out tasks.",
        "default_config": {
            "tasks": "env:math-verify",
            "k_agents": 4,
            "max_rounds": 3,
            "split": "eval",
            "eval_fraction": 0.3,
            "include_solo": True,
        },
        "requires_cuda_gpus": 0,
        "inputs_hint": ["adapter (optional)", "model (optional)"],
        "outputs_hint": ["verdict"],
    },
    "export": {
        "label": "Export Artifact",
        "description": "Package the trained adapter or merged model for local runtimes or sharing.",
        "default_config": {"format": "adapter"},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["adapter"],
        "outputs_hint": ["adapter", "merged"],
    },
    "bundle": {
        "label": "Delivery Bundle",
        "description": "Seal the adapter, harness changes, verifier manifest, verdict, and receipt with SHA-256 digests.",
        "default_config": {"format": "bundle", "include_verifiers_manifest": True},
        "requires_cuda_gpus": 0,
        "inputs_hint": ["adapter (optional)", "harness_patch (optional)", "verdict (optional)"],
        "outputs_hint": ["bundle"],
    },
}


def _pipeline_blocks_payload() -> dict[str, Any]:
    """Compute the authoritative executable ``steps:`` block palette dynamically from
    ``actuator.recipes.stages.EXECUTABLE_BLOCK_KINDS`` excluding standalone-only CLI blocks."""
    from actuator.recipes.stages import (
        AGENT_TASK_STEP_KINDS,
        ALLOWED_STEP_CONFIG_KEYS,
        CANONICAL_STAGE_INDEX,
        EXECUTABLE_BLOCK_KINDS,
        TRAINING_RECIPE_KINDS,
    )

    available_kinds = sorted(
        EXECUTABLE_BLOCK_KINDS - _STANDALONE_ONLY_PIPELINE_KINDS,
        key=lambda k: (CANONICAL_STAGE_INDEX.get(k, 99), _PIPELINE_BLOCK_ORDER.get(k, 999), k),
    )
    blocks: list[dict[str, Any]] = []
    seen_stages: set[int] = set()
    for kind in available_kinds:
        stage_index = int(CANONICAL_STAGE_INDEX[kind])
        seen_stages.add(stage_index)
        stage_label, _ = _PIPELINE_STAGE_META.get(
            stage_index, (f"Stage {stage_index}", "")
        )
        meta = _PIPELINE_BLOCK_META.get(kind, {})
        blocks.append(
            {
                "kind": kind,
                "label": str(meta.get("label") or kind.replace("_", " ").title()),
                "description": str(meta.get("description") or f"Execute the {kind} pipeline step."),
                "stage_index": stage_index,
                "stage_label": stage_label,
                "allowed_config_keys": sorted(ALLOWED_STEP_CONFIG_KEYS.get(kind, ())),
                "default_config": dict(meta.get("default_config") or {}),
                "requires_recipe": kind in TRAINING_RECIPE_KINDS,
                "requires_expert_abliteration": kind == "abliterate",
                "requires_linux_docker": kind in AGENT_TASK_STEP_KINDS,
                "requires_cuda_gpus": int(meta.get("requires_cuda_gpus", 0)),
                "inputs_hint": list(meta.get("inputs_hint") or ()),
                "outputs_hint": list(meta.get("outputs_hint") or ()),
            }
        )
    stages = [
        {
            "index": idx,
            "label": _PIPELINE_STAGE_META.get(idx, (f"Stage {idx}", ""))[0],
            "description": _PIPELINE_STAGE_META.get(idx, (f"Stage {idx}", ""))[1],
        }
        for idx in sorted(seen_stages)
    ]
    return {"blocks": blocks, "stages": stages}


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


def _catalog_defaults(yaml_path: str | None) -> dict[str, Any]:
    """Read lightweight single-stage setup hints (dataset, environment, quantization, reward) from a catalog YAML."""
    if not yaml_path:
        return {}
    import yaml

    try:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    transform = raw.get("transform")
    if isinstance(transform, dict):
        if isinstance(transform.get("dataset"), str) and transform["dataset"].strip():
            out["dataset"] = transform["dataset"].strip()
        if isinstance(transform.get("environment"), str) and transform["environment"].strip():
            env_spec = transform["environment"].strip()
            out["environment"] = env_spec
            out.setdefault("dataset", env_spec)
        if isinstance(transform.get("reward"), str) and transform["reward"].strip():
            out["reward"] = transform["reward"].strip()
        embed = transform.get("embed")
        if isinstance(embed, dict):
            if isinstance(embed.get("loss"), str) and embed["loss"].strip():
                out["embed_loss"] = embed["loss"].strip()
            dims = embed.get("matryoshka_dims")
            if isinstance(dims, list) and dims:
                out["matryoshka_dims"] = ",".join(str(int(d)) for d in dims if isinstance(d, int))
            if isinstance(embed.get("mini_batch_size"), int):
                out["embed_mini_batch"] = int(embed["mini_batch_size"])
    lora = raw.get("lora")
    if isinstance(lora, dict):
        if isinstance(lora.get("r"), int):
            out["lora_r"] = int(lora["r"])
        if isinstance(lora.get("alpha"), int):
            out["lora_alpha"] = int(lora["alpha"])
    if isinstance(raw.get("quantization"), str) and raw["quantization"].strip():
        out["quantization"] = raw["quantization"].strip()
    return out


_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SECRET_PII_KEYS = frozenset({"private_key", "api_secret", "bearer_token"})


def _validate_dataset_id(raw: Any) -> str:
    """Strictly validate a dataset/upload id (rejecting path separators and traversal)."""
    if not isinstance(raw, str):
        raise ActuatorRefusal("Invalid dataset identifier.", code="invalid_dataset_id")
    cleaned = raw.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or not _DATASET_ID_RE.fullmatch(cleaned)
    ):
        raise ActuatorRefusal(
            f"Invalid dataset id {raw!r}; path traversal and path separators are refused.",
            code="invalid_dataset_id",
        )
    return cleaned


def _resolve_review_dataset(
    store_root: Path,
    uploads_root: Path,
    upload_id: str,
) -> tuple[Path, Path, str]:
    """Resolve ``upload_id`` strictly inside ``uploads_root`` (or a job folder inside ``store_root``).

    Returns ``(dataset_dir, dataset_file, display_filename)``. Rejects symlinks and any path
    escaping ``store_root``.
    """
    valid_id = _validate_dataset_id(upload_id)
    root_resolved = store_root.resolve()
    uploads_resolved = uploads_root.resolve()

    # 1. Uploaded datasets under <store.root>/uploads/<upload_id>/
    if uploads_root.is_dir() and not uploads_root.is_symlink():
        candidate_dir = uploads_root / valid_id
        if candidate_dir.is_symlink():
            raise ActuatorRefusal(
                f"Dataset folder {valid_id!r} cannot be a symbolic link.",
                code="invalid_dataset_id",
            )
        if candidate_dir.is_dir():
            resolved_dir = candidate_dir.resolve()
            if not resolved_dir.is_relative_to(uploads_resolved) or resolved_dir.parent != uploads_resolved:
                raise ActuatorRefusal(
                    f"Dataset folder {valid_id!r} escaped the uploads directory.",
                    code="invalid_dataset_id",
                )
            meta_file = resolved_dir / ".meta.json"
            filename: str | None = None
            if meta_file.is_file() and not meta_file.is_symlink():
                with suppress(OSError, ValueError):
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and isinstance(meta.get("filename"), str):
                        filename = Path(meta["filename"]).name
            if filename:
                file_path = resolved_dir / filename
                if file_path.is_symlink():
                    raise ActuatorRefusal("Dataset file cannot be a symbolic link.", code="invalid_dataset_id")
                resolved_file = file_path.resolve(strict=False)
                if (
                    resolved_file.is_file()
                    and resolved_file.is_relative_to(resolved_dir)
                    and resolved_file.parent == resolved_dir
                ):
                    return resolved_dir, resolved_file, filename
            for entry in sorted(resolved_dir.iterdir()):
                if (
                    entry.is_file()
                    and not entry.is_symlink()
                    and not entry.name.startswith(".")
                    and entry.name not in ("curated.jsonl", "golden.jsonl")
                ):
                    resolved_file = entry.resolve()
                    if resolved_file.is_relative_to(resolved_dir):
                        return resolved_dir, resolved_file, entry.name

    # 2. Job-scoped generated/filtered dataset inside <store.root>/<job_id>/
    try:
        is_uuid = str(uuid.UUID(valid_id)) == valid_id
    except ValueError:
        is_uuid = False
    if is_uuid:
        job_dir = store_root / valid_id
        if not job_dir.is_symlink() and job_dir.is_dir():
            resolved_job_dir = job_dir.resolve()
            if resolved_job_dir.is_relative_to(root_resolved) and resolved_job_dir.parent == root_resolved:
                for rel_name in (
                    "corpus/train.jsonl",
                    "corpus/corpus.jsonl",
                    "corpus/heldout.jsonl",
                    "report/generated.jsonl",
                    "report/kept.jsonl",
                    "generated.jsonl",
                    "source.jsonl",
                ):
                    cand = resolved_job_dir / rel_name
                    if cand.parent != resolved_job_dir and cand.parent.is_symlink():
                        continue
                    if cand.is_file() and not cand.is_symlink():
                        resolved_cand = cand.resolve()
                        if resolved_cand.is_relative_to(resolved_job_dir):
                            return resolved_cand.parent, resolved_cand, resolved_cand.name

    raise _NotFound(f"no dataset {valid_id}")


def _json_safe_value(value: Any) -> Any:
    """Normalize non-JSON-native values (e.g. PyArrow bytes, datetime, date, Decimal) safely."""
    from datetime import date, datetime
    from decimal import Decimal

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        as_float = float(value)
        return as_float if math.isfinite(as_float) else str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if hasattr(value, "as_py") and callable(value.as_py):
        with suppress(Exception):
            return _json_safe_value(value.as_py())
    if hasattr(value, "item") and callable(value.item):
        with suppress(Exception):
            return _json_safe_value(value.item())
    return str(value)


def _load_dataset_rows(file_path: Path) -> list[dict[str, Any]]:
    """Read dataset rows from JSONL, JSON, CSV, TXT, or Parquet into a list of dicts."""
    import csv

    suffix = file_path.suffix.lower()
    rows: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        for line_no, raw_line in iter_jsonl_lines_numbered(
            file_path.read_text(encoding="utf-8-sig", errors="replace")
        ):
            stripped = raw_line.strip()
            try:
                parsed = json.loads(stripped)
            except ValueError as exc:
                raise ActuatorRefusal(f"Invalid JSON on line {line_no}: {exc}") from None
            row = _json_safe_value(parsed)
            rows.append(row if isinstance(row, dict) else {"text": str(row)})
        return rows
    if suffix == ".json":
        try:
            parsed = json.loads(file_path.read_text(encoding="utf-8-sig", errors="replace"))
        except ValueError as exc:
            raise ActuatorRefusal(f"Invalid JSON file: {exc}") from None
        if isinstance(parsed, list):
            return [
                item if isinstance(item, dict) else {"text": str(item)}
                for item in (_json_safe_value(entry) for entry in parsed)
            ]
        safe_parsed = _json_safe_value(parsed)
        if isinstance(safe_parsed, dict):
            return [safe_parsed]
        return [{"text": str(safe_parsed)}]
    if suffix == ".csv":
        with open(file_path, encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            return [_json_safe_value(dict(item)) for item in reader]
    if suffix == ".txt":
        for raw_line in file_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if raw_line.strip():
                rows.append({"text": raw_line})
        return rows
    # Fallback for Parquet or other formats supported by actuator.data.rows
    from actuator.data.rows import _iter_raw

    for item in _iter_raw(file_path):
        safe_item = _json_safe_value(dict(item) if isinstance(item, dict) else {"text": str(item)})
        rows.append(safe_item if isinstance(safe_item, dict) else {"text": str(safe_item)})
    return rows


def _scan_and_mask_secrets(value: Any) -> tuple[Any, dict[str, int]]:
    """Scan a row recursively (keys and values) for PII/secrets; mask raw secret tokens while reporting exact counts."""
    from actuator.eval.providers import (
        _API_SECRET_RE,
        _BEARER_TOKEN_RE,
        _PRIVATE_KEY_RE,
        mask_pii_and_secrets,
    )

    total_counts: dict[str, int] = {}

    def _merge(counts: dict[str, int]) -> None:
        for key, val in counts.items():
            total_counts[key] = total_counts.get(key, 0) + int(val)

    def _mask_secrets_only(text: str) -> str:
        out = _PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", text)
        out = _API_SECRET_RE.sub("[REDACTED_SECRET]", out)
        out = _BEARER_TOKEN_RE.sub(r"\1[REDACTED_TOKEN]", out)
        return out

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            _masked_all, counts = mask_pii_and_secrets(node)
            _merge(counts)
            if any(k in _SECRET_PII_KEYS for k in counts):
                return _mask_secrets_only(node)
            return node
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {str(_walk(str(k))): _walk(v) for k, v in node.items()}
        return node

    sanitized = _walk(value)
    return sanitized, total_counts


def _row_text_summary(row: dict[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(row.get("messages"), list):
        for msg in row["messages"]:
            if isinstance(msg, dict):
                role = str(msg.get("role") or "")
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(f"{role}: {content.strip()}" if role else content.strip())
    else:
        for key, val in row.items():
            if isinstance(val, str) and val.strip():
                parts.append(f"{key}: {val.strip()}")
            elif val is not None and not isinstance(val, (dict, list)):
                parts.append(f"{key}: {val}")
    return " | ".join(parts)


def _row_quality_flags(
    row: dict[str, Any],
    summary_text: str,
    pii_counts: dict[str, int],
    seen_digests: set[str],
) -> list[str]:
    flags: list[str] = []
    stripped = summary_text.strip()
    if not stripped:
        flags.append("empty_text")
    else:
        if len(stripped) < 10:
            flags.append("short_text")
        if len(stripped) > 16000:
            flags.append("long_text")
        digest = hashlib.sha256(" ".join(stripped.lower().split()).encode("utf-8")).hexdigest()
        if digest in seen_digests:
            flags.append("duplicate")
        else:
            seen_digests.add(digest)

    messages = row.get("messages")
    if isinstance(messages, list):
        roles = [
            str(m.get("role") or "").strip().lower()
            for m in messages
            if isinstance(m, dict)
        ]
        non_sys = [r for r in roles if r != "system"]
        if any(non_sys[i] == non_sys[i + 1] for i in range(len(non_sys) - 1)):
            flags.append("non_alternating_turns")
        if "assistant" not in non_sys:
            flags.append("missing_assistant")

    if any(k in _SECRET_PII_KEYS for k in pii_counts):
        flags.append("contains_secret")
    if any(k not in _SECRET_PII_KEYS for k in pii_counts):
        flags.append("contains_pii")
    return flags


def _read_review_state(dataset_dir: Path) -> dict[str, Any]:
    state_file = dataset_dir / ".review.json"
    if state_file.is_symlink() or not state_file.is_file():
        return {"edits": {}, "rejected": [], "golden": []}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"edits": {}, "rejected": [], "golden": []}
    if not isinstance(data, dict):
        return {"edits": {}, "rejected": [], "golden": []}
    return {
        "edits": data.get("edits") if isinstance(data.get("edits"), dict) else {},
        "rejected": [int(i) for i in data.get("rejected", []) if isinstance(i, int) and not isinstance(i, bool)],
        "golden": [int(i) for i in data.get("golden", []) if isinstance(i, int) and not isinstance(i, bool)],
    }


def _atomic_write_text(dest: Path, content: str) -> None:
    if dest.is_symlink():
        raise ActuatorRefusal(f"Refusing to write through symbolic link {dest.name}.")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, dest)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise


def _harness_preset(yaml_path: str | None) -> dict[str, Any] | None:
    """The train request fields that choose what an agent-harness pipeline recipe chooses, for
    Setup's Agent Tasks form (``actuator train --harness ... --harness-opt ... --coopt ...``
    synthesizes the same kind of pipeline, ``recipes.train``); ``None`` for any recipe that form
    cannot express (several harnesses, adapter composition) or that is not a harness pipeline.
    ``exact`` is whether the form's request runs the same pipeline as the recipe: only for
    improving the harness with the weights frozen (``recipes.train`` synthesizes that recipe's
    steps and settings); a recipe that trains the model keeps settings of its own (memory, vLLM,
    learning rate), so it runs as written instead."""
    if not yaml_path:
        return None
    import yaml

    try:
        doc = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list):
        return None
    steps = [s for s in doc["steps"] if isinstance(s, dict) and s.get("enabled") is not False]
    kinds = [str(s.get("kind") or "") for s in steps]
    if kinds.count("harness_adapter") > 1 or {"super_adapter", "lora_soup"} & set(kinds):
        return None

    def cfg(step: dict[str, Any]) -> dict[str, Any]:
        return step.get("config") if isinstance(step.get("config"), dict) else {}

    preset: dict[str, Any] = {"coopt": None, "harness_opt": None, "reflection_model": None}
    if "coopt" in kinds:
        step = steps[kinds.index("coopt")]
        preset["coopt"] = "alternating"
        preset["harness_opt"] = str(cfg(step).get("harness_engine") or "gepa")
        preset["reflection_model"] = cfg(step).get("reflection_model")
    elif "harness_refine" in kinds:
        step = steps[kinds.index("harness_refine")]
        preset["harness_opt"] = str(cfg(step).get("engine") or "gepa")
        preset["reflection_model"] = cfg(step).get("reflection_model")
    elif "harness_adapter" not in kinds:
        return None
    dataset = next(
        (cfg(s)["dataset"] for s in steps if isinstance(cfg(s).get("dataset"), str)), None
    )
    harness = doc.get("harness") or next(
        (cfg(s)["harness"] for s in steps if isinstance(cfg(s).get("harness"), str)), None
    )
    if not isinstance(dataset, str) or not isinstance(harness, str):
        return None
    preset.update(
        harness=harness,
        source_hub=dataset,
        guard=any(cfg(s).get("guard") is True for s in steps),
        model=doc.get("model") if isinstance(doc.get("model"), str) else None,
    )
    if not isinstance(preset["reflection_model"], str):
        preset["reflection_model"] = doc.get("reflection_model") if isinstance(doc.get("reflection_model"), str) else None
    from actuator.server.readiness import frozen_pipeline

    preset["exact"] = preset["harness_opt"] is not None and frozen_pipeline(doc)
    return preset


def _with_reflection(doc: dict[str, Any], model: Any, base: Any) -> dict[str, Any]:
    """``doc`` with a recipe job's ``reflection_model`` / ``reflection_api_base`` applied to its
    ``harness_refine``, ``coopt``, ``trace_repair``, and ``skillopt_sleep`` steps, as
    ``actuator run`` applies the flags (``cli._main._apply_pipeline_reflection_overrides``): a
    model named alone drops the step's own server address."""
    refl_m = model.strip() if isinstance(model, str) and model.strip() else None
    refl_b = base.strip() if isinstance(base, str) and base.strip() else None
    if not (refl_m or refl_b) or not isinstance(doc.get("steps"), list):
        return doc
    steps: list[Any] = []
    for step in doc["steps"]:
        if isinstance(step, dict) and step.get("kind") in (
            "harness_refine",
            "coopt",
            "trace_repair",
            "skillopt_sleep",
        ):
            cfg = dict(step.get("config") or {}) if isinstance(step.get("config") or {}, dict) else {}
            if refl_m:
                cfg["reflection_model"] = refl_m
                if not refl_b:
                    cfg.pop("reflection_api_base", None)
            if refl_b:
                cfg["reflection_api_base"] = refl_b
            step = {**step, "config": cfg}
        steps.append(step)
    return {**doc, "steps": steps}


def _merge_compat_reports(
    check_report: dict[str, Any] | None,
    recipe_report: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Combine ``compat.check_compatibility`` and ``compat.validate_recipe_compatibility`` dicts
    so both harness/pipeline findings (``level``, ``counts``) and single-recipe block findings
    (``state``, ``canonical_order``, ``blocking``, ``warnings``) are preserved without loss."""
    if check_report is None:
        return recipe_report
    if recipe_report is None:
        return check_report
    seen: set[tuple[str, str]] = set()
    findings: list[dict[str, Any]] = []
    for source in (check_report, recipe_report):
        for raw in source.get("findings") or ():
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            lvl = item.get("level") or item.get("state")
            if isinstance(lvl, str):
                item.setdefault("level", lvl)
                item.setdefault("state", lvl)
            key = (str(item.get("code") or ""), str(item.get("message") or ""))
            if key not in seen:
                seen.add(key)
                findings.append(item)
    counts = {"incompatible": 0, "ordered": 0, "degraded": 0, "compatible": 0}
    for item in findings:
        lvl = str(item.get("level") or item.get("state") or "")
        if lvl in counts:
            counts[lvl] += 1
    ok = bool(check_report.get("ok", True)) and bool(recipe_report.get("ok", True))
    state = (
        "incompatible"
        if counts["incompatible"]
        else (
            "ordered"
            if counts["ordered"]
            else (
                "degraded"
                if counts["degraded"]
                else str(recipe_report.get("state") or "compatible")
            )
        )
    )
    blocking = [
        item for item in findings if item.get("blocking") or item.get("level") == "incompatible"
    ]
    warnings_list = [
        item
        for item in findings
        if not item.get("blocking") and item.get("level") in ("degraded", "ordered")
    ]
    merged: dict[str, Any] = {
        "ok": ok,
        "state": state,
        "counts": counts,
        "findings": findings,
        "blocking": blocking,
        "warnings": warnings_list,
    }
    if "canonical_order" in recipe_report:
        merged["canonical_order"] = recipe_report["canonical_order"]
    return merged


_INTRA_STAGE_ORDER_RANK: dict[str, int] = {
    "task_synth": 0,
    "acl_filter": 1,
    "company_brain": 1,
    "verifier_hygiene": 2,
    "qualify": 3,
    "swarm_rollout": 4,
    "swarm_filter": 5,
    "trace_repair": 10,
    "trace_sft": 20,
    "eval_harness": 10,
    "eval_swarm": 11,
    "export": 20,
    "bundle": 90,
}

_FIXABLE_ORDER_CODES: frozenset[str] = frozenset(
    {
        "stage_order_violation",
        "surgery_after_quantize",
        "rotate_after_quantize",
        "draft_head_not_last",
    }
)


def _step_uses_raw_placeholder(step: Mapping[str, Any], placeholder: str) -> bool:
    cfg = step.get("config") if isinstance(step.get("config"), Mapping) else {}
    body = step.get("recipe") if isinstance(step.get("recipe"), Mapping) else {}
    transform = body.get("transform") if isinstance(body.get("transform"), Mapping) else {}
    for src in (cfg, transform, body):
        for key in ("environment", "dataset", "source", "tasks", "input", "rollouts"):
            val = src.get(key)
            if isinstance(val, str) and val.strip() == placeholder:
                return True
    return False


def _step_uses_raw_company_brain_skills(step: Mapping[str, Any]) -> bool:
    cfg = step.get("config") if isinstance(step.get("config"), Mapping) else {}
    body = step.get("recipe") if isinstance(step.get("recipe"), Mapping) else {}
    transform = body.get("transform") if isinstance(body.get("transform"), Mapping) else {}
    for src in (cfg, transform, body):
        for key in ("skald_skill_cards_dir", "skill_cards_dir"):
            val = src.get(key)
            if isinstance(val, str) and val.strip() == "$company_brain_skills":
                return True
    skald_enabled = bool(cfg.get("skald_enabled") or transform.get("skald_enabled"))
    explicit_dir = (
        cfg.get("skald_skill_cards_dir")
        or cfg.get("skill_cards_dir")
        or transform.get("skald_skill_cards_dir")
    )
    return skald_enabled and not explicit_dir and _step_uses_raw_placeholder(step, "$company_brain")


def _analyze_pipeline_order(parsed_yaml: Mapping[str, Any]) -> dict[str, Any]:
    """Analyze ``steps:`` ordering before ``PipelineRecipe._validate_graph`` throws.

    Detects forward ``from_step`` references, unknown/disabled ``from_step`` targets, placeholder
    order inversions (``$task_synth``, ``$acl_filter``, ``$company_brain``,
    ``$company_brain_skills``), and dependency cycles; computes ``suggested_order`` via Kahn's
    topological sort breaking ties by ``(CANONICAL_STAGE_INDEX[kind], intra_stage_rank,
    original_index)``.
    """
    from actuator.recipes.stages import CANONICAL_STAGE_INDEX, CompatFinding

    raw_steps = parsed_yaml.get("steps")
    if not isinstance(raw_steps, list):
        return {
            "findings": [],
            "has_forward_ref": False,
            "has_placeholder_inversion": False,
            "has_cycle": False,
            "has_unknown_ref": False,
            "suggested_order": None,
            "candidate_order": None,
            "forward_pairs": set(),
            "replaced_placeholder_keys": set(),
        }

    step_dicts = [s for s in raw_steps if isinstance(s, Mapping)]
    all_ids = [str(s.get("id") or "").strip() for s in step_dicts]
    if not all_ids or any(not sid for sid in all_ids) or len(set(all_ids)) != len(all_ids):
        return {
            "findings": [],
            "has_forward_ref": False,
            "has_placeholder_inversion": False,
            "has_cycle": False,
            "has_unknown_ref": False,
            "suggested_order": None,
            "candidate_order": None,
            "forward_pairs": set(),
            "replaced_placeholder_keys": set(),
        }

    all_id_set = set(all_ids)
    enabled_steps = [s for s in step_dicts if s.get("enabled") is not False]
    enabled_ids = [str(s.get("id") or "").strip() for s in enabled_steps]
    pos_by_id = {sid: idx for idx, sid in enumerate(enabled_ids)}
    kind_by_id = {str(s.get("id") or "").strip(): str(s.get("kind") or "").strip() for s in enabled_steps}

    adj: dict[str, set[str]] = {sid: set() for sid in enabled_ids}
    indeg: dict[str, int] = dict.fromkeys(enabled_ids, 0)

    def _add_edge(u: str, v: str) -> None:
        if u in adj and v in adj and v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1

    findings: list[CompatFinding] = []
    has_forward_ref = False
    has_placeholder_inversion = False
    has_unknown_ref = False
    forward_pairs: set[tuple[str, str]] = set()
    replaced_placeholder_keys: set[tuple[str, str]] = set()

    # 1. Explicit `from_step` dependency edges & forward/unknown/disabled checks.
    for step in enabled_steps:
        sid = str(step.get("id") or "").strip()
        skind = kind_by_id[sid] or "step"
        inputs = step.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        for ref in inputs.values():
            if not isinstance(ref, Mapping) or "from_step" not in ref:
                continue
            dep_id = str(ref.get("from_step") or "").strip()
            if not dep_id:
                continue
            if dep_id not in all_id_set:
                has_unknown_ref = True
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="unknown_step_reference",
                        block_a=skind,
                        block_b="pipeline",
                        stage_ids=(sid,),
                        message=f"Step {sid!r} ({skind}) references unknown step {dep_id!r}.",
                        remedy="Point from_step at an existing step ID in this pipeline.",
                    )
                )
                continue
            if dep_id not in pos_by_id:
                has_unknown_ref = True
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="disabled_step_reference",
                        block_a=skind,
                        block_b="pipeline",
                        stage_ids=(sid, dep_id),
                        message=f"Step {sid!r} ({skind}) references disabled step {dep_id!r}.",
                        remedy=f"Enable step {dep_id!r} or remove the reference from {sid!r}.",
                    )
                )
                continue
            _add_edge(dep_id, sid)
            if pos_by_id[dep_id] > pos_by_id[sid]:
                has_forward_ref = True
                forward_pairs.add((sid, dep_id))
                dkind = kind_by_id[dep_id] or "step"
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code="forward_step_reference",
                        block_a=skind,
                        block_b=dkind,
                        stage_ids=(sid, dep_id),
                        message=(
                            f"Step {sid!r} ({skind}) references {dep_id!r} ({dkind}), "
                            "which is placed below it."
                        ),
                        remedy=f"Move {dep_id!r} ahead of {sid!r}, or click Fix Order Automatically.",
                        spec_label="Ordered",
                    )
                )

    # 2. Placeholder dependency edges & order-inversion checks.
    producers_by_kind: dict[str, list[str]] = {}
    for sid in enabled_ids:
        producers_by_kind.setdefault(kind_by_id[sid], []).append(sid)

    placeholder_rules = (
        ("$task_synth", "task_synth", "task_synth_order", lambda s: _step_uses_raw_placeholder(s, "$task_synth")),
        ("$acl_filter", "acl_filter", "acl_filter_order", lambda s: _step_uses_raw_placeholder(s, "$acl_filter")),
        ("$company_brain", "company_brain", "company_brain_order", lambda s: _step_uses_raw_placeholder(s, "$company_brain")),
        ("$company_brain_skills", "company_brain", "company_brain_skills_order", _step_uses_raw_company_brain_skills),
        ("$swarm_rollout", "swarm_rollout", "swarm_rollout_order", lambda s: _step_uses_raw_placeholder(s, "$swarm_rollout")),
        ("$swarm_filter", "swarm_filter", "swarm_filter_order", lambda s: _step_uses_raw_placeholder(s, "$swarm_filter")),
    )
    for step in enabled_steps:
        sid = str(step.get("id") or "").strip()
        skind = kind_by_id[sid] or "step"
        for token, prod_kind, code, predicate in placeholder_rules:
            if not predicate(step):
                continue
            prod_ids = [pid for pid in producers_by_kind.get(prod_kind, ()) if pid != sid]
            if not prod_ids:
                continue
            for pid in prod_ids:
                _add_edge(pid, sid)
            if not any(pos_by_id[pid] < pos_by_id[sid] for pid in prod_ids):
                has_placeholder_inversion = True
                replaced_placeholder_keys.add((sid, code))
                first_prod = prod_ids[0]
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code=code,
                        block_a=skind,
                        block_b=prod_kind,
                        stage_ids=(sid, first_prod),
                        message=(
                            f"Step {sid!r} ({skind}) consumes {token!r}, which is produced by "
                            f"{first_prod!r} ({prod_kind}) placed below it."
                        ),
                        remedy=f"Move {first_prod!r} ahead of {sid!r}, or click Fix Order Automatically.",
                        spec_label="Ordered",
                    )
                )

    # 3. Canonical intra-stage sub-order edges:
    #    Stage 0: task_synth -> verifier_hygiene -> qualify
    #    Stage 1: trace_repair -> trace_sft
    #    Stage 7: eval_harness / export -> bundle
    suborder_pairs: tuple[tuple[str, str], ...] = (
        ("task_synth", "verifier_hygiene"),
        ("task_synth", "qualify"),
        ("verifier_hygiene", "qualify"),
        ("swarm_rollout", "swarm_filter"),
        ("trace_repair", "trace_sft"),
        ("eval_harness", "bundle"),
        ("eval_swarm", "bundle"),
        ("export", "bundle"),
    )
    for earlier_kind, later_kind in suborder_pairs:
        for u in producers_by_kind.get(earlier_kind, ()):
            for v in producers_by_kind.get(later_kind, ()):
                if u != v:
                    _add_edge(u, v)

    # 4. Kahn's topological sort breaking ties by (CANONICAL_STAGE_INDEX[kind], intra_stage_rank, original_index).
    def _heap_key(sid: str) -> tuple[int, int, int, str]:
        kind = kind_by_id[sid]
        return (
            int(CANONICAL_STAGE_INDEX.get(kind, 99)),
            int(_INTRA_STAGE_ORDER_RANK.get(kind, 50)),
            pos_by_id[sid],
            sid,
        )

    heap: list[tuple[int, int, int, str]] = [
        _heap_key(sid) for sid in enabled_ids if indeg[sid] == 0
    ]
    heapq.heapify(heap)
    sorted_enabled: list[str] = []
    while heap:
        _, _, _, cur = heapq.heappop(heap)
        sorted_enabled.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, _heap_key(nxt))

    has_cycle = len(sorted_enabled) < len(enabled_ids)
    candidate_order: list[str] | None = None
    suggested_order: list[str] | None = None
    if has_cycle:
        remaining = tuple(sid for sid in enabled_ids if sid not in set(sorted_enabled))
        findings = [f for f in findings if f.code != "forward_step_reference"]
        findings.append(
            CompatFinding(
                level="incompatible",
                code="step_dependency_cycle",
                block_a=kind_by_id[remaining[0]] or "step",
                block_b=kind_by_id[remaining[-1]] or "step",
                stage_ids=remaining,
                message=(
                    f"Circular step dependency detected among: {', '.join(remaining)}."
                ),
                remedy="Remove one of the circular from_step references so steps form an acyclic order.",
            )
        )
    else:
        # Detect genuine intra-stage sub-order inversions (e.g. qualify before verifier_hygiene,
        # trace_sft before trace_repair, bundle before eval_harness/export) when not already covered.
        covered_pairs = set(forward_pairs) | {
            (f.stage_ids[0], f.stage_ids[1]) for f in findings if len(f.stage_ids) >= 2
        }
        for earlier_kind, later_kind in suborder_pairs:
            for u in producers_by_kind.get(earlier_kind, ()):
                for v in producers_by_kind.get(later_kind, ()):
                    if pos_by_id[u] > pos_by_id[v] and (v, u) not in covered_pairs:
                        findings.append(
                            CompatFinding(
                                level="ordered",
                                code="stage_suborder",
                                block_a=later_kind,
                                block_b=earlier_kind,
                                stage_ids=(v, u),
                                message=(
                                    f"Step {v!r} ({later_kind}) is placed before "
                                    f"{u!r} ({earlier_kind}); {earlier_kind} should run first."
                                ),
                                remedy=f"Move {u!r} ahead of {v!r}, or click Fix Order Automatically.",
                                spec_label="Ordered",
                            )
                        )
        if sorted_enabled != enabled_ids:
            enabled_iter = iter(sorted_enabled)
            candidate_order = [
                next(enabled_iter)
                if step.get("enabled") is not False
                else str(step.get("id") or "").strip()
                for step in step_dicts
            ]
            # Only surface `suggested_order` when an actual ordering violation exists.
            if any(f.level == "ordered" for f in findings):
                suggested_order = candidate_order

    return {
        "findings": findings,
        "has_forward_ref": has_forward_ref,
        "has_placeholder_inversion": has_placeholder_inversion,
        "has_cycle": has_cycle,
        "has_unknown_ref": has_unknown_ref,
        "suggested_order": suggested_order,
        "candidate_order": candidate_order,
        "forward_pairs": forward_pairs,
        "replaced_placeholder_keys": replaced_placeholder_keys,
    }


_MAX_VALIDATE_SOURCE_YAML_BYTES = 131_072


def _clean_pydantic_message(raw_msg: str) -> str:
    msg = raw_msg.strip()
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, ") :].strip()
    return msg


def _pydantic_error_findings(exc: Exception, raw_steps: Any) -> list[Any]:
    """Convert a Pydantic ``ValidationError`` on a ``steps:`` pipeline into structured
    per-step ``CompatFinding`` items keyed by ``stage_ids``."""
    from actuator.recipes.stages import CompatFinding

    errors_fn = getattr(exc, "errors", None)
    if not callable(errors_fn):
        return []
    steps_list = raw_steps if isinstance(raw_steps, list) else []
    out: list[CompatFinding] = []
    for err in errors_fn():
        if not isinstance(err, Mapping):
            continue
        loc = tuple(err.get("loc") or ())
        msg = _clean_pydantic_message(str(err.get("msg") or "Invalid step configuration."))
        if len(loc) >= 2 and loc[0] == "steps" and isinstance(loc[1], int) and 0 <= loc[1] < len(steps_list):
            raw_step = steps_list[loc[1]]
            sid = (
                str(raw_step.get("id") or f"step_{loc[1] + 1}")
                if isinstance(raw_step, Mapping)
                else f"step_{loc[1] + 1}"
            )
            skind = (
                str(raw_step.get("kind") or "step")
                if isinstance(raw_step, Mapping)
                else "step"
            )
            sub_loc = ".".join(str(p) for p in loc[2:])
            detail = f"{sub_loc}: {msg}" if sub_loc and sub_loc not in msg else msg
            out.append(
                CompatFinding(
                    level="incompatible",
                    code="invalid_step_spec",
                    block_a=skind,
                    block_b="schema",
                    stage_ids=(sid,),
                    message=detail,
                    remedy="Fix the invalid field or config key on this step.",
                )
            )
        else:
            field_path = ".".join(str(p) for p in loc)
            detail = f"{field_path}: {msg}" if field_path and field_path not in msg else msg
            out.append(
                CompatFinding(
                    level="incompatible",
                    code="invalid_pipeline_spec",
                    block_a="pipeline",
                    block_b="schema",
                    stage_ids=(),
                    message=detail,
                    remedy="Fix the invalid pipeline setting.",
                )
            )
    return out


def _dry_compile_training_step_findings(pipe: Any) -> list[Any]:
    """Dry-compile enabled training steps in ``pipe`` using pure Pydantic validation (zero torch)
    so missing required fields (``dataset``, ``reward``, ``budget``, ``model``, invalid literals)
    surface per-step BEFORE ``Start Pipeline`` turns green."""
    from actuator.recipes.pipeline import (
        _compile_pipeline_step_recipe,
        _step_uses_acl_filter_placeholder,
        _step_uses_company_brain_placeholder,
        _step_uses_company_brain_skills_placeholder,
        _step_uses_swarm_filter_placeholder,
        _step_uses_task_synth_placeholder,
    )
    from actuator.recipes.stages import TRAINING_RECIPE_KINDS, CompatFinding, StageArtifactRef

    findings: list[CompatFinding] = []
    parent_out = Path(pipe.report)
    seen_task_synth = False
    seen_acl_filter = False
    seen_company_brain = False
    seen_swarm_filter = False

    for step in pipe.enabled_steps():
        if step.kind == "task_synth":
            seen_task_synth = True
            continue
        if step.kind == "acl_filter":
            seen_acl_filter = True
            continue
        if step.kind == "company_brain":
            seen_company_brain = True
            continue
        if step.kind == "swarm_filter":
            seen_swarm_filter = True
            continue

        should_compile = step.kind in TRAINING_RECIPE_KINDS or step.kind == "coopt"
        is_trace_sft = step.kind == "trace_sft" and bool(step.recipe)
        if not should_compile and not is_trace_sft:
            continue

        placeholder_synth = (
            Path("__task_synth__")
            if (seen_task_synth and _step_uses_task_synth_placeholder(step))
            else None
        )
        placeholder_acl = (
            Path("__acl_filter__")
            if (seen_acl_filter and _step_uses_acl_filter_placeholder(step))
            else None
        )
        placeholder_cb = (
            Path("__company_brain__")
            if (seen_company_brain and _step_uses_company_brain_placeholder(step))
            else None
        )
        placeholder_cb_skills = (
            Path("__company_brain_skills__")
            if (seen_company_brain and _step_uses_company_brain_skills_placeholder(step))
            else None
        )
        placeholder_swarm = (
            Path("__swarm_filter__")
            if (seen_swarm_filter and _step_uses_swarm_filter_placeholder(step))
            else None
        )

        target_step = step
        if is_trace_sft:
            has_upstream_traces = any(
                isinstance(ref, StageArtifactRef) and ref.artifact == "traces"
                for ref in step.inputs.values()
            )
            has_cfg_traces = bool(step.config.get("traces") or step.config.get("source"))
            body_copy = dict(step.recipe or {})
            tr_copy = dict(body_copy.get("transform") or {})
            tr_copy.setdefault("kind", "sft")
            if (has_upstream_traces or has_cfg_traces) and not tr_copy.get("dataset"):
                tr_copy["dataset"] = "upstream-traces"
            body_copy["transform"] = tr_copy
            target_step = step.model_copy(update={"recipe": body_copy})

        try:
            _compile_pipeline_step_recipe(
                pipe,
                target_step,
                parent_out=parent_out,
                synthesized_tasks_dir=placeholder_synth,
                acl_filtered_path=placeholder_acl,
                company_brain_dataset_path=placeholder_cb,
                company_brain_skill_cards_dir=placeholder_cb_skills,
                swarm_filtered_path=placeholder_swarm,
            )
        except Exception as exc:  # noqa: BLE001
            errors_fn = getattr(exc, "errors", None)
            if callable(errors_fn):
                for err in errors_fn():
                    if not isinstance(err, Mapping):
                        continue
                    loc_str = ".".join(str(p) for p in (err.get("loc") or ()))
                    msg = _clean_pydantic_message(str(err.get("msg") or "Invalid step recipe."))
                    detail = f"{loc_str}: {msg}" if loc_str and loc_str not in msg else msg
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="invalid_step_recipe",
                            block_a=step.kind,
                            block_b="recipe",
                            stage_ids=(step.id,),
                            message=f"Step {step.id!r} ({step.kind}): {detail}",
                            remedy="Fill in the required dataset, environment, reward, model, or budget settings for this block.",
                        )
                    )
            else:
                refused_exc = as_refusal(exc)
                msg = str(refused_exc or exc)
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="invalid_step_recipe",
                        block_a=step.kind,
                        block_b="recipe",
                        stage_ids=(step.id,),
                        message=f"Step {step.id!r} ({step.kind}): {msg}",
                        remedy="Fill in the required dataset, environment, reward, model, or budget settings for this block.",
                    )
                )
    return findings


def _validate_in_process(body: dict[str, Any]) -> dict[str, Any]:
    """Validate a YAML recipe (single-stage, linear ``stages:`` pipeline, or multi-step
    ``steps:`` pipeline) in-process; ``readiness`` is ``null`` except for a ``steps:`` pipeline
    that runs agent-task containers or offline reflection steps (:mod:`actuator.server.readiness`)."""
    result = _validate_document(body)
    result.setdefault("readiness", None)
    result.setdefault("pipeline", None)
    result.setdefault("suggested_order", None)
    result.setdefault("stage_indices", None)
    result.setdefault("source_yaml", None)
    return result


def _is_catalog_recipe_path(path: Path) -> bool:
    """Return True ONLY when ``path`` resolves strictly inside the built-in recipe catalog."""
    from actuator.recipes.catalog import catalog_root

    try:
        resolved = path.resolve(strict=True)
        root = catalog_root().resolve(strict=True)
    except (ActuatorRefusal, OSError):
        return False
    return resolved.is_relative_to(root)


def _validate_document(body: dict[str, Any]) -> dict[str, Any]:
    """Validate a YAML recipe (single-stage, linear ``stages:`` pipeline, or multi-step
    ``steps:`` pipeline) in-process."""
    import yaml

    source_text = body.get("source_text")
    source_path = body.get("source_path")
    catalog_id = body.get("recipe")
    if sum(given is not None for given in (source_text, source_path, catalog_id)) != 1:
        raise ActuatorRefusal("give exactly one of source_text, source_path or recipe to validate")
    if catalog_id is not None:
        from actuator.server.jobs import _validate_pipeline_recipe_source

        source_path = _validate_pipeline_recipe_source(catalog_id)

    resolved_source_path: Path | None = None
    if source_path is not None:
        path = Path(str(source_path)).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"source_path {source_path!r} is not a file this server can read")
        raw_text = path.read_text(encoding="utf-8")
        resolved_source_path = path
        source_label = str(path.resolve())
    else:
        if not isinstance(source_text, str):
            raise ActuatorRefusal("source_text must be a YAML string")
        raw_text = source_text
        source_label = "<recipe.yaml>"

    try:
        parsed_yaml = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        if resolved_source_path is not None and not _is_catalog_recipe_path(resolved_source_path):
            mark = getattr(exc, "problem_mark", None)
            loc = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
            err_msg = f"Invalid YAML syntax{loc}."
        else:
            err_msg = f"Invalid YAML syntax: {exc}"
        raise ActuatorRefusal(
            err_msg,
            code="refused",
            facts={"valid": False, "error": err_msg},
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
            "compatibility": None,
            "source_yaml": None,
        }

    # Confine `source_yaml` strictly to valid YAML mappings inside the built-in recipe catalog so
    # arbitrary host files (e.g. ~/.ssh/id_rsa, ~/.actuator/hub_token, .env) are never echoed back.
    bounded_source_yaml: str | None = (
        raw_text
        if resolved_source_path is not None
        and _is_catalog_recipe_path(resolved_source_path)
        and len(raw_text.encode("utf-8")) <= _MAX_VALIDATE_SOURCE_YAML_BYTES
        else None
    )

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
                        **(
                            {"source_yaml": bounded_source_yaml}
                            if bounded_source_yaml is not None
                            else {}
                        ),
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
            "source_yaml": bounded_source_yaml,
        }

    warnings: list[str] = []
    try:
        from actuator.recipes import compat
        from actuator.recipes.hardware import detect
        from actuator.recipes.stages import is_pipeline_document, parse_pipeline_recipe

        if is_pipeline_document(parsed_yaml):
            from actuator.recipes.stages import (
                AGENT_TASKS_PLATFORM_CODE,
                CANONICAL_STAGE_INDEX,
                CompatFinding,
                CompatReport,
                StepSpec,
                agent_tasks_refusal,
            )
            from actuator.server.readiness import (
                _is_container_task_step,
                pipeline_needs,
                readiness,
            )

            parsed_yaml = _with_reflection(
                parsed_yaml, body.get("reflection_model"), body.get("reflection_api_base")
            )
            pipeline_struct = _extract_pipeline_doc(parsed_yaml)
            stage_indices = {
                s["id"]: int(CANONICAL_STAGE_INDEX[s["kind"]])
                for s in pipeline_struct["steps"]
                if s.get("id") and s.get("kind") in CANONICAL_STAGE_INDEX
            }
            order_info = _analyze_pipeline_order(parsed_yaml)
            has_forward_ref: bool = order_info["has_forward_ref"]
            has_placeholder_inv: bool = order_info["has_placeholder_inversion"]
            has_cycle: bool = order_info["has_cycle"]
            has_unknown_ref: bool = order_info["has_unknown_ref"]
            suggested_order: list[str] | None = order_info["suggested_order"]
            candidate_order: list[str] | None = order_info["candidate_order"]
            order_findings: list[CompatFinding] = list(order_info["findings"])
            forward_pairs: set[tuple[str, str]] = order_info["forward_pairs"]
            replaced_placeholders: set[tuple[str, str]] = order_info["replaced_placeholder_keys"]

            ready = readiness(pipeline_needs(parsed_yaml))
            platform_refusal = agent_tasks_refusal(parsed_yaml)

            # Parse via PipelineRecipe when the graph has no forward/cycle/unknown-step issues;
            # otherwise validate individual StepSpecs so unknown config keys and schema errors
            # still surface alongside structured ordering and hardware findings.
            pipe: Any = None
            schema_findings: list[CompatFinding] = []
            if not (has_forward_ref or has_cycle or has_unknown_ref):
                try:
                    pipe = parse_pipeline_recipe(parsed_yaml, source=source_label)
                except Exception as exc:  # noqa: BLE001
                    refused_exc = as_refusal(exc) or ActuatorRefusal(str(exc))
                    err_findings = _pydantic_error_findings(exc, parsed_yaml.get("steps"))
                    compat_err = (
                        {**CompatReport(findings=tuple(err_findings)).to_dict(), "ok": False}
                        if err_findings
                        else None
                    )
                    err_msgs = (
                        [f.message for f in err_findings] if err_findings else [str(refused_exc)]
                    )
                    return {
                        "ok": False,
                        "valid": False,
                        "errors": err_msgs,
                        "warnings": warnings,
                        "summary": None,
                        "refused": refusal_record(refused_exc),
                        "compatibility": compat_err,
                        "readiness": ready,
                        "pipeline": pipeline_struct,
                        "suggested_order": suggested_order,
                        "stage_indices": stage_indices,
                        "source_yaml": bounded_source_yaml,
                    }
                schema_findings.extend(_dry_compile_training_step_findings(pipe))
            else:
                for raw_step in parsed_yaml.get("steps") or ():
                    if not isinstance(raw_step, Mapping):
                        continue
                    try:
                        StepSpec.model_validate(raw_step)
                    except Exception as exc:  # noqa: BLE001
                        sid = str(raw_step.get("id") or "<step>")
                        skind = str(raw_step.get("kind") or "step")
                        schema_findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="invalid_step_spec",
                                block_a=skind,
                                block_b="schema",
                                stage_ids=(sid,),
                                message=str(exc),
                                remedy="Fix the invalid field or config key on this step.",
                            )
                        )

            compat_target: Any = pipe if pipe is not None else parsed_yaml
            report = compat.check_compatibility(
                compat_target,
                hardware=detect(),
                check_task_sets=(platform_refusal is None),
            )

            merged_findings: list[CompatFinding] = list(schema_findings)
            merged_findings.extend(order_findings)
            has_stage_order_block = False
            for finding in report.findings:
                # Avoid duplicate or misclassified findings when _analyze_pipeline_order already
                # emitted a structured `ordered` finding with both stage_ids.
                if (
                    len(finding.stage_ids) >= 1
                    and (finding.stage_ids[0], finding.code) in replaced_placeholders
                ):
                    continue
                if (
                    finding.code == "stage_order_violation"
                    and len(finding.stage_ids) >= 2
                    and (finding.stage_ids[0], finding.stage_ids[1]) in forward_pairs
                ):
                    continue
                if finding.code in _FIXABLE_ORDER_CODES and candidate_order is not None:
                    has_stage_order_block = True
                    suggested_order = candidate_order
                    merged_findings.append(
                        CompatFinding(
                            level="ordered",
                            code=finding.code,
                            block_a=finding.block_a,
                            block_b=finding.block_b,
                            stage_ids=finding.stage_ids,
                            message=finding.message,
                            remedy=finding.remedy or "Click Fix Order Automatically.",
                            overridable=finding.overridable,
                            spec_label=finding.spec_label or "Ordered",
                        )
                    )
                    continue
                merged_findings.append(finding)

            if not any(f.level == "ordered" for f in merged_findings):
                suggested_order = None

            if platform_refusal is not None:
                top_harness = parsed_yaml.get("harness")
                container_step_ids = tuple(
                    str(s.get("id") or "")
                    for s in (parsed_yaml.get("steps") or ())
                    if isinstance(s, Mapping)
                    and s.get("enabled") is not False
                    and _is_container_task_step(s, top_harness=top_harness)
                    and str(s.get("id") or "")
                )
                first_kind = next(
                    (
                        str(s.get("kind") or "agent_tasks")
                        for s in (parsed_yaml.get("steps") or ())
                        if isinstance(s, Mapping)
                        and s.get("enabled") is not False
                        and _is_container_task_step(s, top_harness=top_harness)
                    ),
                    "agent_tasks",
                )
                merged_findings.append(
                    CompatFinding(
                        level="incompatible",
                        code=AGENT_TASKS_PLATFORM_CODE,
                        block_a=first_kind,
                        block_b="platform",
                        stage_ids=container_step_ids,
                        message=str(platform_refusal),
                        remedy="Run agent-task container steps on Linux with Docker Engine 28.0 or newer.",
                    )
                )

            final_report = CompatReport(findings=tuple(merged_findings))
            compat_dict = final_report.to_dict()
            blocking_order = (
                has_forward_ref or has_placeholder_inv or has_stage_order_block
            )
            is_valid = (
                final_report.ok
                and platform_refusal is None
                and not blocking_order
                and not has_cycle
                and not has_unknown_ref
            )
            compat_dict["ok"] = is_valid

            if not is_valid:
                errs = [f.message for f in final_report.incompatible]
                if blocking_order:
                    for f in final_report.ordered:
                        if f.code in (
                            "forward_step_reference",
                            "task_synth_order",
                            "acl_filter_order",
                            "company_brain_order",
                            "company_brain_skills_order",
                            "swarm_rollout_order",
                            "swarm_filter_order",
                            *_FIXABLE_ORDER_CODES,
                        ):
                            errs.append(f.message)
                if not errs:
                    errs = [str(platform_refusal)] if platform_refusal is not None else [
                        "Compatibility check failed."
                    ]
                primary_refusal = (
                    platform_refusal
                    if platform_refusal is not None and not final_report.incompatible[:-1]
                    else ActuatorRefusal(
                        errs[0],
                        code=(
                            AGENT_TASKS_PLATFORM_CODE
                            if platform_refusal is not None
                            and any(f.code == AGENT_TASKS_PLATFORM_CODE for f in final_report.incompatible)
                            and errs[0] == str(platform_refusal)
                            else "refused"
                        ),
                    )
                )
                return {
                    "ok": False,
                    "valid": False,
                    "errors": errs,
                    "warnings": warnings,
                    "summary": None,
                    "refused": refusal_record(primary_refusal),
                    "compatibility": compat_dict,
                    "readiness": ready,
                    "pipeline": pipeline_struct,
                    "suggested_order": suggested_order,
                    "stage_indices": stage_indices,
                    "source_yaml": bounded_source_yaml,
                }

            return {
                "ok": True,
                "valid": True,
                "errors": [],
                "warnings": warnings,
                "summary": {
                    "model": pipe.model if pipe is not None else pipeline_struct["model"],
                    "method": "pipeline",
                    "steps": (
                        [step.kind for step in pipe.enabled_steps()]
                        if pipe is not None
                        else [s["kind"] for s in pipeline_struct["steps"] if s.get("enabled")]
                    ),
                    "keys": sorted(parsed_yaml.keys()),
                },
                "refused": None,
                "compatibility": compat_dict,
                "readiness": ready,
                "pipeline": pipeline_struct,
                "suggested_order": suggested_order,
                "stage_indices": stage_indices,
                "source_yaml": bounded_source_yaml,
            }

        from actuator.recipes.schema import parse_recipe

        recipe = parse_recipe(parsed_yaml, source=source_label)
        compat_report = compat.check_compatibility(recipe, hardware=detect())
        compat_dict = compat_report.to_dict()
        from actuator.recipes.pipeline import validate_document

        _compiled, report = validate_document(recipe)
        if report is not None and hasattr(report, "warnings"):
            warnings.extend(str(w) for w in getattr(report, "warnings", ()))
        # How the choices go together is said once, in ``compatibility``, as the preview says it;
        # not again among the warnings, where the check writes its findings in the command line's
        # words (the order of the run's own steps among them).
        found = (getattr(report, "compatibility", None) or {}).get("findings") or []
        said = [
            text
            for finding in found
            for text in (finding.get("message"), finding.get("plain"))
            if isinstance(text, str) and text
        ]
        warnings = [w for w in warnings if not any(text in w for text in said)]
        if report is not None and not getattr(report, "ok", True):
            errs = [str(e) for e in getattr(report, "errors", ())] or ["Validation failed."]
            return {
                "ok": False,
                "valid": False,
                "errors": errs,
                "warnings": warnings,
                "summary": None,
                "refused": refusal_record(ActuatorRefusal(errs[0])),
                "compatibility": compat_dict,
                "source_yaml": bounded_source_yaml,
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
                "compatibility": compat_dict,
                "source_yaml": bounded_source_yaml,
            }
        if not compat_report.ok:
            errs = [f.message for f in compat_report.incompatible]
            return {
                "ok": False,
                "valid": False,
                "errors": errs,
                "warnings": warnings,
                "summary": None,
                "refused": refusal_record(ActuatorRefusal(errs[0])),
                "compatibility": compat_dict,
                "source_yaml": bounded_source_yaml,
            }
        raw_transform = parsed_yaml.get("transform")
        raw_kind = raw_transform.get("kind") if isinstance(raw_transform, dict) else None
        model_name = getattr(recipe, "model", None) or parsed_yaml.get("model")
        method_name = getattr(getattr(recipe, "transform", None), "kind", None) or raw_kind
        # The command line's note where this recipe trains on the processor, from the same
        # helper, said only when the check passed; PROCESSOR_NOTE is left out because the
        # page already shows it as its standing note on a computer with no graphics card.
        from actuator.cli._main import PROCESSOR_NOTE, _processor_note
        from actuator.recipes.pipeline import _compat_advisory_lines

        warnings.extend(n for n in _processor_note(recipe) if n != PROCESSOR_NOTE)
        # Findings already carried in ``compatibility`` are omitted from ``warnings`` so the UI
        # renders each advisory once (never both via compatNotes and via result.warnings).
        said: set[str] = {
            *(f.message for f in compat_report.findings),
            *_compat_advisory_lines(compat_report),
        }
        validate_recipe_compat = getattr(compat, "validate_recipe_compatibility", None)
        recipe_compat_dict: dict[str, Any] | None = None
        if callable(validate_recipe_compat):
            recipe_compat_report = validate_recipe_compat(
                recipe,
                host_kind=hardware.detect().kind,
                allow_custom_runtime=bool(
                    getattr(getattr(recipe, "export", None), "allow_custom_runtime", False)
                ),
            )
            said.update(finding.message for finding in recipe_compat_report.findings)
            recipe_compat_dict = recipe_compat_report.as_dict()
        merged_compat = _merge_compat_reports(compat_dict, recipe_compat_dict)
        shown_compat = _shown_compatibility(recipe)
        if merged_compat is not None:
            seen_messages = {
                str(item.get("message") or "")
                for item in merged_compat.get("findings", ())
                if isinstance(item, dict)
            }
            merged_findings = list(merged_compat.get("findings", ()))
            for item in shown_compat.get("findings", ()):
                msg = str(item.get("message") or "")
                if msg not in seen_messages:
                    merged_findings.append(item)
                    if msg:
                        seen_messages.add(msg)
            merged_compat = {**merged_compat, "findings": merged_findings}
            said.update(seen_messages)
        else:
            merged_compat = shown_compat
        warnings = [w for w in warnings if w not in said]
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
            "compatibility": merged_compat,
            "source_yaml": bounded_source_yaml,
        }
        return result
    except ActuatorRefusal as exc:
        return {
            "ok": False,
            "valid": False,
            "errors": [str(exc)],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(exc),
            "compatibility": None,
            "source_yaml": bounded_source_yaml,
        }
    except Exception as exc:  # noqa: BLE001
        refused = as_refusal(exc) or ActuatorRefusal(f"{type(exc).__name__}: {exc}")
        return {
            "ok": False,
            "valid": False,
            "errors": [str(refused)],
            "warnings": warnings,
            "summary": None,
            "refused": refusal_record(refused),
            "compatibility": None,
            "source_yaml": bounded_source_yaml,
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
    """Remote Hub model ids named in a train preview request (local directories and ``.gguf`` files
    excluded)."""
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
        candidate = Path(spec).expanduser()
        if (
            spec in found
            or candidate.is_dir()
            or candidate.is_file()
            or spec.lower().endswith(".gguf")
        ):
            continue
        found.append(spec)
    return found


def _is_remote_hub_dataset(body: dict[str, Any]) -> bool:
    hub = body.get("source_hub")
    if not isinstance(hub, str) or not hub.strip():
        return False
    return not hub.strip().startswith(("example:", "env:", "vf:", "harbor:", "openenv:"))


def _preview_compatibility(
    body: dict[str, Any], recipe_yaml: str | None = None
) -> dict[str, Any] | None:
    """Evaluate :func:`actuator.recipes.compat.check_compatibility` against detected local
    hardware for a ``POST /v0/train/preview`` request so Studio renders live green/yellow/red
    compatibility advisories before launch. ``None`` for agent tasks on a computer where
    Actuator does not run their containers: the readiness list says that reason alone, and a
    hardware note beside it would name a fix that does not make them run."""
    import yaml

    from actuator.harness.contracts import container_runs_refusal
    from actuator.recipes import compat, hardware
    from actuator.recipes.stages import is_pipeline_document, runs_agent_tasks
    from actuator.server.readiness import request_needs

    parsed: dict[str, Any] | None = None
    if isinstance(recipe_yaml, str) and recipe_yaml.strip():
        with suppress(yaml.YAMLError):
            loaded = yaml.safe_load(recipe_yaml)
            if isinstance(loaded, dict):
                parsed = loaded
    if container_runs_refusal() is not None and (
        request_needs(body) is not None or (parsed is not None and runs_agent_tasks(parsed))
    ):
        return None

    overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    model = body.get("model") or overrides.get("model") or (parsed or {}).get("model")
    harness = body.get("harness") or overrides.get("harness")
    coopt = body.get("coopt")
    harness_opt = body.get("harness_opt")
    guard = bool(body.get("guard"))
    quant = body.get("quant") or overrides.get("quantization")
    goal = body.get("goal")
    source_spec = body.get("source_hub") or body.get("source_path")
    reflection_model = body.get("reflection_model") or overrides.get("reflection_model")
    reflection_api_base = (
        body.get("reflection_api_base")
        or overrides.get("reflection_api_base")
        or body.get("reflection_base_url")
        or overrides.get("reflection_base_url")
    )

    target_doc: dict[str, Any]
    if parsed is not None and is_pipeline_document(parsed):
        target_doc = parsed
    elif coopt == "alternating":
        step_cfg: dict[str, Any] = {
            "schedule": "alternating",
            "harness_engine": harness_opt or "gepa",
            "guard": guard,
            "semantic_floor": True,
        }
        if harness:
            step_cfg["harness"] = harness
        if isinstance(reflection_model, str) and reflection_model.strip():
            step_cfg["reflection_model"] = reflection_model.strip()
        if isinstance(reflection_api_base, str) and reflection_api_base.strip():
            step_cfg["reflection_api_base"] = reflection_api_base.strip()
        step: dict[str, Any] = {"id": "coopt", "kind": "coopt", "config": step_cfg}
        if parsed is not None:
            step["recipe"] = parsed
        target_doc = {
            **({"model": model} if model else {}),
            **({"harness": harness} if harness else {}),
            "steps": [step],
        }
    elif harness_opt in ("gepa", "skillopt") and coopt in (None, "off"):
        step_cfg = {
            "engine": harness_opt,
            "weights_frozen": True,
            "guard": guard,
            "semantic_floor": True,
        }
        if harness:
            step_cfg["harness"] = harness
        if isinstance(reflection_model, str) and reflection_model.strip():
            step_cfg["reflection_model"] = reflection_model.strip()
        if isinstance(reflection_api_base, str) and reflection_api_base.strip():
            step_cfg["reflection_api_base"] = reflection_api_base.strip()
        target_doc = {
            **({"model": model} if model else {}),
            **({"harness": harness} if harness else {}),
            "steps": [{"id": "refine_harness", "kind": "harness_refine", "config": step_cfg}],
        }
    elif parsed is not None:
        target_doc = dict(parsed)
        if harness:
            transform = dict(target_doc.get("transform") or {})
            transform.setdefault("harness", harness)
            target_doc["transform"] = transform
            target_doc.setdefault("harness", harness)
    else:
        kind = (
            "harness_adapter"
            if harness and goal in (None, "auto", "grpo")
            else (str(goal) if isinstance(goal, str) and goal != "auto" else "sft")
        )
        transform = {"kind": kind}
        if harness:
            transform["harness"] = harness
        if isinstance(source_spec, str) and source_spec.startswith(("harbor:", "env:", "vf:")):
            transform["environment"] = source_spec
        training_sec: dict[str, Any] = {}
        if body.get("engine"):
            training_sec["engine"] = body["engine"]
        target_doc = {
            **({"model": model} if model else {}),
            **({"harness": harness} if harness else {}),
            **({"quantization": quant} if quant else {}),
            "transform": transform,
            **({"training": training_sec} if training_sec else {}),
        }

    try:
        report = compat.check_compatibility(target_doc, hardware=hardware.detect())
    except Exception:  # noqa: BLE001 - preview stays responsive even on partial drafts
        return None
    return report.to_dict()


def _request_readiness(body: dict[str, Any]) -> list[dict[str, Any]] | None:
    """What this computer still needs before the agent-harness run ``body`` asks for can start
    (:mod:`actuator.server.readiness`); ``None`` for any other run."""
    from actuator.server.readiness import readiness, request_needs

    return readiness(request_needs(body))


def _empty_preview(
    command: str,
    *,
    refused: dict[str, Any] | None = None,
    compatibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    preview: dict[str, Any] = dict.fromkeys(
        (
            "recipe",
            "settings",
            "split",
            "command",
            "out",
            "estimate",
            "refused",
            "plan",
            "compatibility",
        )
    )
    preview["command"] = command
    preview["refused"] = refused
    preview["compatibility"] = compatibility
    return preview


def _shown_compatibility(recipe: Any, *, processes: int | None = None) -> dict[str, Any]:
    """What a person is shown of how ``recipe``'s choices go together: ``{"findings": [...]}``,
    each a finding as ``CompatReport`` serializes it (its ``plain`` sentence and ``remedies``
    where the rule gives them). Checked with the run's own context (``pipeline.compat_context_for``:
    the learning-rate override, the examples' columns, the number of processes), so it says what
    the run itself would. Only what the person needs to know is listed (``CompatReport.visible``:
    choices that do not work together, ones that work less well, and the changes Actuator makes to
    the run), never a rule that is satisfied or the order of the run's own steps; and none that
    stops the run, since the run's refusal (``refused``) is what says that."""
    from actuator.recipes import pipeline
    from actuator.recipes.compat import check_recipe_compatibility

    report = check_recipe_compatibility(
        recipe, context=pipeline.compat_context_for(recipe, processes=processes)
    )
    visible = getattr(report, "visible", None)
    if visible is None:
        findings = [f for f in report.findings if f.state in ("incompatible", "degraded")]
    else:
        findings = list(visible() if callable(visible) else visible)
    return {"findings": [f.to_dict() for f in findings if not f.blocks_run]}


def _shown_preview_compatibility(
    recipe_yaml: str | None, *, processes: int | None = None
) -> dict[str, Any] | None:
    """:func:`_shown_compatibility` of the recipe a preview compiled (``None`` where it compiled
    none, or it does not read as a recipe)."""
    if not isinstance(recipe_yaml, str) or not recipe_yaml.strip():
        return None
    import yaml

    from actuator.recipes.schema import parse_recipe

    try:
        parsed_doc = yaml.safe_load(recipe_yaml)
        recipe = parse_recipe(parsed_doc, source="<preview>", processes=processes)
    except Exception:  # noqa: BLE001 - the run's own refusal says why its recipe does not parse
        return None
    return _shown_compatibility(recipe, processes=processes)


def _synthesize_agent_tasks_preview_recipe(
    body: Mapping[str, Any], display_source: str
) -> str | None:
    """Synthesize the canonical ``steps:`` YAML for an Agent Tasks ``POST /v0/train/preview``
    request (zero torch, zero network) so Studio's ``Customize blocks`` action works even on
    non-Linux, CPU-only, or pre-engine hosts where training itself is refused."""
    from actuator.server.readiness import request_needs

    if request_needs(body) is None:
        return None
    from actuator.recipes.train import _synthesize_harness_pipeline, render_recipe

    harness = str(body.get("harness") or "pi").strip() or "pi"
    raw_coopt = body.get("coopt")
    coopt = str(raw_coopt).strip().lower() if isinstance(raw_coopt, str) and raw_coopt.strip() else "off"
    if coopt not in ("off", "alternating"):
        coopt = "off"
    raw_hopt = body.get("harness_opt")
    harness_opt = raw_hopt if raw_hopt in ("gepa", "skillopt") else None
    overrides = body.get("overrides") if isinstance(body.get("overrides"), Mapping) else {}
    model = str(body.get("model") or overrides.get("model") or "Qwen/Qwen3-4B").strip() or "Qwen/Qwen3-4B"
    dataset_spec = str(body.get("source_hub") or display_source or "").strip()
    if not dataset_spec:
        return None
    raw_steps = body.get("steps") or overrides.get("budget.steps")
    steps_budget = int(raw_steps) if isinstance(raw_steps, int) and not isinstance(raw_steps, bool) and raw_steps > 0 else 100
    raw_seed = body.get("seed")
    seed_val = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else 42
    raw_lora_r = body.get("lora_r")
    lora_r = int(raw_lora_r) if isinstance(raw_lora_r, int) and not isinstance(raw_lora_r, bool) and raw_lora_r > 0 else 16
    raw_lora_alpha = body.get("lora_alpha")
    lora_alpha = int(raw_lora_alpha) if isinstance(raw_lora_alpha, int) and not isinstance(raw_lora_alpha, bool) and raw_lora_alpha > 0 else lora_r
    quant = str(body.get("quant") or body.get("quantization") or overrides.get("quantization") or "nf4").strip()
    engine_name = str(body.get("engine") or overrides.get("training.engine") or "actuator").strip()
    base_doc: dict[str, Any] = {
        "run": {"id": "preview", "seed": seed_val},
        "model": model,
        "quantization": quant,
        "lora": {"r": lora_r, "alpha": lora_alpha, "dropout": 0.0, "targets": "all-linear"},
        "transform": {"kind": "grpo", "environment": dataset_spec, "harness": harness},
        "budget": {"steps": steps_budget},
        "training": {"engine": engine_name},
    }
    try:
        pipe_doc, pipe_comments = _synthesize_harness_pipeline(
            base_doc,
            dataset_spec=dataset_spec,
            harness=harness,
            coopt=coopt,
            harness_opt=harness_opt,
            guard=bool(body.get("guard")),
            efficiency_shaping=bool(body.get("efficiency_shaping")),
            reflection_model=(
                str(body["reflection_model"]).strip()
                if isinstance(body.get("reflection_model"), str) and body["reflection_model"].strip()
                else None
            ),
            reflection_api_base=(
                str(body["reflection_api_base"]).strip()
                if isinstance(body.get("reflection_api_base"), str) and body["reflection_api_base"].strip()
                else None
            ),
            out=Path("runs") / f"{coopt if coopt == 'alternating' else (harness_opt or 'harness')}-{harness}",
        )
        return render_recipe(pipe_doc, pipe_comments, path=Path("recipe.yaml"), written=False, split=False)
    except Exception:  # noqa: BLE001 - preview synthesis is best-effort fallback
        return None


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
        from actuator.harness.contracts import container_runs_refusal
        from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE
        from actuator.server.readiness import request_needs

        is_agent_tasks = request_needs(body) is not None
        platform_reason = container_runs_refusal()
        if platform_reason is not None and is_agent_tasks:
            platform_refusal = ActuatorRefusal(
                f"{platform_reason} Nothing was written.", code=AGENT_TASKS_PLATFORM_CODE
            )
            early = _empty_preview(
                command,
                refused=refusal_record(platform_refusal),
                compatibility=None,
            )
            early["recipe"] = _synthesize_agent_tasks_preview_recipe(body, display_source)
            return command, early
        if not is_frozen_harness_opt(body):
            typed = (body.get("overrides") or {}).get("training.engine")
            named_engine = body.get("engine") or (typed if isinstance(typed, str) else None)
            missing = engine.unavailable(named_engine)
            if missing is not None:
                early = _empty_preview(
                    command,
                    refused=refusal_record(missing),
                    compatibility=_preview_compatibility(body),
                )
                early["plan"] = _no_engine_plan(named_engine)
                if is_agent_tasks:
                    early["recipe"] = _synthesize_agent_tasks_preview_recipe(body, display_source)
                return command, early
        compat_probe = _empty_preview(command, compatibility=_preview_compatibility(body))
        _apply_train_preview_compat(body, compat_probe)
        if compat_probe.get("refused") is not None:
            if is_agent_tasks and compat_probe.get("recipe") is None:
                compat_probe["recipe"] = _synthesize_agent_tasks_preview_recipe(body, display_source)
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


_RAW_COMPAT_NOTE = re.compile(r"^\[(?:DEGRADED|ORDERED|INCOMPATIBLE)\]\s*\([a-z0-9_]+\)")


def _normalize_preview_plan(plan: Any) -> dict[str, Any] | None:
    """Enforce the preview ``plan`` contract: ``steps`` is strictly ``int | None``, multi-step
    pipeline stages travel in ``pipeline_steps: list[str]``, and raw CLI compatibility advisories
    are omitted because ``preview.compatibility`` already provides structured findings."""
    if not isinstance(plan, dict):
        return None
    normalized = dict(plan)
    raw_steps = normalized.get("steps")
    raw_pipeline_steps = normalized.get("pipeline_steps")
    if isinstance(raw_steps, list):
        if not isinstance(raw_pipeline_steps, list):
            normalized["pipeline_steps"] = [str(s) for s in raw_steps if isinstance(s, str)]
        normalized["steps"] = None
    elif raw_steps is not None and (isinstance(raw_steps, bool) or not isinstance(raw_steps, int)):
        normalized["steps"] = None
    if isinstance(normalized.get("pipeline_steps"), list):
        normalized["pipeline_steps"] = [
            str(s) for s in normalized["pipeline_steps"] if isinstance(s, str)
        ]
    else:
        normalized.pop("pipeline_steps", None)
    raw_notes = normalized.get("notes")
    if isinstance(raw_notes, list):
        normalized["notes"] = [
            note
            for note in raw_notes
            if isinstance(note, str) and not _RAW_COMPAT_NOTE.match(note.strip())
        ]
    return normalized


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
    ``fp8_training``, ``quantization``, packed GGUF inputs, or 3-tier layer/engram offloading are
    active so Studio surfaces structured compatibility refusals or caveat notes pre-run."""
    from actuator.recipes.schema import is_gguf_source

    overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else {}
    quant = body.get("quant") or body.get("quantization") or overrides.get("quantization")
    qat = body.get("qat_scheme") or overrides.get("training.qat_scheme")
    qat_warmup = body.get("qat_warmup_steps")
    if qat_warmup is None:
        qat_warmup = overrides.get("training.qat_warmup_steps")
    fp8_training = body.get("fp8_training") or overrides.get("training.fp8_training")
    engine_opt = body.get("engine") or overrides.get("training.engine")
    model_opt = body.get("model") or overrides.get("model")
    gguf_file = body.get("gguf_file") or overrides.get("gguf_file")
    gguf_packed = body.get("gguf_packed")
    if gguf_packed is None:
        gguf_packed = overrides.get("training.gguf_packed")
    offload_layers = body.get("offload_layers")
    if offload_layers is None:
        offload_layers = overrides.get("training.offload_layers")
    engram_offload = body.get("engram_offload")
    if engram_offload is None:
        engram_offload = overrides.get("training.engram_offload")
    export_mode = body.get("export") or overrides.get("export_mode")
    grad_ckpt = body.get("gradient_checkpointing")
    if grad_ckpt is None:
        grad_ckpt = overrides.get("training.gradient_checkpointing")
    full_ft = body.get("full_finetuning")
    gpus_opt = body.get("gpus")
    fsdp_offload = body.get("fsdp_offload")
    is_es_full = body.get("goal") == "es" and body.get("es_lora") is not True
    lora_present: bool = not (full_ft is True or is_es_full)

    if isinstance(preview.get("recipe"), str):
        import yaml

        with suppress(yaml.YAMLError):
            compiled = yaml.safe_load(preview["recipe"])
            if isinstance(compiled, dict):
                quant = quant or compiled.get("quantization")
                gguf_file = gguf_file or compiled.get("gguf_file")
                export_mode = export_mode or compiled.get("export_mode")
                if "lora" in compiled:
                    lora_present = compiled.get("lora") is not None
                training_blk = compiled.get("training")
                if isinstance(training_blk, dict):
                    qat = qat or training_blk.get("qat_scheme")
                    if qat_warmup is None:
                        qat_warmup = training_blk.get("qat_warmup_steps")
                    fp8_training = fp8_training or training_blk.get("fp8_training")
                    engine_opt = engine_opt or training_blk.get("engine")
                    if gguf_packed is None:
                        gguf_packed = training_blk.get("gguf_packed")
                    if offload_layers is None:
                        offload_layers = training_blk.get("offload_layers")
                    if engram_offload is None:
                        engram_offload = training_blk.get("engram_offload")
                    if grad_ckpt is None:
                        grad_ckpt = training_blk.get("gradient_checkpointing")
                model_opt = model_opt or compiled.get("model")

    is_gguf = is_gguf_source(
        str(model_opt) if isinstance(model_opt, str) else None,
        str(gguf_file) if isinstance(gguf_file, str) else None,
    )
    if (
        quant is None
        and qat is None
        and qat_warmup is None
        and fp8_training is None
        and not is_gguf
        and offload_layers is None
        and engram_offload is None
        and gguf_packed is None
    ):
        return

    from actuator.recipes import compat, hardware

    gguf_file_str = str(gguf_file).strip() if isinstance(gguf_file, str) and gguf_file.strip() else None
    traits = (
        compat.inspect_model_traits(str(model_opt), allow_hub=False, gguf_file=gguf_file_str)
        if isinstance(model_opt, str) and model_opt.strip()
        else compat.ModelTraits(source="<preview>", artifact_kind="gguf" if is_gguf else "hf-16bit")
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
    if offload_layers is not None:
        train_opts["offload_layers"] = offload_layers
    if engram_offload is not None:
        train_opts["engram_offload"] = engram_offload
    if gguf_packed is not None:
        train_opts["gguf_packed"] = gguf_packed
    if export_mode is not None:
        train_opts["export_mode"] = export_mode
    if grad_ckpt is not None:
        train_opts["gradient_checkpointing"] = grad_ckpt
    if lora_present is not None:
        train_opts["lora"] = lora_present
    if gpus_opt is not None:
        train_opts["gpus"] = gpus_opt
    if fsdp_offload is not None:
        train_opts["fsdp_offload"] = fsdp_offload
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


def _attach_tiered_estimate(parsed_doc: dict[str, Any], preview: dict[str, Any]) -> None:
    """Attach 3-tier memory fit breakdown (``host_ram_bytes``, ``ssd_mmap_bytes``,
    ``resident_layers``, ``offloaded_layers``) to ``preview['estimate']`` when available."""
    estimate_obj = preview.get("estimate")
    if not isinstance(estimate_obj, dict):
        return
    from actuator.recipes import memory

    with suppress(Exception):
        _, est, _ = memory._estimated(parsed_doc)
        estimate_obj["host_ram_bytes"] = int(est.host_ram_bytes)
        estimate_obj["ssd_mmap_bytes"] = int(est.ssd_mmap_bytes)
        estimate_obj["resident_layers"] = int(est.resident_layers)
        estimate_obj["offloaded_layers"] = int(est.offloaded_layers)


def _sanitize_preview_source_text(
    value: str,
    *,
    source: str,
    folder: Path,
    display_source: str,
) -> str:
    """Replace temporary preview paths with ``display_source`` without leaving symlink prefixes."""
    src_path = Path(source)
    resolved_src = src_path.resolve()
    resolved_folder = folder.resolve()
    cleaned = value
    for raw_src in sorted(
        dict.fromkeys((str(resolved_src), str(src_path))),
        key=len,
        reverse=True,
    ):
        if raw_src:
            cleaned = cleaned.replace(raw_src, display_source)
    for root_dir in sorted(
        dict.fromkeys((str(resolved_folder), str(folder))),
        key=len,
        reverse=True,
    ):
        if root_dir:
            cleaned = cleaned.replace(root_dir + os.sep, "")
            cleaned = cleaned.replace(root_dir, display_source)
    return cleaned


def _sanitize_preview_refusal(
    refused: dict[str, Any],
    *,
    source: str,
    folder: Path,
    display_source: str,
) -> dict[str, Any]:
    """Rewrite temporary ``source_text`` paths inside a preview refusal record."""
    cleaned = dict(refused)
    for field in ("message", "plain"):
        if isinstance(cleaned.get(field), str):
            cleaned[field] = _sanitize_preview_source_text(
                cleaned[field],
                source=source,
                folder=folder,
                display_source=display_source,
            )
    if isinstance(cleaned.get("facts"), dict):
        cleaned["facts"] = {
            k: (
                _sanitize_preview_source_text(
                    v,
                    source=source,
                    folder=folder,
                    display_source=display_source,
                )
                if isinstance(v, str)
                else v
            )
            for k, v in cleaned["facts"].items()
        }
    return cleaned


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
            (
                "recipe",
                "settings",
                "split",
                "command",
                "out",
                "estimate",
                "refused",
                "plan",
                "compatibility",
            )
        )
        argv = [*COMMANDS["train"], source, *flags, "--dry-run", "--json", "--out", out_dir]
        parsed_args = parse_argv(argv)
        missing = None
        named_engine = None
        if not is_frozen_harness_opt(body):
            typed = (body.get("overrides") or {}).get("training.engine")
            named_engine = body.get("engine") or (typed if isinstance(typed, str) else None)
            missing = engine.unavailable(named_engine)

        # The dry run needs no engine (it loads no model), so every refusal it makes and every
        # finding on how the choices go together is known before the engine is installed.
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
        plan = _normalize_preview_plan(preview.get("plan"))
        if plan is not None:
            plan.pop("compatibility", None)
            preview["plan"] = plan
        gpus = body.get("gpus")
        shown_compat = _shown_preview_compatibility(
            preview.get("recipe"), processes=gpus if isinstance(gpus, int) else None
        )
        from actuator.server.readiness import request_needs

        is_agent_tasks = request_needs(body) is not None
        if isinstance(preview.get("recipe"), str):
            recipe_yaml = preview["recipe"]
            resolved_folder = folder.resolve()
            for root_dir in dict.fromkeys((resolved_folder, folder)):
                recipe_yaml = recipe_yaml.replace(
                    str(root_dir / "out" / "data" / "train.jsonl"), display_source
                )
            for root_dir in dict.fromkeys((resolved_folder, folder)):
                recipe_yaml = recipe_yaml.replace(str(root_dir) + os.sep, "")
            preview["recipe"] = recipe_yaml
        if is_agent_tasks and preview.get("recipe") is None:
            preview["recipe"] = _synthesize_agent_tasks_preview_recipe(body, display_source)

        if missing is not None:
            refused = preview["refused"]
            if refused is None or refused.get("code") == "engine_missing":
                refused = refusal_record(missing)
            check_compat_dict = _preview_compatibility(body)
            compat_merged = _merge_compat_reports(check_compat_dict, shown_compat)
            kept_agent_recipe = preview.get("recipe") if is_agent_tasks else None
            preview.update(
                recipe=kept_agent_recipe,
                settings=None,
                estimate=None,
                refused=refused,
                plan=_no_engine_plan(named_engine),
                command=_build_cli_command(display_source, flags),
                compatibility=compat_merged,
                out=None,
            )
            return preview
        if plan and plan.get("engine_installed") is False and preview["refused"] is None:
            # The plan's engine (its recipe's) is not installed: Start is refused, with the add-on.
            which = plan["engine"]
            missing = (
                engine.refusal(None) if which == "trl" else engine.unavailable(which)
            ) or engine.refusal(which)
            preview["refused"] = refusal_record(missing)

        _apply_train_preview_compat(body, preview)
        if text is not None and isinstance(preview.get("refused"), dict):
            preview["refused"] = _sanitize_preview_refusal(
                preview["refused"],
                source=source,
                folder=folder,
                display_source=display_source,
            )

        # Rewrite temporary preview paths in YAML so users get a clean runnable recipe.
        # Replace the resolved folder before the raw folder so symlinked temp roots (e.g. macOS
        # /var/folders -> /private/var/folders) never leave a partial "/private" prefix behind.
        if isinstance(preview.get("recipe"), str):
            recipe_yaml = preview["recipe"]
            resolved_folder = folder.resolve()
            for root_dir in dict.fromkeys((resolved_folder, folder)):
                recipe_yaml = recipe_yaml.replace(
                    str(root_dir / "out" / "data" / "train.jsonl"), display_source
                )
            for root_dir in dict.fromkeys((resolved_folder, folder)):
                recipe_yaml = recipe_yaml.replace(str(root_dir) + os.sep, "")
            preview["recipe"] = recipe_yaml
        recipe_compat_dict: dict[str, Any] | None = None
        if isinstance(preview.get("recipe"), str):
            import yaml

            from actuator.recipes import compat, hardware
            from actuator.recipes.stages import is_pipeline_document as is_steps_pipeline_document

            try:
                parsed_doc = yaml.safe_load(preview["recipe"])
            except yaml.YAMLError:
                parsed_doc = None
            if isinstance(parsed_doc, dict) and not is_steps_pipeline_document(parsed_doc):
                _attach_tiered_estimate(parsed_doc, preview)
                validate_recipe_compat = getattr(compat, "validate_recipe_compatibility", None)
                if callable(validate_recipe_compat):
                    compat_report = validate_recipe_compat(
                        parsed_doc,
                        host_kind=hardware.detect().kind,
                        allow_custom_runtime=bool(
                            (parsed_doc.get("export") or {}).get("allow_custom_runtime", False)
                            if isinstance(parsed_doc.get("export"), dict)
                            else False
                        ),
                    )
                    recipe_compat_dict = compat_report.as_dict()
                    said = {finding.message for finding in compat_report.findings}
                    plan = preview.get("plan")
                    if isinstance(plan, dict) and isinstance(plan.get("notes"), list):
                        plan["notes"] = [note for note in plan["notes"] if note not in said]
                    if compat_report.blocking and preview["refused"] is None:
                        try:
                            compat_report.raise_if_blocked()
                        except ActuatorRefusal as exc:
                            preview["refused"] = refusal_record(exc)
        check_compat_dict = _preview_compatibility(body, preview.get("recipe"))
        merged_preview_compat = _merge_compat_reports(check_compat_dict, recipe_compat_dict)
        if shown_compat and shown_compat.get("findings"):
            if merged_preview_compat is None:
                merged_preview_compat = shown_compat
            else:
                seen_msg = {
                    str(item.get("message") or "")
                    for item in merged_preview_compat.get("findings", ())
                    if isinstance(item, dict)
                }
                extra_findings = list(merged_preview_compat.get("findings", ()))
                for item in shown_compat.get("findings", ()):
                    if not isinstance(item, dict):
                        continue
                    msg = str(item.get("message") or "")
                    if msg not in seen_msg:
                        extra_findings.append(item)
                        if msg:
                            seen_msg.add(msg)
                merged_preview_compat = {**merged_preview_compat, "findings": extra_findings}
        preview["compatibility"] = merged_preview_compat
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
    except Exception:  # noqa: BLE001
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


def _env_data_preview(spec: str, *, targets: list[str], n: int = 5) -> dict[str, Any]:
    """Preview tasks from a built-in environment (``env:*``) without contacting Hugging Face Hub."""
    from actuator.probes.envs import load_environment

    env = load_environment(spec)
    tasks = list(env.tasks())
    sample: list[dict[str, Any]] = []
    has_answer = any(task.answer is not None for task in tasks[:n])
    has_task_id = any(bool(task.task_id) for task in tasks[:n])
    for task in tasks[:n]:
        if isinstance(task.prompt, str):
            prompt_text = task.prompt
        else:
            prompt_text = "\n".join(
                str(msg.get("content", ""))
                for msg in task.prompt
                if isinstance(msg, dict) and msg.get("content")
            )
        row: dict[str, Any] = {"prompt": prompt_text}
        if has_answer:
            row["answer"] = task.answer
        if has_task_id:
            row["task_id"] = task.task_id
        sample.append(row)
    cols = ["prompt"]
    if has_answer:
        cols.append("answer")
    if has_task_id:
        cols.append("task_id")
    ans = {
        "shape": "tasks",
        "methods": ["grpo", "es"],
        "columns": cols,
        "rows": len(tasks),
        "sample": sample,
        "read": {"prompt": "prompt"},
        "unused_columns": [col for col in cols if col != "prompt"],
        "images": 0,
        "targets": targets,
    }
    return json.loads(json.dumps(ans, default=str))


def _present_environments() -> list[dict[str, Any]]:
    """Built-in environment metadata formatted for Studio UI display (clean titles & descriptions)."""
    from actuator.probes.envs import list_environments

    out: list[dict[str, Any]] = []
    for item in list_environments():
        entry = dict(item)
        name = str(entry.get("name") or "")
        title = str(entry.get("title") or name)
        if title == name and ("-" in title or "_" in title or title.islower()):
            entry["title"] = " ".join(part.capitalize() for part in re.split(r"[-_]+", title) if part)
        desc = entry.get("description")
        if isinstance(desc, str) and "`" in desc:
            entry["description"] = desc.replace("`", "")
        out.append(entry)
    return out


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
        source_raw = str(body["source"]).strip()
        if source_raw.startswith("env:"):
            return _env_data_preview(source_raw, targets=list(TARGETS))
        if source_raw.startswith(("vf:", "harbor:")):
            return {
                "shape": "tasks",
                "methods": ["grpo", "es"],
                "columns": [],
                "rows": 0,
                "sample": [],
                "read": {},
                "unused_columns": [],
                "images": 0,
                "targets": list(TARGETS),
            }
        from actuator.recipes.train import _example

        # A shipped example (``example:<name>``) is read from its file, as ``actuator train`` reads it.
        return _read(_example(source_raw))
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
    """The name a download is saved under: for a verified harness ``bundle`` or ``harness_patch``,
    deterministic ``<job_id>-bundle`` or ``<job_id>-harness-patch``; for an export, its project,
    the run it was made from, and its form (a GGUF file's type), ``Support-Bot-run-3-adapter``;
    every character but letters, digits, ``.``, ``_`` and ``-`` replaced
    (:func:`_sanitize_filename`)."""
    if job.get("kind") != "export":
        art_kind = str(job.get("artifact_kind") or "bundle").strip().lower()
        suffix = "harness-patch" if art_kind == "harness_patch" else "bundle"
        raw_id = str(job.get("id") or "actuator").replace("/", "_").replace("\\", "_")
        return _sanitize_filename(f"{raw_id}-{suffix}")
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


def _ship_gate_blocks_export(report: Path) -> bool:
    """Return True when ``<report>/receipt.json`` records a blocking ship-gate or blocked export."""
    from actuator.server.exports import ship_gate_blocks_export

    return ship_gate_blocks_export(report)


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
    enable_mcp: bool = False,
    chat_manager: ChatSessionManager | None = None,
    addon_manager: AddonManager | None = None,
) -> Any:
    """Create the FastAPI ASGI application for Actuator."""
    _require_server_deps()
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
    thread_store = ChatThreadStore(store.root)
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
        schemas = schema["components"].setdefault("schemas", {})
        schemas.update(
            {
                "PipelineReceipt": {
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
                },
                "CompatFinding": {
                    "type": "object",
                    "required": ["code", "message", "remedy"],
                    "properties": {
                        "level": {"type": "string", "enum": ["incompatible", "ordered", "degraded", "compatible"]},
                        "state": {"type": "string", "enum": ["incompatible", "ordered", "degraded", "compatible"]},
                        "code": {"type": "string"},
                        "block_a": {"type": "string"},
                        "block_b": {"type": "string"},
                        "stage_ids": {"type": "array", "items": {"type": "string"}},
                        "blocks": {"type": "array", "items": {"type": "string"}},
                        "message": {"type": "string"},
                        "remedy": {"type": "string"},
                        "overridable": {"type": "boolean"},
                        "blocking": {"type": "boolean"},
                        "spec_label": {"type": "string"},
                    },
                },
                "CompatReport": {
                    "type": "object",
                    "required": ["ok", "findings"],
                    "properties": {
                        "ok": {"type": "boolean"},
                        "state": {"type": "string", "enum": ["incompatible", "ordered", "degraded", "compatible"]},
                        "counts": {
                            "type": "object",
                            "properties": {
                                "incompatible": {"type": "integer"},
                                "ordered": {"type": "integer"},
                                "degraded": {"type": "integer"},
                                "compatible": {"type": "integer"},
                            },
                        },
                        "canonical_order": {"type": "array", "items": {"type": "string"}},
                        "findings": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/CompatFinding"},
                        },
                        "blocking": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/CompatFinding"},
                        },
                        "warnings": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/CompatFinding"},
                        },
                    },
                },
                "PipelineStep": {
                    "type": "object",
                    "required": ["step_id", "kind", "status"],
                    "properties": {
                        "step_id": {"type": "string"},
                        "kind": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "ok", "running", "skipped", "failed", "stopped"],
                        },
                        "artifact_kind": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "artifact_path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "receipt_path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "metrics": {"type": "object"},
                        "elapsed_s": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        "error": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
                "HarnessVerdict": {
                    "type": "object",
                    "properties": {
                        "primary_metric": {"type": "string"},
                        "k_attempts": {"type": "integer"},
                        "n_test": {"type": "integer"},
                        "unique_task_ids": {"type": "integer"},
                        "infra_errors": {"type": "integer"},
                        "base_avg_at_k": {"type": "number"},
                        "candidate_avg_at_k": {"type": "number"},
                        "delta_avg_at_k": {"type": "number"},
                        "ci_95_low": {"type": "number"},
                        "ci_95_high": {"type": "number"},
                        "p_value": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        "verdict": {"type": "string", "enum": ["improved", "regressed", "indeterminate", "tied"]},
                        "descriptive_metrics": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "efficiency": {"type": "object"},
                        "effort_frontier": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "sanity": {"type": "object"},
                        "split_digests": {"type": "object", "additionalProperties": {"type": "string"}},
                        "test_reads": {"type": "integer"},
                        "attribution": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "trained_reasoning": {
                            "anyOf": [{"$ref": "#/components/schemas/TrainedReasoning"}, {"type": "null"}]
                        },
                        "evaluated_reasoning": {
                            "anyOf": [{"$ref": "#/components/schemas/TrainedReasoning"}, {"type": "null"}]
                        },
                        "reasoning_warning": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
                "TrainedReasoning": {
                    "type": "object",
                    "description": (
                        "A reasoning setting (an adapter's trained one, or the one a verdict was judged "
                        "at): an effort level, thinking on or off, both, or nulls where none was "
                        "recorded; `mixed` lists each setting a combined adapter's parts were trained "
                        "at, where they differ. Absent on older runs."
                    ),
                    "properties": {
                        "effort": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "thinking": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                        "mixed": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "effort": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                    "thinking": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                                },
                            },
                        },
                    },
                },
                "ReadinessItem": {
                    "type": "object",
                    "description": "One piece this computer still needs before an agent-harness run can start.",
                    "required": ["code", "plain", "detail", "addon", "field"],
                    "properties": {
                        "code": {"type": "string"},
                        "plain": {"type": "string"},
                        "detail": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "addon": {"anyOf": [{"$ref": "#/components/schemas/AddonId"}, {"type": "null"}]},
                        "field": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
                "HarnessArtifact": {
                    "type": "object",
                    "required": ["kind", "path", "has_adapter", "has_harness_patch", "has_verdict", "changed_files", "diff_text"],
                    "properties": {
                        "kind": {"type": "string", "enum": ["harness_patch", "bundle"]},
                        "path": {"type": "string"},
                        "size_bytes": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "has_adapter": {"type": "boolean"},
                        "has_harness_patch": {"type": "boolean"},
                        "has_verdict": {"type": "boolean"},
                        "acl_scope": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "bundle_sha256": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "changed_files": {"type": "array", "items": {"type": "string"}},
                        "files": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["path", "size_bytes", "sha256"],
                                "properties": {
                                    "path": {"type": "string"},
                                    "size_bytes": {"type": "integer"},
                                    "sha256": {"type": "string"},
                                },
                            },
                        },
                        "diff_text": {"type": "string"},
                        "engine": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "dev_score_before": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        "dev_score_after": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        "trained_reasoning": {
                            "anyOf": [{"$ref": "#/components/schemas/TrainedReasoning"}, {"type": "null"}]
                        },
                        "reasoning_warning": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "verified": {"type": "boolean"},
                        "archive_sealed": {"type": "boolean"},
                        "integrity_problems": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "ValidateResponse": {
                    "type": "object",
                    "required": ["ok", "errors", "warnings"],
                    "properties": {
                        "ok": {"type": "boolean"},
                        "valid": {"type": "boolean"},
                        "errors": {"type": "array", "items": {"type": "string"}},
                        "warnings": {"type": "array", "items": {"type": "string"}},
                        "summary": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "refused": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "compatibility": {
                            "anyOf": [{"$ref": "#/components/schemas/CompatReport"}, {"type": "null"}]
                        },
                        "readiness": {
                            "anyOf": [
                                {"type": "array", "items": {"$ref": "#/components/schemas/ReadinessItem"}},
                                {"type": "null"},
                            ]
                        },
                        "pipeline": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "suggested_order": {
                            "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
                        },
                        "stage_indices": {
                            "anyOf": [
                                {"type": "object", "additionalProperties": {"type": "integer"}},
                                {"type": "null"},
                            ]
                        },
                        "source_yaml": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "compat_state": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "issues": {"anyOf": [{"type": "array", "items": {"type": "object"}}, {"type": "null"}]},
                        "stages": {"anyOf": [{"type": "array", "items": {"type": "object"}}, {"type": "null"}]},
                    },
                },
                "ArtifactKind": {
                    "type": "string",
                    "enum": ["model", "harness_patch", "bundle"],
                },
                "TrainHarnessOptions": {
                    "type": "object",
                    "properties": {
                        "harness": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "coopt": {"type": "string", "enum": ["off", "alternating"], "default": "off"},
                        "harness_opt": {"anyOf": [{"type": "string", "enum": ["gepa", "skillopt"]}, {"type": "null"}]},
                        "guard": {"type": "boolean", "default": False},
                        "reflection_model": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "reflection_api_base": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
                "AddonId": {
                    "type": "string",
                    "enum": [
                        "engine",
                        "documents",
                        "merge",
                        "heretic",
                        "vllm-export",
                        "vllm",
                        "speculative",
                        "unsloth",
                        "rl",
                        "science",
                        "harbor",
                        "safeagents",
                        "optimize",
                        "harness",
                        "track",
                    ],
                },
            }
        )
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
    app.state.port = port
    app.state.cookie_name = cookie_name
    app.state.allow_remote = allow_remote
    app.state.enable_mcp = bool(enable_mcp)
    app.state.chat = chat
    app.state.addons = addons
    app.state.stopping = stopping
    app.state.open_file = None
    app.state.info_file = None

    from actuator.server.mcp import create_mcp_router, mcp_client_setup
    from actuator.server.settings import mcp_allowed

    app.include_router(
        create_mcp_router(
            lambda: app,
            get_bearer_token=lambda: app.state.token,
            is_enabled=lambda: bool(app.state.enable_mcp or mcp_allowed()),
            allow_remote=lambda: bool(app.state.allow_remote),
        )
    )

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
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, DELETE, OPTIONS"
            response.headers["Vary"] = "Origin"
        return response

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Any) -> Response:
        # Embedded /mcp enforces its own stricter fail-closed security (loopback peer IP,
        # Host, Origin, Bearer-only auth, disabled -> 404, no permissive CORS).
        if request.url.path == "/mcp":
            try:
                return await call_next(request)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                return _finite_response(
                    _error("defect", f"{type(exc).__name__}: {exc}"),
                    status_code=500,
                )

        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        hostname: str | None = None
        if host:
            try:
                parsed_host = urlsplit(f"//{host}")
                hostname = parsed_host.hostname
                _ = parsed_host.port
            except ValueError:
                hostname = None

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
        they arrive. ``agent_tasks`` says why this operating system cannot run agent-task
        containers at all, or ``null`` on Linux; ``agent_tasks_runtime`` adds whether Docker 28 or
        newer is currently installed and reachable (``null`` when ready)."""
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
        "allow_abliteration", "allow_vocab_trim", "allow_mcp"}``, each ``{"value", "saved",
        "set_by", "missing", "pending"}``. ``value`` is what this server uses now (downloads off;
        where downloaded models are kept; where projects and runs are kept; whether refusal
        removal is unlocked; whether vocabulary trimming is unlocked; whether AI coding assistants
        on this computer may use it through ``POST /mcp``). ``saved`` is the person's choice,
        ``null`` for the default. ``set_by`` names what decided it where the server was started
        (``HF_HUB_OFFLINE``, ``TRANSFORMERS_OFFLINE``, ``HF_HUB_CACHE``,
        ``HUGGINGFACE_HUB_CACHE``, ``HF_HOME``, ``ACTUATOR_HOME``, ``--root``,
        ``ACTUATOR_ALLOW_ABLITERATION``, ``ACTUATOR_ALLOW_VOCAB_TRIM``, or
        ``ACTUATOR_ALLOW_MCP``), so the saved choice is not read; ``null`` otherwise. ``missing``:
        the saved folder was not there when the server started, so the default is in use.
        ``pending``: the saved choice takes effect when the server starts again (always ``false``
        for ``allow_abliteration``, ``allow_vocab_trim``, and ``allow_mcp``, which take effect
        immediately). A server started with ``--mcp`` has ``allow_mcp`` on, ``set_by`` ``--mcp``,
        for as long as it runs. Nothing in a folder is ever moved, copied or deleted."""
        from actuator.server import settings

        return _finite_response(
            await asyncio.to_thread(settings.state, store.root, flags=_setting_flags())
        )

    def _setting_flags() -> dict[str, str]:
        """The settings a flag this server was started with decides."""
        return {"allow_mcp": "--mcp"} if app.state.enable_mcp else {}

    async def _save_settings(request: Request) -> Response:
        from actuator.server import settings

        body = await _json_object(request)
        updated = await asyncio.to_thread(
            lambda: settings.save(body, store.root, flags=_setting_flags())
        )
        if "allow_abliteration" in body:
            store.events.publish("addons.changed", {})
        return _finite_response(updated)

    @app.post("/v0/settings", tags=["System"], response_model=None)
    async def post_settings(request: Request):
        """Save settings: any of ``offline`` (true or false), ``allow_abliteration`` (true or
        false, takes effect immediately without a restart), ``allow_vocab_trim`` (true or false,
        takes effect immediately without a restart), ``allow_mcp`` (true or false, takes effect
        immediately without a restart), ``models_folder`` and ``runs_folder`` (a folder's whole
        path), ``null`` for the default. Answers as ``GET /v0/settings``. Refused for a setting
        ``set_by`` decides, and for a folder that is not there, is not a folder, cannot be written
        in, or (for projects) already holds files that are not Actuator's."""
        return await _save_settings(request)

    @app.patch("/v0/settings", tags=["System"], response_model=None)
    async def patch_settings(request: Request):
        """Update settings partially (same contract as ``POST /v0/settings``)."""
        return await _save_settings(request)

    @app.get("/v0/mcp/config", tags=["System"], response_model=None)
    async def get_mcp_config():
        """Whether AI coding assistants on this computer may use this server, and how one is
        connected: ``{"enabled", "set_by", "setup": {"command", "claude_code", "codex"}}``.
        ``enabled`` is ``POST /mcp`` answering now (Settings ``allow_mcp``, or ``--mcp``); ``set_by``
        as ``GET /v0/settings`` gives it for ``allow_mcp``. ``setup.command`` is the program an
        assistant runs, this environment's own ``actuator mcp`` by its whole path, which finds the
        running server by itself; ``claude_code`` and ``codex`` are each assistant's own command
        that adds it. Nothing here holds the server's key or port, so the line keeps working when
        the server starts again on another port with another key."""
        from actuator.server import settings

        shown = await asyncio.to_thread(settings.state, store.root, flags=_setting_flags())
        return _finite_response(
            {
                "enabled": bool(shown["allow_mcp"]["value"]),
                "set_by": shown["allow_mcp"]["set_by"],
                "setup": mcp_client_setup(),
            }
        )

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
            except Exception:  # noqa: BLE001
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

    @app.post("/v0/env/check", tags=["Recipes"], response_model=None)
    async def post_env_check(request: Request):
        """Check an environment's checker before any training, as ``actuator env check`` does:
        the body is ``{"environment", "max_tasks"}`` (``environment`` a built-in ``env:NAME``,
        ``vf:NAME``, ``harbor:DATASET`` or ``openenv:ADDRESS``; ``max_tasks`` how many of its tasks
        to try, 8 when not given, at most 128). Its checker scores the tasks' reference answers,
        empty and placeholder answers, and answers that cheat (reading the checker's files, faking
        its test tools, writing their own score; not tried on an environment that runs on its own
        server). Answers ``{"env_name", "status", "passed", "controls", "findings", "leakage"}``:
        ``status`` ``Checked`` (every check passed), ``VectorExposed`` (a check failed: a
        reference answer did not get full marks, or an answer that should earn nothing earned
        points or made the checker raise), or ``NotApplicable`` (some checks could not be made);
        ``controls`` each check by name (``oracle``, ``empty``, ``anti_cheat``, ``leakage``) as
        ``{"name", "status", "reason", "details"}``, ``status`` ``Passed``, ``Failed`` or
        ``NotApplicable``, ``details`` the tasks it failed on (``failures``) and the ones whose
        checker raised (``errors``). An environment that cannot be loaded or reached is refused
        with the reason."""
        body = await _json_object(request)
        raw_env = body.get("environment")
        if not isinstance(raw_env, str) or not raw_env.strip():
            raise ActuatorRefusal(
                "give environment, such as env:math-verify, vf:<name>, harbor:<dataset>, "
                "or openenv:<url>"
            )
        env_spec = raw_env.strip()
        raw_max_tasks = body.get("max_tasks", 8)
        if raw_max_tasks is None:
            max_tasks = 8
        elif isinstance(raw_max_tasks, bool) or not isinstance(raw_max_tasks, int) or raw_max_tasks < 1:
            raise ActuatorRefusal("max_tasks must be a positive integer")
        else:
            max_tasks = min(raw_max_tasks, 128)

        def _check() -> dict[str, Any]:
            from actuator.probes.envs import load_environment
            from actuator.probes.integrity import run_env_integrity_check

            env = load_environment(env_spec)
            try:
                report = run_env_integrity_check(env, max_tasks=max_tasks)
            finally:
                close_fn = getattr(env, "close", None)
                if callable(close_fn):
                    with suppress(Exception):
                        close_fn()
            return report.to_dict()

        return _finite_response(await asyncio.to_thread(_check))

    @app.get("/v0/pipeline/blocks", tags=["Recipes"], response_model=None)
    def get_pipeline_blocks():
        """Executable modular ``steps:`` pipeline blocks and stage groups, computed dynamically
        from ``actuator.recipes.stages.EXECUTABLE_BLOCK_KINDS`` (excluding standalone-only CLI
        blocks ``eval_heldout``, ``merge_base``, and ``mergekit``). Returns ``{"blocks": [...],
        "stages": [...]}`` where each block describes its ``kind``, plain ``label`` and
        ``description``, ``stage_index`` and ``stage_label``, ``allowed_config_keys``,
        ``default_config``, ``requires_recipe``, ``requires_expert_abliteration``,
        ``requires_linux_docker``, ``requires_cuda_gpus``, ``inputs_hint``, and ``outputs_hint``."""
        return _finite_response(_pipeline_blocks_payload())

    @app.post("/v0/validate", tags=["Recipes"], response_model=None)
    async def post_validate(request: Request):
        """Validate a single-stage training recipe, a linear ``stages:`` ``PipelineRecipe``, or a
        multi-step ``steps:`` pipeline YAML in-process, given as exactly one of ``source_text``,
        ``source_path`` or ``recipe`` (a catalog id, as a ``pipeline`` job takes it). For a linear
        ``PipelineRecipe`` (top-level ``stages``), returns ``{"ok", "valid", "errors", "warnings",
        "compat_state", "issues", "stages", "summary", "refused", "readiness"}`` when compatible,
        and refuses with HTTP 400 and a structured ``refusal`` record when incompatible or
        malformed. A request that also gives any of ``model``, ``data`` or ``eval_data`` is
        checked as ``actuator run`` checks it before it starts: with those overrides (``data`` as
        the calibration rows; ``example:<name>`` read as the built-in example file), a Hugging
        Face model id allowed, and the rows a stage needs required. Pass optional boolean
        ``export_anyway`` (``true``) to validate a pipeline whose input is a held-back training
        run (matching ``--export-anyway``). For single-stage and ``steps:`` pipelines, returns
        ``{"ok", "valid", "errors", "warnings", "summary", "refused", "compatibility",
        "readiness", "pipeline", "suggested_order", "stage_indices", "source_yaml"}``:
        ``compatibility`` reports
        block, ordering, and hardware compatibility (including structured ``ordered`` findings for
        forward ``from_step`` references and placeholder inversions, plus platform findings on
        non-Linux hosts); ``readiness`` is populated even when compatibility or platform checks
        refuse, checking agent-task containers or offline reflection credentials; ``pipeline`` is
        the parsed structured ``steps:`` object (preserving ``step.recipe``, ``step.inputs``,
        ``run``, and ``report``); ``suggested_order`` is a topological step-id ordering when
        reordering fixes an order issue (``null`` when already ordered or cyclic);
        ``stage_indices`` maps each step id to its canonical stage number; and ``source_yaml``
        returns the bounded raw YAML text (<= 128 KiB) strictly when validating a built-in catalog
        recipe mapping (``null`` for any path outside the recipe catalog or non-mapping file).
        Optional ``reflection_model`` and ``reflection_api_base`` are
        checked as a ``recipe`` job would run them (``actuator run --reflection-model``)."""
        body = await _json_object(request)
        result = await asyncio.to_thread(_validate_in_process, body)
        return _finite_response(result)

    @app.get("/v0/recipes", tags=["Recipes"], response_model=None)
    def get_recipes():
        """The named recipes ``train`` takes by ``mode`` and ``recipe``, each recipe key with its
        flag, and ``catalog``: the recipe catalog's entries (``actuator recipes``), each with
        ``path``, the recipe file on this server a ``recipe`` job runs as ``source_path`` (``null``
        where its file is missing), ``available`` (whether this computer's hardware can run it),
        ``hardware_note`` (plain reason when unavailable, else ``null``), ``preset`` (for an
        agent-harness pipeline Setup's Agent Tasks form can express, the train request fields that
        choose what the recipe chooses — ``harness``, ``source_hub``, ``harness_opt``, ``coopt``,
        ``guard``, ``reflection_model``, ``model`` — and ``exact``, whether those fields run the
        same pipeline as the recipe, else ``null``), ``stages`` for linear ``stages:`` recipes
        (``[{"kind", "config"}]``), and ``steps`` for modular ``steps:`` recipes
        (``{"model", "harness", "harness_versions", "acl_scope", "deliver", "steps"}``);
        ``catalog`` is ``null`` when this install's catalog cannot be read."""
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
            defaults = _catalog_defaults(path)
            shown = {
                **entry,
                **defaults,
                "path": path,
                "available": available,
                "hardware_note": hardware_note,
                "preset": _harness_preset(path),
            }
            stages = _catalog_stages(path)
            if stages is not None:
                shown["stages"] = stages
            steps_doc = _catalog_steps(path)
            if steps_doc is not None:
                shown["steps"] = steps_doc
            catalog.append(shown)
        listed["catalog"] = catalog
        return _finite_response(listed)

    @app.post("/v0/describe/draft", tags=["Recipes"], response_model=None)
    async def post_describe_draft(request: Request):
        """Draft, validate, and (if needed) repair an editable Actuator YAML recipe from a
        plain-English goal, seed examples, success criteria, and data preference. Never downloads
        weights, generates rows, or starts training automatically."""
        body = await _json_object(request)
        drafted = await asyncio.to_thread(draft_vibe_recipe, body)
        return _finite_response(drafted)

    @app.post("/v0/describe/templates", tags=["Recipes"], status_code=201, response_model=None)
    async def post_describe_template(request: Request):
        """Save an approved YAML recipe template strictly inside the server's templates folder."""
        body = await _json_object(request)
        name = body.get("name")
        recipe_yaml = body.get("recipe_yaml")
        saved = await asyncio.to_thread(save_template_yaml, store.root, str(name or ""), str(recipe_yaml or ""))
        return _finite_response(saved, status_code=201)

    # ------------------------------------------------------------------ corpus builder & trace pull
    @app.post("/v0/corpus/vibe-draft", tags=["Data"], response_model=None)
    async def post_corpus_vibe_draft(request: Request):
        """Draft a validated ``ConceptDataSpec`` YAML and zero-token deterministic plan from a
        topic, optional multi-turn refinement chat, and seed examples."""
        body = await _json_object(request)
        drafted = await asyncio.to_thread(draft_vibe_corpus, body)
        return _finite_response(drafted)

    @app.post("/v0/corpus/preview", tags=["Data"], response_model=None)
    async def post_corpus_preview(request: Request):
        """Validate ``spec_yaml`` and generate 1..10 preview rows via ``preview_concept_dataset``
        without writing any files to disk."""
        body = await _json_object(request)
        previewed = await asyncio.to_thread(preview_vibe_corpus, body)
        return _finite_response(previewed)

    @app.post("/v0/corpus/build", tags=["Data"], status_code=201, response_model=None)
    async def post_corpus_build(request: Request):
        """Validate ``spec_yaml`` and start an isolated ``corpus-build`` job writing
        ``corpus/train.jsonl`` and ``corpus/heldout.jsonl`` into the job directory."""
        body = await _json_object(request)
        spec_yaml = body.get("spec_yaml")
        spec, canonical = await asyncio.to_thread(validate_concept_spec_yaml, str(spec_yaml or ""))
        job_body: dict[str, Any] = {
            "kind": "corpus-build",
            "spec_yaml": canonical,
            "name": str(body.get("name") or spec.name),
        }
        if body.get("project") is not None:
            job_body["project"] = body.get("project")
        if body.get("out") is not None:
            job_body["out"] = body.get("out")
        created = await asyncio.to_thread(store.create, job_body)
        return _finite_response(_shown_job(created), status_code=201)

    @app.post("/v0/corpus/pull", tags=["Data"], status_code=201, response_model=None)
    async def post_corpus_pull(request: Request):
        """Strip all credentials BEFORE job creation, hand them to the worker exclusively via an
        ephemeral ``0600`` temp file (``ACTUATOR_CREDENTIAL_FILE``), and start an isolated
        ``corpus-pull`` job."""
        body = await _json_object(request)
        header_creds = {
            key: val
            for key in ("x-sitrep-token", "x-provider-token")
            if (val := request.headers.get(key))
        }
        sanitized, creds = await asyncio.to_thread(
            normalize_corpus_pull_request,
            body,
            header_credentials=header_creds,
        )
        secret_values = collect_secret_values(creds)
        try:
            created = await asyncio.to_thread(store.create, sanitized, credentials=creds)
        except ActuatorRefusal as exc:
            if secret_values:
                raise ActuatorRefusal(
                    sanitize_secret_text(str(exc), secret_values),
                    code=exc.code,
                    facts=exc.facts,
                    remedies=exc.remedies,
                ) from None
            raise
        return _finite_response(_shown_job(created), status_code=201)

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
        ``POST /v0/jobs`` (kind ``train``) and ``POST /v0/train/preview`` take each by its ``name``,
        including agent-harness and co-optimization options (``harness``, ``coopt``: ``off`` or
        ``alternating``, ``harness_opt``: ``gepa`` or ``skillopt``, ``guard``: boolean,
        ``efficiency_shaping``: boolean, and ``reflection_model``: string). A ``choice`` option adds
        ``choice_words`` in plain words; ``goal`` includes ``es`` for Evolution Strategies (paired
        with ``es_population``, ``es_sigma``, ``es_alpha``, ``es_antithetic``, ``es_lora``,
        ``es_backend``, ``es_master_weights``, ``es_batch_size``, ``es_reward_shaping``, and
        ``es_max_tokens``) and ``self-distill`` for self-distillation. ``environments`` lists the
        built-in environments a run learns in by trying tasks a checker scores (``actuator train
        env:NAME``): ``[{"name", "title", "spec", "description", "multi_turn", "max_turns",
        "num_tasks"}]`` (``title``: its name to show);
        a ``train`` request names one as ``source_hub``, its ``spec``."""
        return _finite_response(
            {
                "options": await asyncio.to_thread(options, "train"),
                "environments": await asyncio.to_thread(_present_environments),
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
        "settings", "split", "command", "out", "estimate", "refused", "plan", "compatibility"}``.
        ``compatibility`` is the pure-Python compatibility report against this computer's detected
        hardware (``{"ok", "counts": {"incompatible", "ordered", "degraded", "compatible"},
        "findings": [...]}``; see ``CompatReport``). ``plan`` is ``{"engine",
        "engine_installed", "steps", "quant_4bit", "notes"}`` (plus optional ``pipeline_steps``:
        ordered stage kinds for multi-step pipelines while ``steps`` remains an integer training
        step count or ``null``): the engine the run uses here (``actuator``,
        ``trl``, ``unsloth`` or ``mlx``; the one the request names, else the one train chooses for this
        machine), whether it is installed, the run's step count where the recipe sets one (else
        ``null``), the 4-bit scheme that engine takes here (``nf4`` on an NVIDIA GPU, ``affine4`` with
        mlx, else ``null``) and train's own notes, each a sentence in plain words (no flag, command
        or setting key). Frozen-weight harness optimization requests (``harness_opt`` without weight
        co-optimization) skip the local ML engine pre-check. No time estimate. Hub metadata for uncached models is learned off the
        request (see the API description's learned facts): this route waits at most two seconds and
        returns ``plan`` and ``estimate`` as ``null`` while metadata is still fetching, then
        publishes ``models.changed`` once cached so a subsequent preview resolves cleanly. When the
        engine is not installed, ``refused`` is the engine's refusal (code ``engine_missing``,
        remedy ``{"addon": "engine"}``), unless the request is refused for a reason installing it
        would not change (then that refusal), ``plan`` is ``{"engine": <the one named, or null>,
        "engine_installed": false, "steps": null, "quant_4bit": null, "notes": []}``, and
        ``recipe``, ``settings`` and ``estimate`` are ``null`` (the engine installed decides them);
        ``split`` and ``compatibility`` are given all the same. ``compatibility`` is ``{"findings":
        [...]}``: what the person is told about how the request's choices go together, checked as
        the run checks them, each finding ``{"rule_id", "state", "message", "plain", "remedies",
        ...}`` (``plain``, a sentence in plain words, and ``remedies``, the actions that change it,
        where the rule gives them): choices that work less well together (``degraded``) and the
        changes Actuator makes to the run, never one that stops the run (that is ``refused``, code
        ``incompatible``, with its remedies), a rule that holds, or the order of the run's own steps;
        ``null`` where no recipe was compiled. ``estimate``
        is the plan's memory, ``{"peak_gib", "basis", "toggles", "fit", "host_ram_bytes",
        "ssd_mmap_bytes", "resident_layers", "offloaded_layers"}``, or ``null`` where it
        cannot be estimated (accepting local ``.gguf`` model paths and Hub GGUF repositories
        paired with ``gguf_file``); ``fit`` is the verdict this exact plan gets from the run's own start-up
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
        ``recipes.compat.validate_recipe_compatibility`` is available and a single-stage plan was
        made, its block findings are merged into ``compatibility`` (blocking findings are also
        promoted to ``refused`` and duplicate findings are omitted from ``plan.notes``).
        ``readiness`` is what this computer still needs before an agent-harness run (``harness``,
        ``harness_opt`` or ``coopt``) can start, each ``{"code", "plain", "detail", "addon",
        "field"}`` (an add-on to install, Docker, the reflection model and its key, a model server
        serving the run's model, an agent harness at a version this release runs; or
        ``agent_tasks_need_linux`` alone where agent-task containers cannot run here); ``[]`` when
        it has everything; ``null`` for any other run."""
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
                    return (
                        command,
                        _empty_preview(command, compatibility=_preview_compatibility(body)),
                        False,
                    )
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
                    return (
                        command,
                        _empty_preview(command, compatibility=_preview_compatibility(body)),
                        False,
                    )
                if not meta.get("ok") and meta.get("refusal") is not None:
                    return (
                        command,
                        _empty_preview(
                            command,
                            refused=meta["refusal"],
                            compatibility=_preview_compatibility(body),
                        ),
                        False,
                    )
            may_hit_hub = _is_remote_hub_dataset(body) or bool(models) or not has_model or has_recipe
            return command, None, may_hit_hub

        try:
            command, early, may_hit_hub = await _run_daemon(_warm_preview_hub, stopping=stopping)
            if early is not None:
                # No engine: the dry run still says what would be refused and what does not go
                # together, within the same wait; past it, the engine's refusal alone.
                try:
                    result = await _run_daemon(
                        _train_preview_in_process, body, stopping=stopping, timeout=PREVIEW_WAIT
                    )
                except TimeoutError:
                    result = early
            else:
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
                    result = _empty_preview(command, compatibility=_preview_compatibility(body))
            if result.get("recipe") is None:
                display_src = str(
                    body.get("source_hub")
                    or body.get("source_path")
                    or body.get("source_name")
                    or "<source>"
                )
                synth = _synthesize_agent_tasks_preview_recipe(body, display_src)
                if synth is not None:
                    result["recipe"] = synth
            result["readiness"] = await _run_daemon(_request_readiness, body, stopping=stopping)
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
        ``more_sources``, ``mix_weights``, ``harness``, ``coopt`` (``off`` | ``alternating``),
        ``harness_opt`` (``gepa`` | ``skillopt``), and ``guard`` (boolean). ``merge`` accepts
        either a mergekit YAML (``source_path`` / ``source_text``) or adapter-composition modes
        (``lora_soup`` or ``super_adapter`` adapter directory lists with optional ``weights`` /
        ``weight`` / ``method``). ``pipeline`` runs a linear multi-stage recipe from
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
        ``export`` and ``eval`` accept local model directories, single ``.gguf`` files, or Hugging
        Face Hub IDs (``export`` also supports ``lora-gguf`` via ``lora_gguf: true`` or
        ``format: "lora-gguf"`` with ``lora_dtype`` and optional ``base_gguf``, requiring neither
        a 16-bit base model nor the training engine); ``train`` accepts local model directories,
        ``.gguf`` files, or Hugging Face Hub IDs (including Hub GGUF repos with ``gguf_file``,
        ``gguf_packed``, ``offload_layers``, ``engram_offload``, and ``vram_limit_gb``). ``export``, ``push``,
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
        is enabled in ``POST /v0/settings``. Jobs that run agent tasks (harness ``train``, a
        ``recipe`` running agent tasks, or ``eval`` with ``harness``) are refused before any
        process starts (code ``agent_tasks_need_linux`` on non-Linux computers, or
        ``docker_unavailable`` on Linux when Docker 28 or newer is missing or unreachable)."""
        body = await _json_object(request)
        if body.get("kind") == "corpus-pull":
            header_creds = {
                key: val
                for key in ("x-sitrep-token", "x-provider-token")
                if (val := request.headers.get(key))
            }
            sanitized, creds = await asyncio.to_thread(
                normalize_corpus_pull_request,
                body,
                header_credentials=header_creds,
            )
            secret_values = collect_secret_values(creds)
            try:
                created = await asyncio.to_thread(store.create, sanitized, credentials=creds)
            except ActuatorRefusal as exc:
                if secret_values:
                    raise ActuatorRefusal(
                        sanitize_secret_text(str(exc), secret_values),
                        code=exc.code,
                        facts=exc.facts,
                        remedies=exc.remedies,
                    ) from None
                raise
        else:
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
        carries it on; refused before its first logged step, and on Windows. On multi-step
        pipeline jobs, stops cleanly at the active step boundary and preserves all already-completed
        step receipts under ``steps/``. Refused until the run has logged its first training step
        (its ``progress.step`` is ``null`` until then) or sealed an earlier pipeline step (cancel it
        instead), for a job that trains no single model, and for a Mac engine run whose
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
        """Whether this job's model or harness artifact may be exported here, and the ways to export it:
        ``{"state", "reason", "main", "more", "ollama", "artifact_kind", "harness_artifact"}``.
        ``artifact_kind`` is ``model``, ``harness_patch`` (frozen-weight harness optimization),
        ``bundle`` (coupled adapter and harness patch), or ``null``. When ``harness_artifact`` is
        present, it carries the patch diff, changed files, bundle path, size, and integrity metadata
        so frozen-weight harness runs and co-optimization bundles export cleanly instead of
        reporting ``no_model``. The model is the one the job kept (the job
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
        ``q4_k_m`` and full ``f16``; or direct ``GGUF LoRA Adapter (llama.cpp --lora)`` when a run
        trained on a packed ``.gguf`` base where 16-bit merging is unavailable), offered on Linux and Apple Silicon Macs, where Actuator
        fetches llama.cpp's export tools (the export downloads them the first time; direct GGUF LoRA
        requires neither llama.cpp tools nor a 16-bit base); Actuator does
        not fetch them on Windows yet, so adding to Ollama and saving the one file are not offered
        there (make the file in WSL). On a held
        run each entry's ``command`` is the line Export Anyway runs (with ``--export-anyway``),
        and its ``request`` is sent with ``export_anyway: true`` for it; ``more`` every other type
        ``actuator export`` writes on this machine:
        the other GGUF types (including dynamic VRAM-budgeted GGUF with assistant-dense imatrix),
        MLX (full, 4-bit, 8-bit, plus mixed 4/6-bit and MXFP4 when mlx-lm is installed) on Apple
        silicon, direct GGUF LoRA Adapter (``lora-gguf``, default ``q8_0``) and the LoRA adapter where the run kept one, torchao's schemes where torchao is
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
            # The record that speaks for the model: its run's, beside it (a search's chosen try's,
            # or the top-level report when the kept adapter lives under bundle/adapter).
            run = (
                kept[0].parent
                if kept is not None and (kept[0].parent / "receipt.json").is_file()
                else Path(job["report"])
            )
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
        """What the download of ``job_id`` sends: for an ``export`` job, its ``artifact`` as the
        listing names it (its one GGUF file, else its folder); for a finished run with a verified
        ``bundle`` or ``harness_patch``, its verified folder as a deterministic ``.zip`` after
        checking receipt verification, ship-gate status, and bundle/patch digest integrity."""
        job = _shown_job(store.get(job_id), job_id)
        if job.get("kind") == "export":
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

        report = Path(job["report"])
        bundle_dir = report / "bundle"
        patch_dir = report / "harness_patch"
        has_bundle_marker = bundle_dir.exists() or bundle_dir.is_symlink()
        has_patch_marker = patch_dir.exists() or patch_dir.is_symlink()
        art_kind = job.get("artifact_kind")
        is_harness_delivery = (
            art_kind in ("bundle", "harness_patch") or has_bundle_marker or has_patch_marker
        )
        if not is_harness_delivery:
            raise ActuatorRefusal(
                "This job is not an export, verified bundle, or harness patch, so it has no "
                "files to download. Nothing was sent."
            )
        if job.get("status") != "finished":
            raise NotFinished(
                "This run has not finished: its delivery archive can be downloaded once it has."
            )
        if job.get("ended") not in ("completed", "stopped"):
            how = {"failed": "failed", "cancelled": "was cancelled", "lost": "was interrupted"}
            raise ActuatorRefusal(
                f"This run {how.get(job.get('ended') or '', 'did not finish')}, so it has no "
                "delivery archive to download. Nothing was sent."
            )

        # Gate 1: receipt verification must pass.
        facts = verified(report)
        if facts is None or facts.get("ok") is not True:
            raise ActuatorRefusal(
                "This run's receipt does not verify: files it rests on changed or are missing, "
                "so the delivery archive is not sent. Nothing was sent.",
                code="unverified",
            )

        # Gate 2: ship-gate must not block export.
        if _ship_gate_blocks_export(report):
            raise ActuatorRefusal(
                "This run's ship-gate held its delivery artifact back, so the archive is not "
                "sent. Nothing was sent.",
                code="ship_gate_blocked",
            )

        # Gate 3: bundle or harness_patch integrity, symlink confinement, and digest parity.
        use_bundle = has_bundle_marker and (
            art_kind == "bundle"
            or (bundle_dir / "bundle_manifest.json").exists()
            or not has_patch_marker
        )
        if use_bundle:
            from actuator.eval.harness_verdict import verify_harness_bundle

            bundle_ok, problems = verify_harness_bundle(bundle_dir)
            if not bundle_ok:
                detail = "; ".join(problems[:3])
                raise ActuatorRefusal(
                    f"This delivery bundle failed integrity verification ({detail}), so it is not "
                    "sent. Nothing was sent.",
                    code="bundle_unverified",
                )
            target_dir = bundle_dir
            effective_kind = art_kind if art_kind in ("bundle", "harness_patch") else "bundle"
            if effective_kind == "bundle":
                with suppress(OSError, ValueError):
                    manifest_doc = json.loads(
                        (bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8")
                    )
                    if (
                        isinstance(manifest_doc, dict)
                        and manifest_doc.get("artifact_kind") == "harness_patch"
                    ):
                        effective_kind = "harness_patch"
        else:
            patch_ok, problems, _ = verify_harness_patch_dir(report, patch_dir)
            if not patch_ok:
                detail = "; ".join(problems[:3])
                raise ActuatorRefusal(
                    f"This harness patch failed integrity verification ({detail}), so it is not "
                    "sent. Nothing was sent.",
                    code="bundle_unverified",
                )
            target_dir = patch_dir
            effective_kind = "harness_patch"

        dl_job = {**job, "artifact_kind": effective_kind}
        try:
            return download.plan(
                target_dir,
                report,
                _download_name(dl_job, store.origin(job_id)),
            )
        except FileNotFoundError:
            raise _NotFound(_GONE) from None
        except OSError as exc:
            raise ActuatorRefusal(
                f"This delivery archive in {job['report']} could not be read "
                f"({exc.strerror or exc}). Nothing was sent."
            ) from None

    @app.get(
        "/v0/jobs/{job_id}/artifact",
        tags=["Export"],
        response_model=None,
        response_class=Response,
        responses={
            200: {
                "description": "The export's one GGUF file, or its export/bundle/harness-patch folder as one .zip",
                "content": {"application/octet-stream": {}, "application/zip": {}},
            },
        },
    )
    async def get_job_artifact(job_id: str):
        """A completed export's files, or a verified delivery ``bundle`` / ``harness_patch``
        archive, to save: an export's one GGUF file as it is, else its folder (or verified bundle /
        harness-patch folder) as one `.zip` made as it is sent (each file stored as it is). Either
        way `Content-Length` is known before the first byte, so a download cut short (files removed
        or changed meanwhile) ends short of it and the browser says it failed. Sent whole, never in
        part: there is no `Range` (`Accept-Ranges: none`), so a download that stopped starts again
        from the app's Download. `Content-Disposition: attachment` names an export after its
        project, run and form, and a delivery archive as `<job_id>-bundle.zip` or
        `<job_id>-harness-patch.zip`. Before streaming a bundle or harness patch, the server
        enforces verified receipt status, non-blocking ship-gate, zero symlinks or path traversal,
        and exact digest/file parity. Besides the key's header or cookie, a ticket (`?ticket=`,
        `POST /v0/jobs/{job_id}/artifact/ticket`) lets a browser that cannot send the key fetch it,
        once. Refused (400) for a job that has no downloadable artifact, failed verification, was
        tampered, or was held back by the ship-gate; 409 while it runs; 404 where its files are
        gone."""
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

    @app.post("/v0/jobs/{job_id}/regrade", tags=["Jobs"], response_model=None)
    async def post_job_regrade(job_id: str, request: Request):
        """Score a finished run's held-back answers again with another checker, as ``actuator eval
        RUN --regrade`` does: no model is loaded and no training engine is needed. The body is
        ``{"verifier", "group_col"}``: ``verifier`` the checker (a built-in environment such as
        ``env:math-verify``, a probe pack, ``judge:MODEL``, ``rubric:FILE`` or ``file.py:function``;
        absent, the run's own), ``group_col`` the column the answers are grouped by (default
        ``eval_name``). Answers ``eval.regrade.regrade_run``'s report: ``{"verifier", "n",
        "overall", "subgroups", ...}``, ``overall`` and each group ``{"n", "scored_n", "base_pass",
        "trained_pass", "base_mean", "trained_mean", "delta", "p_one_sided", "p_two_sided",
        "verdict"}`` (``improved``, ``regressed``, ``inconclusive`` or ``insufficient``), and
        writes it beside the run as ``regrade_verdict.json``. A run still going is refused, and so
        is one that did not save every held-back answer."""
        body = await _json_object(request)
        verifier = body.get("verifier")
        group_col = body.get("group_col", "eval_name")
        if verifier is not None and (not isinstance(verifier, str) or not verifier.strip()):
            raise ActuatorRefusal("verifier names the checker, such as env:math-verify")
        if not isinstance(group_col, str) or not group_col.strip():
            raise ActuatorRefusal("group_col names the column answers are grouped by, such as eval_name")
        job = await asyncio.to_thread(_require_job, job_id)
        if job.get("status") != "finished":
            raise ActuatorRefusal(
                "This run has not ended, so there are no answers to score again yet. Wait until "
                "it ends."
            )
        if not job.get("report") or not await asyncio.to_thread(Path(job["report"]).is_dir):
            raise ActuatorRefusal(
                "This run kept no answers to the examples held back from training, so there is "
                "nothing to score again."
            )

        def _regrade() -> dict[str, Any]:
            from actuator.eval.regrade import regrade_run

            return regrade_run(
                Path(job["report"]),
                verifier=verifier.strip() if isinstance(verifier, str) else None,
                group_col=group_col.strip(),
            )

        try:
            report = await _run_daemon(_regrade, stopping=stopping)
        except Stopping:
            return _finite_response(_error("refused", "the server is stopping"), status_code=503)
        except Exception as exc:
            refused = as_refusal(exc)
            if refused is None:
                raise
            raise refused from exc
        return _finite_response(report)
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
                def _running_sig(item: Mapping[str, Any]) -> tuple[Any, Any]:
                    return (item.get("progress"), item.get("pipeline_steps"))

                sent = {job["id"]: _running_sig(job) for job in jobs if job["status"] == "running"}
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await stopping.wait(queue.get(), timeout=PROGRESS_SECONDS)
                    except Stopping:
                        break
                    except TimeoutError:
                        # A running job's progress or pipeline_steps, sent as job.updated whenever it moved.
                        running = [j for j in await asyncio.to_thread(store.jobs) if j["status"] == "running"]
                        moved = False
                        for job in running:
                            shown = await asyncio.to_thread(_shown_job, job)
                            cur_sig = _running_sig(shown)
                            if sent.get(job["id"]) != cur_sig:
                                sent[job["id"]] = cur_sig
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
                    if isinstance(job, dict):
                        if job.get("status") == "running":
                            sent[job["id"]] = _running_sig(job)
                        else:
                            sent.pop(job["id"], None)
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
                    json.dumps(shown.get("pipeline_steps"), sort_keys=True),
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
        file: UploadFile = File(...),  # noqa: B008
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
    async def get_hub_models(search: str = "", filter: str | None = None):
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
        ``example:<name>``, a built-in or external environment ``env:<name>`` / ``vf:<name>`` /
        ``harbor:<name>`` as ``actuator train`` takes it, or a Hub dataset id) or of
        ``source_text`` (the rows themselves, named by ``source_name``), with the columns found and
        how each would be used."""
        body = await _json_object(request)
        return _finite_response(await asyncio.to_thread(_data_preview, body))

    # ------------------------------------------------------------------ dataset row review & golden split
    @app.get("/v0/datasets/{upload_id:path}/rows", tags=["Data"], response_model=None)
    async def get_dataset_rows(upload_id: str, offset: int = 0, limit: int = 50):
        """Return paginated rows for an uploaded or project dataset inside the server root,
        including row status (``keep`` | ``rejected`` | ``golden``), structural quality flags,
        and PII count summary (raw secrets are redacted and never leaked)."""
        if offset < 0:
            raise ActuatorRefusal("offset must be >= 0")
        clamped_limit = max(1, min(int(limit), 200))

        def _read_rows() -> dict[str, Any]:
            dataset_dir, dataset_file, filename = _resolve_review_dataset(
                store.root, uploads_root, upload_id
            )
            raw_rows = _load_dataset_rows(dataset_file)
            state = _read_review_state(dataset_dir)
            edits: dict[str, Any] = state["edits"]
            rejected_set = set(state["rejected"])
            golden_set = set(state["golden"]) - rejected_set

            seen_digests: set[str] = set()
            pii_by_type: dict[str, int] = {}
            pii_total = 0
            keep_count = 0
            rejected_count = 0
            golden_count = 0
            page_rows: list[dict[str, Any]] = []

            for idx, orig_row in enumerate(raw_rows):
                edited = edits.get(str(idx))
                row = dict(edited) if isinstance(edited, dict) else dict(orig_row)
                sanitized_row, row_pii = _scan_and_mask_secrets(row)
                for pkey, pval in row_pii.items():
                    pii_by_type[pkey] = pii_by_type.get(pkey, 0) + int(pval)
                    pii_total += int(pval)
                summary_text = _row_text_summary(sanitized_row)
                flags = _row_quality_flags(sanitized_row, summary_text, row_pii, seen_digests)
                if idx in rejected_set:
                    status = "rejected"
                    rejected_count += 1
                elif idx in golden_set:
                    status = "golden"
                    golden_count += 1
                else:
                    status = "keep"
                    keep_count += 1
                if offset <= idx < offset + clamped_limit:
                    page_rows.append(
                        {
                            "index": idx,
                            "status": status,
                            "data": sanitized_row,
                            "text_preview": summary_text[:400],
                            "quality_flags": flags,
                            "pii_counts": row_pii,
                            "pii_total": sum(row_pii.values()),
                        }
                    )

            curated_file = dataset_dir / "curated.jsonl"
            golden_file = dataset_dir / "golden.jsonl"
            return {
                "upload_id": _validate_dataset_id(upload_id),
                "filename": filename,
                "total": len(raw_rows),
                "offset": offset,
                "limit": clamped_limit,
                "counts": {
                    "keep": keep_count,
                    "rejected": rejected_count,
                    "golden": golden_count,
                },
                "rejected": sorted(i for i in rejected_set if 0 <= i < len(raw_rows)),
                "golden": sorted(i for i in golden_set if 0 <= i < len(raw_rows)),
                "pii_summary": {
                    "total": pii_total,
                    "by_type": pii_by_type,
                },
                "curated_path": (
                    str(curated_file.resolve())
                    if (curated_file.is_file() and not curated_file.is_symlink())
                    else None
                ),
                "golden_path": (
                    str(golden_file.resolve())
                    if (golden_file.is_file() and not golden_file.is_symlink())
                    else None
                ),
                "rows": page_rows,
            }

        return _finite_response(await asyncio.to_thread(_read_rows))

    @app.post("/v0/datasets/{upload_id:path}/review", tags=["Data"], response_model=None)
    async def post_dataset_review(upload_id: str, request: Request):
        """Apply row edits, ``rejected`` indices, and ``golden`` held-out indices to a root-contained
        dataset, writing ``curated.jsonl`` (excluding both rejected and golden rows) and
        ``golden.jsonl`` (held-out golden evaluation set)."""
        body = await _json_object(request)

        def _apply_review() -> dict[str, Any]:
            dataset_dir, dataset_file, filename = _resolve_review_dataset(
                store.root, uploads_root, upload_id
            )
            raw_rows = _load_dataset_rows(dataset_file)
            total = len(raw_rows)
            prev_state = _read_review_state(dataset_dir)
            edits: dict[str, Any] = dict(prev_state["edits"])

            raw_redact = body.get("redact_secrets", True)
            if not isinstance(raw_redact, bool):
                raise ActuatorRefusal("redact_secrets must be a boolean.")
            redact_secrets = raw_redact

            if redact_secrets:
                edits = {
                    k: _scan_and_mask_secrets(_json_safe_value(v))[0]
                    for k, v in edits.items()
                    if isinstance(v, dict)
                }

            raw_edits = body.get("edits")
            if raw_edits is not None:
                if isinstance(raw_edits, dict):
                    for key, val in raw_edits.items():
                        try:
                            idx = int(key)
                        except (TypeError, ValueError):
                            raise ActuatorRefusal(f"Invalid edit row index {key!r}") from None
                        if idx < 0 or idx >= total:
                            raise ActuatorRefusal(f"Edit row index {idx} is out of range (0..{total - 1}).")
                        if not isinstance(val, dict):
                            raise ActuatorRefusal(f"Edited row {idx} must be a JSON object.")
                        safe_val = _json_safe_value(dict(val))
                        if redact_secrets:
                            safe_val, _ = _scan_and_mask_secrets(safe_val)
                        edits[str(idx)] = safe_val
                elif isinstance(raw_edits, list):
                    for entry in raw_edits:
                        if not isinstance(entry, dict) or not isinstance(entry.get("index"), int):
                            raise ActuatorRefusal("Each edit list entry must have integer 'index' and object 'data'.")
                        idx = entry["index"]
                        if isinstance(idx, bool) or idx < 0 or idx >= total:
                            raise ActuatorRefusal(f"Edit row index {idx} is out of range (0..{total - 1}).")
                        row_data = entry.get("data")
                        if not isinstance(row_data, dict):
                            raise ActuatorRefusal(f"Edited row {idx} must be a JSON object.")
                        safe_val = _json_safe_value(dict(row_data))
                        if redact_secrets:
                            safe_val, _ = _scan_and_mask_secrets(safe_val)
                        edits[str(idx)] = safe_val
                else:
                    raise ActuatorRefusal("edits must be an object mapping row index to row object, or a list of {index, data}.")

            def _parse_indices(field_name: str, default: list[int]) -> set[int]:
                raw_list = body.get(field_name)
                if raw_list is None:
                    return set(default)
                if not isinstance(raw_list, list):
                    raise ActuatorRefusal(f"{field_name} must be a list of integer row indices.")
                out: set[int] = set()
                for item in raw_list:
                    if isinstance(item, bool) or not isinstance(item, int):
                        raise ActuatorRefusal(f"{field_name} entries must be integers, not {item!r}.")
                    if item < 0 or item >= total:
                        raise ActuatorRefusal(
                            f"{field_name} index {item} is out of range (0..{max(0, total - 1)})."
                        )
                    out.add(item)
                return out

            rejected_set = _parse_indices("rejected", prev_state["rejected"])
            golden_set = _parse_indices("golden", prev_state["golden"])
            overlap = sorted(rejected_set & golden_set)
            if overlap:
                raise ActuatorRefusal(
                    f"Rows cannot be both rejected and golden: {overlap[:10]}.",
                    code="invalid_review_split",
                )

            curated_lines: list[str] = []
            golden_lines: list[str] = []
            for idx, orig_row in enumerate(raw_rows):
                row = dict(edits[str(idx)]) if str(idx) in edits else dict(orig_row)
                safe_row = _json_safe_value(row)
                if redact_secrets:
                    safe_row, _ = _scan_and_mask_secrets(safe_row)
                encoded = json.dumps(safe_row, ensure_ascii=False)
                if idx in rejected_set:
                    continue
                if idx in golden_set:
                    golden_lines.append(encoded)
                else:
                    curated_lines.append(encoded)

            curated_path = dataset_dir / "curated.jsonl"
            golden_path = dataset_dir / "golden.jsonl"
            state_path = dataset_dir / ".review.json"
            _atomic_write_text(curated_path, ("\n".join(curated_lines) + "\n") if curated_lines else "")
            _atomic_write_text(golden_path, ("\n".join(golden_lines) + "\n") if golden_lines else "")
            _atomic_write_text(
                state_path,
                json.dumps(
                    {
                        "edits": edits,
                        "rejected": sorted(rejected_set),
                        "golden": sorted(golden_set),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )
            return {
                "upload_id": _validate_dataset_id(upload_id),
                "filename": filename,
                "total": total,
                "counts": {
                    "keep": len(curated_lines),
                    "rejected": len(rejected_set),
                    "golden": len(golden_lines),
                },
                "curated_count": len(curated_lines),
                "golden_count": len(golden_lines),
                "rejected_count": len(rejected_set),
                "curated_path": str(curated_path.resolve()),
                "golden_path": str(golden_path.resolve()),
            }

        return _finite_response(await asyncio.to_thread(_apply_review))

    # ------------------------------------------------------------------ persistent chat threads
    @app.get("/v0/chats", tags=["Chat"], response_model=None)
    async def get_chat_threads():
        """List saved chat threads persisted under the server's chats folder."""
        threads = await asyncio.to_thread(thread_store.list_threads)
        return _finite_response({"threads": threads})

    @app.post("/v0/chats", tags=["Chat"], response_model=None)
    async def post_chat_thread(request: Request):
        """Create or update a persistent chat thread on disk."""
        body = await _json_object(request)
        record, created = await asyncio.to_thread(thread_store.save_thread, body)
        return _finite_response(record, status_code=201 if created else 200)

    @app.get("/v0/chats/{thread_id:path}", tags=["Chat"], response_model=None)
    async def get_chat_thread(thread_id: str):
        """Read a single persistent chat thread by validated id."""
        valid_id = validate_thread_id(thread_id)
        record = await asyncio.to_thread(thread_store.get_thread, valid_id)
        if record is None:
            raise _NotFound(f"no chat thread {valid_id}")
        return _finite_response(record)

    @app.delete("/v0/chats/{thread_id:path}", tags=["Chat"], status_code=204, response_class=Response)
    async def delete_chat_thread(thread_id: str) -> None:
        """Delete a persistent chat thread by validated id."""
        valid_id = validate_thread_id(thread_id)
        deleted = await asyncio.to_thread(thread_store.delete_thread, valid_id)
        if not deleted:
            raise _NotFound(f"no chat thread {valid_id}")

    # ------------------------------------------------------------------ chat & compare chat
    def _resolve_chat_artifact(
        artifact: str | None,
        job_id: str | None,
        backend: str | None = None,
    ) -> str:
        """The model or external backend to chat with."""
        if backend and str(backend).strip():
            return str(backend).strip()
        if artifact:
            return artifact
        if job_id:
            return str(store.run_model(job_id)[0])
        raise ActuatorRefusal("give backend, artifact (model directory), or job_id to chat with")

    def _chat_target(
        artifact: str | None,
        job_id: str | None,
        backend: str | None = None,
    ) -> str:
        resolved = _resolve_chat_artifact(artifact, job_id, backend)
        if not is_external_chat_backend(resolved):
            chat.refuse_without_engine()
        return resolved

    @app.get("/v0/chat", tags=["Chat"], response_model=None)
    async def get_chat_info(
        artifact: str | None = None,
        job_id: str | None = None,
        backend: str | None = None,
        allow_unisolated_cli: bool = False,
    ):
        """What chat knows of a model or external backend before loading it."""
        resolved = await asyncio.to_thread(_chat_target, artifact, job_id, backend)
        if is_external_chat_backend(resolved):
            info = await asyncio.to_thread(
                inspect_external_backend,
                resolved,
                allow_unisolated_cli=allow_unisolated_cli,
            )
            info["warm"] = False
            info["context_length"] = None
            return _finite_response(info)
        info = await asyncio.to_thread(inspect_chat_artifact, resolved)
        is_warm = chat.warm_artifact == info["artifact"]
        info["warm"] = is_warm
        info["backend"] = "transformers"
        info["external"] = False
        info["device"] = chat.warm_device if is_warm else None
        info["dtype"] = chat.warm_dtype if is_warm else None
        info["context_length"] = await asyncio.to_thread(context_length, info["artifact"])
        return _finite_response(info)

    @app.post("/v0/chat/unload", tags=["Chat"], response_model=None)
    async def post_chat_unload():
        unloaded = await asyncio.to_thread(chat.unload)
        return _finite_response({"unloaded": unloaded})

    def _parse_chat_body(body: dict[str, Any]) -> dict[str, Any]:
        """A chat request's fields, its model or external backend resolved."""
        artifact = _resolve_chat_artifact(
            body.get("artifact"),
            body.get("job_id"),
            body.get("backend"),
        )
        messages = body.get("messages")
        if not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        for flag_key in ("compare", "thinking", "allow_unisolated_cli", "mask_pii"):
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
            "allow_unisolated_cli": bool(body.get("allow_unisolated_cli")),
            "mask_pii": bool(body.get("mask_pii")),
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
            allow_unisolated_cli=body["allow_unisolated_cli"],
        )
        cancel_event = threading.Event()
        stream = chat.stream_reply(
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
            allow_unisolated_cli=body["allow_unisolated_cli"],
            mask_pii=body["mask_pii"],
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
        torch). Catalog add-ons include ``documents``, ``merge``, ``heretic``, ``vllm-export``,
        ``vllm``, ``speculative``, ``unsloth``, ``rl``, ``science``, ``harbor``, ``safeagents``,
        ``optimize``, ``harness`` (umbrella installing ``harbor``, ``safeagents``, and ``optimize``
        together), and ``track``."""
        return _finite_response({"addons": await asyncio.to_thread(addons.list_addons)})

    @app.post("/v0/addons/{name}/install", tags=["Add-ons"], response_model=None)
    async def post_addon_install(name: str):
        """Install an add-on in the background: ``{"addon", "status", "already_installed",
        "install_id"}``. ``engine`` installs this machine's engine (with uv where it is found, else pip)
        and llama.cpp's GGUF converter and ``llama-quantize`` at the pinned release, checksums checked.
        ``heretic`` is refused (code ``addon_locked``) while ``allow_abliteration`` is disabled.
        Mutually incompatible shared-environment add-ons (``unsloth`` vs ``safeagents`` /
        ``harness``) are refused with code ``addon_unavailable``."""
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
        enable_mcp: bool = False,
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
        self.enable_mcp = bool(enable_mcp)
        self.daemon_threads = True

        self.app = create_app(
            store,
            token=self.token,
            port=self.server_address[1],
            allow_remote=allow_remote,
            enable_mcp=self.enable_mcp,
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
