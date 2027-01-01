# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Jobs and projects: starting and stopping them, watching them run, and reading what they made."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

from actuator.audit import narrate
from actuator.audit.evidence import digest_file
from actuator.audit.report import PIPELINE_SCHEMA, explained, read_report
from actuator.diff.report import DIFF_FILENAME, DIFF_SCHEMA, diff_report_problems
from actuator.doors.convert._plan import _need_gib
from actuator.errors import SCHEMA, ActuatorRefusal, as_refusal, refusal_record
from actuator.io.logs import Tail, objects
from actuator.io.safe_tree import open_sealed
from actuator.server import download, summary
from actuator.server.exports import RUN_GGUF, export_options, gguf_folders, gguf_quality, held_back
from actuator.server.jobs.guards import ran_trimmed, refuse_unequipped
from actuator.server.jobs.kinds import KINDS, export_form, job_request, parse_argv
from actuator.server.jobs.store import NotFinished
from actuator.server.routes_data import MAX_RECIPE_BYTES, sanitize_filename, start_pull
from actuator.server.summary import Payload, part, read_json
from actuator.server.web import (
    Body,
    Context,
    Ctx,
    Events,
    Job,
    NotFound,
    Request,
    Response,
    Routes,
    StreamingResponse,
    event_stream,
    found,
    in_thread,
    now,
    shown_job,
    shown_projects,
)

CONVERT_PLAN_SECONDS = 180
_COMPARERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="actuator-quality")
_GONE = "This export's files are no longer in its folder, so there is nothing to download."
_CONVERSION_FACTS = (
    "source_model",
    "device",
    "kv_cache_reduction_factor",
    "plan",
    "stages",
    "elapsed_sec",
    "trained_sec",
)
_ENDED = {"failed": "failed", "cancelled": "was cancelled", "lost": "was interrupted"}
_WATCHED = (
    "status",
    "exit_code",
    "cancelled",
    "stop_requested",
    "cancel_requested",
    "outcome",
    "ended",
    "progress",
    "pipeline_steps",
)
_ATTACK_TEXT = re.compile(
    r"(raw_)?transcripts?(_path)?|conversations|turns|messages|(attack_)?prompts?"
    r"|responses?|replies|completions"
)
_UNVERIFIED = (
    "This {0}'s record does not verify: files it rests on changed after the {0} wrote them, or it "
    "cannot be read, so {1} cannot be trusted."
)
_LIGHTER = {
    "--stage2-mode linear_only": {"stage2_mode": "linear_only"},
    "--chat-tokens 0": {"chat_tokens": "0"},
}
projects = Routes("Projects")
jobs = Routes("Jobs")
streaming = Routes("Streaming")
export = Routes("Export")
ROUTES = (projects, jobs, streaming, export)


@projects.get("/v0/projects")
def get_projects(ctx: Ctx) -> Payload:
    return {"projects": shown_projects(ctx.store)}


@projects.post("/v0/projects/rename")
def rename_project(ctx: Ctx, body: Body) -> Payload:
    name = body.get("name")
    return found(ctx.store.rename_project(name, body.get("to")), f"no project {name!r}")


@jobs.get("/v0/jobs")
def get_jobs(ctx: Ctx, project: str | None = None) -> Payload:
    return {
        "jobs": [shown_job(ctx.store, job) for job in ctx.store.jobs(project)],
        "quarantined": list(ctx.store.quarantined),
    }


@jobs.post("/v0/jobs", status_code=201)
def post_job(ctx: Ctx, body: Body, request: Request) -> Payload:
    if body.get("kind") == "corpus-pull":
        return shown_job(ctx.store, start_pull(ctx.store, body, request.headers))
    return shown_job(ctx.store, ctx.store.create(body))


@jobs.get("/v0/jobs/{job_id}")
def get_job(ctx: Ctx, job: Job) -> Payload:
    return shown_job(ctx.store, job)


@jobs.delete("/v0/jobs/{job_id}", status_code=204)
def delete_job(ctx: Ctx, job_id: str) -> None:
    if not ctx.store.remove(job_id):
        raise NotFound(f"no job {job_id}")


@jobs.post("/v0/jobs/{job_id}/cancel")
def cancel_job(ctx: Ctx, job: Job) -> Payload:
    return shown_job(ctx.store, found(ctx.store.cancel(job["id"]), f"no job {job['id']}"))


@jobs.post("/v0/jobs/{job_id}/stop")
def stop_job(ctx: Ctx, job: Job) -> Payload:
    return shown_job(ctx.store, found(ctx.store.stop(job["id"]), f"no job {job['id']}"))


@jobs.post("/v0/jobs/{job_id}/resume")
def resume_job(ctx: Ctx, job: Job) -> Payload:
    return shown_job(ctx.store, found(ctx.store.resume(job["id"]), f"no job {job['id']}"))


def _after(row: str | None) -> int:
    if row is not None and not row.isdecimal():
        raise ActuatorRefusal(f"after is a row number, 0 or more, not {row!r}")
    return int(row or 0)


def _visible(line: str) -> str:
    """What a terminal shows of a line that rewrote itself."""
    return line.rstrip("\r").rsplit("\r", 1)[-1]


def _metrics_file(job: Payload) -> Path:
    name = summary.CONVERT_PROGRESS if job["kind"] == "convert" else "metrics.jsonl"
    return Path(job["report"]) / name


@jobs.get("/v0/jobs/{job_id}/log")
def get_job_log(ctx: Ctx, job: Job, after: str | None = None) -> Payload:
    first = _after(after)
    lines = Tail(ctx.store.log_path(job["id"])).lines(ended=job["status"] == "finished")
    return {"lines": [_visible(line) for line in lines[first:]], "next": len(lines)}


@jobs.get("/v0/jobs/{job_id}/metrics")
def get_job_metrics(job: Job, after: str | None = None) -> Payload:
    first = _after(after)
    lines = Tail(_metrics_file(job)).lines()
    return {"rows": list(objects(lines[first:])), "next": len(lines)}


class _Feed:
    """Everything a job's page shows live, as the files it writes grow."""

    def __init__(self, ctx: Context, job: Payload, log_offset: int) -> None:
        report = Path(job["report"])
        self.log = Tail(ctx.store.log_path(job["id"]), max(0, log_offset))
        self.tries = Tail(report / "events.jsonl")
        self.rows = {
            "metric": Tail(_metrics_file(job)),
            "phase": Tail(report / "phases.jsonl"),
            "completion": Tail(report / "completions.jsonl"),
        }

    def news(self, *, ended: bool) -> list[tuple[str, Any]]:
        tries = self.tries.rows(ended=ended)
        news = [("surgery.trial", t) for t in tries if t.get("event") == "surgery.trial"]
        lines = [_visible(line) for line in self.log.lines(ended=ended)]
        if lines:
            news.append(("log", {"lines": lines, "offset": self.log.offset}))
        for name, tail in self.rows.items():
            news += [(name, {"row": row}) for row in tail.rows(ended=ended)]
        return news


@streaming.get("/v0/jobs/{job_id}/stream")
def stream_job(ctx: Ctx, job: Job, request: Request, log_offset: int = 0) -> Response:
    async def events() -> Events:
        feed = _Feed(ctx, job, log_offset)
        last: Payload = {}
        last_sent = time.monotonic()
        while not await request.is_disconnected():
            current = await asyncio.to_thread(ctx.store.get, job["id"])
            if current is None:
                yield "deleted", {"id": job["id"]}
                return
            shown = await asyncio.to_thread(shown_job, ctx.store, current)
            ended = shown["status"] == "finished"
            snap = {key: shown.get(key) for key in _WATCHED}
            news = await asyncio.to_thread(feed.news, ended=ended)
            if last != snap:
                last = snap
                news = [("status", {"job": shown}), *news]
            for item in news:
                yield item
            if ended:
                yield "done", {"job": shown}
                return
            if news:
                last_sent = time.monotonic()
            elif time.monotonic() - last_sent >= ctx.keepalive_seconds:
                last_sent = time.monotonic()
                yield "ping", None
            await ctx.stopping.wait(timeout=0.25)

    return event_stream(events())


def _progress(job: Payload) -> tuple[Any, Any]:
    return job.get("progress"), job.get("pipeline_steps")


def _news(ctx: Context, sent: Payload, messages: list[Payload], *, look: bool) -> list[Payload]:
    """Each change with its job as the app shows it and, on a ``look``, every running job that
    has moved on since it was last sent."""
    out = [{**m, "job": shown_job(ctx.store, m["job"])} if m.get("job") else m for m in messages]
    for job in ctx.store.jobs() if look else ():
        if job["status"] == "running":
            job = shown_job(ctx.store, job)
            if sent.get(job["id"]) != _progress(job):
                out.append({"type": "job.updated", "at": now(), "job": job})
    sent.update({m["job"]["id"]: _progress(m["job"]) for m in out if m.get("job")})
    return out


@streaming.get("/v0/events")
def stream_events(ctx: Ctx, request: Request) -> Response:
    async def events() -> Events:
        seen, _ = ctx.store.events.since(None)
        listed = await asyncio.to_thread(get_jobs, ctx)
        sent = {job["id"]: _progress(job) for job in listed["jobs"]}
        shown = await asyncio.to_thread(shown_projects, ctx.store)
        yield "connected", {**listed, "projects": shown}
        waited = 0
        while not await request.is_disconnected():
            seen, messages = ctx.store.events.since(seen)
            news = await asyncio.to_thread(_news, ctx, sent, messages, look=waited % 4 == 3)
            for message in news:
                yield message["type"], message
            waited = 0 if news else waited + 1
            if waited and waited % 60 == 0:
                yield "ping", None
            await ctx.stopping.wait(timeout=0.25)

    return event_stream(events())


def _diff_file(ctx: Context, job: Payload) -> Path | None:
    """The model comparison in a job's folder, else the newest one made from its model."""
    report = Path(job["report"])
    own = (report / DIFF_FILENAME, report / "diff" / DIFF_FILENAME)
    for path in own if job["kind"] == "diff" else reversed(own):
        if path.is_file():
            return path
    for other in ctx.store.jobs() if job["kind"] != "diff" else ():
        path = Path(other["report"]) / DIFF_FILENAME
        if other["kind"] == "diff" and other["status"] == "finished" and path.is_file():
            source = Path(other["source"] or "/").resolve()
            if part(other, "request").get("job") == job["id"] or source.is_relative_to(
                report.resolve()
            ):
                return path
    return None


@jobs.get("/v0/jobs/{job_id}/diff")
def get_job_diff(ctx: Ctx, job: Job) -> Payload:
    missing = f"No model diff has been computed yet for job {job['id']}"
    path = found(_diff_file(ctx, job), missing)
    doc = read_json(path) or {"schema": DIFF_SCHEMA}
    return {**doc, "integrity_problems": diff_report_problems(path)}


@jobs.post("/v0/jobs/{job_id}/regrade")
async def regrade_job(ctx: Ctx, job: Job, body: Body) -> Payload:
    verifier = body.get("verifier") or None
    column = body.get("group_col", "eval_name")
    if not isinstance(verifier or "", str) or not isinstance(column, str) or not column.strip():
        raise ActuatorRefusal(
            "verifier names a checker (env:math-verify) and group_col a column (eval_name)"
        )
    if job["status"] != "finished" or not Path(job["report"]).is_dir():
        raise ActuatorRefusal(
            "There are no answers to score again: this run has not ended, or kept none."
        )

    def regrade() -> Payload:
        from actuator.eval.regrade import regrade_run

        try:
            return regrade_run(Path(job["report"]), verifier=verifier, group_col=column.strip())
        except Exception as exc:
            refusal = as_refusal(exc)
            if refusal is not None:
                raise refusal from exc
            raise

    return await in_thread(ctx, regrade)


def _without_attacks(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_attacks(v) for k, v in value.items() if not _ATTACK_TEXT.fullmatch(k)}
    return [_without_attacks(v) for v in value] if isinstance(value, list) else value


def _publishable(document: Payload) -> Payload:
    """A receipt without what a red-team check said to the model and got back."""
    if not isinstance(document.get("redteam"), dict):
        return document
    return {**document, "redteam": _without_attacks(document["redteam"])}


def _one_line(exc: Exception) -> str:
    return " ".join(str(exc).split())


def _receipt_document(folder: Path) -> tuple[Payload | None, str | None]:
    """A folder's receipt as shown, and what its check found in plain words."""
    path = folder / "receipt.json"
    if not path.is_file():
        return None, None
    try:
        read = read_report(folder)
        if read.kind == "pipeline":
            shown = {k: v for k, v in read.document.items() if k != "verdicts"}
            name = shown.get("name") or "pipeline"
            said = f"Pipeline {name} completed {len(shown.get('stages') or ())} stage(s)."
            return shown, _UNVERIFIED.format("pipeline", "its result") if read.problems else said
        receipt = dict(read.receipt if read.kind == "bundle" and read.receipt else read.document)
        said = narrate.plain_gate_reason(receipt)
    except Exception as exc:
        unreadable = {"integrity_problems": [f"{path}: unreadable ({exc})"]}
        return unreadable, _UNVERIFIED.format("run", "what its check found")
    receipt["integrity_problems"] = list(read.problems)
    gate = part(receipt, "ship_gate")
    if isinstance(gate.get("reason"), str):
        receipt["ship_gate"] = {**gate, "reason": summary.gate_words(gate["reason"])}
    return _publishable(receipt), _UNVERIFIED.format(
        "run", "what its check found"
    ) if read.problems else said


def _search_document(report: Path) -> Payload | None:
    from actuator.search.document import read_search, render_search_plain

    path = report / "search.json"
    if not path.is_file():
        return None
    try:
        search = read_search(report)
        return {**search, "plain": render_search_plain(search)}
    except (ActuatorRefusal, OSError, ValueError, KeyError, TypeError) as exc:
        problem = f"{path}: does not verify ({_one_line(exc)})"
        return {**read_json(path), "integrity_problems": [problem]}


def _search_tries(report: Path, search: Payload) -> list[Payload]:
    return [
        {
            **{key: row.get(key) for key in ("number", "status", "reason", "duplicate_of")},
            "settings": row.get("params"),
            "score": row.get("dev_score"),
            "report": str((report / row["report"]).resolve()) if row.get("report") else None,
        }
        for row in search.get("trials") or ()
        if isinstance(row, dict)
    ]


def _recipe_text(job: Payload, folder: Path) -> str | None:
    """The recipe a job ran from: the one in its report, else the one pasted for it."""
    report = Path(job["report"])
    for path in (report / "recipe.yaml", report / "pipeline.yaml", folder / "source.yaml"):
        pasted = path.parent == folder
        if not path.is_file() or (pasted and job["kind"] not in ("recipe", "pipeline")):
            continue
        if not pasted or (not path.is_symlink() and path.stat().st_size <= MAX_RECIPE_BYTES):
            return path.read_text(encoding="utf-8")
    return None


def _conversion_verdict(folder: Path) -> Payload | None:
    """How a conversion compared with its original, in plain words."""
    if not (folder / "receipt.json").is_file():
        return None
    try:
        read = read_report(folder)
        gate = part(read.document, "ship_gate")
        plain = [line for line in read.plain() if line != narrate.plain_gate(read.document)]
        why = "its record does not verify against the files it rests on" if read.problems else ""
    except Exception as exc:
        why = _one_line(exc)
    if not why and not isinstance(gate.get("blocks_export"), bool) and not summary.worse(gate):
        why = "its record does not say whether the check passed"
    if why:
        return {"plain": [], "blocks_export": None, "unreadable": why}
    said = "On these checks it did not do measurably worse than the original."
    if gate.get("status") == "generation_warning":
        said = "Its test answers failed a check, which holds it back."
    elif gate.get("blocks_export") or gate.get("status") == "blocked":
        said = "On these checks it did measurably worse than the original."
    elif gate.get("status") == "regressed":
        said = "On your own examples it did worse than the original, which holds it back."
    return {
        "plain": [summary.gate_words(line) for line in (*plain, said)],
        "blocks_export": bool(gate.get("blocks_export")) or summary.worse(gate),
    }


def _conversion_kernels(documents: list[Payload]) -> Payload | None:
    """Whether the first check that says so ran on the fast GPU code or on plain PyTorch."""
    used = next(
        (part(doc, "kernels") for doc in documents if part(part(doc, "kernels"), "kernels")), None
    )
    if used is None:
        return None

    def speed(*parts: str) -> str:
        return "torch" if "torch" in [used["kernels"].get(p, "torch") for p in parts] else "fast"

    return {
        "device": used.get("device"),
        "convolution": speed("conv", "conv_update"),
        "attention": speed("chunk", "recurrent"),
        "error": used.get("causal_conv1d_error") or None,
    }


def _conversion_documents(report: Path) -> Payload:
    manifest = read_json(report / "convert_manifest.json")
    chat = read_json(report / "chat_check.json")
    long_context = read_json(report / "niah_report.json")
    transfer = part(manifest, "transfer")
    shown = {key: manifest.get(key) for key in _CONVERSION_FACTS}
    shown["num_layers"] = transfer.get("num_layers")
    for layers in ("full_attention_layers", "linear_attention_layers"):
        shown[layers] = len(transfer.get(layers) or ())
    return {
        "manifest": shown if manifest else None,
        "chat_check": chat or None,
        "niah": long_context or None,
        "gates": summary.convert_gates(report),
        "verdict": _conversion_verdict(report / "against-1"),
        "kernels": _conversion_kernels([manifest, long_context, chat]),
    }


@jobs.get("/v0/jobs/{job_id}/documents")
def get_job_documents(ctx: Ctx, job: Job) -> Payload:
    report = Path(job["report"])
    refusal_file = ctx.store.refusal_path(job["id"])
    running = job["status"] != "finished"
    convert = job["kind"] == "convert"
    receipt, said = _receipt_document(report / "against-1" if convert else report)
    search = _search_document(report)
    return {
        "receipt": receipt,
        "gate_plain": said,
        "search": search,
        "tries": _search_tries(report, search) if search else None,
        "refusal": read_json(refusal_file) or None if job["exit_code"] else None,
        "recipe": _recipe_text(job, refusal_file.parent),
        "quantized": summary.quantized(report, running=running),
        "pipeline": summary.pipeline_plan(report, running=running),
        **({"convert": _conversion_documents(report)} if convert else {}),
    }


def _explained(folder: Path) -> tuple[int, list[str], Payload | None]:
    """What `actuator explain` ends with, prints and reads for a folder."""
    read, code = explained(folder)
    document = _publishable(read.brief()) if read.kind == "run" else dict(read.document)
    read.document["integrity_problems"] = list(read.problems)
    plain = read.plain()
    lines = plain if read.kind == "pipeline" else read.text()
    if read.problems and read.kind in ("run", "pipeline"):
        what = "pipeline" if read.kind == "pipeline" else "evidence"
        failed = f"Integrity check failed: one or more recorded {what} files no longer match."
        lines = [*lines, failed]
        plain = [narrate.PLAIN_UNVERIFIED, *plain] if read.kind == "run" else plain
    return 2 if read.problems else code, lines, {**document, "plain": plain}


@jobs.get("/v0/jobs/{job_id}/explain")
def explain_job(job: Job) -> Payload:
    """What `actuator explain` prints for the job's folder, and the record it prints it from."""
    try:
        code, lines, document = _explained(Path(job["report"]))
        return {"exit_code": code, "lines": lines, "document": document}
    except Exception as exc:
        said = str(exc) if isinstance(exc, ActuatorRefusal) else f"{type(exc).__name__}: {exc}"
        return {"exit_code": 2, "lines": [said], "document": None}


def _too_big(plan: Payload, message: str) -> Payload:
    """A conversion's memory refusal, with every lighter setting its message names."""
    peak = plan["memory"]["peak_gib"]
    free = plan["free_gib"]
    device = plan["device"]
    where = "this graphics card" if device.startswith("cuda") else "this computer"
    said = (
        f"Converting this model needs more memory than {where} has free. Its own estimate is about "
        f"{peak:.1f} GiB at its peak, about {_need_gib(plan['memory']):.1f} GiB with the room it "
        f"needs to work; {free:.1f} GiB is free."
    )
    lighter = [{"set": change} for flags, change in _LIGHTER.items() if flags in message]
    smaller = re.search(r"--micro-batch (\d+) \(about ", message)
    if smaller:
        lighter.append({"set": {"micro_batch": int(smaller.group(1))}})
    return {
        "schema": SCHEMA,
        "code": "out_of_memory",
        "plain": said,
        "message": message,
        "facts": {"peak_gib": peak, "free_gib": free, "device": device},
        "remedies": [{"choose": "model"}, *lighter],
    }


def _dry_run(argv: list[str], folder: Path) -> tuple[Payload | None, Payload | None]:
    """A conversion's plan from `actuator convert --dry-run`, or why it cannot start."""
    refusal_file = folder / "refusal.json"
    try:
        done = subprocess.run(
            [sys.executable, "-m", "actuator.cli", *argv, "--dry-run"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=CONVERT_PLAN_SECONDS,
            check=False,
            env={**os.environ, "ACTUATOR_REFUSAL_FILE": str(refusal_file)},
        )
        if done.returncode == 0:
            return json.JSONDecoder().raw_decode(done.stdout, done.stdout.index("{"))[0], None
    except subprocess.TimeoutExpired:
        raise ActuatorRefusal(
            f"The check took over {CONVERT_PLAN_SECONDS} seconds. Nothing was started."
        ) from None
    except ValueError:
        raise ActuatorRefusal("Checking this conversion printed no plan.") from None
    said = [line for line in done.stderr.splitlines() if line.strip()]
    failed = f"Checking this conversion failed before anything started ({done.returncode}): "
    unknown = {
        "schema": SCHEMA,
        "code": "refused",
        "message": (failed + " ".join(said[-1:]))[:600],
        "facts": {"exit_code": done.returncode},
        "remedies": [],
    }
    return None, read_json(refusal_file) or unknown


@jobs.post("/v0/convert/plan")
async def post_convert_plan(ctx: Ctx, body: Body) -> Payload:
    def check() -> Payload:
        request = {**body, "kind": "convert"}
        command = None
        with tempfile.TemporaryDirectory(prefix="actuator-convert-plan-") as made:
            folder = Path(made)
            try:
                source, _, flags = job_request("convert", request, folder)
                argv = [*KINDS["convert"].verb, str(source), *flags]
                command = shlex.join(["actuator", *argv])
                argv += ["--out", str(folder / "out")]
                parse_argv(argv)
                refuse_unequipped("convert", request, None)
            except ActuatorRefusal as exc:
                return {"plan": None, "refused": refusal_record(exc), "command": command}
            plan, refused = _dry_run(argv, folder)
        if plan is not None:
            fits = plan.get("fits")
            if isinstance(fits, str):
                refused = _too_big(plan, fits)
        return {"plan": plan, "refused": refused, "command": command}

    return await in_thread(ctx, check)


@export.get("/v0/jobs/{job_id}/export/options")
def get_export_options(ctx: Ctx, job: Job) -> Payload:
    shown = shown_job(ctx.store, job)
    kept = summary.kept(job) if shown["ended"] in ("completed", "stopped") else None
    beside = kept is not None and (kept[0].parent / "receipt.json").is_file()
    record = summary.verified(kept[0].parent if beside else Path(job["report"]))
    return export_options(shown, kept=kept, verified=record)


def _quality(ctx: Context, job: Payload) -> Payload:
    report = Path(job["report"])
    folders: list[Path] = []
    if shown_job(ctx.store, job)["ended"] in ("completed", "stopped"):
        if job["kind"] == "export":
            folders = [report]
        elif any((report / RUN_GGUF).glob("*.gguf")):
            folders = [report / RUN_GGUF]
        elif job["kind"] in ("pipeline", "resume"):
            folders = gguf_folders(report)
    return gguf_quality(folders, trimmed=ran_trimmed(job))


@export.get("/v0/jobs/{job_id}/quality")
async def get_job_quality(ctx: Ctx, job: Job) -> Payload:
    return await asyncio.get_running_loop().run_in_executor(_COMPARERS, _quality, ctx, job)


def _gguf_form(job: Payload) -> str:
    """What to call a GGUF export: its type, or what decided each tensor's."""
    from actuator.actuators.quantize import GGUF_DEFAULT

    request = part(job, "request")
    if any(request.get(key) is not None for key in ("target_vram", "max_kld", "allocation")):
        mask = read_json(Path(job["report"]) / "allocation-mask.json")
        base = str(mask.get("base_quant") or mask.get("base_type") or "").upper()
        return "-".join(filter(None, ("dynamic", base or request.get("target_vram"))))
    types = str(request.get("quant") or GGUF_DEFAULT).split(",")
    return types[0].strip().upper() if len(types) == 1 else "gguf"


def _download_name(ctx: Context, job: Payload, kind: str) -> str:
    if job["kind"] != "export":
        return sanitize_filename(f"{job['id']}-{kind.strip().lower().replace('_', '-')}")
    form = export_form(part(job, "request"))
    number = (ctx.store.origin(job["id"]) or {}).get("run_number")
    words = [job.get("project") or "actuator", f"run-{number}" if number else ""]
    words.append(_gguf_form(job) if form == "gguf" else form)
    return sanitize_filename(re.sub(r"[/\\]", "_", "-".join(filter(None, words))))


def _step_made(report: Path, receipt: Payload, target: Path) -> bool:
    """Whether ``target`` is still what the step of a run made before 0.4.0 recorded."""
    from actuator.actuators.export import _digest, _files
    from actuator.recipes.pipeline.types import STAGE_RECEIPT_FILE

    for step in reversed(receipt.get("stages") or ()):
        record = report / str(step.get("receipt_path"))
        step = {**step, **(read_json(record) or {})}
        made = str(step.get("output_artifact"))
        if target not in ((record.parent / made).resolve(), (report / made).resolve()):
            continue
        if target.is_file():
            return step.get("artifact_digest") == digest_file(target)
        files = _files(target)
        if record.resolve().parent == target:  # hashed before the step's own receipt was written
            for own in (STAGE_RECEIPT_FILE, f"{STAGE_RECEIPT_FILE}.sha256"):
                files.pop(own, None)
        return step.get("artifact_digest") == _digest(files)
    return False


def _changed(report: Path, target: Path) -> list[str]:
    """Why a pipeline's files are not the ones its receipt recorded; empty when they are."""
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.specialist.policy import verify_bundle_manifest

    receipt = read_json(report / "receipt.json")
    if receipt.get("schema") == PIPELINE_SCHEMA:
        same = _step_made(report, receipt, target)
        return [*read_report(report).problems, *([] if same else ["artifact digest mismatch"])]
    made = part(receipt, "export")
    if not made.get("performed") or made.get("blocked"):
        return ["export was not performed"]
    if made.get("path") and (report / Path(made["path"]).expanduser()).resolve() != target:
        return ["artifact path mismatch"]
    recorded = str(made.get("digest") or made.get("artifact_digest"))
    if recorded.startswith("sha256:"):
        live = inspect_artifact(target)
        if made.get("files") and sorted(live.files) != sorted(map(str, made["files"])):
            return ["file list mismatch"]
        same = recorded == live.digest or (target.is_file() and recorded == digest_file(target))
        return [] if same else ["artifact digest mismatch"]
    kind = str(receipt.get("artifact_kind") or made.get("mode")).strip().lower()
    if not kind.endswith("_bundle"):
        return ["missing recorded export digest"]
    verify_bundle_manifest(target, expected_kind=kind.removesuffix("_bundle"))
    return [f"unlisted file in bundle: {name}" for name in open_sealed(target).extra]


def _holder(ctx: Context, job: Payload, target: Path) -> Path:
    """The folder that holds ``target``: the job's, or that of a run it resumed."""
    here: Payload | None = job
    while here and not target.resolve().is_relative_to(Path(here["report"]).resolve()):
        earlier = part(here, "request").get("job") if here["kind"] == "resume" else None
        here = ctx.store.get(str(earlier))
    return Path((here or job)["report"])


def _refuse_unsendable(job: Payload, *, harness: bool) -> None:
    """Refuse a job that has nothing to send, or whose checks do not stand behind it."""
    export = job["kind"] == "export"
    if not export and not harness and job["kind"] not in ("pipeline", "resume"):
        raise ActuatorRefusal("This job made no files to download. Nothing was sent.")
    what = "This export" if export else "This run"
    files = "files" if export else "delivery archive"
    if job["status"] != "finished":
        raise NotFinished(f"{what} has not finished: its {files} can be downloaded once it has.")
    if job["ended"] not in (("completed",) if export else ("completed", "stopped")):
        how = _ENDED.get(job["ended"] or "", "did not finish")
        raise ActuatorRefusal(f"{what} {how}, so it has no {files} to download. Nothing was sent.")
    report = Path(job["report"])
    if not export and not (summary.verified(report) or {}).get("ok"):
        why = "This run's receipt does not verify: files it rests on changed or are missing"
        raise ActuatorRefusal(f"{why}. Nothing was sent.", code="unverified")
    if not export and held_back(report):
        why = "This run's ship-gate held its delivery archive back"
        raise ActuatorRefusal(f"{why}. Nothing was sent.", code="ship_gate_blocked")


def _download_of(ctx: Context, job_id: str) -> download.Download:
    """The verified file or folder a job sends, or why it sends none."""
    from actuator.eval.harness_verdict import verify_harness_bundle

    job = shown_job(ctx.store, found(ctx.store.get(job_id), f"no job {job_id}"))
    report = Path(job["report"])
    kind = str(job.get("artifact_kind") or "")
    bundle = report / "bundle"
    patch = report / "harness_patch"
    bundled = os.path.lexists(bundle)
    harness = kind in ("bundle", "harness_patch") or bundled or os.path.lexists(patch)
    _refuse_unsendable(job, harness=harness)
    holder = report
    wrong: list[str] = []
    try:
        if job["kind"] == "export" or not harness:
            made = summary.pipeline_artifact(report) if job["kind"] != "export" else None
            made = found(made or job.get("artifact"), _GONE)
            target = Path(made["path"])
            kind = made.get("kind") or kind or "artifact"
            if job["kind"] != "export":
                holder = _holder(ctx, job, target)
                wrong = _changed(report, target.resolve(strict=True))
        elif bundled and (kind == "bundle" or not os.path.lexists(patch)):
            target = bundle
            kind = kind or str(read_json(bundle / "bundle_manifest.json").get("artifact_kind"))
            wrong = verify_harness_bundle(bundle)[1]
        else:
            target = patch
            kind = "harness-patch"
            wrong = summary.verify_harness_patch_dir(report, patch)[1]
        if not wrong:
            return download.plan(target, holder, _download_name(ctx, job, kind))
    except FileNotFoundError:
        raise NotFound(_GONE) from None
    except (ActuatorRefusal, OSError, ValueError, RuntimeError) as exc:
        wrong = [str(exc)]
    raise ActuatorRefusal(
        f"This {kind.replace('_', ' ')} failed integrity verification ({'; '.join(wrong[:3])}), "
        "so it is not sent. Nothing was sent.",
        code="bundle_unverified",
    )


@export.get(
    "/v0/jobs/{job_id}/artifact",
    response_class=Response,
    responses={
        200: {
            "description": "The export's GGUF file or export/bundle/harness-patch .zip",
            "content": {"application/octet-stream": {}, "application/zip": {}},
        }
    },
)
def get_job_artifact(ctx: Ctx, job_id: str) -> Response:
    sent = _download_of(ctx, job_id)
    headers = {
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Accept-Ranges": "none",
        "Content-Length": str(sent.size),
        "Content-Disposition": f'attachment; filename="{sent.name}"',
    }
    if sent.zipped:
        frames = download.zip_stream(sent)
        return StreamingResponse(frames, media_type="application/zip", headers=headers)
    try:
        frames = download.file_stream(sent, sent.files[0].open())
    except FileNotFoundError:
        raise NotFound(_GONE) from None
    return StreamingResponse(frames, media_type="application/octet-stream", headers=headers)


@export.post("/v0/jobs/{job_id}/artifact/ticket")
def post_artifact_ticket(ctx: Ctx, job_id: str) -> Payload:
    sent = _download_of(ctx, job_id)
    ticket = ctx.tickets.issue(job_id)
    return {
        "ticket": ticket,
        "url": f"/v0/jobs/{quote(job_id, safe='')}/artifact?ticket={ticket}",
        "expires_in": ctx.tickets.seconds,
        "name": sent.name,
        "size_bytes": sent.size,
    }
