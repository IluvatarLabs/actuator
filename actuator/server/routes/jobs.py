# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Projects, jobs CRUD, lifecycle controls, logs/metrics/diff/regrade, and SSE event streams."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal
from actuator.server.corpus import (
    collect_secret_values,
    normalize_corpus_pull_request,
    sanitize_secret_text,
)
from actuator.server.jobs import Stopping, _now, parse_surgery_event, tail_file
from actuator.server.routes import (
    PROGRESS_SECONDS,
    ServerContext,
    _NotFound,
    error_payload,
    finite_response,
    json_object,
    projects_payload,
    require_job,
    run_daemon,
    shown_job,
    shown_message,
    sse_frame,
)
from actuator.server.routes.job_artifacts import convert_plan, explain_in_process, job_documents
from actuator.server.summary import CONVERT_PROGRESS

try:
    from fastapi import Request
    from fastapi.responses import Response
except ModuleNotFoundError:
    Request = Any
    Response = Any


def _after(value: str | None) -> int:
    given = "0" if value is None else value
    if not given.isdecimal():
        raise ActuatorRefusal(f"after is a row number, 0 or more, not {given!r}")
    return int(given)


def _read_log(job: dict[str, Any], path: Path, after: int) -> dict[str, Any]:
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    lines = text.split("\n")
    tail = lines.pop()
    if tail and job["status"] == "finished":
        lines.append(tail)
    return {
        "lines": [ln.rstrip("\r").rsplit("\r", 1)[-1] for ln in lines[after:]],
        "next": len(lines),
    }


def _read_rows(path: Path, after: int) -> dict[str, Any]:
    text = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    complete = text.split("\n")[:-1]
    parsed = []
    for ln in complete[after:]:
        if ln.strip():
            with suppress(ValueError):
                parsed.append(json.loads(ln))
    return {"rows": parsed, "next": len(complete)}


def _metrics_path(job: dict[str, Any]) -> Path:
    return Path(job["report"]) / (
        CONVERT_PROGRESS if job.get("kind") == "convert" else "metrics.jsonl"
    )


def _find_diff_path(ctx: ServerContext, job: dict[str, Any]) -> Path | None:
    from actuator.diff.report import DIFF_FILENAME

    report = Path(job["report"])
    cands = (
        [report / DIFF_FILENAME, report / "diff" / DIFF_FILENAME]
        if job.get("kind") == "diff"
        else [report / "diff" / DIFF_FILENAME, report / DIFF_FILENAME]
    )
    for p in cands:
        if p.is_file():
            return p
    if job.get("kind") != "diff":
        res_rep = report.resolve(strict=False)
        for other in ctx.store.jobs():
            if other.get("kind") != "diff" or other.get("status") != "finished":
                continue
            matches = (other.get("request") or {}).get("job") == job["id"]
            if not matches and isinstance(other.get("source"), str) and other["source"]:
                with suppress(OSError, ValueError):
                    matches = Path(other["source"]).resolve(strict=False).is_relative_to(res_rep)
            if matches:
                cd = Path(other["report"]) / DIFF_FILENAME
                if cd.is_file():
                    return cd
    return None


def _read_verified_diff(diff_path: Path) -> dict[str, Any]:
    from actuator.diff.report import DIFF_SCHEMA, verify_diff_report

    ok, probs = verify_diff_report(diff_path)
    try:
        loaded = json.loads(diff_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        loaded = None
    doc: dict[str, Any] = dict(loaded) if isinstance(loaded, dict) else {"schema": DIFF_SCHEMA}
    doc["integrity_problems"] = [] if ok else list(probs)
    return doc


def _drain_jsonl(buf: str, raw: bytes) -> tuple[str, list[dict[str, Any]]]:
    if not raw:
        return buf, []
    parts = (buf + raw.decode("utf-8", "replace")).split("\n")
    rest = parts.pop()
    items = []
    for ln in parts:
        if ln.strip():
            with suppress(ValueError):
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    items.append(obj)
    return rest, items


def _surgery_frames(rows_in: Iterable[dict[str, Any]], seen_trials: set[int]) -> list[bytes]:
    frames: list[bytes] = []
    for item in rows_in:
        parsed = parse_surgery_event(item)
        if parsed is None:
            continue
        tnum = parsed.get("trial")
        if isinstance(tnum, int) and not isinstance(tnum, bool):
            if tnum in seen_trials:
                continue
            seen_trials.add(tnum)
        frames.append(sse_frame("surgery.trial", parsed))
    return frames


def _parse_json_dict(line: str) -> dict[str, Any] | None:
    s = line.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


async def _job_sse_stream(
    ctx: ServerContext, job_id: str, job: dict[str, Any], request: Any, log_offset: int
) -> AsyncIterator[bytes]:
    report = Path(job["report"])
    rep_ev = report / "events.jsonl"
    job_ev = ctx.store.events_path(job_id)
    distinct = job_ev.resolve(strict=False) != rep_ev.resolve(strict=False)
    watched = (
        ctx.store.log_path(job_id),
        _metrics_path(job),
        report / "phases.jsonl",
        report / "completions.jsonl",
        rep_ev,
        job_ev,
    )
    offsets = [max(0, log_offset), 0, 0, 0, 0, 0]
    bufs = ["", "", "", "", "", ""]
    seen_trials: set[int] = set()
    last_sig: tuple[Any, ...] | None = None

    while True:
        if await request.is_disconnected():
            break
        cur = await asyncio.to_thread(ctx.store.get, job_id)
        if cur is None:
            yield sse_frame("deleted", {"id": job_id})
            break
        shown = await asyncio.to_thread(shown_job, ctx.store, cur)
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
        if sig != last_sig:
            last_sig = sig
            yield sse_frame("status", {"job": shown})

        snap = tuple(offsets)
        tails = await asyncio.to_thread(
            lambda s=snap: [
                (b"", off) if (i == 5 and not distinct) else tail_file(p, off)
                for i, (p, off) in enumerate(zip(watched, s, strict=True))
            ]
        )
        chunks = [c for c, _ in tails]
        offsets = [o for _, o in tails]

        for idx in (4, 5):
            bufs[idx], rows = _drain_jsonl(bufs[idx], chunks[idx])
            for fr in _surgery_frames(rows, seen_trials):
                yield fr
        if chunks[0]:
            parts = (bufs[0] + chunks[0].decode("utf-8", "replace")).split("\n")
            bufs[0] = parts.pop()
            if parts:
                cleaned = [ln.rstrip("\r").rsplit("\r", 1)[-1] for ln in parts]
                yield sse_frame("log", {"lines": cleaned, "offset": offsets[0]})
                out_ev = [o for ln in cleaned if (o := _parse_json_dict(ln)) is not None]
                for fr in _surgery_frames(out_ev, seen_trials):
                    yield fr
        for idx, ev_name in ((1, "metric"), (2, "phase"), (3, "completion")):
            bufs[idx], rows = _drain_jsonl(bufs[idx], chunks[idx])
            for row in rows:
                yield sse_frame(ev_name, {"row": row})

        if shown["status"] == "finished":
            for tb in (bufs[4], bufs[5]):
                o = _parse_json_dict(tb)
                if o is not None:
                    for fr in _surgery_frames([o], seen_trials):
                        yield fr
            if bufs[0]:
                yield sse_frame("log", {"lines": [bufs[0]], "offset": offsets[0]})
                o = _parse_json_dict(bufs[0])
                if o is not None:
                    for fr in _surgery_frames([o], seen_trials):
                        yield fr
            yield sse_frame("done", {"job": shown})
            break
        try:
            await ctx.stopping.wait(timeout=0.25)
        except Stopping:
            break


def register_job_routes(app: Any, ctx: ServerContext) -> None:
    """Register projects, jobs CRUD, lifecycle, logs/metrics/documents/diff/regrade, and SSE streams."""
    from fastapi.responses import Response, StreamingResponse

    @app.get("/v0/projects", tags=["Projects"], response_model=None)
    async def get_projects():
        return finite_response({"projects": await asyncio.to_thread(projects_payload, ctx.store)})

    @app.post("/v0/projects/rename", tags=["Projects"], response_model=None)
    async def post_rename_project(request: Request):
        body = await json_object(request)
        renamed = await asyncio.to_thread(
            ctx.store.rename_project, body.get("name"), body.get("to")
        )
        if renamed is None:
            raise _NotFound(f"no project {body.get('name')!r}")
        return finite_response(renamed)

    @app.get("/v0/jobs", tags=["Jobs"], response_model=None)
    async def get_jobs(project: str | None = None):
        listed = await asyncio.to_thread(
            lambda: [shown_job(ctx.store, j) for j in ctx.store.jobs(project=project)]
        )
        return finite_response({"jobs": listed, "quarantined": list(ctx.store.quarantined)})

    @app.post("/v0/jobs", tags=["Jobs"], status_code=201, response_model=None)
    async def post_jobs(request: Request):
        body = await json_object(request)
        if body.get("kind") == "corpus-pull":
            hcreds = {
                k: v
                for k in ("x-sitrep-token", "x-provider-token")
                if (v := request.headers.get(k))
            }
            sanitized, creds = await asyncio.to_thread(
                normalize_corpus_pull_request, body, header_credentials=hcreds
            )
            secrets = collect_secret_values(creds)
            try:
                created = await asyncio.to_thread(ctx.store.create, sanitized, credentials=creds)
            except ActuatorRefusal as exc:
                if secrets:
                    raise ActuatorRefusal(
                        sanitize_secret_text(str(exc), secrets),
                        code=exc.code,
                        facts=exc.facts,
                        remedies=exc.remedies,
                    ) from None
                raise
        else:
            created = await asyncio.to_thread(ctx.store.create, body)
        return finite_response(shown_job(ctx.store, created), status_code=201)

    @app.get("/v0/jobs/{job_id}", tags=["Jobs"], response_model=None)
    async def get_job(job_id: str):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)
        return finite_response(await asyncio.to_thread(shown_job, ctx.store, job))

    @app.delete("/v0/jobs/{job_id}", tags=["Jobs"], status_code=204, response_class=Response)
    def delete_job(job_id: str) -> None:
        if not ctx.store.remove(job_id):
            raise _NotFound(f"no job {job_id}")

    @app.post("/v0/jobs/{job_id}/cancel", tags=["Jobs"], response_model=None)
    async def post_cancel_job(job_id: str):
        await asyncio.to_thread(require_job, ctx.store, job_id)
        return finite_response(
            shown_job(ctx.store, await asyncio.to_thread(ctx.store.cancel, job_id), job_id)
        )

    @app.post("/v0/jobs/{job_id}/stop", tags=["Jobs"], response_model=None)
    async def post_stop_job(job_id: str):
        await asyncio.to_thread(require_job, ctx.store, job_id)
        return finite_response(
            shown_job(ctx.store, await asyncio.to_thread(ctx.store.stop, job_id), job_id)
        )

    @app.post("/v0/jobs/{job_id}/resume", tags=["Jobs"], response_model=None)
    async def post_resume_job(job_id: str):
        await asyncio.to_thread(require_job, ctx.store, job_id)
        return finite_response(
            shown_job(ctx.store, await asyncio.to_thread(ctx.store.resume, job_id), job_id)
        )

    @app.post("/v0/convert/plan", tags=["Jobs"], response_model=None)
    async def post_convert_plan(request: Request):
        body = await json_object(request)
        try:
            return finite_response(await run_daemon(convert_plan, body, stopping=ctx.stopping))
        except Stopping:
            return finite_response(
                error_payload("refused", "the server is stopping"), status_code=503
            )

    @app.get("/v0/jobs/{job_id}/log", tags=["Jobs"], response_model=None)
    def get_job_log(job_id: str, after: str | None = None):
        job = require_job(ctx.store, job_id)
        return finite_response(_read_log(job, ctx.store.log_path(job_id), _after(after)))

    @app.get("/v0/jobs/{job_id}/metrics", tags=["Jobs"], response_model=None)
    def get_job_metrics(job_id: str, after: str | None = None):
        job = require_job(ctx.store, job_id)
        return finite_response(_read_rows(_metrics_path(job), _after(after)))

    @app.get("/v0/jobs/{job_id}/documents", tags=["Jobs"], response_model=None)
    async def get_job_documents(job_id: str):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)
        return finite_response(
            await asyncio.to_thread(job_documents, job, ctx.store.refusal_path(job_id))
        )

    @app.get("/v0/jobs/{job_id}/explain", tags=["Jobs"], response_model=None)
    async def get_job_explain(job_id: str):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)
        return finite_response(await asyncio.to_thread(explain_in_process, Path(job["report"])))

    @app.get("/v0/jobs/{job_id}/diff", tags=["Jobs"], response_model=None)
    async def get_job_diff(job_id: str):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)
        dp = await asyncio.to_thread(_find_diff_path, ctx, job)
        if dp is None:
            raise _NotFound(f"No model diff has been computed yet for job {job_id}")
        return finite_response(await asyncio.to_thread(_read_verified_diff, dp))

    @app.post("/v0/jobs/{job_id}/regrade", tags=["Jobs"], response_model=None)
    async def post_job_regrade(job_id: str, request: Request):
        body = await json_object(request)
        verifier = body.get("verifier")
        group_col = body.get("group_col", "eval_name")
        if verifier is not None and (not isinstance(verifier, str) or not verifier.strip()):
            raise ActuatorRefusal("verifier names the checker, such as env:math-verify")
        if not isinstance(group_col, str) or not group_col.strip():
            raise ActuatorRefusal(
                "group_col names the column answers are grouped by, such as eval_name"
            )
        job = await asyncio.to_thread(require_job, ctx.store, job_id)
        if job.get("status") != "finished":
            raise ActuatorRefusal(
                (
                    "This run has not ended, so there are no answers to score again yet. "
                    "Wait until it ends."
                )
            )
        if not job.get("report") or not await asyncio.to_thread(Path(job["report"]).is_dir):
            raise ActuatorRefusal(
                (
                    "This run kept no answers to the examples held back from training, so "
                    "there is nothing to score again."
                )
            )

        def _regrade() -> dict[str, Any]:
            from actuator.eval.regrade import regrade_run

            return regrade_run(
                Path(job["report"]),
                verifier=verifier.strip() if isinstance(verifier, str) else None,
                group_col=group_col.strip(),
            )

        try:
            return finite_response(await run_daemon(_regrade, stopping=ctx.stopping))
        except Stopping:
            return finite_response(
                error_payload("refused", "the server is stopping"), status_code=503
            )
        except Exception as exc:
            ref = as_refusal(exc)
            if ref is None:
                raise
            raise ref from exc

    @app.get("/v0/events", tags=["Streaming"], response_model=None)
    async def stream_global_events(request: Request):
        async def _gen() -> AsyncIterator[bytes]:
            sub = ctx.store.events.subscribe()
            _, queue = sub
            sig_of = lambda item: (item.get("progress"), item.get("pipeline_steps"))
            sent: dict[str, Any] = {}
            quiet = 0.0
            try:
                jobs = await asyncio.to_thread(
                    lambda: [shown_job(ctx.store, j) for j in ctx.store.jobs()]
                )
                yield sse_frame(
                    "connected",
                    {
                        "jobs": jobs,
                        "projects": await asyncio.to_thread(projects_payload, ctx.store),
                        "quarantined": list(ctx.store.quarantined),
                    },
                )
                sent = {j["id"]: sig_of(j) for j in jobs if j["status"] == "running"}
                while not await request.is_disconnected():
                    try:
                        msg = await ctx.stopping.wait(queue.get(), timeout=PROGRESS_SECONDS)
                    except Stopping:
                        break
                    except TimeoutError:
                        moved = False
                        for j in [
                            x
                            for x in await asyncio.to_thread(ctx.store.jobs)
                            if x["status"] == "running"
                        ]:
                            s = await asyncio.to_thread(shown_job, ctx.store, j)
                            cs = sig_of(s)
                            if sent.get(j["id"]) != cs:
                                sent[j["id"]], moved = cs, True
                                yield sse_frame(
                                    "job.updated", {"type": "job.updated", "at": _now(), "job": s}
                                )
                        quiet = 0.0 if moved else quiet + PROGRESS_SECONDS
                        if quiet >= 15.0:
                            quiet = 0.0
                            yield b": keepalive\n\n"
                        continue
                    smsg = await asyncio.to_thread(shown_message, ctx.store, msg)
                    jb = smsg.get("job")
                    if isinstance(jb, Mapping):
                        if jb.get("status") == "running":
                            sent[jb["id"]] = sig_of(jb)
                        else:
                            sent.pop(jb["id"], None)
                    yield sse_frame(msg["type"], smsg)
            finally:
                ctx.store.events.unsubscribe(sub)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v0/jobs/{job_id}/stream", tags=["Streaming"], response_model=None)
    async def stream_job(job_id: str, request: Request, log_offset: int = 0):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)
        return StreamingResponse(
            _job_sse_stream(ctx, job_id, job, request, log_offset),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
