# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Job documents, explain, convert plan, export options/quality, and artifact download routes."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import quote

from actuator.errors import ActuatorRefusal, refusal_record
from actuator.server import download
from actuator.server.exports import RUN_GGUF, export_options, export_quality
from actuator.server.jobs import COMMANDS, KEEPS, job_request, parse_argv
from actuator.server.routes import (
    MAX_VALIDATE_SOURCE_YAML_BYTES,
    ServerContext,
    _NotFound,
    finite_response,
    require_job,
    shown_job,
)
from actuator.server.routes._job_artifacts_download import (
    _GONE,
    _SPECIALIST_MANIFEST_KINDS as _SPECIALIST_MANIFEST_KINDS,
    _download_name as _download_name,
    _download_of,
    _job_vocab_trimmed,
    _pipeline_v1_digest as _pipeline_v1_digest,
    _plan_download as _plan_download,
    _resume_download_root as _resume_download_root,
    _verify_manifest_bundle as _verify_manifest_bundle,
    _verify_pipeline_artifact as _verify_pipeline_artifact,
)
from actuator.server.summary import gate_words, verified

_QUALITY_THREADS = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="actuator-quality"
)
CONVERT_PLAN_TIMEOUT = 180.0
_LIGHTER = {
    "--stage2-mode linear_only": {"stage2_mode": "linear_only"},
    "--chat-tokens 0": {"chat_tokens": "0"},
}
_SMALLER = re.compile(r"--micro-batch (\d+) \(about ")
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
    return [_scrub_redteam(x) for x in obj] if isinstance(obj, list) else obj


def _redact_redteam(doc: dict[str, Any]) -> None:
    if isinstance(doc.get("redteam"), dict):
        doc["redteam"] = _scrub_redteam(doc["redteam"])


def _read_pipeline_receipt(report: Path) -> dict[str, Any] | None:
    rf = report / "receipt.json"
    if not rf.is_file():
        return None
    try:
        raw = json.loads(rf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if (isinstance(raw, dict) and raw.get("schema") == "actuator.pipeline/v1") else None


def _convert_kernels(*reports: Any) -> dict[str, Any] | None:
    for rep in reports:
        held = rep.get("kernels") if isinstance(rep, dict) else None
        rules = held.get("kernels") if isinstance(held, dict) else None
        if isinstance(rules, dict):
            return {
                "device": held.get("device"),
                "convolution": "fast"
                if (
                    rules.get("conv", "torch") != "torch"
                    and rules.get("conv_update", "torch") != "torch"
                )
                else "torch",
                "attention": "fast"
                if (
                    rules.get("chunk", "torch") != "torch"
                    and rules.get("recurrent", "torch") != "torch"
                )
                else "torch",
                "error": held.get("causal_conv1d_error") or None,
            }
    return None


def _convert_documents(report: Path) -> dict[str, Any]:
    from actuator.server.summary import _regressed, convert_gates

    def read(name: str) -> Any:
        with suppress(OSError, ValueError):
            found = json.loads((report / name).read_text(encoding="utf-8"))
            return found if isinstance(found, dict) else None
        return None

    manifest = read("convert_manifest.json")
    shown = None
    if manifest is not None:
        tr = manifest.get("transfer") if isinstance(manifest.get("transfer"), dict) else {}
        shown = {
            **{
                k: manifest.get(k)
                for k in (
                    "source_model",
                    "device",
                    "kv_cache_reduction_factor",
                    "plan",
                    "stages",
                    "elapsed_sec",
                    "trained_sec",
                )
            },
            "num_layers": tr.get("num_layers"),
            "full_attention_layers": len(tr.get("full_attention_layers") or []),
            "linear_attention_layers": len(tr.get("linear_attention_layers") or []),
        }
    verdict = None
    rec = report / "against-1"
    if (rec / "receipt.json").is_file():
        try:
            from actuator.audit.narrate import plain_gate, render_receipt_plain
            from actuator.audit.receipt import read_receipt, verify_receipt

            doc = read_receipt(rec)
            if verify_receipt(rec, doc)[1]:
                verdict = {
                    "plain": [],
                    "blocks_export": None,
                    "unreadable": "its record does not verify against the files it rests on",
                }
            else:
                gate = dict(doc.get("ship_gate") or {})
                status = gate.get("status")
                if not isinstance(gate.get("blocks_export"), bool) and not _regressed(gate):
                    verdict = {
                        "plain": [],
                        "blocks_export": None,
                        "unreadable": "its record does not say whether the check passed",
                    }
                else:
                    lines = [ln for ln in render_receipt_plain(doc) if ln != plain_gate(doc)]
                    blocks = bool(gate.get("blocks_export")) or _regressed(gate)
                    tail = (
                        "Its test answers failed a check, which holds it back."
                        if status == "generation_warning"
                        else (
                            "On these checks it did measurably worse than the original."
                            if (gate.get("blocks_export") or status == "blocked")
                            else (
                                (
                                    "On your own examples it did worse than the original, "
                                    "which holds it back."
                                )
                                if status == "regressed"
                                else (
                                    "On these checks it did not do measurably worse than the "
                                    "original."
                                )
                            )
                        )
                    )
                    lines.append(tail)
                    verdict = {"plain": [gate_words(ln) for ln in lines], "blocks_export": blocks}
        except Exception as exc:
            verdict = {"plain": [], "blocks_export": None, "unreadable": " ".join(str(exc).split())}
    chat_check = read("chat_check.json")
    niah = read("niah_report.json")
    return {
        "manifest": shown,
        "chat_check": chat_check,
        "niah": niah,
        "gates": convert_gates(report),
        "verdict": verdict,
        "kernels": _convert_kernels(manifest, niah, chat_check),
    }


def job_documents(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    """Read and verify receipt, search, refusal, recipe, quantized, and pipeline documents."""
    from actuator.server.summary import pipeline_plan, quantized

    report = Path(job["report"])
    convert = job.get("kind") == "convert"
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
        pdoc = _read_pipeline_receipt(record)
        if pdoc is not None:
            from actuator.cli._main import verify_pipeline_receipt

            problems = verify_pipeline_receipt(record, pdoc)
            receipt = {**pdoc, "integrity_problems": problems}
            gate_plain = (
                (
                    "This pipeline's record does not verify: files it rests on changed after "
                    "the pipeline wrote them, so its result cannot be trusted."
                )
                if problems
                else (
                    f"Pipeline {pdoc.get('name') or 'pipeline'} completed "
                    f"{len(pdoc.get('stages') or ())} stage(s)."
                )
            )
        else:
            from actuator.audit.narrate import plain_gate_reason
            from actuator.audit.receipt import read_receipt, verify_receipt

            try:
                receipt = read_receipt(record)
                receipt["integrity_problems"] = verify_receipt(record, receipt)[1]
            except Exception as exc:
                receipt = {"integrity_problems": [f"{record / 'receipt.json'}: unreadable ({exc})"]}
            if receipt["integrity_problems"]:
                gate_plain = (
                    "This run's record does not verify: files it rests on changed after the "
                    "run wrote them, or it cannot be read, so what its check found cannot be "
                    "trusted."
                )
            else:
                try:
                    gate_plain = plain_gate_reason(receipt)
                except Exception:
                    gate_plain = "This run's record cannot be read for what its check found."
            if isinstance(receipt.get("ship_gate"), dict) and isinstance(
                receipt["ship_gate"].get("reason"), str
            ):
                receipt["ship_gate"] = {
                    **receipt["ship_gate"],
                    "reason": gate_words(receipt["ship_gate"]["reason"]),
                }
            _redact_redteam(receipt)

    if (report / "search.json").is_file():
        try:
            from actuator.search.document import read_search, render_search_plain

            search = read_search(report)
            with suppress(AttributeError, KeyError, TypeError, ValueError, IndexError):
                search["plain"] = render_search_plain(search)
        except Exception as exc:
            with suppress(OSError, ValueError):
                search = json.loads((report / "search.json").read_text(encoding="utf-8"))
            search = {
                **(search if isinstance(search, dict) else {}),
                "integrity_problems": [
                    f"{report / 'search.json'}: does not verify ({' '.join(str(exc).split())})"
                ],
            }
    if isinstance(search, dict):
        tries = [
            {
                "number": t.get("number"),
                "settings": t.get("params"),
                "score": t.get("dev_score"),
                "status": t.get("status"),
                "reason": t.get("reason"),
                "duplicate_of": t.get("duplicate_of"),
                "report": str((report / t["report"]).resolve()) if t.get("report") else None,
            }
            for t in search.get("trials") or ()
            if isinstance(t, dict)
        ]

    written = report / "recipe.yaml"
    if not written.is_file():
        written = report / "pipeline.yaml"
    if not written.is_file() and job.get("kind") in ("recipe", "pipeline"):
        pasted = refusal_file.parent / "source.yaml"
        if (
            not pasted.is_symlink()
            and pasted.is_file()
            and pasted.resolve().parent == refusal_file.parent.resolve()
            and pasted.stat().st_size <= MAX_VALIDATE_SOURCE_YAML_BYTES
        ):
            written = pasted
    shown: dict[str, Any] = {
        "receipt": receipt,
        "gate_plain": gate_plain,
        "search": search,
        "tries": tries,
        "refusal": refusal,
        "recipe": written.read_text(encoding="utf-8") if written.is_file() else None,
        "quantized": quantized(report, running=job.get("status") != "finished"),
        "pipeline": pipeline_plan(report, running=job.get("status") != "finished"),
    }
    if convert:
        shown["convert"] = _convert_documents(report)
    return shown


def explain_in_process(report: Path) -> dict[str, Any]:
    """Explain a run, pipeline, or search report in-process."""
    from actuator.audit import narrate

    has_rec = (report / "receipt.json").is_file()
    if has_rec:
        pdoc = _read_pipeline_receipt(report)
        if pdoc is not None:
            from actuator.cli._main import (
                _render_pipeline_plain,
                pipeline_verdicts,
                verify_pipeline_receipt,
            )

            probs = verify_pipeline_receipt(report, pdoc)
            doc = {
                **pdoc,
                "integrity_problems": probs,
                "verdicts": pipeline_verdicts(report, pdoc.get("stages") or ()),
            }
            plain = _render_pipeline_plain(doc)
            lines = [
                *plain,
                *(
                    ["Integrity check failed: one or more recorded pipeline files no longer match."]
                    if probs
                    else []
                ),
            ]
            return {
                "exit_code": 2 if probs else 0,
                "lines": lines,
                "document": {**doc, "plain": plain},
            }
    if not has_rec and (report / "search.json").is_file():
        try:
            from actuator.search import cli as search_cli
            from actuator.search.document import explain_search_dir, render_search_plain

            lines, doc = explain_search_dir(report)
            plain = render_search_plain(doc)
            return {
                "exit_code": 2 if doc.get("integrity_problems") else search_cli.exit_code(doc),
                "lines": list(lines),
                "document": {**doc, "plain": plain},
            }
        except Exception as exc:
            return {"exit_code": 2, "lines": [f"error: {exc}"], "document": None}
    if not has_rec:
        rf = report / "refused.txt"
        msg = (
            (
                "The run was refused and ended with no receipt: "
                f"{rf.read_text(encoding='utf-8').strip()}"
            )
            if rf.is_file()
            else f"No receipt found in {report}"
        )
        return {"exit_code": 2, "lines": [msg], "document": None}
    try:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        brief = narrate.compile_brief(report)
        doc = read_receipt(report)
        checked, v_probs = verify_receipt(report, doc)
        probs = list(brief.evidence) or list(v_probs)
        doc["integrity_problems"] = probs
        _redact_redteam(doc)
        lines = render_receipt(doc, verbose=False) + checked
        plain = [*([narrate.PLAIN_UNVERIFIED] if probs else []), *narrate.render_receipt_plain(doc)]
        payload = {**brief.as_dict(), "plain": plain}
        _redact_redteam(payload)
        if probs:
            lines.append(
                "Integrity check failed: one or more recorded evidence files no longer match."
            )
        code = 2 if (probs or dict(doc.get("ship_gate") or {}).get("blocks_export")) else 0
        return {"exit_code": code, "lines": lines, "document": payload}
    except Exception as exc:
        return {
            "exit_code": 2,
            "lines": [
                str(exc) if isinstance(exc, ActuatorRefusal) else f"{type(exc).__name__}: {exc}"
            ],
            "document": None,
        }


def _fit_refusal(
    plan: dict[str, Any],
    message: str,
    *,
    lead: str = "Converting this model",
    remedies: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    mem = plan.get("memory") if isinstance(plan.get("memory"), dict) else {}
    peak = mem.get("peak_gib")
    free = plan.get("free_gib")
    dev = str(plan.get("device") or "")
    what, room = (
        ("graphics-card memory than is free on this graphics card", "is free on this graphics card")
        if dev.startswith("cuda")
        else (
            ("memory than this Mac has room for", "is the room this Mac has for it")
            if dev.startswith("mps")
            else ("memory than this computer has free", "is this computer's free memory")
        )
    )
    figs = (
        (
            f" Its own estimate is about {peak:.1f} GiB at its peak, about "
            f"{peak * 1.10 + 0.5:.1f} GiB with the room it needs to work; {free:.1f} GiB "
            f"{room}."
        )
        if isinstance(peak, (int, float)) and isinstance(free, (int, float))
        else ""
    )
    lighter = [{"set": ch} for flags, ch in _LIGHTER.items() if flags in message]
    m = _SMALLER.search(message)
    if m:
        lighter.append({"set": {"micro_batch": int(m.group(1))}})
    return {
        "schema": "actuator.refusal/v1",
        "code": "out_of_memory",
        "plain": f"{lead} needs more {what}.{figs}",
        "message": message,
        "facts": {"peak_gib": peak, "free_gib": free, "device": plan.get("device")},
        "remedies": [{"choose": "model"}, *lighter, *(dict(r) for r in remedies)],
    }


def convert_plan(body: dict[str, Any]) -> dict[str, Any]:
    """Run ``actuator convert --dry-run`` in a fresh subprocess and format fit refusals."""
    import actuator.server.jobs as jobs_pkg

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
            jobs_pkg.refuse_unequipped("convert", body, None)
        except ActuatorRefusal as exc:
            shown["refused"] = refusal_record(exc)
            return shown
        ref_file = folder / "refusal.json"
        try:
            done = subprocess.run(
                [sys.executable, "-m", "actuator.cli", *argv, "--dry-run", "--out", out],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=CONVERT_PLAN_TIMEOUT,
                check=False,
                env={**os.environ, "ACTUATOR_REFUSAL_FILE": str(ref_file)},
            )
        except subprocess.TimeoutExpired:
            raise ActuatorRefusal(
                (
                    f"Checking this conversion took longer than {CONVERT_PLAN_TIMEOUT:.0f} "
                    "seconds, so it was stopped. Nothing was started."
                )
            ) from None
        if done.returncode != 0:
            with suppress(OSError, ValueError):
                shown["refused"] = json.loads(ref_file.read_text(encoding="utf-8"))
            if shown["refused"] is None:
                from actuator.errors import SCHEMA

                said = [ln.strip() for ln in done.stderr.splitlines() if ln.strip()]
                last = next((ln for ln in reversed(said) if not ln.startswith("actuator:")), "")
                shown["refused"] = {
                    "schema": SCHEMA,
                    "code": "refused",
                    "message": " ".join(
                        (
                            "Checking this conversion failed before anything started ("
                            f"{done.returncode}): {last}"
                        ).split()
                    )[:600],
                    "facts": {"exit_code": done.returncode},
                    "remedies": [],
                }
            return shown
        try:
            plan, _ = json.JSONDecoder().raw_decode(done.stdout[done.stdout.index("{") :])
        except ValueError:
            raise ActuatorRefusal("Checking this conversion printed no plan.") from None
        shown["plan"] = plan
        fits = plan.get("fits") if isinstance(plan, dict) else None
        if isinstance(fits, str):
            shown["refused"] = (
                plan["fit_refusal"]
                if isinstance(plan.get("fit_refusal"), dict)
                else _fit_refusal(plan, fits)
            )
        elif fits is True:
            mem = plan.get("memory") if isinstance(plan.get("memory"), dict) else {}
            pk = mem.get("peak_gib")
            fr = plan.get("free_gib")
            if (
                all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (pk, fr))
                and pk * 1.10 + 0.5 > fr
            ):
                shown["refused"] = _fit_refusal(
                    plan,
                    "",
                    lead="Converting this model as set up",
                    remedies=({"set": {"micro_batch": 0}},),
                )
    return shown


def register_job_artifact_routes(app: Any, ctx: ServerContext) -> None:
    """Register export options, export quality, artifact downloads, and download tickets."""
    from fastapi.responses import Response, StreamingResponse

    @app.get("/v0/jobs/{job_id}/export/options", tags=["Export"], response_model=None)
    async def get_job_export_options(job_id: str):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)

        def _answer() -> dict[str, Any]:
            shown = shown_job(ctx.store, job)
            kept = None
            if shown["ended"] in ("completed", "stopped"):
                with suppress(ActuatorRefusal):
                    kept = ctx.store.run_model(job_id)
            run = (
                kept[0].parent
                if (kept is not None and (kept[0].parent / "receipt.json").is_file())
                else Path(job["report"])
            )
            return export_options(shown, kept=kept, verified=verified(run))

        return finite_response(await asyncio.to_thread(_answer))

    @app.get("/v0/jobs/{job_id}/quality", tags=["Export"], response_model=None)
    async def get_job_quality(job_id: str):
        job = await asyncio.to_thread(require_job, ctx.store, job_id)

        def _answer() -> dict[str, Any]:
            shown = shown_job(ctx.store, job)
            folder: Path | None = None
            trimmed = False
            if shown["ended"] in ("completed", "stopped"):
                rep = Path(job["report"])
                if job.get("kind") == "export":
                    folder = rep
                    trimmed = _job_vocab_trimmed(job, rep)
                elif job.get("kind") in KEEPS:
                    folder = rep / RUN_GGUF
                    trimmed = _job_vocab_trimmed(job, rep)
            return export_quality(folder, trimmed=trimmed)

        return finite_response(
            await asyncio.get_running_loop().run_in_executor(_QUALITY_THREADS, _answer)
        )

    @app.get(
        "/v0/jobs/{job_id}/artifact",
        tags=["Export"],
        response_model=None,
        response_class=Response,
        responses={
            200: {
                "description": "The export's GGUF file or export/bundle/harness-patch .zip",
                "content": {"application/octet-stream": {}, "application/zip": {}},
            }
        },
    )
    async def get_job_artifact(job_id: str):
        sent = await asyncio.to_thread(_download_of, ctx, job_id)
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
        sent = await asyncio.to_thread(_download_of, ctx, job_id)
        ticket = ctx.tickets.issue(job_id)
        return finite_response(
            {
                "ticket": ticket,
                "url": f"/v0/jobs/{quote(job_id, safe='')}/artifact?ticket={ticket}",
                "expires_in": ctx.tickets.seconds,
                "name": sent.name,
                "size_bytes": sent.size,
            }
        )
