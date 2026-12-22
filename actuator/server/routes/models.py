# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Model catalog, local models, Hugging Face Hub lookup/auth, and cache management routes."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import shutil
import threading
from contextlib import suppress
from importlib import resources
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.server.chat import detect_local_models
from actuator.server.jobs import Stopping
from actuator.server.routes import (
    ServerContext,
    error_payload,
    finite_response,
    json_object,
    run_daemon,
)

try:
    from fastapi import Request
    from fastapi.responses import Response
except ModuleNotFoundError:
    Request = Any
    Response = Any

logger = logging.getLogger(__name__)

_DTYPE_BYTES = (
    dict.fromkeys(("F64", "I64", "U64"), 8)
    | dict.fromkeys(("F32", "I32", "U32"), 4)
    | dict.fromkeys(("F16", "BF16", "I16", "U16"), 2)
    | dict.fromkeys(("F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL"), 1)
)
_SEARCHED_TAGS = ("text-generation", "image-text-to-text")
HUB_META_TIMEOUT = 5.0
_HUB_TOKENIZER_FILES = (
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "special_tokens_map.json",
)
_HUB_TIMEOUTS_CONFIGURED = False
_HUB_TIMEOUTS_LOCK = threading.Lock()


def configure_hub_timeouts() -> None:
    """Install bounded per-request HTTP timeouts on ``huggingface_hub`` inside the server."""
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


def listed_key(machine: Any) -> tuple[Any, ...]:
    from actuator.server.settings import offline_now

    readers = tuple(
        importlib.util.find_spec(n) is not None for n in ("huggingface_hub", "transformers")
    )
    return machine, readers, offline_now()


def listed_models(key: tuple[Any, ...]) -> dict[str, Any]:
    """Compute default model and per-model fit table for the current hardware & engine state."""
    from actuator import engine
    from actuator.cli import _main as cli_main
    from actuator.recipes import hardware

    entry, reason = hardware.default_model(key[0], None, processes=1, plain=True)
    pick = (
        {"id": None, "revision": None}
        if entry is None
        else {"id": entry["id"], "revision": entry["revision"]}
    )
    report = cli_main._doctor_models(key[0])
    rows = report["models"] or []
    if (
        key[0].kind != "cpu"
        and engine.unavailable(None) is not None
        and rows
        and all(r.get("fit") == "not_checked" for r in rows)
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


def _warm_cached_tokenizers(
    repo: str, revision: str | None, endpoint: str | None, hub_fns: tuple[Any, ...]
) -> None:
    hf_hub_download, hf_hub_url, try_to_load_from_cache, build_hf_headers, get_session = hub_fns
    missing = [
        f
        for f in _HUB_TOKENIZER_FILES
        if not isinstance(try_to_load_from_cache(repo, f, revision=revision), str)
    ]
    if not missing:
        return
    with suppress(Exception):
        url = hf_hub_url(repo, missing[0], revision=revision, endpoint=endpoint)
        resp = get_session().head(
            url, headers=build_hf_headers(), timeout=HUB_META_TIMEOUT, follow_redirects=True
        )
        if resp.status_code < 500:
            for fname in missing:
                with suppress(Exception):
                    hf_hub_download(
                        repo,
                        fname,
                        revision=revision,
                        etag_timeout=HUB_META_TIMEOUT,
                        endpoint=endpoint,
                    )


def learn_model_meta(key: tuple[str, bool]) -> dict[str, Any]:
    """Warm lightweight Hub metadata for model ``spec`` with a single bounded HEAD probe."""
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

    configure_hub_timeouts()
    endpoint = os.environ.get("HF_ENDPOINT") or None
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except Exception as exc:
        refused = as_refusal(exc)
        return (
            {"ok": False, "retry": False, "refusal": refusal_record(refused)}
            if refused
            else {"ok": True, "retry": False, "refusal": None}
        )

    hub_fns = (hf_hub_download, hf_hub_url, try_to_load_from_cache, build_hf_headers, get_session)
    if isinstance(cached, str):
        with suppress(Exception):
            from actuator.recipes import memory

            memory.read_config(spec)
        if not offline:
            _warm_cached_tokenizers(repo, revision, endpoint, hub_fns)
        return {"ok": True, "retry": False, "refusal": None}
    if offline:
        return {"ok": True, "retry": False, "refusal": None}

    try:
        url = hf_hub_url(repo, "config.json", revision=revision, endpoint=endpoint)
        resp = get_session().head(
            url, headers=build_hf_headers(), timeout=HUB_META_TIMEOUT, follow_redirects=True
        )
        hf_raise_for_status(resp)
    except EntryNotFoundError:
        return {"ok": True, "retry": False, "refusal": None}
    except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError, HfHubHTTPError) as exc:
        return {
            "ok": False,
            "retry": False,
            "refusal": refusal_record(
                as_refusal(exc) or ActuatorRefusal(str(exc), code="hub_denied")
            ),
        }
    except Exception as exc:
        ref = as_refusal(exc) or ActuatorRefusal(
            f"Could not reach Hugging Face to inspect {repo} ({' '.join(str(exc).split())}).",
            code="hub_unreachable",
        )
        return {"ok": False, "retry": True, "refusal": refusal_record(ref)}

    try:
        hf_hub_download(
            repo, "config.json", revision=revision, etag_timeout=HUB_META_TIMEOUT, endpoint=endpoint
        )
    except Exception as exc:
        ref = as_refusal(exc)
        if ref is not None:
            return {
                "ok": False,
                "retry": ref.code == "hub_unreachable",
                "refusal": refusal_record(ref),
            }
        return {"ok": True, "retry": False, "refusal": None}

    with suppress(Exception):
        from actuator.recipes import memory

        memory.read_config(spec)
    for fname in _HUB_TOKENIZER_FILES:
        with suppress(Exception):
            if not isinstance(try_to_load_from_cache(repo, fname, revision=revision), str):
                hf_hub_download(
                    repo, fname, revision=revision, etag_timeout=HUB_META_TIMEOUT, endpoint=endpoint
                )
    return {"ok": True, "retry": False, "refusal": None}


def _hub() -> Any:
    try:
        import huggingface_hub
    except ModuleNotFoundError:
        from actuator import engine

        raise ActuatorRefusal(
            (
                "This needs huggingface_hub, which the training engine installs: install the "
                f"training engine for {engine.for_words()} from the app, or run "
                f"{engine.command()}."
            ),
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words()},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    configure_hub_timeouts()
    return huggingface_hub


def _hub_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        ref = as_refusal(exc)
        if ref is None:
            raise
        raise ref from exc


def _hub_models(search: str, filter_: str | None = None) -> dict[str, Any]:
    hub = _hub()
    if not search.strip():
        raise ActuatorRefusal("give search, words in the name of the model to look for")
    found = _hub_call(
        lambda: sorted(
            (
                m
                for tag in _SEARCHED_TAGS
                for m in hub.list_models(
                    search=search.strip(),
                    filter=filter_ or None,
                    pipeline_tag=tag,
                    sort="downloads",
                    limit=20,
                    expand=["downloads", "likes", "gated", "sha", "safetensors"],
                )
            ),
            key=lambda m: (m.downloads is not None, m.downloads or 0),
            reverse=True,
        )[:20]
    )
    models = []
    for m in found:
        counts = dict(getattr(m.safetensors, "parameters", None) or {})
        size = (
            sum(n * _DTYPE_BYTES[dt] for dt, n in counts.items())
            if (counts and set(counts) <= set(_DTYPE_BYTES))
            else None
        )
        models.append(
            {
                "id": m.id,
                "revision": m.sha,
                "downloads": m.downloads,
                "likes": m.likes,
                "gated": bool(m.gated),
                "parameters": getattr(m.safetensors, "total", None),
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
                "id": d.id,
                "revision": d.sha,
                "downloads": d.downloads,
                "likes": d.likes,
                "gated": bool(d.gated),
            }
            for d in found
        ]
    }


def _hub_token() -> dict[str, Any]:
    hub = _hub()
    tok = hub.get_token()
    if tok is None:
        return {"saved": False, "name": None}
    try:
        name = hub.whoami(token=tok, cache=True).get("name")
    except Exception as exc:
        logger.debug("hub.whoami failed: %s", exc)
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
        if (
            isinstance(exc, HfHubHTTPError)
            and getattr(getattr(exc, "response", None), "status_code", None) == 401
        ):
            raise ActuatorRefusal(
                "The Hugging Face Hub did not take this token: it is not a valid token."
            ) from None
        ref = as_refusal(exc)
        if ref is None:
            raise
        raise ref from exc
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

    cache_dir = Path(constants.HF_HUB_CACHE)
    try:
        info = _hub_call(hub.scan_cache_dir)
    except hub.CacheNotFound:
        repos = []
        size = 0
    else:
        repos = [r for r in info.repos if r.repo_type == "model"]
        size = info.size_on_disk
    models = []
    for repo in sorted(repos, key=lambda r: r.size_on_disk, reverse=True):
        revs = [
            rev.commit_hash
            for rev in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
        ]
        models.append(
            {
                "id": repo.repo_id,
                "path": str(repo.repo_path),
                "size_bytes": repo.size_on_disk,
                "revisions": revs,
                "downloaded": [c for c in revs if downloaded(f"{repo.repo_id}@{c}")],
            }
        )
    return {
        "cache": str(cache_dir),
        "size_bytes": size,
        "models": models,
        "disks": {"downloads": _disk(cache_dir), "jobs": _disk(root)},
    }


def register_model_routes(app: Any, ctx: ServerContext) -> None:
    """Register /v0/models, /v0/local-models, /v0/hub/*, and /v0/cache* routes."""
    from fastapi.responses import Response

    def _forget_caches() -> None:
        ctx.model_meta.forget()
        ctx.listed.forget()
        ctx.store.events.publish("models.changed", {})

    @app.get("/v0/models", tags=["Models"], response_model=None)
    async def get_models():
        def _read() -> dict[str, Any]:
            from actuator.recipes import hardware

            models_path = Path(str(resources.files("actuator.ui") / "models.json"))
            catalog = json.loads(models_path.read_text(encoding="utf-8"))
            machine = hardware.detect()
            learned = ctx.listed.get(listed_key(machine))
            return {
                **catalog,
                "device": machine.kind,
                "gpu_memory_gib": list(machine.gpu_memory_gib),
                "default": learned["default"]
                if learned
                else {"id": None, "revision": None, "reason": None},
            }

        try:
            return finite_response(await run_daemon(_read, stopping=ctx.stopping))
        except Stopping:
            return finite_response(
                error_payload("refused", "the server is stopping"), status_code=503
            )

    @app.get("/v0/local-models", tags=["Models"], response_model=None)
    async def get_local_models():
        return finite_response(await asyncio.to_thread(detect_local_models))

    @app.get("/v0/hub/models", tags=["Hub"], response_model=None)
    async def get_hub_models(search: str = "", filter: str | None = None):
        return finite_response(await asyncio.to_thread(_hub_models, search, filter))

    @app.get("/v0/hub/datasets", tags=["Hub"], response_model=None)
    async def get_hub_datasets(search: str = ""):
        return finite_response(await asyncio.to_thread(_hub_datasets, search))

    @app.get("/v0/hub/token", tags=["Hub"], response_model=None)
    async def get_hub_token():
        return finite_response(await asyncio.to_thread(_hub_token))

    @app.post("/v0/hub/token", tags=["Hub"], response_model=None)
    async def post_hub_token(request: Request):
        body = await json_object(request)
        res = await asyncio.to_thread(_hub_login, body.get("token"))
        _forget_caches()
        return finite_response(res)

    @app.delete("/v0/hub/token", tags=["Hub"], status_code=204, response_class=Response)
    async def delete_hub_token() -> None:
        await asyncio.to_thread(_hub_logout)
        _forget_caches()

    @app.get("/v0/cache", tags=["Cache"], response_model=None)
    async def get_cache():
        return finite_response(await asyncio.to_thread(_cache, ctx.store.root))

    @app.post("/v0/cache/delete", tags=["Cache"], response_model=None)
    async def post_cache_delete(request: Request):
        body = await json_object(request)
        model_id = body.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ActuatorRefusal("give id, the downloaded model to remove (owner/name)")

        def _do_delete() -> dict[str, Any]:
            hub = _hub()
            with ctx.store.admission_lock:
                if ctx.store.has_active_jobs():
                    raise ActuatorRefusal(
                        "Downloaded models are not removed while a job runs or waits to run."
                    )
                info = _hub_call(hub.scan_cache_dir)
                repos = [r for r in info.repos if r.repo_type == "model" and r.repo_id == model_id]
                if not repos:
                    raise ActuatorRefusal(f"{model_id} is not among the downloaded models.")
                revisions = [rev.commit_hash for repo in repos for rev in repo.revisions]
                ctx.chat.unload_locked()
                info.delete_revisions(*revisions).execute()
                return _cache(ctx.store.root)

        res = await asyncio.to_thread(_do_delete)
        _forget_caches()
        return finite_response(res)
