# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""The models Actuator lists, and Hugging Face: search, sign-in and what is downloaded."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import shutil
from collections.abc import Callable
from contextlib import suppress
from importlib import resources
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.io.checkpoints import SAFETENSORS_DTYPE_BITS
from actuator.net.http import PinnedHTTPClient
from actuator.recipes import hardware, memory
from actuator.recipes.gguf_header import cached_file
from actuator.recipes.schema import hub_source
from actuator.server.settings import offline_now
from actuator.server.web import Body, Context, Ctx, Routes, in_thread

HUB_SECONDS = 5.0
_PREVIEW_FILES = (
    "config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "special_tokens_map.json",
)
models = Routes("Models")
hub_routes = Routes("Hub")
cache = Routes("Cache")
ROUTES = (models, hub_routes, cache)


@functools.cache
def configure_hub_timeouts() -> None:
    """Bound every request this server makes to the Hub, where the environment does not."""
    try:
        import huggingface_hub
        from huggingface_hub import constants
        from huggingface_hub.utils import _http
    except ImportError:
        return
    if "HF_HUB_ETAG_TIMEOUT" not in os.environ:
        constants.HF_HUB_ETAG_TIMEOUT = HUB_SECONDS
    if "HF_HUB_DOWNLOAD_TIMEOUT" not in os.environ:
        constants.HF_HUB_DOWNLOAD_TIMEOUT = 2 * HUB_SECONDS

    def bounded() -> Any:
        client = _http.default_client_factory()
        client.timeout = HUB_SECONDS
        return client

    huggingface_hub.set_client_factory(bounded)


def _hub() -> Any:
    try:
        import huggingface_hub
    except ModuleNotFoundError:
        raise engine.missing("This needs huggingface_hub") from None
    configure_hub_timeouts()
    return huggingface_hub


def _asked(call: Callable[[], Any]) -> Any:
    """What a Hub call returns; a failure Actuator can name is refused in its words."""
    try:
        return call()
    except Exception as exc:
        refusal = as_refusal(exc)
        if refusal is not None:
            raise refusal from exc
        raise


def listed_key(machine: Any) -> tuple[Any, ...]:
    """What the list of models depends on."""
    readers = (importlib.util.find_spec(n) is not None for n in ("huggingface_hub", "transformers"))
    return machine, *readers, offline_now()


def listed_models(key: tuple[Any, ...]) -> dict[str, Any]:
    """The models Actuator lists with how each fits, and the one it would pick here."""
    from actuator.cli import _main as cli_main

    machine = key[0]
    entry, reason = hardware.default_model(machine)
    report = cli_main._doctor_models(machine)
    default = report["default_model"]
    rows = report["models"] or []
    unknown = rows and all(row.get("fit") == "not_checked" for row in rows)
    if unknown and machine.kind != "cpu" and engine.unavailable(None) is not None:
        why = "how much memory each model needs is known once the Training Engine is installed"
        report["models"] = [{**row, "reason": why} for row in rows]
        if entry is not None:
            reason = f"The smallest model Actuator lists, since {why}."
            default = {**default, "reason": f"the smallest of the models Actuator lists: {why}"}
    pick = {key: entry[key] if entry else None for key in ("id", "revision")}
    report["default_model"] = (
        {**default, "plain": reason} if default["id"] == pick["id"] else default
    )
    return {"default": {**pick, "reason": reason}, **report}


def learn_model_meta(spec: str) -> dict[str, Any]:
    """Fetch the small files a preview of a Hub model reads, or say why they cannot be had."""
    if Path(spec).expanduser().is_dir():
        return {"retry": False, "refusal": None}
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    except ImportError:
        return {"retry": False, "refusal": None}
    configure_hub_timeouts()
    try:
        repo, revision = hub_source(spec)
        for name in _PREVIEW_FILES:
            if cached_file(repo, name, revision) is not None:
                continue
            try:
                hf_hub_download(repo, name, revision=revision, etag_timeout=HUB_SECONDS)
            except EntryNotFoundError as exc:
                if isinstance(exc, LocalEntryNotFoundError) and name == "config.json":
                    raise
    except Exception as exc:
        said = f"Could not reach Hugging Face to inspect {spec} ({' '.join(str(exc).split())})."
        refusal = as_refusal(exc) or ActuatorRefusal(said, code="hub_unreachable")
        return {"retry": refusal.code == "hub_unreachable", "refusal": refusal_record(refusal)}
    with suppress(Exception):
        memory.read_config(spec)
    return {"retry": False, "refusal": None}


@models.get("/v0/models")
async def get_models(ctx: Ctx) -> dict[str, Any]:
    def read() -> dict[str, Any]:
        file = resources.files("actuator.ui") / "models.json"
        machine = hardware.detect()
        listed = ctx.listed.get(listed_key(machine))
        return {
            **json.loads(file.read_text(encoding="utf-8")),
            "device": machine.kind,
            "gpu_memory_gib": list(machine.gpu_memory_gib),
            "default": listed["default"]
            if listed
            else {"id": None, "revision": None, "reason": None},
        }

    return await in_thread(ctx, read)


def _ollama_models(address: str = "http://127.0.0.1:11434") -> list[dict[str, Any]] | None:
    """The models Ollama has here; None when it is not running."""
    client = PinnedHTTPClient(address, timeout=0.8, max_retries=0, allow_loopback=True)
    try:
        listed = client.get("/api/tags").json().get("models") or []
    except (ActuatorRefusal, OSError, ValueError):
        return None
    return [
        {
            "id": model["name"],
            "backend": "ollama",
            "endpoint": address,
            "size_bytes": model.get("size"),
        }
        for model in listed
        if model.get("name")
    ]


def _scan() -> Any:
    """What is downloaded from Hugging Face; None when nothing ever was."""
    hub = _hub()
    try:
        return _asked(hub.scan_cache_dir)
    except hub.CacheNotFound:
        return None


def _by_size(info: Any) -> list[Any]:
    """The downloaded models, largest first."""
    held = [repo for repo in info.repos if repo.repo_type == "model"] if info else []
    return sorted(held, key=lambda repo: repo.size_on_disk, reverse=True)


def _commits(repo: Any) -> list[str]:
    newest = sorted(repo.revisions, key=lambda one: one.last_modified, reverse=True)
    return [revision.commit_hash for revision in newest]


def _downloaded_models() -> list[dict[str, Any]]:
    """The models downloaded from Hugging Face, each at its latest revision."""
    try:
        repos = _by_size(_scan())
    except (ActuatorRefusal, OSError, ValueError):
        return []
    latest = [(repo, next(iter(_commits(repo)), None)) for repo in repos]
    return [
        {
            "id": repo.repo_id,
            "revision": revision,
            "spec": f"{repo.repo_id}@{revision}" if revision else repo.repo_id,
            "backend": "transformers",
            "size_bytes": repo.size_on_disk,
        }
        for repo, revision in latest
    ]


@models.get("/v0/local-models")
def get_local_models() -> dict[str, Any]:
    ollama = _ollama_models()
    downloaded = _downloaded_models()
    return {
        "ollama_reachable": ollama is not None,
        "ollama": ollama or [],
        "cached_hf": downloaded,
        "recommended": next(iter([*(ollama or ()), *downloaded]), None),
    }


def _hub_row(item: Any) -> dict[str, Any]:
    return {
        "id": item.id,
        "revision": item.sha,
        "downloads": item.downloads,
        "likes": item.likes,
        "gated": bool(item.gated),
    }


def _weights(item: Any) -> dict[str, Any]:
    counts = dict(getattr(item.safetensors, "parameters", None) or {})
    known = counts and counts.keys() <= SAFETENSORS_DTYPE_BITS.keys()
    return {
        "parameters": getattr(item.safetensors, "total", None),
        "size_bytes": sum(n * SAFETENSORS_DTYPE_BITS[t] // 8 for t, n in counts.items())
        if known
        else None,
    }


_ROW_FIELDS = ["downloads", "likes", "gated", "sha"]


@hub_routes.get("/v0/hub/models")
def get_hub_models(search: str = "", filter: str | None = None) -> dict[str, Any]:
    hub = _hub()
    words = search.strip()
    if not words:
        raise ActuatorRefusal("give search, words in the name of the model to look for")

    def found() -> list[Any]:
        return [
            item
            for tag in ("text-generation", "image-text-to-text")
            for item in hub.list_models(
                search=words,
                filter=filter or None,
                pipeline_tag=tag,
                sort="downloads",
                limit=20,
                expand=[*_ROW_FIELDS, "safetensors"],
            )
        ]

    ranked = sorted(_asked(found), key=lambda item: item.downloads or 0, reverse=True)
    return {"models": [{**_hub_row(item), **_weights(item)} for item in ranked[:20]]}


@hub_routes.get("/v0/hub/datasets")
def get_hub_datasets(search: str = "") -> dict[str, Any]:
    hub = _hub()
    words = search.strip()
    if not words:
        raise ActuatorRefusal("give search, words in the name of the dataset to look for")
    asked = {"search": words, "sort": "downloads", "limit": 20, "expand": _ROW_FIELDS}
    return {"datasets": [_hub_row(d) for d in _asked(lambda: list(hub.list_datasets(**asked)))]}


@hub_routes.get("/v0/hub/token")
def get_hub_token() -> dict[str, Any]:
    hub = _hub()
    token = hub.get_token()
    name = None
    if token is not None:
        with suppress(Exception):
            name = hub.whoami(token=token, cache=True).get("name")
    return {"saved": token is not None, "name": name}


def _forget(ctx: Context) -> None:
    ctx.model_meta.forget()
    ctx.listed.forget()
    ctx.store.events.publish("models.changed", {})


@hub_routes.post("/v0/hub/token")
def post_hub_token(ctx: Ctx, body: Body) -> dict[str, Any]:
    hub = _hub()
    token = body.get("token")
    if not isinstance(token, str) or not token.strip():
        raise ActuatorRefusal("give token, from https://huggingface.co/settings/tokens")
    try:
        hub.login(token=token.strip(), add_to_git_credential=False)
    except Exception as exc:
        why = str(exc) if isinstance(exc, ValueError) else ""
        if getattr(getattr(exc, "response", None), "status_code", None) == 401:
            why = "it is not a valid token."
        if why:
            said = f"The Hugging Face Hub did not take this token: {why}"
            raise ActuatorRefusal(said) from None
        raise (as_refusal(exc) or exc) from exc
    saved = get_hub_token()
    _forget(ctx)
    return saved


@hub_routes.delete("/v0/hub/token", status_code=204)
def delete_hub_token(ctx: Ctx) -> None:
    hub = _hub()
    try:
        hub.logout()
    except OSError as exc:
        if hub.get_token() is not None:
            raise ActuatorRefusal(" ".join(str(exc).split())) from None
    _forget(ctx)


def _disk(folder: Path) -> dict[str, Any]:
    there = next(p for p in (folder, *folder.parents) if p.exists())
    usage = shutil.disk_usage(there)
    return {"path": str(folder), "free_bytes": usage.free, "total_bytes": usage.total}


def _downloads(root: Path) -> dict[str, Any]:
    info = _scan()
    from huggingface_hub import constants

    folder = Path(constants.HF_HUB_CACHE)
    rows = [
        {
            "id": repo.repo_id,
            "path": str(repo.repo_path),
            "size_bytes": repo.size_on_disk,
            "revisions": _commits(repo),
            "downloaded": [c for c in _commits(repo) if memory.downloaded(f"{repo.repo_id}@{c}")],
        }
        for repo in _by_size(info)
    ]
    return {
        "cache": str(folder),
        "size_bytes": info.size_on_disk if info else 0,
        "models": rows,
        "disks": {"downloads": _disk(folder), "jobs": _disk(root)},
    }


@cache.get("/v0/cache")
def get_cache(ctx: Ctx) -> dict[str, Any]:
    return _downloads(ctx.store.root)


@cache.post("/v0/cache/delete")
def post_cache_delete(ctx: Ctx, body: Body) -> dict[str, Any]:
    model = body.get("id")
    if not isinstance(model, str) or not model:
        raise ActuatorRefusal("give id, the downloaded model to remove (owner/name)")
    with ctx.store.admission_lock:
        if ctx.store.has_active_jobs():
            raise ActuatorRefusal("Models are not removed while a job runs or waits to run.")
        info = _scan()
        commits = [c for repo in _by_size(info) if repo.repo_id == model for c in _commits(repo)]
        if not commits:
            raise ActuatorRefusal(f"{model} is not among the downloaded models.")
        ctx.chat.unload_locked()
        info.delete_revisions(*commits).execute()
        left = _downloads(ctx.store.root)
    _forget(ctx)
    return left
