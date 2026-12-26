"""Actionable refusals, plain-English UI sentences, and structured refusal records (stdlib only)."""

from __future__ import annotations

import builtins
import collections
import errno
import json
import logging
import os
import re
import sys
import traceback
import urllib.parse
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
REPOSITORY = "https://github.com/IluvatarLabs/actuator"
PACKAGE_SOURCE = ""
SCHEMA = "actuator.refusal/v1"
REFUSAL_FILE = "ACTUATOR_REFUSAL_FILE"
OFFLINE_SET_IN = "ACTUATOR_OFFLINE_SET_IN"
_ON = ("1", "ON", "YES", "TRUE")
Facts = Mapping[str, Any]

_CAT = json.loads((Path(__file__).with_name("errors_catalog.json")).read_text(encoding="utf-8"))
OUT_OF_MEMORY: tuple[str, str] = tuple(_CAT["out_of_memory"])
_PLAIN: dict[str, str] = _CAT["plain"]
_ADDON_DOES: dict[str, str] = _CAT["addon_does"]
_UNREADABLE: dict[str, tuple[str, str]] = {k: tuple(v) for k, v in _CAT["unreadable"].items()}
_VARIANTS: dict[str, list[Any]] = _CAT["variants"]
_KNOWN = tuple(
    (
        tuple(getattr(builtins, name) for name in kinds),
        pat,
        mod,
        OUT_OF_MEMORY[msg] if isinstance(msg, int) else msg,
        details,
    )
    for kinds, pat, mod, msg, details in _CAT["known"]
)
_NAMES = (*(code for code in _PLAIN if "/" not in code), "incompatible", "refused")
CODES = collections.namedtuple("CODES", _NAMES)(*_NAMES)
_OWNED: list[str] = []
_CHILD = ".child"
_NO_GPU_MEMORY = _CAT["known"][0][4]
_COLLECTIVE_TIMEOUT = re.compile(
    r"Watchdog caught collective operation timeout: WorkNCCL\(SeqNum=\d+, OpType=(?P<op>\w+)"
    r"[^)]*Timeout\(ms\)=(?P<limit>\d+)\) ran for (?P<ran>\d+) milliseconds before timing out"
)


def install_command(*extras: str) -> str:
    return f'pip install "actuator-train[{",".join(extras)}]{PACKAGE_SOURCE}"'


def installer_command(*flags: str) -> str:
    return " ".join(
        [f"git clone {REPOSITORY} && cd actuator && sh scripts/install.sh --source .", *flags]
    )


class ActuatorRefusal(Exception):
    """Actionable operator or environment refusal (CLI exit 2, never a traceback)."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        facts: Facts | None = None,
        remedies: Iterable[Facts] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.facts = dict(facts or {})
        self.remedies = tuple(dict(r) for r in remedies)


class ActuatorDefect(Exception):
    """Internal invariant violation (CLI exit 3 with traceback; verdict unknown)."""


def addon_missing(message: str, addon: str | None = None, **facts: Any) -> ActuatorRefusal:
    named = {} if addon is None else {"addon": addon}
    return ActuatorRefusal(
        message, code="addon_missing", facts=named | facts, remedies=[named] if named else []
    )


def _variant(code: str, facts: Facts) -> str:
    for variant, needs in _VARIANTS.get(code, ()):
        if all(bool(facts.get(k)) if v is True else facts.get(k) == v for k, v in needs.items()):
            return variant
    return str(facts.get("cause") or facts.get("why") or "")


def _gib(value: Any) -> str:
    return "" if value is None else f"{float(value):.1f}".removesuffix(".0")


def _model_name(model: str) -> str:
    name = model.split("@")[0].rstrip("/\\")
    if name.startswith(("/", "~", ".", "\\")) or ":" in name or "\\" in name:
        name = re.split(r"[/\\]", name)[-1]
    return name or "This model"


def _named(variant: str, facts: Facts) -> dict[str, Any]:
    taken = [str(n) for n in facts.get("names") or ()]
    settings = [str(n) for n in facts.get("settings") or ()]
    unknown = (
        f"the settings {', '.join(settings[:-1])} and {settings[-1]}"
        if settings[1:]
        else (f"the setting {settings[0]}" if settings else "a setting")
    )
    kinds = {"vision": "picture", "audio": "sound"}
    parts = " and ".join(kinds.get(str(p), str(p)) for p in facts.get("parts") or ())
    runtime = str(facts.get("runtime") or "").strip()
    return {
        "where": "this Mac's memory" if facts.get("device") == "mps" else "graphics card memory",
        "need": _gib(facts.get("need_gib")),
        "has": _gib(facts[variant]) if variant.endswith("_gib") else "",
        "repo": facts.get("repo_id") or "this model",
        "model": _model_name(str(facts.get("model") or "")),
        "parts": parts or "other",
        "taken": f"a model named {', '.join(taken)}" if taken else "a model of that name",
        "those": "those models" if taken[1:] else "that model",
        "name": facts.get("name") or "given",
        "settings": unknown,
        "target": facts.get("for") or "this computer",
        "doing": _ADDON_DOES.get(str(facts.get("addon")), "This"),
        "runtime": f" ({runtime})" if runtime else "",
    }


def plain(code: str, facts: Facts) -> str | None:
    """One plain-English sentence for a coded refusal."""
    said = facts.get("plain")
    if isinstance(said, str) and said:
        return said
    variant = _variant(code, facts)
    template = _PLAIN.get(f"{code}/{variant}") or _PLAIN.get(code)
    return template and template.format(**_named(variant, facts))


def as_refusal(exc: BaseException, *, subject: str | None = None) -> ActuatorRefusal | None:
    if isinstance(exc, ActuatorRefusal):
        return exc
    return next(filter(None, _diagnoses(_causes(exc), subject)), None)


def plain_error(exc: BaseException, *, subject: str | None = None) -> str | None:
    found = next(filter(None, _diagnoses(_causes(exc), subject)), None)
    return None if found is None else str(found)


def refusal_record(exc: BaseException) -> dict[str, Any]:
    refusal = as_refusal(exc)
    if refusal is None:
        raise TypeError(
            f"{type(exc).__name__} is neither a refusal nor a failure plain_error names"
        )
    code = refusal.code or "refused"
    said = plain(code, refusal.facts)
    rec = {
        "schema": SCHEMA,
        "code": code,
        "message": str(refusal),
        "facts": dict(refusal.facts),
        "remedies": [dict(r) for r in refusal.remedies],
    }
    return rec if said is None else (rec | {"plain": said})


def own_refusal_file() -> None:
    path = os.environ.get(REFUSAL_FILE)
    if _OWNED and path == _OWNED[0] + _CHILD:
        return
    _OWNED.clear()
    if not path:
        return
    for left in (path, path + _CHILD):
        try:
            os.unlink(left)
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                f"actuator: could not remove {left}, a record left from before "
                f"({exc.strerror or exc}); it does not say why this command ends.",
                file=sys.stderr,
            )
    _OWNED.append(path)
    os.environ[REFUSAL_FILE] = path + _CHILD


def relay_refusal() -> None:
    if _OWNED and os.path.exists(_OWNED[0] + _CHILD):
        os.replace(_OWNED[0] + _CHILD, _OWNED[0])


def _refusal_path() -> str | None:
    return _OWNED[0] if _OWNED else os.environ.get(REFUSAL_FILE)


def last_refusal() -> dict[str, Any] | None:
    from actuator.io.atomic import read_json

    path = _refusal_path()
    return read_json(path) if path else None


def write_refusal(exc: BaseException) -> None:
    from actuator.io.atomic import atomic_write_json

    path = _refusal_path()
    if not path:
        return
    try:
        atomic_write_json(path, refusal_record(exc))
    except OSError as err:
        print(
            f"actuator: could not write the refusal's record to {path} "
            f"({err.strerror or err}); the refusal above stands.",
            file=sys.stderr,
        )


def _causes(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and all(cur is not seen for seen in chain):
        chain.append(cur)
        cur = cur.__cause__ or (None if cur.__suppress_context__ else cur.__context__)
    return chain


def _loaded(module: str, *names: str) -> tuple[type, ...]:
    mod = sys.modules.get(module)
    return tuple(cls for cls in (getattr(mod, n, None) for n in names) if isinstance(cls, type))


def _says(chain: list[BaseException], kinds: tuple[type, ...], pattern: str) -> bool:
    return any(isinstance(err, kinds) and re.search(pattern, str(err), re.S) for err in chain)


def _diagnoses(chain: list[BaseException], subject: str | None) -> Iterator[ActuatorRefusal | None]:
    if any(isinstance(err, _loaded("torch", "OutOfMemoryError")) for err in chain):
        yield ActuatorRefusal(OUT_OF_MEMORY[0], **_NO_GPU_MEMORY)
    for kinds, pattern, module, message, details in _KNOWN:
        if (module is None or module in sys.modules) and _says(chain, kinds, pattern):
            yield ActuatorRefusal(message, **details)
    yield _hub(chain, subject)
    yield _disk(chain)
    for err in chain:
        yield _flashinfer(err)
        yield _unreadable(err, subject)


def _hub(chain: list[BaseException], subject: str | None) -> ActuatorRefusal | None:
    mod = "huggingface_hub.errors"
    for err in chain:
        if isinstance(err, _loaded(mod, "HFValidationError")):
            rule = str(err).removesuffix(" Use `repo_type` argument if needed.")
            return ActuatorRefusal(
                "The Hugging Face Hub's own check refuses this name, and no folder on this "
                f'computer has it: "{rule}" Give a folder\'s full path, or the name the Hub '
                "shows (owner/name, optionally @revision).",
                code="refused",
            )
    for err in chain:
        if isinstance(err, _loaded(mod, "GatedRepoError")):
            return _no_access(err, subject, gated=True)
    answered = _loaded(mod, "HfHubHTTPError")
    for err in chain:
        status = getattr(getattr(err, "response", None), "status_code", None)
        if isinstance(err, _loaded(mod, "RepositoryNotFoundError")) or (
            isinstance(err, answered) and status in (401, 403)
        ):
            return _no_access(err, subject, gated=False)
    if not any(map(_unreached, chain)):
        return None
    which = [
        n
        for n in ("ACTUATOR_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        if os.environ.get(n, "").upper() in _ON
    ]
    if "HF_HUB_OFFLINE" in which and os.environ.get(OFFLINE_SET_IN) == "Settings":
        return ActuatorRefusal(
            "Offline is on (Settings › Offline), and something this run needs is not downloaded "
            "on this computer. Connect to the internet, turn off Settings › Offline, and run again.",
            code="offline_missing",
            facts={"variable": "HF_HUB_OFFLINE", "set_in": "Settings"},
        )
    if which:
        return ActuatorRefusal(
            f"Offline mode is on ({which[0]}), and something this run needs is not downloaded on "
            f"this computer. Connect to the internet, unset {which[0]}, and run again.",
            code="offline_missing",
            facts={"variable": which[0]},
        )
    return ActuatorRefusal(
        "Actuator could not reach the Hugging Face Hub to download what this run needs. Check the "
        "internet connection and run again; if the model and data are already downloaded, set "
        "HF_HUB_OFFLINE=1 to run without a connection.",
        code="hub_unreachable",
    )


def _no_access(err: BaseException, subject: str | None, *, gated: bool) -> ActuatorRefusal:
    named = getattr(err, "repo_id", None)
    repo = named or subject or "the model"
    message = (
        f"The Hugging Face Hub keeps {repo} gated: request access on its page there, then run "
        "`hf auth login`, and run again."
        if gated
        else f"The Hugging Face Hub would not give access to {repo}: it is private or gated, or "
        "its name is wrong. Check the name; if it is private or gated, request access on its "
        "page on the Hub, then run `hf auth login`, and run again."
    )
    return ActuatorRefusal(
        message,
        code="gated_model" if gated else "hub_denied",
        facts={"repo_id": named} if named else {},
        remedies=({"command": "hf auth login"},),
    )


def _unreached(err: BaseException) -> bool:
    if isinstance(
        err, _loaded("huggingface_hub.errors", "OfflineModeIsEnabled", "LocalEntryNotFoundError")
    ):
        return True
    network = _loaded("httpx", "TransportError") + _loaded(
        "requests.exceptions", "ConnectionError", "Timeout"
    )
    if isinstance(err, network):
        try:
            host = urllib.parse.urlsplit(str(err.request.url)).hostname
        except (AttributeError, RuntimeError):
            return True
        return host not in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
    if type(err) is ConnectionError:
        return str(err).startswith("Couldn't reach ")
    return "hf_xet" in sys.modules and _says(
        [err], (RuntimeError,), "error sending request|request or response body error"
    )


def _disk(chain: list[BaseException]) -> ActuatorRefusal | None:
    full = f"(os error {errno.ENOSPC})"
    for err in chain:
        written = isinstance(err, _loaded("safetensors", "SafetensorError")) or (
            type(err) is RuntimeError and "hf_xet" in sys.modules
        )
        if (isinstance(err, OSError) and err.errno == errno.ENOSPC) or (
            written and full in str(err)
        ):
            name = getattr(err, "filename", None)
            where = f" (writing {name})" if name else ""
            return ActuatorRefusal(
                f"The disk is full{where}. Free some space, or move what fills it to a larger "
                "disk: downloaded models are kept under HF_HOME, and each run writes its trained "
                "model into its own report directory (--out). Then run again.",
                code="disk_full",
                facts={"file": str(name)} if name else {},
            )
    return None


def _flashinfer(err: BaseException) -> ActuatorRefusal | None:
    compiler = sys.modules.get("flashinfer.compilation_context")
    cuda = sys.modules.get("flashinfer.jit.cpp_ext")
    torch = sys.modules.get("torch")
    blames = (
        "FlashInfer requires GPUs with sm75 or higher|"
        "No supported CUDA architectures found for major versions"
    )
    if (
        not _says([err], (RuntimeError,), blames)
        or None in (compiler, cuda, torch)
        or "FLASHINFER_CUDA_ARCH_LIST" in os.environ
    ):
        return None
    try:
        ver = cuda.get_cuda_version()
        nvcc = os.path.join(cuda.get_cuda_path(), "bin/nvcc")
        found = nvcc if os.path.exists(nvcc) else "PyTorch's own build"
        for device in range(torch.cuda.device_count()):
            try:
                compiler.CompilationContext._normalize_cuda_arch(
                    *torch.cuda.get_device_capability(device)
                )
            except RuntimeError as needs:
                return ActuatorRefusal(
                    f"FlashInfer, whose kernels vLLM runs this model with, says {needs}, and the "
                    f"CUDA it found is {ver}, from {found}. Set CUDA_HOME to the folder of a CUDA "
                    "toolkit that meets this (the folder that holds its bin/nvcc), then run again.",
                    code="refused",
                    facts={"variable": "CUDA_HOME"},
                )
    except (RuntimeError, OSError, AttributeError, ValueError) as exc:
        logger.debug("FlashInfer CUDA diagnostic probe failed: %s", exc)
    return None


def _unreadable(err: BaseException, subject: str | None) -> ActuatorRefusal | None:
    transformers = sys.modules.get("transformers")
    if transformers is None or type(err) not in (ValueError, OSError):
        return None
    text = str(err)
    found = next((known for phrase, known in _UNREADABLE.items() if phrase in text), None)
    if found is None:
        return None
    frames = [frame.f_locals for frame, _ in traceback.walk_tb(err.__traceback__)]
    named = (
        str(vals[key])
        for vals in frames
        for key in ("pretrained_model_name_or_path", "path_or_repo_id")
        if key in vals
    )
    cause, message = found
    return ActuatorRefusal(
        message.format(
            model=subject or next(named, "this model"),
            version=transformers.__version__,
            word=(text + "``").split("`")[1],
        ),
        code="model_unsupported",
        facts={"cause": cause},
        remedies=({"choose": "model"},),
    )


def stalled_collective(text: str, log: str | None = None) -> str | None:
    found = _COLLECTIVE_TIMEOUT.search(text)
    if found is None:
        return None
    seconds = int(found["limit"]) // 1000
    waited = f"{seconds // 60} minutes" if seconds >= 120 else f"{seconds} seconds"
    where = f"in the run's log ({log})" if log else "above"
    return (
        f"The run on several GPUs stopped: one GPU's process waited {waited} for the others at a "
        f"step they take together ({found['op']}) and gave up, so another process had stalled or failed "
        f"first; what that one printed is {where}, before this report. If it was busy rather than "
        "stuck (a long save, or a long step on one GPU), let the processes wait longer: set "
        "ddp_timeout, in seconds, under trainer_args in the recipe (`--trainer-args "
        f"'{{\"ddp_timeout\": 3600}}'`; this run waited {seconds}), then run again."
    )


def _diagnosis(
    exc: BaseException, subject: str | None
) -> tuple[str, str, dict[str, Any], tuple[dict[str, Any], ...]] | None:
    found = as_refusal(exc, subject=subject)
    if found is None:
        return None
    return (found.code or "refused", str(found), found.facts, found.remedies)
