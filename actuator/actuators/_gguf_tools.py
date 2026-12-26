"""The pinned llama.cpp tools GGUF work runs: found, checked file by file, or fetched and checked."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_stage_dir, file_lock
from actuator.recipes.traits import _is_offline

_MANIFEST = json.loads(
    (Path(__file__).resolve().parent / "data" / "gguf_tools_manifest.json").read_text("utf-8")
)
LLAMA_CPP: str = _MANIFEST["llama_cpp"]
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP}"
_RAW = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{_MANIFEST['llama_cpp_commit']}"
_TIMEOUT = 120
_WINDOWS_CPUS = {"x86_64": "amd64", "x64": "amd64", "aarch64": "arm64"}


def offline(*, asked: bool = False) -> bool:
    """Whether fetching is off; ``asked`` means someone asked for this install by name."""
    declined = os.environ.get("ACTUATOR_NO_AUTO_INSTALL_TOOLS", "").strip().lower()
    return _is_offline() or (not asked and declined in {"1", "true", "yes", "on"})


def _asset() -> tuple[str, str] | None:
    system = platform.system()
    cpu = platform.machine()
    if system == "Windows":
        cpu = _WINDOWS_CPUS.get(cpu.strip().lower(), cpu.strip().lower())
    pinned = {(w, a): (name, sha) for w, a, name, sha in _MANIFEST["assets"]}
    return pinned.get((system, cpu))


def tools_published() -> bool:
    return _asset() is not None


def unpublished() -> str:
    return (
        "Actuator fetches llama.cpp's tools only on Linux (x86_64/arm64), Apple Silicon Macs, "
        f"and Windows (x64/arm64), not yet on {platform.system()} {platform.machine()}"
    )


def _pinned(part: str) -> dict[str, tuple[str, int] | str] | None:
    if part == "convert":
        lines = _MANIFEST["converter"]
    else:
        asset = _asset()
        if asset is None:
            return None
        lines = _MANIFEST["binaries"][asset[0]]
    pins: dict[str, tuple[str, int] | str] = {}
    for line in lines:
        link, arrow, target = line.partition(" -> ")
        if arrow:
            pins[link] = target
        else:
            digest, size, file = line.split(" ", 2)
            pins[file] = (digest, int(size))
    return pins


def _digest(part: str, data: bytes) -> str:
    if part == "bin":
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _mismatch(root: Path, part: str) -> str | None:
    """Why ``root``'s ``part`` isn't exactly what is pinned, or None."""
    pinned = _pinned(part)
    folder = root / part
    if pinned is None:
        return None
    if not folder.is_dir():
        return f"{part} is missing"
    present: set[str] = set()
    for at, folders, files in os.walk(folder):
        folders[:] = [n for n in folders if n != "__pycache__"]
        links = [n for n in folders if Path(at, n).is_symlink()]
        present |= {Path(at, n).relative_to(folder).as_posix() for n in files + links}
    extra = sorted(present - set(pinned))
    if extra:
        return f"{part}/{extra[0]} is not one of its files"
    for name, want in pinned.items():
        file = folder / name
        if name not in present:
            return f"{part}/{name} is missing"
        if isinstance(want, str):
            if not file.is_symlink() or os.readlink(file) != want:
                return f"{part}/{name} is not the link it should be"
        elif (
            file.is_symlink()
            or not file.is_file()
            or file.stat().st_size != want[1]
            or _digest(part, file.read_bytes()) != want[0]
        ):
            return f"{part}/{name} has changed"
    return None


def _cache_dir() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME")
    return (Path(cache) if cache else Path.home() / ".cache") / "actuator" / "llama.cpp"


def _candidates() -> list[Path]:
    return list(dict.fromkeys((Path(sys.prefix) / "llama.cpp", _cache_dir())))


def program(root: Path, name: str) -> Path:
    return (root / "bin" / (f"{name}.exe" if os.name == "nt" else name)).absolute()


def _has(root: Path, *needs: str) -> bool:
    progs = [n for n in needs if n != "convert"]
    parts = ({"bin"} if progs else set()) | ({"convert"} & set(needs))
    return all(program(root, n).is_file() for n in progs) and all(
        _mismatch(root, p) is None for p in parts
    )


def locate_tools(*needs: str) -> Path:
    """The folder with each of ``needs``, else one with some of them, else where they would go."""
    needs = needs or ("convert", "llama-quantize")
    folders = _candidates()
    return next((f for f in folders if _has(f, *needs)), None) or next(
        (f for f in folders if any(_has(f, n) for n in needs)), folders[0]
    )


def download_size() -> int | None:
    """Bytes installing llama.cpp's tools downloads (``0`` when installed or unpublished,
    ``None`` when the release archive size cannot be read)."""
    asset = _asset()
    root = locate_tools("convert", "llama-quantize")
    if asset is None or _has(root, "convert", "llama-quantize"):
        return 0
    req = urllib.request.Request(
        f"{_RELEASE}/{asset[0]}", method="HEAD", headers={"User-Agent": "actuator"}
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as answer:
            size = answer.headers.get("Content-Length")
    except (OSError, ValueError, EOFError, http.client.HTTPException):
        return None
    if size is None or not str(size).isdigit():
        return None
    convert = _pinned("convert") or {}
    return int(size) + sum(entry[1] for entry in convert.values() if isinstance(entry, tuple))


def tools_refusal(
    sentence: str,
    tool: str = "llama.cpp",
    path: Path | None = None,
    *,
    then: str = " Nothing was exported.",
) -> ActuatorRefusal:
    """The refusal when ``tool`` is missing: ``sentence``, then what would install it here."""
    from actuator import engine

    remedies: tuple[dict[str, str], ...] = ()
    install = (
        "Actuator downloads them when needed; unset ACTUATOR_NO_AUTO_INSTALL_TOOLS while online"
    )
    if not tools_published():
        install = f"{unpublished()}; make GGUF on a supported OS"
    elif offline(asked=True):
        install = "Offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE): connect and turn it off"
    elif engine.tools_missing():
        install = f"The training engine installs them. {install}"
        remedies = ({"addon": engine.ADDON},)
    facts = {
        "tool": tool,
        "path": str(path or locate_tools()),
        "published": tools_published(),
        "offline": offline(asked=True),
    }
    return ActuatorRefusal(
        f"{sentence} {install}.{then}", code="export_tools_missing", facts=facts, remedies=remedies
    )


def find(name: str, *, fetch: bool = True, then: str = " Nothing was exported.") -> Path:
    """llama.cpp's program ``name`` as pinned, fetched first when missing and ``fetch`` allows."""
    if fetch:
        try:
            ensure_tools("llama-perplexity")
        except OSError as exc:
            raise tools_refusal(f"llama.cpp tools could not be fetched ({exc}).", name, then=then)
    root = next((f for f in _candidates() if _has(f, name)), None)
    if root is None:
        missing = program(locate_tools("llama-perplexity"), name)
        raise tools_refusal(f"{name} ({LLAMA_CPP}) is not installed.", name, missing, then=then)
    return program(root, name)


def resolve(
    name: str, tools_dir: str | Path | None = None, *, fetch: bool = False, then: str = ""
) -> Path | None:
    """Locate ``name`` in ``tools_dir``, pinned tools, or PATH (fetching if ``fetch=True``)."""
    if tools_dir is not None:
        folder = Path(tools_dir)
        hit = next(
            (p.absolute() for p in (program(folder, name), folder / name) if p.is_file()), None
        )
        if hit is not None or not fetch:
            return hit
    with contextlib.suppress(ActuatorRefusal):
        return find(name, fetch=False)
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path).absolute()
    return find(name, then=then) if fetch else None


def _download(url: str, file: Path) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "actuator"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as answer, file.open("wb") as out:
            shutil.copyfileobj(answer, out)
    except (EOFError, http.client.HTTPException) as exc:
        raise OSError(f"download of {url} interrupted: {exc}") from exc
    return file


def _unpack(archive: Path, dest: Path) -> None:
    whole = archive.with_name("unpacked")
    try:
        shutil.unpack_archive(archive, whole)
    except (EOFError, tarfile.TarError, zipfile.BadZipFile, zlib.error) as exc:
        raise OSError(f"could not extract {archive.name}: {exc}") from exc
    found = list(whole.iterdir())
    dest.rmdir()
    shutil.move(found[0] if len(found) == 1 and found[0].is_dir() else whole, dest)


def _fetch(part: str, target: Path, say: Callable[[str], None]) -> None:
    with (
        tempfile.TemporaryDirectory(prefix=".llama-install-", dir=target) as scratch,
        atomic_stage_dir(target / part, stage_dir=Path(scratch) / part) as staged,
    ):
        asset = _asset()
        if part == "convert":
            say(f"  installing llama.cpp {LLAMA_CPP} GGUF converter into {target} ...")
            for file in _pinned(part) or ():
                _download(f"{_RAW}/{file}", staged / file)
        elif asset is not None:
            say(f"  installing llama.cpp {LLAMA_CPP} binaries into {target} (SHA-256 verified) ...")
            archive = _download(f"{_RELEASE}/{asset[0]}", Path(scratch) / asset[0])
            actual = hashlib.sha256(archive.read_bytes()).hexdigest()
            if actual != asset[1]:
                raise OSError(f"{asset[0]} SHA-256 mismatch (expected {asset[1]}, got {actual})")
            _unpack(archive, staged)
        problem = _mismatch(Path(scratch), part)
        if problem:
            raise OSError(f"llama.cpp {LLAMA_CPP} came with unexpected files ({problem})")


def _writable(folder: Path) -> bool:
    nearest = next((p for p in (folder, *folder.parents) if p.exists()), None)
    return nearest is not None and os.access(nearest, os.W_OK)


@contextlib.contextmanager
def _install_lock(target: Path) -> Iterator[None]:
    try:
        with file_lock(target / ".llama-install.lock"):
            yield
    except ActuatorRefusal as exc:
        if not exc.facts.get("unsupported"):
            raise OSError(str(exc)) from exc
        yield


def _without_bytecode(root: Path) -> Path:
    if os.access(root, os.W_OK):
        for at, _, _ in os.walk(root / "convert"):
            if os.path.basename(at) == "__pycache__":
                with contextlib.suppress(FileNotFoundError):
                    shutil.rmtree(at, ignore_errors=True)
    return root


def ensure_tools(
    *needs: str, say: Callable[[str], None] | None = None, asked: bool = False
) -> Path | None:
    """A folder with each of ``needs``, fetching what is missing; None if download is disabled."""
    parts = list(dict.fromkeys("convert" if n == "convert" else "bin" for n in needs))
    cannot = (
        "offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE)"
        if offline(asked=True)
        else (
            "ACTUATOR_NO_AUTO_INSTALL_TOOLS disables download"
            if offline(asked=asked)
            else (unpublished() if "bin" in parts and not tools_published() else None)
        )
    )
    folders = _candidates()
    for folder in folders:
        if folder.exists() and not os.access(folder, os.W_OK) and _has(folder, *needs):
            return folder
    writable = [f for f in folders if _writable(f)]
    target = next(
        (f for f in writable if any((f / p).exists() for p in ("bin", "convert"))), None
    ) or next(iter(writable), _cache_dir())
    if cannot is None:
        target.mkdir(parents=True, exist_ok=True)
    with _install_lock(target) if target.exists() else contextlib.nullcontext():
        for folder in folders:
            if _has(folder, *needs):
                return _without_bytecode(folder)
        folder = None
        why = None
        for candidate in folders:
            for part in parts:
                if not (candidate / part).exists():
                    continue
                mismatch = _mismatch(candidate, part)
                if mismatch:
                    folder = candidate
                    why = mismatch
                    break
            if folder is not None:
                break
        if folder is not None:
            problem = f"llama.cpp tools in {folder} do not match pin ({why})"
            if cannot is not None:
                raise OSError(f"{problem}, and {cannot}")
            print(f"{problem}; replacing with fresh checked download.", file=sys.stderr, flush=True)
        elif cannot is not None:
            return None
        for part in parts:
            if _mismatch(target, part) is not None:
                _fetch(part, target, say or (lambda line: print(line, file=sys.stderr, flush=True)))
        return _without_bytecode(target)


def _main() -> int:
    if not tools_published():
        print(f"  gguf       none: {unpublished()}")
        return 0
    try:
        folder = ensure_tools("convert", "llama-quantize", say=print, asked=True)
    except OSError as exc:
        print(f"  gguf       {exc}", file=sys.stderr)
        return 1
    if folder is None:
        print("  gguf       offline mode is on", file=sys.stderr)
        return 1
    print(f"  gguf       llama.cpp {LLAMA_CPP} in {folder}, every file checked")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
