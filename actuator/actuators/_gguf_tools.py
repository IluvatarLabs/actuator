"""On-demand installer and locator for pinned llama.cpp GGUF export tools.

Pure Python stdlib (zero third-party imports) so ``actuator export --gguf`` works out of the box
after ``pip install "actuator-train[cuda]"`` or ``pip install "actuator-train[mlx]"`` without
requiring a cloned repository or a second virtual environment.

Pins match ``scripts/install.sh`` (llama.cpp ``b11669``, commit ``620d2225...``). Every binary
archive is verified against its published SHA-256 digest and ``convert_hf_to_gguf.py`` is verified
against its pinned git-blob SHA-1 before being staged into place.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

__all__ = [
    "LLAMA_CPP",
    "LLAMA_CPP_COMMIT",
    "ensure_tools",
    "locate_tools",
    "offline",
    "tools_published",
]

LLAMA_CPP = "b11669"
LLAMA_CPP_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
_CONVERTER_BLOB_HASH = "e09616b190cf124e818d8a740468d4e84086015c"

_ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("Darwin", "arm64"): (
        f"llama-{LLAMA_CPP}-bin-macos-arm64.tar.gz",
        "dbed55493d72bc1ba2babc8770d669c2289b5bc4ee9fb2a4dfc158d45b7d13fd",
    ),
    ("Linux", "x86_64"): (
        f"llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz",
        "cf07c1c112d709bd67e522017471de57ed0ec8bea031d732c5422351c07f65ac",
    ),
    ("Linux", "aarch64"): (
        f"llama-{LLAMA_CPP}-bin-ubuntu-arm64.tar.gz",
        "9ac6fda2058d35677608a06f751a50122ddfa4ce0ddb7f084466b8e79b6d4a99",
    ),
}
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP}"
_SOURCE_ARCHIVE = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.tar.gz"
_TIMEOUT = 120


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def offline() -> bool:
    """Whether environment variables forbid on-demand tool downloads."""
    return (
        _truthy("HF_HUB_OFFLINE")
        or _truthy("ACTUATOR_OFFLINE")
        or _truthy("ACTUATOR_NO_AUTO_INSTALL_TOOLS")
    )


def _asset() -> tuple[str, str] | None:
    return _ASSETS.get((platform.system(), platform.machine()))


def tools_published() -> bool:
    """Whether prebuilt llama.cpp binaries are published for this OS/architecture."""
    return _asset() is not None


def _cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "actuator" / "llama.cpp"


def _exe() -> str:
    return ".exe" if os.name == "nt" else ""


def _has_converter(root: Path) -> bool:
    return (root / "convert" / "convert_hf_to_gguf.py").is_file()


def _has_quantize(root: Path) -> bool:
    return (root / "bin" / f"llama-quantize{_exe()}").is_file()


def _has_imatrix(root: Path) -> bool:
    return (root / "bin" / f"llama-imatrix{_exe()}").is_file()


def _has_perplexity(root: Path) -> bool:
    return (root / "bin" / f"llama-perplexity{_exe()}").is_file()


def locate_tools(
    *,
    need_converter: bool = False,
    need_quantize: bool = False,
    need_imatrix: bool = False,
    need_perplexity: bool = False,
) -> Path:
    """Return the active llama.cpp tools directory: ``<sys.prefix>/llama.cpp`` first (matching
    ``scripts/install.sh``), falling back to ``~/.cache/actuator/llama.cpp`` if installed there.

    When capability flags are passed, prefers a candidate directory satisfying ALL requested
    capabilities. When no flags are passed, prefers a complete directory having both the
    converter and ``llama-quantize`` over a partial directory having only one.
    """
    primary = Path(sys.prefix) / "llama.cpp"
    cached = _cache_dir()
    candidates = [primary, cached] if cached != primary else [primary]

    if need_converter or need_quantize or need_imatrix or need_perplexity:
        for cand in candidates:
            if (
                (not need_converter or _has_converter(cand))
                and (not need_quantize or _has_quantize(cand))
                and (not need_imatrix or _has_imatrix(cand))
                and (not need_perplexity or _has_perplexity(cand))
            ):
                return cand
        for cand in candidates:
            if (
                (need_converter and _has_converter(cand))
                or (need_quantize and _has_quantize(cand))
                or (need_imatrix and _has_imatrix(cand))
                or (need_perplexity and _has_perplexity(cand))
            ):
                return cand
        return primary

    for cand in candidates:
        if _has_converter(cand) and _has_quantize(cand):
            return cand
    for cand in candidates:
        if _has_converter(cand) or _has_quantize(cand):
            return cand
    return primary


def _writable_target(preferred: Path | None = None) -> Path:
    candidates = [preferred] if preferred is not None else []
    candidates.extend([Path(sys.prefix) / "llama.cpp", _cache_dir()])
    for cand in candidates:
        if cand.exists():
            if os.access(cand, os.W_OK):
                return cand
            continue
        ancestor = next((p for p in cand.parents if p.exists()), None)
        if ancestor is not None and os.access(ancestor, os.W_OK):
            return cand
    return _cache_dir()


@contextlib.contextmanager
def _install_lock(target: Path) -> Iterator[None]:
    """Serialize llama.cpp tool installs into ``target`` across concurrent processes."""
    target.mkdir(parents=True, exist_ok=True)
    lock_path = target / ".llama-install.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        try:
            import fcntl
        except ImportError:
            fcntl = None  # Windows fallback
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _swap_dir(staged: Path, final: Path) -> None:
    """Replace ``final`` with ``staged`` via rename-aside so a crash or error never clobbers
    an existing working install."""
    backup = final.parent / f".{final.name}.old.{os.getpid()}"
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    moved_old = False
    if final.exists():
        final.rename(backup)
        moved_old = True
    try:
        staged.rename(final)
    except BaseException:
        if moved_old and backup.exists() and not final.exists():
            try:
                backup.rename(final)
            except OSError:
                pass
        raise
    if moved_old and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "actuator"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _validate_member(member: tarfile.TarInfo, dest_resolved: Path) -> None:
    """Manual path/symlink/hardlink/device validation for Python 3.11.0–3.11.3 where
    ``TarFile.extractall`` lacks ``filter="data"``."""
    if member.isdev():
        raise OSError(f"Refusing to extract special device member from archive: {member.name!r}")
    name_path = Path(member.name)
    if name_path.is_absolute() or ".." in name_path.parts:
        raise OSError(f"Refusing to extract unsafe archive path: {member.name!r}")
    target = (dest_resolved / name_path).resolve()
    if not target.is_relative_to(dest_resolved):
        raise OSError(f"Refusing to extract archive path escaping destination: {member.name!r}")
    if member.issym():
        link_path = Path(member.linkname)
        if link_path.is_absolute():
            raise OSError(
                f"Refusing to extract absolute symlink from archive: {member.name!r} -> {member.linkname!r}"
            )
        link_target = (target.parent / link_path).resolve()
        if not link_target.is_relative_to(dest_resolved):
            raise OSError(
                f"Refusing to extract escaping symlink from archive: {member.name!r} -> {member.linkname!r}"
            )
    elif member.islnk():
        link_path = Path(member.linkname)
        if link_path.is_absolute() or ".." in link_path.parts:
            raise OSError(
                f"Refusing to extract unsafe hardlink from archive: {member.name!r} -> {member.linkname!r}"
            )
        link_target = (dest_resolved / link_path).resolve()
        if not link_target.is_relative_to(dest_resolved):
            raise OSError(
                f"Refusing to extract escaping hardlink from archive: {member.name!r} -> {member.linkname!r}"
            )


def _extract_stripped(archive: Path, dest: Path, prefixes: tuple[str, ...] | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        members: list[tarfile.TarInfo] = []
        for member in bundle.getmembers():
            raw_path = Path(member.name)
            if raw_path.is_absolute() or ".." in raw_path.parts:
                raise OSError(f"Refusing to extract unsafe archive path: {member.name!r}")
            parts = raw_path.parts[1:]
            if not parts:
                continue
            rel = "/".join(parts)
            if prefixes is not None and not any(
                rel == p or rel.startswith(f"{p}/") for p in prefixes
            ):
                continue
            member.name = rel
            if member.islnk():
                raw_link = Path(member.linkname)
                if raw_link.is_absolute() or ".." in raw_link.parts:
                    raise OSError(f"Refusing to extract unsafe hardlink: {member.linkname!r}")
                link_parts = raw_link.parts[1:]
                if not link_parts:
                    continue
                member.linkname = "/".join(link_parts)
            members.append(member)
        if "filter" in inspect.signature(bundle.extractall).parameters:
            bundle.extractall(dest, members=members, filter="data")
        else:
            dest_resolved = dest.resolve()
            for member in members:
                _validate_member(member, dest_resolved)
                member.mode &= 0o777
            bundle.extractall(dest, members=members)


def ensure_tools(
    *,
    need_quantize: bool,
    need_imatrix: bool = False,
    need_converter: bool = True,
    say: Callable[[str], None] | None = None,
) -> Path | None:
    """Ensure pinned llama.cpp converter (and binaries when requested) are installed locally.

    Returns the directory containing the installed tools, or ``None`` if offline or unsupported
    for automatic download. Raises ``OSError`` on download or checksum verification failures.
    """
    current = locate_tools(
        need_converter=need_converter,
        need_quantize=need_quantize,
        need_imatrix=need_imatrix,
    )
    has_conv = _has_converter(current)
    has_quant = _has_quantize(current)
    has_imatrix = _has_imatrix(current)
    if (
        (not need_converter or has_conv)
        and (not need_quantize or has_quant)
        and (not need_imatrix or has_imatrix)
    ):
        return current
    if offline():
        return None
    asset_info = _asset()
    if (need_quantize or need_imatrix) and asset_info is None:
        return None

    target = _writable_target(current if (has_conv or has_quant or has_imatrix) else None)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        fallback = _cache_dir()
        if target == fallback:
            raise
        target = fallback
        target.mkdir(parents=True, exist_ok=True)

    emit = say or (lambda msg: print(msg, file=sys.stderr, flush=True))
    with _install_lock(target):
        target_has_conv = _has_converter(target)
        target_has_quant = _has_quantize(target)
        target_has_imatrix = _has_imatrix(target)
        if (
            (not need_converter or target_has_conv)
            and (not need_quantize or target_has_quant)
            and (not need_imatrix or target_has_imatrix)
        ):
            return target

        with tempfile.TemporaryDirectory(prefix=".llama-install-", dir=target) as scratch_str:
            scratch = Path(scratch_str)
            if (
                (need_quantize or need_imatrix)
                and asset_info is not None
                and not (
                    (not need_quantize or target_has_quant)
                    and (not need_imatrix or target_has_imatrix)
                )
            ):
                asset_name, expected_sha256 = asset_info
                bin_tar = scratch / asset_name
                emit(
                    f"  installing llama.cpp {LLAMA_CPP} binaries into {target} "
                    f"(one-time download, SHA-256 verified) ..."
                )
                _download(f"{_RELEASE}/{asset_name}", bin_tar)
                actual = hashlib.sha256(bin_tar.read_bytes()).hexdigest()
                if actual != expected_sha256:
                    raise OSError(
                        f"{asset_name} SHA-256 mismatch (expected {expected_sha256}, got {actual})"
                    )
                staged_bin = scratch / "bin"
                _extract_stripped(bin_tar, staged_bin)
                _swap_dir(staged_bin, target / "bin")

            if need_converter and not _has_converter(target):
                src_tar = scratch / f"llama-{LLAMA_CPP_COMMIT[:12]}.tar.gz"
                emit(f"  installing llama.cpp {LLAMA_CPP} GGUF converter into {target} ...")
                _download(_SOURCE_ARCHIVE, src_tar)
                staged_conv = scratch / "convert"
                _extract_stripped(
                    src_tar,
                    staged_conv,
                    prefixes=("convert_hf_to_gguf.py", "conversion", "gguf-py"),
                )
                script = staged_conv / "convert_hf_to_gguf.py"
                if not script.is_file():
                    raise OSError(
                        "downloaded llama.cpp archive did not contain convert_hf_to_gguf.py"
                    )
                raw = script.read_bytes()
                blob_hash = hashlib.sha1(
                    b"blob %d\0" % len(raw) + raw, usedforsecurity=False
                ).hexdigest()
                if blob_hash != _CONVERTER_BLOB_HASH:
                    raise OSError(
                        f"convert_hf_to_gguf.py git-blob hash mismatch "
                        f"(expected {_CONVERTER_BLOB_HASH}, got {blob_hash})"
                    )
                _swap_dir(staged_conv, target / "convert")

    return target
