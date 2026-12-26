"""Safe directory walking, manifest sealing/verification, and symlink-confined copying."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from collections.abc import Collection, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, NamedTuple

from actuator.io.atomic import atomic_write_bytes

_LINK_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)


def is_symlink_stat(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in _LINK_TAGS


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_relpath(
    rel: Any, *, forbidden_names: Collection[str] = (), label: str = "manifest"
) -> tuple[PurePosixPath | None, str | None]:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        return None, f"Invalid {label} path: {rel!r}"
    posix = PurePosixPath(rel)
    if posix.is_absolute() or PureWindowsPath(rel).is_absolute():
        return None, f"Absolute path not allowed in {label}: {rel!r}"
    if not posix.parts or ".." in posix.parts:
        return None, f"Path traversal not allowed in {label}: {rel!r}"
    if posix.as_posix() != rel:
        return None, f"Non-canonical path not allowed in {label}: {rel!r}"
    if rel in forbidden_names:
        return None, f"{rel} must not list itself in files."
    return posix, None


def _check_regular(
    path: Path, *, is_dir: bool, label: str, within_root: Path | None
) -> tuple[Path | None, str | None]:
    noun = f"{label} directory" if is_dir else label
    try:
        st = os.lstat(path)
    except OSError:
        return None, f"Missing {noun}: {path}."
    if is_symlink_stat(st):
        msg = (
            f"{noun} cannot be a symlink: {path}."
            if is_dir
            else f"{label} must be a regular file: {path}."
        )
        return None, msg
    if is_dir and not stat.S_ISDIR(st.st_mode):
        return None, f"{label} path is not a directory: {path}."
    if not is_dir and not stat.S_ISREG(st.st_mode):
        return None, f"{label} must be a regular file: {path}."
    resolved = path.resolve(strict=True)
    if within_root is not None and not resolved.is_relative_to(within_root.resolve()):
        where = f"run folder {within_root}" if is_dir else f"directory {within_root}"
        return None, f"{noun} escapes {where}."
    return resolved, None


def check_regular_dir(
    path: Path, *, label: str = "directory", within_root: Path | None = None
) -> tuple[Path | None, str | None]:
    return _check_regular(path, is_dir=True, label=label, within_root=within_root)


def check_regular_file(
    path: Path, *, label: str = "file", within_root: Path | None = None
) -> tuple[Path | None, str | None]:
    return _check_regular(path, is_dir=False, label=label, within_root=within_root)


def _names(folder: Path) -> list[str]:
    with os.scandir(folder) as entries:
        return sorted(entry.name for entry in entries)


def scan_regular_tree(
    root: Path,
    resolved_root: Path,
    *,
    label: str = "artifact",
    exclude: Collection[str] = (),
    compute_sha256: bool = False,
    validate_paths: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    found: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    pending = [(root, "")]
    while pending:
        folder, prefix = pending.pop()
        try:
            names = _names(folder)
        except OSError as exc:
            problems.append(f"Could not scan {label} folder {prefix or '.'}: {exc.strerror or exc}")
            continue
        for name in names:
            rel = f"{prefix}{name}"
            path = folder / name
            if validate_paths:
                _, problem = validate_relpath(rel, label=label)
                if problem:
                    problems.append(problem)
                    continue
            doing = "stat"
            try:
                st = os.lstat(path)
                if is_symlink_stat(st):
                    problems.append(f"Symlink not allowed inside {label}: {rel}")
                elif stat.S_ISDIR(st.st_mode):
                    pending.append((path, f"{rel}/"))
                elif not stat.S_ISREG(st.st_mode):
                    problems.append(f"Non-regular file not allowed inside {label}: {rel}")
                else:
                    doing = "resolve"
                    if not path.resolve(strict=True).is_relative_to(resolved_root):
                        problems.append(f"{label} file escapes directory: {rel}")
                    elif rel not in exclude:
                        doing = "read"
                        digest = {"sha256": sha256_file(path)} if compute_sha256 else {}
                        found[rel] = {"bytes": st.st_size, **digest}
            except OSError as exc:
                problems.append(f"Could not {doing} {label}/{rel}: {exc.strerror or exc}")
    return dict(sorted(found.items())), problems


def compute_tree_manifest(
    root: Path | str, *, exclude: Collection[str] = (), label: str = "artifact"
) -> dict[str, dict[str, Any]]:
    folder = Path(root).expanduser()
    resolved, problem = check_regular_dir(folder, label=label)
    if resolved is None:
        raise ValueError(problem)
    found, problems = scan_regular_tree(
        folder, resolved, label=label, exclude=exclude, compute_sha256=True
    )
    if problems:
        raise ValueError(problems[0])
    return found


def verify_manifest_files(
    files_map: Mapping[str, Any],
    scanned: Mapping[str, Mapping[str, Any]],
    *,
    forbidden_names: Collection[str] = (),
    label: str = "manifest",
) -> tuple[set[str], list[str]]:
    covered: set[str] = set()
    problems: list[str] = []
    for rel, given in sorted(files_map.items()):
        _, problem = validate_relpath(rel, forbidden_names=forbidden_names, label=label)
        if problem is None and rel not in scanned:
            problem = f"Missing {label} file: {rel}"
        if problem is not None:
            problems.append(problem)
            continue
        covered.add(rel)
        spec = given if isinstance(given, Mapping) else {"sha256": given}
        digest = spec.get("sha256")
        if not isinstance(digest, str) or not digest.strip():
            problems.append(f"Missing SHA256 digest in {label} for {rel}")
            continue
        digest = digest.strip().removeprefix("sha256:")
        got = scanned[rel]
        if got["sha256"] != digest:
            problems.append(f"SHA256 mismatch for {rel}: expected {digest}, got {got['sha256']}")
        want = spec.get("bytes")
        size = got.get("bytes", got.get("size_bytes"))
        if type(want) is int and size != want:
            problems.append(f"Size mismatch for {rel}: expected {want} bytes, got {size}")
    return covered, problems


def files_digest(files: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seal_tree(
    root: Path, record: Mapping[str, Any], *, name: str = "bundle_manifest.json", sizes: bool = True
) -> str:
    found = compute_tree_manifest(root, exclude=(name,), label="bundle")
    files = found if sizes else {rel: each["sha256"] for rel, each in found.items()}
    sealed = {**record, "files": files, **({"bundle_sha256": files_digest(files)} if sizes else {})}
    data = (json.dumps(sealed, indent=2, sort_keys=True) + "\n").encode()
    atomic_write_bytes(root / name, data, mode=0o644)
    return hashlib.sha256(data).hexdigest()


class Sealed(NamedTuple):
    manifest: dict[str, Any]
    sha256: str
    files: dict[str, dict[str, Any]]
    problems: list[str]
    extra: list[str]


def open_sealed(root: Path, *, name: str = "bundle_manifest.json", label: str = "bundle") -> Sealed:
    path = root / name
    folder, problem = check_regular_dir(root, label=label)
    if folder is not None:
        _, problem = check_regular_file(path, label=name, within_root=folder)
    if folder is None or problem is not None:
        return Sealed({}, "", {}, [str(problem)], [])
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, ValueError) as exc:
        return Sealed({}, "", {}, [f"Could not parse {path}: {exc}"], [])
    listed = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(listed, dict):
        return Sealed({}, "", {}, [f"{name} must contain a JSON object with a 'files' map."], [])
    found, unreadable = scan_regular_tree(
        root, folder, label=label, exclude=(name,), compute_sha256=True, validate_paths=False
    )
    covered, wrongs = verify_manifest_files(
        listed, found, forbidden_names=(name,), label=f"{label} manifest"
    )
    return Sealed(
        manifest,
        hashlib.sha256(raw).hexdigest(),
        {rel: found[rel] for rel in sorted(covered)},
        wrongs + unreadable,
        sorted(set(found) - covered),
    )


def copy_tree_resolved_safe(src: Path | str, dst: Path | str) -> None:
    """Copy a tree dereferencing symlinks strictly confined inside ``src`` without cycles."""
    label = "harness_patch"
    root = Path(src).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Source path is not a directory: {src}")

    def copy_folder(
        source: Path, target: Path, prefix: str, above: frozenset[tuple[int, int]]
    ) -> None:
        target.mkdir(parents=True, exist_ok=True)
        for name in _names(source):
            if name == ".git":
                continue
            rel = f"{prefix}{name}"
            _, problem = validate_relpath(rel, label=label)
            if problem:
                raise ValueError(problem)
            src_item = source / name
            try:
                st = os.lstat(src_item)
            except OSError as exc:
                raise ValueError(f"Could not stat {rel!r}: {exc.strerror or exc}") from exc
            linked = is_symlink_stat(st)
            if linked:
                try:
                    src_item = src_item.resolve(strict=True)
                except OSError as exc:
                    raise ValueError(
                        f"Dangling or unreadable symlink not allowed in {label}: {rel}"
                    ) from exc
                if not src_item.is_relative_to(root):
                    raise ValueError(f"Symlink escapes editable root and cannot be promoted: {rel}")
                st = os.stat(src_item)
            if stat.S_ISREG(st.st_mode):
                shutil.copy2(src_item, target / name)
            elif stat.S_ISDIR(st.st_mode):
                inode = (st.st_dev, st.st_ino)
                if linked and inode in above:
                    raise ValueError(f"Symlink directory cycle detected: {rel}")
                copy_folder(src_item, target / name, f"{rel}/", above | {inode})
            elif linked:
                raise ValueError(f"Symlink target is not a regular file or directory: {rel}")
            else:
                raise ValueError(f"Non-regular file not allowed in {label}: {rel}")

    top = os.stat(root)
    copy_folder(root, Path(dst).expanduser(), "", frozenset({(top.st_dev, top.st_ino)}))
