"""Container-side hook snapshot and cleanup script executed under ``python -S -I -c``.

Loaded verbatim by :mod:`actuator.adapters.trl.harbor_native` and run inside Harbor
containers to detect and remove agent-planted Python/pytest/git startup hooks before
running the verifier. Must remain self-contained pure stdlib.
"""

import base64
import glob
import hashlib
import json
import os
import sys
import sysconfig

NAMES = {"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini"}


def digest(path: str) -> str:
    if os.path.islink(path):
        try:
            return "symlink:" + os.readlink(path)
        except OSError:
            return "symlink:?"
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        try:
            st = os.lstat(path)
            return f"stat:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            return "unreadable"


def is_git_hook(root: str, name: str) -> bool:
    return (
        not name.endswith(".sample")
        and os.path.basename(root) == "hooks"
        and os.path.basename(os.path.dirname(root)) == ".git"
    )


def collect() -> dict[str, str]:
    found: dict[str, str] = {}
    for base in ("/app", "/workdir"):
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base, followlinks=False):
            if os.path.basename(root) == ".git":
                dirs[:] = [d for d in dirs if d == "hooks"]
            for name in files:
                if name in NAMES or name.endswith(".pth") or is_git_hook(root, name):
                    p = os.path.join(root, name)
                    found[p] = digest(p)
    site_dirs: list[str] = []
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            val = paths.get(key)
            if val:
                site_dirs.append(val)
    except (OSError, KeyError, AttributeError, ValueError):
        pass
    try:
        user_lib = sysconfig.get_path("purelib", "posix_user")
        if user_lib:
            site_dirs.append(user_lib)
    except (OSError, KeyError, AttributeError, ValueError):
        pass
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        site_dirs.extend(glob.glob(os.path.join(venv, "lib", "python*", "site-packages")))
    for pattern in (
        "/usr/lib/python*/dist-packages",
        "/usr/lib/python*/site-packages",
        "/usr/local/lib/python*/dist-packages",
        "/usr/local/lib/python*/site-packages",
        "/opt/*/lib/python*/site-packages",
        "/root/.local/lib/python*/site-packages",
        os.path.join(os.sep, "home", "*", ".local", "lib", "python*", "site-packages"),
    ):
        site_dirs.extend(glob.glob(pattern))
    seen: set[str] = set()
    for sdir in site_dirs:
        if not sdir or not os.path.isdir(sdir):
            continue
        real = os.path.realpath(sdir)
        if real in seen:
            continue
        seen.add(real)
        try:
            entries = list(os.scandir(real))
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if not (name in NAMES or name.endswith(".pth")):
                continue
            if entry.is_symlink() or entry.is_file(follow_symlinks=False):
                found[entry.path] = digest(entry.path)
    return found


def _run_cli(argv: list[str]) -> None:
    mode = argv[1]
    current = collect()
    if mode == "snapshot":
        print(json.dumps(current))
    elif mode == "scrub":
        baseline = json.loads(base64.b64decode(argv[2]).decode("utf-8"))
        removed: list[str] = []
        for path, sig in sorted(current.items()):
            if baseline.get(path) != sig:
                try:
                    os.unlink(path)
                    removed.append(path)
                except PermissionError:
                    try:
                        parent = os.path.dirname(path)
                        os.chmod(parent, os.stat(parent).st_mode | 0o200)
                        os.unlink(path)
                        removed.append(path)
                    except OSError:
                        pass
                except OSError:
                    pass
        print(json.dumps(removed))


if __name__ == "__main__":
    _run_cli(sys.argv)
