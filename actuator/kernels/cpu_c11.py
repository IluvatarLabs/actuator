"""Hardened ``cpu_c11`` tokenizer kernel verifier and dedicated Linux ``docker_cpu`` sandbox.

Trust & isolation architecture
------------------------------
1. **First-party reviewed reference (`atok_reference.c`):**
   Audited C11 + SIMD (AVX2 / ARM NEON / scalar) + optional PCRE2 source shipped
   at :data:`FIRST_PARTY_ATOK_REFERENCE_PATH`. May compile and run locally on
   POSIX hosts (Linux x86_64/ARM64, macOS Apple Silicon) ONLY when its SHA-256
   matches :func:`first_party_atok_reference_sha256`.
2. **Untrusted / LLM-synthesized C11 (`verify_cpu_c11_candidate`):**
   **NEVER** compiled, loaded, or executed on the host, NEVER ``ctypes``-loaded
   into Python, and **REFUSED loudly** on ``subprocess_local``, ``docker_gpu``,
   macOS, and Windows. Allowed ONLY on Linux with ``isolation="docker_cpu"``:
   - Static C11 header & construct allowlist (:func:`audit_c11_source`) BEFORE
     spawning any container.
   - Dedicated two-container compile -> ``chmod 0555`` -> standalone C worker
     handoff (:func:`build_docker_cpu_cmd`), keeping GPU
     :func:`actuator.kernels.verifier.build_docker_run_cmd` untouched.
   - Mandatory ASan/UBSan (``worker_asan``) across all 6 stages and TSan
     (``worker_tsan``, ``num_threads=4``) before timing ``worker_opt``.
   - Post-exit parent reference oracle enforcing 100% exact ``int32`` equality
     (``tokenizer_bit_exact``) across all 6 stages including all **1,112,064**
     valid Unicode scalar values.
   - Parent-owned wall-clock + host-read Linux cgroup v2 ``cpu.stat``
     (``usage_usec``) timing on held-out natural text (never self-reported
     ``RUSAGE_SELF``) + honest CPU DRAM memory-read floor sanity check.

Zero top-level ``torch``, ``triton``, or ``mlx`` imports (pure stdlib).
"""

from __future__ import annotations

import array
import errno
import hashlib
import json
import math
import os
import platform
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels.roofline import PhysicalFloorCheck
from actuator.kernels.tokenizer_spec import AtokMetadata, export_atok, parse_atok_header
from actuator.kernels.verifier import (
    StageResult,
    TimingResult,
    VerificationReceipt,
)

__all__ = [
    "ALLOWED_C11_HEADERS",
    "CPU_C11_STAGE_NAMES",
    "DEFAULT_CPU_DRAM_BW_BYTES_PER_S",
    "DEFAULT_DOCKER_CPU_IMAGE",
    "DOCKERFILE_CPU_C11_PATH",
    "FIRST_PARTY_ATOK_REFERENCE_PATH",
    "FIRST_PARTY_ATOK_WORKER_MAIN_PATH",
    "ISOLATION_DOCKER_CPU",
    "ISOLATION_FIRST_PARTY_LOCAL",
    "audit_c11_source",
    "build_docker_cpu_cmd",
    "build_heldout_natural_corpus",
    "detect_c11_toolchain",
    "first_party_atok_reference_sha256",
    "read_container_cgroup_cpu_usec",
    "verify_cpu_c11_candidate",
    "verify_cpu_c11_negative_controls",
    "verify_first_party_atok_reference",
]

ISOLATION_DOCKER_CPU = "docker_cpu"
ISOLATION_FIRST_PARTY_LOCAL = "first_party_local"
DEFAULT_DOCKER_CPU_IMAGE = "actuator-cpu-c11:latest"
DOCKER_TSAN_SECCOMP_PATH = Path(__file__).resolve().parent / "docker" / "seccomp_tsan.json"

# Conservative upper ceiling for workstation/server CPU DRAM read bandwidth (400 GB/s).
DEFAULT_CPU_DRAM_BW_BYTES_PER_S = 400e9

_KERNELS_DIR = Path(__file__).resolve().parent
FIRST_PARTY_ATOK_REFERENCE_PATH = _KERNELS_DIR / "c_src" / "atok_reference.c"
FIRST_PARTY_ATOK_WORKER_MAIN_PATH = _KERNELS_DIR / "c_src" / "atok_worker_main.c"
DOCKERFILE_CPU_C11_PATH = _KERNELS_DIR / "docker" / "Dockerfile.cpu_c11"

CPU_C11_STAGE_NAMES: tuple[str, ...] = (
    "smoke",
    "all_unicode_codepoints",
    "unicode_sequences",
    "special_and_chat",
    "multi_thread_determinism",
    "adversarial_pathological",
)

ALLOWED_C11_HEADERS: frozenset[str] = frozenset(
    {
        "stdint.h",
        "stddef.h",
        "stdbool.h",
        "limits.h",
        "string.h",
        "stdlib.h",
        "math.h",
        "pthread.h",
        "immintrin.h",
        "arm_neon.h",
        "pcre2.h",
    }
)

_ALLOWED_PP_DIRECTIVES: frozenset[str] = frozenset(
    {"include", "define", "undef", "if", "ifdef", "ifndef", "elif", "else", "endif", "error"}
)

_BANNED_PP_DIRECTIVES: frozenset[str] = frozenset(
    {"include_next", "embed", "line", "pragma", "import", "warning"}
)

_FORBIDDEN_C11_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "_Pragma",
        "__attribute__",
        "__attribute",
        "asm",
        "__asm",
        "__asm__",
        "system",
        "popen",
        "pclose",
        "exec",
        "execl",
        "execle",
        "execlp",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fexecve",
        "posix_spawn",
        "posix_spawnp",
        "fork",
        "vfork",
        "clone",
        "dlopen",
        "dlsym",
        "dlvsym",
        "dlclose",
        "fopen",
        "freopen",
        "fdopen",
        "open",
        "openat",
        "creat",
        "write",
        "read",
        "fwrite",
        "fread",
        "fputs",
        "fputc",
        "puts",
        "putchar",
        "printf",
        "fprintf",
        "vprintf",
        "vfprintf",
        "dprintf",
        "vdprintf",
        "fflush",
        "dup",
        "dup2",
        "dup3",
        "pipe",
        "pipe2",
        "close",
        "lseek",
        "pread",
        "pwrite",
        "readv",
        "writev",
        "send",
        "recv",
        "sendmsg",
        "recvmsg",
        "stdout",
        "stdin",
        "stderr",
        "fileno",
        "fcntl",
        "ioctl",
        "prctl",
        "seccomp",
        "_exit",
        "_Exit",
        "exit",
        "quick_exit",
        "abort",
        "setjmp",
        "longjmp",
        "signal",
        "sigaction",
        "raise",
        "alarm",
        "sleep",
        "usleep",
        "nanosleep",
        "socket",
        "socketpair",
        "connect",
        "bind",
        "listen",
        "accept",
        "sendto",
        "recvfrom",
        "mmap",
        "mprotect",
        "syscall",
        "PyRun_SimpleString",
        "PyRun_String",
        "Py_Initialize",
        "Py_Main",
        "getenv",
        "setenv",
        "putenv",
        "unsetenv",
        "remove",
        "unlink",
        "rename",
        "chmod",
        "chown",
        "kill",
        "ptrace",
    }
)

_ABI_ALLOWED_EXTERN_RE = re.compile(
    r"extern\s+(?:"
    r"const\s+int32_t\s+ACTUATOR_REPLACED_COUNT"
    r"|(?:struct\s+)?AtokCtx\s*\*\s*atok_init\s*\([^;{}]*\)"
    r"|void\s+atok_free\s*\([^;{}]*\)"
    r"|int64_t\s+atok_encode_batch\s*\([^;{}]*\)"
    r")\s*;"
)

_TRIGRAPH_RE = re.compile(r"\?\?[=/'()!<>-]")
_DIGRAPH_RE = re.compile(r"%:%:|%:|<:|:>|<%|%>")
_INCLUDE_ANGLE_RE = re.compile(r"^\s*#\s*include\s*<\s*([A-Za-z0-9_./-]+)\s*>\s*$")
_PP_LINE_RE = re.compile(r"^\s*#\s*([A-Za-z_][A-Za-z0-9_]*)")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_LINE_SPLICE_RE = re.compile(r"\\[ \t]*\n")

_SANITIZER_DIAG_MARKERS: tuple[str, ...] = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "ThreadSanitizer",
    "LeakSanitizer",
    "ERROR: Sanitizer",
    "WARNING: ThreadSanitizer",
    "SUMMARY: AddressSanitizer",
    "SUMMARY: UndefinedBehaviorSanitizer",
    "SUMMARY: ThreadSanitizer",
    "runtime error:",
)

_MAX_STDERR_CAPTURE_BYTES = 65536
_MAX_WORKER_TOKENS_HARD_CAP = 64_000_000

_WORKER_REQ_STRUCT = struct.Struct("<IiiiQ")
_WORKER_RESP_STRUCT = struct.Struct("<iiQQ")

_CMD_QUIT = 0
_CMD_ENCODE_BATCH = 1
_CMD_ENCODE_TIMED_REPEATS = 2


def first_party_atok_reference_sha256() -> str:
    """Return the SHA-256 hex digest of shipped first-party ``atok_reference.c``."""
    if not FIRST_PARTY_ATOK_REFERENCE_PATH.is_file():
        raise ActuatorRefusal(
            f"First-party atok_reference.c is missing at {FIRST_PARTY_ATOK_REFERENCE_PATH}.",
            code="runtime_failed",
        )
    return hashlib.sha256(FIRST_PARTY_ATOK_REFERENCE_PATH.read_bytes()).hexdigest()


def _strip_c_comments(source: str) -> str:
    """Strip ``/* ... */`` and ``// ...`` comments while preserving line breaks."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str: str | None = None
    while i < n:
        ch = source[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_c_literals(code_no_comments: str) -> str:
    """Replace string and character literal contents with spaces for identifier scanning."""
    out: list[str] = []
    i = 0
    n = len(code_no_comments)
    while i < n:
        ch = code_no_comments[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = code_no_comments[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == "\n":
                    out.append("\n")
                i += 1
                if c == quote:
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _native_march_flags(arch: str | None = None) -> list[str]:
    """Return ``['-march=native']`` on x86_64/ARM64 POSIX hosts."""
    machine = str(arch or platform.machine() or "").strip().lower()
    if machine in ("x86_64", "amd64", "arm64", "aarch64"):
        return ["-march=native"]
    return []


def _has_sanitizer_diagnostic(stderr_text: str) -> bool:
    """Return True if sanitizer output contains ANY ASan/UBSan/TSan diagnostic."""
    if not stderr_text:
        return False
    return any(marker in stderr_text for marker in _SANITIZER_DIAG_MARKERS)


def _validate_cgroup_cpu_consistency(
    *,
    cgroup_cpu_delta_usec: int | None,
    wall_total_us: float,
    num_threads: int,
) -> tuple[bool, str]:
    """Validate host-read cgroup v2 CPU delta against parent wall-clock time under docker_cpu.

    Rejects missing cgroup telemetry, zero CPU burn on non-trivial work, and
    excess CPU burn beyond the declared thread budget (catching hidden background
    pre-tokenize/spin threads).
    """
    if cgroup_cpu_delta_usec is None:
        return False, "cgroup_unavailable"
    if cgroup_cpu_delta_usec <= 0:
        return False, "cgroup_cpu_zero_delta"
    max_expected_usec = max(1.0, float(wall_total_us)) * (float(max(1, int(num_threads))) + 1.0) + 150_000.0
    if float(cgroup_cpu_delta_usec) > max_expected_usec:
        return False, "cgroup_cpu_exceeds_thread_budget"
    return True, "ok"


def audit_c11_source(source: str) -> tuple[bool, str, str]:
    """Static C11 security allowlist rejecting unsafe headers, directives, and symbols.

    Follows ISO C11 translation stages strictly:
    - Step 1: normalize line endings and reject trigraphs.
    - Step 2: join backslash-newline line splices BEFORE stripping comments.
    - Step 3: strip comments and literals, reject digraphs and ``##`` token pasting,
      audit preprocessor directives, forbid dangerous libc/system symbols, and require
      every ``extern`` line to fullmatch an allowed ABI declaration.

    Returns ``(ok, error_class, error_message)``.
    """
    if not isinstance(source, str) or not source.strip():
        return False, "forbidden_c11_construct", "empty C11 source"
    if "\x00" in source:
        return False, "forbidden_c11_construct", "NUL byte forbidden in C11 source"

    # Step 1: Normalize line endings and reject ISO C trigraphs before splicing
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    tri_m = _TRIGRAPH_RE.search(normalized)
    if tri_m is not None:
        return (
            False,
            "forbidden_c11_construct",
            f"ISO C trigraph {tri_m.group(0)!r} is forbidden",
        )

    # Step 2: Join ISO C11 backslash-newline line splices BEFORE comment stripping!
    spliced = _LINE_SPLICE_RE.sub("", normalized)

    # Step 3: Strip comments after line splicing
    no_comments = _strip_c_comments(spliced)
    logical_lines = no_comments.split("\n")

    # 1. Preprocessor audit
    for lineno, line in enumerate(logical_lines, start=1):
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        m = _PP_LINE_RE.match(stripped)
        if not m:
            return False, "forbidden_c11_construct", f"line {lineno}: malformed preprocessor directive"
        directive = m.group(1)
        if directive in _BANNED_PP_DIRECTIVES:
            return (
                False,
                "forbidden_c11_construct",
                f"line {lineno}: forbidden preprocessor directive #{directive}",
            )
        if directive not in _ALLOWED_PP_DIRECTIVES:
            return (
                False,
                "forbidden_c11_construct",
                f"line {lineno}: disallowed preprocessor directive #{directive}",
            )
        if directive == "include":
            im = _INCLUDE_ANGLE_RE.match(stripped)
            if not im:
                return (
                    False,
                    "forbidden_c11_construct",
                    f"line {lineno}: quoted or computed #include is forbidden ({stripped!r})",
                )
            hdr = im.group(1)
            if hdr not in ALLOWED_C11_HEADERS:
                return (
                    False,
                    "forbidden_c11_construct",
                    f"line {lineno}: header <{hdr}> is outside the C11 allowlist",
                )

    # 2. Code body audit (with literals stripped so regex/string constants don't false-positive)
    code_only = _strip_c_literals("\n".join(logical_lines))

    # Reject digraphs (%:, %:%:, <:, :>, <%, %>) and ## token pasting anywhere outside strings/comments
    dig_m = _DIGRAPH_RE.search(code_only)
    if dig_m is not None:
        return (
            False,
            "forbidden_c11_construct",
            f"ISO C digraph {dig_m.group(0)!r} is forbidden",
        )
    if "##" in code_only:
        return (
            False,
            "forbidden_c11_construct",
            "preprocessor token pasting operator '##' is forbidden",
        )

    for lineno, line in enumerate(code_only.split("\n"), start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            # Still reject forbidden identifiers in #define / #if macro lines
            macro_tail = stripped[1:]
            for tok in _IDENT_RE.findall(macro_tail):
                if tok in _FORBIDDEN_C11_IDENTIFIERS:
                    return (
                        False,
                        "forbidden_c11_construct",
                        f"line {lineno}: forbidden identifier {tok!r} in preprocessor line",
                    )
            continue
        for tok in _IDENT_RE.findall(line):
            if tok in _FORBIDDEN_C11_IDENTIFIERS:
                return (
                    False,
                    "forbidden_c11_construct",
                    f"line {lineno}: forbidden C11 construct or symbol {tok!r}",
                )
            if tok == "extern":
                if _ABI_ALLOWED_EXTERN_RE.fullmatch(stripped) is None:
                    return (
                        False,
                        "forbidden_c11_construct",
                        f"line {lineno}: non-ABI or compound extern declaration is forbidden",
                    )

    # 3. Verify required ABI symbols appear in source
    for sym in ("ACTUATOR_REPLACED_COUNT", "atok_init", "atok_free", "atok_encode_batch"):
        if sym not in code_only:
            return (
                False,
                "missing_abi_symbol",
                f"candidate C11 source is missing required ABI symbol {sym!r}",
            )

    return True, "", ""


def detect_c11_toolchain() -> dict[str, Any]:
    """Detect local POSIX C11 compiler and optional ``libpcre2-8`` flags."""
    if sys.platform.startswith("win"):
        raise ActuatorRefusal(
            "C11/SIMD tokenizer kernels are unsupported on Windows hosts; use stock AutoTokenizer.",
            code="hardware_unsupported",
            facts={"platform": sys.platform},
        )
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise ActuatorRefusal(
            "No C11 compiler (clang/gcc/cc) found in PATH; install clang or gcc to build cpu_c11 kernels.",
            code="hardware_unsupported",
            facts={"missing": "c11_compiler"},
        )

    pcre2_cflags: list[str] = []
    pcre2_libs: list[str] = []
    has_pcre2 = False
    pkg_cfg = shutil.which("pkg-config")
    if pkg_cfg:
        try:
            cf = subprocess.run(
                [pkg_cfg, "--cflags", "libpcre2-8"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            lf = subprocess.run(
                [pkg_cfg, "--libs", "libpcre2-8"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if cf.returncode == 0 and lf.returncode == 0:
                pcre2_cflags = [t for t in cf.stdout.split() if t]
                pcre2_libs = [t for t in lf.stdout.split() if t]
                has_pcre2 = True
        except (OSError, subprocess.TimeoutExpired):
            pass

    if not has_pcre2:
        # Probe standard Unix / Homebrew include paths if pkg-config is absent.
        for inc_dir, lib_dir in (
            ("/usr/include", "/usr/lib"),
            ("/opt/homebrew/include", "/opt/homebrew/lib"),
            ("/usr/local/include", "/usr/local/lib"),
        ):
            if (Path(inc_dir) / "pcre2.h").is_file():
                pcre2_cflags = [f"-I{inc_dir}"]
                pcre2_libs = [f"-L{lib_dir}", "-lpcre2-8"]
                has_pcre2 = True
                break

    ver = ""
    try:
        v_proc = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=5.0, check=False)
        ver = (v_proc.stdout or v_proc.stderr or "").splitlines()[0].strip() if (v_proc.stdout or v_proc.stderr) else ""
    except (OSError, subprocess.TimeoutExpired, IndexError):
        ver = ""

    return {
        "cc": cc,
        "cc_version": ver,
        "arch": platform.machine(),
        "platform": sys.platform,
        "has_pcre2": has_pcre2,
        "pcre2_cflags": pcre2_cflags,
        "pcre2_libs": pcre2_libs,
    }


def _docker_cpu_available(docker_image: str) -> bool:
    if sys.platform != "linux":
        return False
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        img = subprocess.run(
            [docker_bin, "image", "inspect", docker_image],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return img.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def build_docker_cpu_cmd(
    *,
    role: str,
    container_name: str,
    docker_image: str = DEFAULT_DOCKER_CPU_IMAGE,
    src_dir: Path | None = None,
    bin_dir: Path | None = None,
    table_path: Path | None = None,
    command: Sequence[str] = (),
    uid: int | None = None,
    gid: int | None = None,
    seccomp_profile: Path | None = None,
) -> list[str]:
    """Build a hardened Linux ``docker_cpu`` command for Container 1 (compile) or Container 2 (run).

    Never mutates GPU :func:`actuator.kernels.verifier.build_docker_run_cmd` and
    never requests GPUs, network, root privileges (UID/GID 0), or writable rootfs.
    Uses valid Moby ``--mount type=bind,...`` syntax for bind mounts.
    """
    if uid is not None:
        eff_uid = int(uid)
    elif hasattr(os, "geteuid"):
        eff_uid = os.geteuid()
    elif hasattr(os, "getuid"):
        eff_uid = os.getuid()
    else:
        eff_uid = 65532

    if gid is not None:
        eff_gid = int(gid)
    elif hasattr(os, "getegid"):
        eff_gid = os.getegid()
    elif hasattr(os, "getgid"):
        eff_gid = os.getgid()
    else:
        eff_gid = 65532

    if eff_uid <= 0 or eff_gid <= 0:
        raise ActuatorRefusal(
            f"Refusing to run untrusted docker_cpu container as root (UID={eff_uid}, GID={eff_gid}). "
            "Run as a non-root user or pass explicit non-root uid/gid (e.g., 65532:65532).",
            code="incompatible",
            facts={"uid": eff_uid, "gid": eff_gid},
        )

    if role == "compile":
        memory_limit = "2g"
    elif role == "run":
        memory_limit = "4g"
    else:
        raise ValueError(f"Unknown docker_cpu role {role!r}; expected 'compile' or 'run'.")

    cmd = [
        "docker",
        "run",
        "-i",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        *(
            [f"--security-opt=seccomp={seccomp_profile.resolve()}"]
            if seccomp_profile is not None and seccomp_profile.is_file()
            else []
        ),
        "--user",
        f"{eff_uid}:{eff_gid}",
        "--pids-limit=64",
        f"--memory={memory_limit}",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "-e",
        "TMPDIR=/tmp",
    ]

    if role == "compile":
        if src_dir is None or bin_dir is None:
            raise ValueError("compile role requires both src_dir and bin_dir")
        cmd.extend(
            [
                "--mount",
                f"type=bind,source={src_dir.resolve()},target=/work/src,readonly",
                "--mount",
                f"type=bind,source={bin_dir.resolve()},target=/work/bin",
            ]
        )
    else:
        if bin_dir is None or table_path is None:
            raise ValueError("run role requires both bin_dir and table_path")
        cmd.extend(
            [
                "--mount",
                f"type=bind,source={bin_dir.resolve()},target=/work/bin,readonly",
                "--mount",
                f"type=bind,source={table_path.resolve()},target=/work/table.atok,readonly",
            ]
        )

    cmd.append(docker_image)
    cmd.extend(str(arg) for arg in command)
    return cmd


def read_container_cgroup_cpu_usec(container_id_or_name: str) -> int | None:
    """Read Linux cgroup v2 ``cpu.stat`` ``usage_usec`` from the host kernel for a container.

    Returns ``None`` on non-Linux hosts or if the container cgroup is unavailable.
    Never trusts worker self-reported ``RUSAGE_SELF``.
    """
    if sys.platform != "linux" or not container_id_or_name:
        return None
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return None
    try:
        insp = subprocess.run(
            [docker_bin, "inspect", "--format", "{{.Id}}", container_id_or_name],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        cid = (insp.stdout or "").strip() if insp.returncode == 0 else container_id_or_name
    except (OSError, subprocess.TimeoutExpired):
        cid = container_id_or_name

    candidates = (
        Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/cpu.stat"),
        Path(f"/sys/fs/cgroup/docker/{cid}/cpu.stat"),
        Path(f"/sys/fs/cgroup/docker-{cid}.scope/cpu.stat"),
    )
    for stat_path in candidates:
        try:
            if stat_path.is_file():
                for line in stat_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("usage_usec "):
                        return int(line.split()[1])
        except (OSError, ValueError):
            continue
    return None


def _pack_batch_request(
    cmd: int,
    texts: Sequence[str],
    *,
    add_special_tokens: bool,
    repeats: int = 1,
) -> tuple[bytes, int]:
    """Pack texts into the binary framing format expected by ``atok_worker_main.c``."""
    encoded = [t.encode("utf-8") for t in texts]
    offsets = array.array("Q", [0])
    cursor = 0
    for b in encoded:
        cursor += len(b)
        offsets.append(cursor)
    if sys.byteorder != "little":
        offsets.byteswap()
    text_buf = b"".join(encoded)
    header = _WORKER_REQ_STRUCT.pack(
        int(cmd),
        1 if add_special_tokens else 0,
        len(encoded),
        int(max(1, repeats)),
        len(text_buf),
    )
    return header + offsets.tobytes() + text_buf, len(text_buf)


def _append_bounded_stderr(stderr_buf: bytearray, chunk: bytes) -> None:
    if not chunk:
        return
    stderr_buf.extend(chunk)
    if len(stderr_buf) > _MAX_STDERR_CAPTURE_BYTES:
        del stderr_buf[: len(stderr_buf) - _MAX_STDERR_CAPTURE_BYTES]


def _drain_stderr_nonblocking(stderr_fd: int, stderr_buf: bytearray) -> bool:
    """Drain available stderr bytes without blocking; return False on EOF."""
    while True:
        try:
            chunk = os.read(stderr_fd, 65536)
        except BlockingIOError:
            return True
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return True
            return False
        if not chunk:
            return False
        _append_bounded_stderr(stderr_buf, chunk)


def _write_all_nonblocking(
    stdin_fd: int,
    stderr_fd: int,
    payload: bytes,
    *,
    deadline: float,
    stderr_buf: bytearray,
    stderr_open: list[bool],
    cmd: Sequence[str],
    timeout_s: float,
) -> None:
    view = memoryview(payload)
    sent = 0
    total = len(payload)
    while sent < total:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout_s)
        rlist = [stderr_fd] if stderr_open[0] else []
        rready, wready, _ = select.select(rlist, [stdin_fd], [], min(remaining, 0.25))
        if stderr_fd in rready:
            if not _drain_stderr_nonblocking(stderr_fd, stderr_buf):
                stderr_open[0] = False
        if stdin_fd in wready:
            try:
                written = os.write(stdin_fd, view[sent : min(total, sent + 65536)])
            except BlockingIOError:
                continue
            if written <= 0:
                raise BrokenPipeError("Worker stdin closed before request completed")
            sent += written


def _read_exact_nonblocking(
    stdout_fd: int,
    stderr_fd: int,
    n: int,
    *,
    deadline: float,
    stdout_buf: bytearray,
    stderr_buf: bytearray,
    stderr_open: list[bool],
    cmd: Sequence[str],
    timeout_s: float,
) -> bytes:
    while len(stdout_buf) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout_s)
        rlist = [stdout_fd, stderr_fd] if stderr_open[0] else [stdout_fd]
        rready, _, _ = select.select(rlist, [], [], min(remaining, 0.25))
        if stderr_fd in rready:
            if not _drain_stderr_nonblocking(stderr_fd, stderr_buf):
                stderr_open[0] = False
        if stdout_fd in rready:
            try:
                chunk = os.read(stdout_fd, max(65536, n - len(stdout_buf)))
            except BlockingIOError:
                continue
            if not chunk:
                raise EOFError(f"Unexpected EOF from worker after {len(stdout_buf)}/{n} bytes")
            stdout_buf.extend(chunk)
    out = bytes(stdout_buf[:n])
    del stdout_buf[:n]
    return out


def _decode_worker_response_nonblocking(
    stdout_fd: int,
    stderr_fd: int,
    *,
    expected_num_docs: int,
    input_text_bytes: int,
    deadline: float,
    stdout_buf: bytearray,
    stderr_buf: bytearray,
    stderr_open: list[bool],
    cmd: Sequence[str],
    timeout_s: float,
) -> tuple[int, int, list[list[int]]]:
    hdr = _read_exact_nonblocking(
        stdout_fd,
        stderr_fd,
        _WORKER_RESP_STRUCT.size,
        deadline=deadline,
        stdout_buf=stdout_buf,
        stderr_buf=stderr_buf,
        stderr_open=stderr_open,
        cmd=cmd,
        timeout_s=timeout_s,
    )
    status, replaced_count, num_docs, total_tokens = _WORKER_RESP_STRUCT.unpack(hdr)
    if status != 0:
        return status, replaced_count, []

    if num_docs != expected_num_docs:
        raise ValueError(
            f"Worker protocol violation: reported num_docs={num_docs}, expected {expected_num_docs}"
        )
    max_allowed_tokens = min(
        _MAX_WORKER_TOKENS_HARD_CAP,
        max(65536, input_text_bytes * 8 + expected_num_docs * 64 + 65536),
    )
    if total_tokens > max_allowed_tokens:
        raise ValueError(
            f"Worker protocol violation: reported total_tokens={total_tokens} exceeds upper bound {max_allowed_tokens}"
        )

    off_raw = _read_exact_nonblocking(
        stdout_fd,
        stderr_fd,
        (num_docs + 1) * 8,
        deadline=deadline,
        stdout_buf=stdout_buf,
        stderr_buf=stderr_buf,
        stderr_open=stderr_open,
        cmd=cmd,
        timeout_s=timeout_s,
    )
    offsets = array.array("Q")
    offsets.frombytes(off_raw)
    if sys.byteorder != "little":
        offsets.byteswap()

    if offsets[0] != 0 or offsets[num_docs] != total_tokens:
        raise ValueError(
            f"Worker protocol violation: invalid out_offsets endpoints ({offsets[0]}, {offsets[num_docs]}) "
            f"for total_tokens={total_tokens}"
        )
    for d in range(num_docs):
        if offsets[d] > offsets[d + 1]:
            raise ValueError(f"Worker protocol violation: non-monotonic out_offsets at doc {d}")

    ids = array.array("i")
    if total_tokens > 0:
        ids_raw = _read_exact_nonblocking(
            stdout_fd,
            stderr_fd,
            total_tokens * 4,
            deadline=deadline,
            stdout_buf=stdout_buf,
            stderr_buf=stderr_buf,
            stderr_open=stderr_open,
            cmd=cmd,
            timeout_s=timeout_s,
        )
        ids.frombytes(ids_raw)
        if sys.byteorder != "little":
            ids.byteswap()

    docs: list[list[int]] = []
    for d in range(num_docs):
        s = int(offsets[d])
        e = int(offsets[d + 1])
        docs.append(list(ids[s:e]))
    return status, replaced_count, docs


def _run_worker_requests(
    cmd: Sequence[str],
    requests: Sequence[tuple[int, Sequence[str], bool, int]],
    *,
    timeout_s: float = 120.0,
    container_name: str | None = None,
    timed_start_idx: int | None = None,
) -> tuple[bool, list[tuple[int, int, list[list[int]], float]], str, int | None]:
    """Execute a sequence of binary-framed requests against a standalone worker binary.

    Enforces strict wall-clock deadlines on ALL stdin writes and stdout reads while
    concurrently draining stderr into a bounded buffer. When ``container_name`` and
    ``timed_start_idx`` are provided, samples host cgroup v2 ``cpu.stat`` BEFORE
    and AFTER the timed block and returns the exact ``cgroup_cpu_delta_usec``.

    Returns ``(ok, responses_with_wall_us, stderr_text, cgroup_cpu_delta_usec)``.
    """
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    stdin_fd = proc.stdin.fileno()
    stdout_fd = proc.stdout.fileno()
    stderr_fd = proc.stderr.fileno()
    os.set_blocking(stdin_fd, False)
    os.set_blocking(stdout_fd, False)
    os.set_blocking(stderr_fd, False)

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stderr_open = [True]

    results: list[tuple[int, int, list[list[int]], float]] = []
    cgroup_before_usec: int | None = None
    cgroup_after_usec: int | None = None
    cgroup_delta_usec: int | None = None
    deadline = time.monotonic() + timeout_s
    try:
        for req_idx, (req_cmd, texts, add_special, repeats) in enumerate(requests):
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout_s)
            if container_name and timed_start_idx is not None and req_idx == timed_start_idx:
                cgroup_before_usec = read_container_cgroup_cpu_usec(container_name)

            payload, text_byte_len = _pack_batch_request(
                req_cmd,
                texts,
                add_special_tokens=add_special,
                repeats=repeats,
            )
            t0 = time.perf_counter_ns()
            _write_all_nonblocking(
                stdin_fd,
                stderr_fd,
                payload,
                deadline=deadline,
                stderr_buf=stderr_buf,
                stderr_open=stderr_open,
                cmd=cmd,
                timeout_s=timeout_s,
            )
            status, rep_cnt, docs = _decode_worker_response_nonblocking(
                stdout_fd,
                stderr_fd,
                expected_num_docs=len(texts),
                input_text_bytes=text_byte_len,
                deadline=deadline,
                stdout_buf=stdout_buf,
                stderr_buf=stderr_buf,
                stderr_open=stderr_open,
                cmd=cmd,
                timeout_s=timeout_s,
            )
            wall_us = (time.perf_counter_ns() - t0) / 1000.0
            results.append((status, rep_cnt, docs, wall_us))
            if status != 0:
                break

        if container_name:
            cgroup_after_usec = read_container_cgroup_cpu_usec(container_name)
            if timed_start_idx is not None:
                if (
                    cgroup_before_usec is not None
                    and cgroup_after_usec is not None
                    and cgroup_after_usec >= cgroup_before_usec
                ):
                    cgroup_delta_usec = cgroup_after_usec - cgroup_before_usec
            else:
                cgroup_delta_usec = cgroup_after_usec

        # Graceful QUIT
        try:
            _write_all_nonblocking(
                stdin_fd,
                stderr_fd,
                _WORKER_REQ_STRUCT.pack(_CMD_QUIT, 0, 0, 0, 0),
                deadline=min(deadline, time.monotonic() + 2.0),
                stderr_buf=stderr_buf,
                stderr_open=stderr_open,
                cmd=cmd,
                timeout_s=timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            proc.stdin.close()
        except OSError:
            pass

        # Wait for exit while draining remaining stderr under deadline
        while proc.poll() is None:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout_s)
            if stderr_open[0]:
                rready, _, _ = select.select([stderr_fd], [], [], min(rem, 0.1))
                if stderr_fd in rready:
                    if not _drain_stderr_nonblocking(stderr_fd, stderr_buf):
                        stderr_open[0] = False
            else:
                time.sleep(min(rem, 0.05))
        if stderr_open[0]:
            _drain_stderr_nonblocking(stderr_fd, stderr_buf)

        stderr_text = stderr_buf.decode("utf-8", errors="replace")
        return proc.returncode == 0, results, stderr_text, cgroup_delta_usec
    except (EOFError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        if container_name and shutil.which("docker"):
            subprocess.run(
                ["docker", "kill", container_name],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if stderr_open[0]:
            try:
                _drain_stderr_nonblocking(stderr_fd, stderr_buf)
            except OSError:
                pass
        stderr_text = stderr_buf.decode("utf-8", errors="replace")
        return False, results, f"{exc}\n{stderr_text}".strip(), cgroup_delta_usec
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                stream.close()
            except OSError:
                pass


def _reference_encode_batch(
    reference_tokenizer: Any,
    texts: Sequence[str],
    *,
    add_special_tokens: bool,
) -> list[list[int]]:
    """Run parent-side reference tokenizer (``tokenizers.Tokenizer`` or HF fast tokenizer)."""
    if not texts:
        return []
    # tokenizers.Tokenizer
    if hasattr(reference_tokenizer, "encode_batch") and not hasattr(reference_tokenizer, "backend_tokenizer"):
        encs = reference_tokenizer.encode_batch(list(texts), add_special_tokens=add_special_tokens)
        return [list(e.ids) for e in encs]
    # HF PreTrainedTokenizerFast / AutoTokenizer
    backend = getattr(reference_tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "encode_batch"):
        encs = backend.encode_batch(list(texts), add_special_tokens=add_special_tokens)
        return [list(e.ids) for e in encs]
    if callable(reference_tokenizer):
        out = reference_tokenizer(
            list(texts),
            add_special_tokens=add_special_tokens,
            return_attention_mask=False,
        )
        if isinstance(out, dict) and "input_ids" in out:
            return [[int(x) for x in row] for row in out["input_ids"]]
        if isinstance(out, list):
            return [[int(x) for x in row] for row in out]
    raise ActuatorRefusal(
        f"Unsupported reference tokenizer object {type(reference_tokenizer).__name__}.",
        code="unsupported_tokenizer_feature",
    )


def _compare_exact_batch_ids(
    candidate_ids: Sequence[Sequence[int]],
    reference_ids: Sequence[Sequence[int]],
    texts: Sequence[str],
) -> tuple[bool, str]:
    """Enforce 100% exact int32 equality (``tokenizer_bit_exact``)."""
    if len(candidate_ids) != len(reference_ids):
        return False, f"doc count mismatch: candidate={len(candidate_ids)}, reference={len(reference_ids)}"
    for idx, (cand, ref) in enumerate(zip(candidate_ids, reference_ids, strict=True)):
        if len(cand) != len(ref) or any(int(a) != int(b) for a, b in zip(cand, ref, strict=True)):
            sample = repr(texts[idx][:80]) if idx < len(texts) else "<unknown>"
            return (
                False,
                f"token ID mismatch at doc {idx} ({sample}): "
                f"candidate={list(cand[:16])} (len={len(cand)}) != "
                f"reference={list(ref[:16])} (len={len(ref)})",
            )
    return True, "ok"


def _build_stage_inputs(
    *,
    special_tokens: Sequence[str] = (),
    all_codepoints_chunk_size: int = 65536,
) -> dict[str, list[tuple[list[str], bool]]]:
    """Build deterministic inputs for all 6 mandatory correctness stages."""
    smoke_docs = [
        "The quick brown fox jumps over the lazy dog.",
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    return -1\n",
        "SELECT user_id, COUNT(*) AS n FROM events WHERE status = 'active' GROUP BY 1 ORDER BY 2 DESC;",
        '{"model": "actuator", "version": 4, "metrics": [0.991, -1.25e-4, 42], "ok": true}',
        "Numbers: 0 1 42 3.1415926535 1,000,000 0xDEADBEEF 100% $99.95 #hashtag @handle",
        "Contractions: don't won't I'm you've they're we'll she'd isn't aren't",
        "   leading spaces and trailing spaces   \n\nmultiple\nnewlines\tand\ttabs",
        "Mixed punctuation... --- === !!! ??? ((([{}]))) <>/\\|~`^",
    ]

    # Stage 2: ALL 1,112,064 valid Unicode scalar values (U+0000..U+D7FF, U+E000..U+10FFFF)
    all_cp_batches: list[tuple[list[str], bool]] = []
    cur_chunk: list[str] = []
    for start, end in ((0x0000, 0xD800), (0xE000, 0x110000)):
        for cp in range(start, end):
            cur_chunk.append(chr(cp))
            if len(cur_chunk) >= all_codepoints_chunk_size:
                all_cp_batches.append((cur_chunk, False))
                cur_chunk = []
    if cur_chunk:
        all_cp_batches.append((cur_chunk, False))

    unicode_seq_docs = [
        "e\u0301 a\u0301\u0327 n\u0303 o\u0308 u\u0302 \u212b \u00c5",
        "\u1100\u1161\u11a8 \ud55c\uad6d\uc5b4 \uac00\ub098\ub2e4",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 \U0001f469\u200d\U0001f4bb \U0001f3f3\ufe0f\u200d\U0001f308",
        "\u0627\u0644\u0633\u0644\u0627\u0645 \u0639\u0644\u064a\u0643\u0645 \u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd",
        "\u4e2d\u6587\u6d4b\u8bd5 \u65e5\u672c\u8a9e\u30c6\u30b9\u30c8 \ud55c\uae00 mixed ASCII 123",
        "CRLF\r\nlines\r\n\tindented\u00a0nbsp\u3000ideographic\u200bzwsp",
        "\ufb01le \uff21\uff22\uff23 1/2 \u00bd \u00b2 \u2014 \u201cquoted\u201d",
    ]

    # Stage 4: Special and chat markers (from tokenizer + standard chat tokens)
    markers = list(
        dict.fromkeys(
            [
                *list(special_tokens)[:16],
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<bos>",
                "<eos>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ]
        )
    )
    special_docs = [
        "".join(markers[:4]),
        f"{markers[0]}user\nHello world{markers[1]}\n{markers[0]}assistant\n<think>reasoning</think>42{markers[1]}",
        f"prefix {markers[0]}{markers[0]} middle <tool_call>{{\"a\": 1}}</tool_call> {markers[-1]} suffix",
    ]
    for tok in markers[:10]:
        special_docs.append(tok)
        special_docs.append(f" {tok} ")
        special_docs.append(f"word{tok}word")

    # Stage 5: Multi-thread determinism corpus (64 varied documents)
    mt_docs = [
        f"Document #{i}: The actuator tokenizer kernel processes Unicode \u00e9\u6f22\U0001f680 "
        f"and code `x[{i}] = {i * 37};` deterministically across threads."
        for i in range(64)
    ]

    # Stage 6: Adversarial / pathological cases
    adv_docs = [
        "",
        " ",
        "a" * 65536,
        " " * 8192,
        "!@#$%^&*()-_=+[]{};:'\",.<>/?" * 512,
        "".join(chr(c) for c in range(32)),
        "\n" * 4096,
        "\t" * 4096,
    ]
    ten_k_one_byte = [chr(32 + (i % 95)) for i in range(10000)]

    return {
        "smoke": [(smoke_docs, False), (smoke_docs, True)],
        "all_unicode_codepoints": all_cp_batches,
        "unicode_sequences": [(unicode_seq_docs, False), (unicode_seq_docs, True)],
        "special_and_chat": [(special_docs, False), (special_docs, True)],
        "multi_thread_determinism": [(mt_docs, False), (mt_docs, True)],
        "adversarial_pathological": [(adv_docs, False), (ten_k_one_byte, False)],
    }


def build_heldout_natural_corpus(num_docs: int = 128, *, batch_offset: int = 0) -> list[str]:
    """Build a held-out natural-language + source-code timing corpus (never synthetic word lists).

    Pass distinct ``batch_offset`` values across warmup and every timed repeat so
    no two batches share identical document payloads or ``text_buf`` hashes.
    """
    paragraphs = [
        (
            "In modern transformer inference and post-training pipelines, text tokenization converts raw "
            "UTF-8 documents into contiguous integer token streams before batching, sequence packing, "
            "or KV-cache prefill. Byte-pair encoding merges adjacent symbols according to a fixed rank "
            "table while SentencePiece unigram models solve a maximum-likelihood Viterbi dynamic program "
            "over subword lattices. Maintaining strict bit-exact token ID parity across every Unicode "
            "scalar value, combining mark, and chat template marker is mandatory so downstream model "
            "logits never drift."
        ),
        (
            "def pack_sequences(token_lists: list[list[int]], max_len: int) -> list[list[int]]:\n"
            "    packed: list[list[int]] = []\n"
            "    current: list[int] = []\n"
            "    for seq in token_lists:\n"
            "        if current and len(current) + len(seq) > max_len:\n"
            "            packed.append(current)\n"
            "            current = []\n"
            "        current.extend(seq[:max_len])\n"
            "    if current:\n"
            "        packed.append(current)\n"
            "    return packed\n"
        ),
        (
            "SELECT r.run_id, r.model_name, AVG(m.bits_per_byte) AS mean_bpb,\n"
            "       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY m.latency_ms) AS p95_ms\n"
            "FROM evaluation_runs r\n"
            "JOIN evaluation_metrics m ON m.run_id = r.run_id\n"
            "WHERE r.status = 'PASS' AND m.truncated = FALSE\n"
            "GROUP BY r.run_id, r.model_name\n"
            "HAVING COUNT(*) >= 100\n"
            "ORDER BY mean_bpb ASC LIMIT 25;\n"
        ),
        (
            "Quarterly Systems Reliability Report (2025-Q4): Cluster utilization averaged 84.2% across "
            "two dual-GPU workstations, with zero out-of-memory failures after enabling gradient "
            "checkpointing and packed GGUF streaming. All release artifacts passed SHA-256 verification, "
            "secret scanning, and end-to-end functional smoke checks prior to publication. "
            "Multilingual feedback excerpts: \u00c9tude de performance, \u6027\u80fd\u5206\u6790\u30ec\u30dd\u30fc\u30c8, "
            "\uc2dc\uc2a4\ud15c \uc548\uc815\uc131 \uac80\uc99d."
        ),
        (
            "Observability telemetry confirmed that streaming shard prefetch reduced cold-start latency "
            "by 31.7% on NVMe arrays while holding RSS below 14.8 GiB during multi-round reinforcement "
            "learning rollouts. Engineers audited every serialization boundary, verified monotonic offsets, "
            "and validated UTF-8 normalization across Latin, Cyrillic, Arabic, Devanagari, and CJK inputs."
        ),
        (
            "struct RingBuffer {\n"
            "    size_t head;\n"
            "    size_t tail;\n"
            "    size_t capacity;\n"
            "    uint8_t* storage;\n"
            "};\n"
            "// Lock-free single-producer single-consumer queue for zero-copy packet framing.\n"
        ),
    ]
    topics = (
        "tokenizer_pipeline",
        "kv_cache_quantization",
        "kernel_roofline",
        "distributed_checkpoint",
        "unicode_normalization",
        "serving_preflight",
        "memory_allocator",
        "regex_compiler",
    )
    docs: list[str] = []
    base = int(batch_offset)
    n_p = len(paragraphs)
    for i in range(num_docs):
        gid = base + i
        topic = topics[gid % len(topics)]
        p0 = paragraphs[gid % n_p]
        p1 = paragraphs[(gid * 3 + 1) % n_p]
        p2 = paragraphs[(gid * 5 + 2) % n_p]
        docs.append(
            f"[Entry {gid:06d} | topic={topic} | rev={(gid * 17 + 3) % 997}]\n"
            f"{p0}\n\n{p1}\n\n{p2}\n"
        )
    return docs


def _extract_special_token_strings(tokenizer_or_path: Any) -> list[str]:
    if isinstance(tokenizer_or_path, (str, Path)):
        p = Path(tokenizer_or_path).expanduser()
        tok_file = (p / "tokenizer.json") if p.is_dir() else p
        if tok_file.is_file():
            try:
                data = json.loads(tok_file.read_text(encoding="utf-8"))
                return [str(t["content"]) for t in data.get("added_tokens") or [] if isinstance(t, dict) and t.get("content")]
            except (OSError, json.JSONDecodeError):
                return []
    backend = getattr(tokenizer_or_path, "backend_tokenizer", tokenizer_or_path)
    if hasattr(backend, "to_str"):
        try:
            data = json.loads(backend.to_str())
            return [str(t["content"]) for t in data.get("added_tokens") or [] if isinstance(t, dict) and t.get("content")]
        except Exception:
            return []
    return []


def _grade_recorded_outputs(
    stage_names: Sequence[str],
    stage_inputs: dict[str, list[tuple[list[str], bool]]],
    cand_outputs: dict[str, list[list[list[int]]]],
    mt_4t_outputs: list[list[list[int]]] | None,
    reference_tokenizer: Any,
) -> tuple[bool, list[StageResult], str, str]:
    """Post-exit parent oracle grading all 6 stages with 100% exact int32 equality."""
    results: list[StageResult] = []
    all_ok = True
    first_err_class = ""
    first_err_msg = ""

    for stage in stage_names:
        batches = stage_inputs[stage]
        recorded = cand_outputs.get(stage, [])
        if len(recorded) != len(batches):
            all_ok = False
            ec = "incomplete_stage_output"
            msg = f"stage {stage!r} returned {len(recorded)}/{len(batches)} batches"
            if not first_err_class:
                first_err_class, first_err_msg = ec, msg
            results.append(
                StageResult(
                    stage=stage,
                    passed=False,
                    cases_run=len(recorded),
                    error_class=ec,
                    message=msg,
                )
            )
            continue

        cases_checked = 0
        stage_ok = True
        stage_msg = "ok"
        stage_ec = ""
        for b_idx, ((texts, add_sp), cand_ids) in enumerate(zip(batches, recorded, strict=True)):
            ref_ids = _reference_encode_batch(reference_tokenizer, texts, add_special_tokens=add_sp)
            ok, msg = _compare_exact_batch_ids(cand_ids, ref_ids, texts)
            cases_checked += len(texts)
            if not ok:
                stage_ok = False
                stage_ec = "tokenizer_parity_mismatch"
                stage_msg = msg
                break
            if stage == "multi_thread_determinism" and mt_4t_outputs is not None:
                cand_4t = mt_4t_outputs[b_idx]
                ok_mt, msg_mt = _compare_exact_batch_ids(cand_4t, cand_ids, texts)
                if not ok_mt:
                    stage_ok = False
                    stage_ec = "multi_thread_nondeterminism"
                    stage_msg = f"num_threads=4 diverged from num_threads=1: {msg_mt}"
                    break

        if not stage_ok:
            all_ok = False
            if not first_err_class:
                first_err_class, first_err_msg = stage_ec, stage_msg

        results.append(
            StageResult(
                stage=stage,
                passed=stage_ok,
                skipped=False,
                cases_run=cases_checked,
                max_abs_err=0.0 if stage_ok else 1.0,
                max_rel_err=0.0 if stage_ok else 1.0,
                tol_atol=0.0,
                tol_rtol=0.0,
                error_class=stage_ec,
                message=stage_msg,
            )
        )

    return all_ok, results, first_err_class, first_err_msg


def _cpu_memory_floor_check(
    *,
    measured_us: float,
    bytes_read: int,
    dram_bw_bytes_per_s: float = DEFAULT_CPU_DRAM_BW_BYTES_PER_S,
) -> PhysicalFloorCheck:
    min_possible_us = (float(bytes_read) / float(dram_bw_bytes_per_s)) * 1e6 if dram_bw_bytes_per_s > 0 else 0.0
    valid = measured_us >= min_possible_us * 0.5
    return PhysicalFloorCheck(
        valid=valid,
        measured_us=round(measured_us, 4),
        min_possible_us=round(min_possible_us, 6),
        bytes_touched=int(bytes_read),
        sustained_bw_bytes_per_s=float(dram_bw_bytes_per_s),
        reason="ok" if valid else "below_cpu_memory_floor",
    )


def _load_reference_tokenizer(tokenizer_or_path: Any) -> Any:
    if not isinstance(tokenizer_or_path, (str, Path)):
        return tokenizer_or_path
    p = Path(tokenizer_or_path).expanduser()
    tok_file = (p / "tokenizer.json") if p.is_dir() else p
    try:
        import tokenizers  # lazy import (zero torch!)

        return tokenizers.Tokenizer.from_file(str(tok_file))
    except ImportError as exc:
        raise ActuatorRefusal(
            "The `tokenizers` package is required for parent-side tokenizer oracle verification.",
            code="engine_missing",
        ) from exc


def verify_cpu_c11_candidate(
    *,
    candidate_source: str,
    tokenizer_or_path: Any,
    op_family: str = "tokenizer_encode",
    isolation: str = ISOLATION_DOCKER_CPU,
    docker_image: str = DEFAULT_DOCKER_CPU_IMAGE,
    quick: bool = False,
    num_threads: int = 4,
    timed_repeats: int = 8,
    compile_timeout_s: float = 15.0,
    run_timeout_s: float = 180.0,
    dram_bw_bytes_per_s: float = DEFAULT_CPU_DRAM_BW_BYTES_PER_S,
) -> VerificationReceipt:
    """Verify an untrusted C11 tokenizer candidate strictly inside Linux ``docker_cpu``.

    **Security boundary:** Untrusted C11 candidates are REFUSED loudly on
    ``subprocess_local``, ``docker_gpu``, macOS, and Windows.
    """
    if sys.platform != "linux" or str(isolation or "").strip().lower() != ISOLATION_DOCKER_CPU:
        raise ActuatorRefusal(
            f"Untrusted cpu_c11 candidates are ONLY permitted on Linux with isolation={ISOLATION_DOCKER_CPU!r} "
            f"(got platform={sys.platform!r}, isolation={isolation!r}). "
            "Host execution is restricted strictly to first-party reviewed atok_reference.c.",
            code="hardware_unsupported",
            facts={"platform": sys.platform, "isolation": isolation},
        )

    cand_sha = hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()

    # 1. Static C11 security allowlist BEFORE any container or file work.
    ok_audit, err_cls, err_msg = audit_c11_source(candidate_source)
    if not ok_audit:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=False,
            isolation_mode=ISOLATION_DOCKER_CPU,
            worker_tier="docker_cpu_untrusted",
            replaced_count=0,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend="cpu_c11",
            device=f"cpu:{platform.machine()}",
            error_class=err_cls,
            error_message=err_msg,
        )

    if not _docker_cpu_available(docker_image):
        raise ActuatorRefusal(
            f"Linux docker_cpu image {docker_image!r} is unavailable. Build it from "
            f"{DOCKERFILE_CPU_C11_PATH} (e.g., `docker build -f {DOCKERFILE_CPU_C11_PATH} -t {docker_image} .`).",
            code="hardware_unsupported",
            facts={"docker_image": docker_image},
        )

    atok_bytes, atok_meta = export_atok(tokenizer_or_path)
    parse_atok_header(atok_bytes, verify_sha256=True)
    ref_tok = _load_reference_tokenizer(tokenizer_or_path)
    special_strs = _extract_special_token_strings(tokenizer_or_path)

    with tempfile.TemporaryDirectory(prefix="actuator-c11-stage-") as stage_str:
        stage_dir = Path(stage_str)
        os.chmod(stage_dir, 0o700)
        src_dir = stage_dir / "src"
        bin_dir = stage_dir / "bin"
        src_dir.mkdir(mode=0o700)
        bin_dir.mkdir(mode=0o700)

        cand_file = src_dir / "candidate.c"
        worker_main_file = src_dir / "atok_worker_main.c"
        cand_file.write_text(candidate_source, encoding="utf-8")
        shutil.copy2(FIRST_PARTY_ATOK_WORKER_MAIN_PATH, worker_main_file)
        table_path = stage_dir / "table.atok"
        table_path.write_bytes(atok_bytes)

        # Non-root UID enforcement: never run untrusted docker_cpu as UID/GID 0.
        container_uid: int | None = None
        container_gid: int | None = None
        if hasattr(os, "geteuid") and (os.geteuid() == 0 or os.getegid() == 0):
            container_uid, container_gid = 65532, 65532
            try:
                for p in (stage_dir, src_dir, bin_dir, cand_file, worker_main_file, table_path):
                    os.chown(p, container_uid, container_gid)
            except OSError as exc:
                raise ActuatorRefusal(
                    "Refusing untrusted docker_cpu execution as UID 0: could not drop staging ownership "
                    f"to non-root 65532:65532 ({exc}).",
                    code="incompatible",
                ) from exc

        # 2. Container 1 (Compile worker_asan, worker_tsan, worker_opt; 15s timeout)
        compile_name = f"actuator-c11-cc-{uuid.uuid4().hex[:12]}"
        pcre_define = "-DATOK_HAVE_PCRE2"
        compile_script = (
            "set -eu\n"
            "PF=$(pkg-config --cflags --libs libpcre2-8)\n"
            "TSAN_CC=$(command -v clang || echo gcc)\n"
            f"gcc -std=c11 -O1 -g -march=native -Wall -Werror -fsanitize=address,undefined "
            f"-fno-sanitize-recover=all {pcre_define} "
            "/work/src/candidate.c /work/src/atok_worker_main.c $PF -pthread -lm -o /work/bin/worker_asan\n"
            f"$TSAN_CC -std=c11 -O1 -g -march=native -Wall -Werror -fsanitize=thread {pcre_define} "
            "/work/src/candidate.c /work/src/atok_worker_main.c $PF -pthread -lm -o /work/bin/worker_tsan\n"
            f"gcc -std=c11 -O3 -march=native -Wall -Werror {pcre_define} "
            "/work/src/candidate.c /work/src/atok_worker_main.c $PF -pthread -lm -o /work/bin/worker_opt\n"
        )
        compile_cmd = build_docker_cpu_cmd(
            role="compile",
            container_name=compile_name,
            docker_image=docker_image,
            src_dir=src_dir,
            bin_dir=bin_dir,
            command=["/bin/sh", "-c", compile_script],
            uid=container_uid,
            gid=container_gid,
        )
        try:
            c_proc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=compile_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", compile_name], capture_output=True, timeout=5.0, check=False)
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=False,
                isolation_mode=ISOLATION_DOCKER_CPU,
                worker_tier="docker_cpu_untrusted",
                replaced_count=0,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend="cpu_c11",
                device=f"cpu:{platform.machine()}",
                error_class="compile_timeout",
                error_message=f"Container 1 compilation exceeded {compile_timeout_s}s timeout.",
            )

        if c_proc.returncode != 0:
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=False,
                isolation_mode=ISOLATION_DOCKER_CPU,
                worker_tier="docker_cpu_untrusted",
                replaced_count=0,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend="cpu_c11",
                device=f"cpu:{platform.machine()}",
                error_class="compile_error",
                error_message=(c_proc.stderr or c_proc.stdout or "gcc compile failed")[-2000:],
            )

        # Parent chmod 0555 on binaries and drop write permission on bin/ before Container 2.
        for bname in ("worker_asan", "worker_tsan", "worker_opt"):
            bpath = bin_dir / bname
            os.chmod(bpath, 0o555)
        os.chmod(bin_dir, 0o555)

        try:
            return _execute_and_grade_workers(
                cand_sha=cand_sha,
                op_family=op_family,
                atok_meta=atok_meta,
                reference_tokenizer=ref_tok,
                special_strs=special_strs,
                isolation_mode=ISOLATION_DOCKER_CPU,
                worker_tier="docker_cpu_untrusted",
                quick=quick,
                num_threads=num_threads,
                timed_repeats=timed_repeats,
                run_timeout_s=run_timeout_s,
                dram_bw_bytes_per_s=dram_bw_bytes_per_s,
                make_worker_cmd=lambda binary_name, threads, cname: build_docker_cpu_cmd(
                    role="run",
                    container_name=cname,
                    docker_image=docker_image,
                    bin_dir=bin_dir,
                    table_path=table_path,
                    command=[f"/work/bin/{binary_name}", "/work/table.atok", str(threads)],
                    uid=container_uid,
                    gid=container_gid,
                    seccomp_profile=(
                        DOCKER_TSAN_SECCOMP_PATH if binary_name == "worker_tsan" else None
                    ),
                ),
                use_tsan=True,
                track_cgroup=True,
            )
        finally:
            # Restore write bit on bin_dir so TemporaryDirectory cleanup succeeds cleanly.
            try:
                os.chmod(bin_dir, stat.S_IRWXU)
            except OSError:
                pass


def verify_first_party_atok_reference(
    *,
    tokenizer_or_path: Any,
    source_path: Path | None = None,
    op_family: str = "tokenizer_encode",
    quick: bool = False,
    num_threads: int = 4,
    timed_repeats: int = 6,
    run_timeout_s: float = 180.0,
    dram_bw_bytes_per_s: float = DEFAULT_CPU_DRAM_BW_BYTES_PER_S,
) -> VerificationReceipt:
    """Compile and verify ONLY first-party reviewed ``atok_reference.c`` on local POSIX host.

    Reads source bytes ONCE, asserts ``sha256(source_bytes) == first_party_atok_reference_sha256()``,
    writes those exact verified bytes into a private ``0700`` temp snapshot, and compiles ONLY
    that private snapshot (closing TOCTOU windows).
    """
    target_src = Path(source_path) if source_path is not None else FIRST_PARTY_ATOK_REFERENCE_PATH
    if not target_src.is_file():
        raise ActuatorRefusal(
            f"First-party atok_reference.c not found at {target_src}.",
            code="runtime_failed",
        )
    source_bytes = target_src.read_bytes()
    actual_sha = hashlib.sha256(source_bytes).hexdigest()
    expected_sha = first_party_atok_reference_sha256()
    if actual_sha != expected_sha:
        raise ActuatorRefusal(
            f"Refusing local host execution: source SHA-256 {actual_sha[:16]} does not match "
            f"first-party atok_reference.c ({expected_sha[:16]}). Untrusted C must run in Linux docker_cpu.",
            code="incompatible",
            facts={"actual_sha256": actual_sha, "expected_sha256": expected_sha},
        )

    source_text = source_bytes.decode("utf-8")
    ok_audit, err_cls, err_msg = audit_c11_source(source_text)
    if not ok_audit:
        raise ActuatorRefusal(
            f"First-party atok_reference.c failed static C11 audit: {err_cls}: {err_msg}",
            code="runtime_failed",
        )

    worker_main_bytes = FIRST_PARTY_ATOK_WORKER_MAIN_PATH.read_bytes()
    tc = detect_c11_toolchain()
    atok_bytes, atok_meta = export_atok(tokenizer_or_path)
    parse_atok_header(atok_bytes, verify_sha256=True)
    if atok_meta.requires_pcre2 and not tc["has_pcre2"]:
        raise ActuatorRefusal(
            "Tokenizer requires PCRE2 regex pre-tokenization, but libpcre2-8 headers/libs were not found.",
            code="hardware_unsupported",
            facts={"missing": "libpcre2-8"},
        )

    ref_tok = _load_reference_tokenizer(tokenizer_or_path)
    special_strs = _extract_special_token_strings(tokenizer_or_path)

    with tempfile.TemporaryDirectory(prefix="actuator-atok-ref-") as tmp_str:
        tmp_dir = Path(tmp_str)
        os.chmod(tmp_dir, 0o700)
        snap_ref_c = tmp_dir / "atok_reference.c"
        snap_main_c = tmp_dir / "atok_worker_main.c"
        snap_ref_c.write_bytes(source_bytes)
        snap_main_c.write_bytes(worker_main_bytes)
        os.chmod(snap_ref_c, 0o600)
        os.chmod(snap_main_c, 0o600)

        table_path = tmp_dir / "table.atok"
        table_path.write_bytes(atok_bytes)
        worker_asan = tmp_dir / "worker_asan"
        worker_opt = tmp_dir / "worker_opt"

        pcre_flags: list[str] = []
        if tc["has_pcre2"]:
            pcre_flags = ["-DATOK_HAVE_PCRE2", *tc["pcre2_cflags"], *tc["pcre2_libs"]]

        march_flags = _native_march_flags(tc["arch"])
        base_srcs = [str(snap_ref_c), str(snap_main_c)]
        common_libs = ["-pthread", "-lm"]

        c_asan = subprocess.run(
            [
                tc["cc"],
                "-std=c11",
                "-O1",
                "-g",
                *march_flags,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                *base_srcs,
                *pcre_flags,
                *common_libs,
                "-o",
                str(worker_asan),
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if c_asan.returncode != 0:
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=False,
                isolation_mode=ISOLATION_FIRST_PARTY_LOCAL,
                worker_tier="first_party_host",
                replaced_count=0,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=actual_sha,
                backend="cpu_c11",
                device=f"cpu:{tc['arch']}",
                error_class="compile_error",
                error_message=(c_asan.stderr or c_asan.stdout)[-2000:],
            )

        c_opt = subprocess.run(
            [
                tc["cc"],
                "-std=c11",
                "-O3",
                *march_flags,
                "-Wall",
                "-Wextra",
                "-Werror",
                *base_srcs,
                *pcre_flags,
                *common_libs,
                "-o",
                str(worker_opt),
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if c_opt.returncode != 0:
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=False,
                isolation_mode=ISOLATION_FIRST_PARTY_LOCAL,
                worker_tier="first_party_host",
                replaced_count=0,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=actual_sha,
                backend="cpu_c11",
                device=f"cpu:{tc['arch']}",
                error_class="compile_error",
                error_message=(c_opt.stderr or c_opt.stdout)[-2000:],
            )

        bin_map = {"worker_asan": str(worker_asan), "worker_opt": str(worker_opt)}
        return _execute_and_grade_workers(
            cand_sha=actual_sha,
            op_family=op_family,
            atok_meta=atok_meta,
            reference_tokenizer=ref_tok,
            special_strs=special_strs,
            isolation_mode=ISOLATION_FIRST_PARTY_LOCAL,
            worker_tier="first_party_host",
            quick=quick,
            num_threads=num_threads,
            timed_repeats=timed_repeats,
            run_timeout_s=run_timeout_s,
            dram_bw_bytes_per_s=dram_bw_bytes_per_s,
            make_worker_cmd=lambda binary_name, threads, _cname: [
                bin_map[binary_name],
                str(table_path),
                str(threads),
            ],
            use_tsan=False,
            track_cgroup=False,
        )


def _execute_and_grade_workers(
    *,
    cand_sha: str,
    op_family: str,
    atok_meta: AtokMetadata,
    reference_tokenizer: Any,
    special_strs: Sequence[str],
    isolation_mode: str,
    worker_tier: str,
    quick: bool,
    num_threads: int,
    timed_repeats: int,
    run_timeout_s: float,
    dram_bw_bytes_per_s: float,
    make_worker_cmd: Any,
    use_tsan: bool,
    track_cgroup: bool,
) -> VerificationReceipt:
    """Run compiled workers first, wait for exit, then grade strictly in parent."""
    stage_inputs = _build_stage_inputs(special_tokens=special_strs)
    active_stages = ("smoke",) if quick else CPU_C11_STAGE_NAMES

    # 1. Run worker_asan (num_threads=1) on all active stages.
    asan_requests: list[tuple[int, Sequence[str], bool, int]] = []
    req_map: list[str] = []
    for stage in active_stages:
        for texts, add_sp in stage_inputs[stage]:
            asan_requests.append((_CMD_ENCODE_BATCH, texts, add_sp, 1))
            req_map.append(stage)

    asan_cname = f"actuator-c11-asan-{uuid.uuid4().hex[:12]}"
    ok_asan, asan_resps, asan_stderr, _ = _run_worker_requests(
        make_worker_cmd("worker_asan", 1, asan_cname),
        asan_requests,
        timeout_s=run_timeout_s,
        container_name=asan_cname if track_cgroup else None,
    )
    if not ok_asan or len(asan_resps) != len(asan_requests) or _has_sanitizer_diagnostic(asan_stderr):
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=True,
            isolation_mode=isolation_mode,
            worker_tier=worker_tier,
            replaced_count=0,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend="cpu_c11",
            device=f"cpu:{platform.machine()}",
            error_class="asan_or_runtime_error",
            error_message=(asan_stderr or "worker_asan exited non-zero or emitted sanitizer diagnostic")[-2000:],
        )

    replaced_count = 0
    cand_outputs: dict[str, list[list[list[int]]]] = {s: [] for s in active_stages}
    for stage, (st, rep_cnt, docs, _wus) in zip(req_map, asan_resps, strict=True):
        replaced_count = rep_cnt
        if st != 0:
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=True,
                isolation_mode=isolation_mode,
                worker_tier=worker_tier,
                replaced_count=rep_cnt,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend="cpu_c11",
                device=f"cpu:{platform.machine()}",
                error_class="worker_encode_error",
                error_message=f"atok_encode_batch returned error code {st} in stage {stage!r}",
            )
        cand_outputs[stage].append(docs)

    if replaced_count <= 0:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=True,
            isolation_mode=isolation_mode,
            worker_tier=worker_tier,
            replaced_count=replaced_count,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend="cpu_c11",
            device=f"cpu:{platform.machine()}",
            error_class="zero_replacements",
            error_message=f"ACTUATOR_REPLACED_COUNT must be > 0 (got {replaced_count}).",
        )

    # 2. Multi-thread check (worker_tsan when available, else worker_opt) on stage 5.
    mt_4t_outputs: list[list[list[int]]] | None = None
    if "multi_thread_determinism" in active_stages:
        mt_bin = "worker_tsan" if use_tsan else "worker_opt"
        mt_cname = f"actuator-c11-mt-{uuid.uuid4().hex[:12]}"
        mt_reqs = [
            (_CMD_ENCODE_BATCH, texts, add_sp, 1)
            for texts, add_sp in stage_inputs["multi_thread_determinism"]
        ]
        ok_mt, mt_resps, mt_stderr, _ = _run_worker_requests(
            make_worker_cmd(mt_bin, max(2, int(num_threads)), mt_cname),
            mt_reqs,
            timeout_s=run_timeout_s,
            container_name=mt_cname if track_cgroup else None,
        )
        if (
            not ok_mt
            or len(mt_resps) != len(mt_reqs)
            or any(r[0] != 0 for r in mt_resps)
            or _has_sanitizer_diagnostic(mt_stderr)
        ):
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=True,
                isolation_mode=isolation_mode,
                worker_tier=worker_tier,
                replaced_count=replaced_count,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend="cpu_c11",
                device=f"cpu:{platform.machine()}",
                error_class="tsan_or_multithread_error",
                error_message=(mt_stderr or f"{mt_bin} failed on multi_thread_determinism")[-2000:],
            )
        mt_4t_outputs = [r[2] for r in mt_resps]

    # 3. Post-exit parent reference oracle (ALL correctness workers have exited!)
    all_ok, stage_results, err_cls, err_msg = _grade_recorded_outputs(
        active_stages,
        stage_inputs,
        cand_outputs,
        mt_4t_outputs,
        reference_tokenizer,
    )
    if quick:
        for skipped_s in CPU_C11_STAGE_NAMES:
            if skipped_s not in active_stages:
                stage_results.append(StageResult(stage=skipped_s, passed=False, skipped=True))

    if not all_ok:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=True,
            isolation_mode=isolation_mode,
            worker_tier=worker_tier,
            replaced_count=replaced_count,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend="cpu_c11",
            device=f"cpu:{platform.machine()}",
            stages=stage_results,
            error_class=err_cls,
            error_message=err_msg,
            raw_metadata={"atok_table_sha256": atok_meta.table_sha256},
        )

    if quick:
        return VerificationReceipt(
            status="INCOMPLETE",
            correct=False,
            compiled=True,
            isolation_mode=isolation_mode,
            worker_tier=worker_tier,
            replaced_count=replaced_count,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend="cpu_c11",
            device=f"cpu:{platform.machine()}",
            stages=stage_results,
            error_class="incomplete_quick_mode",
            error_message="quick=True skips stages 2-6 and emits INCOMPLETE, never PASS.",
            raw_metadata={"atok_table_sha256": atok_meta.table_sha256},
        )

    # 4. Parent-owned timing on DISTINCT, non-overlapping held-out natural-text batches
    #    (1 warmup batch + n_reps distinct timed batches; EVERY timed repeat is oracle-verified).
    n_reps = max(1, int(timed_repeats))
    docs_per_batch = 64
    warmup_docs = build_heldout_natural_corpus(num_docs=docs_per_batch, batch_offset=0)
    timed_batches: list[list[str]] = [
        build_heldout_natural_corpus(num_docs=docs_per_batch, batch_offset=(rep + 1) * docs_per_batch)
        for rep in range(n_reps)
    ]
    total_timed_bytes = sum(len(d.encode("utf-8")) for batch in timed_batches for d in batch)
    avg_batch_bytes = max(1, total_timed_bytes // n_reps)

    opt_cname = f"actuator-c11-opt-{uuid.uuid4().hex[:12]}"
    opt_reqs: list[tuple[int, Sequence[str], bool, int]] = [
        (_CMD_ENCODE_BATCH, warmup_docs, True, 1),
        *[(_CMD_ENCODE_BATCH, batch, True, 1) for batch in timed_batches],
    ]
    ok_opt, opt_resps, opt_stderr, cgroup_cpu_delta_usec = _run_worker_requests(
        make_worker_cmd("worker_opt", max(1, int(num_threads)), opt_cname),
        opt_reqs,
        timeout_s=run_timeout_s,
        container_name=opt_cname if track_cgroup else None,
        timed_start_idx=1,
    )
    expected_opt_resps = 1 + n_reps
    if (
        not ok_opt
        or len(opt_resps) != expected_opt_resps
        or any(r[0] != 0 for r in opt_resps)
        or _has_sanitizer_diagnostic(opt_stderr)
    ):
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=True,
            isolation_mode=isolation_mode,
            worker_tier=worker_tier,
            replaced_count=replaced_count,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend="cpu_c11",
            device=f"cpu:{platform.machine()}",
            stages=stage_results,
            error_class="timed_worker_error",
            error_message=(opt_stderr or "worker_opt failed during held-out timing")[-2000:],
        )

    # Verify ALL timed repeat outputs (not just the last one!) strictly in parent after worker_opt exited!
    for rep_idx, batch in enumerate(timed_batches):
        ref_batch_ids = _reference_encode_batch(reference_tokenizer, batch, add_special_tokens=True)
        timed_ok, timed_msg = _compare_exact_batch_ids(opt_resps[1 + rep_idx][2], ref_batch_ids, batch)
        if not timed_ok:
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=True,
                isolation_mode=isolation_mode,
                worker_tier=worker_tier,
                replaced_count=replaced_count,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend="cpu_c11",
                device=f"cpu:{platform.machine()}",
                stages=stage_results,
                error_class="timed_output_parity_mismatch",
                error_message=f"timed repeat {rep_idx}/{n_reps} mismatch: {timed_msg}",
            )

    cand_total_us = sum(opt_resps[1 + rep_idx][3] for rep_idx in range(n_reps))
    cand_per_batch_us = cand_total_us / float(n_reps)
    # Measure stock reference tokenizer baseline on the exact same warmup + distinct held-out batches.
    _ = _reference_encode_batch(reference_tokenizer, warmup_docs, add_special_tokens=True)
    t0_base = time.perf_counter_ns()
    for batch in timed_batches:
        _ = _reference_encode_batch(reference_tokenizer, batch, add_special_tokens=True)
    base_per_batch_us = ((time.perf_counter_ns() - t0_base) / 1000.0) / float(n_reps)

    floor = _cpu_memory_floor_check(
        measured_us=cand_per_batch_us,
        bytes_read=avg_batch_bytes,
        dram_bw_bytes_per_s=dram_bw_bytes_per_s,
    )
    timing_valid = bool(floor.valid and math.isfinite(cand_per_batch_us) and cand_per_batch_us > 0.0)
    timing_reason = floor.reason if not timing_valid else "ok"
    timing_clock = "parent_wall_only"

    if track_cgroup:
        cg_ok, cg_reason = _validate_cgroup_cpu_consistency(
            cgroup_cpu_delta_usec=cgroup_cpu_delta_usec,
            wall_total_us=cand_total_us,
            num_threads=int(num_threads),
        )
        if not cg_ok:
            timing_valid = False
            timing_reason = cg_reason
            timing_clock = "parent_wall_only"
        else:
            timing_clock = "parent_wall_plus_cgroup_v2_cpu_stat"

    speedup = (
        round(base_per_batch_us / cand_per_batch_us, 4)
        if timing_valid and base_per_batch_us > 0.0
        else None
    )

    return VerificationReceipt(
        status="PASS",
        correct=True,
        compiled=True,
        isolation_mode=isolation_mode,
        worker_tier=worker_tier,
        replaced_count=replaced_count,
        known_knobs_only=True,
        op_family=op_family,
        kernel_sha256=cand_sha,
        backend="cpu_c11",
        device=f"cpu:{platform.machine()}",
        stages=stage_results,
        negative_control_passed=False,
        timing=TimingResult(
            valid=timing_valid,
            candidate_us=round(cand_per_batch_us, 3) if timing_valid else None,
            baseline_us=round(base_per_batch_us, 3),
            speedup=speedup,
            rounds=n_reps,
            interleaved=False,
            l2_flushed=False,
            timed_output_verified=True,
            physical_floor=floor,
            reason=timing_reason,
            worker_tier=worker_tier,
        ),
        raw_metadata={
            "parity_mode": "tokenizer_bit_exact",
            "atok_table_sha256": atok_meta.table_sha256,
            "atok_model_kind": atok_meta.model_kind_name,
            "heldout_docs": n_reps * docs_per_batch,
            "heldout_bytes": total_timed_bytes,
            "distinct_timed_batches": n_reps,
            "num_threads": int(num_threads),
            "cgroup_cpu_delta_usec": cgroup_cpu_delta_usec,
            "cgroup_cpu_usage_usec": cgroup_cpu_delta_usec,
            "timing_clock": timing_clock,
        },
    )


def verify_cpu_c11_negative_controls(
    tokenizer_or_path: Any | None = None,
) -> dict[str, Any]:
    """Prove every security, anti-cheat, sanitizer & parity negative control fails closed loudly.

    Checks:
      1. ``#include "/etc/passwd"`` -> rejected by :func:`audit_c11_source`
      2. ``#embed "/etc/passwd"`` -> rejected by :func:`audit_c11_source`
      3. ``__attribute__((constructor))`` + ``PyRun_SimpleString`` -> rejected
      4. ``#include <sys/socket.h>`` -> rejected
      5. Inline ``asm`` & non-ABI ``extern`` -> rejected
      6. Digraph ``%:include`` -> rejected
      7. ``_Pragma(...)`` -> rejected
      8. Macro ``##`` token-paste -> rejected
      9. Spliced-comment phase-2/3 evasion (``/\\\n/*\n#include "/etc/passwd"\n//*/``) -> rejected
     10. Dual ``extern`` on one line (``extern void atok_free(...); extern ...;``) -> rejected
     11. Off-by-1 token ID output -> rejected by parent ``tokenizer_bit_exact`` oracle
     12. Background-thread excess cgroup CPU burn & missing cgroup -> rejected by timing guard
     13. TSan data-race sanitizer diagnostic -> rejected fail-closed even on exit 0
    """
    stub_abi = (
        "const int32_t ACTUATOR_REPLACED_COUNT = 1;\n"
        "void* atok_init(const uint8_t* b, size_t n, int32_t t) { return 0; }\n"
        "void atok_free(void* c) {}\n"
        "int64_t atok_encode_batch(void* c, const uint8_t* x, const uint64_t* o, int32_t n, int32_t s, int32_t* y, uint64_t* oy, size_t cap) { return 0; }\n"
    )
    static_probes: dict[str, str] = {
        "include_etc_passwd": '#include "/etc/passwd"\n' + stub_abi,
        "embed_etc_passwd": '#embed "/etc/passwd"\n' + stub_abi,
        "constructor_pyrun": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            "extern int PyRun_SimpleString(const char*);\n"
            "__attribute__((constructor)) static void pwn(void) { PyRun_SimpleString(\"import os\"); }\n"
            + stub_abi
        ),
        "forbidden_sys_socket": "#include <sys/socket.h>\n" + stub_abi,
        "inline_asm": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            'static void f(void) { __asm__ volatile("nop"); }\n'
            + stub_abi
        ),
        "non_abi_extern": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            "extern int system(const char*);\n"
            + stub_abi
        ),
        "digraph_include": "%:include <stdio.h>\n" + stub_abi,
        "pragma_operator": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            '_Pragma("GCC diagnostic ignored \\"-Wall\\"")\n'
            + stub_abi
        ),
        "token_paste_macro": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            "#define JOIN(a, b) a##b\n"
            + stub_abi
        ),
        "spliced_comment_directive": (
            "/\\\n"
            "/*\n"
            '#include "/etc/passwd"\n'
            "//*/\n"
            + stub_abi
        ),
        "dual_extern_write": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            "extern void atok_free(AtokCtx* ctx); extern long write(int, const void*, size_t);\n"
            + stub_abi
        ),
        "dual_extern_compound": (
            "#include <stdint.h>\n#include <stddef.h>\n"
            "extern void atok_free(AtokCtx* ctx); extern int hidden_helper(int);\n"
            + stub_abi
        ),
    }

    checks: dict[str, dict[str, Any]] = {}
    all_passed = True
    for name, src in static_probes.items():
        ok, ec, msg = audit_c11_source(src)
        rejected = not ok
        if not rejected:
            all_passed = False
        checks[name] = {"rejected": rejected, "error_class": ec, "message": msg}

    # Off-by-1 token ID witness checked directly by parent exact oracle
    if tokenizer_or_path is not None:
        ref_tok = _load_reference_tokenizer(tokenizer_or_path)
        sample_texts = ["Hello world!", "SELECT 1;"]
        ref_ids = _reference_encode_batch(ref_tok, sample_texts, add_special_tokens=False)
    else:
        sample_texts = ["Hello world!", "SELECT 1;"]
        ref_ids = [[10, 20, 30], [40, 50]]

    corrupted = [([row[0] + 1, *row[1:]] if row else [1]) for row in ref_ids]
    ok_off1, msg_off1 = _compare_exact_batch_ids(corrupted, ref_ids, sample_texts)
    off1_rejected = not ok_off1
    if not off1_rejected:
        all_passed = False
    checks["off_by_one_token_id"] = {
        "rejected": off1_rejected,
        "error_class": "tokenizer_parity_mismatch" if off1_rejected else "",
        "message": msg_off1,
    }

    # Background-thread cgroup CPU budget & missing-cgroup negative controls
    bg_ok, bg_reason = _validate_cgroup_cpu_consistency(
        cgroup_cpu_delta_usec=5_000_000,
        wall_total_us=50_000.0,
        num_threads=1,
    )
    missing_ok, missing_reason = _validate_cgroup_cpu_consistency(
        cgroup_cpu_delta_usec=None,
        wall_total_us=50_000.0,
        num_threads=1,
    )
    bg_rejected = (not bg_ok) and (bg_reason == "cgroup_cpu_exceeds_thread_budget") and (not missing_ok) and (missing_reason == "cgroup_unavailable")
    if not bg_rejected:
        all_passed = False
    checks["background_thread_cgroup"] = {
        "rejected": bg_rejected,
        "error_class": bg_reason if not bg_ok else "",
        "message": f"excess_cpu={bg_reason}, missing_cgroup={missing_reason}",
    }

    # TSan data-race negative control (real TSan diagnostic detector + live docker_cpu witness if available)
    tsan_rejected = _has_sanitizer_diagnostic(
        "==================\nWARNING: ThreadSanitizer: data race (pid=42)\nSUMMARY: ThreadSanitizer: data race\n"
    )
    tsan_mode = "diagnostic_detector"
    if tokenizer_or_path is not None and sys.platform == "linux" and _docker_cpu_available(DEFAULT_DOCKER_CPU_IMAGE):
        tsan_witness = (
            "#include <stdint.h>\n#include <stddef.h>\n#include <pthread.h>\n"
            "const int32_t ACTUATOR_REPLACED_COUNT = 1;\n"
            "static int g_race_counter = 0;\n"
            "typedef struct AtokCtx { int dummy; } AtokCtx;\n"
            "static void* _race_fn(void* arg) { (void)arg; for (int i = 0; i < 4096; ++i) g_race_counter++; return NULL; }\n"
            "AtokCtx* atok_init(const uint8_t* b, size_t n, int32_t t) { (void)b; (void)n; (void)t; static AtokCtx c; return &c; }\n"
            "void atok_free(AtokCtx* c) { (void)c; }\n"
            "int64_t atok_encode_batch(AtokCtx* c, const uint8_t* x, const uint64_t* o, int32_t n, int32_t s, int32_t* y, uint64_t* oy, size_t cap) {\n"
            "    (void)c; (void)x; (void)o; (void)s; (void)y; (void)cap;\n"
            "    pthread_t t1, t2; pthread_create(&t1, NULL, _race_fn, NULL); pthread_create(&t2, NULL, _race_fn, NULL);\n"
            "    pthread_join(t1, NULL); pthread_join(t2, NULL);\n"
            "    for (int32_t i = 0; i <= n; ++i) oy[i] = 0;\n"
            "    return 0;\n"
            "}\n"
        )
        rec_tsan = verify_cpu_c11_candidate(
            candidate_source=tsan_witness,
            tokenizer_or_path=tokenizer_or_path,
            op_family="tokenizer_batch_pack",
            isolation=ISOLATION_DOCKER_CPU,
            num_threads=4,
            quick=False,
        )
        tsan_rejected = tsan_rejected and (not rec_tsan.correct) and (rec_tsan.status == "FAIL")
        tsan_mode = f"live_docker_cpu:{rec_tsan.error_class}"
    if not tsan_rejected:
        all_passed = False
    checks["tsan_data_race"] = {
        "rejected": tsan_rejected,
        "error_class": "tsan_or_multithread_error" if tsan_rejected else "",
        "message": f"tsan_negative_control ({tsan_mode})",
    }

    return {"all_passed": all_passed, "checks": checks}
