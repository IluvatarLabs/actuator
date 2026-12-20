"""Self-contained GPU kernel serving-kit builder, SHA-256 verifier, and preflight.

Packages verified custom kernels into a portable ``serving-kit/`` directory:

    serving-kit/
      manifest.json                    # Per-file SHA-256 + byte sizes + kit_sha256
      receipt.json                     # Parent-graded verification + roofline + quality gate
      modes.json                       # Serving flag combinations (measured=True only with timing receipt)
      kernels/
        __init__.py
        <op_family>.py                 # Verified kernel source files
        registry.py                    # Real torch.library.custom_op + register_fake bindings
      vllm/
        pyproject.toml                 # Declares vllm.general_plugins entry-point package
        actuator_kernel_kit/
          __init__.py
          plugin.py                    # Real vLLM general plugin entrypoint (register)
        launch.py                      # Preflight (--dry-run) + measured mode launcher
      verify_serving.py                # Standalone SHA-256 + preflight + parity verifier

Honest parity, receipt-binding & optimization-class contracts
-------------------------------------------------------------
- Every kernel in ``kernels/`` MUST be bound to a passing parent-graded
  verification receipt whose ``kernel_sha256`` matches ``sha256(source)``.
- ``measured=True`` in ``modes.json`` is allowed ONLY when every kernel's
  matched receipt carries a valid verified timing measurement.
- Parity MUST be declared honestly as either:
  * ``token_identical`` on ``N >= 1`` prompts (``matched_prompts == num_prompts``), or
  * ``within_dtype_tol`` on ``N >= 1`` prompts with explicit ``atol``, ``rtol``,
    and ``top1_agreement >= 0.99``.
- Optimization transforms are strictly separated into:
  * ``parity_preserving``
  * ``bounded_loss`` (REQUIRES an explicit passing ``quality_gate_receipt``).
- Optional ``sglang/`` or ``llamacpp/`` subdirectories are emitted ONLY when
  concrete target hook/artifact files are explicitly supplied.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import posixpath
import re
import stat
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = [
    "OPTIMIZATION_CLASS_BOUNDED_LOSS",
    "OPTIMIZATION_CLASS_PARITY_PRESERVING",
    "PARITY_MODE_TOKENIZER_BIT_EXACT",
    "PARITY_MODE_TOKEN_IDENTICAL",
    "PARITY_MODE_WITHIN_DTYPE_TOL",
    "ParityDeclaration",
    "PreflightResult",
    "ServingModeSpec",
    "TokenizerKitArtifact",
    "build_serving_kit",
    "build_tokenizer_serving_kit",
    "normalize_vllm_dtype",
    "preflight_serving_mode",
    "verify_serving_kit",
]

PARITY_MODE_TOKEN_IDENTICAL = "token_identical"
PARITY_MODE_WITHIN_DTYPE_TOL = "within_dtype_tol"
PARITY_MODE_TOKENIZER_BIT_EXACT = "tokenizer_bit_exact"

OPTIMIZATION_CLASS_PARITY_PRESERVING = "parity_preserving"
OPTIMIZATION_CLASS_BOUNDED_LOSS = "bounded_loss"

_ALLOWED_PARITY_MODES = frozenset(
    {
        PARITY_MODE_TOKEN_IDENTICAL,
        PARITY_MODE_WITHIN_DTYPE_TOL,
        PARITY_MODE_TOKENIZER_BIT_EXACT,
    }
)
_ALLOWED_OPT_CLASSES = frozenset(
    {OPTIMIZATION_CLASS_PARITY_PRESERVING, OPTIMIZATION_CLASS_BOUNDED_LOSS}
)
_FORBIDDEN_TOKENIZER_BINARY_SUFFIXES = frozenset(
    {".so", ".dylib", ".dll", ".pyd", ".o", ".a", ".exe"}
)
_ALLOWED_TOKENIZER_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_FORBIDDEN_BINARY_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x7fELF",            # ELF
    b"\xcf\xfa\xed\xfe",   # Mach-O 64-bit LE
    b"\xfe\xed\xfa\xcf",   # Mach-O 64-bit BE
    b"\xce\xfa\xed\xfe",   # Mach-O 32-bit LE
    b"\xfe\xed\xfa\xce",   # Mach-O 32-bit BE
    b"\xca\xfe\xba\xbe",   # Mach-O universal fat BE
    b"\xbe\xba\xfe\xca",   # Mach-O universal fat LE
    b"MZ",                 # Windows PE / DOS MZ
)


def _is_allowed_tokenizer_relpath(rel: str) -> bool:
    """Allow ONLY ``tokenizers/{build.py,fast_tokenizer.py,<slug>.c,<slug>.atok}``."""
    posix = PurePosixPath(rel)
    if len(posix.parts) != 2 or posix.parts[0] != "tokenizers":
        return False
    name = posix.parts[1]
    if name in ("build.py", "fast_tokenizer.py"):
        return True
    if name.endswith(".c"):
        slug = name[:-2]
        return bool(_ALLOWED_TOKENIZER_SLUG_RE.fullmatch(slug))
    if name.endswith(".atok"):
        slug = name[:-5]
        return bool(_ALLOWED_TOKENIZER_SLUG_RE.fullmatch(slug))
    return False


def _has_forbidden_binary_magic(path: Path) -> bool:
    """Return True if ``path`` begins with ELF, Mach-O, or PE executable magic bytes."""
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return False
    return any(head.startswith(magic) for magic in _FORBIDDEN_BINARY_MAGIC_PREFIXES)

_VLLM_DTYPE_MAP: dict[str, str] = {
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
    "auto": "auto",
}


def normalize_vllm_dtype(dtype: str) -> str:
    """Map shorthand dtype names to vLLM-accepted CLI names (``fp16 -> float16``, etc.)."""
    key = str(dtype or "bfloat16").strip().lower().removeprefix("torch.")
    return _VLLM_DTYPE_MAP.get(key, key)


def _normalize_vllm_flags(flags: Sequence[str]) -> tuple[str, ...]:
    """Normalize any ``--dtype <val>`` or ``--dtype=<val>`` flags to vLLM canonical dtypes."""
    raw = [str(f) for f in flags]
    out: list[str] = []
    idx = 0
    while idx < len(raw):
        tok = raw[idx]
        if tok == "--dtype" and idx + 1 < len(raw):
            out.append("--dtype")
            out.append(normalize_vllm_dtype(raw[idx + 1]))
            idx += 2
            continue
        if tok.startswith("--dtype="):
            val = tok.split("=", 1)[1]
            out.append(f"--dtype={normalize_vllm_dtype(val)}")
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return tuple(out)


def _receipt_has_verified_timing(rec: Mapping[str, Any]) -> bool:
    """Return True iff ``rec`` is a PASS receipt backed by real GPU (``cuda_torch``) timing."""
    if rec.get("status") != "PASS" or not rec.get("correct"):
        return False
    backend = str(rec.get("backend") or "").strip().lower()
    device = str(rec.get("device") or "").strip().lower()
    if backend != "cuda_torch" or not device.startswith("cuda"):
        return False
    timing = rec.get("timing")
    if not isinstance(timing, Mapping):
        return False
    if not timing.get("valid") or not timing.get("timed_output_verified"):
        return False
    cand_us = timing.get("candidate_us")
    if not isinstance(cand_us, (int, float)) or isinstance(cand_us, bool):
        return False
    return math.isfinite(float(cand_us)) and float(cand_us) > 0.0


def _tokenizer_receipt_has_verified_timing(rec: Mapping[str, Any]) -> bool:
    """Return True iff ``rec`` is a PASS receipt backed by verified ``cpu_c11`` tokenizer timing."""
    if rec.get("status") != "PASS" or not rec.get("correct"):
        return False
    backend = str(rec.get("backend") or "").strip().lower()
    if backend != "cpu_c11":
        return False
    timing = rec.get("timing")
    if not isinstance(timing, Mapping):
        return False
    if not timing.get("valid") or not timing.get("timed_output_verified"):
        return False
    cand_us = timing.get("candidate_us")
    if not isinstance(cand_us, (int, float)) or isinstance(cand_us, bool):
        return False
    return math.isfinite(float(cand_us)) and float(cand_us) > 0.0


def _receipt_parity_mode(rec: Mapping[str, Any]) -> str:
    raw_meta = rec.get("raw_metadata") if isinstance(rec.get("raw_metadata"), Mapping) else {}
    return str(rec.get("parity_mode") or raw_meta.get("parity_mode") or "").strip().lower()


def _receipt_table_sha256(rec: Mapping[str, Any]) -> str:
    raw_meta = rec.get("raw_metadata") if isinstance(rec.get("raw_metadata"), Mapping) else {}
    val = (
        rec.get("table_sha256")
        or rec.get("atok_table_sha256")
        or raw_meta.get("table_sha256")
        or raw_meta.get("atok_table_sha256")
        or ""
    )
    return str(val).strip().lower()


@dataclass(frozen=True)
class TokenizerKitArtifact:
    """First-party source-only tokenizer artifact bundled under ``serving-kit/tokenizers/``."""

    slug: str
    source_c: str
    atok_bytes: bytes


def _sanitize_slug(raw: str) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(raw).strip())
    safe = safe.strip("._-")
    if not safe:
        raise ValueError(f"invalid tokenizer slug: {raw!r}")
    return safe


def _index_verified_tokenizer_receipts(
    verification_receipts: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Index passing ``cpu_c11`` ``tokenizer_bit_exact`` receipts by ``(kernel_sha256, table_sha256)``."""
    by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    for rec in verification_receipts:
        if not isinstance(rec, Mapping):
            continue
        if rec.get("status") != "PASS" or not rec.get("correct"):
            continue
        k_sha = str(rec.get("kernel_sha256") or "").strip().lower()
        t_sha = _receipt_table_sha256(rec)
        if (
            len(k_sha) == 64
            and len(t_sha) == 64
            and str(rec.get("backend") or "").strip().lower() == "cpu_c11"
            and _receipt_parity_mode(rec) == PARITY_MODE_TOKENIZER_BIT_EXACT
        ):
            by_pair[(k_sha, t_sha)] = rec
    return by_pair


def _validate_first_party_tokenizer_artifact(
    slug: str,
    source_c: str,
    atok_bytes: bytes,
    receipts_by_sha: Mapping[str, Mapping[str, Any]],
    tok_receipts_by_pair: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
) -> tuple[str, str, str, Mapping[str, Any]]:
    """Enforce the hard security invariant for ``serving-kit/tokenizers/``.

    Only reviewed first-party ``atok_reference.c`` bound to a passing parent-graded
    ``tokenizer_bit_exact`` receipt whose ``(kernel_sha256, table_sha256)`` matches
    ``(source_c, atok_bytes)`` may ever enter a serving-kit.
    """
    from actuator.kernels.cpu_c11 import first_party_atok_reference_sha256

    safe_slug = _sanitize_slug(slug)
    if not _ALLOWED_TOKENIZER_SLUG_RE.fullmatch(safe_slug):
        raise ValueError(f"invalid tokenizer slug {slug!r} (sanitized={safe_slug!r})")
    if not isinstance(source_c, str) or not source_c.strip():
        raise ValueError(f"tokenizer {slug!r} source_c must be non-empty C source")
    if not isinstance(atok_bytes, (bytes, bytearray)) or len(atok_bytes) == 0:
        raise ValueError(f"tokenizer {slug!r} atok_bytes must be non-empty bytes")

    src_sha = hashlib.sha256(source_c.encode("utf-8")).hexdigest()
    expected_fp_sha = first_party_atok_reference_sha256()
    if src_sha != expected_fp_sha:
        raise ValueError(
            f"Refusing to package non-first-party C source for tokenizer {slug!r} "
            f"(sha256={src_sha[:16]}... != first-party {expected_fp_sha[:16]}...). "
            "Untrusted LLM-written C is never shipped in a host serving-kit."
        )

    table_sha = hashlib.sha256(bytes(atok_bytes)).hexdigest()
    if tok_receipts_by_pair is not None and (src_sha, table_sha) in tok_receipts_by_pair:
        return safe_slug, src_sha, table_sha, tok_receipts_by_pair[(src_sha, table_sha)]

    matched = receipts_by_sha.get(src_sha)
    if matched is None:
        raise ValueError(
            f"tokenizer {slug!r} (sha256={src_sha[:16]}...) has no matching passing "
            "parent-graded verification receipt"
        )
    rec_backend = str(matched.get("backend") or "").strip().lower()
    if rec_backend != "cpu_c11":
        raise ValueError(
            f"tokenizer {slug!r} receipt must have backend='cpu_c11', got {rec_backend!r}"
        )
    rec_parity = _receipt_parity_mode(matched)
    if rec_parity != PARITY_MODE_TOKENIZER_BIT_EXACT:
        raise ValueError(
            f"tokenizer {slug!r} receipt must declare parity_mode={PARITY_MODE_TOKENIZER_BIT_EXACT!r}, "
            f"got {rec_parity!r}"
        )
    rec_table_sha = _receipt_table_sha256(matched)
    if rec_table_sha != table_sha:
        raise ValueError(
            f"tokenizer {slug!r} .atok table SHA256 mismatch: receipt has "
            f"{rec_table_sha[:16] or '<missing>'}..., got {table_sha[:16]}..."
        )
    return safe_slug, src_sha, table_sha, matched


def _render_tokenizer_build_py(slugs: Sequence[str], expected_first_party_sha: str) -> str:
    slug_list = json.dumps(list(slugs))
    pinned_sha = json.dumps(str(expected_first_party_sha))
    return textwrap.dedent(
        f"""\
        \"\"\"Build first-party source tokenizer library locally on POSIX (never ships precompiled binaries).\"\"\"

        from __future__ import annotations

        import argparse
        import hashlib
        import json
        import os
        import platform
        import shutil
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        TOKENIZER_SLUGS = {slug_list}
        EXPECTED_FIRST_PARTY_SHA256 = {pinned_sha}


        def _detect_compiler() -> str:
            for cand in ("clang", "gcc", "cc"):
                found = shutil.which(cand)
                if found:
                    return found
            raise RuntimeError("No POSIX C compiler (clang/gcc/cc) found in PATH")


        def _native_march_flags() -> list[str]:
            arch = str(platform.machine() or "").strip().lower()
            if arch in ("x86_64", "amd64", "arm64", "aarch64"):
                return ["-march=native"]
            return []


        def _pcre2_flags() -> tuple[bool, list[str], list[str]]:
            pkg_cfg = shutil.which("pkg-config")
            if pkg_cfg:
                c_res = subprocess.run([pkg_cfg, "--cflags", "libpcre2-8"], capture_output=True, text=True)
                l_res = subprocess.run([pkg_cfg, "--libs", "libpcre2-8"], capture_output=True, text=True)
                if c_res.returncode == 0 and l_res.returncode == 0:
                    return True, c_res.stdout.split(), l_res.stdout.split()
            for inc_dir, lib_dir in (
                ("/usr/include", "/usr/lib"),
                ("/opt/homebrew/include", "/opt/homebrew/lib"),
                ("/usr/local/include", "/usr/local/lib"),
            ):
                if (Path(inc_dir) / "pcre2.h").is_file():
                    return True, [f"-I{{inc_dir}}"], [f"-L{{lib_dir}}", "-lpcre2-8"]
            return False, [], []


        def build_tokenizer_library(slug: str, out_dir: Path | None = None) -> Path:
            if sys.platform.startswith("win"):
                raise RuntimeError("First-party C tokenizer serving-kit builds are POSIX-only (unsupported on Windows).")
            tok_dir = Path(__file__).resolve().parent
            kit_root = tok_dir.parent
            src_path = tok_dir / f"{{slug}}.c"
            if not src_path.is_file():
                raise FileNotFoundError(f"Tokenizer C source not found: {{src_path}}")

            manifest = json.loads((kit_root / "manifest.json").read_text(encoding="utf-8"))
            rel_key = f"tokenizers/{{slug}}.c"
            expected_sha = ((manifest.get("files") or {{}}).get(rel_key) or {{}}).get("sha256")
            src_bytes = src_path.read_bytes()
            actual_sha = hashlib.sha256(src_bytes).hexdigest()
            if actual_sha != EXPECTED_FIRST_PARTY_SHA256:
                raise RuntimeError(
                    f"Pinned first-party SHA256 mismatch for {{rel_key}}: "
                    f"{{actual_sha[:16]}}... != {{EXPECTED_FIRST_PARTY_SHA256[:16]}}..."
                )
            if not expected_sha or actual_sha != expected_sha:
                raise RuntimeError(f"Manifest SHA256 verification failed for {{rel_key}} before build")

            cc = _detect_compiler()
            has_pcre2, pcre_c, pcre_l = _pcre2_flags()
            march_flags = _native_march_flags()
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            shared_flag = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]

            if out_dir is None:
                xdg = os.environ.get("XDG_CACHE_HOME")
                base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
                out_dir = base / "actuator" / "atok_kit"
            out_dir = Path(out_dir).expanduser().resolve()
            if out_dir.is_relative_to(kit_root.resolve()):
                raise RuntimeError("Refusing to write compiled shared library inside serving-kit directory")
            out_dir.mkdir(parents=True, exist_ok=True)

            key = hashlib.sha256(
                f"{{actual_sha}}|{{cc}}|{{platform.machine()}}|{{sys.platform}}|{{' '.join(march_flags)}}|{{has_pcre2}}".encode("utf-8")
            ).hexdigest()[:24]
            lib_path = out_dir / f"libatok_{{slug}}_{{key}}{{ext}}"
            if lib_path.is_file():
                return lib_path

            tmp_path = out_dir / f".libatok_{{slug}}_{{key}}.{{os.getpid()}}{{ext}}"
            pcre_flags = ["-DATOK_HAVE_PCRE2", *pcre_c, *pcre_l] if has_pcre2 else []
            with tempfile.TemporaryDirectory(prefix="actuator-kit-c-") as snap_dir_str:
                snap_dir = Path(snap_dir_str)
                os.chmod(snap_dir, 0o700)
                snap_c = snap_dir / f"{{slug}}.c"
                snap_c.write_bytes(src_bytes)
                os.chmod(snap_c, 0o600)
                cmd = [
                    cc,
                    "-std=c11",
                    "-O3",
                    *march_flags,
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *shared_flag,
                    str(snap_c),
                    *pcre_flags,
                    "-pthread",
                    "-lm",
                    "-o",
                    str(tmp_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0, check=False)
            if proc.returncode != 0:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(f"Tokenizer build failed: {{(proc.stderr or proc.stdout)[-800:]}}")
            os.replace(tmp_path, lib_path)
            return lib_path


        def main(argv: list[str] | None = None) -> int:
            parser = argparse.ArgumentParser(description="Build first-party Actuator tokenizer serving-kit")
            parser.add_argument("--slug", default=TOKENIZER_SLUGS[0] if TOKENIZER_SLUGS else None)
            parser.add_argument("--out-dir", default=None)
            args = parser.parse_args(argv)
            if not args.slug:
                print("No tokenizer slugs declared in kit.", file=sys.stderr)
                return 2
            lib = build_tokenizer_library(args.slug, Path(args.out_dir) if args.out_dir else None)
            print(json.dumps({{"ok": True, "slug": args.slug, "library": str(lib)}}, indent=2))
            return 0


        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )


def _render_tokenizer_fast_tokenizer_py(slugs: Sequence[str]) -> str:
    slug_list = json.dumps(list(slugs))
    return textwrap.dedent(
        f"""\
        \"\"\"Standalone zero-torch loader for Actuator's first-party source tokenizer serving-kit.\"\"\"

        from __future__ import annotations

        import array
        import ctypes
        import hashlib
        import importlib.util
        import json
        import os
        from collections.abc import Sequence
        from pathlib import Path

        TOKENIZER_SLUGS = {slug_list}


        def _load_builder():
            build_path = Path(__file__).resolve().parent / "build.py"
            spec = importlib.util.spec_from_file_location("actuator_tok_kit_build", build_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load {{build_path}}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod


        class KitFastTokenizer:
            \"\"\"Loads verified first-party ``<slug>.c`` (locally built) and ``<slug>.atok``.\"\"\"

            def __init__(
                self,
                slug: str = TOKENIZER_SLUGS[0] if TOKENIZER_SLUGS else "tokenizer",
                *,
                num_threads: int | None = None,
                build_dir: str | Path | None = None,
            ) -> None:
                self._ctx: ctypes.c_void_p | None = None
                tok_dir = Path(__file__).resolve().parent
                kit_root = tok_dir.parent
                atok_path = tok_dir / f"{{slug}}.atok"
                if not atok_path.is_file():
                    raise FileNotFoundError(f"Tokenizer table not found: {{atok_path}}")

                manifest = json.loads((kit_root / "manifest.json").read_text(encoding="utf-8"))
                rel_atok = f"tokenizers/{{slug}}.atok"
                expected_atok_sha = ((manifest.get("files") or {{}}).get(rel_atok) or {{}}).get("sha256")
                atok_bytes = atok_path.read_bytes()
                actual_atok_sha = hashlib.sha256(atok_bytes).hexdigest()
                if not expected_atok_sha or actual_atok_sha != expected_atok_sha:
                    raise RuntimeError(
                        f"Manifest SHA256 verification failed for {{rel_atok}} before loading"
                    )

                builder = _load_builder()
                lib_path = builder.build_tokenizer_library(
                    slug, Path(build_dir) if build_dir is not None else None
                )
                lib = ctypes.CDLL(str(lib_path))
                lib.atok_init.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_int32]
                lib.atok_init.restype = ctypes.c_void_p
                lib.atok_free.argtypes = [ctypes.c_void_p]
                lib.atok_free.restype = None
                lib.atok_encode_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_size_t,
                ]
                lib.atok_encode_batch.restype = ctypes.c_int64
                self._lib = lib
                self.library_path = lib_path
                tbuf = (ctypes.c_uint8 * len(atok_bytes)).from_buffer_copy(atok_bytes)
                threads = int(num_threads) if num_threads is not None else min(4, max(1, os.cpu_count() or 1))
                ptr = lib.atok_init(tbuf, len(atok_bytes), threads)
                if not ptr:
                    raise RuntimeError("atok_init failed for tokenizer serving-kit")
                self._ctx = ctypes.c_void_p(ptr)

            def close(self) -> None:
                if getattr(self, "_ctx", None) is not None and self._ctx.value:
                    self._lib.atok_free(self._ctx)
                    self._ctx = None

            def __del__(self) -> None:
                try:
                    self.close()
                except Exception:
                    pass

            def __enter__(self) -> KitFastTokenizer:
                return self

            def __exit__(self, *_exc: object) -> None:
                self.close()

            def encode_batch(self, texts: Sequence[str], *, add_special_tokens: bool = True) -> list[list[int]]:
                if self._ctx is None or not self._ctx.value:
                    raise RuntimeError("KitFastTokenizer is closed")
                n = len(texts)
                if n == 0:
                    return []
                encoded = [t.encode("utf-8") for t in texts]
                total_bytes = sum(len(b) for b in encoded)
                flat = bytearray(total_bytes)
                doc_offsets = (ctypes.c_uint64 * (n + 1))()
                pos = 0
                for idx, b in enumerate(encoded):
                    doc_offsets[idx] = pos
                    flat[pos : pos + len(b)] = b
                    pos += len(b)
                doc_offsets[n] = pos
                text_buf = (ctypes.c_uint8 * max(1, total_bytes))()
                if total_bytes > 0:
                    ctypes.memmove(text_buf, (ctypes.c_uint8 * total_bytes).from_buffer(flat), total_bytes)
                out_offsets = (ctypes.c_uint64 * (n + 1))()
                cap = max(64, total_bytes * 2 + n * 8)
                while True:
                    out_ids = (ctypes.c_int32 * cap)()
                    rc = self._lib.atok_encode_batch(
                        self._ctx,
                        text_buf,
                        doc_offsets,
                        n,
                        1 if add_special_tokens else 0,
                        out_ids,
                        out_offsets,
                        cap,
                    )
                    if rc >= 0:
                        arr = array.array("i")
                        arr.frombytes(ctypes.string_at(out_ids, int(rc) * 4))
                        return [list(arr[int(out_offsets[i]) : int(out_offsets[i + 1])]) for i in range(n)]
                    if rc == -2:
                        cap *= 2
                        continue
                    raise RuntimeError(f"atok_encode_batch failed with status {{rc}}")
        """
    )


def _index_verified_receipts_by_sha(
    verification_receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Validate every receipt and index passing receipts by ``kernel_sha256``."""
    if not verification_receipts:
        raise ValueError("build_serving_kit requires at least one parent-graded verification receipt")
    by_sha: dict[str, Mapping[str, Any]] = {}
    for idx, rec in enumerate(verification_receipts):
        if not isinstance(rec, Mapping):
            raise ValueError(f"verification_receipts[{idx}] must be a mapping")
        if rec.get("status") != "PASS" or not rec.get("correct"):
            raise ValueError(
                f"verification_receipts[{idx}] is not a verified PASS receipt "
                f"(status={rec.get('status')!r}, correct={rec.get('correct')!r})"
            )
        k_sha = str(rec.get("kernel_sha256") or "").strip().lower()
        if len(k_sha) != 64 or any(ch not in "0123456789abcdef" for ch in k_sha):
            raise ValueError(
                f"verification_receipts[{idx}] is missing a valid 64-hex kernel_sha256 binding"
            )
        by_sha[k_sha] = rec
    return by_sha


@dataclass(frozen=True)
class ParityDeclaration:
    """Honest, evidence-backed parity claim for a serving kit."""

    mode: str  # "token_identical" | "within_dtype_tol"
    num_prompts: int = 0
    matched_prompts: int = 0
    atol: float | None = None
    rtol: float | None = None
    top1_agreement: float | None = None
    dtype: str = "bf16"

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.mode not in _ALLOWED_PARITY_MODES:
            errors.append(
                f"invalid parity mode {self.mode!r}; must be one of {sorted(_ALLOWED_PARITY_MODES)}"
            )
            return errors
        if self.mode in (PARITY_MODE_TOKEN_IDENTICAL, PARITY_MODE_TOKENIZER_BIT_EXACT):
            if self.num_prompts < 1:
                errors.append(f"{self.mode} parity requires num_prompts >= 1")
            if self.matched_prompts != self.num_prompts:
                errors.append(
                    f"{self.mode} parity requires matched_prompts == num_prompts "
                    f"({self.matched_prompts} != {self.num_prompts})"
                )
        elif self.mode == PARITY_MODE_WITHIN_DTYPE_TOL:
            if self.num_prompts < 1:
                errors.append("within_dtype_tol parity requires num_prompts >= 1")
            if self.atol is None or self.atol < 0.0:
                errors.append("within_dtype_tol parity requires non-negative atol")
            if self.rtol is None or self.rtol < 0.0:
                errors.append("within_dtype_tol parity requires non-negative rtol")
            if self.top1_agreement is None or self.top1_agreement < 0.99:
                errors.append(
                    f"within_dtype_tol parity requires top1_agreement >= 0.99, got {self.top1_agreement!r}"
                )
        return errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "num_prompts": self.num_prompts,
            "matched_prompts": self.matched_prompts,
            "atol": self.atol,
            "rtol": self.rtol,
            "top1_agreement": self.top1_agreement,
            "dtype": self.dtype,
        }


@dataclass(frozen=True)
class ServingModeSpec:
    """One serving configuration declared in ``modes.json``."""

    name: str
    runtime: str = "vllm"
    optimization_class: str = OPTIMIZATION_CLASS_PARITY_PRESERVING
    vllm_flags: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    measured: bool = False
    measured_shapes: tuple[str, ...] = ()
    speedup_vs_stock: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "runtime": self.runtime,
            "optimization_class": self.optimization_class,
            "vllm_flags": list(self.vllm_flags),
            "env": dict(self.env),
            "measured": self.measured,
            "measured_shapes": list(self.measured_shapes),
            "speedup_vs_stock": self.speedup_vs_stock,
        }


@dataclass(frozen=True)
class PreflightResult:
    """Outcome of ``--dry-run`` preflight validation for a serving mode."""

    ok: bool
    mode: str
    command: list[str]
    env: dict[str, str]
    problems: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "command": list(self.command),
            "env": dict(self.env),
            "problems": list(self.problems),
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_symlink_stat(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode)


def _is_ignored_bytecode_name(name: str) -> bool:
    return name.endswith(".pyc") or name.endswith(".pyo")


def _validate_relpath(rel: Any) -> tuple[PurePosixPath | None, str | None]:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        return None, f"Invalid serving-kit manifest path: {rel!r}"
    norm = posixpath.normpath(rel)
    if norm in {".", ".."} or norm.startswith("../") or norm != rel:
        return None, f"Path traversal or non-normalized path in manifest: {rel!r}"
    posix = PurePosixPath(rel)
    if any(part in {"", ".", ".."} for part in posix.parts):
        return None, f"Unsafe path component in manifest: {rel!r}"
    return posix, None


_KNOWN_OP_SIGNATURES: dict[str, tuple[tuple[str, ...], int, str]] = {
    "dequantize_g64": (("qweight", "scales"), 1, "dequantize_g64"),
    "quantize_g64": (("weight",), 2, "quantize_g64"),
    "topk8": (("logits",), 2, "topk8"),
    "kv_append": (("kv_cache", "new_kv", "slot_indices"), 1, "like_first"),
    "gemv": (("x", "weight"), 1, "gemv"),
    "gemm": (("a", "b"), 1, "gemm"),
    "softmax": (("x",), 1, "like_first"),
    "rope": (("x", "cos", "sin"), 1, "like_first"),
    "causal_attn": (("q", "k", "v"), 1, "like_first"),
    "gelu_tanh": (("x",), 1, "like_first"),
    "scale_add": (("x", "y"), 1, "like_first"),
    "silu_mul": (("gate", "up"), 1, "like_first"),
    "vec_dot": (("a", "b"), 1, "vec_dot"),
    "rmsnorm": (("x", "weight"), 1, "like_first"),
    "layernorm": (("x", "weight", "bias"), 1, "like_first"),
}


def _infer_op_signature(op_name: str, source: str) -> dict[str, Any]:
    """Build exact per-op tensor parameter list, return arity, and PyTorch schema string."""
    if op_name in _KNOWN_OP_SIGNATURES:
        inputs, num_outputs, fake_kind = _KNOWN_OP_SIGNATURES[op_name]
    else:
        inputs = ("x",)
        num_outputs = 1
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "run_kernel":
                    pos_args = [a.arg for a in node.args.args]
                    n_defaults = len(node.args.defaults)
                    req_args = pos_args[: len(pos_args) - n_defaults] if n_defaults else pos_args
                    clean_args = tuple(a for a in req_args if a.isidentifier())
                    if clean_args:
                        inputs = clean_args
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Tuple) and len(sub.value.elts) >= 2:
                            num_outputs = len(sub.value.elts)
                            break
                    break
        fake_kind = "like_first_tuple" if num_outputs > 1 else "like_first"

    in_schema = ", ".join(f"Tensor {name}" for name in inputs)
    if num_outputs == 1:
        out_schema = "Tensor"
    else:
        out_schema = "(" + ", ".join("Tensor" for _ in range(num_outputs)) + ")"
    return {
        "inputs": list(inputs),
        "num_outputs": int(num_outputs),
        "schema": f"({in_schema}) -> {out_schema}",
        "fake_kind": fake_kind,
    }


def _render_kernel_registry_py(
    op_modules: Sequence[tuple[str, str]],
    op_signatures: Mapping[str, Mapping[str, Any]],
) -> str:
    entries = ", ".join(f"{op!r}: {mod!r}" for op, mod in op_modules)
    sig_literal = textwrap.indent(
        json.dumps(
            {op: dict(op_signatures[op]) for op, _ in op_modules},
            indent=2,
            sort_keys=True,
        ),
        "        ",
    ).lstrip()
    # CRITICAL: Do NOT emit `from __future__ import annotations` in registry.py!
    # PyTorch's torch.library.custom_op schema inference requires real runtime
    # torch.Tensor / Tuple[torch.Tensor, ...] type objects, never stringified annotations.
    return textwrap.dedent(
        f"""\
        \"\"\"PyTorch custom-op registration for verified Actuator serving-kit kernels.

        Registers each verified kernel under the ``actuator_kit`` namespace via
        ``torch.library.custom_op`` and ``torch.library.register_fake`` using real
        runtime ``torch.Tensor`` annotations and explicit per-op PyTorch schemas so
        ``torch.compile`` and vLLM graph capture trace them cleanly across PyTorch 2.5+.
        \"\"\"

        import importlib.util
        import inspect
        from pathlib import Path
        from typing import Tuple

        OP_MODULES = {{{entries}}}
        OP_SIGNATURES = {sig_literal}
        _REGISTERED = set()


        def _load_kernel_module(filename):
            path = Path(__file__).resolve().parent / filename
            spec = importlib.util.spec_from_file_location(f"actuator_kit_{{path.stem}}", path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load kernel module {{path}}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module


        def load_kernel_callables():
            \"\"\"Load each verified kernel's ``run_kernel`` callable (zero torch import).\"\"\"
            callables = {{}}
            for op_name, filename in sorted(OP_MODULES.items()):
                mod = _load_kernel_module(filename)
                fn = getattr(mod, "run_kernel", None)
                if not callable(fn):
                    raise RuntimeError(f"Kernel {{filename}} does not define callable run_kernel")
                callables[op_name] = fn
            return callables


        def _make_fake_output(torch_mod, fake_kind, num_outputs, args):
            first = args[0]
            if fake_kind == "dequantize_g64":
                qweight, scales = args[0], args[1]
                return torch_mod.empty(qweight.shape, dtype=scales.dtype, device=qweight.device)
            if fake_kind == "quantize_g64":
                weight = args[0]
                return (
                    torch_mod.empty(weight.shape, dtype=torch_mod.int8, device=weight.device),
                    torch_mod.empty(
                        (weight.shape[0], weight.shape[1] // 64),
                        dtype=weight.dtype,
                        device=weight.device,
                    ),
                )
            if fake_kind == "topk8":
                logits = args[0]
                out_shape = (*logits.shape[:-1], 8)
                return (
                    torch_mod.empty(out_shape, dtype=logits.dtype, device=logits.device),
                    torch_mod.empty(out_shape, dtype=torch_mod.int64, device=logits.device),
                )
            if fake_kind == "gemv":
                x, weight = args[0], args[1]
                return torch_mod.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)
            if fake_kind == "gemm":
                a, b = args[0], args[1]
                return torch_mod.empty((*a.shape[:-1], b.shape[-1]), dtype=a.dtype, device=a.device)
            if fake_kind == "vec_dot":
                a = args[0]
                return torch_mod.empty(a.shape[:-1], dtype=a.dtype, device=a.device)
            if num_outputs > 1:
                return tuple(torch_mod.empty_like(first) for _ in range(num_outputs))
            return torch_mod.empty_like(first)


        def _build_typed_wrappers(torch_mod, kernel_fn, sig_spec):
            \"\"\"Construct real-annotated Python wrappers matching the exact op parameter names and return arity.\"\"\"
            inputs = list(sig_spec.get("inputs") or ["x"])
            num_outputs = int(sig_spec.get("num_outputs") or 1)
            fake_kind = str(sig_spec.get("fake_kind") or "like_first")
            tensor_cls = torch_mod.Tensor
            ret_type = (
                tensor_cls
                if num_outputs == 1
                else Tuple[tuple(tensor_cls for _ in range(num_outputs))]
            )

            params_sig = ", ".join(f"{{p}}: _TENSOR" for p in inputs)
            call_args = ", ".join(inputs)
            src = (
                f"def _op({{params_sig}}) -> _RET:\\n"
                f"    return _kernel_fn({{call_args}})\\n\\n"
                f"def _op_fake({{params_sig}}) -> _RET:\\n"
                f"    return _make_fake_output(_torch_mod, _fake_kind, _num_outputs, ({{call_args}},))\\n"
            )
            ns = {{
                "_TENSOR": tensor_cls,
                "_RET": ret_type,
                "_kernel_fn": kernel_fn,
                "_torch_mod": torch_mod,
                "_make_fake_output": _make_fake_output,
                "_fake_kind": fake_kind,
                "_num_outputs": num_outputs,
            }}
            exec(compile(src, "<actuator_kit_op_wrapper>", "exec"), ns, ns)
            return ns["_op"], ns["_op_fake"]


        def _register_single_op(torch_mod, qualname, kernel_fn, sig_spec):
            \"\"\"Bind ``kernel_fn`` with real runtime Tensor annotations and explicit PyTorch schema.\"\"\"
            _op, _op_fake = _build_typed_wrappers(torch_mod, kernel_fn, sig_spec)
            schema_str = str(sig_spec.get("schema") or "")
            custom_op_fn = torch_mod.library.custom_op
            try:
                custom_op_params = inspect.signature(custom_op_fn).parameters
            except (TypeError, ValueError):
                custom_op_params = {{}}
            if schema_str and ("schema" in custom_op_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in custom_op_params.values()
            )):
                custom_op_fn(qualname, mutates_args=(), schema=schema_str)(_op)
            else:
                custom_op_fn(qualname, mutates_args=())(_op)
            torch_mod.library.register_fake(qualname)(_op_fake)


        def register_custom_ops():
            \"\"\"Register all verified kernels via ``torch.library.custom_op`` (lazy torch).\"\"\"
            import torch

            registered = []
            for op_name, kernel_fn in sorted(load_kernel_callables().items()):
                qualname = f"actuator_kit::{{op_name}}"
                if qualname in _REGISTERED:
                    registered.append(qualname)
                    continue
                sig_spec = OP_SIGNATURES.get(
                    op_name,
                    {{"inputs": ["x"], "num_outputs": 1, "schema": "(Tensor x) -> Tensor", "fake_kind": "like_first"}},
                )
                _register_single_op(torch, qualname, kernel_fn, sig_spec)
                _REGISTERED.add(qualname)
                registered.append(qualname)
            return registered
        """
    )


def _render_vllm_pyproject_toml() -> str:
    return textwrap.dedent(
        """\
        [build-system]
        requires = ["setuptools>=61.0"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "actuator-kernel-kit"
        version = "0.1.0"
        description = "Verified Actuator custom GPU kernel general plugin for vLLM"
        requires-python = ">=3.10"

        [project.entry-points."vllm.general_plugins"]
        actuator_kernel_kit = "actuator_kernel_kit.plugin:register"

        [tool.setuptools.packages.find]
        where = ["."]
        include = ["actuator_kernel_kit*"]
        """
    )


def _render_vllm_plugin_py() -> str:
    return textwrap.dedent(
        """\
        \"\"\"vLLM general plugin entrypoint for verified Actuator custom kernels.\"\"\"

        from __future__ import annotations

        import importlib.util
        import os
        from pathlib import Path


        def _resolve_kit_root() -> Path:
            env_dir = os.environ.get("ACTUATOR_KERNEL_KIT_DIR")
            if env_dir:
                return Path(env_dir).expanduser().resolve()
            # Default: <kit_root>/vllm/actuator_kernel_kit/plugin.py -> <kit_root>
            return Path(__file__).resolve().parent.parent.parent


        def register() -> list[str]:
            \"\"\"Entrypoint discovered by vLLM's ``vllm.general_plugins`` loader.\"\"\"
            kit_root = _resolve_kit_root()
            reg_path = kit_root / "kernels" / "registry.py"
            if not reg_path.is_file():
                raise RuntimeError(f"Actuator serving-kit registry not found at {reg_path}")
            spec = importlib.util.spec_from_file_location("actuator_kernel_kit_registry", reg_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load Actuator serving-kit registry from {reg_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.register_custom_ops()
        """
    )


def _render_vllm_launch_py() -> str:
    return textwrap.dedent(
        """\
        \"\"\"Preflight-checked vLLM launcher for an Actuator serving-kit.\"\"\"

        from __future__ import annotations

        import argparse
        import hashlib
        import importlib.metadata
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path

        _DTYPE_MAP = {
            "fp16": "float16",
            "float16": "float16",
            "bf16": "bfloat16",
            "bfloat16": "bfloat16",
            "fp32": "float32",
            "float32": "float32",
        }


        def _normalize_flags(flags: list[str]) -> list[str]:
            out: list[str] = []
            idx = 0
            while idx < len(flags):
                tok = str(flags[idx])
                if tok == "--dtype" and idx + 1 < len(flags):
                    val = str(flags[idx + 1]).strip().lower()
                    out.extend(["--dtype", _DTYPE_MAP.get(val, val)])
                    idx += 2
                    continue
                if tok.startswith("--dtype="):
                    val = tok.split("=", 1)[1].strip().lower()
                    out.append(f"--dtype={_DTYPE_MAP.get(val, val)}")
                    idx += 1
                    continue
                out.append(tok)
                idx += 1
            return out


        def _verify_manifest(kit_root: Path) -> tuple[bool, list[str]]:
            manifest_path = kit_root / "manifest.json"
            if not manifest_path.is_file():
                return False, ["missing manifest.json"]
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = manifest.get("files") or {}
            problems: list[str] = []
            for rel, meta in sorted(files.items()):
                p = kit_root / rel
                if not p.is_file() or p.is_symlink():
                    problems.append(f"missing or symlink file: {rel}")
                    continue
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                if h != meta.get("sha256"):
                    problems.append(f"SHA256 mismatch for {rel}")
            return (not problems), problems


        def _plugin_entry_point_installed() -> bool:
            eps = importlib.metadata.entry_points(group="vllm.general_plugins")
            return any(ep.name == "actuator_kernel_kit" for ep in eps)


        def main(argv: list[str] | None = None) -> int:
            parser = argparse.ArgumentParser(description="Launch vLLM with a verified serving-kit")
            parser.add_argument("--mode", default=None, help="Measured mode name from modes.json")
            parser.add_argument("--model", required=True, help="Model ID or local path")
            parser.add_argument("--dry-run", action="store_true", help="Run preflight checks only")
            parser.add_argument(
                "--extra-flag",
                action="append",
                default=[],
                help="Additional vLLM flag (refused unless declared in the selected measured mode)",
            )
            args = parser.parse_args(argv)

            kit_root = Path(__file__).resolve().parent.parent
            ok, problems = _verify_manifest(kit_root)
            if not ok:
                print(json.dumps({"ok": False, "problems": problems}, indent=2), file=sys.stderr)
                return 2

            modes_doc = json.loads((kit_root / "modes.json").read_text(encoding="utf-8"))
            modes = {m["name"]: m for m in modes_doc.get("modes", [])}
            mode_name = args.mode or modes_doc.get("default_mode")
            if mode_name not in modes:
                print(f"Refused: unknown serving mode {mode_name!r}", file=sys.stderr)
                return 2
            mode = modes[mode_name]
            if not mode.get("measured"):
                print(f"Refused: serving mode {mode_name!r} is not marked measured", file=sys.stderr)
                return 2

            flags = _normalize_flags(list(mode.get("vllm_flags") or []))
            allowed_flags = set(flags)
            unmeasured = [f for f in args.extra_flag if f not in allowed_flags]
            if unmeasured:
                print(
                    f"Refused: unmeasured flag combination {unmeasured!r} not in mode {mode_name!r}",
                    file=sys.stderr,
                )
                return 2

            cmd = ["vllm", "serve", args.model, *flags]
            env = dict(os.environ)
            env.update({str(k): str(v) for k, v in (mode.get("env") or {}).items()})
            env["ACTUATOR_KERNEL_KIT_DIR"] = str(kit_root)
            env.setdefault("VLLM_PLUGINS", "actuator_kernel_kit")

            if args.dry_run:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "mode": mode_name,
                            "command": cmd,
                            "plugin_installed": _plugin_entry_point_installed(),
                            "plugin_package_dir": str(kit_root / "vllm"),
                        },
                        indent=2,
                    )
                )
                return 0

            if not _plugin_entry_point_installed():
                print(
                    "Refused: vLLM plugin 'actuator_kernel_kit' is not installed in this Python "
                    f"environment. Install it first with:\\n"
                    f"  pip install --no-build-isolation --no-deps -e {kit_root / 'vllm'}",
                    file=sys.stderr,
                )
                return 2

            return subprocess.call(cmd, env=env)


        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )


def _render_verify_serving_py() -> str:
    return textwrap.dedent(
        """\
        \"\"\"Standalone integrity and preflight verifier for an Actuator serving-kit.\"\"\"

        from __future__ import annotations

        import json
        from pathlib import Path


        def main() -> int:
            kit_root = Path(__file__).resolve().parent
            from actuator.kernels.serving_kit import preflight_serving_mode, verify_serving_kit

            ok, problems = verify_serving_kit(kit_root)
            if not ok:
                print(json.dumps({"ok": False, "stage": "manifest", "problems": problems}, indent=2))
                return 2

            modes_doc = json.loads((kit_root / "modes.json").read_text(encoding="utf-8"))
            default_mode = str(modes_doc.get("default_mode") or "")
            pf = preflight_serving_mode(kit_root, mode_name=default_mode)
            print(json.dumps({"ok": pf.ok, "manifest_ok": True, "preflight": pf.as_dict()}, indent=2))
            return 0 if pf.ok else 2


        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )


def _validate_tokenizer_artifacts_batch(
    tokenizer_artifacts: Mapping[str, TokenizerKitArtifact | Mapping[str, Any]],
    receipts_by_sha: Mapping[str, Mapping[str, Any]],
    tok_receipts_by_pair: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[tuple[str, str, bytes, str, str, Mapping[str, Any]]]:
    """Validate every tokenizer artifact up-front before touching the filesystem."""
    validated: list[tuple[str, str, bytes, str, str, Mapping[str, Any]]] = []
    seen_slugs: set[str] = set()
    for raw_slug, item in sorted(tokenizer_artifacts.items()):
        if isinstance(item, TokenizerKitArtifact):
            slug_name = item.slug or raw_slug
            src_c = item.source_c
            atok_bytes = item.atok_bytes
        elif isinstance(item, Mapping):
            slug_name = str(item.get("slug") or raw_slug)
            src_c = str(item.get("source_c") or "")
            atok_raw = item.get("atok_bytes")
            atok_bytes = bytes(atok_raw) if isinstance(atok_raw, (bytes, bytearray)) else b""
        else:
            raise ValueError(
                f"tokenizer_artifacts[{raw_slug!r}] must be TokenizerKitArtifact or mapping"
            )
        safe_slug, src_sha, table_sha, matched = _validate_first_party_tokenizer_artifact(
            slug_name,
            src_c,
            atok_bytes,
            receipts_by_sha,
            tok_receipts_by_pair=tok_receipts_by_pair,
        )
        if safe_slug in seen_slugs:
            raise ValueError(f"duplicate tokenizer slug {safe_slug!r} in serving-kit")
        seen_slugs.add(safe_slug)
        validated.append((safe_slug, src_c, bytes(atok_bytes), src_sha, table_sha, matched))
    return validated


def _emit_tokenizer_artifacts(
    kit_root: Path,
    tokenizer_artifacts: Mapping[str, TokenizerKitArtifact | Mapping[str, Any]],
    receipts_by_sha: Mapping[str, Mapping[str, Any]],
    tok_receipts_by_pair: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
    *,
    prevalidated: Sequence[tuple[str, str, bytes, str, str, Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, Mapping[str, Any]]]:
    """Validate and emit source-only first-party ``tokenizers/`` files."""
    if prevalidated is not None:
        validated = list(prevalidated)
    else:
        validated = _validate_tokenizer_artifacts_batch(
            tokenizer_artifacts,
            receipts_by_sha,
            tok_receipts_by_pair or {},
        )

    tok_dir = kit_root / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    slugs: list[str] = []
    tok_src_sha_map: dict[str, str] = {}
    tok_table_sha_map: dict[str, str] = {}
    tok_receipts: dict[str, Mapping[str, Any]] = {}
    expected_fp_sha = validated[0][3] if validated else ""
    for safe_slug, src_c, atok_bytes, src_sha, table_sha, matched in validated:
        (tok_dir / f"{safe_slug}.c").write_text(src_c, encoding="utf-8")
        (tok_dir / f"{safe_slug}.atok").write_bytes(atok_bytes)
        slugs.append(safe_slug)
        tok_src_sha_map[safe_slug] = src_sha
        tok_table_sha_map[safe_slug] = table_sha
        tok_receipts[safe_slug] = matched

    (tok_dir / "build.py").write_text(
        _render_tokenizer_build_py(slugs, expected_fp_sha), encoding="utf-8"
    )
    (tok_dir / "fast_tokenizer.py").write_text(
        _render_tokenizer_fast_tokenizer_py(slugs), encoding="utf-8"
    )
    return tok_src_sha_map, tok_table_sha_map, tok_receipts


def build_tokenizer_serving_kit(
    destination: str | Path,
    *,
    model_id: str,
    slug: str,
    source_c: str,
    atok_bytes: bytes,
    verification_receipts: Sequence[Mapping[str, Any]],
    parity: ParityDeclaration | None = None,
    modes: Sequence[ServingModeSpec] | None = None,
    cpu_arch: str | None = None,
) -> Path:
    """Build a standalone source-only first-party tokenizer ``serving-kit/`` directory.

    Emits ONLY reviewed first-party ``atok_reference.c`` under ``tokenizers/<slug>.c``,
    ``tokenizers/<slug>.atok``, ``tokenizers/fast_tokenizer.py``, and ``tokenizers/build.py``
    (never precompiled binaries and never untrusted LLM-written C).
    """
    import platform as _platform

    receipts_by_sha = _index_verified_receipts_by_sha(verification_receipts)
    tok_receipts_by_pair = _index_verified_tokenizer_receipts(verification_receipts)
    safe_slug, src_sha, table_sha, matched = _validate_first_party_tokenizer_artifact(
        slug,
        source_c,
        atok_bytes,
        receipts_by_sha,
        tok_receipts_by_pair=tok_receipts_by_pair,
    )
    raw_meta = matched.get("raw_metadata") if isinstance(matched.get("raw_metadata"), Mapping) else {}
    n_docs = int(raw_meta.get("heldout_docs") or 1)
    parity_decl = (
        parity
        if parity is not None
        else ParityDeclaration(
            mode=PARITY_MODE_TOKENIZER_BIT_EXACT,
            num_prompts=max(1, n_docs),
            matched_prompts=max(1, n_docs),
            dtype="int32",
        )
    )
    if parity_decl.mode != PARITY_MODE_TOKENIZER_BIT_EXACT:
        raise ValueError(
            f"build_tokenizer_serving_kit requires parity mode {PARITY_MODE_TOKENIZER_BIT_EXACT!r}, "
            f"got {parity_decl.mode!r}"
        )
    parity_errors = parity_decl.validate()
    if parity_errors:
        raise ValueError(f"invalid tokenizer parity declaration: {'; '.join(parity_errors)}")

    tok_timed = _tokenizer_receipt_has_verified_timing(matched)
    resolved_arch = str(cpu_arch or _platform.machine() or "cpu")

    out_parent = Path(destination).expanduser()
    kit_root = out_parent / "serving-kit"
    if kit_root.exists() or kit_root.is_symlink():
        raise FileExistsError(f"serving-kit destination already exists: {kit_root}")
    kit_root.mkdir(parents=True, exist_ok=True)

    tok_src_sha_map, tok_table_sha_map, _ = _emit_tokenizer_artifacts(
        kit_root,
        {safe_slug: TokenizerKitArtifact(slug=safe_slug, source_c=source_c, atok_bytes=bytes(atok_bytes))},
        receipts_by_sha,
        tok_receipts_by_pair=tok_receipts_by_pair,
    )
    (kit_root / "verify_serving.py").write_text(_render_verify_serving_py(), encoding="utf-8")

    timing_doc = matched.get("timing") if isinstance(matched.get("timing"), Mapping) else {}
    speedup = timing_doc.get("speedup")
    if modes:
        mode_specs: list[ServingModeSpec] = []
        for ms in modes:
            if ms.measured and not tok_timed:
                raise ValueError(
                    f"mode {ms.name!r} sets measured=True, but tokenizer receipt lacks verified "
                    "backend='cpu_c11' timing"
                )
            if ms.optimization_class != OPTIMIZATION_CLASS_PARITY_PRESERVING:
                raise ValueError(
                    f"tokenizer serving-kit mode {ms.name!r} must be {OPTIMIZATION_CLASS_PARITY_PRESERVING!r}"
                )
            mode_specs.append(
                ServingModeSpec(
                    name=ms.name,
                    runtime=ms.runtime or "cpu_c11",
                    optimization_class=OPTIMIZATION_CLASS_PARITY_PRESERVING,
                    vllm_flags=tuple(ms.vllm_flags),
                    env=dict(ms.env),
                    measured=bool(ms.measured and tok_timed),
                    measured_shapes=ms.measured_shapes,
                    speedup_vs_stock=ms.speedup_vs_stock,
                )
            )
    else:
        mode_specs = [
            ServingModeSpec(
                name="tokenizer_bit_exact_default",
                runtime="cpu_c11",
                optimization_class=OPTIMIZATION_CLASS_PARITY_PRESERVING,
                vllm_flags=(),
                env={},
                measured=tok_timed,
                measured_shapes=(safe_slug,) if tok_timed else (),
                speedup_vs_stock=float(speedup) if isinstance(speedup, (int, float)) else None,
            )
        ]

    modes_doc = {
        "schema_version": 1,
        "default_mode": mode_specs[0].name,
        "modes": [m.as_dict() for m in mode_specs],
    }
    (kit_root / "modes.json").write_text(
        json.dumps(modes_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    receipt_doc = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "model_id": model_id,
        "gpu_arch": resolved_arch,
        "cpu_arch": resolved_arch,
        "optimization_class": OPTIMIZATION_CLASS_PARITY_PRESERVING,
        "parity": parity_decl.as_dict(),
        "targets": ["tokenizers"],
        "kernel_sha256_by_op": {},
        "tokenizer_sha256_by_slug": tok_src_sha_map,
        "tokenizer_table_sha256_by_slug": tok_table_sha_map,
        "roofline": None,
        "quality_gate_receipt": None,
        "verification_receipts": [dict(r) for r in verification_receipts],
    }
    (kit_root / "receipt.json").write_text(
        json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    file_entries: dict[str, dict[str, Any]] = {}
    tree_hash = hashlib.sha256()
    for path in sorted(p for p in kit_root.rglob("*") if p.is_file()):
        rel_parts = path.relative_to(kit_root).parts
        if "__pycache__" in rel_parts or _is_ignored_bytecode_name(path.name):
            continue
        rel = path.relative_to(kit_root).as_posix()
        if rel == "manifest.json":
            continue
        file_sha = _sha256_file(path)
        size = path.stat().st_size
        file_entries[rel] = {"sha256": file_sha, "bytes": size}
        tree_hash.update(f"{rel}:{file_sha}:{size}\n".encode("utf-8"))

    manifest_doc = {
        "schema_version": 1,
        "artifact_kind": "tokenizer_kit",
        "model_id": model_id,
        "gpu_arch": resolved_arch,
        "cpu_arch": resolved_arch,
        "optimization_class": OPTIMIZATION_CLASS_PARITY_PRESERVING,
        "parity": parity_decl.as_dict(),
        "targets": ["tokenizers"],
        "kit_sha256": tree_hash.hexdigest(),
        "files": file_entries,
    }
    (kit_root / "manifest.json").write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return kit_root


def build_serving_kit(
    destination: str | Path,
    *,
    model_id: str,
    gpu_arch: str,
    kernels: Mapping[str, str],
    verification_receipts: Sequence[Mapping[str, Any]],
    parity: ParityDeclaration,
    optimization_class: str = OPTIMIZATION_CLASS_PARITY_PRESERVING,
    quality_gate_receipt: Mapping[str, Any] | None = None,
    modes: Sequence[ServingModeSpec] | None = None,
    roofline: Mapping[str, Any] | None = None,
    sglang_artifacts: Mapping[str, str] | None = None,
    llamacpp_artifacts: Mapping[str, str] | None = None,
    tokenizer_artifacts: Mapping[str, TokenizerKitArtifact | Mapping[str, Any]] | None = None,
) -> Path:
    """Build a SHA-256 sealed ``serving-kit/`` directory under ``destination``.

    Enforces:
    - Honest parity declaration (``token_identical`` or ``within_dtype_tol``, both ``num_prompts >= 1``).
    - Strict separation between ``parity_preserving`` and ``bounded_loss``
      (``bounded_loss`` requires a passing ``quality_gate_receipt``).
    - Every kernel in ``kernels`` MUST match a passing verification receipt by ``kernel_sha256``.
    - ``measured=True`` in ``modes.json`` is allowed ONLY when backed by real verified timing receipts.
    - Optional ``sglang/`` and ``llamacpp/`` subdirs are emitted ONLY when
      concrete target artifacts are provided.
    """
    if not kernels:
        raise ValueError("build_serving_kit requires at least one verified kernel")
    if optimization_class not in _ALLOWED_OPT_CLASSES:
        raise ValueError(
            f"invalid optimization_class {optimization_class!r}; expected one of {sorted(_ALLOWED_OPT_CLASSES)}"
        )

    parity_errors = parity.validate()
    if parity_errors:
        raise ValueError(f"invalid parity declaration: {'; '.join(parity_errors)}")

    if optimization_class == OPTIMIZATION_CLASS_BOUNDED_LOSS:
        if not quality_gate_receipt or not quality_gate_receipt.get("passed"):
            raise ValueError(
                "bounded_loss optimization_class requires an explicit quality_gate_receipt with passed=True"
            )

    receipts_by_sha = _index_verified_receipts_by_sha(verification_receipts)
    tok_receipts_by_pair = _index_verified_tokenizer_receipts(verification_receipts)

    # Bind EVERY kernel to its own passing kernel_sha256 verification receipt!
    matched_receipts: dict[str, Mapping[str, Any]] = {}
    kernel_sha_map: dict[str, str] = {}
    for op_name, source in sorted(kernels.items()):
        safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in op_name.strip())
        if not safe_name:
            raise ValueError(f"invalid kernel op name: {op_name!r}")
        k_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
        matched = receipts_by_sha.get(k_sha)
        if matched is None:
            raise ValueError(
                f"kernel {op_name!r} (sha256={k_sha[:16]}...) has no matching passing verification receipt"
            )
        rec_op = str(matched.get("op_family") or "").strip()
        if rec_op and rec_op not in {op_name.strip(), safe_name}:
            raise ValueError(
                f"kernel {op_name!r} matched receipt for different op_family {rec_op!r}"
            )
        matched_receipts[safe_name] = matched
        kernel_sha_map[safe_name] = k_sha

    prevalidated_tokenizers = (
        _validate_tokenizer_artifacts_batch(
            tokenizer_artifacts, receipts_by_sha, tok_receipts_by_pair
        )
        if tokenizer_artifacts
        else []
    )
    all_receipts_timed = all(
        _receipt_has_verified_timing(rec) for rec in matched_receipts.values()
    ) and all(
        _tokenizer_receipt_has_verified_timing(item[5]) for item in prevalidated_tokenizers
    )

    out_parent = Path(destination).expanduser()
    kit_root = out_parent / "serving-kit"
    if kit_root.exists() or kit_root.is_symlink():
        raise FileExistsError(f"serving-kit destination already exists: {kit_root}")

    kernels_dir = kit_root / "kernels"
    vllm_dir = kit_root / "vllm"
    vllm_pkg_dir = vllm_dir / "actuator_kernel_kit"
    kernels_dir.mkdir(parents=True, exist_ok=True)
    vllm_pkg_dir.mkdir(parents=True, exist_ok=True)

    op_modules: list[tuple[str, str]] = []
    op_signatures: dict[str, dict[str, Any]] = {}
    for op_name, source in sorted(kernels.items()):
        safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in op_name.strip())
        filename = f"{safe_name}.py"
        (kernels_dir / filename).write_text(source, encoding="utf-8")
        op_modules.append((safe_name, filename))
        op_signatures[safe_name] = _infer_op_signature(safe_name, source)

    (kernels_dir / "__init__.py").write_text("", encoding="utf-8")
    (kernels_dir / "registry.py").write_text(
        _render_kernel_registry_py(op_modules, op_signatures), encoding="utf-8"
    )
    # Real installable vLLM general_plugins package (NO vllm/__init__.py that could shadow vllm!).
    (vllm_dir / "pyproject.toml").write_text(_render_vllm_pyproject_toml(), encoding="utf-8")
    (vllm_pkg_dir / "__init__.py").write_text(
        '"""Actuator verified custom GPU kernel plugin for vLLM."""\n', encoding="utf-8"
    )
    (vllm_pkg_dir / "plugin.py").write_text(_render_vllm_plugin_py(), encoding="utf-8")
    (vllm_dir / "launch.py").write_text(_render_vllm_launch_py(), encoding="utf-8")
    (kit_root / "verify_serving.py").write_text(_render_verify_serving_py(), encoding="utf-8")

    targets = ["vllm"]
    # Emit optional runtime subdirs ONLY when concrete artifacts are actually provided.
    if sglang_artifacts:
        sg_dir = kit_root / "sglang"
        sg_dir.mkdir(parents=True, exist_ok=True)
        for rel_name, content in sorted(sglang_artifacts.items()):
            posix, err = _validate_relpath(rel_name)
            if err or posix is None:
                raise ValueError(err or f"invalid sglang artifact path: {rel_name!r}")
            dest_file = sg_dir / posix
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_text(content, encoding="utf-8")
        targets.append("sglang")

    if llamacpp_artifacts:
        lc_dir = kit_root / "llamacpp"
        lc_dir.mkdir(parents=True, exist_ok=True)
        for rel_name, content in sorted(llamacpp_artifacts.items()):
            posix, err = _validate_relpath(rel_name)
            if err or posix is None:
                raise ValueError(err or f"invalid llamacpp artifact path: {rel_name!r}")
            dest_file = lc_dir / posix
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_text(content, encoding="utf-8")
        targets.append("llamacpp")

    tok_src_sha_map: dict[str, str] = {}
    tok_table_sha_map: dict[str, str] = {}
    if tokenizer_artifacts:
        tok_src_sha_map, tok_table_sha_map, _ = _emit_tokenizer_artifacts(
            kit_root,
            tokenizer_artifacts,
            receipts_by_sha,
            tok_receipts_by_pair=tok_receipts_by_pair,
            prevalidated=prevalidated_tokenizers,
        )
        targets.append("tokenizers")

    vllm_dtype = normalize_vllm_dtype(parity.dtype)
    if modes:
        mode_specs: list[ServingModeSpec] = []
        for ms in modes:
            if ms.measured and not all_receipts_timed:
                raise ValueError(
                    f"mode {ms.name!r} sets measured=True, but verification receipts lack real verified timing "
                    "(requires backend='cuda_torch' with a CUDA GPU device)"
                )
            norm_env = dict(ms.env)
            norm_env.setdefault("VLLM_PLUGINS", "actuator_kernel_kit")
            mode_specs.append(
                ServingModeSpec(
                    name=ms.name,
                    runtime=ms.runtime,
                    optimization_class=ms.optimization_class,
                    vllm_flags=_normalize_vllm_flags(ms.vllm_flags),
                    env=norm_env,
                    measured=bool(ms.measured and all_receipts_timed),
                    measured_shapes=ms.measured_shapes,
                    speedup_vs_stock=ms.speedup_vs_stock,
                )
            )
    else:
        mode_specs = [
            ServingModeSpec(
                name="parity_preserving_default"
                if optimization_class == OPTIMIZATION_CLASS_PARITY_PRESERVING
                else "bounded_loss_verified",
                runtime="vllm",
                optimization_class=optimization_class,
                vllm_flags=("--dtype", vllm_dtype, "--enforce-eager"),
                env={"VLLM_PLUGINS": "actuator_kernel_kit"},
                measured=all_receipts_timed,
                measured_shapes=tuple(op for op, _ in op_modules) if all_receipts_timed else (),
            )
        ]

    for ms in mode_specs:
        if ms.optimization_class not in _ALLOWED_OPT_CLASSES:
            raise ValueError(f"mode {ms.name!r} has invalid optimization_class {ms.optimization_class!r}")
        if ms.optimization_class == OPTIMIZATION_CLASS_BOUNDED_LOSS and not (
            quality_gate_receipt and quality_gate_receipt.get("passed")
        ):
            raise ValueError(
                f"mode {ms.name!r} declares bounded_loss without a passing quality_gate_receipt"
            )

    modes_doc = {
        "schema_version": 1,
        "default_mode": mode_specs[0].name,
        "modes": [m.as_dict() for m in mode_specs],
    }
    (kit_root / "modes.json").write_text(
        json.dumps(modes_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    receipt_doc = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "model_id": model_id,
        "gpu_arch": gpu_arch,
        "optimization_class": optimization_class,
        "parity": parity.as_dict(),
        "targets": targets,
        "kernel_sha256_by_op": kernel_sha_map,
        "tokenizer_sha256_by_slug": tok_src_sha_map,
        "tokenizer_table_sha256_by_slug": tok_table_sha_map,
        "roofline": dict(roofline) if roofline else None,
        "quality_gate_receipt": dict(quality_gate_receipt) if quality_gate_receipt else None,
        "verification_receipts": [dict(r) for r in verification_receipts],
    }
    (kit_root / "receipt.json").write_text(
        json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Seal every regular file in serving-kit/ (except manifest.json and bytecode caches) with SHA-256 + size.
    file_entries: dict[str, dict[str, Any]] = {}
    tree_hash = hashlib.sha256()
    for path in sorted(p for p in kit_root.rglob("*") if p.is_file()):
        rel_parts = path.relative_to(kit_root).parts
        if "__pycache__" in rel_parts or _is_ignored_bytecode_name(path.name):
            continue
        rel = path.relative_to(kit_root).as_posix()
        if rel == "manifest.json":
            continue
        file_sha = _sha256_file(path)
        size = path.stat().st_size
        file_entries[rel] = {"sha256": file_sha, "bytes": size}
        tree_hash.update(f"{rel}:{file_sha}:{size}\n".encode("utf-8"))

    manifest_doc = {
        "schema_version": 1,
        "artifact_kind": "kernel_kit",
        "model_id": model_id,
        "gpu_arch": gpu_arch,
        "optimization_class": optimization_class,
        "parity": parity.as_dict(),
        "targets": targets,
        "kit_sha256": tree_hash.hexdigest(),
        "files": file_entries,
    }
    (kit_root / "manifest.json").write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return kit_root


def verify_serving_kit(kit_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify per-file SHA-256, byte sizes, path confinement, receipt binding, and parity/class contracts.

    Ignores Python bytecode caches (``__pycache__/`` and ``*.pyc``/``*.pyo``) so
    importing or running the serving-kit does not invalidate verification.
    Rejects symlinks, path traversal, tampered bytes, extra unmanifested files,
    missing files, invalid parity declarations, kernels lacking a matching
    ``kernel_sha256`` receipt, or ``bounded_loss`` kits lacking a passing
    quality-gate receipt.
    """
    root = Path(kit_dir).expanduser()
    try:
        root_st = os.lstat(root)
    except OSError:
        return False, [f"Missing serving-kit directory: {root}"]
    if _is_symlink_stat(root_st) or not stat.S_ISDIR(root_st.st_mode):
        return False, [f"serving-kit root must be a regular directory: {root}"]

    resolved_root = root.resolve()
    manifest_path = root / "manifest.json"
    try:
        m_st = os.lstat(manifest_path)
    except OSError:
        return False, [f"Missing manifest.json in {root}"]
    if _is_symlink_stat(m_st) or not stat.S_ISREG(m_st.st_mode):
        return False, ["manifest.json must be a regular file"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Could not parse manifest.json: {exc}"]
    if not isinstance(manifest, dict):
        return False, ["manifest.json must contain a JSON object"]

    problems: list[str] = []
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return False, ["manifest.json is missing a non-empty 'files' map"]

    # Validate parity and optimization class contracts.
    opt_class = str(manifest.get("optimization_class") or "")
    if opt_class not in _ALLOWED_OPT_CLASSES:
        problems.append(f"Invalid optimization_class in manifest: {opt_class!r}")
    parity_raw = manifest.get("parity")
    if isinstance(parity_raw, Mapping):
        p_decl = ParityDeclaration(
            mode=str(parity_raw.get("mode") or ""),
            num_prompts=int(parity_raw.get("num_prompts") or 0),
            matched_prompts=int(parity_raw.get("matched_prompts") or 0),
            atol=parity_raw.get("atol"),
            rtol=parity_raw.get("rtol"),
            top1_agreement=parity_raw.get("top1_agreement"),
            dtype=str(parity_raw.get("dtype") or "bf16"),
        )
        problems.extend(p_decl.validate())
    else:
        problems.append("manifest.json is missing 'parity' declaration")

    valid_keys: set[str] = set()
    file_sha_by_rel: dict[str, str] = {}
    tree_hash = hashlib.sha256()
    for rel, meta in sorted(files.items()):
        posix, path_err = _validate_relpath(rel)
        if path_err is not None or posix is None:
            problems.append(path_err or f"Invalid path {rel!r}")
            continue

        cur = root
        comp_err: str | None = None
        last_st: os.stat_result | None = None
        for part in posix.parts:
            cur = cur / part
            try:
                last_st = os.lstat(cur)
            except OSError:
                comp_err = f"Missing serving-kit file: {rel}"
                break
            if _is_symlink_stat(last_st):
                comp_err = f"Symlink not allowed in serving-kit path: {rel}"
                break
        if comp_err is not None or last_st is None:
            problems.append(comp_err or f"Missing serving-kit file: {rel}")
            continue
        if not stat.S_ISREG(last_st.st_mode):
            problems.append(f"Serving-kit entry is not a regular file: {rel}")
            continue
        target = root / posix
        if not target.resolve(strict=True).is_relative_to(resolved_root):
            problems.append(f"Serving-kit file escapes root: {rel}")
            continue

        valid_keys.add(rel)
        expected_sha = meta.get("sha256") if isinstance(meta, Mapping) else None
        expected_bytes = meta.get("bytes") if isinstance(meta, Mapping) else None
        actual_sha = _sha256_file(target)
        file_sha_by_rel[rel] = actual_sha
        if actual_sha != expected_sha:
            problems.append(f"SHA256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
        if isinstance(expected_bytes, int) and last_st.st_size != expected_bytes:
            problems.append(
                f"Size mismatch for {rel}: expected {expected_bytes} bytes, got {last_st.st_size}"
            )
        tree_hash.update(f"{rel}:{actual_sha}:{last_st.st_size}\n".encode("utf-8"))

    if manifest.get("kit_sha256") != tree_hash.hexdigest():
        problems.append("kit_sha256 mismatch in manifest.json")

    # Walk directory without following symlinks; ignore __pycache__/ and *.pyc/*.pyo.
    disk_files: set[str] = set()
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        folder, prefix = pending.pop()
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                rel_posix = f"{prefix}{entry.name}"
                entry_path = folder / entry.name
                entry_st = os.lstat(entry_path)
                if _is_symlink_stat(entry_st):
                    problems.append(f"Symlink not allowed inside serving-kit: {rel_posix}")
                    continue
                if stat.S_ISDIR(entry_st.st_mode):
                    if entry.name == "__pycache__":
                        continue
                    pending.append((entry_path, f"{rel_posix}/"))
                elif stat.S_ISREG(entry_st.st_mode):
                    if _is_ignored_bytecode_name(entry.name):
                        continue
                    if rel_posix != "manifest.json":
                        disk_files.add(rel_posix)
                else:
                    problems.append(f"Non-regular file inside serving-kit: {rel_posix}")

    extra_files = sorted(disk_files - valid_keys)
    for extra in extra_files:
        problems.append(f"Extra unmanifested file inside serving-kit: {extra}")

    # Enforce strict filename allowlist and zero ELF/Mach-O/PE magic bytes inside tokenizers/
    tok_c_slugs: set[str] = set()
    tok_atok_slugs: set[str] = set()
    for rel in sorted(valid_keys | disk_files):
        if not rel.startswith("tokenizers/"):
            continue
        suffix = PurePosixPath(rel).suffix.lower()
        if suffix in _FORBIDDEN_TOKENIZER_BINARY_SUFFIXES:
            problems.append(
                f"Precompiled binary forbidden inside serving-kit/tokenizers/: {rel}"
            )
        if not _is_allowed_tokenizer_relpath(rel):
            problems.append(
                f"Disallowed file inside serving-kit/tokenizers/ (allowed: build.py, fast_tokenizer.py, "
                f"<slug>.c, <slug>.atok): {rel}"
            )
        else:
            fname = PurePosixPath(rel).name
            if fname.endswith(".c"):
                tok_c_slugs.add(fname[:-2])
            elif fname.endswith(".atok"):
                tok_atok_slugs.add(fname[:-5])
        cand_path = root / PurePosixPath(rel)
        if cand_path.is_file() and not cand_path.is_symlink() and _has_forbidden_binary_magic(cand_path):
            problems.append(
                f"Executable/binary magic bytes (ELF/Mach-O/PE) forbidden inside serving-kit/tokenizers/: {rel}"
            )
    for orphan_atok in sorted(tok_atok_slugs - tok_c_slugs):
        problems.append(
            f"Tokenizer table tokenizers/{orphan_atok}.atok is missing companion source tokenizers/{orphan_atok}.c"
        )

    # Require receipt.json unconditionally (both in manifest.json and on disk as a regular file)
    receipt_path = root / "receipt.json"
    if "receipt.json" not in valid_keys:
        problems.append("manifest.json is missing required 'receipt.json' entry")
    if not receipt_path.is_file() or receipt_path.is_symlink():
        problems.append("Missing required receipt.json regular file in serving-kit")
    else:
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"Could not parse receipt.json: {exc}")
        else:
            if not isinstance(receipt, Mapping):
                problems.append("receipt.json must contain a JSON object")
                receipt = {}
            if opt_class == OPTIMIZATION_CLASS_BOUNDED_LOSS:
                qg = receipt.get("quality_gate_receipt")
                if not isinstance(qg, Mapping) or not qg.get("passed"):
                    problems.append(
                        "bounded_loss serving-kit is missing a passing quality_gate_receipt"
                    )
            v_receipts = receipt.get("verification_receipts")
            if not isinstance(v_receipts, list) or not v_receipts:
                problems.append("receipt.json is missing verification_receipts")
            else:
                try:
                    by_sha = _index_verified_receipts_by_sha(v_receipts)
                except ValueError as exc:
                    problems.append(str(exc))
                else:
                    tok_by_pair = _index_verified_tokenizer_receipts(v_receipts)
                    tok_c_files: list[tuple[str, str]] = []
                    for rel, actual_sha in sorted(file_sha_by_rel.items()):
                        if (
                            rel.startswith("kernels/")
                            and rel.endswith(".py")
                            and rel not in {"kernels/__init__.py", "kernels/registry.py"}
                        ):
                            if actual_sha not in by_sha:
                                problems.append(
                                    f"Kernel {rel} (sha256={actual_sha[:16]}...) has no matching "
                                    "passing verification receipt in receipt.json"
                                )
                        elif rel.startswith("tokenizers/") and rel.endswith(".c"):
                            tok_c_files.append((rel, actual_sha))
                    if tok_c_files:
                        from actuator.kernels.cpu_c11 import first_party_atok_reference_sha256

                        expected_fp_sha = first_party_atok_reference_sha256()
                        for rel, actual_sha in tok_c_files:
                            if actual_sha != expected_fp_sha:
                                problems.append(
                                    f"Non-first-party C source in {rel} "
                                    f"(sha256={actual_sha[:16]}... != first-party {expected_fp_sha[:16]}...)"
                                )
                                continue
                            slug = PurePosixPath(rel).stem
                            atok_rel = f"tokenizers/{slug}.atok"
                            atok_sha = file_sha_by_rel.get(atok_rel)
                            if not atok_sha:
                                problems.append(f"Tokenizer {rel} is missing companion table {atok_rel}")
                                continue
                            if (actual_sha, atok_sha) not in tok_by_pair:
                                matched = by_sha.get(actual_sha)
                                if matched is None:
                                    problems.append(
                                        f"Tokenizer {rel} (sha256={actual_sha[:16]}...) has no matching "
                                        "passing verification receipt in receipt.json"
                                    )
                                elif str(matched.get("backend") or "").strip().lower() != "cpu_c11":
                                    problems.append(
                                        f"Tokenizer {rel} receipt must have backend='cpu_c11'"
                                    )
                                elif _receipt_parity_mode(matched) != PARITY_MODE_TOKENIZER_BIT_EXACT:
                                    problems.append(
                                        f"Tokenizer {rel} receipt must declare parity_mode="
                                        f"{PARITY_MODE_TOKENIZER_BIT_EXACT!r}"
                                    )
                                else:
                                    expected_table_sha = _receipt_table_sha256(matched)
                                    problems.append(
                                        f"Tokenizer table {atok_rel} SHA256 mismatch against receipt "
                                        f"({atok_sha[:16]}... != {expected_table_sha[:16]}...)"
                                    )

    return (not problems), problems


def preflight_serving_mode(
    kit_dir: str | Path,
    *,
    mode_name: str | None = None,
    model_id: str | None = None,
    extra_flags: Sequence[str] = (),
    target_gpu_arch: str | None = None,
) -> PreflightResult:
    """Validate serving-kit integrity and refuse unmeasured mode/flag combinations."""
    root = Path(kit_dir).expanduser()
    ok, problems = verify_serving_kit(root)
    if not ok:
        return PreflightResult(
            ok=False,
            mode=mode_name or "",
            command=[],
            env={},
            problems=problems,
        )

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    modes_doc = json.loads((root / "modes.json").read_text(encoding="utf-8"))
    modes_by_name = {
        str(m["name"]): m for m in modes_doc.get("modes", []) if isinstance(m, Mapping) and "name" in m
    }
    chosen_name = mode_name or str(modes_doc.get("default_mode") or "")
    preflight_problems: list[str] = []

    if chosen_name not in modes_by_name:
        preflight_problems.append(
            f"unknown serving mode {chosen_name!r}; measured modes are {sorted(modes_by_name)}"
        )
        return PreflightResult(
            ok=False,
            mode=chosen_name,
            command=[],
            env={},
            problems=preflight_problems,
        )

    mode = modes_by_name[chosen_name]
    if not mode.get("measured"):
        preflight_problems.append(f"serving mode {chosen_name!r} is unmeasured")

    if manifest.get("artifact_kind") == "tokenizer_kit" or mode.get("runtime") == "cpu_c11":
        if extra_flags:
            preflight_problems.append(
                f"refusing unmeasured flag combination {list(extra_flags)!r} for tokenizer kit mode {chosen_name!r}"
            )
        cmd = ["python3", str((root / "tokenizers" / "build.py").resolve())]
        env = {str(k): str(v) for k, v in (mode.get("env") or {}).items()}
        env["ACTUATOR_TOKENIZER_KIT_DIR"] = str(root.resolve())
        return PreflightResult(
            ok=(not preflight_problems),
            mode=chosen_name,
            command=cmd,
            env=env,
            problems=preflight_problems,
        )

    kit_arch = str(manifest.get("gpu_arch") or "").strip().lower()
    if target_gpu_arch and kit_arch and target_gpu_arch.strip().lower() != kit_arch:
        preflight_problems.append(
            f"GPU architecture mismatch: kit verified for {kit_arch!r}, target is {target_gpu_arch!r}"
        )

    measured_flags = list(_normalize_vllm_flags([str(f) for f in (mode.get("vllm_flags") or [])]))
    allowed_set = set(measured_flags)
    unmeasured_flags = [str(f) for f in extra_flags if str(f) not in allowed_set]
    if unmeasured_flags:
        preflight_problems.append(
            f"refusing unmeasured flag combination {unmeasured_flags!r} not declared in mode {chosen_name!r}"
        )

    resolved_model = model_id or str(manifest.get("model_id") or "")
    cmd = ["vllm", "serve", resolved_model, *measured_flags]
    env = {str(k): str(v) for k, v in (mode.get("env") or {}).items()}
    env["ACTUATOR_KERNEL_KIT_DIR"] = str(root.resolve())
    env.setdefault("VLLM_PLUGINS", "actuator_kernel_kit")

    return PreflightResult(
        ok=(not preflight_problems),
        mode=chosen_name,
        command=cmd,
        env=env,
        problems=preflight_problems,
    )
