"""Fail-closed ``FastTokenizerAdapter`` backed strictly by first-party ``atok_reference.c``.

Trust & parity invariants
-------------------------
1. **First-party source ONLY:** Compiles and loads ONLY the reviewed first-party
   ``actuator/kernels/c_src/atok_reference.c`` after asserting its SHA-256
   matches :func:`actuator.kernels.cpu_c11.first_party_atok_reference_sha256`.
   Untrusted LLM-generated C is NEVER loaded on the host.
2. **POSIX-only (fail-closed on Windows):** Raises :class:`ActuatorRefusal` with
   ``code="hardware_unsupported"`` on Windows or when no C11 compiler is found.
3. **Fail-closed parity:** Runs a 10-prompt startup parity check AND a
   deterministic continuous shadow check (1 in every 256 batches re-verified
   against the stock tokenizer). Any single token-ID mismatch aborts loudly with
   ``ActuatorRefusal(code="fast_tokenizer_parity_mismatch")``.
4. **Safe fallback on unsupported kwargs:** Calls requesting offsets mapping,
   tensor conversion, padding, truncation, paired inputs, or multimodal inputs
   delegate cleanly to the wrapped stock tokenizer.
5. **Zero top-level ``torch``, ``triton``, or ``mlx`` imports.**
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels.cpu_c11 import (
    FIRST_PARTY_ATOK_REFERENCE_PATH,
    ISOLATION_DOCKER_CPU,
    _compare_exact_batch_ids,
    _native_march_flags,
    _reference_encode_batch,
    detect_c11_toolchain,
    first_party_atok_reference_sha256,
)
from actuator.kernels.tokenizer_spec import AtokMetadata, export_atok

__all__ = [
    "DEFAULT_SHADOW_CHECK_INTERVAL",
    "STARTUP_PARITY_PROMPTS",
    "FastTokenizerAdapter",
    "compile_first_party_atok_library",
]

DEFAULT_SHADOW_CHECK_INTERVAL = 256

STARTUP_PARITY_PROMPTS: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "SELECT id, COUNT(*) FROM logs WHERE ok = TRUE GROUP BY 1;",
    '{"ok": true, "values": [0, 1, -42, 3.14159]}',
    "don't won't I'm you've they're we'll she'd",
    "   leading and trailing spaces   \n\t\r\n",
    "Unicode: caf\u00e9 e\u0301 \u6f22\u5b57 \ud55c\uae00 \U0001f680",
    "Numbers 0123456789 1,000.50 0xFF 100%",
    "",
    "Symbols: !@#$%^&*()-_=+[]{};:'\",.<>/?|\\`~",
)

_UNSUPPORTED_CALL_KWARGS = frozenset(
    {
        "text_pair",
        "text_target",
        "text_pair_target",
        "padding",
        "truncation",
        "max_length",
        "stride",
        "is_split_into_words",
        "pad_to_multiple_of",
        "return_tensors",
        "return_token_type_ids",
        "return_overflowing_tokens",
        "return_special_tokens_mask",
        "return_offsets_mapping",
        "return_length",
        "images",
        "videos",
        "audio",
    }
)


def _default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "actuator" / "atok"


def compile_first_party_atok_library(
    *,
    cache_dir: str | Path | None = None,
    source_path: str | Path | None = None,
    require_pcre2: bool = False,
) -> Path:
    """Compile first-party ``atok_reference.c`` into a host-cached shared library.

    Asserts ``sha256(source) == first_party_atok_reference_sha256()`` and refuses
    Windows hosts loudly.
    """
    if sys.platform.startswith("win"):
        raise ActuatorRefusal(
            "FastTokenizerAdapter is unsupported on Windows hosts; use stock AutoTokenizer.",
            code="hardware_unsupported",
            facts={"platform": sys.platform},
        )

    src = Path(source_path).expanduser() if source_path is not None else FIRST_PARTY_ATOK_REFERENCE_PATH
    if not src.is_file():
        raise ActuatorRefusal(
            f"First-party atok_reference.c not found at {src}.",
            code="runtime_failed",
        )

    src_bytes = src.read_bytes()
    actual_sha = hashlib.sha256(src_bytes).hexdigest()
    expected_sha = first_party_atok_reference_sha256()
    if actual_sha != expected_sha:
        raise ActuatorRefusal(
            f"Refusing to compile/load non-first-party C source on host (sha256={actual_sha[:16]} != "
            f"expected {expected_sha[:16]}). Untrusted C must stay inside Linux {ISOLATION_DOCKER_CPU!r}.",
            code="incompatible",
            facts={"actual_sha256": actual_sha, "expected_sha256": expected_sha},
        )

    tc = detect_c11_toolchain()
    if require_pcre2 and not tc["has_pcre2"]:
        raise ActuatorRefusal(
            "Tokenizer requires PCRE2 regex pre-tokenization, but libpcre2-8 was not found on this host.",
            code="hardware_unsupported",
            facts={"missing": "libpcre2-8"},
        )

    march_flags = _native_march_flags(tc["arch"])
    key_material = "|".join(
        [
            actual_sha,
            tc["cc"],
            tc["cc_version"],
            tc["arch"],
            tc["platform"],
            " ".join(march_flags),
            "pcre2" if tc["has_pcre2"] else "nopcre2",
            " ".join(tc["pcre2_cflags"]),
            " ".join(tc["pcre2_libs"]),
        ]
    )
    cache_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:24]
    out_dir = Path(cache_dir).expanduser() if cache_dir is not None else _default_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = out_dir / f"libatok_{cache_key}{ext}"
    if lib_path.is_file():
        return lib_path

    tmp_path = out_dir / f".libatok_{cache_key}.{os.getpid()}{ext}"
    shared_flag = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    pcre_flags: list[str] = []
    if tc["has_pcre2"]:
        pcre_flags = ["-DATOK_HAVE_PCRE2", *tc["pcre2_cflags"], *tc["pcre2_libs"]]

    # Close TOCTOU: compile ONLY a private 0700 snapshot of the exact verified bytes read above.
    with tempfile.TemporaryDirectory(prefix="actuator-atok-src-") as snap_dir_str:
        snap_dir = Path(snap_dir_str)
        os.chmod(snap_dir, 0o700)
        snap_src = snap_dir / "atok_reference.c"
        snap_src.write_bytes(src_bytes)
        os.chmod(snap_src, 0o600)

        cmd = [
            tc["cc"],
            "-std=c11",
            "-O3",
            *march_flags,
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            *shared_flag,
            str(snap_src),
            *pcre_flags,
            "-pthread",
            "-lm",
            "-o",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0, check=False)
    if proc.returncode != 0:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise ActuatorRefusal(
            f"Failed to compile first-party atok_reference.c: {(proc.stderr or proc.stdout)[-1000:]}",
            code="runtime_failed",
        )
    os.replace(tmp_path, lib_path)
    return lib_path


class FastTokenizerAdapter:
    """Fail-closed C11/SIMD tokenizer adapter wrapping a stock HF / ``tokenizers`` tokenizer."""

    def __init__(
        self,
        stock_tokenizer: Any,
        *,
        tokenizer_path: str | Path | None = None,
        num_threads: int | None = None,
        shadow_check_interval: int = DEFAULT_SHADOW_CHECK_INTERVAL,
        cache_dir: str | Path | None = None,
        skip_startup_check: bool = False,
    ) -> None:
        if shadow_check_interval < 1:
            raise ValueError("shadow_check_interval must be >= 1")

        self._stock = stock_tokenizer
        self._shadow_interval = int(shadow_check_interval)
        self._batch_counter = 0
        self._shadow_checks_run = 0
        self._num_threads = int(num_threads) if num_threads is not None else min(4, max(1, os.cpu_count() or 1))
        self._ctx: ctypes.c_void_p | None = None

        export_src = tokenizer_path if tokenizer_path is not None else stock_tokenizer
        atok_bytes, meta = export_atok(export_src)
        self._atok_meta: AtokMetadata = meta
        self._lib_path = compile_first_party_atok_library(
            cache_dir=cache_dir,
            require_pcre2=meta.requires_pcre2,
        )

        lib = ctypes.CDLL(str(self._lib_path))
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

        table_buf = (ctypes.c_uint8 * len(atok_bytes)).from_buffer_copy(atok_bytes)
        ctx_ptr = lib.atok_init(table_buf, len(atok_bytes), self._num_threads)
        if not ctx_ptr:
            raise ActuatorRefusal(
                "atok_init failed while initializing FastTokenizerAdapter.",
                code="runtime_failed",
            )
        self._ctx = ctypes.c_void_p(ctx_ptr)

        if not skip_startup_check:
            self._run_startup_parity_check()

    @property
    def metadata(self) -> AtokMetadata:
        return self._atok_meta

    @property
    def library_path(self) -> Path:
        return self._lib_path

    @property
    def stock_tokenizer(self) -> Any:
        return self._stock

    @property
    def batch_counter(self) -> int:
        return self._batch_counter

    @property
    def shadow_checks_run(self) -> int:
        return self._shadow_checks_run

    def close(self) -> None:
        if self._ctx is not None and self._ctx.value:
            self._lib.atok_free(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> FastTokenizerAdapter:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _encode_batch_c11_raw(
        self,
        texts: Sequence[str],
        *,
        add_special_tokens: bool,
    ) -> list[list[int]]:
        if self._ctx is None or not self._ctx.value:
            raise ActuatorRefusal("FastTokenizerAdapter has already been closed.", code="runtime_failed")
        num_docs = len(texts)
        if num_docs == 0:
            return []

        encoded = [t.encode("utf-8") for t in texts]
        doc_offsets = array.array("Q", [0])
        cursor = 0
        for b in encoded:
            cursor += len(b)
            doc_offsets.append(cursor)
        text_bytes = b"".join(encoded)

        if text_bytes:
            text_arr = (ctypes.c_uint8 * len(text_bytes)).from_buffer_copy(text_bytes)
            text_ptr = ctypes.cast(text_arr, ctypes.POINTER(ctypes.c_uint8))
        else:
            text_ptr = ctypes.POINTER(ctypes.c_uint8)()

        doc_off_arr = (ctypes.c_uint64 * len(doc_offsets)).from_buffer(doc_offsets)
        out_offsets = array.array("Q", [0] * (num_docs + 1))
        out_off_arr = (ctypes.c_uint64 * len(out_offsets)).from_buffer(out_offsets)

        out_cap = max(1024, len(text_bytes) + num_docs * 8 + 256)
        while True:
            out_ids = array.array("i", [0] * out_cap)
            out_ids_arr = (ctypes.c_int32 * out_cap).from_buffer(out_ids)
            rc = int(
                self._lib.atok_encode_batch(
                    self._ctx,
                    text_ptr,
                    doc_off_arr,
                    num_docs,
                    1 if add_special_tokens else 0,
                    out_ids_arr,
                    out_off_arr,
                    out_cap,
                )
            )
            if rc == -2:
                out_cap *= 2
                continue
            if rc < 0:
                raise ActuatorRefusal(
                    f"atok_encode_batch failed with error code {rc}.",
                    code="runtime_failed",
                    facts={"error_code": rc},
                )
            docs: list[list[int]] = []
            for d in range(num_docs):
                s = int(out_offsets[d])
                e = int(out_offsets[d + 1])
                docs.append(list(out_ids[s:e]))
            return docs

    def _verify_parity_or_refuse(
        self,
        texts: Sequence[str],
        cand_ids: Sequence[Sequence[int]],
        *,
        add_special_tokens: bool,
        phase: str,
    ) -> None:
        ref_ids = _reference_encode_batch(self._stock, texts, add_special_tokens=add_special_tokens)
        ok, msg = _compare_exact_batch_ids(cand_ids, ref_ids, texts)
        if not ok:
            raise ActuatorRefusal(
                f"FastTokenizerAdapter parity mismatch during {phase}: {msg}",
                code="fast_tokenizer_parity_mismatch",
                facts={
                    "phase": phase,
                    "add_special_tokens": add_special_tokens,
                    "table_sha256": self._atok_meta.table_sha256,
                    "detail": msg,
                },
            )

    def _run_startup_parity_check(self) -> None:
        prompts = list(STARTUP_PARITY_PROMPTS)
        for add_sp in (False, True):
            cand = self._encode_batch_c11_raw(prompts, add_special_tokens=add_sp)
            self._verify_parity_or_refuse(
                prompts,
                cand,
                add_special_tokens=add_sp,
                phase="startup_10_prompt_check",
            )

    def batch_encode(
        self,
        texts: Sequence[str],
        *,
        add_special_tokens: bool = True,
    ) -> list[list[int]]:
        """Encode a batch of strings via first-party C11 with 1-in-256 continuous shadow checks."""
        text_list = list(texts)
        ids = self._encode_batch_c11_raw(text_list, add_special_tokens=add_special_tokens)
        self._batch_counter += 1
        if text_list and (self._batch_counter % self._shadow_interval == 0):
            self._shadow_checks_run += 1
            self._verify_parity_or_refuse(
                text_list,
                ids,
                add_special_tokens=add_special_tokens,
                phase=f"continuous_shadow_check_batch_{self._batch_counter}",
            )
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_special_tokens: bool = True,
    ) -> list[list[int]]:
        """Alias for :meth:`batch_encode`."""
        return self.batch_encode(texts, add_special_tokens=add_special_tokens)

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> list[int]:
        """Encode a single string, delegating safely to stock tokenizer on unknown/unsupported kwargs."""
        has_unsupported = any(
            (k in _UNSUPPORTED_CALL_KWARGS and v not in (None, False))
            or (k not in _UNSUPPORTED_CALL_KWARGS and k != "verbose")
            for k, v in kwargs.items()
        )
        if not isinstance(text, str) or has_unsupported:
            if hasattr(self._stock, "encode"):
                res = self._stock.encode(text, add_special_tokens=add_special_tokens, **kwargs)
                return list(res.ids) if hasattr(res, "ids") else [int(x) for x in res]
            return self._stock(text, add_special_tokens=add_special_tokens, **kwargs)["input_ids"]
        return self.batch_encode([text], add_special_tokens=add_special_tokens)[0]

    def __call__(
        self,
        text: Any,
        *,
        add_special_tokens: bool = True,
        return_attention_mask: bool = True,
        **kwargs: Any,
    ) -> Any:
        """HF-compatible ``__call__`` with safe fallback to stock tokenizer on unsupported kwargs."""
        has_unsupported = any(
            (k in _UNSUPPORTED_CALL_KWARGS and v not in (None, False))
            or (k not in _UNSUPPORTED_CALL_KWARGS and k != "verbose")
            for k, v in kwargs.items()
        )
        is_single_str = isinstance(text, str)
        is_str_seq = isinstance(text, (list, tuple)) and all(isinstance(x, str) for x in text)

        if has_unsupported or (not is_single_str and not is_str_seq):
            if callable(self._stock):
                return self._stock(
                    text,
                    add_special_tokens=add_special_tokens,
                    return_attention_mask=return_attention_mask,
                    **kwargs,
                )
            raise ActuatorRefusal(
                "Wrapped tokenizer is not callable for unsupported kwargs fallback.",
                code="unsupported_tokenizer_feature",
            )

        if is_single_str:
            ids = self.batch_encode([text], add_special_tokens=add_special_tokens)[0]
            out: dict[str, Any] = {"input_ids": ids}
            if return_attention_mask:
                out["attention_mask"] = [1] * len(ids)
            return out

        batch_ids = self.batch_encode(list(text), add_special_tokens=add_special_tokens)
        out = {"input_ids": batch_ids}
        if return_attention_mask:
            out["attention_mask"] = [[1] * len(row) for row in batch_ids]
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stock, name)
