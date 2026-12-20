"""Isolated colocated vLLM subprocess worker over private ``AF_UNIX`` ``socketpair`` IPC.

Pure Python standard library at module import time (zero top-level ``vllm`` or ``torch`` import).

Wire framing:
- Private ``socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)`` passed to the child worker via
  ``pass_fds`` (no world-accessible filesystem socket path, zero TCP exposure).
- Every message is a 4-byte unsigned big-endian uint32 length prefix followed by UTF-8 JSON bytes.
- Hard frame cap: ``MAX_IPC_FRAME_BYTES = 64 MiB`` validated BEFORE buffer allocation on read.
- Enforces ``logprobs_mode="processed_logprobs"`` so sampler logprobs match trainer logprobs.
- Supports LoRA hot-swap (``load_lora`` / ``unload_lora``) and coalesced batch sampling.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.trainer_api.protocol import ALLOWED_LOGPROBS_MODE, ProtocolError

__all__ = [
    "ALLOWED_VLLM_EXTRA_KWARGS",
    "IPC_HEADER_STRUCT",
    "MAX_IPC_FRAME_BYTES",
    "IPCClosedError",
    "IPCError",
    "VllmWorkerClient",
    "VllmWorkerConfig",
    "recv_frame",
    "send_frame",
    "validate_vllm_extra_engine_kwargs",
]

MAX_IPC_FRAME_BYTES = 64 * 1024 * 1024
IPC_HEADER_STRUCT = struct.Struct("!I")

ALLOWED_VLLM_EXTRA_KWARGS: frozenset[str] = frozenset(
    {
        "gpu_memory_utilization",
        "max_model_len",
        "dtype",
        "tensor_parallel_size",
        "enable_prefix_caching",
        "max_lora_rank",
        "max_loras",
        "enforce_eager",
        "swap_space",
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_chunked_prefill",
        "seed",
    }
)

_ALLOWED_VLLM_DTYPES: frozenset[str] = frozenset(
    {"auto", "half", "float16", "bfloat16", "float", "float32"}
)


def validate_vllm_extra_engine_kwargs(extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly allowlist and type-check ``extra_engine_kwargs`` forwarded to ``vllm.LLM(...)``.

    Explicitly forbids ``trust_remote_code`` and any unknown engine kwarg with ``ValueError``.
    """
    if extra is None:
        return {}
    if not isinstance(extra, Mapping):
        raise ValueError("extra_engine_kwargs must be a mapping.")

    validated: dict[str, Any] = {}
    for raw_key, val in extra.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"extra_engine_kwargs keys must be strings, got {raw_key!r}.")
        key = raw_key.strip()
        if key == "trust_remote_code":
            raise ValueError(
                "vLLM engine kwarg 'trust_remote_code' is strictly forbidden for security."
            )
        if key not in ALLOWED_VLLM_EXTRA_KWARGS:
            raise ValueError(
                f"Disallowed vLLM engine kwarg {key!r}; allowed kwargs: "
                f"{sorted(ALLOWED_VLLM_EXTRA_KWARGS)}."
            )
        if key in ("enable_prefix_caching", "enforce_eager", "enable_chunked_prefill"):
            if not isinstance(val, bool):
                raise ValueError(f"vLLM kwarg {key!r} must be a bool, got {val!r}.")
            validated[key] = val
        elif key == "dtype":
            if not isinstance(val, str) or val.strip().lower() not in _ALLOWED_VLLM_DTYPES:
                raise ValueError(
                    f"vLLM kwarg 'dtype' must be one of {sorted(_ALLOWED_VLLM_DTYPES)}, got {val!r}."
                )
            validated[key] = val.strip().lower()
        elif key == "gpu_memory_utilization":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"vLLM kwarg {key!r} must be a float in (0, 1], got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0 or fval > 1.0:
                raise ValueError(f"vLLM kwarg {key!r} must be in (0, 1], got {val!r}.")
            validated[key] = fval
        elif key == "swap_space":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"vLLM kwarg {key!r} must be a non-negative number, got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"vLLM kwarg {key!r} must be >= 0, got {val!r}.")
            validated[key] = fval
        elif key == "seed":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"vLLM kwarg 'seed' must be an int, got {val!r}.")
            validated[key] = val
        else:
            # Positive integer serving knobs: max_model_len, tensor_parallel_size,
            # max_lora_rank, max_loras, max_num_seqs, max_num_batched_tokens.
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"vLLM kwarg {key!r} must be a positive int, got {val!r}.")
            validated[key] = val
    return validated


class IPCError(ActuatorRefusal):
    """Raised on malformed or oversized IPC frames or worker protocol errors."""

    def __init__(self, message: str, *, facts: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code="runtime_failed", facts=facts)


class IPCClosedError(IPCError):
    """Raised when the peer closes the ``AF_UNIX`` ``socketpair`` cleanly or unexpectedly."""


# ---------------------------------------------------------------------------
# 4-Byte uint32 Length-Prefixed JSON Framing (Max 64 MiB)
# ---------------------------------------------------------------------------


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            if not buf:
                raise IPCClosedError("IPC peer closed connection cleanly.")
            raise IPCClosedError(
                f"IPC peer closed connection mid-frame (received {len(buf)}/{nbytes} bytes)."
            )
        buf.extend(chunk)
    return bytes(buf)


def send_frame(
    sock: socket.socket,
    payload: Mapping[str, Any],
    *,
    max_bytes: int = MAX_IPC_FRAME_BYTES,
) -> int:
    """Serialize ``payload`` as UTF-8 JSON and send with a 4-byte uint32 length header."""
    if not isinstance(payload, Mapping):
        raise IPCError("IPC frame payload must be a JSON object mapping.")
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    length = len(encoded)
    if length == 0:
        raise IPCError("IPC frame payload must not be empty.")
    if length > max_bytes:
        raise IPCError(
            f"IPC outgoing frame size {length} bytes exceeds limit ({max_bytes} bytes).",
            facts={"frame_bytes": length, "max_bytes": max_bytes},
        )
    header = IPC_HEADER_STRUCT.pack(length)
    sock.sendall(header + encoded)
    return length


def recv_frame(
    sock: socket.socket,
    *,
    max_bytes: int = MAX_IPC_FRAME_BYTES,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Receive one 4-byte uint32 length-prefixed JSON frame, enforcing ``max_bytes`` before alloc."""
    prev_timeout = sock.gettimeout()
    if timeout_s is not None:
        sock.settimeout(timeout_s)
    try:
        header = _recv_exact(sock, IPC_HEADER_STRUCT.size)
        (length,) = IPC_HEADER_STRUCT.unpack(header)
        if length == 0:
            raise IPCError("IPC frame declared zero length.")
        if length > max_bytes:
            raise IPCError(
                f"IPC incoming frame size {length} bytes exceeds limit ({max_bytes} bytes).",
                facts={"frame_bytes": length, "max_bytes": max_bytes},
            )
        raw = _recv_exact(sock, length)
    finally:
        if timeout_s is not None:
            try:
                sock.settimeout(prev_timeout)
            except OSError:
                pass
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise IPCError(f"Malformed JSON in IPC frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise IPCError("IPC JSON frame must decode to an object.")
    return obj


# ---------------------------------------------------------------------------
# Worker Config & Parent Client (Coalesced Batch Sampling + LoRA Hot-Swap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VllmWorkerConfig:
    """Configuration for the isolated colocated vLLM sampler subprocess."""

    model: str
    worker_mode: str = "vllm"
    gpu_memory_utilization: float = 0.45
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    max_lora_rank: int = 64
    max_loras: int = 4
    enable_lora: bool = True
    logprobs_mode: str = ALLOWED_LOGPROBS_MODE
    coalesce_window_ms: float = 5.0
    max_coalesced_batch: int = 32
    vocab_size: int = 64
    extra_engine_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.model or "").strip():
            raise ProtocolError("VllmWorkerConfig.model must be non-empty.")
        if self.worker_mode not in ("vllm", "mock"):
            raise ProtocolError(
                f"Unsupported worker_mode {self.worker_mode!r}; expected 'vllm' or 'mock'."
            )
        if self.logprobs_mode != ALLOWED_LOGPROBS_MODE:
            raise ProtocolError(
                f"vLLM IPC worker requires logprobs_mode={ALLOWED_LOGPROBS_MODE!r}, "
                f"got {self.logprobs_mode!r}."
            )
        if self.max_coalesced_batch < 1:
            raise ProtocolError("max_coalesced_batch must be >= 1.")
        if self.coalesce_window_ms < 0.0:
            raise ProtocolError("coalesce_window_ms must be >= 0.")
        validate_vllm_extra_engine_kwargs(self.extra_engine_kwargs)

    def to_init_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "worker_mode": self.worker_mode,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "tensor_parallel_size": self.tensor_parallel_size,
            "max_model_len": self.max_model_len,
            "max_lora_rank": self.max_lora_rank,
            "max_loras": self.max_loras,
            "enable_lora": self.enable_lora,
            "logprobs_mode": self.logprobs_mode,
            "vocab_size": self.vocab_size,
            "extra_engine_kwargs": dict(self.extra_engine_kwargs),
        }


@dataclass
class _PendingSample:
    prompts: list[list[int]]
    weights: str
    sampling_params: dict[str, Any]
    future: concurrent.futures.Future[list[dict[str, Any]]]


class VllmWorkerClient:
    """Parent-side handle managing the isolated vLLM subprocess over ``AF_UNIX`` ``socketpair``."""

    def __init__(
        self,
        config: VllmWorkerConfig,
        *,
        startup_timeout_s: float = 120.0,
        request_timeout_s: float = 120.0,
    ) -> None:
        self.config = config
        self._startup_timeout_s = float(startup_timeout_s)
        self._request_timeout_s = float(request_timeout_s)
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._ipc_lock = threading.Lock()
        self._req_id = 0
        self._next_lora_int_id = 1
        self._loaded_loras: dict[str, dict[str, Any]] = {}
        self._started = False
        self._closed = False
        self._dead = False
        self._coalesced_batches_sent = 0
        self._coalesced_requests_served = 0

        # Coalescing batcher state for concurrent sample-lane callers.
        self._queue_cond = threading.Condition()
        self._pending: list[_PendingSample] = []
        self._batcher_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return (
            self._started
            and not self._closed
            and not self._dead
            and self._proc is not None
            and self._proc.poll() is None
            and self._sock is not None
        )

    @property
    def coalescing_stats(self) -> dict[str, int]:
        return {
            "batches_sent": self._coalesced_batches_sent,
            "requests_served": self._coalesced_requests_served,
        }

    def start(self) -> dict[str, Any]:
        """Spawn the isolated worker subprocess with a private ``AF_UNIX`` ``socketpair``."""
        if self._started:
            return self.health()
        if not hasattr(socket, "AF_UNIX"):
            raise IPCError("AF_UNIX socketpair is not supported on this operating system.")

        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(child_sock.fileno(), True)
        cmd = [
            sys.executable,
            "-m",
            "actuator.trainer_api.vllm_ipc",
            "--fd",
            str(child_sock.fileno()),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                pass_fds=(child_sock.fileno(),),
                close_fds=True,
                stdin=subprocess.DEVNULL,
            )
        except Exception:
            parent_sock.close()
            child_sock.close()
            raise
        finally:
            child_sock.close()

        self._sock = parent_sock
        self._proc = proc
        self._started = True
        self._closed = False
        self._dead = False

        try:
            resp = self._rpc(
                {"op": "init", "config": self.config.to_init_dict()},
                timeout_s=self._startup_timeout_s,
            )
        except Exception:
            self.close()
            raise

        self._batcher_thread = threading.Thread(
            target=self._batcher_loop,
            name="actuator-vllm-ipc-batcher",
            daemon=True,
        )
        self._batcher_thread.start()
        return resp

    def _kill_dead_worker_locked(self, reason: str) -> None:
        """Immediately terminate a timed-out or desynced worker subprocess so no stale replies leak."""
        self._dead = True
        self._started = False
        self._closed = True

        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=3.0)
            except Exception:
                pass

        with self._queue_cond:
            pending_copy = list(self._pending)
            self._pending.clear()
            self._queue_cond.notify_all()
        for req in pending_copy:
            if not req.future.done():
                req.future.set_exception(IPCClosedError(reason))

    def _rpc(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        with self._ipc_lock:
            if self._closed or self._dead or self._sock is None:
                raise IPCClosedError("vLLM IPC worker is dead or closed.")
            self._req_id += 1
            req_id = self._req_id
            frame = dict(payload)
            frame["req_id"] = req_id
            eff_timeout = timeout_s if timeout_s is not None else self._request_timeout_s
            try:
                send_frame(self._sock, frame)
                reply = recv_frame(self._sock, timeout_s=eff_timeout)
            except (TimeoutError, socket.timeout) as exc:
                self._kill_dead_worker_locked(
                    f"vLLM IPC worker timed out on op={payload.get('op')!r} after {eff_timeout}s; killed."
                )
                raise IPCError(
                    f"vLLM IPC worker timed out on op={payload.get('op')!r} after {eff_timeout}s "
                    "and was terminated to prevent reply desync.",
                    facts={"op": payload.get("op"), "timeout_s": eff_timeout},
                ) from exc
            except (IPCClosedError, OSError) as exc:
                self._kill_dead_worker_locked(f"vLLM IPC connection lost: {exc}")
                raise IPCClosedError(
                    f"vLLM IPC worker connection failed on op={payload.get('op')!r}: {exc}",
                    facts={"op": payload.get("op")},
                ) from exc
            except IPCError:
                self._kill_dead_worker_locked(
                    f"vLLM IPC framing error on op={payload.get('op')!r}; worker killed."
                )
                raise

            if reply.get("req_id") != req_id:
                self._kill_dead_worker_locked(
                    f"IPC response req_id mismatch: expected {req_id}, got {reply.get('req_id')}."
                )
                raise IPCError(
                    f"IPC response req_id mismatch: expected {req_id}, got {reply.get('req_id')}."
                )
            if not reply.get("ok", False):
                err_msg = str(reply.get("error") or "vLLM IPC worker returned an error.")
                if reply.get("error_type") == "KeyError":
                    raise KeyError(err_msg)
                raise IPCError(
                    err_msg,
                    facts={"op": payload.get("op")},
                )
            return reply

    def health(self) -> dict[str, Any]:
        return self._rpc({"op": "health"})

    def load_lora(
        self,
        adapter_name: str,
        adapter_path: str | Path,
        *,
        lora_int_id: int | None = None,
    ) -> dict[str, Any]:
        """Hot-swap or register a LoRA adapter directory in the isolated worker."""
        resolved = str(Path(adapter_path).expanduser().resolve())
        if lora_int_id is None:
            assigned_id = self._next_lora_int_id
            self._next_lora_int_id += 1
        else:
            assigned_id = int(lora_int_id)
        reply = self._rpc(
            {
                "op": "load_lora",
                "adapter_name": str(adapter_name),
                "adapter_path": resolved,
                "lora_int_id": assigned_id,
            }
        )
        self._loaded_loras[str(adapter_name)] = {
            "adapter_path": resolved,
            "lora_int_id": assigned_id,
        }
        return reply

    def unload_lora(self, adapter_name: str) -> dict[str, Any]:
        reply = self._rpc({"op": "unload_lora", "adapter_name": str(adapter_name)})
        self._loaded_loras.pop(str(adapter_name), None)
        return reply

    def sample(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        weights: str = "current",
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        n: int = 1,
        stop_token_ids: Sequence[int] = (),
        seed: int | None = None,
        return_logprobs: bool = True,
        logprobs_mode: str = ALLOWED_LOGPROBS_MODE,
    ) -> list[dict[str, Any]]:
        """Submit a sample request to the coalescing batcher and wait for its completions."""
        if logprobs_mode != ALLOWED_LOGPROBS_MODE:
            raise ProtocolError(
                f"logprobs_mode must be {ALLOWED_LOGPROBS_MODE!r}, got {logprobs_mode!r}."
            )
        if not self.is_running:
            raise IPCClosedError("vLLM IPC worker is not running.")
        fut: concurrent.futures.Future[list[dict[str, Any]]] = concurrent.futures.Future()
        item = _PendingSample(
            prompts=[[int(t) for t in p] for p in prompts],
            weights=str(weights),
            sampling_params={
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "n": int(n),
                "stop_token_ids": [int(t) for t in stop_token_ids],
                "seed": seed,
                "return_logprobs": bool(return_logprobs),
                "logprobs_mode": ALLOWED_LOGPROBS_MODE,
            },
            future=fut,
        )
        with self._queue_cond:
            if self._closed or self._dead:
                raise IPCClosedError("vLLM IPC worker is dead or closing.")
            self._pending.append(item)
            self._queue_cond.notify()
        try:
            # Give the batcher thread's _rpc() socket timeout a small grace margin to fire
            # first and kill the worker cleanly under _ipc_lock.
            return fut.result(timeout=self._request_timeout_s + 2.0)
        except concurrent.futures.TimeoutError as exc:
            self._kill_dead_worker_locked(
                f"vLLM IPC sample timed out after {self._request_timeout_s}s; worker killed."
            )
            raise IPCError(
                f"vLLM IPC sample timed out after {self._request_timeout_s}s and worker was killed.",
                facts={"op": "sample_batch", "timeout_s": self._request_timeout_s},
            ) from exc

    def _batcher_loop(self) -> None:
        window_s = self.config.coalesce_window_ms / 1000.0
        max_batch = self.config.max_coalesced_batch
        while True:
            with self._queue_cond:
                while not self._pending and not self._closed:
                    self._queue_cond.wait()
                if self._closed and not self._pending:
                    return
                if window_s > 0.0 and len(self._pending) < max_batch and not self._closed:
                    deadline = time.monotonic() + window_s
                    while len(self._pending) < max_batch and not self._closed:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._queue_cond.wait(timeout=rem)
                batch = self._pending[:max_batch]
                del self._pending[:max_batch]

            # Group by (weights, canonical sampling_params) so compatible concurrent requests
            # coalesce into a single IPC sample_batch frame.
            groups: dict[tuple[str, str], list[_PendingSample]] = {}
            for req in batch:
                key = (
                    req.weights,
                    json.dumps(req.sampling_params, sort_keys=True, separators=(",", ":")),
                )
                groups.setdefault(key, []).append(req)

            for (weights, _), group_items in groups.items():
                flat_prompts: list[list[int]] = []
                slices: list[tuple[int, int]] = []
                for req in group_items:
                    start = len(flat_prompts)
                    flat_prompts.extend(req.prompts)
                    slices.append((start, len(flat_prompts)))
                n_per_prompt = int(group_items[0].sampling_params["n"])
                try:
                    reply = self._rpc(
                        {
                            "op": "sample_batch",
                            "weights": weights,
                            "prompts": flat_prompts,
                            "sampling_params": group_items[0].sampling_params,
                        }
                    )
                    self._coalesced_batches_sent += 1
                    self._coalesced_requests_served += len(group_items)
                    completions = reply.get("completions", [])
                    for req, (start, end) in zip(group_items, slices):
                        c_start = start * n_per_prompt
                        c_end = end * n_per_prompt
                        req.future.set_result(completions[c_start:c_end])
                except Exception as exc:
                    for req in group_items:
                        if not req.future.done():
                            req.future.set_exception(exc)

    def close(self) -> None:
        """Gracefully shut down the isolated worker process and close the socketpair."""
        if self._closed:
            if self._batcher_thread is not None and self._batcher_thread.is_alive():
                self._batcher_thread.join(timeout=2.0)
            return
        with self._queue_cond:
            self._closed = True
            pending_copy = list(self._pending)
            self._pending.clear()
            self._queue_cond.notify_all()
        for req in pending_copy:
            if not req.future.done():
                req.future.set_exception(IPCClosedError("vLLM IPC worker closed."))

        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                with self._ipc_lock:
                    send_frame(sock, {"op": "shutdown", "req_id": 0})
                    try:
                        recv_frame(sock, timeout_s=2.0)
                    except Exception:
                        pass
            except Exception:
                pass
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)

        if self._batcher_thread is not None and self._batcher_thread.is_alive():
            self._batcher_thread.join(timeout=2.0)
        self._started = False

    def __enter__(self) -> VllmWorkerClient:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Subprocess Worker Runtime (Real vLLM + Pure-Python Mock Mode)
# ---------------------------------------------------------------------------


class _MockSamplerBackend:
    """Deterministic pure-Python sampler backend for isolated subprocess IPC testing."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.model = str(config.get("model", "mock"))
        self.vocab_size = max(8, int(config.get("vocab_size", 64)))
        self.loras: dict[str, dict[str, Any]] = {}

    def load_lora(self, name: str, path: str, lora_int_id: int) -> None:
        # Hash adapter file contents if present so hot-swapped weights visibly change logits.
        digest = hashlib.sha256(f"{name}:{lora_int_id}:{path}".encode()).hexdigest()
        p = Path(path)
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.is_file())
            h = hashlib.sha256()
            for f in files:
                h.update(f.name.encode("utf-8"))
                h.update(f.read_bytes()[:4096])
            digest = h.hexdigest()
        elif p.is_file():
            digest = hashlib.sha256(p.read_bytes()[:4096]).hexdigest()
        bias = int(digest[:8], 16) % self.vocab_size
        self.loras[name] = {
            "adapter_path": path,
            "lora_int_id": lora_int_id,
            "digest": digest,
            "bias": bias,
        }

    def unload_lora(self, name: str) -> None:
        self.loras.pop(name, None)

    def sample_batch(
        self,
        prompts: list[list[int]],
        *,
        weights: str,
        sampling_params: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        max_tokens = max(1, int(sampling_params.get("max_tokens", 16)))
        temperature = float(sampling_params.get("temperature", 1.0))
        top_p = float(sampling_params.get("top_p", 1.0))
        top_k = int(sampling_params.get("top_k", -1))
        n = max(1, int(sampling_params.get("n", 1)))
        stop_ids = set(int(t) for t in sampling_params.get("stop_token_ids", ()))
        seed = sampling_params.get("seed")
        return_logprobs = bool(sampling_params.get("return_logprobs", True))

        if weights == "base":
            bias = 0
            version_tag = "base"
        else:
            lora_info = self.loras.get(weights)
            if lora_info is None:
                raise KeyError(
                    f"Requested adapter {weights!r} is not loaded in vLLM worker "
                    f"(loaded: {sorted(self.loras)})."
                )
            bias = lora_info["bias"]
            version_tag = f"{weights}#lora_id={lora_info['lora_int_id']}"

        out: list[dict[str, Any]] = []
        for p_idx, prompt in enumerate(prompts):
            for sample_idx in range(n):
                rng_seed = (
                    (int(seed) + p_idx * 997 + sample_idx * 31)
                    if seed is not None
                    else (p_idx * 997 + sample_idx * 31 + bias + len(prompt))
                )
                rng = random.Random(rng_seed)
                gen_tokens: list[int] = []
                gen_lps: list[float] = []
                finish = "length"
                prev = prompt[-1] if prompt else 0
                for step in range(max_tokens):
                    logits = [
                        math.sin(0.37 * ((prev + v + bias + step) % self.vocab_size))
                        + (0.8 if v == (prev + 1 + bias) % self.vocab_size else 0.0)
                        for v in range(self.vocab_size)
                    ]
                    if temperature <= 0.0:
                        chosen = max(range(self.vocab_size), key=lambda idx: logits[idx])
                        max_l = max(logits)
                        exps = [math.exp(x - max_l) for x in logits]
                        z = sum(exps)
                        lp = (logits[chosen] - max_l) - math.log(z)
                    else:
                        scaled = [x / temperature for x in logits]
                        # Apply top_k / top_p processing to match processed_logprobs semantics.
                        order = sorted(range(self.vocab_size), key=lambda i: scaled[i], reverse=True)
                        if top_k > 0:
                            order = order[: min(top_k, self.vocab_size)]
                        max_s = scaled[order[0]]
                        exps_ord = [math.exp(scaled[i] - max_s) for i in order]
                        z_ord = sum(exps_ord)
                        probs_ord = [e / z_ord for e in exps_ord]
                        if top_p < 1.0:
                            cum = 0.0
                            kept_idx = []
                            kept_p = []
                            for idx_v, p_v in zip(order, probs_ord):
                                kept_idx.append(idx_v)
                                kept_p.append(p_v)
                                cum += p_v
                                if cum >= top_p:
                                    break
                            order = kept_idx
                            norm_p = sum(kept_p)
                            probs_ord = [p_v / norm_p for p_v in kept_p]
                        u = rng.random()
                        acc = 0.0
                        chosen = order[-1]
                        chosen_p = probs_ord[-1]
                        for idx_v, p_v in zip(order, probs_ord):
                            acc += p_v
                            if u <= acc:
                                chosen = idx_v
                                chosen_p = p_v
                                break
                        lp = math.log(max(chosen_p, 1e-30))
                    gen_tokens.append(int(chosen))
                    gen_lps.append(float(lp))
                    prev = chosen
                    if chosen in stop_ids:
                        finish = "stop"
                        break
                out.append(
                    {
                        "prompt_token_ids": list(prompt),
                        "token_ids": gen_tokens,
                        "logprobs": gen_lps if return_logprobs else None,
                        "finish_reason": finish,
                        "weights_version": version_tag,
                    }
                )
        return out


class _RealVllmSamplerBackend:
    """Lazy-imported real vLLM backend with ``logprobs_mode='processed_logprobs'`` and LoRA."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        from vllm import LLM

        self.model = str(config["model"])
        extra = validate_vllm_extra_engine_kwargs(config.get("extra_engine_kwargs") or {})
        llm_kwargs: dict[str, Any] = {
            "model": self.model,
            "gpu_memory_utilization": float(config.get("gpu_memory_utilization", 0.45)),
            "tensor_parallel_size": int(config.get("tensor_parallel_size", 1)),
            "max_model_len": int(config.get("max_model_len", 4096)),
            "enable_lora": bool(config.get("enable_lora", True)),
            "max_lora_rank": int(config.get("max_lora_rank", 64)),
            "max_loras": int(config.get("max_loras", 4)),
            "logprobs_mode": ALLOWED_LOGPROBS_MODE,
        }
        llm_kwargs.update(extra)
        # Never allow extra kwargs to alter model or logprobs_mode.
        llm_kwargs["model"] = self.model
        llm_kwargs["logprobs_mode"] = ALLOWED_LOGPROBS_MODE
        self.llm = LLM(**llm_kwargs)
        self.loras: dict[str, tuple[int, str]] = {}

    def load_lora(self, name: str, path: str, lora_int_id: int) -> None:
        self.loras[name] = (int(lora_int_id), str(path))

    def unload_lora(self, name: str) -> None:
        self.loras.pop(name, None)

    def sample_batch(
        self,
        prompts: list[list[int]],
        *,
        weights: str,
        sampling_params: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        sp = SamplingParams(
            max_tokens=int(sampling_params.get("max_tokens", 128)),
            temperature=float(sampling_params.get("temperature", 1.0)),
            top_p=float(sampling_params.get("top_p", 1.0)),
            top_k=int(sampling_params.get("top_k", -1)),
            n=int(sampling_params.get("n", 1)),
            stop_token_ids=list(sampling_params.get("stop_token_ids", ())) or None,
            seed=sampling_params.get("seed"),
            logprobs=1 if sampling_params.get("return_logprobs", True) else None,
        )
        lora_req = None
        if weights == "base":
            version_tag = "base"
        elif weights in self.loras:
            lid, lpath = self.loras[weights]
            lora_req = LoRARequest(lora_name=weights, lora_int_id=lid, lora_path=lpath)
            version_tag = f"{weights}#lora_id={lid}"
        else:
            raise KeyError(
                f"Requested adapter {weights!r} is not loaded in vLLM worker "
                f"(loaded: {sorted(self.loras)})."
            )

        vllm_prompts = [{"prompt_token_ids": list(p)} for p in prompts]
        outputs = self.llm.generate(vllm_prompts, sampling_params=sp, lora_request=lora_req)
        results: list[dict[str, Any]] = []
        return_lps = bool(sampling_params.get("return_logprobs", True))
        for prompt_ids, req_out in zip(prompts, outputs):
            for seq_out in req_out.outputs:
                toks = [int(t) for t in seq_out.token_ids]
                lps: list[float] | None = None
                if return_lps:
                    raw_lps = seq_out.logprobs
                    if raw_lps is None or len(raw_lps) != len(toks):
                        raise IPCError(
                            f"vLLM returned {0 if raw_lps is None else len(raw_lps)} logprob "
                            f"entries for {len(toks)} generated tokens.",
                            facts={
                                "num_tokens": len(toks),
                                "num_logprobs": 0 if raw_lps is None else len(raw_lps),
                            },
                        )
                    lps = []
                    for step_idx, (tok, step_dict) in enumerate(zip(toks, raw_lps)):
                        if not isinstance(step_dict, Mapping) or tok not in step_dict:
                            raise IPCError(
                                f"vLLM response missing logprob for sampled token {tok} at step {step_idx}.",
                                facts={"token_id": tok, "step": step_idx},
                            )
                        entry = step_dict[tok]
                        lp_val = float(getattr(entry, "logprob", entry))
                        if not math.isfinite(lp_val):
                            raise IPCError(
                                f"vLLM returned non-finite logprob {lp_val!r} for token {tok} at step {step_idx}.",
                                facts={"token_id": tok, "step": step_idx},
                            )
                        lps.append(lp_val)
                results.append(
                    {
                        "prompt_token_ids": list(prompt_ids),
                        "token_ids": toks,
                        "logprobs": lps,
                        "finish_reason": str(seq_out.finish_reason or "length"),
                        "weights_version": version_tag,
                    }
                )
        return results


def _serve_worker_fd(fd: int) -> int:
    sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(fd)
    backend: Any = None
    try:
        while True:
            try:
                req = recv_frame(sock)
            except IPCClosedError:
                return 0
            req_id = req.get("req_id", 0)
            op = req.get("op")
            try:
                if op == "init":
                    cfg = req.get("config") or {}
                    mode = str(cfg.get("worker_mode", "vllm"))
                    if cfg.get("logprobs_mode") != ALLOWED_LOGPROBS_MODE:
                        raise ProtocolError(
                            f"Worker requires logprobs_mode={ALLOWED_LOGPROBS_MODE!r}."
                        )
                    backend = (
                        _MockSamplerBackend(cfg)
                        if mode == "mock"
                        else _RealVllmSamplerBackend(cfg)
                    )
                    send_frame(
                        sock,
                        {
                            "req_id": req_id,
                            "ok": True,
                            "worker_mode": mode,
                            "logprobs_mode": ALLOWED_LOGPROBS_MODE,
                            "pid": os.getpid(),
                        },
                    )
                elif op == "health":
                    send_frame(
                        sock,
                        {
                            "req_id": req_id,
                            "ok": True,
                            "ready": backend is not None,
                            "loaded_loras": sorted(backend.loras.keys()) if backend else [],
                            "pid": os.getpid(),
                        },
                    )
                elif op == "load_lora":
                    if backend is None:
                        raise IPCError("Worker not initialized.")
                    backend.load_lora(
                        str(req["adapter_name"]),
                        str(req["adapter_path"]),
                        int(req["lora_int_id"]),
                    )
                    send_frame(
                        sock,
                        {
                            "req_id": req_id,
                            "ok": True,
                            "adapter_name": str(req["adapter_name"]),
                            "lora_int_id": int(req["lora_int_id"]),
                        },
                    )
                elif op == "unload_lora":
                    if backend is None:
                        raise IPCError("Worker not initialized.")
                    backend.unload_lora(str(req["adapter_name"]))
                    send_frame(sock, {"req_id": req_id, "ok": True})
                elif op == "sample_batch":
                    if backend is None:
                        raise IPCError("Worker not initialized.")
                    sp = req.get("sampling_params") or {}
                    if sp.get("logprobs_mode", ALLOWED_LOGPROBS_MODE) != ALLOWED_LOGPROBS_MODE:
                        raise ProtocolError(
                            f"sample_batch requires logprobs_mode={ALLOWED_LOGPROBS_MODE!r}."
                        )
                    completions = backend.sample_batch(
                        req.get("prompts", []),
                        weights=str(req.get("weights", "current")),
                        sampling_params=sp,
                    )
                    send_frame(
                        sock,
                        {
                            "req_id": req_id,
                            "ok": True,
                            "completions": completions,
                        },
                    )
                elif op == "shutdown":
                    send_frame(sock, {"req_id": req_id, "ok": True, "shutdown": True})
                    return 0
                else:
                    raise IPCError(f"Unknown IPC op {op!r}.")
            except Exception as exc:
                send_frame(
                    sock,
                    {
                        "req_id": req_id,
                        "ok": False,
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                )
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _worker_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Actuator isolated vLLM IPC worker")
    parser.add_argument("--fd", type=int, required=True, help="Inherited AF_UNIX socketpair fd")
    args = parser.parse_args(list(argv) if argv is not None else None)
    return _serve_worker_fd(args.fd)


if __name__ == "__main__":
    raise SystemExit(_worker_main())
