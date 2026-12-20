"""Zero-dependency stdlib HTTP Python SDK for Actuator's two-lane Trainer API.

Exposes :class:`TrainerApiClient`, :class:`TrainerHandle`, and :class:`TrainerApiError`.

Client-side ``CustomLoss`` contract (:meth:`TrainerHandle.custom_loss_step`):
- Calls ``forward(..., return_logprobs=True)`` to obtain per-token log-probabilities.
- Computes ``(loss, dL/dlogp)`` strictly on the client side using :class:`CustomLoss` or a
  user callable — NEVER transmits or executes client code on the server.
- Sends ``dL/dlogp`` as ``linear_coeffs`` via ``forward_backward(..., loss="linear")`` so the
  GPU worker performs exact chain-rule backpropagation through the LoRA model.
"""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.trainer_api.losses import CustomLoss
from actuator.trainer_api.protocol import (
    ALLOWED_LOGPROBS_MODE,
    Datum,
    TurnContinuation,
    decode_tensor_1d,
    encode_tensor,
)

__all__ = [
    "TrainerApiClient",
    "TrainerApiError",
    "TrainerHandle",
]


class TrainerApiError(ActuatorRefusal):
    """Structured HTTP error returned by a Trainer API server."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_code: str = "refused",
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code=error_code if error_code in ("out_of_memory", "runtime_failed", "refused") else "refused",
            facts={"status_code": status_code, "error_code": error_code, **(dict(payload or {}))},
        )
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.payload = dict(payload or {})


def _normalize_datum_dict(item: Datum | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(item, Datum):
        return item.to_dict()
    return Datum.from_dict(item).to_dict()


class TrainerApiClient:
    """Stdlib HTTP client for Actuator's interactive two-lane Trainer API."""

    def __init__(
        self,
        base_url: str,
        *,
        api_token: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        cleaned = str(base_url or "").strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        self.base_url = cleaned
        self._api_token = str(api_token).strip() if api_token else None
        self.timeout_s = float(timeout_s)
        self._handles_lock = threading.Lock()
        self._open_handles: list[TrainerHandle] = []

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Execute an HTTP JSON request and return ``(status, body_dict, response_headers)``."""
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._api_token:
            headers["Authorization"] = f"Bearer {self._api_token}"
        data: bytes | None = None
        upper_method = method.upper()
        if payload is not None:
            data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif upper_method in ("POST", "PUT", "PATCH"):
            data = b"{}"
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=upper_method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status = int(resp.status)
                raw = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = json.loads(raw.decode("utf-8")) if raw else {}
                return status, body, resp_headers
        except urllib.error.HTTPError as exc:
            raw_err = exc.read()
            try:
                err_body = json.loads(raw_err.decode("utf-8")) if raw_err else {}
            except ValueError:
                err_body = {"message": raw_err.decode("utf-8", errors="replace")}
            msg = str(err_body.get("message") or err_body.get("error") or f"HTTP {exc.code}")
            raise TrainerApiError(
                msg,
                status_code=int(exc.code),
                error_code=str(err_body.get("error") or "http_error"),
                payload=err_body,
            ) from exc
        except urllib.error.URLError as exc:
            raise TrainerApiError(
                f"Failed to connect to Trainer API at {self.base_url}: {exc.reason}",
                status_code=503,
                error_code="service_unavailable",
            ) from exc

    def health(self) -> dict[str, Any]:
        _, body, _ = self.request_json("GET", "/healthz")
        return body

    def list_sessions(self) -> list[dict[str, Any]]:
        _, body, _ = self.request_json("GET", "/v1/sessions")
        return list(body.get("sessions", []))

    def get_session(self, session_id: str) -> dict[str, Any]:
        _, body, _ = self.request_json("GET", f"/v1/sessions/{session_id}")
        return body

    def close_session(self, session_id: str) -> dict[str, Any]:
        _, body, _ = self.request_json("DELETE", f"/v1/sessions/{session_id}")
        return body

    def create_session(
        self,
        model: str,
        *,
        backend: str | None = None,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        target_modules: Sequence[str] | None = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        seed: int = 42,
        vocab_size: int = 64,
        max_cost_usd: float | None = None,
        gpu_hourly_usd: float | None = None,
        max_snapshots: int | None = None,
        vllm_enabled: bool = False,
        vllm_config: Mapping[str, Any] | None = None,
    ) -> TrainerHandle:
        payload: dict[str, Any] = {
            "model": model,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "seed": seed,
            "vocab_size": vocab_size,
            "vllm_enabled": vllm_enabled,
        }
        if backend is not None:
            payload["backend"] = backend
        if target_modules is not None:
            payload["target_modules"] = list(target_modules)
        if max_cost_usd is not None:
            payload["max_cost_usd"] = max_cost_usd
        if gpu_hourly_usd is not None:
            payload["gpu_hourly_usd"] = gpu_hourly_usd
        if max_snapshots is not None:
            payload["max_snapshots"] = max_snapshots
        if vllm_config is not None:
            payload["vllm_config"] = dict(vllm_config)
        _, body, _ = self.request_json("POST", "/v1/sessions", payload)
        handle = TrainerHandle(self, session_id=str(body["session_id"]), initial_status=body)
        with self._handles_lock:
            self._open_handles.append(handle)
        return handle

    def close(self) -> None:
        with self._handles_lock:
            handles = list(self._open_handles)
            self._open_handles.clear()
        for handle in handles:
            try:
                handle.close()
            except Exception:
                pass

    def __enter__(self) -> TrainerApiClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class TrainerHandle:
    """Session-scoped handle tracking monotonic train-lane ``seq`` and cleaning up on exit."""

    def __init__(
        self,
        client: TrainerApiClient,
        *,
        session_id: str,
        initial_status: Mapping[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.session_id = str(session_id)
        self.initial_status = dict(initial_status or {})
        self._seq_lock = threading.Lock()
        self._seq = int(self.initial_status.get("last_seq", 0))
        self._closed = False

    @property
    def last_seq(self) -> int:
        with self._seq_lock:
            return self._seq

    def _allocate_seq(self, explicit_seq: int | None) -> tuple[int, bool]:
        """Return ``(seq_to_send, should_advance_on_success)``."""
        with self._seq_lock:
            if explicit_seq is not None:
                return int(explicit_seq), False
            return self._seq + 1, True

    def _commit_seq(self, seq: int) -> None:
        with self._seq_lock:
            if seq > self._seq:
                self._seq = seq

    def status(self) -> dict[str, Any]:
        return self.client.get_session(self.session_id)

    def forward_backward(
        self,
        data: Sequence[Datum | Mapping[str, Any]],
        *,
        loss: str = "cross_entropy",
        loss_config: Mapping[str, Any] | None = None,
        weights: str = "current",
        return_logprobs: bool = False,
        micro_batch_size: int | None = None,
        accum_scale: float = 1.0,
        seq: int | None = None,
    ) -> dict[str, Any]:
        use_seq, auto_advance = self._allocate_seq(seq)
        payload: dict[str, Any] = {
            "seq": use_seq,
            "data": [_normalize_datum_dict(d) for d in data],
            "loss": loss,
            "weights": weights,
            "return_logprobs": return_logprobs,
            "accum_scale": accum_scale,
        }
        if loss_config:
            payload["loss_config"] = dict(loss_config)
        if micro_batch_size is not None:
            payload["micro_batch_size"] = micro_batch_size
        _, body, headers = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/forward_backward", payload
        )
        if auto_advance:
            self._commit_seq(use_seq)
        if headers.get("x-idempotent-replay") == "true":
            body = {**body, "_idempotent_replay": True}
        return body

    def forward(
        self,
        data: Sequence[Datum | Mapping[str, Any]],
        *,
        loss: str | None = None,
        loss_config: Mapping[str, Any] | None = None,
        weights: str = "current",
        return_logprobs: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "data": [_normalize_datum_dict(d) for d in data],
            "weights": weights,
            "return_logprobs": return_logprobs,
        }
        if loss is not None:
            payload["loss"] = loss
        if loss_config:
            payload["loss_config"] = dict(loss_config)
        _, body, _ = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/forward", payload
        )
        return body

    def optim_step(
        self,
        *,
        learning_rate: float | None = None,
        max_grad_norm: float | None = None,
        weight_decay: float | None = None,
        zero_grad: bool = True,
        seq: int | None = None,
    ) -> dict[str, Any]:
        use_seq, auto_advance = self._allocate_seq(seq)
        payload: dict[str, Any] = {"seq": use_seq, "zero_grad": zero_grad}
        if learning_rate is not None:
            payload["learning_rate"] = learning_rate
        if max_grad_norm is not None:
            payload["max_grad_norm"] = max_grad_norm
        if weight_decay is not None:
            payload["weight_decay"] = weight_decay
        _, body, headers = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/optim_step", payload
        )
        if auto_advance:
            self._commit_seq(use_seq)
        if headers.get("x-idempotent-replay") == "true":
            body = {**body, "_idempotent_replay": True}
        return body

    def sample(
        self,
        prompts: Sequence[Sequence[int]] | None = None,
        *,
        continue_from: Sequence[TurnContinuation | Mapping[str, Any]] | None = None,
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
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "weights": weights,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "n": n,
            "stop_token_ids": [int(t) for t in stop_token_ids],
            "return_logprobs": return_logprobs,
            "logprobs_mode": logprobs_mode,
        }
        if prompts is not None:
            payload["prompts"] = [[int(t) for t in p] for p in prompts]
        if continue_from is not None:
            payload["continue_from"] = [
                c.to_dict() if isinstance(c, TurnContinuation) else dict(c)
                for c in continue_from
            ]
        if seed is not None:
            payload["seed"] = seed
        _, body, _ = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/sample", payload
        )
        return body

    def snapshot(
        self,
        *,
        name: str | None = None,
        sync_sampler: bool = True,
        seq: int | None = None,
    ) -> dict[str, Any]:
        use_seq, auto_advance = self._allocate_seq(seq)
        payload: dict[str, Any] = {"seq": use_seq, "sync_sampler": sync_sampler}
        if name is not None:
            payload["name"] = name
        _, body, headers = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/snapshot", payload
        )
        if auto_advance:
            self._commit_seq(use_seq)
        if headers.get("x-idempotent-replay") == "true":
            body = {**body, "_idempotent_replay": True}
        return body

    def save_state(
        self,
        path: str,
        *,
        include_optimizer: bool = True,
        seq: int | None = None,
    ) -> dict[str, Any]:
        use_seq, auto_advance = self._allocate_seq(seq)
        payload: dict[str, Any] = {
            "seq": use_seq,
            "path": str(path),
            "include_optimizer": include_optimizer,
        }
        _, body, headers = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/save_state", payload
        )
        if auto_advance:
            self._commit_seq(use_seq)
        if headers.get("x-idempotent-replay") == "true":
            body = {**body, "_idempotent_replay": True}
        return body

    def export(
        self,
        path: str,
        *,
        format: str = "adapter",
        seq: int | None = None,
    ) -> dict[str, Any]:
        use_seq, auto_advance = self._allocate_seq(seq)
        payload: dict[str, Any] = {
            "seq": use_seq,
            "path": str(path),
            "format": format,
        }
        _, body, headers = self.client.request_json(
            "POST", f"/v1/sessions/{self.session_id}/export", payload
        )
        if auto_advance:
            self._commit_seq(use_seq)
        if headers.get("x-idempotent-replay") == "true":
            body = {**body, "_idempotent_replay": True}
        return body

    def custom_loss_step(
        self,
        data: Sequence[Datum | Mapping[str, Any]],
        loss_fn: CustomLoss
        | Callable[[list[list[float]], Sequence[Datum]], tuple[float, list[list[float]]]],
        *,
        micro_batch_size: int | None = None,
        accum_scale: float = 1.0,
        seq: int | None = None,
    ) -> dict[str, Any]:
        """Compute ``dL/dlogp`` strictly on the client and backprop via ``loss='linear'``.

        Untrusted client loss code runs exclusively in the client process; only numeric
        ``linear_coeffs`` tensors cross the wire to the server.
        """
        parsed_data = [
            d if isinstance(d, Datum) else Datum.from_dict(d) for d in data
        ]
        fwd = self.forward(parsed_data, weights="current", return_logprobs=True)
        raw_lps = fwd.get("logprobs") or []
        lps_per_seq = [
            decode_tensor_1d(wt, expected_len=d.scored_len)
            for wt, d in zip(raw_lps, parsed_data)
        ]

        custom = loss_fn if isinstance(loss_fn, CustomLoss) else CustomLoss(fn=loss_fn)
        custom_loss_val, grad_logprobs = custom.value_and_grad(lps_per_seq, parsed_data)

        linear_data: list[Datum] = []
        coeff_sq = 0.0
        for d, g_row in zip(parsed_data, grad_logprobs):
            coeff_sq += sum(x * x for x in g_row)
            linear_data.append(
                Datum(
                    tokens=d.tokens,
                    target_tokens=d.target_tokens,
                    linear_coeffs=encode_tensor(g_row, dtype="float32"),
                    metadata=d.metadata,
                )
            )

        fb = self.forward_backward(
            linear_data,
            loss="linear",
            weights="current",
            return_logprobs=False,
            micro_batch_size=micro_batch_size,
            accum_scale=accum_scale,
            seq=seq,
        )
        return {
            **fb,
            "custom_loss": custom_loss_val,
            "client_grad_logprobs_l2_norm": math.sqrt(coeff_sq),
        }

    def close(self) -> dict[str, Any]:
        if self._closed:
            return {"session_id": self.session_id, "closed": True}
        self._closed = True
        return self.client.close_session(self.session_id)

    def __enter__(self) -> TrainerHandle:
        return self

    def __exit__(self, *_: Any) -> None:
        try:
            self.close()
        except Exception:
            pass
