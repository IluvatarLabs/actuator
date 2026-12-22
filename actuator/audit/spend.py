"""Zero-dependency spend meter and hard ``--max-cost-usd`` enforcement.

Pure Python standard library (zero PyTorch or third-party dependencies). Tracks API token
spend and optional GPU compute spend with thread-safe two-phase reservation so concurrent
paid calls cannot race past ``max_cost_usd``.

Fail-closed pricing invariant:
- Never fabricate model or cloud GPU prices.
- When ``max_cost_usd`` is set and a paid model or GPU has no known rate in the explicit
  pricing table or user-supplied overrides, :class:`UnknownPriceError` is raised before any
  paid call executes.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import threading
import time
import urllib.parse
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None

from actuator.errors import ActuatorRefusal

__all__ = [
    "DEFAULT_PRICE_TABLE",
    "SPEND_LEDGER_PATH_ENV",
    "SPEND_SCHEMA",
    "ModelPrice",
    "SpendError",
    "SpendLedger",
    "SpendLimitExceededError",
    "SpendReservation",
    "UnknownPriceError",
    "active_spend_ledger",
    "is_local_endpoint",
    "spend_scope",
    "use_spend_ledger",
]

SPEND_SCHEMA = "actuator.spend/v1"
SPEND_LEDGER_PATH_ENV = "ACTUATOR_SPEND_LEDGER_PATH"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
_LOCAL_PREFIXES = ("ollama/", "ollama:", "vllm/", "vllm://", "local:", "local/", "cli:")
_PROVIDER_PREFIXES = (
    "judge:group:",
    "judge:",
    "openai/",
    "anthropic/",
    "openrouter/",
    "google/",
    "gemini/",
)


@dataclass(frozen=True)
class ModelPrice:
    """Published per-million-token USD pricing for a model."""

    input_per_1m_usd: float
    output_per_1m_usd: float

    def __post_init__(self) -> None:
        for field_name, val in (
            ("input_per_1m_usd", self.input_per_1m_usd),
            ("output_per_1m_usd", self.output_per_1m_usd),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{field_name} must be a non-negative finite number, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{field_name} must be a non-negative finite number, got {val!r}")

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            max(0, int(input_tokens)) * float(self.input_per_1m_usd) / 1_000_000.0
            + max(0, int(output_tokens)) * float(self.output_per_1m_usd) / 1_000_000.0
        )


DEFAULT_PRICE_TABLE: dict[str, ModelPrice] = {
    # OpenAI models (USD per 1M input / output tokens)
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    "gpt-4.1": ModelPrice(2.00, 8.00),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40),
    "o3-mini": ModelPrice(1.10, 4.40),
    "o4-mini": ModelPrice(1.10, 4.40),
    # Anthropic models
    "claude-3-5-sonnet": ModelPrice(3.00, 15.00),
    "claude-3-5-sonnet-latest": ModelPrice(3.00, 15.00),
    "claude-3-5-haiku": ModelPrice(0.80, 4.00),
    "claude-3-5-haiku-latest": ModelPrice(0.80, 4.00),
    "claude-3-7-sonnet": ModelPrice(3.00, 15.00),
    "claude-sonnet-4": ModelPrice(3.00, 15.00),
    "claude-opus-4": ModelPrice(15.00, 75.00),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00),
    # Google Gemini models
    "gemini-2.5-pro": ModelPrice(1.25, 10.00),
    "gemini-2.5-flash": ModelPrice(0.30, 2.50),
    "gemini-2.0-flash": ModelPrice(0.10, 0.40),
}


class SpendError(ActuatorRefusal):
    """Base refusal for spend accounting and budget enforcement."""


class SpendLimitExceededError(SpendError):
    """Raised before or when a run would exceed its configured ``max_cost_usd`` cap."""

    def __init__(
        self,
        message: str,
        *,
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code="spend_limit_exceeded", facts=facts)


class UnknownPriceError(SpendError):
    """Raised when ``max_cost_usd`` is active and a paid model or GPU has no declared rate."""

    def __init__(
        self,
        message: str,
        *,
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code="unknown_price", facts=facts)


@dataclass(frozen=True)
class SpendReservation:
    """Handle for an atomic pre-call spend reservation on a :class:`SpendLedger`."""

    reservation_id: int
    model_key: str
    reserved_usd: float
    price: ModelPrice | None
    gpu_hourly_usd: float | None
    is_local: bool


def is_local_endpoint(provider_or_model: str, *, base_url: str | None = None) -> bool:
    """Return True when ``provider_or_model`` or ``base_url`` targets a free local endpoint."""
    raw = str(provider_or_model or "").strip().lower()
    if raw in ("local", "localhost", "127.0.0.1", "::1"):
        return True
    if raw.startswith(_LOCAL_PREFIXES):
        return True
    if "@http://" in raw or "@https://" in raw:
        _, endpoint = raw.rsplit("@", 1)
        host = (urllib.parse.urlparse(endpoint).hostname or "").strip().lower()
        if host in _LOOPBACK_HOSTS:
            return True
    if base_url:
        host = (urllib.parse.urlparse(str(base_url).strip()).hostname or "").strip().lower()
        if host in _LOOPBACK_HOSTS:
            return True
    return False


def _normalize_model_key(provider_or_model: str) -> str:
    text = str(provider_or_model or "").strip()
    if "?" in text:
        text = text.split("?", 1)[0].strip()
    if "@http://" in text or "@https://" in text:
        text = text.rsplit("@", 1)[0].strip()
    lower = text.lower()
    changed = True
    while changed:
        changed = False
        for prefix in _PROVIDER_PREFIXES:
            if lower.startswith(prefix):
                lower = lower[len(prefix) :].strip()
                changed = True
    return lower


def _coerce_non_negative_opt(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return fval


def _coerce_price_entry(raw: Any, key: str) -> ModelPrice:
    if isinstance(raw, ModelPrice):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return ModelPrice(float(raw), float(raw))
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        return ModelPrice(float(raw[0]), float(raw[1]))
    if isinstance(raw, Mapping):
        inp = raw.get("input_per_1m_usd", raw.get("input", raw.get("prompt")))
        out = raw.get("output_per_1m_usd", raw.get("output", raw.get("completion")))
        if inp is None or out is None:
            raise ValueError(
                f"price_table[{key!r}] mapping must specify input_per_1m_usd and output_per_1m_usd"
            )
        return ModelPrice(float(inp), float(out))
    raise ValueError(f"Unsupported price_table entry for {key!r}: {raw!r}")


@contextlib.contextmanager
def _ledger_file_lock(path: Path | None) -> Iterator[None]:
    """Cross-process exclusive lock on a sibling ``.lock`` file via ``fcntl.flock``."""
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        if _fcntl is not None:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)


class SpendLedger:
    """Thread-safe and process-safe spend meter enforcing an optional hard ``max_cost_usd`` ceiling."""

    def __init__(
        self,
        *,
        max_cost_usd: float | None = None,
        price_table: Mapping[str, Any] | None = None,
        gpu_hourly_usd: float | None = None,
        default_price_per_1m: ModelPrice | tuple[float, float] | float | None = None,
        ledger_path: str | Path | None = None,
    ) -> None:
        self.max_cost_usd = _coerce_non_negative_opt(max_cost_usd, "max_cost_usd")
        self.gpu_hourly_usd = _coerce_non_negative_opt(gpu_hourly_usd, "gpu_hourly_usd")
        self.default_price: ModelPrice | None = (
            _coerce_price_entry(default_price_per_1m, "default_price_per_1m")
            if default_price_per_1m is not None
            else None
        )
        raw_path = str(ledger_path).strip() if ledger_path is not None else ""
        self.ledger_path: Path | None = Path(raw_path).expanduser() if raw_path else None

        merged: dict[str, ModelPrice] = dict(DEFAULT_PRICE_TABLE)
        if price_table is not None:
            for k, v in price_table.items():
                merged[_normalize_model_key(str(k))] = _coerce_price_entry(v, str(k))
        self._price_table = merged

        self._lock = threading.Lock()
        self._next_reservation_id = 1
        self._active_reservations: dict[int, float] = {}
        self._reserved_usd = 0.0
        self._remote_reserved_usd = 0.0
        self._api_usd = 0.0
        self._gpu_usd = 0.0
        self._calls = 0
        self._unpriced_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._gpu_seconds = 0.0
        self._stopped_budget = False
        self._by_model: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env_or_create(
        cls,
        *,
        max_cost_usd: float | None = None,
        price_table: Mapping[str, Any] | None = None,
        gpu_hourly_usd: float | None = None,
        default_price_per_1m: ModelPrice | tuple[float, float] | float | None = None,
        ledger_path: str | Path | None = None,
    ) -> SpendLedger:
        """Load a shared :class:`SpendLedger` from ``ledger_path`` / ``ACTUATOR_SPEND_LEDGER_PATH``,
        or initialize and persist a new one when no backing file exists yet."""
        resolved_path = (
            ledger_path
            if ledger_path is not None
            else (os.environ.get(SPEND_LEDGER_PATH_ENV) or None)
        )
        ledger = cls(
            max_cost_usd=max_cost_usd,
            price_table=price_table,
            gpu_hourly_usd=gpu_hourly_usd,
            default_price_per_1m=default_price_per_1m,
            ledger_path=resolved_path,
        )
        if ledger.ledger_path is not None:
            with _ledger_file_lock(ledger.ledger_path), ledger._lock:
                if ledger.ledger_path.is_file():
                    ledger._sync_from_disk_locked()
                    if max_cost_usd is not None or gpu_hourly_usd is not None:
                        ledger._persist_to_disk_locked()
                else:
                    ledger._persist_to_disk_locked()
        return ledger

    def _total_reserved_locked(self) -> float:
        return self._reserved_usd + self._remote_reserved_usd

    def _snapshot_locked(self) -> dict[str, Any]:
        by_model = {
            k: {
                "calls": int(v["calls"]),
                "input_tokens": int(v["input_tokens"]),
                "output_tokens": int(v["output_tokens"]),
                "api_usd": round(float(v["api_usd"]), 6),
            }
            for k, v in sorted(self._by_model.items())
        }
        return {
            "schema": SPEND_SCHEMA,
            "max_cost_usd": self.max_cost_usd,
            "gpu_hourly_usd": self.gpu_hourly_usd,
            "api_usd": round(self._api_usd, 6),
            "gpu_usd": round(self._gpu_usd, 6),
            "total_usd": round(self._api_usd + self._gpu_usd, 6),
            "reserved_usd": round(self._total_reserved_locked(), 6),
            "calls": self._calls,
            "unpriced_calls": self._unpriced_calls,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "gpu_seconds": round(self._gpu_seconds, 3),
            "stopped_budget": self._stopped_budget,
            "by_model": by_model,
        }

    def _sync_from_disk_locked(self) -> bool:
        if self.ledger_path is None or not self.ledger_path.is_file():
            return False
        try:
            raw = self.ledger_path.read_text(encoding="utf-8").strip()
            if not raw:
                return False
            data = json.loads(raw)
        except (OSError, ValueError):
            return False
        if not isinstance(data, Mapping):
            return False
        if self.max_cost_usd is None and data.get("max_cost_usd") is not None:
            self.max_cost_usd = _coerce_non_negative_opt(data.get("max_cost_usd"), "max_cost_usd")
        if self.gpu_hourly_usd is None and data.get("gpu_hourly_usd") is not None:
            self.gpu_hourly_usd = _coerce_non_negative_opt(
                data.get("gpu_hourly_usd"), "gpu_hourly_usd"
            )
        self._api_usd = float(data.get("api_usd", 0.0) or 0.0)
        self._gpu_usd = float(data.get("gpu_usd", 0.0) or 0.0)
        self._calls = int(data.get("calls", 0) or 0)
        self._unpriced_calls = int(data.get("unpriced_calls", 0) or 0)
        self._input_tokens = int(data.get("input_tokens", 0) or 0)
        self._output_tokens = int(data.get("output_tokens", 0) or 0)
        self._gpu_seconds = float(data.get("gpu_seconds", 0.0) or 0.0)
        self._stopped_budget = bool(data.get("stopped_budget", False))
        disk_reserved = float(data.get("reserved_usd", 0.0) or 0.0)
        self._remote_reserved_usd = max(0.0, disk_reserved - self._reserved_usd)
        raw_models = data.get("by_model")
        if isinstance(raw_models, Mapping):
            self._by_model = {
                str(k): {
                    "calls": int(v.get("calls", 0) or 0),
                    "input_tokens": int(v.get("input_tokens", 0) or 0),
                    "output_tokens": int(v.get("output_tokens", 0) or 0),
                    "api_usd": float(v.get("api_usd", 0.0) or 0.0),
                }
                for k, v in raw_models.items()
                if isinstance(v, Mapping)
            }
        return True

    def _persist_to_disk_locked(self) -> Path | None:
        if self.ledger_path is None:
            return None
        target = self.ledger_path
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        payload = json.dumps(self._snapshot_locked(), indent=2, sort_keys=True) + "\n"
        try:
            staged.write_text(payload, encoding="utf-8")
            os.replace(staged, target)
        except Exception:
            staged.unlink(missing_ok=True)
            raise
        return target

    def sync_from_disk(self) -> bool:
        """Reload shared ledger state from ``self.ledger_path`` under ``fcntl.flock``."""
        if self.ledger_path is None:
            return False
        with _ledger_file_lock(self.ledger_path), self._lock:
            return self._sync_from_disk_locked()

    def persist_to_disk(self) -> Path | None:
        """Atomically persist ledger state to ``self.ledger_path`` under ``fcntl.flock``."""
        if self.ledger_path is None:
            return None
        with _ledger_file_lock(self.ledger_path), self._lock:
            return self._persist_to_disk_locked()

    def mark_stopped_budget(self) -> None:
        """Mark the ledger as budget-stopped and persist immediately if disk-backed."""
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            self._stopped_budget = True
            self._persist_to_disk_locked()

    def resolve_price(
        self,
        provider_or_model: str,
        *,
        is_local: bool = False,
        base_url: str | None = None,
        input_per_1m_usd: float | None = None,
        output_per_1m_usd: float | None = None,
    ) -> ModelPrice | None:
        """Resolve per-1M pricing for ``provider_or_model`` without inventing unknown prices."""
        if input_per_1m_usd is not None or output_per_1m_usd is not None:
            in_rate = _coerce_non_negative_opt(
                0.0 if input_per_1m_usd is None else input_per_1m_usd, "input_per_1m_usd"
            )
            out_rate = _coerce_non_negative_opt(
                0.0 if output_per_1m_usd is None else output_per_1m_usd, "output_per_1m_usd"
            )
            assert in_rate is not None and out_rate is not None
            return ModelPrice(in_rate, out_rate)

        if is_local or is_local_endpoint(provider_or_model, base_url=base_url):
            return ModelPrice(0.0, 0.0)

        norm = _normalize_model_key(provider_or_model)
        if norm in self._price_table:
            return self._price_table[norm]
        # Allow dated snapshots matching a known prefix (e.g. "gpt-4o-mini-YYYY-MM-DD")
        # ONLY for exact hyphenated date suffixes of an explicit entry.
        for known_key in sorted(self._price_table, key=len, reverse=True):
            if norm.startswith(known_key + "-"):
                suffix = norm[len(known_key) + 1 :]
                parts = suffix.split("-")
                if len(parts) == 3 and all(p.isdigit() for p in parts):
                    return self._price_table[known_key]
        if self.default_price is not None:
            return self.default_price
        return None

    def _require_price_or_fail_closed(
        self,
        provider_or_model: str,
        *,
        is_local: bool = False,
        base_url: str | None = None,
        input_per_1m_usd: float | None = None,
        output_per_1m_usd: float | None = None,
    ) -> ModelPrice | None:
        price = self.resolve_price(
            provider_or_model,
            is_local=is_local,
            base_url=base_url,
            input_per_1m_usd=input_per_1m_usd,
            output_per_1m_usd=output_per_1m_usd,
        )
        if price is None and self.max_cost_usd is not None:
            raise UnknownPriceError(
                f"Cannot enforce --max-cost-usd={self.max_cost_usd:.4f}: no known token pricing "
                f"for paid model {provider_or_model!r}. Supply explicit pricing via --price-per-1m "
                "or price_table before calling this model.",
                facts={"model": str(provider_or_model), "max_cost_usd": self.max_cost_usd},
            )
        return price

    def _resolve_gpu_rate(self, gpu_seconds: float, gpu_hourly_usd: float | None) -> float | None:
        if gpu_seconds <= 0.0:
            return 0.0
        rate = (
            _coerce_non_negative_opt(gpu_hourly_usd, "gpu_hourly_usd")
            if gpu_hourly_usd is not None
            else self.gpu_hourly_usd
        )
        if rate is None and self.max_cost_usd is not None:
            raise UnknownPriceError(
                f"Cannot enforce --max-cost-usd={self.max_cost_usd:.4f}: GPU compute seconds "
                f"({gpu_seconds:.1f}s) cannot be priced without explicit --gpu-hourly-usd.",
                facts={"gpu_seconds": gpu_seconds, "max_cost_usd": self.max_cost_usd},
            )
        return rate

    def _check_cap_locked(self, projected_total_usd: float, *, context: str) -> None:
        if self.max_cost_usd is None:
            return
        if projected_total_usd > self.max_cost_usd + 1e-12:
            self._stopped_budget = True
            self._persist_to_disk_locked()
            total_reserved = self._total_reserved_locked()
            raise SpendLimitExceededError(
                f"Spend limit exceeded before {context}: projected total "
                f"${projected_total_usd:.6f} exceeds --max-cost-usd=${self.max_cost_usd:.6f} "
                f"(committed=${self._api_usd + self._gpu_usd:.6f}, reserved=${total_reserved:.6f}).",
                facts={
                    "max_cost_usd": self.max_cost_usd,
                    "projected_total_usd": round(projected_total_usd, 6),
                    "committed_total_usd": round(self._api_usd + self._gpu_usd, 6),
                    "reserved_usd": round(total_reserved, 6),
                    "context": context,
                },
            )

    def reserve(
        self,
        provider_or_model: str,
        *,
        max_input_tokens: int,
        max_output_tokens: int,
        gpu_seconds: float = 0.0,
        is_local: bool = False,
        base_url: str | None = None,
        input_per_1m_usd: float | None = None,
        output_per_1m_usd: float | None = None,
        gpu_hourly_usd: float | None = None,
    ) -> SpendReservation:
        """Atomically reserve worst-case spend BEFORE a paid call executes."""
        if max_input_tokens < 0 or max_output_tokens < 0:
            raise ValueError("Token estimates must be non-negative.")
        gpu_sec = _coerce_non_negative_opt(gpu_seconds, "gpu_seconds")
        assert gpu_sec is not None

        local = is_local or is_local_endpoint(provider_or_model, base_url=base_url)
        price = self._require_price_or_fail_closed(
            provider_or_model,
            is_local=local,
            base_url=base_url,
            input_per_1m_usd=input_per_1m_usd,
            output_per_1m_usd=output_per_1m_usd,
        )
        gpu_rate = self._resolve_gpu_rate(gpu_sec, gpu_hourly_usd)

        api_worst = (
            price.cost_usd(max_input_tokens, max_output_tokens) if price is not None else 0.0
        )
        gpu_worst = (
            (gpu_sec / 3600.0) * gpu_rate if (gpu_sec > 0.0 and gpu_rate is not None) else 0.0
        )
        worst_usd = api_worst + gpu_worst

        model_key = _normalize_model_key(provider_or_model) or str(provider_or_model)
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            projected = self._api_usd + self._gpu_usd + self._total_reserved_locked() + worst_usd
            self._check_cap_locked(projected, context=f"call to {model_key}")
            res_id = self._next_reservation_id
            self._next_reservation_id += 1
            self._active_reservations[res_id] = worst_usd
            self._reserved_usd += worst_usd
            self._persist_to_disk_locked()
            return SpendReservation(
                reservation_id=res_id,
                model_key=model_key,
                reserved_usd=worst_usd,
                price=price,
                gpu_hourly_usd=gpu_rate,
                is_local=local,
            )

    def release(self, reservation: SpendReservation) -> None:
        """Release an unused reservation without committing spend (idempotent)."""
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            held = self._active_reservations.pop(reservation.reservation_id, None)
            if held is not None:
                self._reserved_usd = max(0.0, self._reserved_usd - held)
                self._persist_to_disk_locked()

    def settle(
        self,
        reservation: SpendReservation,
        *,
        actual_input_tokens: int = 0,
        actual_output_tokens: int = 0,
        actual_gpu_seconds: float = 0.0,
        failed: bool = False,
    ) -> float:
        """Settle a completed call against its prior reservation and commit actual spend."""
        in_tok = max(0, int(actual_input_tokens))
        out_tok = max(0, int(actual_output_tokens))
        gpu_sec = _coerce_non_negative_opt(actual_gpu_seconds, "actual_gpu_seconds")
        assert gpu_sec is not None

        if failed and in_tok == 0 and out_tok == 0 and gpu_sec == 0.0:
            self.release(reservation)
            return 0.0

        api_cost = (
            reservation.price.cost_usd(in_tok, out_tok) if reservation.price is not None else 0.0
        )
        gpu_cost = (
            (gpu_sec / 3600.0) * reservation.gpu_hourly_usd
            if (gpu_sec > 0.0 and reservation.gpu_hourly_usd is not None)
            else 0.0
        )
        call_usd = api_cost + gpu_cost

        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            held = self._active_reservations.pop(reservation.reservation_id, None)
            if held is not None:
                self._reserved_usd = max(0.0, self._reserved_usd - held)

            self._api_usd += api_cost
            self._gpu_usd += gpu_cost
            self._calls += 1
            if reservation.price is None and not reservation.is_local:
                self._unpriced_calls += 1
            self._input_tokens += in_tok
            self._output_tokens += out_tok
            self._gpu_seconds += gpu_sec

            entry = self._by_model.setdefault(
                reservation.model_key,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "api_usd": 0.0},
            )
            entry["calls"] += 1
            entry["input_tokens"] += in_tok
            entry["output_tokens"] += out_tok
            entry["api_usd"] += api_cost

            projected = self._api_usd + self._gpu_usd + self._total_reserved_locked()
            self._persist_to_disk_locked()
            self._check_cap_locked(projected, context=f"settlement for {reservation.model_key}")
            return call_usd

    def reserve_and_record(
        self,
        provider_or_model: str,
        input_tokens: int,
        output_tokens: int,
        gpu_seconds: float = 0.0,
        *,
        is_local: bool = False,
        base_url: str | None = None,
        input_per_1m_usd: float | None = None,
        output_per_1m_usd: float | None = None,
        gpu_hourly_usd: float | None = None,
    ) -> float:
        """Atomically verify cap and commit spend for one call (fails closed on cap/unknown price)."""
        in_tok = int(input_tokens)
        out_tok = int(output_tokens)
        if in_tok < 0 or out_tok < 0:
            raise ValueError("Token counts must be non-negative.")
        gpu_sec = _coerce_non_negative_opt(gpu_seconds, "gpu_seconds")
        assert gpu_sec is not None

        local = is_local or is_local_endpoint(provider_or_model, base_url=base_url)
        price = self._require_price_or_fail_closed(
            provider_or_model,
            is_local=local,
            base_url=base_url,
            input_per_1m_usd=input_per_1m_usd,
            output_per_1m_usd=output_per_1m_usd,
        )
        gpu_rate = self._resolve_gpu_rate(gpu_sec, gpu_hourly_usd)

        api_cost = price.cost_usd(in_tok, out_tok) if price is not None else 0.0
        gpu_cost = (
            (gpu_sec / 3600.0) * gpu_rate if (gpu_sec > 0.0 and gpu_rate is not None) else 0.0
        )
        call_usd = api_cost + gpu_cost
        model_key = _normalize_model_key(provider_or_model) or str(provider_or_model)

        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            projected = self._api_usd + self._gpu_usd + self._total_reserved_locked() + call_usd
            self._check_cap_locked(projected, context=f"call to {model_key}")
            self._api_usd += api_cost
            self._gpu_usd += gpu_cost
            self._calls += 1
            if price is None and not local:
                self._unpriced_calls += 1
            self._input_tokens += in_tok
            self._output_tokens += out_tok
            self._gpu_seconds += gpu_sec

            entry = self._by_model.setdefault(
                model_key,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "api_usd": 0.0},
            )
            entry["calls"] += 1
            entry["input_tokens"] += in_tok
            entry["output_tokens"] += out_tok
            entry["api_usd"] += api_cost
            self._persist_to_disk_locked()
            return call_usd

    def record_gpu_seconds(
        self,
        gpu_seconds: float,
        *,
        gpu_hourly_usd: float | None = None,
        raise_on_exceed: bool = True,
    ) -> float:
        """Record GPU wall-clock seconds and enforce ``max_cost_usd``.

        Pass ``raise_on_exceed=False`` in ``finally`` blocks or step callbacks so actual elapsed
        spend (including any overage) is always recorded and persisted without masking exceptions.
        """
        gpu_sec = _coerce_non_negative_opt(gpu_seconds, "gpu_seconds")
        assert gpu_sec is not None
        if gpu_sec == 0.0:
            return 0.0
        if raise_on_exceed:
            rate = self._resolve_gpu_rate(gpu_sec, gpu_hourly_usd)
        else:
            rate = (
                _coerce_non_negative_opt(gpu_hourly_usd, "gpu_hourly_usd")
                if gpu_hourly_usd is not None
                else self.gpu_hourly_usd
            )
        gpu_cost = (gpu_sec / 3600.0) * rate if rate is not None else 0.0
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            projected = self._api_usd + self._gpu_usd + self._total_reserved_locked() + gpu_cost
            if raise_on_exceed:
                self._check_cap_locked(projected, context="GPU compute")
                self._gpu_seconds += gpu_sec
                self._gpu_usd += gpu_cost
                self._persist_to_disk_locked()
                return gpu_cost
            self._gpu_seconds += gpu_sec
            self._gpu_usd += gpu_cost
            if self.max_cost_usd is not None and projected > self.max_cost_usd + 1e-12:
                self._stopped_budget = True
            self._persist_to_disk_locked()
            return gpu_cost

    @property
    def api_usd(self) -> float:
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            return self._api_usd

    @property
    def gpu_usd(self) -> float:
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            return self._gpu_usd

    @property
    def gpu_seconds(self) -> float:
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            return self._gpu_seconds

    @property
    def total_usd(self) -> float:
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            return self._api_usd + self._gpu_usd

    @property
    def stopped_budget(self) -> bool:
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            return self._stopped_budget

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable spend breakdown suitable for ``audit/receipt.py``."""
        with _ledger_file_lock(self.ledger_path), self._lock:
            self._sync_from_disk_locked()
            return self._snapshot_locked()

    def write_json(self, path: str | Path) -> Path:
        """Atomically persist the spend ledger snapshot to ``path``."""
        target = Path(path)
        if self.ledger_path is not None and self.ledger_path.resolve() != target.resolve():
            self.sync_from_disk()
        with _ledger_file_lock(target):
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            with self._lock:
                if self.ledger_path is None or self.ledger_path.resolve() == target.resolve():
                    self._sync_from_disk_locked()
                payload = json.dumps(self._snapshot_locked(), indent=2, sort_keys=True) + "\n"
            try:
                staged.write_text(payload, encoding="utf-8")
                os.replace(staged, target)
            except Exception:
                staged.unlink(missing_ok=True)
                raise
        return target


_ACTIVE_LEDGER: contextvars.ContextVar[SpendLedger | None] = contextvars.ContextVar(
    "actuator_active_spend_ledger", default=None
)
_ENV_LEDGER_LOCK = threading.Lock()
_ENV_LEDGER_CACHE: dict[tuple[int, str], SpendLedger] = {}


def active_spend_ledger() -> SpendLedger | None:
    """Return the active :class:`SpendLedger` for the current execution context, if any.

    Falls back to a shared file-backed ledger when ``ACTUATOR_SPEND_LEDGER_PATH`` is exported
    into the process environment (e.g., child processes launched by :mod:`actuator.cli.launch`).
    """
    current = _ACTIVE_LEDGER.get()
    if current is not None:
        return current
    env_path = (os.environ.get(SPEND_LEDGER_PATH_ENV) or "").strip()
    if not env_path:
        return None
    cache_key = (os.getpid(), env_path)
    with _ENV_LEDGER_LOCK:
        cached = _ENV_LEDGER_CACHE.get(cache_key)
        if cached is None:
            cached = SpendLedger.from_env_or_create(ledger_path=env_path)
            _ENV_LEDGER_CACHE[cache_key] = cached
        return cached


@contextlib.contextmanager
def use_spend_ledger(ledger: SpendLedger | None) -> Iterator[SpendLedger | None]:
    """Bind ``ledger`` as the active :class:`SpendLedger` for the enclosed block."""
    token = _ACTIVE_LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _ACTIVE_LEDGER.reset(token)


@contextlib.contextmanager
def spend_scope(recipe: Any, run_dir: Path | None) -> Iterator[SpendLedger | None]:
    """Bind a run-scoped :class:`SpendLedger` (resuming an existing ``spend.json`` if present)."""
    existing = active_spend_ledger()
    if existing is not None:
        yield existing
        return
    budget = getattr(recipe, "budget", None) if recipe is not None else None
    max_cost = getattr(budget, "max_cost_usd", None)
    gpu_hourly = getattr(budget, "gpu_hourly_usd", None)
    env_p = os.environ.get(SPEND_LEDGER_PATH_ENV, "").strip()
    run_path = Path(run_dir) if run_dir is not None else None
    has_existing = run_path is not None and (run_path / "spend.json").is_file()
    if max_cost is None and gpu_hourly is None and not env_p and not has_existing:
        yield None
        return
    target = Path(env_p) if env_p else ((run_path / "spend.json") if run_path is not None else None)
    ledger = SpendLedger.from_env_or_create(
        max_cost_usd=max_cost, gpu_hourly_usd=gpu_hourly, ledger_path=target
    )
    prev = os.environ.get(SPEND_LEDGER_PATH_ENV)
    if target is not None:
        os.environ[SPEND_LEDGER_PATH_ENV] = str(target)
    entry_s = ledger.gpu_seconds
    t0 = time.perf_counter()
    with use_spend_ledger(ledger):
        try:
            yield ledger
        finally:
            eff_hr = gpu_hourly if gpu_hourly is not None else ledger.gpu_hourly_usd
            if eff_hr is not None:
                unm = max(0.0, time.perf_counter() - t0 - max(0.0, ledger.gpu_seconds - entry_s))
                if (unm) > 0.0:
                    ledger.record_gpu_seconds(unm, gpu_hourly_usd=eff_hr, raise_on_exceed=False)
            try:
                if target is not None and target.parent.is_dir():
                    ledger.write_json(target)
                if (
                    run_path is not None
                    and run_path.is_dir()
                    and (target is None or (run_path / "spend.json") != target)
                ):
                    ledger.write_json(run_path / "spend.json")
            finally:
                if prev is None:
                    os.environ.pop(SPEND_LEDGER_PATH_ENV, None)
                else:
                    os.environ[SPEND_LEDGER_PATH_ENV] = prev
