"""Zero-dependency spend meter and hard ``--max-cost-usd`` enforcement (pure stdlib)."""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
import threading
import time
import urllib.parse
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.audit.evidence import finite
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, file_lock, read_json

SPEND_SCHEMA = "actuator.spend/v1"
SPEND_LEDGER_PATH_ENV = "ACTUATOR_SPEND_LEDGER_PATH"
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
_LOCAL_PREFIXES = ("ollama/", "ollama:", "vllm/", "vllm://", "local:", "local/", "cli:")
_PROVIDER_RE = re.compile(
    r"^(?:(?:judge:group:|judge:|openai/|anthropic/|openrouter/|google/|gemini/)\s*)+"
)
_DATED_RE = re.compile(r"-\d+-\d+-\d+$")
_ZERO_MODEL: dict[str, Any] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "api_usd": 0.0}
_ZERO_TOTALS: dict[str, Any] = {
    **_ZERO_MODEL,
    "gpu_usd": 0.0,
    "gpu_seconds": 0.0,
    "unpriced_calls": 0,
    "stopped_budget": False,
}
_ROUND_OFF = 1e-12


def _nonneg(val: Any, name: str, *, allow_none: bool = False) -> float | None:
    if allow_none and val is None:
        return None
    num = finite(val)
    if num is None or num < 0:
        raise ValueError(f"{name} must be non-negative finite, got {val!r}")
    return num


@dataclass(frozen=True)
class ModelPrice:
    input_per_1m_usd: float
    output_per_1m_usd: float

    def __post_init__(self) -> None:
        _nonneg(self.input_per_1m_usd, "input_per_1m_usd")
        _nonneg(self.output_per_1m_usd, "output_per_1m_usd")

    def cost_usd(self, inp: int, out: int) -> float:
        return (
            max(0, int(inp)) * self.input_per_1m_usd + max(0, int(out)) * self.output_per_1m_usd
        ) / 1e6


_FREE = ModelPrice(0.0, 0.0)
_RATES = {
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "o3-mini": (1.1, 4.4),
    "o4-mini": (1.1, 4.4),
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-3-5-sonnet-latest": (3.0, 15.0),
    "claude-3-5-haiku": (0.8, 4.0),
    "claude-3-5-haiku-latest": (0.8, 4.0),
    "claude-3-7-sonnet": (3.0, 15.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-opus-4": (15.0, 75.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-2.0-flash": (0.1, 0.4),
}
DEFAULT_PRICE_TABLE: dict[str, ModelPrice] = {k: ModelPrice(*v) for k, v in _RATES.items()}


class SpendError(ActuatorRefusal):
    default_code = "refused"

    def __init__(self, msg: str, **kw: Any) -> None:
        super().__init__(msg, code=kw.pop("code", self.default_code), **kw)


class SpendLimitExceededError(SpendError):
    default_code = "spend_limit_exceeded"


class UnknownPriceError(SpendError):
    default_code = "unknown_price"


@dataclass(frozen=True)
class SpendReservation:
    reservation_id: int
    model_key: str
    reserved_usd: float
    price: ModelPrice | None
    is_local: bool


def _is_loopback(url: str) -> bool:
    return (urllib.parse.urlparse(url.strip()).hostname or "").strip().lower() in _LOOPBACK


def is_local_endpoint(model: str, *, base_url: str | None = None) -> bool:
    raw = str(model or "").strip().lower()
    if raw in ("local", *_LOOPBACK) or raw.startswith(_LOCAL_PREFIXES):
        return True
    if ("@http://" in raw or "@https://" in raw) and _is_loopback(raw.rsplit("@", 1)[1]):
        return True
    return bool(base_url and _is_loopback(str(base_url)))


def _model_key(model: str) -> str:
    name = str(model or "").split("?", 1)[0].strip()
    if "@http://" in name or "@https://" in name:
        name = name.rsplit("@", 1)[0].strip()
    return _PROVIDER_RE.sub("", name.lower()).strip()


def _coerce_price(raw: Any, key: str) -> ModelPrice:
    if isinstance(raw, ModelPrice):
        return raw
    num = finite(raw)
    if num is not None:
        return ModelPrice(num, num)
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        return ModelPrice(float(raw[0]), float(raw[1]))
    if isinstance(raw, Mapping):
        pi = raw.get("input_per_1m_usd", raw.get("input", raw.get("prompt")))
        po = raw.get("output_per_1m_usd", raw.get("output", raw.get("completion")))
        if pi is not None and po is not None:
            return ModelPrice(float(pi), float(po))
    raise ValueError(f"Unsupported price entry for {key!r}: {raw!r}")


@contextlib.contextmanager
def _lock_file(path: Path | None) -> Iterator[None]:
    if path is None:
        yield
    else:
        with file_lock(path.with_name(f".{path.name}.lock"), error_cls=SpendError):
            yield


class SpendLedger:
    """Thread-safe and process-safe spend meter enforcing ``max_cost_usd``."""

    def __init__(
        self,
        *,
        max_cost_usd: float | None = None,
        price_table: Mapping[str, Any] | None = None,
        gpu_hourly_usd: float | None = None,
        ledger_path: str | Path | None = None,
    ) -> None:
        self.max_cost_usd = _nonneg(max_cost_usd, "max_cost_usd", allow_none=True)
        self.gpu_hourly_usd = _nonneg(gpu_hourly_usd, "gpu_hourly_usd", allow_none=True)
        path = str(ledger_path or "").strip()
        self.ledger_path = Path(path).expanduser() if path else None
        own = {_model_key(str(k)): _coerce_price(v, str(k)) for k, v in (price_table or {}).items()}
        self._prices = {**DEFAULT_PRICE_TABLE, **own}
        self._lock = threading.Lock()
        self._next_id = 1
        self._active: dict[int, float] = {}
        self._elsewhere = 0.0
        self._totals = dict(_ZERO_TOTALS)
        self._by_model: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env_or_create(cls, *, ledger_path: str | Path | None = None, **kw: Any) -> SpendLedger:
        path = os.environ.get(SPEND_LEDGER_PATH_ENV) if ledger_path is None else ledger_path
        led = cls(ledger_path=path, **kw)
        if led.ledger_path is not None:
            with led._locked(sync=False):
                found = led.ledger_path.is_file()
                led._sync()
                if (
                    not found
                    or kw.get("max_cost_usd") is not None
                    or kw.get("gpu_hourly_usd") is not None
                ):
                    led._persist()
        return led

    @contextlib.contextmanager
    def _locked(self, *, sync: bool = True) -> Iterator[None]:
        with _lock_file(self.ledger_path), self._lock:
            if sync:
                self._sync()
            yield

    def _projected(self, extra: float = 0.0) -> float:
        t = self._totals
        return t["api_usd"] + t["gpu_usd"] + sum(self._active.values()) + self._elsewhere + extra

    def _snap(self) -> dict[str, Any]:
        t = self._totals
        return {
            "schema": SPEND_SCHEMA,
            "max_cost_usd": self.max_cost_usd,
            "gpu_hourly_usd": self.gpu_hourly_usd,
            **t,
            "api_usd": round(t["api_usd"], 6),
            "gpu_usd": round(t["gpu_usd"], 6),
            "gpu_seconds": round(t["gpu_seconds"], 3),
            "total_usd": round(t["api_usd"] + t["gpu_usd"], 6),
            "reserved_usd": round(sum(self._active.values()) + self._elsewhere, 6),
            "by_model": {
                k: {**v, "api_usd": round(v["api_usd"], 6)}
                for k, v in sorted(self._by_model.items())
            },
        }

    def _sync(self) -> None:
        data = read_json(self.ledger_path) if self.ledger_path is not None else None
        if data is None:
            return
        for attr in ("max_cost_usd", "gpu_hourly_usd"):
            if getattr(self, attr) is None:
                setattr(self, attr, _nonneg(data.get(attr), attr, allow_none=True))
        self._totals = {k: type(v)(data.get(k) or 0) for k, v in self._totals.items()}
        self._elsewhere = max(
            0.0, float(data.get("reserved_usd") or 0.0) - sum(self._active.values())
        )
        by = data.get("by_model")
        if isinstance(by, Mapping):
            self._by_model = {
                str(k): {fk: type(fv)(v.get(fk, fv)) for fk, fv in _ZERO_MODEL.items()}
                for k, v in by.items()
                if isinstance(v, Mapping)
            }

    def _persist(self, target: Path | None = None, snap: Mapping[str, Any] | None = None) -> None:
        dest = self.ledger_path if target is None else target
        if dest is not None:
            data = self._snap() if snap is None else snap
            atomic_write_json(dest, data, indent=2, sort_keys=True, ensure_ascii=True)

    def resolve_price(
        self,
        model: str,
        *,
        is_local: bool = False,
        base_url: str | None = None,
        input_per_1m_usd: float | None = None,
        output_per_1m_usd: float | None = None,
    ) -> ModelPrice | None:
        if input_per_1m_usd is not None or output_per_1m_usd is not None:
            return ModelPrice(input_per_1m_usd or 0.0, output_per_1m_usd or 0.0)
        if is_local or is_local_endpoint(model, base_url=base_url):
            return _FREE
        key = _model_key(model)
        return self._prices.get(key) or self._prices.get(_DATED_RE.sub("", key))

    def _over(self, projected: float) -> bool:
        return self.max_cost_usd is not None and projected > self.max_cost_usd + _ROUND_OFF

    def _check_cap(self, projected: float, what: str) -> None:
        if not self._over(projected):
            return
        self._totals["stopped_budget"] = True
        self._persist()
        facts = {"max_cost_usd": self.max_cost_usd, "projected_total_usd": round(projected, 6)}
        raise SpendLimitExceededError(
            f"Spend limit exceeded before {what}: ${projected:.6f} > ${self.max_cost_usd:.6f}",
            facts=facts,
        )

    def reserve(
        self, model: str, *, max_input_tokens: int, max_output_tokens: int, **pricing: Any
    ) -> SpendReservation:
        if max_input_tokens < 0 or max_output_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        with self._locked():
            price = self.resolve_price(model, **pricing)
            if price is None and self.max_cost_usd is not None:
                raise UnknownPriceError(
                    f"No token pricing for paid model {model!r} under --max-cost-usd."
                )
            usd = price.cost_usd(max_input_tokens, max_output_tokens) if price else 0.0
            key = _model_key(model) or str(model)
            self._check_cap(self._projected(usd), key)
            rid = self._next_id
            self._next_id += 1
            self._active[rid] = usd
            self._persist()
            return SpendReservation(rid, key, usd, price, price is _FREE)

    def release(self, res: SpendReservation) -> None:
        with self._locked():
            if self._active.pop(res.reservation_id, None) is not None:
                self._persist()

    def settle(
        self,
        res: SpendReservation,
        *,
        actual_input_tokens: int = 0,
        actual_output_tokens: int = 0,
        failed: bool = False,
    ) -> float:
        inp = max(0, int(actual_input_tokens))
        out = max(0, int(actual_output_tokens))
        if failed and inp == out == 0:
            self.release(res)
            return 0.0
        with self._locked():
            self._active.pop(res.reservation_id, None)
            usd = res.price.cost_usd(inp, out) if res.price else 0.0
            entry = self._by_model.setdefault(res.model_key, dict(_ZERO_MODEL))
            for c in (self._totals, entry):
                c["calls"] += 1
                c["input_tokens"] += inp
                c["output_tokens"] += out
                c["api_usd"] += usd
            self._totals["unpriced_calls"] += int(res.price is None and not res.is_local)
            self._persist()
            self._check_cap(self._projected(), res.model_key)
            return usd

    def record_gpu_seconds(self, gpu_seconds: float, *, raise_on_exceed: bool = True) -> float:
        secs = _nonneg(gpu_seconds, "gpu_seconds") or 0.0
        if secs == 0.0:
            return 0.0
        with self._locked():
            if raise_on_exceed and self.gpu_hourly_usd is None and self.max_cost_usd is not None:
                raise UnknownPriceError(
                    f"GPU compute ({secs:.1f}s) needs --gpu-hourly-usd under --max-cost-usd."
                )
            cost = secs / 3600.0 * (self.gpu_hourly_usd or 0.0)
            proj = self._projected(cost)
            if raise_on_exceed:
                self._check_cap(proj, "GPU compute")
            elif self._over(proj):
                self._totals["stopped_budget"] = True
            self._totals["gpu_seconds"] += secs
            self._totals["gpu_usd"] += cost
            self._persist()
            return cost

    def mark_stopped_budget(self) -> None:
        with self._locked():
            self._totals["stopped_budget"] = True
            self._persist()

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            return self._snap()

    @property
    def total_usd(self) -> float:
        return self.snapshot()["total_usd"]

    @property
    def stopped_budget(self) -> bool:
        return bool(self.snapshot()["stopped_budget"])

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        if self.ledger_path and self.ledger_path.resolve() == target.resolve():
            with self._locked():
                self._persist(target)
        else:
            snap = self.snapshot()
            with _lock_file(target):
                self._persist(target, snap)
        return target


_ACTIVE: contextvars.ContextVar[SpendLedger | None] = contextvars.ContextVar(
    "spend_ledger", default=None
)
_ENV_LOCK = threading.Lock()
_ENV_CACHE: dict[tuple[int, str], SpendLedger] = {}


def active_spend_ledger() -> SpendLedger | None:
    current = _ACTIVE.get()
    if current is not None:
        return current
    path = (os.environ.get(SPEND_LEDGER_PATH_ENV) or "").strip()
    if not path:
        return None
    with _ENV_LOCK:
        return _ENV_CACHE.setdefault(
            (os.getpid(), path), SpendLedger.from_env_or_create(ledger_path=path)
        )


@contextlib.contextmanager
def use_spend_ledger(ledger: SpendLedger | None) -> Iterator[SpendLedger | None]:
    token = _ACTIVE.set(ledger)
    try:
        yield ledger
    finally:
        _ACTIVE.reset(token)


@contextlib.contextmanager
def spend_scope(recipe: Any, run_dir: Path | None) -> Iterator[SpendLedger | None]:
    existing = active_spend_ledger()
    if existing is not None:
        yield existing
        return
    budget = getattr(recipe, "budget", None)
    cap = getattr(budget, "max_cost_usd", None)
    hourly = getattr(budget, "gpu_hourly_usd", None)
    record = None if run_dir is None else Path(run_dir) / "spend.json"
    if cap is None and hourly is None and not (record and record.is_file()):
        yield None
        return
    led = SpendLedger.from_env_or_create(
        max_cost_usd=cap, gpu_hourly_usd=hourly, ledger_path=record
    )
    before = os.environ.get(SPEND_LEDGER_PATH_ENV)
    if record is not None:
        os.environ[SPEND_LEDGER_PATH_ENV] = str(record)
    metered = led.snapshot()["gpu_seconds"]
    started = time.perf_counter()
    try:
        with use_spend_ledger(led):
            yield led
    finally:
        try:
            if led.gpu_hourly_usd is not None:
                done = max(0.0, led.snapshot()["gpu_seconds"] - metered)
                led.record_gpu_seconds(
                    max(0.0, time.perf_counter() - started - done), raise_on_exceed=False
                )
            if record is not None and record.parent.is_dir():
                led.write_json(record)
        finally:
            if before is None:
                os.environ.pop(SPEND_LEDGER_PATH_ENV, None)
            else:
                os.environ[SPEND_LEDGER_PATH_ENV] = before
