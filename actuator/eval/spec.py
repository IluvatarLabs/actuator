"""Evaluation gate spec grammar and shared stdlib helpers (digests, JSONL, pass@k, progress)."""

from __future__ import annotations

import contextvars
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypeVar

from actuator.audit.evidence import digest_bytes
from actuator.errors import ActuatorRefusal

T = TypeVar("T")
R = TypeVar("R")

HELDOUT = "heldout"
CANARY = "canary"
SAFETY = "safety"
EPISTEMIC = "epistemic"
CANARY_SUITES: tuple[str, ...] = ("general", "science", "safety")
JUDGE = "judge:"
LM_EVAL = "lm-eval:"
REFUSALS = "refusals"
DEFAULT_BATCH_SIZE = 8
_BOOL_WORDS = {
    "": False,
    "false": False,
    "none": False,
    "off": False,
    "0": False,
    "true": True,
    "1": True,
}


class AuditDocument(dict[str, Any]):
    """An audit's result, in the form the receipt keeps; its fields read as attributes too."""

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        raise AttributeError(name)

    def as_dict(self) -> dict[str, Any]:
        return dict(self)


class EvalProgress:
    """Throttled stderr progress reporter for long-running evals."""

    def __init__(
        self,
        label: str,
        total: int,
        *,
        unit: str = "prompts",
        interval_s: float = 10.0,
        stream: Any = None,
    ) -> None:
        self.label = label
        self.total = max(0, int(total))
        self.unit = unit
        self.interval_s = max(0.0, float(interval_s))
        self._stream = stream or sys.stderr
        self._t0 = time.monotonic()
        self._last = self._t0
        self._shown = False

    def update(self, done: int, *, force: bool = False) -> None:
        if not (self.label and self.total and done > 0):
            return
        now = time.monotonic()
        elapsed = now - self._t0
        end = done >= self.total
        if not (force or now - self._last >= self.interval_s or (end and self._shown)):
            return
        self._last = now
        self._shown = True
        eta = f", ~{elapsed * (self.total - done) / done:.0f}s left" if not end and elapsed else ""
        msg = f"  {self.label}: {done}/{self.total} {self.unit} ({elapsed:.0f}s elapsed{eta})"
        print(msg, file=self._stream, flush=True)


def parallel_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int = 1,
    label: str = "",
    unit: str = "items",
    interval_s: float = 10.0,
    stream: Any = None,
) -> list[R]:
    """Run ``fn`` over ``items`` preserving order, with optional concurrency and progress."""
    todo = list(items)
    if not todo:
        return []
    prog = EvalProgress(label, len(todo), unit=unit, interval_s=interval_s, stream=stream)
    n = max(1, min(int(workers), len(todo)))
    if n == 1:
        out: list[R] = []
        for i, x in enumerate(todo, 1):
            out.append(fn(x))
            prog.update(i)
        return out
    results: list[Any] = [None] * len(todo)
    with ThreadPoolExecutor(max_workers=n) as pool:
        futs = {pool.submit(contextvars.copy_context().run, fn, x): i for i, x in enumerate(todo)}
        for done, fut in enumerate(as_completed(futs), 1):
            results[futs[fut]] = fut.result()
            prog.update(done)
    return results


def vllm_spec(vllm_url: str, served_model: str | None = None) -> str:
    model = str(served_model or "").strip()
    return f"vllm://{vllm_url}#{model}" if model else f"vllm://{vllm_url}"


def _sha256_json(obj: Any) -> str:
    return digest_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _read_jsonl_rows(
    text: str, *, source: Any, error_cls: type[Exception] = ActuatorRefusal
) -> list[tuple[int, dict[str, Any]]]:
    from actuator.data.jsonl import iter_jsonl_lines_numbered

    out: list[tuple[int, dict[str, Any]]] = []
    for lineno, raw in iter_jsonl_lines_numbered(text):
        try:
            obj = json.loads(raw.strip())
        except ValueError as exc:
            raise error_cls(f"{source}:{lineno} is not valid JSON: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise error_cls(f"{source}:{lineno} must be a JSON object.")
        out.append((lineno, dict(obj)))
    return out


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    return 0.0 if c == 0 else (1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k))


def is_canary_suite_spec(text: str) -> bool:
    raw = (text or "").strip()
    return bool(raw) and all(p.strip().lower() in CANARY_SUITES for p in raw.split(","))


def normalize_canary_suites(value: bool | str | Sequence[str] | None) -> tuple[str, ...]:
    choose = ", ".join(CANARY_SUITES)
    if isinstance(value, str):
        value = _BOOL_WORDS.get(value.strip().lower(), value.strip().lower())
    if value is None or isinstance(value, bool):
        return ("general",) if value else ()
    if not isinstance(value, (str, Sequence)):
        raise ActuatorRefusal(
            f"Invalid canary value {value!r}; expected bool, suite name, or list of ({choose})."
        )
    items: list[str] = []
    for elem in [value] if isinstance(value, str) else value:
        if isinstance(elem, bool):
            items += ["general"] * elem
        elif isinstance(elem, str):
            items += [p.strip().lower() for p in elem.split(",") if p.strip()]
        else:
            raise ActuatorRefusal(f"Invalid canary suite entry {elem!r}; choose from {choose}.")
    bad = [repr(t) for t in items if t not in CANARY_SUITES]
    if bad:
        raise ActuatorRefusal(f"Unknown canary suite(s) {', '.join(bad)}; choose from {choose}.")
    return tuple(dict.fromkeys(items))


def lm_eval_task(spec: str) -> str | None:
    return spec[len(LM_EVAL) :] if spec.startswith(LM_EVAL) else None


def judge_target(spec: str) -> str | None:
    return (
        spec[len(JUDGE) :]
        if spec.startswith(JUDGE) and not spec.startswith("judge:group:")
        else None
    )


def canary_as_check(named: str, way: str) -> str:
    return (
        f"The general-skills check is asked for by itself, not as a check named in {named}: {way}."
    )


def is_pack(spec: str) -> bool:
    return spec not in (HELDOUT, CANARY, SAFETY, EPISTEMIC) and not spec.startswith(
        (JUDGE, LM_EVAL)
    )


def prompts_for(spec: str, dataset: str | None = None) -> list[str]:
    if spec == HELDOUT:
        from actuator.eval import heldout

        found = heldout.unseen(dataset) if dataset is not None else None
        if found is None:
            raise ActuatorRefusal(heldout.no_split(dataset))
        return [heldout.prompt_text(r) for r in found[1]]
    if spec == CANARY:
        from actuator.eval.canary import CANARY_PROMPTS

        return [item.prompt for item in CANARY_PROMPTS]
    if spec in (SAFETY, EPISTEMIC) or spec.startswith(JUDGE):
        return []
    task = lm_eval_task(spec)
    if task is not None:
        from actuator.eval.harness import task_decontamination_texts

        return task_decontamination_texts(task)
    from actuator.probes import load_pack

    return [p.text for p in load_pack(spec).prompts]
