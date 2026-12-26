"""The shared LLM-judge client every grader uses, and the blind pairwise judge built on it."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import re
import statistics
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

from actuator.audit.spend import SpendLedger, active_spend_ledger, use_spend_ledger
from actuator.errors import ActuatorRefusal
from actuator.eval import providers
from actuator.eval.packs._loader import load_prompt
from actuator.eval.providers import CapabilityName, ParsedProvider, ProviderKind, Transport
from actuator.eval.providers._spec import DEFAULT_OPENAI_BASE_URL, is_reasoning_judge
from actuator.eval.spec import judge_target, parallel_map
from actuator.eval.stats import ALPHA, mcnemar_exact, sign_test, wilson_interval
from actuator.probes.envs.base import extract_fenced_block
from actuator.text.thinking import has_unclosed_thinking, split_thinking

T = TypeVar("T")
R = TypeVar("R")
DEFAULT_JUDGE_MAX_TOKENS = 512
REASONING_JUDGE_MAX_TOKENS = 1024
_MAX_REASONING_RETRY_TOKENS = 2048
_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens", "calls")
_CHOICES = {"A": "A", "B": "B", "TIE": "TIE"}
_CHOICE_NAMES = {"RESPONSE A": "A", "ASSISTANT A": "A", "RESPONSE B": "B", "ASSISTANT B": "B"}
_WINNER_RE = re.compile(
    r"\b(?:winner|better(?:\s+response)?|choice)\s*(?:is|:)\s*(?:response\s+)?(A|B|TIE)\b",
    re.IGNORECASE,
)


def text_or_file(value: str | None, what: str) -> str | None:
    raw = str(value or "").strip()
    if not raw.startswith("@"):
        return raw or None
    path = Path(raw[1:]).expanduser()
    if not path.is_file():
        raise ActuatorRefusal(f"{what} file not found: {path}. Pass inline text or @PATH.")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ActuatorRefusal(f"{what} file {path} is empty.")
    return text


def is_judge_fault_majority(total: int, paired: int, failed_base: int, failed_trained: int) -> bool:
    return total > 0 and (
        max(failed_base, failed_trained) > total / 2
        or (paired == 0 and bool(failed_base or failed_trained))
    )


def raise_on_judge_fault(
    judge_name: str, failed: int, total: int, *, context: str, sample_error: str | None = None
) -> None:
    if total <= 0 or failed <= total / 2:
        return
    detail = f" (example: {sample_error})" if sample_error else ""
    facts = {
        "judge": judge_name,
        "failed": failed,
        "total": total,
        "context": context,
        "sample_error": sample_error,
    }
    raise ActuatorRefusal(
        f"Judge {judge_name!r} failed to produce a parseable verdict on {failed}/{total} clean "
        f"model replies during {context}{detail}. This is a judge failure — not trained-model "
        "collapse. Use a judge that emits the required label format (or raise its token budget / "
        "disable verbose reasoning).",
        code="judge_failed",
        facts=facts,
    )


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    base_url: str = DEFAULT_OPENAI_BASE_URL
    api_key: str = field(default="", repr=False)
    provider_kind: ProviderKind = "openai_compat"
    raw_spec: str = ""
    rubric: str | None = None
    mode: Literal["score", "binary"] = "score"
    temperature: float = 0.0
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS
    timeout: float = 120.0
    max_retries: int = 2
    max_concurrency: int = 4
    reasoning_effort: str | None = None
    mask_pii: bool = False
    prompt_cost_per_million: float = 0.0
    completion_cost_per_million: float = 0.0

    @classmethod
    def of(cls, provider: ParsedProvider, **settings: Any) -> JudgeConfig:
        reasoning = is_reasoning_judge(
            provider.raw_spec or provider.model, settings.get("reasoning_effort")
        )
        defaults = {
            "max_concurrency": {"local_hf": 1, "cli": 2}.get(provider.kind, 4),
            "max_tokens": REASONING_JUDGE_MAX_TOKENS if reasoning else DEFAULT_JUDGE_MAX_TOKENS,
        }
        return cls(
            provider.model or (f"cli:{provider.cli_id}" if provider.cli_id else ""),
            provider.base_url,
            provider.api_key,
            provider.kind,
            provider.raw_spec,
            **{**defaults, **settings},
        )

    @property
    def provider(self) -> ParsedProvider:
        spec = self.raw_spec or self.model
        named = "" if self.model.startswith("cli:") else self.model
        return providers.make_provider(
            spec, self.provider_kind, named, self.base_url, self.api_key, named=spec
        )


@dataclass(frozen=True)
class JudgeReply(Generic[T]):
    value: T | None = None
    text: str = ""
    usage: Mapping[str, int] = field(default_factory=dict)
    error: str | None = None
    finish_reason: str | None = None

    @property
    def score(self) -> T | None:
        return self.value


class Judge:
    needs: CapabilityName = "rubric_facts"
    context = "rubric/reward judging"
    announces = True
    stops_on: tuple[type[BaseException], ...] = (ActuatorRefusal,)

    def __init__(
        self,
        config: JudgeConfig,
        *,
        transport: Transport | None = None,
        spend_ledger: SpendLedger | None = None,
    ) -> None:
        provider = config.provider
        providers.require_capability(provider.raw_spec, self.needs, context=self.context)
        if transport is None:
            providers.require_cli_isolation(provider, context=self.context)
            if self.announces:
                providers.emit_egress_notice(provider)
            if not config.model:
                found = providers.discover_openai_model(
                    provider.base_url, api_key=provider.api_key, timeout=config.timeout
                )
                provider = dataclasses.replace(provider, model=found)
        self.config = config
        self.provider = provider
        self.model_name = provider.model or f"cli:{provider.cli_id}"
        self.total_tokens = 0
        self._transport = transport
        self._spend_ledger = spend_ledger
        self._lock = threading.Lock()

    def ask(
        self,
        messages: str | Sequence[Mapping[str, Any]],
        read: Callable[[str], T | None],
        *,
        reads: str = "judge verdict",
        max_tokens: int | None = None,
    ) -> JudgeReply[T]:
        c = self.config
        limit = max_tokens or c.max_tokens
        prices = (
            {
                "input_per_1m_usd": c.prompt_cost_per_million,
                "output_per_1m_usd": c.completion_cost_per_million,
            }
            if c.prompt_cost_per_million > 0 or c.completion_cost_per_million > 0
            else {}
        )
        for attempt in range(2):
            found: list[T | None] = [None]
            try:
                with use_spend_ledger(self._spend_ledger or active_spend_ledger()):
                    reply = providers.complete(
                        self.provider,
                        messages,
                        temperature=c.temperature,
                        max_tokens=limit,
                        timeout=c.timeout,
                        max_retries=c.max_retries,
                        reasoning_effort=c.reasoning_effort,
                        mask_pii=c.mask_pii,
                        emit_notice=False,
                        on_response=lambda text: found.__setitem__(0, read(text)) or found[0],
                        transport=self._transport,
                        **prices,
                    )
            except self.stops_on:
                raise
            except Exception as exc:
                return JudgeReply(error=f"{type(exc).__name__}: {exc}")
            with self._lock:
                self.total_tokens += reply.usage["total_tokens"]
            if found[0] is not None:
                return JudgeReply(found[0], reply.text, reply.usage, None, reply.finish_reason)
            truncated = reply.finish_reason == "length" or has_unclosed_thinking(reply.text)
            if attempt == 0 and truncated and limit < _MAX_REASONING_RETRY_TOKENS:
                limit = min(_MAX_REASONING_RETRY_TOKENS, max(REASONING_JUDGE_MAX_TOKENS, limit * 2))
                continue
            why = (
                f"truncated {reads} at max_tokens={limit}" if truncated else f"unparseable {reads}"
            )
            return JudgeReply(
                None, reply.text, reply.usage, f"{why}: {reply.text[:120]!r}", reply.finish_reason
            )
        return JudgeReply(error=f"unparseable {reads}")

    def map(
        self,
        fn: Callable[[T], R],
        items: Iterable[T],
        *,
        label: str = "",
        progress_interval_s: float = 10.0,
    ) -> list[R]:
        return parallel_map(
            fn,
            items,
            workers=self.config.max_concurrency,
            label=label,
            interval_s=progress_interval_s,
        )


def _answer_candidates(text: str | None) -> tuple[str, ...]:
    raw = (text or "").strip()
    if not raw:
        return ()
    answer = split_thinking(raw)[1].strip()
    return (answer, raw) if answer and answer != raw else (raw,)


def extract_json_object(text: str | None) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for cand in _answer_candidates(text):
        for whole in (cand, extract_fenced_block(cand, languages=("json",)) or ""):
            with contextlib.suppress(ValueError):
                doc = json.loads(whole)
                if isinstance(doc, dict):
                    return doc
        found: dict[str, Any] | None = None
        at = cand.find("{")
        while at != -1:
            try:
                decoded, at = decoder.raw_decode(cand, at)
                if isinstance(decoded, dict):
                    found = decoded
            except ValueError:
                at += 1
            at = cand.find("{", at)
        if found is not None:
            return found
    return None


def verdict_line(text: str, labels: Mapping[str, T], called: str = "VERDICT|LABEL") -> T | None:
    bold = r"\s*(?:\*\*)?"
    hits = re.findall(
        rf"(?:^|\n){bold}(?:{called})(?:\*\*)?\s*[:=-]{bold}\s*(?:\[\[)?({'|'.join(labels)})\b",
        text,
        re.IGNORECASE,
    )
    return labels[hits[-1].upper()] if hits else None


def read_verdict(
    text: str,
    labels: Mapping[str, T],
    *,
    keys: Sequence[str] = ("verdict", "label"),
    names: Mapping[str, T] | None = None,
) -> T | None:
    called = "VERDICT|LABEL" if "label" in keys else "VERDICT"
    combined = {**(names or {}), **labels}
    for cand in _answer_candidates(text):
        if cand.startswith("{") and cand.endswith("}"):
            doc = extract_json_object(cand) or {}
            said = next((str(doc[k]).strip().upper() for k in keys if doc.get(k)), "")
            if said in labels:
                return labels[said]
        label = verdict_line(cand, labels, called)
        if label is not None:
            return label
        hits = re.findall(rf"\[\[\s*({'|'.join(labels)})\s*\]\]", cand, re.IGNORECASE)
        if hits:
            return labels[hits[-1].upper()]
        last = cand.rpartition("\n")[2].strip("*.:! ").upper()
        if last in combined:
            return combined[last]
    return None


def parse_judge_spec(
    spec: str,
    *,
    criteria: str | None = None,
    allow_safety_only: bool = False,
    mask_pii: bool = False,
    reasoning_effort: str | None = None,
) -> JudgeConfig:
    target = (judge_target(spec) or spec).strip()
    if not target or target == "judge:":
        raise ActuatorRefusal(
            "Empty judge specification. Pass --judge cli:claude, ollama/<model>, vllm/<model>, "
            "or an API model such as openai/gpt-4o-mini."
        )
    if not allow_safety_only:
        providers.require_capability(target, "pairwise", context="pairwise/general judging")
    return JudgeConfig.of(
        providers.parse_provider_spec(target),
        rubric=text_or_file(criteria, "Criteria"),
        mask_pii=mask_pii,
        reasoning_effort=reasoning_effort,
    )


@dataclass(frozen=True)
class PairwiseJudgeItem:
    index: int
    forward_choice: str | None
    swapped_choice: str | None
    forward_winner: str | None
    swapped_winner: str | None
    outcome: str
    consistent: bool
    position_bias_flipped: bool = False
    original_chars: int = 0
    trained_chars: int = 0
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        doc = dataclasses.asdict(self)
        if not self.error:
            del doc["error"]
        return doc


@dataclass(frozen=True)
class PairwiseJudgeVerdict:
    wins: int
    losses: int
    errors: int
    items: tuple[PairwiseJudgeItem, ...]
    document: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return dict(self.document)


class PairwiseJudge(Judge):
    needs: CapabilityName = "pairwise"
    context = "pairwise judging"

    def _choose(self, row: Mapping[str, Any], first: str, second: str) -> JudgeReply[str]:
        ref = row.get("reference")
        fields = {
            "criteria": self.config.rubric or load_prompt("pairwise_criteria"),
            "prompt": str(row.get("prompt", "")),
            "reference": f"\nReference answer (for context):\n{ref}\n" if ref else "",
            "response_a": first,
            "response_b": second,
        }
        return self.ask(
            providers.render_template(load_prompt("pairwise"), fields), parse_pairwise_choice
        )

    def judge_row(self, indexed: tuple[int, Mapping[str, Any]]) -> tuple[PairwiseJudgeItem, dict]:
        index, row = indexed
        original = str(row.get("original", ""))
        trained = str(row.get("trained", ""))
        if not original.strip() and not trained.strip():
            return PairwiseJudgeItem(index, "TIE", "TIE", "tie", "tie", "tie", True), dict.fromkeys(
                _USAGE_KEYS, 0
            )
        forward = self._choose(row, original, trained)
        swapped = self._choose(row, trained, original) if forward.usage else forward
        first = {"A": "original", "B": "trained", "TIE": "tie"}.get(forward.value or "")
        second = {"A": "trained", "B": "original", "TIE": "tie"}.get(swapped.value or "")
        outcome = first if first == second else "tie"
        error = None
        if first is None or second is None:
            outcome = "error"
            error = (
                swapped.error
                if not swapped.usage
                else f"unparseable judge verdict (forward={forward.value!r}, swapped={swapped.value!r})"
            )
        item = PairwiseJudgeItem(
            index,
            forward.value,
            swapped.value,
            first,
            second,
            outcome,
            error is None and first == second,
            error is None and first != second,
            len(original),
            len(trained),
            error,
        )
        calls = [{**r.usage, "calls": 1} for r in (forward, swapped) if r.usage]
        return item, {k: sum(c[k] for c in calls) for k in _USAGE_KEYS}


def parse_pairwise_choice(text: str) -> str | None:
    choice = read_verdict(text, _CHOICES, keys=("verdict", "winner"), names=_CHOICE_NAMES)
    if choice is not None:
        return choice
    for cand in _answer_candidates(text):
        hits = _WINNER_RE.findall(cand)
        if hits:
            return hits[-1].upper()
    return None


def _length_bias(items: Sequence[PairwiseJudgeItem], win_rate: float) -> dict[str, Any]:
    original = sum(i.original_chars for i in items)
    trained = sum(i.trained_chars for i in items)
    ratio = trained / original if original else float(trained or 1)
    corr = 0.0
    controlled = win_rate
    longer = [math.log((i.trained_chars + 1) / (i.original_chars + 1)) for i in items]
    won = [{"trained": 1.0, "tie": 0.5}.get(i.outcome, 0.0) for i in items]
    if len(set(longer)) > 1:
        if len(set(won)) > 1:
            corr = statistics.correlation(longer, won)
        if len(items) >= 4:
            controlled = max(0.0, min(1.0, statistics.linear_regression(longer, won).intercept))
    warning = (
        f"Candidate responses are {ratio:.2f}x longer than base responses on average and longer "
        f"responses correlate with judge wins (r={corr:+.2f}; raw win rate {win_rate:.1%} vs "
        f"length-controlled {controlled:.1%})."
        if ratio >= 1.25 and (corr >= 0.25 or win_rate - controlled >= 0.08)
        else None
    )
    return {
        "length_controlled_win_rate": controlled,
        "mean_length_ratio": ratio,
        "length_win_correlation": corr,
        "verbosity_bias_warning": warning,
    }


def evaluate_pairwise(
    examples: Sequence[Mapping[str, Any]],
    config: JudgeConfig | str,
    *,
    criteria: str | None = None,
    max_items: int | None = None,
    mask_pii: bool = False,
    alpha: float = ALPHA,
    transport: Transport | None = None,
    fail_on_judge_fault: bool = True,
) -> PairwiseJudgeVerdict:
    if isinstance(config, str):
        config = parse_judge_spec(config, criteria=criteria, mask_pii=mask_pii)
    elif criteria is not None:
        config = dataclasses.replace(config, rubric=text_or_file(criteria, "Criteria"))
    judge = PairwiseJudge(config, transport=transport)
    chosen = examples[:max_items] if max_items and max_items > 0 else examples
    judged = judge.map(judge.judge_row, enumerate(chosen), label=f"Pairwise ({judge.model_name})")
    items = tuple(item for item, _ in judged)
    scored = [i for i in items if i.outcome != "error"]
    errored = [i for i in items if i.outcome == "error"]
    non_empty = sum(1 for i in items if i.original_chars or i.trained_chars)
    if fail_on_judge_fault and errored and non_empty:
        raise_on_judge_fault(
            judge.model_name,
            len(errored),
            non_empty,
            context="pairwise judging",
            sample_error=errored[0].error,
        )
    wins, losses, ties = map([i.outcome for i in items].count, ("trained", "original", "tie"))
    n = len(scored)
    decided = wins + losses
    flipped = sum(i.position_bias_flipped for i in items)
    consistency = (n - flipped) / n if n else float(not items)
    win_rate = (wins + 0.5 * ties) / n if n else 0.0
    p_reg, p_two = mcnemar_exact(gains=wins, losses=losses)
    p_imp = mcnemar_exact(gains=losses, losses=wins)[0]
    verdict = (
        ("regressed" if losses > wins else "improved")
        if min(p_reg, p_imp) <= alpha
        else "inconclusive"
    )
    signs = sign_test(wins, losses, ties, alpha=alpha) if n else {}
    win_ci = (
        list(wilson_interval(wins, decided, alpha=alpha))
        if decided
        else ([0.5, 0.5] if n else [0.0, 0.0])
    )
    doc = {
        "model": judge.model_name,
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "errors": len(errored),
        "inconsistent_pairs": flipped,
        "consistency_rate": consistency,
        "position_consistency": consistency,
        "win_rate": win_rate,
        "tie_rate": ties / n if n else 0.0,
        "loss_rate": losses / n if n else 0.0,
        "win_or_tie_rate": (wins + ties) / n if n else 0.0,
        "p_regression": p_reg,
        "p_improvement": p_imp,
        "p_two_sided": p_two,
        "delta": signs.get("delta", 0.0),
        "interval": signs.get("interval", [0.0, 0.0]),
        "win_rate_ci": win_ci,
        "verdict": verdict,
        **_length_bias(scored, win_rate),
        "alpha": alpha,
        "criteria": config.rubric or load_prompt("pairwise_criteria"),
        "usage": {k: sum(u[k] for _, u in judged) for k in _USAGE_KEYS},
        "items": [i.as_dict() for i in items],
    }
    return PairwiseJudgeVerdict(wins, losses, len(errored), items, doc)
