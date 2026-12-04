"""Optional blind pairwise LLM-as-a-Judge with A/B position-swap debiasing.

Supports ``--eval judge:<model_or_endpoint>`` over any OpenAI-compatible chat
completions endpoint (local vLLM, Ollama, or remote API key) using only the
Python standard library (``urllib.request``).

**Position-swap debiasing:** Every unseen example is judged twice — once with
``(A = original, B = trained)`` and once with ``(A = trained, B = original)``.
A pair counts as a win or loss **only** when both passes agree on the same
model; any order-inconsistent pair is recorded as a tie and counted toward
``inconsistent_pairs``. The aggregate verdict uses the exact conditional McNemar
test (:func:`actuator.eval.stats.mcnemar_exact`) on consistent wins vs. losses.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.spec import judge_target
from actuator.eval.stats import (
    ALPHA,
    mcnemar_exact,
    sign_test,
    significant_improvement,
    significant_regression,
)

__all__ = [
    "DEFAULT_CRITERIA",
    "DEFAULT_PAIRWISE_TEMPLATE",
    "JudgeConfig",
    "PairwiseJudgeItem",
    "PairwiseJudgeVerdict",
    "evaluate_pairwise",
    "parse_judge_spec",
    "parse_pairwise_choice",
    "render_judge_prompt",
]

DEFAULT_CRITERIA = (
    "Judge which assistant response better answers the user prompt. Prioritize "
    "correctness, instruction following, completeness, and clarity over length or style."
)

DEFAULT_PAIRWISE_TEMPLATE = """You are an impartial evaluator comparing two model responses to the same prompt.
{criteria}

User prompt:
{prompt}
{reference_block}
Response A:
{response_a}

Response B:
{response_b}

Briefly compare Response A and Response B, then end with a final line in exactly one of these three formats:
VERDICT: A
VERDICT: B
VERDICT: TIE"""


@dataclass(frozen=True)
class JudgeConfig:
    """Connection and grading configuration for an OpenAI-compatible pairwise judge."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    timeout: float = 60.0
    max_retries: int = 2
    temperature: float = 0.0
    max_tokens: int = 256
    criteria: str = DEFAULT_CRITERIA
    concurrency: int = 4

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "concurrency": self.concurrency,
        }


def parse_judge_spec(
    spec: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    criteria: str = DEFAULT_CRITERIA,
) -> JudgeConfig:
    """Parse ``judge:<model_or_endpoint>`` (or a bare target) into :class:`JudgeConfig`.

    Accepted forms:
    - ``judge:gpt-4o-mini`` (uses ``OPENAI_BASE_URL`` / OpenAI API + ``OPENAI_API_KEY``)
    - ``judge:ollama/llama3.1`` or ``judge:ollama:qwen3:8b`` (uses ``OLLAMA_HOST`` or localhost:11434)
    - ``judge:http://localhost:8000/v1#Qwen/Qwen2.5-72B-Instruct`` (explicit endpoint + model)
    - ``judge:Qwen/Qwen2.5-72B-Instruct@http://localhost:8000/v1`` (model@endpoint)
    - ``judge:http://localhost:8000/v1`` (endpoint only; model discovered via ``/models`` if needed)
    """
    raw = judge_target(spec)
    target = (raw if raw is not None else spec).strip()
    if not target:
        raise ActuatorRefusal(
            "Empty judge specification. Pass --eval judge:<model> (for example "
            "judge:gpt-4o-mini, judge:ollama/llama3.1, or judge:model@http://localhost:8000/v1)."
        )

    resolved_url = base_url
    resolved_key = api_key
    model = target

    if target.startswith(("http://", "https://")):
        if "#" in target:
            resolved_url, model = target.split("#", 1)
        else:
            resolved_url, model = target, ""
    elif "@http://" in target or "@https://" in target:
        model, resolved_url = target.split("@", 1)
    elif target.startswith("ollama/"):
        model = target.removeprefix("ollama/")
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        resolved_url = resolved_url or (host if host.endswith("/v1") else f"{host}/v1")
        resolved_key = resolved_key if resolved_key is not None else "ollama"
    elif target.startswith("ollama:"):
        model = target.removeprefix("ollama:")
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        resolved_url = resolved_url or (host if host.endswith("/v1") else f"{host}/v1")
        resolved_key = resolved_key if resolved_key is not None else "ollama"

    resolved_url = (
        resolved_url
        or os.environ.get("ACTUATOR_JUDGE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    if resolved_key is None:
        resolved_key = (
            os.environ.get("ACTUATOR_JUDGE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
    return JudgeConfig(
        model=model.strip(),
        base_url=resolved_url,
        api_key=resolved_key,
        criteria=criteria,
    )


def render_judge_prompt(
    *,
    prompt: str,
    response_a: str,
    response_b: str,
    reference: str | None = None,
    criteria: str = DEFAULT_CRITERIA,
    template: str = DEFAULT_PAIRWISE_TEMPLATE,
) -> str:
    """Render the pairwise prompt with single-pass placeholder substitution.

    Single-pass regex replacement guarantees literal braces in user JSON prompts
    never crash formatting and placeholder strings inside one response never pull
    in another field.
    """
    reference_block = (
        f"\nReference answer (for context):\n{reference}\n" if reference else ""
    )
    fields = {
        "criteria": criteria,
        "prompt": prompt,
        "reference_block": reference_block,
        "response_a": response_a,
        "response_b": response_b,
    }
    pattern = re.compile(r"\{(" + "|".join(map(re.escape, fields)) + r")\}")
    return pattern.sub(lambda match: str(fields[match.group(1)]), template)


_VERDICT_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?VERDICT(?:\*\*)?\s*[:=-]\s*(?:\*\*)?\s*(?:\[\[)?(A|B|TIE)(?:\]\])?(?:\*\*)?\b",
    re.IGNORECASE,
)
_BRACKET_RE = re.compile(r"\[\[\s*(A|B|TIE)\s*\]\]", re.IGNORECASE)
_WINNER_PHRASE_RE = re.compile(
    r"\b(?:winner|better(?:\s+response)?|choice)\s*(?:is|:)\s*(?:response\s+)?(A|B|TIE)\b",
    re.IGNORECASE,
)


def parse_pairwise_choice(text: str) -> str | None:
    """Extract ``'A'``, ``'B'``, or ``'TIE'`` from a judge completion, else ``None``."""
    stripped = (text or "").strip()
    if not stripped:
        return None
    # 1. Structured JSON payload if judge responded in JSON.
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            raw = str(parsed.get("verdict") or parsed.get("winner") or "").strip().upper()
            if raw in ("A", "B", "TIE"):
                return raw
    # 2. Explicit VERDICT: A|B|TIE line (take the last match if reasoning quoted examples).
    verdict_matches = _VERDICT_LINE_RE.findall(stripped)
    if verdict_matches:
        return verdict_matches[-1].upper()
    # 3. [[A]] / [[B]] / [[TIE]] bracketed token.
    bracket_matches = _BRACKET_RE.findall(stripped)
    if bracket_matches:
        return bracket_matches[-1].upper()
    # 4. Standalone final line ("A", "B", "TIE", "Response A", "Response B").
    last_line = stripped.splitlines()[-1].strip().strip("*.:! ")
    if last_line.upper() in ("A", "B", "TIE"):
        return last_line.upper()
    if last_line.upper() in ("RESPONSE A", "ASSISTANT A"):
        return "A"
    if last_line.upper() in ("RESPONSE B", "ASSISTANT B"):
        return "B"
    # 5. "Winner: A" / "Better response is B" phrase.
    phrase_matches = _WINNER_PHRASE_RE.findall(stripped)
    if phrase_matches:
        return phrase_matches[-1].upper()
    return None


@dataclass(frozen=True)
class PairwiseJudgeItem:
    """Position-swapped pairwise judgement for one unseen prompt."""

    index: int
    forward_choice: str | None
    """Raw choice on ``(A=original, B=trained)``: ``A`` | ``B`` | ``TIE`` | ``None``."""

    swapped_choice: str | None
    """Raw choice on ``(A=trained, B=original)``: ``A`` | ``B`` | ``TIE`` | ``None``."""

    forward_winner: str | None
    """Mapped winner on forward pass: ``trained`` | ``original`` | ``tie`` | ``None``."""

    swapped_winner: str | None
    """Mapped winner on swapped pass: ``trained`` | ``original`` | ``tie`` | ``None``."""

    outcome: str
    """Debiased outcome: ``trained`` | ``original`` | ``tie`` | ``error``."""

    consistent: bool
    position_bias_flipped: bool = False
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "forward_choice": self.forward_choice,
            "swapped_choice": self.swapped_choice,
            "forward_winner": self.forward_winner,
            "swapped_winner": self.swapped_winner,
            "outcome": self.outcome,
            "consistent": self.consistent,
            "position_bias_flipped": self.position_bias_flipped,
            **({"error": self.error} if self.error else {}),
        }


@dataclass(frozen=True)
class PairwiseJudgeVerdict:
    """Aggregate blind pairwise LLM judge result with exact McNemar statistics."""

    model: str
    n: int
    wins: int
    losses: int
    ties: int
    errors: int
    inconsistent_pairs: int
    consistency_rate: float
    win_rate: float
    p_regression: float
    p_improvement: float
    p_two_sided: float
    delta: float
    interval: tuple[float, float]
    verdict: str
    """``improved`` | ``regressed`` | ``inconclusive``."""

    alpha: float = ALPHA
    usage: Mapping[str, int] = field(default_factory=dict, hash=False)
    items: tuple[PairwiseJudgeItem, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "n": self.n,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "errors": self.errors,
            "inconsistent_pairs": self.inconsistent_pairs,
            "consistency_rate": self.consistency_rate,
            "win_rate": self.win_rate,
            "p_regression": self.p_regression,
            "p_improvement": self.p_improvement,
            "p_two_sided": self.p_two_sided,
            "delta": self.delta,
            "interval": list(self.interval),
            "verdict": self.verdict,
            "alpha": self.alpha,
            "usage": dict(self.usage),
            "items": [item.as_dict() for item in self.items],
        }


def _discover_model(config: JudgeConfig) -> str:
    """Query ``GET /models`` on a local OpenAI-compatible server when no model name was given."""
    url = f"{config.base_url}/models"
    headers = {"Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=config.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise ActuatorRefusal(
            f"Could not discover a judge model from {url}: {exc}. Pass an explicit model "
            f"name such as --eval judge:<model>@{config.base_url}."
        ) from exc
    data = payload.get("data") or []
    if not data or not isinstance(data[0], Mapping) or not data[0].get("id"):
        raise ActuatorRefusal(
            f"Endpoint {url} returned no models. Pass an explicit model name with --eval judge:<model>."
        )
    return str(data[0]["id"])


def _http_complete(
    config: JudgeConfig, model_name: str, messages: Sequence[Mapping[str, str]]
) -> tuple[str, dict[str, int]]:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint with bounded retries."""
    url = f"{config.base_url}/chat/completions"
    body = json.dumps(
        {
            "model": model_name,
            "messages": list(messages),
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    last_exc: Exception | None = None
    for attempt in range(config.max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=config.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("judge endpoint returned empty choices")
            message = choices[0].get("message") or {}
            text = str(message.get("content") or "")
            raw_usage = data.get("usage") or {}
            usage = {
                "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
                "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
                "total_tokens": int(raw_usage.get("total_tokens") or 0),
            }
            return text, usage
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < config.max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {exc.code} from judge endpoint {url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if attempt < config.max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            raise RuntimeError(f"judge request to {url} failed: {exc}") from exc
    raise RuntimeError(f"judge request failed: {last_exc}")


def _map_forward(choice: str | None) -> str | None:
    """Map choice from ``(A=original, B=trained)`` to winner."""
    if choice == "A":
        return "original"
    if choice == "B":
        return "trained"
    if choice == "TIE":
        return "tie"
    return None


def _map_swapped(choice: str | None) -> str | None:
    """Map choice from ``(A=trained, B=original)`` to winner."""
    if choice == "A":
        return "trained"
    if choice == "B":
        return "original"
    if choice == "TIE":
        return "tie"
    return None


def evaluate_pairwise(
    examples: Sequence[Mapping[str, Any]],
    config: JudgeConfig | str,
    *,
    alpha: float = ALPHA,
    complete_fn: Callable[[Sequence[Mapping[str, str]]], str | tuple[str, Mapping[str, int]]]
    | None = None,
) -> PairwiseJudgeVerdict:
    """Run blind A/B position-swapped pairwise evaluation and compute exact McNemar verdict.

    Each entry in ``examples`` must hold ``prompt``, ``original``, and ``trained``
    (and optionally ``reference``). Every pair is evaluated in both orders:
    ``(A=original, B=trained)`` and ``(A=trained, B=original)``. Order-inconsistent
    pairs are marked as ``tie`` so position bias never inflates wins or losses.
    """
    cfg = parse_judge_spec(config) if isinstance(config, str) else config
    model_name = cfg.model
    if not model_name and complete_fn is None:
        model_name = _discover_model(cfg)
    if not model_name:
        model_name = "custom-judge"

    def call_judge(user_prompt: str) -> tuple[str, dict[str, int]]:
        messages = [{"role": "user", "content": user_prompt}]
        if complete_fn is not None:
            result = complete_fn(messages)
            if isinstance(result, tuple):
                text, raw_usage = result
                return str(text), {
                    "prompt_tokens": int(raw_usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(raw_usage.get("completion_tokens", 0)),
                    "total_tokens": int(raw_usage.get("total_tokens", 0)),
                }
            return str(result), {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return _http_complete(cfg, model_name, messages)

    def grade_one(pair: tuple[int, Mapping[str, Any]]) -> tuple[PairwiseJudgeItem, dict[str, int]]:
        idx, row = pair
        prompt_text = str(row.get("prompt", ""))
        original_text = str(row.get("original", ""))
        trained_text = str(row.get("trained", ""))
        reference = row.get("reference")
        ref_str = None if reference is None else str(reference)

        forward_prompt = render_judge_prompt(
            prompt=prompt_text,
            response_a=original_text,
            response_b=trained_text,
            reference=ref_str,
            criteria=cfg.criteria,
        )
        swapped_prompt = render_judge_prompt(
            prompt=prompt_text,
            response_a=trained_text,
            response_b=original_text,
            reference=ref_str,
            criteria=cfg.criteria,
        )
        usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        try:
            fwd_raw, u1 = call_judge(forward_prompt)
            usage_acc["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage_acc[key] += u1[key]
            swp_raw, u2 = call_judge(swapped_prompt)
            usage_acc["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage_acc[key] += u2[key]
        except Exception as exc:
            return (
                PairwiseJudgeItem(
                    index=idx,
                    forward_choice=None,
                    swapped_choice=None,
                    forward_winner=None,
                    swapped_winner=None,
                    outcome="error",
                    consistent=False,
                    error=str(exc),
                ),
                usage_acc,
            )

        fwd_choice = parse_pairwise_choice(fwd_raw)
        swp_choice = parse_pairwise_choice(swp_raw)
        fwd_winner = _map_forward(fwd_choice)
        swp_winner = _map_swapped(swp_choice)

        if fwd_winner is None or swp_winner is None:
            return (
                PairwiseJudgeItem(
                    index=idx,
                    forward_choice=fwd_choice,
                    swapped_choice=swp_choice,
                    forward_winner=fwd_winner,
                    swapped_winner=swp_winner,
                    outcome="error",
                    consistent=False,
                    error=f"unparseable judge verdict (forward={fwd_choice!r}, swapped={swp_choice!r})",
                ),
                usage_acc,
            )

        if fwd_winner == swp_winner:
            return (
                PairwiseJudgeItem(
                    index=idx,
                    forward_choice=fwd_choice,
                    swapped_choice=swp_choice,
                    forward_winner=fwd_winner,
                    swapped_winner=swp_winner,
                    outcome=fwd_winner,
                    consistent=True,
                    position_bias_flipped=False,
                ),
                usage_acc,
            )
        # Order-inconsistent pair -> tie (position bias neutralized).
        return (
            PairwiseJudgeItem(
                index=idx,
                forward_choice=fwd_choice,
                swapped_choice=swp_choice,
                forward_winner=fwd_winner,
                swapped_winner=swp_winner,
                outcome="tie",
                consistent=False,
                position_bias_flipped=True,
            ),
            usage_acc,
        )

    indexed = list(enumerate(examples))
    if not indexed:
        return PairwiseJudgeVerdict(
            model=model_name,
            n=0,
            wins=0,
            losses=0,
            ties=0,
            errors=0,
            inconsistent_pairs=0,
            consistency_rate=1.0,
            win_rate=0.0,
            p_regression=1.0,
            p_improvement=1.0,
            p_two_sided=1.0,
            delta=0.0,
            interval=(0.0, 0.0),
            verdict="inconclusive",
            alpha=alpha,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0},
            items=(),
        )

    workers = max(1, min(int(cfg.concurrency), len(indexed)))
    if workers == 1 or complete_fn is not None:
        results = [grade_one(pair) for pair in indexed]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(grade_one, indexed))

    items = tuple(item for item, _ in results)
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
    for _, u in results:
        for key in total_usage:
            total_usage[key] += u[key]

    wins = sum(1 for item in items if item.outcome == "trained")
    losses = sum(1 for item in items if item.outcome == "original")
    ties = sum(1 for item in items if item.outcome == "tie")
    errors = sum(1 for item in items if item.outcome == "error")
    inconsistent = sum(1 for item in items if item.position_bias_flipped)
    n = wins + losses + ties
    consistency_rate = (n - inconsistent) / n if n else 0.0
    win_rate = (wins + 0.5 * ties) / n if n else 0.0

    if n == 0:
        p_reg = p_imp = p_two = 1.0
        delta = 0.0
        interval = (0.0, 0.0)
        verdict = "inconclusive"
    else:
        st = sign_test(wins, losses, ties, alpha=alpha)
        p_reg, p_two = mcnemar_exact(gains=wins, losses=losses)
        p_imp = mcnemar_exact(gains=losses, losses=wins)[0]
        delta = float(st["delta"])
        interval = (float(st["interval"][0]), float(st["interval"][1]))
        if not significant_regression(better=0, worse=n, alpha=alpha):
            verdict = "inconclusive"
        elif significant_regression(better=wins, worse=losses, alpha=alpha):
            verdict = "regressed"
        elif significant_improvement(better=wins, worse=losses, alpha=alpha):
            verdict = "improved"
        else:
            verdict = "inconclusive"

    return PairwiseJudgeVerdict(
        model=model_name,
        n=n,
        wins=wins,
        losses=losses,
        ties=ties,
        errors=errors,
        inconsistent_pairs=inconsistent,
        consistency_rate=consistency_rate,
        win_rate=win_rate,
        p_regression=p_reg,
        p_improvement=p_imp,
        p_two_sided=p_two,
        delta=delta,
        interval=interval,
        verdict=verdict,
        alpha=alpha,
        usage=total_usage,
        items=items,
    )
