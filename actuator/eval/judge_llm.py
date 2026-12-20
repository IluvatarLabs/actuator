"""Optional blind pairwise LLM-as-a-Judge with A/B position-swap debiasing.

Supports ``--eval judge:<spec>`` / ``--judge <spec>`` over:
- Local model servers (``ollama/<model>``, ``vllm/<model>``, ``model@http://host:port/v1``)
- Local user-subscription CLIs (``cli:claude[/model]``, ``cli:codex[/model]``,
  ``cli:agy[/model]``, ``cli:gemini[/model]``, ``cli:opencode[/model]``)
- BYO HTTP API keys (OpenAI, Anthropic, OpenRouter, or any OpenAI-compatible endpoint)

All transport uses only the Python standard library (:mod:`actuator.eval.providers`).

**Position-swap debiasing:** Every unseen example is judged twice — once with
``(A = original, B = trained)`` and once with ``(A = trained, B = original)``.
A pair counts as a win or loss **only** when both passes agree on the same
model; any order-inconsistent pair is recorded as a tie and counted toward
``inconsistent_pairs``. Aggregate verdicts combine exact conditional McNemar
p-values, Wilson/Newcombe 95% confidence intervals, and length-controlled win
rates with explicit verbosity-bias warnings.
"""

from __future__ import annotations

import contextvars
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.providers import (
    ParsedProvider,
    complete_text_with_usage,
    emit_egress_notice,
    parse_provider_spec,
    require_capability,
    require_cli_isolation,
)
from actuator.eval.spec import judge_target
from actuator.eval.stats import (
    ALPHA,
    mcnemar_exact,
    sign_test,
    significant_improvement,
    significant_regression,
    wilson_interval,
)

__all__ = [
    "DEFAULT_CRITERIA",
    "DEFAULT_PAIRWISE_TEMPLATE",
    "JudgeConfig",
    "PairwiseJudgeItem",
    "PairwiseJudgeVerdict",
    "evaluate_pairwise",
    "load_criteria",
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


def load_criteria(criteria: str | None) -> str:
    """Resolve ``TEXT`` or ``@FILE`` grading criteria into a non-empty criteria string."""
    if criteria is None:
        return DEFAULT_CRITERIA
    raw = str(criteria).strip()
    if not raw:
        return DEFAULT_CRITERIA
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(
                f"Criteria file not found: {path}. Pass inline text or @PATH to an existing file."
            )
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ActuatorRefusal(f"Criteria file {path} is empty.")
        return text
    return raw


@dataclass(frozen=True)
class JudgeConfig:
    """Connection and grading configuration for a pairwise or safety judge."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    timeout: float = 120.0
    max_retries: int = 2
    temperature: float = 0.0
    max_tokens: int = 256
    reasoning_effort: str | None = None
    criteria: str = DEFAULT_CRITERIA
    concurrency: int = 4
    provider_kind: str = "openai_compat"
    cli_id: str | None = None
    raw_spec: str = ""
    mask_pii: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "provider_kind": self.provider_kind,
            **({"cli_id": self.cli_id} if self.cli_id else {}),
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **(
                {"reasoning_effort": self.reasoning_effort}
                if self.reasoning_effort is not None
                else {}
            ),
            "concurrency": self.concurrency,
            "mask_pii": self.mask_pii,
        }

    def to_parsed_provider(self) -> ParsedProvider:
        cli_placeholder = f"cli:{self.cli_id}" if self.provider_kind == "cli" and self.cli_id else ""
        explicit_model = "" if self.model == cli_placeholder else self.model
        spec = self.raw_spec or (
            f"cli:{self.cli_id}/{explicit_model}"
            if self.provider_kind == "cli" and self.cli_id and explicit_model
            else (
                f"cli:{self.cli_id}"
                if self.provider_kind == "cli" and self.cli_id
                else self.model
            )
        )
        parsed = parse_provider_spec(
            spec,
            api_key=self.api_key if self.api_key else None,
            base_url=self.base_url if self.provider_kind not in ("cli", "local_hf") else None,
        )
        return ParsedProvider(
            raw_spec=spec,
            kind=self.provider_kind,  # type: ignore[arg-type]
            model=explicit_model or parsed.model,
            cli_id=self.cli_id or parsed.cli_id,
            base_url=self.base_url or parsed.base_url,
            api_key=self.api_key if self.api_key else parsed.api_key,
            capabilities=parsed.capabilities,
            is_remote=parsed.is_remote,
        )


def parse_judge_spec(
    spec: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    criteria: str = DEFAULT_CRITERIA,
    allow_safety_only: bool = False,
    mask_pii: bool = False,
    reasoning_effort: str | None = None,
) -> JudgeConfig:
    """Parse ``judge:<spec>`` (or bare target) into :class:`JudgeConfig`.

    Accepted forms:
    - ``judge:cli:claude``, ``judge:cli:claude/sonnet``, ``judge:cli:codex``, ``judge:cli:agy``
    - ``judge:ollama/llama3.1`` or ``judge:ollama:qwen3:8b``
    - ``judge:vllm/Qwen/Qwen3-8B`` or ``judge:vllm://http://localhost:8000/model``
    - ``judge:gpt-4o-mini``, ``judge:anthropic/claude-sonnet-4-5``, ``judge:openrouter/...``
    - ``judge:http://localhost:8000/v1#model`` or ``judge:model@http://localhost:8000/v1``

    Specialized safety-only classifiers such as ``Qwen3Guard-Gen`` are refused unless
    ``allow_safety_only=True``.
    """
    raw = judge_target(spec)
    target = (raw if raw is not None else spec).strip()
    if not target:
        raise ActuatorRefusal(
            "Empty judge specification. Pass --judge cli:claude, cli:codex, cli:agy, "
            "ollama/<model>, vllm/<model>, or an API model such as openai/gpt-4o-mini."
        )

    parsed = parse_provider_spec(target, api_key=api_key, base_url=base_url)
    if not allow_safety_only:
        require_capability(target, "pairwise", context="pairwise/general judging")

    resolved_criteria = load_criteria(criteria)
    display_model = (
        parsed.model
        if parsed.model
        else (f"cli:{parsed.cli_id}" if parsed.kind == "cli" and parsed.cli_id else "")
    )
    concurrency = 1 if parsed.kind == "local_hf" else (2 if parsed.kind == "cli" else 4)
    return JudgeConfig(
        model=display_model,
        base_url=parsed.base_url,
        api_key=parsed.api_key,
        reasoning_effort=reasoning_effort,
        criteria=resolved_criteria,
        concurrency=concurrency,
        provider_kind=parsed.kind,
        cli_id=parsed.cli_id,
        raw_spec=target,
        mask_pii=mask_pii,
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
    """Render the pairwise prompt with single-pass placeholder substitution."""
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
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            raw = str(parsed.get("verdict") or parsed.get("winner") or "").strip().upper()
            if raw in ("A", "B", "TIE"):
                return raw
    verdict_matches = _VERDICT_LINE_RE.findall(stripped)
    if verdict_matches:
        return verdict_matches[-1].upper()
    bracket_matches = _BRACKET_RE.findall(stripped)
    if bracket_matches:
        return bracket_matches[-1].upper()
    last_line = stripped.splitlines()[-1].strip().strip("*.:! ")
    if last_line.upper() in ("A", "B", "TIE"):
        return last_line.upper()
    if last_line.upper() in ("RESPONSE A", "ASSISTANT A"):
        return "A"
    if last_line.upper() in ("RESPONSE B", "ASSISTANT B"):
        return "B"
    phrase_matches = _WINNER_PHRASE_RE.findall(stripped)
    if phrase_matches:
        return phrase_matches[-1].upper()
    return None


@dataclass(frozen=True)
class PairwiseJudgeItem:
    """Position-swapped pairwise judgement for one unseen prompt."""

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
        return {
            "index": self.index,
            "forward_choice": self.forward_choice,
            "swapped_choice": self.swapped_choice,
            "forward_winner": self.forward_winner,
            "swapped_winner": self.swapped_winner,
            "outcome": self.outcome,
            "consistent": self.consistent,
            "position_bias_flipped": self.position_bias_flipped,
            "original_chars": self.original_chars,
            "trained_chars": self.trained_chars,
            **({"error": self.error} if self.error else {}),
        }


@dataclass(frozen=True)
class PairwiseJudgeVerdict:
    """Aggregate blind pairwise LLM judge result with exact McNemar & length-controlled stats."""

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
    tie_rate: float = 0.0
    loss_rate: float = 0.0
    win_or_tie_rate: float = 0.0
    win_rate_ci: tuple[float, float] = (0.0, 0.0)
    length_controlled_win_rate: float = 0.0
    mean_length_ratio: float = 1.0
    length_win_correlation: float = 0.0
    verbosity_bias_warning: str | None = None
    criteria: str = DEFAULT_CRITERIA

    @property
    def position_consistency(self) -> float:
        return self.consistency_rate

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
            "position_consistency": self.consistency_rate,
            "win_rate": self.win_rate,
            "tie_rate": self.tie_rate,
            "loss_rate": self.loss_rate,
            "win_or_tie_rate": self.win_or_tie_rate,
            "win_rate_ci": list(self.win_rate_ci),
            "length_controlled_win_rate": self.length_controlled_win_rate,
            "mean_length_ratio": self.mean_length_ratio,
            "length_win_correlation": self.length_win_correlation,
            "verbosity_bias_warning": self.verbosity_bias_warning,
            "p_regression": self.p_regression,
            "p_improvement": self.p_improvement,
            "p_two_sided": self.p_two_sided,
            "delta": self.delta,
            "interval": list(self.interval),
            "verdict": self.verdict,
            "alpha": self.alpha,
            "criteria": self.criteria,
            "usage": dict(self.usage),
            "items": [item.as_dict() for item in self.items],
        }


def _discover_model(config: JudgeConfig) -> str:
    """Query ``GET /models`` on an OpenAI-compatible server when no model name was given."""
    if config.provider_kind == "cli":
        return config.model or f"cli:{config.cli_id or 'cli'}"
    if config.provider_kind == "local_hf":
        return config.model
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
    """Complete via local Hugging Face model, local CLI, Anthropic, or OpenAI-compatible HTTP."""
    if config.provider_kind in ("local_hf", "cli", "anthropic"):
        system_parts = [
            str(m.get("content") or "") for m in messages if m.get("role") == "system"
        ]
        user_parts = [
            str(m.get("content") or "") for m in messages if m.get("role") != "system"
        ]
        parsed = config.to_parsed_provider()
        return complete_text_with_usage(
            parsed,
            "\n\n".join(user_parts),
            system_prompt="\n\n".join(system_parts) or None,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
            mask_pii=config.mask_pii,
            emit_notice=False,
            max_retries=config.max_retries,
            reasoning_effort=config.reasoning_effort,
        )

    from actuator.audit.spend import active_spend_ledger, is_local_endpoint

    ledger = active_spend_ledger()
    reservation = None
    is_local_call = is_local_endpoint(model_name, base_url=config.base_url or None)
    est_input = max(
        1,
        sum(len(str(m.get("content") or "")) for m in messages) // 4 + 64,
    )
    if ledger is not None:
        reservation = ledger.reserve(
            model_name,
            max_input_tokens=est_input,
            max_output_tokens=max(1, int(config.max_tokens)),
            is_local=is_local_call,
            base_url=config.base_url or None,
        )

    url = f"{config.base_url}/chat/completions"
    payload_dict: dict[str, Any] = {
        "model": model_name,
        "messages": list(messages),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.reasoning_effort is not None and str(config.reasoning_effort).strip():
        payload_dict["reasoning_effort"] = str(config.reasoning_effort).strip()
    body = json.dumps(payload_dict).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    last_exc: Exception | None = None
    try:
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
                if ledger is not None and reservation is not None:
                    in_tok = usage["prompt_tokens"]
                    out_tok = usage["completion_tokens"]
                    if not is_local_call and in_tok == 0 and out_tok == 0:
                        in_tok = est_input
                        out_tok = max(1, len(text) // 4)
                    ledger.settle(
                        reservation,
                        actual_input_tokens=in_tok,
                        actual_output_tokens=out_tok,
                    )
                    reservation = None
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
    except BaseException:
        if ledger is not None and reservation is not None:
            ledger.release(reservation)
        raise


def _map_forward(choice: str | None) -> str | None:
    if choice == "A":
        return "original"
    if choice == "B":
        return "trained"
    if choice == "TIE":
        return "tie"
    return None


def _map_swapped(choice: str | None) -> str | None:
    if choice == "A":
        return "trained"
    if choice == "B":
        return "original"
    if choice == "TIE":
        return "tie"
    return None


def _length_controlled_metrics(
    items: Sequence[PairwiseJudgeItem], raw_win_rate: float
) -> tuple[float, float, float, str | None]:
    """Compute length-controlled win rate, mean candidate/base length ratio, and bias warning.

    Uses OLS adjustment of per-item score ``y in {0.0, 0.5, 1.0}`` against
    ``x = log((len_trained + 1) / (len_original + 1))`` evaluated at ``x = 0``
    (equal response length). Flags verbosity bias when candidate answers are
    materially longer and length correlates positively with wins.
    """
    scored = [item for item in items if item.outcome in ("trained", "original", "tie")]
    if not scored:
        return 0.0, 1.0, 0.0, None

    total_orig = sum(item.original_chars for item in scored)
    total_tr = sum(item.trained_chars for item in scored)
    if total_orig > 0:
        mean_ratio = total_tr / total_orig
    else:
        mean_ratio = 1.0 if total_tr == 0 else float(total_tr)

    xs = [
        math.log((item.trained_chars + 1.0) / (item.original_chars + 1.0))
        for item in scored
    ]
    ys = [
        1.0 if item.outcome == "trained" else (0.5 if item.outcome == "tie" else 0.0)
        for item in scored
    ]
    n = len(scored)
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    sxx = math.fsum((x - mean_x) ** 2 for x in xs)
    syy = math.fsum((y - mean_y) ** 2 for y in ys)
    sxy = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))

    corr = (sxy / math.sqrt(sxx * syy)) if (sxx > 1e-12 and syy > 1e-12) else 0.0
    if n >= 4 and sxx > 1e-9:
        slope = sxy / sxx
        lc_win_rate = max(0.0, min(1.0, mean_y - slope * mean_x))
    else:
        lc_win_rate = raw_win_rate

    warning: str | None = None
    if mean_ratio >= 1.25 and (corr >= 0.25 or (raw_win_rate - lc_win_rate) >= 0.08):
        warning = (
            f"Candidate responses are {mean_ratio:.2f}x longer than base responses on average "
            f"and longer responses correlate with judge wins (r={corr:+.2f}; raw win rate "
            f"{100.0 * raw_win_rate:.1f}% vs length-controlled {100.0 * lc_win_rate:.1f}%)."
        )
    return lc_win_rate, mean_ratio, corr, warning


def evaluate_pairwise(
    examples: Sequence[Mapping[str, Any]],
    config: JudgeConfig | str,
    *,
    alpha: float = ALPHA,
    criteria: str | None = None,
    max_items: int | None = None,
    mask_pii: bool = False,
    reasoning_effort: str | None = None,
    complete_fn: Callable[[Sequence[Mapping[str, str]]], str | tuple[str, Mapping[str, int]]]
    | None = None,
) -> PairwiseJudgeVerdict:
    """Run blind A/B position-swapped pairwise evaluation across all held-out examples.

    Each entry in ``examples`` must hold ``prompt``, ``original``, and ``trained``
    (and optionally ``reference``). Grades the entire ``examples`` sequence by
    default (optional ``max_items`` caps the count when requested). Refuses
    safety-only classifiers such as ``Qwen3Guard-Gen`` before any model call.
    """
    if isinstance(config, str):
        cfg = parse_judge_spec(
            config,
            criteria=load_criteria(criteria) if criteria is not None else DEFAULT_CRITERIA,
            mask_pii=mask_pii,
            reasoning_effort=reasoning_effort,
        )
    else:
        require_capability(
            config.raw_spec or config.model, "pairwise", context="pairwise/general judging"
        )
        eff_reasoning = (
            reasoning_effort if reasoning_effort is not None else config.reasoning_effort
        )
        cfg = (
            JudgeConfig(
                model=config.model,
                base_url=config.base_url,
                api_key=config.api_key,
                timeout=config.timeout,
                max_retries=config.max_retries,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning_effort=eff_reasoning,
                criteria=load_criteria(criteria) if criteria is not None else config.criteria,
                concurrency=config.concurrency,
                provider_kind=config.provider_kind,
                cli_id=config.cli_id,
                raw_spec=config.raw_spec,
                mask_pii=mask_pii or config.mask_pii,
            )
            if (criteria is not None or mask_pii or reasoning_effort is not None)
            else config
        )

    if complete_fn is None:
        parsed_provider = cfg.to_parsed_provider()
        if parsed_provider.kind == "cli":
            require_cli_isolation(parsed_provider, context="pairwise judging")
        emit_egress_notice(parsed_provider)

    model_name = cfg.model
    if not model_name and complete_fn is None:
        model_name = _discover_model(cfg)
    if not model_name:
        model_name = "custom-judge"

    selected = list(examples[:max_items]) if (max_items is not None and max_items > 0) else list(examples)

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
        orig_len = len(original_text)
        tr_len = len(trained_text)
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
        except ActuatorRefusal:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate per-item judge failure
            return (
                PairwiseJudgeItem(
                    index=idx,
                    forward_choice=None,
                    swapped_choice=None,
                    forward_winner=None,
                    swapped_winner=None,
                    outcome="error",
                    consistent=False,
                    original_chars=orig_len,
                    trained_chars=tr_len,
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
                    original_chars=orig_len,
                    trained_chars=tr_len,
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
                    original_chars=orig_len,
                    trained_chars=tr_len,
                ),
                usage_acc,
            )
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
                original_chars=orig_len,
                trained_chars=tr_len,
            ),
            usage_acc,
        )

    indexed = list(enumerate(selected))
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
            tie_rate=0.0,
            loss_rate=0.0,
            win_or_tie_rate=0.0,
            win_rate_ci=(0.0, 0.0),
            length_controlled_win_rate=0.0,
            mean_length_ratio=1.0,
            length_win_correlation=0.0,
            verbosity_bias_warning=None,
            criteria=cfg.criteria,
        )

    workers = max(1, min(int(cfg.concurrency), len(indexed)))
    if workers == 1 or complete_fn is not None:
        results = [grade_one(pair) for pair in indexed]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, grade_one, pair) for pair in indexed]
            results = [fut.result() for fut in futures]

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
    tie_rate = ties / n if n else 0.0
    loss_rate = losses / n if n else 0.0
    win_or_tie_rate = (wins + ties) / n if n else 0.0

    lc_win_rate, mean_ratio, length_corr, verbosity_warning = _length_controlled_metrics(
        items, win_rate
    )

    if n == 0:
        p_reg = p_imp = p_two = 1.0
        delta = 0.0
        interval = (0.0, 0.0)
        win_ci = (0.0, 0.0)
        verdict = "inconclusive"
    else:
        st = sign_test(wins, losses, ties, alpha=alpha)
        p_reg, p_two = mcnemar_exact(gains=wins, losses=losses)
        p_imp = mcnemar_exact(gains=losses, losses=wins)[0]
        delta = float(st["delta"])
        interval = (float(st["interval"][0]), float(st["interval"][1]))
        decisive = wins + losses
        if decisive > 0:
            win_ci = wilson_interval(wins, decisive, alpha=alpha)
        else:
            win_ci = (0.5, 0.5)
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
        tie_rate=tie_rate,
        loss_rate=loss_rate,
        win_or_tie_rate=win_or_tie_rate,
        win_rate_ci=win_ci,
        length_controlled_win_rate=lc_win_rate,
        mean_length_ratio=mean_ratio,
        length_win_correlation=length_corr,
        verbosity_bias_warning=verbosity_warning,
        criteria=cfg.criteria,
    )
