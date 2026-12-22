"""Optional blind pairwise LLM-as-a-Judge with A/B position-swap debiasing (pure stdlib)."""

from __future__ import annotations

import contextvars
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from actuator.errors import ActuatorRefusal
from actuator.eval.providers import (
    ParsedProvider,
    ProviderAmbiguousError,
    complete_text_with_usage,
    discover_openai_model,
    emit_egress_notice,
    http_post_json,
    parse_provider_spec,
    require_capability,
    require_cli_isolation,
)
from actuator.eval.providers._http import _PostSpendScope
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

_VERDICT_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?VERDICT(?:\*\*)?\s*[:=-]\s*(?:\*\*)?\s*(?:\[\[)?(A|B|TIE)(?:\]\])?(?:\*\*)?\b",
    re.IGNORECASE,
)
_BRACKET_RE = re.compile(r"\[\[\s*(A|B|TIE)\s*\]\]", re.IGNORECASE)
_WINNER_PHRASE_RE = re.compile(
    r"\b(?:winner|better(?:\s+response)?|choice)\s*(?:is|:)\s*(?:response\s+)?(A|B|TIE)\b",
    re.IGNORECASE,
)
_VALID_KINDS = frozenset({"local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"})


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
        cli_placeholder = (
            f"cli:{self.cli_id}" if self.provider_kind == "cli" and self.cli_id else ""
        )
        explicit_model = "" if self.model == cli_placeholder else self.model
        spec = self.raw_spec or (
            f"cli:{self.cli_id}/{explicit_model}"
            if self.provider_kind == "cli" and self.cli_id and explicit_model
            else (
                f"cli:{self.cli_id}" if self.provider_kind == "cli" and self.cli_id else self.model
            )
        )
        parsed = parse_provider_spec(
            spec,
            api_key=self.api_key or None,
            base_url=self.base_url if self.provider_kind not in ("cli", "local_hf") else None,
        )
        kind = cast(
            Literal["local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"],
            self.provider_kind if self.provider_kind in _VALID_KINDS else parsed.kind,
        )
        return ParsedProvider(
            raw_spec=spec,
            kind=kind,
            model=explicit_model or parsed.model,
            cli_id=self.cli_id or parsed.cli_id,
            base_url=self.base_url or parsed.base_url,
            api_key=self.api_key or parsed.api_key,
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
    """Parse ``judge:<spec>`` (or bare target) into :class:`JudgeConfig`."""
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
    display_model = parsed.model or (
        f"cli:{parsed.cli_id}" if parsed.kind == "cli" and parsed.cli_id else ""
    )
    concurrency = 1 if parsed.kind == "local_hf" else (2 if parsed.kind == "cli" else 4)
    return JudgeConfig(
        model=display_model,
        base_url=parsed.base_url,
        api_key=parsed.api_key,
        reasoning_effort=reasoning_effort,
        criteria=load_criteria(criteria),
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
    fields = {
        "criteria": criteria,
        "prompt": prompt,
        "reference_block": f"\nReference answer (for context):\n{reference}\n" if reference else "",
        "response_a": response_a,
        "response_b": response_b,
    }
    pattern = re.compile(r"\{(" + "|".join(map(re.escape, fields)) + r")\}")
    return pattern.sub(lambda m: str(fields[m.group(1)]), template)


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
    for pat in (_VERDICT_LINE_RE, _BRACKET_RE):
        matches = pat.findall(stripped)
        if matches:
            return matches[-1].upper()
    last = stripped.splitlines()[-1].strip().strip("*.:! ").upper()
    if last in ("A", "B", "TIE"):
        return last
    if last in ("RESPONSE A", "ASSISTANT A"):
        return "A"
    if last in ("RESPONSE B", "ASSISTANT B"):
        return "B"
    matches = _WINNER_PHRASE_RE.findall(stripped)
    if matches:
        return matches[-1].upper()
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
    """Resolve model ID for ``config`` via :func:`actuator.eval.providers.discover_openai_model`."""
    if config.provider_kind == "cli":
        return config.model or f"cli:{config.cli_id or 'cli'}"
    if config.provider_kind == "local_hf":
        return config.model
    return discover_openai_model(
        config.base_url, api_key=config.api_key, timeout=config.timeout, allow_loopback=True
    )


def _http_complete(
    config: JudgeConfig,
    model_name: str,
    messages: Sequence[Mapping[str, str]],
) -> tuple[str, dict[str, int]]:
    """Complete via :mod:`actuator.eval.providers` with spend-ledger accounting."""
    if config.provider_kind in ("local_hf", "cli", "anthropic"):
        sys_parts = [str(m.get("content") or "") for m in messages if m.get("role") == "system"]
        usr_parts = [str(m.get("content") or "") for m in messages if m.get("role") != "system"]
        return complete_text_with_usage(
            config.to_parsed_provider(),
            "\n\n".join(usr_parts),
            system_prompt="\n\n".join(sys_parts) or None,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
            mask_pii=config.mask_pii,
            emit_notice=False,
            max_retries=config.max_retries,
            reasoning_effort=config.reasoning_effort,
        )

    from actuator.audit.spend import active_spend_ledger, is_local_endpoint

    est_in = max(1, sum(len(str(m.get("content") or "")) for m in messages) // 4 + 64)
    spend = _PostSpendScope(
        active_spend_ledger(),
        model_name,
        est_in=est_in,
        est_out=max(1, int(config.max_tokens)),
        is_local=is_local_endpoint(model_name, base_url=config.base_url or None),
        base_url=config.base_url or None,
    )
    base = config.base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": list(messages),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        **(
            {"reasoning_effort": str(config.reasoning_effort).strip()}
            if config.reasoning_effort is not None and str(config.reasoning_effort).strip()
            else {}
        ),
    }
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    try:
        data = http_post_json(
            url,
            payload,
            headers=headers,
            timeout=config.timeout,
            allow_loopback=True,
            max_retries=config.max_retries,
            _spend=spend,
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderAmbiguousError("judge endpoint returned empty choices")
        text = str((choices[0].get("message") or {}).get("content") or "")
        raw_usage = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
        }
    except BaseException as exc:
        spend.fail(exc)
        raise
    spend.settle(usage["prompt_tokens"], usage["completion_tokens"], len(text))
    return text, usage


def _map_winner(choice: str | None, *, swapped: bool) -> str | None:
    if choice == "TIE":
        return "tie"
    if choice == "A":
        return "trained" if swapped else "original"
    if choice == "B":
        return "original" if swapped else "trained"
    return None


def _length_controlled_metrics(
    items: Sequence[PairwiseJudgeItem], raw_win_rate: float
) -> tuple[float, float, float, str | None]:
    scored = [item for item in items if item.outcome in ("trained", "original", "tie")]
    if not scored:
        return 0.0, 1.0, 0.0, None
    total_orig = sum(item.original_chars for item in scored)
    total_tr = sum(item.trained_chars for item in scored)
    mean_ratio = (
        (total_tr / total_orig) if total_orig > 0 else (1.0 if total_tr == 0 else float(total_tr))
    )
    xs = [math.log((it.trained_chars + 1.0) / (it.original_chars + 1.0)) for it in scored]
    ys = [
        1.0 if it.outcome == "trained" else (0.5 if it.outcome == "tie" else 0.0) for it in scored
    ]
    n = len(scored)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    corr = (sxy / math.sqrt(sxx * syy)) if (sxx > 1e-12 and syy > 1e-12) else 0.0
    lc_win_rate = (
        max(0.0, min(1.0, my - (sxy / sxx) * mx)) if (n >= 4 and sxx > 1e-9) else raw_win_rate
    )
    warning = None
    if mean_ratio >= 1.25 and (corr >= 0.25 or (raw_win_rate - lc_win_rate) >= 0.08):
        warning = (
            f"Candidate responses are {mean_ratio:.2f}x longer than base responses on average "
            f"and longer responses correlate with judge wins (r={corr:+.2f}; raw win rate "
            f"{100.0 * raw_win_rate:.1f}% vs length-controlled {100.0 * lc_win_rate:.1f}%)."
        )
    return lc_win_rate, mean_ratio, corr, warning


def _resolve_pairwise_config(
    config: JudgeConfig | str, criteria: str | None, mask_pii: bool, reasoning_effort: str | None
) -> JudgeConfig:
    if isinstance(config, str):
        return parse_judge_spec(
            config,
            criteria=load_criteria(criteria) if criteria is not None else DEFAULT_CRITERIA,
            mask_pii=mask_pii,
            reasoning_effort=reasoning_effort,
        )
    require_capability(
        config.raw_spec or config.model, "pairwise", context="pairwise/general judging"
    )
    if criteria is None and not mask_pii and reasoning_effort is None:
        return config
    return JudgeConfig(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        timeout=config.timeout,
        max_retries=config.max_retries,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning_effort=reasoning_effort
        if reasoning_effort is not None
        else config.reasoning_effort,
        criteria=load_criteria(criteria) if criteria is not None else config.criteria,
        concurrency=config.concurrency,
        provider_kind=config.provider_kind,
        cli_id=config.cli_id,
        raw_spec=config.raw_spec,
        mask_pii=mask_pii or config.mask_pii,
    )


def _grade_pairwise_row(
    idx: int,
    row: Mapping[str, Any],
    criteria: str,
    call_judge: Callable[[str], tuple[str, dict[str, int]]],
) -> tuple[PairwiseJudgeItem, dict[str, int]]:
    prompt_text = str(row.get("prompt", ""))
    orig_text = str(row.get("original", ""))
    tr_text = str(row.get("trained", ""))
    orig_len = len(orig_text)
    tr_len = len(tr_text)
    ref_str = None if row.get("reference") is None else str(row.get("reference"))
    fwd_prompt = render_judge_prompt(
        prompt=prompt_text,
        response_a=orig_text,
        response_b=tr_text,
        reference=ref_str,
        criteria=criteria,
    )
    swp_prompt = render_judge_prompt(
        prompt=prompt_text,
        response_a=tr_text,
        response_b=orig_text,
        reference=ref_str,
        criteria=criteria,
    )
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
    try:
        fwd_raw, u1 = call_judge(fwd_prompt)
        swp_raw, u2 = call_judge(swp_prompt)
        usage = {
            "prompt_tokens": u1["prompt_tokens"] + u2["prompt_tokens"],
            "completion_tokens": u1["completion_tokens"] + u2["completion_tokens"],
            "total_tokens": u1["total_tokens"] + u2["total_tokens"],
            "calls": 2,
        }
    except ActuatorRefusal:
        raise
    except Exception as exc:
        return PairwiseJudgeItem(
            idx,
            None,
            None,
            None,
            None,
            "error",
            False,
            original_chars=orig_len,
            trained_chars=tr_len,
            error=str(exc),
        ), usage

    fwd_c = parse_pairwise_choice(fwd_raw)
    swp_c = parse_pairwise_choice(swp_raw)
    fwd_w = _map_winner(fwd_c, swapped=False)
    swp_w = _map_winner(swp_c, swapped=True)
    if fwd_w is None or swp_w is None:
        return PairwiseJudgeItem(
            idx,
            fwd_c,
            swp_c,
            fwd_w,
            swp_w,
            "error",
            False,
            original_chars=orig_len,
            trained_chars=tr_len,
            error=f"unparseable judge verdict (forward={fwd_c!r}, swapped={swp_c!r})",
        ), usage
    consistent = fwd_w == swp_w
    return PairwiseJudgeItem(
        idx,
        fwd_c,
        swp_c,
        fwd_w,
        swp_w,
        fwd_w if consistent else "tie",
        consistent,
        position_bias_flipped=not consistent,
        original_chars=orig_len,
        trained_chars=tr_len,
    ), usage


def _aggregate_pairwise_verdict(
    model_name: str,
    items: tuple[PairwiseJudgeItem, ...],
    total_usage: dict[str, int],
    alpha: float,
    criteria: str,
) -> PairwiseJudgeVerdict:
    wins = sum(1 for i in items if i.outcome == "trained")
    losses = sum(1 for i in items if i.outcome == "original")
    ties = sum(1 for i in items if i.outcome == "tie")
    errors = sum(1 for i in items if i.outcome == "error")
    inconsistent = sum(1 for i in items if i.position_bias_flipped)
    n = wins + losses + ties
    consistency = (n - inconsistent) / n if n else (1.0 if not items else 0.0)
    win_rate = (wins + 0.5 * ties) / n if n else 0.0
    lc_wr, ratio, corr, warn = _length_controlled_metrics(items, win_rate)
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
        win_ci = (
            wilson_interval(wins, wins + losses, alpha=alpha) if (wins + losses) > 0 else (0.5, 0.5)
        )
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
        consistency_rate=consistency,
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
        tie_rate=ties / n if n else 0.0,
        loss_rate=losses / n if n else 0.0,
        win_or_tie_rate=(wins + ties) / n if n else 0.0,
        win_rate_ci=win_ci,
        length_controlled_win_rate=lc_wr,
        mean_length_ratio=ratio,
        length_win_correlation=corr,
        verbosity_bias_warning=warn,
        criteria=criteria,
    )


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
    """Run blind A/B position-swapped pairwise evaluation across held-out examples."""
    cfg = _resolve_pairwise_config(config, criteria, mask_pii, reasoning_effort)
    if complete_fn is None:
        parsed_provider = cfg.to_parsed_provider()
        if parsed_provider.kind == "cli":
            require_cli_isolation(parsed_provider, context="pairwise judging")
        emit_egress_notice(parsed_provider)

    model_name = cfg.model or (_discover_model(cfg) if complete_fn is None else "custom-judge")
    selected = (
        list(examples[:max_items]) if (max_items is not None and max_items > 0) else list(examples)
    )
    indexed = list(enumerate(selected))
    if not indexed:
        return _aggregate_pairwise_verdict(
            model_name,
            (),
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0},
            alpha,
            cfg.criteria,
        )

    def _call_judge(user_prompt: str) -> tuple[str, dict[str, int]]:
        msgs = [{"role": "user", "content": user_prompt}]
        if complete_fn is None:
            return _http_complete(cfg, model_name, msgs)
        res = complete_fn(msgs)
        if isinstance(res, tuple):
            txt, ru = res
            return str(txt), {
                k: int(ru.get(k, 0)) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
        return str(res), {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    workers = max(1, min(int(cfg.concurrency), len(indexed)))
    if workers == 1 or complete_fn is not None:
        results = [_grade_pairwise_row(i, row, cfg.criteria, _call_judge) for i, row in indexed]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    contextvars.copy_context().run,
                    _grade_pairwise_row,
                    i,
                    row,
                    cfg.criteria,
                    _call_judge,
                )
                for i, row in indexed
            ]
            results = [f.result() for f in futs]

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
    for _, u in results:
        for k in total_usage:
            total_usage[k] += u[k]
    return _aggregate_pairwise_verdict(
        model_name, tuple(it for it, _ in results), total_usage, alpha, cfg.criteria
    )
