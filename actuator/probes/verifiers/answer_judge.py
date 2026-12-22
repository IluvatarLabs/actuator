"""Answer-equivalence LLM judge for free-form long-context RLVR answers (pure stdlib)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.eval.judge_llm import JudgeConfig, _http_complete
from actuator.eval.providers import (
    discover_openai_model,
    mask_pii_and_secrets,
    parse_provider_spec,
    require_capability,
    require_cli_isolation,
    validate_judge_against_policy,
)

AnswerJudge = Callable[[str, str], "bool | None"]
CompleteFn = Callable[[Sequence[Mapping[str, str]]], str | tuple[str, Mapping[str, int]]]

__all__ = [
    "EQUIVALENCE_SYSTEM_PROMPT",
    "EQUIVALENCE_USER_TEMPLATE",
    "REFERENCE_CONTEXT_CHARS",
    "AnswerEquivalenceJudge",
    "AnswerJudge",
    "connect_answer_judge",
    "parse_equivalence_verdict",
    "validate_judge_against_policy",
]

REFERENCE_CONTEXT_CHARS = 12_000
EQUIVALENCE_SYSTEM_PROMPT = (
    "You are an expert QA evaluator. Given a question, reference context (document chunks), a reference answer, "
    "and a generated answer, judge whether the generated answer expresses the same core meaning as the reference "
    "answer with respect to the question. Use the reference context only to clarify facts and scope; focus on "
    "semantic equivalence, not wording. Respond with exactly one token: [[Yes]] or [[No]]. No explanations."
)
EQUIVALENCE_USER_TEMPLATE = """
Question:
{question}

Reference Context:
<REF_CONTEXT>
{context}
</REF_CONTEXT>

Reference Answer:
{gold}

Generated Answer:
{candidate}

Judgment rules:
1) Same facts and intent relative to the question -> [[Yes]].
2) Different facts, changed scope, or missing key information -> [[No]].
3) Partial overlap is not enough; omissions count as different.
4) Grammar/wording/order do not matter—only meaning.

Your direct response (choose one): [[Yes]] / [[No]]
"""

_VERDICT_RE = re.compile(r"\[\[?\s*(YES|NO)\s*\]\]?", re.IGNORECASE)
_CONNECT_OPTION_KEYS = frozenset(
    {
        "judge_params_b",
        "policy_params_b",
        "allow_smaller_judge",
        "reasoning_effort",
        "complete_fn",
    }
)


def parse_equivalence_verdict(text: str) -> bool | None:
    """Return the last bracketed ``YES``/``NO`` verdict in ``text``, or ``None`` if absent."""
    found = _VERDICT_RE.findall(text or "")
    return (found[-1].upper() == "YES") if found else None


@dataclass(frozen=True)
class AnswerEquivalenceJudge:
    """A resolved judge endpoint/provider plus the model name it serves."""

    config: JudgeConfig
    model_name: str
    policy_model: str | None = None
    judge_params_b: float | None = None
    policy_params_b: float | None = None
    allow_smaller_judge: bool = False
    complete_fn: CompleteFn | None = None

    def __post_init__(self) -> None:
        spec_for_caps = self.config.raw_spec or self.model_name or self.config.model
        if spec_for_caps:
            require_capability(spec_for_caps, "rubric_facts", context="answer-equivalence judging")
        if self.policy_model:
            validate_judge_against_policy(
                self.model_name or self.config.model or self.config.raw_spec,
                self.policy_model,
                judge_params_b=self.judge_params_b,
                policy_params_b=self.policy_params_b,
                allow_smaller_judge=self.allow_smaller_judge,
                context="answer-equivalence judging",
            )

    def judge(
        self, question: str, candidate: str, gold: str, context: str = ""
    ) -> tuple[bool | None, str]:
        """Return ``(verdict, raw_reply)`` for one candidate/gold pair."""
        q_text = str(question or "").strip()
        ctx_raw = str(context or "")
        gold_text = str(gold or "").strip()
        cand_text = str(candidate or "").strip()
        if self.config.mask_pii:
            q_text, _ = mask_pii_and_secrets(q_text)
            ctx_raw, _ = mask_pii_and_secrets(ctx_raw)
            gold_text, _ = mask_pii_and_secrets(gold_text)
            cand_text, _ = mask_pii_and_secrets(cand_text)
        messages = [
            {"role": "system", "content": EQUIVALENCE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": EQUIVALENCE_USER_TEMPLATE.format(
                    question=q_text,
                    context=ctx_raw[:REFERENCE_CONTEXT_CHARS],
                    gold=gold_text,
                    candidate=cand_text,
                ),
            },
        ]
        if self.config.mask_pii:
            messages = [
                {"role": m["role"], "content": mask_pii_and_secrets(m["content"])[0]}
                for m in messages
            ]
        if self.complete_fn is not None:
            result = self.complete_fn(messages)
            reply = str(result[0] if isinstance(result, tuple) else result)
        else:
            reply, _ = _http_complete(self.config, self.model_name, messages)
        return parse_equivalence_verdict(reply), reply

    def bind(self, question: str, context: str = "") -> AnswerJudge:
        """Bind one row's question and gold-chunk text into the grader's ``answer_judge``."""
        return lambda candidate, gold: self.judge(question, candidate, gold, context)[0]


def _resolve_model_for_config(config: JudgeConfig, complete_fn: CompleteFn | None) -> str:
    if complete_fn is not None:
        return "custom-judge"
    if config.provider_kind == "cli":
        return config.model or f"cli:{config.cli_id or 'cli'}"
    if config.provider_kind == "local_hf":
        return config.model
    return discover_openai_model(
        config.base_url, api_key=config.api_key, timeout=config.timeout, allow_loopback=True
    )


def connect_answer_judge(
    base_url_or_spec: str,
    *,
    model: str | None = None,
    policy_model: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
    max_tokens: int = 512,
    mask_pii: bool = False,
    **options: Any,
) -> AnswerEquivalenceJudge:
    """Resolve an OpenAI-compatible URL (``.../v1``) or Actuator provider spec into a judge."""
    extra = set(options) - _CONNECT_OPTION_KEYS
    if extra:
        raise TypeError(
            f"connect_answer_judge() got unexpected keyword argument(s): {', '.join(sorted(extra))}"
        )
    judge_params_b: float | None = options.get("judge_params_b")
    policy_params_b: float | None = options.get("policy_params_b")
    allow_smaller_judge = bool(options.get("allow_smaller_judge", False))
    reasoning_effort: str | None = options.get("reasoning_effort")
    complete_fn: CompleteFn | None = options.get("complete_fn")

    raw = str(base_url_or_spec or "").strip()
    is_plain_http = raw.lower().startswith(("http://", "https://")) and "#" not in raw
    if is_plain_http:
        if model:
            require_capability(model, "rubric_facts", context="answer-equivalence judging")
            if policy_model:
                validate_judge_against_policy(
                    model,
                    policy_model,
                    judge_params_b=judge_params_b,
                    policy_params_b=policy_params_b,
                    allow_smaller_judge=allow_smaller_judge,
                    context="answer-equivalence judging",
                )
        config = JudgeConfig(
            model=model or "",
            base_url=raw.rstrip("/"),
            api_key=api_key or "",
            timeout=float(timeout),
            temperature=0.0,
            max_tokens=int(max_tokens),
            reasoning_effort=reasoning_effort,
            provider_kind="openai_compat",
            raw_spec=model or raw,
            mask_pii=mask_pii,
        )
        resolved = model or _resolve_model_for_config(config, complete_fn)
    else:
        parsed = parse_provider_spec(raw, api_key=api_key)
        require_capability(raw, "rubric_facts", context="answer-equivalence judging")
        if parsed.kind == "cli" and complete_fn is None:
            require_cli_isolation(parsed, context="answer-equivalence judging")
        resolved = (
            model
            or parsed.model
            or (f"cli:{parsed.cli_id}" if parsed.kind == "cli" and parsed.cli_id else "")
        )
        if policy_model and (resolved or raw):
            validate_judge_against_policy(
                resolved or raw,
                policy_model,
                judge_params_b=judge_params_b,
                policy_params_b=policy_params_b,
                allow_smaller_judge=allow_smaller_judge,
                context="answer-equivalence judging",
            )
        config = JudgeConfig(
            model=resolved,
            base_url=parsed.base_url,
            api_key=parsed.api_key,
            timeout=float(timeout),
            temperature=0.0,
            max_tokens=int(max_tokens),
            reasoning_effort=reasoning_effort,
            provider_kind=parsed.kind,
            cli_id=parsed.cli_id,
            raw_spec=raw,
            mask_pii=mask_pii,
        )
        if not resolved:
            resolved = _resolve_model_for_config(config, complete_fn)

    return AnswerEquivalenceJudge(
        config=config,
        model_name=resolved,
        policy_model=policy_model,
        judge_params_b=judge_params_b,
        policy_params_b=policy_params_b,
        allow_smaller_judge=allow_smaller_judge,
        complete_fn=complete_fn,
    )
