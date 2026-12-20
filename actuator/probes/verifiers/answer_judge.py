"""Answer-equivalence LLM judge for free-form long-context RLVR answers.

Pure Python standard library (zero PyTorch imports). Implements the hybrid free-form QA
reward ``r = max(r_rule, r_judge)`` (arXiv 2505.17667): deterministic matching in
:mod:`actuator.probes.verifiers.long_context_rlvr` runs first, and only unaccepted answers
query a separate non-same-family judge at temperature 0 using the semantic equivalence
rubric (arXiv 2603.02146).

Enforces two hard preflight refusals (:class:`~actuator.errors.ActuatorRefusal`) before
loading weights or making network calls whenever ``policy_model`` is supplied:
1. **Anti-same-family refusal:** refuses judging a policy with a model from the same family.
2. **Judge-smaller-than-policy refusal:** refuses a judge whose parameter count is smaller
   than the policy being judged (e.g. a 1.5B judge on a 35B policy).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from actuator.eval.judge_llm import JudgeConfig, _discover_model, _http_complete
from actuator.eval.providers import (
    mask_pii_and_secrets,
    parse_provider_spec,
    require_capability,
    require_cli_isolation,
    validate_judge_against_policy,
)
from actuator.probes.verifiers.long_context_rlvr import AnswerJudge

__all__ = [
    "EQUIVALENCE_SYSTEM_PROMPT",
    "EQUIVALENCE_USER_TEMPLATE",
    "REFERENCE_CONTEXT_CHARS",
    "AnswerEquivalenceJudge",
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

# Accept both double-bracket ("[[Yes]]") and single-bracket ("[Yes]") verdicts; reject unbracketed prose.
_VERDICT_RE = re.compile(r"\[\[?\s*(YES|NO)\s*\]\]?", re.IGNORECASE)

CompleteFn = Callable[[Sequence[Mapping[str, str]]], str | tuple[str, Mapping[str, int]]]


def parse_equivalence_verdict(text: str) -> bool | None:
    """Return the last bracketed ``YES``/``NO`` verdict in ``text``, or ``None`` if absent."""
    found = _VERDICT_RE.findall(text or "")
    if not found:
        return None
    return found[-1].upper() == "YES"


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
            judge_id = self.model_name or self.config.model or self.config.raw_spec
            validate_judge_against_policy(
                judge_id,
                self.policy_model,
                judge_params_b=self.judge_params_b,
                policy_params_b=self.policy_params_b,
                allow_smaller_judge=self.allow_smaller_judge,
                context="answer-equivalence judging",
            )

    def judge(self, question: str, candidate: str, gold: str, context: str = "") -> tuple[bool | None, str]:
        """Return ``(verdict, raw_reply)`` for one candidate/gold pair."""
        q_text = str(question or "").strip()
        ctx_raw = str(context or "")
        gold_text = str(gold or "").strip()
        cand_text = str(candidate or "").strip()
        if self.config.mask_pii:
            # Mask the full unclipped strings FIRST so multi-line secrets (such as PEM private
            # keys) spanning the truncation boundary are completely redacted before clipping.
            q_text, _ = mask_pii_and_secrets(q_text)
            ctx_raw, _ = mask_pii_and_secrets(ctx_raw)
            gold_text, _ = mask_pii_and_secrets(gold_text)
            cand_text, _ = mask_pii_and_secrets(cand_text)
        ctx_text = ctx_raw[:REFERENCE_CONTEXT_CHARS]
        messages = [
            {"role": "system", "content": EQUIVALENCE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": EQUIVALENCE_USER_TEMPLATE.format(
                    question=q_text,
                    context=ctx_text,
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
            reply, _usage = _http_complete(self.config, self.model_name, messages)
        return parse_equivalence_verdict(reply), reply

    def bind(self, question: str, context: str = "") -> AnswerJudge:
        """Bind one row's question and gold-chunk text into the grader's ``answer_judge``."""

        def _answer_judge(candidate: str, gold: str) -> bool | None:
            return self.judge(question, candidate, gold, context)[0]

        return _answer_judge


def _is_plain_http_base_url(spec: str) -> bool:
    low = spec.strip().lower()
    return low.startswith(("http://", "https://")) and "#" not in low


def connect_answer_judge(
    base_url_or_spec: str,
    *,
    model: str | None = None,
    policy_model: str | None = None,
    judge_params_b: float | None = None,
    policy_params_b: float | None = None,
    allow_smaller_judge: bool = False,
    api_key: str | None = None,
    timeout: float = 120.0,
    max_tokens: int = 512,
    reasoning_effort: str | None = None,
    mask_pii: bool = False,
    complete_fn: CompleteFn | None = None,
) -> AnswerEquivalenceJudge:
    """Resolve an OpenAI-compatible URL (``.../v1``) or Actuator provider spec into a judge.

    Validates capability, CLI isolation, anti-same-family, and judge-size guards **before**
    discovering models over HTTP or loading local weights.
    """
    raw = str(base_url_or_spec or "").strip()
    if _is_plain_http_base_url(raw):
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
        resolved_model = model or (
            "custom-judge" if complete_fn is not None else _discover_model(config)
        )
        return AnswerEquivalenceJudge(
            config=config,
            model_name=resolved_model,
            policy_model=policy_model,
            judge_params_b=judge_params_b,
            policy_params_b=policy_params_b,
            allow_smaller_judge=allow_smaller_judge,
            complete_fn=complete_fn,
        )

    parsed = parse_provider_spec(raw, api_key=api_key)
    require_capability(raw, "rubric_facts", context="answer-equivalence judging")
    if parsed.kind == "cli" and complete_fn is None:
        require_cli_isolation(parsed, context="answer-equivalence judging")

    resolved_model = model or parsed.model or (
        f"cli:{parsed.cli_id}" if parsed.kind == "cli" and parsed.cli_id else ""
    )
    if policy_model and (resolved_model or raw):
        validate_judge_against_policy(
            resolved_model or raw,
            policy_model,
            judge_params_b=judge_params_b,
            policy_params_b=policy_params_b,
            allow_smaller_judge=allow_smaller_judge,
            context="answer-equivalence judging",
        )

    config = JudgeConfig(
        model=resolved_model,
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
    if not resolved_model:
        resolved_model = "custom-judge" if complete_fn is not None else _discover_model(config)

    return AnswerEquivalenceJudge(
        config=config,
        model_name=resolved_model,
        policy_model=policy_model,
        judge_params_b=judge_params_b,
        policy_params_b=policy_params_b,
        allow_smaller_judge=allow_smaller_judge,
        complete_fn=complete_fn,
    )
