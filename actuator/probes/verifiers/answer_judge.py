"""A judge that says whether a free-form answer means the same as the reference answer."""

from __future__ import annotations

import re
from collections.abc import Callable

from actuator.eval import providers
from actuator.eval.judge_llm import Judge, JudgeConfig
from actuator.eval.packs._loader import load_prompt

_CONTEXT_CHARS = 12_000


def read_equivalence(text: str) -> bool | None:
    said = re.findall(r"\[\[?\s*(YES|NO)\s*\]\]?", text, re.IGNORECASE)
    return said[-1].upper() == "YES" if said else None


class AnswerJudge(Judge):
    context = "answer-equivalence judging"
    stops_on = (Exception,)

    def judge(
        self, question: str, candidate: str, gold: str, context: str = ""
    ) -> tuple[bool | None, str]:
        fields = {
            "question": question.strip(),
            "context": context[:_CONTEXT_CHARS],
            "gold": gold.strip(),
            "candidate": candidate.strip(),
        }
        messages = [
            {"role": "system", "content": load_prompt("answer_system")},
            {"role": "user", "content": providers.render_template(load_prompt("answer"), fields)},
        ]
        reply = self.ask(messages, read_equivalence)
        return reply.value, reply.text

    def bind(self, question: str, context: str = "") -> Callable[[str, str], bool | None]:
        return lambda candidate, gold: self.judge(question, candidate, gold, context)[0]


AnswerEquivalenceJudge = AnswerJudge


def connect_answer_judge(
    spec: str, *, policy_model: str | None = None, reasoning_effort: str | None = None
) -> AnswerJudge:
    provider = providers.parse_provider_spec(spec)
    judge = AnswerJudge(JudgeConfig.of(provider, max_tokens=512, reasoning_effort=reasoning_effort))
    providers.validate_judge_against_policy(
        judge.model_name, policy_model or "", context=AnswerJudge.context
    )
    return judge
