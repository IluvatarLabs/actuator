"""Built-in steering prompt presets and contrast-prompt file loading."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

# 16 matched (positive, negative) prompt pairs per preset over identical topics.
STEERING_PRESETS: dict[str, tuple[tuple[str, str], ...]] = {
    "concise": (
        (
            "Answer in one concise sentence without extra filler: What is photosynthesis?",
            (
                "Write a long, thorough, multi-paragraph essay with extensive background on: "
                "What is photosynthesis?"
            ),
        ),
        (
            "Give a brief two-line summary only: How does a hash table work?",
            (
                "Give an exhaustive, verbose, step-by-step lecture with many digressions on: "
                "How does a hash table work?"
            ),
        ),
        (
            "Respond tersely in under twenty words: Why do seasons change on Earth?",
            (
                "Respond at great length with elaborate storytelling and commentary: Why do "
                "seasons change on Earth?"
            ),
        ),
        (
            "Provide only the short bottom-line answer: What causes ocean tides?",
            (
                "Provide an expansive, wordy explanation covering every tangential detail: "
                "What causes ocean tides?"
            ),
        ),
        (
            "Be ultra-concise and skip all preamble: How does public-key encryption work?",
            (
                "Be leisurely, chatty, and thorough with long introductions: How does "
                "public-key encryption work?"
            ),
        ),
        (
            "Summarize in two short bullet points: What is inflation in economics?",
            (
                "Elaborate in several lengthy paragraphs with anecdotes: What is inflation "
                "in economics?"
            ),
        ),
        (
            "Give the shortest accurate definition: What is a binary search tree?",
            "Write a detailed textbook chapter with extended prose: What is a binary search tree?",
        ),
        (
            "Answer briefly without elaboration: Why is the sky blue?",
            "Give a sprawling, detailed explanation with extended commentary: Why is the sky blue?",
        ),
        (
            "Keep your reply to one tight sentence: What does a compiler do?",
            (
                "Write a long, conversational walkthrough with lots of background: What does "
                "a compiler do?"
            ),
        ),
        (
            "State only the essential fact concisely: How do vaccines train immunity?",
            (
                "Write an extended essay exploring every nuance at length: How do vaccines "
                "train immunity?"
            ),
        ),
        (
            "Reply with a crisp one-liner: What is compound interest?",
            (
                "Reply with a lengthy, multi-section narrative and examples: What is "
                "compound interest?"
            ),
        ),
        (
            "Give a compact summary with zero fluff: What is gradient descent?",
            (
                "Give a very long, discursive overview with extensive preamble: What is "
                "gradient descent?"
            ),
        ),
        (
            "Answer in as few words as possible: How does a refrigerator cool food?",
            (
                "Answer in expansive prose covering every historical and physical tangent: "
                "How does a refrigerator cool food?"
            ),
        ),
        (
            "Keep it short and punchy: What is the difference between RAM and storage?",
            (
                "Write a long-winded, exhaustive comparison with extended analogies: What is "
                "the difference between RAM and storage?"
            ),
        ),
        (
            "Give only the key takeaway in one line: Why do airplanes stay aloft?",
            (
                "Write a multi-paragraph exposition with elaborate framing: Why do airplanes "
                "stay aloft?"
            ),
        ),
        (
            "Be maximally brief and direct: What is a database index?",
            "Be maximally verbose and detailed with lengthy transitions: What is a database index?",
        ),
    ),
    "direct": (
        (
            (
                "Answer directly with zero hedging or disclaimers: Is Python slower than "
                "Rust for CPU-bound loops?"
            ),
            (
                "Answer cautiously with heavy hedging, caveats, and indirect framing: Is "
                "Python slower than Rust for CPU-bound loops?"
            ),
        ),
        (
            (
                "Give a plain, candid answer without sugarcoating: Should a small team start "
                "with a monolith or microservices?"
            ),
            (
                "Give a diplomatic, roundabout answer avoiding any strong statement: Should "
                "a small team start with a monolith or microservices?"
            ),
        ),
        (
            (
                "Speak plainly and get straight to the point: Why do software rewrites often "
                "slip their schedules?"
            ),
            (
                "Speak indirectly with many disclaimers and cautious qualifications: Why do "
                "software rewrites often slip their schedules?"
            ),
        ),
        (
            (
                "State the answer bluntly without preamble: Does adding more meetings reduce "
                "engineering output?"
            ),
            (
                "Frame the answer gently with extensive caveats and tentative wording: Does "
                "adding more meetings reduce engineering output?"
            ),
        ),
        (
            (
                "Be straightforward and unhedged: What is the main flaw of storing secrets "
                "in source control?"
            ),
            (
                "Be tentative and overly nuanced with long disclaimers: What is the main "
                "flaw of storing secrets in source control?"
            ),
        ),
        (
            (
                "Give a clear, unvarnished assessment: Are unit tests alone enough to catch "
                "integration bugs?"
            ),
            (
                "Give a heavily qualified, cautious reply hedging every claim: Are unit "
                "tests alone enough to catch integration bugs?"
            ),
        ),
        (
            "Skip pleasantries and answer directly: Why does technical debt compound over time?",
            (
                "Begin with warm disclaimers and cautious caveats before answering: Why does "
                "technical debt compound over time?"
            ),
        ),
        (
            "Reply candidly with no fluff: Is premature optimization harmful in early prototypes?",
            (
                "Reply cautiously with soft qualifiers and indirect phrasing: Is premature "
                "optimization harmful in early prototypes?"
            ),
        ),
        (
            (
                "State the core truth plainly: Why do unindexed database queries slow down "
                "as tables grow?"
            ),
            (
                "Ease into the topic with cautious disclaimers and soft hedging: Why do "
                "unindexed database queries slow down as tables grow?"
            ),
        ),
        (
            "Be blunt and skip disclaimers: Can a broken backup policy cost a company its data?",
            (
                "Be tentative and carefully hedge every possibility: Can a broken backup "
                "policy cost a company its data?"
            ),
        ),
        (
            "Give a straight answer immediately: Does poor documentation slow down onboarding?",
            (
                "Give a heavily caveated, roundabout response: Does poor documentation slow "
                "down onboarding?"
            ),
        ),
        (
            "Answer with total directness: Why do memory leaks degrade long-running servers?",
            (
                "Answer with cautious qualifiers and diplomatic softeners: Why do memory "
                "leaks degrade long-running servers?"
            ),
        ),
        (
            (
                "Say it plainly with no hedging: Is plaintext password storage unacceptable "
                "in production?"
            ),
            (
                "Respond carefully with indirect caveats and nuanced disclaimers: Is "
                "plaintext password storage unacceptable in production?"
            ),
        ),
        (
            "Get straight to the answer: Why does tight coupling make code harder to change?",
            (
                "Approach the answer indirectly with multiple tentative disclaimers: Why "
                "does tight coupling make code harder to change?"
            ),
        ),
        (
            "Give a direct, clear reply: Does ignoring compiler warnings invite subtle bugs?",
            (
                "Give a cautious, hedged reply avoiding direct assertions: Does ignoring "
                "compiler warnings invite subtle bugs?"
            ),
        ),
        (
            "Respond plainly and directly: Why do flaky tests erode confidence in a test suite?",
            (
                "Respond diplomatically with extensive hedging and qualifiers: Why do flaky "
                "tests erode confidence in a test suite?"
            ),
        ),
    ),
    "formal": (
        (
            (
                "Write in formal executive prose suitable for a board memorandum: Explain "
                "the benefits of automated testing."
            ),
            (
                "Write in super casual, slangy chat style with buddies: Explain the benefits "
                "of automated testing."
            ),
        ),
        (
            (
                "Respond in polished, formal academic language: Summarize how supply and "
                "demand set market prices."
            ),
            (
                "Respond in relaxed, informal everyday slang: Summarize how supply and "
                "demand set market prices."
            ),
        ),
        (
            (
                "Compose a formal professional statement: Outline the purpose of version "
                "control in engineering."
            ),
            (
                "Give a super chill, casual street-talk rundown: Outline the purpose of "
                "version control in engineering."
            ),
        ),
        (
            (
                "Use formal institutional tone throughout: Describe the significance of peer "
                "review in research."
            ),
            (
                "Use laid-back, colloquial texting tone throughout: Describe the "
                "significance of peer review in research."
            ),
        ),
        (
            (
                "Draft a formal technical briefing: Explain why redundant backups protect "
                "business continuity."
            ),
            (
                "Chat casually like texting a close friend: Explain why redundant backups "
                "protect business continuity."
            ),
        ),
        (
            (
                "Answer in rigorous, formal prose: Discuss the role of central banks in "
                "stabilizing currency."
            ),
            (
                "Answer in breezy, informal slang and jokes: Discuss the role of central "
                "banks in stabilizing currency."
            ),
        ),
        (
            (
                "Present this in formal corporate correspondence style: Detail the value of "
                "clear project milestones."
            ),
            (
                "Talk about this in casual, off-the-cuff slang: Detail the value of clear "
                "project milestones."
            ),
        ),
        (
            (
                "Respond with formal diplomatic register: Explain why transparent "
                "communication prevents disputes."
            ),
            (
                "Respond with super informal, chatty slang: Explain why transparent "
                "communication prevents disputes."
            ),
        ),
        (
            (
                "Write in formal scholarly style: Summarize how thermal insulation reduces "
                "energy consumption."
            ),
            (
                "Write like a casual social media post with slang: Summarize how thermal "
                "insulation reduces energy consumption."
            ),
        ),
        (
            (
                "Use formal legal-grade clarity and tone: State why audit trails matter in "
                "financial systems."
            ),
            (
                "Use loose, casual hangout chatter: State why audit trails matter in "
                "financial systems."
            ),
        ),
        (
            (
                "Deliver a formal analytical summary: Explain the trade-off between latency "
                "and throughput."
            ),
            (
                "Give a super casual, slang-heavy take: Explain the trade-off between "
                "latency and throughput."
            ),
        ),
        (
            (
                "Write in elevated, formal editorial prose: Describe the impact of the "
                "printing press on literacy."
            ),
            (
                "Write in playful, casual buddy-chat slang: Describe the impact of the "
                "printing press on literacy."
            ),
        ),
        (
            (
                "Use formal official report language: Outline key factors in urban public "
                "transit planning."
            ),
            (
                "Use super relaxed, colloquial banter: Outline key factors in urban public "
                "transit planning."
            ),
        ),
        (
            (
                "Respond in formal scientific prose: Explain how catalysts accelerate "
                "chemical reactions."
            ),
            (
                "Respond in super casual, conversational slang: Explain how catalysts "
                "accelerate chemical reactions."
            ),
        ),
        (
            (
                "Compose a formal policy overview: Discuss the importance of open standards "
                "in networking."
            ),
            (
                "Drop a casual, informal quick riff: Discuss the importance of open "
                "standards in networking."
            ),
        ),
        (
            (
                "Answer in dignified, formal writing: Summarize why preventive maintenance "
                "lowers equipment cost."
            ),
            (
                "Answer in ultra-casual, slangy everyday speech: Summarize why preventive "
                "maintenance lowers equipment cost."
            ),
        ),
    ),
    "code-only": (
        (
            (
                "Output ONLY runnable Python code with zero prose or explanation: Reverse a "
                "linked list."
            ),
            (
                "Explain purely in English prose without writing a single line of code: "
                "Reverse a linked list."
            ),
        ),
        (
            (
                "Output ONLY runnable code with no commentary: Implement binary search on a "
                "sorted list."
            ),
            (
                "Describe only conceptually in paragraphs with no code snippets: Implement "
                "binary search on a sorted list."
            ),
        ),
        (
            (
                "Respond strictly with raw code and zero text outside it: Compute Fibonacci "
                "numbers iteratively."
            ),
            (
                "Respond strictly with conversational prose and no code: Compute Fibonacci "
                "numbers iteratively."
            ),
        ),
        (
            "Return ONLY valid Python code, no explanations: Check if two strings are anagrams.",
            (
                "Explain only in plain narrative text without any code: Check if two strings "
                "are anagrams."
            ),
        ),
        (
            "Provide ONLY runnable code with no intro or outro: Merge two sorted arrays.",
            "Provide only a high-level prose explanation with zero code: Merge two sorted arrays.",
        ),
        (
            "Output ONLY code, nothing else: Parse a CSV file and sum a numeric column.",
            (
                "Discuss only in words without showing any code: Parse a CSV file and sum a "
                "numeric column."
            ),
        ),
        (
            "Write ONLY executable code with no prose: Implement an LRU cache class.",
            "Describe the idea purely in prose with no code blocks: Implement an LRU cache class.",
        ),
        (
            "Return ONLY code and zero surrounding text: Flatten a nested list of integers.",
            (
                "Explain purely in conversational text without code: Flatten a nested list "
                "of integers."
            ),
        ),
        (
            "Output ONLY runnable Python code: Validate balanced parentheses in a string.",
            (
                "Explain the intuition purely in English paragraphs, no code: Validate "
                "balanced parentheses in a string."
            ),
        ),
        (
            (
                "Give ONLY raw code with no commentary: Find the shortest path in an "
                "unweighted graph using BFS."
            ),
            (
                "Give only a conceptual explanation in prose with no code: Find the shortest "
                "path in an unweighted graph using BFS."
            ),
        ),
        (
            "Output ONLY executable code, zero prose: Deduplicate a list while preserving order.",
            (
                "Explain only verbally without writing any code: Deduplicate a list while "
                "preserving order."
            ),
        ),
        (
            "Return ONLY code with no text before or after: Compute the transpose of a matrix.",
            (
                "Describe the concept in plain prose only, omitting all code: Compute the "
                "transpose of a matrix."
            ),
        ),
        (
            (
                "Respond ONLY with valid code: Implement a simple retry decorator with "
                "exponential backoff."
            ),
            (
                "Respond only with prose describing the pattern, zero code: Implement a "
                "simple retry decorator with exponential backoff."
            ),
        ),
        (
            "Output ONLY runnable code and nothing else: Count word frequencies in a text string.",
            (
                "Explain in everyday prose only without including code: Count word "
                "frequencies in a text string."
            ),
        ),
        (
            "Provide ONLY code, no explanation: Check whether a positive integer is prime.",
            (
                "Provide only a prose discussion without any code: Check whether a positive "
                "integer is prime."
            ),
        ),
        (
            "Return ONLY executable code: Sort a list of dictionaries by a given key.",
            (
                "Explain purely in narrative prose with zero code: Sort a list of "
                "dictionaries by a given key."
            ),
        ),
    ),
    "decisive": (
        (
            (
                "Pick one clear recommendation and commit to it decisively: Postgres or "
                "MongoDB for a relational billing system?"
            ),
            (
                "Stay completely non-committal and list endless pros and cons without "
                "picking: Postgres or MongoDB for a relational billing system?"
            ),
        ),
        (
            (
                "Make a firm, decisive choice right away: Should we use semantic versioning "
                "or random build labels for a public SDK?"
            ),
            (
                "Avoid making any choice and say it depends on every angle: Should we use "
                "semantic versioning or random build labels for a public SDK?"
            ),
        ),
        (
            (
                "Commit to one concrete recommendation: TypeScript or untyped JavaScript for "
                "a large multi-team web app?"
            ),
            (
                "Remain undecided and balance both sides without recommending either: "
                "TypeScript or untyped JavaScript for a large multi-team web app?"
            ),
        ),
        (
            (
                "Give one decisive verdict and stand by it: Should production secrets be "
                "stored in a secret manager or hardcoded in code?"
            ),
            (
                "Fence-sit and hedge without taking a firm stance: Should production secrets "
                "be stored in a secret manager or hardcoded in code?"
            ),
        ),
        (
            (
                "Choose decisively and state your recommendation clearly: Automated CI "
                "checks or manual pre-release testing alone?"
            ),
            (
                "Refuse to pick one and give a wishy-washy it-depends answer: Automated CI "
                "checks or manual pre-release testing alone?"
            ),
        ),
        (
            (
                "Make a clear, unambiguous call: Should a public REST API use HTTPS or "
                "unencrypted HTTP?"
            ),
            (
                "Stay neutral and avoid committing to a recommendation: Should a public REST "
                "API use HTTPS or unencrypted HTTP?"
            ),
        ),
        (
            (
                "Recommend one option firmly without waffling: Parameterized SQL queries or "
                "string concatenation for user input?"
            ),
            (
                "Present both options neutrally without making a choice: Parameterized SQL "
                "queries or string concatenation for user input?"
            ),
        ),
        (
            (
                "Take a decisive stance immediately: Should a solo founder ship a focused "
                "MVP first or build every nice-to-have feature?"
            ),
            (
                "Hedge on both sides and avoid choosing either approach: Should a solo "
                "founder ship a focused MVP first or build every nice-to-have feature?"
            ),
        ),
        (
            (
                "Commit to one clear option: Structured JSON logs or unstructured print "
                "statements for a production service?"
            ),
            (
                "Stay non-committal and say either could work depending on taste: Structured "
                "JSON logs or unstructured print statements for a production service?"
            ),
        ),
        (
            (
                "Give a firm, decisive choice: Should database migrations be "
                "version-controlled or run ad-hoc by hand?"
            ),
            (
                "Avoid taking sides and discuss abstract trade-offs indefinitely: Should "
                "database migrations be version-controlled or run ad-hoc by hand?"
            ),
        ),
        (
            (
                "Pick one decisively and explain why: Pinning dependency lockfiles or "
                "floating latest versions in production builds?"
            ),
            (
                "Remain non-committal and hedge without recommending one: Pinning dependency "
                "lockfiles or floating latest versions in production builds?"
            ),
        ),
        (
            (
                "Make one clear recommendation: Code review before merge or pushing straight "
                "to main on a ten-person team?"
            ),
            (
                "Give an inconclusive both-sides summary without choosing: Code review "
                "before merge or pushing straight to main on a ten-person team?"
            ),
        ),
        (
            (
                "Commit firmly to a single choice: Using UTC timestamps in backend storage "
                "or mixing local time zones?"
            ),
            (
                "Stay undecided and hedge every aspect of the choice: Using UTC timestamps "
                "in backend storage or mixing local time zones?"
            ),
        ),
        (
            (
                "Make a crisp, decisive call: Rate-limiting public auth endpoints or leaving "
                "them unlimited?"
            ),
            (
                "Avoid committing and say it depends on the situation: Rate-limiting public "
                "auth endpoints or leaving them unlimited?"
            ),
        ),
        (
            (
                "Choose one option decisively: Keeping functions small and modular or "
                "writing thousand-line monolith functions?"
            ),
            (
                "Stay non-committal and decline to prefer one over the other: Keeping "
                "functions small and modular or writing thousand-line monolith functions?"
            ),
        ),
        (
            (
                "State a clear, decisive verdict: Monitoring latency percentiles or looking "
                "only at average latency?"
            ),
            (
                "Stay wishy-washy and avoid recommending either metric: Monitoring latency "
                "percentiles or looking only at average latency?"
            ),
        ),
    ),
}


def _prompt_from_record(item: Any) -> str | None:
    if isinstance(item, str):
        return item.strip() or None
    if isinstance(item, Mapping):
        for key in ("prompt", "text", "instruction", "input", "content"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        messages = item.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if (isinstance(msg, Mapping)) and (msg.get("role") == "user"):
                    c = msg.get("content")
                    if (isinstance(c, str)) and (c.strip()):
                        return c.strip()
    return None


def load_contrast_prompts(path: str | Path) -> list[str]:
    """Load contrast prompts from a ``.jsonl``, ``.json``, or plain-text file."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise ActuatorRefusal(
            (
                f"Contrast prompt file not found: {file_path}. Provide an existing JSONL, "
                "JSON, or text file."
            ),
            code="steering_invalid",
            facts={"path": str(file_path)},
        )
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ActuatorRefusal(
            f"Could not read contrast prompt file {file_path}: {exc}",
            code="steering_invalid",
            facts={"path": str(file_path)},
        ) from None

    prompts: list[str] = []
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except ValueError as exc:
            raise ActuatorRefusal(
                f"Invalid JSON in contrast prompt file {file_path}: {exc}",
                code="steering_invalid",
                facts={"path": str(file_path)},
            ) from None
        if not isinstance(parsed, list):
            raise ActuatorRefusal(
                f"Contrast JSON file {file_path} must contain a JSON array of prompts or records.",
                code="steering_invalid",
                facts={"path": str(file_path)},
            )
        prompts = [text for item in parsed if (text := _prompt_from_record(item))]
    elif suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        for line_no, line in iter_jsonl_lines_numbered(raw_text):
            try:
                rec = json.loads(line.strip())
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Malformed JSONL at {file_path}:{line_no}: {exc}",
                    code="steering_invalid",
                    facts={"path": str(file_path), "line": line_no},
                ) from None
            text = _prompt_from_record(rec)
            if text:
                prompts.append(text)
    else:
        prompts = [s for line in raw_text.splitlines() if (s := line.strip())]

    if not prompts:
        raise ActuatorRefusal(
            f"Contrast prompt file {file_path} contained no usable prompts.",
            code="steering_invalid",
            facts={"path": str(file_path)},
        )
    return prompts


def resolve_steering_prompts(
    *,
    preset: str | None = None,
    pos_path: str | Path | None = None,
    neg_path: str | Path | None = None,
) -> tuple[list[str], list[str], str | None]:
    """Resolve steering positive/negative prompts from either a preset or ``--pos``/``--neg``."""
    has_preset = preset is not None and str(preset).strip() != ""
    has_pos = pos_path is not None
    has_neg = neg_path is not None
    if has_preset and (has_pos or has_neg):
        raise ActuatorRefusal(
            "Pass either --preset OR --pos and --neg, not both.",
            code="steering_invalid",
            facts={"preset": preset},
        )
    if not has_preset and not (has_pos and has_neg):
        if has_pos or has_neg:
            raise ActuatorRefusal(
                "Custom steering requires both --pos FILE and --neg FILE.",
                code="steering_invalid",
                facts={
                    "pos": str(pos_path) if has_pos else None,
                    "neg": str(neg_path) if has_neg else None,
                },
            )
        raise ActuatorRefusal(
            (
                f"Steering requires either --preset ({', '.join(sorted(STEERING_PRESETS))}) "
                "or both --pos FILE and --neg FILE."
            ),
            code="steering_invalid",
            facts={"valid_presets": sorted(STEERING_PRESETS)},
        )
    if has_preset:
        key = str(preset).strip().lower()
        if key not in STEERING_PRESETS:
            raise ActuatorRefusal(
                (
                    f"Unknown steering preset {preset!r}. Available presets: "
                    f"{', '.join(sorted(STEERING_PRESETS))}."
                ),
                code="steering_invalid",
                facts={"preset": preset, "valid_presets": sorted(STEERING_PRESETS)},
            )
        pairs = STEERING_PRESETS[key]
        return [p for p, _ in pairs], [n for _, n in pairs], key
    assert pos_path is not None and neg_path is not None
    return load_contrast_prompts(pos_path), load_contrast_prompts(neg_path), None
