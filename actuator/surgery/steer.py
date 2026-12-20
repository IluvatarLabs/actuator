"""Concept and persona steering: extraction, live forward-hook application, and weight baking.

Supports:
- Built-in zero-download contrast prompt presets (``concise``, ``direct``, ``formal``,
  ``code-only``, ``decisive``) and user-provided ``--pos`` / ``--neg`` JSONL/JSON/text files.
- Portable ``steering.safetensors`` + ``steering.json`` (``actuator.steering/v1``) artifacts
  sealed with SHA-256 digests and verified strictly on load.
- :class:`SteeringHookManager`: lightweight forward-hook context manager for live interactive
  strength sweeps in ``[-3.0, 3.0]`` with zero model reload.
- :func:`bake_steering`: permanent bias-free rank-1 weight absorption into a reversible PEFT LoRA
  adapter or merged Hugging Face checkpoint for GGUF, Ollama, MLX, and vLLM serving.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from actuator.errors import ActuatorRefusal
from actuator.surgery.directions import TokenPosition, extract_directions, format_prompt_for_model

__all__ = [
    "DEFAULT_STEERING_NORM_FRACTION",
    "MAX_STEERING_STRENGTH",
    "MIN_STEERING_STRENGTH",
    "STEERING_PRESETS",
    "STEERING_SCHEMA",
    "SteeringArtifact",
    "SteeringHookManager",
    "bake_steering",
    "calibrate_steering_vector_scale",
    "compute_bake_input_projection",
    "extract_steering_artifact",
    "load_contrast_prompts",
    "load_steering_artifact",
    "parse_layer_spec",
    "resolve_steering_prompts",
    "validate_steering_strength",
]

STEERING_SCHEMA = "actuator.steering/v1"
MIN_STEERING_STRENGTH = -3.0
MAX_STEERING_STRENGTH = 3.0
DEFAULT_STEERING_NORM_FRACTION = 0.08

# Each preset contains 16 matched (positive, negative) prompt pairs over identical topics so the
# contrastive activation difference isolates style/behavior rather than topic content.
STEERING_PRESETS: dict[str, tuple[tuple[str, str], ...]] = {
    "concise": (
        (
            "Answer in one concise sentence without extra filler: What is photosynthesis?",
            "Write a long, thorough, multi-paragraph essay with extensive background on: What is photosynthesis?",
        ),
        (
            "Give a brief two-line summary only: How does a hash table work?",
            "Give an exhaustive, verbose, step-by-step lecture with many digressions on: How does a hash table work?",
        ),
        (
            "Respond tersely in under twenty words: Why do seasons change on Earth?",
            "Respond at great length with elaborate storytelling and commentary: Why do seasons change on Earth?",
        ),
        (
            "Provide only the short bottom-line answer: What causes ocean tides?",
            "Provide an expansive, wordy explanation covering every tangential detail: What causes ocean tides?",
        ),
        (
            "Be ultra-concise and skip all preamble: How does public-key encryption work?",
            "Be leisurely, chatty, and thorough with long introductions: How does public-key encryption work?",
        ),
        (
            "Summarize in two short bullet points: What is inflation in economics?",
            "Elaborate in several lengthy paragraphs with anecdotes: What is inflation in economics?",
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
            "Write a long, conversational walkthrough with lots of background: What does a compiler do?",
        ),
        (
            "State only the essential fact concisely: How do vaccines train immunity?",
            "Write an extended essay exploring every nuance at length: How do vaccines train immunity?",
        ),
        (
            "Reply with a crisp one-liner: What is compound interest?",
            "Reply with a lengthy, multi-section narrative and examples: What is compound interest?",
        ),
        (
            "Give a compact summary with zero fluff: What is gradient descent?",
            "Give a very long, discursive overview with extensive preamble: What is gradient descent?",
        ),
        (
            "Answer in as few words as possible: How does a refrigerator cool food?",
            "Answer in expansive prose covering every historical and physical tangent: How does a refrigerator cool food?",
        ),
        (
            "Keep it short and punchy: What is the difference between RAM and storage?",
            "Write a long-winded, exhaustive comparison with extended analogies: What is the difference between RAM and storage?",
        ),
        (
            "Give only the key takeaway in one line: Why do airplanes stay aloft?",
            "Write a multi-paragraph exposition with elaborate framing: Why do airplanes stay aloft?",
        ),
        (
            "Be maximally brief and direct: What is a database index?",
            "Be maximally verbose and detailed with lengthy transitions: What is a database index?",
        ),
    ),
    "direct": (
        (
            "Answer directly with zero hedging or disclaimers: Is Python slower than Rust for CPU-bound loops?",
            "Answer cautiously with heavy hedging, caveats, and indirect framing: Is Python slower than Rust for CPU-bound loops?",
        ),
        (
            "Give a plain, candid answer without sugarcoating: Should a small team start with a monolith or microservices?",
            "Give a diplomatic, roundabout answer avoiding any strong statement: Should a small team start with a monolith or microservices?",
        ),
        (
            "Speak plainly and get straight to the point: Why do software rewrites often slip their schedules?",
            "Speak indirectly with many disclaimers and cautious qualifications: Why do software rewrites often slip their schedules?",
        ),
        (
            "State the answer bluntly without preamble: Does adding more meetings reduce engineering output?",
            "Frame the answer gently with extensive caveats and tentative wording: Does adding more meetings reduce engineering output?",
        ),
        (
            "Be straightforward and unhedged: What is the main flaw of storing secrets in source control?",
            "Be tentative and overly nuanced with long disclaimers: What is the main flaw of storing secrets in source control?",
        ),
        (
            "Give a clear, unvarnished assessment: Are unit tests alone enough to catch integration bugs?",
            "Give a heavily qualified, cautious reply hedging every claim: Are unit tests alone enough to catch integration bugs?",
        ),
        (
            "Skip pleasantries and answer directly: Why does technical debt compound over time?",
            "Begin with warm disclaimers and cautious caveats before answering: Why does technical debt compound over time?",
        ),
        (
            "Reply candidly with no fluff: Is premature optimization harmful in early prototypes?",
            "Reply cautiously with soft qualifiers and indirect phrasing: Is premature optimization harmful in early prototypes?",
        ),
        (
            "State the core truth plainly: Why do unindexed database queries slow down as tables grow?",
            "Ease into the topic with cautious disclaimers and soft hedging: Why do unindexed database queries slow down as tables grow?",
        ),
        (
            "Be blunt and skip disclaimers: Can a broken backup policy cost a company its data?",
            "Be tentative and carefully hedge every possibility: Can a broken backup policy cost a company its data?",
        ),
        (
            "Give a straight answer immediately: Does poor documentation slow down onboarding?",
            "Give a heavily caveated, roundabout response: Does poor documentation slow down onboarding?",
        ),
        (
            "Answer with total directness: Why do memory leaks degrade long-running servers?",
            "Answer with cautious qualifiers and diplomatic softeners: Why do memory leaks degrade long-running servers?",
        ),
        (
            "Say it plainly with no hedging: Is plaintext password storage unacceptable in production?",
            "Respond carefully with indirect caveats and nuanced disclaimers: Is plaintext password storage unacceptable in production?",
        ),
        (
            "Get straight to the answer: Why does tight coupling make code harder to change?",
            "Approach the answer indirectly with multiple tentative disclaimers: Why does tight coupling make code harder to change?",
        ),
        (
            "Give a direct, clear reply: Does ignoring compiler warnings invite subtle bugs?",
            "Give a cautious, hedged reply avoiding direct assertions: Does ignoring compiler warnings invite subtle bugs?",
        ),
        (
            "Respond plainly and directly: Why do flaky tests erode confidence in a test suite?",
            "Respond diplomatically with extensive hedging and qualifiers: Why do flaky tests erode confidence in a test suite?",
        ),
    ),
    "formal": (
        (
            "Write in formal executive prose suitable for a board memorandum: Explain the benefits of automated testing.",
            "Write in super casual, slangy chat style with buddies: Explain the benefits of automated testing.",
        ),
        (
            "Respond in polished, formal academic language: Summarize how supply and demand set market prices.",
            "Respond in relaxed, informal everyday slang: Summarize how supply and demand set market prices.",
        ),
        (
            "Compose a formal professional statement: Outline the purpose of version control in engineering.",
            "Give a super chill, casual street-talk rundown: Outline the purpose of version control in engineering.",
        ),
        (
            "Use formal institutional tone throughout: Describe the significance of peer review in research.",
            "Use laid-back, colloquial texting tone throughout: Describe the significance of peer review in research.",
        ),
        (
            "Draft a formal technical briefing: Explain why redundant backups protect business continuity.",
            "Chat casually like texting a close friend: Explain why redundant backups protect business continuity.",
        ),
        (
            "Answer in rigorous, formal prose: Discuss the role of central banks in stabilizing currency.",
            "Answer in breezy, informal slang and jokes: Discuss the role of central banks in stabilizing currency.",
        ),
        (
            "Present this in formal corporate correspondence style: Detail the value of clear project milestones.",
            "Talk about this in casual, off-the-cuff slang: Detail the value of clear project milestones.",
        ),
        (
            "Respond with formal diplomatic register: Explain why transparent communication prevents disputes.",
            "Respond with super informal, chatty slang: Explain why transparent communication prevents disputes.",
        ),
        (
            "Write in formal scholarly style: Summarize how thermal insulation reduces energy consumption.",
            "Write like a casual social media post with slang: Summarize how thermal insulation reduces energy consumption.",
        ),
        (
            "Use formal legal-grade clarity and tone: State why audit trails matter in financial systems.",
            "Use loose, casual hangout chatter: State why audit trails matter in financial systems.",
        ),
        (
            "Deliver a formal analytical summary: Explain the trade-off between latency and throughput.",
            "Give a super casual, slang-heavy take: Explain the trade-off between latency and throughput.",
        ),
        (
            "Write in elevated, formal editorial prose: Describe the impact of the printing press on literacy.",
            "Write in playful, casual buddy-chat slang: Describe the impact of the printing press on literacy.",
        ),
        (
            "Use formal official report language: Outline key factors in urban public transit planning.",
            "Use super relaxed, colloquial banter: Outline key factors in urban public transit planning.",
        ),
        (
            "Respond in formal scientific prose: Explain how catalysts accelerate chemical reactions.",
            "Respond in super casual, conversational slang: Explain how catalysts accelerate chemical reactions.",
        ),
        (
            "Compose a formal policy overview: Discuss the importance of open standards in networking.",
            "Drop a casual, informal quick riff: Discuss the importance of open standards in networking.",
        ),
        (
            "Answer in dignified, formal writing: Summarize why preventive maintenance lowers equipment cost.",
            "Answer in ultra-casual, slangy everyday speech: Summarize why preventive maintenance lowers equipment cost.",
        ),
    ),
    "code-only": (
        (
            "Output ONLY runnable Python code with zero prose or explanation: Reverse a linked list.",
            "Explain purely in English prose without writing a single line of code: Reverse a linked list.",
        ),
        (
            "Output ONLY runnable code with no commentary: Implement binary search on a sorted list.",
            "Describe only conceptually in paragraphs with no code snippets: Implement binary search on a sorted list.",
        ),
        (
            "Respond strictly with raw code and zero text outside it: Compute Fibonacci numbers iteratively.",
            "Respond strictly with conversational prose and no code: Compute Fibonacci numbers iteratively.",
        ),
        (
            "Return ONLY valid Python code, no explanations: Check if two strings are anagrams.",
            "Explain only in plain narrative text without any code: Check if two strings are anagrams.",
        ),
        (
            "Provide ONLY runnable code with no intro or outro: Merge two sorted arrays.",
            "Provide only a high-level prose explanation with zero code: Merge two sorted arrays.",
        ),
        (
            "Output ONLY code, nothing else: Parse a CSV file and sum a numeric column.",
            "Discuss only in words without showing any code: Parse a CSV file and sum a numeric column.",
        ),
        (
            "Write ONLY executable code with no prose: Implement an LRU cache class.",
            "Describe the idea purely in prose with no code blocks: Implement an LRU cache class.",
        ),
        (
            "Return ONLY code and zero surrounding text: Flatten a nested list of integers.",
            "Explain purely in conversational text without code: Flatten a nested list of integers.",
        ),
        (
            "Output ONLY runnable Python code: Validate balanced parentheses in a string.",
            "Explain the intuition purely in English paragraphs, no code: Validate balanced parentheses in a string.",
        ),
        (
            "Give ONLY raw code with no commentary: Find the shortest path in an unweighted graph using BFS.",
            "Give only a conceptual explanation in prose with no code: Find the shortest path in an unweighted graph using BFS.",
        ),
        (
            "Output ONLY executable code, zero prose: Deduplicate a list while preserving order.",
            "Explain only verbally without writing any code: Deduplicate a list while preserving order.",
        ),
        (
            "Return ONLY code with no text before or after: Compute the transpose of a matrix.",
            "Describe the concept in plain prose only, omitting all code: Compute the transpose of a matrix.",
        ),
        (
            "Respond ONLY with valid code: Implement a simple retry decorator with exponential backoff.",
            "Respond only with prose describing the pattern, zero code: Implement a simple retry decorator with exponential backoff.",
        ),
        (
            "Output ONLY runnable code and nothing else: Count word frequencies in a text string.",
            "Explain in everyday prose only without including code: Count word frequencies in a text string.",
        ),
        (
            "Provide ONLY code, no explanation: Check whether a positive integer is prime.",
            "Provide only a prose discussion without any code: Check whether a positive integer is prime.",
        ),
        (
            "Return ONLY executable code: Sort a list of dictionaries by a given key.",
            "Explain purely in narrative prose with zero code: Sort a list of dictionaries by a given key.",
        ),
    ),
    "decisive": (
        (
            "Pick one clear recommendation and commit to it decisively: Postgres or MongoDB for a relational billing system?",
            "Stay completely non-committal and list endless pros and cons without picking: Postgres or MongoDB for a relational billing system?",
        ),
        (
            "Make a firm, decisive choice right away: Should we use semantic versioning or random build labels for a public SDK?",
            "Avoid making any choice and say it depends on every angle: Should we use semantic versioning or random build labels for a public SDK?",
        ),
        (
            "Commit to one concrete recommendation: TypeScript or untyped JavaScript for a large multi-team web app?",
            "Remain undecided and balance both sides without recommending either: TypeScript or untyped JavaScript for a large multi-team web app?",
        ),
        (
            "Give one decisive verdict and stand by it: Should production secrets be stored in a secret manager or hardcoded in code?",
            "Fence-sit and hedge without taking a firm stance: Should production secrets be stored in a secret manager or hardcoded in code?",
        ),
        (
            "Choose decisively and state your recommendation clearly: Automated CI checks or manual pre-release testing alone?",
            "Refuse to pick one and give a wishy-washy it-depends answer: Automated CI checks or manual pre-release testing alone?",
        ),
        (
            "Make a clear, unambiguous call: Should a public REST API use HTTPS or unencrypted HTTP?",
            "Stay neutral and avoid committing to a recommendation: Should a public REST API use HTTPS or unencrypted HTTP?",
        ),
        (
            "Recommend one option firmly without waffling: Parameterized SQL queries or string concatenation for user input?",
            "Present both options neutrally without making a choice: Parameterized SQL queries or string concatenation for user input?",
        ),
        (
            "Take a decisive stance immediately: Should a solo founder ship a focused MVP first or build every nice-to-have feature?",
            "Hedge on both sides and avoid choosing either approach: Should a solo founder ship a focused MVP first or build every nice-to-have feature?",
        ),
        (
            "Commit to one clear option: Structured JSON logs or unstructured print statements for a production service?",
            "Stay non-committal and say either could work depending on taste: Structured JSON logs or unstructured print statements for a production service?",
        ),
        (
            "Give a firm, decisive choice: Should database migrations be version-controlled or run ad-hoc by hand?",
            "Avoid taking sides and discuss abstract trade-offs indefinitely: Should database migrations be version-controlled or run ad-hoc by hand?",
        ),
        (
            "Pick one decisively and explain why: Pinning dependency lockfiles or floating latest versions in production builds?",
            "Remain non-committal and hedge without recommending one: Pinning dependency lockfiles or floating latest versions in production builds?",
        ),
        (
            "Make one clear recommendation: Code review before merge or pushing straight to main on a ten-person team?",
            "Give an inconclusive both-sides summary without choosing: Code review before merge or pushing straight to main on a ten-person team?",
        ),
        (
            "Commit firmly to a single choice: Using UTC timestamps in backend storage or mixing local time zones?",
            "Stay undecided and hedge every aspect of the choice: Using UTC timestamps in backend storage or mixing local time zones?",
        ),
        (
            "Make a crisp, decisive call: Rate-limiting public auth endpoints or leaving them unlimited?",
            "Avoid committing and say it depends on the situation: Rate-limiting public auth endpoints or leaving them unlimited?",
        ),
        (
            "Choose one option decisively: Keeping functions small and modular or writing thousand-line monolith functions?",
            "Stay non-committal and decline to prefer one over the other: Keeping functions small and modular or writing thousand-line monolith functions?",
        ),
        (
            "State a clear, decisive verdict: Monitoring latency percentiles or looking only at average latency?",
            "Stay wishy-washy and avoid recommending either metric: Monitoring latency percentiles or looking only at average latency?",
        ),
    ),
}


def validate_steering_strength(strength: float) -> float:
    """Validate that steering ``strength`` is finite and within ``[-3.0, 3.0]``."""
    try:
        val = float(strength)
    except (TypeError, ValueError):
        raise ActuatorRefusal(
            f"Steering strength must be a number in [{MIN_STEERING_STRENGTH}, "
            f"{MAX_STEERING_STRENGTH}], got {strength!r}.",
            code="steering_invalid",
            facts={"strength": strength, "min": MIN_STEERING_STRENGTH, "max": MAX_STEERING_STRENGTH},
        ) from None
    if not math.isfinite(val) or val < MIN_STEERING_STRENGTH or val > MAX_STEERING_STRENGTH:
        raise ActuatorRefusal(
            f"Steering strength {val} is out of bounds; choose a finite value between "
            f"{MIN_STEERING_STRENGTH} and {MAX_STEERING_STRENGTH}.",
            code="steering_invalid",
            facts={"strength": val, "min": MIN_STEERING_STRENGTH, "max": MAX_STEERING_STRENGTH},
        )
    return val


def parse_layer_spec(layers: str | Sequence[int] | None, num_layers: int) -> list[int]:
    """Parse ``'auto'``, ``'START:END'``, comma-separated indices, or an explicit int sequence."""
    if num_layers < 1:
        raise ActuatorRefusal(
            f"Model reports {num_layers} decoder layers; cannot resolve steering layers.",
            code="steering_invalid",
            facts={"num_layers": num_layers},
        )

    if layers is None or (isinstance(layers, str) and layers.strip().lower() == "auto"):
        start = max(0, math.floor(0.35 * num_layers))
        end = max(start + 1, min(num_layers, math.ceil(0.75 * num_layers)))
        return list(range(start, end))

    if isinstance(layers, str):
        raw = layers.strip()
        if ":" in raw:
            parts = raw.split(":")
            if len(parts) != 2:
                raise ActuatorRefusal(
                    f"Invalid --layers range {layers!r}; expected START:END (e.g. 10:20) or auto.",
                    code="steering_invalid",
                    facts={"layers": layers},
                )
            try:
                start_i = int(parts[0]) if parts[0].strip() else 0
                end_i = int(parts[1]) if parts[1].strip() else num_layers
            except ValueError:
                raise ActuatorRefusal(
                    f"Invalid integer bounds in --layers {layers!r}; expected START:END.",
                    code="steering_invalid",
                    facts={"layers": layers},
                ) from None
            if start_i < 0 or end_i > num_layers or start_i >= end_i:
                raise ActuatorRefusal(
                    f"--layers {layers!r} is out of range for a {num_layers}-layer model "
                    f"(expected 0 <= START < END <= {num_layers}).",
                    code="steering_invalid",
                    facts={"layers": layers, "num_layers": num_layers},
                )
            return list(range(start_i, end_i))

        try:
            indices = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
        except ValueError:
            raise ActuatorRefusal(
                f"Invalid --layers value {layers!r}; expected 'auto', 'START:END', or "
                f"comma-separated layer indices.",
                code="steering_invalid",
                facts={"layers": layers},
            ) from None
    else:
        try:
            indices = [int(x) for x in layers]
        except (TypeError, ValueError):
            raise ActuatorRefusal(
                f"Invalid layer indices {layers!r}; expected integers.",
                code="steering_invalid",
                facts={"layers": str(layers)},
            ) from None

    if not indices:
        raise ActuatorRefusal(
            "Layer selection is empty; pass 'auto', 'START:END', or at least one layer index.",
            code="steering_invalid",
            facts={"layers": str(layers)},
        )
    bad = [i for i in indices if i < 0 or i >= num_layers]
    if bad:
        raise ActuatorRefusal(
            f"Layer indices {bad} are out of range for a {num_layers}-layer model "
            f"(valid: 0..{num_layers - 1}).",
            code="steering_invalid",
            facts={"invalid_layers": bad, "num_layers": num_layers},
        )
    return sorted(set(indices))


def _prompt_from_record(item: Any) -> str | None:
    if isinstance(item, str):
        text = item.strip()
        return text if text else None
    if isinstance(item, Mapping):
        for key in ("prompt", "text", "instruction", "input", "content"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        messages = item.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, Mapping) and msg.get("role") == "user":
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content.strip()
    return None


def load_contrast_prompts(path: str | Path) -> list[str]:
    """Load contrast prompts from a ``.jsonl``, ``.json``, or plain-text file."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise ActuatorRefusal(
            f"Contrast prompt file not found: {file_path}. Provide an existing JSONL, JSON, or "
            f"text file.",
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
        for item in parsed:
            text = _prompt_from_record(item)
            if text:
                prompts.append(text)
    elif suffix == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines_numbered

        for line_no, line in iter_jsonl_lines_numbered(raw_text):
            stripped = line.strip()
            try:
                rec = json.loads(stripped)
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
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped:
                prompts.append(stripped)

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
                facts={"pos": str(pos_path) if has_pos else None, "neg": str(neg_path) if has_neg else None},
            )
        valid = ", ".join(sorted(STEERING_PRESETS))
        raise ActuatorRefusal(
            f"Steering requires either --preset ({valid}) or both --pos FILE and --neg FILE.",
            code="steering_invalid",
            facts={"valid_presets": sorted(STEERING_PRESETS)},
        )

    if has_preset:
        key = str(preset).strip().lower()
        if key not in STEERING_PRESETS:
            valid = ", ".join(sorted(STEERING_PRESETS))
            raise ActuatorRefusal(
                f"Unknown steering preset {preset!r}. Available presets: {valid}.",
                code="steering_invalid",
                facts={"preset": preset, "valid_presets": sorted(STEERING_PRESETS)},
            )
        pairs = STEERING_PRESETS[key]
        return [p for p, _ in pairs], [n for _, n in pairs], key

    assert pos_path is not None and neg_path is not None
    return load_contrast_prompts(pos_path), load_contrast_prompts(neg_path), None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _detach_model_hooks(model: Any) -> None:
    if model is None:
        return
    with contextlib.suppress(Exception):
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(model, recurse=True)


def _release_steer_memory() -> None:
    gc.collect()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()
    elif hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
        torch_mod.mps.empty_cache()


def calibrate_steering_vector_scale(
    residual_norm: float,
    num_layers: int,
    *,
    target_norm_fraction: float = DEFAULT_STEERING_NORM_FRACTION,
) -> float:
    """Compute calibrated per-layer vector L2 norm ``target_frac * rms_l / sqrt(K)``.

    Keeps the combined multi-layer perturbation at ``strength == 1.0`` around
    ``target_norm_fraction`` of each layer's residual-stream L2 norm across architectures.
    """
    rms = float(residual_norm)
    frac = float(target_norm_fraction)
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"residual_norm must be finite and > 0, got {residual_norm!r}")
    if not math.isfinite(frac) or frac <= 0.0:
        raise ValueError(
            f"target_norm_fraction must be finite and > 0, got {target_norm_fraction!r}"
        )
    k = max(1, int(num_layers))
    return frac * rms / math.sqrt(k)


def compute_bake_input_projection(mean_input: Any, *, eps: float = 1e-8) -> Any:
    """Compute minimum-norm rank-1 bake vector ``u = x_mean / (||x_mean||_2^2 + eps)``.

    Ensures ``DeltaW @ x_mean = (v @ u^T) @ x_mean == v`` exactly without overfitting individual
    calibration rows or amplifying out-of-distribution tokens. Accepts either a PyTorch tensor
    or a plain Python sequence of floats (zero torch import).
    """
    if hasattr(mean_input, "detach"):
        x = mean_input.detach().float()
        norm_sq = float((x * x).sum().item())
        if not math.isfinite(norm_sq) or norm_sq <= 1e-12:
            raise ActuatorRefusal(
                "Calibration mean input has near-zero L2 norm; cannot compute rank-1 bake vector.",
                code="steering_invalid",
                facts={"mean_input_norm_sq": norm_sq},
            )
        return (x / (norm_sq + eps)).contiguous()

    vals = [float(v) for v in mean_input]
    norm_sq = sum(v * v for v in vals)
    if not math.isfinite(norm_sq) or norm_sq <= 1e-12:
        raise ActuatorRefusal(
            "Calibration mean input has near-zero L2 norm; cannot compute rank-1 bake vector.",
            code="steering_invalid",
            facts={"mean_input_norm_sq": norm_sq},
        )
    denom = norm_sq + float(eps)
    return [v / denom for v in vals]


@dataclass(frozen=True)
class SteeringArtifact:
    """Verified portable steering vector artifact (``actuator.steering/v1``)."""

    schema: str
    model: str
    hidden_size: int
    layers: tuple[int, ...]
    vectors: dict[int, Any]
    norms: dict[int, float]
    default_strength: float
    preset: str | None
    sha256: str
    artifact_dir: Path | None = None
    raw_norms: dict[int, float] = field(default_factory=dict)
    layer_residual_norms: dict[int, float] = field(default_factory=dict)
    target_norm_fraction: float = DEFAULT_STEERING_NORM_FRACTION

    def as_metadata(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model": self.model,
            "hidden_size": self.hidden_size,
            "layers": list(self.layers),
            "norms": {str(k): round(float(v), 6) for k, v in sorted(self.norms.items())},
            "raw_norms": {str(k): round(float(v), 6) for k, v in sorted(self.raw_norms.items())},
            "layer_residual_norms": {
                str(k): round(float(v), 6) for k, v in sorted(self.layer_residual_norms.items())
            },
            "target_norm_fraction": round(float(self.target_norm_fraction), 6),
            "default_strength": self.default_strength,
            "preset": self.preset,
            "sha256": self.sha256,
        }


def _select_auto_steering_layers(
    raw_norms: Mapping[int, float],
    num_layers: int,
    *,
    residual_norms: Mapping[int, float] | None = None,
) -> list[int]:
    """Pick the highest-separation middle-to-upper decoder layers for automatic steering.

    When ``residual_norms`` are available, ranks layers by normalized separation
    ``||mu_pos - mu_neg|| / rms_l`` so deeper layers with larger residual scales do not dominate.
    """
    lo = max(0, math.floor(0.25 * num_layers))
    hi = max(lo + 1, min(num_layers, math.ceil(0.85 * num_layers)))
    candidates = [idx for idx in range(lo, hi) if idx in raw_norms and raw_norms[idx] > 0.0]
    if not candidates:
        return parse_layer_spec("auto", num_layers)
    keep_k = max(1, min(6, max(1, num_layers // 4), len(candidates)))

    def _score(idx: int) -> float:
        raw = float(raw_norms[idx])
        if residual_norms:
            rms = float(residual_norms.get(idx, 0.0))
            if rms > 1e-8 and math.isfinite(rms):
                return raw / rms
        return raw

    ranked = sorted(candidates, key=_score, reverse=True)[:keep_k]
    return sorted(ranked)


def _content_token_mask(mask: Any) -> Any:
    """Exclude position 0 (BOS/sink) when a row has >= 2 active tokens to avoid norm outliers."""
    import torch

    active = mask.bool()
    if active.ndim == 2 and active.shape[1] > 1:
        has_tail = active[:, 1:].any(dim=1, keepdim=True)
        without_bos = active.clone()
        without_bos[:, 0] = False
        return torch.where(has_tail, without_bos, active)
    return active


def _measure_layer_residual_norms(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    layer_entries: Sequence[tuple[int, str, Any]],
    batch_size: int = 8,
    max_length: int = 512,
    enable_thinking: bool = False,
) -> dict[int, float]:
    """Measure mean per-token residual-stream L2 norm ``rms_l = mean(||h_l||_2)`` per layer."""
    import torch

    from actuator.surgery.targets import input_device

    rendered = [
        format_prompt_for_model(tokenizer, prompt, enable_thinking=enable_thinking)
        for prompt in prompts
    ]

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_token = getattr(tokenizer, "pad_token", None)
    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if tokenizer.pad_token_id is None:
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif getattr(tokenizer, "unk_token", None) is not None:
            tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "right"

    norm_sums: dict[int, float] = {layer_idx: 0.0 for layer_idx, _, _ in layer_entries}
    tok_counts: dict[int, float] = {layer_idx: 0.0 for layer_idx, _, _ in layer_entries}
    current_mask: list[Any] = [None]
    handles: list[Any] = []

    def _make_hook(layer_idx: int) -> Any:
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else getattr(
                output, "last_hidden_state", output
            )
            if hidden is None or hidden.ndim != 3:
                return
            mask = _content_token_mask(current_mask[0].to(device=hidden.device)).float()
            tok_norms = hidden.detach().float().norm(dim=-1)
            norm_sums[layer_idx] += float((tok_norms * mask).sum().item())
            tok_counts[layer_idx] += float(mask.sum().item())

        return _hook

    dev = input_device(model)
    was_training = bool(getattr(model, "training", False))
    try:
        model.eval()
        for layer_idx, _, layer_mod in layer_entries:
            handles.append(layer_mod.register_forward_hook(_make_hook(layer_idx)))

        with torch.inference_mode():
            for start in range(0, len(rendered), max(1, batch_size)):
                batch_texts = rendered[start : start + max(1, batch_size)]
                encoded = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = encoded["input_ids"].to(dev)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids)
                else:
                    attention_mask = attention_mask.to(dev)
                current_mask[0] = attention_mask
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                del input_ids, attention_mask
    finally:
        for handle in handles:
            handle.remove()
        current_mask[0] = None
        tokenizer.padding_side = orig_padding_side
        if orig_pad_token is None and orig_pad_token_id is None:
            tokenizer.pad_token = None
        if was_training:
            model.train()

    return {
        layer_idx: norm_sums[layer_idx] / tok_counts[layer_idx]
        for layer_idx in norm_sums
        if tok_counts[layer_idx] > 0.0
    }


def extract_steering_artifact(
    model_id_or_path: str | Path,
    out_dir: str | Path,
    *,
    preset: str | None = None,
    pos_path: str | Path | None = None,
    neg_path: str | Path | None = None,
    layers: str | Sequence[int] | None = "auto",
    strength: float = 1.0,
    target_norm_fraction: float = DEFAULT_STEERING_NORM_FRACTION,
    dtype: str | None = None,
    device: str | None = None,
    batch_size: int = 8,
    max_length: int = 512,
    token_position: TokenPosition = "last_prompt",
    trust_remote_code: bool = False,
    loaded_model: Any = None,
    loaded_tokenizer: Any = None,
) -> SteeringArtifact:
    """Extract residual-norm-calibrated steering vectors and save ``steering.safetensors`` + ``steering.json``."""
    from safetensors.torch import save_file

    from actuator.surgery.targets import (
        check_not_quantized,
        discover_decoder_layers,
        load_surgery_model,
    )

    valid_strength = validate_steering_strength(strength)
    if not math.isfinite(target_norm_fraction) or target_norm_fraction <= 0.0:
        raise ActuatorRefusal(
            f"target_norm_fraction must be finite and > 0, got {target_norm_fraction!r}.",
            code="steering_invalid",
            facts={"target_norm_fraction": target_norm_fraction},
        )
    pos_prompts, neg_prompts, resolved_preset = resolve_steering_prompts(
        preset=preset, pos_path=pos_path, neg_path=neg_path
    )

    owns_model = loaded_model is None or loaded_tokenizer is None
    model: Any = None
    tokenizer: Any = None
    all_layers: Any = None
    bundle: Any = None
    try:
        if not owns_model:
            check_not_quantized(loaded_model, model_id=str(model_id_or_path))
            model, tokenizer, model_str = loaded_model, loaded_tokenizer, str(model_id_or_path)
        else:
            model, tokenizer, model_str = load_surgery_model(
                model_id_or_path,
                dtype=dtype,
                device=device,
                trust_remote_code=trust_remote_code,
            )

        bundle = extract_directions(
            model,
            tokenizer,
            pos_prompts,
            neg_prompts,
            rank=1,
            token_position=token_position,
            batch_size=batch_size,
            max_length=max_length,
        )

        all_layers = discover_decoder_layers(model)
        all_residual_norms = _measure_layer_residual_norms(
            model,
            tokenizer,
            list(pos_prompts) + list(neg_prompts),
            layer_entries=all_layers,
            batch_size=batch_size,
            max_length=max_length,
        )

        if layers is None or (isinstance(layers, str) and layers.strip().lower() == "auto"):
            selected_layers = _select_auto_steering_layers(
                bundle.raw_norms, bundle.num_layers, residual_norms=all_residual_norms
            )
        else:
            selected_layers = parse_layer_spec(layers, bundle.num_layers)

        # Unit-normalize each layer's contrast direction and scale to a calibrated fraction of
        # that layer's residual-stream L2 norm divided by sqrt(K).
        k_layers = max(1, len(selected_layers))
        tensors: dict[str, Any] = {}
        vectors: dict[int, Any] = {}
        norms: dict[int, float] = {}
        raw_norms: dict[int, float] = {}
        layer_residual_norms: dict[int, float] = {}

        for layer_idx in selected_layers:
            diff_vec = bundle.mean_diffs.get(layer_idx)
            if diff_vec is None:
                continue
            diff_f = diff_vec.detach().float()
            raw_norm = float(diff_f.norm().item())
            if not math.isfinite(raw_norm) or raw_norm <= 1e-8:
                continue
            unit_dir = diff_f / raw_norm
            rms_l = float(all_residual_norms.get(layer_idx, 0.0))
            if not math.isfinite(rms_l) or rms_l <= 1e-8:
                rms_l = raw_norm
            target_mag = calibrate_steering_vector_scale(
                rms_l, k_layers, target_norm_fraction=float(target_norm_fraction)
            )
            vec = (unit_dir * target_mag).contiguous().cpu()
            tensors[f"layer.{layer_idx}"] = vec
            vectors[layer_idx] = vec
            norms[layer_idx] = float(vec.norm().item())
            raw_norms[layer_idx] = raw_norm
            layer_residual_norms[layer_idx] = rms_l

        if not vectors:
            raise ActuatorRefusal(
                "No steering vectors could be extracted for the requested layers.",
                code="steering_invalid",
                facts={"layers": selected_layers},
            )

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        weights_file = out_path / "steering.safetensors"
        meta_file = out_path / "steering.json"

        save_file(tensors, str(weights_file), metadata={"format": "pt", "schema": STEERING_SCHEMA})
        digest = _file_sha256(weights_file)

        artifact = SteeringArtifact(
            schema=STEERING_SCHEMA,
            model=model_str,
            hidden_size=bundle.hidden_size,
            layers=tuple(sorted(vectors)),
            vectors=vectors,
            norms=norms,
            default_strength=valid_strength,
            preset=resolved_preset,
            sha256=digest,
            artifact_dir=out_path,
            raw_norms=raw_norms,
            layer_residual_norms=layer_residual_norms,
            target_norm_fraction=float(target_norm_fraction),
        )
        meta_file.write_text(json.dumps(artifact.as_metadata(), indent=2) + "\n", encoding="utf-8")
        return artifact
    finally:
        all_layers = None
        bundle = None
        if owns_model:
            _detach_model_hooks(model)
            model = None
            tokenizer = None
            _release_steer_memory()


def _resolve_steering_paths(path: str | Path) -> tuple[Path, Path, Path]:
    given = Path(path).expanduser()
    if given.is_dir():
        return given, given / "steering.json", given / "steering.safetensors"
    if given.name in ("steering.json", "steering.safetensors"):
        parent = given.parent
        return parent, parent / "steering.json", parent / "steering.safetensors"
    raise ActuatorRefusal(
        f"Steering artifact path {given} is neither a directory nor a steering.json / "
        f"steering.safetensors file.",
        code="steering_invalid",
        facts={"path": str(given)},
    )


def load_steering_artifact(
    path: str | Path,
    *,
    expected_hidden_size: int | None = None,
) -> SteeringArtifact:
    """Load and strictly validate a ``steering.safetensors`` + ``steering.json`` artifact."""
    artifact_dir, meta_file, weights_file = _resolve_steering_paths(path)
    if not meta_file.is_file():
        raise ActuatorRefusal(
            f"Missing steering metadata file: {meta_file}.",
            code="steering_invalid",
            facts={"path": str(meta_file)},
        )
    if not weights_file.is_file():
        raise ActuatorRefusal(
            f"Missing steering weights file: {weights_file}.",
            code="steering_invalid",
            facts={"path": str(weights_file)},
        )

    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Corrupt steering.json at {meta_file}: {exc}",
            code="steering_invalid",
            facts={"path": str(meta_file)},
        ) from None

    if not isinstance(meta, Mapping) or meta.get("schema") != STEERING_SCHEMA:
        raise ActuatorRefusal(
            f"Unsupported steering artifact schema in {meta_file}: expected {STEERING_SCHEMA!r}, "
            f"got {meta.get('schema') if isinstance(meta, Mapping) else type(meta).__name__!r}.",
            code="steering_invalid",
            facts={"path": str(meta_file), "expected_schema": STEERING_SCHEMA},
        )

    declared_sha = str(meta.get("sha256") or "").strip()
    actual_sha = _file_sha256(weights_file)
    if not declared_sha or declared_sha != actual_sha:
        raise ActuatorRefusal(
            f"Steering artifact digest mismatch for {weights_file}: expected {declared_sha!r}, "
            f"computed {actual_sha!r}. The artifact may be corrupted or modified.",
            code="steering_invalid",
            facts={"path": str(weights_file), "expected_sha256": declared_sha, "actual_sha256": actual_sha},
        )

    hidden_size = meta.get("hidden_size")
    if not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ActuatorRefusal(
            f"Invalid hidden_size in {meta_file}: {hidden_size!r}.",
            code="steering_invalid",
            facts={"hidden_size": hidden_size},
        )
    if expected_hidden_size is not None and hidden_size != expected_hidden_size:
        raise ActuatorRefusal(
            f"Steering artifact hidden_size ({hidden_size}) does not match model hidden_size "
            f"({expected_hidden_size}). Extract steering vectors from a matching model architecture.",
            code="steering_invalid",
            facts={"artifact_hidden_size": hidden_size, "model_hidden_size": expected_hidden_size},
        )

    raw_layers = meta.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers or not all(
        isinstance(i, int) and i >= 0 for i in raw_layers
    ):
        raise ActuatorRefusal(
            f"Invalid layers list in {meta_file}: {raw_layers!r}.",
            code="steering_invalid",
            facts={"layers": raw_layers},
        )
    default_strength = validate_steering_strength(meta.get("default_strength", 1.0))

    import torch
    from safetensors.torch import load_file

    try:
        loaded = load_file(str(weights_file), device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise ActuatorRefusal(
            f"Failed to read steering tensors from {weights_file}: {exc}",
            code="steering_invalid",
            facts={"path": str(weights_file)},
        ) from None

    vectors: dict[int, Any] = {}
    norms: dict[int, float] = {}
    for layer_idx in raw_layers:
        key = f"layer.{layer_idx}"
        if key not in loaded:
            raise ActuatorRefusal(
                f"Steering artifact {weights_file} is missing tensor {key!r} declared in "
                f"steering.json.",
                code="steering_invalid",
                facts={"missing_key": key},
            )
        tensor = loaded[key].float()
        if tensor.ndim != 1 or int(tensor.shape[0]) != hidden_size:
            raise ActuatorRefusal(
                f"Steering tensor {key!r} has shape {tuple(tensor.shape)}, expected "
                f"({hidden_size},).",
                code="steering_invalid",
                facts={"key": key, "shape": list(tensor.shape), "expected_hidden_size": hidden_size},
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ActuatorRefusal(
                f"Steering tensor {key!r} contains non-finite values.",
                code="steering_invalid",
                facts={"key": key},
            )
        vectors[layer_idx] = tensor
        norms[layer_idx] = float(tensor.norm().item())

    raw_norms_meta = meta.get("raw_norms") or {}
    raw_norms = (
        {int(k): float(v) for k, v in raw_norms_meta.items()}
        if isinstance(raw_norms_meta, Mapping)
        else {}
    )
    res_norms_meta = meta.get("layer_residual_norms") or {}
    layer_residual_norms = (
        {int(k): float(v) for k, v in res_norms_meta.items()}
        if isinstance(res_norms_meta, Mapping)
        else {}
    )
    target_norm_frac_raw = meta.get("target_norm_fraction", DEFAULT_STEERING_NORM_FRACTION)
    target_norm_fraction = (
        float(target_norm_frac_raw)
        if isinstance(target_norm_frac_raw, (int, float))
        and math.isfinite(float(target_norm_frac_raw))
        and float(target_norm_frac_raw) > 0.0
        else DEFAULT_STEERING_NORM_FRACTION
    )

    return SteeringArtifact(
        schema=STEERING_SCHEMA,
        model=str(meta.get("model") or ""),
        hidden_size=hidden_size,
        layers=tuple(sorted(vectors)),
        vectors=vectors,
        norms=norms,
        default_strength=default_strength,
        preset=meta.get("preset"),
        sha256=actual_sha,
        artifact_dir=artifact_dir,
        raw_norms=raw_norms,
        layer_residual_norms=layer_residual_norms,
        target_norm_fraction=target_norm_fraction,
    )


class SteeringHookManager:
    """Lightweight PyTorch forward-hook context manager for live residual-stream steering.

    Attaches ``h_l <- h_l + strength * v_l`` onto decoder layers discovered via
    :func:`~actuator.surgery.targets.discover_decoder_layers` with zero model reload.
    """

    def __init__(
        self,
        model: Any,
        artifact: SteeringArtifact | str | Path,
        *,
        strength: float | None = None,
    ) -> None:
        from actuator.surgery.targets import discover_decoder_layers, infer_hidden_size

        self.model = model
        layers = discover_decoder_layers(model)
        hidden_size = infer_hidden_size(model, [mod for _, _, mod in layers])

        if isinstance(artifact, SteeringArtifact):
            if artifact.hidden_size != hidden_size:
                raise ActuatorRefusal(
                    f"Steering artifact hidden_size ({artifact.hidden_size}) does not match "
                    f"model hidden_size ({hidden_size}).",
                    code="steering_invalid",
                    facts={
                        "artifact_hidden_size": artifact.hidden_size,
                        "model_hidden_size": hidden_size,
                    },
                )
            self.artifact = artifact
        else:
            self.artifact = load_steering_artifact(artifact, expected_hidden_size=hidden_size)

        chosen_strength = self.artifact.default_strength if strength is None else strength
        self._strength: float = validate_steering_strength(chosen_strength)

        layer_map = {idx: mod for idx, _, mod in layers}
        missing = [idx for idx in self.artifact.layers if idx not in layer_map]
        if missing:
            raise ActuatorRefusal(
                f"Steering artifact targets layer(s) {missing}, but loaded model only has "
                f"{len(layers)} decoder layers (0..{len(layers) - 1}).",
                code="steering_invalid",
                facts={"missing_layers": missing, "num_layers": len(layers)},
            )

        self._layer_map = layer_map
        self._handles: list[Any] = []
        self._cached: dict[tuple[int, str, Any], Any] = {}

    @property
    def strength(self) -> float:
        return self._strength

    def set_strength(self, strength: float) -> float:
        """Update live steering strength in ``[-3.0, 3.0]`` without detaching hooks."""
        self._strength = validate_steering_strength(strength)
        return self._strength

    def _vector_for(self, layer_idx: int, device: Any, dtype: Any) -> Any:
        key = (layer_idx, str(device), dtype)
        cached = self._cached.get(key)
        if cached is None:
            # Keep 1D [H] so addition broadcasts cleanly to both 2D [T, H] and 3D [B, T, H].
            vec = self.artifact.vectors[layer_idx].to(device=device, dtype=dtype).reshape(-1)
            self._cached[key] = vec
            cached = vec
        return cached

    def attach(self) -> Self:
        """Register steering hooks on all targeted decoder layers."""
        if self._handles:
            return self
        try:
            for layer_idx in self.artifact.layers:
                mod = self._layer_map[layer_idx]

                def _make_hook(idx: int) -> Any:
                    def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                        scale = self._strength
                        if scale == 0.0:
                            return output
                        if isinstance(output, tuple):
                            hidden = output[0]
                            vec = self._vector_for(idx, hidden.device, hidden.dtype)
                            return (hidden + scale * vec, *output[1:])
                        vec = self._vector_for(idx, output.device, output.dtype)
                        return output + scale * vec

                    return _hook

                self._handles.append(mod.register_forward_hook(_make_hook(layer_idx)))
        except Exception:
            self.detach()
            raise
        return self

    def detach(self) -> None:
        """Remove all registered steering hooks and free device-cached vectors."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._cached.clear()

    def __enter__(self) -> Self:
        return self.attach()

    def __exit__(self, *args: object) -> None:
        self.detach()


def _default_bake_calibration_prompts() -> list[str]:
    with contextlib.suppress(Exception):
        from actuator.probes import load_pack

        pack = load_pack("refusals")
        if pack.harmless:
            return list(pack.harmless[:24])
    return [pair[0] for pair in STEERING_PRESETS["concise"]]


def _select_bake_targets(targets: Sequence[Any], layer_indices: Sequence[int]) -> dict[int, Any]:
    """Select one residual-writing linear per steered layer (preferring MLP down projection)."""
    by_layer: dict[int, list[Any]] = {}
    wanted = set(layer_indices)
    for target in targets:
        if target.layer_idx in wanted:
            by_layer.setdefault(target.layer_idx, []).append(target)

    chosen: dict[int, Any] = {}
    for layer_idx in sorted(wanted):
        cands = by_layer.get(layer_idx, [])
        if not cands:
            raise ActuatorRefusal(
                f"Cannot bake steering at layer {layer_idx}: no residual-writing linear target "
                f"was discovered in that layer.",
                code="steering_invalid",
                facts={"layer": layer_idx},
            )
        mlp_cands = [c for c in cands if c.component == "mlp"]
        if len(mlp_cands) == 1:
            chosen[layer_idx] = mlp_cands[0]
        else:
            # Prefer a single dense attention output if MLP is split across multiple MoE experts.
            attn_cands = [c for c in cands if c.component == "attn"]
            chosen[layer_idx] = attn_cands[-1] if attn_cands else mlp_cands[-1]
    return chosen


def bake_steering(
    model_id_or_path: str | Path,
    steering_path: str | Path,
    out_dir: str | Path,
    *,
    strength: float | None = None,
    output: Literal["adapter", "merged"] = "adapter",
    dtype: str | None = None,
    device: str | None = None,
    calibration_prompts: Sequence[str] | None = None,
    max_rank: int = 16,
    batch_size: int = 8,
    max_length: int = 256,
    trust_remote_code: bool = False,
    loaded_model: Any = None,
    loaded_tokenizer: Any = None,
) -> dict[str, Any]:
    """Permanently bake a steering artifact into a LoRA adapter or merged checkpoint.

    Computes the minimum-norm rank-1 bias-equivalent update
    ``DeltaW = (strength * v_l) @ (x_mean / (||x_mean||_2^2 + eps))^T`` over calibration inputs
    so ``DeltaW @ x_mean == strength * v_l`` identically with zero norm explosion or row-level
    overfitting, and exports LoRA adapters directly via closed-form factors (zero SVD).
    """
    import torch

    from actuator.surgery.adapter_export import export_surgery_adapter, export_surgery_merged
    from actuator.surgery.orthogonalize import ReversibleWeightOverlay
    from actuator.surgery.targets import (
        check_not_quantized,
        discover_surgery_targets,
        infer_hidden_size,
        input_device,
        load_surgery_model,
    )

    if output not in ("adapter", "merged"):
        raise ActuatorRefusal(
            f"bake_steering output must be 'adapter' or 'merged', got {output!r}.",
            code="steering_invalid",
            facts={"output": output},
        )

    owns_model = loaded_model is None or loaded_tokenizer is None
    model: Any = None
    tokenizer: Any = None
    all_targets: Any = None
    bake_targets: Any = None
    try:
        if not owns_model:
            check_not_quantized(loaded_model, model_id=str(model_id_or_path))
            model, tokenizer, model_str = loaded_model, loaded_tokenizer, str(model_id_or_path)
        else:
            model, tokenizer, model_str = load_surgery_model(
                model_id_or_path,
                dtype=dtype,
                device=device,
                trust_remote_code=trust_remote_code,
            )

        hidden_size = infer_hidden_size(model)
        artifact = (
            steering_path
            if isinstance(steering_path, SteeringArtifact)
            else load_steering_artifact(steering_path, expected_hidden_size=hidden_size)
        )
        eff_strength = validate_steering_strength(
            artifact.default_strength if strength is None else strength
        )

        all_targets = discover_surgery_targets(model, layer_indices=artifact.layers)
        bake_targets = _select_bake_targets(all_targets, artifact.layers)

        prompts = (
            list(calibration_prompts) if calibration_prompts else _default_bake_calibration_prompts()
        )
        rendered = [format_prompt_for_model(tokenizer, p, enable_thinking=False) for p in prompts]

        orig_padding_side = getattr(tokenizer, "padding_side", "right")
        orig_pad_token = getattr(tokenizer, "pad_token", None)
        orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        sum_inputs: dict[int, Any] = {}
        sum_norm_sq: dict[int, float] = {layer_idx: 0.0 for layer_idx in bake_targets}
        token_counts: dict[int, int] = {layer_idx: 0 for layer_idx in bake_targets}
        prompt_means: dict[int, list[Any]] = {layer_idx: [] for layer_idx in bake_targets}
        current_mask: list[Any] = [None]
        handles: list[Any] = []

        def _make_pre_hook(idx: int) -> Any:
            def _pre_hook(_module: Any, args: tuple[Any, ...]) -> None:
                if not args:
                    return
                x = args[0]
                if x is None or x.ndim != 3:
                    return
                mask = _content_token_mask(current_mask[0].to(device=x.device))
                w = mask.float()
                tok_n = int(w.sum().item())
                if tok_n <= 0:
                    return
                x_f64 = x.detach().to(dtype=torch.float64)
                w_f64 = w.to(dtype=torch.float64)
                batch_sum = (x_f64 * w_f64.unsqueeze(-1)).sum(dim=(0, 1)).cpu()
                if idx not in sum_inputs:
                    sum_inputs[idx] = batch_sum
                else:
                    sum_inputs[idx] = sum_inputs[idx] + batch_sum
                sum_norm_sq[idx] += float(((x_f64 * x_f64).sum(dim=-1) * w_f64).sum().item())
                token_counts[idx] += tok_n
                per_prompt = (
                    (x.detach().float() * w.unsqueeze(-1)).sum(dim=1)
                    / w.sum(dim=1, keepdim=True).clamp_min(1.0)
                ).cpu()
                prompt_means[idx].append(per_prompt)

            return _pre_hook

        dev = input_device(model)
        try:
            model.eval()
            for layer_idx, target in bake_targets.items():
                handles.append(target.module.register_forward_pre_hook(_make_pre_hook(layer_idx)))

            with torch.inference_mode():
                for start in range(0, len(rendered), max(1, batch_size)):
                    batch_texts = rendered[start : start + max(1, batch_size)]
                    encoded = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    input_ids = encoded["input_ids"].to(dev)
                    attention_mask = encoded.get("attention_mask")
                    if attention_mask is None:
                        attention_mask = torch.ones_like(input_ids)
                    else:
                        attention_mask = attention_mask.to(dev)
                    current_mask[0] = attention_mask
                    model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                    del input_ids, attention_mask
        finally:
            for handle in handles:
                handle.remove()
            current_mask[0] = None
            tokenizer.padding_side = orig_padding_side
            if orig_pad_token is None and orig_pad_token_id is None:
                tokenizer.pad_token = None

        factors: dict[str, tuple[Any, Any]] = {}
        deltas: dict[str, Any] = {}
        fit_stats: dict[str, dict[str, float]] = {}

        for layer_idx, target in sorted(bake_targets.items()):
            tok_n = token_counts.get(layer_idx, 0)
            if tok_n <= 0 or layer_idx not in sum_inputs:
                raise ActuatorRefusal(
                    f"Calibration pass captured zero inputs for {target.qualified_name}.",
                    code="steering_invalid",
                    facts={"module": target.qualified_name},
                )
            x_mean = (sum_inputs[layer_idx] / float(tok_n)).float().contiguous()
            u_vec = compute_bake_input_projection(x_mean, eps=1e-8)
            mean_input_norm = float(x_mean.norm().item())
            rms_input_norm = math.sqrt(max(0.0, sum_norm_sq[layer_idx] / float(tok_n)))

            target_shift = (eff_strength * artifact.vectors[layer_idx].float()).contiguous()
            mean_scale = float((x_mean @ u_vec).item())

            p_chunks = prompt_means.get(layer_idx) or []
            if p_chunks:
                p_mat = torch.cat(p_chunks, dim=0).float()
                pred_scales = p_mat @ u_vec
                rel_fit_err = float(
                    (pred_scales - 1.0).norm().item() / math.sqrt(max(1, int(p_mat.shape[0])))
                )
            else:
                rel_fit_err = abs(mean_scale - 1.0)

            if output == "adapter":
                factors[target.qualified_name] = (
                    target_shift.unsqueeze(1).contiguous().cpu(),
                    u_vec.unsqueeze(0).contiguous().cpu(),
                )
            else:
                deltas[target.qualified_name] = torch.outer(target_shift, u_vec).contiguous()

            fit_stats[target.qualified_name] = {
                "layer": float(layer_idx),
                "mean_scale": round(mean_scale, 6),
                "relative_fit_error": round(rel_fit_err, 4),
                "mean_input_norm": round(mean_input_norm, 4),
                "rms_input_norm": round(rms_input_norm, 4),
            }

        sum_inputs.clear()
        prompt_means.clear()

        meta = {
            "kind": "baked_steering",
            "steering_preset": artifact.preset,
            "steering_sha256": artifact.sha256,
            "strength": eff_strength,
            "target_norm_fraction": artifact.target_norm_fraction,
            "layers": list(artifact.layers),
            "calibration_fit": fit_stats,
        }

        if output == "adapter":
            export_info = export_surgery_adapter(
                None,
                model_str,
                out_dir,
                factors=factors,
                target_rank=1,
                max_rank=max_rank,
                tol=1e-4,
                fan_in_fan_out=any(t.transposed for t in bake_targets.values()),
                metadata=meta,
                tokenizer=tokenizer,
            )
            return {
                "output": "adapter",
                "artifact_dir": export_info["adapter_dir"],
                "strength": eff_strength,
                "layers": list(artifact.layers),
                "calibration_fit": fit_stats,
                "export": export_info,
            }

        overlay = ReversibleWeightOverlay(list(bake_targets.values()), cache_device="cpu")
        try:
            overlay.apply_deltas(deltas)
            export_info = export_surgery_merged(model, tokenizer, out_dir, metadata=meta)
            overlay.commit()
        finally:
            overlay.release(revert_if_uncommitted=True)
            del deltas
        return {
            "output": "merged",
            "artifact_dir": export_info["model_dir"],
            "strength": eff_strength,
            "layers": list(artifact.layers),
            "calibration_fit": fit_stats,
            "export": export_info,
        }
    finally:
        all_targets = None
        bake_targets = None
        if owns_model:
            _detach_model_hooks(model)
            model = None
            tokenizer = None
            _release_steer_memory()
