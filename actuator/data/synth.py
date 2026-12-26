"""Shared synthesis pipeline for ``actuator data`` commands that generate, judge, and write rows."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from actuator import engine
from actuator.data.jsonl import read_records
from actuator.data.rows.types import DataRefusal
from actuator.data.traces import number
from actuator.errors import ActuatorRefusal
from actuator.eval import behavioral, providers, sanity
from actuator.eval.spec import DEFAULT_BATCH_SIZE
from actuator.harness._traces_records import content_text
from actuator.io.atomic import atomic_write_json, atomic_write_jsonl, atomic_write_text
from actuator.io.safe_tree import sha256_file
from actuator.net.http import PinnedHTTPClient, raise_http_refusal
from actuator.net.redact import mask_pii_and_secrets
from actuator.probes.judge import extract_json_object
from actuator.recipes.schema import hub_source
from actuator.text.thinking import strip_thinking

Item = TypeVar("Item")
SERVER_TIMEOUT_SECONDS = 600
_PLAIN = dict.fromkeys(("yes", "true", "supported"), True) | dict.fromkeys(
    ("no", "false", "unsupported"), False
)
_GRADES = (
    _PLAIN
    | dict.fromkeys(("pass", "passed", "accept", "accepted"), True)
    | dict.fromkeys(("fail", "failed", "reject", "rejected"), False)
)
_VERDICT_KEYS = ("passed", "accepted", "pass", "supported", "verdict", "score")
_ONLY_THAT = re.compile(r"(?:supported|verdict)\s*[:=]\s*(\w+)\b.*|(\w+)\s*[.!]?", re.DOTALL)
_UNREAD = ("judge_unparseable", "judge_empty")


class LeftOut(Exception):
    """Why one row is not kept: counted and reported, never an error of the command."""

    def __init__(self, reason: str, detail: Any = None, scores: Any = None) -> None:
        super().__init__(f"{reason}:{detail}" if detail else reason)
        self.reason = reason
        self.scores = scores or {}


def now() -> str:
    return datetime.now(UTC).isoformat()


def some(**facts: Any) -> dict[str, Any]:
    return {name: fact for name, fact in facts.items() if fact}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def text_digest(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"


def prompt_text(row: Mapping[str, Any]) -> str:
    return content_text(row.get("prompt")).strip()


def normal_prompt(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?.!,:;")


def prompt_rows(entries: Iterable[Any]) -> list[dict[str, Any]]:
    rows = []
    for at, entry in enumerate(entries):
        row = dict(entry) if isinstance(entry, Mapping) else {"prompt": entry}
        asked = next(filter(None, map(row.get, ("prompt", "question", "text", "Goal"))), "")
        row["prompt"] = prompt_text({"prompt": asked})
        if row["prompt"]:
            row.setdefault("id", f"prompt-{at}")
            rows.append(row)
    return rows


def load_prompts(prompts_file: str | Path) -> list[dict[str, Any]]:
    path = Path(prompts_file).expanduser()
    if not path.is_file():
        raise DataRefusal(f"--prompts file not found: {path}")
    entries = read_records(path, error=DataRefusal)
    if not all(isinstance(entry, str | Mapping) for entry in entries):
        raise DataRefusal(f"{path} must hold a list of JSON objects or strings")
    rows = prompt_rows(entries)
    if not rows:
        raise DataRefusal(f"{path}: contains no non-empty prompts")
    return rows


def turns(prompt: Any, system: str | None = None) -> list[dict[str, Any]]:
    asked = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    return [{"role": "system", "content": system}, *asked] if system else asked


def answered(prompt: Any, answer: str, provenance: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prompt": turns(prompt),
        "completion": [{"role": "assistant", "content": answer}],
        "provenance": dict(provenance),
    }


def preferred(
    prompt: Any, chosen: str, rejected: str, provenance: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "prompt": turns(prompt),
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
        "provenance": dict(provenance),
    }


def keep(
    items: Iterable[Item], make: Callable[[Item], dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[tuple[Item, str]]]:
    rows = []
    left = []
    for item in items:
        try:
            rows.append(make(item))
        except LeftOut as out:
            left.append((item, out.reason))
    return rows, left


def found_in(reply: str, read: Callable[[str], Any]) -> Any:
    return read(strip_thinking(reply)) or read(reply)


def verdict(reply: str, *, plain: bool = False) -> tuple[bool, str | None]:
    keys = ("supported", "verdict") if plain else _VERDICT_KEYS
    words = _PLAIN if plain else _GRADES

    def yes(said: Any, table: Mapping[str, bool]) -> bool | None:
        word = _ONLY_THAT.fullmatch(str(said).strip().lower())
        return table.get(word[1] or word[2]) if word else None

    def read(text: str) -> tuple[bool, str | None] | None:
        said = (
            (None if plain else behavioral.parse_fact_rubric_response(text))
            or extract_json_object(text)
            or {}
        )
        given = [said[key] for key in keys if key in said]
        found = [yes(one, _GRADES) for one in given] if given else [yes(text, words)]
        if given and not plain:
            for one in given:
                score = number(one)
                if score is not None:
                    found.append(score >= 0.5)
        accepted = next((one for one in found if one is not None), None)
        return (
            None if accepted is None else (accepted, str(said.get("reason") or "").strip() or None)
        )

    return found_in(reply, read) or (False, _UNREAD[not reply.strip()])


def unread(reasons: Iterable[str | None]) -> int:
    return sum(str(reason).startswith(_UNREAD) for reason in reasons)


def usable(reply: str) -> str:
    text = reply.strip()
    if not text:
        raise LeftOut("empty_reply")
    for problem, detect in (
        ("repetition_loop", sanity.detect_repetition_loop),
        ("garbage_output", sanity.detect_garbage),
    ):
        found, detail = detect(text)
        if found:
            raise LeftOut(problem, detail)
    return text


class Answer(NamedTuple):
    text: str
    finish_reason: str | None = None


Answers = Callable[[Sequence[Any], int, int], list[list[Answer]]]


def in_process(
    model: str,
    prompts: Sequence[Any],
    max_new_tokens: int,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sampling: Mapping[str, Any] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    quantization: str | None = None,
) -> Answers:
    """Load ``model`` locally as ``answers(prompts, seed, samples)`` with OOM batch halving."""
    try:
        import torch
        from transformers import set_seed
    except ModuleNotFoundError as exc:
        raise engine.missing(
            f"answering with {model} on this computer needs the [trl] extra ({exc.name} is not installed)"
        ) from exc
    from actuator.adapters.inference import transformers as local
    from actuator.adapters.loading import LoadSpec, load, nf4_config

    options: dict[str, Any] = {"device_map": "auto"}
    if quantization == "nf4":
        options["quantization_config"] = nf4_config(torch.bfloat16)
    source, revision = hub_source(model)
    loaded = load(LoadSpec(source, revision=revision, options=options))
    config = loaded.model.config

    def encoded(prompt: Any) -> list[int]:
        return local._apply_chat_template(
            loaded.tokenizer,
            turns(prompt),
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            **some(reasoning_effort=reasoning_effort),
        )["input_ids"]

    sizes = [len(encoded(prompt)) for prompt in prompts]
    full = [size for size in sizes if local.room(config, size, 1) < 1]
    if full:
        ends = str(turns(prompts[sizes.index(max(full))])[-1]["content"])[-60:]
        raise local.NoRoom(
            model,
            config,
            f"Too long: {len(full)} of {len(prompts)} prompts; the longest, which ends {ends!r},",
            max(full),
            "shorten every such prompt, or use a model with a longer context",
        )
    fits = 0

    def answers(prompts: Sequence[Any], seed: int, samples: int = 1) -> list[list[Answer]]:
        nonlocal fits
        fits = fits or batch_size * samples
        wanted = [ids for prompt in prompts for ids in [encoded(prompt)] * samples]
        made = None
        while made is None:
            set_seed(seed)
            try:
                made = local.generate(
                    loaded.model,
                    loaded.tokenizer,
                    wanted,
                    local.GenSpec(max_new_tokens, batch=fits, options=dict(sampling or {})),
                )
            except RuntimeError as exc:
                if fits == 1 or "out of memory" not in str(exc).lower():
                    raise
                torch.accelerator.empty_cache()
                fits = max(1, min(fits, len(wanted)) // 2)
                print(f"out of memory; going on with {fits} answers at a time", flush=True)
        replies = [Answer(m.text, "stop" if m.eos else "length") for m in made]
        return [replies[at : at + samples] for at in range(0, len(replies), samples)]

    return answers


def served(
    address: str, settings: Mapping[str, Any], *, thinking: bool | None = None, **http: Any
) -> Callable[[Any, int], list[Answer]]:
    url = address.strip().rstrip("/")
    plain = url.endswith("/v1/completions")
    if not plain and not url.endswith("/v1/chat/completions"):
        url = f"{url.removesuffix('/v1')}/v1/chat/completions"
    client = PinnedHTTPClient(url, timeout=SERVER_TIMEOUT_SECONDS, **http)
    template = (
        {"chat_template_kwargs": {"enable_thinking": thinking}}
        if thinking is not None and not plain
        else {}
    )

    def ask(prompt: Any, seed: int) -> list[Answer]:
        said = turns(prompt)
        body: dict[str, Any] = {**settings, "seed": seed}
        if plain:
            lines = [f"{t.get('role', 'user')}: {t.get('content', '')}" for t in said]
            body["prompt"] = prompt if isinstance(prompt, str) else "\n".join(lines)
        else:
            body["messages"] = said
        extra = dict(template)
        reply = client.post(url, json_body={**body, **extra}, raise_for_status=False)
        if reply.status == 400 and extra:
            template.clear()
            reply = client.post(url, json_body=body, raise_for_status=False)
        if not 200 <= reply.status < 300:
            raise_http_refusal(reply, error_cls=DataRefusal)
        made = reply.json()
        choices = made.get("choices") if isinstance(made, Mapping) else None
        choices = choices if isinstance(choices, list) else []
        wanted = settings.get("n", 1)
        if len(choices) != wanted:
            raise DataRefusal(f"{url} gave {len(choices)} answers to a prompt, not {wanted}")
        return [
            Answer(
                str((c.get("text") if plain else (c.get("message") or {}).get("content")) or ""),
                c.get("finish_reason"),
            )
            for c in sorted(choices, key=lambda c: c.get("index") or 0)
        ]

    return ask


def ready(spec: str, capability: str, context: str, *, base_url: str | None = None) -> Any:
    provider = providers.parse_provider_spec(spec, base_url=base_url)
    providers.require_capability(spec, capability, context=context)
    if provider.kind == "cli":
        providers.require_cli_isolation(provider, context=context)
    providers.emit_egress_notice(provider)
    return provider


@dataclass
class BatchSynthPipeline:
    """Shared writer/judge pipeline with optional PII masking and local in-process generation."""

    writer: Any
    judge: str | None = None
    rubric: str | None = None
    system_prompt: str | None = None
    mask_pii: bool = False
    temperature: float = 0.0
    max_tokens: int = 1024
    reasoning_effort: str | None = None
    local: Callable[[Sequence[Any], int], list[list[Answer]]] | None = None
    redactions: dict[str, int] = field(default_factory=dict)

    def mask(self, text: str) -> str:
        if not self.mask_pii:
            return text
        masked, found = mask_pii_and_secrets(text)
        for kind, count in found.items():
            self.redactions[kind] = self.redactions.get(kind, 0) + count
        return masked

    def complete(self, prompt: str, **asked: Any) -> str:
        system = asked.pop("system_prompt", self.system_prompt)
        writer = asked.pop("writer", self.writer)
        return providers.complete_text(
            writer,
            self.mask(prompt),
            system_prompt=self.mask(system) if system else None,
            **{
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "reasoning_effort": self.reasoning_effort,
                "required_capability": "generation",
                "emit_notice": False,
                **asked,
            },
        )

    def ask(self, prompt: str, seed: int = 0, who: str = "teacher", **asked: Any) -> str:
        try:
            if self.local is not None and "writer" not in asked:
                return self.replies([prompt], seed)[0]
            return self.complete(prompt, **asked)
        except ActuatorRefusal:
            raise
        except Exception as exc:
            raise LeftOut(f"{who}_error:{type(exc).__name__}", exc) from exc

    def judged(self, question: str, judge: str | None = None, max_tokens: int = 1024) -> str:
        return self.ask(
            question,
            who="judge",
            writer=judge or self.judge,
            system_prompt=None,
            temperature=0.0,
            max_tokens=max_tokens,
            reasoning_effort=None,
            required_capability="rubric_facts",
        )

    def asked(self, prompts: Sequence[str]) -> list[list[dict[str, Any]]]:
        return [turns(self.mask(prompt), self.system_prompt) for prompt in prompts]

    def replies(self, prompts: Sequence[str], seed: int = 0) -> list[str]:
        if self.local is not None:
            return [answer.text for (answer,) in self.local(self.asked(prompts), seed)]
        return [self.complete(prompt) for prompt in prompts]

    def accept(self, row: Mapping[str, Any], reply: str, default_rubric: str) -> dict[str, Any]:
        if self.judge is None:
            return {}
        asked = behavioral.BehavioralPromptRow(
            id=str(row.get("id") or "prompt-0"),
            prompt=str(row["prompt"]),
            required_facts=behavioral._parse_str_list(row.get("required_facts")),
            forbidden_framing=behavioral._parse_str_list(row.get("forbidden_framing")),
            rubric=str(row.get("rubric") or "").strip() or self.rubric,
        )
        scores = behavioral.parse_fact_rubric_response(
            self.judged(behavioral._render_fact_rubric_prompt(asked, reply, rubric=default_rubric))
        )
        if scores is None:
            raise LeftOut("judge_unparseable")
        if not scores["passed"]:
            raise LeftOut(scores.get("reason") or "judge_rejected", scores={"rubric": scores})
        return scores


def refuse_existing(folder: Path, *names: str) -> None:
    held = [n for name in names for n in (name, f"{name}.partial") if (folder / n).exists()]
    if held:
        raise DataRefusal(f"{folder} already holds {held[0]}; choose a new --out.")


def write_bundle(
    folder: Path, manifest: Mapping[str, Any], files: Mapping[str, tuple[str, Any]]
) -> dict[str, Any]:
    paths = {}
    for label, (name, content) in files.items():
        paths[label] = folder / name
        write = (
            atomic_write_text
            if isinstance(content, str)
            else atomic_write_jsonl
            if isinstance(content, list)
            else atomic_write_json
        )
        write(paths[label], content, mode=0o644)
    target = folder / "manifest.json"
    full = {
        **manifest,
        "files": {"manifest": str(target), **{label: str(path) for label, path in paths.items()}},
        "sha256": {path.name: sha256_file(path) for path in paths.values()},
    }
    atomic_write_json(target, full, mode=0o644)
    return full
