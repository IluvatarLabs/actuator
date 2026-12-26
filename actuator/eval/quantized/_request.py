"""What an evaluation was asked to do, and what both models are asked so they can be compared."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_file
from actuator.compress import eora
from actuator.errors import ActuatorRefusal
from actuator.eval import heldout
from actuator.eval.quantized._metrics import (
    AGENT_MAX_TOKENS,
    TOOL_CALL_JSON_PROBES,
    Outcomes,
    _run_agent_pass_via_chat_fn,
    agent_verdict,
    check_max_tasks,
    compute_rollout_divergence,
    evaluate_rollout_sanity,
    resolve_agent_envs,
)
from actuator.eval.quantized._metrics_needles import (
    _NEEDLE_MAX_TOKENS,
    DEFAULT_NEEDLES_PER_LENGTH,
    NeedleCase,
    generate_needle_cases,
    resolve_long_context_lengths,
    summarize_recall,
)
from actuator.eval.quantized._sessions import NO_THINKING, Ask, EvalSession, Prompt, Reply, refuse
from actuator.modeling.probes import reads_thinking
from actuator.probes.envs import load_environment
from actuator.recipes import contracts
from actuator.runtime.llama_server import GGUF_KV_TYPES

CONTEXT = 512
MAX_KLD_CONTEXT = 2048
_KV_TYPES: dict[str, tuple[str, frozenset[str]]] = {
    "gguf": ("GGUF KV-cache quantization", frozenset(GGUF_KV_TYPES)),
    "mlx": ("MLX KV-cache quantization, in bits,", frozenset({"4", "8"})),
    "vllm": ("vLLM KV-cache quantization", frozenset({"f16", "bf16", "fp8", "auto"})),
    "torchao": ("TorchAO KV-cache dtype", frozenset({"f16", "bf16"})),
}
RUNTIMES = tuple(_KV_TYPES)


@dataclass
class EvalRequest:
    runtime: str
    files: tuple[Path, ...]
    out_dir: Path
    reference: Path | None = None
    run_dir: Path | None = None
    data_file: Path | None = None
    calibration_file: Path | None = None
    context: int = CONTEXT
    kv_quant: str | int | None = None
    run_kld: bool = True
    speed: bool = True
    rollout_check: bool = True
    rollout_tokens: int = 32
    max_rollout_prompts: int = 16
    long_context: bool = False
    long_context_lengths: Sequence[int] | None = None
    needles_per_length: int = DEFAULT_NEEDLES_PER_LENGTH
    agent_eval: bool = False
    agent_envs: Sequence[str] | None = None
    max_agent_tasks: int | None = None
    adapter_path: Path | None = None
    base: Path | None = None
    untrimmed_base: Path | None = None
    vocab_trim: Mapping[str, Any] | None = None
    kept_token_ids: Sequence[int] | None = None
    prune_experts: Mapping[str, Any] | None = None
    cpu_moe: int | str | None = None
    allocation: Mapping[str, Any] | None = None
    tools_dir: Path | None = None
    log: Path | None = None
    verbose: bool = True

    def __post_init__(self) -> None:
        for name in ("context", "rollout_tokens"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise refuse(
                    f"{name} must be a positive integer, got {val!r}.",
                    "compat_conflict",
                    field=name,
                    value=val,
                )
        self.kv_quant = checked_kv_quant(self.runtime, self.kv_quant)
        self.long_context_lengths = (
            resolve_long_context_lengths(self.long_context_lengths, max_context=self.context)
            if self.long_context
            else (self.long_context_lengths or ())
        )
        self.agent_envs = resolve_agent_envs(self.agent_envs) if self.agent_eval else ()
        check_max_tasks(self.max_agent_tasks)

    @classmethod
    def of(cls, runtime: str, files: Sequence[Path], out_dir: Path, **options: Any) -> EvalRequest:
        given = {
            k: Path(v).expanduser().absolute() if "Path" in str(cls.__annotations__.get(k)) else v
            for k, v in options.items()
            if v is not None
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        return cls(runtime, tuple(files), out_dir, **given)

    @property
    def scored_context(self) -> int:
        return max(128, min(self.context, MAX_KLD_CONTEXT))

    @property
    def run_name(self) -> str | None:
        return None if self.run_dir is None else self.run_dir.resolve().name


def problems(step: Any) -> Iterator[contracts.CompatFinding]:
    o = step.options
    given = step.start
    named = [m.name for role, m in step.taken if role == "adapter"] or [o.adapter]
    if given and given.name and named[0]:
        yield from eora.unmatched(named[0], given.name)
    runtime = o.runtime if o.runtime in RUNTIMES else given and given.kind
    if o.kv_quant is None or runtime not in RUNTIMES:
        return
    try:
        checked_kv_quant(runtime, o.kv_quant)
    except ActuatorRefusal as exc:
        yield contracts.refuse(
            "kv_quant_unsupported_runtime", str(exc), "Name one of those in `kv_quant`."
        )
        return
    maker = next((s for s in step.before if given and s.id == given.step), None)
    packed = maker and maker.options.kv_quant
    if packed and str(packed).lower() != str(o.kv_quant).lower():
        yield contracts.refuse(
            "kv_quant_eval_mismatch",
            f"Step `{maker.id}` prepares the model for `kv_quant: {packed}`, "
            f"and {step.named} judges it with `{o.kv_quant}`.",
            f"Set `kv_quant: {packed}` on {step.named}.",
        )


def checked_kv_quant(runtime: str, asked: str | int | None) -> str | int | None:
    if asked is None:
        return None
    label, known = _KV_TYPES[runtime]
    name = str(asked).strip().lower()
    name = name.removeprefix("kv") if runtime == "mlx" else name
    if name not in known:
        raise refuse(
            f"{label} accepts {{{', '.join(sorted(known))}}}, not {asked!r}.",
            "compat_conflict",
            runtime=runtime,
            kv_quant=asked,
        )
    if runtime == "vllm":
        return "fp8" if name == "fp8" else "auto"
    return int(name) if runtime == "mlx" else name


def _said(text: str) -> str:
    return " ".join(text.split())


def _row_texts(file: Path) -> set[str]:
    from actuator.data.rows import validate

    try:
        texts = [heldout.row_text(row) for row in validate(file).rows]
    except ActuatorRefusal:
        texts = file.read_text(encoding="utf-8", errors="replace").splitlines()
    return {_said(t) for t in texts} - {""}


def evaluation_rows(request: EvalRequest) -> list[dict[str, Any]]:
    data = request.data_file
    run = request.run_dir
    if data is not None:
        if not data.is_file():
            raise refuse(f"evaluation data file not found at {data}.")
        rows = heldout.rows_for(str(data))[1]
    elif run is not None:
        from actuator.audit.receipt import read_receipt

        train = run / "data" / "train.jsonl"
        dataset = (
            read_receipt(run)["run"].get("dataset")
            if (run / "receipt.json").is_file()
            else (str(train) if train.is_file() else None)
        )
        found = heldout.unseen(dataset)
        if found is None:
            raise refuse(f"run's data ({dataset}) was not split by Actuator.")
        rows = found[1]
    else:
        raise refuse("pass either a training run directory with a held-out split or --data FILE.")
    cal = request.calibration_file
    if cal is None:
        return rows
    facts: dict[str, Any] = {"calibration_file": str(cal), "data_file": str(data) if data else None}
    try:
        if data is not None and cal.resolve() == data.resolve():
            why = f"calibration_file and data_file point to the same file ({data})."
        elif data is not None and digest_file(cal) == digest_file(data):
            why = f"calibration_file ({cal.name}) and data_file ({data.name}) have identical contents."
        else:
            shared = _row_texts(cal) & {_said(heldout.row_text(r)) for r in rows}
            if not shared:
                return rows
            facts["overlap_rows"] = len(shared)
            why = f"calibration_file ({cal.name}) overlaps with evaluation data on {len(shared)} example(s)."
    except OSError as exc:
        msg = (
            f"calibration_file not found at {cal}."
            if isinstance(exc, FileNotFoundError)
            else f"calibration_file at {cal} could not be read ({exc})."
        )
        raise refuse(msg, "calibration_data_missing", **facts) from exc
    raise refuse(why, "calibration_eval_overlap", **facts)


def rollout_prompt(row: Mapping[str, Any]) -> Prompt:
    if "messages" in row or "prompt" in row:
        asked = heldout.question(row)
        if isinstance(asked, list) and asked:
            return [dict(turn) for turn in asked]
        text = heldout.prompt_text(row).strip()
        if text:
            return text
    raw = heldout.row_text(row).strip()
    words = raw.split()
    return raw if len(words) <= 8 else " ".join(words[: max(6, min(48, len(words) // 2))])


def usable_prompts(asked: Iterable[Prompt], most: int) -> list[Prompt]:
    return [p for p in asked if (p.strip() if isinstance(p, str) else p)][: max(1, most)]


def compare_rollouts(
    reference: Sequence[Reply], quantized: Sequence[Reply], limit: int
) -> dict[str, Any]:
    tokens, texts, ends = (
        [[getattr(r, name) for r in side] for side in (reference, quantized)]
        for name in ("tokens", "text", "stopped")
    )
    return {
        "divergence_at_32": compute_rollout_divergence(*tokens, rollout_tokens=limit),
        "sanity": evaluate_rollout_sanity(
            *texts, eos_ref=ends[0], eos_quant=ends[1], rollout_tokens=limit
        ),
    }


def load_tokenizer(*folders: Path | None) -> Any:
    if importlib.util.find_spec("transformers") is None:
        return None
    from transformers import AutoTokenizer

    for folder in folders:
        if folder is not None and next(folder.glob("tokenizer*"), None):
            try:
                return AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
            except (OSError, ValueError, RuntimeError):
                continue
    return None


@dataclass
class Played:
    rollouts: list[Reply] = field(default_factory=list)
    needles: list[Reply] = field(default_factory=list)
    agent: Outcomes | None = None


class Workload:
    def __init__(
        self, request: EvalRequest, rows: Sequence[Mapping[str, Any]], tokenizer: Any
    ) -> None:
        self.request = request
        self.prompts = usable_prompts(
            map(rollout_prompt, rows) if request.rollout_check else (), request.max_rollout_prompts
        )
        self.template_kwargs: dict[str, Any] | None = None
        if (
            any(not isinstance(p, str) for p in self.prompts)
            and tokenizer is not None
            and reads_thinking(tokenizer)
        ):
            try:
                from actuator.adapters.trl._appliance_data import _scan_chat_reasoning

                chats, reasons = _scan_chat_reasoning(tokenizer, rows)
                if chats and not reasons:
                    self.template_kwargs = dict(NO_THINKING)
            except ImportError:
                pass
        self.needles: list[NeedleCase] = []
        most = request.max_agent_tasks
        self.environments = []
        for n in request.agent_envs:
            env = load_environment(n)
            self.environments.append((n, env, list(env.tasks())[:most]))
        self.tool_probes = list(TOOL_CALL_JSON_PROBES)[:most] if request.agent_eval else []

    def hide_needles(
        self,
        count_text: Callable[[str], int] | None,
        count_messages: Callable[[Sequence[Mapping[str, Any]]], int] | None = None,
    ) -> None:
        if self.request.long_context and not self.needles:
            self.needles = generate_needle_cases(
                self.request.long_context_lengths,
                needles_per_length=self.request.needles_per_length,
                token_counter=count_text,
                message_token_counter=count_messages,
                max_context=self.request.long_context_lengths[-1],
            )

    def roll(self, session: EvalSession, *, timed: bool = False) -> list[Reply]:
        return [
            session.complete(Ask(p, self.request.rollout_tokens, self.template_kwargs, timed))
            for p in self.prompts
        ]

    def play(self, session: EvalSession, *, timed: bool = False) -> Played:
        played = Played(
            self.roll(session, timed=timed),
            [
                session.ask(Ask(c.messages, _NEEDLE_MAX_TOKENS, NO_THINKING, timed=True))
                for c in self.needles
            ],
        )
        if self.request.agent_eval:
            played.agent = _run_agent_pass_via_chat_fn(
                lambda msgs: session.ask(Ask(msgs, AGENT_MAX_TOKENS, NO_THINKING)).text,
                probes=self.tool_probes,
                loaded_envs=self.environments,
            )
        return played

    def compare_served(
        self,
        reference: Played,
        quantized: Played,
        *,
        kv_quant: str | int | None,
        cpu_moe: int | None = None,
        serving_flags: Sequence[str] = (),
    ) -> dict[str, Any]:
        served = {"runtime": self.request.runtime, "kv_quant": kv_quant, "cpu_moe": cpu_moe}
        out: dict[str, Any] = {}
        if self.request.long_context:
            out["long_context_recall"] = {
                **served,
                "serving_flags": list(serving_flags),
                **summarize_recall(self.needles, quantized.needles, reference.needles),
            }
        if self.request.agent_eval:
            out["agent_verdict"] = {**served, **agent_verdict(reference.agent, quantized.agent)}
        return out
