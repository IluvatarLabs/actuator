"""Native local generation, independent of any trainer's loaded model (zero-torch import)."""

from __future__ import annotations

import contextlib
import json
import math
import platform
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from actuator.actuators.export import ExportArtifact, inspect_artifact
from actuator.adapters import sparse_attn as sa
from actuator.adapters.inference import kv_cache as kvc
from actuator.adapters.loading import LoadSpec, eos_ids, load, load_config
from actuator.audit.provenance import config_digest
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.io.atomic import read_json
from actuator.modeling.probes import render_chat
from actuator.probes import ProbePack, load_pack
from actuator.recipes.schema import Measurement, hub_source
from actuator.runtime._process import answer_module, ask_module

GRPO_SAMPLING: dict[str, Any] = {
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": None,
    "repetition_penalty": 1.0,
}


def adapter_base(
    model: str, *, revision: str | None = None, local_files_only: bool = False
) -> tuple[str, str | None] | None:
    """Return ``(base_model, base_revision)`` when ``model`` is a LoRA adapter without config.json."""
    source, at = (model, revision) if revision is not None else hub_source(model)
    folder = Path(source)
    if folder.is_dir():
        if (folder / "config.json").is_file() or not (folder / "adapter_config.json").is_file():
            return None
        from actuator.recipes.pipeline.types import started_from

        named_by = started_from(folder)["model"]
        if named_by is not None:
            return hub_source(str(named_by))
        config = read_json(folder / "adapter_config.json") or {}
    else:
        try:
            from transformers.utils import is_peft_available
            from transformers.utils.peft_utils import find_adapter_config_file
        except ImportError:
            return None
        found = is_peft_available() and find_adapter_config_file(
            source, revision=at, local_files_only=local_files_only
        )
        config = read_json(Path(found)) or {} if found else {}
    declared = config.get("base_model_name_or_path") or (
        None if "peft_type" in config else config.get("model")
    )
    if not declared:
        return None
    base, base_at = hub_source(str(declared))
    return base, base_at if base_at is not None else config.get("revision") or None


def named(base: tuple[str, str | None]) -> str:
    return f"{base[0]}@{base[1]}" if base[1] else base[0]


def model_config(model: str, **options: Any) -> tuple[Any, str]:
    """``(config, name)`` of a model or an adapter's base; ``options`` are ``LoadSpec`` fields."""
    config = load_config(LoadSpec(model, **options))
    return config, str(getattr(config, "_name_or_path", "") or model)


def context(config: Any) -> float:
    if isinstance(config, int) or config is None:
        return config if isinstance(config, int) and config > 0 else float("inf")
    text = config.get_text_config()
    if getattr(text, "rope_parameters", None):
        return float("inf")
    cap = getattr(text, "max_position_embeddings", None) or getattr(text, "max_seq_len", None)
    return cap if cap and cap > 0 else float("inf")


def room(config: Any, prompt: int, asked: int) -> int:
    return int(min(asked, context(config) - prompt))


class NoRoom(ActuatorRefusal):
    def __init__(self, model: Any, config: Any, what: str, prompt: int, then: str) -> None:
        super().__init__(
            f"{what} is {prompt:,} tokens long and the context of {model} holds "
            f"{context(config):,}, so there is no room for a reply: {then}."
        )


@dataclass(frozen=True)
class GenSpec:
    """How :func:`generate` decodes. ``options`` are ``model.generate`` arguments over the model's
    own generation config; an ``eos_token_id`` there also decides where a reply ends. ``device``
    is where inputs go when that is not ``model.device`` (packed-GGUF, layer-streamed models)."""

    max_new_tokens: int
    batch: int = 8
    chat: bool = True
    thinking: bool | None = None
    kv_cache: str | None = None
    sparse_attention: Any = None
    device: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def encode(self, tokenizer: Any, prompt: Any) -> list[int]:
        """Token ids of a prompt: ids pass through, turns (or text, with ``chat``) go through the
        chat template with the generation prompt, other text is tokenized as it is."""
        if isinstance(prompt, str) and not self.chat:
            return list(tokenizer(prompt, truncation=False)["input_ids"])
        turns = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        if all(isinstance(t, int) for t in turns):
            return turns
        return list(render_chat(tokenizer, turns, tokenize=True, thinking=self.thinking))


@dataclass(frozen=True)
class Generation:
    """One reply. ``ids`` run up to and including the stop token, if ``eos`` says it had one."""

    text: str
    ids: list[int]
    eos: bool
    prompt_tokens: int


def generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[Any],
    spec: GenSpec,
    *,
    kv_stats: dict[str, int] | None = None,
) -> list[Generation]:
    """One :class:`Generation` for each prompt: text, a list of turns, token ids, or a processor's
    own encoding (a prompt with images), which runs alone. The rest run in batches of about one
    length, which pad less. ``kv_stats`` accumulates the compressed cache's call counters."""
    import torch

    raw_sa = spec.sparse_attention or sa.active_sparse_config(model)
    sparse = sa.normalize_sparse_attention(raw_sa, kv_cache=spec.kv_cache)
    stops = spec.options.get("eos_token_id")
    stops = eos_ids(model, tokenizer) if stops is None else stops
    stops = [stops] if isinstance(stops, int) else list(stops)
    pad = tokenizer.pad_token_id
    pad = next(iter(stops), 0) if pad is None else pad
    told = {**spec.options, "eos_token_id": stops or None, "pad_token_id": pad}
    encoded = [p if isinstance(p, Mapping) else spec.encode(tokenizer, p) for p in prompts]
    texts = [i for i, prompt in enumerate(encoded) if isinstance(prompt, list)]
    texts.sort(key=lambda i: len(encoded[i]))
    batches = [texts[at : at + spec.batch] for at in range(0, len(texts), spec.batch)]
    batches += [[i] for i, prompt in enumerate(encoded) if isinstance(prompt, Mapping)]
    made: dict[int, Generation] = {}
    with torch.inference_mode(), contextlib.ExitStack() as stack:
        if spec.kv_cache is not None:
            stack.enter_context(kvc.scoped_compressed_kv_attention(model))
        if sparse is not None:
            stack.enter_context(sa.scoped_sparse_attention(model, sparse, mode="eval"))
        for batch in batches:
            rows = _new_tokens(model, [encoded[i] for i in batch], spec, told, kv_stats)
            for i, row in zip(batch, rows, strict=True):
                end = next((k for k, token in enumerate(row) if token in stops), None)
                text = tokenizer.decode(row[:end], skip_special_tokens=True)
                ids = row if end is None else row[: end + 1]
                made[i] = Generation(text, ids, end is not None, _width(encoded[i]))
    return [made[i] for i in range(len(prompts))]


def _width(prompt: Any) -> int:
    return prompt["input_ids"].shape[-1] if isinstance(prompt, Mapping) else len(prompt)


def _gen_cache(model: Any, kv_cache: str | None, sparse: Any) -> Any:
    if kv_cache is not None:
        return kvc.CompressedKVCache(mode=kv_cache, model=model)
    return sa.maybe_duo_cache(model, sa.active_sparse_config(model) or sparse)


def _new_tokens(
    model: Any, prompts: list[Any], spec: GenSpec, told: Mapping[str, Any], stats: Any
) -> list[list[int]]:
    """What ``model`` generates after each prompt: one left-padded batch, or one prompt at a time
    where the longest leaves less than was asked of :func:`room`."""
    import torch

    sp = sa.active_sparse_config(model)
    asked = spec.max_new_tokens
    groups = [list(range(len(prompts)))]
    if (spec.kv_cache or sp is not None) and isinstance(prompts[0], list):
        groups = kvc.partition_equal_length_groups(prompts)
    elif room(model.config, max(map(_width, prompts)), asked) < asked:
        groups = [[i] for i in range(len(prompts))]
    rows: list[list[int]] = [[] for _ in prompts]
    at = spec.device or model.device
    for group in groups:
        batch = prompts[group[0]]
        width = max(_width(prompts[i]) for i in group)
        left = room(model.config, width, asked)
        if left < 1:
            continue
        if isinstance(batch, list):
            ids = torch.full((len(group), width), told["pad_token_id"])
            mask = torch.zeros_like(ids)
            for row, i in enumerate(group):
                span = slice(width - len(prompts[i]), None)
                ids[row, span] = torch.tensor(prompts[i])
                mask[row, span] = 1
            batch = {"input_ids": ids, "attention_mask": mask}
        kwargs = {"max_new_tokens": left, **told}
        cache = _gen_cache(model, spec.kv_cache, sp)
        if cache is not None:
            kwargs.update(use_cache=True, cache_implementation=None)
            kwargs[kvc.cache_generate_kwarg(model)] = cache
        inputs = {name: value.to(at) for name, value in batch.items()}
        for i, row in zip(
            group, model.generate(**inputs, **kwargs)[:, width:].tolist(), strict=True
        ):
            rows[i] = row
        if spec.kv_cache is not None and stats is not None:
            for name, calls in {"sub_batches": 1, **cache.stats_counter}.items():
                stats[name] = stats.get(name, 0) + calls
    return rows


def _now(device: str) -> float:
    """The clock once the device has finished its queued work."""
    if device in ("mps", "cuda"):
        import torch

        getattr(torch, device).synchronize()
    return time.perf_counter()


def generate_rows(
    model: Any, tokenizer: Any, packs: Mapping[str, ProbePack], profile: Measurement
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Greedy replies to probe packs, as scored rows and timing: stage scoring and the runtime
    check both run this."""
    from transformers.trainer_utils import align_special_tokens

    if not packs or any(not p.prompts for p in packs.values()):
        raise ValueError("runtime workload must contain nonempty probe packs")
    if set(profile.grammar_schemas) - set(packs):
        raise ValueError("grammar names a pack not present in this workload")
    start = time.perf_counter()
    align_special_tokens(model, tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    enforcer: dict[str, Any] = {}
    grammar_data: Any = None
    if profile.grammar_schemas:
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations import transformers as lmf
        except ImportError as exc:
            raise ActuatorRefusal("Grammar generation requires lm-format-enforcer.") from exc
        for schema in profile.grammar_schemas.values():
            JsonSchemaParser(schema)
        grammar_data = lmf.build_token_enforcer_tokenizer_data(tokenizer)
        dep = metadata.distribution("lm-format-enforcer")
        installed = json.loads(dep.read_text("direct_url.json") or "null")
        enforcer = {"lm-format-enforcer": {"version": dep.version, "installation": installed}}
    kv_stats: dict[str, int] = {}

    def run_batch(name: str, probes: Sequence[Any]) -> list[dict[str, Any]]:
        templated = profile.apply_chat_template or (packs[name].chat and tokenizer.chat_template)
        extra: dict[str, Any] = {"do_sample": False}
        if name in profile.grammar_schemas:
            parser = JsonSchemaParser(profile.grammar_schemas[name])
            extra["prefix_allowed_tokens_fn"] = lmf.build_transformers_prefix_allowed_tokens_fn(
                grammar_data, parser
            )
        spec = GenSpec(
            profile.max_new_tokens,
            batch=len(probes),
            chat=bool(templated),
            kv_cache=profile.kv_cache,
            sparse_attention=profile.sparse_attention,
            options=extra,
        )
        began = _now(profile.device)
        made = generate(model, tokenizer, [p.text for p in probes], spec, kv_stats=kv_stats)
        seconds = _now(profile.device) - began
        return [
            {
                "pack": name,
                "id": probe.id,
                "seconds": seconds,
                "completion": reply.text,
                "input_tokens": reply.prompt_tokens,
                "output_tokens": len(reply.ids),
            }
            for probe, reply in zip(probes, made, strict=True)
        ]

    was_training = model.training
    model.eval()
    try:
        ready = time.perf_counter()
        first, pack = next(iter(packs.items()))
        for _ in range(profile.warmup_requests):
            run_batch(first, pack.prompts[:1])
        warm = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for name, pack in packs.items():
            size = 1 if name in profile.grammar_schemas else profile.batch
            for i in range(0, len(pack.prompts), size):
                rows.extend(run_batch(name, pack.prompts[i : i + size]))
        served = time.perf_counter()
    finally:
        model.train(was_training)
    timing: dict[str, Any] = {
        "dependencies": enforcer,
        "setup_seconds": ready - start,
        "warmup_seconds": warm - ready,
        "serving_seconds": served - warm,
    }
    if profile.kv_cache is not None:
        timing["kv_cache"] = {"mode": profile.kv_cache, **kv_stats}
    if profile.sparse_attention is not None:
        sa_s = profile.sparse_attention
        timing["sparse_attention"] = (
            sa_s.model_dump(exclude_none=True) if hasattr(sa_s, "model_dump") else dict(sa_s)
        )
    return rows, timing


_SCOPE = {
    "latency": (
        "nearest-rank quantiles of complete requests, each its batch's wall time, after "
        "declared warm-up"
    ),
    "throughput": "scored requests/generated tokens divided by the full serving interval",
    "process_memory": "fresh evaluator process maximum RSS; not total accelerator memory",
    "device_memory": "CUDA allocator peak including model load; unavailable on CPU/MPS",
}


def evaluate_transformers(
    artifact: ExportArtifact,
    tokenizer_artifact: ExportArtifact,
    packs: Mapping[str, ProbePack],
    profile: Measurement,
) -> dict[str, Any]:
    """Measure in a fresh process, so training allocations cannot contaminate its memory use: this
    side writes what is asked as the report to fill in, and the process fills it."""
    report: dict[str, Any] = {
        "schema": "actuator.runtime.v1",
        "status": "failed",
        "artifact": artifact.as_dict(),
        "tokenizer": tokenizer_artifact.as_dict(),
        "profile": {
            **profile.model_dump(),
            "batch_size": profile.batch,
            "concurrency": 1,
            "do_sample": False,
            "truncation": False,
        },
        "packs": {name: pack.as_dict() for name, pack in packs.items()},
        "capabilities": {
            "engine": "transformers",
            "format": "backend-native",
            "completions": True,
            "teacher_forced_scoring": False,
            "full_distributions": False,
        },
        **{k: {} for k in ("runtime", "hardware", "rendering", "scores", "metrics")},
        "rows": [],
        "failures": [],
    }
    try:
        return ask_module(__name__, report, doing="runtime process")
    except (ActuatorDefect, ActuatorRefusal) as exc:
        return {**report, "failures": [str(exc)]}


def _verify_identity(asked: Mapping[str, Any]) -> None:
    if inspect_artifact(asked["path"], format_name=asked["format"]).digest != asked["digest"]:
        raise ValueError(f"artifact identity changed: {asked['path']}")


def _peak_process_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if platform.system() == "Darwin" else rss * 1024


def _measure(report: dict[str, Any]) -> None:
    """Fill in ``report``: load the artifact, answer its probe packs, and score and time them."""
    import torch
    from transformers import set_seed

    artifact = report["artifact"]
    tokenizer = report["tokenizer"]
    known = Measurement.model_fields
    profile = Measurement(**{k: v for k, v in report["profile"].items() if k in known})
    if not profile.whole or artifact["format"] != "backend-native":
        raise ValueError("a runtime check needs a whole profile and a backend-native artifact")
    packs = {name: load_pack(name) for name in report["packs"]}
    if any(pack.as_dict() != report["packs"][name] for name, pack in packs.items()):
        raise ValueError("worker probe identity differs from the requested frozen workload")
    for asked in (artifact, tokenizer):
        _verify_identity(asked)
    report["runtime"] = {n: metadata.version(n) for n in ("torch", "transformers")}
    if report["runtime"]["transformers"] != profile.engine_version:
        raise ValueError("installed Transformers version differs from the declared runtime")
    dev = profile.device
    if dev != "cpu" and not getattr(torch, dev).is_available():
        raise ValueError(f"declared {dev.upper()} device is unavailable")
    hw = {
        "device": dev,
        "system": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "host": platform.node(),
    }
    if platform.system() == "Darwin":
        cmd = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        hw["device_name"] = subprocess.check_output(cmd, text=True).strip()
    elif dev == "cuda":
        hw["device_name"] = torch.cuda.get_device_name()
    report["hardware"] = hw
    set_seed(profile.seed)
    own = tokenizer["path"]
    if not (Path(own) / "tokenizer_config.json").is_file():
        if own != artifact["path"] or not (Path(own) / "adapter_config.json").is_file():
            raise ValueError(f"{own} holds no tokenizer (no tokenizer_config.json)")
        own = None
    start = time.perf_counter()
    bundle = load(
        LoadSpec(
            artifact["path"],
            tokenizer=own,
            dtype=profile.dtype,
            device=dev,
            local_files_only=True,
            pad_to_eos=False,
        )
    )
    report["load_seconds"] = _now(dev) - start
    report["artifact_generation_config"] = bundle.model.generation_config.to_dict()
    rows, timing = generate_rows(bundle.model, bundle.tokenizer, packs, profile)
    report["runtime"].update(timing.pop("dependencies"))
    report.update(timing, rows=rows)
    report["rendering"] = {
        "chat_template": bundle.tokenizer.chat_template if profile.apply_chat_template else None,
        "vocabulary_digest": config_digest(bundle.tokenizer.get_vocab()),
        "special_tokens": bundle.tokenizer.special_tokens_map,
        "special_token_policy": "transformers.trainer_utils.align_special_tokens",
        "generation_config": bundle.model.generation_config.to_dict(),
    }
    report["scores"] = {
        name: pack.score([r["completion"] for r in rows if r["pack"] == name]).as_dict()
        for name, pack in packs.items()
    }
    seconds = sorted(r["seconds"] for r in rows)
    serving = timing["serving_seconds"]
    report["metrics"] = {
        "p50_request_seconds": seconds[math.ceil(0.50 * len(rows)) - 1],
        "p95_request_seconds": seconds[math.ceil(0.95 * len(rows)) - 1],
        "requests_per_second": len(rows) / serving,
        "output_tokens_per_second": sum(r["output_tokens"] for r in rows) / serving,
        "peak_process_rss_bytes": _peak_process_rss_bytes(),
        "peak_device_memory_bytes": torch.cuda.max_memory_allocated() if dev == "cuda" else None,
    }
    report["measurement_scope"] = _SCOPE
    for asked in (artifact, tokenizer):
        _verify_identity(asked)
    report["status"] = "completed"


def _filled(report: dict[str, Any]) -> dict[str, Any]:
    try:
        _measure(report)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    return report


if __name__ == "__main__":
    answer_module(_filled)
