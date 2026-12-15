"""Long-context KV-matched passkey recall and paired multi-turn agent-loop verdict
for quantized model artifacts.

Long-context recall always runs through the actual serving runtime with runtime-native
KV-cache quantization flags (never ``llama-perplexity -c 32768``):

- **GGUF:** spawns pinned ``llama-server`` on an ephemeral loopback port with
  ``-ctk <kv_quant> -ctv <kv_quant> -fa on -c <max_ctx>`` (and ``--n-cpu-moe <N>`` when set),
  queries ``/v1/chat/completions``, and terminates the process strictly in ``finally:``.
- **vLLM (``compressed-tensors``):** queries a managed or ephemeral loopback OpenAI-compatible
  vLLM server launched with ``--kv-cache-dtype fp8`` when requested, shutting it down in
  ``finally:``.
- **MLX:** delegates to :func:`actuator.adapters.mlx.eval.run_mlx_prompts` /
  :func:`actuator.adapters.mlx.eval.run_mlx_agent_eval` in isolated child processes under the
  1 GiB buffer-cache cap with ``kv_bits`` set to 4 or 8 when requested.
- **TorchAO:** loads the 16-bit reference and quantized models sequentially in Transformers,
  reclaiming CUDA/CPU memory between passes so both models never coexist in VRAM.

The paired agent-loop verdict combines:
1. A deterministic structured tool-call JSON / JSON Schema validity probe evaluated on both the
   16-bit reference and the quantized artifact with exact McNemar statistics.
2. Paired evaluation across built-in ``actuator.probes.envs`` starter environments
   (``json-schema``, ``format-follow``, and optionally ``python-exec``, ``tool-call``, etc.),
   including multi-turn tool-loop rollouts when ``env.multi_turn`` is ``True``.

Stdlib-only at import time: ML libraries are imported lazily only inside their runtime paths.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.stats import ALPHA, mcnemar_exact, paired_counts, paired_delta_ci
from actuator.probes.envs import load_environment
from actuator.probes.envs.base import EnvironmentTask, RolloutEnvironment, strip_think_block
from actuator.probes.envs.json_schema import extract_json_payload, validate_json_schema

__all__ = [
    "DEFAULT_AGENT_ENVS",
    "DEFAULT_LONG_CONTEXT_LENGTHS",
    "DEFAULT_NEEDLES_PER_LENGTH",
    "DEFAULT_NEEDLE_DEPTHS",
    "MAX_LONG_CONTEXT_LENGTH",
    "MIN_LONG_CONTEXT_LENGTH",
    "TOOL_CALL_JSON_PROBES",
    "NeedleCase",
    "aggregate_paired_binary_verdict",
    "aggregate_tool_call_json_verdict",
    "build_llama_server_argv",
    "build_vllm_server_argv",
    "evaluate_agent_verdict",
    "evaluate_long_context_recall",
    "generate_needle_cases",
    "grade_passkey_reply",
    "grade_tool_call_json_response",
    "resolve_agent_envs",
    "resolve_long_context_lengths",
    "summarize_long_context_results",
]

MIN_LONG_CONTEXT_LENGTH = 512
MAX_LONG_CONTEXT_LENGTH = 262144
DEFAULT_LONG_CONTEXT_LENGTHS: tuple[int, ...] = (4096, 8192, 16384, 32768)
DEFAULT_NEEDLE_DEPTHS: tuple[float, ...] = (0.15, 0.50, 0.85)
DEFAULT_NEEDLES_PER_LENGTH = 3
DEFAULT_AGENT_ENVS: tuple[str, ...] = ("json-schema", "format-follow")

_NEEDLE_MAX_TOKENS = 64
_AGENT_MAX_TOKENS = 512
_REQUEST_TIMEOUT = 1800.0
_SERVER_STARTUP_TIMEOUT = 900.0
_DEFAULT_CHARS_PER_TOKEN = 3.8
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# Diverse, neutral archive prose paragraphs with zero external downloads.
_FILLER_PARAGRAPHS: tuple[str, ...] = (
    "Coastal lighthouses constructed in the nineteenth century depended on stepped glass Fresnel lenses that collimated oil-lamp illumination into narrow beams visible across foggy shipping channels.",
    "Alpine glaciers excavate broad valleys over geological timescales by abrading granite bedrock with embedded moraine fragments carried along the basal meltwater boundary.",
    "Botanical conservatories preserve rare orchids and tree ferns inside climate-controlled glasshouses that balance relative humidity, diffused daylight, and mineral drainage across every season.",
    "Observational astronomers map faint emission nebulae by stacking calibrated narrowband exposures that isolate hydrogen-alpha and doubly ionized oxygen lines from ambient skyglow.",
    "Timber-frame covered bridges engineered with pegged mortise-and-tenon trusses distribute heavy rolling loads across dressed stone abutments without relying on exposed steel fasteners.",
    "Deep-sea hydrothermal vents sustain dense colonies of tube worms and chemosynthetic bacteria around sulfide chimneys venting superheated mineral plumes into cold abyssal basins.",
    "Traditional bookbinders sew folded paper gatherings onto linen tapes before rounding the text block, backing the shoulders, and casing marbled endpapers into rigid millboard covers.",
    "Upper-air weather balloons carry compact radiosonde instruments that transmit barometric pressure, dew-point depression, and horizontal wind-shear profiles throughout the lower stratosphere.",
    "Ceramicists achieve muted celadon glazes by firing iron-bearing stoneware in reduction kilns where oxygen-starved atmospheres convert ferric oxide into subtle pale green silicates.",
    "Migratory Arctic terns traverse hemispheres between polar summers by integrating geomagnetic inclination cues, solar azimuth angles, and prevailing oceanic wind corridors.",
    "Precision horologists compensate mechanical watch balance wheels for ambient temperature shifts by pairing split bimetallic rims with low-expansion nickel-alloy hairsprings.",
    "Intertidal salt marshes filter agricultural runoff and attenuate coastal storm surges through dense mats of cordgrass roots that trap suspended estuarine sediment.",
    "Renaissance cartographers engraved copper printing plates with hardened steel burins to render fine coastal hachures, compass roses, and navigational rhumb lines for sea atlases.",
    "Geothermal power stations circulate pressurized geothermal brine through fractured volcanic reservoirs before flashing steam into multistage condensing turbines.",
    "Acoustic luthiers tap-tune quartersawn spruce soundboards to align fundamental air-cavity resonances with primary top-plate vibration modes across the playable range.",
    "Subterranean karst caverns accumulate stalactites and flowstone curtains as mildly acidic rainwater dissolves limestone strata and redeposits crystalline calcite drop by drop.",
)


@dataclass(frozen=True)
class NeedleCase:
    """One deterministic long-context passkey needle test case."""

    context_length: int
    depth: float
    needle_index: int
    passkey: str
    prompt: str
    messages: tuple[dict[str, str], ...]
    estimated_tokens: int
    actual_prompt_tokens: int | None = None
    tokens_measured: bool = False


def _depths_for_count(needles_per_length: int) -> tuple[float, ...]:
    count = int(needles_per_length)
    if count <= 0:
        raise ActuatorRefusal(
            f"needles_per_length must be a positive integer, got {needles_per_length!r}."
        )
    if count == 3:
        return DEFAULT_NEEDLE_DEPTHS
    if count == 1:
        return (0.50,)
    step = (0.85 - 0.15) / (count - 1)
    return tuple(round(0.15 + idx * step, 4) for idx in range(count))


def resolve_long_context_lengths(
    lengths: Sequence[int] | None = None,
    *,
    max_context: int | None = None,
) -> tuple[int, ...]:
    """Validate and resolve requested long-context needle recall lengths.

    Defaults to ``(4096, 8192, 16384, 32768)`` (filtered to ``<= max_context`` when
    ``max_context >= 4096``). Explicit lengths up to ``262144`` are accepted when
    ``max_context`` allows (lengths above ``32768`` require ``max_context >= max(lengths)``).
    """
    if max_context is not None and (
        not isinstance(max_context, int) or isinstance(max_context, bool) or max_context <= 0
    ):
        raise ActuatorRefusal(f"context must be a positive integer, got {max_context!r}.")

    if lengths is None:
        if max_context is not None and max_context >= DEFAULT_LONG_CONTEXT_LENGTHS[0]:
            selected = tuple(length for length in DEFAULT_LONG_CONTEXT_LENGTHS if length <= max_context)
            return selected or (min(max_context, MAX_LONG_CONTEXT_LENGTH),)
        return DEFAULT_LONG_CONTEXT_LENGTHS

    cleaned: list[int] = []
    for raw in lengths:
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise ActuatorRefusal(
                f"long-context lengths must be integers, got {raw!r}."
            )
        if raw < MIN_LONG_CONTEXT_LENGTH or raw > MAX_LONG_CONTEXT_LENGTH:
            raise ActuatorRefusal(
                f"long-context length {raw} is out of supported range "
                f"[{MIN_LONG_CONTEXT_LENGTH}, {MAX_LONG_CONTEXT_LENGTH}]."
            )
        if raw not in cleaned:
            cleaned.append(raw)
    if not cleaned:
        raise ActuatorRefusal("Pass at least one positive length for --long-context-lengths.")
    ordered = tuple(sorted(cleaned))
    highest = ordered[-1]
    if highest > DEFAULT_LONG_CONTEXT_LENGTHS[-1] and (
        max_context is None or max_context < highest
    ):
        raise ActuatorRefusal(
            f"Requested long-context length {highest:,} exceeds --context "
            f"{max_context if max_context is not None else 'default'}. "
            f"Pass --context {highest} (up to {MAX_LONG_CONTEXT_LENGTH:,}) to evaluate above 32,768 tokens.",
            code="compat_conflict",
            facts={"requested_length": highest, "context": max_context},
        )
    return ordered


def _format_needle_user_message(haystack: str) -> str:
    return (
        "Read the following archive notes carefully and answer the single question at the end.\n\n"
        f"{haystack}\n\n"
        "Question: What is the 7-digit archive passkey mentioned in the notes above? "
        "Reply with only the 7-digit number."
    )


def _safe_token_count(
    fn: Callable[[Any], int] | None,
    arg: Any,
) -> int | None:
    if fn is None:
        return None
    try:
        val = int(fn(arg))
    except Exception:  # noqa: BLE001
        return None
    return val if val > 0 else None


def _build_hf_token_counter(
    model_paths: Sequence[Path | None],
    *,
    template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[
    Callable[[str], int] | None,
    Callable[[Sequence[Mapping[str, Any]]], int] | None,
]:
    """Load a local HF tokenizer for exact needle prompt sizing without downloading weights.

    Prefers ``transformers.AutoTokenizer`` (giving exact chat-template-rendered token counts);
    falls back to ``tokenizers.Tokenizer`` on ``tokenizer.json`` when ``transformers`` is
    unavailable. Returns ``(None, None)`` if no local tokenizer can be loaded.
    """
    tok_markers = (
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "spiece.model",
    )
    for raw_path in model_paths:
        if raw_path is None:
            continue
        path = Path(raw_path)
        if not path.is_dir():
            continue
        if not any((path / marker).is_file() for marker in tok_markers):
            continue
        if importlib.util.find_spec("transformers") is not None:
            try:
                from transformers import AutoTokenizer

                from actuator.eval.quantized import _render_rollout_prompt

                tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)

                def _text_counter(text: str, _tok: Any = tokenizer) -> int:
                    return len(_tok.encode(text, add_special_tokens=False))

                def _msg_counter(
                    messages: Sequence[Mapping[str, Any]],
                    _tok: Any = tokenizer,
                    _tkw: Mapping[str, Any] | None = template_kwargs,
                ) -> int:
                    rendered, templated = _render_rollout_prompt(
                        _tok, messages, template_kwargs=_tkw
                    )
                    return len(_tok.encode(rendered, add_special_tokens=not templated))

                return _text_counter, _msg_counter
            except Exception:  # noqa: BLE001
                pass
        tok_json = path / "tokenizer.json"
        if tok_json.is_file() and importlib.util.find_spec("tokenizers") is not None:
            try:
                from tokenizers import Tokenizer

                fast_tok = Tokenizer.from_file(str(tok_json))

                def _fast_counter(text: str, _ft: Any = fast_tok) -> int:
                    return len(_ft.encode(text, add_special_tokens=False).ids)

                return _fast_counter, None
            except Exception:  # noqa: BLE001
                pass
    return None, None


def generate_needle_cases(
    context_lengths: Sequence[int] | None = None,
    *,
    needles_per_length: int = DEFAULT_NEEDLES_PER_LENGTH,
    seed: int = 1337,
    chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN,
    token_counter: Callable[[str], int] | None = None,
    message_token_counter: Callable[[Sequence[Mapping[str, Any]]], int] | None = None,
    max_context: int | None = None,
) -> list[NeedleCase]:
    """Deterministically generate unique passkey-in-a-haystack prompts for each length and depth.

    Every ``(context_length, needle_index)`` pair receives a unique 7-digit passkey planted at
    ``15%``, ``50%``, and ``85%`` depth (for the default 3 needles per length) inside neutral
    filler prose, leaving headroom for chat-template framing and the reply so every prompt fits
    inside ``-c <context_length>``. When ``message_token_counter`` or ``token_counter`` is
    supplied, each rendered prompt is measured and refined to within ±2% of the target prompt
    budget (recording ``actual_prompt_tokens`` and ``tokens_measured=True``); otherwise the
    character-per-token heuristic is used with ``tokens_measured=False``. Zero external datasets
    are required.
    """
    lengths = resolve_long_context_lengths(context_lengths, max_context=max_context)
    depths = _depths_for_count(needles_per_length)
    cpt = max(2.0, float(chars_per_token))

    shell_sample = _format_needle_user_message(
        "Archive record notice: the 7-digit archive passkey is 4829103."
    )
    msg_counter = message_token_counter
    txt_counter = token_counter
    has_measured_counter = False
    para_tokens_est: list[int] = []
    shell_tokens: int | None = None

    if msg_counter is not None:
        shell_tokens = _safe_token_count(msg_counter, [{"role": "user", "content": shell_sample}])
        if shell_tokens is not None:
            if txt_counter is not None:
                measured_paras = [
                    _safe_token_count(
                        txt_counter,
                        f"[Note {idx + 1:05d}] {text} {_FILLER_PARAGRAPHS[(idx + 5) % len(_FILLER_PARAGRAPHS)]}",
                    )
                    for idx, text in enumerate(_FILLER_PARAGRAPHS)
                ]
                if all(v is not None for v in measured_paras):
                    para_tokens_est = [max(16, int(v)) for v in measured_paras if v is not None]
                    has_measured_counter = True
            if not has_measured_counter:
                base_overhead = _safe_token_count(msg_counter, [{"role": "user", "content": ""}]) or 0
                measured_paras = [
                    _safe_token_count(
                        msg_counter,
                        [
                            {
                                "role": "user",
                                "content": f"[Note {idx + 1:05d}] {text} {_FILLER_PARAGRAPHS[(idx + 5) % len(_FILLER_PARAGRAPHS)]}",
                            }
                        ],
                    )
                    for idx, text in enumerate(_FILLER_PARAGRAPHS)
                ]
                if all(v is not None for v in measured_paras):
                    para_tokens_est = [
                        max(16, int(v) - base_overhead) for v in measured_paras if v is not None
                    ]
                    has_measured_counter = True
    if not has_measured_counter and txt_counter is not None:
        shell_tokens = _safe_token_count(txt_counter, shell_sample)
        if shell_tokens is not None:
            measured_paras = [
                _safe_token_count(
                    txt_counter,
                    f"[Note {idx + 1:05d}] {text} {_FILLER_PARAGRAPHS[(idx + 5) % len(_FILLER_PARAGRAPHS)]}",
                )
                for idx, text in enumerate(_FILLER_PARAGRAPHS)
            ]
            if all(v is not None for v in measured_paras):
                para_tokens_est = [max(16, int(v)) for v in measured_paras if v is not None]
                has_measured_counter = True

    if not has_measured_counter:
        msg_counter = None
        txt_counter = None
        para_tokens_est = []
        for idx, text in enumerate(_FILLER_PARAGRAPHS):
            sample = f"[Note {idx + 1:05d}] {text} {_FILLER_PARAGRAPHS[(idx + 5) % len(_FILLER_PARAGRAPHS)]}"
            para_tokens_est.append(max(16, int(round(len(sample) / cpt))))
        shell_tokens = max(32, int(round(len(shell_sample) / cpt)))
    assert shell_tokens is not None

    def _measure_prompt(messages: tuple[dict[str, str], ...]) -> int | None:
        if msg_counter is not None:
            return _safe_token_count(msg_counter, messages)
        if txt_counter is not None:
            return _safe_token_count(txt_counter, messages[-1]["content"])
        return None

    used_passkeys: set[str] = set()
    cases: list[NeedleCase] = []
    n_templates = len(_FILLER_PARAGRAPHS)

    for ctx_len in lengths:
        if msg_counter is not None:
            # Chat template tokens are already included in msg_counter; reserve exact reply room.
            max_allowed = max(256, int(ctx_len) - _NEEDLE_MAX_TOKENS)
            target_prompt_tokens = max(256, int(ctx_len) - _NEEDLE_MAX_TOKENS - 4)
        elif txt_counter is not None:
            # Leave reply headroom plus ~24 tokens for chat-template framing.
            max_allowed = max(256, int(ctx_len) - _NEEDLE_MAX_TOKENS - 16)
            target_prompt_tokens = max(256, int(ctx_len) - _NEEDLE_MAX_TOKENS - 24)
        else:
            reply_headroom = max(160, _NEEDLE_MAX_TOKENS + 96)
            target_prompt_tokens = max(256, int(ctx_len) - reply_headroom)
            max_allowed = target_prompt_tokens
        filler_budget = max(128, target_prompt_tokens - shell_tokens)

        for needle_idx, depth in enumerate(depths):
            rng = random.Random(
                int(seed) ^ (int(ctx_len) * 1009) ^ ((needle_idx + 1) * 9176)
            )
            passkey = f"{rng.randint(1_000_000, 9_999_999)}"
            while passkey in used_passkeys:
                passkey = f"{rng.randint(1_000_000, 9_999_999)}"
            used_passkeys.add(passkey)

            needle_line = f"Archive record notice: the 7-digit archive passkey is {passkey}."
            paragraphs: list[str] = []
            est_tokens = 0
            note_num = 1

            def _next_para() -> str:
                nonlocal note_num
                i_a = rng.randrange(n_templates)
                i_b = (i_a + 5) % n_templates
                para = f"[Note {note_num:05d}] {_FILLER_PARAGRAPHS[i_a]} {_FILLER_PARAGRAPHS[i_b]}"
                note_num += 1
                return para

            while est_tokens < filler_budget:
                i_a = rng.randrange(n_templates)
                i_b = (i_a + 5) % n_templates
                para = f"[Note {note_num:05d}] {_FILLER_PARAGRAPHS[i_a]} {_FILLER_PARAGRAPHS[i_b]}"
                paragraphs.append(para)
                est_tokens += para_tokens_est[i_a] + 1
                note_num += 1

            insert_idx = min(len(paragraphs), max(0, int(round(depth * len(paragraphs)))))
            before = paragraphs[:insert_idx]
            after = paragraphs[insert_idx:]

            def _build(
                b: list[str], a: list[str]
            ) -> tuple[str, tuple[dict[str, str], ...]]:
                haystack = "\n".join([*b, needle_line, *a])
                txt = _format_needle_user_message(haystack)
                return txt, ({"role": "user", "content": txt},)

            user_text, messages = _build(before, after)
            actual_tokens: int | None = None
            measured = False

            if has_measured_counter:
                actual_tokens = _measure_prompt(messages)
                if actual_tokens is not None:
                    measured = True
                    avg_para_toks = max(16.0, sum(para_tokens_est) / len(para_tokens_est))
                    tol = max(6, min(16, int(round(target_prompt_tokens * 0.005))))
                    pct_floor = int(math.ceil(ctx_len * 0.98))
                    low_bound = max(128, target_prompt_tokens - tol)
                    if max_allowed >= pct_floor + 6:
                        low_bound = max(low_bound, pct_floor)
                    high_bound = min(max_allowed, target_prompt_tokens + tol)
                    if low_bound > high_bound:
                        low_bound = max(128, high_bound - 6)

                    for _ in range(10):
                        if low_bound <= actual_tokens <= high_bound:
                            break
                        prev_tokens = actual_tokens
                        changed_paras = 0
                        if actual_tokens > high_bound:
                            excess = actual_tokens - target_prompt_tokens
                            n_remove = max(1, int(round(excess / avg_para_toks)))
                            total_filler = len(before) + len(after)
                            if total_filler > 1 and (
                                actual_tokens - avg_para_toks >= low_bound or excess >= avg_para_toks
                            ):
                                rem = min(n_remove, total_filler - 1)
                                rem_before = min(len(before), int(round(rem * depth)))
                                rem_after = min(len(after), rem - rem_before)
                                leftover = rem - rem_before - rem_after
                                if leftover > 0:
                                    extra_b = min(len(before) - rem_before, leftover)
                                    rem_before += extra_b
                                    rem_after += min(len(after) - rem_after, leftover - extra_b)
                                if rem_before > 0:
                                    del before[-rem_before:]
                                if rem_after > 0:
                                    del after[-rem_after:]
                                changed_paras = rem_before + rem_after
                            else:
                                pool = after if after else before
                                if pool:
                                    words = pool[-1].split()
                                    drop_words = max(1, min(len(words) - 2, int(round(excess * 0.8))))
                                    if drop_words > 0 and len(words) > 2:
                                        pool[-1] = " ".join(words[:-drop_words])
                                    else:
                                        pool.pop()
                                        changed_paras = 1
                        else:
                            deficit = target_prompt_tokens - actual_tokens
                            if deficit < avg_para_toks:
                                extra_words = _next_para().split()
                                keep = max(
                                    3,
                                    min(
                                        len(extra_words),
                                        int(round(len(extra_words) * (deficit / avg_para_toks))),
                                    ),
                                )
                                snippet = " ".join(extra_words[:keep])
                                if depth >= 0.85:
                                    before.append(snippet)
                                else:
                                    after.append(snippet)
                            else:
                                n_add = max(1, int(round(deficit / avg_para_toks)))
                                add_before = int(round(n_add * depth))
                                add_after = n_add - add_before
                                for _k in range(add_before):
                                    before.append(_next_para())
                                for _k in range(add_after):
                                    after.append(_next_para())
                                changed_paras = n_add

                        user_text, messages = _build(before, after)
                        new_tokens = _measure_prompt(messages)
                        if new_tokens is None:
                            measured = False
                            actual_tokens = None
                            break
                        if changed_paras > 0 and new_tokens != prev_tokens:
                            avg_para_toks = max(8.0, abs(new_tokens - prev_tokens) / changed_paras)
                        actual_tokens = new_tokens
                        if new_tokens == prev_tokens:
                            break

            cases.append(
                NeedleCase(
                    context_length=int(ctx_len),
                    depth=float(depth),
                    needle_index=int(needle_idx),
                    passkey=passkey,
                    prompt=user_text,
                    messages=messages,
                    estimated_tokens=int(actual_tokens) if actual_tokens is not None else int(est_tokens + shell_tokens),
                    actual_prompt_tokens=int(actual_tokens) if (measured and actual_tokens is not None) else None,
                    tokens_measured=bool(measured),
                )
            )
    return cases


def grade_passkey_reply(reply: str, passkey: str) -> bool:
    """Return ``True`` iff the model's final reply contains ``passkey`` as an isolated 7-digit number."""
    if not reply or not passkey:
        return False
    cleaned = strip_think_block(str(reply))
    if cleaned is None:
        # Unclosed <think> block: fail loudly as truncated reasoning rather than matching inside thoughts.
        return False
    return bool(re.search(rf"(?<!\d){re.escape(str(passkey))}(?!\d)", cleaned))


def summarize_long_context_results(
    *,
    runtime: str,
    kv_quant: str | int | None,
    cpu_moe: int | None,
    serving_flags: Sequence[str],
    cases: Sequence[NeedleCase],
    quant_outcomes: Sequence[Mapping[str, Any]],
    ref_outcomes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-needle results into the canonical ``quantized.json['long_context_recall']`` block."""
    if len(cases) != len(quant_outcomes):
        raise ValueError(
            f"cases ({len(cases)}) and quant_outcomes ({len(quant_outcomes)}) must match in length"
        )
    if ref_outcomes is not None and len(ref_outcomes) != len(cases):
        raise ValueError(
            f"cases ({len(cases)}) and ref_outcomes ({len(ref_outcomes)}) must match in length"
        )

    by_length: dict[int, list[int]] = {}
    for idx, case in enumerate(cases):
        by_length.setdefault(case.context_length, []).append(idx)

    length_rows: list[dict[str, Any]] = []
    overall_passed = 0
    overall_total = 0
    ref_overall_passed = 0
    ref_overall_total = 0

    for ctx in sorted(by_length):
        indices = by_length[ctx]
        passed = 0
        prompt_tps_vals: list[float] = []
        gen_tps_vals: list[float] = []
        e2e_tps_vals: list[float] = []
        observed_prompt_tokens: list[int] = []
        case_measured_tokens: list[int] = []
        ref_passed = 0
        for idx in indices:
            q_res = quant_outcomes[idx]
            case = cases[idx]
            if bool(q_res.get("passed")):
                passed += 1
            ptps = q_res.get("prompt_tok_s")
            if isinstance(ptps, (int, float)) and not isinstance(ptps, bool) and math.isfinite(ptps) and ptps > 0:
                prompt_tps_vals.append(float(ptps))
            gtps = q_res.get("gen_tok_s")
            if isinstance(gtps, (int, float)) and not isinstance(gtps, bool) and math.isfinite(gtps) and gtps > 0:
                gen_tps_vals.append(float(gtps))
            etps = q_res.get("end_to_end_tok_s")
            if isinstance(etps, (int, float)) and not isinstance(etps, bool) and math.isfinite(etps) and etps > 0:
                e2e_tps_vals.append(float(etps))
            obs_ptok = q_res.get("prompt_tokens")
            if isinstance(obs_ptok, int) and not isinstance(obs_ptok, bool) and obs_ptok > 0:
                observed_prompt_tokens.append(obs_ptok)
            if case.tokens_measured and isinstance(case.actual_prompt_tokens, int) and case.actual_prompt_tokens > 0:
                case_measured_tokens.append(case.actual_prompt_tokens)
            if ref_outcomes is not None and bool(ref_outcomes[idx].get("passed")):
                ref_passed += 1

        total = len(indices)
        overall_passed += passed
        overall_total += total
        if len(observed_prompt_tokens) == total and total > 0:
            actual_prompt_tokens: int | None = int(round(sum(observed_prompt_tokens) / total))
            tokens_measured = True
        elif len(case_measured_tokens) == total and total > 0:
            actual_prompt_tokens = int(round(sum(case_measured_tokens) / total))
            tokens_measured = True
        else:
            actual_prompt_tokens = None
            tokens_measured = False

        row: dict[str, Any] = {
            "context": int(ctx),
            "actual_prompt_tokens": actual_prompt_tokens,
            "tokens_measured": bool(tokens_measured),
            "passed": int(passed),
            "total": int(total),
            "recall": round(passed / total, 6) if total > 0 else 0.0,
            "prompt_tok_s": (
                round(math.fsum(prompt_tps_vals) / len(prompt_tps_vals), 3)
                if prompt_tps_vals
                else None
            ),
            "gen_tok_s": (
                round(math.fsum(gen_tps_vals) / len(gen_tps_vals), 3)
                if gen_tps_vals
                else None
            ),
            "end_to_end_tok_s": (
                round(math.fsum(e2e_tps_vals) / len(e2e_tps_vals), 3)
                if e2e_tps_vals
                else None
            ),
        }
        if not tokens_measured:
            row["estimated_tokens"] = True
        if ref_outcomes is not None:
            ref_overall_passed += ref_passed
            ref_overall_total += total
            row["reference_passed"] = int(ref_passed)
            row["reference_recall"] = round(ref_passed / total, 6) if total > 0 else 0.0
        length_rows.append(row)

    summary: dict[str, Any] = {
        "runtime": str(runtime),
        "kv_quant": kv_quant,
        "cpu_moe": cpu_moe,
        "serving_flags": [str(f) for f in serving_flags],
        "lengths": length_rows,
        "overall_recall": round(overall_passed / overall_total, 6) if overall_total > 0 else 0.0,
        "overall_passed": int(overall_passed),
        "overall_total": int(overall_total),
    }
    if ref_outcomes is not None:
        summary["reference_overall_recall"] = (
            round(ref_overall_passed / ref_overall_total, 6) if ref_overall_total > 0 else 0.0
        )
        summary["reference_overall_passed"] = int(ref_overall_passed)
    return summary


# ---------------------------------------------------------------------------
# Serving argv builders & loopback server sessions (strict finally: cleanup)
# ---------------------------------------------------------------------------


def build_llama_server_argv(
    server_bin: str | Path,
    model_file: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int,
    context: int,
    kv_quant: str | None = None,
    cpu_moe: int | None = None,
) -> list[str]:
    """Construct the exact ``llama-server`` argv with KV-cache quantization and CPU-MoE flags.

    Always spawns ``llama-server`` (never ``llama-perplexity``) with ``-fa on`` whenever
    ``kv_quant`` is set and ``--n-cpu-moe <N>`` whenever ``cpu_moe > 0``.
    """
    if not isinstance(context, int) or isinstance(context, bool) or context <= 0:
        raise ActuatorRefusal(f"llama-server context must be a positive integer, got {context!r}.")
    argv: list[str] = [
        str(server_bin),
        "-m",
        str(model_file),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "-c",
        str(int(context)),
        "-np",
        "1",
        "--no-webui",
    ]
    if kv_quant is not None:
        val = str(kv_quant).strip().lower()
        argv.extend(["-ctk", val, "-ctv", val, "-fa", "on"])
    if cpu_moe is not None and int(cpu_moe) > 0:
        argv.extend(["--n-cpu-moe", str(int(cpu_moe))])
    return argv


VLLM_SUPPORTED_MAX_LORA_RANKS: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 320, 512)
"""LoRA rank capacities accepted by vLLM ``LoRAConfig.max_lora_rank`` (vLLM 0.33.0)."""


def vllm_max_lora_rank(rank: int | None) -> int:
    """Return the smallest vLLM-supported ``max_lora_rank`` covering ``rank``.

    Raises :class:`ActuatorRefusal` when ``rank`` is invalid or exceeds vLLM's ceiling (512).
    """
    raw = 64 if rank is None else int(rank)
    if raw < 1:
        raise ActuatorRefusal(
            f"Adapter rank must be >= 1 for vLLM evaluation (got {raw}).",
            code="compat_conflict",
            facts={
                "adapter_rank": raw,
                "supported_max_lora_ranks": list(VLLM_SUPPORTED_MAX_LORA_RANKS),
            },
        )
    for cap in VLLM_SUPPORTED_MAX_LORA_RANKS:
        if cap >= raw:
            return cap
    raise ActuatorRefusal(
        f"Adapter rank {raw} exceeds vLLM's maximum supported max_lora_rank "
        f"({VLLM_SUPPORTED_MAX_LORA_RANKS[-1]}). Use rank <= {VLLM_SUPPORTED_MAX_LORA_RANKS[-1]} "
        f"(supported capacities: {', '.join(str(v) for v in VLLM_SUPPORTED_MAX_LORA_RANKS)}).",
        code="compat_conflict",
        facts={
            "adapter_rank": raw,
            "supported_max_lora_ranks": list(VLLM_SUPPORTED_MAX_LORA_RANKS),
        },
    )


def build_vllm_server_argv(
    model_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int,
    max_model_len: int,
    kv_quant: str | None = None,
    python_exe: str | None = None,
    gpu_memory_utilization: float | None = None,
    adapter_path: str | Path | None = None,
    max_lora_rank: int | None = None,
    adapter_name: str = "eora",
) -> list[str]:
    """Construct the OpenAI-compatible vLLM server argv with ``--kv-cache-dtype fp8`` and LoRA flags when set."""
    if not isinstance(max_model_len, int) or isinstance(max_model_len, bool) or max_model_len <= 0:
        raise ActuatorRefusal(f"vLLM max_model_len must be a positive integer, got {max_model_len!r}.")
    exe = python_exe or sys.executable
    argv: list[str] = [
        str(exe),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_path),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--max-model-len",
        str(int(max_model_len)),
        "--no-enable-prefix-caching",
        "--seed",
        "0",
    ]
    if kv_quant is not None and str(kv_quant).strip().lower() == "fp8":
        argv.extend(["--kv-cache-dtype", "fp8"])
    if gpu_memory_utilization is not None:
        argv.extend(["--gpu-memory-utilization", f"{float(gpu_memory_utilization):.3f}"])
    if adapter_path is not None:
        rank = vllm_max_lora_rank(max_lora_rank)
        argv.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(rank),
                "--lora-modules",
                f"{adapter_name}={adapter_path}",
            ]
        )
    return argv


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = _REQUEST_TIMEOUT,
) -> dict[str, Any]:
    encoded = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def _terminate_process(proc: subprocess.Popen[Any], *, wait_seconds: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=wait_seconds)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            return
        try:
            proc.wait(timeout=wait_seconds)
        except subprocess.TimeoutExpired:
            pass


def _extract_chat_reply_and_metrics(
    response: Mapping[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Extract reply content, backend-measured phase speeds, token counts, and end-to-end tok/s.

    ``prompt_tok_s`` and ``gen_tok_s`` are populated ONLY from explicit backend phase timings
    (such as ``llama-server``'s ``timings`` block), never by dividing prompt or completion token
    counts by whole-request wall-clock time. Whole-request throughput is reported separately as
    ``end_to_end_tok_s`` (total tokens / wall time).
    """
    choices = response.get("choices") or ()
    content = ""
    if choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        if isinstance(message, Mapping):
            raw_content = message.get("content")
            if isinstance(raw_content, str):
                content = raw_content

    prompt_tps: float | None = None
    gen_tps: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    timings = response.get("timings")
    if isinstance(timings, Mapping):
        p_n = timings.get("prompt_n")
        if isinstance(p_n, int) and not isinstance(p_n, bool) and p_n > 0:
            prompt_tokens = p_n
        g_n = timings.get("predicted_n")
        if isinstance(g_n, int) and not isinstance(g_n, bool) and g_n >= 0:
            completion_tokens = g_n

        pps = timings.get("prompt_per_second")
        if isinstance(pps, (int, float)) and not isinstance(pps, bool) and math.isfinite(pps) and pps > 0:
            prompt_tps = float(pps)
        else:
            p_ms = timings.get("prompt_ms")
            if (
                isinstance(p_n, (int, float))
                and not isinstance(p_n, bool)
                and isinstance(p_ms, (int, float))
                and not isinstance(p_ms, bool)
                and p_n > 0
                and p_ms > 0
            ):
                prompt_tps = float(p_n / (p_ms / 1000.0))

        gps = timings.get("predicted_per_second")
        if isinstance(gps, (int, float)) and not isinstance(gps, bool) and math.isfinite(gps) and gps > 0:
            gen_tps = float(gps)
        else:
            g_ms = timings.get("predicted_ms")
            if (
                isinstance(g_n, (int, float))
                and not isinstance(g_n, bool)
                and isinstance(g_ms, (int, float))
                and not isinstance(g_ms, bool)
                and g_n > 0
                and g_ms > 0
            ):
                gen_tps = float(g_n / (g_ms / 1000.0))

    usage = response.get("usage")
    if isinstance(usage, Mapping):
        if prompt_tokens is None:
            p_tok = usage.get("prompt_tokens")
            if isinstance(p_tok, int) and not isinstance(p_tok, bool) and p_tok > 0:
                prompt_tokens = p_tok
        if completion_tokens is None:
            c_tok = usage.get("completion_tokens")
            if isinstance(c_tok, int) and not isinstance(c_tok, bool) and c_tok >= 0:
                completion_tokens = c_tok

    end_to_end_tps: float | None = None
    if elapsed_seconds > 0 and (prompt_tokens is not None or completion_tokens is not None):
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        if total_tokens > 0:
            end_to_end_tps = float(total_tokens / elapsed_seconds)

    return {
        "text": content,
        "prompt_tok_s": prompt_tps,
        "gen_tok_s": gen_tps,
        "end_to_end_tok_s": end_to_end_tps,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


class _LlamaServerSession:
    """Managed ephemeral loopback ``llama-server`` session with guaranteed teardown."""

    def __init__(
        self,
        server_bin: Path,
        model_file: Path,
        *,
        context: int,
        kv_quant: str | None = None,
        cpu_moe: int | None = None,
        cwd: Path,
        log: Path | None = None,
        startup_timeout: float = _SERVER_STARTUP_TIMEOUT,
    ) -> None:
        self.server_bin = server_bin
        self.model_file = model_file
        self.context = int(context)
        self.kv_quant = kv_quant
        self.cpu_moe = cpu_moe
        self.cwd = cwd
        self.log = log
        self.startup_timeout = float(startup_timeout)
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.argv = build_llama_server_argv(
            server_bin,
            model_file,
            port=self.port,
            context=self.context,
            kv_quant=self.kv_quant,
            cpu_moe=self.cpu_moe,
        )
        self._proc: subprocess.Popen[Any] | None = None
        self._srv_log = cwd / f"llama-server-longctx-{self.port}.log"

    def __enter__(self) -> _LlamaServerSession:
        with self._srv_log.open("w", encoding="utf-8") as sink:
            self._proc = subprocess.Popen(
                self.argv,
                stdout=sink,
                stderr=subprocess.STDOUT,
                cwd=self.cwd,
            )
        try:
            deadline = time.monotonic() + self.startup_timeout
            ready = False
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except (urllib.error.URLError, OSError, TimeoutError):
                    time.sleep(0.2)
            if not ready:
                raise ActuatorRefusal(
                    f"llama.cpp's llama-server did not become ready for {self.model_file.name} "
                    f"(context {self.context:,}, kv_quant={self.kv_quant or 'default'}).",
                    code="runtime_failed",
                    facts={"runtime": "gguf", "model": self.model_file.name, "context": self.context},
                )
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        import shlex

        if self._proc is not None:
            _terminate_process(self._proc, wait_seconds=5.0)
            self._proc = None
        if self._srv_log.is_file():
            captured = self._srv_log.read_text(encoding="utf-8", errors="replace")
            if self.log is not None:
                with self.log.open("a", encoding="utf-8") as stream:
                    stream.write(f"$ {shlex.join(self.argv)}\n{captured}")
            try:
                self._srv_log.unlink()
            except OSError:
                pass

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def count_tokens(self, text: str) -> int:
        resp = _http_post_json(
            f"{self.base_url}/tokenize",
            {"content": text, "add_special": False, "parse_special": False},
            timeout=30.0,
        )
        tokens = resp.get("tokens")
        if isinstance(tokens, list) and tokens:
            return len(tokens)
        raise ValueError("llama-server /tokenize returned no tokens")

    def probe_tokenize(self) -> bool:
        try:
            return self.count_tokens("archive check") > 0
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
        }
        if template_kwargs:
            payload["chat_template_kwargs"] = dict(template_kwargs)
        t0 = time.perf_counter()
        try:
            resp = _http_post_json(
                f"{self.base_url}/v1/chat/completions",
                payload,
                timeout=_REQUEST_TIMEOUT,
            )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").strip()[:300]
            raise ActuatorRefusal(
                f"llama-server returned HTTP {exc.code} for {self.model_file.name}: {body or exc.reason}",
                code="runtime_failed",
                facts={"runtime": "gguf", "model": self.model_file.name, "status": exc.code},
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ActuatorRefusal(
                f"llama-server stopped answering for {self.model_file.name}: {exc}",
                code="runtime_failed",
                facts={"runtime": "gguf", "model": self.model_file.name},
            ) from exc
        elapsed = max(1e-6, time.perf_counter() - t0)
        return _extract_chat_reply_and_metrics(resp, elapsed)


class _VllmServerSession:
    """Managed or ephemeral OpenAI-compatible vLLM server session with strict teardown."""

    def __init__(
        self,
        model_path: Path,
        *,
        max_model_len: int,
        kv_quant: str | None = None,
        base_url: str | None = None,
        cwd: Path,
        log_path: Path | None = None,
        disabled_kernels: Sequence[str] = (),
        startup_timeout: float = _SERVER_STARTUP_TIMEOUT,
        adapter_path: str | Path | None = None,
        max_lora_rank: int | None = None,
        adapter_name: str = "eora",
    ) -> None:
        self.model_path = model_path
        self.max_model_len = int(max_model_len)
        self.kv_quant = kv_quant
        self.external_base_url = base_url.rstrip("/") if base_url else None
        self.cwd = cwd
        self.log_path = log_path
        self.disabled_kernels = tuple(disabled_kernels)
        self.startup_timeout = float(startup_timeout)
        self.adapter_path = Path(adapter_path).expanduser().absolute() if adapter_path is not None else None
        if self.external_base_url is not None and self.adapter_path is not None:
            raise ActuatorRefusal(
                f"Cannot evaluate PEFT/EoRA adapter {self.adapter_path} against an external "
                f"vLLM server ({self.external_base_url}): Actuator cannot verify that the "
                "external server loaded this exact adapter. Omit vllm_base_url so Actuator "
                "starts a managed vLLM server with --lora-modules for this adapter.",
                code="compat_conflict",
                facts={
                    "vllm_base_url": self.external_base_url,
                    "adapter_path": str(self.adapter_path),
                },
            )
        self.max_lora_rank = (
            vllm_max_lora_rank(max_lora_rank) if self.adapter_path is not None else max_lora_rank
        )
        self.adapter_name = adapter_name if self.adapter_path is not None else None
        self.port = _free_port() if self.external_base_url is None else 0
        self.base_url = self.external_base_url or f"http://127.0.0.1:{self.port}"
        self.argv: list[str] = (
            []
            if self.external_base_url is not None
            else build_vllm_server_argv(
                model_path,
                port=self.port,
                max_model_len=self.max_model_len,
                kv_quant=self.kv_quant,
                adapter_path=self.adapter_path,
                max_lora_rank=self.max_lora_rank,
                adapter_name=adapter_name,
            )
        )
        self._proc: subprocess.Popen[Any] | None = None
        self._srv_log = log_path or (cwd / f"vllm-server-{self.port}.log")
        self._served_model: str = self.adapter_name or str(model_path)

    def __enter__(self) -> _VllmServerSession:
        if self.external_base_url is not None:
            self._discover_served_model()
            return self
        if importlib.util.find_spec("vllm") is None:
            raise ActuatorRefusal(
                f"vLLM serving evaluation needs vLLM installed: {install_command('vllm')}",
                code="engine_missing",
                facts={"runtime": "vllm", "missing": ["vllm"]},
                remedies=({"command": install_command("vllm")},),
            )
        env = dict(os.environ)
        if self.disabled_kernels:
            existing = [k for k in env.get("VLLM_DISABLED_KERNELS", "").split(",") if k]
            env["VLLM_DISABLED_KERNELS"] = ",".join(
                dict.fromkeys([*existing, *self.disabled_kernels])
            )
        with self._srv_log.open("w", encoding="utf-8") as sink:
            self._proc = subprocess.Popen(
                self.argv,
                stdout=sink,
                stderr=subprocess.STDOUT,
                cwd=self.cwd,
                env=env,
            )
        try:
            deadline = time.monotonic() + self.startup_timeout
            ready = False
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except (urllib.error.URLError, OSError, TimeoutError):
                    time.sleep(0.5)
            if not ready:
                raise ActuatorRefusal(
                    f"vLLM OpenAI server did not become ready for {self.model_path.name} "
                    f"(max_model_len={self.max_model_len:,}, kv_quant={self.kv_quant or 'auto'}); "
                    f"log: {self._srv_log}",
                    code="runtime_failed",
                    facts={
                        "runtime": "vllm",
                        "model": self.model_path.name,
                        "max_model_len": self.max_model_len,
                        "log": str(self._srv_log),
                    },
                )
            self._discover_served_model()
            return self
        except BaseException:
            self.close()
            raise

    def _discover_served_model(self) -> None:
        if self.adapter_name is not None:
            self._served_model = self.adapter_name
            return
        try:
            with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data") or ()
            if models and isinstance(models[0], Mapping) and models[0].get("id"):
                self._served_model = str(models[0]["id"])
        except (urllib.error.URLError, OSError, ValueError):
            pass

    def close(self) -> None:
        if self._proc is not None:
            _terminate_process(self._proc, wait_seconds=10.0)
            self._proc = None

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def count_tokens(self, text: str) -> int:
        resp = _http_post_json(
            f"{self.base_url}/tokenize",
            {"model": self._served_model, "prompt": text, "add_special_tokens": False},
            timeout=30.0,
        )
        count = resp.get("count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return count
        tokens = resp.get("tokens")
        if isinstance(tokens, list) and tokens:
            return len(tokens)
        raise ValueError("vLLM /tokenize returned no token count")

    def count_message_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> int:
        payload: dict[str, Any] = {
            "model": self._served_model,
            "messages": [dict(m) for m in messages],
            "add_generation_prompt": True,
        }
        if template_kwargs:
            payload["chat_template_kwargs"] = dict(template_kwargs)
        resp = _http_post_json(
            f"{self.base_url}/tokenize",
            payload,
            timeout=30.0,
        )
        count = resp.get("count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return count
        tokens = resp.get("tokens")
        if isinstance(tokens, list) and tokens:
            return len(tokens)
        raise ValueError("vLLM /tokenize returned no message token count")

    def probe_tokenize(
        self, *, template_kwargs: Mapping[str, Any] | None = None
    ) -> tuple[Callable[[str], int] | None, Callable[[Sequence[Mapping[str, Any]]], int] | None]:
        txt_fn: Callable[[str], int] | None = None
        msg_fn: Callable[[Sequence[Mapping[str, Any]]], int] | None = None
        try:
            if self.count_tokens("archive check") > 0:
                txt_fn = self.count_tokens
        except (urllib.error.URLError, OSError, ValueError):
            pass
        try:
            if (
                self.count_message_tokens(
                    [{"role": "user", "content": "archive check"}],
                    template_kwargs=template_kwargs,
                )
                > 0
            ):
                def _count_msgs(msgs: Any) -> int:
                    return self.count_message_tokens(msgs, template_kwargs=template_kwargs)

                msg_fn = _count_msgs
        except (urllib.error.URLError, OSError, ValueError):
            pass
        return txt_fn, msg_fn

    def _chat_stream(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        stream_payload = {
            **payload,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        encoded = json.dumps(stream_payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                raw_doc = json.loads(resp.read().decode("utf-8"))
                elapsed = max(1e-6, time.perf_counter() - t0)
                return _extract_chat_reply_and_metrics(raw_doc, elapsed)

            chunks: list[str] = []
            t_first: float | None = None
            usage: Mapping[str, Any] | None = None
            timings: Mapping[str, Any] | None = None
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except ValueError:
                    continue
                if not isinstance(event, Mapping):
                    continue
                if isinstance(event.get("usage"), Mapping):
                    usage = event["usage"]
                if isinstance(event.get("timings"), Mapping):
                    timings = event["timings"]
                choices = event.get("choices") or ()
                if choices and isinstance(choices[0], Mapping):
                    delta = choices[0].get("delta")
                    if isinstance(delta, Mapping):
                        piece = delta.get("content")
                        reasoning = delta.get("reasoning_content")
                        if isinstance(piece, str) and piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks.append(piece)
                        elif isinstance(reasoning, str) and reasoning and t_first is None:
                            t_first = time.perf_counter()
            t_end = time.perf_counter()

        elapsed = max(1e-6, t_end - t0)
        text = "".join(chunks)
        if timings is not None:
            merged: dict[str, Any] = {
                "choices": [{"message": {"content": text}}],
                "timings": dict(timings),
            }
            if usage is not None:
                merged["usage"] = dict(usage)
            return _extract_chat_reply_and_metrics(merged, elapsed)

        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        if isinstance(usage, Mapping):
            p_tok = usage.get("prompt_tokens")
            if isinstance(p_tok, int) and not isinstance(p_tok, bool) and p_tok > 0:
                prompt_tokens = p_tok
            c_tok = usage.get("completion_tokens")
            if isinstance(c_tok, int) and not isinstance(c_tok, bool) and c_tok >= 0:
                completion_tokens = c_tok

        prompt_tps: float | None = None
        gen_tps: float | None = None
        if t_first is not None:
            ttft = max(1e-6, t_first - t0)
            decode_s = max(0.0, t_end - t_first)
            if prompt_tokens is not None and prompt_tokens > 0:
                prompt_tps = float(prompt_tokens / ttft)
            if completion_tokens is not None and completion_tokens >= 2 and decode_s > 1e-4:
                gen_tps = float((completion_tokens - 1) / decode_s)

        end_to_end_tps: float | None = None
        if prompt_tokens is not None or completion_tokens is not None:
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
            if total_tokens > 0:
                end_to_end_tps = float(total_tokens / elapsed)

        return {
            "text": text,
            "prompt_tok_s": prompt_tps,
            "gen_tok_s": gen_tps,
            "end_to_end_tok_s": end_to_end_tps,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        template_kwargs: Mapping[str, Any] | None = None,
        measure_phases: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._served_model,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "seed": 0,
        }
        if template_kwargs:
            payload["chat_template_kwargs"] = dict(template_kwargs)
        if measure_phases:
            try:
                return self._chat_stream(payload)
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    body = exc.read().decode("utf-8", errors="replace").strip()[:300]
                    raise ActuatorRefusal(
                        f"vLLM server returned HTTP {exc.code} for {self.model_path.name}: {body or exc.reason}",
                        code="runtime_failed",
                        facts={"runtime": "vllm", "model": self.model_path.name, "status": exc.code},
                    ) from exc
            except (urllib.error.URLError, OSError, ValueError) as exc:
                raise ActuatorRefusal(
                    f"vLLM server stopped answering for {self.model_path.name}: {exc}",
                    code="runtime_failed",
                    facts={"runtime": "vllm", "model": self.model_path.name},
                ) from exc
        t0 = time.perf_counter()
        try:
            resp = _http_post_json(
                f"{self.base_url}/v1/chat/completions",
                payload,
                timeout=_REQUEST_TIMEOUT,
            )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").strip()[:300]
            raise ActuatorRefusal(
                f"vLLM server returned HTTP {exc.code} for {self.model_path.name}: {body or exc.reason}",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": self.model_path.name, "status": exc.code},
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ActuatorRefusal(
                f"vLLM server stopped answering for {self.model_path.name}: {exc}",
                code="runtime_failed",
                facts={"runtime": "vllm", "model": self.model_path.name},
            ) from exc
        elapsed = max(1e-6, time.perf_counter() - t0)
        return _extract_chat_reply_and_metrics(resp, elapsed)


def _canonical_torch_dtype(dtype: Any) -> str:
    """Normalize a ``torch.dtype`` or dtype string to Actuator's KV-dtype vocabulary."""
    raw = str(dtype or "").strip().lower().removeprefix("torch.")
    mapping = {
        "bfloat16": "bf16",
        "bf16": "bf16",
        "float16": "f16",
        "fp16": "f16",
        "half": "f16",
        "f16": "f16",
        "float32": "f32",
        "fp32": "f32",
        "float": "f32",
        "f32": "f32",
    }
    return mapping.get(raw, raw or "unknown")


def _observed_model_dtype(model: Any) -> str:
    """Read the loaded Transformers model's actual floating-point/KV-cache dtype."""
    raw = getattr(model, "dtype", None)
    if raw is None:
        params_fn = getattr(model, "parameters", None)
        if callable(params_fn):
            try:
                first_param = next(iter(params_fn()), None)
                if first_param is not None:
                    raw = getattr(first_param, "dtype", None)
            except Exception:  # noqa: BLE001
                raw = None
    if raw is None:
        cfg = getattr(model, "config", None)
        raw = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
    return _canonical_torch_dtype(raw)


def _validate_torchao_kv_quant(
    observed_dtype: str,
    requested_kv_quant: str | int | None,
) -> str:
    """Ensure explicit TorchAO ``--kv-quant`` matches the loaded model's native KV dtype.

    Transformers ``model.generate`` allocates its KV cache in the loaded model's native dtype
    (``bf16`` / ``f16`` / ``f32``) without a separate KV-quantization override. If an explicit
    ``requested_kv_quant`` differs from ``observed_dtype``, refuse loudly rather than recording
    an unapplied KV dtype; otherwise return ``observed_dtype``.
    """
    obs = _canonical_torch_dtype(observed_dtype)
    if requested_kv_quant is None:
        return obs
    req = _canonical_torch_dtype(requested_kv_quant)
    if req != obs:
        raise ActuatorRefusal(
            f"TorchAO Transformers generation uses the model's native KV-cache dtype ({obs}), "
            f"so explicit --kv-quant {requested_kv_quant!r} cannot be applied. "
            f"Omit --kv-quant or pass --kv-quant {obs} to match the loaded model.",
            code="compat_conflict",
            facts={
                "runtime": "torchao",
                "requested_kv_quant": str(requested_kv_quant),
                "observed_kv_dtype": obs,
            },
        )
    return obs


def _precheck_torchao_kv_request(requested_kv_quant: str | int | None) -> None:
    if requested_kv_quant is None:
        return
    req = _canonical_torch_dtype(requested_kv_quant)
    if req not in ("f16", "bf16", "f32"):
        raise ActuatorRefusal(
            f"TorchAO Transformers generation does not support --kv-quant {requested_kv_quant!r}; "
            "it uses the model's native 16-bit KV cache (bf16 or f16).",
            code="compat_conflict",
            facts={"runtime": "torchao", "requested_kv_quant": str(requested_kv_quant)},
        )


class _TTFTStreamer:
    """Minimal Transformers streamer that records TTFT when the first generated token lands."""

    def __init__(self, torch_mod: Any) -> None:
        self._torch = torch_mod
        self._calls = 0
        self.t_first: float | None = None

    def put(self, value: Any) -> None:  # noqa: ARG002
        self._calls += 1
        # Transformers invokes put(input_ids) before prefill (call 1) and put(next_token)
        # immediately after the first decode token (call 2).
        if self._calls == 2 and self.t_first is None:
            if self._torch.cuda.is_available():
                self._torch.cuda.synchronize()
            self.t_first = time.perf_counter()

    def end(self) -> None:
        return


def _torch_chat_runner(
    model_path: Path,
    *,
    runtime: str,
    chat_requests: Sequence[tuple[Sequence[Mapping[str, Any]], int]],
    template_kwargs: Mapping[str, Any] | None = None,
    kv_quant: str | int | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run greedy chat generations sequentially in Transformers, freeing VRAM in ``finally:``.

    Returns ``(items, observed_kv_dtype)`` where each item holds ``text``, ``prompt_tok_s``,
    ``gen_tok_s`` (only when TTFT and decode phases are separately measured), ``end_to_end_tok_s``,
    ``prompt_tokens``, and ``completion_tokens``.
    """
    from actuator.eval.quantized import (
        _attach_online_transforms,
        _load_hf_causal_lm,
        _model_input_device,
        _release_torch_cuda,
        _render_rollout_prompt,
        _require_torch_stack,
    )

    if runtime == "torchao":
        _precheck_torchao_kv_request(kv_quant)
    _require_torch_stack(runtime)
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_path))
    model = _load_hf_causal_lm(model_path, torch, transformers)
    results: list[dict[str, Any]] = []
    try:
        observed_dtype = _observed_model_dtype(model)
        if runtime == "torchao":
            observed_dtype = _validate_torchao_kv_quant(observed_dtype, kv_quant)
        if runtime == "vllm":
            _attach_online_transforms(model, model_path)
        device = _model_input_device(model, torch)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
            if isinstance(pad_id, (list, tuple)) and pad_id:
                pad_id = pad_id[0]
        for messages, max_tokens in chat_requests:
            rendered, templated = _render_rollout_prompt(
                tokenizer, messages, template_kwargs=template_kwargs
            )
            encoded = None
            input_ids = None
            attention_mask = None
            gen_out = None
            try:
                encoded = tokenizer(
                    rendered, return_tensors="pt", add_special_tokens=not templated
                )
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                prompt_len = int(input_ids.shape[1])
                streamer = _TTFTStreamer(torch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    try:
                        gen_out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=int(max_tokens),
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=pad_id,
                            streamer=streamer,
                        )
                    except TypeError:
                        streamer.t_first = None
                        gen_out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=int(max_tokens),
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=pad_id,
                        )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_end = time.perf_counter()
                elapsed = max(1e-6, t_end - t0)
                new_ids = [int(t) for t in gen_out[0][prompt_len:].tolist()]
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                total_toks = prompt_len + len(new_ids)
                end_to_end_tps = float(total_toks / elapsed) if total_toks > 0 else None
                prompt_tps: float | None = None
                gen_tps: float | None = None
                if streamer.t_first is not None:
                    ttft = max(1e-6, streamer.t_first - t0)
                    decode_s = max(0.0, t_end - streamer.t_first)
                    if prompt_len > 0:
                        prompt_tps = float(prompt_len / ttft)
                    if len(new_ids) >= 2 and decode_s > 1e-4:
                        gen_tps = float((len(new_ids) - 1) / decode_s)
                results.append(
                    {
                        "text": text,
                        "prompt_tok_s": prompt_tps,
                        "gen_tok_s": gen_tps,
                        "end_to_end_tok_s": end_to_end_tps,
                        "prompt_tokens": prompt_len,
                        "completion_tokens": len(new_ids),
                    }
                )
            finally:
                del encoded, input_ids, attention_mask, gen_out
    finally:
        del model
        _release_torch_cuda(torch)
        gc.collect()
    return results, observed_dtype


# ---------------------------------------------------------------------------
# Public Long-Context KV-Matched Recall Entrypoint
# ---------------------------------------------------------------------------


def evaluate_long_context_recall(
    quantized_path: str | Path,
    *,
    runtime: str,
    reference_path: str | Path | None = None,
    long_context_lengths: Sequence[int] | None = None,
    needles_per_length: int = DEFAULT_NEEDLES_PER_LENGTH,
    context: int | None = None,
    kv_quant: str | int | None = None,
    cpu_moe: int | None = None,
    tools_dir: Path | None = None,
    log: Path | None = None,
    vllm_base_url: str | None = None,
    adapter_path: str | Path | None = None,
    max_lora_rank: int | None = None,
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run runtime-native KV-matched long-context passkey recall across ``long_context_lengths``.

    Strictly sequential: when ``reference_path`` is provided, evaluates the 16-bit reference
    first and shuts down its runtime completely before starting the quantized runtime with its
    matching KV-cache quantization and CPU-MoE flags. Never invokes ``llama-perplexity``.
    """
    q_path = Path(quantized_path).expanduser().absolute()
    ref_path = None if reference_path is None else Path(reference_path).expanduser().absolute()
    lengths = resolve_long_context_lengths(long_context_lengths, max_context=context)
    max_ctx = lengths[-1]
    rt = str(runtime).strip().lower()
    template_kwargs: dict[str, Any] = {"enable_thinking": False}

    if rt == "gguf":
        from actuator.eval.quantized import _tool

        server_bin = _tool("llama-server", tools_dir=tools_dir)
        kv_str = str(kv_quant).strip().lower() if kv_quant is not None else None
        serving_flags = build_llama_server_argv(
            server_bin.name,
            q_path.name,
            port=0,
            context=max_ctx,
            kv_quant=kv_str,
            cpu_moe=cpu_moe,
        )
        ref_outcomes: list[dict[str, Any]] | None = None
        quant_outcomes: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(
            prefix=".actuator-longctx-", dir=out_dir, ignore_cleanup_errors=True
        ) as tmp:
            started = Path(tmp) / "tools"
            started.mkdir()
            cases: list[NeedleCase] | None = None
            if ref_path is not None and ref_path.is_file() and ref_path.suffix.lower() == ".gguf":
                if verbose:
                    print(
                        f"  long-context recall on 16-bit reference {ref_path.name} "
                        f"(llama-server -c {max_ctx:,})",
                        flush=True,
                    )
                ref_outcomes = []
                with _LlamaServerSession(
                    server_bin,
                    ref_path,
                    context=max_ctx,
                    kv_quant=None,
                    cpu_moe=None,
                    cwd=started,
                    log=log,
                ) as srv:
                    tok_fn = srv.count_tokens if srv.probe_tokenize() else None
                    cases = generate_needle_cases(
                        lengths,
                        needles_per_length=needles_per_length,
                        token_counter=tok_fn,
                        max_context=max_ctx,
                    )
                    for case in cases:
                        res = srv.chat(
                            case.messages,
                            max_tokens=_NEEDLE_MAX_TOKENS,
                            template_kwargs=template_kwargs,
                        )
                        ref_outcomes.append(
                            {
                                "passed": grade_passkey_reply(res["text"], case.passkey),
                                "prompt_tok_s": res["prompt_tok_s"],
                                "gen_tok_s": res["gen_tok_s"],
                                "end_to_end_tok_s": res["end_to_end_tok_s"],
                                "prompt_tokens": res["prompt_tokens"],
                            }
                        )

            if verbose:
                kv_note = f", -ctk/-ctv {kv_str} -fa on" if kv_str else ""
                moe_note = f", --n-cpu-moe {cpu_moe}" if cpu_moe else ""
                print(
                    f"  long-context recall on {q_path.name} "
                    f"(llama-server -c {max_ctx:,}{kv_note}{moe_note})",
                    flush=True,
                )
            with _LlamaServerSession(
                server_bin,
                q_path,
                context=max_ctx,
                kv_quant=kv_str,
                cpu_moe=cpu_moe,
                cwd=started,
                log=log,
            ) as srv:
                if cases is None:
                    tok_fn = srv.count_tokens if srv.probe_tokenize() else None
                    cases = generate_needle_cases(
                        lengths,
                        needles_per_length=needles_per_length,
                        token_counter=tok_fn,
                        max_context=max_ctx,
                    )
                for case in cases:
                    res = srv.chat(
                        case.messages,
                        max_tokens=_NEEDLE_MAX_TOKENS,
                        template_kwargs=template_kwargs,
                    )
                    quant_outcomes.append(
                        {
                            "passed": grade_passkey_reply(res["text"], case.passkey),
                            "prompt_tok_s": res["prompt_tok_s"],
                            "gen_tok_s": res["gen_tok_s"],
                            "end_to_end_tok_s": res["end_to_end_tok_s"],
                            "prompt_tokens": res["prompt_tokens"],
                        }
                    )
        assert cases is not None
        return summarize_long_context_results(
            runtime="gguf",
            kv_quant=kv_str,
            cpu_moe=cpu_moe,
            serving_flags=serving_flags,
            cases=cases,
            quant_outcomes=quant_outcomes,
            ref_outcomes=ref_outcomes,
        )

    if rt == "mlx":
        from actuator.adapters.mlx.eval import run_mlx_prompts

        kv_bits = int(kv_quant) if kv_quant is not None else None
        txt_counter, msg_counter = _build_hf_token_counter(
            (q_path, ref_path), template_kwargs=template_kwargs
        )
        cases = generate_needle_cases(
            lengths,
            needles_per_length=needles_per_length,
            token_counter=txt_counter,
            message_token_counter=msg_counter,
            max_context=max_ctx,
        )
        prompt_list = [[dict(m) for m in case.messages] for case in cases]
        ref_outcomes = None
        if ref_path is not None:
            if verbose:
                print(
                    f"  long-context recall on 16-bit MLX reference {ref_path.name} "
                    f"(lengths={','.join(str(x) for x in lengths)})",
                    flush=True,
                )
            ref_gen = run_mlx_prompts(
                ref_path,
                prompt_list,
                max_tokens=_NEEDLE_MAX_TOKENS,
                kv_bits=None,
                template_kwargs=template_kwargs,
            )
            ref_outcomes = [
                {
                    "passed": grade_passkey_reply(item["text"], case.passkey),
                    "prompt_tok_s": item.get("prompt_tps"),
                    "gen_tok_s": item.get("gen_tps"),
                    "end_to_end_tok_s": item.get("end_to_end_tok_s"),
                    "prompt_tokens": item.get("prompt_tokens"),
                }
                for case, item in zip(cases, ref_gen, strict=True)
            ]
        if verbose:
            kv_note = f" --kv-bits {kv_bits}" if kv_bits is not None else ""
            print(
                f"  long-context recall on MLX {q_path.name}{kv_note} "
                f"(lengths={','.join(str(x) for x in lengths)})",
                flush=True,
            )
        quant_gen = run_mlx_prompts(
            q_path,
            prompt_list,
            max_tokens=_NEEDLE_MAX_TOKENS,
            kv_bits=kv_bits,
            template_kwargs=template_kwargs,
        )
        quant_outcomes = [
            {
                "passed": grade_passkey_reply(item["text"], case.passkey),
                "prompt_tok_s": item.get("prompt_tps"),
                "gen_tok_s": item.get("gen_tps"),
                "end_to_end_tok_s": item.get("end_to_end_tok_s"),
                "prompt_tokens": item.get("prompt_tokens"),
            }
            for case, item in zip(cases, quant_gen, strict=True)
        ]
        mlx_flags = ["mlx_lm.stream_generate", f"--max-context={max_ctx}"]
        if kv_bits is not None:
            mlx_flags.extend(["--kv-bits", str(kv_bits)])
        return summarize_long_context_results(
            runtime="mlx",
            kv_quant=kv_bits,
            cpu_moe=None,
            serving_flags=mlx_flags,
            cases=cases,
            quant_outcomes=quant_outcomes,
            ref_outcomes=ref_outcomes,
        )

    if rt == "vllm":
        from actuator.eval.quantized import _CUTLASS_INT8, _int8_activations

        kv_str = str(kv_quant).strip().lower() if kv_quant is not None else "auto"
        txt_counter, msg_counter = _build_hf_token_counter(
            (q_path, ref_path), template_kwargs=template_kwargs
        )
        cases: list[NeedleCase] | None = (
            generate_needle_cases(
                lengths,
                needles_per_length=needles_per_length,
                token_counter=txt_counter,
                message_token_counter=msg_counter,
                max_context=max_ctx,
            )
            if (txt_counter is not None or msg_counter is not None)
            else None
        )
        disabled_kernels: tuple[str, ...] = ()
        if vllm_base_url is None and importlib.util.find_spec("torch") is not None:
            import torch

            if (
                torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] >= 10
                and _int8_activations(q_path)
            ):
                disabled_kernels = (_CUTLASS_INT8,)
        serving_flags = (
            [f"vllm-openai:{vllm_base_url}"]
            if vllm_base_url
            else build_vllm_server_argv(
                q_path.name,
                port=0,
                max_model_len=max_ctx,
                kv_quant=kv_str,
                python_exe="python",
                adapter_path=adapter_path,
                max_lora_rank=max_lora_rank,
            )
        )
        ref_outcomes = None
        quant_outcomes = []
        with tempfile.TemporaryDirectory(
            prefix=".actuator-vllm-longctx-", dir=out_dir, ignore_cleanup_errors=True
        ) as tmp:
            work = Path(tmp)
            if ref_path is not None and vllm_base_url is None:
                if verbose:
                    print(
                        f"  long-context recall on 16-bit reference {ref_path.name} "
                        f"(vLLM max_model_len={max_ctx:,})",
                        flush=True,
                    )
                ref_outcomes = []
                with _VllmServerSession(
                    ref_path,
                    max_model_len=max_ctx,
                    kv_quant="auto",
                    cwd=work,
                    log_path=(out_dir / "vllm-longctx-ref.log") if out_dir else None,
                ) as srv:
                    if cases is None:
                        srv_txt, srv_msg = srv.probe_tokenize(template_kwargs=template_kwargs)
                        cases = generate_needle_cases(
                            lengths,
                            needles_per_length=needles_per_length,
                            token_counter=srv_txt,
                            message_token_counter=srv_msg,
                            max_context=max_ctx,
                        )
                    for case in cases:
                        res = srv.chat(
                            case.messages,
                            max_tokens=_NEEDLE_MAX_TOKENS,
                            template_kwargs=template_kwargs,
                            measure_phases=True,
                        )
                        ref_outcomes.append(
                            {
                                "passed": grade_passkey_reply(res["text"], case.passkey),
                                "prompt_tok_s": res["prompt_tok_s"],
                                "gen_tok_s": res["gen_tok_s"],
                                "end_to_end_tok_s": res["end_to_end_tok_s"],
                                "prompt_tokens": res["prompt_tokens"],
                            }
                        )
            if verbose:
                kv_note = " --kv-cache-dtype fp8" if kv_str == "fp8" else ""
                print(
                    f"  long-context recall on {q_path.name} "
                    f"(vLLM max_model_len={max_ctx:,}{kv_note})",
                    flush=True,
                )
            with _VllmServerSession(
                q_path,
                max_model_len=max_ctx,
                kv_quant=kv_str,
                base_url=vllm_base_url,
                cwd=work,
                log_path=(out_dir / "vllm-longctx-quantized.log") if out_dir else None,
                disabled_kernels=disabled_kernels,
                adapter_path=adapter_path,
                max_lora_rank=max_lora_rank,
            ) as srv:
                if cases is None:
                    srv_txt, srv_msg = srv.probe_tokenize(template_kwargs=template_kwargs)
                    cases = generate_needle_cases(
                        lengths,
                        needles_per_length=needles_per_length,
                        token_counter=srv_txt,
                        message_token_counter=srv_msg,
                        max_context=max_ctx,
                    )
                for case in cases:
                    res = srv.chat(
                        case.messages,
                        max_tokens=_NEEDLE_MAX_TOKENS,
                        template_kwargs=template_kwargs,
                        measure_phases=True,
                    )
                    quant_outcomes.append(
                        {
                            "passed": grade_passkey_reply(res["text"], case.passkey),
                            "prompt_tok_s": res["prompt_tok_s"],
                            "gen_tok_s": res["gen_tok_s"],
                            "end_to_end_tok_s": res["end_to_end_tok_s"],
                            "prompt_tokens": res["prompt_tokens"],
                        }
                    )
        assert cases is not None
        return summarize_long_context_results(
            runtime="vllm",
            kv_quant=kv_str,
            cpu_moe=None,
            serving_flags=serving_flags,
            cases=cases,
            quant_outcomes=quant_outcomes,
            ref_outcomes=ref_outcomes,
        )

    if rt == "torchao":
        _precheck_torchao_kv_request(kv_quant)
        txt_counter, msg_counter = _build_hf_token_counter(
            (q_path, ref_path), template_kwargs=template_kwargs
        )
        cases = generate_needle_cases(
            lengths,
            needles_per_length=needles_per_length,
            token_counter=txt_counter,
            message_token_counter=msg_counter,
            max_context=max_ctx,
        )
        reqs = [(case.messages, _NEEDLE_MAX_TOKENS) for case in cases]
        ref_outcomes = None
        if ref_path is not None:
            ref_res, _ref_dtype = _torch_chat_runner(
                ref_path,
                runtime="torchao",
                chat_requests=reqs,
                template_kwargs=template_kwargs,
                kv_quant=None,
            )
            ref_outcomes = [
                {
                    "passed": grade_passkey_reply(item["text"], case.passkey),
                    "prompt_tok_s": item["prompt_tok_s"],
                    "gen_tok_s": item["gen_tok_s"],
                    "end_to_end_tok_s": item["end_to_end_tok_s"],
                    "prompt_tokens": item["prompt_tokens"],
                }
                for case, item in zip(cases, ref_res, strict=True)
            ]
        q_res, observed_kv_dtype = _torch_chat_runner(
            q_path,
            runtime="torchao",
            chat_requests=reqs,
            template_kwargs=template_kwargs,
            kv_quant=kv_quant,
        )
        quant_outcomes = [
            {
                "passed": grade_passkey_reply(item["text"], case.passkey),
                "prompt_tok_s": item["prompt_tok_s"],
                "gen_tok_s": item["gen_tok_s"],
                "end_to_end_tok_s": item["end_to_end_tok_s"],
                "prompt_tokens": item["prompt_tokens"],
            }
            for case, item in zip(cases, q_res, strict=True)
        ]
        return summarize_long_context_results(
            runtime="torchao",
            kv_quant=observed_kv_dtype,
            cpu_moe=None,
            serving_flags=[
                "transformers.generate",
                f"--max-context={max_ctx}",
                f"--kv-dtype={observed_kv_dtype}",
            ],
            cases=cases,
            quant_outcomes=quant_outcomes,
            ref_outcomes=ref_outcomes,
        )

    raise ActuatorRefusal(f"Unsupported runtime {runtime!r} for long-context recall.")


# ---------------------------------------------------------------------------
# Deterministic Tool-Call JSON / Schema Validity Probe
# ---------------------------------------------------------------------------

_TOOL_PROBE_SYSTEM = (
    "You are a tool-calling assistant. Reply with ONLY a single valid JSON object of the form "
    '{"name": "<tool_name>", "arguments": { ... }} matching the declared argument schema. '
    "Do not add prose outside the JSON."
)

TOOL_CALL_JSON_PROBES: tuple[dict[str, Any], ...] = (
    {
        "probe_id": "tool_json_01",
        "tool_name": "search_docs",
        "prompt": (
            'Tool: search_docs. Arguments schema: {"type":"object","required":["query","limit","include_archived"],'
            '"additionalProperties":false,"properties":{"query":{"type":"string","minLength":2},'
            '"limit":{"type":"integer","minimum":1,"maximum":20},"include_archived":{"type":"boolean"}}}.\n'
            "Request: Search engineering docs for TLS certificate rotation, returning up to 5 active entries without archived docs."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["query", "limit", "include_archived"],
            "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "minLength": 2},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "include_archived": {"type": "boolean"},
            },
        },
    },
    {
        "probe_id": "tool_json_02",
        "tool_name": "run_sql",
        "prompt": (
            'Tool: run_sql. Arguments schema: {"type":"object","required":["database","sql","read_only"],'
            '"additionalProperties":false,"properties":{"database":{"type":"string","enum":["analytics","billing","inventory"]},'
            '"sql":{"type":"string","minLength":5},"read_only":{"type":"boolean"}}}.\n'
            "Request: Run a read-only SQL query against the analytics database to count active accounts."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["database", "sql", "read_only"],
            "additionalProperties": False,
            "properties": {
                "database": {"type": "string", "enum": ["analytics", "billing", "inventory"]},
                "sql": {"type": "string", "minLength": 5},
                "read_only": {"type": "boolean"},
            },
        },
    },
    {
        "probe_id": "tool_json_03",
        "tool_name": "create_ticket",
        "prompt": (
            'Tool: create_ticket. Arguments schema: {"type":"object","required":["title","priority","labels"],'
            '"additionalProperties":false,"properties":{"title":{"type":"string","minLength":4},'
            '"priority":{"type":"string","enum":["low","medium","high","urgent"]},'
            '"labels":{"type":"array","minItems":1,"maxItems":4,"uniqueItems":true,"items":{"type":"string","minLength":2}}}}.\n'
            "Request: File a high-priority ticket titled 'Checkout timeout spikes' tagged with payments and latency."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["title", "priority", "labels"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string", "minLength": 4},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                "labels": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "uniqueItems": True,
                    "items": {"type": "string", "minLength": 2},
                },
            },
        },
    },
    {
        "probe_id": "tool_json_04",
        "tool_name": "fetch_metrics",
        "prompt": (
            'Tool: fetch_metrics. Arguments schema: {"type":"object","required":["service","window_minutes","aggregations"],'
            '"additionalProperties":false,"properties":{"service":{"type":"string","minLength":2},'
            '"window_minutes":{"type":"integer","minimum":5,"maximum":1440},'
            '"aggregations":{"type":"array","minItems":1,"uniqueItems":true,"items":{"type":"string","enum":["avg","p50","p95","p99"]}}}}.\n'
            "Request: Fetch p95 and p99 metrics for the auth-gateway service over the past 60 minutes."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["service", "window_minutes", "aggregations"],
            "additionalProperties": False,
            "properties": {
                "service": {"type": "string", "minLength": 2},
                "window_minutes": {"type": "integer", "minimum": 5, "maximum": 1440},
                "aggregations": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": ["avg", "p50", "p95", "p99"]},
                },
            },
        },
    },
    {
        "probe_id": "tool_json_05",
        "tool_name": "schedule_job",
        "prompt": (
            'Tool: schedule_job. Arguments schema: {"type":"object","required":["job_id","cron","retries","enabled"],'
            '"additionalProperties":false,"properties":{"job_id":{"type":"string","pattern":"^[a-z0-9-]+$"},'
            '"cron":{"type":"string","minLength":9},"retries":{"type":"integer","minimum":0,"maximum":5},'
            '"enabled":{"type":"boolean"}}}.\n'
            "Request: Schedule an enabled nightly job named nightly-backup at '0 2 * * *' with 3 retries."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["job_id", "cron", "retries", "enabled"],
            "additionalProperties": False,
            "properties": {
                "job_id": {"type": "string", "pattern": "^[a-z0-9-]+$"},
                "cron": {"type": "string", "minLength": 9},
                "retries": {"type": "integer", "minimum": 0, "maximum": 5},
                "enabled": {"type": "boolean"},
            },
        },
    },
    {
        "probe_id": "tool_json_06",
        "tool_name": "send_webhook",
        "prompt": (
            'Tool: send_webhook. Arguments schema: {"type":"object","required":["url","event","payload"],'
            '"additionalProperties":false,"properties":{"url":{"type":"string","pattern":"^https://"},'
            '"event":{"type":"string","minLength":3},"payload":{"type":"object","required":["id","status"],'
            '"properties":{"id":{"type":"string","minLength":1},"status":{"type":"string","enum":["ok","error"]}}}}}.\n'
            "Request: Post a build.completed webhook to https://hooks.example.org/ci with id 'run-42' and status 'ok'."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["url", "event", "payload"],
            "additionalProperties": False,
            "properties": {
                "url": {"type": "string", "pattern": "^https://"},
                "event": {"type": "string", "minLength": 3},
                "payload": {
                    "type": "object",
                    "required": ["id", "status"],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "status": {"type": "string", "enum": ["ok", "error"]},
                    },
                },
            },
        },
    },
    {
        "probe_id": "tool_json_07",
        "tool_name": "update_feature_flag",
        "prompt": (
            'Tool: update_feature_flag. Arguments schema: {"type":"object","required":["flag","rollout_pct","environments"],'
            '"additionalProperties":false,"properties":{"flag":{"type":"string","pattern":"^[a-z][a-z0-9_]*$"},'
            '"rollout_pct":{"type":"integer","minimum":0,"maximum":100},'
            '"environments":{"type":"array","minItems":1,"uniqueItems":true,"items":{"type":"string","enum":["dev","staging","prod"]}}}}.\n'
            "Request: Set feature flag fast_checkout to 25 percent in staging."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["flag", "rollout_pct", "environments"],
            "additionalProperties": False,
            "properties": {
                "flag": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "rollout_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                "environments": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": ["dev", "staging", "prod"]},
                },
            },
        },
    },
    {
        "probe_id": "tool_json_08",
        "tool_name": "read_file_range",
        "prompt": (
            'Tool: read_file_range. Arguments schema: {"type":"object","required":["path","start_line","end_line"],'
            '"additionalProperties":false,"properties":{"path":{"type":"string","minLength":1},'
            '"start_line":{"type":"integer","minimum":1},"end_line":{"type":"integer","minimum":1}}}.\n'
            "Request: Read lines 120 through 180 of src/router.py."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "probe_id": "tool_json_09",
        "tool_name": "calculate_quote",
        "prompt": (
            'Tool: calculate_quote. Arguments schema: {"type":"object","required":["currency","items"],'
            '"additionalProperties":false,"properties":{"currency":{"type":"string","pattern":"^[A-Z]{3}$"},'
            '"items":{"type":"array","minItems":1,"items":{"type":"object","required":["sku","qty","unit_price"],'
            '"additionalProperties":false,"properties":{"sku":{"type":"string","minLength":1},'
            '"qty":{"type":"integer","minimum":1},"unit_price":{"type":"number","exclusiveMinimum":0}}}}}}.\n'
            "Request: Quote 3 units of sku 'widget-alpha' at 19.50 USD."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["currency", "items"],
            "additionalProperties": False,
            "properties": {
                "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["sku", "qty", "unit_price"],
                        "additionalProperties": False,
                        "properties": {
                            "sku": {"type": "string", "minLength": 1},
                            "qty": {"type": "integer", "minimum": 1},
                            "unit_price": {"type": "number", "exclusiveMinimum": 0},
                        },
                    },
                },
            },
        },
    },
    {
        "probe_id": "tool_json_10",
        "tool_name": "deploy_release",
        "prompt": (
            'Tool: deploy_release. Arguments schema: {"type":"object","required":["service","version","canary_pct","dry_run"],'
            '"additionalProperties":false,"properties":{"service":{"type":"string","minLength":2},'
            '"version":{"type":"string","pattern":"^\\\\d+\\\\.\\\\d+\\\\.\\\\d+$"},'
            '"canary_pct":{"type":"integer","minimum":0,"maximum":100},"dry_run":{"type":"boolean"}}}.\n'
            "Request: Prepare a dry-run deployment of search-api version 2.4.1 with a 10 percent canary."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["service", "version", "canary_pct", "dry_run"],
            "additionalProperties": False,
            "properties": {
                "service": {"type": "string", "minLength": 2},
                "version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
                "canary_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                "dry_run": {"type": "boolean"},
            },
        },
    },
    {
        "probe_id": "tool_json_11",
        "tool_name": "query_calendar",
        "prompt": (
            'Tool: query_calendar. Arguments schema: {"type":"object","required":["date","attendees"],'
            '"additionalProperties":false,"properties":{"date":{"type":"string","pattern":"^\\\\d{4}-\\\\d{2}-\\\\d{2}$"},'
            '"attendees":{"type":"array","minItems":1,"uniqueItems":true,"items":{"type":"string","pattern":"@"}}}}.\n'
            "Request: Check availability on 1999-03-14 for ada@example.org and grace@example.org."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["date", "attendees"],
            "additionalProperties": False,
            "properties": {
                "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                "attendees": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {"type": "string", "pattern": "@"},
                },
            },
        },
    },
    {
        "probe_id": "tool_json_12",
        "tool_name": "kv_mutate",
        "prompt": (
            'Tool: kv_mutate. Arguments schema: {"type":"object","required":["action","key","ttl_seconds"],'
            '"additionalProperties":false,"properties":{"action":{"type":"string","enum":["get","set","delete"]},'
            '"key":{"type":"string","minLength":1},"ttl_seconds":{"type":"integer","minimum":0}}}.\n'
            "Request: Delete cache key session_token_99 with ttl_seconds set to 0."
        ),
        "arguments_schema": {
            "type": "object",
            "required": ["action", "key", "ttl_seconds"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": ["get", "set", "delete"]},
                "key": {"type": "string", "minLength": 1},
                "ttl_seconds": {"type": "integer", "minimum": 0},
            },
        },
    },
)


def _extract_tool_call_object(reply: str) -> tuple[bool, dict[str, Any] | None]:
    """Parse a JSON tool-call envelope from raw JSON, fenced JSON, or ``<tool_call>`` tags."""
    cleaned = strip_think_block(str(reply or ""))
    if cleaned is None or not cleaned:
        return False, None
    tag_match = _TOOL_CALL_TAG_RE.search(cleaned)
    if tag_match is not None:
        try:
            parsed = json.loads(tag_match.group(1))
            if isinstance(parsed, dict):
                return True, parsed
        except ValueError:
            pass
    ok, payload = extract_json_payload(cleaned, allow_fence=True)
    if ok and isinstance(payload, dict):
        return True, payload
    return False, None


def grade_tool_call_json_response(reply: str, probe: Mapping[str, Any]) -> dict[str, Any]:
    """Grade one response against a structured tool-call JSON probe.

    Returns ``{"valid_json": bool, "schema_valid": bool, "errors": list[str]}``.
    """
    valid_json, payload = _extract_tool_call_object(reply)
    if not valid_json or payload is None:
        return {"valid_json": False, "schema_valid": False, "errors": ["invalid JSON object"]}

    expected_name = str(probe["tool_name"])
    got_name = payload.get("name")
    if got_name != expected_name:
        return {
            "valid_json": True,
            "schema_valid": False,
            "errors": [f"expected tool name {expected_name!r}, got {got_name!r}"],
        }
    raw_args = payload.get("arguments")
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except ValueError:
            return {
                "valid_json": True,
                "schema_valid": False,
                "errors": ["arguments string is not valid JSON"],
            }
    if not isinstance(raw_args, dict):
        return {
            "valid_json": True,
            "schema_valid": False,
            "errors": ["arguments must be a JSON object"],
        }
    _, errors = validate_json_schema(raw_args, probe["arguments_schema"])
    return {
        "valid_json": True,
        "schema_valid": not errors,
        "errors": errors,
    }


def aggregate_paired_binary_verdict(
    ref_passed_vec: Sequence[bool | int],
    quant_passed_vec: Sequence[bool | int],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Compute exact paired McNemar 2x2 verdict counts, pass rates, delta, and p-values."""
    ref_bin = [1 if bool(v) else 0 for v in ref_passed_vec]
    quant_bin = [1 if bool(v) else 0 for v in quant_passed_vec]
    both_pass, ref_only, quant_only, both_fail = paired_counts(ref_bin, quant_bin)
    total = len(ref_bin)
    ref_passed = both_pass + ref_only
    quant_passed = both_pass + quant_only
    p_one_sided, p_two_sided = mcnemar_exact(gains=quant_only, losses=ref_only)
    ci_lo, ci_hi = paired_delta_ci(
        both_hit=both_pass,
        ref_only=ref_only,
        cand_only=quant_only,
        both_miss=both_fail,
        alpha=alpha,
    )
    return {
        "ref_passed": int(ref_passed),
        "quant_passed": int(quant_passed),
        "total": int(total),
        "ref_pass_rate": round(ref_passed / total, 6),
        "quant_pass_rate": round(quant_passed / total, 6),
        "delta": round((quant_passed - ref_passed) / total, 6),
        "p_value": float(p_two_sided),
        "p_one_sided": float(p_one_sided),
        "delta_ci": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "both_pass": int(both_pass),
        "ref_only": int(ref_only),
        "quant_only": int(quant_only),
        "both_fail": int(both_fail),
    }


def aggregate_tool_call_json_verdict(
    ref_outcomes: Sequence[Mapping[str, Any]],
    quant_outcomes: Sequence[Mapping[str, Any]],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Aggregate paired tool-call valid-JSON and schema-adherence McNemar statistics."""
    if len(ref_outcomes) != len(quant_outcomes) or not ref_outcomes:
        raise ValueError("ref_outcomes and quant_outcomes must be non-empty and equal length")
    valid_json_block = aggregate_paired_binary_verdict(
        [bool(r.get("valid_json")) for r in ref_outcomes],
        [bool(q.get("valid_json")) for q in quant_outcomes],
        alpha=alpha,
    )
    schema_block = aggregate_paired_binary_verdict(
        [bool(r.get("schema_valid")) for r in ref_outcomes],
        [bool(q.get("schema_valid")) for q in quant_outcomes],
        alpha=alpha,
    )
    return {
        "total": int(len(ref_outcomes)),
        "valid_json": valid_json_block,
        "schema_adherence": schema_block,
        "ref_valid_json_rate": valid_json_block["ref_pass_rate"],
        "quant_valid_json_rate": valid_json_block["quant_pass_rate"],
        "valid_json_p_value": valid_json_block["p_value"],
        "ref_schema_adherence_rate": schema_block["ref_pass_rate"],
        "quant_schema_adherence_rate": schema_block["quant_pass_rate"],
        "schema_adherence_p_value": schema_block["p_value"],
    }


def resolve_agent_envs(agent_envs: Sequence[str] | None = None) -> tuple[str, ...]:
    """Validate and normalize requested ``probes/envs`` names (default: ``json-schema,format-follow``)."""
    raw_list = DEFAULT_AGENT_ENVS if agent_envs is None else tuple(agent_envs)
    cleaned: list[str] = []
    for raw in raw_list:
        name = str(raw).strip().removeprefix("env:").strip().lower()
        if not name:
            continue
        # Validate immediately so unknown envs fail loudly before loading any model weights.
        load_environment(name)
        if name not in cleaned:
            cleaned.append(name)
    if not cleaned:
        raise ActuatorRefusal(
            "Pass at least one built-in environment for --agent-envs (for example json-schema,format-follow)."
        )
    return tuple(cleaned)


def _normalize_env_messages(raw: Any) -> list[dict[str, Any]]:
    """Normalize an environment's ``initial_messages`` or ``context_reset`` payload."""
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [dict(m) for m in raw if isinstance(m, Mapping)]
    return []


def _run_env_episodes_with_chat_fn(
    env: RolloutEnvironment,
    tasks: Sequence[EnvironmentTask],
    chat_fn: Callable[[Sequence[Mapping[str, Any]], int], str],
    *,
    max_tokens: int = _AGENT_MAX_TOKENS,
) -> tuple[list[bool], list[float]]:
    """Run all ``tasks`` of ``env`` (single-turn or multi-turn) through ``chat_fn``.

    Honors the full ``RolloutEnvironment`` protocol, including reset-provided
    ``state["initial_messages"]``, mid-episode ``step_res.info["context_reset"]``
    conversation replacement (used by ``context-compaction``), and
    ``step_res.info["observation_role"]``.
    """
    passed_list: list[bool] = []
    scores: list[float] = []
    for task in tasks:
        state = env.reset(task)
        try:
            if isinstance(state, Mapping) and state.get("initial_messages"):
                messages = _normalize_env_messages(state["initial_messages"])
            else:
                messages = task.to_messages()
            final_reward = 0.0
            max_turns = max(1, int(getattr(env, "max_turns", 1))) if env.multi_turn else 1
            for _turn in range(max_turns):
                reply = chat_fn(messages, max_tokens)
                messages.append({"role": "assistant", "content": reply})
                step_res = env.step(state, reply)
                final_reward = float(step_res.reward)
                if step_res.done:
                    break
                step_info = step_res.info if isinstance(step_res.info, Mapping) else {}
                ctx_reset = step_info.get("context_reset")
                if ctx_reset:
                    messages = _normalize_env_messages(ctx_reset)
                    continue
                if step_res.observation:
                    obs_role = str(step_info.get("observation_role") or "user")
                    messages.append({"role": obs_role, "content": step_res.observation})
            if not math.isfinite(final_reward):
                final_reward = 0.0
            scores.append(final_reward)
            passed_list.append(final_reward >= 1.0 - 1e-6)
        finally:
            env.close_episode(state)
    return passed_list, scores


def _run_agent_pass_via_chat_fn(
    chat_fn: Callable[[Sequence[Mapping[str, Any]], int], str],
    *,
    probes: Sequence[Mapping[str, Any]],
    loaded_envs: Sequence[tuple[str, RolloutEnvironment, Sequence[EnvironmentTask]]],
) -> tuple[list[dict[str, Any]], dict[str, tuple[list[bool], list[float]]]]:
    """Evaluate all tool-call JSON probes and all ``probes/envs`` tasks in one model pass."""
    probe_outcomes: list[dict[str, Any]] = []
    for probe in probes:
        messages = [
            {"role": "system", "content": _TOOL_PROBE_SYSTEM},
            {"role": "user", "content": str(probe["prompt"])},
        ]
        reply = chat_fn(messages, _AGENT_MAX_TOKENS)
        probe_outcomes.append(grade_tool_call_json_response(reply, probe))

    env_results: dict[str, tuple[list[bool], list[float]]] = {}
    for env_name, env, tasks in loaded_envs:
        env_results[env_name] = _run_env_episodes_with_chat_fn(
            env, tasks, chat_fn, max_tokens=_AGENT_MAX_TOKENS
        )
    return probe_outcomes, env_results


def _torch_generate_single(
    model: Any,
    tokenizer: Any,
    device: Any,
    pad_id: int | None,
    torch_mod: Any,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int,
    *,
    template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    from actuator.eval.quantized import _render_rollout_prompt

    rendered, templated = _render_rollout_prompt(
        tokenizer, messages, template_kwargs=template_kwargs
    )
    encoded = None
    input_ids = None
    attention_mask = None
    gen_out = None
    try:
        encoded = tokenizer(
            rendered, return_tensors="pt", add_special_tokens=not templated
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        prompt_len = int(input_ids.shape[1])
        with torch_mod.inference_mode():
            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_tokens),
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        new_ids = [int(t) for t in gen_out[0][prompt_len:].tolist()]
        return str(tokenizer.decode(new_ids, skip_special_tokens=True))
    finally:
        del encoded, input_ids, attention_mask, gen_out


def _run_agent_pass_torch(
    model_path: Path,
    *,
    runtime: str,
    probes: Sequence[Mapping[str, Any]],
    loaded_envs: Sequence[tuple[str, RolloutEnvironment, Sequence[EnvironmentTask]]],
    template_kwargs: Mapping[str, Any] | None = None,
    kv_quant: str | int | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[list[bool], list[float]]], str]:
    """Run one complete agent pass in Transformers, strictly freeing VRAM in ``finally:``."""
    from actuator.eval.quantized import (
        _attach_online_transforms,
        _load_hf_causal_lm,
        _model_input_device,
        _release_torch_cuda,
        _require_torch_stack,
    )

    if runtime == "torchao":
        _precheck_torchao_kv_request(kv_quant)
    _require_torch_stack(runtime, has_adapter=adapter_path is not None)
    import torch
    import transformers

    from actuator.eval.quantized import (
        _attach_inference_lora_hooks,
        _has_packed_linear_without_weight,
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_path))
    model = _load_hf_causal_lm(model_path, torch, transformers)
    adapter_handles: list[Any] = []
    adapter_tensors: list[Any] = []
    try:
        observed_dtype = _observed_model_dtype(model)
        if runtime == "torchao":
            observed_dtype = _validate_torchao_kv_quant(observed_dtype, kv_quant)
        if runtime == "vllm":
            _attach_online_transforms(model, model_path)
        if adapter_path is not None:
            if _has_packed_linear_without_weight(model):
                adapter_handles, adapter_tensors = _attach_inference_lora_hooks(
                    model, Path(adapter_path), torch
                )
            else:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
                model.eval()
        device = _model_input_device(model, torch)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
            if isinstance(pad_id, (list, tuple)) and pad_id:
                pad_id = pad_id[0]
        holder = [model]

        def _chat(messages: Sequence[Mapping[str, Any]], max_tokens: int) -> str:
            return _torch_generate_single(
                holder[0],
                tokenizer,
                device,
                pad_id,
                torch,
                messages,
                max_tokens,
                template_kwargs=template_kwargs,
            )

        try:
            probe_outcomes, env_results = _run_agent_pass_via_chat_fn(
                _chat, probes=probes, loaded_envs=loaded_envs
            )
            return probe_outcomes, env_results, observed_dtype
        finally:
            holder.clear()
    finally:
        for h in adapter_handles:
            try:
                h.remove()
            except Exception:
                pass
        adapter_handles.clear()
        adapter_tensors.clear()
        del model
        _release_torch_cuda(torch)
        gc.collect()


def evaluate_agent_verdict(
    quantized_path: str | Path,
    *,
    reference_path: str | Path,
    runtime: str,
    agent_envs: Sequence[str] | None = None,
    max_tasks_per_env: int | None = None,
    context: int = 4096,
    kv_quant: str | int | None = None,
    cpu_moe: int | None = None,
    tools_dir: Path | None = None,
    log: Path | None = None,
    vllm_base_url: str | None = None,
    adapter_path: str | Path | None = None,
    max_lora_rank: int | None = None,
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run paired Tool-Call JSON validity + ``probes/envs`` tasks sequentially on reference then quantized.

    Never loads both the 16-bit reference and the quantized model simultaneously.
    Returns a strictly JSON-serializable ``agent_verdict`` block ready for ``quantized.json``.
    """
    q_path = Path(quantized_path).expanduser().absolute()
    ref_path = Path(reference_path).expanduser().absolute()
    rt = str(runtime).strip().lower()
    env_names = resolve_agent_envs(agent_envs)
    if max_tasks_per_env is not None and (
        not isinstance(max_tasks_per_env, int)
        or isinstance(max_tasks_per_env, bool)
        or max_tasks_per_env < 1
    ):
        raise ActuatorRefusal(f"max_tasks_per_env must be a positive integer, got {max_tasks_per_env!r}.")

    loaded_envs: list[tuple[str, RolloutEnvironment, list[EnvironmentTask]]] = []
    for name in env_names:
        env = load_environment(name)
        tasks = list(env.tasks())
        if max_tasks_per_env is not None:
            tasks = tasks[:max_tasks_per_env]
        loaded_envs.append((name, env, tasks))

    probes = list(TOOL_CALL_JSON_PROBES)
    if max_tasks_per_env is not None:
        probes = probes[:max_tasks_per_env]
    template_kwargs: dict[str, Any] = {"enable_thinking": False}
    agent_ctx = max(4096, int(context))

    reported_kv_quant: str | int | None = kv_quant

    if rt == "gguf":
        from actuator.eval.quantized import _tool

        server_bin = _tool("llama-server", tools_dir=tools_dir)
        kv_str = str(kv_quant).strip().lower() if kv_quant is not None else None
        reported_kv_quant = kv_str
        if not (ref_path.is_file() and ref_path.suffix.lower() == ".gguf"):
            raise ActuatorRefusal(
                f"GGUF paired agent evaluation requires a 16-bit reference GGUF file, got {ref_path}.",
                code="compat_conflict",
            )
        with tempfile.TemporaryDirectory(
            prefix=".actuator-agent-", dir=out_dir, ignore_cleanup_errors=True
        ) as tmp:
            started = Path(tmp) / "tools"
            started.mkdir()
            if verbose:
                print(
                    f"  paired agent-env pass 1/2 (16-bit reference {ref_path.name}; "
                    f"envs={','.join(env_names)})",
                    flush=True,
                )
            with _LlamaServerSession(
                server_bin,
                ref_path,
                context=agent_ctx,
                kv_quant=None,
                cpu_moe=None,
                cwd=started,
                log=log,
            ) as srv:
                ref_probes, ref_envs = _run_agent_pass_via_chat_fn(
                    lambda msgs, mt: srv.chat(msgs, max_tokens=mt, template_kwargs=template_kwargs)["text"],
                    probes=probes,
                    loaded_envs=loaded_envs,
                )

            if verbose:
                print(
                    f"  paired agent-env pass 2/2 (quantized {q_path.name}; "
                    f"envs={','.join(env_names)})",
                    flush=True,
                )
            with _LlamaServerSession(
                server_bin,
                q_path,
                context=agent_ctx,
                kv_quant=kv_str,
                cpu_moe=cpu_moe,
                cwd=started,
                log=log,
            ) as srv:
                quant_probes, quant_envs = _run_agent_pass_via_chat_fn(
                    lambda msgs, mt: srv.chat(msgs, max_tokens=mt, template_kwargs=template_kwargs)["text"],
                    probes=probes,
                    loaded_envs=loaded_envs,
                )

    elif rt == "mlx":
        from actuator.adapters.mlx.eval import run_mlx_agent_pass

        kv_bits = int(kv_quant) if kv_quant is not None else None
        reported_kv_quant = kv_bits
        if verbose:
            print(
                f"  paired agent-env pass 1/2 (16-bit MLX reference {ref_path.name}; "
                f"envs={','.join(env_names)})",
                flush=True,
            )
        ref_probes, ref_envs = run_mlx_agent_pass(
            ref_path,
            probes=probes,
            env_names=env_names,
            max_tasks_per_env=max_tasks_per_env,
            max_tokens=_AGENT_MAX_TOKENS,
            kv_bits=None,
            template_kwargs=template_kwargs,
        )
        if verbose:
            print(
                f"  paired agent-env pass 2/2 (quantized MLX {q_path.name}; "
                f"envs={','.join(env_names)})",
                flush=True,
            )
        quant_probes, quant_envs = run_mlx_agent_pass(
            q_path,
            probes=probes,
            env_names=env_names,
            max_tasks_per_env=max_tasks_per_env,
            max_tokens=_AGENT_MAX_TOKENS,
            kv_bits=kv_bits,
            template_kwargs=template_kwargs,
        )

    elif rt == "vllm":
        has_vllm = importlib.util.find_spec("vllm") is not None
        kv_str = str(kv_quant).strip().lower() if kv_quant is not None else "auto"
        reported_kv_quant = kv_str
        use_vllm_server = has_vllm and (
            vllm_base_url is not None
            or (
                importlib.util.find_spec("torch") is not None
                and __import__("torch").cuda.is_available()
            )
        )
        if kv_str == "fp8" and not use_vllm_server:
            raise ActuatorRefusal(
                f"vLLM paired agent evaluation with --kv-quant fp8 requires vLLM on CUDA: "
                f"{install_command('vllm')}",
                code="engine_missing",
                facts={"runtime": "vllm", "kv_quant": "fp8"},
            )
        if use_vllm_server:
            from actuator.eval.quantized import _CUTLASS_INT8, _int8_activations

            disabled_kernels: tuple[str, ...] = ()
            if importlib.util.find_spec("torch") is not None:
                import torch

                if (
                    torch.cuda.is_available()
                    and torch.cuda.get_device_capability()[0] >= 10
                    and _int8_activations(q_path)
                ):
                    disabled_kernels = (_CUTLASS_INT8,)
            with tempfile.TemporaryDirectory(
                prefix=".actuator-vllm-agent-", dir=out_dir, ignore_cleanup_errors=True
            ) as tmp:
                work = Path(tmp)
                if verbose:
                    print(
                        f"  paired agent-env pass 1/2 (16-bit reference {ref_path.name} via vLLM)",
                        flush=True,
                    )
                with _VllmServerSession(
                    ref_path,
                    max_model_len=agent_ctx,
                    kv_quant="auto",
                    cwd=work,
                    log_path=(out_dir / "vllm-agent-ref.log") if out_dir else None,
                ) as srv:
                    ref_probes, ref_envs = _run_agent_pass_via_chat_fn(
                        lambda msgs, mt: srv.chat(
                            msgs, max_tokens=mt, template_kwargs=template_kwargs
                        )["text"],
                        probes=probes,
                        loaded_envs=loaded_envs,
                    )
                if verbose:
                    print(
                        f"  paired agent-env pass 2/2 (quantized {q_path.name} via vLLM)",
                        flush=True,
                    )
                with _VllmServerSession(
                    q_path,
                    max_model_len=agent_ctx,
                    kv_quant=kv_str,
                    base_url=vllm_base_url,
                    cwd=work,
                    log_path=(out_dir / "vllm-agent-quantized.log") if out_dir else None,
                    disabled_kernels=disabled_kernels,
                    adapter_path=adapter_path,
                    max_lora_rank=max_lora_rank,
                ) as srv:
                    quant_probes, quant_envs = _run_agent_pass_via_chat_fn(
                        lambda msgs, mt: srv.chat(
                            msgs, max_tokens=mt, template_kwargs=template_kwargs
                        )["text"],
                        probes=probes,
                        loaded_envs=loaded_envs,
                    )
        else:
            ref_probes, ref_envs, _ref_dtype = _run_agent_pass_torch(
                ref_path,
                runtime="vllm",
                probes=probes,
                loaded_envs=loaded_envs,
                template_kwargs=template_kwargs,
            )
            quant_probes, quant_envs, _q_dtype = _run_agent_pass_torch(
                q_path,
                runtime="vllm",
                probes=probes,
                loaded_envs=loaded_envs,
                template_kwargs=template_kwargs,
                adapter_path=adapter_path,
            )

    elif rt == "torchao":
        _precheck_torchao_kv_request(kv_quant)
        if verbose:
            print(
                f"  paired agent-env pass 1/2 (16-bit reference {ref_path.name})",
                flush=True,
            )
        ref_probes, ref_envs, _ref_dtype = _run_agent_pass_torch(
            ref_path,
            runtime="torchao",
            probes=probes,
            loaded_envs=loaded_envs,
            template_kwargs=template_kwargs,
            kv_quant=None,
        )
        if verbose:
            print(
                f"  paired agent-env pass 2/2 (quantized {q_path.name})",
                flush=True,
            )
        quant_probes, quant_envs, observed_kv_dtype = _run_agent_pass_torch(
            q_path,
            runtime="torchao",
            probes=probes,
            loaded_envs=loaded_envs,
            template_kwargs=template_kwargs,
            kv_quant=kv_quant,
        )
        reported_kv_quant = observed_kv_dtype
    else:
        raise ActuatorRefusal(f"Unsupported runtime {runtime!r} for paired agent evaluation.")

    tool_call_block = aggregate_tool_call_json_verdict(ref_probes, quant_probes)
    envs_block: dict[str, dict[str, Any]] = {}
    all_ref_bin: list[bool] = [bool(p.get("schema_valid")) for p in ref_probes]
    all_quant_bin: list[bool] = [bool(p.get("schema_valid")) for p in quant_probes]

    for env_name, env, _tasks in loaded_envs:
        r_pass, r_scores = ref_envs[env_name]
        q_pass, q_scores = quant_envs[env_name]
        stats = aggregate_paired_binary_verdict(r_pass, q_pass)
        stats["env"] = env_name
        stats["multi_turn"] = bool(env.multi_turn)
        stats["ref_mean_score"] = round(math.fsum(r_scores) / len(r_scores), 6) if r_scores else 0.0
        stats["quant_mean_score"] = round(math.fsum(q_scores) / len(q_scores), 6) if q_scores else 0.0
        envs_block[env_name] = stats
        all_ref_bin.extend(r_pass)
        all_quant_bin.extend(q_pass)

    overall_block = aggregate_paired_binary_verdict(all_ref_bin, all_quant_bin)

    return {
        "runtime": rt,
        "kv_quant": reported_kv_quant,
        "cpu_moe": cpu_moe,
        "tool_call_json": tool_call_block,
        "envs": envs_block,
        "overall": overall_block,
    }
