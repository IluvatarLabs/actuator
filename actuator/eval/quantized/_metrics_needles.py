"""Long-context passkey needle generation, token counting, grading, and recall summarization."""

from __future__ import annotations

import importlib.util
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import strip_think_block

MIN_LONG_CONTEXT_LENGTH = 512
MAX_LONG_CONTEXT_LENGTH = 262144
DEFAULT_LONG_CONTEXT_LENGTHS: tuple[int, ...] = (4096, 8192, 16384, 32768)
DEFAULT_NEEDLE_DEPTHS: tuple[float, ...] = (0.15, 0.50, 0.85)
DEFAULT_NEEDLES_PER_LENGTH = 3
_NEEDLE_MAX_TOKENS = 64
_DEFAULT_CHARS_PER_TOKEN = 3.8

_FILLER_PARAGRAPHS: tuple[str, ...] = (
    (
        "Coastal lighthouses constructed in the nineteenth century depended on stepped glass "
        "Fresnel lenses that collimated oil-lamp illumination into narrow beams visible "
        "across foggy shipping channels."
    ),
    (
        "Alpine glaciers excavate broad valleys over geological timescales by abrading "
        "granite bedrock with embedded moraine fragments carried along the basal meltwater "
        "boundary."
    ),
    (
        "Botanical conservatories preserve rare orchids and tree ferns inside "
        "climate-controlled glasshouses that balance relative humidity, diffused daylight, "
        "and mineral drainage across every season."
    ),
    (
        "Observational astronomers map faint emission nebulae by stacking calibrated "
        "narrowband exposures that isolate hydrogen-alpha and doubly ionized oxygen lines "
        "from ambient skyglow."
    ),
    (
        "Timber-frame covered bridges engineered with pegged mortise-and-tenon trusses "
        "distribute heavy rolling loads across dressed stone abutments without relying on "
        "exposed steel fasteners."
    ),
    (
        "Deep-sea hydrothermal vents sustain dense colonies of tube worms and chemosynthetic "
        "bacteria around sulfide chimneys venting superheated mineral plumes into cold "
        "abyssal basins."
    ),
    (
        "Traditional bookbinders sew folded paper gatherings onto linen tapes before "
        "rounding the text block, backing the shoulders, and casing marbled endpapers into "
        "rigid millboard covers."
    ),
    (
        "Upper-air weather balloons carry compact radiosonde instruments that transmit "
        "barometric pressure, dew-point depression, and horizontal wind-shear profiles "
        "throughout the lower stratosphere."
    ),
    (
        "Ceramicists achieve muted celadon glazes by firing iron-bearing stoneware in "
        "reduction kilns where oxygen-starved atmospheres convert ferric oxide into subtle "
        "pale green silicates."
    ),
    (
        "Migratory Arctic terns traverse hemispheres between polar summers by integrating "
        "geomagnetic inclination cues, solar azimuth angles, and prevailing oceanic wind "
        "corridors."
    ),
    (
        "Precision horologists compensate mechanical watch balance wheels for ambient "
        "temperature shifts by pairing split bimetallic rims with low-expansion nickel-alloy "
        "hairsprings."
    ),
    (
        "Intertidal salt marshes filter agricultural runoff and attenuate coastal storm "
        "surges through dense mats of cordgrass roots that trap suspended estuarine sediment."
    ),
    (
        "Renaissance cartographers engraved copper printing plates with hardened steel "
        "burins to render fine coastal hachures, compass roses, and navigational rhumb lines "
        "for sea atlases."
    ),
    (
        "Geothermal power stations circulate pressurized geothermal brine through fractured "
        "volcanic reservoirs before flashing steam into multistage condensing turbines."
    ),
    (
        "Acoustic luthiers tap-tune quartersawn spruce soundboards to align fundamental "
        "air-cavity resonances with primary top-plate vibration modes across the playable "
        "range."
    ),
    (
        "Subterranean karst caverns accumulate stalactites and flowstone curtains as mildly "
        "acidic rainwater dissolves limestone strata and redeposits crystalline calcite drop "
        "by drop."
    ),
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


def _render_rollout_prompt(
    tokenizer: Any,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    if isinstance(prompt, str):
        return prompt, False
    turns = [dict(t) for t in prompt]
    if not turns:
        return "", False
    if getattr(tokenizer, "chat_template", None) is not None and hasattr(
        tokenizer, "apply_chat_template"
    ):
        try:
            return str(
                tokenizer.apply_chat_template(
                    turns, tokenize=False, add_generation_prompt=True, **dict(template_kwargs or {})
                )
            ), True
        except TypeError:
            return str(
                tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
            ), True
    return "\n".join(
        str(m.get("content", "")) for m in turns if str(m.get("content", "")).strip()
    ), False


def resolve_long_context_lengths(
    lengths: Sequence[int] | None = None, *, max_context: int | None = None
) -> tuple[int, ...]:
    if max_context is not None and (
        not isinstance(max_context, int) or isinstance(max_context, bool) or max_context <= 0
    ):
        raise ActuatorRefusal(f"context must be a positive integer, got {max_context!r}.")
    if lengths is None:
        if max_context is not None and max_context >= DEFAULT_LONG_CONTEXT_LENGTHS[0]:
            return tuple(x for x in DEFAULT_LONG_CONTEXT_LENGTHS if x <= max_context) or (
                min(max_context, MAX_LONG_CONTEXT_LENGTH),
            )
        return DEFAULT_LONG_CONTEXT_LENGTHS
    cleaned: list[int] = []
    for raw in lengths:
        if (
            not isinstance(raw, int)
            or isinstance(raw, bool)
            or not (MIN_LONG_CONTEXT_LENGTH <= raw <= MAX_LONG_CONTEXT_LENGTH)
        ):
            raise ActuatorRefusal(
                (
                    f"long-context length {raw!r} must be an integer in ["
                    f"{MIN_LONG_CONTEXT_LENGTH}, {MAX_LONG_CONTEXT_LENGTH}]."
                )
            )
        if raw not in cleaned:
            cleaned.append(raw)
    if not cleaned:
        raise ActuatorRefusal("Pass at least one positive length for --long-context-lengths.")
    ordered = tuple(sorted(cleaned))
    if ordered[-1] > DEFAULT_LONG_CONTEXT_LENGTHS[-1] and (
        max_context is None or max_context < ordered[-1]
    ):
        raise ActuatorRefusal(
            f"Requested long-context length {ordered[-1]:,} exceeds --context {max_context}.",
            code="compat_conflict",
            facts={"requested_length": ordered[-1], "context": max_context},
        )
    return ordered


def _format_needle_user_message(haystack: str) -> str:
    return (
        "Read the following archive notes carefully and answer the single question at the "
        f"end.\n\n{haystack}\n\nQuestion: What is the 7-digit archive passkey mentioned in "
        "the notes above? Reply with only the 7-digit number."
    )


def _safe_token_count(fn: Callable[[Any], int] | None, arg: Any) -> int | None:
    if fn is None:
        return None
    try:
        val = int(fn(arg))
        return val if val > 0 else None
    except (OSError, ValueError, TypeError, RuntimeError):
        return None


def _build_hf_token_counter(
    model_paths: Sequence[Path | None], *, template_kwargs: Mapping[str, Any] | None = None
) -> tuple[Callable[[str], int] | None, Callable[[Sequence[Mapping[str, Any]]], int] | None]:
    markers = (
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "spiece.model",
    )
    for raw_p in model_paths:
        if raw_p is None:
            continue
        path = Path(raw_p)
        if (not path.is_dir()) or (not any((path / m).is_file() for m in markers)):
            continue
        if importlib.util.find_spec("transformers") is not None:
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
                return (
                    lambda text, _t=tok: len(_t.encode(text, add_special_tokens=False)),
                    lambda msgs, _t=tok, _kw=template_kwargs: len(
                        _t.encode(
                            _render_rollout_prompt(_t, msgs, template_kwargs=_kw)[0],
                            add_special_tokens=not _render_rollout_prompt(
                                _t, msgs, template_kwargs=_kw
                            )[1],
                        )
                    ),
                )
            except (OSError, ValueError, RuntimeError):
                pass
        tj = path / "tokenizer.json"
        if tj.is_file() and importlib.util.find_spec("tokenizers") is not None:
            try:
                from tokenizers import Tokenizer

                ft = Tokenizer.from_file(str(tj))
                return (
                    lambda text, _f=ft: len(_f.encode(text, add_special_tokens=False).ids)
                ), None
            except (OSError, ValueError, RuntimeError):
                pass
    return None, None


def _refine_needle_tokens(
    before: list[str],
    after: list[str],
    needle_line: str,
    depth: float,
    next_para: Callable[[], str],
    measure: Callable[[tuple[dict[str, str], ...]], int | None],
    ctx_len: int,
    target: int,
    max_allowed: int,
    avg_para: float,
) -> tuple[str, tuple[dict[str, str], ...], int | None, bool]:
    def _build() -> tuple[str, tuple[dict[str, str], ...]]:
        txt = _format_needle_user_message("\n".join([*before, needle_line, *after]))
        return txt, ({"role": "user", "content": txt},)

    user_text, messages = _build()
    actual = measure(messages)
    if actual is None:
        return user_text, messages, None, False
    tol = max(6, min(16, int(round(target * 0.005))))
    low = max(
        128,
        target - tol,
        int(math.ceil(ctx_len * 0.98))
        if max_allowed >= int(math.ceil(ctx_len * 0.98)) + 6
        else 128,
    )
    high = min(max_allowed, target + tol)
    low = min(low, max(128, high - 6))
    for _ in range(10):
        if low <= actual <= high:
            break
        prev = actual
        changed = 0
        if actual > high:
            excess = actual - target
            tot = len(before) + len(after)
            if tot > 1 and (actual - avg_para >= low or excess >= avg_para):
                rem = min(max(1, int(round(excess / avg_para))), tot - 1)
                rb = min(len(before), int(round(rem * depth)))
                ra = min(len(after), rem - rb)
                if rem - rb - ra > 0:
                    eb = min(len(before) - rb, rem - rb - ra)
                    rb, ra = rb + eb, ra + min(len(after) - ra, rem - rb - ra - eb)
                if rb > 0:
                    del before[-rb:]
                if ra > 0:
                    del after[-ra:]
                changed = rb + ra
            else:
                pool = after or before
                if pool:
                    words = pool[-1].split()
                    drop = max(1, min(len(words) - 2, int(round(excess * 0.8))))
                    if len(words) > 2:
                        pool[-1] = " ".join(words[:-drop])
                    else:
                        pool.pop()
                        changed = 1
        else:
            deficit = target - actual
            if deficit < avg_para:
                ew = next_para().split()
                snippet = " ".join(
                    ew[: max(3, min(len(ew), int(round(len(ew) * (deficit / avg_para)))))]
                )
                (before if depth >= 0.85 else after).append(snippet)
            else:
                n_add = max(1, int(round(deficit / avg_para)))
                ab = int(round(n_add * depth))
                before.extend(next_para() for _ in range(ab))
                after.extend(next_para() for _ in range(n_add - ab))
                changed = n_add
        user_text, messages = _build()
        nxt = measure(messages)
        if nxt is None:
            return user_text, messages, None, False
        if changed > 0 and nxt != prev:
            avg_para = max(8.0, abs(nxt - prev) / changed)
        actual = nxt
        if nxt == prev:
            break
    return user_text, messages, actual, True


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
    lengths = resolve_long_context_lengths(context_lengths, max_context=max_context)
    cnt = int(needles_per_length)
    if cnt <= 0:
        raise ActuatorRefusal(f"needles_per_length must be positive, got {needles_per_length!r}.")
    depths = (
        DEFAULT_NEEDLE_DEPTHS
        if cnt == 3
        else (
            (0.50,)
            if cnt == 1
            else tuple(round(0.15 + i * (0.70 / (cnt - 1)), 4) for i in range(cnt))
        )
    )
    cpt = max(2.0, float(chars_per_token))
    shell_sample = _format_needle_user_message(
        "Archive record notice: the 7-digit archive passkey is 4829103."
    )
    samples = [
        f"[Note {i + 1:05d}] {t} {_FILLER_PARAGRAPHS[(i + 5) % len(_FILLER_PARAGRAPHS)]}"
        for i, t in enumerate(_FILLER_PARAGRAPHS)
    ]

    msg_c = message_token_counter
    txt_c = token_counter
    measured_ok = False
    para_est = []
    shell_toks = None
    if msg_c is not None:
        shell_toks = _safe_token_count(msg_c, [{"role": "user", "content": shell_sample}])
        if shell_toks is not None:
            if txt_c is not None and all(_safe_token_count(txt_c, s) is not None for s in samples):
                para_est = [max(16, int(_safe_token_count(txt_c, s) or 16)) for s in samples]
                measured_ok = True
            else:
                base_oh = _safe_token_count(msg_c, [{"role": "user", "content": ""}]) or 0
                vals = [_safe_token_count(msg_c, [{"role": "user", "content": s}]) for s in samples]
                if all(v is not None for v in vals):
                    para_est = [max(16, int(v) - base_oh) for v in vals if v is not None]
                    measured_ok = True
    if (not measured_ok) and (txt_c is not None):
        shell_toks = _safe_token_count(txt_c, shell_sample)
        if shell_toks is not None:
            vals = [_safe_token_count(txt_c, s) for s in samples]
            if all(v is not None for v in vals):
                para_est = [max(16, int(v)) for v in vals if v is not None]
                measured_ok = True
    if not measured_ok:
        msg_c = None
        txt_c = None
        para_est = [max(16, int(round(len(s) / cpt))) for s in samples]
        shell_toks = max(32, int(round(len(shell_sample) / cpt)))
    assert shell_toks is not None

    measure = (
        (lambda m: _safe_token_count(msg_c, m))
        if msg_c is not None
        else (
            (lambda m: _safe_token_count(txt_c, m[-1]["content"]))
            if txt_c is not None
            else (lambda _m: None)
        )
    )
    used = set()
    cases = []
    n_tpl = len(_FILLER_PARAGRAPHS)
    avg_p = max(16.0, sum(para_est) / len(para_est))
    for ctx_len in lengths:
        if msg_c is not None:
            max_al = max(256, ctx_len - _NEEDLE_MAX_TOKENS)
            target = max(256, ctx_len - _NEEDLE_MAX_TOKENS - 4)
        elif txt_c is not None:
            max_al = max(256, ctx_len - _NEEDLE_MAX_TOKENS - 16)
            target = max(256, ctx_len - _NEEDLE_MAX_TOKENS - 24)
        else:
            target = max_al = max(256, ctx_len - max(160, _NEEDLE_MAX_TOKENS + 96))
        budget = max(128, target - shell_toks)
        for nidx, depth in enumerate(depths):
            rng = random.Random(int(seed) ^ (int(ctx_len) * 1009) ^ ((nidx + 1) * 9176))
            passkey = f"{rng.randint(1_000_000, 9_999_999)}"
            while passkey in used:
                passkey = f"{rng.randint(1_000_000, 9_999_999)}"
            used.add(passkey)
            needle_line = f"Archive record notice: the 7-digit archive passkey is {passkey}."
            note_num = [1]
            paras = []
            est = 0

            def _next_p(_rng: random.Random = rng, _nn: list[int] = note_num) -> str:
                ia = _rng.randrange(n_tpl)
                p = (
                    f"[Note {_nn[0]:05d}] {_FILLER_PARAGRAPHS[ia]} "
                    f"{_FILLER_PARAGRAPHS[(ia + 5) % n_tpl]}"
                )
                _nn[0] += 1
                return p

            while est < budget:
                ia = rng.randrange(n_tpl)
                paras.append(
                    (
                        f"[Note {note_num[0]:05d}] {_FILLER_PARAGRAPHS[ia]} "
                        f"{_FILLER_PARAGRAPHS[(ia + 5) % n_tpl]}"
                    )
                )
                est += para_est[ia] + 1
                note_num[0] += 1
            ins = min(len(paras), max(0, int(round(depth * len(paras)))))
            before = paras[:ins]
            after = paras[ins:]
            if measured_ok:
                utxt, msgs, actual, meas = _refine_needle_tokens(
                    before,
                    after,
                    needle_line,
                    depth,
                    _next_p,
                    measure,
                    int(ctx_len),
                    target,
                    max_al,
                    avg_p,
                )
            else:
                utxt = _format_needle_user_message("\n".join([*before, needle_line, *after]))
                msgs = ({"role": "user", "content": utxt},)
                actual = None
                meas = False
            cases.append(
                NeedleCase(
                    int(ctx_len),
                    float(depth),
                    nidx,
                    passkey,
                    utxt,
                    msgs,
                    int(actual) if actual is not None else int(est + shell_toks),
                    actual if meas else None,
                    meas,
                )
            )
    return cases


def grade_passkey_reply(reply: str, passkey: str) -> bool:
    if (not reply) or (not passkey):
        return False
    cleaned = strip_think_block(str(reply))
    if cleaned is None:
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
    if len(cases) != len(quant_outcomes) or (
        ref_outcomes is not None and len(ref_outcomes) != len(cases)
    ):
        raise ValueError("cases and outcomes must match in length")
    by_len: dict[int, list[int]] = {}
    for idx, c in enumerate(cases):
        by_len.setdefault(c.context_length, []).append(idx)
    rows = []
    ov_p = 0
    ov_t = 0
    ref_p = 0
    ref_t = 0
    for ctx in sorted(by_len):
        idxs = by_len[ctx]
        passed = sum(1 for i in idxs if bool(quant_outcomes[i].get("passed")))
        ptps = [
            float(v)
            for i in idxs
            if isinstance(v := quant_outcomes[i].get("prompt_tok_s"), (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
        ]
        gtps = [
            float(v)
            for i in idxs
            if isinstance(v := quant_outcomes[i].get("gen_tok_s"), (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
        ]
        etps = [
            float(v)
            for i in idxs
            if isinstance(v := quant_outcomes[i].get("end_to_end_tok_s"), (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
        ]
        obs = [
            int(v)
            for i in idxs
            if isinstance(v := quant_outcomes[i].get("prompt_tokens"), int)
            and not isinstance(v, bool)
            and v > 0
        ]
        cm = [
            int(cases[i].actual_prompt_tokens)
            for i in idxs
            if cases[i].tokens_measured
            and isinstance(cases[i].actual_prompt_tokens, int)
            and cases[i].actual_prompt_tokens > 0
        ]
        tot = len(idxs)
        ov_p = ov_p + passed
        ov_t = ov_t + tot
        act_t, meas = (
            (int(round(sum(obs) / tot)), True)
            if (len(obs) == tot and tot)
            else ((int(round(sum(cm) / tot)), True) if (len(cm) == tot and tot) else (None, False))
        )
        row: dict[str, Any] = {
            "context": int(ctx),
            "actual_prompt_tokens": act_t,
            "tokens_measured": meas,
            "passed": passed,
            "total": tot,
            "recall": round(passed / tot, 6) if tot else 0.0,
            "prompt_tok_s": round(math.fsum(ptps) / len(ptps), 3) if ptps else None,
            "gen_tok_s": round(math.fsum(gtps) / len(gtps), 3) if gtps else None,
            "end_to_end_tok_s": round(math.fsum(etps) / len(etps), 3) if etps else None,
        }
        if not meas:
            row["estimated_tokens"] = True
        if ref_outcomes is not None:
            rp = sum(1 for i in idxs if bool(ref_outcomes[i].get("passed")))
            ref_p = ref_p + rp
            ref_t = ref_t + tot
            row.update(
                {"reference_passed": rp, "reference_recall": round(rp / tot, 6) if tot else 0.0}
            )
        rows.append(row)
    summary: dict[str, Any] = {
        "runtime": str(runtime),
        "kv_quant": kv_quant,
        "cpu_moe": cpu_moe,
        "serving_flags": [str(f) for f in serving_flags],
        "lengths": rows,
        "overall_recall": round(ov_p / ov_t, 6) if ov_t else 0.0,
        "overall_passed": ov_p,
        "overall_total": ov_t,
    }
    if ref_outcomes is not None:
        summary.update(
            {
                "reference_overall_recall": round(ref_p / ref_t, 6) if ref_t else 0.0,
                "reference_overall_passed": ref_p,
            }
        )
    return summary


def _check_long_context_block(
    lc: Any, *, prefix: str = "", require_present: bool = False
) -> tuple[list[str], list[str], bool]:
    tag = f"{prefix}: " if prefix else ""
    if not isinstance(lc, Mapping):
        return (
            [],
            (
                [
                    (
                        f"{tag}long-context recall was requested but produced no "
                        "long_context_recall output"
                    )
                ]
                if require_present
                else []
            ),
            False,
        )
    if lc.get("passed") is False or lc.get("regressed") is True:
        return [f"{tag}long-context recall regressed"], [], False
    if lc.get("passed") is True and lc.get("regressed") is not True:
        return [], [], True
    if not any(k in lc for k in ("overall_recall", "overall_passed", "overall_total", "lengths")):
        return (
            [],
            (
                [
                    (
                        f"{tag}long-context recall output contains no verifiable recall "
                        "metrics (unjudged)"
                    )
                ]
                if require_present
                else []
            ),
            False,
        )
    ov_tot = int(lc.get("overall_total") or 0)
    ov_pass = int(lc.get("overall_passed") or 0)
    raw_ov = lc.get("overall_recall")
    ref_ov = lc.get("reference_overall_recall")
    ov_rec = (
        float(raw_ov)
        if isinstance(raw_ov, (int, float)) and not isinstance(raw_ov, bool)
        else (ov_pass / ov_tot if ov_tot > 0 else 0.0)
    )
    if ov_tot <= 0:
        return [], [f"{tag}long-context recall evaluated 0 needles (unjudged)"], False
    if isinstance(ref_ov, (int, float)) and not isinstance(ref_ov, bool):
        failed = (
            [f"{tag}long-context overall recall regressed ({float(ref_ov):.3f} -> {ov_rec:.3f})"]
            if ov_rec < float(ref_ov) - 1e-9
            else []
        )
        for row in lc.get("lengths") or ():
            if isinstance(row, Mapping):
                lr = row.get("recall")
                lref = row.get("reference_recall")
                if (
                    isinstance(lr, (int, float))
                    and isinstance(lref, (int, float))
                    and not isinstance(lr, bool)
                    and not isinstance(lref, bool)
                    and float(lr) < float(lref) - 1e-9
                ):
                    failed.append(
                        (
                            f"{tag}long-context recall at {row.get('context')} regressed ("
                            f"{float(lref):.3f} -> {float(lr):.3f})"
                        )
                    )
        return failed, [], not failed
    if ov_pass == 0:
        return [f"{tag}long-context recall failed completely (0/{ov_tot})"], [], False
    return (
        [],
        [
            (
                f"{tag}long-context recall ({ov_pass}/{ov_tot}, {ov_rec:.3f}) has no paired "
                "reference verdict (unjudged)"
            )
        ],
        False,
    )


def evaluate_long_context_recall_status(
    doc: Mapping[str, Any], *, require_present: bool = False
) -> tuple[list[str], list[str], bool]:
    """Inspect ``quantized.json`` (single-file or multi-candidate) for ``long_context_recall`` status."""
    entries = [e for e in (doc.get("files") or ()) if isinstance(e, Mapping)]
    top_lc = (
        doc.get("long_context_recall")
        if isinstance(doc.get("long_context_recall"), Mapping)
        else doc.get("long_context")
    )
    if len(entries) > 1 and (
        any(
            isinstance(e.get("long_context_recall") or e.get("long_context"), Mapping)
            for e in entries
        )
        or not isinstance(top_lc, Mapping)
    ):
        failed = []
        indet = []
        all_ok = True
        for e in entries:
            lc = (
                e.get("long_context_recall")
                if isinstance(e.get("long_context_recall"), Mapping)
                else e.get("long_context")
            )
            f, i, ok = _check_long_context_block(
                lc, prefix=str(e.get("file") or "<artifact>"), require_present=require_present
            )
            failed.extend(f)
            indet.extend(i)
            all_ok = all_ok and ok
        return failed, indet, all_ok and not failed and not indet
    lc = (
        top_lc
        if isinstance(top_lc, Mapping)
        else (
            entries[0].get("long_context_recall") or entries[0].get("long_context")
            if len(entries) == 1
            else None
        )
    )
    return _check_long_context_block(lc, require_present=require_present)
