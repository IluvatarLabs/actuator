"""RL-expert cartridge prompt formatting and teacher completion generation helpers.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._cartridge_contract import _same_unpinned_model_source
from actuator.adapters.specialist._common import release_torch_model
from actuator.errors import ActuatorRefusal

_TOKENIZER_INDICATOR_FILES: tuple[str, ...] = (
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "spiece.model",
)


@dataclass(frozen=True)
class _TeacherGenOpts:
    system_prompt: str | None
    enable_thinking: bool
    max_completion_tokens: int
    temperature: float
    batch_size: int
    seed: int


def _format_rl_expert_prompt(
    tokenizer: Any, row: Mapping[str, Any], *, system_prompt: str | None, enable_thinking: bool
) -> list[int]:
    if isinstance(row.get("prompt_messages"), list) and row["prompt_messages"]:
        msgs = [dict(m) for m in row["prompt_messages"]]
        if system_prompt and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": system_prompt})
    else:
        msgs = []
        sys_txt = row.get("system") or system_prompt
        if isinstance(sys_txt, str) and sys_txt.strip():
            msgs.append({"role": "system", "content": sys_txt.strip()})
        if row.get("prompt"):
            msgs.append({"role": "user", "content": str(row["prompt"])})
    if (
        msgs
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    ):
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        return [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]
    q_text = (str(row.get("prompt") or "") + "\n") if row.get("prompt") else ""
    if system_prompt and q_text:
        q_text = f"{system_prompt}\n{q_text}"
    return [int(t) for t in tokenizer.encode(q_text, add_special_tokens=False)] if q_text else []


def _has_local_tokenizer_files(directory: Path) -> bool:
    return directory.is_dir() and any(
        (directory / name).is_file() for name in _TOKENIZER_INDICATOR_FILES
    )


def _resolve_teacher_tokenizer_source(
    teacher_model_spec: str, base_model_id: str
) -> tuple[str, bool, str | None, bool]:
    teacher_path = Path(teacher_model_spec).expanduser()
    is_adapter = (
        teacher_path.is_dir()
        and (teacher_path / "adapter_config.json").is_file()
        and not (teacher_path / "config.json").is_file()
    )
    if is_adapter:
        adp_cfg = json.loads((teacher_path / "adapter_config.json").read_text(encoding="utf-8"))
        raw_base = adp_cfg.get("base_model_name_or_path")
        adapter_base = (
            str(raw_base).strip() if isinstance(raw_base, str) and raw_base.strip() else None
        )
        if not adapter_base:
            raise ActuatorRefusal(
                (
                    f"Teacher LoRA adapter at {teacher_path} is missing "
                    "`base_model_name_or_path` in adapter_config.json; refusing to guess the "
                    "student's tokenizer/backbone."
                ),
                code="contract_mismatch",
                facts={"teacher_model": teacher_model_spec},
            )
        if _has_local_tokenizer_files(teacher_path):
            return str(teacher_path), True, adapter_base, False
        base_p = Path(adapter_base).expanduser()
        if base_p.is_dir():
            if _has_local_tokenizer_files(base_p):
                return str(base_p), True, adapter_base, False
            if _same_unpinned_model_source(adapter_base, base_model_id):
                return base_model_id, True, adapter_base, False
            raise ActuatorRefusal(
                (
                    f"Teacher LoRA adapter {teacher_path} and its local base model {base_p} "
                    "both lack tokenizer files, and the adapter base does not match the "
                    f"student model ({base_model_id!r}). Add tokenizer files to the teacher "
                    "checkpoint or adapter."
                ),
                code="contract_mismatch",
                facts={"teacher_model": teacher_model_spec, "adapter_base": adapter_base},
            )
        return adapter_base, True, adapter_base, False
    if teacher_path.is_dir():
        if _has_local_tokenizer_files(teacher_path):
            return str(teacher_path), False, None, False
        if _same_unpinned_model_source(str(teacher_path), base_model_id):
            return base_model_id, False, None, False
        raise ActuatorRefusal(
            (
                f"Local teacher checkpoint {teacher_path} is missing tokenizer files "
                "(tokenizer.json / tokenizer_config.json / vocab files). Refusing to fall "
                f"back to student tokenizer ({base_model_id!r}); save or copy the teacher's "
                "matching tokenizer files into the teacher checkpoint directory."
            ),
            code="contract_mismatch",
            facts={"teacher_model": teacher_model_spec, "student_model": base_model_id},
        )
    return str(teacher_model_spec), False, None, False


def _write_teacher_completions_cache(cache_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for item in rows:
            doc = {
                "prompt": item.get("prompt", ""),
                "completion": item.get("target", ""),
                "split_key": item.get("split_key", ""),
                **({"system": item["system"]} if item.get("system") else {}),
                **(
                    {"prompt_messages": item["prompt_messages"]}
                    if item.get("prompt_messages")
                    else {}
                ),
            }
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")


def _generate_teacher_completions(
    teacher_model_spec: str,
    base_model_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    run_dir: Path,
    opts: _TeacherGenOpts,
    write_cache: bool = True,
) -> list[dict[str, Any]]:
    """Generate RL teacher completions from a teacher checkpoint or LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(opts.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    )
    tok_src, is_adapter, adapter_base_src, _ = _resolve_teacher_tokenizer_source(
        teacher_model_spec, base_model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_adapter:
        from peft import PeftModel

        base_m = AutoModelForCausalLM.from_pretrained(
            adapter_base_src or base_model_id, torch_dtype=dtype
        )
        teacher = PeftModel.from_pretrained(
            base_m, str(Path(teacher_model_spec).expanduser())
        ).merge_and_unload()
    else:
        teacher = AutoModelForCausalLM.from_pretrained(teacher_model_spec, torch_dtype=dtype)

    t_vocab = getattr(getattr(teacher, "config", None), "vocab_size", None)
    tok_vocab = (
        len(tokenizer) if hasattr(tokenizer, "__len__") else getattr(tokenizer, "vocab_size", None)
    )
    if (
        isinstance(t_vocab, int)
        and isinstance(tok_vocab, int)
        and t_vocab > 0
        and tok_vocab > t_vocab
    ):
        release_torch_model(teacher)
        raise ActuatorRefusal(
            (
                f"Teacher tokenizer vocab size ({tok_vocab}, from {tok_src!r}) exceeds "
                f"teacher model vocab_size ({t_vocab}, {teacher_model_spec!r}). Provide a "
                "teacher checkpoint/adapter with matching tokenizer files."
            ),
            code="contract_mismatch",
            facts={
                "teacher_model": teacher_model_spec,
                "tokenizer_source": tok_src,
                "tokenizer_vocab_size": tok_vocab,
                "teacher_vocab_size": t_vocab,
            },
        )
    teacher.to(device).eval()

    out_rows: list[dict[str, Any]] = []
    gen_bs = max(1, int(opts.batch_size))
    do_sample = float(opts.temperature) > 1e-6
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    with torch.no_grad():
        for start in range(0, len(rows), gen_bs):
            chunk = rows[start : start + gen_bs]
            p_lists = [
                _format_rl_expert_prompt(
                    tokenizer,
                    r,
                    system_prompt=opts.system_prompt,
                    enable_thinking=opts.enable_thinking,
                )
                for r in chunk
            ]
            max_p = max(len(ids) for ids in p_lists)
            input_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
            for i, ids in enumerate(p_lists):
                if ids:
                    input_ids[i, max_p - len(ids) :] = torch.tensor(
                        ids, dtype=torch.long, device=device
                    )
                    attn_mask[i, max_p - len(ids) :] = 1
            gkw: dict[str, Any] = {
                "max_new_tokens": int(opts.max_completion_tokens),
                "do_sample": do_sample,
                "pad_token_id": pad_id,
            }
            if do_sample:
                gkw["temperature"] = float(opts.temperature)
            gen = teacher.generate(input_ids=input_ids, attention_mask=attn_mask, **gkw)
            for i, row in enumerate(chunk):
                out_rows.append(
                    {
                        **dict(row),
                        "target": tokenizer.decode(
                            gen[i, max_p:], skip_special_tokens=True
                        ).strip(),
                    }
                )

    release_torch_model(teacher)
    if write_cache:
        _write_teacher_completions_cache(Path(run_dir) / "teacher_completions.jsonl", out_rows)
    return out_rows


def _fill_missing_teacher_targets(
    norm_rows: Sequence[Mapping[str, Any]],
    *,
    teacher_model: str | None,
    base_model_id: str,
    run_dir: Path,
    opts: _TeacherGenOpts,
    cache_filename: str = "teacher_completions.jsonl",
    generator: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Generate completions ONLY for rows missing targets and merge back by exact row position."""
    merged = [dict(r) for r in norm_rows]
    missing_idx = [i for i, r in enumerate(merged) if not str(r.get("target") or "").strip()]
    if not missing_idx:
        return merged
    if not teacher_model:
        raise ActuatorRefusal(
            (
                "RL-expert cartridge rows must include teacher completions or set "
                "transform.cartridge.teacher_model to generate completions."
            )
        )
    gen_fn = generator or _generate_teacher_completions
    generated = gen_fn(
        str(teacher_model),
        base_model_id,
        [merged[i] for i in missing_idx],
        run_dir=run_dir,
        opts=opts,
        write_cache=False,
    )
    for pos, gen_row in zip(missing_idx, generated, strict=True):
        merged[pos] = {**merged[pos], "target": str(gen_row.get("target") or "").strip()}
    _write_teacher_completions_cache(Path(run_dir) / cache_filename, merged)
    empty_idx = [i for i, r in enumerate(merged) if not str(r.get("target") or "").strip()]
    if empty_idx:
        sample_keys = [str(merged[i].get("split_key") or i) for i in empty_idx[:5]]
        raise ActuatorRefusal(
            f"Teacher model produced empty completion(s) for {len(empty_idx)} of {len(merged)} row(s) "
            f"(indices={empty_idx[:10]}, keys={sample_keys}). Refusing to silently drop empty rows from training or held-out evaluation.",
            code="empty_teacher_completion",
            facts={
                "empty_count": len(empty_idx),
                "total_rows": len(merged),
                "empty_indices": empty_idx[:25],
                "empty_split_keys": sample_keys,
            },
        )
    return merged
