"""GGUF export preflight, converter/tool resolution, option validation, calibration, and MoE pruning."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators import _quantize_source as _qs
from actuator.errors import ActuatorRefusal

GGUF_UNQUANTIZED = ("f16", "bf16", "f32")
GGUF_DIRECT = "f16"
PROBE_CHUNKS = 4
_TAIL = 30
_NOMINAL_BITS = re.compile(r"^i?q(\d+)")


def _converter(converter: str | None, *, tools: Path | None = None) -> tuple[list[str], str, str]:
    if converter is None:
        root = tools if tools is not None else _qs._tools()
        script = root / "convert" / "convert_hf_to_gguf.py"
        if not script.is_file():
            install, remedies = _qs._installer()
            raise ActuatorRefusal(
                (
                    "nothing was exported: llama.cpp's GGUF converter is not installed "
                    f"beside this Actuator (looked in {root}). {install}; or give your own "
                    "with --converter."
                ),
                code="export_tools_missing",
                facts=_qs.tools_facts("convert_hf_to_gguf.py", root),
                remedies=remedies,
            )
        return [sys.executable, "-B", str(script)], f"{sys.executable} {script}", ""
    needs = (
        f"A .py converter runs under this Python ({sys.executable}) and needs its "
        "requirements installed there."
    )
    path = Path(converter)
    if path.is_file():
        command = [sys.executable, str(path)] if path.suffix == ".py" else [str(path)]
    else:
        command = shlex.split(converter)
        if not command or shutil.which(command[0]) is None:
            raise ActuatorRefusal(
                (
                    f"--converter {converter} is neither a file nor a command whose program "
                    f"exists. {needs}"
                )
            )
    return command, converter, needs


def _tokenizer_size(model_dir: Path) -> int | None:
    try:
        spec = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        size = len(spec["model"]["vocab"])
        for added in spec.get("added_tokens", []):
            size = max(size, added["id"] + 1)
        return size
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _has_chat_template(model_dir: Path) -> bool:
    if (model_dir / "chat_template.jinja").is_file():
        return True
    return bool(_qs._read_json_dict(model_dir / "tokenizer_config.json").get("chat_template"))


def _gguf_share(kind: str) -> float:
    if kind in GGUF_UNQUANTIZED:
        return 2.0 if kind == "f32" else 1.0
    m = _NOMINAL_BITS.match(kind)
    return (int(m.group(1)) + 1.5) / 16 if m else 1.0


def _preflight(
    model_dir: Path,
    out: Path,
    types: Sequence[str],
    direct: bool,
    *,
    dynamic: bool = False,
    max_kld: bool = False,
) -> None:
    vocab = _qs._read_json_dict(model_dir / "config.json").get("vocab_size")
    tokens = _tokenizer_size(model_dir)
    if isinstance(vocab, int) and tokens and tokens > vocab:
        raise ActuatorRefusal(
            (
                f"The model's tokenizer has {tokens} tokens, but its config.json gives the "
                f"model room for {vocab}, so llama.cpp cannot convert it. Resize embeddings "
                "and save again. Nothing was exported."
            )
        )
    if not _has_chat_template(model_dir):
        print(
            (
                f"  warning: {model_dir} has no chat template, so Ollama and LM Studio will "
                "frame your chats with a default one."
            ),
            file=sys.stderr,
        )
    weights = sum(
        p.stat().st_size
        for p in model_dir.iterdir()
        if p.suffix in (".safetensors", ".bin") and p.is_file()
    )
    if direct:
        need = weights
    elif dynamic:
        from actuator.actuators import dynamic_gguf

        peak = max(
            [
                _gguf_share("q6_k"),
                *(_gguf_share(t.base_type) for t in dynamic_gguf.DYNAMIC_TIERS),
                *(
                    _gguf_share(rt)
                    for t in dynamic_gguf.DYNAMIC_TIERS
                    for rt in t.role_types.values()
                ),
            ]
        )
        need = weights + (2.0 if max_kld else 1.0) * weights * min(1.0, peak)
    else:
        need = weights + sum(weights * _gguf_share(kind) for kind in types)
    disk = next(p for p in (out, *out.parents) if p.exists())
    free = shutil.disk_usage(disk).free
    if free < need:
        raise ActuatorRefusal(
            (
                f"{disk} has {free / 1e9:.1f} GB free, and this export needs about "
                f"{need / 1e9:.1f} GB while it converts. Free some space, or give an --out on "
                "a disk with more room. Nothing was exported."
            )
        )


def _show_tail(log: Path) -> None:
    tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-_TAIL:]
    print("\n".join([*tail, f"(the whole output is in {log})"]), file=sys.stderr)


def _start(line: Sequence[str], log: Path | None, cwd: Path | None = None) -> None:
    if log is None:
        subprocess.run(list(line), check=True, cwd=cwd)
        return
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"$ {shlex.join(line)}\n")
        stream.flush()
        done = subprocess.run(
            list(line), stdout=stream, stderr=subprocess.STDOUT, check=False, cwd=cwd
        )
    if done.returncode != 0:
        _show_tail(log)
        raise subprocess.CalledProcessError(done.returncode, list(line))


def _needs_no_mtp(model_dir: Path) -> bool:
    if _qs._read_json_dict(model_dir / "config.json").get("model_type") not in _qs._MTP_FAMILY:
        return False
    from huggingface_hub import get_local_safetensors_metadata
    from huggingface_hub.errors import NotASafetensorsRepoError

    try:
        names = get_local_safetensors_metadata(model_dir).weight_map
    except (NotASafetensorsRepoError, OSError, ValueError):
        return False
    return not any(n.startswith(("mtp.", "model.mtp.")) for n in names)


def _strip_zero_qwen35_output_biases(gguf_path: Path) -> int:
    from actuator.compress import _gguf_io as gio

    hdr = gio.read_gguf_header(gguf_path)
    if gio.kv_get(hdr, "general.architecture") != "qwen35":
        return 0
    targets = [
        t for t in hdr.tensors if t.name.startswith("blk.") and t.name.endswith(".attn_output.bias")
    ]
    if not targets:
        return 0
    with gguf_path.open("rb") as fh:
        for tensor in targets:
            count = math.prod(int(d) for d in tensor.dims) if tensor.dims else 0
            fh.seek(hdr.tensor_abs_offset(tensor))
            raw = fh.read(tensor.nbytes)
            if len(raw) != tensor.nbytes:
                raise ActuatorRefusal(
                    f"Truncated tensor {tensor.name!r} while inspecting {gguf_path}.",
                    code="runtime_failed",
                    facts={"tensor": tensor.name, "path": str(gguf_path)},
                )
            if tensor.ggml_type == 0:
                vals = struct.unpack(f"<{count}f", raw)
            elif tensor.ggml_type == 1:
                vals = struct.unpack(f"<{count}e", raw)
            elif tensor.ggml_type == 30:
                vals = tuple(
                    struct.unpack("<f", struct.pack("<I", u << 16))[0]
                    for u in struct.unpack(f"<{count}H", raw)
                )
            else:
                raise ActuatorRefusal(
                    (
                        f"Cannot export {gguf_path} to llama.cpp qwen35 GGUF: unexpected type "
                        f"{tensor.type_name!r} for {tensor.name!r}."
                    ),
                    code="compat_conflict",
                    facts={"tensor": tensor.name, "type": tensor.type_name},
                )
            has_nf = any(not math.isfinite(v) for v in vals)
            max_abs = None if has_nf else max((abs(v) for v in vals), default=0.0)
            if has_nf or (max_abs is not None and max_abs > 1e-6):
                detail = (
                    "non-finite values" if has_nf else f"non-zero values (max |x| = {max_abs:.3e})"
                )
                raise ActuatorRefusal(
                    (
                        f"Cannot export {gguf_path} to llama.cpp qwen35 GGUF: {tensor.name!r} "
                        f"has {detail}, and llama.cpp's qwen35 loader does not support "
                        "attn_output.bias."
                    ),
                    code="compat_conflict",
                    facts={"tensor": tensor.name, "max_abs": max_abs},
                )
    drop = {t.name for t in targets}
    kept = [
        (
            t.name,
            t.dims,
            t.ggml_type,
            gio.TensorSliceSource(
                path=gguf_path, abs_offset=hdr.tensor_abs_offset(t), nbytes=t.nbytes
            ),
        )
        for t in hdr.tensors
        if t.name not in drop
    ]
    gio.write_gguf_atomic(
        gguf_path,
        version=hdr.version,
        kv_entries=hdr.kv_entries,
        tensors=kept,
        alignment=hdr.alignment,
    )
    return len(drop)


def _model_traits_from_dir(model_dir: Path) -> dict[str, Any]:
    if _qs.is_adapter(model_dir):
        return {}
    config = _qs._read_json_dict(model_dir / "config.json")
    if not config:
        return {}
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    traits: dict[str, Any] = {"is_moe": False}
    arch = text_cfg.get("model_type") or config.get("model_type")
    if isinstance(arch, str) and arch.strip():
        traits["arch"] = arch.strip().lower()
    for key in ("num_local_experts", "num_experts", "n_routed_experts"):
        raw = text_cfg.get(key) if text_cfg.get(key) is not None else config.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool):
            traits["expert_count"], traits["is_moe"] = raw, raw > 0
            break
    for key in ("num_experts_per_tok", "num_experts_per_token", "top_k_experts"):
        raw = text_cfg.get(key) if text_cfg.get(key) is not None else config.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool):
            traits["expert_used_count"] = raw
            break
    ple = text_cfg.get("ple_ngram_size") or config.get("ple_ngram_size")
    if isinstance(ple, int) and not isinstance(ple, bool) and ple > 0:
        traits["ple_ngram_size"], traits["has_hashed_ple"] = ple, True
    return traits


def _parse_trim_vocab_spec(trim_vocab: str | int | None) -> str | int | None:
    if trim_vocab is None:
        return None
    if isinstance(trim_vocab, bool):
        raise ActuatorRefusal("--trim-vocab must be 'auto' or a positive integer.")
    if isinstance(trim_vocab, int):
        if trim_vocab <= 0:
            raise ActuatorRefusal(f"--trim-vocab must be positive, got {trim_vocab}.")
        return trim_vocab
    text = str(trim_vocab).strip().lower()
    if text == "auto":
        return "auto"
    if text.isdigit() and int(text) > 0:
        return int(text)
    raise ActuatorRefusal(
        f"--trim-vocab {trim_vocab!r} must be 'auto' or a positive integer (e.g. 32768)."
    )


def _validate_gguf_options(
    model: Path, types: Sequence[str], *, has_imatrix: bool, opts: Mapping[str, Any]
) -> tuple[Any, Any | None]:
    from actuator.actuators import _calibration, dynamic_gguf
    from actuator.recipes import compat, hardware

    alloc_mode = str(opts.get("alloc_mode", "imatrix")).strip().lower()
    if alloc_mode not in ("imatrix", "kl-surrogate"):
        raise ActuatorRefusal(
            f"Unsupported --alloc-mode {alloc_mode!r}; choose 'imatrix' or 'kl-surrogate'."
        )
    cal_norm = str(opts.get("calibration_mode", "full")).strip().lower()
    allowed_cal = (*_calibration.CALIBRATION_MODES, "assistant-only")
    if cal_norm not in allowed_cal:
        raise ActuatorRefusal(
            (
                f"unknown calibration mode {cal_norm!r}; choose one of "
                f"{', '.join(allowed_cal)}. Nothing was exported."
            )
        )
    if not (0.0 <= float(opts.get("calibration_mix", 0.3)) <= 1.0):
        raise ActuatorRefusal(
            f"--calibration-mix must be between 0.0 and 1.0, got {opts.get('calibration_mix')}."
        )
    ctx = int(opts.get("context_length", 4096))
    if ctx <= 0:
        raise ActuatorRefusal(f"--context must be positive, got {ctx}.")
    eff_kv = str(opts.get("kv_quant") or "f16").strip().lower()
    if eff_kv not in dynamic_gguf.KV_QUANT_BYTES:
        raise ActuatorRefusal(
            (
                f"Unsupported --kv-quant {opts.get('kv_quant')!r}; choose one of "
                f"{', '.join(sorted(dynamic_gguf.KV_QUANT_BYTES))}."
            )
        )
    allocation = opts.get("allocation")
    target_vram = opts.get("target_vram")
    max_kld = opts.get("max_kld")
    if allocation is not None and (target_vram is not None or max_kld is not None):
        raise ActuatorRefusal("--allocation cannot be combined with --target-vram or --max-kld.")
    if target_vram is not None:
        dynamic_gguf.parse_byte_size(target_vram)
    if max_kld is not None and (
        isinstance(max_kld, bool) or not isinstance(max_kld, (int, float)) or max_kld <= 0.0
    ):
        raise ActuatorRefusal(f"--max-kld must be a positive number, got {max_kld!r}.")
    loaded_mask = dynamic_gguf.load_allocation_mask(allocation) if allocation is not None else None
    report = compat.validate_export_compatibility(
        format="gguf",
        model_traits=_model_traits_from_dir(model),
        quant_types=types,
        target_vram=target_vram,
        max_kld=max_kld,
        imatrix=has_imatrix,
        prune_experts=opts.get("prune_experts"),
        trim_vocab=_parse_trim_vocab_spec(opts.get("trim_vocab")),
        allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
        host_kind=hardware.detect().kind,
    )
    report.raise_if_blocked()
    return report, loaded_mask


def _gguf_tool_needs(
    types: Sequence[str],
    *,
    dynamic: bool = False,
    imatrix: bool = False,
    masked_imatrix: bool = False,
    has_imatrix_file: bool = False,
    force_quantize: bool = False,
) -> tuple[bool, bool, bool]:
    any_imatrix = bool(imatrix or masked_imatrix or has_imatrix_file)
    direct = (
        (not dynamic) and (not force_quantize) and list(types) == [GGUF_DIRECT] and not any_imatrix
    )
    return direct, not direct, bool(imatrix) and not masked_imatrix and not has_imatrix_file


_GGUF_READY_OPTS = frozenset(
    {
        "converter",
        "imatrix",
        "masked_imatrix",
        "has_imatrix_file",
        "dynamic",
        "verbose",
        "target_vram",
        "max_kld",
        "alloc_mode",
        "allocation",
        "calibration_mode",
        "calibration_mix",
        "context",
        "context_length",
        "kv_quant",
        "prune_experts",
        "trim_vocab",
        "allow_unverified",
        "allow_custom_runtime",
    }
)


def gguf_ready(model: str | Path, types: Sequence[str], **options: Any) -> None:
    bad = sorted(set(options) - _GGUF_READY_OPTS)
    if bad:
        raise TypeError(f"gguf_ready() got unexpected keyword argument(s): {', '.join(bad)}")
    model_path = Path(model)
    _qs._refuse_unconvertible(model_path)
    ctx = (
        options.get("context")
        if options.get("context") is not None
        else (options.get("context_length") if options.get("context_length") is not None else 4096)
    )
    opts = {**options, "context_length": int(ctx)}
    if (
        any(
            opts.get(k) is not None
            for k in ("target_vram", "max_kld", "allocation", "prune_experts", "trim_vocab")
        )
        or opts.get("alloc_mode", "imatrix") != "imatrix"
        or opts.get("calibration_mode", "full") != "full"
        or opts.get("allow_custom_runtime")
    ):
        _validate_gguf_options(
            model_path,
            types,
            has_imatrix=bool(
                opts.get("imatrix") or opts.get("masked_imatrix") or opts.get("has_imatrix_file")
            ),
            opts=opts,
        )
    force_q = any(
        opts.get(k) is not None
        for k in ("target_vram", "max_kld", "allocation", "prune_experts", "trim_vocab")
    )
    need_ppl = (
        opts.get("max_kld") is not None
        or opts.get("target_vram") is not None
        or (opts.get("prune_experts") is not None and not opts.get("allow_unverified"))
    )
    gguf_tools(
        types,
        converter=opts.get("converter"),
        imatrix=bool(opts.get("imatrix")),
        masked_imatrix=bool(opts.get("masked_imatrix")),
        has_imatrix_file=bool(opts.get("has_imatrix_file")),
        dynamic=bool(
            opts.get("dynamic")
            or opts.get("target_vram") is not None
            or opts.get("max_kld") is not None
        ),
        verbose=bool(opts.get("verbose", True)),
        force_quantize=force_q,
        need_perplexity=need_ppl,
    )


def gguf_tools(
    types: Sequence[str],
    *,
    converter: str | None = None,
    imatrix: bool = False,
    masked_imatrix: bool = False,
    has_imatrix_file: bool = False,
    dynamic: bool = False,
    verbose: bool = True,
    force_quantize: bool = False,
    need_perplexity: bool = False,
) -> tuple[Path, Path, Path, tuple[list[str], str, str]]:
    _direct, need_q, need_im = _gguf_tool_needs(
        types,
        dynamic=dynamic,
        imatrix=imatrix,
        masked_imatrix=masked_imatrix,
        has_imatrix_file=has_imatrix_file,
        force_quantize=force_quantize,
    )
    said: list[str] = []

    def say(line: str) -> None:
        if verbose:
            print(line, flush=True)
        elif not said:
            said.append(line)
            print("Downloading the export tools (only the first time) ...", flush=True)

    tools = _qs._tools()
    if converter is None or need_q or need_im or need_perplexity:
        from actuator.actuators._gguf_tools import ensure_tools

        try:
            fetched = ensure_tools(
                need_converter=converter is None,
                need_quantize=need_q or need_perplexity,
                need_imatrix=need_im,
                say=say,
            )
            if (fetched) is not None:
                tools = fetched
        except OSError as exc:
            raise ActuatorRefusal(
                (
                    "nothing was exported: llama.cpp's GGUF export tools could not be "
                    f"downloaded ({exc})."
                ),
                code="export_tools_missing",
                facts={**_qs.tools_facts("llama.cpp", tools), "error": str(exc)},
                remedies=(),
            ) from exc
    exe = ".exe" if os.name == "nt" else ""
    quantize = tools / "bin" / f"llama-quantize{exe}"
    matrix = tools / "bin" / f"llama-imatrix{exe}"
    command, converter_name, needs = _converter(converter, tools=tools)
    for needed, binary, label, hint in (
        (need_q, quantize, "llama-quantize", "pass --quant f16, without --imatrix"),
        (need_im, matrix, "llama-imatrix", "leave out --imatrix"),
    ):
        if needed and not binary.is_file():
            install, remedies = _qs._installer()
            raise ActuatorRefusal(
                (
                    f"nothing was exported: needs llama.cpp's {label} (looked for {binary}). "
                    f"{install}; or {hint}."
                ),
                code="export_tools_missing",
                facts=_qs.tools_facts(label, binary),
                remedies=remedies,
            )
    return tools, quantize, matrix, (command, converter_name, needs)


def _resolve_run_train_rows(judge_run: Path | None) -> Path | None:
    if judge_run is None:
        return None
    if (judge_run / "receipt.json").is_file():
        return _qs.training_rows(judge_run)
    split_train = judge_run / "data" / "train.jsonl"
    return split_train if split_train.is_file() else None


def _prepare_gguf_calibration(
    model: Path, cal_norm: str, opts: Mapping[str, Any]
) -> tuple[Sequence[str] | None, str | Path | None]:
    from actuator.actuators import _calibration

    if opts.get("imatrix_path") is not None:
        return None, None
    judge_run = opts.get("judge_run")
    cal_data = opts.get("calibration_data")
    calibration = opts.get("calibration")
    cal_mix = float(opts.get("calibration_mix", 0.3))
    if cal_norm == "assistant-masked":
        src = cal_data or _resolve_run_train_rows(judge_run)
        if src is None:
            raise ActuatorRefusal(
                (
                    "--calibration-mode assistant-masked needs --calibration-data FILE (or a "
                    "run's local training rows). Nothing was exported."
                ),
                code="calibration_data_missing",
                facts={"calibration_mode": cal_norm},
                remedies=({"choose": "data"},),
            )
        return None, src
    if cal_norm == "assistant-only":
        raw_rows: Sequence[Any] = calibration if calibration is not None else ()
        if calibration is None:
            src_rows = (
                Path(cal_data).expanduser()
                if (cal_data is not None and Path(cal_data).expanduser().is_file())
                else _resolve_run_train_rows(judge_run)
            )
            if src_rows is not None:
                from actuator.data.rows import validate as validate_rows

                raw_rows = list(validate_rows(src_rows).rows[: _qs.CALIBRATION_ROWS])
        return _calibration.prepare_calibration_rows(
            raw_rows, mode="assistant-only", mix_ratio=cal_mix
        ), None
    if calibration is not None:
        return (
            list(calibration)
            if all(isinstance(x, str) for x in calibration)
            else _calibration.prepare_calibration_rows(calibration, mode="full", mix_ratio=0.0)
        ), None
    if cal_data is not None:
        chat_f = (
            _qs.trained_as_chat(judge_run, cal_data)
            if (judge_run is not None and (judge_run / "receipt.json").is_file())
            else None
        )
        return _calibration.prepare_calibration_texts(
            cal_data, model_dir=model, mode=cal_norm, mix=cal_mix, chat=chat_f
        ).texts, None
    if cal_norm == "assistant-dense":
        raise ActuatorRefusal(
            (
                "--calibration-mode assistant-dense requires --calibration-data FILE. "
                "Nothing was exported."
            ),
            code="calibration_data_missing",
            facts={"calibration_mode": cal_norm},
            remedies=({"choose": "data"},),
        )
    return None, None


def _load_trim_texts(
    model: Path,
    run_dir: Path | None,
    prepared: Sequence[str] | None,
    *,
    calibration_data: str | Path | None,
    cal_norm: str,
    cal_mix: float,
) -> list[str]:
    from actuator.actuators import _calibration

    if prepared:
        return list(prepared)
    cand_run = (
        run_dir
        if run_dir is not None
        else (model.parent if (model.parent / "receipt.json").is_file() else None)
    )
    rows_file = (
        Path(calibration_data).expanduser()
        if (calibration_data is not None and Path(calibration_data).expanduser().is_file())
        else _resolve_run_train_rows(cand_run)
    )
    if rows_file is not None:
        if cal_norm == "assistant-only":
            from actuator.data.rows import validate as validate_rows

            texts = _calibration.prepare_calibration_rows(
                list(validate_rows(rows_file).rows[: _qs.CALIBRATION_ROWS]),
                mode="assistant-only",
                mix_ratio=cal_mix,
            )
            if texts:
                return texts
        else:
            try:
                texts = _qs.calibration_texts(
                    model,
                    rows_file,
                    chat=_qs.trained_as_chat(cand_run, rows_file)
                    if cand_run is not None
                    else False,
                )
                if texts:
                    return texts
            except (ImportError, OSError, ValueError):
                texts = _calibration.read_corpus_texts(rows_file, max_rows=_qs.CALIBRATION_ROWS)
                if texts:
                    return texts
    return list(_calibration.DEFAULT_GENERAL_CALIBRATION_TEXTS)


def _prune_experts_stage(
    unpruned_base: Path,
    matrix: Path | None,
    staging: Path,
    tools: Path,
    log: Path | None,
    say: Callable[[str, str], None],
    opts: Mapping[str, Any],
) -> tuple[Path, Path | None, dict[str, Any]]:
    from actuator.compress import structural_judge
    from actuator.compress.moe_prune import prune_moe_experts

    keep_exp = int(opts["prune_experts"])
    pruned_base = staging / "16-bit-pruned.gguf"
    pruned_matrix = staging / "imatrix-pruned.gguf" if matrix is not None else None
    say(
        f"  pruning MoE experts to {keep_exp} per layer (moe_prune)",
        f"Pruning MoE experts to {keep_exp} per layer ...",
    )
    res = prune_moe_experts(
        unpruned_base,
        pruned_base,
        keep_experts=keep_exp,
        imatrix_src=matrix,
        imatrix_dst=pruned_matrix,
    )
    info: dict[str, Any] = {
        "requested_keep_experts": keep_exp,
        "original_expert_count": int(res.original_expert_count),
        "kept_expert_counts": {str(k): int(v) for k, v in sorted(res.kept_expert_counts.items())},
        "imatrix_guided": matrix is not None,
        "src_bytes": int(res.src_bytes),
        "dst_bytes": int(res.dst_bytes),
    }
    if opts.get("allow_unverified"):
        info["structural_verdict"] = {
            "state": "unverified",
            "max_kld": None,
            "wreck_kld": structural_judge.WRECK_KLD,
            "measured": None,
            "summary": "Structural cut judge bypassed via --allow-unverified.",
        }
        return pruned_base, pruned_matrix, info
    measured = structural_judge.measure_cut(
        unpruned_base,
        pruned_base,
        structural_judge.default_judge_text(),
        work_dir=staging,
        log=log or (staging / "prune-judge.log"),
        say=(lambda ln: print(f"  {ln}", file=sys.stderr, flush=True)) if log is None else None,
        tools_dir=tools,
    )
    max_kld = opts.get("max_kld")
    cut_max = (
        min(float(max_kld), structural_judge.WRECK_KLD)
        if max_kld is not None
        else structural_judge.OK_KLD
    )
    state = structural_judge.classify_cut(measured, max_kld=cut_max)
    info["structural_verdict"] = {
        "state": state,
        "max_kld": cut_max,
        "wreck_kld": structural_judge.WRECK_KLD,
        "measured": measured,
        "summary": structural_judge.describe_cut(measured),
    }
    if state == "wrecked" or (max_kld is not None and state != "ok"):
        raise structural_judge.refuse_cut(
            measured, state=state, max_kld=cut_max, has_imatrix=matrix is not None
        )
    if state == "damaged":
        print(
            (
                "  warning: MoE expert pruning measurably changed the model ("
                f"{structural_judge.describe_cut(measured)})."
            ),
            file=sys.stderr,
        )
    return pruned_base, pruned_matrix, info


def _validate_max_kld_prereqs(
    max_kld: float, *, no_judge: bool, eval_data: str | Path | None, judge_run: Path | None
) -> None:
    if no_judge:
        raise ActuatorRefusal(
            (
                "--max-kld measures KL divergence against the 16-bit model and cannot be "
                "combined with --no-judge. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"max_kld": max_kld, "no_judge": True},
        )
    if eval_data is not None:
        if not Path(eval_data).expanduser().is_file():
            raise ActuatorRefusal(
                f"--max-kld evaluation data file not found at {eval_data}. Nothing was exported.",
                code="eval_data_missing",
                facts={"eval_data": str(eval_data)},
            )
        return
    if judge_run is not None:
        from actuator.audit.receipt import read_receipt
        from actuator.eval import heldout

        try:
            dataset = (
                read_receipt(judge_run)["run"].get("dataset")
                if (judge_run / "receipt.json").is_file()
                else (
                    str(judge_run / "data" / "train.jsonl")
                    if (judge_run / "data" / "train.jsonl").is_file()
                    else None
                )
            )
            has_unseen = heldout.unseen(dataset) is not None
        except (OSError, ValueError, KeyError, ActuatorRefusal):
            has_unseen = False
        if has_unseen:
            return
    raise ActuatorRefusal(
        (
            "--max-kld requires unseen evaluation rows to measure KL divergence: pass "
            "--eval-data FILE, or export a training run with a held-out split. Nothing was "
            "exported."
        ),
        code="eval_data_missing",
        facts={"max_kld": max_kld},
        remedies=({"choose": "data"},),
    )
