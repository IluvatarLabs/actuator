"""GGUF export: convert, then quantize plainly, by a dynamic plan or by a saved one, with an optional
importance matrix, expert pruning and vocabulary trimming, and a divergence judge at the end."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from actuator.actuators import _calibration, _quantize_source as _qs, dynamic_gguf as _dg
from actuator.actuators._calibration import Calibration
from actuator.actuators._gguf_tools import (
    _MANIFEST,
    ensure_tools,
    locate_tools,
    program,
    tools_refusal,
)
from actuator.actuators.export import ExportArtifact, ExportRefused, export_gguf
from actuator.compress import (
    _gguf_io as _gio,
    moe_prune,
    structural_judge as _sj,
    vocab_trim,
)
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import index_safetensors_dir
from actuator.recipes import hardware
from actuator.recipes.contracts import GGUF_DROPS_OUTPUT, GGUF_UNQUANTIZED_KV, CompatFinding, refuse
from actuator.recipes.registry import GGUF_KV_DTYPES
from actuator.recipes.schema.fields import Share, Text, Whole, checked, option
from actuator.recipes.schema.options import NUMERIC, File, coded, one_of
from actuator.recipes.traits import _QWEN_HYBRID_TYPES, ENCODER_CONFIG_KEYS, PROCESSOR_FILES

GGUF_TYPES: tuple[str, ...] = tuple(_dg._SIZE_RULES["gguf_types"])
GGUF_DEFAULT = "q4_k_m"
GGUF_DIRECT = "f16"
GGUF_UNQUANTIZED = ("f16", "bf16", "f32")
EXPORT_LOG = ".export.log"
PROBE_CHUNKS = 4
_IMATRIX_CHUNKS = 32
_CHUNK_CHARS = 512 * 6
_BITS = re.compile(r"^i?q(\d+)")
MMPROJ_ARCHITECTURES: frozenset[str] = frozenset(_MANIFEST.get("mmproj_architectures") or ())


def supports_mmproj(model: Any, converter: str | None = None) -> bool:
    """Whether llama.cpp's converter supports ``--mmproj`` for ``model``."""
    if converter:
        return True
    archs = (
        _qs._jdict(Path(model) / "config.json").get("architectures")
        if isinstance(model, (str, Path))
        else getattr(model, "architectures", None)
    )
    return bool(MMPROJ_ARCHITECTURES.intersection(str(a).lower() for a in archs or ()))


def folder_supports_mmproj(folder: Path, converter: str | None = None) -> bool:
    """Whether ``folder`` itself holds a multimodal encoder and processor config for ``--mmproj``."""
    if not supports_mmproj(folder, converter):
        return False
    cfg = _qs._jdict(folder / "config.json")
    has_encoder = any(cfg.get(k) for k in ENCODER_CONFIG_KEYS)
    has_proc = any((folder / name).is_file() for name in PROCESSOR_FILES)
    return bool(has_encoder and has_proc)


def with_auto_mmproj(traits: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """Mark multimodal export eligible for VLMs; actual ``mmproj`` is decided from the merged folder."""
    out = dict(options)
    if (
        getattr(traits, "has_processor", False)
        and not (out.get("text_only") or out.get("trim_vocab"))
        and (out.get("mmproj") or supports_mmproj(traits, out.get("converter")))
    ):
        out["multimodal_export"] = True
    return out


def _byte_size(value: Any) -> None:
    _dg.parse_byte_size(value)


def _uniform(value: Any) -> None:
    if isinstance(value, (list, tuple)):
        raise ValueError("llama.cpp and Ollama read one number of experts for all layers")


KvType = coded(one_of(*GGUF_KV_DTYPES) | None, "kv_quant_unsupported_runtime")
_Uniform = coded(Annotated[Any, checked(_uniform)], "moe_prune_non_uniform")


@dataclass
class GgufOptions:
    """Every option ``gguf`` and ``gguf_ready`` take; an unknown one is a TypeError."""

    converter: Annotated[Text | None, option("Your own llama.cpp converter.")] = None
    target_vram: Annotated[
        Any, checked(_byte_size), option("Size the file may have, such as `8GB`.")
    ] = None
    max_kld: Annotated[
        Annotated[float, Field(gt=0, strict=True)] | None, option("How far its answers may move.")
    ] = None
    alloc_mode: Annotated[
        one_of("imatrix", "kl-surrogate"), option("How bits are dealt to layers.")
    ] = "imatrix"
    allocation: Annotated[File, option("File with the bits of each layer.")] = None
    calibration_mode: Annotated[Calibration, option("Which words of the rows count.")] = "full"
    calibration_mix: Annotated[Share, option("Share of your rows beside general text.")] = 0.3
    context: Annotated[Whole | None, option("Context length the file must fit with.")] = None
    kv_quant: Annotated[KvType, option("Type of the cache.")] = None
    kv_quant_v: Annotated[KvType, option("Type of its values, where it is another.")] = None
    cpu_moe: Annotated[Any, option("Expert layers that stay in main memory.")] = None
    prune_experts: Annotated[_Uniform, option("Experts to keep in each layer.")] = None
    trim_vocab: Annotated[
        one_of("auto") | Annotated[int, NUMERIC, Field(gt=0, strict=True)] | None,
        option("Words to keep: `auto`, or how many."),
    ] = None
    text_only: Annotated[bool, option("Leave out pictures.")] = False
    mmproj: Annotated[bool, option("Also export multimodal vision projector (--mmproj).")] = False
    allow_unverified: Annotated[bool, option("Write types without a check.")] = False
    allow_custom_runtime: Annotated[bool, option("Allow a file that needs its own llama.cpp.")] = (
        False
    )
    calibration_data: Any = None
    leave_out: frozenset[str] | None = None
    chat: bool | None = None
    imatrix_path: Annotated[File, option("A measurement of weights you have already.")] = None
    eval_data: Any = None
    system: str | None = None
    judge_run: Path | None = None
    log: Path | None = None
    making: str | None = None
    no_nextn: Annotated[bool, option("Leave out built-in draft heads.")] = False
    mtp: Annotated[bool, option("Keep built-in draft heads.")] = False
    no_judge: Annotated[bool, option("Leave out the comparison with the original.")] = False
    skip_final_judge: bool = False
    verbose: bool = False

    def __post_init__(self) -> None:
        self.alloc_mode = str(self.alloc_mode).strip().lower()
        self.calibration_mode = str(self.calibration_mode).strip().lower()
        self.text_only = self.text_only or self.trim_vocab is not None

    @property
    def dynamic(self) -> bool:
        return self.target_vram is not None or self.max_kld is not None

    @property
    def own_matrix(self) -> bool:
        masked = self.calibration_data is not None and self.calibration_mode == "assistant-masked"
        return self.imatrix_path is not None or masked

    @property
    def weighs(self) -> bool:
        return self.own_matrix or self.calibration_data is not None

    @property
    def restructures(self) -> bool:
        return self.dynamic or any(
            x is not None for x in (self.allocation, self.prune_experts, self.trim_vocab)
        )

    @property
    def needs_perplexity(self) -> bool:
        return self.dynamic or (self.prune_experts is not None and not self.allow_unverified)


def _start(line: Sequence[str], log: Path | None, cwd: Path | None = None) -> None:
    if log is None:
        subprocess.run(list(line), check=True, cwd=cwd)
        return
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"$ {shlex.join(line)}\n")
        fh.flush()
        done = subprocess.run(list(line), stdout=fh, stderr=subprocess.STDOUT, check=False, cwd=cwd)
    if done.returncode != 0:
        tail = log.read_text("utf-8", "replace").splitlines()[-30:]
        print("\n".join([*tail, f"(full log: {log})"]), file=sys.stderr)
        raise subprocess.CalledProcessError(done.returncode, list(line))


@dataclass(frozen=True)
class GgufTools:
    root: Path
    quantize: Path
    imatrix: Path
    converter: list[str]
    converter_name: str
    converter_needs: str = ""


def _tool_missing(path: Path) -> ActuatorRefusal:
    return tools_refusal(
        f"nothing was exported: needs {path.name} ({path}).", path.name, path, then=""
    )


def _converter(given: str | None, root: Path) -> tuple[list[str], str, str]:
    if given is None:
        script = root / "convert" / "convert_hf_to_gguf.py"
        if not script.is_file():
            raise _tool_missing(script)
        return [sys.executable, "-B", str(script)], f"{sys.executable} {script}", ""
    needs = f"A .py converter runs under {sys.executable}."
    file = Path(given)
    if file.is_file():
        return ([sys.executable] if file.suffix == ".py" else []) + [str(file)], given, needs
    command = shlex.split(given)
    if not command or shutil.which(command[0]) is None:
        raise ActuatorRefusal(f"--converter {given} is not a file or executable. {needs}")
    return command, given, needs


def gguf_tools(
    types: Sequence[str],
    *,
    converter: str | None = None,
    imatrix: bool = False,
    own_matrix: bool = False,
    verbose: bool = True,
    force_quantize: bool = False,
    need_perplexity: bool = False,
) -> GgufTools:
    """Find or fetch the tools a set of types needs."""
    needs_matrix = imatrix and not own_matrix
    needs_quantize = force_quantize or own_matrix or imatrix or list(types) != [GGUF_DIRECT]
    announced = False

    def say(line: str) -> None:
        nonlocal announced
        if verbose or not announced:
            print(line if verbose else "Downloading export tools ...", flush=True)
        announced = True

    progs = (["llama-quantize"] if needs_quantize else []) + (
        ["llama-imatrix"] if needs_matrix else []
    )
    needs = (
        (["convert"] if converter is None else [])
        + progs
        + (["llama-perplexity"] if need_perplexity else [])
    )
    root = locate_tools()
    if needs:
        try:
            root = ensure_tools(*needs, say=say) or root
        except OSError as exc:
            why = f"nothing was exported: tools download failed ({exc})."
            raise ActuatorRefusal(why, code="export_tools_missing") from exc
    command = _converter(converter, root)
    for name in progs:
        if not program(root, name).is_file():
            raise _tool_missing(program(root, name))
    q_bin = program(root, "llama-quantize")
    i_bin = program(root, "llama-imatrix")
    return GgufTools(root, q_bin, i_bin, *command)


def _needs_no_mtp(model_dir: Path) -> bool:
    if _qs._jdict(model_dir / "config.json").get("model_type") not in _QWEN_HYBRID_TYPES:
        return False
    names = index_safetensors_dir(model_dir) if model_dir.is_dir() else {}
    return bool(names) and not any(n.startswith(("mtp.", "model.mtp.")) for n in names)


def _strip_zero_qwen35_output_biases(gguf_path: Path) -> int:
    import numpy as np

    hdr = _gio.read_gguf_header(gguf_path)
    if _gio.kv_get(hdr, "general.architecture") != "qwen35":
        return 0
    drop = {t.name for t in hdr.tensors if re.fullmatch(r"blk\..+\.attn_output\.bias", t.name)}
    for tensor in (t for t in hdr.tensors if t.name in drop):
        if not np.all(np.abs(_gio.as_floats(hdr.array(tensor))) <= 1e-6):
            raise ActuatorRefusal(
                f"Non-zero/non-finite {tensor.name!r} unsupported by qwen35.",
                code="compat_conflict",
            )
    if drop:
        _gio.rewrite_gguf(hdr, gguf_path, drop=drop)
    return len(drop)


def _mmproj_problem(model: Any, o: GgufOptions, *, check_arch: bool = True) -> CompatFinding | None:
    if o.mmproj and (o.text_only or o.trim_vocab):
        why = (
            "`mmproj` exports the vision encoder, which conflicts with `text_only` or `trim_vocab`."
        )
        return refuse(
            "mmproj_with_text_only", why, "Remove `mmproj`, or remove `text_only` / `trim_vocab`."
        )
    if o.mmproj and check_arch and not supports_mmproj(model, o.converter):
        why = f"llama.cpp's converter does not support `--mmproj` for {getattr(model, 'source', model)}."
        return refuse(
            "mmproj_unsupported_model",
            why,
            "Pass `--text-only` (or `text_only: true`) to export text weights only.",
        )
    if o.mmproj and isinstance(model, (str, Path)) and not o.converter:
        folder = Path(model)
        if not any((folder / name).is_file() for name in PROCESSOR_FILES):
            why = f"{folder} has no processor config file required for `--mmproj`."
            return refuse(
                "mmproj_missing_processor",
                why,
                "Pass `--text-only` (or `text_only: true`) to export text weights only.",
            )
    return None


def problems(step: Any) -> Iterator[CompatFinding]:
    """What llama.cpp cannot write of a model, or cannot run with a quantized answer cache."""
    o = step.options
    model = step.model
    untied = step.after("rotate") and GGUF_DROPS_OUTPUT & {*model.architectures}
    if (model.gguf_drops_output or untied) and not o.converter:
        why = (
            "llama.cpp leaves out the separate output layer that this kind of model has"
            f"{' after a rotation' if untied else ''}, so its answers would be wrong."
        )
        fix = f"Export with `format: vllm`{' or leave `rotate` out' if untied else ''}."
        yield refuse("gguf_drops_output", why, fix)
    cache = o.kv_quant_v or o.kv_quant
    if cache and cache not in GGUF_UNQUANTIZED_KV and (model.head_dim or 0) % 32:
        why = (
            f"llama.cpp packs the answer cache in blocks of 32 numbers, which the {model.head_dim} "
            f"of this model's heads do not fill (`kv_quant: {cache}`)."
        )
        yield refuse("gguf_vcache_head_dim", why, "Set `kv_quant: f16`.")
    mm_err = _mmproj_problem(model, o, check_arch=bool(model.config_loaded))
    if mm_err is not None:
        yield mm_err
    yield from moe_prune.problems(step)


def _parse_trim_spec(spec: Any) -> str | int | None:
    if spec is None:
        return None
    text = "" if isinstance(spec, bool) else str(spec).strip().lower()
    if text != "auto" and not (text.isdigit() and int(text) > 0):
        raise ActuatorRefusal(f"--trim-vocab must be 'auto' or a positive integer, got {spec!r}.")
    return "auto" if text == "auto" else int(text)


def _tools(types: Sequence[str], o: GgufOptions, *, verbose: bool | None = None) -> GgufTools:
    return gguf_tools(
        types,
        converter=o.converter,
        imatrix=o.weighs and not o.own_matrix,
        own_matrix=o.own_matrix,
        verbose=o.verbose if verbose is None else verbose,
        force_quantize=o.restructures,
        need_perplexity=o.needs_perplexity,
    )


def gguf_ready(types: Sequence[str], **options: Any) -> None:
    _tools(types, GgufOptions(**options))


def _check_disk_and_vocab(model: Path, out: Path, share: float) -> None:
    vocab = _qs._jdict(model / "config.json").get("vocab_size")
    tok = _qs._jdict(model / "tokenizer.json")
    if isinstance(vocab, int) and tok:
        known = len((tok.get("model") or {}).get("vocab") or ())
        tokens = max([known, *(int(t["id"]) + 1 for t in tok.get("added_tokens") or ())])
        if tokens > vocab:
            raise ActuatorRefusal(f"Tokenizer has {tokens} tokens > vocab_size={vocab}.")
    need = share * sum(
        p.stat().st_size
        for p in model.iterdir()
        if p.suffix in (".safetensors", ".bin") and p.is_file()
    )
    disk = next(p for p in (out, *out.parents) if p.exists())
    if shutil.disk_usage(disk).free < need:
        raise ActuatorRefusal(f"{disk} needs ~{need / 1e9:.1f} GB free. Nothing was exported.")


def _share(kind: str) -> float:
    bits = _BITS.match(kind)
    return (int(bits[1]) + 1.5) / 16 if bits else (2.0 if kind == "f32" else 1.0)


class _GgufExport:
    """One ``gguf`` call: checks and tools first, then conversion, quantization and judging."""

    keep_ids: Any = None
    trim_result: Any = None
    allocation: dict[str, Any] | None = None
    pruned: dict[str, Any] | None = None
    trial: Path | None = None

    def __init__(self, model: Path, out: Path, types: Sequence[str], o: GgufOptions) -> None:
        self.model = model
        self.out = out
        self.types = list(types)
        self.o = o
        if o.no_nextn and o.mtp:
            raise ActuatorRefusal("--no-nextn and --mtp cannot both be set.")
        mm_err = _mmproj_problem(model, o)
        if mm_err is not None:
            raise ActuatorRefusal(f"{mm_err.message} {mm_err.remedy}".strip(), code=mm_err.code)
        place = Path(os.path.abspath(out))
        default_log = None if o.verbose else place.with_name(f"{place.name}{EXPORT_LOG}")
        self.log = o.log if o.log is not None else default_log
        if o.max_kld is not None:
            self._check_kld_data()
        self.named = o.calibration_data if o.leave_out is None else None
        rows = self.named or _calibration.run_training_rows(o.judge_run)
        _calibration.assert_disjoint_files(rows, o.eval_data)
        if self.named is not None and o.eval_data is None and not o.no_judge:
            _calibration.judged_texts(o.judge_run, self.named)
        self.given_matrix = Path(o.imatrix_path).expanduser() if o.imatrix_path else None
        if self.given_matrix is not None and not self.given_matrix.is_file():
            raise ActuatorRefusal(
                f"Importance matrix not found at {self.given_matrix}.",
                code="calibration_data_missing",
            )
        if self.given_matrix is not None:
            self.calibration: list[str] | None = None
            self.masked_rows: Path | None = None
        else:
            self.calibration, self.masked_rows = _calibration.select_calibration(
                o.calibration_data,
                model_dir=model,
                mode=o.calibration_mode,
                mix=float(o.calibration_mix),
                chat=o.chat,
                leave_out=o.leave_out or (),
            )
        self.plan = _dg.load_allocation_mask(o.allocation) if o.allocation else None
        self.trim = _parse_trim_spec(o.trim_vocab)
        self.direct = self.types == [GGUF_DIRECT] and not (o.weighs or o.restructures)
        planned = o.dynamic or self.plan is not None
        built = 2.5 if o.max_kld is not None else 1.75
        share = 1.0 if self.direct else (built if planned else 1.0 + sum(map(_share, self.types)))
        _check_disk_and_vocab(model, out, share)
        self.tools = _tools(types, o, verbose=self.log is None)
        self.heads = ["--mtp"] if o.mtp else (["--no-nextn"] if o.no_nextn else [])
        cfg = _qs._jdict(model / "config.json")
        if self.heads and not {**cfg, **(cfg.get("text_config") or {})}.get(
            "num_nextn_predict_layers"
        ):
            raise ActuatorRefusal(f"{self.heads[0]} is not supported for {model}.")
        self.single = planned or len(self.types) == 1
        self.written: list[tuple[str, ExportArtifact, Path | None]] = []
        self.cpu_moe = o.cpu_moe if isinstance(o.cpu_moe, int) else None

    def _check_kld_data(self) -> None:
        from actuator.eval import heldout

        given = self.o.eval_data
        if given is not None and not Path(given).expanduser().is_file():
            raise ActuatorRefusal(
                f"--max-kld eval file not found: {given}.", code="eval_data_missing"
            )
        rows = _calibration.run_training_rows(self.o.judge_run)
        if given is None and (rows is None or heldout.unseen(str(rows)) is None):
            raise ActuatorRefusal(
                "--max-kld requires --eval-data FILE or a held-out split.", code="eval_data_missing"
            )

    def say(self, detail: str, plain: str) -> None:
        print(plain if self.log else f"  {detail}", flush=True)

    def run(self) -> list[tuple[str, ExportArtifact, Path | None]]:
        if self.o.making is not None:
            print(self.o.making, flush=True)
        made = not self.out.exists()
        self.out.mkdir(parents=True, exist_ok=True)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.log.write_text("", encoding="utf-8")
        try:
            if self.direct:
                self._publish(GGUF_DIRECT, lambda path: self._convert(path, GGUF_DIRECT))
            else:
                self._staged()
            if self.o.mmproj:
                self.say(
                    f"converting {self.model} vision projector (--mmproj)",
                    "Exporting vision projector (mmproj) ...",
                )
                base_cmd = [*self.tools.converter, str(self.model), "--mmproj", "--outtype", "f16"]
                self._publish(
                    "mmproj",
                    lambda path: _start([*base_cmd, "--outfile", str(path)], self.log),
                    tensor_types={"*": "f16"},
                )
        except ExportRefused as exc:
            raise ActuatorRefusal(f"{self._names() or 'nothing was exported'}: {exc}") from exc
        except subprocess.CalledProcessError as exc:
            hints = {
                self.tools.quantize.name: " (try --imatrix)",
                self.tools.imatrix.name: " (needs >=1024 tokens)",
            }
            prog = Path(str(exc.cmd[0])).name
            if prog in hints:
                msg = f"{Path(prog).stem} exited {exc.returncode}{hints[prog]}."
            else:
                named = f"converter {self.tools.converter_name} exited {exc.returncode}."
                msg = f"{named} {self.tools.converter_needs}".rstrip()
            raise ActuatorRefusal(msg) from exc
        finally:
            if made and not any(self.out.iterdir()):
                self.out.rmdir()
        return self.written

    def _names(self) -> str:
        return ", ".join(Path(a.path).name for _, a, _ in self.written)

    def _publish(
        self, kind: str, make: Callable[[Path], None], tensor_types: dict[str, str] | None = None
    ) -> None:
        is_mmproj = kind == "mmproj"
        exporter = (
            f"{self.tools.converter_name} --mmproj" if is_mmproj else self.tools.converter_name
        )
        if not self.direct and not is_mmproj:
            src = "assistant-masked" if self.masked_rows else self.tools.imatrix
            exporter = (
                f"{exporter}; {self.tools.quantize}{f' --imatrix ({src})' if self.matrix else ''}"
            )
        name = "model.gguf" if self.single and not is_mmproj else f"model-{kind}.gguf"
        art = export_gguf(
            self.out / name, make, tensor_types=tensor_types or {"*": kind}, exporter=exporter
        )
        modelfile = None
        if not is_mmproj:
            modelfile = self.out / ("Modelfile" if self.single else f"Modelfile-{kind}")
            system = f'SYSTEM """{self.o.system}"""\n' if self.o.system else ""
            modelfile.write_text(f"FROM ./{name}\n{system}", encoding="utf-8")
        self.written.append((kind, art, modelfile))
        if not is_mmproj and self.trim_result is not None:
            vocab_trim.write_vocab_trim_meta(
                Path(art.path), self.trim, self.trim_result, self.keep_ids
            )

    def _convert(self, path: Path, outtype: str) -> None:
        self.say(
            f"converting {self.model} to GGUF ({self.tools.converter_name})",
            "Converting to GGUF ...",
        )
        headless = self.o.converter is None and not self.o.mtp and _needs_no_mtp(self.model)
        flags = [*self.heads, *(["--no-mtp"] if headless else [])]
        _start(
            [
                *self.tools.converter,
                str(self.model),
                "--outfile",
                str(path),
                "--outtype",
                outtype,
                *flags,
            ],
            self.log,
        )
        _strip_zero_qwen35_output_biases(path)

    def _staged(self) -> None:
        with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=self.out) as work:
            self.stage = Path(work).absolute()
            self.base = self.unpruned = self.stage / "16-bit.gguf"
            self._convert(self.base, "auto")
            self.matrix = self._build_imatrix()
            if self.o.prune_experts is not None:
                self._prune()
            if self.plan is not None:
                self._check_plan_matches()
                self.allocation = self.plan.as_dict()
                self._publish_plan(self.plan)
            elif self.o.dynamic:
                self._plan_dynamic()
            else:
                for kind in self.types:
                    self.say(f"quantizing to {kind}", f"Shrinking to {kind} ...")
                    self._publish(kind, lambda path, kind=kind: self._quantize(kind, path))
            self._judge()

    def _build_imatrix(self) -> Path | None:
        matrix = self.stage / "imatrix.gguf"
        if self.given_matrix is not None:
            shutil.copy2(self.given_matrix, matrix)
        elif self.masked_rows is not None:
            from actuator.actuators._imatrix import write_masked_imatrix

            write_masked_imatrix(
                self.model,
                self.masked_rows,
                matrix,
                base=_gio.read_gguf_header(self.base),
                tools=self.tools.root,
                chat=self.o.chat,
                leave_out=self.o.leave_out or (),
            )
        elif self.calibration is not None:
            text = self.stage / "calibration.txt"
            text.write_text("\n".join(self.calibration), encoding="utf-8")
            cmd = [
                str(self.tools.imatrix),
                "-m",
                str(self.base),
                "-f",
                text.name,
                "-o",
                matrix.name,
                "--chunks",
                str(_IMATRIX_CHUNKS),
                "--parse-special",
                *(["--nextn"] if self.o.mtp else []),
            ]
            _start(cmd, self.log, self.stage)
        else:
            return None
        return matrix

    def _prune(self) -> None:
        o = self.o
        keep = int(o.prune_experts)
        weighed = self.matrix is not None
        self.say(f"pruning MoE experts to {keep}/layer", f"Pruning MoE experts to {keep}/layer ...")
        cut = moe_prune.prune_moe_experts(
            self.unpruned,
            self.stage / "16-bit-pruned.gguf",
            keep_experts=keep,
            imatrix_src=self.matrix,
            imatrix_dst=self.stage / "imatrix-pruned.gguf" if weighed else None,
        )
        self.base = cut.dst_gguf
        self.matrix = cut.imatrix_dst
        verdict = _sj.judge_cut(
            self.unpruned,
            self.base,
            None if o.allow_unverified else _sj.judge_text(),
            max_kld=_sj.OK_KLD if o.max_kld is None else min(float(o.max_kld), _sj.WRECK_KLD),
            work_dir=self.stage,
            log=self.log or self.stage / "prune-judge.log",
            quiet=self.log is not None,
            tools_dir=self.tools.root,
        )
        self.pruned = {
            "requested_keep_experts": keep,
            "original_expert_count": cut.original_expert_count,
            "kept_expert_counts": {str(k): n for k, n in sorted(cut.kept_expert_counts.items())},
            "imatrix_guided": weighed,
            "src_bytes": cut.src_bytes,
            "dst_bytes": cut.dst_bytes,
            "structural_verdict": verdict,
        }
        state = verdict["state"]
        if state == "wrecked" or (o.max_kld is not None and state == "damaged"):
            raise _sj.refuse_cut(verdict, has_imatrix=weighed)
        if state == "damaged":
            print(f"  warning: MoE pruning changed model ({verdict['summary']}).", file=sys.stderr)

    def _run_quantize(
        self, kind: str, dst: Path, overrides: Mapping[str, str] | None = None
    ) -> None:
        matrix = ["--imatrix", self.matrix.name] if self.matrix else []
        flags = [*matrix, *_dg.tensor_type_flags(overrides or {}, self.stage)]
        _start(
            [str(self.tools.quantize), *flags, str(self.base), str(dst), kind.upper()],
            self.log,
            self.stage,
        )

    def _quantize(
        self,
        kind: str,
        dst: Path,
        overrides: Mapping[str, str] | None = None,
        built: Path | None = None,
    ) -> None:
        whole = self.stage / f"pre-trim-{kind}.gguf" if self.trim is not None else dst
        if built is not None:
            shutil.move(built, whole)
        else:
            self._run_quantize(kind, whole.absolute(), overrides)
        if self.trim is None:
            return
        if self.keep_ids is None:
            self.trim_texts = self._texts_for_trim()
            self.keep_ids = vocab_trim.resolve_trim_keep_ids(
                whole, self.trim, self.trim_texts, tools_dir=self.tools.root
            )
        self.trim_result = vocab_trim.trim_gguf_vocab(
            whole, dst, self.keep_ids, calibration_texts=self.trim_texts, tools_dir=self.tools.root
        )
        whole.unlink()

    def _publish_plan(self, plan: Any, built: Path | None = None) -> None:
        self._publish(
            plan.base_quant,
            lambda path: self._quantize(plan.base_quant, path, plan.overrides(), built),
            dict(plan.tensor_types),
        )

    def _check_plan_matches(self) -> None:
        hdr = _gio.read_gguf_header(self.base)
        missing = [n for n in self.plan.tensor_type_overrides if n not in hdr.tensor_map]
        if missing:
            raise ActuatorRefusal(
                f"Allocation mask overrides missing tensor(s): {', '.join(missing[:5])}.",
                code="allocation_source_mismatch",
            )
        if (
            self.plan.layout_sha256
            and self.pruned is None
            and _dg.layout_sha256(hdr) != self.plan.layout_sha256
        ):
            raise ActuatorRefusal(
                "Allocation mask layout mismatch.", code="allocation_source_mismatch"
            )

    def _probe_text(self) -> Path:
        texts = self.calibration or []
        read = 0
        start = 0
        while start < len(texts) and read <= _IMATRIX_CHUNKS * _CHUNK_CHARS:
            read += len(texts[start]) + 1
            start += 1
        unseen = "\n".join(texts[start:])
        path = self.stage / "probe.txt"
        general = "\n\n".join(_calibration.BUILTIN_GENERAL_ANCHORS * 6)
        body = (
            unseen
            if len(unseen) >= (PROBE_CHUNKS + 1) * _CHUNK_CHARS
            else ("\n".join(texts) or general)
        )
        path.write_text(body, encoding="utf-8")
        return path

    def _probe_workers(self, model_bytes: int, count: int) -> tuple[int, tuple[str, ...]]:
        gpu = any(any(self.tools.root.glob(f"bin/*ggml-{b}*")) for b in ("cuda", "metal", "vulkan"))
        if count <= 1 or gpu:
            return 1, ()
        cpus = os.cpu_count() or 1
        ram = hardware.host_memory() or 0
        cap = max(1, ram // (4 * max(model_bytes, 1))) if ram else 2
        workers = min(4, max(1, cpus // 4), cap, count)
        return (workers, ("-t", str(max(1, cpus // workers)))) if workers > 1 else (1, ())

    def _measure(self, plans: Mapping[Any, tuple[str, Mapping[str, str]]]) -> dict[Any, float]:
        """Each ``(type, overrides)``'s KLD from the 16-bit model; splices shared-base sweeps."""
        with tempfile.TemporaryDirectory(prefix=".kl-probe-", dir=self.stage) as scratch:
            folder = Path(scratch)
            probe_txt = self._probe_text()
            source = _sj.keep_source(
                self.base,
                probe_txt,
                folder,
                log=self.log,
                tools=self.tools.root,
                chunks=PROBE_CHUNKS,
            )
            base_kinds = {kind for kind, _ in plans.values()}
            if len(plans) <= 2 or len(base_kinds) != 1:
                cand = folder / "probe.gguf"
                found: dict[Any, float] = {}
                for key, (kind, ov) in plans.items():
                    self._run_quantize(kind, cand, ov)
                    found[key] = _sj.compare_to_source(source, cand)["kld_mean"]
                return found
            base_kind = next(iter(base_kinds))
            base_gguf = folder / "probe-base.gguf"
            self._run_quantize(base_kind, base_gguf, {})
            base_hdr = _gio.read_gguf_header(base_gguf)
            by_type: dict[str, set[str]] = defaultdict(set)
            for _, ov in plans.values():
                for name, target in ov.items():
                    by_type[_dg.tensor_type(target)].add(name)
            tier_hdrs: dict[str, Any] = {}
            for target, names in sorted(by_type.items()):
                tier_path = folder / f"probe-{target}.gguf"
                self._run_quantize(base_kind, tier_path, dict.fromkeys(names, target))
                tier_hdrs[target] = _gio.read_gguf_header(tier_path)
            workers, flags = self._probe_workers(base_gguf.stat().st_size, len(plans))

            def score_one(item: Any) -> tuple[Any, float]:
                idx, (key, (_, ov)) = item
                if not ov:
                    return key, _sj.compare_to_source(source, base_gguf, flags=flags)["kld_mean"]
                probe = folder / f"probe-{idx}.gguf"
                try:
                    rep = {n: tier_hdrs[_dg.tensor_type(v)] for n, v in ov.items()}
                    _gio.rewrite_gguf(base_hdr, probe, replace=rep)
                    return key, _sj.compare_to_source(source, probe, flags=flags)["kld_mean"]
                finally:
                    probe.unlink(missing_ok=True)

            entries = list(enumerate(plans.items()))
            if workers == 1:
                return dict(map(score_one, entries))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return dict(pool.map(score_one, entries))

    def _plan_dynamic(self) -> None:
        from actuator.io.safe_tree import sha256_file
        from actuator.runtime.llama_server import format_llama_server_command

        o = self.o
        self.say("listing llama.cpp mixtures", "Reading llama.cpp mixtures ...")
        planner = _dg.Planner.of(
            _dg.Quantizer(self.tools.quantize, self.base, self.matrix),
            context=int(o.context or 4096),
            kv_quant=str(o.kv_quant or "f16"),
            kv_quant_v=o.kv_quant_v,
            cpu_moe=o.cpu_moe,
            ram_bytes=hardware.host_memory(),
            calibration_mode=o.calibration_mode,
            alloc_mode=o.alloc_mode,
            source_sha256="sha256:" + sha256_file(self.base),
        )
        if o.alloc_mode == "kl-surrogate":
            probes = {k: ("q8_0", kinds) for k, kinds in planner.sensitivity_probes().items()}
            planner.learn_sensitivity(self._measure(probes))
        target = _dg.parse_byte_size(o.target_vram) if o.target_vram is not None else 0
        built = None
        extra: dict[str, Any] = {}
        if o.max_kld is not None:
            limit = float(o.max_kld)
            plan, trials = planner.search(limit, self._judge_trial, target)
            built = self.trial
            extra = {"max_kld": limit, "selected_kld_mean": plan.measured_kld, "kld_trials": trials}
        else:
            plan = planner.fit(
                target,
                lambda ps: self._measure({n: (p.base_quant, p.overrides()) for n, p in ps.items()}),
            )
            if plan.measured_kld is not None:
                text = "calibration" if self.calibration else "general"
                plan.selection["probe"] = {"text": text, "context": 512, "chunks": PROBE_CHUNKS}
        if built is None:
            self.say(
                f"quantizing mixed-precision ({plan.base_quant})", "Quantizing mixed-precision ..."
            )
        self._publish_plan(plan, built)
        self.cpu_moe = plan.cpu_moe_layers or None
        cmd = format_llama_server_command(
            "model.gguf",
            context=planner.context,
            kv_quant=planner.kv_quant,
            kv_quant_v=planner.kv_quant_v,
            cpu_moe=self.cpu_moe,
        )
        self.allocation = {**plan.as_dict(), **extra, "llama_server_command": cmd}
        plan.save(self.out / "allocation-mask.json")

    def _call_judge(
        self, run: Path | None, files: Sequence[Path], *, base: Path, **extra: Any
    ) -> dict[str, Any]:
        from actuator.eval.quantized import judge_export

        given = {
            "base": base,
            "verbose": self.log is None,
            "tools_dir": self.tools.root,
            "log": self.log,
            "data_file": self.o.eval_data,
            "calibration_file": self.named,
            "kv_quant": self.o.kv_quant,
            **extra,
        }
        return judge_export(run, list(files), **{k: v for k, v in given.items() if v is not None})

    def _judge_trial(self, plan: Any) -> float:
        folder = Path(tempfile.mkdtemp(prefix="kld-trial-", dir=self.stage))
        file = folder / f"trial-{plan.base_quant}.gguf"
        self._run_quantize(plan.base_quant, file, plan.overrides())
        verdict = self._call_judge(
            self.o.judge_run,
            [file],
            base=self.unpruned,
            speed=False,
            context=plan.context_length,
            cpu_moe=plan.cpu_moe_layers or None,
            reference_model=self.model,
            out_dir=folder,
        )
        kld = float(verdict["files"][0]["kld_mean"])
        worse = self.trial if kld <= float(self.o.max_kld) else file
        if worse is not None:
            worse.unlink()
        if worse is not file:
            self.trial = file
        return kld

    def _judge(self) -> None:
        o = self.o
        files = [Path(a.path) for k, a, _ in self.written if k not in (*GGUF_UNQUANTIZED, "mmproj")]
        run = (
            o.judge_run if o.judge_run and (Path(o.judge_run) / "receipt.json").is_file() else None
        )
        if o.skip_final_judge or o.no_judge or not files or (run is None and o.eval_data is None):
            return
        ctx = 4096 if o.context is None and (o.dynamic or self.plan is not None) else o.context
        extra: dict[str, Any] = {
            "allocation": self.allocation,
            "context": ctx,
            "cpu_moe": self.cpu_moe,
            "prune_experts": self.pruned,
            "reference_model": self.model if run is None else None,
        }
        base = self.unpruned
        if self.trim is not None:
            base = self.stage / "16-bit-trimmed.gguf"
            vocab_trim.trim_gguf_vocab(
                self.unpruned,
                base,
                self.keep_ids,
                calibration_texts=self.trim_texts,
                tools_dir=self.tools.root,
            )
            extra |= {
                "vocab_trim": vocab_trim.vocab_trim_summary(self.trim, self.trim_result),
                "untrimmed_base": self.unpruned,
                "kept_token_ids": self.keep_ids,
            }
        try:
            self._call_judge(run, files, base=base, **extra)
        except ActuatorRefusal as exc:
            if o.eval_data is None:
                print(f"  {exc}", file=sys.stderr)
                return
            written = [str(a.path) for _, a, _ in self.written]
            raise ActuatorRefusal(
                f"{self._names()} written in {self.out}, but {exc}",
                code=exc.code,
                facts={**exc.facts, "written": written},
                remedies=exc.remedies,
            ) from exc

    def _texts_for_trim(self) -> list[str]:
        if self.calibration:
            return self.calibration
        rows = self.o.calibration_data or _calibration.run_training_rows(self.o.judge_run)
        if rows is None:
            return list(_calibration.BUILTIN_GENERAL_ANCHORS)
        return _calibration.prepare_calibration_texts(rows, model_dir=self.model, chat=self.o.chat)


def gguf(
    model_dir: str | Path, out: str | Path, types: Sequence[str] = (GGUF_DEFAULT,), **options: Any
) -> list[tuple[str, ExportArtifact, Path | None]]:
    """Export ``model_dir`` as GGUF: ``(type, artifact, Modelfile)`` for each file written."""
    return _GgufExport(Path(model_dir), Path(out), types, GgufOptions(**options)).run()
