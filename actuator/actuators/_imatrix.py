"""An importance matrix counted on the assistant's tokens alone, which llama-imatrix can't do."""

from __future__ import annotations

import struct
import sys
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from actuator.actuators._calibration import as_trained, infer_chat, load_rows
from actuator.compress._gguf_io import GGUFHeader, kv_get
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import chat_assistant_mask, model_input_device

_ROWS = 256
_TOKENS = 2048


def _gguf_names(hdr: GGUFHeader, tools: Path) -> Callable[[str], str | None]:
    package = tools / "convert" / "gguf-py"
    if not package.is_dir():
        from actuator.actuators._gguf_tools import ensure_tools

        fetched = ensure_tools("convert")
        if fetched is None:
            raise ActuatorRefusal(
                "assistant-masked calibration needs llama.cpp's converter for its tensor names.",
                code="export_tools_missing",
            )
        package = fetched / "convert" / "gguf-py"
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    import gguf

    arch = kv_get(hdr, "general.architecture")
    known = next((k for k, name in gguf.MODEL_ARCH_NAMES.items() if name == arch), None)
    names = gguf.get_tensor_name_map(known, 1024) if known is not None else None

    def find(module: str) -> str | None:
        name = names.get_name(f"{module}.weight", (".weight",)) if names else None
        return name if name in hdr.tensor_map else None

    return find


def _token_mask(tok: Any, row: Mapping[str, Any], shape: str, chat: bool) -> tuple[Any, Any]:
    if shape == "text":
        ids = list(tok.encode(str(row["text"])))
        return ids, [1] * len(ids)
    prompt, reply = as_trained(row, shape, chat=chat)
    if isinstance(prompt, str) and isinstance(reply, str):
        ids = list(tok.encode(prompt + reply))
        start = min(len(tok.encode(prompt)), len(ids))
        return ids, [0] * start + [1] * (len(ids) - start)
    turns = [*(prompt or ()), *(reply or ())]
    return chat_assistant_mask(tok, turns) if turns else ([], [])


def _write(path: Path, stats: Mapping[str, list[Any]], rows: int) -> None:
    from actuator.compress import _gguf_io as gio

    f32 = gio.GGML_TYPE_BY_NAME["f32"].type_id
    tensors: list[Any] = []
    for name, (squares, sums, count) in sorted(stats.items()):
        width = (int(squares.shape[0]),)
        tensors += [
            (f"{name}.in_sum2", width, f32, squares.numpy().tobytes()),
            (f"{name}.counts", (1,), f32, struct.pack("<f", float(count))),
            (f"{name}.in_sum", width, f32, sums.numpy().tobytes()),
        ]
    entries = [
        gio.kv_entry(
            "imatrix.datasets", gio.GGUF_VALUE_ARRAY, (gio.GGUF_VALUE_STRING, ["assistant-masked"])
        ),
        gio.kv_entry("imatrix.chunk_count", gio.GGUF_VALUE_UNSIGNED_32, rows),
        gio.kv_entry("imatrix.chunk_size", gio.GGUF_VALUE_UNSIGNED_32, _TOKENS),
    ]
    gio.write_gguf_atomic(path, version=3, kv_entries=entries, tensors=tensors)


def write_masked_imatrix(
    model_dir: Path,
    rows_file: Path,
    out: Path,
    *,
    base: GGUFHeader,
    tools: Path,
    chat: bool | None = None,
    leave_out: Collection[str] = (),
) -> None:
    """Sum each layer's squared inputs over the assistant's tokens, named as in ``base``."""
    try:
        import torch

        from actuator.adapters.trl.measure import _device
        from actuator.diff.models import with_model
    except ImportError as exc:
        raise ActuatorRefusal(
            "assistant-masked calibration requires PyTorch and transformers.", code="engine_missing"
        ) from exc
    shape, rows = load_rows(rows_file, _ROWS, leave_out)
    name_of = _gguf_names(base, tools)
    stats: dict[str, list[Any]] = {}
    keep: Any = None

    def watch(name: str) -> Callable[..., None]:
        def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            seen = inputs[0].detach().flatten(0, -2)
            if seen.shape[0] != keep.shape[0]:
                return
            seen = seen[keep.to(seen.device)].float()
            sums = [(seen * seen).sum(0).cpu(), seen.sum(0).cpu(), len(seen)]
            stats[name] = [a + b for a, b in zip(stats.get(name, (0, 0, 0)), sums, strict=True)]

        return hook

    def count(model: Any, tok: Any) -> int:
        nonlocal keep
        linears = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
        mapped = {n: g for n, g in ((n, name_of(n)) for n, _ in linears) if g}
        unmapped = [n for n, _ in linears if n not in mapped]
        if not mapped or len(unmapped) > 0.25 * len(linears):
            kind = model.config.model_type
            raise ActuatorRefusal(
                f"cannot map {len(unmapped)}/{len(linears)} linear layers in {model_dir} "
                f"(model_type={kind!r}) to verified GGUF tensor names for assistant-masked "
                "imatrix. Refusing rather than writing an imatrix that llama-quantize would "
                "silently ignore; use --calibration-mode assistant-dense with llama-imatrix instead.",
                code="imatrix_mapping_unsupported",
                facts={
                    "model_type": kind,
                    "mapped_layers": len(mapped),
                    "unmapped_layers": len(unmapped),
                    "sample_unmapped": unmapped[:8],
                },
            )
        for name, module in linears:
            if name in mapped:
                module.register_forward_pre_hook(watch(mapped[name]))
        as_chat = infer_chat(rows, shape, tok) if chat is None else chat
        device = model_input_device(model)
        used = 0
        for row in rows:
            ids, mask = _token_mask(tok, row, shape, as_chat)
            if any(mask[:_TOKENS]):
                keep = torch.tensor(mask[:_TOKENS], dtype=torch.bool)
                with torch.no_grad():
                    model(torch.tensor([ids[:_TOKENS]], device=device), use_cache=False)
                used += 1
        return used

    device = _device()
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    used = with_model(count, str(model_dir), None, device, model_args={"dtype": dtype})
    if not stats:
        raise ActuatorRefusal(
            "assistant-masked calibration observed zero assistant tokens.", code="refused"
        )
    _write(out, stats, used)
