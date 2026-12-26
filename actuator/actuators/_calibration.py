"""The text exports calibrate on: a run's or a file's rows, rendered as the model trained on them."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import _plain_turn, render_chat
from actuator.recipes.schema.options import one_of

log = logging.getLogger(__name__)

CALIBRATION_MODES = ("full", "assistant-dense", "assistant-masked", "assistant-only")
Calibration = one_of(*CALIBRATION_MODES)
CALIBRATION_ROWS = 512
_TOOL_CHARS = 600
_TOOL_ROLES = frozenset({"tool", "function", "observation"})
_REPLY = {
    "prompt-completion": "completion",
    "unpaired-preference": "completion",
    "preference": "chosen",
}
_ANCHORS_FILE = Path(__file__).resolve().parent / "data" / "calibration_anchors.json"
BUILTIN_GENERAL_ANCHORS: tuple[str, ...] = tuple(json.loads(_ANCHORS_FILE.read_text("utf-8")))


def assert_disjoint_files(
    calibration_file: str | Path | None, eval_file: str | Path | None
) -> None:
    """Refuse to judge an export on rows it was calibrated on, compared as the judge compares them."""
    from actuator.eval.quantized._request import _row_texts

    if calibration_file is None or eval_file is None:
        return
    a, b = (Path(f).expanduser().resolve() for f in (calibration_file, eval_file))
    if a == b:
        raise ActuatorRefusal(
            f"calibration and eval data are the same ({calibration_file}).",
            code="calibration_eval_overlap",
            facts={"reason": "same_file"},
            remedies=({"choose": "data"},),
        )
    if a.is_file() and b.is_file():
        shared = len(_row_texts(a) & _row_texts(b))
        if shared:
            raise ActuatorRefusal(
                f"calibration ({a}) and eval ({b}) share {shared} row(s).",
                code="calibration_eval_overlap",
                facts={"reason": "shared_rows", "overlap_rows": shared},
                remedies=({"choose": "data"},),
            )


def _shortened(text: str) -> str:
    over = len(text) - _TOOL_CHARS
    if over <= 0:
        return text
    marker = f"\n[... truncated {over} chars ...]\n"
    room = _TOOL_CHARS - len(marker)
    head = int(room * 0.7)
    return f"{text[:head]}{marker}{text[head - room :]}"


def _with_short_tools(row: Mapping[str, Any]) -> dict[str, Any]:
    def turn(value: Any) -> Any:
        role = str(value.get("role") or "").strip().lower() if isinstance(value, Mapping) else ""
        if role not in _TOOL_ROLES:
            return value
        return {**value, "content": _shortened(_plain_turn({**value, "role": ""}))}

    return {k: [turn(t) for t in v] if isinstance(v, list) else v for k, v in row.items()}


def _load_tok(model_dir: str | Path) -> Any | None:
    try:
        from actuator.adapters.inference.transformers import adapter_base, model_config
        from actuator.adapters.loading import loaders
    except ImportError:
        return None
    folder = Path(model_dir)
    try:
        _, tokenizer = loaders(None, model_config(str(folder))[0])
    except (OSError, ValueError, RuntimeError, ActuatorRefusal) as exc:
        log.debug("no tokenizer class for %s: %s", folder, exc)
        return None
    base = None if (folder / "tokenizer_config.json").is_file() else adapter_base(str(folder))
    return (
        tokenizer.from_pretrained(base[0], revision=base[1])
        if base
        else tokenizer.from_pretrained(folder)
    )


def infer_chat(rows: Sequence[Mapping[str, Any]], shape: str, tok: Any | None) -> bool:
    """Whether string prompts still need the chat template: most don't already hold its markers."""
    prompts = [r["prompt"] for r in rows if isinstance(r.get("prompt"), str)]
    if shape not in _REPLY or not prompts or not getattr(tok, "chat_template", None):
        return False
    probe = "__ACTUATOR_CHAT_PROBE__"
    try:
        rendered = str(
            tok.apply_chat_template([{"role": "user", "content": probe}], tokenize=False)
        )
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        log.debug("chat template does not render one user turn: %s", exc)
        return False
    before, found, _ = rendered.partition(probe)
    marker = before.removeprefix(getattr(tok, "bos_token", None) or "").strip() if found else ""
    return not marker or 2 * sum(marker in p for p in prompts) <= len(prompts)


def as_trained(row: Mapping[str, Any], shape: str, *, chat: bool) -> tuple[Any, Any]:
    if chat and shape in _REPLY:
        from actuator.data.rows import conversational

        row = conversational(dict(row), shape)
    return (
        (list(row["messages"]), [])
        if shape == "messages"
        else (row.get("prompt"), row.get(_REPLY.get(shape, "")))
    )


def _rendered(row: Mapping[str, Any], shape: str, tok: Any | None, chat: bool) -> str:
    eos = getattr(tok, "eos_token", None) or ""
    if shape == "text":
        return str(row["text"]).removesuffix(eos) + eos
    prompt, reply = as_trained(row, shape, chat=chat)
    if isinstance(prompt, str):
        return prompt + (reply.removesuffix(eos) + eos if isinstance(reply, str) else "")
    return str(render_chat(tok, [*(prompt or ()), *(reply or ())], add_generation_prompt=False))


def load_rows(
    file: str | Path, limit: int = CALIBRATION_ROWS, leave_out: Collection[str] = ()
) -> tuple[str, list[dict[str, Any]]]:
    from actuator.data.rows import validate

    source = Path(file).expanduser()
    if limit < 1 or not source.is_file():
        raise ActuatorRefusal(
            f"Invalid calibration limit ({limit}) or missing file {file}.", code="refused"
        )
    found = validate(source)
    if not found.rows:
        raise ActuatorRefusal(f"calibration file {source} has no usable rows.", code="refused")
    rows = found.rows
    if leave_out:
        from actuator.eval import heldout
        from actuator.eval.quantized._request import _said

        rows = [r for r in rows if _said(heldout.row_text(r)) not in leave_out] or rows
    return found.shape, list(rows[:limit])


def _with_anchors(texts: Sequence[str], mix: float, limit: int = CALIBRATION_ROWS) -> list[str]:
    if mix <= 0.0:
        return list(texts)
    if not texts or mix >= 1.0:
        return list(BUILTIN_GENERAL_ANCHORS[:limit])
    count = max(1, min(round(len(texts) * mix / (1.0 - mix)), round(limit * mix), limit - 1))
    kept = texts[: limit - count]
    total = len(kept) + count
    pool = BUILTIN_GENERAL_ANCHORS
    spots = {-(-(i + 1) * total // count) - 1: pool[i % len(pool)] for i in range(count)}
    rest = iter(kept)
    return [spots[at] if at in spots else next(rest) for at in range(total)]


def prepare_calibration_texts(
    rows_file: str | Path,
    *,
    model_dir: str | Path,
    mode: str = "full",
    limit: int = CALIBRATION_ROWS,
    mix: float = 0.3,
    chat: bool | None = None,
    leave_out: Collection[str] = (),
) -> list[str]:
    if mode not in CALIBRATION_MODES or not 0.0 <= mix <= 1.0:
        raise ActuatorRefusal(
            f"Invalid calibration params: mode={mode!r}, mix={mix}.", code="refused"
        )
    shape, rows = load_rows(rows_file, limit, leave_out)
    if mode == "assistant-only":
        replies = []
        for r in rows:
            text = row_text(r, reply_only=True)
            if text:
                replies.append(text)
        return _with_anchors(replies, mix, limit)
    tok = _load_tok(model_dir)
    chat = infer_chat(rows, shape, tok) if chat is None else chat
    dense = mode == "assistant-dense"
    texts = [_rendered(_with_short_tools(r) if dense else r, shape, tok, chat) for r in rows]
    return _with_anchors(texts, mix, limit) if dense else texts


def row_text(row: Any, *, reply_only: bool = False) -> str:
    """A row of any shape as plain text, without a tokenizer."""
    if not isinstance(row, Mapping):
        return str(row).strip()

    def plain(value: Any) -> str:
        if not isinstance(value, list):
            return str(value or "").strip()
        turns = [t for t in value if isinstance(t, Mapping)]
        if reply_only:
            replies = [t for t in turns if str(t.get("role")).lower() in ("assistant", "model")]
            return "\n\n".join(_plain_turn({**t, "role": ""}) for t in replies).strip()
        return "\n".join(_plain_turn(t) for t in turns).strip()

    for prompts, reply in (
        ((), "messages"),
        (("prompt",), "completion"),
        (("prompt",), "chosen"),
        ((), "text"),
        (("instruction", "input"), "output"),
    ):
        if reply in row:
            keys = (reply,) if reply_only else (*prompts, reply)
            parts = []
            for k in keys:
                part = plain(row.get(k))
                if part:
                    parts.append(part)
            return "\n".join(parts)
    strings = [v.strip() for v in row.values() if isinstance(v, str) and v.strip()]
    return "\n".join(strings) or json.dumps(dict(row), sort_keys=True, ensure_ascii=False)


def judged_texts(run: str | Path | None, named: str | Path | None = None) -> frozenset[str]:
    from actuator.eval import heldout
    from actuator.eval.quantized._request import EvalRequest, _said, evaluation_rows

    run_dir, rows = (None if p is None else Path(p).expanduser() for p in (run, named))
    try:
        found = evaluation_rows(
            EvalRequest("gguf", (), Path(), run_dir=run_dir, calibration_file=rows)
        )
    except ActuatorRefusal as exc:
        if exc.code is None:
            return frozenset()
        raise ActuatorRefusal(
            f"{exc} Nothing was exported.", code=exc.code, facts=exc.facts, remedies=exc.remedies
        ) from exc
    return frozenset(_said(heldout.row_text(row)) for row in found)


def own_rows(rows: str | Path | None, run: str | Path | None) -> bool:
    from actuator.actuators._quantize_source import training_rows

    own = {Path(p).resolve() for p in (run_training_rows(run), run and training_rows(run)) if p}
    return rows is not None and Path(rows).expanduser().resolve() in own


def held_out_of(rows: str | Path | None, run: str | Path | None) -> frozenset[str] | None:
    return judged_texts(run) if own_rows(rows, run) else None


def run_training_rows(run_dir: str | Path | None) -> Path | None:
    if run_dir is None:
        return None
    split = Path(run_dir) / "data" / "train.jsonl"
    if split.is_file():
        return split
    from actuator.actuators._quantize_source import training_rows

    return training_rows(run_dir)


def select_calibration(
    rows: str | Path | None,
    *,
    model_dir: Path,
    mode: str,
    mix: float,
    chat: bool | None,
    leave_out: Collection[str] = (),
) -> tuple[list[str] | None, Path | None]:
    if rows is None and mode != "full":
        raise ActuatorRefusal(
            f"--calibration-mode {mode} needs rows. Pass --calibration-data FILE or give a run "
            "folder with local training rows. Nothing was exported.",
            code="calibration_data_missing",
            facts={"calibration_mode": mode},
            remedies=({"choose": "data"},),
        )
    if rows is None or mode == "assistant-masked":
        return None, None if rows is None else Path(rows).expanduser()
    return (
        prepare_calibration_texts(
            rows, model_dir=model_dir, mode=mode, mix=mix, chat=chat, leave_out=leave_out
        ),
        None,
    )


def read_corpus_texts(
    data_path: str | Path | None,
    *,
    include_turns: bool = False,
    max_rows: int = 4096,
    fallback_to_anchors: bool = True,
) -> list[str]:
    from actuator.data.rows import iter_rows

    texts: list[str] = []
    if data_path is not None:
        path = Path(data_path).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"--data file not found: {path}.")
        rows = [row for row, _ in zip(iter_rows(path), range(max_rows), strict=False)]
        texts = [t for t in map(row_text, rows) if t]
        if include_turns and texts:
            texts += [t for row in rows for t in _strings(row)]
    return texts or (list(BUILTIN_GENERAL_ANCHORS) if fallback_to_anchors else [])


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Mapping):
        return [t for k, v in value.items() if k != "role" for t in _strings(v)]
    return [t for v in value for t in _strings(v)] if isinstance(value, list) else []
