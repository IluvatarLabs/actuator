"""Model-source resolution, export integrity checks, and unconvertible-model refusals."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.actuators.export import ExportRefused, inspect_artifact
from actuator.errors import ActuatorRefusal, install_command

GGUF_DROPS_OUTPUT = ("GemmaForCausalLM", "Gemma2ForCausalLM", "GraniteSwitchForCausalLM")
_MTP_FAMILY = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"}
)
INSTALLER = (
    "Actuator downloads them the first time an export needs them, which "
    "ACTUATOR_NO_AUTO_INSTALL_TOOLS turns off: unset it and export again while online"
)
_TRUE_ENV = frozenset({"1", "ON", "YES", "TRUE"})
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HUB_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_KEPT = (
    ("export-native", False),
    ("export-adapter", False),
    ("export-native.scoring", True),
    ("adapter", True),
    ("model", False),
)


def _env_offline() -> bool:
    return any(
        os.environ.get(var, "").strip().upper() in _TRUE_ENV
        for var in ("HF_HUB_OFFLINE", "ACTUATOR_OFFLINE")
    )


def _tools() -> Path:
    from actuator.actuators._gguf_tools import locate_tools

    return locate_tools()


def tools_facts(tool: str, path: Path) -> dict[str, Any]:
    from actuator.actuators import _gguf_tools

    return {
        "tool": tool,
        "path": str(path),
        "published": _gguf_tools.tools_published(),
        "offline": _gguf_tools.offline(asked=True),
    }


def _installer() -> tuple[str, tuple[dict[str, str], ...]]:
    from actuator import engine
    from actuator.actuators import _gguf_tools

    if not engine.tools_published():
        return (
            (
                f"{_gguf_tools.unpublished()}, so make the GGUF file on one of those (on "
                "Windows, in WSL)"
            ),
            (),
        )
    if _gguf_tools.offline(asked=True):
        return (
            (
                "Actuator downloads them the first time an export needs them, and offline "
                "mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE): connect and turn it off, "
                "then export again"
            ),
            (),
        )
    if not engine.tools_missing():
        return INSTALLER, ()
    return f"The training engine installs them: install it from the app. {INSTALLER}", (
        {"addon": engine.ADDON},
    )


def tools_refusal(sentence: str) -> ActuatorRefusal:
    from actuator.actuators import _gguf_tools

    tools = _gguf_tools.locate_tools(need_converter=True, need_quantize=True)
    install, remedies = _installer()
    return ActuatorRefusal(
        f"{sentence} {install}. Nothing was exported.",
        code="export_tools_missing",
        facts=tools_facts("llama.cpp", tools),
        remedies=remedies,
    )


def _split_hub_spec(spec: str) -> tuple[str, str | None]:
    name, at, revision = spec.rpartition("@")
    return (name, revision) if (at and name and revision and "@" not in name) else (spec, None)


def is_hub_repo_id(artifact: str | Path) -> bool:
    raw = str(artifact).strip()
    if (
        not raw
        or any(ch.isspace() for ch in raw)
        or raw.startswith(("/", "./", "../", "~", "\\"))
        or raw.lower().endswith(".gguf")
        or Path(raw).expanduser().exists()
    ):
        return False
    if len(raw) >= 2 and raw[1] == ":":
        return False
    repo, revision = _split_hub_spec(raw)
    if "@" in raw and revision is None:
        return False
    if revision is not None and (
        not _HUB_REVISION_RE.fullmatch(revision)
        or revision.startswith("/")
        or revision.endswith("/")
        or ".." in revision.split("/")
    ):
        return False
    if not _HUB_REPO_RE.fullmatch(repo):
        return False
    owner, name = repo.split("/", 1)
    return owner not in ("runs", ".", "..") and name not in (".", "..")


def _holds_model(folder: Path) -> bool:
    return (folder / "config.json").is_file() or (folder / "adapter_config.json").is_file()


def is_adapter(model_dir: str | Path) -> bool:
    folder = Path(model_dir)
    return (folder / "adapter_config.json").is_file() and not (folder / "config.json").is_file()


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def kept_model(run_dir: str | Path) -> tuple[Path, bool] | None:
    run = Path(run_dir)
    exported = (
        (_read_json_dict(run / "receipt.json").get("export") or {})
        if (run / "receipt.json").is_file()
        else {}
    )
    named: list[tuple[str, bool]] = []
    if isinstance(exported, dict):
        if exported.get("performed") and exported.get("path"):
            named.append((Path(str(exported["path"])).name, False))
        kept = exported.get("kept") or {}
        if exported.get("blocked") and isinstance(kept, dict) and kept.get("path"):
            named.append((Path(str(kept["path"])).name, True))
    for name, held in (*named, *_KEPT):
        if _holds_model(run / name):
            return run / name, held
    return None


def _conversion_blocked(folder: Path) -> bool:
    gates_path = folder / "gates.json"
    if not gates_path.is_file():
        return True
    gates = _read_json_dict(gates_path)
    if not gates or not isinstance(gates.get("blocked"), list) or bool(gates["blocked"]):
        return True
    for key, filename in (("chat_check", "chat_check.json"), ("niah", "niah_report.json")):
        entry = gates.get(key)
        report_path = folder / filename
        if entry in (None, "skipped") and not report_path.is_file():
            continue
        if (
            isinstance(entry, dict) and entry.get("blocks_export") is True
        ) or not report_path.is_file():
            return True
        rep = _read_json_dict(report_path)
        if rep.get("blocks_export") is not False:
            return True
    against = folder / "against-1"
    if gates.get("judge") not in (None, "skipped") and not (against / "receipt.json").is_file():
        return True
    if (against / "receipt.json").is_file():
        from actuator.audit.receipt import ReceiptError, read_receipt, verify_receipt

        try:
            doc = read_receipt(against)
            _, problems = verify_receipt(against, doc)
        except (ReceiptError, OSError, ValueError):
            return True
        gate = doc.get("ship_gate") if isinstance(doc, dict) else {}
        if problems or (
            isinstance(gate, dict)
            and (
                gate.get("blocks_export")
                or gate.get("status") in ("regressed", "blocked", "generation_warning")
            )
        ):
            return True
    return False


def held_back_by(path: str | Path) -> Path | None:
    for folder in Path(path).expanduser().absolute().parents:
        receipt = folder / "receipt.json"
        if receipt.is_file():
            exported = _read_json_dict(receipt).get("export") or {}
            return folder if isinstance(exported, dict) and exported.get("blocked") else None
        if (folder / "convert_manifest.json").is_file() or (folder / "gates.json").is_file():
            return folder if _conversion_blocked(folder) else None
    return None


def refuse_held(run: Path, model: Path, *, export_anyway: bool) -> None:
    if export_anyway:
        return
    if not (run / "receipt.json").is_file() and (
        (run / "convert_manifest.json").is_file() or (run / "gates.json").is_file()
    ):
        why = (
            f"see {run / 'gates.json'}"
            if (run / "gates.json").is_file()
            else f"its checks have not finished ({run / 'gates.json'} is missing)"
        )
        raise ActuatorRefusal(
            f"The conversion in {run} did not clear its export checks ({why}), so its model, kept in {model}, is not exported unless you ask: "
            f"`actuator export {model} --export-anyway` with a format (or `actuator push {model} --export-anyway`) exports it anyway, marked as blocked. Nothing was done."
        )
    raise ActuatorRefusal(
        f"The gate of the run in {run} blocked its export, so its model, kept in {model}, is not exported unless you ask: `actuator explain {run}` says why it was blocked, "
        f"and `actuator export {model} --export-anyway` with a format (or `actuator push {model} --export-anyway`) exports it anyway, marked as blocked. Nothing was done."
    )


def _unwrap_local_model_dir(model_dir: str | Path, *, export_anyway: bool = False) -> Path:
    local = Path(model_dir).expanduser()
    if not local.is_dir():
        return Path(model_dir)
    is_convert_dir = (local / "convert_manifest.json").is_file() or (local / "gates.json").is_file()
    if ((local / "receipt.json").is_file() or is_convert_dir) and not _holds_model(local):
        found = kept_model(local)
        if found is None:
            msg = (
                (
                    f"The conversion in {local} kept no model to export (expected "
                    f"{local / 'model' / 'config.json'}). Nothing was exported."
                )
                if is_convert_dir
                else (
                    f"The run in {local} kept no model to export (`actuator explain {local}` "
                    "says how it ended). Nothing was exported."
                )
            )
            raise ActuatorRefusal(msg)
        model_path, held = found
        if held or (is_convert_dir and _conversion_blocked(local)):
            refuse_held(local, model_path, export_anyway=export_anyway)
        return model_path
    blocked = held_back_by(local)
    if blocked is not None:
        refuse_held(blocked, local, export_anyway=export_anyway)
    return local


def resolve_model_source(artifact: str | Path, *, export_anyway: bool = False) -> Path:
    raw = str(artifact).strip()
    local = Path(raw).expanduser()
    if local.exists():
        is_convert_dir = local.is_dir() and (
            (local / "convert_manifest.json").is_file() or (local / "gates.json").is_file()
        )
        if (
            local.is_dir()
            and ((local / "receipt.json").is_file() or is_convert_dir)
            and not _holds_model(local)
        ):
            found = kept_model(local)
            if found is not None:
                model_path, held = found
                if held or (is_convert_dir and _conversion_blocked(local)):
                    refuse_held(local, model_path, export_anyway=export_anyway)
                return model_path
        else:
            if local.is_dir():
                blocked = held_back_by(local)
                if blocked is not None:
                    refuse_held(blocked, local, export_anyway=export_anyway)
        return local
    if not is_hub_repo_id(raw):
        return Path(artifact)
    repo, revision = _split_hub_spec(raw)
    offline = _env_offline()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ActuatorRefusal(
            (
                f"{raw} looks like a Hugging Face Hub model ID, which needs huggingface_hub "
                f"installed ({exc}): {install_command('trl')}."
            ),
            code="engine_missing",
            facts={"repo": repo, "revision": revision},
        ) from exc
    try:
        return Path(snapshot_download(repo, revision=revision, local_files_only=offline))
    except Exception as exc:
        if offline:
            raise ActuatorRefusal(
                (
                    f"Offline mode is active (HF_HUB_OFFLINE or ACTUATOR_OFFLINE), and {raw} "
                    f"is not in the local Hugging Face cache ({exc})."
                ),
                code="offline_missing",
                facts={"repo": repo, "revision": revision, "offline": True},
            ) from exc
        raise ActuatorRefusal(
            (
                f"Could not download {raw} from Hugging Face Hub ({exc}). Check the model ID, "
                "network connection, and Hugging Face authentication if gated."
            ),
            facts={"repo": repo, "revision": revision},
        ) from exc


def _refuse_reward_model(model_dir: Path, form: str) -> None:
    if is_adapter(model_dir):
        if (
            str(_read_json_dict(model_dir / "adapter_config.json").get("task_type") or "").upper()
            == "SEQ_CLS"
        ):
            raise ActuatorRefusal(
                (
                    f"{model_dir} is a reward model adapter (SEQ_CLS): it scores answers "
                    f"rather than writing them, so {form}, a format for chatting with a "
                    "model, does not fit it. Use it as a GRPO reward, or export its LoRA "
                    "adapter with --adapter. Nothing was exported."
                )
            )
        return
    names = _read_json_dict(model_dir / "config.json").get("architectures")
    scorer = next(
        (name for name in (names or ()) if str(name).endswith("ForSequenceClassification")), None
    )
    if scorer is not None:
        raise ActuatorRefusal(
            (
                f"{model_dir} is a reward model ({scorer}): it scores answers rather than "
                f"writing them, so {form}, a format for chatting with a model, does not fit "
                f"it. Use it as a GRPO reward, rm:{model_dir}, or export its LoRA adapter "
                "with --adapter. Nothing was exported."
            )
        )


def _refuse_images(model_dir: Path, what: str) -> None:
    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import holds_processor, loaders

    if not holds_processor(model_dir):
        return
    if importlib.util.find_spec("transformers") is None:
        raise ActuatorRefusal(
            (
                f"{model_dir} reads images as well as text, and {what}. The model itself "
                "loads whole in transformers. Nothing was exported."
            )
        )
    config, _ = model_config(str(model_dir))
    model, encoder = loaders(None, config, images=True)
    raise ActuatorRefusal(
        (
            f"{model_dir} reads images as well as text, and {what}. The model itself loads "
            f"whole in transformers: {model.__name__}.from_pretrained({str(model_dir)!r}) "
            f"with {encoder.__name__}.from_pretrained({str(model_dir)!r}). Nothing was "
            "exported."
        )
    )


def refuse_dropped_output(model_dir: Path, outcome: str = "Nothing was exported.") -> None:
    config = _read_json_dict(model_dir / "config.json")
    names = config.get("architectures")
    if (
        not names
        or names[0] not in GGUF_DROPS_OUTPUT
        or config.get("tie_word_embeddings") is not False
    ):
        return
    from huggingface_hub import get_local_safetensors_metadata
    from huggingface_hub.errors import NotASafetensorsRepoError

    try:
        stored = "lm_head.weight" in get_local_safetensors_metadata(model_dir).weight_map
    except NotASafetensorsRepoError:
        stored = True
    if stored:
        raise ActuatorRefusal(
            (
                f"{model_dir} has an output layer of its own, separate from its embeddings, "
                f"and GGUF, as llama.cpp's converter writes this family ({names[0]}), cannot "
                "hold one, so the file (and Ollama's model) would answer differently: use "
                f"the model as it is, in transformers, or export it with --torchao. {outcome}"
            )
        )


def _refuse_mlx_unloadable(model_dir: Path) -> None:
    from actuator.adapters.inference.transformers import adapter_base

    base = adapter_base(str(model_dir))
    source = Path(base[0]).expanduser() if base is not None else model_dir
    config = _read_json_dict(source / "config.json")
    if not isinstance(config.get("model_type"), str):
        return
    kind = config["model_type"]
    if kind == "qwen3_5_text" and importlib.util.find_spec("mlx_lm.models.qwen3_5") is not None:
        pass
    elif not kind.isidentifier() or importlib.util.find_spec(f"mlx_lm.models.{kind}") is None:
        from mlx_lm.utils import MODEL_REMAPPING

        mapped = MODEL_REMAPPING.get(kind, kind)
        if (
            not isinstance(mapped, str)
            or not mapped.isidentifier()
            or importlib.util.find_spec(f"mlx_lm.models.{mapped}") is None
        ):
            raise ActuatorRefusal(
                (
                    f"{model_dir} is a {kind} model, and mlx-lm has no model of that type, so "
                    "it cannot convert or load it. Export it with --gguf (Ollama, LM Studio) "
                    "or --vllm instead. Nothing was exported."
                )
            )
    if kind in _MTP_FAMILY:
        from actuator.actuators._mlx_compress import validate_mlx_hybrid_interval

        valid, every = validate_mlx_hybrid_interval(config)
        if not valid:
            text = (
                config.get("text_config") if isinstance(config.get("text_config"), dict) else config
            )
            if every is None:
                raise ActuatorRefusal(
                    (
                        f"{model_dir} has an invalid full_attention_interval ("
                        f"{text.get('full_attention_interval')!r}), so mlx-lm cannot rebuild "
                        "its hybrid attention layout reliably. Export it with --gguf "
                        "(Ollama, LM Studio) or --vllm instead. Nothing was exported."
                    )
                )
            raise ActuatorRefusal(
                (
                    f"{model_dir} keeps full attention in layers that mlx-lm would not put it "
                    f"in (mlx-lm places it every {every} layers), so an MLX copy would answer "
                    "as another model. Export it with --gguf (Ollama, LM Studio) or --vllm "
                    "instead. Nothing was exported."
                )
            )


def _refuse_unconvertible(model: Path) -> None:
    _refuse_reward_model(model, "GGUF (and Ollama)")
    _refuse_images(
        model,
        (
            "a GGUF of it (and Ollama's model) would answer without seeing them: this export "
            "asks the converter for the language model alone, and llama.cpp's converter "
            "leaves the part that reads images out of that file"
        ),
    )


def _retained_artifact_record(
    run: Path, candidate: Path, exported: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    if not isinstance(exported, Mapping):
        return None
    try:
        rel = candidate.relative_to(run).as_posix()
    except ValueError:
        rel = None
    name = candidate.name
    direct_child = candidate.parent == run
    retained = exported.get("retained_artifacts")
    if isinstance(retained, Mapping):
        if rel is not None and isinstance(retained.get(rel), Mapping):
            return retained[rel]
        if direct_child and isinstance(retained.get(name), Mapping):
            return retained[name]
        for rec_key, rec in retained.items():
            if not isinstance(rec, Mapping) or not rec.get("path"):
                continue
            rec_path = Path(str(rec["path"]))
            if rec_path.expanduser().absolute() == candidate or (
                direct_child and "/" not in str(rec_key) and rec_path.name == name
            ):
                return rec
    if not direct_child:
        return None
    blocked = bool(exported.get("blocked"))
    for path_key, dig_key, kind, is_held in (
        ("adapter_path", "adapter_digest", "adapter", blocked),
        ("merged_path", "merged_digest", "merged", blocked),
        ("scored_artifact", "scored_artifact_sha256", None, blocked),
    ):
        p_str = exported.get(path_key)
        if p_str and Path(str(p_str)).name == name and isinstance(exported.get(dig_key), str):
            res: dict[str, Any] = {
                "path": str(p_str),
                "sha256": exported[dig_key],
                "digest": exported[dig_key],
                "held": is_held,
                "blocked": is_held,
            }
            if kind:
                res["kind"] = kind
            return res
    kept_blk = exported.get("kept")
    if (
        isinstance(kept_blk, Mapping)
        and kept_blk.get("path")
        and Path(str(kept_blk["path"])).name == name
    ):
        return {
            "path": str(kept_blk["path"]),
            "sha256": kept_blk.get("digest"),
            "digest": kept_blk.get("digest"),
            "held": True,
            "blocked": True,
        }
    p_str = exported.get("path")
    if p_str and Path(str(p_str)).name == name:
        return {
            "path": str(p_str),
            "sha256": exported.get("digest"),
            "digest": exported.get("digest"),
            "held": blocked,
            "blocked": blocked,
        }
    return None


def _verify_digest(candidate: Path, run: Path, recorded: Any, *, kind: str = "export") -> None:
    try:
        current = inspect_artifact(candidate).digest
    except ExportRefused as exc:
        raise ActuatorRefusal(
            (
                f"{candidate} is recognized as {run}'s {candidate.name}, but its current "
                f"bytes cannot be identified ({exc}). Refusing to use them with that run's "
                "metadata."
            )
        ) from exc
    if not isinstance(recorded, str) or recorded != current:
        expected = recorded if isinstance(recorded, str) else f"no recorded {kind} digest"
        raise ActuatorRefusal(
            (
                f"{candidate} is recognized as {run}'s {candidate.name}, but its current "
                f"identity {current} does not match the receipt ({expected}). Refusing to use "
                "these bytes with that run's metadata."
            )
        )


def run_export_with_state(
    path: str | Path, *, export_anyway: bool = False
) -> tuple[Path, Path, bool] | None:
    from actuator.audit.receipt import read_receipt
    from actuator.recipes.pipeline import SCORED_EXPORT

    candidate = Path(path).expanduser().absolute()
    if (candidate / "receipt.json").is_file():
        run = candidate
        model = candidate / "export-native"
        if not model.is_dir():
            model = candidate / SCORED_EXPORT
            if not model.is_dir():
                raise ActuatorRefusal(
                    (
                        f"{run} holds no export-native: the run's gate blocked its export, "
                        f"and the model it scored is not kept there (`actuator explain {run}` "
                        "says why)."
                    )
                )
    elif (
        candidate.name in ("export-native", SCORED_EXPORT)
        and (candidate.parent / "receipt.json").is_file()
    ):
        run = candidate.parent
        model = candidate
    else:
        return None
    exported = read_receipt(run).get("export") or {}
    rec = _retained_artifact_record(run, model, exported)
    if rec is not None:
        blocked = (
            bool(rec.get("held"))
            or bool(rec.get("blocked"))
            or model.name == SCORED_EXPORT
            or bool(exported.get("blocked"))
        )
        recorded = rec.get("sha256") or rec.get("digest")
    else:
        blocked = model.name == SCORED_EXPORT or bool(exported.get("blocked"))
        blk = (
            (exported.get("kept") if isinstance(exported.get("kept"), Mapping) else {})
            if blocked
            else exported
        )
        p_val = blk.get("path") if isinstance(blk, Mapping) else None
        recorded = (
            None
            if (p_val and Path(str(p_val)).name != model.name)
            else (blk.get("digest") if isinstance(blk, Mapping) else None)
        )
    if blocked:
        refuse_held(run, model, export_anyway=export_anyway)
    _verify_digest(model, run, recorded, kind="export")
    return run, model, blocked


def run_export(path: str | Path, *, export_anyway: bool = False) -> tuple[Path, Path] | None:
    res = run_export_with_state(path, export_anyway=export_anyway)
    return (res[0], res[1]) if res is not None else None
