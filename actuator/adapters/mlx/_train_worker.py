"""Isolated MLX training child worker invoked via ``python -m actuator.adapters.mlx._train_worker``.

Runs either:
- ``sft <spec.json>``: drives ``mlx_lm.tuner.trainer.train`` with pre-tokenized prompt masking,
  rolling checkpoint & optimizer-state promotion, exact resume batch replay, and ``<run>/stop``.
- ``module <mod_name> [args...]``: runs ``mlx_lm.cli`` or ``mlx_lm_lora.train`` with optional
  step-offset LR scheduling and multi-turn preference dataset support.

No top-level ``mlx`` or ``mlx_lm`` imports so ``actuator`` import purity stays intact.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, plain_error, refusal_record
from actuator.text.thinking import THINK_OPEN_MARKERS


def _as_token_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(t) for t in encoded]


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    idx = 0
    limit = min(len(a), len(b))
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _has_thinking_marker(text: Any) -> bool:
    s = str(text or "")
    return any(marker in s for marker in THINK_OPEN_MARKERS)


def _apply_chat_ids(
    tokenizer: Any, msgs: list[dict[str, Any]], *, add_gen: bool, kw: dict[str, Any]
) -> list[int]:
    call_kw = dict(kw)
    try:
        return _as_token_ids(
            tokenizer.apply_chat_template(
                msgs, add_generation_prompt=add_gen, tokenize=True, **call_kw
            )
        )
    except TypeError:
        call_kw.pop("enable_thinking", None)
        return _as_token_ids(
            tokenizer.apply_chat_template(
                msgs, add_generation_prompt=add_gen, tokenize=True, **call_kw
            )
        )


def _structured_diff_only(a_msgs: list[dict[str, Any]], b_msgs: list[dict[str, Any]]) -> bool:
    return [m.get("content") for m in a_msgs] == [
        m.get("content") for m in b_msgs
    ] and a_msgs != b_msgs


class _ActuatorPreferenceDataset:
    """Multi-turn preference dataset for ``mlx-lm-lora`` DPO/ORPO with exact shared prompt windowing."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        *,
        max_seq_length: int = 2048,
        enable_thinking: bool | None = None,
    ) -> None:
        from actuator.adapters.mlx import _truncate_preference_pair

        self._items: list[dict[str, Any]] = []
        tkw: dict[str, Any] = {}
        if enable_thinking is not None:
            tkw["enable_thinking"] = enable_thinking
        elif getattr(tokenizer, "has_thinking", False):
            has_think = any(
                _has_thinking_marker(msg.get("content")) or bool(msg.get("reasoning_content"))
                for row in rows
                for key in ("chosen_messages", "rejected_messages")
                for msg in (row.get(key) or ())
                if isinstance(msg, dict)
            )
            if not has_think:
                tkw["enable_thinking"] = False
        for row in rows:
            p_msgs = list(row.get("prompt_messages") or ())
            c_msgs = list(row.get("chosen_messages") or ())
            r_msgs = list(row.get("rejected_messages") or ())
            if not (p_msgs and c_msgs and r_msgs):
                continue
            call_kw = {**tkw, **({"tools": row["tools"]} if row.get("tools") else {})}
            p_ids = _apply_chat_ids(tokenizer, p_msgs, add_gen=True, kw=call_kw)
            c_ids = _apply_chat_ids(tokenizer, p_msgs + c_msgs, add_gen=False, kw=call_kw)
            r_ids = _apply_chat_ids(tokenizer, p_msgs + r_msgs, add_gen=False, kw=call_kw)
            if c_ids == r_ids and _structured_diff_only(c_msgs, r_msgs):
                raise ActuatorRefusal(
                    "The model's chat template dropped structured message fields (such as tool_calls "
                    "or reasoning_content), collapsing distinct chosen and rejected preference "
                    "trajectories into identical token sequences. Use a model/chat template that "
                    "renders those fields or format them explicitly into text."
                )
            truncated = _truncate_preference_pair(p_ids, c_ids, r_ids, max_seq_length)
            if truncated is None:
                continue
            chosen_ids, rejected_ids, shared_plen = truncated
            self._items.append(
                {
                    "chosen": chosen_ids,
                    "rejected": rejected_ids,
                    "chosen_prompt_length": shared_plen,
                    "rejected_prompt_length": shared_plen,
                    "preference_score": float(row.get("preference_score", 1.0)),
                }
            )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]

    def process(self, item: dict[str, Any]) -> dict[str, Any]:
        return item


def _load_actuator_pref_dataset(args: Any, tokenizer: Any) -> tuple[Any, Any, list[Any]]:
    data_dir = Path(args.data)
    max_seq_length = int(getattr(args, "max_seq_length", 2048) or 2048)
    raw_think = os.environ.get("ACTUATOR_MLX_ENABLE_THINKING")
    enable_thinking = True if raw_think == "1" else False if raw_think == "0" else None

    def _read(name: str) -> Any:
        path = data_dir / f"{name}.jsonl"
        if not path.is_file():
            return []
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]
        return _ActuatorPreferenceDataset(
            rows, tokenizer, max_seq_length=max_seq_length, enable_thinking=enable_thinking
        )

    train_set = _read("train")
    valid_set = _read("valid")
    if getattr(args, "train", True) and len(train_set) == 0:
        raise ValueError("Training set not found or empty for preference training.")
    return train_set, valid_set, []


def _encode_sft_row(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    mask_prompt: bool,
    eos_id: int | None,
    tkw: dict[str, Any],
) -> tuple[list[int], int]:
    if "_actuator_raw_prompt" in row and "_actuator_raw_completion" in row:
        p_txt = str(row["_actuator_raw_prompt"])
        c_txt = str(row["_actuator_raw_completion"])
        p_ids = _as_token_ids(tokenizer.encode(p_txt)) if p_txt else []
        f_ids = _as_token_ids(tokenizer.encode(p_txt + c_txt))
        if eos_id is not None and (not f_ids or f_ids[-1] != eos_id):
            f_ids.append(int(eos_id))
        return f_ids, (_common_prefix_len(p_ids, f_ids) if mask_prompt else 0)
    if "messages" in row and isinstance(row["messages"], list):
        msgs = row["messages"]
        call_kw = {
            **tkw,
            **({"tools": row["tools"]} if row.get("tools") else {}),
            "return_dict": False,
        }
        f_ids = _apply_chat_ids(tokenizer, msgs, add_gen=False, kw=call_kw)
        if mask_prompt and len(msgs) >= 2:
            p_ids = _apply_chat_ids(
                tokenizer, msgs[:-1], add_gen=(msgs[-1].get("role") == "assistant"), kw=call_kw
            )
            return f_ids, _common_prefix_len(p_ids, f_ids)
        return f_ids, 0
    if "prompt" in row and "completion" in row:
        msgs = [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["completion"]},
        ]
        call_kw = {
            **tkw,
            **({"tools": row["tools"]} if row.get("tools") else {}),
            "return_dict": False,
        }
        f_ids = _apply_chat_ids(tokenizer, msgs, add_gen=False, kw=call_kw)
        if mask_prompt:
            p_ids = _apply_chat_ids(tokenizer, msgs[:-1], add_gen=True, kw=call_kw)
            return f_ids, _common_prefix_len(p_ids, f_ids)
        return f_ids, 0
    if "text" in row:
        f_ids = _as_token_ids(tokenizer.encode(str(row["text"])))
        if eos_id is not None and (not f_ids or f_ids[-1] != eos_id):
            f_ids.append(int(eos_id))
        return f_ids, 0
    raise ValueError(f"Unsupported SFT row keys: {sorted(row.keys())}")


class _PreTokenizedSFTDataset:
    """Pre-tokenized ``(tokens, prompt_offset)`` SFT dataset with exact TRL prompt-mask parity."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        *,
        mask_prompt: bool,
        max_seq_length: int | None = None,
        template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        from actuator.adapters.mlx import _filter_sft_example

        self._items: list[tuple[list[int], int]] = []
        self.dropped_no_answer = 0
        eos_id = getattr(tokenizer, "eos_token_id", None)
        tkw = dict(template_kwargs or {})
        for row in rows:
            full_ids, offset = _encode_sft_row(
                row, tokenizer, mask_prompt=mask_prompt, eos_id=eos_id, tkw=tkw
            )
            filtered = _filter_sft_example(
                full_ids, offset, mask_prompt=mask_prompt, max_seq_length=max_seq_length
            )
            if filtered is None:
                if len(full_ids) >= 2:
                    self.dropped_no_answer += 1
                continue
            self._items.append(filtered)

    def itemlen(self, idx: int) -> int:
        return len(self._items[idx][0])

    def process(self, item: tuple[list[int], int]) -> tuple[list[int], int]:
        return item

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self._items[idx]

    def __len__(self) -> int:
        return len(self._items)


def _load_pretokenized_sft_dataset(
    data_dir: Path,
    tokenizer: Any,
    *,
    mask_prompt: bool,
    max_seq_length: int,
    batch_size: int,
    template_kwargs: dict[str, Any] | None = None,
) -> tuple[_PreTokenizedSFTDataset, _PreTokenizedSFTDataset, list[Any]]:
    def _load(name: str) -> _PreTokenizedSFTDataset:
        path = data_dir / f"{name}.jsonl"
        rows = (
            [json.loads(ln) for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]
            if path.is_file()
            else []
        )
        return _PreTokenizedSFTDataset(
            rows,
            tokenizer,
            mask_prompt=mask_prompt,
            max_seq_length=max_seq_length,
            template_kwargs=template_kwargs,
        )

    train_set = _load("train")
    valid_set = _load("valid")
    if len(train_set) == 0:
        if train_set.dropped_no_answer > 0:
            raise ActuatorRefusal(
                f"Every training example ({train_set.dropped_no_answer}) had zero answer tokens "
                f"remaining within training.max_length={max_seq_length} after prompt masking. "
                f"Increase training.max_length or shorten prompts."
            )
        raise ValueError(
            "Training set not found or empty. Must provide training set for fine-tuning."
        )
    if len(train_set) < batch_size and train_set.dropped_no_answer > 0:
        raise ActuatorRefusal(
            f"Only {len(train_set)} training example(s) retained answer tokens within "
            f"training.max_length={max_seq_length} ({train_set.dropped_no_answer} dropped with "
            f"prompt length >= max_length), fewer than batch_size={batch_size}. Increase "
            f"training.max_length, lower per_device_train_batch_size, or shorten prompts."
        )
    return train_set, valid_set, []


def _load_and_validate_resume_adapter(model: Any, resume_file: str) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    expected = dict(tree_flatten(model.trainable_parameters()))
    loaded = mx.load(str(resume_file))
    mismatches = [
        f"{n} (not a trainable LoRA parameter in this model)"
        if n not in expected
        else f"{n} (shape {tuple(w.shape)} != expected {tuple(expected[n].shape)})"
        for n, w in loaded.items()
        if n not in expected or w.shape != expected[n].shape
    ]
    missing = sorted(set(expected) - set(loaded))
    if missing:
        mismatches.append(f"missing {len(missing)} expected adapter tensor(s), e.g. {missing[0]}")
    if mismatches:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint adapter {resume_file} does not match the "
                f"recipe's model/LoRA parameters ({'; '.join(mismatches[:4])})."
            )
        )
    model.load_weights(list(loaded.items()), strict=False)


def _build_sft_optimizer(
    model: Any, args: Any, spec: dict[str, Any]
) -> tuple[Any, str, str | None]:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.tuner.utils import build_schedule

    step_offset = int(spec.get("step_offset") or 0)
    base_lr = build_schedule(args.lr_schedule) if args.lr_schedule else args.learning_rate
    opt_name = args.optimizer.lower()
    opt_cfg = (args.optimizer_config or {}).get(opt_name, {})
    opt_cls = {
        "adam": optim.Adam,
        "adamw": optim.AdamW,
        "muon": getattr(optim, "Muon", None),
        "sgd": optim.SGD,
        "adafactor": optim.Adafactor,
    }.get(opt_name)
    if opt_cls is None:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    restored_tree = None
    restored_step = None
    opt_path = Path(spec["optimizer_state_path"]) if spec.get("optimizer_state_path") else None
    if opt_path is not None and opt_path.is_file():
        try:
            probe = opt_cls(learning_rate=base_lr, **opt_cfg)
            probe.init(model.trainable_parameters())
            exp_opt = dict(tree_flatten(probe.state))
            ld_opt = mx.load(str(opt_path))
            if (
                set(ld_opt) == set(exp_opt)
                and all(ld_opt[k].shape == exp_opt[k].shape for k in exp_opt)
                and "step" in ld_opt
            ):
                restored_tree = tree_unflatten(list(ld_opt.items()))
                restored_step = int(ld_opt["step"].item())
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            restored_tree = None
            restored_step = None

    if restored_tree is not None and restored_step is not None:
        lr_offset = max(0, step_offset - restored_step)
        opt_status = "restored"
    else:
        lr_offset = step_offset
        opt_status = "restarted" if args.resume_adapter_file is not None else None

    if callable(base_lr) and lr_offset > 0:
        off_arr = mx.array(lr_offset, dtype=mx.uint64)
        lr = lambda step, _f=base_lr, _o=off_arr: _f(step + _o)
    else:
        lr = base_lr
    opt = opt_cls(learning_rate=lr, **opt_cfg)
    if restored_tree is not None:
        opt.state = restored_tree
        opt.init(model.trainable_parameters())
    return opt, opt_name, opt_status


def _make_stopping_iterator(args: Any, ctx: dict[str, Any]):
    import mlx.core as mx
    import numpy as np
    from mlx_lm.cli_ui import rprint
    from actuator.adapters.mlx import _pack_sft_batch_arrays

    def _iterate(
        dataset: Any,
        batch_size: int,
        max_seq_length: int,
        loop: bool = False,
        seed: int | None = None,
        comm_group: Any = None,
    ):
        usable: list[tuple[int, int]] = []
        for i in range(len(dataset)):
            item = dataset[i]
            seq_len, off = (len(item[0]), int(item[1])) if len(item) == 2 else (len(item), 0)
            eff = min(seq_len, max_seq_length)
            if eff >= 2 and off < eff:
                usable.append((i, seq_len))
        dropped = len(dataset) - len(usable)
        idx = [i for i, _ in sorted(usable, key=lambda pair: pair[1])]
        if len(idx) < batch_size:
            if loop and dropped > 0:
                raise ActuatorRefusal(
                    (
                        f"Only {len(idx)} training example(s) retained answer tokens within "
                        f"max_seq_length={max_seq_length} ({dropped} dropped), fewer than "
                        f"batch_size={batch_size}."
                    )
                )
            if not loop:
                return
            raise ValueError(
                (
                    f"Dataset must have at least batch_size={batch_size} examples but only "
                    f"has {len(idx)}."
                )
            )
        offset, step = (comm_group.rank(), comm_group.size()) if comm_group is not None else (0, 1)
        if batch_size % step != 0:
            raise ValueError("The batch size must be divisible by the number of workers")
        batch_idx = [
            idx[i + offset : i + offset + batch_size : step]
            for i in range(0, len(idx) - batch_size + 1, batch_size)
        ]
        rng = np.random.RandomState(args.seed if seed is None else seed)
        epoch_batches = len(batch_idx)
        iter_offset = ctx["iter_offset"]
        rem = 0
        if loop and iter_offset > 0 and epoch_batches > 0:
            full_epochs, rem = divmod(iter_offset, epoch_batches)
            for _ in range(full_epochs):
                rng.permutation(epoch_batches)
        completed = 0
        while True:
            indices = rng.permutation(epoch_batches)
            if loop and rem > 0:
                indices = indices[rem:]
                rem = 0
            for bi in indices:
                if loop and completed > 0:
                    ctx["state"]["completed_iters"] = completed
                    if (
                        ctx["ckpt_dir"] is not None
                        and args.save_every
                        and completed % args.save_every == 0
                    ):
                        ctx["save_opt"](completed)
                        ctx["promote"]()
                    if completed % ctx["accumulate"] == 0 and ctx["stop_requested"]():
                        ctx["state"]["stopped_early"] = True
                        return
                items = [
                    (it[0], int(it[1])) if len(it) == 2 else (it, 0)
                    for it in (dataset[j] for j in batch_idx[bi])
                ]
                if max(len(seq) for seq, _ in items) > max_seq_length:
                    rprint(
                        (
                            f"[WARNING] Some sequences exceed {max_seq_length} tokens and "
                            "will be truncated."
                        )
                    )
                arr, bounds = _pack_sft_batch_arrays(items, max_seq_length)
                yield mx.array(arr), mx.array(bounds)
                if loop:
                    completed += 1
            if not loop:
                break

    return _iterate


def _run_sft(spec_path: Path) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    raw_cfg = json.loads(Path(spec["config_path"]).read_text(encoding="utf-8"))

    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.cli_ui import make_console, print_lora_run_header, rprint
    from mlx_lm.lora import CONFIG_DEFAULTS
    from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, train
    from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters
    from mlx_lm.utils import load, save_config
    from actuator.adapters.mlx import _collect_scratch_checkpoints, _promote_checkpoint

    merged = dict(CONFIG_DEFAULTS)
    merged.update({k: v for k, v in raw_cfg.items() if v is not None or k not in merged})
    args = types.SimpleNamespace(**merged)
    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    rprint("Loading pretrained model")
    model, tokenizer = load(
        args.model,
        tokenizer_config={"trust_remote_code": args.trust_remote_code},
        trust_remote_code=args.trust_remote_code,
    )
    rprint("Loading datasets")
    train_set, valid_set, _ = _load_pretokenized_sft_dataset(
        Path(args.data),
        tokenizer,
        mask_prompt=bool(args.mask_prompt),
        max_seq_length=int(args.max_seq_length),
        batch_size=int(args.batch_size),
        template_kwargs=spec.get("template_kwargs"),
    )
    rprint("Training")
    model.freeze()
    if args.num_layers > len(model.layers):
        raise ValueError(
            (
                f"Requested to train {args.num_layers} layers but the model only has "
                f"{len(model.layers)} layers."
            )
        )
    linear_to_lora_layers(
        model, args.num_layers, args.lora_parameters, use_dora=(args.fine_tune_type == "dora")
    )
    if args.resume_adapter_file is not None:
        rprint(f"Loading fine-tuned weights from {args.resume_adapter_file}")
        _load_and_validate_resume_adapter(model, args.resume_adapter_file)
    if mx.distributed.init().rank() == 0:
        print_lora_run_header(make_console(), args)
    print_trainable_parameters(model)

    adapter_path = Path(args.adapter_path)
    adapter_path.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_path / "adapters.safetensors"
    save_config(vars(args), adapter_path / "adapter_config.json")
    opt, opt_name, opt_status = _build_sft_optimizer(model, args, spec)

    step_offset = int(spec.get("step_offset") or 0)
    iter_offset = int(spec.get("iter_offset") or 0)
    accumulate = max(1, int(spec.get("accumulate") or 1))
    max_steps = int(spec.get("max_steps") or 0)
    stop_path = Path(spec["stop_file"]) if spec.get("stop_file") else None
    ckpt_dir = Path(spec["checkpoints_dir"]) if spec.get("checkpoints_dir") else None
    promoted: set[int] = set()
    state: dict[str, Any] = {
        "completed_iters": 0,
        "stopped_early": False,
        "last_reported_iter": None,
        "last_train_loss": None,
    }

    class _Cb(TrainingCallback):
        def on_train_loss_report(self, info: dict[str, Any]) -> None:
            if isinstance(info.get("iteration"), int):
                state["last_reported_iter"] = info["iteration"]
            if isinstance(info.get("train_loss"), (int, float)):
                state["last_train_loss"] = float(info["train_loss"])

    def _save_opt(it: int) -> None:
        if ckpt_dir is not None and opt.state:
            mx.eval(opt.state)
            flat = dict(tree_flatten(opt.state))
            if flat:
                mx.save_safetensors(str(adapter_path / f"{it:07d}_optimizer.safetensors"), flat)

    def _promote() -> None:
        if ckpt_dir is not None:
            _collect_scratch_checkpoints(
                adapter_path,
                ckpt_dir,
                accumulate=accumulate,
                step_offset=step_offset,
                iter_offset=iter_offset,
                max_steps=max_steps,
                kind="sft",
                model_spec=spec.get("model_spec"),
                optimizer_name=opt_name,
                save_total_limit=spec.get("save_total_limit"),
                promoted=promoted,
            )

    ctx = {
        "iter_offset": iter_offset,
        "accumulate": accumulate,
        "ckpt_dir": ckpt_dir,
        "state": state,
        "save_opt": _save_opt,
        "promote": _promote,
        "stop_requested": lambda: bool(stop_path and stop_path.exists()),
    }
    t_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.save_every,
        adapter_file=adapter_file,
        max_seq_length=args.max_seq_length,
        grad_checkpoint=args.grad_checkpoint,
        grad_accumulation_steps=args.grad_accumulation_steps,
    )
    train(
        model=model,
        args=t_args,
        optimizer=opt,
        train_dataset=train_set,
        val_dataset=valid_set if len(valid_set) >= args.batch_size else None,
        iterate_batches=_make_stopping_iterator(args, ctx),
        training_callback=_Cb(),
    )
    if not state["stopped_early"]:
        state["completed_iters"] = int(args.iters)
        if (
            ckpt_dir is not None
            and args.save_every
            and state["completed_iters"] % args.save_every == 0
        ):
            _save_opt(state["completed_iters"])
    _promote()
    stopped_step = (
        step_offset + state["completed_iters"] // accumulate if state["stopped_early"] else None
    )
    if (
        state["stopped_early"]
        and ckpt_dir is not None
        and stopped_step is not None
        and adapter_file.is_file()
        and not (ckpt_dir / f"checkpoint-{stopped_step}").is_dir()
    ):
        opt_final = None
        if opt.state:
            mx.eval(opt.state)
            flat = dict(tree_flatten(opt.state))
            if flat:
                opt_final = adapter_path / "optimizer.safetensors"
                mx.save_safetensors(str(opt_final), flat)
        _promote_checkpoint(
            adapter_file,
            adapter_path / "adapter_config.json",
            ckpt_dir,
            step=stopped_step,
            max_steps=max_steps,
            iteration=iter_offset + state["completed_iters"],
            kind="sft",
            model_spec=spec.get("model_spec"),
            optimizer_name=opt_name,
            optimizer_state=opt_final,
            save_total_limit=spec.get("save_total_limit"),
        )
    Path(spec["status_path"]).write_text(
        json.dumps({**state, "stopped_at_step": stopped_step, "optimizer_state": opt_status}),
        encoding="utf-8",
    )


def _run_module(mod_name: str, mod_args: list[str]) -> None:
    sys.argv = [mod_name, *mod_args]
    mod = importlib.import_module(mod_name)
    step_offset = int(os.environ.get("ACTUATOR_MLX_STEP_OFFSET") or "0")
    if step_offset > 0 and hasattr(mod, "build_schedule"):
        import mlx.core as mx

        orig_build = mod.build_schedule
        off = mx.array(step_offset, dtype=mx.uint64)
        mod.build_schedule = lambda cfg, _orig=orig_build, _o=off: (
            lambda step, _f=_orig(cfg): _f(step + _o)
        )
    if os.environ.get("ACTUATOR_MLX_PREF_MULTITURN") == "1" and hasattr(mod, "load_dataset"):
        mod.load_dataset = _load_actuator_pref_dataset
    mod.main()


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise ValueError("Expected worker mode 'sft' or 'module'")
    mode = args[0]
    if mode == "sft":
        _run_sft(Path(args[1]))
    elif mode == "module":
        _run_module(args[1], args[2:])
    else:
        raise ValueError(f"Unknown MLX training worker mode: {mode!r}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if isinstance(exc, ActuatorRefusal):
            print(
                json.dumps({"refused": str(exc), "refusal": refusal_record(exc)}), file=sys.stderr
            )
            sys.exit(2)
        sentence = plain_error(exc)
        if sentence is None:
            raise
        print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
        sys.exit(2)
