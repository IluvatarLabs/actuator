"""A native TRL workflow with control omitted: prepare, run, evaluate, consume.

This tiny CPU fixture proves the user journey, not model quality. The trainer and
held-out evaluator use stock TRL/Transformers. Actuator only coordinates their
commands, checks identities and applies the declared acceptance rule.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

from actuator.actuators.export import inspect_artifact
from actuator.audit.evidence import digest_file


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pin(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": digest_file(path)}


def identity(path: Path) -> dict:
    artifact = inspect_artifact(path)
    return {"path": artifact.path, "format": artifact.format, "sha256": artifact.digest,
            "files": list(artifact.files)}


def prepare(args) -> None:
    # No implicit model download: the caller chooses and supplies the local model.
    model = args.model.resolve()
    artifact = identity(model)
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    trainer = target / "train.json"
    workload = target / "workload.json"
    write(trainer, {"steps": 1, "learning_rate": 1e-5, "max_length": 64,
                    "seed": 0, "texts": ["A coffee grinder sits by the door.",
                                          "A bicycle wheel belongs to the workshop."]})
    write(workload, {"texts": ["A lantern illuminates the quiet room.",
                               "The river flows beneath an old stone bridge."],
                     "prompt": "A lantern", "max_new_tokens": 4,
                     "scope": "installation and artifact handoff fixture only"})
    executable = str(Path(sys.executable).absolute())
    entry = pin(Path(__file__))
    stages = []
    for name, source in (("first", "original"), ("second", "previous")):
        stages.append({"id": name, "input": source, "require": ["runtime"], "native": {
            "host": "stock-trl-cpu", "config": [pin(trainer)], "data": [],
            "run": {"command": {"executable": executable, "entrypoint": entry,
                "cwd": str(target), "env": {"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
                "argv": ["train", "--input", "{input_model}", "--tokenizer", "{input_tokenizer}",
                         "--config", str(trainer), "--stage-dir", "{stage_dir}",
                         "--result", "{result}"]}},
            "evaluate": {"workload": [pin(workload)],
                # A small bounded NLL change detects a broken load/update, without
                # pretending this randomly initialized model is task-capable.
                "acceptance": {"held_out_nll": {"change_maximum": 0.1}},
                "operation": {"command": {"executable": executable, "entrypoint": entry,
                    "cwd": str(target), "env": {"HF_HUB_OFFLINE": "1"},
                    "argv": ["evaluate", "--reference", "{reference_model}",
                             "--candidate", "{candidate_model}",
                             "--reference-tokenizer", "{reference_tokenizer}",
                             "--candidate-tokenizer", "{candidate_tokenizer}",
                             "--workload", str(workload), "--result", "{result}"]}}}}})
    write(target / "workflow.json", {"version": 1, "id": "native-trl-handoff",
        "report": "result", "reference": {
            "model": {"path": artifact["path"], "sha256": artifact["sha256"]},
            "tokenizer": {"path": artifact["path"], "sha256": artifact["sha256"]}},
        "data": [], "budget_seconds": 180.0, "stages": stages})
    print(json.dumps({"workflow": str(target / "workflow.json")}))


def train(args) -> None:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    torch.manual_seed(config["seed"])
    input_model, input_tokenizer = identity(args.input), identity(args.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.input, local_files_only=True, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    started = time.monotonic()
    trainer = SFTTrainer(model=model, processing_class=tokenizer,
        train_dataset=Dataset.from_dict({"text": config["texts"]}),
        args=SFTConfig(output_dir=str(args.stage_dir / "trainer"),
            max_steps=config["steps"], learning_rate=config["learning_rate"],
            max_length=config["max_length"], seed=config["seed"], data_seed=config["seed"],
            per_device_train_batch_size=1, gradient_accumulation_steps=1,
            use_cpu=True, bf16=False, fp16=False, gradient_checkpointing=False,
            save_strategy="no", report_to="none", disable_tqdm=True, logging_steps=1))
    outcome = trainer.train()
    exported = args.stage_dir / "model"
    trainer.save_model(str(exported))
    tokenizer.save_pretrained(exported)
    native_log = args.stage_dir / "trainer-result.json"
    write(native_log, {"metrics": outcome.metrics, "steps": trainer.state.global_step,
                       "config": pin(args.config), "trainer": "trl.SFTTrainer",
                       "versions": {p: importlib.metadata.version(p) for p in ("torch", "trl", "transformers")}})
    write(args.result, {"schema": "actuator.native-run/v1", "status": "completed",
        "input_model": input_model, "input_tokenizer": input_tokenizer,
        "artifact": identity(exported), "artifact_kind": "deployment",
        "tokenizer": input_tokenizer,
        "evidence": [pin(native_log)], "resources": {"train_seconds": time.monotonic() - started},
        "reason": None})


def evaluate(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    workload = json.loads(args.workload.read_text())
    runtime = {p: importlib.metadata.version(p) for p in ("torch", "transformers")}
    runtime.update(device="cpu", dtype="float32", batch_size=1)
    hardware = {"machine": platform.machine(), "system": platform.system()}
    rendering = {"chat_template": False, "add_special_tokens": True,
                 "do_sample": False, "max_new_tokens": workload["max_new_tokens"]}
    raw = {}
    arms = {}
    for name, location, tokenizer_path in (
            ("reference", args.reference, args.reference_tokenizer),
            ("candidate", args.candidate, args.candidate_tokenizer)):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        artifact = identity(location)
        model = AutoModelForCausalLM.from_pretrained(location, local_files_only=True, dtype=torch.float32).eval()
        rows = []
        with torch.inference_mode():
            for text in workload["texts"]:
                encoded = tokenizer(text, return_tensors="pt")
                count = encoded.input_ids.shape[1] - 1
                loss = model(**encoded, labels=encoded.input_ids).loss.item()
                rows.append({"text": text, "nll": loss, "target_tokens": count})
            prompt = tokenizer(workload["prompt"], return_tensors="pt")
            output = model.generate(**prompt, max_new_tokens=workload["max_new_tokens"],
                                    do_sample=False, pad_token_id=tokenizer.eos_token_id)
        generated = output[0, prompt.input_ids.shape[1]:]
        raw[name] = {"rows": rows, "completion": tokenizer.decode(generated, skip_special_tokens=True),
                     "generated_tokens": len(generated), "artifact": artifact}
        arms[name] = {"artifact": artifact, "tokenizer": identity(tokenizer_path),
            "runtime": runtime, "hardware": hardware, "rendering": rendering,
            "metrics": {"held_out_nll": sum(r["nll"] * r["target_tokens"] for r in rows)
                        / sum(r["target_tokens"] for r in rows)}}
        del model
    raw_path = args.result.with_name("eval-measurements.json")
    write(raw_path, raw)
    write(args.result, {"schema": "actuator.native-evaluation/v1", "status": "completed",
        **arms, "workload": [pin(args.workload)], "evidence": [pin(raw_path)], "reason": None})


def consume(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    selected = json.loads(args.qualified.read_text())
    qualification = args.qualified.with_name("qualification.json")
    if digest_file(qualification) != selected["qualification_sha256"]:
        raise ValueError("qualification changed")
    evidence = json.loads(qualification.read_text())
    if (evidence["status"] != "qualified"
            or selected["artifact"] != evidence["candidate_artifact"]
            or selected["tokenizer"] != evidence["candidate_tokenizer"]):
        raise ValueError("selected model/tokenizer do not match the qualified result")
    artifact = inspect_artifact(selected["artifact"]["path"])
    if artifact.digest != selected["artifact"]["digest"]:
        raise ValueError("qualified artifact changed")
    paired_tokenizer = inspect_artifact(selected["tokenizer"]["path"])
    if paired_tokenizer.digest != selected["tokenizer"]["digest"]:
        raise ValueError("qualified tokenizer changed")
    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(artifact.path, local_files_only=True, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(paired_tokenizer.path, local_files_only=True)
    prompt = tokenizer("A lantern", return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**prompt, max_new_tokens=4, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    generated = output[0, prompt.input_ids.shape[1]:]
    print(json.dumps({"artifact": artifact.as_dict(), "generated_tokens": len(generated),
                      "completion": tokenizer.decode(generated, skip_special_tokens=True)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, options in {"prepare": ["model", "output"],
                          "train": ["input", "tokenizer", "config", "stage-dir", "result"],
                          "evaluate": ["reference", "candidate", "reference-tokenizer",
                                       "candidate-tokenizer", "workload", "result"],
                          "consume": ["qualified"]}.items():
        command = commands.add_parser(name)
        for option in options:
            command.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "evaluate": evaluate, "consume": consume}[args.command](args)


if __name__ == "__main__":
    main()
