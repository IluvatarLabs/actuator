"""Measure the untouched extraction model through native Transformers generation.

Uses the same frozen pack/scorer later transformations consume. No training or
judge model is involved. This is a workload baseline, not a ship certification.
Run as a module from the repo root; the output keeps every completion for review.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import resource
import statistics
import time
from pathlib import Path

from actuator.probes import load_pack
from actuator.probes.rubrics import format_adherence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Pinned local snapshot or exported artifact")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack", default="squad-json-mini")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--grammar", action="store_true", help="Constrain the answer JSON schema")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new path to retain the prior baseline")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pack = load_pack(args.pack)
    torch.manual_seed(0)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=dtype,
    ).to(args.device).eval()
    load_s = time.perf_counter() - started
    grammar = None
    if args.grammar:
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data,
            build_transformers_prefix_allowed_tokens_fn,
        )

        grammar = {"implementation": "lm-format-enforcer",
                   "version": importlib.metadata.version("lm-format-enforcer"),
                   "installation": json.loads(importlib.metadata.distribution(
                       "lm-format-enforcer").read_text("direct_url.json") or "null"),
                   "schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                              "required": ["answer"], "additionalProperties": False}}
        # Reuse the library's immutable tokenizer table; parser state is per request.
        tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()
        elif args.device == "cuda":
            torch.cuda.synchronize()

    rows = []
    with torch.inference_mode():
        for probe in pack.prompts:
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": probe.text}], add_generation_prompt=True,
                tokenize=True, return_tensors="pt", return_dict=True,
            ).to(args.device)
            sync()
            tick = time.perf_counter()
            constrained = {}
            if grammar is not None:
                constrained["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(
                    tokenizer_data, JsonSchemaParser(grammar["schema"]),
                )
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id, **constrained,
            )
            sync()
            elapsed = time.perf_counter() - tick
            generated = output[0, inputs["input_ids"].shape[1]:]
            completion = tokenizer.decode(generated, skip_special_tokens=True)
            rows.append({
                "id": probe.id, "completion": completion, "seconds": elapsed,
                "input_tokens": inputs["input_ids"].shape[1],
                "output_tokens": len(generated),
                "semantic_score": pack.rubric.score_one(completion, probe),
                "json_object_score": format_adherence(completion, "json_object"),
            })
            print(f"{len(rows)}/{len(pack.prompts)} {probe.id} score={rows[-1]['semantic_score']}",
                  flush=True)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # getrusage's units differ by OS. This is process RSS, not GPU peak memory.
    rss_bytes = rss if platform.system() == "Darwin" else rss * 1024
    report = {
        "kind": "workload_baseline", "model": str(Path(args.model).resolve()),
        "pack": pack.as_dict(), "device": args.device, "dtype": str(dtype),
        "runtime": {n: importlib.metadata.version(n) for n in ("torch", "transformers")},
        "profile": {"batch_size": 1, "concurrency": 1, "do_sample": False,
                    "max_new_tokens": args.max_new_tokens, "seed": 0,
                    "chat_template": tokenizer.chat_template, "truncation": False,
                    "grammar_constraint": grammar, "warmup_requests": 0,
                    "model_generation_config": model.generation_config.to_dict()},
        "load_seconds": load_s, "total_seconds": time.perf_counter() - started,
        "median_request_seconds": statistics.median(r["seconds"] for r in rows),
        "peak_process_rss_bytes": rss_bytes,
        "device_peak_memory": None,
        "device_peak_memory_reason": "not measured by this baseline runner",
        "score": pack.score([r["completion"] for r in rows]).as_dict(),
        "json_object_hits": sum(r["json_object_score"] for r in rows), "rows": rows,
        "qualification": "not performed; this records a task baseline only",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "score": report["score"]["fraction"],
                      "seconds": report["total_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
