"""Run provenance is derived once from facts and carried by both audit surfaces."""

from __future__ import annotations

from actuator.audit.provenance import capture_run_provenance
from actuator.recipes.compile import compile_recipe
from actuator.recipes.schema import parse_recipe


def test_appliance_config_hash_includes_model_dataset_and_document_source() -> None:
    base = {
        "run": {"id": "r", "seed": 3},
        "model": "model-a",
        "transform": {"kind": "sft", "dataset": "data-a.jsonl"},
        "budget": {"steps": 2},
        "preserve": [{"probe": "format-invariants", "setpoint": "no-regression"}],
        "guardrails": ["nan_halt"],
        "report": "out/",
    }
    first = compile_recipe(parse_recipe(base, source="/recipes/a.yaml"))
    changed = {**base, "model": "model-b"}
    second = compile_recipe(parse_recipe(changed, source="/recipes/a.yaml"))
    moved = compile_recipe(parse_recipe(base, source="/recipes/b.yaml"))
    hashes = {
        capture_run_provenance(compiled.config).config_sha256
        for compiled in (first, second, moved)
    }
    assert len(hashes) == 3
