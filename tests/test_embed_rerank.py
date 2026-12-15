"""Unit and contract tests for modular embedding & reranker fine-tuning."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from actuator.adapters.embed.eval import (
    compute_auroc,
    compute_pearson,
    compute_rerank_group_metrics,
    compute_rerank_pair_metrics,
    compute_retrieval_metrics,
    compute_similarity_metrics,
    compute_spearman,
)
from actuator.data.rows import split, validate, write_split
from actuator.eval.heldout import HIGHER_IS_BETTER, METRICS, plan as heldout_plan
from actuator.recipes.compat import (
    BLOCK_SPECS,
    check_recipe_compatibility,
    validate_recipe_compatibility,
)
from actuator.recipes.pipeline import local_dataset_path
from actuator.recipes.schema import ApplianceRecipe, EmbedSection, load_recipe, parse_recipe
from actuator.recipes.train import GOAL_WORDS


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_torch_import_purity() -> None:
    """Core embed/rerank modules and CLI parser import cleanly without torch."""
    code = (
        "import sys; "
        "import actuator, actuator.adapters.embed, actuator.adapters.embed.eval, "
        "actuator.recipes.schema, actuator.recipes.compat, actuator.recipes.train; "
        "assert 'torch' not in sys.modules, 'torch leaked'; "
        "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_retrieval_metrics_exact_math() -> None:
    """MRR@10, NDCG@10, and Recall@k match exact information-retrieval definitions."""
    # 3 queries, 3 corpus docs; query i's positive is doc i.
    perfect = [
        [0.9, 0.1, 0.0],
        [0.1, 0.9, 0.0],
        [0.0, 0.1, 0.9],
    ]
    res = compute_retrieval_metrics(perfect, [[0], [1], [2]])
    assert res["mrr@10"] == pytest.approx(1.0)
    assert res["ndcg@10"] == pytest.approx(1.0)
    assert res["recall@1"] == pytest.approx(1.0)
    assert res["recall@5"] == pytest.approx(1.0)
    assert res["per_query_mrr@10"] == [pytest.approx(1.0)] * 3

    # Query 0: rank 1 (RR=1.0); Query 1: rank 2 (RR=0.5); Query 2: rank 3 (RR=1/3)
    mixed = [
        [0.9, 0.2, 0.1],
        [0.9, 0.5, 0.1],
        [0.9, 0.8, 0.2],
    ]
    res_m = compute_retrieval_metrics(mixed, [[0], [1], [2]])
    assert res_m["mrr@10"] == pytest.approx((1.0 + 0.5 + 1.0 / 3.0) / 3.0)
    assert res_m["ndcg@10"] == pytest.approx(
        (1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)) / 3.0
    )
    assert res_m["recall@1"] == pytest.approx(1.0 / 3.0)
    assert res_m["recall@5"] == pytest.approx(1.0)


def test_rerank_group_and_pair_metrics() -> None:
    """Query-grouped reranker metrics score NDCG@10, MRR@10, Recall@1, and AUROC."""
    groups = [
        # Query A: positive ranked first -> NDCG=1, MRR=1, R@1=1
        ("query A", [0.9, 0.2, 0.1], [1.0, 0.0, 0.0]),
        # Query B: positive ranked second -> NDCG=1/log2(3), MRR=0.5, R@1=0
        ("query B", [0.8, 0.5, 0.1], [0.0, 1.0, 0.0]),
    ]
    res = compute_rerank_group_metrics(groups)
    assert res["mrr@10"] == pytest.approx(0.75)
    assert res["ndcg@10"] == pytest.approx((1.0 + 1.0 / math.log2(3)) / 2.0)
    assert res["recall@1"] == pytest.approx(0.5)
    assert len(res["per_query_ndcg@10"]) == 2
    assert 0.5 < res["auroc"] <= 1.0

    pair_res = compute_rerank_pair_metrics([0.1, 0.4, 0.8, 0.9], [0.0, 0.3, 0.7, 1.0])
    assert pair_res["spearman"] == pytest.approx(1.0)
    assert pair_res["accuracy"] == pytest.approx(1.0)
    assert pair_res["auroc"] == pytest.approx(1.0)

    sim_res = compute_similarity_metrics([0.1, 0.5, 0.9], [0.2, 0.5, 0.8])
    assert sim_res["spearman"] == pytest.approx(1.0)
    assert len(sim_res["per_pair_score"]) == 3


def test_correlation_and_auroc_edge_cases() -> None:
    assert compute_spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert compute_spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    assert compute_pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [1.0, 1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [1.0, 1.0, 0.0, 0.0]) == pytest.approx(0.0)
    # Single class -> AUROC is undefined (None)
    assert compute_auroc([0.5, 0.5], [1.0, 1.0]) is None


def test_builtin_embed_and_rerank_examples_validate_and_split_zero_leakage() -> None:
    """Built-in example:tiny-embed and example:tiny-rerank validate cleanly with zero query leakage."""
    embed_path = local_dataset_path("example:tiny-embed")
    rerank_path = local_dataset_path("example:tiny-rerank")
    assert embed_path is not None and embed_path.is_file()
    assert rerank_path is not None and rerank_path.is_file()

    v_embed = validate(embed_path)
    assert v_embed.shape == "retrieval-pairs"
    assert len(v_embed.rows) == 60

    v_rerank = validate(rerank_path)
    assert v_rerank.shape == "scored-pairs"
    assert len(v_rerank.rows) == 60

    # Query-grouped split must never put the same query in both train and unseen
    sp = split(v_rerank.rows, shape=v_rerank.shape, unseen=0.25, dev=0.0, seed=42, group_by="query")
    train_queries = {v_rerank.rows[i]["query"] for i in sp["train"]}
    unseen_queries = {v_rerank.rows[i]["query"] for i in sp["unseen"]}
    assert train_queries.isdisjoint(unseen_queries)
    assert len(unseen_queries) >= 5


def test_heldout_metrics_and_plan_support_embed_and_rerank(tmp_path: Path) -> None:
    assert METRICS["retrieval-pairs"] == "mrr@10"
    assert METRICS["scored-pairs"] == "ndcg@10"
    assert HIGHER_IS_BETTER["mrr@10"] is True
    assert HIGHER_IS_BETTER["ndcg@10"] is True
    assert HIGHER_IS_BETTER["similarity"] is True
    assert "embed" in GOAL_WORDS and "rerank" in GOAL_WORDS

    # Write real splits via write_split() and verify heldout.plan()
    for kind, src_spec, expected_metric in (
        ("embed", "example:tiny-embed", "mrr@10"),
        ("rerank", "example:tiny-rerank", "ndcg@10"),
    ):
        v = validate(local_dataset_path(src_spec))
        parts = split(v.rows, shape=v.shape, seed=42, dev=0.0, unseen=0.25, group_by="query")
        d = tmp_path / kind
        write_split(v, parts, d, source=src_spec, seed=42, fractions={"dev": 0.0, "unseen": 0.25})
        recipe = parse_recipe(
            {
                "model": "BAAI/bge-small-en-v1.5",
                "transform": {"kind": kind, "dataset": str(d / "train.jsonl")},
                "budget": {"epochs": 1},
            }
        )
        planned = heldout_plan(recipe)
        assert planned is not None
        assert planned["metric"] == expected_metric


def test_schema_and_compat_rules_refuse_invalid_embed_rerank_combos() -> None:
    assert "embed" in BLOCK_SPECS and "rerank" in BLOCK_SPECS

    # 1. matryoshka_dims on rerank refused at schema validation
    with pytest.raises(Exception, match="matryoshka|Matryoshka"):
        parse_recipe(
            {
                "model": "BAAI/bge-reranker-base",
                "transform": {
                    "kind": "rerank",
                    "dataset": "example:tiny-rerank",
                    "embed": {"matryoshka_dims": [64, 128]},
                },
                "budget": {"epochs": 1},
            }
        )

    # 2a. engine: mlx & unsloth refused directly at schema validation
    for bad_engine in ("mlx", "unsloth"):
        with pytest.raises(Exception, match=bad_engine):
            parse_recipe(
                {
                    "model": "BAAI/bge-small-en-v1.5",
                    "transform": {"kind": "embed", "dataset": "example:tiny-embed"},
                    "training": {"engine": bad_engine},
                    "budget": {"epochs": 1},
                }
            )

    # 2b. compat.py also refuses mlx/unsloth on duck-typed recipes (belt-and-suspenders for Studio preview)
    from types import SimpleNamespace

    duck_mlx = SimpleNamespace(
        model="BAAI/bge-small-en-v1.5",
        transform=SimpleNamespace(kind="embed", dataset="example:tiny-embed", embed=None, environment=None),
        training=SimpleNamespace(engine="mlx"),
        lora=None,
        quantization=None,
        control=None,
        trainer_args={},
        engine_args={},
        pre_flight=None,
    )
    rep_v = validate_recipe_compatibility(duck_mlx)
    assert not rep_v.ok
    assert any(i.code == "embed_rerank_unsupported_engine" for i in rep_v.findings)
    rep_c = check_recipe_compatibility(duck_mlx)
    assert any(f.rule_id == "embed_rerank_engine_unsupported" and f.blocks_run for f in rep_c.findings)

    # 3. 4-bit quantization without LoRA refused at schema validation AND compat layer
    with pytest.raises(Exception, match="lora"):
        parse_recipe(
            {
                "model": "BAAI/bge-small-en-v1.5",
                "transform": {"kind": "embed", "dataset": "example:tiny-embed"},
                "quantization": "nf4",
                "budget": {"epochs": 1},
            }
        )
    duck_q = SimpleNamespace(
        model="BAAI/bge-small-en-v1.5",
        transform=SimpleNamespace(kind="embed", dataset="example:tiny-embed", embed=None, environment=None),
        training=None,
        lora=None,
        quantization="nf4",
        control=None,
        trainer_args={},
        engine_args={},
        pre_flight=None,
    )
    rep_q = check_recipe_compatibility(duck_q)
    assert any(f.rule_id == "embed_rerank_quantized_requires_lora" and f.blocks_run for f in rep_q.findings)

    # 4. generative control hooks refused on embed/rerank
    r_ctrl = parse_recipe(
        {
            "model": "BAAI/bge-small-en-v1.5",
            "transform": {"kind": "embed", "dataset": "example:tiny-embed"},
            "control": {"preserve_kl": {"beta": 0.1}},
            "budget": {"epochs": 1},
        }
    )
    rep_ctrl = check_recipe_compatibility(r_ctrl)
    assert any(f.rule_id == "embed_rerank_control_unsupported" and f.blocks_run for f in rep_ctrl.findings)

    # 5. valid embed recipe with Matryoshka + LoRA passes cleanly
    r_ok = parse_recipe(
        {
            "model": "BAAI/bge-small-en-v1.5",
            "transform": {
                "kind": "embed",
                "dataset": "example:tiny-embed",
                "embed": EmbedSection(loss="mnrl", matryoshka_dims=[64, 128, 256]),
            },
            "lora": {"r": 8, "alpha": 16},
            "budget": {"epochs": 1},
        }
    )
    assert isinstance(r_ok, ApplianceRecipe)
    assert validate_recipe_compatibility(r_ok).ok
    assert not any(f.blocks_run for f in check_recipe_compatibility(r_ok).findings)


def test_catalog_embed_recipes_and_index_consistent() -> None:
    """All 3 embed catalog recipes parse, validate, and match recipes/catalog/index.json."""
    index_path = REPO_ROOT / "recipes" / "catalog" / "index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert data["count"] == len(data["recipes"]) >= 76
    yaml_paths = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "recipes" / "catalog").rglob("*.yaml")
    )
    assert sorted(r["path"] for r in data["recipes"]) == yaml_paths
    assert "embed" in data["categories"]
    embed_entries = [r for r in data["recipes"] if r["category"] == "embed"]
    assert len(embed_entries) == 3

    for entry in embed_entries:
        yml = REPO_ROOT / entry["path"]
        assert yml.is_file(), f"missing {yml}"
        recipe = load_recipe(yml)
        assert recipe.transform.kind in ("embed", "rerank")
        rep = validate_recipe_compatibility(recipe)
        assert rep.ok, f"{entry['id']} compat failed: {rep.findings}"


def test_cli_dry_run_embed_and_rerank_auto_and_explicit() -> None:
    """CLI dry-run succeeds cleanly without torch or GPU for both embed and rerank."""
    # Explicit embed with Matryoshka + GradCache + prefixes
    proc_e = subprocess.run(
        [
            sys.executable,
            "-m",
            "actuator.cli",
            "train",
            "example:tiny-embed",
            "--goal",
            "embed",
            "--model",
            "BAAI/bge-small-en-v1.5",
            "--embed-loss",
            "cached_mnrl",
            "--embed-mini-batch",
            "16",
            "--matryoshka-dims",
            "64,128,256",
            "--query-prefix",
            "query: ",
            "--document-prefix",
            "passage: ",
            "--dry-run",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_e.returncode == 0, f"STDOUT:\n{proc_e.stdout}\nSTDERR:\n{proc_e.stderr}"
    payload_e = json.loads(proc_e.stdout)
    recipe_e = parse_recipe(yaml.safe_load(payload_e["recipe"]))
    assert recipe_e.transform.kind == "embed"
    assert recipe_e.lora is None
    assert recipe_e.transform.embed is not None
    assert recipe_e.transform.embed.loss == "cached_mnrl"
    assert recipe_e.transform.embed.matryoshka_dims == (64, 128, 256)
    assert recipe_e.transform.embed.mini_batch_size == 16
    assert recipe_e.transform.embed.query_prefix == "query: "
    assert recipe_e.transform.embed.document_prefix == "passage: "

    # Auto-detected rerank from example:tiny-rerank
    proc_r = subprocess.run(
        [
            sys.executable,
            "-m",
            "actuator.cli",
            "train",
            "example:tiny-rerank",
            "--model",
            "BAAI/bge-reranker-base",
            "--dry-run",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_r.returncode == 0, f"STDOUT:\n{proc_r.stdout}\nSTDERR:\n{proc_r.stderr}"
    payload_r = json.loads(proc_r.stdout)
    recipe_r = parse_recipe(yaml.safe_load(payload_r["recipe"]))
    assert recipe_r.transform.kind == "rerank"
    assert recipe_r.lora is None
    # Query-grouped split on 20 queries holds back >= 5 queries (>= 15 rows)
    assert payload_r["split"]["unseen"] >= 15


def test_studio_server_options_and_addons_include_embed_rerank() -> None:
    """Server options expose embed/rerank goals & flags, and addons expose the embed add-on."""
    from actuator.server.addons import ADDONS_BY_NAME
    from actuator.server.jobs import options

    opts = {o["name"]: o for o in options("train")}
    assert "embed" in opts["goal"]["choices"]
    assert "rerank" in opts["goal"]["choices"]
    assert "embed" in opts["goal"]["choice_words"]
    assert "rerank" in opts["goal"]["choice_words"]
    for flag_name in ("embed_loss", "matryoshka_dims", "embed_mini_batch", "query_prefix", "document_prefix"):
        assert flag_name in opts, f"missing train option {flag_name}"

    assert "embed" in ADDONS_BY_NAME


def test_review_regression_guards() -> None:
    """Regression tests for every review finding (sigmoid monotonicity, STS-B scale,
    query-group _sampled, decontamination, GIST --teacher, strict/multi-gpu refusals,
    loader_names, stub scoring, and _catalog_defaults)."""
    import numpy as np
    from actuator.adapters.embed.eval import score_cross_encoder_rows, score_embedding_rows
    from actuator.adapters.embed.trainer import _select_device_and_dtype
    from actuator.adapters.loading import loader_names
    from actuator.data.rows import _prompt_side
    from actuator.eval.heldout import _sampled
    from actuator.recipes.compat import CompatContext
    from actuator.server.api import _catalog_defaults

    # 1. Raw CrossEncoder logits stay monotonic under uniform batch sigmoid (s=0.2 -> sigmoid(0.2)=0.55 >= 0.5)
    pair_logits = compute_rerank_pair_metrics([-2.0, 0.2, 1.5], [0.0, 1.0, 1.0])
    assert pair_logits["accuracy"] == pytest.approx(1.0)

    # 2. STS-B [0, 5] scale produces well-behaved [0, 1] per-pair alignment
    stsb = compute_similarity_metrics([0.2, 0.6, 1.0], [1.0, 3.0, 5.0])
    assert all(0.99 <= v <= 1.0 for v in stsb["per_pair_score"])
    assert stsb["spearman"] == pytest.approx(1.0)

    # 3. _sampled preserves whole query groups on >200-row rerank splits
    from types import SimpleNamespace

    big_rows = [
        {"query": f"q{q}", "document": f"d{q}_{d}", "label": 1.0 if d == 0 else 0.0}
        for q in range(100)
        for d in range(3)
    ]
    _, sampled = _sampled(SimpleNamespace(shape="scored-pairs", rows=big_rows))
    assert len(sampled) <= 200
    from collections import Counter

    counts = Counter(r["query"] for r in sampled)
    assert all(c == 3 for c in counts.values()), f"shattered query groups: {set(counts.values())}"

    # 4. _prompt_side extracts queries for decontamination
    assert _prompt_side({"query": "reset password", "positive": "doc"}, "retrieval-pairs") == ["reset password"]
    assert _prompt_side({"query": "reset password", "document": "doc", "label": 1.0}, "scored-pairs") == ["reset password"]

    # 5. loader_names returns SentenceTransformer / CrossEncoder (not AutoModelForCausalLM)
    assert loader_names("embed")[0] == "SentenceTransformer"
    assert loader_names("rerank")[0] == "CrossEncoder"

    # 6. _select_device_and_dtype works with omitted training: and canonical float32/bfloat16
    r_no_train = parse_recipe(
        {
            "model": "BAAI/bge-small-en-v1.5",
            "transform": {"kind": "embed", "dataset": "example:tiny-embed"},
            "budget": {"epochs": 1},
        }
    )
    _, _, _ = _select_device_and_dtype(r_no_train)
    r_fp32 = parse_recipe(
        {
            "model": "BAAI/bge-small-en-v1.5",
            "transform": {"kind": "embed", "dataset": "example:tiny-embed"},
            "training": {"device": "cpu", "dtype": "float32"},
            "budget": {"epochs": 1},
        }
    )
    assert _select_device_and_dtype(r_fp32)[1:] == (False, False)

    # 7. eval_mode: strict and multi-GPU refused in compat.py for embed/rerank
    r_strict = parse_recipe(
        {
            "model": "BAAI/bge-small-en-v1.5",
            "transform": {"kind": "embed", "dataset": "example:tiny-embed"},
            "eval_mode": "strict",
            "budget": {"epochs": 1},
        }
    )
    rep_strict = check_recipe_compatibility(r_strict)
    assert any(f.rule_id == "embed_rerank_strict_eval_unsupported" and f.blocks_run for f in rep_strict.findings)
    rep_mgpu = check_recipe_compatibility(r_no_train, context=CompatContext(num_processes=2))
    assert any(f.rule_id == "embed_rerank_multi_gpu_unsupported" and f.blocks_run for f in rep_mgpu.findings)

    # 8. GIST --teacher works via schema and CLI --dry-run
    proc_gist = subprocess.run(
        [
            sys.executable,
            "-m",
            "actuator.cli",
            "train",
            "example:tiny-embed",
            "--goal",
            "embed",
            "--model",
            "BAAI/bge-small-en-v1.5",
            "--embed-loss",
            "gist",
            "--teacher",
            "BAAI/bge-large-en-v1.5",
            "--dry-run",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_gist.returncode == 0, proc_gist.stderr or proc_gist.stdout
    recipe_gist = parse_recipe(yaml.safe_load(json.loads(proc_gist.stdout)["recipe"]))
    assert recipe_gist.transform.teacher_model == "BAAI/bge-large-en-v1.5"

    # 9. Stub score_embedding_rows & score_cross_encoder_rows emit empty HeldoutScore.answers
    class _StubEmbed:
        def encode(self, texts, **_kw):
            out = []
            for t in texts:
                v = np.zeros(8, dtype=np.float32)
                v[0 if "alpha" in t else 1] = 1.0
                v[4] = 0.25
                out.append(v)
            return np.stack(out)

    hs_e, det_e = score_embedding_rows(
        _StubEmbed(),
        [
            {"query": "alpha q", "positive": "alpha pos", "negative": "beta neg"},
            {"query": "beta q", "positive": "beta pos", "negative": "alpha neg"},
        ],
        matryoshka_dims=(4,),
    )
    assert hs_e.metric == "mrr@10"
    assert hs_e.answers == ()  # never triggers generative sanity warnings
    assert len(det_e["matryoshka"]) == 2

    class _StubRerank:
        def predict(self, pairs, **_kw):
            return [2.0 if (a.split()[0] == b.split()[0]) else -2.0 for a, b in pairs]

    hs_r, det_r = score_cross_encoder_rows(
        _StubRerank(),
        [
            {"query": "alpha q", "document": "alpha doc", "label": 1.0},
            {"query": "alpha q", "document": "beta doc", "label": 0.0},
            {"query": "beta q", "document": "beta doc", "label": 1.0},
            {"query": "beta q", "document": "alpha doc", "label": 0.0},
        ],
    )
    assert hs_r.metric == "ndcg@10"
    assert hs_r.answers == ()
    assert det_r["ndcg@10"] == pytest.approx(1.0)

    # 10. _catalog_defaults extracts typed embed fields for Studio template gallery
    d1 = _catalog_defaults(str(REPO_ROOT / "recipes" / "catalog" / "embed" / "bge-small-mnrl.yaml"))
    assert d1["embed_loss"] == "cached_mnrl"
    assert d1["embed_mini_batch"] == 16
    d2 = _catalog_defaults(str(REPO_ROOT / "recipes" / "catalog" / "embed" / "qwen3-embedding-matryoshka-lora.yaml"))
    assert d2["embed_loss"] == "cached_mnrl"
    assert d2["matryoshka_dims"]
    assert d2["lora_r"] == 16

