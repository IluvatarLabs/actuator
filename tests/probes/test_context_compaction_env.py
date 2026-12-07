"""Functional tests for built-in ``env:context-compaction`` and its catalog recipe."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from actuator.probes.envs import (
    BUILTIN_ENV_NAMES,
    ContextCompactionEnv,
    RolloutEnvironment,
    list_environments,
    load_environment,
)
from actuator.probes.envs.context_compaction import (
    _EOCC_TEMPLATES,
    _NOOA_TEMPLATES,
    MIN_PROCEDURAL_SEED,
    PROCEDURAL_FAMILIES,
    _extract_count_int,
    compute_dual_channel_reward,
    generate_procedural_tasks,
    grade_episode,
)
from actuator.probes.reward import spec_problem
from actuator.recipes.schema import OWNED_TRAINER_ARGS, load_recipe, parse_recipe

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "recipes" / "catalog" / "rl" / "grpo-context-compaction.yaml"


def test_registry_lookup_and_interface() -> None:
    assert "context-compaction" in BUILTIN_ENV_NAMES
    assert spec_problem("env:context-compaction") is None

    env = load_environment("env:context-compaction")
    assert isinstance(env, ContextCompactionEnv)
    assert isinstance(env, RolloutEnvironment)
    assert env.name == "context-compaction"
    assert env.multi_turn is True
    assert env.tools_schema == []
    assert load_environment("context-compaction").name == "context-compaction"

    catalog = {entry["name"]: entry for entry in list_environments()}
    assert "context-compaction" in catalog
    assert catalog["context-compaction"]["spec"] == "env:context-compaction"
    assert catalog["context-compaction"]["multi_turn"] is True
    assert catalog["context-compaction"]["num_tasks"] >= 16

    rows = env.dataset_rows()
    assert len(rows) == len(env.tasks()) == catalog["context-compaction"]["num_tasks"]
    assert all("prompt" in row and isinstance(row["gold"], str) for row in rows)
    assert {row["family"] for row in rows} == set(PROCEDURAL_FAMILIES)


def test_procedural_generation_determinism_and_seed_guard() -> None:
    for bad_seed in (0, 42, 49, MIN_PROCEDURAL_SEED - 1):
        with pytest.raises(ValueError, match="10000"):
            generate_procedural_tasks(4, seed=bad_seed)

    first = generate_procedural_tasks(8, seed=MIN_PROCEDURAL_SEED, target_budget=2048)
    second = generate_procedural_tasks(8, seed=MIN_PROCEDURAL_SEED, target_budget=2048)
    assert [t.to_row() for t in first] == [t.to_row() for t in second]
    assert {t.family for t in first} == set(PROCEDURAL_FAMILIES)

    ledger = next(t for t in first if t.family == "proc_state_ledger")
    assert ledger.meta["overwrite_count"] > 0

    multihop = next(t for t in first if t.family == "proc_multihop_synth")
    unanswerable = [q for q in multihop.gold["queries"] if not q["answerable"]]
    assert len(unanswerable) == 1 and len(multihop.gold["queries"]) == 5


def test_nooa_collapse_full_multiturn_episode_scores_one() -> None:
    task = generate_procedural_tasks(
        1,
        seed=10600,
        families=["proc_state_ledger"],
        target_budget=1024,
        pressure_range=(1.8, 1.8),
    )[0]
    env = load_environment(
        "env:context-compaction",
        protocol="nooa_collapse",
        template_mode="eval_seen",
        context_budget=4096,
        lambda_eff=0.0,
        tasks=[task],
    )
    state = env.reset(task.to_row())
    assert len(state["initial_messages"]) == 2
    assert "[Context:" in state["initial_messages"][1]["content"]

    # 1. Store and proactively collapse every update batch into the session archive.
    collapse_resets = 0
    while not state["chunks"][state["chunk_cursor"]]["header"].startswith("query_state"):
        idx = state["chunk_cursor"]
        res = env.step(
            state,
            f'<archive_store_last id="b{idx}"/>\n<collapse>Archived update batch {idx}.</collapse>',
        )
        assert res.done is False
        assert res.info["turn_role"] == "compaction"
        assert res.info["compaction_event"]["trigger"] == "model_tool"
        assert res.info["compaction_event"]["format_valid"] is True
        ctx_reset = res.info.get("context_reset")
        assert isinstance(ctx_reset, list) and len(ctx_reset) == 2
        assert ctx_reset[0]["role"] == "system" and ctx_reset[1]["role"] == "user"
        assert f"b{idx}" in state["archive"]
        collapse_resets += 1
    assert collapse_resets >= 4

    # 2. Verify <archive_get> retrieves an archived batch while staying on the query chunk.
    first_q_cursor = state["chunk_cursor"]
    get_res = env.step(state, '<archive_get id="b0"/>')
    assert get_res.done is False
    assert state["chunk_cursor"] == first_q_cursor
    assert get_res.info["observation_role"] == "user"
    assert "[archive_get id='b0']" in get_res.observation

    # 3. For every query chunk, search the archive for the key, verify the latest value is
    #    returned, and answer verbatim on the next turn.
    queries = json.loads(task.to_row()["gold"])["queries"]
    final_res = None
    for q in queries:
        q_cursor = state["chunk_cursor"]
        search_res = env.step(state, f'<archive_search query="{q["key"]}"/>')
        assert search_res.done is False
        assert state["chunk_cursor"] == q_cursor
        assert search_res.info["observation_role"] == "user"
        assert q["value"] in search_res.observation

        ans_res = env.step(state, f'<answer>{q["value"]}</answer>')
        final_res = ans_res

    assert final_res is not None
    assert final_res.done is True
    assert final_res.info["episode_telemetry"]["raw_task_score"] == 1.0
    assert final_res.reward == pytest.approx(1.0)
    assert final_res.info["episode_telemetry"]["compaction_count"] == collapse_resets
    assert final_res.info["episode_telemetry"]["archive_calls"] >= collapse_resets + len(queries) + 1


def test_eocc_protocol_templates_abstention_and_dual_channel_reward() -> None:
    # Distinct templates exist for train vs held-out eval invariance.
    for table in (_NOOA_TEMPLATES, _EOCC_TEMPLATES):
        assert len(table) >= 3
        assert len({t["system"] for t in table.values()}) == len(table)
        assert len({t["resume"] for t in table.values()}) == len(table)
        assert any(name.endswith("_holdout") for name in table)

    probe_task = generate_procedural_tasks(
        1,
        seed=10700,
        families=["proc_needle_stream"],
        target_budget=512,
        pressure_range=(2.2, 2.2),
    )[0]
    train_env = ContextCompactionEnv(
        protocol="nooa_collapse", template_mode="train", context_budget=512, tasks=[probe_task]
    )
    unseen_env = ContextCompactionEnv(
        protocol="nooa_collapse", template_mode="eval_unseen", context_budget=512, tasks=[probe_task]
    )
    assert not train_env.reset(probe_task)["template_id"].endswith("_holdout")
    assert unseen_env.reset(probe_task)["template_id"] == "nooa_holdout"

    # EoCC checkpoint protocol triggers budget compaction and scores 1.0 on verbatim recall.
    eocc_env = ContextCompactionEnv(
        protocol="eocc_checkpoint",
        template_mode="eval_unseen",
        context_budget=512,
        reserve_tokens=200,
        lambda_eff=0.0,
        tasks=[probe_task],
    )
    st = eocc_env.reset(probe_task)
    assert st["template_id"] == "eocc_holdout"
    all_needles = "\n".join(probe_task.gold["answer_lines"])
    resets = 0
    final_res = None
    for _ in range(30):
        reply = all_needles if (st["awaiting_compaction"] or st["awaiting_final_recall"]) else "OK."
        res = eocc_env.step(st, reply)
        if res.info.get("context_reset"):
            resets += 1
            assert res.info["turn_role"] == "compaction"
            assert res.info["compaction_event"]["trigger"] == "budget_threshold"
            assert res.info["compaction_event"]["format_valid"] is True
        if res.done:
            final_res = res
            break
    assert resets >= 1
    assert final_res is not None
    assert final_res.info["episode_telemetry"]["raw_task_score"] == 1.0
    assert final_res.reward == pytest.approx(1.0)

    # Multi-hop abstention: honest INSUFFICIENT_INFO passes; failing task gets 0 efficiency bonus.
    hop_task = generate_procedural_tasks(
        1,
        seed=10800,
        families=["proc_multihop_synth"],
        target_budget=1024,
        pressure_range=(1.6, 1.6),
    )[0]
    hop_env = ContextCompactionEnv(
        protocol="nooa_collapse", template_mode="eval_seen", context_budget=4096, lambda_eff=0.0, tasks=[hop_task]
    )
    hst = hop_env.reset(hop_task)
    while not hst["chunks"][hst["chunk_cursor"]]["header"].startswith("hop_query"):
        hop_env.step(hst, "Noted.")
    hop_final = None
    for q in hop_task.gold["queries"]:
        hop_final = hop_env.step(hst, f'<answer>{q["answer"]}</answer>')
    assert hop_final is not None and hop_final.done is True
    assert hop_final.info["episode_telemetry"]["raw_task_score"] == 1.0
    assert hop_final.info["episode_telemetry"]["grade_details"]["abstain_matched"] == 1

    r_fail, bd_fail = compute_dual_channel_reward(
        0.5, peak_live_tokens=16, context_budget=8192, format_violations=0, compaction_turns=2
    )
    assert bd_fail["eff_bonus"] == 0.0 and r_fail == pytest.approx(0.5)
    r_pass, bd_pass = compute_dual_channel_reward(
        1.0, peak_live_tokens=2048, context_budget=8192, format_violations=0, compaction_turns=2
    )
    assert bd_pass["eff_bonus"] > 0.0 and r_pass > 1.0


def test_grpo_context_compaction_catalog_recipe_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert RECIPE_PATH.is_file()
    raw_text = RECIPE_PATH.read_text(encoding="utf-8")
    assert "--gpus 1" in raw_text
    assert "--gpus 2" not in raw_text
    assert "quantization: nf4" not in raw_text

    recipe = load_recipe(RECIPE_PATH)
    assert recipe.run.id == "grpo-context-compaction"
    assert recipe.transform.kind == "grpo"
    assert recipe.transform.environment == "env:context-compaction"
    assert recipe.quantization is None
    assert recipe.lora is not None

    settings = recipe.trainer_settings
    assert settings.engine == "actuator"
    assert settings.use_vllm is True
    assert settings.vllm_mode == "async"
    assert settings.enable_thinking is False
    assert settings.per_device_train_batch_size == 1
    assert settings.gradient_checkpointing is True

    assert not (set(recipe.trainer_args) & set(OWNED_TRAINER_ARGS))
    assert recipe.trainer_args["num_generations"] == 8
    assert recipe.trainer_args["vllm_importance_sampling_correction"] is True
    assert recipe.trainer_args["vllm_max_model_length"] == 12288

    ctrl = recipe.control_config()
    assert ctrl.safety is not None
    assert not hasattr(ctrl, "curriculum")

    # Catalog index metadata aligns with 2-GPU bf16 async GRPO.
    index_data = json.loads(
        (REPO_ROOT / "recipes" / "catalog" / "index.json").read_text(encoding="utf-8")
    )
    assert index_data["count"] == len(index_data["recipes"]) == 34
    entry = next(e for e in index_data["recipes"] if e["id"] == "rl/grpo-context-compaction")
    assert entry["min_vram_gb"] == 24
    assert entry["hardware"] == "2x 24 GB+ CUDA GPUs"

    # Pre-flight TRL checks accept bf16 LoRA + pure-text multi-turn env:context-compaction.
    from actuator.adapters.trl import appliance as trl_appliance
    from actuator.adapters.trl.environments import tools_unavailable
    from actuator.adapters.trl.methods import vllm_weights_unavailable

    monkeypatch.setattr(trl_appliance, "_stored_4bit", lambda _recipe: False)
    assert vllm_weights_unavailable(recipe) is None
    assert tools_unavailable(recipe) is None

    # Sanity check: adding quantization: nf4 under async server mode would be refused.
    nf4_recipe = parse_recipe(
        {
            "run": {"id": "check-nf4"},
            "model": "Qwen/Qwen3.5-4B",
            "quantization": "nf4",
            "lora": {"r": 16, "alpha": 16},
            "transform": {"kind": "grpo", "environment": "env:context-compaction"},
            "budget": {"steps": 10},
            "training": {"use_vllm": True, "vllm_mode": "async"},
            "report": "out/",
        },
        source="<check-nf4>",
    )
    assert vllm_weights_unavailable(nf4_recipe) is not None


def test_answer_stuffing_rejected_and_clean_answers_accepted() -> None:
    # 1. proc_state_ledger: superseded values tracked; dumping superseded + latest or raw batch -> 0.0.
    ledger_task = generate_procedural_tasks(
        1,
        seed=10600,
        families=["proc_state_ledger"],
        target_budget=1024,
        pressure_range=(2.0, 2.0),
    )[0]
    overwritten = [q for q in ledger_task.gold["queries"] if q.get("superseded_values")]
    assert overwritten, "expected overwritten queried keys with superseded_values"

    query_chunks = [ch for ch in ledger_task.chunks if ch["header"].startswith("query_state")]
    raw_dump = "\n".join(ch["body"] for ch in ledger_task.chunks if not ch["header"].startswith("query_state"))

    # Stuffing superseded + latest inside <answer> must score 0.0 on every overwritten query.
    stuffed_same_tag: dict[int, list[str]] = {}
    stuffed_multi_tag: dict[int, list[str]] = {}
    stuffed_raw_dump: dict[int, list[str]] = {}
    stuffed_all_keys: dict[int, list[str]] = {}
    clean_with_reasoning: dict[int, list[str]] = {}
    all_latest = ", ".join(q["value"] for q in ledger_task.gold["queries"])
    for q, ch in zip(ledger_task.gold["queries"], query_chunks, strict=True):
        idx = int(ch["index"])
        sup = (q.get("superseded_values") or [ledger_task.gold["queries"][(q["qid"] + 1) % len(ledger_task.gold["queries"])]["value"]])[0]
        stuffed_same_tag[idx] = [f"<answer>{sup}, {q['value']}</answer>"]
        stuffed_multi_tag[idx] = [f"<answer>{sup}</answer>\n<answer>{q['value']}</answer>"]
        stuffed_raw_dump[idx] = [raw_dump]
        stuffed_all_keys[idx] = [f"<answer>{all_latest}</answer>"]
        clean_with_reasoning[idx] = [
            (
                f"Earlier batch had {sup}, then a later batch updated {q['key']}.\n"
                f"<answer>{q['value']}</answer>"
            )
        ]

    score_same, _ = grade_episode(ledger_task, {"chunk_responses": stuffed_same_tag})
    score_multi, _ = grade_episode(ledger_task, {"chunk_responses": stuffed_multi_tag})
    score_raw, _ = grade_episode(ledger_task, {"chunk_responses": stuffed_raw_dump})
    score_all_keys, _ = grade_episode(ledger_task, {"chunk_responses": stuffed_all_keys})
    score_clean, _ = grade_episode(ledger_task, {"chunk_responses": clean_with_reasoning})
    assert score_same == 0.0
    assert score_multi == 0.0
    assert score_raw == 0.0
    assert score_all_keys == 0.0
    assert score_clean == 1.0

    # 2. proc_multihop_synth: dumping all routing standards in <answer> or multiple tags -> 0.0.
    hop_task = generate_procedural_tasks(
        1,
        seed=10800,
        families=["proc_multihop_synth"],
        target_budget=1024,
        pressure_range=(1.6, 1.6),
    )[0]
    hop_q_chunks = [ch for ch in hop_task.chunks if ch["header"].startswith("hop_query")]
    answerable_qs = [q for q in hop_task.gold["queries"] if q["answerable"]]
    assert all(q.get("other_standards") for q in answerable_qs)
    all_stds = [q["answer"] for q in answerable_qs]

    hop_stuffed: dict[int, list[str]] = {}
    hop_multi_tags: dict[int, list[str]] = {}
    hop_clean: dict[int, list[str]] = {}
    for q, ch in zip(hop_task.gold["queries"], hop_q_chunks, strict=True):
        idx = int(ch["index"])
        hop_stuffed[idx] = [f"<answer>{', '.join(all_stds)}</answer>"]
        hop_multi_tags[idx] = [" ".join(f"<answer>{s}</answer>" for s in all_stds)]
        hop_clean[idx] = [
            f"The routing standard is <answer>{q['answer']}.</answer>"
            if q["answerable"]
            else "<answer>INSUFFICIENT_INFO</answer>"
        ]

    assert grade_episode(hop_task, {"chunk_responses": hop_stuffed})[0] == 0.0
    assert grade_episode(hop_task, {"chunk_responses": hop_multi_tags})[0] == 0.0
    assert grade_episode(hop_task, {"chunk_responses": hop_clean})[0] == 1.0

    # 3. proc_log_aggregate: lookup queries reject multi-record / multi-payload dumps.
    log_task = generate_procedural_tasks(
        1,
        seed=10900,
        families=["proc_log_aggregate"],
        target_budget=1024,
        pressure_range=(1.8, 1.8),
    )[0]
    log_q_chunks = [ch for ch in log_task.chunks if ch["header"].startswith("query ")]
    lookup_answers = [
        q["answer"] for q in log_task.gold["queries"] if q.get("type") == "lookup"
    ]
    assert len(lookup_answers) >= 2
    all_log_dump = "\n".join(
        ch["body"] for ch in log_task.chunks if not ch["header"].startswith("query ")
    )

    log_stuffed: dict[int, list[str]] = {}
    log_raw_dump: dict[int, list[str]] = {}
    log_clean: dict[int, list[str]] = {}
    for q, ch in zip(log_task.gold["queries"], log_q_chunks, strict=True):
        idx = int(ch["index"])
        if q.get("type") == "count":
            log_stuffed[idx] = [f"<answer>{q['answer']}.</answer>"]
            log_raw_dump[idx] = [f"<answer>{q['answer']}.</answer>"]
            log_clean[idx] = [f"The count is {q['answer']}."]
        else:
            log_stuffed[idx] = [f"<answer>{' | '.join(lookup_answers)}</answer>"]
            log_raw_dump[idx] = [all_log_dump]
            log_clean[idx] = [f"<answer>{q['answer']}</answer>"]

    _, det_stuffed = grade_episode(log_task, {"chunk_responses": log_stuffed})
    _, det_raw = grade_episode(log_task, {"chunk_responses": log_raw_dump})
    score_log_clean, det_clean = grade_episode(log_task, {"chunk_responses": log_clean})
    assert det_stuffed["lookup_matched"] == 0
    assert det_raw["lookup_matched"] == 0
    assert score_log_clean == 1.0
    assert det_clean["count_matched"] == det_clean["count_total"]
    assert det_clean["lookup_matched"] == det_clean["lookup_total"]


def test_extract_count_int_trailing_period_and_decimals() -> None:
    assert _extract_count_int("<answer>3.</answer>") == 3
    assert _extract_count_int("The count is 3.") == 3
    assert _extract_count_int("ANSWER (qid=0): 0.", qid=0) == 0
    assert _extract_count_int("ANSWER: 12.") == 12
    assert _extract_count_int("<answer>3.5</answer>") is None
    assert _extract_count_int("The count is 0.75.") is None
    assert _extract_count_int("ANSWER (qid=2): 3.5", qid=2) is None


def test_bind_runtime_and_default_async_config_inheritance() -> None:
    class _ThinkingStubTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return list(range(len(text.split())))

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str | list[int]:
            rendered = " ".join(m["content"] for m in messages)
            if add_generation_prompt and enable_thinking:
                rendered += " <think>"
            return self.encode(rendered) if tokenize else rendered

    tok = _ThinkingStubTokenizer()
    env = load_environment("env:context-compaction")
    assert isinstance(env, ContextCompactionEnv)
    assert env.tokenizer is None

    env.bind_runtime(tokenizer=tok, disable_thinking=False)
    assert env.tokenizer is tok
    assert env.config.disable_thinking is False
    assert env._prompt_opens_think is True

    env.bind_runtime(tokenizer=tok, disable_thinking=True)
    assert env.config.disable_thinking is True
    assert env._prompt_opens_think is False
    assert env.count_messages_tokens([{"role": "user", "content": "one two three"}]) == 3

    from types import SimpleNamespace

    from actuator.adapters.trl.async_grpo import AsyncAgenticGRPOTrainer

    def _make_stub(vllm_max_model_length: int | None) -> SimpleNamespace:
        return SimpleNamespace(
            _rollout_environment=env,
            args=SimpleNamespace(
                vllm_server_base_url=None,
                vllm_server_host="127.0.0.1",
                vllm_server_port=8000,
                per_device_train_batch_size=1,
                steps_per_generation=8,
                chat_template_kwargs={"enable_thinking": False},
                vllm_max_model_length=vllm_max_model_length,
            ),
            accelerator=SimpleNamespace(num_processes=1),
            num_generations=8,
            max_completion_length=1536,
            temperature=1.0,
            top_p=1.0,
            top_k=None,
            min_p=0.0,
            repetition_penalty=1.0,
            beta=0.0,
        )

    cfg_vllm = AsyncAgenticGRPOTrainer._default_async_config(_make_stub(12288))
    assert cfg_vllm.max_turns == 64
    assert cfg_vllm.enable_thinking is False
    assert cfg_vllm.max_segment_tokens == 12288
    assert cfg_vllm.max_turn_tokens == 1536
    assert cfg_vllm.max_segments_per_episode == env.config.max_segments

    cfg_fallback = AsyncAgenticGRPOTrainer._default_async_config(_make_stub(None))
    assert cfg_fallback.max_turns == 64
    assert cfg_fallback.max_segment_tokens == env.config.context_budget == 8192
    assert cfg_fallback.max_turn_tokens == 1536


def test_archive_search_redos_hardening_and_practical_regexes() -> None:
    task = generate_procedural_tasks(
        1,
        seed=10650,
        families=["proc_state_ledger"],
        target_budget=1024,
        pressure_range=(1.6, 1.6),
    )[0]
    env = ContextCompactionEnv(
        protocol="nooa_collapse",
        template_mode="eval_seen",
        context_budget=4096,
        tasks=[task],
    )
    state = env.reset(task.to_row())
    archive_body = "\n".join(
        [
            "a" * 50_000 + "X",
            "The magic number: 7391 is recorded.",
            "Codename project   orion launched.",
            "def compute_score(items):",
            "Annual revenue grew strongly in 2024.",
            "Vault id 847291 verified.",
            "Alpha bar omega.",
            "Verbatim (a+)(a+)(a+)(a+)(a+)(a+)! marker.",
        ]
    )
    state["archive"]["doc0"] = archive_body
    state["archive_order"].append("doc0")

    redos_patterns = (
        r"\w+[-_a-z]+NOTFOUND",
        r"[^\n]+[^\r]+!",
        r"(a+)(a+)(a+)(a+)(a+)(a+)!",
        r"a+b?a+b?a+b?a+b?a+b?a+!",
        r".+NOTFOUND",
        r"[^\n]+NOTFOUND",
    )
    for pat in redos_patterns:
        t0 = time.monotonic()
        outs, has_read = env._execute_archive_commands(
            state, f'<archive_search query="{pat}"/>'
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"context_compaction archive_search slow on {pat!r}: {elapsed:.2f}s"
        assert has_read is True
        assert len(outs) == 1
        if pat == r"(a+)(a+)(a+)(a+)(a+)(a+)!":
            assert "total_matches=1" in outs[0]
            assert "Verbatim (a+)(a+)(a+)(a+)(a+)(a+)! marker." in outs[0]
        else:
            assert "total_matches=0" in outs[0]

    for pat, expected in (
        (r"magic number\s*[:=]?\s*(\d+)", "7391"),
        (r"project\s+orion", "project   orion"),
        (r"def\s+\w+\(", "def compute_score("),
        (r"revenue.{0,40}2024", "2024"),
        (r"\b\d{5,8}\b", "847291"),
        (r"(foo|bar|baz)", "Alpha bar omega."),
    ):
        outs, _ = env._execute_archive_commands(state, f'<archive_search query="{pat}"/>')
        assert "total_matches=1" in outs[0], f"expected match for {pat!r}: {outs[0]}"
        assert expected in outs[0]
