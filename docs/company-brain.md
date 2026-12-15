# Two-Layer Company Brain

Actuator ships a local, pure-Python two-layer Company Brain runtime (`actuator company-brain`, Python SDK, and Stage-0 `acl_filter` / `company_brain` pipeline blocks) that separates **volatile or restricted facts** from **cleared organization workflows and procedures** before any model weights are trained.

---

## 1. Two Explicit Modes

| Mode | Default | What Stays in Retrieval | What Consolidates into Weights / Skills | Revocation & Write Cost |
| --- | --- | --- | --- | --- |
| **`brightendata`** | **Yes (default)** | All `volatile`, `restricted`, and tenant/team-scoped facts (SQL-level ACL pre-filtered) | Only explicitly cleared `weight_eligible: true` `workflow` and `procedure` records matching `target_acl_scope` (`consolidation_rows.jsonl` + Markdown `skill_cards/`) | Instant retrieval tombstone + clean workflow rebuild; zero factual OPSD write overhead |
| **`vtr`** *(Route-to-Remember)* | Opt-in | All records remain queryable under per-principal ACL pre-filtering with isolated KV-prefix keys | Opt-in factual consolidation with upfront write-cost accounting (`~100,000,000` tokens default) | Requires `actuator company-brain revoke <doc_sha>` + full adapter rebuild whenever any consolidated document is retracted |

### Security & Isolation Invariants

- **Fail-closed defaults:** Omitted `weight_eligible` defaults to `false`; omitted `classification` defaults to `restricted`; missing or invalid `acl_scope` tags are refused before persistence.
- **SQL-level ACL pre-filtering:** Retrieval queries filter by the authenticated principal's `allowed_scopes` inside SQLite before any chunk is ranked or returned.
- **Pre-write secret & PII scrubbing:** Credentials, API tokens, PII, and local home-directory paths are scrubbed before persistence (opt out with `--no-scrub` only when intentionally storing sanitized fixtures).
- **Isolated KV-prefix keys & untrusted context framing:** Every query derives a principal- and corpus-epoch-scoped `kv_prefix_key` so caches never cross tenant boundaries, wraps retrieved snippets in untrusted-context framing, and disables tool calls on fallback.
- **Tight local permissions:** Stores (`brain.sqlite3`), exported training rows, manifests, skill cards, and revocation logs are written atomically with owner-only (`0600` / `0700`) permissions.

---

## 2. Quickstart CLI Workflow

Run against the bundled zero-secret sample documents (`examples/company_brain/sample-docs.jsonl`) on macOS, Linux, or Windows with zero GPU and zero Docker required:

```bash
# 1. Ingest mixed-ACL documents (2 cleared org:public workflows/procedures, 1 finance-restricted doc, 1 volatile on-call doc)
actuator company-brain ingest ./examples/company_brain/sample-docs.jsonl \
  --store runs/company-brain/store \
  --json

# 2. Inspect store counts, scopes, classifications, and corpus epoch
actuator company-brain status --store runs/company-brain/store

# 3. Query as a general org:public principal (never sees team:finance documents)
actuator company-brain query "revenue forecast" \
  --store runs/company-brain/store \
  --principal alice \
  --scopes org:public \
  --json

# 4. Query as an authorized finance principal (retrieves team:finance + org:public)
actuator company-brain query "revenue forecast" \
  --store runs/company-brain/store \
  --principal cfo-bot \
  --scopes org:public,team:finance \
  --json

# 5. Preview consolidation write cost and exclusion counts without writing files
actuator company-brain consolidate \
  --store runs/company-brain/store \
  --out runs/company-brain/consolidated \
  --mode vtr \
  --target-acl-scope org:public \
  --dry-run \
  --json

# 6. Export cleared org:public workflows/procedures (brightendata default)
actuator company-brain consolidate \
  --store runs/company-brain/store \
  --out runs/company-brain/consolidated \
  --mode brightendata \
  --target-acl-scope org:public \
  --json

# 7. Revoke a document by SHA-256 (or >=12-char prefix) and mark affected manifests stale
actuator company-brain revoke <doc_sha> \
  --store runs/company-brain/store \
  --runs-dir runs/company-brain \
  --reason "superseded policy" \
  --json
```

---

## 3. Composable Stage-0 Pipeline Blocks (`acl_filter` & `company_brain`)

Use `company_brain` or `acl_filter` as Stage-0 blocks inside any `steps:` `PipelineRecipe`, and pass `dataset: "$company_brain"`, `skald_skill_cards_dir: "$company_brain_skills"`, or `dataset: "$acl_filter"` to downstream `sft`, `sdft`, `sdpo`, or `distill` steps.

Preview and run the starter catalog recipes out of the box:

```bash
# Stage-0 split only (CPU, zero GPU, zero Docker)
actuator run recipes/catalog/harness/company-brain-safe-split.yaml --dry-run
actuator run recipes/catalog/harness/company-brain-safe-split.yaml

# End-to-end Stage-0 split -> Stage-1 SDFT + SKALD weight consolidation (1x 24 GB CUDA GPU, no Docker)
actuator run recipes/catalog/harness/company-brain-sdft-skald.yaml --dry-run
actuator run recipes/catalog/harness/company-brain-sdft-skald.yaml
```

### Stage-1 Weight Consolidation via `sdft` + `SKALD` (`$company_brain` + `$company_brain_skills`)

For the full two-layer consolidation pipeline, see [recipes/catalog/harness/company-brain-sdft-skald.yaml](../recipes/catalog/harness/company-brain-sdft-skald.yaml):

1. **Stage 0 (`company_brain`, `mode: brightendata`):** Ingests mixed-ACL documents (such as `./examples/company_brain/procedural-sops.jsonl`) into the ACL-pre-filtered SQLite store and exports only cleared `weight_eligible: true` `org:public` workflows and procedures to `consolidation_rows.jsonl` (`$company_brain`) and Markdown `skill_cards/` (`$company_brain_skills`). Volatile facts (`ops-oncall-rotation`) and restricted records (`fin-revenue-forecast`) stay strictly in live retrieval.
2. **Stage 1 (`sdft` + `SKALD`):** Runs on-policy self-distillation (TRL `SDFTTrainer`) anchored to the frozen base model (`teacher_model_kind: base`, zero extra teacher VRAM under LoRA). `SKALD` validates every skill card fail-closed against symlink escapes, ACL widening, `weight_eligible: false`, embedded secrets, revoked documents listed in `consolidation_manifest.json`, and benchmark/verifier hint leakage, strips explicit answers, and supplies the abstract procedural card strictly to the teacher view while the student learns to answer from the prompt alone — followed by built-in fast held-out evaluation and canary checks.

### Chaining into Downstream Training

```yaml
run:
  id: company-brain-to-sft
  seed: 42

model: Qwen/Qwen3-4B
acl_scope: org

steps:
  - id: split_brain
    kind: company_brain
    config:
      source: ./examples/company_brain/sample-docs.jsonl
      mode: brightendata
      target_acl_scope: org:public
      scrub_secrets: true

  - id: train_workflows
    kind: sft
    config:
      dataset: "$company_brain"
    recipe:
      transform:
        kind: sft
        dataset: "$company_brain"
      budget:
        epochs: 1

deliver: train_workflows
report: runs/company-brain-to-sft/
```

Pre-load compatibility checks (`actuator validate` and `--dry-run`) enforce:

- **Producer ordering (`company_brain_order` / `acl_filter_order`):** Refuses `$company_brain`, `$company_brain_skills`, or `$acl_filter` if no preceding enabled producer step exists.
- **Skill-card mode check (`$company_brain_skills` + `mode: vtr`):** Refuses `$company_brain_skills` (or `skald_enabled: true` consuming `$company_brain`) when the preceding `company_brain` step runs `mode: vtr`, which removes `skill_cards/`. Switch `company_brain` to `mode: brightendata` or disable `skald_enabled`.
- **No volatile/restricted baking in `brightendata` mode (`volatile_not_weight_eligible`):** Refuses `classification: volatile|restricted` combined with `weight_eligible: true`.
- **Upfront `vtr` write-cost advisory (`company_brain_vtr_write_cost`):** Surfaces the estimated factual OPSD token write cost, per-principal ACL/KV-prefix requirements, and revocation lifecycle before compute is spent.

---

## 4. Lazy Zero-Torch Python SDK

All Company Brain SDK entry points stay lazily imported so `import actuator` and Company Brain calls never load PyTorch:

```python
import actuator

ingested = actuator.company_brain_ingest(
    "runs/company-brain/store",
    "./examples/company_brain/sample-docs.jsonl",
)

reply = actuator.company_brain_query(
    "runs/company-brain/store",
    "What is the deployment checklist?",
    principal_id="eng-user",
    allowed_scopes=["org:public"],
    mode="brightendata",
)
print(reply.to_dict())

manifest = actuator.company_brain_consolidate(
    "runs/company-brain/store",
    "runs/company-brain/consolidated",
    mode="brightendata",
    target_acl_scope="org:public",
)

revoked = actuator.company_brain_revoke(
    "runs/company-brain/store",
    manifest["source_doc_shas"][0],
    runs_dir="runs/company-brain",
    reason="policy retired",
)
```

---

## Next Steps

- Browse all 84 production YAML recipes in [recipes/catalog/](../recipes/catalog/README.md), including [recipes/catalog/harness/company-brain-sdft-skald.yaml](../recipes/catalog/harness/company-brain-sdft-skald.yaml).
- Pair Company Brain skill cards with Stage-1 `sdft` / `sdpo` consolidation and agent-harness co-optimization in the [Agent Harnesses guide](harness.md).
- Inspect the full command index in the [Reference Hub](usage.md).
