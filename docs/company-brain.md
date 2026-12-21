# Two-Layer Company Brain

Actuator includes a local, pure-Python two-layer Company Brain runtime (`actuator company-brain`, Python SDK, and Stage-0 `acl_filter` / `company_brain` pipeline blocks). It separates volatile or restricted facts from cleared organization workflows and procedures before any model weights are trained.

## 1. Safe Split Architecture (`brightendata`)

| Layer | Stored Content | Access Control & Lifecycle |
| --- | --- | --- |
| **Live Retrieval Store (`brain.sqlite3`)** | All `volatile`, `restricted`, and tenant- or team-scoped documents (`.jsonl`, `.json`, `.md`, `.txt`, `.docx`, `.pdf`) | SQL-level ACL pre-filtering (`WHERE revoked = 0 AND acl_scope IN (...)`) before full-text ranking, with instant tombstone revocation |
| **Consolidated Weights & Skill Cards** | Only cleared `weight_eligible: true` `workflow` and `procedure` records matching `target_acl_scope` (`consolidation_rows.jsonl` and Markdown `skill_cards/`) | Revocation atomically purges revoked rows from `consolidation_rows.jsonl`, deletes revoked skill cards, and marks `consolidation_manifest.json` `"revoked_pending_rebuild"` so downstream `SKALD` refuses stale cards until rebuilt |

### Security, Ingestion & Isolation Invariants

- **Fail-closed defaults:** Omitted `weight_eligible` defaults to `false`. Omitted `classification` defaults to `restricted`. Missing or invalid `acl_scope` tags are rejected before write.
- **SQL-level ACL pre-filtering:** Retrieval queries filter by the principal's validated `allowed_scopes` inside SQLite before any chunk is ranked or returned.
- **Document ingestion with pre-write redaction:** Ingests `.jsonl`, `.json`, `.md`, `.txt`, `.docx` (stdlib OOXML extraction), and `.pdf` (optional `pip install "actuator-train[documents]"` or `pypdf`). All extracted text passes through `actuator.net.redact` to scrub credentials, API tokens, customer PII, and home paths before persistence. Pass `--no-scrub` only for pre-sanitized fixtures.
- **Untrusted context framing:** Retrieved snippets are wrapped in `<untrusted_context>` tags with breakout escaping, and tool calls stay disabled during retrieval-grounded generation.
- **Local permissions and atomic revocation:** Stores (`brain.sqlite3`), exported training rows, manifests, skill cards, and revocation logs are written atomically with owner-only (`0600` / `0700`) permissions. Revoked content hashes are tombstoned so revoked documents cannot be re-ingested.

## 2. Quickstart CLI Workflow

Run the workflow against the bundled sample documents (`examples/company_brain/sample-docs.jsonl`) on macOS, Linux, or Windows. No GPU or Docker is required.

```bash
# 1. Ingest mixed-ACL documents (2 cleared org:public workflows/procedures, 1 finance-restricted doc, 1 volatile on-call doc)
actuator company-brain ingest ./examples/company_brain/sample-docs.jsonl \
  --store runs/company-brain/store \
  --json

# 2. Inspect store counts, scopes, classifications, and corpus epoch
actuator company-brain status --store runs/company-brain/store

# 3. Query as a general org:public principal (cannot see team:finance documents)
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

# 5. Preview eligible and excluded counts without writing files
actuator company-brain consolidate \
  --store runs/company-brain/store \
  --out runs/company-brain/consolidated \
  --mode brightendata \
  --target-acl-scope org:public \
  --dry-run \
  --json

# 6. Export cleared org:public workflows and procedures
actuator company-brain consolidate \
  --store runs/company-brain/store \
  --out runs/company-brain/consolidated \
  --mode brightendata \
  --target-acl-scope org:public \
  --json

# 7. Revoke a document by SHA-256 (or >=12-char prefix), purging consolidated rows and invalidating manifests
actuator company-brain revoke <doc_sha> \
  --store runs/company-brain/store \
  --runs-dir runs/company-brain \
  --reason "superseded policy" \
  --json
```

## 3. Stage-0 Pipeline Blocks (`acl_filter` & `company_brain`)

Use `company_brain` or `acl_filter` as Stage-0 blocks inside any `steps:` `PipelineRecipe`. Pass `dataset: "$company_brain"`, `skald_skill_cards_dir: "$company_brain_skills"`, or `dataset: "$acl_filter"` to downstream `sft`, `sdft`, `sdpo`, or `distill` steps.

```bash
# Stage-0 split only (CPU, no GPU, no Docker)
actuator run recipes/catalog/harness/company-brain-safe-split.yaml --dry-run
actuator run recipes/catalog/harness/company-brain-safe-split.yaml

# Stage-0 split -> Stage-1 SDFT + SKALD weight consolidation (1x 24 GB CUDA GPU, no Docker)
actuator run recipes/catalog/harness/company-brain-sdft-skald.yaml --dry-run
actuator run recipes/catalog/harness/company-brain-sdft-skald.yaml
```

### Stage-1 Weight Consolidation via `sdft` + `SKALD`

See [recipes/catalog/harness/company-brain-sdft-skald.yaml](../recipes/catalog/harness/company-brain-sdft-skald.yaml) for the full pipeline:

1. **Stage 0 (`company_brain`, `mode: brightendata`):** Ingests mixed-ACL documents (such as `./examples/company_brain/procedural-sops.jsonl`) into SQLite. Exports only cleared `weight_eligible: true` `org:public` workflows and procedures to `consolidation_rows.jsonl` (`$company_brain`) and Markdown `skill_cards/` (`$company_brain_skills`). Volatile and restricted records stay in live retrieval only.
2. **Stage 1 (`sdft` + `SKALD`):** Runs on-policy self-distillation anchored to the frozen base model (`teacher_model_kind: base`). `SKALD` validates every skill card fail-closed against symlink escapes, ACL widening, `weight_eligible: false`, embedded secrets, revoked documents (`status != "active"` in `consolidation_manifest.json`), and benchmark hint leakage. Abstract procedural cards go only to the teacher view; the student learns from the prompt alone.

Pre-load compatibility checks (`actuator validate` and `--dry-run`) enforce two rules:

- **Producer ordering (`company_brain_order` / `acl_filter_order`):** Refuses `$company_brain`, `$company_brain_skills`, or `$acl_filter` without an earlier enabled producer step.
- **No volatile or restricted baking (`volatile_not_weight_eligible`):** Refuses `classification: volatile|restricted` combined with `weight_eligible: true`.

## 4. Lazy Zero-Torch Python SDK

All Company Brain SDK entry points are lazily imported so `import actuator` and Company Brain calls never load PyTorch:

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
)
print(reply.to_dict())

manifest = actuator.company_brain_consolidate(
    "runs/company-brain/store",
    "runs/company-brain/consolidated",
    target_acl_scope="org:public",
)

revoked = actuator.company_brain_revoke(
    "runs/company-brain/store",
    manifest["source_doc_shas"][0],
    runs_dir="runs/company-brain",
    reason="policy retired",
)
```

## Next Steps

- Browse YAML recipes in [recipes/catalog/](../recipes/catalog/README.md), including [recipes/catalog/harness/company-brain-sdft-skald.yaml](../recipes/catalog/harness/company-brain-sdft-skald.yaml).
- Pair Company Brain skill cards with Stage-1 `sdft` / `sdpo` consolidation and agent-harness co-optimization in the [Agent Harnesses guide](harness.md).
- See all CLI commands in the [Reference Hub](usage.md).
