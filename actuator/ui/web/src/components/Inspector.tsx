import { useEffect, useMemo, useState } from "react";
import type { ActuatorClient } from "../api";
import type {
  ActivityEntry,
  JobSummary,
  RecipeListing,
  SetupDraft,
  TrainPreviewResponse,
  ValidateResponse,
} from "../types";
import { IconCheck, IconCopy, IconRotateCcw, IconSearch, IconX } from "./Icons";

export type InspectorTab = "settings" | "yaml" | "cli" | "activity";

interface InspectorProps {
  client: ActuatorClient;
  draft: SetupDraft;
  activeJob: JobSummary | null;
  viewingRun: boolean;
  changedCount: number;
  initialTab?: InspectorTab;
  onChangeTab?: (tab: InspectorTab) => void;
  onChangeDraft: (patch: Partial<SetupDraft>) => void;
  onResetDefaults: () => void;
  preview: TrainPreviewResponse | null;
  previewError: string | null;
  previewLoading: boolean;
  recipes: RecipeListing | null;
  activity: ActivityEntry[];
  onClose: () => void;
}

function keyValueType(entry: RecipeListing["keys"][number]): "boolean" | "integer" | "number" | "string" {
  const schema = entry.schema;
  const types: string[] = [];
  if (entry.type) types.push(entry.type);
  if (schema?.type) types.push(schema.type);
  if (Array.isArray(schema?.anyOf)) {
    for (const branch of schema.anyOf) {
      if (branch?.type) types.push(branch.type);
    }
  }
  if (types.includes("boolean") || types.includes("bool")) return "boolean";
  if (types.includes("integer") || types.includes("int")) return "integer";
  if (types.includes("number") || types.includes("float")) return "number";
  return "string";
}

export function Inspector({
  client,
  draft,
  activeJob,
  viewingRun,
  changedCount,
  initialTab = "settings",
  onChangeTab,
  onChangeDraft,
  onResetDefaults,
  preview,
  previewError,
  previewLoading,
  recipes,
  activity,
  onClose,
}: InspectorProps) {
  const [tab, setTab] = useState<InspectorTab>(initialTab);
  const [search, setSearch] = useState("");
  const [copied, setCopied] = useState<string | null>(null);
  const [validation, setValidation] = useState<ValidateResponse | null>(null);
  const [validating, setValidating] = useState(false);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);

  const selectTab = (next: InspectorTab) => {
    setTab(next);
    onChangeTab?.(next);
  };

  const setOverride = (key: string, value: unknown) => {
    const next = { ...draft.overrides };
    if (value === "" || value === undefined || value === null) {
      delete next[key];
    } else {
      next[key] = value;
    }
    onChangeDraft({ overrides: next });
  };

  const copyText = async (label: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(label);
      setTimeout(() => setCopied(null), 1600);
    } catch {
      // Clipboard blocked in non-secure context.
    }
  };

  const validateCurrentYaml = async () => {
    if (!preview?.recipe) return;
    setValidating(true);
    try {
      const res = await client.validateRecipe({ source_text: preview.recipe });
      setValidation(res);
    } catch (err) {
      setValidation({
        ok: false,
        valid: false,
        errors: [(err as Error).message],
        warnings: [],
        summary: null,
        refused: null,
      });
    } finally {
      setValidating(false);
    }
  };

  const q = search.trim().toLowerCase();
  const matches = (...terms: string[]) => !q || terms.some((t) => t.toLowerCase().includes(q));

  const filteredSchemaKeys = useMemo(() => {
    if (!recipes?.keys) return [];
    if (!q) return recipes.keys;
    return recipes.keys.filter((k) => {
      const desc = k.schema?.description || k.description || "";
      return (
        k.key.toLowerCase().includes(q) ||
        (k.flag && k.flag.toLowerCase().includes(q)) ||
        desc.toLowerCase().includes(q)
      );
    });
  }, [recipes, q]);

  const activeJobCommand =
    activeJob?.command && activeJob.command.length > 0 ? activeJob.command.join(" ") : null;

  return (
    <aside className="inspector" aria-label="Inspector">
      <div className="inspector-head">
        <div className="inspector-title-group">
          <span className="inspector-title">Inspector</span>
          {!viewingRun && changedCount > 0 && (
            <span className="pill pill-accent">{changedCount} changed</span>
          )}
        </div>
        <div className="inspector-head-actions">
          {!viewingRun && changedCount > 0 && (
            <button
              type="button"
              className="icon-btn-subtle"
              title="Reset settings to defaults"
              aria-label="Reset settings to defaults"
              onClick={onResetDefaults}
            >
              <IconRotateCcw size={13} />
            </button>
          )}
          <button
            type="button"
            className="icon-btn-subtle"
            title="Hide Inspector (⌥⌘0)"
            aria-label="Hide Inspector"
            onClick={onClose}
          >
            <IconX size={14} />
          </button>
        </div>
      </div>

      <div className="tab-bar" role="tablist" aria-label="Inspector tabs">
        {(
          [
            ["settings", viewingRun ? "Details" : "Settings"],
            ["yaml", "Recipe"],
            ["cli", "CLI"],
            ["activity", "Activity"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            className={`tab-btn ${tab === id ? "is-active" : ""}`}
            onClick={() => selectTab(id)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="inspector-body">
        {tab === "settings" && viewingRun && activeJob ? (
          <div className="inspector-stack">
            <div className="field-group">
              <div className="group-label">Run Record</div>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="muted">Kind</span>
                  <strong>{activeJob.kind}</strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Status</span>
                  <strong>
                    {activeJob.status === "finished" && activeJob.exit_code !== 0
                      ? activeJob.cancelled
                        ? "stopped"
                        : `failed (exit ${activeJob.exit_code ?? "?"})`
                      : activeJob.status}
                  </strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Model</span>
                  <strong className="truncate-inline">
                    {String((activeJob.request as Record<string, unknown> | null)?.model || "Auto")}
                  </strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Schedule</span>
                  <strong>
                    {String(
                      (activeJob.request as Record<string, unknown> | null)?.mode ||
                        (activeJob.request as Record<string, unknown> | null)?.recipe ||
                        "balanced",
                    )}
                  </strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Engine</span>
                  <strong>
                    {String(
                      (activeJob.request as Record<string, unknown> | null)?.engine || "actuator",
                    )}
                  </strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Evaluation</span>
                  <strong>
                    {String((activeJob.request as Record<string, unknown> | null)?.eval || "fast")}
                  </strong>
                </div>
              </div>
            </div>
            {activeJob.request &&
              typeof (activeJob.request as Record<string, unknown>).overrides === "object" &&
              Object.keys(
                ((activeJob.request as Record<string, unknown>).overrides as Record<
                  string,
                  unknown
                >) || {},
              ).length > 0 && (
                <div className="field-group">
                  <div className="group-label">Overrides Applied</div>
                  <div className="kv-list">
                    {Object.entries(
                      (activeJob.request as Record<string, unknown>).overrides as Record<
                        string,
                        unknown
                      >,
                    ).map(([k, v]) => (
                      <div key={k} className="kv-row">
                        <code>{k}</code>
                        <strong>{String(v)}</strong>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            <div className="field-group">
              <div className="group-label">Artifacts</div>
              <div className="stack-xs">
                <span className="muted">Report folder</span>
                <code className="code-inline-wrap">{activeJob.report}</code>
              </div>
            </div>
          </div>
        ) : (
          tab === "settings" && (
            <div className="inspector-stack">
              <div className="inspector-search">
                <IconSearch size={13} className="muted" />
                <input
                  className="inspector-search-input"
                  placeholder="Filter settings, flags, or keys…"
                  aria-label="Filter settings"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                {search && (
                  <button
                    type="button"
                    className="icon-btn-subtle"
                    aria-label="Clear filter"
                    onClick={() => setSearch("")}
                  >
                    <IconX size={12} />
                  </button>
                )}
              </div>

              {matches("evaluation", "eval", "ship-gate", "strict", "checkpoint", "rolling") && (
                <div className="field-group">
                  <div className="group-label">Evaluation &amp; Checkpointing</div>
                  <label className="field">
                    <span>Evaluation mode (--eval)</span>
                    <select
                      className="input input-sm"
                      value={draft.evalMode}
                      onChange={(e) =>
                        onChangeDraft({ evalMode: e.target.value as SetupDraft["evalMode"] })
                      }
                    >
                      <option value="fast">Fast in-process (0 extra VRAM)</option>
                      <option value="strict">Strict serialized export check</option>
                      <option value="none">No eval (100% training data)</option>
                    </select>
                  </label>
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={draft.strictGate}
                      onChange={(e) => onChangeDraft({ strictGate: e.target.checked })}
                    />
                    <span>Strict Ship-Gate (block export on regression)</span>
                  </label>
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={draft.rollingCheckpoints}
                      onChange={(e) => onChangeDraft({ rollingCheckpoints: e.target.checked })}
                    />
                    <span>Rolling checkpoints (resume safe)</span>
                  </label>
                </div>
              )}

              {matches("engine", "actuator", "unsloth", "trl", "mlx", "lora", "qlora", "full") && (
                <div className="field-group">
                  <div className="group-label">Engine &amp; Precision</div>
                  <label className="field">
                    <span>Training engine (--engine)</span>
                    <select
                      className="input input-sm"
                      value={draft.engine}
                      onChange={(e) =>
                        onChangeDraft({ engine: e.target.value as SetupDraft["engine"] })
                      }
                    >
                      <option value="actuator">Actuator (default fastpath)</option>
                      <option value="unsloth">Unsloth</option>
                      <option value="trl">TRL (stock)</option>
                      <option value="mlx">Apple Silicon MLX</option>
                    </select>
                  </label>
                  <label className="field">
                    <span>Adaptation mode</span>
                    <select
                      className="input input-sm"
                      value={draft.adaptation}
                      onChange={(e) =>
                        onChangeDraft({ adaptation: e.target.value as SetupDraft["adaptation"] })
                      }
                    >
                      <option value="lora">LoRA (bf16 / fp16)</option>
                      <option value="qlora">QLoRA (4-bit NF4 / Affine4)</option>
                      <option value="full">Full fine-tuning</option>
                    </select>
                  </label>
                </div>
              )}

              {matches("steps", "epochs", "learning", "lr", "length", "rank", "alpha", "lora", "batch") && (
                <div className="field-group">
                  <div className="group-label">Core Hyperparameters</div>
                  <div className="grid-2-tight">
                    <label className="field">
                      <span>Steps</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={1}
                        placeholder="Auto"
                        value={String(draft.overrides["budget.steps"] ?? "")}
                        onChange={(e) =>
                          setOverride("budget.steps", e.target.value ? Number(e.target.value) : "")
                        }
                      />
                    </label>
                    <label className="field">
                      <span>Epochs</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={1}
                        step={1}
                        placeholder="Auto"
                        value={String(draft.overrides["budget.epochs"] ?? "")}
                        onChange={(e) =>
                          setOverride("budget.epochs", e.target.value ? Number(e.target.value) : "")
                        }
                      />
                    </label>
                    <label className="field">
                      <span>Learning rate</span>
                      <input
                        className="input input-sm"
                        type="text"
                        placeholder="2e-4 (SFT)"
                        value={String(draft.overrides["training.learning_rate"] ?? "")}
                        onChange={(e) =>
                          setOverride(
                            "training.learning_rate",
                            e.target.value ? Number(e.target.value) : "",
                          )
                        }
                      />
                    </label>
                    <label className="field">
                      <span>Max length</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={128}
                        step={128}
                        placeholder="2048"
                        value={String(draft.overrides["training.max_length"] ?? "")}
                        onChange={(e) =>
                          setOverride(
                            "training.max_length",
                            e.target.value ? Number(e.target.value) : "",
                          )
                        }
                      />
                    </label>
                    <label className="field">
                      <span>LoRA rank (r)</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={1}
                        step={4}
                        placeholder="16"
                        value={String(draft.overrides["lora.r"] ?? "")}
                        onChange={(e) =>
                          setOverride("lora.r", e.target.value ? Number(e.target.value) : "")
                        }
                      />
                    </label>
                    <label className="field">
                      <span>LoRA alpha</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={1}
                        step={4}
                        placeholder="16"
                        value={String(draft.overrides["lora.alpha"] ?? "")}
                        onChange={(e) =>
                          setOverride("lora.alpha", e.target.value ? Number(e.target.value) : "")
                        }
                      />
                    </label>
                    <label className="field">
                      <span>Per-device batch</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={1}
                        step={1}
                        placeholder="2"
                        value={String(
                          draft.overrides["training.per_device_train_batch_size"] ?? "",
                        )}
                        onChange={(e) =>
                          setOverride(
                            "training.per_device_train_batch_size",
                            e.target.value ? Number(e.target.value) : "",
                          )
                        }
                      />
                    </label>
                    <label className="field">
                      <span>Grad accum</span>
                      <input
                        className="input input-sm"
                        type="number"
                        min={1}
                        step={1}
                        placeholder="4"
                        value={String(
                          draft.overrides["training.gradient_accumulation_steps"] ?? "",
                        )}
                        onChange={(e) =>
                          setOverride(
                            "training.gradient_accumulation_steps",
                            e.target.value ? Number(e.target.value) : "",
                          )
                        }
                      />
                    </label>
                  </div>
                </div>
              )}

              {matches("control", "zclip", "kl", "entropy", "replay", "early", "plateau") && (
                <div className="field-group">
                  <div className="group-label">Closed-Loop Control (Optional)</div>
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={draft.controlSafetyGuard}
                      onChange={(e) => onChangeDraft({ controlSafetyGuard: e.target.checked })}
                    />
                    <span>ZClip + Non-Finite Gradient Guard</span>
                  </label>
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={draft.controlAdaptiveKl}
                      onChange={(e) =>
                        onChangeDraft({
                          controlAdaptiveKl: e.target.checked,
                          controlPreserveKl:
                            e.target.checked && !draft.controlPreserveKl
                              ? "0.1"
                              : draft.controlPreserveKl,
                        })
                      }
                    />
                    <span>Adaptive KL controller (--adaptive-kl)</span>
                  </label>
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={draft.controlEarlyStop}
                      onChange={(e) => onChangeDraft({ controlEarlyStop: e.target.checked })}
                    />
                    <span>Plateau Early-Stop &amp; LR Backoff (--early-stop)</span>
                  </label>
                  <div className="grid-2-tight">
                    <label className="field">
                      <span>KL anchor beta (--preserve-kl)</span>
                      <input
                        className="input input-sm"
                        type="text"
                        placeholder="Off (e.g. 0.1)"
                        value={draft.controlPreserveKl}
                        onChange={(e) => onChangeDraft({ controlPreserveKl: e.target.value })}
                      />
                    </label>
                    <label className="field">
                      <span>Adaptive KL target</span>
                      <input
                        className="input input-sm"
                        type="text"
                        disabled={!draft.controlAdaptiveKl}
                        placeholder="0.15"
                        value={draft.controlAdaptiveKlTarget}
                        onChange={(e) => onChangeDraft({ controlAdaptiveKlTarget: e.target.value })}
                      />
                    </label>
                  </div>
                  <div className="grid-2-tight">
                    <label className="field">
                      <span>Replay dataset</span>
                      <input
                        className="input input-sm"
                        type="text"
                        placeholder="general.jsonl"
                        value={draft.controlReplayDataset}
                        onChange={(e) => onChangeDraft({ controlReplayDataset: e.target.value })}
                      />
                    </label>
                    <label className="field">
                      <span>Replay ratio</span>
                      <input
                        className="input input-sm"
                        type="text"
                        placeholder="e.g. 0.1"
                        value={draft.controlReplayMix}
                        onChange={(e) => onChangeDraft({ controlReplayMix: e.target.value })}
                      />
                    </label>
                  </div>
                </div>
              )}

              {filteredSchemaKeys.length > 0 && (
                <details className="disclosure" open={Boolean(q)}>
                  <summary>All recipe keys ({filteredSchemaKeys.length})</summary>
                  <div className="schema-list">
                    {filteredSchemaKeys.map((k) => {
                      const val = draft.overrides[k.key];
                      const kind = keyValueType(k);
                      const def = k.schema?.default ?? k.default;
                      return (
                        <div key={k.key} className="schema-edit-row">
                          <div className="schema-item">
                            <code>{k.key}</code>
                            <span className="muted">{k.flag || kind}</span>
                          </div>
                          <input
                            className="input input-sm"
                            placeholder={def !== undefined && def !== null ? `Default: ${String(def)}` : "Auto"}
                            value={val === undefined ? "" : String(val)}
                            onChange={(e) => {
                              const raw = e.target.value;
                              if (!raw.trim()) {
                                setOverride(k.key, "");
                              } else if (kind === "integer" || kind === "number") {
                                const n = Number(raw);
                                setOverride(k.key, Number.isFinite(n) ? n : raw);
                              } else if (kind === "boolean") {
                                const low = raw.trim().toLowerCase();
                                if (low === "true") setOverride(k.key, true);
                                else if (low === "false") setOverride(k.key, false);
                                else setOverride(k.key, raw);
                              } else {
                                setOverride(k.key, raw);
                              }
                            }}
                          />
                        </div>
                      );
                    })}
                  </div>
                </details>
              )}
            </div>
          )
        )}

        {tab === "yaml" && (
          <div className="inspector-stack">
            <div className="inspector-toolbar">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!preview?.recipe || validating}
                onClick={() => void validateCurrentYaml()}
              >
                {validating ? "Validating…" : "Validate YAML"}
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!preview?.recipe}
                onClick={() => preview?.recipe && void copyText("yaml", preview.recipe)}
              >
                {copied === "yaml" ? <IconCheck size={13} /> : <IconCopy size={13} />}
                {copied === "yaml" ? "Copied" : "Copy"}
              </button>
            </div>
            {previewError && <div className="banner banner-bad">{previewError}</div>}
            {preview?.refused && (
              <div className="banner banner-bad">
                {preview.refused.message || preview.refused.reason || "Recipe refused."}
              </div>
            )}
            {validation && (
              <div className={`banner ${validation.ok ? "banner-good" : "banner-bad"}`}>
                {validation.ok
                  ? "Recipe YAML is valid."
                  : validation.errors.join(" ") || "Validation failed."}
              </div>
            )}
            {previewLoading ? (
              <div className="skeleton-box">Compiling recipe preview…</div>
            ) : preview?.recipe ? (
              <pre className="code-block">{preview.recipe}</pre>
            ) : (
              <p className="muted">
                Choose examples in Setup to compile a runnable <code>recipe.yaml</code> live.
              </p>
            )}
          </div>
        )}

        {tab === "cli" && (
          <div className="inspector-stack">
            <div className="inspector-toolbar">
              <span className="muted">Exact CLI command</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!activeJobCommand && !preview?.command}
                onClick={() => {
                  const cmd = viewingRun && activeJobCommand ? activeJobCommand : preview?.command;
                  if (cmd) void copyText("cli", cmd);
                }}
              >
                {copied === "cli" ? <IconCheck size={13} /> : <IconCopy size={13} />}
                {copied === "cli" ? "Copied" : "Copy"}
              </button>
            </div>
            <pre className="code-block">
              {(viewingRun && activeJobCommand) ||
                preview?.command ||
                `actuator train <examples.jsonl> --model ${draft.model || "Qwen/Qwen3-4B"} --${draft.preset}`}
            </pre>
            {preview?.split && !viewingRun && (
              <div className="kv-list">
                <div className="kv-row">
                  <span className="muted">Train rows</span>
                  <strong>{preview.split.train ?? "—"}</strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Dev rows</span>
                  <strong>{preview.split.dev ?? "—"}</strong>
                </div>
                <div className="kv-row">
                  <span className="muted">Held-out test rows</span>
                  <strong>{preview.split.unseen ?? "—"}</strong>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "activity" && (
          <div className="inspector-stack">
            {activity.length === 0 ? (
              <p className="muted">Live SSE events appear here as jobs and uploads run.</p>
            ) : (
              <ul className="activity-list">
                {activity.map((item) => (
                  <li key={item.id} className="activity-item">
                    <span className="activity-kind">{item.kind}</span>
                    <span className="activity-msg">{item.summary}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
