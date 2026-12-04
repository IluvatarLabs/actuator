import { useState } from "react";
import type { ActuatorClient } from "../api";
import type {
  ActivityEntry,
  RecipeListing,
  SetupDraft,
  TrainPreviewResponse,
  ValidateResponse,
} from "../types";
import { IconCheck, IconCopy } from "./Icons";

type InspectorTab = "settings" | "yaml" | "cli" | "activity";

interface InspectorProps {
  client: ActuatorClient;
  draft: SetupDraft;
  onChangeDraft: (patch: Partial<SetupDraft>) => void;
  preview: TrainPreviewResponse | null;
  previewLoading: boolean;
  recipes: RecipeListing | null;
  activity: ActivityEntry[];
  onClose: () => void;
}

export function Inspector({
  client,
  draft,
  onChangeDraft,
  preview,
  previewLoading,
  recipes,
  activity,
  onClose,
}: InspectorProps) {
  const [tab, setTab] = useState<InspectorTab>("settings");
  const [copied, setCopied] = useState<string | null>(null);
  const [validation, setValidation] = useState<ValidateResponse | null>(null);
  const [validating, setValidating] = useState(false);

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

  return (
    <aside className="inspector" aria-label="Power-User Inspector">
      <div className="inspector-head">
        <span className="inspector-title">Inspector</span>
        <button type="button" className="btn btn-ghost btn-sm" onClick={onClose}>
          Hide
        </button>
      </div>

      <div className="tab-bar">
        {(
          [
            ["settings", "Every Setting"],
            ["yaml", "Recipe YAML"],
            ["cli", "CLI"],
            ["activity", "Activity"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            className={`tab-btn ${tab === id ? "is-active" : ""}`}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="inspector-body">
        {tab === "settings" && (
          <div className="inspector-stack">
            <div className="field-group">
              <div className="group-label">Evaluation & Gate</div>
              <label className="field">
                <span>Evaluation mode (--eval)</span>
                <select
                  className="input"
                  value={draft.evalMode}
                  onChange={(e) =>
                    onChangeDraft({ evalMode: e.target.value as SetupDraft["evalMode"] })
                  }
                >
                  <option value="fast">Fast in-process (default, 0 extra VRAM)</option>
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

            <div className="field-group">
              <div className="group-label">Engine & Adaptation</div>
              <label className="field">
                <span>Training engine (--engine)</span>
                <select
                  className="input"
                  value={draft.engine}
                  onChange={(e) => onChangeDraft({ engine: e.target.value as SetupDraft["engine"] })}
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
                  className="input"
                  value={draft.adaptation}
                  onChange={(e) =>
                    onChangeDraft({ adaptation: e.target.value as SetupDraft["adaptation"] })
                  }
                >
                  <option value="lora">LoRA (bf16 / fp16)</option>
                  <option value="qlora">QLoRA (4-bit NF4)</option>
                  <option value="full">Full fine-tuning</option>
                </select>
              </label>
            </div>

            <div className="field-group">
              <div className="group-label">Core Hyperparameters</div>
              <div className="grid-2-tight">
                <label className="field">
                  <span>Steps</span>
                  <input
                    className="input"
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
                    className="input"
                    type="number"
                    min={0.1}
                    step={0.5}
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
                    className="input"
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
                    className="input"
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
                    className="input"
                    type="number"
                    min={4}
                    step={4}
                    placeholder="16"
                    value={String(draft.overrides["training.lora_r"] ?? "")}
                    onChange={(e) =>
                      setOverride("training.lora_r", e.target.value ? Number(e.target.value) : "")
                    }
                  />
                </label>
                <label className="field">
                  <span>LoRA alpha</span>
                  <input
                    className="input"
                    type="number"
                    min={4}
                    step={4}
                    placeholder="16"
                    value={String(draft.overrides["training.lora_alpha"] ?? "")}
                    onChange={(e) =>
                      setOverride(
                        "training.lora_alpha",
                        e.target.value ? Number(e.target.value) : "",
                      )
                    }
                  />
                </label>
              </div>
            </div>

            <div className="field-group">
              <div className="group-label">ML-Native Control (Optional)</div>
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
                  onChange={(e) => onChangeDraft({ controlAdaptiveKl: e.target.checked })}
                />
                <span>Multiplicative Adaptive KL / Entropy</span>
              </label>
              <label className="toggle-row">
                <input
                  type="checkbox"
                  checked={draft.controlEarlyStop}
                  onChange={(e) => onChangeDraft({ controlEarlyStop: e.target.checked })}
                />
                <span>Plateau Early-Stop & LR Backoff</span>
              </label>
              <div className="grid-2-tight">
                <label className="field">
                  <span>KL anchor beta</span>
                  <input
                    className="input"
                    type="text"
                    placeholder="Off (e.g. 0.05)"
                    value={draft.controlPreserveKl}
                    onChange={(e) => onChangeDraft({ controlPreserveKl: e.target.value })}
                  />
                </label>
                <label className="field">
                  <span>Replay mix ratio</span>
                  <input
                    className="input"
                    type="text"
                    placeholder="Off (e.g. 0.1)"
                    value={draft.controlReplayMix}
                    onChange={(e) => onChangeDraft({ controlReplayMix: e.target.value })}
                  />
                </label>
              </div>
            </div>

            {recipes && recipes.keys.length > 0 && (
              <details className="disclosure">
                <summary>All schema keys ({recipes.keys.length})</summary>
                <div className="schema-list">
                  {recipes.keys.slice(0, 24).map((k) => (
                    <div key={k.key} className="schema-item">
                      <code>{k.key}</code>
                      <span className="muted">{k.flag || k.type || ""}</span>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </div>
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
                {validating ? "Validating..." : "Validate YAML"}
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!preview?.recipe}
                onClick={() => preview?.recipe && void copyText("yaml", preview.recipe)}
              >
                {copied === "yaml" ? <IconCheck size={14} /> : <IconCopy size={14} />}
                {copied === "yaml" ? "Copied" : "Copy"}
              </button>
            </div>
            {validation && (
              <div className={`banner ${validation.ok ? "banner-good" : "banner-bad"}`}>
                {validation.ok
                  ? "Recipe YAML is valid."
                  : validation.errors.join(" ") || "Validation failed."}
              </div>
            )}
            {previewLoading ? (
              <div className="skeleton-box">Compiling recipe preview...</div>
            ) : preview?.recipe ? (
              <pre className="code-block">{preview.recipe}</pre>
            ) : (
              <p className="muted">
                Select or upload examples in Setup to generate a runnable <code>recipe.yaml</code>{" "}
                in real time.
              </p>
            )}
          </div>
        )}

        {tab === "cli" && (
          <div className="inspector-stack">
            <div className="inspector-toolbar">
              <span className="muted">Equivalent CLI invocation</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!preview?.command}
                onClick={() => preview?.command && void copyText("cli", preview.command)}
              >
                {copied === "cli" ? <IconCheck size={14} /> : <IconCopy size={14} />}
                {copied === "cli" ? "Copied" : "Copy"}
              </button>
            </div>
            <pre className="code-block">
              {preview?.command ||
                `actuator train <your-data.jsonl> --model ${draft.model || "Qwen/Qwen3-4B"} --${draft.preset}`}
            </pre>
            {preview?.split && (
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
              <p className="muted">Live server events will appear here as jobs and uploads run.</p>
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
