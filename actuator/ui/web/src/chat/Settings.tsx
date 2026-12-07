// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The chat's settings: instructions, creativity, longest answer, and the model to compare
// with; each maps to a field of the chat request, and an empty field is the model's own,
// as in `actuator chat` (its --temperature and --max-tokens help).

import type { RefObject } from "react";
import type { ChatInfo } from "./server";
import { DEFAULT_SETTINGS, type ChatSettings } from "./store";

export interface Resolved {
  errors: Partial<Record<"temperature" | "maxTokens", string>>;
  temperature?: number;
  max_tokens?: number;
  thinking?: boolean;
  compare_model?: string;
}

/** What the settings send. In Compare an empty creativity is 0, so the two replies differ
 * only by the model (`actuator chat --compare`). Thinking is sent only when chosen here, and
 * only where the template has the switch; unchosen, the server gives the run's own setting. */
export function resolveSettings(s: ChatSettings, info: ChatInfo | null, compare: boolean): Resolved {
  const errors: Resolved["errors"] = {};
  let temperature: number | undefined;
  if (s.temperature.trim()) {
    const t = Number(s.temperature);
    if (!Number.isFinite(t) || t < 0) errors.temperature = "Give a number of 0 or more.";
    else temperature = t;
  } else if (compare) {
    temperature = 0;
  }
  let max_tokens: number | undefined;
  if (s.maxTokens.trim()) {
    const n = Number(s.maxTokens);
    if (!Number.isInteger(n) || n < 1) errors.maxTokens = "Give a whole number of 1 or more.";
    else max_tokens = n;
  }
  const thinking = info?.thinking.offered && typeof s.thinking === "boolean" ? s.thinking : undefined;
  return {
    errors,
    temperature,
    max_tokens,
    thinking,
    compare_model: s.compareModel.trim() || undefined,
  };
}

interface SettingsPanelProps {
  settings: ChatSettings;
  errors: Resolved["errors"];
  info: ChatInfo | null;
  baseName: string | null;
  onChange: (patch: Partial<ChatSettings>) => void;
  instructionsRef?: RefObject<HTMLTextAreaElement | null>;
}

export function SettingsPanel({ settings, errors, info, baseName, onChange, instructionsRef }: SettingsPanelProps) {
  const changed = (Object.keys(DEFAULT_SETTINGS) as (keyof ChatSettings)[]).some(
    (key) => settings[key] !== DEFAULT_SETTINGS[key],
  );
  return (
    <div className="cv-settings">
      <div className="cv-settings-head">
        <span>Chat Settings</span>
        <button type="button" className="cv-link" disabled={!changed} onClick={() => onChange(DEFAULT_SETTINGS)}>
          Reset
        </button>
      </div>

      <label className="cv-setting">
        <span className="cv-setting-name">Instructions</span>
        <textarea
          ref={instructionsRef}
          className="cv-field cv-field-area"
          rows={4}
          placeholder="None"
          value={settings.instructions}
          onChange={(e) => onChange({ instructions: e.target.value })}
        />
        <span className="cv-setting-help">Sent before every message, to both models in Compare.</span>
      </label>

      <label className="cv-setting">
        <span className="cv-setting-name">Creativity</span>
        <input
          className={`cv-field ${errors.temperature ? "is-invalid" : ""}`}
          inputMode="decimal"
          placeholder="Model's own"
          value={settings.temperature}
          aria-invalid={Boolean(errors.temperature)}
          onChange={(e) => onChange({ temperature: e.target.value })}
        />
        <span className={errors.temperature ? "cv-setting-error" : "cv-setting-help"}>
          {errors.temperature ??
            "0 always gives the most likely reply; above 0, 0.7 say, replies vary more. Empty in Compare is 0, so the two replies differ only by the model."}
        </span>
      </label>

      <label className="cv-setting">
        <span className="cv-setting-name">Longest answer</span>
        <input
          className={`cv-field ${errors.maxTokens ? "is-invalid" : ""}`}
          inputMode="numeric"
          placeholder="Model's own"
          value={settings.maxTokens}
          aria-invalid={Boolean(errors.maxTokens)}
          onChange={(e) => onChange({ maxTokens: e.target.value })}
        />
        <span className={errors.maxTokens ? "cv-setting-error" : "cv-setting-help"}>
          {errors.maxTokens ?? "In tokens."}
        </span>
      </label>

      <label className="cv-setting">
        <span className="cv-setting-name">Compare with</span>
        <input
          className="cv-field"
          placeholder={baseName ?? "The model it started from"}
          value={settings.compareModel}
          onChange={(e) => onChange({ compareModel: e.target.value })}
        />
        <span className="cv-setting-help">
          {info && !info.base_model && !settings.compareModel.trim()
            ? "This model doesn't record the model it started from. Name one to compare with: owner/name, or a model folder."
            : "Empty: the model it started from. Or owner/name, or a model folder."}
        </span>
      </label>
    </div>
  );
}
