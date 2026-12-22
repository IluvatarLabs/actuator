// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useRef, useState } from "react";
import { CopyButton } from "../../chat/Markdown";
import { useApp } from "../../context";
import { errorText } from "../../strings";
import type { ValidateResponse } from "../../types";

interface YamlEditorProps {
  yamlText: string;
  validation: ValidateResponse | null;
  busy: boolean;
  onChange: (next: string) => void;
}

export function YamlEditor({ yamlText, validation, busy, onChange }: YamlEditorProps) {
  const { client, say } = useApp();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [savingOpen, setSavingOpen] = useState(false);
  const [tplName, setTplName] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveErr, setSaveErr] = useState<string | null>(null);

  const saveTemplate = async () => {
    if (!tplName.trim() || !yamlText.trim()) return;
    setSaving(true);
    setSaveErr(null);
    try {
      const saved = await client.saveDescribeTemplate(tplName.trim(), yamlText);
      say(`Saved template "${saved.name}".`, "neutral");
      setTplName("");
      setSavingOpen(false);
    } catch (err) {
      setSaveErr(errorText(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="panel pb-yaml-panel" aria-label="Pipeline YAML">
      <div className="row-actions">
        <span className="field-label">Pipeline YAML</span>
        {busy ? (
          <span className="badge badge-neutral">Checking…</span>
        ) : validation ? (
          <span className={`badge ${validation.ok ? "badge-good" : "badge-bad"}`}>
            {validation.ok ? "Valid" : `${validation.errors.length || 1} error${validation.errors.length === 1 ? "" : "s"}`}
          </span>
        ) : null}
        <span className="spacer" />
        <button type="button" className="btn btn-sm" onClick={() => fileRef.current?.click()}>
          Open File…
        </button>
        {yamlText.trim() && (
          <>
            <CopyButton text={yamlText} label="Copy YAML" className="btn btn-sm" />
            <button type="button" className="btn btn-sm" onClick={() => setSavingOpen((v) => !v)}>
              Save Template
            </button>
          </>
        )}
      </div>

      {savingOpen && (
        <div className="pb-save-template">
          <input
            className="input input-sm"
            placeholder="Template name (e.g. my-qwen-quant)"
            value={tplName}
            onChange={(e) => setTplName(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), void saveTemplate())}
          />
          <button type="button" className="btn btn-sm btn-primary" disabled={saving || !tplName.trim()} onClick={() => void saveTemplate()}>
            {saving ? "Saving…" : "Save"}
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setSavingOpen(false)}>
            Cancel
          </button>
          {saveErr && <span className="tone-bad">{saveErr}</span>}
        </div>
      )}

      <textarea
        className="input code-edit pb-yaml-edit"
        data-testid="pipeline-yaml-editor"
        rows={20}
        spellCheck={false}
        aria-label="Pipeline YAML"
        placeholder="Paste or edit a steps: pipeline YAML, or switch to Visual mode to add blocks"
        value={yamlText}
        onChange={(e) => onChange(e.target.value)}
      />

      <input
        ref={fileRef}
        type="file"
        hidden
        accept=".yaml,.yml"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void f.text().then(onChange);
        }}
      />
    </section>
  );
}
