// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { errorText } from "../strings";
import type { CorpusMethod, CorpusPrefill, DescribeDraftResponse, DescribeExample, LocalModelItem, ProviderCliItem } from "../types";
import { Sheet } from "./Sheet";

interface DescribeModalProps {
  onClose: () => void;
  onOpenInSetup: (draft: DescribeDraftResponse) => void;
  onBuildCorpus?: (prefill: CorpusPrefill) => void;
}

const VALID_CORPUS_METHODS = new Set<CorpusMethod>(["sft", "dpo", "grpo", "kto", "decision", "router"]);

function emptyExample(): DescribeExample {
  return { input: "", output: "" };
}

export function DescribeModal({ onClose, onOpenInSetup, onBuildCorpus }: DescribeModalProps) {
  const { client, catalog } = useApp();
  const [goalText, setGoalText] = useState("");
  const [goodCriteria, setGoodCriteria] = useState("");
  const [examples, setExamples] = useState<DescribeExample[]>([emptyExample(), emptyExample(), emptyExample()]);
  const [dataMode, setDataMode] = useState<"generate" | "existing">("generate");
  const [existingData, setExistingData] = useState("");
  const [modelOverride, setModelOverride] = useState("");
  const [assistantProvider, setAssistantProvider] = useState("");
  const [ollamaModels, setOllamaModels] = useState<LocalModelItem[]>([]);
  const [cliProviders, setCliProviders] = useState<ProviderCliItem[]>([]);

  const [drafting, setDrafting] = useState(false);
  const [draftError, setDraftError] = useState<string | null>(null);
  const [result, setResult] = useState<DescribeDraftResponse | null>(null);
  const [editedYaml, setEditedYaml] = useState("");

  const [templateName, setTemplateName] = useState("");
  const [savingTemplate, setSavingTemplate] = useState(false);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    client
      .localModels()
      .then((res) => live && setOllamaModels(res.ollama || []))
      .catch(() => live && setOllamaModels([]));
    client
      .providersClis()
      .then((res) => live && setCliProviders(res.clis || []))
      .catch(() => live && setCliProviders([]));
    return () => {
      live = false;
    };
  }, [client]);

  const updateExample = (idx: number, field: "input" | "output", value: string) => {
    setExamples((prev) => prev.map((ex, i) => (i === idx ? { ...ex, [field]: value } : ex)));
  };

  const handleDraft = async () => {
    if (!goalText.trim()) {
      setDraftError("Describe what you want the model to do differently.");
      return;
    }
    setDrafting(true);
    setDraftError(null);
    setSavedPath(null);
    setSaveError(null);
    try {
      const filledExamples = examples.filter((ex) => ex.input.trim() || ex.output.trim());
      const res = await client.describeDraft({
        goal_text: goalText.trim(),
        examples: filledExamples,
        good_criteria: goodCriteria.trim(),
        data_source: dataMode === "existing" && existingData.trim() ? existingData.trim() : "generate",
        model: modelOverride.trim() || undefined,
        assistant_provider: assistantProvider.trim() || undefined,
      });
      setResult(res);
      setEditedYaml(res.recipe_yaml);
      const slug = goalText
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "")
        .slice(0, 40);
      setTemplateName(slug || "custom-recipe");
    } catch (err) {
      setDraftError(errorText(err));
    } finally {
      setDrafting(false);
    }
  };

  const handleSaveTemplate = async () => {
    if (!editedYaml.trim() || !templateName.trim()) return;
    setSavingTemplate(true);
    setSaveError(null);
    try {
      const saved = await client.saveDescribeTemplate(templateName.trim(), editedYaml);
      setSavedPath(saved.path);
    } catch (err) {
      setSaveError(errorText(err));
    } finally {
      setSavingTemplate(false);
    }
  };

  const usableClis = cliProviders.filter((c) => c.available && c.usable !== false);

  return (
    <Sheet
      title="Describe What You Want"
      onClose={onClose}
      actions={
        result ? (
          <>
            <button type="button" className="btn" onClick={() => setResult(null)}>
              Back to Intake
            </button>
            <button
              type="button"
              className="btn"
              disabled={savingTemplate || !templateName.trim()}
              onClick={() => void handleSaveTemplate()}
            >
              {savingTemplate ? "Saving…" : "Save as Template"}
            </button>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                onOpenInSetup({ ...result, recipe_yaml: editedYaml });
                onClose();
              }}
            >
              Open in Setup
            </button>
          </>
        ) : (
          <>
            <button type="button" className="btn" onClick={onClose}>
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={drafting || !goalText.trim()}
              onClick={() => void handleDraft()}
            >
              {drafting ? "Drafting…" : "Draft Recipe"}
            </button>
          </>
        )
      }
    >
      {!result ? (
        <div className="describe-form">
          <p className="muted">
            Tell Actuator what should change. It drafts and validates an ordinary editable recipe for your
            hardware — nothing downloads, generates, or trains until you approve it.
          </p>

          <label className="describe-field">
            <span className="field-label">1. What should change?</span>
            <textarea
              className="input"
              rows={3}
              data-autofocus
              placeholder="Example: Extract structured invoice JSON with vendor, total, and line items, and abstain when fields are missing."
              value={goalText}
              onChange={(e) => setGoalText(e.target.value)}
            />
          </label>

          <div className="describe-field">
            <div className="row-actions">
              <span className="field-label">2. Examples (3–5 inputs and expected outputs)</span>
              <span className="spacer" />
              {examples.length < 5 && (
                <button
                  type="button"
                  className="link"
                  onClick={() => setExamples((prev) => [...prev, emptyExample()])}
                >
                  Add Example
                </button>
              )}
            </div>
            <div className="describe-examples">
              {examples.map((ex, i) => (
                <div key={i} className="describe-pair">
                  <input
                    className="input"
                    placeholder={`Example ${i + 1} input`}
                    aria-label={`Example ${i + 1} input`}
                    value={ex.input}
                    onChange={(e) => updateExample(i, "input", e.target.value)}
                  />
                  <input
                    className="input"
                    placeholder={`Expected output ${i + 1}`}
                    aria-label={`Expected output ${i + 1}`}
                    value={ex.output}
                    onChange={(e) => updateExample(i, "output", e.target.value)}
                  />
                </div>
              ))}
            </div>
          </div>

          <label className="describe-field">
            <span className="field-label">3. What makes a good answer?</span>
            <input
              className="input"
              placeholder="Example: Valid JSON matching our schema, zero hallucinated fields, concise tone."
              value={goodCriteria}
              onChange={(e) => setGoodCriteria(e.target.value)}
            />
          </label>

          <div className="describe-field">
            <span className="field-label">4. Data, starting model, and drafter</span>
            <div className="describe-grid">
              <select
                className="select"
                aria-label="Data source"
                value={dataMode}
                onChange={(e) => setDataMode(e.target.value as "generate" | "existing")}
              >
                <option value="generate">Plan synthetic dataset from my examples</option>
                <option value="existing">Use an existing dataset file or Hugging Face ID</option>
              </select>
              {dataMode === "existing" && (
                <input
                  className="input mono"
                  placeholder="path/to/data.jsonl or owner/dataset"
                  value={existingData}
                  onChange={(e) => setExistingData(e.target.value)}
                />
              )}
              <select
                className="select"
                aria-label="Starting model preference"
                value={modelOverride}
                onChange={(e) => setModelOverride(e.target.value)}
              >
                <option value="">Auto-pick best fit for this computer</option>
                {(catalog?.models || []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name || m.id}
                    {m.size_label ? ` (${m.size_label})` : ""}
                  </option>
                ))}
              </select>
              <select
                className="select"
                aria-label="Recipe drafter backend"
                value={assistantProvider}
                onChange={(e) => setAssistantProvider(e.target.value)}
              >
                <option value="">Offline deterministic drafter (instant, no external calls)</option>
                {ollamaModels.map((m) => (
                  <option key={`ollama:${m.id}`} value={`ollama:${m.id}`}>
                    Ollama · {m.id}
                  </option>
                ))}
                {usableClis.map((c) => (
                  <option key={c.spec} value={c.spec}>
                    {c.name} ({c.spec})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {draftError && <div className="banner banner-bad">{draftError}</div>}
        </div>
      ) : (
        <div className="describe-review">
          <div className={`banner ${result.valid ? "banner-good" : "banner-warn"}`}>
            <strong>{result.valid ? "Validated by Actuator schema & hardware check" : "Needs attention"}</strong>
            {" · "}
            {result.hardware_fit.fit_note}
          </div>

          {result.repairs_applied.length > 0 && (
            <div className="banner banner-note">
              <strong>Auto-repaired:</strong> {result.repairs_applied.join(" ")}
            </div>
          )}

          {result.warnings.length > 0 && (
            <div className="banner banner-warn">
              {result.warnings.map((w, i) => (
                <div key={i}>{w}</div>
              ))}
            </div>
          )}

          {result.errors.length > 0 && (
            <div className="banner banner-bad">
              {result.errors.map((e, i) => (
                <div key={i}>{e}</div>
              ))}
            </div>
          )}

          {result.data_plan && (
            <div className="describe-plan">
              <div className="row-actions">
                <span className="field-label">Data Plan (requires your approval before running)</span>
                <span className="spacer" />
                {onBuildCorpus && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      const rawMethod = (result.data_plan?.method || "sft").toLowerCase() as CorpusMethod;
                      const filledExamples = examples.filter((ex) => ex.input.trim() || ex.output.trim());
                      onBuildCorpus({
                        topic: goalText.trim(),
                        goodCriteria: goodCriteria.trim() || result.data_plan?.good_criteria || undefined,
                        examples: filledExamples,
                        method: VALID_CORPUS_METHODS.has(rawMethod) ? rawMethod : "sft",
                        assistantProvider: assistantProvider.trim() || undefined,
                        targetRows: result.data_plan?.target_training_rows,
                        heldoutRows: result.data_plan?.heldout_golden_rows,
                      });
                    }}
                  >
                    Build This Corpus →
                  </button>
                )}
              </div>
              <p className="muted">
                Target {result.data_plan.target_training_rows} training rows + {result.data_plan.heldout_golden_rows}{" "}
                held-out golden rows ({result.data_plan.seed_examples_count} seed examples).
              </p>
              <ul className="describe-steps">
                {result.data_plan.suggested_steps.map((step, idx) => (
                  <li key={idx}>{step}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="describe-plan">
            <div className="field-label">Approval Checklist</div>
            <ul className="describe-steps">
              {result.approval_steps.map((step) => (
                <li key={step.id}>
                  <strong>{step.title}:</strong> {step.detail}
                </li>
              ))}
            </ul>
          </div>

          <label className="describe-field">
            <span className="field-label">Editable Recipe YAML</span>
            <textarea
              className="input code-edit"
              rows={12}
              spellCheck={false}
              value={editedYaml}
              onChange={(e) => setEditedYaml(e.target.value)}
            />
          </label>

          <label className="describe-field">
            <span className="field-label">Template Name (for Save as Template)</span>
            <input
              className="input mono"
              value={templateName}
              onChange={(e) => setTemplateName(e.target.value)}
              placeholder="my-custom-recipe"
            />
          </label>

          {savedPath && (
            <div className="banner banner-good">
              Saved template to <code className="mono">{savedPath}</code>.
            </div>
          )}
          {saveError && <div className="banner banner-bad">{saveError}</div>}
        </div>
      )}
    </Sheet>
  );
}
