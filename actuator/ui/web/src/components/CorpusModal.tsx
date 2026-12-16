// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useRef, useState } from "react";
import { useApp } from "../context";
import { emptyDraft } from "../draft";
import { errorText } from "../strings";
import type {
  CorpusChatMessage,
  CorpusMethod,
  CorpusPrefill,
  CorpusPreviewResponse,
  CorpusPullShape,
  CorpusPullSource,
  CorpusVibeDraftResponse,
  DescribeExample,
  JobSummary,
  LocalModelItem,
  ProviderCliItem,
  SetupDraft,
} from "../types";
import { Sheet } from "./Sheet";

export type CorpusTab = "vibe" | "traces" | "documents";

export interface CorpusModalProps {
  project?: string | null;
  initialTab?: CorpusTab;
  prefill?: CorpusPrefill;
  onClose: () => void;
  onJobCreated?: (job: JobSummary) => void;
  onOpenDocuments?: () => void;
}

const TRACE_SOURCES: {
  id: CorpusPullSource;
  label: string;
  defaultHost: string;
  note: string;
}[] = [
  {
    id: "sitrep",
    label: "SITREP",
    defaultHost: "http://localhost:7487",
    note: "Pulls opt-in captured sessions directly from your local or self-hosted SITREP server.",
  },
  {
    id: "langfuse",
    label: "Langfuse",
    defaultHost: "https://cloud.langfuse.com",
    note: "Pulls observations and scores via Langfuse v2/v3 APIs.",
  },
  {
    id: "langsmith",
    label: "LangSmith",
    defaultHost: "https://api.smith.langchain.com",
    note: "Pulls runs and feedback via LangSmith APIs.",
  },
  {
    id: "braintrust",
    label: "Braintrust",
    defaultHost: "https://api.braintrust.dev",
    note: "Pulls project logs via Braintrust BTQL.",
  },
  {
    id: "posthog",
    label: "PostHog",
    defaultHost: "https://us.posthog.com",
    note: "Pulls LLM events and feedback via PostHog HogQL.",
  },
  {
    id: "jsonl",
    label: "Uploaded JSONL",
    defaultHost: "",
    note: "Import an exported trace JSONL file (SITREP, OpenAI, Anthropic, or ATIF).",
  },
];

const OFFICIAL_CLOUD_HOSTS = new Set([
  "cloud.langfuse.com",
  "api.smith.langchain.com",
  "api.braintrust.dev",
  "us.posthog.com",
  "eu.posthog.com",
]);

const NATIVE_VIBE_METHODS = new Set<CorpusMethod>(["sft", "dpo", "grpo", "kto"]);

const QUICK_REFINEMENTS = [
  "Add edge cases and adversarial inputs",
  "Include abstention examples when info is missing",
  "Require strict valid JSON output",
];

function emptyExample(): DescribeExample {
  return { input: "", output: "" };
}

function varietyEntries(row: Record<string, unknown>): [string, string][] {
  const prov = row.provenance;
  if (!prov || typeof prov !== "object" || Array.isArray(prov)) return [];
  const variety = (prov as Record<string, unknown>).variety;
  if (!variety || typeof variety !== "object" || Array.isArray(variety)) return [];
  return Object.entries(variety as Record<string, unknown>).map(([k, v]) => [k, String(v)]);
}

function summarizeRowText(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value
      .map((item) => {
        if (item && typeof item === "object" && "content" in item) {
          const rec = item as { role?: string; content?: unknown };
          return `${rec.role ? `[${rec.role}] ` : ""}${typeof rec.content === "string" ? rec.content : JSON.stringify(rec.content)}`;
        }
        return typeof item === "string" ? item : JSON.stringify(item);
      })
      .join("\n");
  }
  if (value === null || value === undefined) return "";
  return JSON.stringify(value);
}

export function CorpusModal({
  project,
  initialTab = "vibe",
  prefill,
  onClose,
  onJobCreated,
  onOpenDocuments,
}: CorpusModalProps) {
  const { client, startDraft, upsertJob, openRun, go } = useApp();
  const prefillIsTraceShape = prefill?.method === "decision" || prefill?.method === "router";
  const [tab, setTab] = useState<CorpusTab>(
    initialTab === "vibe" && prefillIsTraceShape ? "traces" : initialTab,
  );
  const [ollamaModels, setOllamaModels] = useState<LocalModelItem[]>([]);
  const [cliProviders, setCliProviders] = useState<ProviderCliItem[]>([]);

  // --- Tab 1: Topic / Vibe Chat ---
  const [topic, setTopic] = useState(prefill?.topic ?? "");
  const [goodCriteria, setGoodCriteria] = useState(prefill?.goodCriteria ?? "");
  const [method, setMethod] = useState<CorpusMethod>(
    prefill?.method && NATIVE_VIBE_METHODS.has(prefill.method) ? prefill.method : "sft",
  );
  const [targetRows, setTargetRows] = useState(prefill?.targetRows ?? 100);
  const [heldoutRows, setHeldoutRows] = useState(prefill?.heldoutRows ?? 20);
  const [provider, setProvider] = useState("ollama/qwen3:8b");
  const [useCustomProvider, setUseCustomProvider] = useState(false);
  const [assistantProvider, setAssistantProvider] = useState(prefill?.assistantProvider ?? "");
  const [examples, setExamples] = useState<DescribeExample[]>(
    prefill?.examples && prefill.examples.length > 0 ? prefill.examples : [emptyExample(), emptyExample(), emptyExample()],
  );
  const [showExamples, setShowExamples] = useState(Boolean(prefill?.examples && prefill.examples.length > 0));
  const [chatHistory, setChatHistory] = useState<CorpusChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");

  const [drafting, setDrafting] = useState(false);
  const [draftError, setDraftError] = useState<string | null>(null);
  const [draftResult, setDraftResult] = useState<CorpusVibeDraftResponse | null>(null);
  const [specYaml, setSpecYaml] = useState("");

  const [previewing, setPreviewing] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewResult, setPreviewResult] = useState<CorpusPreviewResponse | null>(null);

  const [building, setBuilding] = useState(false);
  const [buildError, setBuildError] = useState<string | null>(null);

  // --- Tab 2: Production Traces (SITREP & Tools) ---
  const [traceSource, setTraceSource] = useState<CorpusPullSource>("sitrep");
  const [traceShape, setTraceShape] = useState<CorpusPullShape>(
    prefill?.method === "decision" || prefill?.method === "router" ? prefill.method : "sft",
  );
  const [traceHost, setTraceHost] = useState("http://localhost:7487");
  const [traceProject, setTraceProject] = useState("");
  const [traceModel, setTraceModel] = useState("");
  const [traceFeedback, setTraceFeedback] = useState("");
  const [traceTags, setTraceTags] = useState("");
  const [traceLimit, setTraceLimit] = useState(500);
  const [allowInsecureHttp, setAllowInsecureHttp] = useState(false);
  const [allowPrivateLan, setAllowPrivateLan] = useState(false);

  // Ephemeral one-shot credentials (kept only in memory, cleared right after submit)
  const [sitrepToken, setSitrepToken] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [publicKey, setPublicKey] = useState("");
  const [secretKey, setSecretKey] = useState("");
  const [personalApiKey, setPersonalApiKey] = useState("");

  const [uploadedTracePath, setUploadedTracePath] = useState<string | null>(null);
  const [uploadedTraceName, setUploadedTraceName] = useState<string | null>(null);
  const [uploadingTrace, setUploadingTrace] = useState(false);
  const [pulling, setPulling] = useState(false);
  const [pullError, setPullError] = useState<string | null>(null);
  const traceFileRef = useRef<HTMLInputElement | null>(null);

  // --- Tab 3: Documents ---
  const docFileRef = useRef<HTMLInputElement | null>(null);
  const [docBusy, setDocBusy] = useState(false);
  const [docError, setDocError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    client
      .localModels()
      .then((res) => {
        if (!live) return;
        const models = res.ollama || [];
        setOllamaModels(models);
        if (models.length > 0) {
          setProvider((curr) => (curr === "ollama/qwen3:8b" ? `ollama/${models[0].id}` : curr));
        }
      })
      .catch(() => live && setOllamaModels([]));
    client
      .providersClis()
      .then((res) => live && setCliProviders(res.clis || []))
      .catch(() => live && setCliProviders([]));
    return () => {
      live = false;
    };
  }, [client]);

  const usableClis = cliProviders.filter((c) => c.available && c.usable !== false);
  const sourceMeta = TRACE_SOURCES.find((s) => s.id === traceSource) ?? TRACE_SOURCES[0];

  const handleSourceChange = (next: CorpusPullSource) => {
    setTraceSource(next);
    const meta = TRACE_SOURCES.find((s) => s.id === next);
    setTraceHost(meta?.defaultHost ?? "");
    setAllowInsecureHttp(false);
    setAllowPrivateLan(false);
    setPullError(null);
  };

  const clearCredentials = () => {
    setSitrepToken("");
    setApiKey("");
    setPublicKey("");
    setSecretKey("");
    setPersonalApiKey("");
  };

  const runVibeDraft = async (followUp?: string) => {
    const trimmedTopic = topic.trim();
    const trimmedFollowUp = (followUp ?? "").trim();
    if (!trimmedTopic && !trimmedFollowUp) {
      setDraftError("Describe the topic or goal for your corpus first.");
      return;
    }
    const nextHistory: CorpusChatMessage[] = trimmedFollowUp
      ? [...chatHistory, { role: "user", content: trimmedFollowUp }]
      : [...chatHistory];

    setDrafting(true);
    setDraftError(null);
    setPreviewError(null);
    setBuildError(null);
    try {
      const filledExamples = examples.filter((ex) => ex.input.trim() || ex.output.trim());
      const res = await client.corpusVibeDraft({
        topic: trimmedTopic || trimmedFollowUp,
        chat_history: nextHistory,
        examples: filledExamples,
        good_criteria: goodCriteria.trim() || undefined,
        method,
        target_rows: Math.max(1, Math.round(targetRows || 100)),
        heldout_rows: Math.max(0, Math.round(heldoutRows || 0)),
        provider: provider.trim() || "ollama/qwen3:8b",
        assistant_provider: assistantProvider.trim() || undefined,
      });
      setDraftResult(res);
      setSpecYaml(res.spec_yaml);
      setPreviewResult(null);
      if (trimmedFollowUp) {
        setChatHistory([...nextHistory, { role: "assistant", content: res.assistant_reply }]);
        setChatInput("");
      } else if (nextHistory.length === 0) {
        setChatHistory([{ role: "assistant", content: res.assistant_reply }]);
      }
    } catch (err) {
      setDraftError(errorText(err));
    } finally {
      setDrafting(false);
    }
  };

  const handlePreview = async () => {
    if (!specYaml.trim()) return;
    setPreviewing(true);
    setPreviewError(null);
    try {
      const res = await client.corpusPreview({ spec_yaml: specYaml, count: 5 });
      setPreviewResult(res);
    } catch (err) {
      setPreviewError(errorText(err));
    } finally {
      setPreviewing(false);
    }
  };

  const handleBuildCorpus = async () => {
    if (!specYaml.trim()) return;
    setBuilding(true);
    setBuildError(null);
    try {
      const created = await client.corpusBuild({
        spec_yaml: specYaml,
        project: project || undefined,
        name: draftResult?.plan?.name || undefined,
      });
      upsertJob(created);
      onJobCreated?.(created);
      onClose();
      if (!onJobCreated) {
        if (project) go({ to: "examples", project });
        else openRun(created);
      }
    } catch (err) {
      setBuildError(errorText(err));
      setBuilding(false);
    }
  };

  const handlePullTraces = async () => {
    if (traceSource === "jsonl" && !uploadedTracePath) {
      setPullError("Upload a trace JSONL file first.");
      return;
    }
    setPulling(true);
    setPullError(null);
    const body: Record<string, unknown> = {
      source: traceSource === "jsonl" ? "jsonl" : traceSource,
      shape: traceShape,
      project: project || undefined,
      limit: Math.max(1, Math.round(traceLimit || 500)),
    };
    if (traceSource === "jsonl") {
      body.source_path = uploadedTracePath;
      body.name = uploadedTraceName?.replace(/\.[^.]+$/, "") || "trace-corpus";
    } else if (traceHost.trim()) {
      body.host = traceHost.trim();
    }
    if (traceProject.trim()) body.provider_project = traceProject.trim();
    if (traceModel.trim()) body.model = traceModel.trim();
    if (traceFeedback.trim()) body.feedback = traceFeedback.trim();
    if (traceTags.trim()) {
      body.tag = traceTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
    }
    if (allowInsecureHttp) body.allow_insecure_http = true;
    if (allowPrivateLan) body.allow_private_lan = true;

    // Attach credentials strictly for this single request; server strips before job.json.
    if (traceSource === "sitrep" && sitrepToken.trim()) body.sitrep_token = sitrepToken.trim();
    if (traceSource === "langfuse") {
      if (publicKey.trim()) body.public_key = publicKey.trim();
      if (secretKey.trim()) body.secret_key = secretKey.trim();
    }
    if ((traceSource === "langsmith" || traceSource === "braintrust") && apiKey.trim()) {
      body.api_key = apiKey.trim();
    }
    if (traceSource === "posthog" && personalApiKey.trim()) {
      body.personal_api_key = personalApiKey.trim();
    }

    try {
      const created = await client.corpusPull(body);
      clearCredentials();
      upsertJob(created);
      onJobCreated?.(created);
      onClose();
      if (!onJobCreated) openRun(created);
    } catch (err) {
      setPullError(errorText(err));
      setPulling(false);
    }
  };

  const handleDocumentChosen = (file: File) => {
    setDocBusy(true);
    setDocError(null);
    client
      .uploadFile(file)
      .then((rec) => {
        const d: SetupDraft = emptyDraft(project || undefined);
        d.source = { type: "documents", path: rec.path, name: rec.filename, size: rec.size_bytes };
        onClose();
        startDraft(d);
      })
      .catch((err) => {
        setDocError(errorText(err));
        setDocBusy(false);
      });
  };

  const trimmedTraceHost = traceHost.trim();
  const isLoopbackHost = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(?::|\/|$)/i.test(trimmedTraceHost);
  const showInsecureToggle =
    traceSource !== "jsonl" && trimmedTraceHost.startsWith("http://") && !isLoopbackHost;
  const showPrivateLanToggle = (() => {
    if (traceSource === "jsonl" || !trimmedTraceHost || isLoopbackHost) return false;
    try {
      const parsed = new URL(trimmedTraceHost);
      return !OFFICIAL_CLOUD_HOSTS.has(parsed.hostname.toLowerCase());
    } catch {
      return true;
    }
  })();

  return (
    <Sheet
      title="Build Corpus"
      onClose={() => {
        clearCredentials();
        onClose();
      }}
      actions={
        tab === "vibe" ? (
          <>
            <button type="button" className="btn" onClick={onClose}>
              Cancel
            </button>
            {specYaml.trim() && (
              <button
                type="button"
                className="btn"
                disabled={previewing || building}
                onClick={() => void handlePreview()}
              >
                {previewing ? "Previewing…" : "Preview 5 Rows"}
              </button>
            )}
            {specYaml.trim() ? (
              <button
                type="button"
                className="btn btn-primary"
                disabled={building || drafting}
                onClick={() => void handleBuildCorpus()}
              >
                {building ? "Starting…" : "Build Corpus"}
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-primary"
                disabled={drafting || !topic.trim()}
                onClick={() => void runVibeDraft()}
              >
                {drafting ? "Drafting…" : "Draft & Plan"}
              </button>
            )}
          </>
        ) : tab === "traces" ? (
          <>
            <button
              type="button"
              className="btn"
              onClick={() => {
                clearCredentials();
                onClose();
              }}
            >
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={pulling || uploadingTrace || (traceSource === "jsonl" && !uploadedTracePath)}
              onClick={() => void handlePullTraces()}
            >
              {pulling ? "Starting Pull…" : "Pull & Build Corpus"}
            </button>
          </>
        ) : (
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        )
      }
    >
      <div className="corpus-sheet">
        <div className="seg corpus-tabs" role="tablist" aria-label="Corpus source">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "vibe"}
            className={tab === "vibe" ? "is-active" : ""}
            onClick={() => setTab("vibe")}
          >
            Topic / Vibe Chat
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "traces"}
            className={tab === "traces" ? "is-active" : ""}
            onClick={() => setTab("traces")}
          >
            Production Traces
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "documents"}
            className={tab === "documents" ? "is-active" : ""}
            onClick={() => setTab("documents")}
          >
            Documents
          </button>
        </div>

        {tab === "vibe" && (
          <div className="describe-form">
            <p className="muted">
              Describe your topic, refine in chat, inspect a 5-row preview, then build disjoint held-out and training
              splits.
            </p>

            <label className="describe-field">
              <span className="field-label">Topic or goal</span>
              <textarea
                className="input"
                rows={2}
                data-autofocus
                placeholder="Example: Support ticket triage classifying billing, bug, account access, and out-of-scope requests."
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
              />
            </label>

            <div className="corpus-grid-3">
              <label className="describe-field">
                <span className="field-label">Format / Method</span>
                <select
                  className="select"
                  value={method}
                  onChange={(e) => setMethod(e.target.value as CorpusMethod)}
                >
                  <option value="sft">SFT (prompt &amp; completion)</option>
                  <option value="dpo">DPO (chosen vs. rejected)</option>
                  <option value="grpo">GRPO (verifiable tasks)</option>
                  <option value="kto">KTO (good / bad labels)</option>
                </select>
              </label>
              <label className="describe-field">
                <span className="field-label">Training rows</span>
                <input
                  type="number"
                  min={1}
                  max={50000}
                  className="input mono"
                  value={targetRows}
                  onChange={(e) => setTargetRows(Number(e.target.value) || 1)}
                />
              </label>
              <label className="describe-field">
                <span className="field-label">Held-out rows</span>
                <input
                  type="number"
                  min={0}
                  max={10000}
                  className="input mono"
                  value={heldoutRows}
                  onChange={(e) => setHeldoutRows(Math.max(0, Number(e.target.value) || 0))}
                />
              </label>
            </div>
            <p className="muted">
              For <strong>Decision / Classifier</strong> or <strong>Model Router</strong> corpora, switch to the{" "}
              <button type="button" className="link" onClick={() => setTab("traces")}>
                Production Traces
              </button>{" "}
              tab.
            </p>

            <div className="corpus-grid-2">
              <label className="describe-field">
                <span className="field-label">Row generator provider</span>
                <select
                  className="select"
                  value={
                    !useCustomProvider &&
                    (ollamaModels.some((m) => `ollama/${m.id}` === provider) ||
                      usableClis.some((c) => c.spec === provider) ||
                      provider === "ollama/qwen3:8b")
                      ? provider
                      : "__custom__"
                  }
                  onChange={(e) => {
                    if (e.target.value === "__custom__") {
                      setUseCustomProvider(true);
                    } else {
                      setUseCustomProvider(false);
                      setProvider(e.target.value);
                    }
                  }}
                >
                  {ollamaModels.length === 0 && <option value="ollama/qwen3:8b">Ollama · qwen3:8b</option>}
                  {ollamaModels.map((m) => (
                    <option key={`gen-ollama-${m.id}`} value={`ollama/${m.id}`}>
                      Ollama · {m.id}
                    </option>
                  ))}
                  {usableClis.map((c) => (
                    <option key={`gen-cli-${c.spec}`} value={c.spec}>
                      {c.name} ({c.spec})
                    </option>
                  ))}
                  <option value="__custom__">Custom provider spec…</option>
                </select>
                {useCustomProvider && (
                  <input
                    className="input mono"
                    placeholder="e.g. ollama/qwen3:8b, vllm/Qwen3-8B, cli:claude"
                    value={provider}
                    onChange={(e) => setProvider(e.target.value)}
                  />
                )}
              </label>
              <label className="describe-field">
                <span className="field-label">Spec drafter</span>
                <select
                  className="select"
                  value={assistantProvider}
                  onChange={(e) => setAssistantProvider(e.target.value)}
                >
                  <option value="">Offline deterministic (instant, 0 tokens)</option>
                  {ollamaModels.map((m) => (
                    <option key={`asst-ollama-${m.id}`} value={`ollama/${m.id}`}>
                      Ollama · {m.id}
                    </option>
                  ))}
                  {usableClis.map((c) => (
                    <option key={`asst-cli-${c.spec}`} value={c.spec}>
                      {c.name} ({c.spec})
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="describe-field">
              <span className="field-label">Quality criteria (optional)</span>
              <input
                className="input"
                placeholder="Example: Concise, grounded in context, abstain when required fields are missing."
                value={goodCriteria}
                onChange={(e) => setGoodCriteria(e.target.value)}
              />
            </label>

            <div className="describe-field">
              <div className="row-actions">
                <button
                  type="button"
                  className="link"
                  onClick={() => setShowExamples((v) => !v)}
                >
                  {showExamples ? "Hide seed examples" : "Add 3–5 seed examples (optional)"}
                </button>
                <span className="spacer" />
                {showExamples && examples.length < 5 && (
                  <button
                    type="button"
                    className="link"
                    onClick={() => setExamples((prev) => [...prev, emptyExample()])}
                  >
                    + Add row
                  </button>
                )}
              </div>
              {showExamples && (
                <div className="describe-examples">
                  {examples.map((ex, idx) => (
                    <div key={idx} className="describe-pair">
                      <input
                        className="input"
                        placeholder={`Seed ${idx + 1} input`}
                        aria-label={`Seed ${idx + 1} input`}
                        value={ex.input}
                        onChange={(e) =>
                          setExamples((prev) =>
                            prev.map((item, i) => (i === idx ? { ...item, input: e.target.value } : item)),
                          )
                        }
                      />
                      <input
                        className="input"
                        placeholder={`Seed ${idx + 1} expected output`}
                        aria-label={`Seed ${idx + 1} expected output`}
                        value={ex.output}
                        onChange={(e) =>
                          setExamples((prev) =>
                            prev.map((item, i) => (i === idx ? { ...item, output: e.target.value } : item)),
                          )
                        }
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Multi-turn Vibe refinement chat */}
            <div className="corpus-chat">
              <div className="field-label">Vibe refinement chat</div>
              {chatHistory.length > 0 && (
                <div className="corpus-chat-log" aria-label="Corpus refinement chat">
                  {chatHistory.map((msg, i) => (
                    <div key={i} className={`corpus-chat-msg is-${msg.role}`}>
                      <span className="corpus-chat-role">{msg.role === "user" ? "You" : "Actuator"}</span>
                      <span>{msg.content}</span>
                    </div>
                  ))}
                </div>
              )}
              <div className="corpus-chips">
                {QUICK_REFINEMENTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="chip"
                    disabled={drafting}
                    onClick={() => void runVibeDraft(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
              <div className="row-actions">
                <input
                  className="input"
                  placeholder='Refine spec (e.g. "add edge cases", "include abstention examples")'
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey && chatInput.trim() && !drafting) {
                      e.preventDefault();
                      void runVibeDraft(chatInput);
                    }
                  }}
                />
                <button
                  type="button"
                  className="btn"
                  disabled={drafting || (!topic.trim() && !chatInput.trim())}
                  onClick={() => void runVibeDraft(chatInput || undefined)}
                >
                  {drafting ? "Updating…" : draftResult ? "Refine" : "Draft & Plan"}
                </button>
              </div>
            </div>

            {draftError && <div className="banner banner-bad">{draftError}</div>}

            {draftResult && (
              <>
                <div className="describe-plan">
                  <div className="row-actions">
                    <span className="field-label">Deterministic Plan (0 tokens spent)</span>
                    <span className="spacer" />
                    <span className="muted mono">
                      {draftResult.plan.counts.heldout} held-out + {draftResult.plan.counts.train} train (~
                      {draftResult.plan.estimated_calls} calls)
                    </span>
                  </div>
                  <p className="muted">
                    Held-out split builds first with disjoint variety seeds across{" "}
                    {draftResult.plan.axes.map((a) => `${a.name} (${a.values.length})`).join(", ") || "default slots"}.
                  </p>
                  {draftResult.plan.provider_egress_notice && (
                    <p className="muted">{draftResult.plan.provider_egress_notice}</p>
                  )}
                </div>

                {draftResult.warnings.length > 0 && (
                  <div className="banner banner-warn">
                    {draftResult.warnings.map((w, i) => (
                      <div key={i}>{w}</div>
                    ))}
                  </div>
                )}

                <label className="describe-field">
                  <span className="field-label">Editable ConceptDataSpec YAML</span>
                  <textarea
                    className="input code-edit"
                    rows={10}
                    spellCheck={false}
                    value={specYaml}
                    onChange={(e) => setSpecYaml(e.target.value)}
                  />
                </label>
              </>
            )}

            {previewError && <div className="banner banner-bad">{previewError}</div>}
            {buildError && <div className="banner banner-bad">{buildError}</div>}

            {previewResult && (
              <div className="describe-plan" aria-label="Corpus preview rows">
                <div className="row-actions">
                  <span className="field-label">
                    Preview ({previewResult.generated}/{previewResult.requested_preview} rows generated
                    {previewResult.rejected > 0 ? `, ${previewResult.rejected} rejected` : ""})
                  </span>
                </div>
                {previewResult.provider_egress_notice && (
                  <p className="muted">{previewResult.provider_egress_notice}</p>
                )}
                {previewResult.rows.length === 0 ? (
                  <p className="muted">No rows passed validation in this preview sample.</p>
                ) : (
                  <div className="corpus-preview-list">
                    {previewResult.rows.map((row, idx) => (
                      <div key={idx} className="corpus-preview-row">
                        <div className="corpus-preview-head">
                          <span className="mono muted">#{idx + 1}</span>
                          {varietyEntries(row).map(([vk, vv]) => (
                            <span key={vk} className="review-flag">
                              {vk}: {vv}
                            </span>
                          ))}
                        </div>
                        {Object.entries(row)
                          .filter(([k]) => k !== "provenance")
                          .map(([k, v]) => (
                            <div key={k} className="review-kv">
                              <span className="mono muted">{k}:</span> <span>{summarizeRowText(v)}</span>
                            </div>
                          ))}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {tab === "traces" && (
          <div className="describe-form">
            <p className="muted">{sourceMeta.note}</p>

            <div className="corpus-grid-2">
              <label className="describe-field">
                <span className="field-label">Trace source</span>
                <select
                  className="select"
                  value={traceSource}
                  onChange={(e) => handleSourceChange(e.target.value as CorpusPullSource)}
                >
                  {TRACE_SOURCES.map((src) => (
                    <option key={src.id} value={src.id}>
                      {src.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="describe-field">
                <span className="field-label">Target corpus shape</span>
                <select
                  className="select"
                  value={traceShape}
                  onChange={(e) => setTraceShape(e.target.value as CorpusPullShape)}
                >
                  <option value="sft">SFT Conversations</option>
                  <option value="decision">Decision / Classifier</option>
                  <option value="router">Model Router</option>
                </select>
              </label>
            </div>

            {traceSource === "jsonl" ? (
              <div className="describe-plan">
                <div className="row-actions">
                  <span className="field-label">Trace file</span>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={uploadingTrace}
                    onClick={() => traceFileRef.current?.click()}
                  >
                    {uploadingTrace ? "Uploading…" : uploadedTraceName ? "Choose Different File…" : "Upload JSONL…"}
                  </button>
                </div>
                <p className="muted">
                  {uploadedTraceName
                    ? `Ready: ${uploadedTraceName}`
                    : "Choose a .jsonl or .json trace export from SITREP, OpenAI, Anthropic, or Harbor."}
                </p>
                <input
                  ref={traceFileRef}
                  type="file"
                  hidden
                  accept=".jsonl,.json"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (!f) return;
                    setUploadingTrace(true);
                    setPullError(null);
                    client
                      .uploadFile(f)
                      .then((rec) => {
                        setUploadedTracePath(rec.path);
                        setUploadedTraceName(rec.filename);
                      })
                      .catch((err) => setPullError(errorText(err)))
                      .finally(() => setUploadingTrace(false));
                  }}
                />
              </div>
            ) : (
              <>
                <label className="describe-field">
                  <span className="field-label">Host URL</span>
                  <input
                    className="input mono"
                    placeholder={sourceMeta.defaultHost}
                    value={traceHost}
                    onChange={(e) => setTraceHost(e.target.value)}
                  />
                </label>

                <div className="describe-plan">
                  <div className="field-label">Credentials</div>
                  <p className="muted">Used once for this pull — never saved to disk.</p>

                  {traceSource === "sitrep" && (
                    <label className="describe-field">
                      <span className="field-label">SITREP Admin Token (X-Sitrep-Token)</span>
                      <input
                        type="password"
                        autoComplete="off"
                        className="input mono"
                        placeholder="Paste SITREP token"
                        value={sitrepToken}
                        onChange={(e) => setSitrepToken(e.target.value)}
                      />
                    </label>
                  )}

                  {traceSource === "langfuse" && (
                    <div className="corpus-grid-2">
                      <label className="describe-field">
                        <span className="field-label">Public Key</span>
                        <input
                          type="password"
                          autoComplete="off"
                          className="input mono"
                          placeholder="pk-lf-…"
                          value={publicKey}
                          onChange={(e) => setPublicKey(e.target.value)}
                        />
                      </label>
                      <label className="describe-field">
                        <span className="field-label">Secret Key</span>
                        <input
                          type="password"
                          autoComplete="off"
                          className="input mono"
                          placeholder="sk-lf-…"
                          value={secretKey}
                          onChange={(e) => setSecretKey(e.target.value)}
                        />
                      </label>
                    </div>
                  )}

                  {(traceSource === "langsmith" || traceSource === "braintrust") && (
                    <label className="describe-field">
                      <span className="field-label">API Key</span>
                      <input
                        type="password"
                        autoComplete="off"
                        className="input mono"
                        placeholder={traceSource === "langsmith" ? "lsv2_…" : "bt-…"}
                        value={apiKey}
                        onChange={(e) => setApiKey(e.target.value)}
                      />
                    </label>
                  )}

                  {traceSource === "posthog" && (
                    <label className="describe-field">
                      <span className="field-label">Personal API Key</span>
                      <input
                        type="password"
                        autoComplete="off"
                        className="input mono"
                        placeholder="phx_…"
                        value={personalApiKey}
                        onChange={(e) => setPersonalApiKey(e.target.value)}
                      />
                    </label>
                  )}
                </div>
              </>
            )}

            <div className="corpus-grid-2">
              <label className="describe-field">
                <span className="field-label">Provider project (optional)</span>
                <input
                  className="input"
                  placeholder="e.g. prod-support"
                  value={traceProject}
                  onChange={(e) => setTraceProject(e.target.value)}
                />
              </label>
              <label className="describe-field">
                <span className="field-label">Model filter (optional)</span>
                <input
                  className="input mono"
                  placeholder="e.g. gpt-4o"
                  value={traceModel}
                  onChange={(e) => setTraceModel(e.target.value)}
                />
              </label>
              <label className="describe-field">
                <span className="field-label">Feedback tag (optional)</span>
                <input
                  className="input"
                  placeholder="e.g. thumbs_up"
                  value={traceFeedback}
                  onChange={(e) => setTraceFeedback(e.target.value)}
                />
              </label>
              <label className="describe-field">
                <span className="field-label">Tags (comma-separated, optional)</span>
                <input
                  className="input"
                  placeholder="e.g. billing, escalated"
                  value={traceTags}
                  onChange={(e) => setTraceTags(e.target.value)}
                />
              </label>
            </div>

            <div className="corpus-grid-2">
              <label className="describe-field">
                <span className="field-label">Row limit</span>
                <input
                  type="number"
                  min={1}
                  max={100000}
                  className="input mono"
                  value={traceLimit}
                  onChange={(e) => setTraceLimit(Math.max(1, Number(e.target.value) || 500))}
                />
              </label>
              {(showPrivateLanToggle || showInsecureToggle) && (
                <div className="describe-field">
                  {showPrivateLanToggle && (
                    <label className="corpus-check-row">
                      <input
                        type="checkbox"
                        checked={allowPrivateLan}
                        onChange={(e) => setAllowPrivateLan(e.target.checked)}
                      />
                      <span>Allow private LAN host (e.g. 10.x.x.x / 172.16.x.x)</span>
                    </label>
                  )}
                  {showInsecureToggle && (
                    <label className="corpus-check-row">
                      <input
                        type="checkbox"
                        checked={allowInsecureHttp}
                        onChange={(e) => setAllowInsecureHttp(e.target.checked)}
                      />
                      <span>Allow plain HTTP for self-hosted server</span>
                    </label>
                  )}
                </div>
              )}
            </div>

            {pullError && <div className="banner banner-bad">{pullError}</div>}
          </div>
        )}

        {tab === "documents" && (
          <div className="describe-form">
            <div className="describe-plan">
              <div className="field-label">Generate Q&amp;A Examples from Documents</div>
              <p className="muted">
                Upload a PDF, Word document, Markdown file, or plain text file to generate question-and-answer training
                examples using Studio&apos;s local document generator.
              </p>
              <div className="row-actions" style={{ marginTop: "var(--s-3)" }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={docBusy}
                  onClick={() => {
                    if (onOpenDocuments) {
                      onOpenDocuments();
                    } else {
                      docFileRef.current?.click();
                    }
                  }}
                >
                  {docBusy ? "Uploading…" : "Choose Document (PDF, DOCX, MD, TXT)…"}
                </button>
              </div>
              <input
                ref={docFileRef}
                type="file"
                hidden
                accept=".pdf,.docx,.md,.markdown,.txt"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleDocumentChosen(f);
                }}
              />
            </div>
            {docError && <div className="banner banner-bad">{docError}</div>}
          </div>
        )}
      </div>
    </Sheet>
  );
}
