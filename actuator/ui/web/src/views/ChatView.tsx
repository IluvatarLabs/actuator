import { useEffect, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import {
  IconArrowUp,
  IconChat,
  IconPlus,
  IconRefresh,
  IconSliders,
  IconStop,
} from "../components/Icons";
import { Markdown } from "../components/Markdown";
import type { ChatMessage, ChatSessionState, CompareTurn, JobSummary } from "../types";
import { sanitizeErrorMessage } from "../utils/verdict";

interface ChatViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  runNumber: number | null;
  finishedRuns?: JobSummary[];
  chatSessions: Record<string, ChatSessionState>;
  onUpdateChatSession: (
    sessionKey: string,
    updater: (prev: ChatSessionState) => ChatSessionState,
  ) => void;
  onSelectJob?: (job: JobSummary) => void;
  starterPrompts?: string[];
  prefillPrompt: string | null;
  onConsumePrefill: () => void;
}

const FALLBACK_STARTERS = [
  "Summarize the main tasks and guidelines you were trained to follow.",
  "Walk through an example step by step so I can check your tone and format.",
  "Draft a clear, concise answer to a common question from a new user.",
];

const EMPTY_SESSION: ChatSessionState = {
  singleHistory: [],
  compareTurns: [],
  compareMode: false,
};

function splitThinking(raw: string): { thought: string | null; answer: string } {
  const m = raw.match(/^\s*<think>([\s\S]*?)<\/think>\s*([\s\S]*)$/);
  if (!m) return { thought: null, answer: raw };
  return { thought: m[1].trim(), answer: m[2].trim() };
}

function estimateTokens(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return Math.max(words, Math.round(text.length / 4));
}

export function ChatView({
  client,
  job,
  runNumber,
  finishedRuns = [],
  chatSessions,
  onUpdateChatSession,
  onSelectJob,
  starterPrompts,
  prefillPrompt,
  onConsumePrefill,
}: ChatViewProps) {
  const [showParams, setShowParams] = useState(false);
  const [plusOpen, setPlusOpen] = useState(false);
  const [expandedThoughts, setExpandedThoughts] = useState<Record<number, boolean>>({});
  const [customArtifact, setCustomArtifact] = useState("");
  const [input, setInput] = useState("");
  const [temperature, setTemperature] = useState(0.2);
  const [maxTokens, setMaxTokens] = useState(512);
  const [thinking, setThinking] = useState<boolean | null>(null);
  const [modelMeta, setModelMeta] = useState<{
    artifact: string;
    is_adapter: boolean;
    base_model: string | null;
    thinking: { offered: boolean; trained: boolean | null };
    warm: boolean;
  } | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);

  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const transcriptRef = useRef<HTMLDivElement | null>(null);

  const targetParams = customArtifact.trim()
    ? { artifact: customArtifact.trim() }
    : job
      ? { job_id: job.id }
      : null;

  const sessionKey = customArtifact.trim() || job?.id || "__default__";
  const session = chatSessions[sessionKey] || EMPTY_SESSION;
  const singleHistory = session.singleHistory;
  const compareTurns = session.compareTurns;
  const compareMode = session.compareMode;
  const setCompareMode = (next: boolean | ((prev: boolean) => boolean)) => {
    onUpdateChatSession(sessionKey, (prev) => ({
      ...prev,
      compareMode: typeof next === "function" ? next(prev.compareMode) : next,
    }));
  };

  useEffect(() => {
    setModelMeta(null);
    setMetaError(null);
    if (!targetParams) return;
    let active = true;
    client
      .chatInfo(targetParams)
      .then((info) => {
        if (!active) return;
        setModelMeta(info);
        if (info.thinking.offered && thinking === null) {
          setThinking(info.thinking.trained ?? false);
        }
      })
      .catch((err) => {
        if (active) setMetaError(sanitizeErrorMessage((err as Error).message));
      });
    return () => {
      active = false;
    };
  }, [client, job?.id, customArtifact]);

  useEffect(() => {
    if (prefillPrompt) {
      setCompareMode(true);
      setInput(prefillPrompt);
      onConsumePrefill();
    }
  }, [prefillPrompt, onConsumePrefill]);

  useEffect(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [compareTurns, singleHistory]);

  const sendPrompt = async (
    promptText: string,
    opts?: {
      forceCompare?: boolean;
      overrideSingleBase?: ChatMessage[];
      overrideCompareBase?: CompareTurn[];
    },
  ) => {
    const prompt = promptText.trim();
    if (!prompt || !targetParams || streaming) return;
    const useCompare = opts?.forceCompare ?? compareMode;
    const key = sessionKey;

    setInput("");
    setPlusOpen(false);
    setError(null);
    setStreaming(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const startedAt = performance.now();
    let streamedChars = 0;
    let streamedDeltas = 0;
    let backendTps: number | null = null;

    try {
      if (useCompare) {
        const baseTurns = opts?.overrideCompareBase ?? compareTurns;
        const turnId = `t-${Date.now()}`;
        const trainedMsgs: ChatMessage[] = [
          ...baseTurns.flatMap((t) => [
            { role: "user" as const, content: t.prompt },
            { role: "assistant" as const, content: t.trained },
          ]),
          { role: "user", content: prompt },
        ];
        const baseMsgs: ChatMessage[] = [
          ...baseTurns.flatMap((t) => [
            { role: "user" as const, content: t.prompt },
            { role: "assistant" as const, content: t.base },
          ]),
          { role: "user", content: prompt },
        ];
        onUpdateChatSession(key, (prev) => ({
          ...prev,
          compareTurns: [
            ...(opts?.overrideCompareBase ?? prev.compareTurns),
            { id: turnId, prompt, base: "", trained: "", streaming: true },
          ],
        }));

        await client.streamChat(
          {
            ...targetParams,
            compare: true,
            messages: trainedMsgs,
            original_messages: baseMsgs,
            temperature,
            max_tokens: maxTokens,
            thinking: modelMeta?.thinking.offered ? thinking : undefined,
          },
          (ev) => {
            const data = ev.data as Record<string, unknown>;
            if (ev.event === "meta") {
              onUpdateChatSession(key, (prev) => ({
                ...prev,
                compareTurns: prev.compareTurns.map((t) =>
                  t.id === turnId
                    ? { ...t, instantToggle: Boolean(data?.instant_toggle) }
                    : t,
                ),
              }));
            } else if (ev.event === "delta" && typeof data?.delta === "string") {
              const side = data.side === "base" ? "base" : "trained";
              if (side === "trained") {
                streamedChars += data.delta.length;
                streamedDeltas += 1;
              }
              onUpdateChatSession(key, (prev) => ({
                ...prev,
                compareTurns: prev.compareTurns.map((t) =>
                  t.id === turnId ? { ...t, [side]: t[side] + (data.delta as string) } : t,
                ),
              }));
            } else if (ev.event === "error") {
              setError(sanitizeErrorMessage(String(data?.reason || "Chat stream failed")));
            } else if (ev.event === "done") {
              if (typeof data?.tokens_per_second === "number") {
                backendTps = data.tokens_per_second;
              }
              const elapsedSec = Math.max(0.05, (performance.now() - startedAt) / 1000);
              const estTok = Math.max(streamedDeltas, Math.round(streamedChars / 4));
              const tps =
                backendTps !== null
                  ? backendTps
                  : estTok >= 4
                    ? estTok / elapsedSec
                    : undefined;
              onUpdateChatSession(key, (prev) => ({
                ...prev,
                compareTurns: prev.compareTurns.map((t) =>
                  t.id === turnId
                    ? { ...t, streaming: false, elapsedSec, tokensPerSec: tps }
                    : t,
                ),
              }));
            }
          },
          ctrl.signal,
        );
      } else {
        const baseHistory = opts?.overrideSingleBase ?? singleHistory;
        const nextHistory: ChatMessage[] = [...baseHistory, { role: "user", content: prompt }];
        onUpdateChatSession(key, (prev) => ({
          ...prev,
          singleHistory: [...nextHistory, { role: "assistant", content: "" }],
        }));

        await client.streamChat(
          {
            ...targetParams,
            compare: false,
            messages: nextHistory,
            temperature,
            max_tokens: maxTokens,
            thinking: modelMeta?.thinking.offered ? thinking : undefined,
          },
          (ev) => {
            const data = ev.data as Record<string, unknown>;
            if (ev.event === "delta" && typeof data?.delta === "string") {
              streamedChars += data.delta.length;
              streamedDeltas += 1;
              onUpdateChatSession(key, (prev) => {
                const copy = [...prev.singleHistory];
                const last = copy[copy.length - 1];
                if (last && last.role === "assistant") {
                  copy[copy.length - 1] = {
                    ...last,
                    content: last.content + (data.delta as string),
                  };
                }
                return { ...prev, singleHistory: copy };
              });
            } else if (ev.event === "done") {
              if (typeof data?.tokens_per_second === "number") {
                backendTps = data.tokens_per_second;
              }
            } else if (ev.event === "error") {
              setError(sanitizeErrorMessage(String(data?.reason || "Chat stream failed")));
            }
          },
          ctrl.signal,
        );

        const elapsedSec = Math.max(0.05, (performance.now() - startedAt) / 1000);
        onUpdateChatSession(key, (prev) => {
          const copy = [...prev.singleHistory];
          const last = copy[copy.length - 1];
          if (last && last.role === "assistant" && last.content.trim()) {
            const estTok = Math.max(streamedDeltas, estimateTokens(last.content));
            const tps =
              backendTps !== null ? backendTps : estTok >= 4 ? estTok / elapsedSec : undefined;
            copy[copy.length - 1] = {
              ...last,
              elapsedSec,
              tokensPerSec: tps,
            };
          }
          return { ...prev, singleHistory: copy };
        });
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(sanitizeErrorMessage((err as Error).message));
      }
    } finally {
      setStreaming(false);
      onUpdateChatSession(key, (prev) => ({
        ...prev,
        compareTurns: prev.compareTurns.map((t) => ({ ...t, streaming: false })),
      }));
    }
  };

  const regenerateSingle = (assistantIdx: number) => {
    if (streaming) return;
    const prevUserIdx = assistantIdx - 1;
    const userMsg = singleHistory[prevUserIdx];
    if (!userMsg || userMsg.role !== "user") return;
    const trimmed = singleHistory.slice(0, prevUserIdx);
    void sendPrompt(userMsg.content, { forceCompare: false, overrideSingleBase: trimmed });
  };

  const regenerateCompare = (turnIndex: number) => {
    if (streaming) return;
    const targetTurn = compareTurns[turnIndex];
    if (!targetTurn) return;
    const trimmed = compareTurns.slice(0, turnIndex);
    void sendPrompt(targetTurn.prompt, { forceCompare: true, overrideCompareBase: trimmed });
  };

  const resetChat = () => {
    abortRef.current?.abort();
    onUpdateChatSession(sessionKey, (prev) => ({
      singleHistory: [],
      compareTurns: [],
      compareMode: prev.compareMode,
    }));
    setError(null);
    setPlusOpen(false);
  };

  const unloadModel = async () => {
    try {
      await client.unloadChat();
      setModelMeta((prev) => (prev ? { ...prev, warm: false } : prev));
    } catch (err) {
      setError(sanitizeErrorMessage((err as Error).message));
    }
  };

  const starters = starterPrompts && starterPrompts.length > 0 ? starterPrompts : FALLBACK_STARTERS;
  const activeTitle = job
    ? `${job.project || "Model"}${runNumber ? ` · Run ${runNumber}` : ""}`
    : customArtifact.trim()
      ? customArtifact.trim().split("/").pop() || "Custom Model"
      : "Actuator Chat";
  const baseLabel = modelMeta?.base_model?.split("/").pop() || "Original Base";
  const isEmpty = compareMode ? compareTurns.length === 0 : singleHistory.length === 0;

  const adapterStatusText = modelMeta?.is_adapter
    ? modelMeta.warm
      ? "Warm adapter · 0s swap"
      : "Adapter toggle (1× VRAM)"
    : `Temp ${temperature}`;

  return (
    <div className="chat-container">
      {/* Compact Top Bar for quick run switching & fresh conversations */}
      <div className="chat-topbar">
        <div className="chat-topbar-left">
          {finishedRuns.length > 0 && onSelectJob ? (
            <select
              className="input input-sm chat-run-select"
              aria-label="Select trained run"
              value={customArtifact.trim() ? "" : job?.id || ""}
              onChange={(e) => {
                const found = finishedRuns.find((r) => r.id === e.target.value);
                if (found) {
                  setCustomArtifact("");
                  onSelectJob(found);
                }
              }}
            >
              {customArtifact.trim() && (
                <option value="">Custom folder ({activeTitle})</option>
              )}
              {finishedRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.project || "Run"} ({r.id.slice(0, 8)})
                </option>
              ))}
            </select>
          ) : (
            <strong className="chat-topbar-title">{activeTitle}</strong>
          )}
          {modelMeta?.base_model && (
            <span className="muted" style={{ fontSize: 12 }}>
              Base: {baseLabel}
            </span>
          )}
        </div>
        <div className="chat-topbar-right">
          {!isEmpty && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={resetChat}>
              <IconRefresh size={12} />
              New Chat
            </button>
          )}
          <button
            type="button"
            className={`btn btn-secondary btn-sm ${showParams ? "is-active" : ""}`}
            onClick={() => setShowParams((v) => !v)}
          >
            <IconSliders size={12} />
            Parameters
          </button>
        </div>
      </div>

      {/* Collapsible Parameters Strip */}
      {showParams && (
        <div className="chat-params-strip">
          <label className="field-inline">
            <span className="muted">Folder</span>
            <input
              className="input input-sm"
              style={{ width: 210 }}
              placeholder="/path/to/checkpoint"
              value={customArtifact}
              onChange={(e) => setCustomArtifact(e.target.value)}
            />
          </label>
          <label className="field-inline">
            <span className="muted">Temp</span>
            <input
              className="input input-sm"
              type="number"
              min={0}
              max={2}
              step={0.1}
              style={{ width: 64 }}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </label>
          <label className="field-inline">
            <span className="muted">Max tokens</span>
            <input
              className="input input-sm"
              type="number"
              min={16}
              max={8192}
              step={64}
              style={{ width: 82 }}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value) || 512)}
            />
          </label>
          <div style={{ marginLeft: "auto", display: "flex", gap: 8 }}>
            {modelMeta?.warm && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void unloadModel()}
              >
                Unload VRAM
              </button>
            )}
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setShowParams(false)}
            >
              Done
            </button>
          </div>
        </div>
      )}

      {metaError && (
        <div className="banner banner-warn" style={{ margin: "12px 44px 0" }}>
          {metaError}
        </div>
      )}
      {error && (
        <div className="banner banner-bad" style={{ margin: "12px 44px 0" }}>
          {error}
        </div>
      )}

      {/* ==================== EMPTY STATE OR ACTIVE THREAD ==================== */}
      {isEmpty ? (
        <div className="chat-empty-hero">
          <span className="well-icon is-good" style={{ width: 44, height: 44, borderRadius: 14 }}>
            <IconChat size={20} />
          </span>
          <h1 className="chat-empty-title">{activeTitle}</h1>
          <p className="chat-empty-sub">
            {targetParams
              ? compareMode
                ? `Streaming ${baseLabel} beside your trained checkpoint side by side.`
                : `Ask anything, or toggle Compare with Base below to test against ${baseLabel} side by side.`
              : "Finish a training run or pick a local checkpoint folder under Parameters to begin."}
          </p>
          <div className="starter-grid">
            {starters.map((prompt, i) => (
              <button
                key={i}
                type="button"
                className="starter-chip"
                disabled={!targetParams}
                onClick={() => void sendPrompt(prompt)}
              >
                {prompt}
              </button>
            ))}
          </div>
        </div>
      ) : compareMode ? (
        <div className="chat-split-area">
          <div className="split-pane">
            <div className="split-pane-head">
              <span>Original · {baseLabel}</span>
              <span className="muted" style={{ fontWeight: 450 }}>
                Adapter off
              </span>
            </div>
            <div className="stack-md">
              {compareTurns.map((turn) => {
                const parsedBase = splitThinking(turn.base);
                return (
                  <div key={turn.id} className="stack-sm">
                    <div className="user-msg-wrap">
                      <div className="user-bubble">{turn.prompt}</div>
                    </div>
                    <div className="asst-prose muted">
                      {parsedBase.answer ? (
                        <Markdown content={parsedBase.answer} />
                      ) : turn.streaming ? (
                        "…"
                      ) : (
                        ""
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="split-pane" ref={transcriptRef}>
            <div className="split-pane-head">
              <span className="is-trained">Trained · {activeTitle}</span>
              <span className="tone-good" style={{ fontWeight: 500 }}>
                Adapter on
              </span>
            </div>
            <div className="stack-md">
              {compareTurns.map((turn, turnIdx) => {
                const parsedTrained = splitThinking(turn.trained);
                const isLastTurn = turnIdx === compareTurns.length - 1;
                return (
                  <div key={turn.id} className="stack-sm">
                    <div className="user-msg-wrap">
                      <div className="user-bubble">{turn.prompt}</div>
                    </div>
                    <div className="asst-prose">
                      {parsedTrained.answer ? (
                        <Markdown content={parsedTrained.answer} />
                      ) : turn.streaming ? (
                        "…"
                      ) : (
                        ""
                      )}
                    </div>
                    {!turn.streaming && (
                      <div className="asst-actions">
                        <button
                          type="button"
                          onClick={() => void navigator.clipboard.writeText(parsedTrained.answer)}
                        >
                          Copy
                        </button>
                        {isLastTurn && (
                          <button
                            type="button"
                            disabled={streaming}
                            onClick={() => regenerateCompare(turnIdx)}
                          >
                            Regenerate
                          </button>
                        )}
                        {typeof turn.tokensPerSec === "number" && (
                          <span className="muted">~{turn.tokensPerSec.toFixed(1)} tok/s</span>
                        )}
                        {typeof turn.elapsedSec === "number" && (
                          <span className="muted">{turn.elapsedSec.toFixed(1)}s</span>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        <div className="chat-single-scroll" ref={transcriptRef}>
          <div className="chat-single-inner">
            {singleHistory.map((msg, idx) => {
              if (msg.role === "user") {
                return (
                  <div key={idx} className="user-msg-wrap">
                    <div className="user-bubble">{msg.content}</div>
                  </div>
                );
              }
              const parsed = splitThinking(msg.content);
              const thoughtOpen = Boolean(expandedThoughts[idx]);
              const isLast = idx === singleHistory.length - 1;
              return (
                <div key={idx} className="asst-block">
                  <div className="asst-meta">
                    <span className="dot dot-good" />
                    <span>{activeTitle}</span>
                    {modelMeta?.base_model && <span className="muted">· {baseLabel}</span>}
                    {typeof msg.tokensPerSec === "number" && (
                      <span className="muted">· ~{msg.tokensPerSec.toFixed(1)} tok/s</span>
                    )}
                    {typeof msg.elapsedSec === "number" && (
                      <span className="muted">· {msg.elapsedSec.toFixed(1)}s</span>
                    )}
                  </div>
                  {parsed.thought && (
                    <>
                      <button
                        type="button"
                        className="thought-toggle"
                        onClick={() =>
                          setExpandedThoughts((prev) => ({ ...prev, [idx]: !thoughtOpen }))
                        }
                      >
                        {thoughtOpen ? "▾ Hide reasoning" : "▸ View reasoning"}
                      </button>
                      {thoughtOpen && <div className="thought-body">{parsed.thought}</div>}
                    </>
                  )}
                  <div className="asst-prose">
                    {parsed.answer ? (
                      <Markdown content={parsed.answer} />
                    ) : streaming && isLast ? (
                      "…"
                    ) : (
                      ""
                    )}
                  </div>
                  {(!streaming || !isLast) && (
                    <div className="asst-actions">
                      <button
                        type="button"
                        onClick={() => void navigator.clipboard.writeText(parsed.answer)}
                      >
                        Copy
                      </button>
                      {isLast && (
                        <button
                          type="button"
                          disabled={streaming}
                          onClick={() => regenerateSingle(idx)}
                        >
                          Regenerate
                        </button>
                      )}
                      <button
                        type="button"
                        style={{ color: "var(--accent-text)", fontWeight: 550 }}
                        onClick={() => {
                          const prevUser = singleHistory
                            .slice(0, idx)
                            .reverse()
                            .find((m) => m.role === "user");
                          setCompareMode(true);
                          if (prevUser?.content) {
                            void sendPrompt(prevUser.content, { forceCompare: true });
                          }
                        }}
                      >
                        Compare against Base
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ==================== FLOATING COMPOSER ==================== */}
      <div className="composer-stage">
        <form
          className="composer-card"
          onSubmit={(e) => {
            e.preventDefault();
            void sendPrompt(input);
          }}
        >
          {plusOpen && (
            <div className="plus-menu" role="menu">
              <button
                type="button"
                className="pm-item"
                onClick={() => {
                  setInput(starters[0]);
                  setPlusOpen(false);
                }}
              >
                Try a held-out example
              </button>
              <button
                type="button"
                className="pm-item"
                onClick={() => {
                  setCompareMode((v) => !v);
                  setPlusOpen(false);
                }}
              >
                {compareMode ? "Switch to single chat" : "Compare side by side"}
              </button>
              <button
                type="button"
                className="pm-item"
                onClick={() => {
                  setShowParams((v) => !v);
                  setPlusOpen(false);
                }}
              >
                Generation parameters…
              </button>
              <button type="button" className="pm-item" onClick={resetChat}>
                Start fresh conversation
              </button>
            </div>
          )}

          <textarea
            className="composer-input"
            rows={1}
            placeholder={
              targetParams
                ? compareMode
                  ? `Ask both ${baseLabel} and ${activeTitle}…`
                  : `Ask ${activeTitle} anything…`
                : "Finish a run or choose a checkpoint under Parameters to chat…"
            }
            disabled={!targetParams || streaming}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void sendPrompt(input);
              }
            }}
          />

          <div className="composer-bar">
            <div className="comp-left">
              <button
                type="button"
                className="comp-plus"
                aria-label="Chat options"
                title="Tools & options"
                onClick={() => setPlusOpen((v) => !v)}
              >
                <IconPlus size={14} />
              </button>
              <button
                type="button"
                className={`comp-chip ${compareMode ? "is-on" : ""}`}
                onClick={() => setCompareMode((v) => !v)}
              >
                Compare with Base
              </button>
              {modelMeta?.thinking.offered && (
                <button
                  type="button"
                  className={`comp-chip ${thinking ? "is-on" : ""}`}
                  onClick={() => setThinking((v) => !v)}
                >
                  Thinking · {thinking ? "On" : "Off"}
                </button>
              )}
              <button
                type="button"
                className={`comp-chip ${showParams ? "is-on" : ""}`}
                onClick={() => setShowParams((v) => !v)}
              >
                <IconSliders size={12} />
                Parameters
              </button>
              {!isEmpty && (
                <button type="button" className="comp-chip" onClick={resetChat}>
                  <IconRefresh size={12} />
                  New Chat
                </button>
              )}
            </div>

            <div className="comp-right">
              <span className="muted" style={{ fontSize: 12 }}>
                {adapterStatusText}
              </span>
              {streaming ? (
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  onClick={() => abortRef.current?.abort()}
                >
                  <IconStop size={13} />
                  Stop
                </button>
              ) : (
                <button
                  type="submit"
                  className="comp-send"
                  aria-label="Send message"
                  disabled={!targetParams || !input.trim()}
                >
                  <IconArrowUp size={15} />
                </button>
              )}
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
