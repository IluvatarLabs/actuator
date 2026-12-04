import { useEffect, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconCompare, IconRefresh, IconSend } from "../components/Icons";
import type { ChatMessage, CompareTurn, JobSummary } from "../types";

interface ChatViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  prefillPrompt: string | null;
  onConsumePrefill: () => void;
}

export function ChatView({
  client,
  job,
  prefillPrompt,
  onConsumePrefill,
}: ChatViewProps) {
  const [compareMode, setCompareMode] = useState(true);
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

  const [singleHistory, setSingleHistory] = useState<ChatMessage[]>([]);
  const [compareTurns, setCompareTurns] = useState<CompareTurn[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const targetParams = customArtifact.trim()
    ? { artifact: customArtifact.trim() }
    : job
      ? { job_id: job.id }
      : null;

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
        if (active) setMetaError((err as Error).message);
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

  const sendMessage = async () => {
    const prompt = input.trim();
    if (!prompt || !targetParams || streaming) return;
    setInput("");
    setError(null);
    setStreaming(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      if (compareMode) {
        const turnId = `t-${Date.now()}`;
        const trainedMsgs: ChatMessage[] = [
          ...compareTurns.flatMap((t) => [
            { role: "user" as const, content: t.prompt },
            { role: "assistant" as const, content: t.trained },
          ]),
          { role: "user", content: prompt },
        ];
        const baseMsgs: ChatMessage[] = [
          ...compareTurns.flatMap((t) => [
            { role: "user" as const, content: t.prompt },
            { role: "assistant" as const, content: t.base },
          ]),
          { role: "user", content: prompt },
        ];
        setCompareTurns((prev) => [
          ...prev,
          { id: turnId, prompt, base: "", trained: "", streaming: true },
        ]);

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
              setCompareTurns((prev) =>
                prev.map((t) =>
                  t.id === turnId
                    ? { ...t, instantToggle: Boolean(data?.instant_toggle) }
                    : t,
                ),
              );
            } else if (ev.event === "delta" && typeof data?.delta === "string") {
              const side = data.side === "base" ? "base" : "trained";
              setCompareTurns((prev) =>
                prev.map((t) =>
                  t.id === turnId ? { ...t, [side]: t[side] + (data.delta as string) } : t,
                ),
              );
            } else if (ev.event === "error") {
              setError(String(data?.reason || "Chat stream failed"));
            } else if (ev.event === "done") {
              setCompareTurns((prev) =>
                prev.map((t) => (t.id === turnId ? { ...t, streaming: false } : t)),
              );
            }
          },
          ctrl.signal,
        );
      } else {
        const nextHistory: ChatMessage[] = [...singleHistory, { role: "user", content: prompt }];
        setSingleHistory([...nextHistory, { role: "assistant", content: "" }]);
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
              setSingleHistory((prev) => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.role === "assistant") {
                  copy[copy.length - 1] = { ...last, content: last.content + (data.delta as string) };
                }
                return copy;
              });
            } else if (ev.event === "error") {
              setError(String(data?.reason || "Chat stream failed"));
            }
          },
          ctrl.signal,
        );
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError((err as Error).message);
      }
    } finally {
      setStreaming(false);
      setCompareTurns((prev) => prev.map((t) => ({ ...t, streaming: false })));
    }
  };

  const resetChat = () => {
    abortRef.current?.abort();
    setSingleHistory([]);
    setCompareTurns([]);
    setError(null);
  };

  const unloadModel = async () => {
    try {
      await client.unloadChat();
      setModelMeta((prev) => (prev ? { ...prev, warm: false } : prev));
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const isAdvisoryOrRegressed = job?.outcome === "worse" || job?.outcome === "same";

  return (
    <div className="workspace-page chat-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Chat & Instant Compare</h1>
          <p className="page-sub">
            Stream responses token by token. LoRA runs toggle the adapter on one warm base model in
            1× VRAM.
          </p>
        </div>
        <div className="header-actions">
          <div className="segmented segmented-sm">
            <button
              type="button"
              className={`seg-btn ${compareMode ? "is-active" : ""}`}
              onClick={() => setCompareMode(true)}
            >
              <IconCompare size={14} />
              Side-by-Side
            </button>
            <button
              type="button"
              className={`seg-btn ${!compareMode ? "is-active" : ""}`}
              onClick={() => setCompareMode(false)}
            >
              Trained Only
            </button>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={resetChat}>
            <IconRefresh size={14} />
            New Conversation
          </button>
          {modelMeta?.warm && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => void unloadModel()}
            >
              Unload VRAM
            </button>
          )}
        </div>
      </div>

      {/* Advisory / Regressed access notice — never lock users out! */}
      {isAdvisoryOrRegressed && (
        <div className="banner banner-warn">
          This run&apos;s verdict was <strong>{job?.outcome}</strong> — chat stays fully enabled so
          you can compare outputs side by side and diagnose what changed.
        </div>
      )}

      {/* Controls bar */}
      <div className="chat-controls-bar">
        <label className="field-inline">
          <span className="muted">Model folder override</span>
          <input
            className="input input-sm"
            placeholder={job ? `Using run ${job.id.slice(0, 8)}` : "/path/to/model-or-adapter"}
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
            style={{ width: 72 }}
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
            style={{ width: 88 }}
            value={maxTokens}
            onChange={(e) => setMaxTokens(Number(e.target.value) || 512)}
          />
        </label>
        {modelMeta?.thinking.offered && (
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={Boolean(thinking)}
              onChange={(e) => setThinking(e.target.checked)}
            />
            <span>Thinking</span>
          </label>
        )}
        {modelMeta?.is_adapter && (
          <span className="pill pill-good">0s Adapter Toggle · 1× VRAM</span>
        )}
      </div>

      {metaError && <div className="banner banner-warn">{metaError}</div>}
      {error && <div className="banner banner-bad">{error}</div>}

      {/* Transcript area */}
      <div className="chat-transcript">
        {compareMode ? (
          compareTurns.length === 0 ? (
            <div className="empty-state">
              <h3>Compare Base vs Trained Side by Side</h3>
              <p className="muted">
                Send a prompt below to stream both the original model and your trained model in one
                pass.
              </p>
            </div>
          ) : (
            <div className="stack-md">
              {compareTurns.map((turn) => (
                <div key={turn.id} className="compare-turn">
                  <div className="chat-user-bubble">{turn.prompt}</div>
                  <div className="compare-cols">
                    <div className="compare-box">
                      <div className="row-between">
                        <span className="compare-label">Original Base</span>
                        {turn.instantToggle && <span className="muted">adapter off</span>}
                      </div>
                      <p className="chat-text">{turn.base || (turn.streaming ? "..." : "")}</p>
                    </div>
                    <div className="compare-box compare-box-trained">
                      <div className="row-between">
                        <span className="compare-label">Trained Model</span>
                        {turn.instantToggle && <span className="muted">adapter on</span>}
                      </div>
                      <p className="chat-text">{turn.trained || (turn.streaming ? "..." : "")}</p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )
        ) : singleHistory.length === 0 ? (
          <div className="empty-state">
            <h3>Start a Conversation</h3>
            <p className="muted">Test your trained checkpoint with streaming token output.</p>
          </div>
        ) : (
          <div className="stack-sm">
            {singleHistory.map((msg, idx) => (
              <div
                key={idx}
                className={msg.role === "user" ? "chat-user-bubble" : "chat-assistant-bubble"}
              >
                <span className="compare-label">
                  {msg.role === "user" ? "You" : "Trained Model"}
                </span>
                <p className="chat-text">{msg.content || (streaming ? "..." : "")}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Composer */}
      <form
        className="chat-composer"
        onSubmit={(e) => {
          e.preventDefault();
          void sendMessage();
        }}
      >
        <input
          className="input"
          placeholder={
            targetParams
              ? compareMode
                ? "Ask both models side by side..."
                : "Message your trained model..."
              : "Finish a run or enter a model folder path above to chat"
          }
          disabled={!targetParams || streaming}
          value={input}
          onChange={(e) => setInput(e.target.value)}
        />
        {streaming ? (
          <button
            type="button"
            className="btn btn-danger"
            onClick={() => abortRef.current?.abort()}
          >
            Stop
          </button>
        ) : (
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!targetParams || !input.trim()}
          >
            <IconSend size={14} />
            Send
          </button>
        )}
      </form>
    </div>
  );
}
