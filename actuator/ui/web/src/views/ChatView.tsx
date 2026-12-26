// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { Fragment, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { ActuatorClient } from "../api";
import "../chat/chat.css";
import { Composer } from "../chat/Composer";
import { chatInfo, plainError, unloadChat, type PlainError, type Remedy, type Target } from "../chat/server";
import { resolveSettings, SettingsPanel } from "../chat/Settings";
import {
  ask, askOriginal, getConversation, getModel, markWarm, newChat, replaceConversation, setBackendFor, setFolderFor,
  stop, updateConversation, updateModel, updateTurn, useConversation, useExternalBackend, useFolder, useModel,
  type ChatSettings, type Turn,
} from "../chat/store";
import { ErrorNote, latestSpeed, ReplyView, ScrollPane, UserMessage } from "../chat/Thread";
import { ContextMeter, folderName, ModelSwitcher, NewChatButton, usePopover } from "../chat/Toolbar";
import { IconChat } from "../components/Icons";
import { SteeringToolbar } from "../components/SteeringToolbar";
import { AppContext } from "../context";
import { errorText } from "../strings";
import type { ChatThreadSummary, JobSummary, LocalModelItem, ProviderCliItem, SteeringChatInfo } from "../types";

interface ChatViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  runNumber: number | null;
  finishedRuns?: JobSummary[];
  onSelectJob?: (job: JobSummary) => void;
  prefillPrompt: string | null;
  onConsumePrefill: () => void;
  onInstallEngine?: () => void;
  engineInstalled?: boolean;
}

function useSlot(id: string): HTMLElement | null {
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  useLayoutEffect(() => { const found = document.getElementById(id); if (found !== slot) setSlot(found); });
  return slot;
}

function modelName(id: string | null | undefined): string | null {
  if (!id) return null;
  const cached = /models--([^/\\]+?)--([^/\\]+)/.exec(id);
  if (cached) return `${cached[1]}/${cached[2]}`;
  const bare = id.split("@")[0];
  return /^(~|\/|[A-Za-z]:[\\/])/.test(bare) ? folderName(bare) : bare;
}

const shortName = (id: string | null) => (id ? id.split("/").pop() || id : null);

function heldBackOf(receipt: Record<string, unknown> | null): string[] {
  if (!receipt || (Array.isArray(receipt.integrity_problems) && receipt.integrity_problems.length > 0)) return [];
  const heldout = receipt.heldout as Record<string, unknown> | undefined;
  const rows = Array.isArray(heldout?.outcomes) ? heldout.outcomes : heldout?.examples;
  if (!Array.isArray(rows)) return [];
  return [...new Set(rows.map((r) => (r && typeof r === "object" ? (r as { prompt?: unknown }).prompt : null)).filter((p): p is string => typeof p === "string" && p.trim().length > 0).map((p) => p.trim()))];
}

const ENDED_WITH_MODEL = ["completed", "stopped"];

export function ChatView({ client, job, runNumber, finishedRuns = [], onSelectJob, prefillPrompt, onConsumePrefill, onInstallEngine, engineInstalled }: ChatViewProps) {
  const app = useContext(AppContext);
  const jobId = job?.id ?? null;
  const folder = useFolder(jobId);
  const externalBackend = useExternalBackend(jobId);
  const key = externalBackend ? `backend:${externalBackend}` : folder ? `folder:${folder}` : jobId ? `job:${jobId}` : null;
  const target: Target | null = useMemo(
    () => (externalBackend ? { backend: externalBackend } : folder ? { artifact: folder } : jobId ? { job_id: jobId } : null),
    [externalBackend, folder, jobId],
  );
  const convo = useConversation(key);
  const model = useModel(key);
  const { info } = model;
  const extInfo = info as (typeof info & { steering?: SteeringChatInfo | null; reversible_surgery?: boolean }) | null;
  const steeringInfo = extInfo?.steering ?? null;
  const reversibleSurgery = extInfo?.reversible_surgery === true;
  const [steeringStrength, setSteeringStrength] = useState(1.0);
  const [baking, setBaking] = useState(false);
  const [bakeError, setBakeError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [paneShown, setPaneShown] = useState<"original" | "mine">("mine");
  const switcher = usePopover(), settingsPop = usePopover(), threadsPop = usePopover(), backendPop = usePopover();
  const [savedThreads, setSavedThreads] = useState<ChatThreadSummary[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [threadsError, setThreadsError] = useState<string | null>(null);
  const [ollamaModels, setOllamaModels] = useState<LocalModelItem[]>([]);
  const [cliProviders, setCliProviders] = useState<ProviderCliItem[]>([]);
  const [customBackendInput, setCustomBackendInput] = useState("");
  const lastSavedKeyRef = useRef(""), instructionsRef = useRef<HTMLTextAreaElement | null>(null), exampleIndex = useRef(0), prefillTaken = useRef<string | null>(null);

  const lead = useSlot("stage-toolbar-slot"), trail = useSlot("stage-toolbar-trailing-slot"), inspector = useSlot("chat-inspector-slot");
  const words = useMemo(() => ({ folder: Boolean(folder), installEngine: Boolean(onInstallEngine) }), [folder, onInstallEngine]);
  const ended = (job as (JobSummary & { ended?: string | null }) | null)?.ended;
  const jobState = job?.status, jobOutcome = job?.outcome;

  const refreshThreads = useCallback(() => {
    client.chatThreads().then((res) => { setSavedThreads(res.threads || []); setThreadsError(null); }).catch((err) => setThreadsError(errorText(err)));
  }, [client]);

  useEffect(() => {
    refreshThreads();
    client.localModels().then((r) => setOllamaModels(r.ollama || [])).catch(() => setOllamaModels([]));
    client.providersClis().then((r) => setCliProviders(r.clis || [])).catch(() => setCliProviders([]));
  }, [client, refreshThreads]);

  useEffect(() => {
    if (!key || !target) return;
    if (!externalBackend && !folder && jobState && jobState !== "finished") {
      updateModel(key, { info: null, loading: false, error: { text: "This run hasn't finished yet. You can chat with it when it does, or pick an external backend.", remedy: "switch" } });
      return;
    }
    if (!externalBackend && !folder && typeof ended === "string" && !ENDED_WITH_MODEL.includes(ended)) {
      updateModel(key, { info: null, loading: false, error: { text: "This run ended without a model to chat with.", remedy: "switch" } });
      return;
    }
    let active = true;
    updateModel(key, { loading: true });
    chatInfo(client, target).then((next) => active && updateModel(key, { info: next, error: null, loading: false })).catch((err) => active && updateModel(key, { info: null, error: plainError(err, words), loading: false }));
    if (!externalBackend && !folder && jobId && getModel(key).heldBack === null) {
      if (jobOutcome === "unverified") updateModel(key, { heldBack: [] });
      else client.jobDocuments(jobId).then((docs) => updateModel(key, { heldBack: heldBackOf(docs.receipt) })).catch(() => updateModel(key, { heldBack: [] }));
    }
    return () => { active = false; };
  }, [client, key, target, externalBackend, folder, jobId, jobState, ended, jobOutcome, reload, words]);

  useEffect(() => {
    if (!key || convo.busy || convo.turns.length === 0) return;
    const doneTurns = convo.turns.filter((t) => t.mine.status === "done" || t.mine.status === "stopped");
    if (!doneTurns.length) return;
    const fp = `${activeThreadId ?? "new"}:${key}:${doneTurns.length}:${doneTurns[doneTurns.length - 1]?.mine.text.length ?? 0}`;
    if (fp === lastSavedKeyRef.current) return;
    lastSavedKeyRef.current = fp;
    const messages: Record<string, unknown>[] = [];
    if (convo.settings.instructions.trim()) messages.push({ role: "system", content: convo.settings.instructions.trim() });
    for (const turn of doneTurns) { messages.push({ role: "user", content: turn.text }); if (turn.mine.text) messages.push({ role: "assistant", content: turn.mine.text }); }
    client.saveChatThread({
      ...(activeThreadId ? { id: activeThreadId } : {}), title: doneTurns[0].text.slice(0, 80),
      backend: externalBackend || info?.backend || "transformers", artifact: externalBackend || folder || info?.artifact || null,
      job_id: externalBackend || folder ? null : jobId, messages, turns: doneTurns, settings: convo.settings,
    }).then((saved) => {
      if (saved.id && saved.id !== activeThreadId) { lastSavedKeyRef.current = `${saved.id}:${key}:${doneTurns.length}:${doneTurns[doneTurns.length - 1]?.mine.text.length ?? 0}`; setActiveThreadId(saved.id); }
      refreshThreads();
    }).catch(() => {});
  }, [activeThreadId, client, convo.busy, convo.settings, convo.turns, externalBackend, folder, info?.artifact, info?.backend, jobId, key, refreshThreads]);

  const steeringArtifact = steeringInfo?.artifact ?? null, steeringDefault = steeringInfo?.default_strength ?? 1.0;
  useEffect(() => { setSteeringStrength(Math.max(-2.0, Math.min(2.0, Number.isFinite(steeringDefault) ? steeringDefault : 1.0))); setBakeError(null); }, [steeringArtifact, steeringDefault]);

  const settings = convo.settings, isExternal = Boolean(externalBackend || info?.external);
  const canCompare = Boolean(!isExternal && info && (info.is_adapter || info.base_model || steeringInfo || settings.compareModel.trim()));
  const compare = convo.compare && canCompare, resolved = resolveSettings(settings, info, compare);
  const blocked = resolved.errors.temperature || resolved.errors.maxTokens ? "Check Chat Settings" : null;
  const runLabel = job ? `${job.project || "Default Project"}${runNumber ? ` · Run ${runNumber}` : ""}` : null;
  const label = externalBackend ? externalBackend : folder ? folderName(folder) : (runLabel ?? "Choose a Model");
  const baseId = modelName(settings.compareModel.trim() || info?.base_model), baseShort = shortName(baseId), warm = Boolean(info?.warm);
  const deviceTag = !isExternal && info?.device ? `${info.device}${info.dtype ? ` · ${info.dtype}` : ""}` : null;

  const optionsFor = useCallback((asCompare: boolean, temperature?: number, includeSteering = true) => {
    const c = key ? getConversation(key) : null, effSettings = c?.settings ?? settings;
    const r = resolveSettings(effSettings, key ? getModel(key).info : null, asCompare);
    const effectiveTarget: Target = includeSteering && steeringArtifact ? ({ ...target!, steering: { artifact: steeringArtifact, strength: steeringStrength } } as unknown as Target) : target!;
    return { target: effectiveTarget, instructions: effSettings.instructions, temperature: temperature ?? r.temperature, max_tokens: r.max_tokens, thinking: r.thinking, compare_model: r.compare_model, words };
  }, [key, target, settings, words, steeringArtifact, steeringStrength]);

  const onLoaded = useCallback(() => markWarm(key), [key]);
  const send = useCallback((text: string, opts: { compare?: boolean; temperature?: number; fromDraft?: boolean } = {}) => {
    if (!key || !target) return;
    const c = getConversation(key), asCompare = opts.compare ?? (c.compare && canCompare);
    ask(client, key, text, opts.fromDraft ? c.image?.url : undefined, asCompare, optionsFor(asCompare, opts.temperature), { onLoaded });
    updateConversation(key, () => ({ ...(opts.fromDraft ? { draft: "", image: null } : {}), ...(opts.compare ? { compare: true } : {}) }));
  }, [client, key, target, canCompare, optionsFor, onLoaded]);

  const regenerate = useCallback((turnId: string, change: { withoutPicture?: boolean; single?: boolean } = {}) => {
    if (!key) return;
    const turn = getConversation(key).turns.find((t) => t.id === turnId);
    if (!turn) return;
    const asCompare = turn.compare && !change.single;
    ask(client, key, turn.text, change.withoutPicture ? undefined : turn.image, asCompare, optionsFor(asCompare), { onLoaded }, turn.id);
  }, [client, key, optionsFor, onLoaded]);

  const openSettings = useCallback(() => { if (inspector) instructionsRef.current?.focus(); else settingsPop.setOpen(true); }, [inspector, settingsPop]);
  const compareTurn = useCallback((turnId: string) => { if (key) askOriginal(client, key, turnId, optionsFor(false, undefined, false), { onLoaded }); }, [client, key, optionsFor, onLoaded]);

  const handleBake = useCallback(async () => {
    setBakeError(null);
    const req = (job?.request || {}) as Record<string, unknown>;
    if (steeringInfo) {
      const steerModel = (job?.kind === "steer" && typeof req.model === "string" && req.model) || steeringInfo.model || info?.base_model;
      const hasSteerSource = (job?.kind === "steer" && (Boolean(req.preset) || (Boolean(req.pos) && Boolean(req.neg)))) || Boolean(steeringInfo.preset);
      if (steerModel && hasSteerSource) {
        setBaking(true);
        try {
          const body: Record<string, unknown> = { kind: "steer", model: steerModel, strength: steeringStrength, bake: "adapter", ...(job?.project ? { project: job.project } : {}) };
          if (job?.kind === "steer") for (const k of ["preset", "pos", "neg", "layers", "data"]) if (req[k] != null) body[k] = req[k];
          else if (steeringInfo.preset) body.preset = steeringInfo.preset;
          const created = await client.createJob(body);
          app?.upsertJob(created); app?.go({ to: "run", jobId: created.id, stage: "training" });
        } catch (err) { setBakeError(errorText(err)); } finally { setBaking(false); }
        return;
      }
    }
    if (job && app) app.go({ to: "run", jobId: job.id, stage: "export" });
  }, [app, client, info?.base_model, job, steeringInfo, steeringStrength]);

  const installEngine = useCallback((turnId?: string) => {
    onInstallEngine?.();
    if (!key) return;
    const retry = (e?: PlainError) => (e?.remedy === "install-engine" ? { ...e, remedy: "retry" as const } : e);
    const m = getModel(key);
    if (m.error) updateModel(key, { error: retry(m.error) });
    if (turnId) updateTurn(key, turnId, (t) => ({ ...t, mine: { ...t.mine, error: retry(t.mine.error) }, original: t.original && { ...t.original, error: retry(t.original.error) }, originalError: retry(t.originalError) }));
  }, [key, onInstallEngine]);

  const engineBefore = useRef(engineInstalled);
  useEffect(() => {
    const before = engineBefore.current; engineBefore.current = engineInstalled;
    if (before !== false || engineInstalled !== true || !key) return;
    if (getModel(key).error?.engine) setReload((n) => n + 1);
    for (const t of getConversation(key).turns) if (t.mine.error?.engine || t.original?.error?.engine || t.originalError?.engine) regenerate(t.id);
  }, [engineInstalled, key, regenerate]);

  const onRemedy = useCallback((remedy: Remedy, turnId?: string) => {
    if (remedy === "switch") switcher.setOpen(true);
    else if (remedy === "compare-with") openSettings();
    else if (remedy === "new-chat") { if (key) newChat(key); }
    else if (remedy === "install-engine") installEngine(turnId);
    else if (remedy === "remove-image") { if (key) updateConversation(key, () => ({ image: null })); if (turnId) regenerate(turnId, { withoutPicture: true }); }
    else if (remedy === "compare-off") { if (key) updateConversation(key, () => ({ compare: false })); if (turnId) regenerate(turnId, { single: true }); }
    else { if (remedy === "thinking-default" && key) updateConversation(key, (c) => ({ settings: { ...c.settings, thinking: undefined } })); if (turnId) regenerate(turnId); else setReload((n) => n + 1); }
  }, [key, regenerate, openSettings, switcher, installEngine]);

  const onOriginalRemedy = useCallback((remedy: Remedy, turnId: string) => {
    if (remedy === "retry" || remedy === "thinking-default") { if (remedy === "thinking-default" && key) updateConversation(key, (c) => ({ settings: { ...c.settings, thinking: undefined } })); compareTurn(turnId); }
    else if (remedy === "install-engine") installEngine(turnId); else onRemedy(remedy);
  }, [key, compareTurn, installEngine, onRemedy]);

  useEffect(() => {
    if (!prefillPrompt) { prefillTaken.current = null; return; }
    if (!key || prefillTaken.current === prefillPrompt || model.loading || (!model.info && !model.error)) return;
    prefillTaken.current = prefillPrompt;
    if (model.info && !getConversation(key).busy) send(prefillPrompt, { compare: true, temperature: 0 });
    else updateConversation(key, () => ({ draft: prefillPrompt }));
    onConsumePrefill();
  }, [prefillPrompt, key, model.loading, model.info, model.error, send, onConsumePrefill]);

  const changeSettings = (patch: Partial<ChatSettings>) => { if (key) updateConversation(key, (c) => ({ settings: { ...c.settings, ...patch } })); };
  const settingsPanel = <SettingsPanel settings={settings} errors={resolved.errors} info={info} baseName={baseId} onChange={changeSettings} instructionsRef={instructionsRef} />;

  const lastDone = [...convo.turns].reverse().find((t) => t.mine.usage);
  const usedOf = (u?: { prompt_tokens?: number | null; completion_tokens?: number | null }) => u && typeof u.prompt_tokens === "number" && typeof u.completion_tokens === "number" ? u.prompt_tokens + u.completion_tokens : null;
  const used = lastDone ? Math.max(usedOf(lastDone.mine.usage) ?? -1, usedOf(lastDone.original?.usage) ?? -1) : -1;
  const contextLength = typeof info?.context_length === "number" && info.context_length > 0 ? info.context_length : null;

  const openSavedThread = useCallback(async (threadId: string) => {
    try {
      const record = await client.chatThread(threadId);
      let nextKey = key;
      const isExtArt = Boolean(record.artifact && (/^(ollama:|ollama\/|cli:|openai:|openai\/|anthropic:|anthropic\/|openrouter:|openrouter\/|vllm:|vllm\/|https?:\/\/)/i.test(record.artifact) || /@https?:\/\//i.test(record.artifact) || (record.backend && record.backend !== "transformers" && record.backend !== "mlx")));
      if (isExtArt && record.artifact) { setBackendFor(jobId, record.artifact); nextKey = `backend:${record.artifact}`; }
      else if (record.job_id) { setBackendFor(jobId, null); setFolderFor(jobId, null); const m = finishedRuns.find((r) => r.id === record.job_id); if (m && onSelectJob) onSelectJob(m); nextKey = `job:${record.job_id}`; }
      else if (record.artifact) { setBackendFor(jobId, null); setFolderFor(jobId, record.artifact); nextKey = `folder:${record.artifact}`; }
      if (nextKey) {
        const restored: Turn[] = Array.isArray(record.turns) && record.turns.length > 0 ? (record.turns as unknown as Turn[]) : (() => {
          const rebuilt: Turn[] = [], msgs = Array.isArray(record.messages) ? record.messages : [];
          for (let i = 0; i < msgs.length; i++) if (msgs[i]?.role === "user") { const nxt = msgs[i + 1]; rebuilt.push({ id: `saved-${threadId}-${i}`, text: typeof msgs[i].content === "string" ? String(msgs[i].content) : "", compare: false, mine: { text: nxt?.role === "assistant" && typeof nxt.content === "string" ? String(nxt.content) : "", status: "done" } }); }
          return rebuilt;
        })();
        replaceConversation(nextKey, restored, (record.settings || {}) as Partial<ChatSettings>);
        setActiveThreadId(record.id);
        lastSavedKeyRef.current = `${record.id}:${nextKey}:${restored.length}:${restored[restored.length - 1]?.mine.text.length ?? 0}`;
      }
      threadsPop.setOpen(false);
    } catch (err) { setThreadsError(errorText(err)); }
  }, [client, finishedRuns, jobId, key, onSelectJob, threadsPop]);

  const deleteSavedThread = useCallback(async (threadId: string) => {
    try {
      await client.deleteChatThread(threadId);
      if (activeThreadId === threadId) { if (key) newChat(key); lastSavedKeyRef.current = ""; setActiveThreadId(null); }
      refreshThreads();
    } catch (err) { setThreadsError(errorText(err)); }
  }, [activeThreadId, client, key, refreshThreads]);

  const switcherEl = (
    <div className="cv-switcher-group">
      <ModelSwitcher
        label={label} warm={warm} runs={finishedRuns} currentJobId={jobId} folder={folder} canPickRun={Boolean(onSelectJob)}
        onPickRun={(run) => { setBackendFor(jobId, null); setFolderFor(jobId, null); setActiveThreadId(null); if (run.id !== jobId) onSelectJob?.(run); }}
        onPickFolder={(path) => { setBackendFor(jobId, null); setFolderFor(jobId, path); setActiveThreadId(null); }}
        onUnload={warm ? () => { void unloadChat(client).then(() => markWarm(null)).catch(() => setReload((n) => n + 1)); } : null}
        popover={switcher}
      />
      <div className="cv-switcher" ref={backendPop.ref}>
        <button type="button" className={`cv-pill ${externalBackend ? "is-active" : ""}`} aria-haspopup="menu" aria-expanded={backendPop.open} title="Switch to Ollama, a local CLI, or an API chat backend" onClick={() => backendPop.setOpen((v) => !v)}><span>{externalBackend ? "External" : "Backend"}</span></button>
        {backendPop.open && (
          <div className="cv-menu cv-backend-menu" role="menu">
            <div className="cv-menu-heading">Assistant Backends (usable while training)</div>
            {externalBackend && <button type="button" role="menuitem" className="cv-menu-item" onClick={() => { setBackendFor(jobId, null); setActiveThreadId(null); backendPop.setOpen(false); }}><span className="cv-menu-check" /><span>Back to Local Trained Model</span></button>}
            {ollamaModels.length > 0 && <div className="cv-menu-group"><div className="cv-menu-heading">Ollama (Local)</div>{ollamaModels.map((m) => { const spec = `ollama:${m.id}`; return <button key={spec} type="button" role="menuitem" className="cv-menu-item" onClick={() => { setBackendFor(jobId, spec); setActiveThreadId(null); backendPop.setOpen(false); }}><span className="cv-menu-check">{externalBackend === spec ? "✓" : ""}</span><span>{m.id}</span></button>; })}</div>}
            {cliProviders.some((c) => c.available) && <div className="cv-menu-group"><div className="cv-menu-heading">Local CLIs</div>{cliProviders.filter((c) => c.available).map((c) => <button key={c.spec} type="button" role="menuitem" className="cv-menu-item" disabled={c.usable === false} title={c.isolation_note || undefined} onClick={() => { setBackendFor(jobId, c.spec); setActiveThreadId(null); backendPop.setOpen(false); }}><span className="cv-menu-check">{externalBackend === c.spec ? "✓" : ""}</span><span>{c.name}</span>{c.usable === false && <span className="cv-menu-aside">Opt-in</span>}</button>)}</div>}
            <div className="cv-menu-rule" />
            <form className="cv-menu-folder" onSubmit={(e) => { e.preventDefault(); if (!customBackendInput.trim()) return; setBackendFor(jobId, customBackendInput.trim()); setActiveThreadId(null); setCustomBackendInput(""); backendPop.setOpen(false); }}>
              <input className="cv-field" placeholder="ollama:llama3.2, cli:claude, openai:gpt-4o-mini" aria-label="External chat backend spec" value={customBackendInput} onChange={(e) => setCustomBackendInput(e.target.value)} />
              <button type="submit" className="cv-button" disabled={!customBackendInput.trim()}>Use</button>
            </form>
          </div>
        )}
      </div>
      {deviceTag && <span className="cv-device-tag">{deviceTag}</span>}
    </div>
  );
  const actionsEl = (
    <div className="cv-toolbar-actions">
      <div className="cv-switcher" ref={threadsPop.ref}>
        <button type="button" className="cv-pill" aria-haspopup="menu" aria-expanded={threadsPop.open} onClick={() => { refreshThreads(); threadsPop.setOpen((v) => !v); }}><span>History{savedThreads.length > 0 ? ` (${savedThreads.length})` : ""}</span></button>
        {threadsPop.open && (
          <div className="cv-menu cv-threads-menu" role="menu">
            <div className="cv-menu-heading">Saved Threads</div>
            {threadsError && <div className="cv-menu-note">{threadsError}</div>}
            {!savedThreads.length ? <div className="cv-menu-note">No saved chats yet.</div> : savedThreads.map((t) => (
              <div key={t.id} className="cv-thread-row">
                <button type="button" role="menuitem" className={`cv-menu-item cv-thread-open ${activeThreadId === t.id ? "is-current" : ""}`} onClick={() => void openSavedThread(t.id)}><span className="truncate">{t.title || "Untitled chat"}</span><span className="cv-menu-aside">{t.message_count}</span></button>
                <button type="button" className="cv-thread-del" title="Delete saved thread" aria-label={`Delete ${t.title || "thread"}`} onClick={() => void deleteSavedThread(t.id)}>×</button>
              </div>
            ))}
          </div>
        )}
      </div>
      <NewChatButton disabled={!key || (!convo.turns.length && !convo.busy)} onClick={() => { if (key) newChat(key); setActiveThreadId(null); lastSavedKeyRef.current = ""; }} />
    </div>
  );
  const toolbar: ReactNode = lead && trail ? [createPortal(switcherEl, lead, "lead"), createPortal(actionsEl, trail, "trail")]
    : lead ? createPortal(<div className="cv-toolbar-row">{switcherEl}{actionsEl}</div>, lead, "lead")
    : <div className="cv-header">{switcherEl}{trail ? createPortal(actionsEl, trail, "trail") : actionsEl}</div>;

  const turns = convo.turns, last = turns[turns.length - 1], hasPicture = turns.some((t) => t.image);
  const canRegen = (t: Turn) => t === last && !convo.busy;
  const canAskOrig = (t: Turn) => canRegen(t) && canCompare && !hasPicture && t.mine.status === "done" && (!t.original || t.original.status === "failed" || t.original.status === "stopped");
  const compareAct = (t: Turn) => !t.original && canAskOrig(t) && !(t.originalError && (t.originalError.remedy === "retry" || t.originalError.remedy === "thinking-default")) ? compareTurn : undefined;
  const origRefusal = (t: Turn) => (t === last && t.originalError ? <ErrorNote error={t.originalError} onRemedy={(r) => onOriginalRemedy(r, t.id)} /> : null);
  const waitingNote = (t: Turn, side: "mine" | "original") => ((side === "mine" ? t.original : t.mine)?.status === "streaming" ? "Starts when the other answer finishes" : warm ? "" : "Loading the model…");

  let body: ReactNode;
  if (!key) {
    body = <div className="cv-empty"><span className="cv-empty-mark"><IconChat size={20} /></span><h1 className="cv-empty-title">Chat</h1><p className="cv-empty-text">Finish a training run to chat with it, or open a model folder.</p><button type="button" className="cv-button" onClick={() => switcher.setOpen(true)}>Choose a Model</button></div>;
  } else if (!turns.length) {
    const starters = (model.heldBack ?? []).slice(0, 3);
    body = (
      <div className="cv-empty">
        <span className="cv-empty-mark"><IconChat size={20} /></span><h1 className="cv-empty-title">{label}</h1>
        {model.error ? <ErrorNote error={model.error} onRemedy={(r) => onRemedy(r)} /> : (
          <>
            <p className="cv-empty-text">{canCompare && baseShort ? `Ask it anything. Turn on Compare with Original to see ${baseShort} answer beside it.` : "Ask it anything."}{starters.length > 0 && " Or try a held-back question:"}</p>
            {starters.length > 0 && <div className="cv-starters">{starters.map((p) => <button key={p} type="button" className="cv-starter" title={p} disabled={convo.busy} onClick={() => send(p)}>{p}</button>)}</div>}
          </>
        )}
      </div>
    );
  } else if (!compare) {
    body = (
      <ScrollPane className="cv-scroll" follow={last} pin={turns.length}><div className="cv-column">
        {turns.map((turn) => (
          <Fragment key={turn.id}>
            <UserMessage text={turn.text} image={turn.image} />
            <ReplyView turnId={turn.id} reply={turn.mine} label={label} waitingNote={waitingNote(turn, "mine")} canRegenerate={canRegen(turn)} onRegenerate={regenerate} onRemedy={onRemedy} onCompare={compareAct(turn)} />
            {turn.original?.status === "waiting" && <div className="cv-waiting"><span className="cv-dots" aria-hidden="true"><i /><i /><i /></span><span>Asking the original…</span></div>}
            {origRefusal(turn)}
          </Fragment>
        ))}
      </div></ScrollPane>
    );
  } else {
    const pane = (side: "original" | "mine") => (
      <section className={`cv-pane is-${side}`} aria-label={side === "original" ? "The original model" : "Your model"}>
        <header className="cv-pane-head"><span className="cv-pane-name" title={side === "original" ? (baseId ?? undefined) : label}>{side === "original" ? `Original · ${baseShort ?? "the model it started from"}` : `Yours · ${label}`}</span><span className="cv-pane-speed">{latestSpeed(turns, side)}</span></header>
        <ScrollPane className="cv-pane-scroll" follow={last} pin={turns.length}><div className="cv-pane-column">
          {turns.map((turn) => {
            const reply = side === "original" ? turn.original : turn.mine;
            return (
              <Fragment key={turn.id}>
                <UserMessage text={turn.text} image={turn.image} />
                {reply && side === "mine" ? <ReplyView turnId={turn.id} reply={reply} waitingNote={waitingNote(turn, side)} canRegenerate={canRegen(turn)} onRegenerate={regenerate} onRemedy={onRemedy} onCompare={compareAct(turn)} />
                  : reply ? <ReplyView turnId={turn.id} reply={reply} waitingNote={waitingNote(turn, side)} canRegenerate={canAskOrig(turn)} onRemedy={onOriginalRemedy} />
                  : (origRefusal(turn) ?? <p className="cv-not-asked">Asked of yours alone.</p>)}
              </Fragment>
            );
          })}
        </div></ScrollPane>
      </section>
    );
    body = (
      <div className={`cv-split shows-${paneShown}`}>
        <div className="cv-split-switch" role="tablist" aria-label="Which answers to show">
          {(["original", "mine"] as const).map((s) => <button key={s} type="button" role="tab" aria-selected={paneShown === s} className={paneShown === s ? "is-active" : ""} onClick={() => setPaneShown(s)}>{s === "original" ? "Original" : "Yours"}</button>)}
        </div>
        {pane("original")}{pane("mine")}
      </div>
    );
  }

  const thinkingNow = info?.thinking.offered ? (settings.thinking === undefined ? info.thinking.trained : settings.thinking) : undefined;

  return (
    <div className="cv">
      {toolbar}
      {(steeringInfo || reversibleSurgery) && <SteeringToolbar steeringInfo={steeringInfo} reversibleSurgery={reversibleSurgery} strength={steeringStrength} onStrengthChange={setSteeringStrength} disabled={convo.busy} onBake={app || steeringInfo ? () => void handleBake() : undefined} baking={baking} bakeLabel={steeringInfo ? "Bake into Model" : "Export Merged Model"} bakeError={bakeError} />}
      {inspector && createPortal(settingsPanel, inspector, "settings")}
      {body}
      <Composer
        draft={convo.draft} onDraft={(t) => key && updateConversation(key, () => ({ draft: t }))}
        placeholder={!key || model.error ? "Choose a model to chat with" : compare ? "Ask both models…" : `Ask ${folder || !job ? label : `${job.project || "Default Project"}${runNumber ? ` (Run ${runNumber})` : ""}`} anything…`}
        disabled={!key || Boolean(model.error)} busy={convo.busy} blocked={blocked}
        onSend={() => send(convo.draft.trim(), { fromDraft: true })} onStop={() => key && stop(key)}
        image={convo.image} onImage={(img) => key && updateConversation(key, () => ({ image: img }))} canAttach={Boolean(info?.images) && !compare}
        onTryExample={model.heldBack?.length ? () => { const l = model.heldBack!, next = l[exampleIndex.current++ % l.length]; if (key) updateConversation(key, () => ({ draft: next })); } : null}
        compare={compare} onToggleCompare={canCompare && key ? () => updateConversation(key, (c) => ({ compare: !c.compare })) : null}
        thinking={thinkingNow} onToggleThinking={info?.thinking.offered ? () => changeSettings({ thinking: thinkingNow === true ? false : true }) : null}
        settings={settingsPanel} onSettingsElsewhere={inspector ? openSettings : null} settingsPopover={settingsPop}
        meter={contextLength && used >= 0 ? <ContextMeter used={used} length={contextLength} /> : null}
      />
    </div>
  );
}
