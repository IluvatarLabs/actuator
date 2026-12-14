// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { Fragment, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { ActuatorClient } from "../api";
import { IconChat } from "../components/Icons";
import { SteeringToolbar } from "../components/SteeringToolbar";
import { AppContext } from "../context";
import { errorText } from "../strings";
import type { ChatThreadSummary, JobSummary, LocalModelItem, ProviderCliItem, SteeringChatInfo } from "../types";
import "../chat/chat.css";
import { Composer } from "../chat/Composer";
import { resolveSettings, SettingsPanel } from "../chat/Settings";
import { chatInfo, plainError, unloadChat, type PlainError, type Remedy, type Target } from "../chat/server";
import {
  ask,
  askOriginal,
  getConversation,
  getModel,
  markWarm,
  newChat,
  replaceConversation,
  setBackendFor,
  setFolderFor,
  stop,
  updateConversation,
  updateModel,
  updateTurn,
  useConversation,
  useExternalBackend,
  useFolder,
  useModel,
  type ChatSettings,
  type Turn,
} from "../chat/store";
import { ErrorNote, latestSpeed, ReplyView, ScrollPane, UserMessage } from "../chat/Thread";
import { ContextMeter, folderName, ModelSwitcher, NewChatButton, usePopover } from "../chat/Toolbar";

interface ChatViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  runNumber: number | null;
  finishedRuns?: JobSummary[];
  onSelectJob?: (job: JobSummary) => void;
  prefillPrompt: string | null;
  onConsumePrefill: () => void;
  /** Opens the training engine's install; without it, a missing engine is told in the
   * server's words. */
  onInstallEngine?: () => void;
  /** Whether the training engine is installed (the add-on list's reading); undefined while not
   * known. When it goes in, what failed for want of it is asked again. */
  engineInstalled?: boolean;
}

/** The element the window's toolbar keeps for the chat, when it has one. */
function useSlot(id: string): HTMLElement | null {
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  useLayoutEffect(() => {
    const found = document.getElementById(id);
    if (found !== slot) setSlot(found);
  });
  return slot;
}

/** A model id for people: a Hugging Face cache folder as owner/name, any other folder by
 * its name, a pinned revision dropped. */
function modelName(id: string | null | undefined): string | null {
  if (!id) return null;
  const cached = /models--([^/\\]+?)--([^/\\]+)/.exec(id);
  if (cached) return `${cached[1]}/${cached[2]}`;
  const bare = id.split("@")[0];
  return /^(~|\/|[A-Za-z]:[\\/])/.test(bare) ? folderName(bare) : bare;
}

function shortName(id: string | null): string | null {
  return id ? id.split("/").pop() || id : null;
}

/** The run's own held-back questions, from its record: every scored one (`outcomes`)
 * where the record has them, else the few shown side by side (`examples`). None from a
 * record that does not verify. */
function heldBackOf(receipt: Record<string, unknown> | null): string[] {
  if (!receipt) return [];
  const problems = receipt.integrity_problems;
  if (Array.isArray(problems) && problems.length > 0) return [];
  const heldout = receipt.heldout as Record<string, unknown> | undefined;
  const rows = (Array.isArray(heldout?.outcomes) ? heldout.outcomes : heldout?.examples) as unknown;
  if (!Array.isArray(rows)) return [];
  const prompts = rows
    .map((row) => (row && typeof row === "object" ? (row as { prompt?: unknown }).prompt : null))
    .filter((p): p is string => typeof p === "string" && p.trim().length > 0)
    .map((p) => p.trim());
  return [...new Set(prompts)];
}

const ENDED_WITH_MODEL = ["completed", "stopped"];

export function ChatView({
  client,
  job,
  runNumber,
  finishedRuns = [],
  onSelectJob,
  prefillPrompt,
  onConsumePrefill,
  onInstallEngine,
  engineInstalled,
}: ChatViewProps) {
  const app = useContext(AppContext);
  const jobId = job?.id ?? null;
  const folder = useFolder(jobId);
  const externalBackend = useExternalBackend(jobId);
  const key = externalBackend
    ? `backend:${externalBackend}`
    : folder
      ? `folder:${folder}`
      : jobId
        ? `job:${jobId}`
        : null;
  const target: Target | null = externalBackend
    ? { backend: externalBackend }
    : folder
      ? { artifact: folder }
      : jobId
        ? { job_id: jobId }
        : null;
  const convo = useConversation(key);
  const model = useModel(key);
  const { info } = model;
  const extendedInfo = info as (typeof info & { steering?: SteeringChatInfo | null; reversible_surgery?: boolean }) | null;
  const steeringInfo = extendedInfo?.steering ?? null;
  const reversibleSurgery = extendedInfo?.reversible_surgery === true;
  const [steeringStrength, setSteeringStrength] = useState<number>(1.0);
  const [baking, setBaking] = useState(false);
  const [bakeError, setBakeError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [paneShown, setPaneShown] = useState<"original" | "mine">("mine");
  const switcher = usePopover();
  const settingsPop = usePopover();
  const threadsPop = usePopover();
  const backendPop = usePopover();
  const [savedThreads, setSavedThreads] = useState<ChatThreadSummary[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [threadsError, setThreadsError] = useState<string | null>(null);
  const [ollamaModels, setOllamaModels] = useState<LocalModelItem[]>([]);
  const [cliProviders, setCliProviders] = useState<ProviderCliItem[]>([]);
  const [customBackendInput, setCustomBackendInput] = useState("");
  const lastSavedKeyRef = useRef<string>("");
  const instructionsRef = useRef<HTMLTextAreaElement | null>(null);
  const exampleIndex = useRef(0);
  const prefillTaken = useRef<string | null>(null);

  const lead = useSlot("stage-toolbar-slot");
  const trail = useSlot("stage-toolbar-trailing-slot");
  const inspector = useSlot("chat-inspector-slot");

  const canInstallEngine = Boolean(onInstallEngine);
  const words = useMemo(() => ({ folder: Boolean(folder), installEngine: canInstallEngine }), [folder, canInstallEngine]);

  const ended = (job as (JobSummary & { ended?: string | null }) | null)?.ended;
  const jobState = job?.status;
  const jobOutcome = job?.outcome;

  const refreshThreads = useCallback(() => {
    client
      .chatThreads()
      .then((res) => {
        setSavedThreads(res.threads || []);
        setThreadsError(null);
      })
      .catch((err) => setThreadsError(errorText(err)));
  }, [client]);

  useEffect(() => {
    refreshThreads();
    client
      .localModels()
      .then((res) => setOllamaModels(res.ollama || []))
      .catch(() => setOllamaModels([]));
    client
      .providersClis()
      .then((res) => setCliProviders(res.clis || []))
      .catch(() => setCliProviders([]));
  }, [client, refreshThreads]);

  // What the model is, from the server, each time the chat opens on it.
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
    chatInfo(client, target)
      .then((next) => active && updateModel(key, { info: next, error: null, loading: false }))
      .catch((err) => active && updateModel(key, { info: null, error: plainError(err, words), loading: false }));
    if (!externalBackend && !folder && jobId && getModel(key).heldBack === null) {
      if (jobOutcome === "unverified") updateModel(key, { heldBack: [] });
      else
        client
          .jobDocuments(jobId)
          .then((docs) => updateModel(key, { heldBack: heldBackOf(docs.receipt) }))
          .catch(() => updateModel(key, { heldBack: [] }));
    }
    return () => {
      active = false;
    };
  }, [client, key, externalBackend, folder, jobState, ended, jobOutcome, reload]);

  // Persist active conversation to disk when a turn completes.
  useEffect(() => {
    if (!key || convo.busy || convo.turns.length === 0) return;
    const doneTurns = convo.turns.filter((t) => t.mine.status === "done" || t.mine.status === "stopped");
    if (doneTurns.length === 0) return;
    const fingerprint = `${activeThreadId ?? "new"}:${key}:${doneTurns.length}:${doneTurns[doneTurns.length - 1]?.mine.text.length ?? 0}`;
    if (fingerprint === lastSavedKeyRef.current) return;
    lastSavedKeyRef.current = fingerprint;
    const messages: Record<string, unknown>[] = [];
    if (convo.settings.instructions.trim()) {
      messages.push({ role: "system", content: convo.settings.instructions.trim() });
    }
    for (const turn of doneTurns) {
      messages.push({ role: "user", content: turn.text });
      if (turn.mine.text) messages.push({ role: "assistant", content: turn.mine.text });
    }
    client
      .saveChatThread({
        ...(activeThreadId ? { id: activeThreadId } : {}),
        title: doneTurns[0].text.slice(0, 80),
        backend: externalBackend || info?.backend || "transformers",
        artifact: externalBackend || folder || info?.artifact || null,
        job_id: externalBackend || folder ? null : jobId,
        messages,
        turns: doneTurns,
        settings: convo.settings,
      })
      .then((saved) => {
        if (saved.id && saved.id !== activeThreadId) {
          lastSavedKeyRef.current = `${saved.id}:${key}:${doneTurns.length}:${doneTurns[doneTurns.length - 1]?.mine.text.length ?? 0}`;
          setActiveThreadId(saved.id);
        }
        refreshThreads();
      })
      .catch(() => {
        // Non-blocking: chat stays usable even if persistence fails.
      });
  }, [activeThreadId, client, convo.busy, convo.settings, convo.turns, externalBackend, folder, info?.artifact, info?.backend, jobId, key, refreshThreads]);

  const steeringArtifact = steeringInfo?.artifact ?? null;
  const steeringDefault = steeringInfo?.default_strength ?? 1.0;
  useEffect(() => {
    setSteeringStrength(Math.max(-2.0, Math.min(2.0, Number.isFinite(steeringDefault) ? steeringDefault : 1.0)));
    setBakeError(null);
  }, [steeringArtifact, steeringDefault]);

  const settings = convo.settings;
  const isExternal = Boolean(externalBackend || info?.external);
  const canCompare = Boolean(!isExternal && info && (info.is_adapter || info.base_model || steeringInfo || settings.compareModel.trim()));
  const compare = convo.compare && canCompare;
  const resolved = resolveSettings(settings, info, compare);
  const blocked = resolved.errors.temperature || resolved.errors.maxTokens ? "Check Chat Settings" : null;

  const runLabel = job ? `${job.project || "Default Project"}${runNumber ? ` · Run ${runNumber}` : ""}` : null;
  const label = externalBackend
    ? externalBackend
    : folder
      ? folderName(folder)
      : (runLabel ?? "Choose a Model");
  const baseId = modelName(settings.compareModel.trim() || info?.base_model);
  const baseShort = shortName(baseId);
  const warm = Boolean(info?.warm);
  const deviceTag = !isExternal && info?.device ? `${info.device}${info.dtype ? ` · ${info.dtype}` : ""}` : null;

  const optionsFor = useCallback(
    (asCompare: boolean, temperature?: number, includeSteering = true) => {
      const c = key ? getConversation(key) : null;
      const r = resolveSettings(c?.settings ?? settings, key ? getModel(key).info : null, asCompare);
      const effectiveTarget: Target =
        includeSteering && steeringArtifact
          ? ({ ...target!, steering: { artifact: steeringArtifact, strength: steeringStrength } } as unknown as Target)
          : target!;
      return {
        target: effectiveTarget,
        instructions: (c?.settings ?? settings).instructions,
        temperature: temperature ?? r.temperature,
        max_tokens: r.max_tokens,
        thinking: r.thinking,
        compare_model: r.compare_model,
        words,
      };
    },
    // The target and the settings are read through the key when asked.
    [key, folder, jobId, words, steeringArtifact, steeringStrength],
  );

  const onLoaded = useCallback(() => markWarm(key), [key]);

  /** Ask `text`; with `fromDraft`, it is the composer's message and its picture, which
   * then leave the composer. A starter or Ask Both leaves what is typed where it is. */
  const send = useCallback(
    (text: string, opts: { compare?: boolean; temperature?: number; fromDraft?: boolean } = {}) => {
      if (!key || !target) return;
      const c = getConversation(key);
      const asCompare = opts.compare ?? (c.compare && canCompare);
      const picture = opts.fromDraft ? c.image?.url : undefined;
      ask(client, key, text, picture, asCompare, optionsFor(asCompare, opts.temperature), { onLoaded });
      updateConversation(key, () => ({
        ...(opts.fromDraft ? { draft: "", image: null } : {}),
        ...(opts.compare ? { compare: true } : {}),
      }));
    },
    [client, key, target, canCompare, optionsFor, onLoaded],
  );

  const regenerate = useCallback(
    (turnId: string, change: { withoutPicture?: boolean; single?: boolean } = {}) => {
      if (!key) return;
      const turn = getConversation(key).turns.find((t) => t.id === turnId);
      if (!turn) return;
      const asCompare = turn.compare && !change.single;
      const picture = change.withoutPicture ? undefined : turn.image;
      ask(client, key, turn.text, picture, asCompare, optionsFor(asCompare), { onLoaded }, turn.id);
    },
    [client, key, optionsFor, onLoaded],
  );

  const openSettings = useCallback(() => {
    if (inspector) instructionsRef.current?.focus();
    else settingsPop.setOpen(true);
  }, [inspector, settingsPop]);

  /** Compare with Original: the original alone is asked the last question, which was asked
   * of yours alone, with the settings yours is asked with. Omit steering so the original column
   * stays unsteered; for steering-only sessions the server reuses the warm base weights on
   * `only: "base"` without reloading. */
  const compareTurn = useCallback(
    (turnId: string) => {
      if (key) askOriginal(client, key, turnId, optionsFor(false, undefined, false), { onLoaded });
    },
    [client, key, optionsFor, onLoaded],
  );

  const handleBake = useCallback(async () => {
    setBakeError(null);
    const req = (job?.request || {}) as Record<string, unknown>;
    if (steeringInfo) {
      const steerModel =
        (job?.kind === "steer" && typeof req.model === "string" && req.model) ||
        steeringInfo.model ||
        info?.base_model;
      const hasSteerSource =
        (job?.kind === "steer" && (Boolean(req.preset) || (Boolean(req.pos) && Boolean(req.neg)))) ||
        Boolean(steeringInfo.preset);
      if (steerModel && hasSteerSource) {
        setBaking(true);
        try {
          const body: Record<string, unknown> = {
            kind: "steer",
            model: steerModel,
            strength: steeringStrength,
            bake: "adapter",
          };
          if (job?.project) body.project = job.project;
          if (job?.kind === "steer") {
            for (const copyKey of ["preset", "pos", "neg", "layers", "data"]) {
              if (req[copyKey] !== undefined && req[copyKey] !== null) body[copyKey] = req[copyKey];
            }
          } else if (steeringInfo.preset) {
            body.preset = steeringInfo.preset;
          }
          const created = await client.createJob(body);
          app?.upsertJob(created);
          app?.go({ to: "run", jobId: created.id, stage: "training" });
        } catch (err) {
          setBakeError(errorText(err));
        } finally {
          setBaking(false);
        }
        return;
      }
    }
    if (job && app) {
      app.go({ to: "run", jobId: job.id, stage: "export" });
    }
  }, [app, client, info?.base_model, job, steeringInfo, steeringStrength]);

  /** The engine's install is opened; the error then offers to try again, for when it is in. */
  const installEngine = useCallback(
    (turnId?: string) => {
      onInstallEngine?.();
      if (!key) return;
      const retry = (e?: PlainError) => (e?.remedy === "install-engine" ? { ...e, remedy: "retry" as const } : e);
      const model = getModel(key);
      if (model.error) updateModel(key, { error: retry(model.error) });
      if (turnId) {
        updateTurn(key, turnId, (t) => ({
          ...t,
          mine: { ...t.mine, error: retry(t.mine.error) },
          original: t.original && { ...t.original, error: retry(t.original.error) },
          originalError: retry(t.originalError),
        }));
      }
    },
    [key, onInstallEngine],
  );

  // The engine went in (from here or anywhere): the model is read again, and each question that
  // failed for want of it is asked again, so nothing is left to press.
  const engineBefore = useRef(engineInstalled);
  useEffect(() => {
    const before = engineBefore.current;
    engineBefore.current = engineInstalled;
    if (before !== false || engineInstalled !== true || !key) return;
    if (getModel(key).error?.engine) setReload((n) => n + 1);
    for (const t of getConversation(key).turns) {
      if (t.mine.error?.engine || t.original?.error?.engine || t.originalError?.engine) regenerate(t.id);
    }
  }, [engineInstalled, key, regenerate]);

  /** The one action under a failure. `turnId`: the turn whose reply failed; none for the
   * model's own failure, shown before any turn. */
  const onRemedy = useCallback(
    (remedy: Remedy, turnId?: string) => {
      if (remedy === "switch") switcher.setOpen(true);
      else if (remedy === "compare-with") openSettings();
      else if (remedy === "new-chat") {
        if (key) newChat(key);
      } else if (remedy === "install-engine") installEngine(turnId);
      else if (remedy === "remove-image") {
        if (key) updateConversation(key, () => ({ image: null }));
        if (turnId) regenerate(turnId, { withoutPicture: true });
      } else if (remedy === "compare-off") {
        if (key) updateConversation(key, () => ({ compare: false }));
        if (turnId) regenerate(turnId, { single: true });
      } else {
        if (remedy === "thinking-default" && key) {
          updateConversation(key, (c) => ({ settings: { ...c.settings, thinking: undefined } }));
        }
        if (turnId) regenerate(turnId);
        else setReload((n) => n + 1);
      }
    },
    [key, regenerate, openSettings, switcher, installEngine],
  );

  /** The action under a refusal to ask the original: asking it again asks the original. */
  const onOriginalRemedy = useCallback(
    (remedy: Remedy, turnId: string) => {
      if (remedy === "retry" || remedy === "thinking-default") {
        if (remedy === "thinking-default" && key) {
          updateConversation(key, (c) => ({ settings: { ...c.settings, thinking: undefined } }));
        }
        compareTurn(turnId);
      } else if (remedy === "install-engine") installEngine(turnId);
      else onRemedy(remedy);
    },
    [key, compareTurn, installEngine, onRemedy],
  );

  // Ask Both, from the verdict's examples: the question to both models at temperature 0,
  // the judge's greedy setting, once the model is known.
  useEffect(() => {
    if (!prefillPrompt) {
      prefillTaken.current = null;
      return;
    }
    // Taken once: this runs again before the app clears the prompt.
    if (!key || prefillTaken.current === prefillPrompt) return;
    if (model.loading || (!model.info && !model.error)) return;
    prefillTaken.current = prefillPrompt;
    if (model.info && !getConversation(key).busy) send(prefillPrompt, { compare: true, temperature: 0 });
    else updateConversation(key, () => ({ draft: prefillPrompt }));
    onConsumePrefill();
  }, [prefillPrompt, key, model.loading, model.info, model.error, send, onConsumePrefill]);

  const changeSettings = (patch: Partial<ChatSettings>) => {
    if (key) updateConversation(key, (c) => ({ settings: { ...c.settings, ...patch } }));
  };

  const settingsPanel = (
    <SettingsPanel
      settings={settings}
      errors={resolved.errors}
      info={info}
      baseName={baseId}
      onChange={changeSettings}
      instructionsRef={instructionsRef}
    />
  );

  // ------------------------------------------------------------------ toolbar
  const lastDone = [...convo.turns].reverse().find((t) => t.mine.usage);
  const usedOf = (u?: { prompt_tokens?: number | null; completion_tokens?: number | null }) =>
    u && typeof u.prompt_tokens === "number" && typeof u.completion_tokens === "number"
      ? u.prompt_tokens + u.completion_tokens
      : null;
  const used = lastDone ? Math.max(usedOf(lastDone.mine.usage) ?? -1, usedOf(lastDone.original?.usage) ?? -1) : -1;
  const contextLength = typeof info?.context_length === "number" && info.context_length > 0 ? info.context_length : null;

  const openSavedThread = useCallback(
    async (threadId: string) => {
      try {
        const record = await client.chatThread(threadId);
        let nextKey = key;
        const isExternalArtifact = Boolean(
          record.artifact &&
            (/^(ollama:|ollama\/|cli:|openai:|openai\/|anthropic:|anthropic\/|openrouter:|openrouter\/|vllm:|vllm\/|https?:\/\/)/i.test(
              record.artifact,
            ) ||
              /@https?:\/\//i.test(record.artifact) ||
              (record.backend && record.backend !== "transformers")),
        );
        if (isExternalArtifact && record.artifact) {
          setBackendFor(jobId, record.artifact);
          nextKey = `backend:${record.artifact}`;
        } else if (record.job_id) {
          setBackendFor(jobId, null);
          setFolderFor(jobId, null);
          const matched = finishedRuns.find((r) => r.id === record.job_id);
          if (matched && onSelectJob) onSelectJob(matched);
          nextKey = `job:${record.job_id}`;
        } else if (record.artifact) {
          setBackendFor(jobId, null);
          setFolderFor(jobId, record.artifact);
          nextKey = `folder:${record.artifact}`;
        }
        if (nextKey) {
          const restoredTurns: Turn[] = Array.isArray(record.turns) && record.turns.length > 0
            ? (record.turns as unknown as Turn[])
            : (() => {
                const rebuilt: Turn[] = [];
                const msgs = Array.isArray(record.messages) ? record.messages : [];
                for (let i = 0; i < msgs.length; i += 1) {
                  const msg = msgs[i];
                  if (msg?.role !== "user") continue;
                  const next = msgs[i + 1];
                  const replyText = next?.role === "assistant" && typeof next.content === "string" ? next.content : "";
                  rebuilt.push({
                    id: `saved-${threadId}-${i}`,
                    text: typeof msg.content === "string" ? msg.content : "",
                    compare: false,
                    mine: { text: replyText, status: "done" },
                  });
                }
                return rebuilt;
              })();
          replaceConversation(nextKey, restoredTurns, (record.settings || {}) as Partial<ChatSettings>);
          setActiveThreadId(record.id);
          lastSavedKeyRef.current = `${record.id}:${nextKey}:${restoredTurns.length}:${restoredTurns[restoredTurns.length - 1]?.mine.text.length ?? 0}`;
        }
        threadsPop.setOpen(false);
      } catch (err) {
        setThreadsError(errorText(err));
      }
    },
    [client, finishedRuns, jobId, key, onSelectJob, threadsPop],
  );

  const deleteSavedThread = useCallback(
    async (threadId: string) => {
      try {
        await client.deleteChatThread(threadId);
        if (activeThreadId === threadId) {
          if (key) newChat(key);
          lastSavedKeyRef.current = "";
          setActiveThreadId(null);
        }
        refreshThreads();
      } catch (err) {
        setThreadsError(errorText(err));
      }
    },
    [activeThreadId, client, key, refreshThreads],
  );

  const switcherEl = (
    <div className="cv-switcher-group">
      <ModelSwitcher
        label={label}
        warm={warm}
        runs={finishedRuns}
        currentJobId={jobId}
        folder={folder}
        canPickRun={Boolean(onSelectJob)}
        onPickRun={(run) => {
          setBackendFor(jobId, null);
          setFolderFor(jobId, null);
          setActiveThreadId(null);
          if (run.id !== jobId) onSelectJob?.(run);
        }}
        onPickFolder={(path) => {
          setBackendFor(jobId, null);
          setFolderFor(jobId, path);
          setActiveThreadId(null);
        }}
        onUnload={
          warm
            ? () => {
                // Whether it unloaded is read back from the server either way.
                void unloadChat(client)
                  .then(() => markWarm(null))
                  .catch(() => setReload((n) => n + 1));
              }
            : null
        }
        popover={switcher}
      />
      <div className="cv-switcher" ref={backendPop.ref}>
        <button
          type="button"
          className={`cv-pill ${externalBackend ? "is-active" : ""}`}
          aria-haspopup="menu"
          aria-expanded={backendPop.open}
          title="Switch to Ollama, a local CLI, or an API chat backend (works while training runs)"
          onClick={() => backendPop.setOpen((v) => !v)}
        >
          <span>{externalBackend ? "External" : "Backend"}</span>
        </button>
        {backendPop.open && (
          <div className="cv-menu cv-backend-menu" role="menu">
            <div className="cv-menu-heading">Assistant Backends (usable while training)</div>
            {externalBackend && (
              <button
                type="button"
                role="menuitem"
                className="cv-menu-item"
                onClick={() => {
                  setBackendFor(jobId, null);
                  setActiveThreadId(null);
                  backendPop.setOpen(false);
                }}
              >
                <span className="cv-menu-check" />
                <span>Back to Local Trained Model</span>
              </button>
            )}
            {ollamaModels.length > 0 && (
              <div className="cv-menu-group">
                <div className="cv-menu-heading">Ollama (Local)</div>
                {ollamaModels.map((m) => {
                  const spec = `ollama:${m.id}`;
                  return (
                    <button
                      key={spec}
                      type="button"
                      role="menuitem"
                      className="cv-menu-item"
                      onClick={() => {
                        setBackendFor(jobId, spec);
                        setActiveThreadId(null);
                        backendPop.setOpen(false);
                      }}
                    >
                      <span className="cv-menu-check">{externalBackend === spec ? "✓" : ""}</span>
                      <span>{m.id}</span>
                    </button>
                  );
                })}
              </div>
            )}
            {cliProviders.some((c) => c.available) && (
              <div className="cv-menu-group">
                <div className="cv-menu-heading">Local CLIs</div>
                {cliProviders
                  .filter((c) => c.available)
                  .map((c) => (
                    <button
                      key={c.spec}
                      type="button"
                      role="menuitem"
                      className="cv-menu-item"
                      disabled={c.usable === false}
                      title={c.isolation_note || undefined}
                      onClick={() => {
                        setBackendFor(jobId, c.spec);
                        setActiveThreadId(null);
                        backendPop.setOpen(false);
                      }}
                    >
                      <span className="cv-menu-check">{externalBackend === c.spec ? "✓" : ""}</span>
                      <span>{c.name}</span>
                      {c.usable === false && <span className="cv-menu-aside">Opt-in</span>}
                    </button>
                  ))}
              </div>
            )}
            <div className="cv-menu-rule" />
            <form
              className="cv-menu-folder"
              onSubmit={(e) => {
                e.preventDefault();
                if (!customBackendInput.trim()) return;
                setBackendFor(jobId, customBackendInput.trim());
                setActiveThreadId(null);
                setCustomBackendInput("");
                backendPop.setOpen(false);
              }}
            >
              <input
                className="cv-field"
                placeholder="ollama:llama3.2, cli:claude, openai:gpt-4o-mini"
                aria-label="External chat backend spec"
                value={customBackendInput}
                onChange={(e) => setCustomBackendInput(e.target.value)}
              />
              <button type="submit" className="cv-button" disabled={!customBackendInput.trim()}>
                Use
              </button>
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
        <button
          type="button"
          className="cv-pill"
          aria-haspopup="menu"
          aria-expanded={threadsPop.open}
          onClick={() => {
            refreshThreads();
            threadsPop.setOpen((v) => !v);
          }}
        >
          <span>History{savedThreads.length > 0 ? ` (${savedThreads.length})` : ""}</span>
        </button>
        {threadsPop.open && (
          <div className="cv-menu cv-threads-menu" role="menu">
            <div className="cv-menu-heading">Saved Threads</div>
            {threadsError && <div className="cv-menu-note">{threadsError}</div>}
            {savedThreads.length === 0 ? (
              <div className="cv-menu-note">No saved chats yet. Conversations save automatically after each reply.</div>
            ) : (
              savedThreads.map((t) => (
                <div key={t.id} className="cv-thread-row">
                  <button
                    type="button"
                    role="menuitem"
                    className={`cv-menu-item cv-thread-open ${activeThreadId === t.id ? "is-current" : ""}`}
                    onClick={() => void openSavedThread(t.id)}
                  >
                    <span className="truncate">{t.title || "Untitled chat"}</span>
                    <span className="cv-menu-aside">{t.message_count}</span>
                  </button>
                  <button
                    type="button"
                    className="cv-thread-del"
                    title="Delete saved thread"
                    aria-label={`Delete ${t.title || "thread"}`}
                    onClick={() => void deleteSavedThread(t.id)}
                  >
                    ×
                  </button>
                </div>
              ))
            )}
          </div>
        )}
      </div>
      <NewChatButton
        disabled={!key || (convo.turns.length === 0 && !convo.busy)}
        onClick={() => {
          if (key) newChat(key);
          setActiveThreadId(null);
          lastSavedKeyRef.current = "";
        }}
      />
    </div>
  );
  let toolbar: ReactNode;
  if (lead && trail) toolbar = [createPortal(switcherEl, lead, "lead"), createPortal(actionsEl, trail, "trail")];
  else if (lead) {
    toolbar = createPortal(
      <div className="cv-toolbar-row">
        {switcherEl}
        {actionsEl}
      </div>,
      lead,
      "lead",
    );
  } else {
    toolbar = (
      <div className="cv-header">
        {switcherEl}
        {trail ? createPortal(actionsEl, trail, "trail") : actionsEl}
      </div>
    );
  }

  // ------------------------------------------------------------------ conversation
  const turns = convo.turns;
  const last = turns[turns.length - 1];
  const canRegenerate = (turn: Turn) => turn === last && !convo.busy;
  // The original can be asked the last question afterwards: yours has answered it, the
  // original has not (or its answer failed), there is an original, and the conversation holds
  // no picture, which Compare refuses.
  const hasPicture = turns.some((t) => t.image);
  const canAskOriginal = (turn: Turn) =>
    canRegenerate(turn) &&
    canCompare &&
    !hasPicture &&
    turn.mine.status === "done" &&
    (!turn.original || turn.original.status === "failed" || turn.original.status === "stopped");
  // Compare with Original under yours, unless the refusal beside it already asks again.
  const compareAction = (turn: Turn) =>
    !turn.original &&
    canAskOriginal(turn) &&
    !(turn.originalError && (turn.originalError.remedy === "retry" || turn.originalError.remedy === "thinking-default"))
      ? compareTurn
      : undefined;
  const originalRefusal = (turn: Turn) =>
    turn === last && turn.originalError ? (
      <ErrorNote error={turn.originalError} onRemedy={(r) => onOriginalRemedy(r, turn.id)} />
    ) : null;
  const waitingNote = (turn: Turn, side: "mine" | "original") => {
    const other = side === "mine" ? turn.original : turn.mine;
    if (other?.status === "streaming") return "Starts when the other answer finishes";
    return warm ? "" : "Loading the model…";
  };

  let body: ReactNode;
  if (!key) {
    body = (
      <div className="cv-empty">
        <span className="cv-empty-mark">
          <IconChat size={20} />
        </span>
        <h1 className="cv-empty-title">Chat</h1>
        <p className="cv-empty-text">Finish a training run to chat with it, or open a model folder.</p>
        <button type="button" className="cv-button" onClick={() => switcher.setOpen(true)}>
          Choose a Model
        </button>
      </div>
    );
  } else if (turns.length === 0) {
    const starters = (model.heldBack ?? []).slice(0, 3);
    body = (
      <div className="cv-empty">
        <span className="cv-empty-mark">
          <IconChat size={20} />
        </span>
        <h1 className="cv-empty-title">{label}</h1>
        {model.error ? (
          <ErrorNote error={model.error} onRemedy={(r) => onRemedy(r)} />
        ) : (
          <>
            <p className="cv-empty-text">
              {canCompare && baseShort
                ? `Ask it anything. Turn on Compare with Original to see ${baseShort} answer beside it.`
                : "Ask it anything."}
              {starters.length > 0 && " Or try a question it was tested on and never trained on:"}
            </p>
            {starters.length > 0 && (
              <div className="cv-starters">
                {starters.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="cv-starter"
                    title={prompt}
                    disabled={convo.busy}
                    onClick={() => send(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    );
  } else if (!compare) {
    body = (
      <ScrollPane className="cv-scroll" follow={last} pin={turns.length}>
        <div className="cv-column">
          {turns.map((turn) => (
            <Fragment key={turn.id}>
              <UserMessage text={turn.text} image={turn.image} />
              <ReplyView
                turnId={turn.id}
                reply={turn.mine}
                label={label}
                waitingNote={waitingNote(turn, "mine")}
                canRegenerate={canRegenerate(turn)}
                onRegenerate={regenerate}
                onRemedy={onRemedy}
                onCompare={compareAction(turn)}
              />
              {turn.original?.status === "waiting" && (
                <div className="cv-waiting">
                  <span className="cv-dots" aria-hidden="true">
                    <i />
                    <i />
                    <i />
                  </span>
                  <span>Asking the original…</span>
                </div>
              )}
              {originalRefusal(turn)}
            </Fragment>
          ))}
        </div>
      </ScrollPane>
    );
  } else {
    const pane = (side: "original" | "mine") => (
      <section className={`cv-pane is-${side}`} aria-label={side === "original" ? "The original model" : "Your model"}>
        <header className="cv-pane-head">
          <span className="cv-pane-name" title={side === "original" ? (baseId ?? undefined) : label}>
            {side === "original" ? `Original · ${baseShort ?? "the model it started from"}` : `Yours · ${label}`}
          </span>
          <span className="cv-pane-speed">{latestSpeed(turns, side)}</span>
        </header>
        <ScrollPane className="cv-pane-scroll" follow={last} pin={turns.length}>
          <div className="cv-pane-column">
            {turns.map((turn) => {
              const reply = side === "original" ? turn.original : turn.mine;
              return (
                <Fragment key={turn.id}>
                  <UserMessage text={turn.text} image={turn.image} />
                  {reply && side === "mine" ? (
                    <ReplyView
                      turnId={turn.id}
                      reply={reply}
                      waitingNote={waitingNote(turn, side)}
                      canRegenerate={canRegenerate(turn)}
                      onRegenerate={regenerate}
                      onRemedy={onRemedy}
                      onCompare={compareAction(turn)}
                    />
                  ) : reply ? (
                    // The original's own failure is asked again of the original alone.
                    <ReplyView
                      turnId={turn.id}
                      reply={reply}
                      waitingNote={waitingNote(turn, side)}
                      canRegenerate={canAskOriginal(turn)}
                      onRemedy={onOriginalRemedy}
                    />
                  ) : (
                    (originalRefusal(turn) ?? <p className="cv-not-asked">Asked of yours alone.</p>)
                  )}
                </Fragment>
              );
            })}
          </div>
        </ScrollPane>
      </section>
    );
    body = (
      <div className={`cv-split shows-${paneShown}`}>
        <div className="cv-split-switch" role="tablist" aria-label="Which answers to show">
          {(["original", "mine"] as const).map((side) => (
            <button
              key={side}
              type="button"
              role="tab"
              aria-selected={paneShown === side}
              className={paneShown === side ? "is-active" : ""}
              onClick={() => setPaneShown(side)}
            >
              {side === "original" ? "Original" : "Yours"}
            </button>
          ))}
        </div>
        {pane("original")}
        {pane("mine")}
      </div>
    );
  }

  const thinkingNow = info?.thinking.offered
    ? settings.thinking === undefined
      ? info.thinking.trained
      : settings.thinking
    : undefined;

  return (
    <div className="cv">
      {toolbar}
      {(steeringInfo || reversibleSurgery) && (
        <SteeringToolbar
          steeringInfo={steeringInfo}
          reversibleSurgery={reversibleSurgery}
          strength={steeringStrength}
          onStrengthChange={setSteeringStrength}
          disabled={convo.busy}
          onBake={app || steeringInfo ? () => void handleBake() : undefined}
          baking={baking}
          bakeLabel={steeringInfo ? "Bake into Model" : "Export Merged Model"}
          bakeError={bakeError}
        />
      )}
      {inspector && createPortal(settingsPanel, inspector, "settings")}
      {body}
      <Composer
        draft={convo.draft}
        onDraft={(text) => key && updateConversation(key, () => ({ draft: text }))}
        placeholder={
          !key || model.error
            ? "Choose a model to chat with"
            : compare
              ? "Ask both models…"
              : `Ask ${folder || !job ? label : `${job.project || "Default Project"}${runNumber ? ` (Run ${runNumber})` : ""}`} anything…`
        }
        disabled={!key || Boolean(model.error)}
        busy={convo.busy}
        blocked={blocked}
        onSend={() => send(convo.draft.trim(), { fromDraft: true })}
        onStop={() => key && stop(key)}
        image={convo.image}
        onImage={(image) => key && updateConversation(key, () => ({ image }))}
        canAttach={Boolean(info?.images) && !compare}
        onTryExample={
          model.heldBack && model.heldBack.length > 0
            ? () => {
                const list = model.heldBack!;
                const next = list[exampleIndex.current % list.length];
                exampleIndex.current += 1;
                if (key) updateConversation(key, () => ({ draft: next }));
              }
            : null
        }
        compare={compare}
        onToggleCompare={canCompare && key ? () => updateConversation(key, (c) => ({ compare: !c.compare })) : null}
        thinking={thinkingNow}
        onToggleThinking={
          info?.thinking.offered ? () => changeSettings({ thinking: thinkingNow === true ? false : true }) : null
        }
        settings={settingsPanel}
        onSettingsElsewhere={inspector ? openSettings : null}
        settingsPopover={settingsPop}
        meter={contextLength && used >= 0 ? <ContextMeter used={used} length={contextLength} /> : null}
      />
    </div>
  );
}
