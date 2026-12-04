import { useCallback, useEffect, useMemo, useState } from "react";
import { ActuatorClient, loadConnection, saveConnection } from "./api";
import { AddonInstallModal } from "./components/AddonInstallModal";
import { CommandPalette, type PaletteCommand } from "./components/CommandPalette";
import {
  IconCompare,
  IconInspector,
  IconPlay,
  IconRefresh,
  IconSidebar,
} from "./components/Icons";
import { Inspector, type InspectorTab } from "./components/Inspector";
import { Sidebar } from "./components/Sidebar";
import { ProjectOverviewView } from "./views/ProjectOverviewView";
import { qaPairsToJsonl, SetupView } from "./views/SetupView";
import { TrainingView } from "./views/TrainingView";
import { ResultsView } from "./views/ResultsView";
import { CompareRunsView } from "./views/CompareRunsView";
import { ChatView } from "./views/ChatView";
import { ExportView } from "./views/ExportView";
import { ModelsView } from "./views/ModelsView";
import { AddonsView } from "./views/AddonsView";
import { ServerView } from "./views/ServerView";
import { isMacPlatform } from "./utils/verdict";
import type {
  ActiveSurface,
  ActivityEntry,
  AddonInfo,
  BootstrapState,
  ChatSessionState,
  DoctorReport,
  JobDocuments,
  JobSummary,
  LiveRunProgress,
  ModelCatalogEntry,
  ProjectSummary,
  RecipeListing,
  ServerConnection,
  SetupDraft,
  Stage,
  ThemePreference,
  TrainPreviewResponse,
} from "./types";

const STAGES: { id: Stage; label: string; shortcut: string }[] = [
  { id: "setup", label: "Setup", shortcut: "1" },
  { id: "training", label: "Training", shortcut: "2" },
  { id: "results", label: "Verdict", shortcut: "3" },
  { id: "chat", label: "Chat", shortcut: "4" },
  { id: "export", label: "Export", shortcut: "5" },
];

const RUN_KINDS = ["train", "recipe", "resume", "search", "merge", "abliterate"];
const CHAT_STORAGE_KEY = "actuator.chat.sessions.v1";

interface TauriInvokeWindow {
  __TAURI__?: { core?: { invoke?: <T>(cmd: string) => Promise<T> } };
  __ACTUATOR_SERVER__?: { baseUrl?: string; token?: string; ready?: boolean; error?: string | null };
  __ACTUATOR_DESKTOP__?: { platform?: string };
  __ACTUATOR_BOOTSTRAP__?: BootstrapState;
}

function pickDefaultModel(
  doctor: DoctorReport | null,
  models: ModelCatalogEntry[],
  serverDefaultId?: string | null,
): string {
  if (doctor?.default_model?.id) return doctor.default_model.id;
  if (serverDefaultId) return serverDefaultId;
  const preferred = models.find((m) => m.id === "Qwen/Qwen3-4B");
  if (preferred) return preferred.id;
  return models[0]?.id || "Qwen/Qwen3-4B";
}

function createEmptyDraft(defaultModel = "Qwen/Qwen3-4B"): SetupDraft {
  return {
    project: "",
    inputMode: "upload",
    pasteSubMode: "qa",
    uploadedFile: null,
    uploadedDoc: null,
    qaPairs: [{ id: "q1", system: "", prompt: "", completion: "" }],
    rawText: "",
    rawFormat: "source.jsonl",
    hubDataset: "",
    columns: {},
    docLocalModel: "",
    docBackend: "ollama",
    docEndpoint: "http://127.0.0.1:11434",
    docMaxTokens: 1024,
    docSamples: 1,
    model: defaultModel,
    goal: "auto",
    teacherModel: "",
    rlEnvironment: "",
    rlReward: "",
    preset: "balanced",
    evalMode: "fast",
    engine: "actuator",
    adaptation: "lora",
    strictGate: false,
    rollingCheckpoints: true,
    controlSafetyGuard: true,
    controlPreserveKl: "",
    controlReplayDataset: "",
    controlReplayMix: "",
    controlAdaptiveKl: false,
    controlAdaptiveKlTarget: "0.15",
    controlEarlyStop: false,
    overrides: {},
    againFrom: null,
  };
}

function hasDraftContent(draft: SetupDraft): boolean {
  if (draft.project.trim()) return true;
  if (draft.uploadedFile || draft.uploadedDoc) return true;
  if (draft.hubDataset.trim()) return true;
  if (draft.rawText.trim()) return true;
  if (draft.qaPairs.some((p) => p.prompt.trim() || p.completion.trim())) return true;
  if (draft.teacherModel.trim() || draft.rlEnvironment.trim() || draft.rlReward.trim()) return true;
  if (Object.keys(draft.overrides).length > 0) return true;
  return false;
}

function hasValidReplayMix(draft: SetupDraft): boolean {
  const ratio = draft.controlReplayMix.trim();
  const ds = draft.controlReplayDataset.trim();
  if (ratio.includes(":")) {
    const parts = ratio.split(":");
    return Boolean(parts[0].trim()) && Number.isFinite(Number(parts[1]));
  }
  return Boolean(ds && ratio && Number.isFinite(Number(ratio)));
}

function hasValidNumber(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed) return false;
  const n = Number(trimmed);
  return Number.isFinite(n) && n >= 0;
}

function countChangedSettings(draft: SetupDraft): number {
  let count = Object.keys(draft.overrides).length;
  if (draft.evalMode !== "fast") count += 1;
  if (draft.strictGate) count += 1;
  if (!draft.rollingCheckpoints) count += 1;
  if (draft.engine !== "actuator") count += 1;
  if (draft.adaptation !== "lora") count += 1;
  if (!draft.controlSafetyGuard) count += 1;
  if (draft.controlAdaptiveKl) count += 1;
  if (draft.controlEarlyStop) count += 1;
  if (hasValidNumber(draft.controlPreserveKl)) count += 1;
  if (hasValidReplayMix(draft)) count += 1;
  if (draft.goal === "distill" && draft.teacherModel.trim()) count += 1;
  if (draft.goal === "grpo" && (draft.rlEnvironment.trim() || draft.rlReward.trim())) count += 1;
  return count;
}

export function buildTrainRequest(
  draft: SetupDraft,
  doctor?: DoctorReport | null,
): Record<string, unknown> | null {
  const isFull = draft.adaptation === "full";
  const effectivePreset = isFull && draft.preset === "low-memory" ? "balanced" : draft.preset;
  const effectiveEngine =
    draft.engine === "actuator"
      ? undefined
      : draft.engine;

  const body: Record<string, unknown> = {
    kind: "train",
    project: draft.project.trim() || undefined,
    model: draft.model.trim() || undefined,
    mode: effectivePreset === "low-memory" ? undefined : effectivePreset,
    recipe: effectivePreset === "low-memory" ? "low-memory" : undefined,
    engine: effectiveEngine,
    full_finetuning: isFull ? true : undefined,
    no_eval: draft.evalMode === "none" ? true : undefined,
    verify_export: draft.evalMode === "strict" ? true : undefined,
    strict_gate: draft.strictGate ? true : undefined,
    again_from: draft.againFrom || undefined,
    columns: Object.keys(draft.columns).length > 0 ? draft.columns : undefined,
  };

  // Goal, Distill teacher, and RL (GRPO) environment / reward wiring
  if (draft.goal === "distill") {
    body.goal = "distill";
    if (draft.teacherModel.trim()) {
      body.teacher = draft.teacherModel.trim();
    }
  } else if (draft.goal === "grpo") {
    // GRPO is selected automatically by compile_train when given an env:/vf:/harbor:
    // environment or prompt-only rows with --reward (grpo is not a --goal value).
    if (draft.rlReward.trim() && !draft.rlEnvironment.trim()) {
      body.reward = draft.rlReward.trim();
    }
  } else if (draft.goal !== "auto") {
    body.goal = draft.goal;
  }

  // Schema-valid overrides (strictly from the 46 accepted recipe keys)
  const overrides: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(draft.overrides)) {
    if (k.startsWith("control.")) continue;
    if (k === "training.lora_r") {
      overrides["lora.r"] = v;
      continue;
    }
    if (k === "training.lora_alpha") {
      overrides["lora.alpha"] = v;
      continue;
    }
    if (k === "training.batch_size") {
      overrides["training.per_device_train_batch_size"] = v;
      continue;
    }
    overrides[k] = v;
  }

  // QLoRA uses schema-valid quantization ("affine4" on MLX, "nf4" on CUDA/TRL)
  if (draft.adaptation === "qlora") {
    const usesMlx =
      draft.engine === "mlx" ||
      (draft.engine === "actuator" && doctor?.device === "mps" && doctor?.engines?.mlx === null);
    overrides.quantization = usesMlx ? "affine4" : "nf4";
    if (usesMlx) {
      body.engine = "mlx";
    }
  }

  if (isFull) {
    delete overrides.quantization;
    for (const k of Object.keys(overrides)) {
      if (k.startsWith("lora.") || k === "lora_args") delete overrides[k];
    }
  }

  // Rolling checkpoints toggle: disabling sets save_steps=0 and clears save_total_limit
  if (!draft.rollingCheckpoints) {
    overrides["training.save_steps"] = 0;
    overrides["training.save_total_limit"] = null;
  }

  if (Object.keys(overrides).length > 0) {
    body.overrides = overrides;
  }

  // Closed-loop ML-native control parameters (matches both top-level CLI flags & control object)
  const control: Record<string, unknown> = {};
  if (hasValidNumber(draft.controlPreserveKl)) {
    const val = Number(draft.controlPreserveKl.trim());
    body.preserve_kl = val;
    control.preserve_kl = val;
  }
  if (draft.controlAdaptiveKl) {
    const target = hasValidNumber(draft.controlAdaptiveKlTarget)
      ? Number(draft.controlAdaptiveKlTarget.trim())
      : 0.15;
    body.adaptive_kl = target;
    control.adaptive_kl = target;
    if (body.preserve_kl === undefined) {
      body.preserve_kl = 0.1;
      control.preserve_kl = 0.1;
    }
  }
  if (draft.controlEarlyStop) {
    body.early_stop = true;
    control.early_stop = true;
  }
  if (!draft.controlSafetyGuard) {
    control.safety = false;
  }
  if (hasValidReplayMix(draft)) {
    const ratio = draft.controlReplayMix.trim();
    const ds = draft.controlReplayDataset.trim();
    const replaySpec = ratio.includes(":") ? ratio : `${ds}:${ratio}`;
    body.replay_mix = replaySpec;
    control.replay_mix = replaySpec;
  }
  if (Object.keys(control).length > 0) {
    body.control = control;
  }

  // Data source (or managed RL environment when RL goal uses env:/vf:/harbor:)
  if (draft.goal === "grpo" && draft.rlEnvironment.trim()) {
    body.source_hub = draft.rlEnvironment.trim();
    return body;
  }

  if (draft.inputMode === "upload") {
    if (!draft.uploadedFile) return null;
    body.source_path = draft.uploadedFile.path;
    body.source_name = draft.uploadedFile.filename;
  } else if (draft.inputMode === "paste") {
    const text =
      draft.pasteSubMode === "qa" ? qaPairsToJsonl(draft.qaPairs) : draft.rawText.trim();
    if (!text) return null;
    body.source_text = text;
    body.source_name = draft.pasteSubMode === "qa" ? "examples.jsonl" : draft.rawFormat;
  } else if (draft.inputMode === "hub") {
    if (!draft.hubDataset.trim()) return null;
    body.source_hub = draft.hubDataset.trim();
  } else {
    return null;
  }
  return body;
}

function loadPersistedChats(): Record<string, ChatSessionState> {
  try {
    const raw = sessionStorage.getItem(CHAT_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, ChatSessionState>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

export function App() {
  const [connection, setConnection] = useState<ServerConnection>(() => loadConnection());
  const client = useMemo(() => new ActuatorClient(connection), [connection]);

  const [theme, setTheme] = useState<ThemePreference>(() => {
    const saved = localStorage.getItem("actuator.theme");
    return saved === "light" || saved === "dark" ? saved : "system";
  });

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window === "undefined" ? true : window.innerWidth >= 880,
  );
  const [inspectorOpen, setInspectorOpen] = useState(() => {
    try {
      return localStorage.getItem("actuator.inspector") === "open";
    } catch {
      return false;
    }
  });
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("settings");
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [bootstrap, setBootstrap] = useState<BootstrapState | null>(() => {
    const w = window as unknown as TauriInvokeWindow;
    return w.__ACTUATOR_BOOTSTRAP__ && w.__ACTUATOR_BOOTSTRAP__.stage !== "ready"
      ? w.__ACTUATOR_BOOTSTRAP__
      : null;
  });

  const [connected, setConnected] = useState(true);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [docsByJobId, setDocsByJobId] = useState<Record<string, JobDocuments>>({});
  const [liveProgress, setLiveProgress] = useState<LiveRunProgress | null>(null);
  const [models, setModels] = useState<ModelCatalogEntry[]>([]);
  const [serverDefaultModel, setServerDefaultModel] = useState<string | null>(null);
  const [recipes, setRecipes] = useState<RecipeListing | null>(null);
  const [addons, setAddons] = useState<AddonInfo[]>([]);
  const [doctor, setDoctor] = useState<DoctorReport | null>(null);
  const [activity, setActivity] = useState<ActivityEntry[]>([]);

  const [surface, setSurface] = useState<ActiveSurface>({
    kind: "project",
    project: "New Project",
    jobId: null,
    stage: "setup",
    overview: false,
  });
  const [comparePreselect, setComparePreselect] = useState<string[] | undefined>(undefined);
  const [draft, setDraft] = useState<SetupDraft>(() => createEmptyDraft());
  const [preview, setPreview] = useState<TrainPreviewResponse | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [prefillChatPrompt, setPrefillChatPrompt] = useState<string | null>(null);
  const [starterPrompts, setStarterPrompts] = useState<string[]>([]);
  const [chatSessions, setChatSessions] = useState<Record<string, ChatSessionState>>(() =>
    loadPersistedChats(),
  );

  const [addonModalName, setAddonModalName] = useState<string | null>(null);
  const [addonCallback, setAddonCallback] = useState<(() => void) | null>(null);

  const toggleInspector = useCallback((next?: boolean, tab?: InspectorTab) => {
    if (tab) setInspectorTab(tab);
    setInspectorOpen((prev) => {
      const value = typeof next === "boolean" ? next : !prev;
      try {
        localStorage.setItem("actuator.inspector", value ? "open" : "closed");
      } catch {
        // Ignore storage errors.
      }
      return value;
    });
  }, []);

  const updateChatSession = useCallback(
    (key: string, updater: (prev: ChatSessionState) => ChatSessionState) => {
      setChatSessions((prev) => {
        const current: ChatSessionState = prev[key] || {
          singleHistory: [],
          compareTurns: [],
          compareMode: false,
        };
        const updated = updater(current);
        const next = { ...prev, [key]: updated };
        try {
          sessionStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(next));
        } catch {
          // Ignore storage quota errors.
        }
        return next;
      });
    },
    [],
  );

  const pushActivity = useCallback((kind: string, summary: string) => {
    setActivity((prev) => [
      { id: `${Date.now()}-${Math.random()}`, at: new Date().toISOString(), kind, summary },
      ...prev.slice(0, 59),
    ]);
  }, []);

  // Safe window-level drop hygiene: dropping a file outside the data card must never navigate away.
  useEffect(() => {
    const preventNavigation = (e: DragEvent) => {
      e.preventDefault();
    };
    window.addEventListener("dragover", preventNavigation);
    window.addEventListener("drop", preventNavigation);
    return () => {
      window.removeEventListener("dragover", preventNavigation);
      window.removeEventListener("drop", preventNavigation);
    };
  }, []);

  // Desktop Tauri bridge handshake (platform, managed local backend discovery, bootstrap status)
  useEffect(() => {
    const w = window as unknown as TauriInvokeWindow;
    if (w.__ACTUATOR_DESKTOP__?.platform) {
      document.documentElement.dataset.desktop = w.__ACTUATOR_DESKTOP__.platform;
    }

    const applyServerInfo = (info?: { baseUrl?: string; token?: string; ready?: boolean }) => {
      if (!info?.baseUrl) return;
      setConnection((prev) => {
        if (prev.mode === "remote") return prev;
        if (prev.baseUrl === info.baseUrl && prev.token === (info.token || "")) return prev;
        return { mode: "local", baseUrl: info.baseUrl!.replace(/\/+$/, ""), token: info.token || "" };
      });
      if (info.ready) setBootstrap(null);
    };

    const onServerReady = (ev: Event) => {
      const detail = (ev as CustomEvent).detail as { baseUrl?: string; token?: string; ready?: boolean };
      applyServerInfo(detail);
    };
    const onBootstrap = (ev: Event) => {
      const detail = (ev as CustomEvent).detail as BootstrapState;
      setBootstrap(detail.stage === "ready" ? null : detail);
    };

    window.addEventListener("actuator:server-ready", onServerReady);
    window.addEventListener("actuator:bootstrap", onBootstrap);

    const invoke = w.__TAURI__?.core?.invoke;
    if (invoke) {
      invoke<string>("get_platform")
        .then((plat) => {
          document.documentElement.dataset.desktop = plat;
        })
        .catch(() => {});
      invoke<{ baseUrl: string; token: string; ready: boolean; error?: string | null }>(
        "get_server_info",
      )
        .then((info) => {
          if (info.ready && info.baseUrl) {
            applyServerInfo(info);
          } else if (info.error) {
            setBootstrap({ stage: "error", message: info.error, progress: 0 });
          }
        })
        .catch(() => {});
    }

    return () => {
      window.removeEventListener("actuator:server-ready", onServerReady);
      window.removeEventListener("actuator:bootstrap", onBootstrap);
    };
  }, []);

  const handleRetryBackend = useCallback(() => {
    const w = window as unknown as TauriInvokeWindow;
    const invoke = w.__TAURI__?.core?.invoke;
    setBootstrap({ stage: "starting", message: "Restarting local backend…", progress: 0.15 });
    if (invoke) {
      void invoke("restart_backend").catch((err: unknown) => {
        setBootstrap({
          stage: "error",
          message: err instanceof Error ? err.message : "Could not restart backend.",
          progress: 0,
        });
      });
    } else {
      window.location.reload();
    }
  }, []);

  // Apply light / dark theme cleanly (including live system changes)
  useEffect(() => {
    localStorage.setItem("actuator.theme", theme);
    const root = document.documentElement;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const sync = () => {
      root.dataset.theme = theme === "system" ? (mq.matches ? "dark" : "light") : theme;
    };
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, [theme]);

  // Initial state hydration
  const hydrateAll = useCallback(async () => {
    try {
      const [projRes, jobsRes, modelsRes, addonsRes, recipesRes] = await Promise.all([
        client.projects(),
        client.jobs(),
        client.models(),
        client.addons(),
        client.recipes().catch(() => null),
      ]);
      setConnected(true);
      setProjects(Array.isArray(projRes?.projects) ? projRes.projects : []);
      setJobs(Array.isArray(jobsRes?.jobs) ? jobsRes.jobs : []);
      const catalog = Array.isArray(modelsRes?.models) ? modelsRes.models : [];
      setModels(catalog);
      setServerDefaultModel(modelsRes.default?.id || null);
      setAddons(Array.isArray(addonsRes?.addons) ? addonsRes.addons : []);
      if (recipesRes) setRecipes(recipesRes);
      if (modelsRes.default?.id) {
        setDraft((prev) =>
          prev.model ? prev : { ...prev, model: modelsRes.default.id || prev.model },
        );
      }
      client
        .doctor(false)
        .then((doc) => {
          setDoctor(doc);
        })
        .catch(() => {});
    } catch {
      setConnected(false);
    }
  }, [client]);

  useEffect(() => {
    void hydrateAll();
  }, [hydrateAll]);

  // Hydrate verified receipt documents for finished runs so Sidebar, Overview, Compare,
  // Verdict, and Export all reflect real integrity status, heldout counts, and generation warnings.
  useEffect(() => {
    const finishedToLoad = jobs
      .filter((j) => j.status === "finished" && RUN_KINDS.includes(j.kind) && !docsByJobId[j.id])
      .slice(0, 12);
    if (finishedToLoad.length === 0) return;
    let active = true;
    for (const run of finishedToLoad) {
      client
        .jobDocuments(run.id)
        .then((d) => {
          if (active) {
            setDocsByJobId((prev) => (prev[run.id] ? prev : { ...prev, [run.id]: d }));
          }
        })
        .catch(() => {});
    }
    return () => {
      active = false;
    };
  }, [client, jobs, docsByJobId]);

  // Global real-time SSE event stream (/v0/events)
  useEffect(() => {
    const ctrl = new AbortController();
    let active = true;

    const connect = async () => {
      while (active) {
        try {
          await client.consumeSse("/v0/events", {
            signal: ctrl.signal,
            onEvent: (ev) => {
              setConnected(true);
              const payload = ev.data as Record<string, unknown>;
              if (ev.event === "connected") {
                if (Array.isArray(payload.jobs)) setJobs(payload.jobs as JobSummary[]);
                if (Array.isArray(payload.projects))
                  setProjects(payload.projects as ProjectSummary[]);
              } else if (ev.event === "job.created" || ev.event === "job.updated") {
                const updated = payload.job as JobSummary | undefined;
                if (updated) {
                  setJobs((prev) => {
                    const exists = prev.some((j) => j.id === updated.id);
                    return exists
                      ? prev.map((j) => (j.id === updated.id ? updated : j))
                      : [updated, ...prev];
                  });
                  if (updated.status === "finished") {
                    // Refresh verified documents for newly finished jobs.
                    setDocsByJobId((prev) => {
                      const next = { ...prev };
                      delete next[updated.id];
                      return next;
                    });
                  }
                  pushActivity(
                    ev.event === "job.created" ? "Job started" : "Job update",
                    `${updated.kind} (${updated.id.slice(0, 6)}) → ${updated.status}`,
                  );
                  client
                    .projects()
                    .then((r) => setProjects(r.projects))
                    .catch(() => {});
                }
              } else if (ev.event === "job.removed" && typeof payload.id === "string") {
                setJobs((prev) => prev.filter((j) => j.id !== payload.id));
                client
                  .projects()
                  .then((r) => setProjects(r.projects))
                  .catch(() => {});
              } else if (ev.event === "project.renamed") {
                client
                  .projects()
                  .then((r) => setProjects(r.projects))
                  .catch(() => {});
              } else if (ev.event === "addon.done") {
                pushActivity("Add-on", `${String(payload.addon)} → ${String(payload.status)}`);
                client
                  .addons()
                  .then((r) => setAddons(r.addons))
                  .catch(() => {});
                client
                  .doctor(true)
                  .then(setDoctor)
                  .catch(() => {});
              }
            },
          });
        } catch {
          if (!active || ctrl.signal.aborted) break;
          setConnected(false);
        }
        if (!active || ctrl.signal.aborted) break;
        await new Promise((r) => setTimeout(r, 2500));
      }
    };
    const onBeforeUnload = () => {
      active = false;
      ctrl.abort();
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    void connect();
    return () => {
      window.removeEventListener("beforeunload", onBeforeUnload);
      active = false;
      ctrl.abort();
    };
  }, [client, pushActivity]);

  // Debounced in-process recipe preview (<50ms backend) — NEVER swallow errors!
  useEffect(() => {
    const req = buildTrainRequest(draft, doctor);
    if (!req) {
      setPreview(null);
      setPreviewError(null);
      return;
    }
    let cancelled = false;
    setPreviewLoading(true);
    const timer = setTimeout(async () => {
      try {
        const res = await client.trainPreview(req);
        if (!cancelled) {
          setPreview(res);
          setPreviewError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setPreview(null);
          setPreviewError((err as Error).message || "Recipe preview failed.");
        }
      } finally {
        if (!cancelled) setPreviewLoading(false);
      }
    }, 280);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [client, draft, doctor]);

  const startNewProject = useCallback(
    (force = false) => {
      if (!force && hasDraftContent(draft)) {
        const confirmed = window.confirm(
          "Discard the current setup draft and start a new training run?",
        );
        if (!confirmed) return;
      }
      setDraft(createEmptyDraft(pickDefaultModel(doctor, models, serverDefaultModel)));
      setSubmitError(null);
      setPreviewError(null);
      setSurface({
        kind: "project",
        project: "New Project",
        jobId: null,
        stage: "setup",
        overview: false,
      });
    },
    [draft, doctor, models, serverDefaultModel],
  );

  const jobsById = useMemo(() => Object.fromEntries(jobs.map((j) => [j.id, j])), [jobs]);

  const activeProjectName =
    surface.kind === "project" ? surface.project : draft.project || "New Project";
  const activeProjectSummary = useMemo(
    () => projects.find((p) => p.name === activeProjectName) || null,
    [projects, activeProjectName],
  );
  const activeJob =
    surface.kind === "project" && surface.jobId ? jobsById[surface.jobId] || null : null;

  const projectRuns = useMemo(
    () =>
      jobs.filter(
        (j) =>
          (j.project || "Default Project") === activeProjectName && RUN_KINDS.includes(j.kind),
      ),
    [jobs, activeProjectName],
  );
  const projectExports = useMemo(
    () =>
      jobs.filter(
        (j) =>
          (j.project || "Default Project") === activeProjectName &&
          ["export", "push", "merge", "abliterate"].includes(j.kind),
      ),
    [jobs, activeProjectName],
  );

  const runNumberById = useMemo(() => {
    const map: Record<string, number> = {};
    projectRuns.forEach((r, idx) => {
      map[r.id] = projectRuns.length - idx;
    });
    return map;
  }, [projectRuns]);

  const activeRunNumber = activeJob ? runNumberById[activeJob.id] || null : null;
  const runningJob = useMemo(
    () => jobs.find((j) => j.status === "running") || jobs.find((j) => j.status === "queued") || null,
    [jobs],
  );
  const changedCount = useMemo(() => countChangedSettings(draft), [draft]);

  // Keep live sidebar step progress updated even when user navigates away from TrainingView
  useEffect(() => {
    if (!runningJob || runningJob.status !== "running") {
      setLiveProgress(null);
      return;
    }
    const isViewingThisTraining =
      surface.kind === "project" &&
      !surface.overview &&
      !surface.compare &&
      surface.stage === "training" &&
      surface.jobId === runningJob.id;
    if (isViewingThisTraining) return;

    let active = true;
    const poll = () => {
      client
        .jobMetrics(runningJob.id, 0)
        .then((res) => {
          if (!active || !Array.isArray(res.rows) || res.rows.length === 0) return;
          const last = res.rows[res.rows.length - 1] as Record<string, unknown>;
          const step = typeof last.step === "number" ? last.step : null;
          const maxSteps =
            typeof last.max_steps === "number"
              ? last.max_steps
              : typeof last.total_steps === "number"
                ? last.total_steps
                : null;
          const loss = typeof last.loss === "number" ? last.loss : null;
          const progress =
            step !== null && maxSteps && maxSteps > 0 ? Math.min(1, step / maxSteps) : null;
          setLiveProgress({
            jobId: runningJob.id,
            step,
            maxSteps,
            loss,
            progress,
            etaSeconds: null,
          });
        })
        .catch(() => {});
    };
    poll();
    const interval = setInterval(poll, 3000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, [client, runningJob, surface]);

  const canStartFromSetup = useMemo(() => {
    if (submitting) return false;
    if (draft.inputMode === "documents") {
      return Boolean(draft.uploadedDoc && draft.docLocalModel);
    }
    if (preview?.refused || previewError) return false;
    return buildTrainRequest(draft, doctor) !== null;
  }, [draft, doctor, preview, previewError, submitting]);

  const handleStartTrain = useCallback(async () => {
    const body = buildTrainRequest(draft, doctor);
    if (!body) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const created = await client.createJob(body);
      const proj = created.project || draft.project || "Default Project";
      setSurface({
        kind: "project",
        project: proj,
        jobId: created.id,
        stage: "training",
        overview: false,
      });
    } catch (err) {
      setSubmitError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [client, draft, doctor]);

  const handleStartGenerateDocs = useCallback(async () => {
    if (!draft.uploadedDoc) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const maxNewTokens = Math.max(64, Math.round(Number(draft.docMaxTokens) || 1024));
      const samples = Math.max(1, Math.round(Number(draft.docSamples) || 1));
      const specLines = [
        `backend: ${draft.docBackend}`,
        `model: ${JSON.stringify(draft.docLocalModel)}`,
        draft.docBackend === "ollama" ? `endpoint: ${JSON.stringify(draft.docEndpoint)}` : "",
        `samples: ${samples}`,
        `max_new_tokens: ${maxNewTokens}`,
      ].filter(Boolean);
      const created = await client.createJob({
        kind: "generate",
        project: draft.project.trim() || undefined,
        documents: draft.uploadedDoc.path,
        source_text: specLines.join("\n") + "\n",
      });
      const proj = created.project || draft.project || "Default Project";
      setSurface({
        kind: "project",
        project: proj,
        jobId: created.id,
        stage: "training",
        overview: false,
      });
    } catch (err) {
      setSubmitError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [client, draft]);

  const isSetupStage =
    surface.kind === "project" && !surface.overview && !surface.compare && surface.stage === "setup";

  // Native Tauri menu listener + platform-respectful global keyboard shortcuts
  useEffect(() => {
    const dispatchMenu = (id: string) => {
      if (id === "new_project") startNewProject(false);
      else if (id === "command_palette") setPaletteOpen((v) => !v);
      else if (id === "toggle_sidebar") setSidebarOpen((v) => !v);
      else if (id === "toggle_inspector") toggleInspector();
      else if (id === "show_models") setSurface({ kind: "library", page: "models" });
      else if (id === "show_addons") setSurface({ kind: "library", page: "addons" });
      else if (id === "show_server") setSurface({ kind: "library", page: "server" });
      else if (id === "compare_runs") {
        setSurface((prev) =>
          prev.kind === "project" ? { ...prev, overview: false, compare: !prev.compare } : prev,
        );
      } else if (id.startsWith("stage_")) {
        const st = id.slice("stage_".length) as Stage;
        setSurface((prev) =>
          prev.kind === "project" ? { ...prev, stage: st, overview: false, compare: false } : prev,
        );
      }
    };

    const onMenu = (ev: Event) => {
      const id = String((ev as CustomEvent).detail || "");
      if (id) dispatchMenu(id);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      // On macOS, bind shortcuts strictly to Command (metaKey) so Control+N/B/K continue
      // working natively inside text inputs. On Windows/Linux, use Ctrl.
      const mac = isMacPlatform();
      const mod = mac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
      if (!mod) return;

      const k = e.key.toLowerCase();
      if (k === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (k === "n") {
        e.preventDefault();
        startNewProject(false);
      } else if (k === ",") {
        e.preventDefault();
        setSurface({ kind: "library", page: "server" });
      } else if (k === "b") {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      } else if (e.altKey && (e.code === "Digit0" || e.key === "0" || e.key === "º")) {
        e.preventDefault();
        toggleInspector();
      } else if (e.key === "Enter" && isSetupStage && canStartFromSetup) {
        e.preventDefault();
        if (draft.inputMode === "documents") {
          void handleStartGenerateDocs();
        } else {
          void handleStartTrain();
        }
      } else if (k === "d" && surface.kind === "project") {
        e.preventDefault();
        setSurface({ ...surface, overview: false, compare: !surface.compare });
      } else if (e.key >= "1" && e.key <= "5" && surface.kind === "project") {
        e.preventDefault();
        const nextStage = STAGES[Number(e.key) - 1]?.id;
        if (nextStage) setSurface({ ...surface, stage: nextStage, overview: false, compare: false });
      }
    };

    window.addEventListener("actuator:menu", onMenu);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("actuator:menu", onMenu);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [
    surface,
    startNewProject,
    toggleInspector,
    isSetupStage,
    canStartFromSetup,
    draft.inputMode,
    handleStartTrain,
    handleStartGenerateDocs,
  ]);

  const handleResume = async (jobId: string) => {
    const created = await client.createJob({
      kind: "resume",
      job: jobId,
      project: activeProjectName,
    });
    setSurface({
      kind: "project",
      project: created.project || activeProjectName,
      jobId: created.id,
      stage: "training",
      overview: false,
    });
  };

  const handleTrainAgain = (job: JobSummary) => {
    const req = (job.request || {}) as Record<string, unknown>;
    setDraft((prev) => ({
      ...prev,
      project: job.project || prev.project,
      model: String(req.model || prev.model),
      againFrom: job.id,
    }));
    setSurface({
      kind: "project",
      project: job.project || activeProjectName,
      jobId: job.id,
      stage: "setup",
      overview: false,
    });
  };

  const requestAddon = (name: string, onReady?: () => void) => {
    setAddonModalName(name);
    setAddonCallback(() => onReady || null);
  };

  const activeAddonModal = addons.find((a) => a.name === addonModalName) || null;

  const paletteCommands = useMemo<PaletteCommand[]>(() => {
    const list: PaletteCommand[] = [
      { id: "new", group: "Actions", label: "New Training Run", shortcut: "⌘N", run: () => startNewProject(false) },
      {
        id: "toggle-inspector",
        group: "View",
        label: inspectorOpen ? "Hide Inspector" : "Show Inspector",
        shortcut: "⌥⌘0",
        run: () => toggleInspector(),
      },
      {
        id: "toggle-sidebar",
        group: "View",
        label: sidebarOpen ? "Hide Sidebar" : "Show Sidebar",
        shortcut: "⌘B",
        run: () => setSidebarOpen((v) => !v),
      },
      {
        id: "toggle-theme",
        group: "View",
        label: "Switch Light / Dark Appearance",
        run: () => setTheme((t) => (t === "dark" ? "light" : "dark")),
      },
      {
        id: "lib-models",
        group: "Library",
        label: "Starting Models",
        detail: "Catalog, hardware fit, and Hugging Face search",
        run: () => setSurface({ kind: "library", page: "models" }),
      },
      {
        id: "lib-addons",
        group: "Library",
        label: "Add-ons",
        detail: "1-click optional tools",
        run: () => setSurface({ kind: "library", page: "addons" }),
      },
      {
        id: "lib-server",
        group: "Library",
        label: "Hardware & Remote",
        shortcut: "⌘,",
        run: () => setSurface({ kind: "library", page: "server" }),
      },
    ];

    if (surface.kind === "project") {
      for (const st of STAGES) {
        list.push({
          id: `stage-${st.id}`,
          group: "Stages",
          label: `Go to ${st.label}`,
          detail: surface.project,
          shortcut: `⌘${st.shortcut}`,
          run: () => setSurface({ ...surface, stage: st.id, overview: false, compare: false }),
        });
      }
      if (projectRuns.length >= 2) {
        list.push({
          id: "compare-runs",
          group: "Project",
          label: `Compare Runs in ${surface.project}`,
          shortcut: "⌘D",
          run: () => setSurface({ ...surface, overview: false, compare: true }),
        });
      }
    }

    for (const p of projects) {
      list.push({
        id: `proj-${p.name}`,
        group: "Projects",
        label: p.name,
        detail: `${p.run_count} ${p.run_count === 1 ? "run" : "runs"}`,
        run: () =>
          setSurface({
            kind: "project",
            project: p.name,
            jobId: p.latest_job_id || null,
            stage: "results",
            overview: true,
            compare: false,
          }),
      });
    }

    return list;
  }, [projects, projectRuns.length, surface, inspectorOpen, sidebarOpen, startNewProject, toggleInspector]);

  const viewingRun =
    surface.kind === "project" &&
    !surface.overview &&
    !surface.compare &&
    surface.stage !== "setup" &&
    Boolean(activeJob);

  const isChatStage =
    surface.kind === "project" && !surface.overview && !surface.compare && surface.stage === "chat";

  const finishedRuns = useMemo(
    () =>
      jobs.filter((j) => RUN_KINDS.includes(j.kind) && j.status === "finished" && j.exit_code === 0),
    [jobs],
  );

  const openFirstClassChat = useCallback(() => {
    if (activeJob && activeJob.status === "finished") {
      setSurface({
        kind: "project",
        project: activeJob.project || activeProjectName,
        jobId: activeJob.id,
        stage: "chat",
        overview: false,
        compare: false,
      });
      return;
    }
    const latestFinished = finishedRuns[0] || null;
    if (latestFinished) {
      setSurface({
        kind: "project",
        project: latestFinished.project || "Default Project",
        jobId: latestFinished.id,
        stage: "chat",
        overview: false,
        compare: false,
      });
      return;
    }
    setSurface({
      kind: "project",
      project: draft.project || "New Project",
      jobId: null,
      stage: "chat",
      overview: false,
      compare: false,
    });
  }, [activeJob, activeProjectName, finishedRuns, draft.project]);

  const breadcrumbProject =
    surface.kind === "project"
      ? !surface.jobId && surface.stage === "setup"
        ? draft.project.trim() || "New Training Run"
        : surface.project
      : "";

  return (
    <div className={`studio-shell ${sidebarOpen ? "" : "is-sidebar-collapsed"}`}>
      {sidebarOpen && (
        <Sidebar
          projects={projects}
          jobsById={jobsById}
          docsByJobId={docsByJobId}
          liveProgress={liveProgress}
          surface={surface}
          connection={connection}
          connected={connected}
          doctor={doctor}
          runningJob={runningJob}
          addons={addons}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          onOpenChat={openFirstClassChat}
          onNewProject={() => startNewProject(false)}
          onOpenPalette={() => setPaletteOpen(true)}
          onJumpToRunning={(job) =>
            setSurface({
              kind: "project",
              project: job.project || "Default Project",
              jobId: job.id,
              stage: "training",
              overview: false,
              compare: false,
            })
          }
          onSelectProjectOverview={(project) => {
            const p = projects.find((x) => x.name === project);
            setSurface({
              kind: "project",
              project,
              jobId: p?.latest_job_id || null,
              stage: "results",
              overview: true,
              compare: false,
            });
          }}
          onSelectRun={(project, jobId) => {
            const targetJob = jobsById[jobId];
            const nextStage: Stage = !targetJob
              ? "setup"
              : targetJob.status === "finished"
                ? "results"
                : "training";
            setSurface({
              kind: "project",
              project,
              jobId,
              stage: nextStage,
              overview: false,
              compare: false,
            });
          }}
          onSelectLibrary={(page) => setSurface({ kind: "library", page })}
          onRenameProject={async (name, nextName) => {
            await client.renameProject(name, nextName);
            const r = await client.projects();
            setProjects(r.projects);
            if (surface.kind === "project" && surface.project === name) {
              setSurface({ ...surface, project: nextName });
            }
          }}
        />
      )}

      <div className="workspace-sheet">
        {/* Bezel-Free Native Capsule Toolbar — single drag mechanism via data-tauri-drag-region */}
        <header className="topbar" data-tauri-drag-region="">
          <div className="topbar-left" data-tauri-drag-region="">
            <button
              type="button"
              className="icon-btn"
              title="Toggle Sidebar (⌘B)"
              aria-label="Toggle Sidebar"
              onClick={() => setSidebarOpen((v) => !v)}
            >
              <IconSidebar size={15} />
            </button>
            {surface.kind === "project" && (
              <button
                type="button"
                className={`crumb-pill ${isChatStage ? "is-model-pill" : ""}`}
                onClick={() => {
                  if (activeProjectSummary) {
                    setSurface({ ...surface, overview: true, compare: false });
                  }
                }}
              >
                {isChatStage && (
                  <span className={`dot ${activeJob ? "dot-good" : "dot-neutral"}`} />
                )}
                <span className="truncate">{breadcrumbProject}</span>
                {!surface.overview && !surface.compare && activeRunNumber && (
                  <span className="crumb-sub">· Run {activeRunNumber}</span>
                )}
                {!surface.overview && !surface.compare && !activeRunNumber && surface.stage === "setup" && (
                  <span className="crumb-sub">· Setup</span>
                )}
                {surface.compare && <span className="crumb-sub">· Compare</span>}
              </button>
            )}
          </div>

          {surface.kind === "project" && !surface.overview && (
            <nav className="stage-bar" aria-label="Run stages">
              {STAGES.map((st) => {
                const isActive = !surface.compare && surface.stage === st.id;
                const disabled = !activeJob && st.id !== "setup" && st.id !== "chat";
                return (
                  <button
                    key={st.id}
                    type="button"
                    className={`stage-btn ${isActive ? "is-active" : ""}`}
                    disabled={disabled}
                    onClick={() =>
                      setSurface({ ...surface, stage: st.id, overview: false, compare: false })
                    }
                  >
                    <span>{st.label}</span>
                  </button>
                );
              })}
            </nav>
          )}

          <div className="topbar-right" data-tauri-drag-region="">
            {isSetupStage && (
              <button
                type="button"
                className="btn btn-primary btn-sm toolbar-start-btn"
                title={draft.inputMode === "documents" ? "Generate Examples (⌘↵)" : "Start Training (⌘↵)"}
                disabled={!canStartFromSetup}
                onClick={() => {
                  if (draft.inputMode === "documents") {
                    void handleStartGenerateDocs();
                  } else {
                    void handleStartTrain();
                  }
                }}
              >
                <IconPlay size={12} />
                <span>
                  {submitting
                    ? "Starting…"
                    : draft.inputMode === "documents"
                      ? "Generate"
                      : "Start Training"}
                </span>
                <kbd className="toolbar-kbd">⌘↵</kbd>
              </button>
            )}
            {surface.kind === "project" &&
              !surface.overview &&
              !isChatStage &&
              projectRuns.length >= 2 && (
                <button
                  type="button"
                  className={`cap-pill ${surface.compare ? "is-active" : ""}`}
                  onClick={() => {
                    setComparePreselect(undefined);
                    setSurface({ ...surface, overview: false, compare: !surface.compare });
                  }}
                >
                  <IconCompare size={13} />
                  Compare
                </button>
              )}
            <button
              type="button"
              className={`cap-pill ${inspectorOpen ? "is-active" : ""}`}
              title="Toggle Inspector (⌥⌘0)"
              aria-label="Toggle Inspector"
              aria-pressed={inspectorOpen}
              onClick={() => toggleInspector()}
            >
              <IconInspector size={14} />
              <span>Inspector</span>
              {changedCount > 0 && !viewingRun && (
                <span className="inspector-badge">{changedCount}</span>
              )}
            </button>
          </div>
        </header>

        {bootstrap && (
          <div className={`bootstrap-strip ${bootstrap.stage === "error" ? "is-error" : ""}`}>
            <span className="bootstrap-msg">{bootstrap.message}</span>
            {bootstrap.stage === "error" ? (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleRetryBackend}
              >
                <IconRefresh size={13} />
                Retry Backend
              </button>
            ) : (
              <div className="bootstrap-track">
                <div
                  className="bootstrap-fill"
                  style={{ width: `${Math.max(8, Math.round(bootstrap.progress * 100))}%` }}
                />
              </div>
            )}
          </div>
        )}

        <div className="workspace-body">
          <main className={`workspace-main ${isChatStage ? "is-chat-mode" : ""}`}>
            {surface.kind === "library" && surface.page === "models" && (
              <ModelsView
                client={client}
                models={models}
                doctor={doctor}
                selectedModel={draft.model}
                onChooseModel={(modelId) => {
                  setDraft((prev) => ({ ...prev, model: modelId }));
                  setSurface({
                    kind: "project",
                    project: draft.project || "New Project",
                    jobId: null,
                    stage: "setup",
                    overview: false,
                  });
                }}
              />
            )}

            {surface.kind === "library" && surface.page === "addons" && (
              <AddonsView
                addons={addons}
                onInstall={(name) => requestAddon(name)}
                onRefresh={() =>
                  client
                    .addons()
                    .then((r) => setAddons(r.addons))
                    .catch(() => {})
                }
              />
            )}

            {surface.kind === "library" && surface.page === "server" && (
              <ServerView
                client={client}
                connection={connection}
                doctor={doctor}
                theme={theme}
                onChangeTheme={setTheme}
                onChangeConnection={(next) => {
                  saveConnection(next);
                  setConnection(next);
                }}
                onRefreshDoctor={() =>
                  client
                    .doctor(true)
                    .then(setDoctor)
                    .catch(() => {})
                }
              />
            )}

            {surface.kind === "project" && surface.overview && activeProjectSummary && (
              <ProjectOverviewView
                client={client}
                project={activeProjectSummary}
                runs={projectRuns}
                docsByJobId={docsByJobId}
                onNewRun={() => {
                  setDraft((prev) => ({
                    ...createEmptyDraft(prev.model),
                    project: activeProjectSummary.name,
                  }));
                  setSurface({
                    kind: "project",
                    project: activeProjectSummary.name,
                    jobId: null,
                    stage: "setup",
                    overview: false,
                  });
                }}
                onSelectRun={(jid, stage) =>
                  setSurface({
                    kind: "project",
                    project: activeProjectSummary.name,
                    jobId: jid,
                    stage: stage || "results",
                    overview: false,
                    compare: false,
                  })
                }
                onTrainAgain={handleTrainAgain}
                onCompare={(ids) => {
                  setComparePreselect(ids);
                  setSurface({
                    kind: "project",
                    project: activeProjectSummary.name,
                    jobId: activeProjectSummary.latest_job_id || null,
                    stage: "results",
                    overview: false,
                    compare: true,
                  });
                }}
              />
            )}

            {surface.kind === "project" && surface.compare && (
              <CompareRunsView
                client={client}
                project={surface.project}
                runs={projectRuns}
                docsByJobId={docsByJobId}
                initialSelected={comparePreselect}
                onClose={() =>
                  setSurface({
                    ...surface,
                    compare: false,
                    overview: Boolean(activeProjectSummary),
                  })
                }
                onSelectRun={(jid) =>
                  setSurface({
                    ...surface,
                    jobId: jid,
                    stage: "results",
                    overview: false,
                    compare: false,
                  })
                }
              />
            )}

            {isSetupStage && (
              <SetupView
                client={client}
                draft={draft}
                onChangeDraft={(patch) => setDraft((prev) => ({ ...prev, ...patch }))}
                models={models}
                doctor={doctor}
                addons={addons}
                preview={preview}
                previewError={previewError}
                previewLoading={previewLoading}
                changedCount={changedCount}
                onOpenInspector={(tab) => toggleInspector(true, tab || "settings")}
                onRequestAddon={requestAddon}
                onOpenAddons={() => setSurface({ kind: "library", page: "addons" })}
                onOpenModels={() => setSurface({ kind: "library", page: "models" })}
                onOpenServer={() => setSurface({ kind: "library", page: "server" })}
                onStartTrain={handleStartTrain}
                onStartGenerateDocs={handleStartGenerateDocs}
                submitting={submitting}
                submitError={submitError}
              />
            )}

            {surface.kind === "project" &&
              !surface.overview &&
              !surface.compare &&
              surface.stage === "training" && (
                <TrainingView
                  client={client}
                  job={activeJob}
                  runNumber={activeRunNumber}
                  onJobUpdated={(updated) =>
                    setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)))
                  }
                  onLiveProgress={setLiveProgress}
                  onResume={handleResume}
                  onGoResults={() => setSurface({ ...surface, stage: "results" })}
                />
              )}

            {surface.kind === "project" &&
              !surface.overview &&
              !surface.compare &&
              surface.stage === "results" && (
                <ResultsView
                  client={client}
                  job={activeJob}
                  runNumber={activeRunNumber}
                  projectRuns={projectRuns}
                  onSamplesLoaded={setStarterPrompts}
                  onAskBoth={(prompt) => {
                    setPrefillChatPrompt(prompt);
                    setSurface({ ...surface, stage: "chat" });
                  }}
                  onGoChat={() => setSurface({ ...surface, stage: "chat" })}
                  onGoExport={() => setSurface({ ...surface, stage: "export" })}
                  onTrainAgain={handleTrainAgain}
                />
              )}

            {isChatStage && (
              <ChatView
                client={client}
                job={activeJob}
                runNumber={activeRunNumber}
                finishedRuns={finishedRuns}
                chatSessions={chatSessions}
                onUpdateChatSession={updateChatSession}
                onSelectJob={(target) =>
                  setSurface({
                    kind: "project",
                    project: target.project || surface.project,
                    jobId: target.id,
                    stage: "chat",
                    overview: false,
                    compare: false,
                  })
                }
                starterPrompts={starterPrompts}
                prefillPrompt={prefillChatPrompt}
                onConsumePrefill={() => setPrefillChatPrompt(null)}
              />
            )}

            {surface.kind === "project" &&
              !surface.overview &&
              !surface.compare &&
              surface.stage === "export" && (
                <ExportView
                  client={client}
                  job={activeJob}
                  jobDocs={activeJob ? docsByJobId[activeJob.id] || null : null}
                  models={models}
                  project={surface.project}
                  addons={addons}
                  recentExports={projectExports}
                  onRequestAddon={requestAddon}
                  onJobStarted={(created) =>
                    setSurface({
                      kind: "project",
                      project: created.project || surface.project,
                      jobId: created.id,
                      stage: "training",
                      overview: false,
                    })
                  }
                />
              )}
          </main>

          {inspectorOpen && (
            <div className="inspector-wrap">
              <Inspector
                client={client}
                draft={draft}
                activeJob={activeJob}
                viewingRun={viewingRun}
                changedCount={changedCount}
                initialTab={inspectorTab}
                onChangeTab={setInspectorTab}
                onChangeDraft={(patch) => setDraft((prev) => ({ ...prev, ...patch }))}
                onResetDefaults={() =>
                  setDraft((prev) => ({
                    ...prev,
                    evalMode: "fast",
                    strictGate: false,
                    rollingCheckpoints: true,
                    engine: "actuator",
                    adaptation: "lora",
                    controlSafetyGuard: true,
                    controlPreserveKl: "",
                    controlReplayDataset: "",
                    controlReplayMix: "",
                    controlAdaptiveKl: false,
                    controlAdaptiveKlTarget: "0.15",
                    controlEarlyStop: false,
                    teacherModel: "",
                    rlEnvironment: "",
                    rlReward: "",
                    overrides: {},
                  }))
                }
                preview={preview}
                previewError={previewError}
                previewLoading={previewLoading}
                recipes={recipes}
                activity={activity}
                onClose={() => toggleInspector(false)}
              />
            </div>
          )}
        </div>
      </div>

      <CommandPalette
        open={paletteOpen}
        commands={paletteCommands}
        onClose={() => setPaletteOpen(false)}
      />

      <AddonInstallModal
        client={client}
        addon={activeAddonModal}
        onClose={() => {
          setAddonModalName(null);
          setAddonCallback(null);
        }}
        onInstalled={() => {
          client
            .addons()
            .then((r) => setAddons(r.addons))
            .catch(() => {});
          client
            .doctor(true)
            .then(setDoctor)
            .catch(() => {});
          if (addonCallback) {
            const cb = addonCallback;
            setAddonCallback(null);
            cb();
          }
        }}
      />
    </div>
  );
}
