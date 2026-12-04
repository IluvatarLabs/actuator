import { useCallback, useEffect, useMemo, useState } from "react";
import { ActuatorClient, loadConnection, saveConnection } from "./api";
import { AddonInstallModal } from "./components/AddonInstallModal";
import {
  IconCompare,
  IconInspector,
  IconMoon,
  IconSidebar,
  IconSun,
} from "./components/Icons";
import { Inspector } from "./components/Inspector";
import { Sidebar } from "./components/Sidebar";
import { qaPairsToJsonl, SetupView } from "./views/SetupView";
import { TrainingView } from "./views/TrainingView";
import { ResultsView } from "./views/ResultsView";
import { CompareRunsView } from "./views/CompareRunsView";
import { ChatView } from "./views/ChatView";
import { ExportView } from "./views/ExportView";
import { ModelsView } from "./views/ModelsView";
import { AddonsView } from "./views/AddonsView";
import { ServerView } from "./views/ServerView";
import type {
  ActiveSurface,
  ActivityEntry,
  AddonInfo,
  DoctorReport,
  JobSummary,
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
  { id: "results", label: "Results", shortcut: "3" },
  { id: "chat", label: "Chat", shortcut: "4" },
  { id: "export", label: "Export", shortcut: "5" },
];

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
    docCount: 50,
    model: defaultModel,
    goal: "auto",
    preset: "balanced",
    evalMode: "fast",
    engine: "actuator",
    adaptation: "lora",
    strictGate: false,
    rollingCheckpoints: true,
    controlSafetyGuard: true,
    controlPreserveKl: "",
    controlReplayMix: "",
    controlAdaptiveKl: false,
    controlEarlyStop: false,
    overrides: {},
    againFrom: null,
  };
}

function buildTrainRequest(draft: SetupDraft): Record<string, unknown> | null {
  const body: Record<string, unknown> = {
    kind: "train",
    project: draft.project.trim() || undefined,
    model: draft.model.trim() || undefined,
    goal: draft.goal === "auto" ? undefined : draft.goal,
    mode: draft.preset === "low-memory" ? undefined : draft.preset,
    recipe: draft.preset === "low-memory" ? "low-memory" : undefined,
    engine: draft.engine === "actuator" ? undefined : draft.engine,
    full_finetuning: draft.adaptation === "full" ? true : undefined,
    no_eval: draft.evalMode === "none" ? true : undefined,
    verify_export: draft.evalMode === "strict" ? true : undefined,
    strict_gate: draft.strictGate ? true : undefined,
    again_from: draft.againFrom || undefined,
    columns: Object.keys(draft.columns).length > 0 ? draft.columns : undefined,
  };

  const overrides: Record<string, unknown> = { ...draft.overrides };
  if (draft.adaptation === "qlora") {
    overrides.quantization = "4bit";
  }
  if (draft.controlPreserveKl.trim()) {
    overrides["control.preserve_kl"] = Number(draft.controlPreserveKl);
  }
  if (draft.controlReplayMix.trim()) {
    overrides["control.replay_mix"] = Number(draft.controlReplayMix);
  }
  if (Object.keys(overrides).length > 0) {
    body.overrides = overrides;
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

export function App() {
  const [connection, setConnection] = useState<ServerConnection>(() => loadConnection());
  const client = useMemo(() => new ActuatorClient(connection), [connection]);

  const [theme, setTheme] = useState<ThemePreference>(() => {
    const saved = localStorage.getItem("actuator.theme");
    return saved === "light" || saved === "dark" ? saved : "system";
  });

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window === "undefined" ? true : window.innerWidth >= 900,
  );
  const [inspectorOpen, setInspectorOpen] = useState(() =>
    typeof window === "undefined" ? true : window.innerWidth >= 1180,
  );
  const [connected, setConnected] = useState(true);

  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [models, setModels] = useState<ModelCatalogEntry[]>([]);
  const [recipes, setRecipes] = useState<RecipeListing | null>(null);
  const [addons, setAddons] = useState<AddonInfo[]>([]);
  const [doctor, setDoctor] = useState<DoctorReport | null>(null);
  const [activity, setActivity] = useState<ActivityEntry[]>([]);

  const [surface, setSurface] = useState<ActiveSurface>({
    kind: "project",
    project: "New Project",
    jobId: null,
    stage: "setup",
  });
  const [draft, setDraft] = useState<SetupDraft>(() => createEmptyDraft());
  const [preview, setPreview] = useState<TrainPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [prefillChatPrompt, setPrefillChatPrompt] = useState<string | null>(null);

  const [addonModalName, setAddonModalName] = useState<string | null>(null);
  const [addonCallback, setAddonCallback] = useState<(() => void) | null>(null);

  const pushActivity = useCallback((kind: string, summary: string) => {
    setActivity((prev) => [
      { id: `${Date.now()}-${Math.random()}`, at: new Date().toISOString(), kind, summary },
      ...prev.slice(0, 59),
    ]);
  }, []);

  // Apply light / dark theme cleanly
  useEffect(() => {
    localStorage.setItem("actuator.theme", theme);
    const root = document.documentElement;
    if (theme === "system") {
      const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      root.dataset.theme = dark ? "dark" : "light";
    } else {
      root.dataset.theme = theme;
    }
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
      setProjects(projRes.projects);
      setJobs(jobsRes.jobs);
      setModels(modelsRes.models);
      setAddons(addonsRes.addons);
      if (recipesRes) setRecipes(recipesRes);
      if (modelsRes.default?.id) {
        setDraft((prev) => (prev.model ? prev : { ...prev, model: modelsRes.default.id || prev.model }));
      }
      client
        .doctor(false)
        .then(setDoctor)
        .catch(() => {});
    } catch {
      setConnected(false);
    }
  }, [client]);

  useEffect(() => {
    void hydrateAll();
  }, [hydrateAll]);

  // Global real-time SSE event stream (/v0/events) — zero polling!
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
                pushActivity(
                  "Add-on",
                  `${String(payload.addon)} → ${String(payload.status)}`,
                );
                client
                  .addons()
                  .then((r) => setAddons(r.addons))
                  .catch(() => {});
              }
            },
          });
        } catch {
          if (!active || ctrl.signal.aborted) break;
          setConnected(false);
          await new Promise((r) => setTimeout(r, 2500));
        }
      }
    };
    void connect();
    return () => {
      active = false;
      ctrl.abort();
    };
  }, [client, pushActivity]);

  // Debounced in-process recipe preview (<50ms backend)
  useEffect(() => {
    const req = buildTrainRequest(draft);
    if (!req) {
      setPreview(null);
      return;
    }
    let cancelled = false;
    setPreviewLoading(true);
    const timer = setTimeout(async () => {
      try {
        const res = await client.trainPreview(req);
        if (!cancelled) setPreview(res);
      } catch {
        if (!cancelled) setPreview(null);
      } finally {
        if (!cancelled) setPreviewLoading(false);
      }
    }, 320);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [client, draft]);

  // Keyboard shortcuts matching desktop menu accelerators
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      if (e.key >= "1" && e.key <= "5" && surface.kind === "project") {
        e.preventDefault();
        const nextStage = STAGES[Number(e.key) - 1]?.id;
        if (nextStage) setSurface({ ...surface, stage: nextStage, compare: false });
      } else if (e.key.toLowerCase() === "b") {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      } else if (e.altKey && e.key === "0") {
        e.preventDefault();
        setInspectorOpen((v) => !v);
      } else if (e.key.toLowerCase() === "d" && surface.kind === "project") {
        e.preventDefault();
        setSurface({ ...surface, compare: !surface.compare });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [surface]);

  const jobsById = useMemo(
    () => Object.fromEntries(jobs.map((j) => [j.id, j])),
    [jobs],
  );

  const activeProjectName =
    surface.kind === "project" ? surface.project : draft.project || "New Project";
  const activeJob =
    surface.kind === "project" && surface.jobId ? jobsById[surface.jobId] || null : null;
  const projectRuns = useMemo(
    () =>
      jobs.filter(
        (j) =>
          (j.project || "Default Project") === activeProjectName &&
          ["train", "recipe", "resume", "search", "merge", "abliterate"].includes(j.kind),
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

  const handleStartTrain = async () => {
    const body = buildTrainRequest(draft);
    if (!body) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const created = await client.createJob(body);
      const proj = created.project || draft.project || "Default Project";
      setSurface({ kind: "project", project: proj, jobId: created.id, stage: "training" });
    } catch (err) {
      setSubmitError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleStartGenerateDocs = async () => {
    if (!draft.uploadedDoc) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const spec = [
        `backend: ${draft.docBackend}`,
        `model: ${draft.docLocalModel}`,
        draft.docBackend === "ollama" ? `endpoint: ${draft.docEndpoint}` : "",
        `count: ${draft.docCount}`,
      ]
        .filter(Boolean)
        .join("\n");
      const created = await client.createJob({
        kind: "generate",
        project: draft.project.trim() || undefined,
        documents: draft.uploadedDoc.path,
        source_text: spec,
      });
      const proj = created.project || draft.project || "Default Project";
      setSurface({ kind: "project", project: proj, jobId: created.id, stage: "training" });
    } catch (err) {
      setSubmitError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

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
    });
  };

  const requestAddon = (name: string, onReady?: () => void) => {
    setAddonModalName(name);
    setAddonCallback(() => onReady || null);
  };

  const activeAddonModal = addons.find((a) => a.name === addonModalName) || null;

  return (
    <div className="studio-shell">
      {sidebarOpen && (
        <Sidebar
          projects={projects}
          jobsById={jobsById}
          surface={surface}
          connection={connection}
          connected={connected}
          addons={addons}
          onNewProject={() => {
            setDraft(createEmptyDraft(models[4]?.id || models[0]?.id || "Qwen/Qwen3-4B"));
            setSubmitError(null);
            setSurface({ kind: "project", project: "New Project", jobId: null, stage: "setup" });
          }}
          onSelectProject={(project, jobId) => {
            const targetJob = jobId ? jobsById[jobId] : null;
            const nextStage: Stage = !targetJob
              ? "setup"
              : targetJob.status === "finished"
                ? "results"
                : "training";
            setSurface({
              kind: "project",
              project,
              jobId: jobId || null,
              stage: nextStage,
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
        {/* Top Stage & Utility Bar */}
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn"
              title="Toggle Sidebar"
              aria-label="Toggle Sidebar"
              onClick={() => setSidebarOpen((v) => !v)}
            >
              <IconSidebar size={16} />
            </button>
            {surface.kind === "project" && (
              <span className="topbar-crumb">
                <strong>{surface.project}</strong>
                {activeJob && <span className="muted"> / {activeJob.id.slice(0, 6)}</span>}
              </span>
            )}
          </div>

          {surface.kind === "project" && (
            <nav className="stage-bar" aria-label="Workflow stages">
              {STAGES.map((st) => {
                const isActive = !surface.compare && surface.stage === st.id;
                return (
                  <button
                    key={st.id}
                    type="button"
                    className={`stage-btn ${isActive ? "is-active" : ""}`}
                    onClick={() => setSurface({ ...surface, stage: st.id, compare: false })}
                  >
                    <span>{st.label}</span>
                  </button>
                );
              })}
            </nav>
          )}

          <div className="topbar-right">
            {surface.kind === "project" && projectRuns.length >= 2 && (
              <button
                type="button"
                className={`btn btn-sm ${surface.compare ? "btn-primary" : "btn-secondary"}`}
                onClick={() => setSurface({ ...surface, compare: !surface.compare })}
              >
                <IconCompare size={14} />
                Compare ({projectRuns.length})
              </button>
            )}
            <button
              type="button"
              className="icon-btn"
              title="Toggle Light / Dark theme"
              aria-label="Toggle Light / Dark theme"
              onClick={() =>
                setTheme((t) => (t === "dark" ? "light" : "dark"))
              }
            >
              {theme === "dark" ? <IconSun size={15} /> : <IconMoon size={15} />}
            </button>
            <button
              type="button"
              className={`icon-btn ${inspectorOpen ? "is-active" : ""}`}
              title="Toggle Inspector"
              aria-label="Toggle Inspector"
              onClick={() => setInspectorOpen((v) => !v)}
            >
              <IconInspector size={16} />
            </button>
          </div>
        </header>

        <div className="workspace-body">
          <main className="workspace-main">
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

            {surface.kind === "project" && surface.compare && (
              <CompareRunsView
                client={client}
                project={surface.project}
                runs={projectRuns}
                onClose={() => setSurface({ ...surface, compare: false })}
                onSelectRun={(jid) =>
                  setSurface({ ...surface, jobId: jid, stage: "results", compare: false })
                }
              />
            )}

            {surface.kind === "project" && !surface.compare && surface.stage === "setup" && (
              <SetupView
                client={client}
                draft={draft}
                onChangeDraft={(patch) => setDraft((prev) => ({ ...prev, ...patch }))}
                models={models}
                doctor={doctor}
                addons={addons}
                preview={preview}
                previewLoading={previewLoading}
                onRequestAddon={requestAddon}
                onOpenModels={() => setSurface({ kind: "library", page: "models" })}
                onOpenServer={() => setSurface({ kind: "library", page: "server" })}
                onStartTrain={handleStartTrain}
                onStartGenerateDocs={handleStartGenerateDocs}
                submitting={submitting}
                submitError={submitError}
              />
            )}

            {surface.kind === "project" && !surface.compare && surface.stage === "training" && (
              <TrainingView
                client={client}
                job={activeJob}
                onJobUpdated={(updated) =>
                  setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)))
                }
                onResume={handleResume}
                onGoResults={() => setSurface({ ...surface, stage: "results" })}
              />
            )}

            {surface.kind === "project" && !surface.compare && surface.stage === "results" && (
              <ResultsView
                client={client}
                job={activeJob}
                onAskBoth={(prompt) => {
                  setPrefillChatPrompt(prompt);
                  setSurface({ ...surface, stage: "chat" });
                }}
                onGoChat={() => setSurface({ ...surface, stage: "chat" })}
                onGoExport={() => setSurface({ ...surface, stage: "export" })}
                onTrainAgain={handleTrainAgain}
              />
            )}

            {surface.kind === "project" && !surface.compare && surface.stage === "chat" && (
              <ChatView
                client={client}
                job={activeJob}
                prefillPrompt={prefillChatPrompt}
                onConsumePrefill={() => setPrefillChatPrompt(null)}
              />
            )}

            {surface.kind === "project" && !surface.compare && surface.stage === "export" && (
              <ExportView
                client={client}
                job={activeJob}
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
                  })
                }
              />
            )}
          </main>

          {inspectorOpen && (
            <Inspector
              client={client}
              draft={draft}
              onChangeDraft={(patch) => setDraft((prev) => ({ ...prev, ...patch }))}
              preview={preview}
              previewLoading={previewLoading}
              recipes={recipes}
              activity={activity}
              onClose={() => setInspectorOpen(false)}
            />
          )}
        </div>
      </div>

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
