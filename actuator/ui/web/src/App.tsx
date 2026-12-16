// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { abortEverything, ActuatorClient, ApiError, loadConnection, saveConnection } from "./api";
import { AddonSheet } from "./components/AddonSheet";
import { CommandPalette, type PaletteItem } from "./components/CommandPalette";
import { IconInspector, IconSidebar } from "./components/Icons";
import { Failure, type Where } from "./components/Refusal";
import { Inspector, type InspectorTab } from "./components/Inspector";
import { Confirm, type ConfirmRequest } from "./components/Sheet";
import { Sidebar } from "./components/Sidebar";
import { AppContext, type AppValue, type PrimaryAction } from "./context";
import { ALT, canInvoke, filesHere, invoke, isDesktop, isMac, MOD, onShellEvent, REVEAL_LABEL, revealOrCopy, setWindowTheme } from "./desktop";
import { awaitsModel, changedCount, draftDirty, draftFromJob, emptyDraft, trainRequest } from "./draft";
import { belongsTo, isRun, pipelineSteps, projectRuns, readRun, removalWords, runName, runNumber } from "./run";
import { groupTitle, optionLabel, isSetting } from "./settings";
import { errorText, lastPart, plural, stripPaths } from "./strings";
import type {
  AddonInfo,
  BuiltinEnvironment,
  DoctorReport,
  JobSummary,
  ModelsResponse,
  Place,
  ProjectSummary,
  RecipeListing,
  ServerConnection,
  SettingsState,
  SetupDraft,
  Stage,
  ThemePreference,
  TrainOption,
  TrainPreviewResponse,
} from "./types";
import { ChatView } from "./views/ChatView";
import { CompareView } from "./views/CompareView";
import { ComputerView } from "./views/ComputerView";
import { ExamplesView } from "./views/ExamplesView";
import { ExportView } from "./views/ExportView";
import { AddonsView } from "./views/AddonsView";
import { ConvertResultsView } from "./views/ConvertResultsView";
import { CONVERT_TITLE, ConvertSetupView } from "./views/ConvertSetupView";
import { CompressView } from "./views/CompressView";
import { ShrinkResult, ShrinkSetup } from "./components/Shrink";
import { isShrinkJob, pipelineRoot } from "./compress";
import { KindSetupView } from "./views/KindSetupView";
import { ModelsView } from "./views/ModelsView";
import { PipelineBuilderView } from "./views/PipelineBuilderView";
import { ProjectView } from "./views/ProjectView";
import { ResultsView } from "./views/ResultsView";
import { SettingsView } from "./views/SettingsView";
import { RunPlan, SetupView } from "./views/SetupView";
import { TrainingView } from "./views/TrainingView";

const STAGES: { id: Stage; label: string; menu: string }[] = [
  { id: "setup", label: "Setup", menu: "stage_setup" },
  { id: "training", label: "Training", menu: "stage_training" },
  { id: "results", label: "Verdict", menu: "stage_results" },
  { id: "chat", label: "Chat", menu: "stage_chat" },
  { id: "export", label: "Export", menu: "stage_export" },
];

/** The server's own sorting of an upload (`_upload_kind`), so a file opened from the Dock goes where a dropped one would. */
const DOCUMENT_SUFFIXES = [".pdf", ".docx", ".md", ".markdown", ".txt"];
const IMAGE_SUFFIXES = [".png", ".jpg", ".jpeg", ".webp"];

/** The shell's install and start-up phases (`actuator:bootstrap`). */
const BOOT_PHASES: Record<string, string> = {
  downloading: "Downloading",
  python: "Setting up Python",
  installing: "Installing",
  updating: "Updating",
  starting: "Starting",
};

/** `get_server_info()`. */
interface ServerInfo {
  baseUrl?: string;
  token?: string;
  ready?: boolean;
  error?: string | null;
  bootstrap?: Bootstrap | null;
}

interface Bootstrap {
  stage?: string;
  message?: string;
  error?: string | null;
  log_tail?: string | string[] | null;
}

interface Command {
  id: string;
  label: string;
  group: string;
  /** What it acts on, when that is not the run in front (the palette shows it). */
  detail?: string;
  key?: string;
  enabled: boolean;
  run: () => void;
}

function stored(key: string, fallback: string): string {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

function store(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage unavailable: the choice lasts this session.
  }
}

function upsert(list: JobSummary[], job: JobSummary): JobSummary[] {
  return list.some((j) => j.id === job.id) ? list.map((j) => (j.id === job.id ? job : j)) : [job, ...list];
}

function editable(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName);
}

/** The key's command id: ⌘ on macOS, Ctrl elsewhere, never both. */
function keyCommand(e: KeyboardEvent): string | null {
  const mod = isMac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
  if (!mod) return null;
  if (e.altKey) {
    if (e.code === "Digit0") return "toggle_inspector";
    if (e.code === "KeyE") return "view.every_setting";
    return null;
  }
  if (e.shiftKey) return null;
  const k = e.key.toLowerCase();
  if (k === "enter") return "run.train";
  if (k === "n") return "new_project";
  if (k === "k") return "command_palette";
  if (k === "b") return "toggle_sidebar";
  if (k === "d") return "project.compare";
  if (k === ",") return "show_settings";
  if (k === ".") return "run.cancel";
  if (/^[1-5]$/.test(e.key)) return STAGES[Number(e.key) - 1].menu;
  return null;
}

/** What a cancelled training run leaves to carry on from. Its saved checkpoints stay, and the run
 * can be resumed from them (`summary.resumable`); before its first training step there are none
 * (while it gets its model its folder is discarded). */
function keptOnCancel(job: JobSummary): string {
  const step = job.progress?.step;
  if (typeof step !== "number" || step < 1) return "It has not trained a step yet, so there is nothing to carry on from.";
  return "Any progress it saved stays in its folder, so Resume can carry on from it.";
}

export function App() {
  const [connection, setConnection] = useState<ServerConnection>(() => loadConnection());
  const client = useMemo(() => new ActuatorClient(connection), [connection]);

  const [theme, setTheme] = useState<ThemePreference>(() => {
    const saved = stored("actuator.theme", "system");
    return saved === "light" || saved === "dark" ? saved : "system";
  });
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">("light");
  const [sidebarOpen, setSidebarOpen] = useState(() => stored("actuator.sidebar", "open") === "open");
  const [inspectorOpen, setInspectorOpen] = useState(() => stored("actuator.inspector", "closed") === "open");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("settings");
  const [inspectorFocus, setInspectorFocus] = useState<string | null>(null);
  const [everySetting, setEverySetting] = useState(() => stored("actuator.every-setting", "off") === "on");
  const [paletteOpen, setPaletteOpen] = useState(false);

  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(() => {
    const b = (window as unknown as { __ACTUATOR_BOOTSTRAP__?: Bootstrap }).__ACTUATOR_BOOTSTRAP__;
    return b && b.stage !== "ready" ? b : null;
  });
  const [connected, setConnected] = useState(true);

  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [catalog, setCatalog] = useState<ModelsResponse | null>(null);
  const [recipes, setRecipes] = useState<RecipeListing | null>(null);
  const [addons, setAddons] = useState<AddonInfo[]>([]);
  const [doctor, setDoctor] = useState<DoctorReport | null>(null);
  const [settings, setSettings] = useState<SettingsState | null>(null);
  const [options, setOptions] = useState<TrainOption[] | null>(null);
  const [environments, setEnvironments] = useState<BuiltinEnvironment[] | null>(null);

  const [place, setPlace] = useState<Place>({ to: "setup", project: null, kind: "train" });
  const [chatJobId, setChatJobId] = useState<string | null>(null);
  const [exportFocus, setExportFocus] = useState<"push" | null>(null);
  const [draft, setDraft] = useState<SetupDraft>(() => emptyDraft());
  const [preview, setPreview] = useState<TrainPreviewResponse | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<unknown>(null);
  const [primary, setPrimary] = useState<PrimaryAction | null>(null);
  const [confirm, setConfirm] = useState<ConfirmRequest | null>(null);
  const [addonSheet, setAddonSheet] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ text: string; tone: "bad" | "neutral" } | { error: unknown; where: Where } | null>(null);
  const [dragging, setDragging] = useState(false);
  // Bumped when the server says its model list changed (`models.changed`: a recommendation it
  // was still working out is known), so the list and the report are asked again.
  const [modelsChanged, setModelsChanged] = useState(0);
  /** Check Again on Setup: the preview asked again, for what changed outside the app (Docker
   * started, a model server begun). */
  const [recheck, setRecheck] = useState(0);
  const [prefillChat, setPrefillChat] = useState<string | null>(null);


  // ---------------------------------------------------------------- shell bridge
  const applyServer = useCallback((info: unknown) => {
    const i = (info || {}) as { baseUrl?: string; token?: string; ready?: boolean };
    if (!i.baseUrl) return;
    setConnection((prev) =>
      prev.mode === "remote" || (prev.baseUrl === i.baseUrl && prev.token === (i.token || ""))
        ? prev
        : { mode: "local", baseUrl: i.baseUrl!.replace(/\/+$/, ""), token: i.token || "" },
    );
    setBootstrap(null);
  }, []);
  const applyBootstrap = useCallback((payload: unknown) => {
    const b = (payload || {}) as Bootstrap;
    setBootstrap(b.stage === "ready" ? null : b);
  }, []);
  useEffect(() => {
    const injected = (window as unknown as { __ACTUATOR_SERVER__?: { ready?: boolean } }).__ACTUATOR_SERVER__;
    if (injected?.ready) applyServer(injected);
    const offs = [
      onShellEvent("actuator:server-ready", applyServer),
      onShellEvent("actuator:bootstrap", applyBootstrap),
      onShellEvent("actuator:quitting", () => abortEverything()),
    ];
    return () => offs.forEach((off) => off());
  }, [applyServer, applyBootstrap]);

  // ---------------------------------------------------------------- appearance
  // One appearance for the page and the window: the window's material follows the choice too.
  useEffect(() => {
    store("actuator.theme", theme);
    setWindowTheme(theme === "system" ? null : theme);
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const sync = () => {
      const next = theme === "system" ? (mq.matches ? "dark" : "light") : theme;
      document.documentElement.dataset.theme = next;
      setResolvedTheme(next);
    };
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, [theme]);

  useEffect(() => store("actuator.sidebar", sidebarOpen ? "open" : "closed"), [sidebarOpen]);
  useEffect(() => store("actuator.inspector", inspectorOpen ? "open" : "closed"), [inspectorOpen]);
  useEffect(() => store("actuator.every-setting", everySetting ? "on" : "off"), [everySetting]);

  // ---------------------------------------------------------------- the server's lists
  const refreshProjects = useCallback(() => {
    client
      .projects()
      .then((r) => setProjects(r.projects))
      .catch(() => {});
  }, [client]);
  const refreshAddons = useCallback(() => {
    client
      .addons()
      .then((r) => setAddons(r.addons))
      .catch(() => {});
  }, [client]);
  const refreshDoctor = useCallback(
    (fresh = false) => {
      client
        .doctor(fresh)
        .then(setDoctor)
        .catch(() => {});
    },
    [client],
  );

  const refreshSettings = useCallback(() => {
    client.settings().then(setSettings, () => setSettings(null));
  }, [client]);

  useEffect(() => {
    let live = true;
    void Promise.allSettled([client.projects(), client.jobs()]).then(([p, j]) => {
      if (!live) return;
      setConnected(p.status === "fulfilled" || j.status === "fulfilled");
      if (p.status === "fulfilled") setProjects(p.value.projects);
      if (j.status === "fulfilled") setJobs(j.value.jobs);
    });
    client.recipes().then((r) => live && setRecipes(r), () => {});
    client.trainOptions().then(
      (o) => {
        if (!live) return;
        setOptions(Array.isArray(o.options) ? o.options : null);
        setEnvironments(Array.isArray(o.environments) ? o.environments : null);
      },
      () => live && (setOptions(null), setEnvironments(null)),
    );
    refreshAddons();
    refreshDoctor();
    refreshSettings();
    return () => {
      live = false;
    };
  }, [client, refreshAddons, refreshDoctor, refreshSettings]);

  // Live job and project changes (/v0/events).
  useEffect(() => {
    const ctrl = new AbortController();
    let active = true;
    const loop = async () => {
      while (active) {
        try {
          await client.consumeSse("/v0/events", {
            signal: ctrl.signal,
            onEvent: (ev) => {
              setConnected(true);
              const data = (ev.data || {}) as Record<string, unknown>;
              if (ev.event === "connected") {
                if (Array.isArray(data.jobs)) setJobs(data.jobs as JobSummary[]);
                if (Array.isArray(data.projects)) setProjects(data.projects as ProjectSummary[]);
              } else if (ev.event === "job.created" || ev.event === "job.updated") {
                const job = data.job as JobSummary | undefined;
                if (job) setJobs((prev) => upsert(prev, job));
                refreshProjects();
              } else if (ev.event === "job.removed" && typeof data.id === "string") {
                const id = data.id;
                setJobs((prev) => prev.filter((j) => j.id !== id));
                refreshProjects();
              } else if (ev.event === "project.renamed") {
                refreshProjects();
              } else if (ev.event === "addon.done") {
                refreshAddons();
                refreshDoctor(true);
              } else if (ev.event === "addons.changed") {
                // The server learned something about an add-on after it listed them (a download size).
                refreshAddons();
              } else if (ev.event === "models.changed") {
                // The listed models' recommendation and fit here, which the report carries too.
                setModelsChanged((n) => n + 1);
                refreshDoctor();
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
    void loop();
    return () => {
      active = false;
      ctrl.abort();
    };
  }, [client, refreshProjects, refreshAddons, refreshDoctor]);

  // ---------------------------------------------------------------- where the window is
  const jobById = useMemo(() => new Map(jobs.map((j) => [j.id, j])), [jobs]);
  const placeJob = place.to === "run" ? jobById.get(place.jobId) ?? null : null;
  const selectedProject: string | null =
    place.to === "project" || place.to === "compare" || place.to === "examples"
      ? place.project
      : place.to === "setup"
        ? place.project
        : placeJob?.project ?? null;

  const modelRuns = useMemo(
    () =>
      jobs
        .filter((j) => readRun(j).hasModel)
        .sort((a, b) => (b.finished_at || b.created_at).localeCompare(a.finished_at || a.created_at)),
    [jobs],
  );
  const chatJob = place.to === "run" && place.stage === "chat" ? placeJob : place.to === "chat" ? (chatJobId ? jobById.get(chatJobId) ?? null : modelRuns[0] ?? null) : null;

  // The run in front: the shown run, else the shown project's newest.
  const focusRun: JobSummary | null = useMemo(() => {
    if (placeJob) return placeJob;
    if (selectedProject && place.to !== "setup") {
      const runs = projectRuns(jobs, selectedProject);
      return runs[runs.length - 1] ?? null;
    }
    return null;
  }, [placeJob, selectedProject, place.to, jobs]);

  // A run removed elsewhere leaves its page.
  useEffect(() => {
    if (place.to === "run" && jobs.length > 0 && !jobById.has(place.jobId)) {
      setPlace(selectedProject ? { to: "project", project: selectedProject } : { to: "setup", project: null, kind: "train" });
    }
  }, [place, jobs.length, jobById, selectedProject]);

  const go = useCallback((next: Place) => {
    setPlace(next);
    setPaletteOpen(false);
  }, []);

  const openRun = useCallback(
    (job: JobSummary) => {
      const reading = readRun(job);
      const stage: Stage = reading.phase !== "ended" || !isRun(job) ? "training" : "results";
      go({ to: "run", jobId: job.id, stage });
    },
    [go],
  );

  const upsertJob = useCallback((job: JobSummary) => setJobs((prev) => upsert(prev, job)), []);
  const ask = useCallback((request: ConfirmRequest) => setConfirm(request), []);
  const say = useCallback((text: string, tone: "bad" | "neutral" = "bad") => setNotice({ text, tone }), []);
  const fail = useCallback((error: unknown, where: Where) => setNotice({ error, where }), []);

  // A notice goes after a while; a failure stays until dismissed, so its actions can be used.
  useEffect(() => {
    if (!notice || "error" in notice) return;
    const t = setTimeout(() => setNotice(null), 8000);
    return () => clearTimeout(t);
  }, [notice]);

  // ---------------------------------------------------------------- the training draft
  const draftRef = useRef(draft);
  draftRef.current = draft;

  const startDraft = useCallback(
    (next: SetupDraft) => {
      const apply = () => {
        setDraft(next);
        setPreview(null);
        setSubmitError(null);
        go({ to: "setup", project: next.project || null, kind: "train" });
      };
      if (draftDirty(draftRef.current)) {
        ask({
          title: "Start a new training run?",
          message: "The examples and settings typed for the run you were setting up will be discarded.",
          confirm: "Discard and Start New",
          danger: true,
          run: apply,
        });
      } else apply();
    },
    [ask, go],
  );

  const trainAgain = useCallback(
    (job: JobSummary, change?: (d: SetupDraft) => SetupDraft) => {
      // A recipe file's run is set up by its file: it runs again from the same one.
      if (job.kind === "recipe") {
        go({ to: "setup", project: job.project ?? null, kind: "recipe", from: job.id });
        return;
      }
      const next = draftFromJob(job, options);
      startDraft(change ? change(next) : next);
    },
    [go, options, startDraft],
  );

  const removeRun = useCallback(
    (job: JobSummary, what?: string) => {
      ask({
        title: `Remove ${job.project ? `${job.project} · ` : ""}${what ?? runName(job)}?`,
        // The folder the projects are kept in is the server's own (its root): what is outside it stays.
        message: `${removalWords(job, jobs, settings?.runs_folder.value ?? null)} This cannot be undone.`,
        confirm: "Remove",
        danger: true,
        run: () => {
          client.deleteJob(job.id).then(
            () => {
              // Removed, with every job that belongs to it (each also arrives as `job.removed`).
              setJobs((prev) => prev.filter((j) => j.id !== job.id && !belongsTo(j, job, prev)));
              refreshProjects();
            },
            (err) => fail(err, { failed: isRun(job) ? "Can't remove this run" : "Can't remove it" }),
          );
        },
      });
    },
    [ask, client, jobs, settings, refreshProjects, fail],
  );

  const requestAddon = useCallback((name: string) => setAddonSheet(name), []);
  /** The one way the engine install opens: Setup, Start Training, and the chat's button at integration. */
  const installEngine = useCallback(() => requestAddon("engine"), [requestAddon]);

  const openSettingInInspector = useCallback(
    (name: string) => {
      if (place.to !== "setup" || place.kind !== "train") go({ to: "setup", project: draftRef.current.project || null, kind: "train" });
      setInspectorTab("settings");
      setInspectorFocus(name);
      setInspectorOpen(true);
    },
    [go, place],
  );

  // Each add-on usable now, as one value (`usable` in the context): installed, or the engine ready
  // to train with a part still to install. It changes when one becomes usable and again when it is
  // whole, and every request an add-on's absence can refuse is asked again then.
  const usable = useMemo(
    () =>
      addons
        .filter((a) => a.installed || a.ready === true)
        .map((a) => (a.installed ? a.name : `${a.name}:ready`))
        .sort()
        .join(","),
    [addons],
  );

  // The model list and its recommendation for this computer, which the engine's install can change,
  // and which the server may still be working out (`models.changed`): a model the person did not
  // choose follows the new recommendation (`draftModel`).
  useEffect(() => {
    let live = true;
    client.models().then((m) => live && setCatalog(m), () => {});
    return () => {
      live = false;
    };
  }, [client, usable, modelsChanged]);

  // A refusal Start Training met is over once an add-on becomes usable: Start is pressed again on a clean page.
  useEffect(() => setSubmitError(null), [usable]);

  // The plan preview, debounced; a refusal is shown, never swallowed. Asked again when an add-on
  // becomes usable, so a plan refused for want of it moves on. A draft with no model chosen waits,
  // checking, for the server's recommendation (`awaitsModel`), and cannot start until it has a
  // model (`request.missing`).
  const request = useMemo(() => trainRequest(draft, options, catalog), [draft, options, catalog]);
  useEffect(() => {
    if (!request.body) {
      setPreview(null);
      setPreviewError(null);
      setPreviewLoading(false);
      return;
    }
    let live = true;
    setPreviewLoading(true);
    if (awaitsModel(request.body, options, catalog)) {
      setPreview(null);
      setPreviewError(null);
      return;
    }
    const t = setTimeout(() => {
      client.trainPreview(request.body!).then(
        (res) => {
          if (!live) return;
          setPreview(res);
          setPreviewError(null);
          setPreviewLoading(false);
        },
        (err) => {
          if (!live) return;
          if (err instanceof ApiError && err.refusal) {
            setPreview({ recipe: null, settings: null, split: null, command: null, estimate: null, refused: err.refusal, plan: null, compatibility: null });
            setPreviewError(null);
          } else {
            setPreview(null);
            setPreviewError(err instanceof ApiError && err.status === 0 ? "Actuator is not answering." : errorText(err));
          }
          setPreviewLoading(false);
        },
      );
    }, 300);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [client, request, usable, options, catalog, modelsChanged, recheck]);

  const startTraining = useCallback(async () => {
    if (!request.body || request.missing) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const created = await client.createJob(request.body);
      upsertJob(created);
      refreshProjects();
      setDraft(emptyDraft());
      setPreview(null);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setSubmitError(err);
    } finally {
      setSubmitting(false);
    }
  }, [client, go, refreshProjects, request, upsertJob]);

  // ---------------------------------------------------------------- a file dropped on the window
  const startFromFile = useCallback(
    async (file: File) => {
      say(`Sending ${file.name}…`, "neutral");
      try {
        const record = await client.uploadFile(file);
        if (record.kind === "image") {
          say("Drop a file of examples or documents to start a project from it.");
          return;
        }
        setNotice(null);
        const stem = record.filename.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim();
        const next = emptyDraft(stem);
        next.source =
          record.kind === "document"
            ? { type: "documents", path: record.path, name: record.filename, size: record.size_bytes }
            : { type: "file", path: record.path, name: record.filename, size: record.size_bytes };
        startDraft(next);
      } catch (err) {
        fail(err, { failed: `Can't open ${file.name}` });
      }
    },
    [client, say, fail, startDraft],
  );

  useEffect(() => {
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types || []).includes("Files");
    const onEnter = (e: DragEvent) => {
      if (hasFiles(e)) setDragging(true);
    };
    const onOver = (e: DragEvent) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = hasFiles(e) ? "copy" : "none";
    };
    const onLeave = (e: DragEvent) => {
      if (!e.relatedTarget) setDragging(false);
    };
    const onDrop = (e: DragEvent) => {
      const taken = e.defaultPrevented; // a field that takes drops itself (chat's image) handled it
      e.preventDefault(); // a drop never replaces the page
      setDragging(false);
      if (taken) return;
      const file = e.dataTransfer?.files?.[0];
      if (file) void startFromFile(file);
    };
    window.addEventListener("dragenter", onEnter);
    window.addEventListener("dragover", onOver);
    window.addEventListener("dragleave", onLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onEnter);
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("dragleave", onLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [startFromFile]);

  // Files dropped on the Dock icon or handed over by a second launch (`actuator:open-files`): like a drop on the
  // window, the first file starts a project; the shell's server is on this computer, so its path is used as it is.
  useEffect(
    () =>
      onShellEvent("actuator:open-files", (payload) => {
        const paths = ((payload as { paths?: unknown } | null)?.paths ?? []) as unknown[];
        const files = paths.filter((p): p is string => typeof p === "string" && p.length > 0);
        if (files.length === 0) return;
        if (connection.mode === "remote") {
          say("This app is training on another computer, which cannot read files on this one. Drop the file on the window instead.");
          return;
        }
        const path = files[0];
        const name = lastPart(path);
        const suffix = (/\.[^.]+$/.exec(name)?.[0] ?? "").toLowerCase();
        if (IMAGE_SUFFIXES.includes(suffix)) {
          say("Drop a file of examples or documents to start a project from it.");
          return;
        }
        const next = emptyDraft(name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim());
        next.source = DOCUMENT_SUFFIXES.includes(suffix) ? { type: "documents", path, name, size: null } : { type: "file", path, name, size: null };
        startDraft(next);
        if (files.length > 1) say(`Started from ${name}. Open the other files one at a time.`, "neutral");
      }),
    [startDraft, connection.mode, say],
  );

  // ---------------------------------------------------------------- stages
  const placeReading = placeJob ? readRun(placeJob) : null;
  const stagesShown = (place.to === "setup" && place.kind === "train") || (place.to === "run" && placeJob !== null && isRun(placeJob));
  const stageEnabled = (stage: Stage): boolean => {
    if (place.to === "setup") return stage === "setup";
    if (!placeJob || !placeReading) return false;
    if (stage === "setup" || stage === "training") return true;
    if (stage === "results") return placeReading.phase === "ended";
    if (stage === "export") return placeReading.canExport || placeReading.hasHarnessArtifact;
    return placeReading.hasModel;
  };
  const activeStage: Stage | null = place.to === "setup" ? "setup" : place.to === "run" ? place.stage : null;
  const goStage = useCallback(
    (stage: Stage) => {
      if (place.to === "run") go({ ...place, stage });
    },
    [go, place],
  );

  // ---------------------------------------------------------------- commands (menus, keys, ⌘K)
  const runningJob = jobs.find((j) => j.status === "running") ?? null;
  const stopTarget = placeJob && readRun(placeJob).canStop ? placeJob : runningJob && readRun(runningJob).canStop ? runningJob : null;
  const pauseTarget = placeJob && readRun(placeJob).canPause ? placeJob : runningJob && readRun(runningJob).canPause ? runningJob : null;
  // A run already being cancelled is offered no second cancel: on screen it disables the command, elsewhere it is passed over.
  const open = (j: JobSummary) => j.status !== "finished" && !readRun(j).cancelling;
  const cancelTarget =
    placeJob && placeJob.status !== "finished"
      ? open(placeJob) ? placeJob : null
      : jobs.find((j) => j.status === "running" && open(j)) ?? jobs.find((j) => j.status === "queued" && open(j)) ?? null;
  const focusReading = focusRun ? readRun(focusRun) : null;
  const jobTitle = (j: JobSummary) => `${j.project ? `${j.project} · ` : ""}${runName(j)}`;
  const projectRunCount = selectedProject ? projectRuns(jobs, selectedProject).length : 0;

  const newTraining = useCallback(() => startDraft(emptyDraft()), [startDraft]);
  const compare = useCallback(() => {
    if (!selectedProject) return;
    const runs = projectRuns(jobs, selectedProject).filter((j) => readRun(j).phase === "ended");
    go({ to: "compare", project: selectedProject, ids: runs.slice(-2).map((j) => j.id) });
  }, [go, jobs, selectedProject]);

  // A command acts on the run on screen as its own button does; on any other run (from a menu or a
  // key, with another page in front) it names that run and asks first.
  const stopKeep = useCallback(
    (job: JobSummary) => {
      const stop = () => client.stopJob(job.id).then(upsertJob, (err) => fail(err, { failed: "Can't stop it" }));
      if (job.id === placeJob?.id) return void stop();
      const p = readRun(job).progress;
      const at = p?.step != null ? ` It is at step ${p.step}${p.total_steps != null ? ` of ${p.total_steps}` : ""}.` : "";
      ask({
        title: `Stop and keep ${jobTitle(job)}?`,
        message: pipelineSteps(job).length > 0
          ? `${jobTitle(job)} is not the run on screen. It stops when the step it is on ends: the steps done by then are kept, and the steps after it do not run, so it may have no verdict. Stopping cannot be undone.`
          : `${jobTitle(job)} is not the run on screen.${at} It stops at the end of the step it is on, and what it has learned by then is kept and judged. Stopping cannot be undone.`,
        confirm: "Stop and Keep",
        cancel: "Keep Training",
        danger: true,
        run: () => void stop(),
      });
    },
    [ask, client, fail, upsertJob, placeJob, jobs],
  );
  const cancelRun = useCallback(
    (job: JobSummary) => {
      const queued = job.status === "queued";
      const elsewhere = job.id === placeJob?.id ? "" : `${jobTitle(job)} is not the run on screen. `;
      ask({
        title: `Cancel ${jobTitle(job)}?`,
        message: queued
          ? `${elsewhere}It has not started yet; it is taken off the queue.`
          : pipelineRoot(job, jobs)
            ? `${elsewhere}It stops now. The steps it has finished stay in its folder, so Resume can carry on from the step it was on.`
            : ["train", "recipe", "resume"].includes(job.kind)
              ? `${elsewhere}It stops now and no model is made from it. ${keptOnCancel(job)}${readRun(job).canStop ? " Stop and Keep keeps what it learned so far instead." : ""}`
              : job.kind === "convert"
                ? `${elsewhere}It stops now, without waiting to save its place: Resume carries on from the last place it saved.${readRun(job).canPause ? " Pause saves its place first." : ""}`
              : `${elsewhere}It stops now and nothing it has made is kept.`,
        confirm: queued ? "Cancel It" : "Cancel Now",
        cancel: queued ? "Keep It Queued" : "Keep Running",
        danger: true,
        run: () => {
          client.cancelJob(job.id).then(upsertJob, (err) => fail(err, { failed: "Can't cancel it" }));
        },
      });
    },
    [ask, client, fail, upsertJob, placeJob, jobs],
  );
  // A conversion pauses (the server's stop): it finishes its step, saves its place and ends.
  const pauseRun = useCallback(
    (job: JobSummary) => {
      const pause = () => client.stopJob(job.id).then(upsertJob, (err) => fail(err, { failed: "Can't pause it" }));
      if (job.id === placeJob?.id) return void pause();
      ask({
        title: `Pause ${jobTitle(job)}?`,
        message: `${jobTitle(job)} is not the run on screen. It finishes the step it is on, saves its place and stops; Resume carries on from there.`,
        confirm: "Pause",
        cancel: "Keep Running",
        run: () => void pause(),
      });
    },
    [ask, client, fail, upsertJob, placeJob, jobs],
  );
  const resume = useCallback(
    (job: JobSummary) => {
      // A conversion carries on in place, as the same run; a training run resumes as a new run.
      if (job.kind === "convert") {
        client.resumeJob(job.id).then(
          (again) => {
            upsertJob(again);
            go({ to: "run", jobId: again.id, stage: "training" });
          },
          (err) => fail(err, { failed: "Can't resume it" }),
        );
        return;
      }
      const exportAnyway = pipelineRoot(job, jobs)?.request?.export_anyway === true;
      client
        .createJob({
          kind: "resume",
          job: job.id,
          project: job.project,
          ...(exportAnyway ? { export_anyway: true } : {}),
        })
        .then(
          (created) => {
            upsertJob(created);
            go({ to: "run", jobId: created.id, stage: "training" });
          },
          (err) => fail(err, "start"),
        );
    },
    [client, go, fail, upsertJob, jobs],
  );

  // Whether the server's files are on this computer: Show in Finder where they are, else Copy Folder Path.
  const here = filesHere(connection.mode);
  const commands: Command[] = useMemo(() => {
    const list: Command[] = [
      { id: "new_project", label: "New Training Run", group: "File", key: `${MOD}N`, enabled: true, run: newTraining },
      { id: "command_palette", label: "Find…", group: "File", key: `${MOD}K`, enabled: true, run: () => setPaletteOpen((v) => !v) },
      {
        id: "shrink_model",
        label: "Shrink a Model…",
        group: "File",
        enabled: true,
        run: () => go({ to: "setup", project: selectedProject ?? null, kind: "compress" }),
      },
      {
        id: "run_recipe",
        label: "Build a Pipeline…",
        group: "File",
        enabled: true,
        run: () => go({ to: "setup", project: selectedProject ?? null, kind: "recipe" }),
      },
      // As a recipe file: a conversion needs no project of its own, so it is reached from here
      // too, not only from a project's New Run menu.
      {
        id: "convert",
        label: `${CONVERT_TITLE}…`,
        group: "File",
        enabled: true,
        run: () => go({ to: "setup", project: selectedProject ?? null, kind: "convert" }),
      },
      {
        id: "project.new_run",
        label: selectedProject ? `New Training Run in ${selectedProject}` : "New Training Run in Project",
        group: "Project",
        enabled: Boolean(selectedProject),
        run: () => selectedProject && startDraft(emptyDraft(selectedProject)),
      },
      {
        id: "project.train_again",
        label: "Train Again",
        group: "Project",
        enabled: Boolean(focusRun && ["train", "recipe"].includes(focusRun.kind) && focusReading?.phase === "ended"),
        run: () => focusRun && trainAgain(focusRun),
      },
      { id: "project.compare", label: "Compare Runs", group: "Project", key: `${MOD}D`, enabled: projectRunCount >= 2, run: compare },
      {
        id: "project.reveal",
        label: here ? REVEAL_LABEL : "Copy Folder Path",
        group: "Project",
        enabled: Boolean(focusRun),
        run: () => focusRun && revealOrCopy(focusRun.report, here, say),
      },
      {
        id: "run.train",
        label: primary?.label || "Start Training",
        group: "Run",
        key: `${MOD}↵`,
        enabled: Boolean(primary && !primary.blocked && (place.to === "setup")),
        run: () => primary?.run(),
      },
      {
        id: "run.stop_keep",
        label: "Stop and Keep",
        group: "Run",
        detail: stopTarget && stopTarget !== placeJob ? jobTitle(stopTarget) : undefined,
        enabled: Boolean(stopTarget),
        run: () => stopTarget && stopKeep(stopTarget),
      },
      {
        id: "run.pause",
        label: "Pause",
        group: "Run",
        detail: pauseTarget && pauseTarget !== placeJob ? jobTitle(pauseTarget) : undefined,
        enabled: Boolean(pauseTarget),
        run: () => pauseTarget && pauseRun(pauseTarget),
      },
      {
        id: "run.cancel",
        label: "Cancel Training…",
        group: "Run",
        key: `${MOD}.`,
        detail: cancelTarget && cancelTarget !== placeJob ? jobTitle(cancelTarget) : undefined,
        enabled: Boolean(cancelTarget),
        run: () => cancelTarget && cancelRun(cancelTarget),
      },
      { id: "run.resume", label: "Resume", group: "Run", enabled: Boolean(focusReading?.canResume), run: () => focusRun && resume(focusRun) },
      {
        id: "run.export",
        label: "Export…",
        group: "Run",
        enabled: Boolean(focusReading?.canExport || focusReading?.hasHarnessArtifact),
        run: () => {
          if (!focusRun) return;
          setExportFocus(null);
          go({ to: "run", jobId: focusRun.id, stage: "export" });
        },
      },
      {
        id: "run.push",
        label: "Push to Hugging Face…",
        group: "Run",
        enabled: Boolean(focusReading?.canExport),
        run: () => {
          if (!focusRun) return;
          setExportFocus("push");
          go({ to: "run", jobId: focusRun.id, stage: "export" });
        },
      },
      ...STAGES.map((s, i) => ({
        id: s.menu,
        label: s.label,
        group: "Go",
        key: `${MOD}${i + 1}`,
        enabled: stagesShown && stageEnabled(s.id) && place.to === "run",
        run: () => goStage(s.id),
      })),
      { id: "open_chat", label: "Chat", group: "Go", enabled: true, run: () => go({ to: "chat" }) },
      { id: "show_models", label: "Starting Models", group: "Go", enabled: true, run: () => go({ to: "library", page: "models" }) },
      { id: "show_addons", label: "Add-ons", group: "Go", enabled: true, run: () => go({ to: "library", page: "addons" }) },
      { id: "show_server", label: "This Computer", group: "Go", enabled: true, run: () => go({ to: "library", page: "computer" }) },
      { id: "show_settings", label: "Settings", group: "Go", key: `${MOD},`, enabled: true, run: () => go({ to: "library", page: "settings" }) },
      { id: "toggle_sidebar", label: sidebarOpen ? "Hide Sidebar" : "Show Sidebar", group: "View", key: `${MOD}B`, enabled: true, run: () => setSidebarOpen((v) => !v) },
      {
        id: "toggle_inspector",
        label: inspectorOpen ? "Hide Inspector" : "Show Inspector",
        group: "View",
        key: `${ALT}${MOD}0`,
        enabled: true,
        run: () => setInspectorOpen((v) => !v),
      },
      {
        id: "view.every_setting",
        label: everySetting ? "Hide Every Setting" : "Show Every Setting",
        group: "View",
        key: `${ALT}${MOD}E`,
        enabled: true,
        run: () => setEverySetting((v) => !v),
      },
      {
        id: "toggle_theme",
        label: resolvedTheme === "dark" ? "Use Light Appearance" : "Use Dark Appearance",
        group: "View",
        enabled: true,
        run: () => setTheme(resolvedTheme === "dark" ? "light" : "dark"),
      },
    ];
    return list;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    newTraining, selectedProject, focusRun, focusReading, projectRunCount, compare, primary, place, stopTarget, pauseTarget,
    cancelTarget, stagesShown, sidebarOpen, inspectorOpen, everySetting, resolvedTheme, placeJob, jobs, here,
  ]);

  const commandsRef = useRef(commands);
  commandsRef.current = commands;

  // The shell's Project and Run menus enable exactly what the toolbar and palette would, from the same reading.
  // The shell's own item for project.reveal is Show in Finder alone, so it is off where the files are on
  // another computer (the palette's Copy Folder Path stays).
  const frontJobId = place.to === "run" ? place.jobId : null;
  const menuActions = commands
    .filter((c) => c.enabled && (c.id.startsWith("project.") || c.id.startsWith("run.")) && (c.id !== "project.reveal" || here))
    .map((c) => c.id)
    .join(",");
  useEffect(() => {
    if (!canInvoke()) return;
    void invoke("set_run_in_front", { job_id: frontJobId, actions: menuActions ? menuActions.split(",") : [] }).catch(() => {});
  }, [frontJobId, menuActions]);
  const fire = useCallback((id: string) => {
    const cmd = commandsRef.current.find((c) => c.id === id);
    if (cmd?.enabled) cmd.run();
  }, []);

  useEffect(
    () =>
      onShellEvent("actuator:menu", (detail) => {
        const id = (detail as { id?: unknown } | null)?.id;
        if (typeof id === "string") fire(id);
      }),
    [fire],
  );

  // Once every listener is on: events sent before then are lost, so ask for the server's state now.
  // The call also tells the shell the page is listening.
  useEffect(() => {
    if (!canInvoke()) return;
    let live = true;
    invoke<ServerInfo>("get_server_info").then(
      (info) => {
        if (!live || !info) return;
        if (info.bootstrap) applyBootstrap(info.bootstrap);
        else if (info.error) applyBootstrap({ stage: "error", message: info.error, error: info.error, log_tail: null });
        if (info.ready) applyServer(info);
      },
      () => {},
    );
    return () => {
      live = false;
    };
  }, [applyServer, applyBootstrap]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing) return;
      const id = keyCommand(e);
      if (!id) return;
      // In the desktop app the menus own every key but ⌘↵, so one press acts once.
      if (isDesktop && id !== "run.train") return;
      if (editable(e.target) && id !== "run.train") return;
      e.preventDefault();
      fire(id);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fire]);

  const paletteItems: PaletteItem[] = useMemo(() => {
    const items: PaletteItem[] = commands
      .filter((c) => c.enabled && c.id !== "command_palette")
      .map((c) => ({ id: `cmd:${c.id}`, group: "Commands", label: c.label, detail: c.detail ?? c.group, key: c.key, run: c.run }));
    for (const p of projects) {
      items.push({
        id: `project:${p.name}`,
        group: "Projects",
        label: p.name,
        detail: plural(projectRuns(jobs, p.name).length, "run"),
        run: () => go({ to: "project", project: p.name }),
      });
    }
    for (const j of jobs) {
      if (!j.project || !isRun(j)) continue;
      items.push({
        id: `run:${j.id}`,
        group: "Runs",
        label: `${j.project} · ${runName(j)}`,
        detail: readRun(j).headline,
        run: () => openRun(j),
      });
    }
    for (const o of options || []) {
      if (!isSetting(o)) continue;
      items.push({
        id: `setting:${o.name}`,
        group: "Settings",
        label: optionLabel(o),
        // Its command-line name is shown with Every Setting on, and found by either way.
        detail: everySetting ? o.flag : groupTitle(o.group),
        keywords: o.flag,
        run: () => openSettingInInspector(o.name),
      });
    }
    return items;
  }, [commands, projects, jobs, options, everySetting, go, openRun, openSettingInInspector]);

  // ---------------------------------------------------------------- context
  const appValue: AppValue = {
    client,
    connected,
    jobs,
    projects,
    doctor,
    catalog,
    recipes,
    addons,
    usable,
    options,
    environments,
    everySetting,
    go,
    openRun,
    upsertJob,
    ask,
    requestAddon,
    installEngine,
    startDraft,
    trainAgain,
    removeRun,
    openSettingInInspector,
    refreshAddons,
    refreshDoctor,
    settings,
    refreshSettings,
    setPrimary,
    say,
    fail,
  };

  const onChat = place.to === "chat" || (place.to === "run" && place.stage === "chat");
  const sheetAddon = addonSheet ? addons.find((a) => a.name === addonSheet) ?? null : null;
  const changed = changedCount(draft, options);

  const crumb = (() => {
    if (place.to === "setup") {
      const title =
        place.kind === "train"
          ? draft.project.trim() || place.project || "New Training Run"
          : place.project ||
            (place.kind === "compress"
              ? "Shrink a Model"
              : place.kind === "recipe"
                ? "Build a Pipeline"
                : "New Run");
      return { title, sub: place.kind === "train" ? "Setup" : null, project: place.project };
    }
    if (place.to === "run" && placeJob) return { title: placeJob.project || runName(placeJob), sub: placeJob.project ? runName(placeJob) : null, project: placeJob.project ?? null };
    if (place.to === "project") return { title: place.project, sub: null, project: null };
    if (place.to === "compare") return { title: place.project, sub: "Compare", project: place.project };
    if (place.to === "examples") return { title: place.project, sub: "Examples", project: place.project };
    return null;
  })();

  const bootLog = bootstrap?.log_tail
    ? (Array.isArray(bootstrap.log_tail) ? bootstrap.log_tail : bootstrap.log_tail.split(/\r?\n/))
        .filter((l) => l.trim())
        .slice(-6)
        .join("\n")
    : "";

  return (
    <AppContext.Provider value={appValue}>
      <div className={`app ${sidebarOpen ? "" : "is-sidebar-hidden"} ${inspectorOpen ? "is-inspector-open" : ""}`}>
        {sidebarOpen && (
          <Sidebar
            place={place}
            project={selectedProject}
            connection={connection}
            connected={connected}
            theme={resolvedTheme}
            onToggleTheme={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
            onHide={() => setSidebarOpen(false)}
            onOpenPalette={() => setPaletteOpen(true)}
            onNewTraining={() => go({ to: "setup", project: draft.project || null, kind: "train" })}
            onOpenChat={() => go({ to: "chat" })}
            onShrink={() => go({ to: "setup", project: null, kind: "compress" })}
            onBuildPipeline={() => go({ to: "setup", project: null, kind: "recipe" })}
            onNewRunIn={(p) => startDraft(emptyDraft(p))}
            onRename={async (from, to) => {
              try {
                await client.renameProject(from, to);
                refreshProjects();
                const r = await client.jobs();
                setJobs(r.jobs);
                if ((place.to === "project" || place.to === "examples" || place.to === "compare") && place.project === from) {
                  setPlace({ ...place, project: to });
                }
              } catch (err) {
                fail(err, { failed: "Can't rename the project" });
              }
            }}
          />
        )}

        <div className="main">
          <header className="toolbar" data-tauri-drag-region="deep">
            <div className="tb-lead">
              {!sidebarOpen && (
                <button type="button" className="icon-btn" title={`Show Sidebar (${MOD}B)`} aria-label="Show Sidebar" onClick={() => setSidebarOpen(true)}>
                  <IconSidebar size={16} />
                </button>
              )}
              {onChat ? (
                <div id="stage-toolbar-slot" className="tb-slot" />
              ) : (
                crumb && (
                  <button
                    type="button"
                    className="crumb"
                    disabled={!crumb.project}
                    onClick={() => crumb.project && go({ to: "project", project: crumb.project })}
                    title={crumb.project ? `Open ${crumb.project}` : undefined}
                  >
                    <span className="truncate">{crumb.title}</span>
                    {crumb.sub && <span className="crumb-sub">{crumb.sub}</span>}
                  </button>
                )
              )}
            </div>

            <div className="tb-center">
              {stagesShown && (
                <nav className="stage-tabs" aria-label="Run">
                  {STAGES.map((s, i) => (
                    <button
                      key={s.id}
                      type="button"
                      className={`stage-tab ${activeStage === s.id ? "is-active" : ""}`}
                      aria-current={activeStage === s.id ? "page" : undefined}
                      disabled={!stageEnabled(s.id)}
                      title={`${s.label} (${MOD}${i + 1})`}
                      onClick={() => goStage(s.id)}
                    >
                      {s.id === "training" && placeJob && pipelineRoot(placeJob, jobs) ? "Steps" : s.id === "training" && placeJob && isShrinkJob(placeJob, jobs) ? "Checking" : s.label}
                    </button>
                  ))}
                </nav>
              )}
            </div>

            <div className="tb-trail">
              {onChat && <div id="stage-toolbar-trailing-slot" className="tb-slot" />}
              <button
                type="button"
                className={`pill ${inspectorOpen ? "is-active" : ""}`}
                aria-pressed={inspectorOpen}
                aria-label="Inspector"
                title={`${inspectorOpen ? "Hide" : "Show"} Inspector (${ALT}${MOD}0)`}
                onClick={() => setInspectorOpen((v) => !v)}
              >
                <IconInspector size={15} />
                <span className="pill-label">Inspector</span>
                {place.to === "setup" && place.kind === "train" && changed > 0 && <span className="pill-count">{changed}</span>}
              </button>
              {primary && (
                <button
                  type="button"
                  className="pill-primary"
                  disabled={Boolean(primary.blocked)}
                  title={primary.blocked || (place.to === "setup" ? `${primary.label} (${MOD}↵)` : primary.label)}
                  onClick={() => primary.run()}
                >
                  {primary.label}
                </button>
              )}
            </div>
          </header>

          {bootstrap && (
            <div className={`bootstrap ${bootstrap.error ? "is-error" : ""}`} role="status">
              <div className="bootstrap-row">
                <div className="bootstrap-text">
                  {bootstrap.error || bootstrap.stage === "error" ? (
                    <>
                      <strong>Actuator could not start</strong>
                      <span>{stripPaths(bootstrap.error || bootstrap.message || "")}</span>
                    </>
                  ) : (
                    <>
                      <strong>{BOOT_PHASES[bootstrap.stage ?? ""] ?? "Starting"}</strong>
                      {bootstrap.message && <span>{stripPaths(bootstrap.message)}</span>}
                    </>
                  )}
                </div>
                {(bootstrap.error || bootstrap.stage === "error") && canInvoke() && (
                  <div className="bootstrap-actions">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        invoke<string>("get_diagnostics").then(
                          (text) => navigator.clipboard.writeText(String(text)).then(() => say("Diagnostics copied.", "neutral")),
                          (err) => say(errorText(err)),
                        )
                      }
                    >
                      Copy Diagnostics
                    </button>
                    <button type="button" className="btn btn-sm btn-primary" onClick={() => invoke("restart_backend").catch((err) => say(errorText(err)))}>
                      Try Again
                    </button>
                  </div>
                )}
              </div>
              {/* Nothing measures how far along it is, so no bar: the live output shows it moving. */}
              {bootLog && <pre className="log bootstrap-log">{bootLog}</pre>}
            </div>
          )}
          {!bootstrap && !connected && (
            <div className="banner banner-bad banner-strip" role="status">
              Actuator is not answering. The app keeps trying; runs already started go on.
            </div>
          )}
          {!bootstrap && connected && settings && (settings.runs_folder.missing || settings.models_folder.missing) && (
            <div className="banner banner-warn banner-strip" role="status">
              {settings.runs_folder.missing
                ? `The folder your projects are kept in, ${settings.runs_folder.saved}, is not there, so ${settings.runs_folder.value} is used for now.`
                : `The folder downloaded models are kept in, ${settings.models_folder.saved}, is not there, so models are downloaded to ${settings.models_folder.value} for now.`}{" "}
              Connect its drive, then restart Actuator from{" "}
              <button type="button" className="link" onClick={() => go({ to: "library", page: "settings" })}>
                Settings
              </button>
              .
            </div>
          )}

          <div className="body">
            <main className={`canvas ${onChat ? "is-chat" : ""}`}>
              {place.to === "setup" && place.kind === "train" && (
                <SetupView
                  draft={draft}
                  setDraft={setDraft}
                  preview={preview}
                  previewError={previewError}
                  previewLoading={previewLoading}
                  missing={request.missing}
                  submitting={submitting}
                  submitError={submitError}
                  onStart={startTraining}
                  onOpenInspector={(tab) => {
                    setInspectorTab(tab);
                    setInspectorOpen(true);
                  }}
                  onRecheck={() => setRecheck((n) => n + 1)}
                />
              )}
              {place.to === "setup" && place.kind === "convert" && <ConvertSetupView key="convert" project={place.project} />}
              {place.to === "setup" && place.kind === "compress" && (
                <CompressView key={`compress-${place.project ?? ""}-${place.from ?? ""}`} project={place.project} from={place.from ?? null} />
              )}
              {place.to === "setup" && place.kind === "recipe" && (
                <PipelineBuilderView
                  key={`recipe-${place.from ?? ""}-${place.recipe ?? ""}-${place.sourceText ? "custom" : "std"}`}
                  project={place.project}
                  from={place.from ?? null}
                  recipe={place.recipe ?? null}
                  initialYaml={place.sourceText ?? null}
                />
              )}
              {place.to === "setup" && place.kind !== "train" && place.kind !== "convert" && place.kind !== "compress" && place.kind !== "recipe" && (
                <KindSetupView
                  key={`${place.kind}-${place.from ?? ""}-${place.recipe ?? ""}`}
                  kind={place.kind}
                  project={place.project}
                  from={place.from ?? null}
                />
              )}
              {place.to === "run" && placeJob && place.stage === "setup" && (isShrinkJob(placeJob, jobs) ? <ShrinkSetup job={placeJob} /> : <RunPlan job={placeJob} />)}
              {place.to === "run" && placeJob && place.stage === "training" && (
                <TrainingView key={placeJob.id} job={placeJob} onStopKeep={() => stopKeep(placeJob)} onPause={() => pauseRun(placeJob)} onCancel={() => cancelRun(placeJob)} onResume={() => resume(placeJob)} />
              )}
              {place.to === "run" && placeJob && place.stage === "results" && placeJob.kind === "convert" && (
                <ConvertResultsView key={placeJob.id} job={placeJob} onResume={() => resume(placeJob)} />
              )}
              {place.to === "run" && placeJob && place.stage === "results" && placeJob.kind !== "convert" && isShrinkJob(placeJob, jobs) && (
                <ShrinkResult key={placeJob.id} job={placeJob} onResume={() => resume(placeJob)} />
              )}
              {place.to === "run" && placeJob && place.stage === "results" && placeJob.kind !== "convert" && !isShrinkJob(placeJob, jobs) && (
                <ResultsView
                  key={placeJob.id}
                  job={placeJob}
                  onResume={() => resume(placeJob)}
                  onAskBoth={(prompt) => {
                    setPrefillChat(prompt);
                    go({ to: "run", jobId: placeJob.id, stage: "chat" });
                  }}
                />
              )}
              {onChat && (
                <ChatView
                  client={client}
                  job={chatJob}
                  runNumber={chatJob ? runNumber(chatJob) : null}
                  finishedRuns={modelRuns}
                  onSelectJob={(target) => {
                    if (place.to === "run") go({ to: "run", jobId: target.id, stage: "chat" });
                    else setChatJobId(target.id);
                  }}
                  prefillPrompt={prefillChat}
                  onConsumePrefill={() => setPrefillChat(null)}
                  onInstallEngine={installEngine}
                  engineInstalled={(() => {
                    // Usable to chat: installed, or ready though a part of it is still to install.
                    const engine = addons.find((a) => a.name === "engine");
                    return engine ? engine.installed || engine.ready === true : undefined;
                  })()}
                />
              )}
              {place.to === "run" && placeJob && place.stage === "export" && (
                <ExportView key={placeJob.id} job={placeJob} focus={exportFocus} onFocused={() => setExportFocus(null)} />
              )}
              {place.to === "run" && !placeJob && <div className="empty-state">This run is no longer listed.</div>}
              {place.to === "project" && <ProjectView key={place.project} project={place.project} />}
              {place.to === "compare" && (
                <CompareView project={place.project} ids={place.ids} onChangeIds={(ids) => go({ to: "compare", project: place.project, ids })} />
              )}
              {place.to === "examples" && <ExamplesView key={place.project} project={place.project} />}
              {place.to === "library" && place.page === "models" && (
                <ModelsView
                  onUseModel={(id) => {
                    const next = { ...draftRef.current, values: { ...draftRef.current.values, model: id } };
                    setDraft(next);
                    go({ to: "setup", project: next.project || null, kind: "train" });
                  }}
                />
              )}
              {place.to === "library" && place.page === "addons" && <AddonsView />}
              {place.to === "library" && place.page === "computer" && (
                <ComputerView
                  connection={connection}
                  onChangeConnection={(next) => {
                    saveConnection(next);
                    setConnection(next);
                  }}
                />
              )}
              {place.to === "library" && place.page === "settings" && (
                <SettingsView everySetting={everySetting} onEverySetting={setEverySetting} remote={connection.mode === "remote"} />
              )}
            </main>
          </div>

          {/* The Inspector's own column, beside the top bar and the body (`.main` is a grid). */}
          {inspectorOpen && (
            <Inspector
              tab={inspectorTab}
              onTab={setInspectorTab}
              focus={inspectorFocus}
              onFocused={() => setInspectorFocus(null)}
              chat={onChat}
              draft={place.to === "setup" && place.kind === "train" ? draft : null}
              setDraft={setDraft}
              preview={preview}
              job={placeJob}
              onClose={() => setInspectorOpen(false)}
            />
          )}
        </div>

        {dragging && (
          <div className="drop-overlay" aria-hidden="true">
            <div className="drop-card">Drop to start a project from this file</div>
          </div>
        )}
        {notice && (
          <div className={`toast ${"error" in notice ? "is-failure" : notice.tone === "bad" ? "is-bad" : ""}`} role="status">
            {"error" in notice ? <Failure error={notice.error} where={notice.where} /> : <span>{notice.text}</span>}
            <button type="button" className="link" onClick={() => setNotice(null)}>
              Dismiss
            </button>
          </div>
        )}
        <CommandPalette open={paletteOpen} items={paletteItems} onClose={() => setPaletteOpen(false)} />
        {confirm && <Confirm request={confirm} onClose={() => setConfirm(null)} />}
        {addonSheet && sheetAddon && (
          <AddonSheet
            addon={sheetAddon}
            onClose={() => setAddonSheet(null)}
            onReady={() => setAddonSheet(null)}
            onRemote={() => {
              setAddonSheet(null);
              go({ to: "library", page: "computer" });
            }}
          />
        )}
      </div>
    </AppContext.Provider>
  );
}
