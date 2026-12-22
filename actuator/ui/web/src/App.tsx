// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { abortEverything, ActuatorClient, ApiError, loadConnection, saveConnection } from "./api";
import { AddonSheet } from "./components/AddonSheet";
import { CommandPalette, type PaletteItem } from "./components/CommandPalette";
import { ShrinkResult, ShrinkSetup } from "./components/ExportWidgets";
import { IconInspector, IconSidebar } from "./components/Icons";
import { Inspector, type InspectorTab } from "./components/Inspector";
import { Failure, type Where } from "./components/Refusal";
import { Confirm, type ConfirmRequest } from "./components/Sheet";
import { Sidebar } from "./components/Sidebar";
import { AppContext, type AppValue, type PrimaryAction } from "./context";
import { ALT, canInvoke, filesHere, invoke, isDesktop, isMac, MOD, onShellEvent, REVEAL_LABEL, revealOrCopy, setWindowTheme } from "./desktop";
import { awaitsModel, changedCount, draftDirty, draftFromJob, emptyDraft, trainRequest } from "./draft";
import { canTrainAgain, isShrinkJob, pipelineRoot } from "./exportHelpers";
import { belongsTo, isRun, pipelineSteps, projectRuns, readRun, removalWords, runName, runNumber } from "./run";
import { groupTitle, isSetting, optionLabel } from "./settings";
import { errorText, lastPart, plural, stripPaths } from "./strings";
import type {
  AddonInfo, BuiltinEnvironment, DoctorReport, JobSummary, ModelsResponse, Place, ProjectSummary,
  RecipeListing, ServerConnection, SettingsState, SetupDraft, Stage, ThemePreference, TrainOption, TrainPreviewResponse,
} from "./types";
import { AddonsView } from "./views/AddonsView";
import { ChatView } from "./views/ChatView";
import { CompareView } from "./views/CompareView";
import { ComputerView } from "./views/ComputerView";
import { ConvertResultsView } from "./views/ConvertResultsView";
import { CONVERT_TITLE, ConvertSetupView } from "./views/ConvertSetupView";
import { ExamplesView } from "./views/ExamplesView";
import { ExportView } from "./views/ExportView";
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
const DOCUMENT_SUFFIXES = [".pdf", ".docx", ".md", ".markdown", ".txt"];
const IMAGE_SUFFIXES = [".png", ".jpg", ".jpeg", ".webp"];
const BOOT_PHASES: Record<string, string> = { downloading: "Downloading", python: "Setting up Python", installing: "Installing", updating: "Updating", starting: "Starting" };

interface Bootstrap { stage?: string; message?: string; error?: string | null; log_tail?: string | string[] | null; }
interface ServerInfo { baseUrl?: string; token?: string; ready?: boolean; error?: string | null; bootstrap?: Bootstrap | null; }
interface Command { id: string; label: string; group: string; detail?: string; key?: string; enabled: boolean; run: () => void; }

const stored = (key: string, fallback: string) => { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } };
const store = (key: string, value: string) => { try { localStorage.setItem(key, value); } catch { /* ignore */ } };
const upsert = (list: JobSummary[], job: JobSummary) => (list.some((j) => j.id === job.id) ? list.map((j) => (j.id === job.id ? job : j)) : [job, ...list]);
const editable = (target: EventTarget | null) => { const el = target as HTMLElement | null; return Boolean(el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName))); };

function keyCommand(e: KeyboardEvent): string | null {
  const mod = isMac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
  if (!mod) return null;
  if (e.altKey) return e.code === "Digit0" ? "toggle_inspector" : e.code === "KeyE" ? "view.every_setting" : null;
  if (e.shiftKey) return null;
  const k = e.key.toLowerCase();
  if (k === "enter") return "run.train";
  if (k === "n") return "new_project";
  if (k === "k") return "command_palette";
  if (k === "b") return "toggle_sidebar";
  if (k === "d") return "project.compare";
  if (k === ",") return "show_settings";
  if (k === ".") return "run.cancel";
  return /^[1-5]$/.test(e.key) ? STAGES[Number(e.key) - 1].menu : null;
}

const keptOnCancel = (job: JobSummary) =>
  typeof job.progress?.step !== "number" || job.progress.step < 1
    ? "It has not trained a step yet, so there is nothing to carry on from."
    : "Any progress it saved stays in its folder, so Resume can carry on from it.";

export function App() {
  const [connection, setConnection] = useState<ServerConnection>(() => loadConnection());
  const client = useMemo(() => new ActuatorClient(connection), [connection]);

  const [theme, setTheme] = useState<ThemePreference>(() => { const s = stored("actuator.theme", "system"); return s === "light" || s === "dark" ? s : "system"; });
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
  const [modelsChanged, setModelsChanged] = useState(0);
  const [recheck, setRecheck] = useState(0);
  const [prefillChat, setPrefillChat] = useState<string | null>(null);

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
    const inj = (window as unknown as { __ACTUATOR_SERVER__?: { ready?: boolean } }).__ACTUATOR_SERVER__;
    if (inj?.ready) applyServer(inj);
    const offs = [onShellEvent("actuator:server-ready", applyServer), onShellEvent("actuator:bootstrap", applyBootstrap), onShellEvent("actuator:quitting", () => abortEverything())];
    return () => offs.forEach((off) => off());
  }, [applyServer, applyBootstrap]);

  useEffect(() => {
    store("actuator.theme", theme);
    setWindowTheme(theme === "system" ? null : theme);
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const sync = () => { const next = theme === "system" ? (mq.matches ? "dark" : "light") : theme; document.documentElement.dataset.theme = next; setResolvedTheme(next); };
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, [theme]);
  useEffect(() => store("actuator.sidebar", sidebarOpen ? "open" : "closed"), [sidebarOpen]);
  useEffect(() => store("actuator.inspector", inspectorOpen ? "open" : "closed"), [inspectorOpen]);
  useEffect(() => store("actuator.every-setting", everySetting ? "on" : "off"), [everySetting]);

  const refreshProjects = useCallback(() => { client.projects().then((r) => setProjects(r.projects)).catch(() => {}); }, [client]);
  const refreshAddons = useCallback(() => { client.addons().then((r) => setAddons(r.addons)).catch(() => {}); }, [client]);
  const refreshDoctor = useCallback((fresh = false) => { client.doctor(fresh).then(setDoctor).catch(() => {}); }, [client]);
  const refreshSettings = useCallback(() => { client.settings().then(setSettings, () => setSettings(null)); }, [client]);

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
      (o) => live && (setOptions(Array.isArray(o.options) ? o.options : null), setEnvironments(Array.isArray(o.environments) ? o.environments : null)),
      () => live && (setOptions(null), setEnvironments(null)),
    );
    refreshAddons();
    refreshDoctor();
    refreshSettings();
    return () => { live = false; };
  }, [client, refreshAddons, refreshDoctor, refreshSettings]);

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
                if (data.job) setJobs((prev) => upsert(prev, data.job as JobSummary));
                refreshProjects();
              } else if (ev.event === "job.removed" && typeof data.id === "string") {
                const id = data.id;
                setJobs((prev) => prev.filter((j) => j.id !== id));
                refreshProjects();
              } else if (ev.event === "project.renamed") refreshProjects();
              else if (ev.event === "addon.done") { refreshAddons(); refreshDoctor(true); }
              else if (ev.event === "addons.changed") refreshAddons();
              else if (ev.event === "models.changed") { setModelsChanged((n) => n + 1); refreshDoctor(); }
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
    return () => { active = false; ctrl.abort(); };
  }, [client, refreshProjects, refreshAddons, refreshDoctor]);

  const jobById = useMemo(() => new Map(jobs.map((j) => [j.id, j])), [jobs]);
  const placeJob = place.to === "run" ? jobById.get(place.jobId) ?? null : null;
  const selectedProject: string | null =
    place.to === "project" || place.to === "compare" || place.to === "examples" ? place.project : place.to === "setup" ? place.project : placeJob?.project ?? null;
  const modelRuns = useMemo(() => jobs.filter((j) => readRun(j).hasModel).sort((a, b) => (b.finished_at || b.created_at).localeCompare(a.finished_at || a.created_at)), [jobs]);
  const chatJob = place.to === "run" && place.stage === "chat" ? placeJob : place.to === "chat" ? (chatJobId ? jobById.get(chatJobId) ?? null : modelRuns[0] ?? null) : null;
  const focusRun = useMemo<JobSummary | null>(() => {
    if (placeJob) return placeJob;
    if (selectedProject && place.to !== "setup") { const runs = projectRuns(jobs, selectedProject); return runs[runs.length - 1] ?? null; }
    return null;
  }, [placeJob, selectedProject, place.to, jobs]);

  useEffect(() => {
    if (place.to === "run" && jobs.length > 0 && !jobById.has(place.jobId)) {
      setPlace(selectedProject ? { to: "project", project: selectedProject } : { to: "setup", project: null, kind: "train" });
    }
  }, [place, jobs.length, jobById, selectedProject]);

  const go = useCallback((next: Place) => { setPlace(next); setPaletteOpen(false); }, []);
  const openRun = useCallback((job: JobSummary) => { const r = readRun(job); go({ to: "run", jobId: job.id, stage: r.phase !== "ended" || !isRun(job) ? "training" : "results" }); }, [go]);
  const upsertJob = useCallback((job: JobSummary) => setJobs((prev) => upsert(prev, job)), []);
  const ask = useCallback((request: ConfirmRequest) => setConfirm(request), []);
  const say = useCallback((text: string, tone: "bad" | "neutral" = "bad") => setNotice({ text, tone }), []);
  const fail = useCallback((error: unknown, where: Where) => setNotice({ error, where }), []);

  useEffect(() => {
    if (!notice || "error" in notice) return;
    const t = setTimeout(() => setNotice(null), 8000);
    return () => clearTimeout(t);
  }, [notice]);

  const draftRef = useRef(draft);
  draftRef.current = draft;

  const startDraft = useCallback((next: SetupDraft) => {
    const apply = () => { setDraft(next); setPreview(null); setSubmitError(null); go({ to: "setup", project: next.project || null, kind: "train" }); };
    if (draftDirty(draftRef.current)) {
      ask({ title: "Start a new training run?", message: "The examples and settings typed for the run you were setting up will be discarded.", confirm: "Discard and Start New", danger: true, run: apply });
    } else apply();
  }, [ask, go]);

  const trainAgain = useCallback((job: JobSummary, change?: (d: SetupDraft) => SetupDraft) => {
    if (job.kind === "recipe" || job.kind === "pipeline") { go({ to: "setup", project: job.project ?? null, kind: "recipe", from: job.id }); return; }
    const next = draftFromJob(job, options);
    startDraft(change ? change(next) : next);
  }, [go, options, startDraft]);

  const removeRun = useCallback((job: JobSummary, what?: string) => {
    ask({
      title: `Remove ${job.project ? `${job.project} · ` : ""}${what ?? runName(job)}?`,
      message: `${removalWords(job, jobs, settings?.runs_folder.value ?? null)} This cannot be undone.`,
      confirm: "Remove",
      danger: true,
      run: () => {
        client.deleteJob(job.id).then(
          () => { setJobs((prev) => prev.filter((j) => j.id !== job.id && !belongsTo(j, job, prev))); refreshProjects(); },
          (err) => fail(err, { failed: isRun(job) ? "Can't remove this run" : "Can't remove it" }),
        );
      },
    });
  }, [ask, client, jobs, settings, refreshProjects, fail]);

  const requestAddon = useCallback((name: string) => setAddonSheet(name), []);
  const installEngine = useCallback(() => requestAddon("engine"), [requestAddon]);
  const openSettingInInspector = useCallback((name: string) => {
    if (place.to !== "setup" || place.kind !== "train") go({ to: "setup", project: draftRef.current.project || null, kind: "train" });
    setInspectorTab("settings");
    setInspectorFocus(name);
    setInspectorOpen(true);
  }, [go, place]);

  const usable = useMemo(() => addons.filter((a) => a.installed || a.ready === true).map((a) => (a.installed ? a.name : `${a.name}:ready`)).sort().join(","), [addons]);
  useEffect(() => { let live = true; client.models().then((m) => live && setCatalog(m), () => {}); return () => { live = false; }; }, [client, usable, modelsChanged]);
  useEffect(() => setSubmitError(null), [usable]);

  const request = useMemo(() => trainRequest(draft, options, catalog), [draft, options, catalog]);
  useEffect(() => {
    if (!request.body) { setPreview(null); setPreviewError(null); setPreviewLoading(false); return; }
    let live = true;
    setPreviewLoading(true);
    if (awaitsModel(request.body, options, catalog)) { setPreview(null); setPreviewError(null); return; }
    const t = setTimeout(() => {
      client.trainPreview(request.body!).then(
        (res) => live && (setPreview(res), setPreviewError(null), setPreviewLoading(false)),
        (err) => {
          if (!live) return;
          if (err instanceof ApiError && err.refusal) setPreview({ recipe: null, settings: null, split: null, command: null, estimate: null, refused: err.refusal, plan: null, compatibility: null });
          else { setPreview(null); setPreviewError(err instanceof ApiError && err.status === 0 ? "Actuator is not answering." : errorText(err)); }
          setPreviewLoading(false);
        },
      );
    }, 300);
    return () => { live = false; clearTimeout(t); };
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
    } catch (err) { setSubmitError(err); } finally { setSubmitting(false); }
  }, [client, go, refreshProjects, request, upsertJob]);

  const startFromFile = useCallback(async (file: File) => {
    say(`Sending ${file.name}…`, "neutral");
    try {
      const rec = await client.uploadFile(file);
      if (rec.kind === "image") { say("Drop a file of examples or documents to start a project from it."); return; }
      setNotice(null);
      const next = emptyDraft(rec.filename.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim());
      next.source = rec.kind === "document" ? { type: "documents", path: rec.path, name: rec.filename, size: rec.size_bytes } : { type: "file", path: rec.path, name: rec.filename, size: rec.size_bytes };
      startDraft(next);
    } catch (err) { fail(err, { failed: `Can't open ${file.name}` }); }
  }, [client, say, fail, startDraft]);

  useEffect(() => {
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types || []).includes("Files");
    const onEnter = (e: DragEvent) => hasFiles(e) && setDragging(true);
    const onOver = (e: DragEvent) => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = hasFiles(e) ? "copy" : "none"; };
    const onLeave = (e: DragEvent) => !e.relatedTarget && setDragging(false);
    const onDrop = (e: DragEvent) => { const taken = e.defaultPrevented; e.preventDefault(); setDragging(false); if (!taken && e.dataTransfer?.files?.[0]) void startFromFile(e.dataTransfer.files[0]); };
    window.addEventListener("dragenter", onEnter); window.addEventListener("dragover", onOver); window.addEventListener("dragleave", onLeave); window.addEventListener("drop", onDrop);
    return () => { window.removeEventListener("dragenter", onEnter); window.removeEventListener("dragover", onOver); window.removeEventListener("dragleave", onLeave); window.removeEventListener("drop", onDrop); };
  }, [startFromFile]);

  useEffect(() => onShellEvent("actuator:open-files", (payload) => {
    const files = (((payload as { paths?: unknown } | null)?.paths ?? []) as unknown[]).filter((p): p is string => typeof p === "string" && p.length > 0);
    if (!files.length) return;
    if (connection.mode === "remote") { say("This app is training on another computer, which cannot read files on this one. Drop the file on the window instead."); return; }
    const path = files[0], name = lastPart(path), suffix = (/\.[^.]+$/.exec(name)?.[0] ?? "").toLowerCase();
    if (IMAGE_SUFFIXES.includes(suffix)) { say("Drop a file of examples or documents to start a project from it."); return; }
    const next = emptyDraft(name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim());
    next.source = DOCUMENT_SUFFIXES.includes(suffix) ? { type: "documents", path, name, size: null } : { type: "file", path, name, size: null };
    startDraft(next);
    if (files.length > 1) say(`Started from ${name}. Open the other files one at a time.`, "neutral");
  }), [startDraft, connection.mode, say]);

  const placeReading = placeJob ? readRun(placeJob) : null;
  const stagesShown = (place.to === "setup" && place.kind === "train") || (place.to === "run" && placeJob !== null && isRun(placeJob));
  const stageEnabled = useCallback((stage: Stage): boolean => {
    if (place.to === "setup") return stage === "setup";
    if (!placeJob || !placeReading) return false;
    if (stage === "setup" || stage === "training") return true;
    if (stage === "results") return placeReading.phase === "ended";
    if (stage === "export") return placeReading.canExport || placeReading.hasHarnessArtifact;
    return placeReading.hasModel;
  }, [place.to, placeJob, placeReading]);
  const activeStage: Stage | null = place.to === "setup" ? "setup" : place.to === "run" ? place.stage : null;
  const goStage = useCallback((stage: Stage) => { if (place.to === "run") go({ ...place, stage }); }, [go, place]);

  const runningJob = jobs.find((j) => j.status === "running") ?? null;
  const stopTarget = placeJob && readRun(placeJob).canStop ? placeJob : runningJob && readRun(runningJob).canStop ? runningJob : null;
  const pauseTarget = placeJob && readRun(placeJob).canPause ? placeJob : runningJob && readRun(runningJob).canPause ? runningJob : null;
  const open = (j: JobSummary) => j.status !== "finished" && !readRun(j).cancelling;
  const cancelTarget = placeJob && placeJob.status !== "finished" ? (open(placeJob) ? placeJob : null) : jobs.find((j) => j.status === "running" && open(j)) ?? jobs.find((j) => j.status === "queued" && open(j)) ?? null;
  const focusReading = focusRun ? readRun(focusRun) : null;
  const jobTitle = (j: JobSummary) => `${j.project ? `${j.project} · ` : ""}${runName(j)}`;
  const projectRunCount = selectedProject ? projectRuns(jobs, selectedProject).length : 0;

  const newTraining = useCallback(() => startDraft(emptyDraft()), [startDraft]);
  const compare = useCallback(() => {
    if (!selectedProject) return;
    const runs = projectRuns(jobs, selectedProject).filter((j) => readRun(j).phase === "ended");
    go({ to: "compare", project: selectedProject, ids: runs.slice(-2).map((j) => j.id) });
  }, [go, jobs, selectedProject]);

  const stopKeep = useCallback((job: JobSummary) => {
    const stop = () => client.stopJob(job.id).then(upsertJob, (err) => fail(err, { failed: "Can't stop it" }));
    if (job.id === placeJob?.id) return void stop();
    const p = readRun(job).progress;
    const at = p?.step != null ? ` It is at step ${p.step}${p.total_steps != null ? ` of ${p.total_steps}` : ""}.` : "";
    ask({
      title: `Stop and keep ${jobTitle(job)}?`,
      message: pipelineSteps(job).length > 0
        ? `${jobTitle(job)} is not the run on screen. It stops when the step it is on ends; steps done by then are kept.`
        : `${jobTitle(job)} is not the run on screen.${at} It stops at the end of the step it is on and keeps what it learned.`,
      confirm: "Stop and Keep", cancel: "Keep Training", danger: true, run: () => void stop(),
    });
  }, [ask, client, fail, upsertJob, placeJob]);

  const cancelRun = useCallback((job: JobSummary) => {
    const queued = job.status === "queued";
    const elsewhere = job.id === placeJob?.id ? "" : `${jobTitle(job)} is not the run on screen. `;
    ask({
      title: `Cancel ${jobTitle(job)}?`,
      message: queued ? `${elsewhere}It has not started yet; it is taken off the queue.`
        : pipelineRoot(job, jobs) ? `${elsewhere}It stops now. Finished steps stay in its folder so Resume can carry on.${readRun(job).canStop ? " Stop and Keep keeps what is done so far instead." : ""}`
        : ["train", "recipe", "resume"].includes(job.kind) ? `${elsewhere}It stops now and no model is made from it. ${keptOnCancel(job)}${readRun(job).canStop ? " Stop and Keep keeps what it learned so far instead." : ""}`
        : job.kind === "convert" ? `${elsewhere}It stops now without saving its place.${readRun(job).canPause ? " Pause saves its place first." : ""}`
        : `${elsewhere}It stops now and nothing it has made is kept.`,
      confirm: queued ? "Cancel It" : "Cancel Now", cancel: queued ? "Keep It Queued" : "Keep Running", danger: true,
      run: () => { client.cancelJob(job.id).then(upsertJob, (err) => fail(err, { failed: "Can't cancel it" })); },
    });
  }, [ask, client, fail, upsertJob, placeJob, jobs]);

  const pauseRun = useCallback((job: JobSummary) => {
    const pause = () => client.stopJob(job.id).then(upsertJob, (err) => fail(err, { failed: "Can't pause it" }));
    if (job.id === placeJob?.id) return void pause();
    ask({ title: `Pause ${jobTitle(job)}?`, message: `${jobTitle(job)} is not the run on screen. It finishes the step it is on, saves its place and stops.`, confirm: "Pause", cancel: "Keep Running", run: () => void pause() });
  }, [ask, client, fail, upsertJob, placeJob]);

  const resume = useCallback((job: JobSummary) => {
    if (job.kind === "convert") {
      client.resumeJob(job.id).then((again) => { upsertJob(again); go({ to: "run", jobId: again.id, stage: "training" }); }, (err) => fail(err, { failed: "Can't resume it" }));
      return;
    }
    const exportAnyway = pipelineRoot(job, jobs)?.request?.export_anyway === true;
    client.createJob({ kind: "resume", job: job.id, project: job.project, ...(exportAnyway ? { export_anyway: true } : {}) }).then(
      (created) => { upsertJob(created); go({ to: "run", jobId: created.id, stage: "training" }); },
      (err) => fail(err, "start"),
    );
  }, [client, go, fail, upsertJob, jobs]);

  const here = filesHere(connection.mode);
  const commands: Command[] = useMemo(() => [
    { id: "new_project", label: "New Training Run", group: "File", key: `${MOD}N`, enabled: true, run: newTraining },
    { id: "command_palette", label: "Find…", group: "File", key: `${MOD}K`, enabled: true, run: () => setPaletteOpen((v) => !v) },
    { id: "shrink_model", label: "Shrink a Model…", group: "File", enabled: true, run: () => go({ to: "setup", project: selectedProject ?? null, kind: "compress" }) },
    { id: "run_recipe", label: "Build a Pipeline…", group: "File", enabled: true, run: () => go({ to: "setup", project: selectedProject ?? null, kind: "recipe" }) },
    { id: "convert", label: `${CONVERT_TITLE}…`, group: "File", enabled: true, run: () => go({ to: "setup", project: selectedProject ?? null, kind: "convert" }) },
    { id: "project.new_run", label: selectedProject ? `New Training Run in ${selectedProject}` : "New Training Run in Project", group: "Project", enabled: Boolean(selectedProject), run: () => selectedProject && startDraft(emptyDraft(selectedProject)) },
    { id: "project.train_again", label: "Train Again", group: "Project", enabled: Boolean(focusRun && canTrainAgain(focusRun, jobs) && focusReading?.phase === "ended"), run: () => focusRun && trainAgain(focusRun) },
    { id: "project.compare", label: "Compare Runs", group: "Project", key: `${MOD}D`, enabled: projectRunCount >= 2, run: compare },
    { id: "project.reveal", label: here ? REVEAL_LABEL : "Copy Folder Path", group: "Project", enabled: Boolean(focusRun), run: () => focusRun && revealOrCopy(focusRun.report, here, say) },
    { id: "run.train", label: primary?.label || "Start Training", group: "Run", key: `${MOD}↵`, enabled: Boolean(primary && !primary.blocked && place.to === "setup"), run: () => primary?.run() },
    { id: "run.stop_keep", label: "Stop and Keep", group: "Run", detail: stopTarget && stopTarget !== placeJob ? jobTitle(stopTarget) : undefined, enabled: Boolean(stopTarget), run: () => stopTarget && stopKeep(stopTarget) },
    { id: "run.pause", label: "Pause", group: "Run", detail: pauseTarget && pauseTarget !== placeJob ? jobTitle(pauseTarget) : undefined, enabled: Boolean(pauseTarget), run: () => pauseTarget && pauseRun(pauseTarget) },
    { id: "run.cancel", label: "Cancel Training…", group: "Run", key: `${MOD}.`, detail: cancelTarget && cancelTarget !== placeJob ? jobTitle(cancelTarget) : undefined, enabled: Boolean(cancelTarget), run: () => cancelTarget && cancelRun(cancelTarget) },
    { id: "run.resume", label: "Resume", group: "Run", enabled: Boolean(focusReading?.canResume), run: () => focusRun && resume(focusRun) },
    { id: "run.export", label: "Export…", group: "Run", enabled: Boolean(focusReading?.canExport || focusReading?.hasHarnessArtifact), run: () => { if (!focusRun) return; setExportFocus(null); go({ to: "run", jobId: focusRun.id, stage: "export" }); } },
    { id: "run.push", label: "Push to Hugging Face…", group: "Run", enabled: Boolean(focusReading?.canExport), run: () => { if (!focusRun) return; setExportFocus("push"); go({ to: "run", jobId: focusRun.id, stage: "export" }); } },
    ...STAGES.map((s, i) => ({ id: s.menu, label: s.label, group: "Go", key: `${MOD}${i + 1}`, enabled: stagesShown && stageEnabled(s.id) && place.to === "run", run: () => goStage(s.id) })),
    { id: "open_chat", label: "Chat", group: "Go", enabled: true, run: () => go({ to: "chat" }) },
    { id: "show_models", label: "Starting Models", group: "Go", enabled: true, run: () => go({ to: "library", page: "models" }) },
    { id: "show_addons", label: "Add-ons", group: "Go", enabled: true, run: () => go({ to: "library", page: "addons" }) },
    { id: "show_server", label: "This Computer", group: "Go", enabled: true, run: () => go({ to: "library", page: "computer" }) },
    { id: "show_settings", label: "Settings", group: "Go", key: `${MOD},`, enabled: true, run: () => go({ to: "library", page: "settings" }) },
    { id: "toggle_sidebar", label: sidebarOpen ? "Hide Sidebar" : "Show Sidebar", group: "View", key: `${MOD}B`, enabled: true, run: () => setSidebarOpen((v) => !v) },
    { id: "toggle_inspector", label: inspectorOpen ? "Hide Inspector" : "Show Inspector", group: "View", key: `${ALT}${MOD}0`, enabled: true, run: () => setInspectorOpen((v) => !v) },
    { id: "view.every_setting", label: everySetting ? "Hide Every Setting" : "Show Every Setting", group: "View", key: `${ALT}${MOD}E`, enabled: true, run: () => setEverySetting((v) => !v) },
    { id: "toggle_theme", label: resolvedTheme === "dark" ? "Use Light Appearance" : "Use Dark Appearance", group: "View", enabled: true, run: () => setTheme(resolvedTheme === "dark" ? "light" : "dark") },
  ], [
    newTraining, go, selectedProject, startDraft, focusRun, focusReading, jobs, trainAgain, projectRunCount, compare,
    here, say, primary, place.to, stopTarget, placeJob, stopKeep, pauseTarget, pauseRun, cancelTarget, cancelRun,
    resume, stagesShown, stageEnabled, goStage, sidebarOpen, inspectorOpen, everySetting, resolvedTheme,
  ]);

  const commandsRef = useRef(commands);
  commandsRef.current = commands;
  const frontJobId = place.to === "run" ? place.jobId : null;
  const menuActions = commands.filter((c) => c.enabled && (c.id.startsWith("project.") || c.id.startsWith("run.")) && (c.id !== "project.reveal" || here)).map((c) => c.id).join(",");
  useEffect(() => { if (canInvoke()) void invoke("set_run_in_front", { job_id: frontJobId, actions: menuActions ? menuActions.split(",") : [] }).catch(() => {}); }, [frontJobId, menuActions]);
  const fire = useCallback((id: string) => { const cmd = commandsRef.current.find((c) => c.id === id); if (cmd?.enabled) cmd.run(); }, []);
  useEffect(() => onShellEvent("actuator:menu", (detail) => { const id = (detail as { id?: unknown } | null)?.id; if (typeof id === "string") fire(id); }), [fire]);

  useEffect(() => {
    if (!canInvoke()) return;
    let live = true;
    invoke<ServerInfo>("get_server_info").then((info) => {
      if (!live || !info) return;
      if (info.bootstrap) applyBootstrap(info.bootstrap);
      else if (info.error) applyBootstrap({ stage: "error", message: info.error, error: info.error, log_tail: null });
      if (info.ready) applyServer(info);
    }, () => {});
    return () => { live = false; };
  }, [applyServer, applyBootstrap]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing) return;
      const id = keyCommand(e);
      if (!id || (isDesktop && id !== "run.train") || (editable(e.target) && id !== "run.train")) return;
      e.preventDefault();
      fire(id);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fire]);

  const paletteItems: PaletteItem[] = useMemo(() => {
    const items: PaletteItem[] = commands.filter((c) => c.enabled && c.id !== "command_palette").map((c) => ({ id: `cmd:${c.id}`, group: "Commands", label: c.label, detail: c.detail ?? c.group, key: c.key, run: c.run }));
    for (const p of projects) items.push({ id: `project:${p.name}`, group: "Projects", label: p.name, detail: plural(projectRuns(jobs, p.name).length, "run"), run: () => go({ to: "project", project: p.name }) });
    for (const j of jobs) if (j.project && isRun(j)) items.push({ id: `run:${j.id}`, group: "Runs", label: `${j.project} · ${runName(j)}`, detail: readRun(j).headline, run: () => openRun(j) });
    for (const o of options || []) if (isSetting(o)) items.push({ id: `setting:${o.name}`, group: "Settings", label: optionLabel(o), detail: everySetting ? o.flag : groupTitle(o.group), keywords: o.flag, run: () => openSettingInInspector(o.name) });
    return items;
  }, [commands, projects, jobs, options, everySetting, go, openRun, openSettingInInspector]);

  const appValue: AppValue = {
    client, connected, jobs, projects, doctor, catalog, recipes, addons, usable, options, environments, everySetting,
    go, openRun, upsertJob, ask, requestAddon, installEngine, startDraft, trainAgain, removeRun, openSettingInInspector,
    refreshAddons, refreshDoctor, settings, refreshSettings, setPrimary, say, fail,
  };

  const onChat = place.to === "chat" || (place.to === "run" && place.stage === "chat");
  const sheetAddon = addonSheet ? addons.find((a) => a.name === addonSheet) ?? null : null;
  const changed = changedCount(draft, options);

  const crumb = place.to === "setup"
    ? { title: place.kind === "train" ? draft.project.trim() || place.project || "New Training Run" : place.project || (place.kind === "compress" ? "Shrink a Model" : place.kind === "recipe" ? "Build a Pipeline" : "New Run"), sub: place.kind === "train" ? "Setup" : null, project: place.project }
    : place.to === "run" && placeJob ? { title: placeJob.project || runName(placeJob), sub: placeJob.project ? runName(placeJob) : null, project: placeJob.project ?? null }
    : place.to === "project" ? { title: place.project, sub: null, project: null }
    : place.to === "compare" ? { title: place.project, sub: "Compare", project: place.project }
    : place.to === "examples" ? { title: place.project, sub: "Examples", project: place.project } : null;

  const bootLog = bootstrap?.log_tail ? (Array.isArray(bootstrap.log_tail) ? bootstrap.log_tail : bootstrap.log_tail.split(/\r?\n/)).filter((l) => l.trim()).slice(-6).join("\n") : "";

  return (
    <AppContext.Provider value={appValue}>
      <div className={`app ${sidebarOpen ? "" : "is-sidebar-hidden"} ${inspectorOpen ? "is-inspector-open" : ""}`}>
        {sidebarOpen && (
          <Sidebar
            place={place} project={selectedProject} connection={connection} connected={connected} theme={resolvedTheme}
            onToggleTheme={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")} onHide={() => setSidebarOpen(false)} onOpenPalette={() => setPaletteOpen(true)}
            onNewTraining={() => go({ to: "setup", project: draft.project || null, kind: "train" })} onOpenChat={() => go({ to: "chat" })}
            onShrink={() => go({ to: "setup", project: null, kind: "compress" })} onBuildPipeline={() => go({ to: "setup", project: null, kind: "recipe" })}
            onNewRunIn={(p) => startDraft(emptyDraft(p))}
            onRename={async (from, to) => {
              try {
                await client.renameProject(from, to);
                refreshProjects();
                const r = await client.jobs();
                setJobs(r.jobs);
                if ((place.to === "project" || place.to === "examples" || place.to === "compare") && place.project === from) setPlace({ ...place, project: to });
              } catch (err) { fail(err, { failed: "Can't rename the project" }); }
            }}
          />
        )}

        <div className="main">
          <header className="toolbar" data-tauri-drag-region="deep">
            <div className="tb-lead">
              {!sidebarOpen && <button type="button" className="icon-btn" title={`Show Sidebar (${MOD}B)`} aria-label="Show Sidebar" onClick={() => setSidebarOpen(true)}><IconSidebar size={16} /></button>}
              {onChat ? <div id="stage-toolbar-slot" className="tb-slot" /> : crumb && (
                <button type="button" className="crumb" disabled={!crumb.project} onClick={() => crumb.project && go({ to: "project", project: crumb.project })} title={crumb.project ? `Open ${crumb.project}` : undefined}>
                  <span className="truncate">{crumb.title}</span>{crumb.sub && <span className="crumb-sub">{crumb.sub}</span>}
                </button>
              )}
            </div>
            <div className="tb-center">
              {stagesShown && (
                <nav className="stage-tabs" aria-label="Run">
                  {STAGES.map((s, i) => (
                    <button key={s.id} type="button" className={`stage-tab ${activeStage === s.id ? "is-active" : ""}`} aria-current={activeStage === s.id ? "page" : undefined} disabled={!stageEnabled(s.id)} title={`${s.label} (${MOD}${i + 1})`} onClick={() => goStage(s.id)}>
                      {s.id === "training" && placeJob && pipelineRoot(placeJob, jobs) ? "Steps" : s.id === "training" && placeJob && isShrinkJob(placeJob, jobs) ? "Checking" : s.label}
                    </button>
                  ))}
                </nav>
              )}
            </div>
            <div className="tb-trail">
              {onChat && <div id="stage-toolbar-trailing-slot" className="tb-slot" />}
              <button type="button" className={`pill ${inspectorOpen ? "is-active" : ""}`} aria-pressed={inspectorOpen} aria-label="Inspector" title={`${inspectorOpen ? "Hide" : "Show"} Inspector (${ALT}${MOD}0)`} onClick={() => setInspectorOpen((v) => !v)}>
                <IconInspector size={15} /><span className="pill-label">Inspector</span>
                {place.to === "setup" && place.kind === "train" && changed > 0 && <span className="pill-count">{changed}</span>}
              </button>
              {primary && (
                <button type="button" className="pill-primary" disabled={Boolean(primary.blocked)} title={primary.blocked || (place.to === "setup" ? `${primary.label} (${MOD}↵)` : primary.label)} onClick={() => primary.run()}>
                  {primary.label}
                </button>
              )}
            </div>
          </header>

          {bootstrap && (
            <div className={`bootstrap ${bootstrap.error ? "is-error" : ""}`} role="status">
              <div className="bootstrap-row">
                <div className="bootstrap-text">
                  {bootstrap.error || bootstrap.stage === "error" ? (<><strong>Actuator could not start</strong><span>{stripPaths(bootstrap.error || bootstrap.message || "")}</span></>) : (<><strong>{BOOT_PHASES[bootstrap.stage ?? ""] ?? "Starting"}</strong>{bootstrap.message && <span>{stripPaths(bootstrap.message)}</span>}</>)}
                </div>
                {(bootstrap.error || bootstrap.stage === "error") && canInvoke() && (
                  <div className="bootstrap-actions">
                    <button type="button" className="btn btn-sm" onClick={() => invoke<string>("get_diagnostics").then((t) => navigator.clipboard.writeText(String(t)).then(() => say("Diagnostics copied.", "neutral")), (e) => say(errorText(e)))}>Copy Diagnostics</button>
                    <button type="button" className="btn btn-sm btn-primary" onClick={() => invoke("restart_backend").catch((e) => say(errorText(e)))}>Try Again</button>
                  </div>
                )}
              </div>
              {bootLog && <pre className="log bootstrap-log">{bootLog}</pre>}
            </div>
          )}
          {!bootstrap && !connected && <div className="banner banner-bad banner-strip" role="status">Actuator is not answering. The app keeps trying; runs already started go on.</div>}
          {!bootstrap && connected && settings && (settings.runs_folder.missing || settings.models_folder.missing) && (
            <div className="banner banner-warn banner-strip" role="status">
              {settings.runs_folder.missing ? `The folder your projects are kept in, ${settings.runs_folder.saved}, is not there, so ${settings.runs_folder.value} is used for now.` : `The folder downloaded models are kept in, ${settings.models_folder.saved}, is not there, so models are downloaded to ${settings.models_folder.value} for now.`}{" "}
              Connect its drive, then restart Actuator from <button type="button" className="link" onClick={() => go({ to: "library", page: "settings" })}>Settings</button>.
            </div>
          )}

          <div className="body">
            <main className={`canvas ${onChat ? "is-chat" : ""}`}>
              {place.to === "setup" && place.kind === "train" && (
                <SetupView draft={draft} setDraft={setDraft} preview={preview} previewError={previewError} previewLoading={previewLoading} missing={request.missing} submitting={submitting} submitError={submitError} onStart={startTraining} onOpenInspector={(tab) => { setInspectorTab(tab); setInspectorOpen(true); }} onRecheck={() => setRecheck((n) => n + 1)} />
              )}
              {place.to === "setup" && place.kind === "convert" && <ConvertSetupView key="convert" project={place.project} />}
              {place.to === "setup" && (place.kind === "recipe" || place.kind === "compress") && (
                <PipelineBuilderView
                  key={`${place.kind}-${place.from ?? ""}-${place.recipe ?? ""}-${place.sourceText ? "custom" : "std"}`}
                  project={place.project} from={place.from ?? null} recipe={place.recipe ?? null}
                  initialYaml={place.sourceText ?? null} shrinkStarter={place.kind === "compress"}
                />
              )}
              {place.to === "setup" && place.kind !== "train" && place.kind !== "convert" && place.kind !== "compress" && place.kind !== "recipe" && (
                <KindSetupView key={`${place.kind}-${place.from ?? ""}-${place.recipe ?? ""}`} kind={place.kind} project={place.project} from={place.from ?? null} />
              )}
              {place.to === "run" && placeJob && place.stage === "setup" && (isShrinkJob(placeJob, jobs) ? <ShrinkSetup job={placeJob} /> : <RunPlan job={placeJob} />)}
              {place.to === "run" && placeJob && place.stage === "training" && (
                <TrainingView key={placeJob.id} job={placeJob} onStopKeep={() => stopKeep(placeJob)} onPause={() => pauseRun(placeJob)} onCancel={() => cancelRun(placeJob)} onResume={() => resume(placeJob)} />
              )}
              {place.to === "run" && placeJob && place.stage === "results" && placeJob.kind === "convert" && <ConvertResultsView key={placeJob.id} job={placeJob} onResume={() => resume(placeJob)} />}
              {place.to === "run" && placeJob && place.stage === "results" && placeJob.kind !== "convert" && isShrinkJob(placeJob, jobs) && <ShrinkResult key={placeJob.id} job={placeJob} onResume={() => resume(placeJob)} />}
              {place.to === "run" && placeJob && place.stage === "results" && placeJob.kind !== "convert" && !isShrinkJob(placeJob, jobs) && (
                <ResultsView key={placeJob.id} job={placeJob} onResume={() => resume(placeJob)} onAskBoth={(prompt) => { setPrefillChat(prompt); go({ to: "run", jobId: placeJob.id, stage: "chat" }); }} />
              )}
              {onChat && (
                <ChatView
                  client={client} job={chatJob} runNumber={chatJob ? runNumber(chatJob) : null} finishedRuns={modelRuns}
                  onSelectJob={(target) => (place.to === "run" ? go({ to: "run", jobId: target.id, stage: "chat" }) : setChatJobId(target.id))}
                  prefillPrompt={prefillChat} onConsumePrefill={() => setPrefillChat(null)} onInstallEngine={installEngine}
                  engineInstalled={(() => { const e = addons.find((a) => a.name === "engine"); return e ? e.installed || e.ready === true : undefined; })()}
                />
              )}
              {place.to === "run" && placeJob && place.stage === "export" && <ExportView key={placeJob.id} job={placeJob} focus={exportFocus} onFocused={() => setExportFocus(null)} />}
              {place.to === "run" && !placeJob && <div className="empty-state">This run is no longer listed.</div>}
              {place.to === "project" && <ProjectView key={place.project} project={place.project} />}
              {place.to === "compare" && <CompareView project={place.project} ids={place.ids} onChangeIds={(ids) => go({ to: "compare", project: place.project, ids })} />}
              {place.to === "examples" && <ExamplesView key={place.project} project={place.project} />}
              {place.to === "library" && place.page === "models" && (
                <ModelsView onUseModel={(id) => { const next = { ...draftRef.current, values: { ...draftRef.current.values, model: id } }; setDraft(next); go({ to: "setup", project: next.project || null, kind: "train" }); }} />
              )}
              {place.to === "library" && place.page === "addons" && <AddonsView />}
              {place.to === "library" && place.page === "computer" && <ComputerView connection={connection} onChangeConnection={(next) => { saveConnection(next); setConnection(next); }} />}
              {place.to === "library" && place.page === "settings" && <SettingsView everySetting={everySetting} onEverySetting={setEverySetting} remote={connection.mode === "remote"} />}
            </main>
          </div>

          {inspectorOpen && (
            <Inspector tab={inspectorTab} onTab={setInspectorTab} focus={inspectorFocus} onFocused={() => setInspectorFocus(null)} chat={onChat} draft={place.to === "setup" && place.kind === "train" ? draft : null} setDraft={setDraft} preview={preview} job={placeJob} onClose={() => setInspectorOpen(false)} />
          )}
        </div>

        {dragging && <div className="drop-overlay" aria-hidden="true"><div className="drop-card">Drop to start a project from this file</div></div>}
        {notice && (
          <div className={`toast ${"error" in notice ? "is-failure" : notice.tone === "bad" ? "is-bad" : ""}`} role="status">
            {"error" in notice ? <Failure error={notice.error} where={notice.where} /> : <span>{notice.text}</span>}
            <button type="button" className="link" onClick={() => setNotice(null)}>Dismiss</button>
          </div>
        )}
        <CommandPalette open={paletteOpen} items={paletteItems} onClose={() => setPaletteOpen(false)} />
        {confirm && <Confirm request={confirm} onClose={() => setConfirm(null)} />}
        {addonSheet && sheetAddon && <AddonSheet addon={sheetAddon} onClose={() => setAddonSheet(null)} onReady={() => setAddonSheet(null)} onRemote={() => { setAddonSheet(null); go({ to: "library", page: "computer" }); }} />}
      </div>
    </AppContext.Provider>
  );
}
