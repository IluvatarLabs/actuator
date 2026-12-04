import { useState } from "react";
import type {
  ActiveSurface,
  AddonInfo,
  DoctorReport,
  JobDocuments,
  JobSummary,
  LibraryPage,
  LiveRunProgress,
  ProjectSummary,
  ServerConnection,
  ThemePreference,
} from "../types";
import { OUTCOME_META } from "../strings";
import { resolveEffectiveOutcome } from "../utils/verdict";
import {
  ActuatorMark,
  IconChat,
  IconChevronRight,
  IconCube,
  IconEdit,
  IconMoon,
  IconPlus,
  IconPuzzle,
  IconSearch,
  IconServer,
  IconSun,
} from "./Icons";

interface SidebarProps {
  projects: ProjectSummary[];
  jobsById: Record<string, JobSummary>;
  docsByJobId: Record<string, JobDocuments>;
  liveProgress: LiveRunProgress | null;
  surface: ActiveSurface;
  connection: ServerConnection;
  connected: boolean;
  doctor: DoctorReport | null;
  runningJob: JobSummary | null;
  addons: AddonInfo[];
  theme: ThemePreference;
  onToggleTheme: () => void;
  onOpenChat: () => void;
  onNewProject: () => void;
  onOpenPalette: () => void;
  onJumpToRunning: (job: JobSummary) => void;
  onSelectProjectOverview: (project: string) => void;
  onSelectRun: (project: string, jobId: string) => void;
  onSelectLibrary: (page: LibraryPage) => void;
  onRenameProject: (name: string, nextName: string) => Promise<void>;
}

function toneClass(tone: "good" | "warn" | "bad" | "neutral"): string {
  if (tone === "good") return "tone-good";
  if (tone === "warn") return "tone-warn";
  if (tone === "bad") return "tone-bad";
  return "";
}

function dotClass(tone: "good" | "warn" | "bad" | "neutral"): string {
  if (tone === "good") return "dot-good";
  if (tone === "warn") return "dot-warn";
  if (tone === "bad") return "dot-bad";
  return "dot-neutral";
}

export function Sidebar({
  projects,
  jobsById,
  docsByJobId,
  liveProgress,
  surface,
  connection,
  connected,
  doctor,
  runningJob,
  addons,
  theme,
  onToggleTheme,
  onOpenChat,
  onNewProject,
  onOpenPalette,
  onJumpToRunning,
  onSelectProjectOverview,
  onSelectRun,
  onSelectLibrary,
  onRenameProject,
}: SidebarProps) {
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const installedCount = addons.filter((a) => a.installed).length;

  const commitRename = async (oldName: string) => {
    const trimmed = renameDraft.trim();
    setRenaming(null);
    if (!trimmed || trimmed === oldName) return;
    await onRenameProject(oldName, trimmed);
  };

  const gpu = doctor && Array.isArray(doctor.gpus) && doctor.gpus.length > 0 ? doctor.gpus[0] : null;
  const hwLabel = gpu?.name
    ? gpu.name
    : doctor?.device === "mps"
      ? "Apple Silicon"
      : doctor?.device
        ? doctor.device.toUpperCase()
        : connection.mode === "remote"
          ? "Remote GPU"
          : "Local Machine";
  const hwMem =
    gpu?.memory_gib != null
      ? `${Math.round(gpu.memory_gib)} GB`
      : doctor?.host_memory_gib != null
        ? `${Math.round(doctor.host_memory_gib)} GB`
        : null;

  const trainingEngines = doctor?.engines
    ? Object.entries(doctor.engines).filter(([name]) => name !== "vllm")
    : [];
  const availableEngines = trainingEngines
    .filter(([, reason]) => reason === null)
    .map(([name]) => name);
  const noEngineInstalled = trainingEngines.length > 0 && availableEngines.length === 0;

  // Real disk usage telemetry from /v0/doctor (hide bar completely when unavailable)
  const primaryDisk = doctor?.disk?.[0] || null;
  const diskUsedPct =
    primaryDisk && primaryDisk.total_gib > 0
      ? Math.min(
          100,
          Math.max(0, Math.round(((primaryDisk.total_gib - primaryDisk.free_gib) / primaryDisk.total_gib) * 100)),
        )
      : null;

  const isChatSelected =
    surface.kind === "project" && !surface.overview && !surface.compare && surface.stage === "chat";
  const isSetupSelected =
    surface.kind === "project" &&
    !surface.overview &&
    !surface.compare &&
    !surface.jobId &&
    surface.stage === "setup";

  const activeRunProgress =
    runningJob && liveProgress && liveProgress.jobId === runningJob.id ? liveProgress : null;
  const activeRunPct =
    activeRunProgress?.progress != null ? Math.round(activeRunProgress.progress * 100) : null;

  return (
    <aside className="sidebar-wrap" aria-label="Workspace navigation">
      <div className="sidebar-glass">
        {/* Single native drag mechanism via data-tauri-drag-region */}
        <div className="sidebar-traffic-bar" data-tauri-drag-region="" />
        <div className="sidebar-top" data-tauri-drag-region="">
          <div className="brand-lockup" data-tauri-drag-region="">
            <span className="brand-mark">
              <ActuatorMark size={17} />
            </span>
            <span className="brand-name">Actuator</span>
          </div>
          <div className="sidebar-top-actions">
            <button
              type="button"
              className="icon-btn"
              title="Quick Search (⌘K)"
              aria-label="Open command palette"
              onClick={onOpenPalette}
            >
              <IconSearch size={14} />
            </button>
            <button
              type="button"
              className="icon-btn"
              title="Toggle Light / Dark appearance"
              aria-label="Toggle Light / Dark appearance"
              onClick={onToggleTheme}
            >
              {theme === "dark" ? <IconSun size={14} /> : <IconMoon size={14} />}
            </button>
          </div>
        </div>

        {/* First-Class Destinations */}
        <div className="sidebar-top-nav">
          <div className="sb-nav-group">
            <button
              type="button"
              className={`sb-row ${isChatSelected ? "is-active" : ""}`}
              onClick={onOpenChat}
            >
              <IconChat size={15} />
              <span>Chat</span>
              <span className="sb-row-right">⌘4</span>
            </button>
            <button
              type="button"
              className={`sb-row ${isSetupSelected ? "is-active" : ""}`}
              onClick={onNewProject}
            >
              <IconPlus size={15} />
              <span>New Training Run</span>
              <span className="sb-row-right">⌘N</span>
            </button>
          </div>
        </div>

        {/* Scrollable Projects Tree */}
        <div className="sidebar-scroll">
          <div>
            <div className="sidebar-heading-row">
              <span className="sidebar-heading">Projects</span>
              <span className="sb-row-right">{projects.length}</span>
            </div>
            {projects.length === 0 ? (
              <div className="sidebar-empty">
                Drop examples or try the sample dataset to create your first project.
              </div>
            ) : (
              <ul className="nav-list">
                {projects.map((proj) => {
                  const isProjectActive =
                    surface.kind === "project" && surface.project === proj.name;
                  const isOverviewActive = isProjectActive && Boolean(surface.overview);
                  const isOpen = expanded[proj.name] ?? isProjectActive;
                  const latestJob = jobsById[proj.latest_job_id];
                  const latestDocs = latestJob ? docsByJobId[latestJob.id] : null;
                  const latestReceipt = latestDocs?.receipt || null;
                  const effectiveKey =
                    proj.latest_verified === false
                      ? "unverified"
                      : resolveEffectiveOutcome(latestJob, latestReceipt, latestDocs) ||
                        proj.latest_outcome ||
                        null;
                  const outcome = effectiveKey ? OUTCOME_META[effectiveKey] : null;
                  const trainingJobIds = (proj.job_ids || []).filter((jid) => {
                    const j = jobsById[jid];
                    return (
                      j &&
                      ["train", "recipe", "resume", "search", "merge", "abliterate"].includes(j.kind)
                    );
                  });
                  const displayIds =
                    trainingJobIds.length > 0 ? trainingJobIds : proj.job_ids || [];

                  return (
                    <li key={proj.name}>
                      {renaming === proj.name ? (
                        <form
                          onSubmit={(e) => {
                            e.preventDefault();
                            void commitRename(proj.name);
                          }}
                        >
                          <input
                            className="input input-sm"
                            value={renameDraft}
                            autoFocus
                            onChange={(e) => setRenameDraft(e.target.value)}
                            onBlur={() => void commitRename(proj.name)}
                            onKeyDown={(e) => {
                              if (e.key === "Escape") setRenaming(null);
                            }}
                          />
                        </form>
                      ) : (
                        <div className={`nav-row ${isOverviewActive ? "is-active" : ""}`}>
                          <button
                            type="button"
                            className={`disclosure-caret ${isOpen ? "is-open" : ""}`}
                            aria-label={`${isOpen ? "Collapse" : "Expand"} ${proj.name}`}
                            aria-expanded={isOpen}
                            onClick={(e) => {
                              e.stopPropagation();
                              setExpanded((prev) => ({ ...prev, [proj.name]: !isOpen }));
                            }}
                          >
                            <IconChevronRight size={11} />
                          </button>
                          <button
                            type="button"
                            className="nav-row-btn"
                            onClick={() => {
                              setExpanded((prev) => ({ ...prev, [proj.name]: true }));
                              onSelectProjectOverview(proj.name);
                            }}
                          >
                            <span
                              className={`dot ${
                                proj.active
                                  ? "dot-live dot-pulse"
                                  : outcome
                                    ? dotClass(outcome.tone)
                                    : "dot-neutral"
                              }`}
                            />
                            <span className="nav-row-title">{proj.name}</span>
                            {proj.active ? (
                              <span className="nav-row-badge tone-live">Live</span>
                            ) : outcome ? (
                              <span className={`nav-row-badge ${toneClass(outcome.tone)}`}>
                                {outcome.short}
                              </span>
                            ) : null}
                          </button>
                          <button
                            type="button"
                            className="icon-btn-subtle nav-row-edit"
                            title="Rename project"
                            aria-label={`Rename ${proj.name}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              setRenaming(proj.name);
                              setRenameDraft(proj.name);
                            }}
                          >
                            <IconEdit size={12} />
                          </button>
                        </div>
                      )}

                      {isOpen && (
                        <div className="project-children">
                          {displayIds.slice(0, 6).map((jid, idx) => {
                            const job = jobsById[jid];
                            if (!job) return null;
                            const runNum = displayIds.length - idx;
                            const activeJob =
                              isProjectActive &&
                              !surface.overview &&
                              !surface.compare &&
                              surface.stage !== "chat" &&
                              surface.jobId === jid;
                            const childDocs = docsByJobId[jid] || null;
                            const receipt = childDocs?.receipt;
                            const effKey = resolveEffectiveOutcome(job, receipt, childDocs);
                            const jobOutcome = effKey ? OUTCOME_META[effKey] : null;
                            return (
                              <button
                                key={jid}
                                type="button"
                                className={`child-row ${activeJob ? "is-active" : ""}`}
                                onClick={() => onSelectRun(proj.name, jid)}
                              >
                                <span
                                  className={`dot ${
                                    job.status === "running"
                                      ? "dot-live dot-pulse"
                                      : job.status === "queued"
                                        ? "dot-warn"
                                        : jobOutcome
                                          ? dotClass(jobOutcome.tone)
                                          : (job.exit_code ?? 0) !== 0
                                            ? "dot-bad"
                                            : "dot-neutral"
                                  }`}
                                />
                                <span className="child-label">Run {runNum}</span>
                                <span
                                  className={`child-meta ${
                                    jobOutcome ? toneClass(jobOutcome.tone) : ""
                                  }`}
                                >
                                  {job.status === "finished"
                                    ? jobOutcome?.short ||
                                      (job.exit_code === 0 ? "Finished" : "Failed")
                                    : job.status === "running"
                                      ? activeRunProgress && activeRunProgress.jobId === jid && activeRunPct !== null
                                        ? `${activeRunPct}%`
                                        : "Live"
                                      : "Queued"}
                                </span>
                              </button>
                            );
                          })}
                          {Array.isArray(proj.examples) && proj.examples.length > 0 && (
                            <div
                              className="project-examples-note"
                              title={proj.examples.map((e) => e.name).join(", ")}
                            >
                              {proj.examples[0].name}
                            </div>
                          )}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>

        {/* Pinned Library Section (stays reachable even with many projects) */}
        <div className="sidebar-library-foot">
          <div className="sidebar-heading-row">
            <span className="sidebar-heading">Library</span>
          </div>
          <div className="sb-nav-group">
            <button
              type="button"
              className={`sb-row is-muted ${
                surface.kind === "library" && surface.page === "models" ? "is-active" : ""
              }`}
              onClick={() => onSelectLibrary("models")}
            >
              <IconCube size={14} />
              <span>Starting Models</span>
            </button>
            <button
              type="button"
              className={`sb-row is-muted ${
                surface.kind === "library" && surface.page === "addons" ? "is-active" : ""
              }`}
              onClick={() => onSelectLibrary("addons")}
            >
              <IconPuzzle size={14} />
              <span>Add-ons</span>
              <span className="sb-row-right">
                {installedCount}/{addons.length}
              </span>
            </button>
            <button
              type="button"
              className={`sb-row is-muted ${
                surface.kind === "library" && surface.page === "server" ? "is-active" : ""
              }`}
              onClick={() => onSelectLibrary("server")}
            >
              <IconServer size={14} />
              <span>Hardware &amp; Remote</span>
            </button>
          </div>
        </div>

        {/* Real Active Run & Hardware Cards (zero hardcoded percentages) */}
        <div className="sidebar-status-foot">
          {runningJob && (
            <button
              type="button"
              className="sb-status-card"
              onClick={() => onJumpToRunning(runningJob)}
              title="Jump to active run"
            >
              <div className="sb-sc-top">
                <span className="truncate">{runningJob.project || "Active Run"}</span>
                <span className="status-inline status-live">
                  {runningJob.status === "running"
                    ? activeRunPct !== null
                      ? `${activeRunPct}%`
                      : "Training"
                    : "Queued"}
                </span>
              </div>
              <div className="sb-sc-sub">
                <span className="truncate">
                  {activeRunProgress?.step !== null && activeRunProgress?.step !== undefined
                    ? `Step ${activeRunProgress.step}${activeRunProgress.maxSteps ? `/${activeRunProgress.maxSteps}` : ""}`
                    : String((runningJob.request as Record<string, unknown> | null)?.model || runningJob.kind)
                        .split("/")
                        .pop()}
                </span>
                <span>
                  {activeRunProgress?.loss !== null && activeRunProgress?.loss !== undefined
                    ? `loss ${activeRunProgress.loss.toFixed(3)}`
                    : runningJob.status === "queued"
                      ? "Waiting"
                      : "Starting…"}
                </span>
              </div>
              {activeRunPct !== null && (
                <div className="sb-mini-bar">
                  <span style={{ width: `${activeRunPct}%` }} />
                </div>
              )}
            </button>
          )}

          <button
            type="button"
            className="sb-status-card"
            onClick={() => onSelectLibrary("server")}
            title="Hardware & server diagnostics"
          >
            <div className="sb-sc-top">
              <span className="row-inline-gap truncate">
                <span
                  className={`dot ${
                    !connected
                      ? "dot-bad"
                      : noEngineInstalled
                        ? "dot-warn"
                        : "dot-good"
                  }`}
                />
                <span className="truncate">{hwLabel}</span>
              </span>
              {hwMem && <span className="muted">{hwMem}</span>}
            </div>
            <div className="sb-sc-sub">
              <span className={noEngineInstalled ? "tone-warn" : undefined}>
                {!connected
                  ? "Disconnected"
                  : noEngineInstalled
                    ? "No engine installed"
                    : availableEngines.length > 0
                      ? `${availableEngines[0]} ready`
                      : "Connected"}
              </span>
              {primaryDisk && <span>{primaryDisk.free_gib} GB free</span>}
            </div>
            {diskUsedPct !== null && (
              <div className={`sb-mini-bar ${diskUsedPct >= 90 ? "is-warn" : "is-good"}`}>
                <span style={{ width: `${diskUsedPct}%` }} />
              </div>
            )}
          </button>
        </div>
      </div>
    </aside>
  );
}
