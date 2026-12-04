import { useState } from "react";
import type {
  ActiveSurface,
  AddonInfo,
  JobSummary,
  LibraryPage,
  ProjectSummary,
  ServerConnection,
} from "../types";
import { OUTCOME_META, formatRelativeTime } from "../strings";
import {
  ActuatorMark,
  IconCube,
  IconEdit,
  IconFolder,
  IconPlus,
  IconPuzzle,
  IconServer,
} from "./Icons";

interface SidebarProps {
  projects: ProjectSummary[];
  jobsById: Record<string, JobSummary>;
  surface: ActiveSurface;
  connection: ServerConnection;
  connected: boolean;
  addons: AddonInfo[];
  onNewProject: () => void;
  onSelectProject: (project: string, jobId?: string | null) => void;
  onSelectLibrary: (page: LibraryPage) => void;
  onRenameProject: (name: string, nextName: string) => Promise<void>;
}

export function Sidebar({
  projects,
  jobsById,
  surface,
  connection,
  connected,
  addons,
  onNewProject,
  onSelectProject,
  onSelectLibrary,
  onRenameProject,
}: SidebarProps) {
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const installedCount = addons.filter((a) => a.installed).length;

  const commitRename = async (oldName: string) => {
    const trimmed = renameDraft.trim();
    setRenaming(null);
    if (!trimmed || trimmed === oldName) return;
    await onRenameProject(oldName, trimmed);
  };

  return (
    <aside className="sidebar" aria-label="Workspace navigation">
      <div className="sidebar-brand">
        <div className="brand-lockup">
          <span className="brand-mark">
            <ActuatorMark size={20} />
          </span>
          <div className="brand-copy">
            <span className="brand-name">Actuator</span>
            <span className="brand-sub">
              <span className={`dot ${connected ? "dot-good" : "dot-bad"}`} />
              {connection.mode === "remote" ? "Remote server" : "Local studio"}
            </span>
          </div>
        </div>
      </div>

      <div className="sidebar-action">
        <button type="button" className="btn btn-primary btn-full" onClick={onNewProject}>
          <IconPlus size={15} />
          New Project
        </button>
      </div>

      <div className="sidebar-scroll">
        <div className="sidebar-section">
          <div className="sidebar-heading">Projects</div>
          {projects.length === 0 ? (
            <div className="sidebar-empty">
              No training runs yet. Start a project to train, compare, and export a model.
            </div>
          ) : (
            <ul className="nav-list">
              {projects.map((proj) => {
                const isSelected = surface.kind === "project" && surface.project === proj.name;
                const latestJob = jobsById[proj.latest_job_id];
                const outcome = latestJob?.outcome ? OUTCOME_META[latestJob.outcome] : null;
                return (
                  <li key={proj.name} className="project-group">
                    {renaming === proj.name ? (
                      <form
                        className="rename-form"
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
                      <div className={`nav-row ${isSelected ? "is-active" : ""}`}>
                        <button
                          type="button"
                          className="nav-row-btn"
                          onClick={() => onSelectProject(proj.name, proj.latest_job_id)}
                        >
                          <IconFolder size={15} className="nav-icon" />
                          <span className="nav-row-body">
                            <span className="nav-row-title">{proj.name}</span>
                            <span className="nav-row-meta">
                              {proj.active ? (
                                <span className="status-inline status-live">Running</span>
                              ) : outcome ? (
                                <span className={`status-inline status-${outcome.tone}`}>
                                  {outcome.short}
                                </span>
                              ) : (
                                <span>{proj.run_count} {proj.run_count === 1 ? "run" : "runs"}</span>
                              )}
                              <span> · {formatRelativeTime(proj.updated_at)}</span>
                            </span>
                          </span>
                        </button>
                        <button
                          type="button"
                          className="icon-btn-subtle"
                          title="Rename project"
                          aria-label={`Rename ${proj.name}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setRenaming(proj.name);
                            setRenameDraft(proj.name);
                          }}
                        >
                          <IconEdit size={13} />
                        </button>
                      </div>
                    )}

                    {isSelected && (
                      <div className="project-children">
                        {proj.job_ids.slice(0, 8).map((jid, idx) => {
                          const job = jobsById[jid];
                          if (!job) return null;
                          const activeJob = surface.kind === "project" && surface.jobId === jid;
                          const jobOutcome = job.outcome ? OUTCOME_META[job.outcome] : null;
                          return (
                            <button
                              key={jid}
                              type="button"
                              className={`child-row ${activeJob ? "is-active" : ""}`}
                              onClick={() => onSelectProject(proj.name, jid)}
                            >
                              <span
                                className={`dot ${
                                  job.status === "running"
                                    ? "dot-live"
                                    : job.status === "queued"
                                      ? "dot-warn"
                                      : jobOutcome?.tone === "good"
                                        ? "dot-good"
                                        : jobOutcome?.tone === "bad" || (job.exit_code ?? 0) !== 0
                                          ? "dot-bad"
                                          : "dot-neutral"
                                }`}
                              />
                              <span className="child-label">
                                {job.kind} #{proj.job_ids.length - idx}
                              </span>
                              <span className="child-meta">
                                {job.status === "finished"
                                  ? jobOutcome?.short || (job.exit_code === 0 ? "Done" : "Stopped")
                                  : job.status}
                              </span>
                            </button>
                          );
                        })}
                        {proj.examples.length > 0 && (
                          <div className="project-examples-note">
                            Examples: {proj.examples.map((ex) => ex.name).slice(0, 2).join(", ")}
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

      <div className="sidebar-footer">
        <div className="sidebar-heading">Library & System</div>
        <button
          type="button"
          className={`nav-link ${surface.kind === "library" && surface.page === "models" ? "is-active" : ""}`}
          onClick={() => onSelectLibrary("models")}
        >
          <IconCube size={15} />
          <span>Starting Models</span>
        </button>
        <button
          type="button"
          className={`nav-link ${surface.kind === "library" && surface.page === "addons" ? "is-active" : ""}`}
          onClick={() => onSelectLibrary("addons")}
        >
          <IconPuzzle size={15} />
          <span>Add-ons</span>
          <span className="nav-count">
            {installedCount}/{addons.length}
          </span>
        </button>
        <button
          type="button"
          className={`nav-link ${surface.kind === "library" && surface.page === "server" ? "is-active" : ""}`}
          onClick={() => onSelectLibrary("server")}
        >
          <IconServer size={15} />
          <span>Server & Hardware</span>
        </button>
      </div>
    </aside>
  );
}
