// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useState } from "react";
import { useApp } from "../context";
import { MOD } from "../desktop";
import { examplesName } from "../draft";
import { CONVERT_CHECK_WORDS, countsSentence, gettingModel, listText, phaseWords, projectRuns, readRun, runName, type Tone } from "../run";
import { formatGib, lastPart, timeLeft, words } from "../strings";
import { judgesCopy } from "../exportHelpers";
import type { DoctorReport, JobSummary, Place, ServerConnection, ThemePreference } from "../types";
import { IconBlocks, IconChat, IconCpu, IconCube, IconFile, IconGear, IconMoon, IconPlus, IconPuzzle, IconSearch, IconShrink, IconSidebar, IconSun } from "./Icons";
import { Menu, useMenu } from "./Menu";

interface SidebarProps {
  place: Place;
  /** The project the window shows, if any: its runs and examples are disclosed. */
  project: string | null;
  connection: ServerConnection;
  connected: boolean;
  theme: ThemePreference;
  onToggleTheme: () => void;
  onHide: () => void;
  onOpenPalette: () => void;
  onNewTraining: () => void;
  onOpenChat: () => void;
  /** Shrink a Model, the setup for making a smaller copy of any model. */
  onShrink: () => void;
  /** Build a Pipeline, the modular visual block builder for multi-step recipes. */
  onBuildPipeline: () => void;
  onNewRunIn: (project: string) => void;
  onRename: (from: string, to: string) => Promise<void>;
}

export function machineName(doctor: DoctorReport | null): string | null {
  if (!doctor) return null;
  const gpus = doctor.gpus || [];
  if (gpus.length > 0) {
    const name = gpus[0].name || "Graphics card";
    return gpus.length > 1 ? `${gpus.length} × ${name}` : name;
  }
  if (doctor.device === "mps") return "Apple silicon";
  if (doctor.device === "cpu") {
    if (doctor.other_gpu === "rocm") return "AMD ROCm GPU";
    if (doctor.other_gpu === "xpu") return "Intel XPU";
    return "Processor";
  }
  return doctor.device ? doctor.device.toUpperCase() : null;
}

/** What a person is told, and keeps seeing, where training runs on the processor: the server
 * found no supported GPU it can train on (not Apple silicon, NVIDIA, AMD ROCm, or Intel XPU).
 * `null` everywhere else. `short` is the line a training run's screen shows. */
export function processorNote(doctor: DoctorReport | null, short = false): string | null {
  if (doctor?.device !== "cpu" || doctor.other_gpu) return null;
  return short
    ? "Training on the processor (no supported GPU), so this is slow."
    : "Training here runs on the processor: Actuator found no supported GPU it can train on. It works, but it is slow, and it is not recommended for more than the sample or the smallest model. For real training, use a computer with an NVIDIA graphics card, an Apple silicon Mac, or another supported GPU.";
}

/** Why a conversion here is not practical, where it is not: it is built for an NVIDIA graphics
 * card, whose fast kernels it needs; `null` on a computer with one. `short` is the line its run's
 * screen shows. */
export function convertNote(doctor: DoctorReport | null, short = false): string | null {
  if (!doctor || doctor.device === "cuda") return null;
  return short
    ? "No NVIDIA graphics card here, so this runs without its fast kernels and is far slower."
    : "Converting is built for an NVIDIA graphics card. This computer has none, so it would run without the fast kernels it needs and take far longer than on a card: the standard size is not practical here. To try the steps, give each stage a small number of tokens under Advanced.";
}

/** The memory a run trains in: each graphics card's ("24 GiB each"), never the cards' added
 * together, which no run has; else the Mac's unified memory, else the computer's. */
export function memoryWords(doctor: DoctorReport | null): string | null {
  if (!doctor) return null;
  const cards = (doctor.gpus || []).map((g) => g.memory_gib).filter((m): m is number => m != null);
  if (cards.length > 1) return cards.every((m) => m === cards[0]) ? `${formatGib(cards[0])} each` : cards.map(formatGib).join(", ");
  if (cards.length === 1) return formatGib(cards[0]);
  const memory = doctor.memory_gib?.[0] ?? doctor.host_memory_gib ?? null;
  return memory != null ? formatGib(memory) : null;
}

function dotClass(tone: Tone): string {
  return `dot dot-${tone}`;
}

export function Sidebar(props: SidebarProps) {
  const { place, project, connection, connected, theme } = props;
  const { jobs, projects, doctor, go, openRun } = useApp();
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [menuFor, setMenuFor] = useState<string | null>(null);
  const menu = useMenu();

  const running = jobs.find((j) => j.status === "running") || jobs.find((j) => j.status === "queued") || null;
  const selectedJob = place.to === "run" ? place.jobId : null;
  const name = machineName(doctor);
  const memory = memoryWords(doctor);

  const commitRename = async (from: string) => {
    const to = renameText.trim();
    setRenaming(null);
    if (to && to !== from) await props.onRename(from, to);
  };

  const projectMeta = (projectName: string): { text: string; tone: Tone; title: string } | null => {
    const runs = projectRuns(jobs, projectName);
    const live = runs.find((r) => r.status === "running") || runs.find((r) => r.status === "queued");
    if (live) {
      const reading = readRun(live);
      return { text: reading.word, tone: "live", title: `${runName(live)} · ${reading.headline}` };
    }
    const latest = [...runs].reverse().find((r) => r.status === "finished");
    if (!latest) return null;
    const reading = readRun(latest);
    return {
      text: listText(reading, false),
      tone: reading.tone,
      title: `${runName(latest)} · ${reading.headline}`,
    };
  };

  const runMeta = (job: JobSummary) => {
    const reading = readRun(job);
    if (reading.counts && reading.phase === "ended") {
      const c = reading.counts;
      return {
        text: listText(reading),
        tone: reading.tone,
        title: `${reading.headline}: ${countsSentence(c, reading.outcome).replace(/ · /g, ", ")} of ${c.n}`,
      };
    }
    return { text: reading.word, tone: reading.tone, title: reading.headline };
  };

  const rowSelected = (p: Place) => JSON.stringify(p) === JSON.stringify(place);

  return (
    <aside className="sidebar" aria-label="Sidebar">
      <div className="sb-band" data-tauri-drag-region="deep">
        <div className="sb-band-tools">
          <button type="button" className="icon-btn" title={`Hide Sidebar (${MOD}B)`} aria-label="Hide Sidebar" onClick={props.onHide}>
            <IconSidebar size={16} />
          </button>
          <span className="sb-band-spacer" />
          <button type="button" className="icon-btn" title={`Find (${MOD}K)`} aria-label="Find" onClick={props.onOpenPalette}>
            <IconSearch size={15} />
          </button>
          <button
            type="button"
            className="icon-btn"
            title={theme === "dark" ? "Use Light Appearance" : "Use Dark Appearance"}
            aria-label={theme === "dark" ? "Use Light Appearance" : "Use Dark Appearance"}
            onClick={props.onToggleTheme}
          >
            {theme === "dark" ? <IconSun size={15} /> : <IconMoon size={15} />}
          </button>
        </div>
      </div>

      <nav className="sb-primary" aria-label="Start">
        <button
          type="button"
          className={`sb-row ${place.to === "chat" || (place.to === "run" && place.stage === "chat") ? "is-selected" : ""}`}
          onClick={props.onOpenChat}
        >
          <IconChat size={16} />
          <span className="sb-row-label">Chat</span>
        </button>
        <button
          type="button"
          className={`sb-row ${place.to === "setup" && place.project === null && place.kind === "train" ? "is-selected" : ""}`}
          onClick={props.onNewTraining}
        >
          <IconPlus size={16} />
          <span className="sb-row-label">New Training Run</span>
          <span className="sb-row-key">{MOD}N</span>
        </button>
        <button
          type="button"
          className={`sb-row ${place.to === "setup" && place.kind === "compress" && place.project === null ? "is-selected" : ""}`}
          onClick={props.onShrink}
        >
          <IconShrink size={16} />
          <span className="sb-row-label">Shrink a Model</span>
        </button>
        <button
          type="button"
          className={`sb-row ${place.to === "setup" && place.kind === "recipe" && place.project === null ? "is-selected" : ""}`}
          onClick={props.onBuildPipeline}
        >
          <IconBlocks size={16} />
          <span className="sb-row-label">Build a Pipeline</span>
        </button>
      </nav>

      <div className="sb-head">
        <span>Projects</span>
        {projects.length > 0 && <span className="sb-head-count">{projects.length}</span>}
      </div>
      <div className="sb-projects" role="tree" aria-label="Projects">
        {projects.length === 0 && <p className="sb-empty">Your projects appear here once you train.</p>}
        {projects.map((p) => {
          const open = p.name === project;
          const meta = projectMeta(p.name);
          const runs = open ? [...projectRuns(jobs, p.name)].reverse() : [];
          return (
            <div key={p.name} role="treeitem" aria-expanded={open}>
              {renaming === p.name ? (
                <form
                  className="sb-rename"
                  onSubmit={(e) => {
                    e.preventDefault();
                    void commitRename(p.name);
                  }}
                >
                  <input
                    className="input input-sm"
                    aria-label="Project name"
                    value={renameText}
                    autoFocus
                    onChange={(e) => setRenameText(e.target.value)}
                    onBlur={() => void commitRename(p.name)}
                    onKeyDown={(e) => e.key === "Escape" && setRenaming(null)}
                  />
                </form>
              ) : (
                <button
                  type="button"
                  className={`sb-row sb-project ${rowSelected({ to: "project", project: p.name }) ? "is-selected" : ""}`}
                  onClick={() => go({ to: "project", project: p.name })}
                  onDoubleClick={() => {
                    setRenaming(p.name);
                    setRenameText(p.name);
                  }}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    setMenuFor(p.name);
                    menu.openAt(e.clientX, e.clientY);
                  }}
                  title={meta?.title}
                >
                  <span className={dotClass(meta?.tone ?? "neutral")} />
                  <span className="sb-row-label">{p.name}</span>
                  {meta && <span className={`sb-row-meta tone-${meta.tone}`}>{meta.text}</span>}
                </button>
              )}
              {open && (
                <div className="sb-children" role="group">
                  {runs.map((job) => {
                    const m = runMeta(job);
                    return (
                      <button
                        key={job.id}
                        type="button"
                        className={`sb-row sb-run ${selectedJob === job.id ? "is-selected" : ""}`}
                        onClick={() => openRun(job)}
                        title={m.title}
                      >
                        <span className={dotClass(m.tone)} />
                        <span className="sb-row-label">{runName(job)}</span>
                        <span className={`sb-row-meta tone-${m.tone}`}>{m.text}</span>
                      </button>
                    );
                  })}
                  {p.examples.length > 0 && (
                    <button
                      type="button"
                      className={`sb-row sb-run ${rowSelected({ to: "examples", project: p.name }) ? "is-selected" : ""}`}
                      onClick={() => go({ to: "examples", project: p.name })}
                      title={p.examples.map((e) => examplesName(e.path, e.name)).join(", ")}
                    >
                      <IconFile size={13} />
                      <span className="sb-row-label">
                        {p.examples.length === 1 ? examplesName(p.examples[0].path, lastPart(p.examples[0].name)) : `${p.examples.length} example files`}
                      </span>
                    </button>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="sb-library">
        <div className="sb-head">
          <span>Library</span>
        </div>
        {(
          [
            ["models", "Starting Models", <IconCube key="m" size={15} />, null],
            ["addons", "Add-ons", <IconPuzzle key="a" size={15} />, null],
            ["computer", "This Computer", <IconCpu key="c" size={15} />, null],
            // ⌘, is Settings, as in every Mac app (the shell's `show_settings`).
            ["settings", "Settings", <IconGear key="s" size={15} />, `${MOD},`],
          ] as const
        ).map(([page, label, icon, key]) => (
          <button
            key={page}
            type="button"
            className={`sb-row is-quiet ${place.to === "library" && place.page === page ? "is-selected" : ""}`}
            onClick={() => go({ to: "library", page })}
          >
            {icon}
            <span className="sb-row-label">{label}</span>
            {key && <span className="sb-row-key">{key}</span>}
          </button>
        ))}
      </div>

      <div className="sb-foot">
        {running && <RunningCard job={running} />}
        <button
          type="button"
          className="sb-card"
          onClick={() => go({ to: "library", page: "computer" })}
          title={connected ? "This computer's report" : "Actuator is not answering"}
        >
          <div className="sb-card-top">
            <span className="sb-card-name">
              <span className={dotClass(connected ? "good" : "bad")} />
              <span className="truncate">
                {connection.mode === "remote" ? `Remote · ${lastPart(connection.baseUrl.replace(/^https?:\/\//, ""))}` : name || (connected ? "This computer" : "Not connected")}
              </span>
            </span>
            {memory && <span className="sb-card-value">{memory}</span>}
          </div>
        </button>
      </div>

      {menu.at && menuFor && (
        <Menu
          label={`${menuFor} actions`}
          at={menu.at}
          onClose={() => {
            menu.close();
            setMenuFor(null);
          }}
          items={[
            { label: "Open", run: () => go({ to: "project", project: menuFor }) },
            { label: "New Training Run", run: () => props.onNewRunIn(menuFor) },
            { label: "Examples", run: () => go({ to: "examples", project: menuFor }) },
            "separator",
            {
              label: "Rename…",
              run: () => {
                setRenaming(menuFor);
                setRenameText(menuFor);
              },
            },
          ]}
        />
      )}
    </aside>
  );

  function RunningCard({ job }: { job: JobSummary }) {
    const reading = readRun(job);
    const p = reading.progress;
    const pct = p?.fraction != null ? Math.floor(p.fraction * 100) : null;
    const getting = reading.phase === "running" ? gettingModel(p) : null;
    const meter = p?.fraction ?? getting?.fraction ?? null;
    const phase = p?.phase ?? null;
    const phaseLabel = phase ? (phaseWords(phase) ?? words(phase)) : null;
    const checking = p?.convert?.checking ?? null;
    const checkLabel = checking ? (CONVERT_CHECK_WORDS[checking] ?? words(checking)) : null;
    const afterTrain = phase !== null && ["measure_trained", "save", "export"].includes(phase);
    const sub = reading.cancelling
      ? reading.headline
      : checkLabel
        ? checkLabel
        : afterTrain && phaseLabel
          ? phaseLabel
          : [
              pct != null ? `${pct}%` : reading.phase === "queued" ? "Waiting to start" : getting ? getting.short : phaseLabel || (judgesCopy(job) ? "Checking how close it stays" : "Starting"),
              // A run that counts something other than training steps (a refusal removal's tries)
              // says what it is counting; a training run's percentage speaks for itself.
              pct != null && phase && phase !== "train" ? phaseLabel : null,
              timeLeft(p?.eta_seconds),
            ]
              .filter(Boolean)
              .join(" · ");
    return (
      <button type="button" className="sb-card" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>
        <div className="sb-card-top">
          <span className="sb-card-name truncate">
            {job.project} · {runName(job)}
          </span>
          {p?.step != null && (
            <span className="sb-card-value tone-live">
              {p.step}
              {p.total_steps != null ? ` / ${p.total_steps}` : ""}
            </span>
          )}
        </div>
        <div className="sb-card-sub">
          <span>{sub}</span>
          {p?.loss != null && <span>loss {p.loss.toFixed(2)}</span>}
        </div>
        {meter != null && (
          <div className="meter is-live">
            <span style={{ width: `${Math.max(1, meter * 100)}%` }} />
          </div>
        )}
      </button>
    );
  }
}
