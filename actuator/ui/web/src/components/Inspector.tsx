// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { useApp } from "../context";
import { canTrainAgain } from "../exportHelpers";
import { examplesName, SAMPLE_SPEC } from "../draft";
import { readRun, runName } from "../run";
import { formatSettingValue, groupOptions, groupTitle, isSetting, optionForKey, optionForMachine, optionHelp, optionLabel, optionMap, showValue } from "../settings";
import { errorText, formatGib, words } from "../strings";
import type { JobSummary, SetupDraft, TrainOption, TrainPreviewResponse, ValidateResponse } from "../types";
import { Failure, RecipeCheck, type Where } from "./Refusal";
import { SettingControl } from "./SettingControl";

export type InspectorTab = "settings" | "recipe" | "command" | "activity";

interface InspectorProps {
  /** On the Chat stage the chat fills the body with its own settings (`#chat-inspector-slot`). */
  chat: boolean;
  tab: InspectorTab;
  onTab: (tab: InspectorTab) => void;
  /** A setting to scroll to and focus (from ⌘K). */
  focus: string | null;
  onFocused: () => void;
  /** The training run being set up, when Setup is shown. */
  draft: SetupDraft | null;
  setDraft: (update: (d: SetupDraft) => SetupDraft) => void;
  preview: TrainPreviewResponse | null;
  /** The run shown, when a run is shown. */
  job: JobSummary | null;
  onClose: () => void;
}

/** Quote one argument the way a POSIX shell reads it back. */
function shellWord(word: string): string {
  return /^[\w@%+=:,./-]+$/.test(word) ? word : `'${word.replace(/'/g, `'\\''`)}'`;
}

export function commandLine(argv: string[]): string {
  return argv.map(shellWord).join(" ");
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="link"
      onClick={() =>
        navigator.clipboard.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1500);
        })
      }
    >
      {done ? "Copied" : "Copy"}
    </button>
  );
}

export function Inspector(props: InspectorProps) {
  const { tab, onTab, draft, job } = props;
  const tabs: [InspectorTab, string][] = [
    ["settings", "Settings"],
    ["recipe", "Recipe"],
    ["command", "Command"],
  ];
  if (job) tabs.push(["activity", "Activity"]);
  const shown = tabs.some(([t]) => t === tab) ? tab : "settings";

  if (props.chat) {
    return (
      <aside className="inspector" aria-label="Inspector">
        <div className="inspector-head" data-tauri-drag-region="deep">
          <strong>Inspector</strong>
          <button type="button" className="link" onClick={props.onClose}>
            Done
          </button>
        </div>
        <div id="chat-inspector-slot" className="inspector-body" />
      </aside>
    );
  }

  return (
    <aside className="inspector" aria-label="Inspector">
      <div className="inspector-head" data-tauri-drag-region="deep">
        <strong>Inspector</strong>
        <button type="button" className="link" onClick={props.onClose}>
          Done
        </button>
      </div>
      {(draft || job) && (
        <div className="inspector-tabs">
          <div className="seg" role="tablist" aria-label="Inspector">
            {tabs.map(([t, label]) => (
              <button key={t} type="button" role="tab" aria-selected={shown === t} className={shown === t ? "is-active" : ""} onClick={() => onTab(t)}>
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="inspector-body">
        {!draft && !job && <p className="muted">Open a run, or set one up, to see its settings, its recipe and its command.</p>}
        {draft && shown === "settings" && <DraftSettings {...props} draft={draft} />}
        {draft && shown === "recipe" && <PlanText title="Recipe" text={props.preview?.recipe ?? null} empty="The recipe appears once the examples are chosen." />}
        {draft && shown === "command" && (
          <PlanText title="Command" text={props.preview?.command ?? null} empty="The command appears once the examples are chosen." command />
        )}
        {!draft && job && shown === "settings" && <RunSettings job={job} />}
        {!draft && job && shown === "recipe" && <RunRecipe job={job} />}
        {!draft && job && shown === "command" && <PlanText title="Command" text={job.command?.length ? commandLine(job.command) : null} empty="This job has no command." command />}
        {!draft && job && shown === "activity" && <Activity job={job} />}
      </div>
    </aside>
  );
}

/** Split a shell command string into whitespace-separated tokens while respecting single quotes. */
function commandTokens(text: string): string[] {
  const tokens: string[] = [];
  let cur = "";
  let inSingle = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "'" && !inSingle) {
      inSingle = true;
      cur += ch;
    } else if (ch === "'" && inSingle) {
      inSingle = false;
      cur += ch;
    } else if (/\s/.test(ch) && !inSingle) {
      if (cur) {
        tokens.push(cur);
        cur = "";
      }
    } else {
      cur += ch;
    }
  }
  if (cur) tokens.push(cur);
  return tokens;
}

function PlanText({ title, text, empty, command = false }: { title: string; text: string | null; empty: string; command?: boolean }) {
  const tokens = command && text ? commandTokens(text) : null;
  return (
    <section className="card">
      <div className="card-head">
        <span>{title}</span>
        {text && <CopyButton text={text} />}
      </div>
      {text ? (
        tokens ? (
          <pre className="code code-command">
            {tokens.map((tok, i) => (
              <Fragment key={i}>
                {i > 0 ? " " : ""}
                <span className={tok.length <= 32 ? "cmd-token" : undefined}>{tok}</span>
              </Fragment>
            ))}
          </pre>
        ) : (
          <pre className="code">{text}</pre>
        )
      ) : (
        <p className="muted">{empty}</p>
      )}
    </section>
  );
}

/** Every setting, grouped, with its default, the plan's reason, Reset, and memory cost. */
function DraftSettings({ draft, setDraft, preview, focus, onFocused }: InspectorProps & { draft: SetupDraft }) {
  const { options, doctor, catalog, everySetting } = useApp();
  const [query, setQuery] = useState("");

  const planned = useMemo(() => {
    const byName = new Map<string, { value: unknown; why?: string }>();
    for (const s of preview?.settings || []) byName.set(optionForKey(options, s.key)?.name ?? s.key, { value: s.value, why: s.why });
    return byName;
  }, [options, preview]);
  const costs = useMemo(() => {
    const byName = new Map<string, { value: unknown; peak_gib: number }[]>();
    for (const t of preview?.estimate?.toggles || []) {
      const name = optionForKey(options, t.key)?.name ?? t.key;
      byName.set(name, [...(byName.get(name) || []), t]);
    }
    return byName;
  }, [options, preview]);

  useEffect(() => {
    if (!focus) return;
    setQuery("");
    const t = setTimeout(() => {
      const row = document.getElementById(`setting-${focus}`);
      row?.scrollIntoView({ block: "center" });
      row?.querySelector<HTMLElement>("input, select")?.focus();
      onFocused();
    }, 50);
    return () => clearTimeout(t);
  }, [focus, onFocused]);

  if (!options) return <p className="muted">Actuator did not list its training settings, so none can be changed here.</p>;

  const q = query.trim().toLowerCase();
  const match = (o: TrainOption) =>
    !q || `${optionLabel(o)} ${o.flag} ${groupTitle(o.group || "")} ${optionHelp(o)} ${o.help}`.toLowerCase().includes(q);
  const groups = groupOptions(options.filter(match));
  const set = (name: string, value: unknown) =>
    setDraft((d) => {
      const values = { ...d.values };
      if (value === undefined) delete values[name];
      else values[name] = value;
      return { ...d, values };
    });
  const changed = Object.keys(draft.values).filter((n) => optionMap(options).has(n)).length;

  return (
    <div className="stack">
      <div className="inspector-tools">
        <input className="input" type="search" placeholder="Find a setting" aria-label="Find a setting" value={query} onChange={(e) => setQuery(e.target.value)} />
        {changed > 0 && (
          <button type="button" className="btn btn-sm" onClick={() => setDraft((d) => ({ ...d, values: {} }))}>
            Reset All
          </button>
        )}
      </div>
      {groups.length === 0 && <p className="muted">No setting matches “{query}”.</p>}
      {groups.map(([group, opts]) => (
        <section key={group} className="card">
          <div className="card-head">
            <span>{groupTitle(group)}</span>
          </div>
          <div className="setting-list">
            {opts.map((o) => {
              const value = draft.values[o.name];
              const shownOpt = optionForMachine(o, doctor, catalog, value);
              const mlxBlocksAgem = o.name === "agem" && draft.values.engine === "mlx" && value !== true;
              const plan = planned.get(o.name);
              const cost = costs.get(o.name);
              return (
                <div key={o.name} id={`setting-${o.name}`} className={`setting ${value !== undefined ? "is-changed" : ""}`}>
                  <div className="setting-top">
                    <label htmlFor={`insp-${o.name}`} title={mlxBlocksAgem ? "Not available with the Mac (MLX) engine. Leave Training engine on Default or choose TRL." : optionHelp(o)}>
                      {optionLabel(o)}
                    </label>
                    {value !== undefined && (
                      <button type="button" className="link" onClick={() => set(o.name, undefined)}>
                        Reset
                      </button>
                    )}
                  </div>
                  <SettingControl id={`insp-${o.name}`} opt={shownOpt} value={value} onChange={(v) => set(o.name, v)} label={optionLabel(o)} disabled={mlxBlocksAgem} />
                  <div className="setting-notes">
                    {everySetting && <code>{o.flag}</code>}
                    {o.default != null && o.type !== "switch" && <span>Default {showValue(o.default)}</span>}
                    {plan && value === undefined && plan.value !== undefined && plan.value !== null && (
                      <span>
                        This plan: {showValue(plan.value)}
                        {plan.why ? `, ${plan.why}` : ""}
                      </span>
                    )}
                    {cost?.map((c) => (
                      <span key={String(c.value)}>
                        At {showValue(c.value)}: about {formatGib(c.peak_gib)} at peak
                      </span>
                    ))}
                  </div>
                  {optionHelp(o) && <p className="setting-help">{optionHelp(o)}</p>}
                </div>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}

/** A run's own request: the settings it was started with. */
/** Request fields that are not settings (the server lists those), in the words the setup screen uses. */
const REQUEST_WORDS: Record<string, string> = {
  source_name: "Examples",
  source_path: "Examples file",
  source_hub: "Examples from Hugging Face",
  again_from: "Trained again from",
  columns: "Columns",
  model: "Starting model",
};

function RunSettings({ job }: { job: JobSummary }) {
  const { options, everySetting, jobs, trainAgain } = useApp();
  const listed = optionMap(options);
  const request = (job.request || {}) as Record<string, unknown>;
  const entries = Object.entries(request).filter(
    ([k, v]) =>
      v !== null &&
      v !== undefined &&
      !["kind", "project", "source_text"].includes(k) &&
      // The file's name says which examples; its folder is for those who asked for every setting.
      !(k === "source_path" && typeof request.source_name === "string" && !everySetting),
  );
  const shown = (k: string, v: unknown) => {
    if (k === "again_from" && typeof v === "string") {
      const from = jobs.find((j) => j.id === v);
      if (from) return runName(from);
    }
    if (k === "source_hub" && typeof v === "string") return examplesName(v);
    return formatSettingValue(k, v, listed.get(k));
  };
  const labelFor = (k: string, v: unknown, opt: TrainOption | undefined) => {
    if (opt && isSetting(opt)) return optionLabel(opt);
    if (k === "source_hub" && typeof v === "string") {
      if (v === SAMPLE_SPEC) return REQUEST_WORDS.source_name;
      if (v.startsWith("env:")) return "Built-in environment";
      if (v.startsWith("vf:") || v.startsWith("harbor:")) return "Environment";
    }
    return REQUEST_WORDS[k] ?? words(k);
  };
  return (
    <div className="stack">
      <section className="card">
        <div className="card-head">
          <span>{runName(job)} was started with</span>
        </div>
        {entries.length === 0 ? (
          <p className="muted">Nothing beyond the defaults.</p>
        ) : (
          <dl className="kv">
            {entries.map(([k, v]) => {
              const opt = listed.get(k);
              return (
                <div key={k} className="kv-row">
                  <dt>
                    {labelFor(k, v, opt)}
                    {everySetting && opt && <code className="kv-flag">{opt.flag}</code>}
                  </dt>
                  <dd>{shown(k, v)}</dd>
                </div>
              );
            })}
          </dl>
        )}
      </section>
      {canTrainAgain(job, jobs) && readRun(job).phase === "ended" && (
        <button type="button" className="btn" onClick={() => trainAgain(job)}>
          Train Again with These Settings
        </button>
      )}
    </div>
  );
}

/** A finished run's recipe, editable, validated and run as written. */
function RunRecipe({ job }: { job: JobSummary }) {
  const { client, go, upsertJob } = useApp();
  const [original, setOriginal] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(true);
  const [result, setResult] = useState<ValidateResponse | null>(null);
  const [error, setError] = useState<{ error: unknown; where: Where } | null>(null);
  const [read, setRead] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let live = true;
    setLoading(true);
    client.jobDocuments(job.id).then(
      (docs) => {
        if (!live) return;
        setOriginal(docs.recipe);
        setText(docs.recipe || "");
        setLoading(false);
      },
      (err) => {
        if (!live) return;
        setRead(errorText(err));
        setLoading(false);
      },
    );
    return () => {
      live = false;
    };
  }, [client, job.id]);

  if (loading) return <p className="muted">Reading the run's recipe…</p>;
  if (original === null) return <p className="muted">{read || "This run wrote no recipe."}</p>;

  const validate = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await client.validateRecipe(text));
    } catch (err) {
      setError({ error: err, where: { failed: "Can't check the recipe" } });
    } finally {
      setBusy(false);
    }
  };
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const created = await client.createJob({ kind: "recipe", source_text: text, project: job.project });
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setError({ error: err, where: "start" });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <section className="card">
        <div className="card-head">
          <span>Recipe</span>
          <CopyButton text={text} />
        </div>
        <textarea
          className="code-edit"
          aria-label="Recipe"
          spellCheck={false}
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setResult(null);
          }}
          rows={18}
        />
        <div className="row-actions">
          {text !== original && (
            <button type="button" className="link" onClick={() => setText(original)}>
              Revert
            </button>
          )}
          <span className="spacer" />
          <button type="button" className="btn btn-sm" disabled={busy} onClick={validate}>
            Validate
          </button>
          <button type="button" className="btn btn-sm btn-primary" disabled={busy || (result !== null && !result.ok)} onClick={run}>
            Run This Recipe
          </button>
        </div>
        {result && <RecipeCheck result={result} />}
        {error && <Failure error={error.error} where={error.where} />}
      </section>
    </div>
  );
}

function Activity({ job }: { job: JobSummary }) {
  const { client } = useApp();
  const [lines, setLines] = useState<string[] | null>(null);
  const logRef = useRef<HTMLPreElement | null>(null);
  const running = job.status !== "finished";

  useEffect(() => {
    let live = true;
    const read = () =>
      client.jobLog(job.id).then(
        (r) => live && setLines(r.lines),
        () => live && setLines((prev) => prev ?? []),
      );
    void read();
    const t = running ? setInterval(read, 2000) : undefined;
    return () => {
      live = false;
      if (t) clearInterval(t);
    };
  }, [client, job.id, running]);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines]);

  return (
    <section className="card">
      <div className="card-head">
        <span>What it printed</span>
        {lines && lines.length > 0 && <CopyButton text={lines.join("\n")} />}
      </div>
      {lines === null ? (
        <p className="muted">Reading…</p>
      ) : lines.length === 0 ? (
        <p className="muted">Nothing printed yet.</p>
      ) : (
        <pre ref={logRef} className="log">
          {lines.join("\n")}
        </pre>
      )}
    </section>
  );
}
